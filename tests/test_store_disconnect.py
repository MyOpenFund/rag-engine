"""Qdrant's keep-alive race: a request retried once on a dropped connection, idle connections expired early.

Qdrant closes an idle keep-alive connection after about 5 s. A client that reuses it in that
instant gets ``Server disconnected without sending a response`` (an ``httpx.RemoteProtocolError``,
which qdrant-client wraps in ``ResponseHandlingException``). The store retries such a request
(``Settings.qdrant_write_retries``, default 1) and builds its client with a pool that drops idle
connections earlier (``Settings.qdrant_keepalive_expiry``, default 4 s).

The requests go through the real qdrant-client, over a fake ``httpx`` transport that scripts each
answer: a dropped connection, an HTTP error, or a success.
"""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace

import httpx
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.qdrant_remote import QdrantRemote

import rag_engine.store as store_mod
from rag_engine.config import ConfigError, Settings
from rag_engine.store import QdrantAuthError, QdrantStore

DROPPED = "Server disconnected without sending a response."
STRICT = (
    400,
    'Bad request: Index required but not found for "doc_id" of one of the following types: [keyword]',
)
COLLECTION = {
    "status": "green",
    "optimizer_status": "ok",
    "segments_count": 1,
    "config": {
        "params": {"vectors": {"size": 2, "distance": "Cosine"}},
        "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000},
        "optimizer_config": {
            "deleted_threshold": 0.2,
            "vacuum_min_vector_number": 1000,
            "default_segment_number": 0,
            "flush_interval_sec": 5,
        },
    },
    "payload_schema": {},
}
OK_UPDATE = {"result": {"operation_id": 1, "status": "completed"}, "status": "ok", "time": 0.001}


class Transport(httpx.BaseTransport):
    """A fake HTTP transport: one scripted outcome per request, then success.

    An outcome is ``"drop"`` (the server closed the connection without answering), an
    ``int`` (that HTTP status), a ``(status, error message)`` pair, an exception instance (raised
    as is), or ``None`` (success).
    """

    def __init__(self, *outcomes, count: int = 2):
        self.outcomes = list(outcomes)
        self.count = count
        self.requests: list[tuple[str, str]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.method, request.url.path))
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if outcome == "drop":
                raise httpx.RemoteProtocolError(DROPPED, request=request)
            if isinstance(outcome, Exception):
                raise outcome
            if isinstance(outcome, tuple):  # (status, error message)
                return httpx.Response(outcome[0], json={"status": {"error": outcome[1]}, "time": 0.0})
            if outcome is not None:
                return httpx.Response(outcome, json={"status": {"error": "scripted"}, "time": 0.0})
        if request.url.path.endswith("/points/count"):
            return httpx.Response(200, json={"result": {"count": self.count}, "status": "ok", "time": 0.0})
        if request.url.path.endswith(("/points/query", "/points/scroll")):
            return httpx.Response(200, json={"result": {"points": []}, "status": "ok", "time": 0.0})
        if request.method == "GET":  # /collections/c and /collections/c/exists
            result = {"exists": True} if request.url.path.endswith("/exists") else COLLECTION
            return httpx.Response(200, json={"result": result, "status": "ok", "time": 0.0})
        return httpx.Response(200, json=OK_UPDATE)


def store_on(transport: Transport, **settings) -> QdrantStore:
    arguments = {"host": "qdrant.example", "port": 6333, "transport": transport}
    if "check_compatibility" in inspect.signature(QdrantRemote).parameters:  # qdrant-client 1.12+
        arguments["check_compatibility"] = False
    client = QdrantClient(**arguments)
    return QdrantStore(client=client, settings=Settings(**settings))


def points(n: int) -> list[models.PointStruct]:
    return [models.PointStruct(id=i, vector=[0.1, 0.2], payload={"doc_id": "d", "n": i}) for i in range(n)]


def upserts(transport: Transport) -> int:
    return sum(1 for method, path in transport.requests if path.endswith("/points") and method == "PUT")


# ---------------------------------------------------------------------------
# upsert
# ---------------------------------------------------------------------------
def test_an_upsert_whose_connection_is_dropped_once_is_sent_again_and_succeeds(caplog):
    transport = Transport("drop")
    store = store_on(transport)
    with caplog.at_level(logging.WARNING, logger="rag_engine.store"):
        assert store.upsert("c", points(3)) == 3
    assert upserts(transport) == 2
    assert "retry 1 of 1" in caplog.text
    assert DROPPED in caplog.text


def test_an_upsert_dropped_twice_fails_as_before_with_nothing_written():
    transport = Transport("drop", "drop")
    store = store_on(transport)
    with pytest.raises(ResponseHandlingException) as caught:
        store.upsert("c", points(3))
    assert isinstance(caught.value.source, httpx.RemoteProtocolError)
    assert caught.value.points_written == 0
    assert upserts(transport) == 2  # one retry, no more


def test_only_the_dropped_batch_is_sent_again():
    # Batches of 2: [0, 1] goes through, [2] is dropped once, then sent again.
    transport = Transport(None, "drop")
    store = store_on(transport, batch_size=2)
    assert store.upsert("c", points(3)) == 3
    assert upserts(transport) == 3


def test_a_later_batch_dropped_twice_reports_the_points_written_before_it():
    # Batches of 2: [0, 1] goes through, [2, 3] is dropped on both tries; [4] is never sent.
    transport = Transport(None, "drop", "drop")
    store = store_on(transport, batch_size=2)
    with pytest.raises(ResponseHandlingException) as caught:
        store.upsert("c", points(5))
    assert caught.value.points_written == 2
    assert upserts(transport) == 3


@pytest.mark.parametrize("script", [["drop", STRICT], [None, "drop", STRICT]], ids=["count", "delete"])
def test_a_missing_index_after_a_retried_drop_is_still_a_missing_index_error(script):
    from rag_engine.store import MissingIndexError

    transport = Transport(*script)
    store = store_on(transport)
    with pytest.raises(MissingIndexError):
        store.delete_other_points("c", "d", [0])


@pytest.mark.parametrize(
    "outcome",
    [500, 503, httpx.ReadTimeout("timed out"), httpx.ConnectError("refused")],
    ids=["http-500", "http-503", "read-timeout", "connect-error"],
)
def test_any_other_error_is_not_retried(outcome):
    transport = Transport(outcome)
    store = store_on(transport)
    with pytest.raises(Exception) as caught:  # each outcome raises its own type
        store.upsert("c", points(3))
    assert caught.value.points_written == 0
    assert upserts(transport) == 1
    if isinstance(outcome, int):
        assert isinstance(caught.value, UnexpectedResponse)


def test_an_auth_refusal_on_the_retry_is_still_a_qdrant_auth_error():
    transport = Transport("drop", 401)
    store = store_on(transport)
    with pytest.raises(QdrantAuthError):
        store.upsert("c", points(3))
    assert upserts(transport) == 2


def test_no_retry_when_the_setting_is_zero():
    transport = Transport("drop")
    store = store_on(transport, qdrant_write_retries=0)
    with pytest.raises(ResponseHandlingException):
        store.upsert("c", points(3))
    assert upserts(transport) == 1


def test_more_retries_when_the_setting_says_so():
    transport = Transport("drop", "drop")
    store = store_on(transport, qdrant_write_retries=2)
    assert store.upsert("c", points(3)) == 3
    assert upserts(transport) == 3


def test_a_bare_remote_protocol_error_is_retried_too():
    # Some qdrant-client paths may let the httpx error through unwrapped.
    class Client:
        def __init__(self):
            self.calls = 0

        def upsert(self, collection_name, points, wait=None):
            self.calls += 1
            if self.calls == 1:
                raise httpx.RemoteProtocolError(DROPPED)

    client = Client()
    assert QdrantStore(client=client, settings=Settings()).upsert("c", points(2)) == 2
    assert client.calls == 2


# ---------------------------------------------------------------------------
# the other writes of a load: delete_other_points, set_payload
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("script", "counts", "deletes"),
    [(["drop"], 2, 1), ([None, "drop"], 1, 2)],
    ids=["count", "delete"],
)
def test_delete_other_points_survives_one_dropped_connection(script, counts, deletes):
    transport = Transport(*script)
    store = store_on(transport)
    assert store.delete_other_points("c", "d", [0, 1]) == 2
    paths = [path for _, path in transport.requests]
    assert sum(p.endswith("/points/count") for p in paths) == counts
    assert sum(p.endswith("/points/delete") for p in paths) == deletes


def test_delete_other_points_dropped_twice_fails():
    transport = Transport("drop", "drop")
    store = store_on(transport)
    with pytest.raises(ResponseHandlingException):
        store.delete_other_points("c", "d", [0])
    assert len(transport.requests) == 2


@pytest.mark.parametrize("script", [["drop"], [None, "drop"]], ids=["count", "set_payload"])
def test_set_payload_survives_one_dropped_connection(script):
    transport = Transport(*script)
    store = store_on(transport)
    assert store.set_payload("c", "d", {"title": "T"}) == 2
    assert len(transport.requests) == 3


# ---------------------------------------------------------------------------
# the reads: search, existing_doc_ids, count, the look at a collection
# ---------------------------------------------------------------------------
READS = {
    "query_points": (lambda store: store.query("c", [0.1, 0.2], limit=3), []),
    "scroll": (lambda store: store.existing_doc_ids("c", ["d"]), set()),
    "count": (lambda store: store.count("c"), 2),
    "get_collection": (lambda store: store.has_date_intervals("c"), False),
}


@pytest.mark.parametrize("read", READS)
def test_a_read_whose_connection_is_dropped_once_is_sent_again(read, caplog):
    call, answer = READS[read]
    transport = Transport("drop")
    with caplog.at_level(logging.WARNING, logger="rag_engine.store"):
        assert call(store_on(transport)) == answer
    assert len(transport.requests) == 2
    assert f"Qdrant {read} on 'c'" in caplog.text
    assert "retry 1 of 1" in caplog.text


@pytest.mark.parametrize("script", [["drop"], [None, "drop"]], ids=["exists", "get"])
def test_a_collection_check_survives_one_dropped_connection(script):
    transport = Transport(*script)
    store_on(transport).check_collection("c", 2)
    assert len(transport.requests) == 3


@pytest.mark.parametrize("read", READS)
def test_a_read_dropped_twice_fails(read):
    transport = Transport("drop", "drop")
    with pytest.raises(ResponseHandlingException) as caught:
        READS[read][0](store_on(transport))
    assert isinstance(caught.value.source, httpx.RemoteProtocolError)
    assert len(transport.requests) == 2  # one retry, no more


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize(
    "outcome",
    [500, 503, httpx.ReadTimeout("timed out"), httpx.ConnectError("refused"), httpx.ReadError("reset")],
    ids=["http-500", "http-503", "read-timeout", "connect-error", "read-error"],
)
def test_a_read_is_not_retried_on_any_other_error(read, outcome):
    transport = Transport(outcome)
    with pytest.raises((UnexpectedResponse, ResponseHandlingException)):
        READS[read][0](store_on(transport))
    assert len(transport.requests) == 1


@pytest.mark.parametrize("read", READS)
def test_an_auth_refusal_on_the_retry_of_a_read_is_a_qdrant_auth_error(read):
    transport = Transport("drop", 401)
    with pytest.raises(QdrantAuthError):
        READS[read][0](store_on(transport))
    assert len(transport.requests) == 2


@pytest.mark.parametrize("read", READS)
def test_no_retry_of_a_read_when_the_setting_is_zero(read):
    transport = Transport("drop")
    with pytest.raises(ResponseHandlingException):
        READS[read][0](store_on(transport, qdrant_write_retries=0))
    assert len(transport.requests) == 1


# ---------------------------------------------------------------------------
# idle connections expire before Qdrant's 5 s
# ---------------------------------------------------------------------------
@pytest.fixture
def built(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(store_mod, "QdrantClient", recorder)
    return calls


def test_the_client_pool_drops_idle_connections_after_four_seconds_by_default(built):
    QdrantStore("qdrant.example", 6333, settings=Settings())
    limits = built[0]["limits"]
    assert isinstance(limits, httpx.Limits)
    assert limits.keepalive_expiry == 4.0 == Settings.qdrant_keepalive_expiry
    # httpx's other defaults are kept.
    default = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    assert (limits.max_connections, limits.max_keepalive_connections) == (
        default.max_connections,
        default.max_keepalive_connections,
    )


def test_the_idle_expiry_comes_from_the_settings_and_the_environment(built, monkeypatch):
    QdrantStore("qdrant.example", 6333, settings=Settings(qdrant_keepalive_expiry=2.5))
    QdrantStore.from_url("http://qdrant.example", settings=Settings(qdrant_keepalive_expiry=1))
    monkeypatch.setenv("RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY", "3")
    QdrantStore("qdrant.example", 6333)
    assert [call["limits"].keepalive_expiry for call in built] == [2.5, 1, 3]


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_a_local_host_keeps_qdrant_clients_own_pool(built, host):
    # qdrant-client turns keep-alive off for these hosts when it is given no limits: no race there.
    QdrantStore(host, 6333, settings=Settings())
    assert "limits" not in built[0]


def test_the_real_client_is_built_with_the_idle_expiry(monkeypatch):
    # No server: the client's look at the server version (qdrant-client 1.12+) is turned off.
    monkeypatch.setattr(QdrantRemote, "_check_compatibility", staticmethod(lambda *args: None), raising=False)
    store = QdrantStore("qdrant.example", 1, settings=Settings(qdrant_keepalive_expiry=3.5))
    try:
        assert store.client._client._rest_args["limits"].keepalive_expiry == 3.5
    finally:
        store.client.close()


# ---------------------------------------------------------------------------
# the two settings
# ---------------------------------------------------------------------------
def test_the_defaults():
    settings = Settings.from_env({})
    assert (settings.qdrant_write_retries, settings.qdrant_keepalive_expiry) == (1, 4.0)


def test_both_are_read_from_the_environment():
    settings = Settings.from_env(
        {"RAG_ENGINE_QDRANT_WRITE_RETRIES": " 0 ", "RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY": " 2.5 "}
    )
    assert (settings.qdrant_write_retries, settings.qdrant_keepalive_expiry) == (0, 2.5)


@pytest.mark.parametrize("raw", ["-1", "1.5", "x"])
def test_a_bad_retry_count_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_WRITE_RETRIES"):
        Settings.from_env({"RAG_ENGINE_QDRANT_WRITE_RETRIES": raw})


@pytest.mark.parametrize("value", [True, 1.0, "1", -1])
def test_a_bad_retry_count_is_refused_on_direct_construction(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_WRITE_RETRIES"):
        Settings(qdrant_write_retries=value)


@pytest.mark.parametrize("raw", ["-1", "nan", "inf", "x"])
def test_a_bad_idle_expiry_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY"):
        Settings.from_env({"RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY": raw})


@pytest.mark.parametrize("value", [True, "4", -0.5, float("nan")])
def test_a_bad_idle_expiry_is_refused_on_direct_construction(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY"):
        Settings(qdrant_keepalive_expiry=value)


def test_zero_idle_expiry_is_accepted():
    # httpx then never reuses an idle connection.
    assert Settings(qdrant_keepalive_expiry=0).qdrant_keepalive_expiry == 0
