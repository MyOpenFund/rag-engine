"""The hybrid named-vector layout of a collection (local in-process Qdrant)."""

from __future__ import annotations

import pytest
from qdrant_client import models

from rag_engine.store import COMPANY_INDEXES, CollectionLayout, CollectionMismatchError, QdrantStore

DIM = 8


@pytest.fixture
def store(tmp_path):
    s = QdrantStore.local(tmp_path / "q")
    yield s
    s.client.close()


def _info(store, name):
    return store.client.get_collection(name)


def test_single_layout_unchanged(store, monkeypatch):
    calls = []
    real = store.client.create_collection

    def spy(**kwargs):
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(store.client, "create_collection", spy)
    store.ensure_collection("single", DIM)
    assert calls == [
        {
            "collection_name": "single",
            "vectors_config": models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        }
    ]
    store.check_collection("single", DIM)
    store.check_collection("single", DIM, layout=None)


def test_layout_defaults_and_validation():
    layout = CollectionLayout()
    assert (layout.dense, layout.sparse) == ("dense", "bm25")
    assert (layout.quantization, layout.quantization_always_ram) == ("int8", False)
    assert (layout.vectors_on_disk, layout.payload_on_disk) == (True, True)
    assert (layout.hnsw_on_disk, layout.payload_indexes_on_disk, layout.tenant_field) == (True, True, None)
    assert CollectionLayout(quantization=None).quantization is None
    for field in ("", 3):
        with pytest.raises(ValueError, match="tenant_field"):
            CollectionLayout(tenant_field=field)
    with pytest.raises(ValueError, match="int8"):
        CollectionLayout(quantization="int4")
    with pytest.raises(ValueError):
        CollectionLayout(dense="x", sparse="x")


def test_hybrid_layout_created_and_checked(store):
    layout = CollectionLayout()
    store.ensure_collection("hy", DIM, layout=layout)
    store.check_collection("hy", DIM, layout=layout)
    store.ensure_collection("hy", DIM, layout=layout)  # idempotent
    params = _info(store, "hy").config.params
    assert set(params.vectors) == {"dense"}
    dense = params.vectors["dense"]
    assert (dense.size, dense.distance, dense.on_disk) == (DIM, models.Distance.COSINE, True)
    assert set(params.sparse_vectors) == {"bm25"}
    assert params.sparse_vectors["bm25"].modifier == models.Modifier.IDF


def test_hybrid_layout_sends_quantisation_and_on_disk_payload(store, monkeypatch):
    # The local mode keeps neither quantisation nor on_disk_payload, so pin what is sent.
    calls = []
    monkeypatch.setattr(store.client, "create_collection", lambda **kw: calls.append(kw))
    monkeypatch.setattr(store, "_read_collection", lambda name: None)
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    store.ensure_collection(
        "off",
        DIM,
        layout=CollectionLayout(payload_on_disk=False, quantization_always_ram=True, hnsw_on_disk=False),
    )
    store.ensure_collection("none", DIM, layout=CollectionLayout(quantization=None))
    assert calls[0]["sparse_vectors_config"] == {
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=True)
        )
    }
    assert calls[0]["on_disk_payload"] is True
    assert calls[0]["quantization_config"] == models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=False)
    )
    assert calls[0]["hnsw_config"] == models.HnswConfigDiff(on_disk=True)
    assert calls[1]["on_disk_payload"] is False
    assert calls[1]["quantization_config"].scalar.always_ram is True
    assert calls[1]["hnsw_config"] == models.HnswConfigDiff(on_disk=False)
    assert "quantization_config" not in calls[2]


def test_hybrid_layout_without_quantisation_or_sparse(store):
    layout = CollectionLayout(sparse=None, quantization=None, vectors_on_disk=False, payload_on_disk=False)
    store.ensure_collection("dn", DIM, layout=layout)
    store.check_collection("dn", DIM, layout=layout)
    info = _info(store, "dn")
    assert info.config.quantization_config is None
    assert not info.config.params.sparse_vectors
    with pytest.raises(CollectionMismatchError, match="bm25"):
        store.check_collection("dn", DIM, layout=CollectionLayout())


def test_hybrid_check_refuses_single_collection(store):
    store.ensure_collection("single", DIM)
    with pytest.raises(CollectionMismatchError, match="single"):
        store.check_collection("single", DIM, layout=CollectionLayout())
    with pytest.raises(CollectionMismatchError):
        store.ensure_collection("single", DIM, layout=CollectionLayout())


def test_single_check_refuses_hybrid_collection(store):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    with pytest.raises(CollectionMismatchError, match="named"):
        store.check_collection("hy", DIM)
    with pytest.raises(CollectionMismatchError):
        store.ensure_collection("hy", DIM)


def test_hybrid_check_names_what_differs(store):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    with pytest.raises(CollectionMismatchError, match="16"):
        store.check_collection("hy", 16, layout=CollectionLayout())
    with pytest.raises(CollectionMismatchError, match="'vec'"):
        store.check_collection("hy", DIM, layout=CollectionLayout(dense="vec"))
    store.client.create_collection(
        "dot", vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.DOT)}
    )
    with pytest.raises(CollectionMismatchError, match="(?i)dot"):
        store.check_collection("dot", DIM, layout=CollectionLayout(sparse=None))
    store.client.create_collection(
        "nosparse", vectors_config={"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE)}
    )
    with pytest.raises(CollectionMismatchError, match="bm25"):
        store.check_collection("nosparse", DIM, layout=CollectionLayout())


def test_upsert_named_vectors_roundtrip(store):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    point = models.PointStruct(
        id=1,
        vector={
            "dense": [0.1] * DIM,
            "bm25": models.SparseVector(indices=[3, 7], values=[1.0, 2.0]),
        },
        payload={"text": "hello"},
    )
    assert store.upsert("hy", [point]) == 1
    assert store.count("hy") == 1
    got = store.client.retrieve("hy", ids=[1], with_vectors=True)[0]
    assert got.payload == {"text": "hello"}
    assert got.vector["bm25"].indices == [3, 7]
    assert got.vector["bm25"].values == [1.0, 2.0]
    assert len(got.vector["dense"]) == DIM


def test_company_indexes_usable_with_ensure_payload_indexes(store):
    kinds = dict(COMPANY_INDEXES)
    assert {k for k, v in kinds.items() if v == "keyword"} == {
        "doc_id", "entity_value", "doc_type", "sec_form", "section", "section_kind", "language",
    }  # fmt: skip
    assert {k for k, v in kinds.items() if v == "datetime"} == {
        "date",
        "date_start",
        "date_end",
        "accepted_at",
    }
    assert {k for k, v in kinds.items() if v == "integer"} == {"year"}
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    # Local mode keeps no payload indexes, so only the first call is observable.
    assert store.ensure_payload_indexes("hy", COMPANY_INDEXES) == [f for f, _ in COMPANY_INDEXES]


def test_company_indexes_hold_what_the_engine_filters_on():
    """``doc_id`` (existing_doc_ids, set_payload, the eval gate) and ``date`` (the legacy leg of a
    date bound) are in the list: passed alone, it replaces ``PAYLOAD_INDEXES``."""
    kinds = dict(COMPANY_INDEXES)
    assert kinds["doc_id"] == "keyword" and kinds["date"] == "datetime"
    assert len(kinds) == len(COMPANY_INDEXES)


def test_check_requires_idf_modifier(store):
    store.client.create_collection(
        "noidf",
        vectors_config={
            "dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE, on_disk=True)
        },
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    with pytest.raises(CollectionMismatchError, match="(?i)no modifier.*idf"):
        store.check_collection("noidf", DIM, layout=CollectionLayout())


def test_check_dense_on_disk_both_directions(store):
    store.ensure_collection("disk", DIM, layout=CollectionLayout(vectors_on_disk=True))
    store.ensure_collection("ram", DIM, layout=CollectionLayout(vectors_on_disk=False))
    with pytest.raises(CollectionMismatchError, match="on_disk=True.*expected on_disk=False"):
        store.check_collection("disk", DIM, layout=CollectionLayout(vectors_on_disk=False))
    with pytest.raises(CollectionMismatchError, match="on_disk=False.*expected on_disk=True"):
        store.check_collection("ram", DIM, layout=CollectionLayout(vectors_on_disk=True))


def _reported(store, monkeypatch, name, *, quantization="keep", payload="keep", sparse_on_disk="keep"):
    """Make the store read ``name`` as a server would report it, with some settings changed."""
    real = store.client.get_collection(name)
    if quantization != "keep":
        real.config.quantization_config = quantization
    if payload != "keep":
        real.config.params.on_disk_payload = payload
    if sparse_on_disk != "keep":
        real.config.params.sparse_vectors["bm25"].index = models.SparseIndexParams(on_disk=sparse_on_disk)
    monkeypatch.setattr(store, "_read_collection", lambda n: real)


def _int8(always_ram=True):
    return models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=always_ram)
    )


def test_check_compares_what_the_server_reports(store, monkeypatch):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    layout = CollectionLayout()
    _reported(store, monkeypatch, "hy", quantization=_int8(), payload=True, sparse_on_disk=True)
    store.check_collection("hy", DIM, layout=layout)  # all reported and equal
    for kwargs, match in [
        ({"quantization": models.BinaryQuantization(binary=models.BinaryQuantizationConfig())},
         "scalar int8"),
        ({"payload": False}, "on_disk_payload"),
        ({"sparse_on_disk": False}, "sparse index"),
    ]:  # fmt: skip
        _reported(store, monkeypatch, "hy", **kwargs)
        with pytest.raises(CollectionMismatchError, match=match):
            store.check_collection("hy", DIM, layout=layout)
        with pytest.raises(CollectionMismatchError, match=match):
            store.ensure_collection("hy", DIM, layout=layout)
    _reported(store, monkeypatch, "hy", quantization=_int8())
    with pytest.raises(CollectionMismatchError, match="expected none"):
        store.check_collection("hy", DIM, layout=CollectionLayout(quantization=None))


@pytest.mark.parametrize("found", [True, False, None])
@pytest.mark.parametrize("wanted", [True, False])
def test_check_does_not_compare_where_the_quantised_vectors_and_the_index_live(
    store, monkeypatch, found, wanted
):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    layout = CollectionLayout(quantization_always_ram=wanted, hnsw_on_disk=wanted)
    _reported(store, monkeypatch, "hy", quantization=_int8(found), payload=True)
    store._read_collection("hy").config.hnsw_config = models.HnswConfig(
        m=16, ef_construct=100, full_scan_threshold=10000, on_disk=found
    )
    store.check_collection("hy", DIM, layout=layout)
    store.ensure_collection("hy", DIM, layout=layout)


def test_check_passes_when_the_server_reports_nothing(store):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    store.check_collection("hy", DIM, layout=CollectionLayout())


def test_absence_is_tolerated_only_in_local_mode(store):
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    # Same client, but not a store built by local(): a server reports every setting.
    strict = QdrantStore(client=store.client)
    with pytest.raises(CollectionMismatchError, match="on_disk_payload"):
        strict.check_collection("hy", DIM, layout=CollectionLayout())
    with pytest.raises(CollectionMismatchError, match="no quantisation"):
        strict.check_collection("hy", DIM, layout=CollectionLayout(payload_on_disk=False))
    strict.check_collection("hy", DIM, layout=CollectionLayout(quantization=None, payload_on_disk=False,
                                                              sparse_index_on_disk=True))  # fmt: skip
    with pytest.raises(CollectionMismatchError, match="on_disk_payload"):
        strict.check_collection("hy", DIM, layout=CollectionLayout(quantization=None))


@pytest.mark.parametrize(
    ("doc_id", "keep"), [("", [1]), (None, [1]), ("d", ["1"]), ("d", [True]), ("d", [1.5])]
)
def test_delete_other_points_refuses_bad_arguments(store, doc_id, keep):
    with pytest.raises(ValueError):
        store.delete_other_points("hy", doc_id, keep)
