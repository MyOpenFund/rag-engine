"""Hybrid search (dense + BM25, client-side RRF) on qdrant-client's local mode."""

from __future__ import annotations

import datetime
import zlib

import pytest
from qdrant_client import models

from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.local import _fuse, _Row
from rag_engine.search import Hit, SearchError, SearchFilters, _rrf_fuse, search
from rag_engine.store import CollectionLayout, QdrantStore

SPEC = ModelSpec(name="fake", dim=8, passage_prefix="passage: ", query_prefix="query: ")
LAYOUT = CollectionLayout()
COLLECTION = "hy"


def _hit(i):
    return Hit(
        text="x", score=0.0, doc_id=None, title=None, date=None, source_code=None, doc_type=None,
        language=None, page=None, chunk_number=None, corpus=None, point_id=i, payload={},
    )  # fmt: skip


class WordEncoder:
    """One sparse index per distinct word (crc32), every weight 1.0: no model."""

    def __init__(self):
        self.queries: list[str] = []

    @staticmethod
    def _vec(text):
        words = sorted({zlib.crc32(w.encode()) % 100_000 for w in text.lower().split()})
        return models.SparseVector(indices=words, values=[1.0] * len(words))

    def encode_passages(self, texts):
        return [self._vec(t) for t in texts]

    def encode_query(self, text):
        self.queries.append(text)
        return self._vec(text)


@pytest.fixture
def embedder():
    return FakeEmbedder(SPEC)


@pytest.fixture
def store(tmp_path):
    s = QdrantStore.local(tmp_path / "q")
    yield s
    s.client.close()


def _load(store, embedder, rows):
    """rows: (id, text, dense_text, payload): the dense vector is that of ``dense_text``."""
    store.ensure_collection(COLLECTION, embedder.dim, layout=LAYOUT)
    encoder = WordEncoder()
    points = []
    for pid, text, dense_text, payload in rows:
        points.append(
            models.PointStruct(
                id=pid,
                vector={
                    LAYOUT.dense: embedder.encode_passage([dense_text])[0].tolist(),
                    LAYOUT.sparse: encoder.encode_passages([text])[0],
                },
                payload={"text": text, "doc_id": f"d{pid}", **payload},
            )
        )
    store.upsert(COLLECTION, points)


ROWS = [
    # dense-only: its vector is the query's, its words share nothing with the query
    (1, "alpha beta", "the question", {"date": "2020-01-01", "source_code": "A"}),
    # lexical-only: the word of the query, a vector far from it
    (2, "capex guidance", "unrelated one", {"date": "2021-01-01", "source_code": "B"}),
    (3, "gamma delta", "unrelated two", {"date": "2022-01-01", "source_code": "A"}),
    # both: the vector of the query and its word
    (4, "capex rose", "the question", {"date": "2023-01-01", "source_code": "B"}),
]


class QueryEmbedder:
    """Embeds the query exactly as the passages ``the question`` (same vector)."""

    def __init__(self, inner):
        self._inner = inner
        self.dim = inner.dim

    def encode_query(self, text):
        return self._inner.encode_passage(["the question"])[0]


def test_hybrid_matches_localindex_fusion():
    dense = [_hit(i) for i in (5, 3, 9)]
    ranked = _rrf_fuse([[h.point_id for h in dense], [3, 7, 5]], 60)
    expected = {5: 1 / 61 + 1 / 63, 3: 1 / 62 + 1 / 61, 9: 1 / 63, 7: 1 / 62}
    assert dict(ranked) == pytest.approx(expected)
    assert [i for i, _ in ranked] == [3, 5, 7, 9]  # 3 > 5 (higher sum), then ties
    # LocalIndex fuses through the same function
    rows = [_Row(doc_id="d", chunk_id=i, text="t", context=None, payload={}) for i in (3, 7, 5)]
    assert [(h.point_id, h.score) for h in _fuse(dense, rows, 60)] == ranked


def test_ties_keep_dense_order_then_sparse_order():
    assert [i for i, _ in _rrf_fuse([[1, 2], [3, 4]], 60)] == [1, 3, 2, 4]


def test_hybrid_ranks_lexical_match_over_dense_miss(store, embedder):
    _load(store, embedder, ROWS)
    emb = QueryEmbedder(embedder)
    kw = {"collection": COLLECTION, "store": store, "embedder": emb, "layout": LAYOUT, "limit": 4}
    dense = search("capex", mode="dense", **kw)
    assert dense[0].point_id in (1, 4)
    hybrid = search("capex", mode="hybrid", sparse=WordEncoder(), **kw)
    ids = [h.point_id for h in hybrid]
    assert ids[0] == 4  # both lists
    assert ids.index(2) < ids.index(3)  # lexical-only beats a chunk neither list likes best
    assert hybrid[0].score == pytest.approx(1 / 61 + 1 / 61)
    assert hybrid[0].score > hybrid[1].score


def test_query_without_bm25_terms_returns_dense_order(store, embedder):
    _load(store, embedder, ROWS)
    emb = QueryEmbedder(embedder)
    encoder = WordEncoder()
    encoder.encode_query = lambda text: models.SparseVector(indices=[], values=[])
    kw = {"collection": COLLECTION, "store": store, "embedder": emb, "layout": LAYOUT, "limit": 4}
    requests = []
    real = store.query
    store.query = lambda *a, **k: requests.append(k.get("using")) or real(*a, **k)
    hybrid = search("capex", mode="hybrid", sparse=encoder, **kw)
    assert requests == ["dense"]  # no BM25 request
    dense = search("capex", mode="dense", **kw)
    assert [h.point_id for h in hybrid] == [h.point_id for h in dense]


def test_filters_apply_to_both_sides(store, embedder):
    _load(store, embedder, ROWS)
    emb = QueryEmbedder(embedder)
    kw = {
        "collection": COLLECTION,
        "store": store,
        "embedder": emb,
        "layout": LAYOUT,
        "limit": 4,
        "mode": "hybrid",
    }
    only_a = search("capex", filters=SearchFilters(source_codes=["A"]), sparse=WordEncoder(), **kw)
    assert {h.point_id for h in only_a} == {1, 3}
    dated = search(
        "capex",
        filters=SearchFilters(date_from=datetime.date(2021, 1, 1), date_to=datetime.date(2021, 12, 31)),
        sparse=WordEncoder(),
        **kw,
    )
    assert [h.point_id for h in dated] == [2]


def test_limit_cuts_the_fused_list(store, embedder):
    _load(store, embedder, ROWS)
    hits = search(
        "capex", collection=COLLECTION, store=store, embedder=QueryEmbedder(embedder), layout=LAYOUT,
        mode="hybrid", sparse=WordEncoder(), limit=2, candidates=4,
    )  # fmt: skip
    assert len(hits) == 2


@pytest.mark.parametrize(
    "extra",
    [
        {"layout": None, "sparse": WordEncoder()},
        {"layout": CollectionLayout(sparse=None), "sparse": WordEncoder()},
        {"layout": LAYOUT, "sparse": None},
    ],
)
def test_hybrid_needs_sparse(store, embedder, extra):
    with pytest.raises(ValueError, match="hybrid"):
        search("capex", collection=COLLECTION, store=store, embedder=embedder, mode="hybrid", **extra)


def test_bad_mode_and_counts(store, embedder):
    base = {"collection": COLLECTION, "store": store, "embedder": embedder}
    with pytest.raises(SearchError, match="mode"):
        search("capex", mode="sparse", **base)
    with pytest.raises(SearchError, match="candidates"):
        search("capex", candidates=0, **base)
    with pytest.raises(SearchError, match="rrf_k"):
        search("capex", rrf_k=True, **base)


def test_single_layout_search_unchanged(store, embedder):
    store.ensure_collection("single", embedder.dim)
    store.upsert(
        "single",
        [
            models.PointStruct(id=i, vector=embedder.encode_passage([t])[0].tolist(), payload={"text": t})
            for i, t in enumerate(["a b", "c d", "e f"], start=1)
        ],
    )
    calls = []
    real = store.client.query_points
    store.client.query_points = lambda **kw: calls.append(kw) or real(**kw)
    hits = search("a b", collection="single", store=store, embedder=embedder, limit=3)
    assert "using" not in calls[0] and isinstance(calls[0]["query"], list)
    assert len(hits) == 3 and hits == sorted(hits, key=lambda h: -h.score)
    assert "dense_rank" not in hits[0].to_dict()


def test_sparse_only_hit_carries_its_payload_and_text(store, embedder):
    _load(store, embedder, ROWS)
    hits = search(
        "capex", collection=COLLECTION, store=store, embedder=QueryEmbedder(embedder), layout=LAYOUT,
        mode="hybrid", sparse=WordEncoder(), limit=4, candidates=2,
    )  # fmt: skip
    (lexical_only,) = [h for h in hits if h.point_id == 2]  # not among the 2 dense candidates
    assert lexical_only.text == "capex guidance"
    assert (
        lexical_only.doc_id == "d2" and lexical_only.source_code == "B" and lexical_only.date == "2021-01-01"
    )
    assert lexical_only.payload["text"] == "capex guidance"


def test_a_hit_of_both_lists_appears_once(store, embedder):
    _load(store, embedder, ROWS)
    hits = search(
        "capex", collection=COLLECTION, store=store, embedder=QueryEmbedder(embedder), layout=LAYOUT,
        mode="hybrid", sparse=WordEncoder(), limit=10,
    )  # fmt: skip
    ids = [h.point_id for h in hits]
    assert len(ids) == len(set(ids)) == 4


def test_both_requests_get_the_same_filter(store, embedder):
    _load(store, embedder, ROWS)
    seen = []
    real = store.query
    store.query = lambda *a, **k: seen.append((k["using"], k["query_filter"], k["limit"])) or real(*a, **k)
    filters = SearchFilters(source_codes=["A"], date_from=datetime.date(2020, 1, 1))
    search(
        "capex", collection=COLLECTION, store=store, embedder=QueryEmbedder(embedder), layout=LAYOUT,
        mode="hybrid", sparse=WordEncoder(), filters=filters, limit=3, candidates=7,
    )  # fmt: skip
    assert [u for u, _, _ in seen] == ["dense", "bm25"]
    assert seen[0][1] is not None and seen[0][1] == seen[1][1]
    assert [n for _, _, n in seen] == [7, 7]


def test_dense_mode_with_a_layout_uses_the_dense_vector(store, embedder):
    _load(store, embedder, ROWS)
    seen = []
    real = store.query
    store.query = lambda *a, **k: seen.append(k["using"]) or real(*a, **k)
    hits = search(
        "capex", collection=COLLECTION, store=store, embedder=QueryEmbedder(embedder), layout=LAYOUT, limit=2
    )
    assert seen == [LAYOUT.dense] and len(hits) == 2
    assert hits[0].score == pytest.approx(1.0)  # cosine, not RRF


def test_the_sparse_query_is_encoded_before_any_request(store, embedder):
    class Broken(WordEncoder):
        def encode_query(self, text):
            raise RuntimeError("encoder down")

    store.query = lambda *a, **k: pytest.fail("a request was sent")
    store.uses_date_intervals = lambda *a, **k: pytest.fail("the collection was read")
    with pytest.raises(RuntimeError, match="encoder down"):
        search(
            "capex", collection=COLLECTION, store=store, embedder=embedder, layout=LAYOUT, mode="hybrid",
            sparse=Broken(), filters=SearchFilters(date_from=datetime.date(2020, 1, 1)),
        )  # fmt: skip


@pytest.mark.parametrize(("form", "expected"), [("NFKD", "NFKD"), ("NFKC", "NFKC"), (None, "NFKD")])
def test_the_bm25_query_follows_query_form(store, embedder, form, expected):
    import unicodedata

    _load(store, embedder, ROWS)
    encoder = WordEncoder()
    kw = {"collection": COLLECTION, "store": store, "embedder": embedder, "layout": LAYOUT, "limit": 4}
    if form is not None:
        kw["query_form"] = form
    search("société 영업이익", mode="hybrid", sparse=encoder, **kw)
    assert encoder.queries == [unicodedata.normalize(expected, "société 영업이익")]
