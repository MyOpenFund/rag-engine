"""Hybrid search (dense + BM25, client-side RRF) on qdrant-client's local mode."""

from __future__ import annotations

import datetime
import zlib

import pytest
from qdrant_client import models

from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.local import _fuse
from rag_engine.search import Hit, SearchError, SearchFilters, _rrf_fuse, search
from rag_engine.store import CollectionLayout, QdrantStore

SPEC = ModelSpec(name="fake", dim=8, passage_prefix="passage: ", query_prefix="query: ")
LAYOUT = CollectionLayout()
COLLECTION = "hy"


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
    from rag_engine.local import _Row

    rows = [_Row(doc_id="d", chunk_id=i, text="t", context=None, payload={}) for i in (3, 7, 5)]
    assert [(h.point_id, h.score) for h in _fuse(dense, rows, 60)] == ranked


def _hit(i):
    return Hit(
        text="x", score=0.0, doc_id=None, title=None, date=None, source_code=None, doc_type=None,
        language=None, page=None, chunk_number=None, corpus=None, point_id=i, payload={},
    )  # fmt: skip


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
