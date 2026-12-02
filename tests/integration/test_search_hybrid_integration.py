"""Hybrid search against the real Qdrant given by RAG_ENGINE_IT_QDRANT_URL."""

from __future__ import annotations

import os
import uuid

import pytest
from qdrant_client import models

from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.search import SearchFilters, search
from rag_engine.store import CollectionLayout, QdrantStore

QDRANT_URL = os.environ.get("RAG_ENGINE_IT_QDRANT_URL", "").strip()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDRANT_URL, reason="RAG_ENGINE_IT_QDRANT_URL is not set"),
]

SPEC = ModelSpec(name="fake", dim=8, passage_prefix="", query_prefix="")
LAYOUT = CollectionLayout()
WORDS = {"capex": 11, "guidance": 12, "alpha": 13, "beta": 14, "rose": 15}


class Encoder:
    @staticmethod
    def _vec(text):
        idx = sorted({WORDS[w] for w in text.lower().split() if w in WORDS})
        return models.SparseVector(indices=idx, values=[1.0] * len(idx))

    def encode_passages(self, texts):
        return [self._vec(t) for t in texts]

    def encode_query(self, text):
        return self._vec(text)


class Fixed:
    """A query embedder that answers the vector of the passage ``the question``."""

    def __init__(self, inner):
        self.inner = inner

    def encode_query(self, text):
        return self.inner.encode_passage(["the question"])[0]


@pytest.fixture
def store_and_name():
    api_key = os.environ.get("RAG_ENGINE_IT_QDRANT_API_KEY", "").strip() or None
    s = QdrantStore.from_url(QDRANT_URL, api_key)
    name = f"it-hybrid-{uuid.uuid4().hex[:10]}"
    yield s, name
    s.client.delete_collection(name)
    s.client.close()


def test_hybrid_ranks_lexical_match_above_dense_miss(store_and_name):
    store, name = store_and_name
    embedder = FakeEmbedder(SPEC)
    store.ensure_collection(name, SPEC.dim, layout=LAYOUT)
    encoder = Encoder()
    rows = [
        (1, "alpha beta", "the question", "A"),  # dense-only
        (2, "capex guidance", "unrelated one", "B"),  # lexical-only
        (3, "beta alpha", "unrelated two", "A"),  # neither
        (4, "capex rose", "the question", "B"),  # both
    ]
    # No ties at the top of either list, or RRF order would follow the server's tie order:
    # point 4 holds "capex" with weight 2, so it is first in BM25, ahead of point 2.
    sparse = {pid: encoder.encode_passages([text])[0] for pid, text, _, _ in rows}
    sparse[4] = models.SparseVector(
        indices=sparse[4].indices, values=[2.0 if i == WORDS["capex"] else 1.0 for i in sparse[4].indices]
    )
    store.upsert(
        name,
        [
            models.PointStruct(
                id=pid,
                vector={
                    "dense": embedder.encode_passage([dense])[0].tolist(),
                    "bm25": sparse[pid],
                },
                payload={"text": text, "doc_id": f"d{pid}", "source_code": code},
            )
            for pid, text, dense, code in rows
        ],
    )
    kw = {"collection": name, "store": store, "embedder": Fixed(embedder), "layout": LAYOUT, "limit": 4}
    hybrid = search("capex", mode="hybrid", sparse=encoder, **kw)
    ids = [h.point_id for h in hybrid]
    assert ids[0] == 4
    assert ids.index(2) < ids.index(3)  # a lexical-only match beats a dense miss
    dense = search("capex", mode="dense", **kw)
    assert {h.point_id for h in dense[:2]} == {1, 4}
    assert 2 not in [h.point_id for h in dense[:2]]
    only_a = search("capex", mode="hybrid", sparse=encoder, filters=SearchFilters(source_codes=["A"]), **kw)
    assert {h.point_id for h in only_a} == {1, 3}
