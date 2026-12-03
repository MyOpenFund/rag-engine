"""A spool loaded into a hybrid collection of the real Qdrant given by RAG_ENGINE_IT_QDRANT_URL."""

from __future__ import annotations

import os
import uuid

import numpy as np
import pytest
from qdrant_client import models

from rag_engine.sections import SectionPoints
from rag_engine.spool import load_spool, write_spool
from rag_engine.store import CollectionLayout, QdrantStore

QDRANT_URL = os.environ.get("RAG_ENGINE_IT_QDRANT_URL", "").strip()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDRANT_URL, reason="RAG_ENGINE_IT_QDRANT_URL is not set"),
]

DIM = 4


def test_spool_loads_into_hybrid_collection(tmp_path):
    api_key = os.environ.get("RAG_ENGINE_IT_QDRANT_API_KEY", "").strip() or None
    store = QdrantStore.from_url(QDRANT_URL, api_key)
    name = f"it-spool-{uuid.uuid4().hex[:10]}"
    layout = CollectionLayout()
    dense = np.eye(3, DIM, dtype=np.float32)
    points = SectionPoints(
        ids=[11, 12, 13],
        dense=dense,
        sparse=[
            models.SparseVector(indices=[1, 5], values=[1.0, 1.0]),
            models.SparseVector(indices=[2], values=[1.0]),
            models.SparseVector(indices=[9], values=[1.0]),
        ],
        payloads=[{"doc_id": "d", "text": "a"}, {"doc_id": "d", "text": "b"}, {"doc_id": "d", "text": "c"}],
        coverage={},
    )
    try:
        store.ensure_collection(name, DIM, layout=layout)
        write_spool(tmp_path / "s.npz", points, doc_id="d", model="m", model_revision="r", chunking="v2")
        assert load_spool(tmp_path / "s.npz", store=store, collection=name, layout=layout) == 3
        dense_hits = store.client.query_points(
            name, query=dense[1].tolist(), using="dense", limit=3, with_payload=True
        ).points
        assert dense_hits[0].id == 12 and dense_hits[0].payload == {"doc_id": "d", "text": "b"}
        sparse_hits = store.client.query_points(
            name, query=models.SparseVector(indices=[9], values=[1.0]), using="bm25", limit=3
        ).points
        assert [p.id for p in sparse_hits] == [13]
        assert dense_hits[0].score == pytest.approx(1.0, abs=1e-3)
        assert sparse_hits[0].score > 0
    finally:
        store.client.delete_collection(name)
        store.client.close()


def _section_points(doc_id, ids):
    n = len(ids)
    return SectionPoints(
        ids=list(ids),
        dense=np.eye(n, DIM, dtype=np.float32) + 0.1,
        sparse=[models.SparseVector(indices=[i + 1], values=[1.0]) for i in range(n)],
        payloads=[{"doc_id": doc_id, "text": f"chunk {i}", "chunk_number": i} for i in range(n)],
        coverage={},
    )


def test_reload_of_a_shorter_spool_rewrites_the_document_in_place(tmp_path):
    """5 chunks, then the same filing re-embedded as 3: 3 points left, the other document intact."""
    api_key = os.environ.get("RAG_ENGINE_IT_QDRANT_API_KEY", "").strip() or None
    store = QdrantStore.from_url(QDRANT_URL, api_key)
    name = f"it-spool-{uuid.uuid4().hex[:10]}"
    layout = CollectionLayout()
    spool = {"model": "m", "model_revision": "r", "chunking": "v2"}

    def ids_of(doc_id):
        selector = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        )
        return sorted(p.id for p in store.client.scroll(name, scroll_filter=selector, limit=50)[0])

    try:
        store.ensure_collection(name, DIM, layout=layout)
        store.ensure_payload_indexes(name, [("doc_id", "keyword")])
        write_spool(tmp_path / "other.npz", _section_points("other", [70, 71]), doc_id="other", **spool)
        write_spool(tmp_path / "five.npz", _section_points("d", [1, 2, 3, 4, 5]), doc_id="d", **spool)
        write_spool(tmp_path / "three.npz", _section_points("d", [1, 2, 3]), doc_id="d", **spool)
        load_spool(tmp_path / "other.npz", store=store, collection=name, layout=layout)
        assert load_spool(tmp_path / "five.npz", store=store, collection=name, layout=layout) == 5
        assert ids_of("d") == [1, 2, 3, 4, 5]
        assert load_spool(tmp_path / "three.npz", store=store, collection=name, layout=layout) == 3
        assert ids_of("d") == [1, 2, 3]
        assert ids_of("other") == [70, 71]
        assert store.count(name) == 5
        assert load_spool(tmp_path / "three.npz", store=store, collection=name, layout=layout) == 3
        assert store.count(name) == 5
    finally:
        store.client.delete_collection(name)
        store.client.close()
