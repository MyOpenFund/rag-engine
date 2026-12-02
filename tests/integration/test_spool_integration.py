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
        payloads=[{"text": "a"}, {"text": "b"}, {"text": "c"}],
        coverage={},
    )
    try:
        store.ensure_collection(name, DIM, layout=layout)
        write_spool(tmp_path / "s.npz", points, doc_id="d", model="m", model_revision="r", chunking="v2")
        assert load_spool(tmp_path / "s.npz", store=store, collection=name, layout=layout) == 3
        dense_hits = store.client.query_points(
            name, query=dense[1].tolist(), using="dense", limit=3, with_payload=True
        ).points
        assert dense_hits[0].id == 12 and dense_hits[0].payload == {"text": "b"}
        sparse_hits = store.client.query_points(
            name, query=models.SparseVector(indices=[9], values=[1.0]), using="bm25", limit=3
        ).points
        assert [p.id for p in sparse_hits] == [13]
        print("dense top:", [(p.id, round(p.score, 3)) for p in dense_hits])
        print("sparse top:", [(p.id, round(p.score, 3)) for p in sparse_hits])
    finally:
        store.client.delete_collection(name)
        store.client.close()
