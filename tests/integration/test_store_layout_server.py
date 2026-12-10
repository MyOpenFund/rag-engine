"""The hybrid layout against the real Qdrant given by RAG_ENGINE_IT_QDRANT_URL.

qdrant-client's local mode keeps no quantisation, no ``on_disk_payload`` and no payload index,
so what the layout check says of them is pinned here, on a server.
"""

from __future__ import annotations

import os
import uuid

import pytest
from qdrant_client import models

from rag_engine.store import COMPANY_INDEXES, CollectionLayout, CollectionMismatchError, QdrantStore

QDRANT_URL = os.environ.get("RAG_ENGINE_IT_QDRANT_URL", "").strip()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not QDRANT_URL, reason="RAG_ENGINE_IT_QDRANT_URL is not set"),
]

DIM = 4
LAYOUT = CollectionLayout()


@pytest.fixture
def store():
    api_key = os.environ.get("RAG_ENGINE_IT_QDRANT_API_KEY", "").strip() or None
    store = QdrantStore.from_url(QDRANT_URL, api_key)
    created: list[str] = []
    store.new_name = lambda: created.append(f"it-layout-{uuid.uuid4().hex[:10]}") or created[-1]
    yield store
    for name in created:
        store.client.delete_collection(name)
    store.client.close()


def _dense(on_disk=True):
    return {"dense": models.VectorParams(size=DIM, distance=models.Distance.COSINE, on_disk=on_disk)}


def test_create_check_and_ensure_twice(store):
    name = store.new_name()
    store.ensure_collection(name, DIM, layout=LAYOUT)
    store.check_collection(name, DIM, layout=LAYOUT)
    store.ensure_collection(name, DIM, layout=LAYOUT)
    config = store.client.get_collection(name).config
    assert config.quantization_config.scalar.type == models.ScalarType.INT8
    assert config.quantization_config.scalar.always_ram is False
    assert config.hnsw_config.on_disk is True
    assert config.params.on_disk_payload is True
    assert config.params.vectors["dense"].on_disk is True
    assert config.params.sparse_vectors["bm25"].modifier == models.Modifier.IDF
    with pytest.raises(CollectionMismatchError):
        store.check_collection(name, DIM)  # a single check of a hybrid collection


def test_company_indexes_are_idempotent(store):
    name = store.new_name()
    store.ensure_collection(name, DIM, layout=LAYOUT)
    assert store.ensure_payload_indexes(name, COMPANY_INDEXES) == [field for field, _ in COMPANY_INDEXES]
    assert store.ensure_payload_indexes(name, COMPANY_INDEXES) == []
    schema = store.client.get_collection(name).payload_schema
    assert {field: schema[field].data_type.value for field in schema} == dict(COMPANY_INDEXES)
    assert schema["doc_id"].data_type == models.PayloadSchemaType.KEYWORD
    assert schema["date"].data_type == models.PayloadSchemaType.DATETIME


def test_indexes_follow_the_layout_and_the_tenant_filters(store):
    name = store.new_name()
    layout = CollectionLayout(tenant_field="entity_value")
    store.ensure_collection(name, DIM, layout=layout)
    store.ensure_payload_indexes(name, COMPANY_INDEXES, layout=layout)
    schema = store.client.get_collection(name).payload_schema
    assert {field: schema[field].data_type.value for field in schema} == dict(COMPANY_INDEXES)
    assert all(schema[field].params.on_disk for field in schema)
    assert [field for field in schema if getattr(schema[field].params, "is_tenant", None)] == ["entity_value"]
    assert store.ensure_payload_indexes(name, COMPANY_INDEXES) == []  # an existing index is left alone
    points = [
        models.PointStruct(id=i, vector={"dense": [0.1] * DIM}, payload={"entity_value": f"c{i}"})
        for i in range(2)
    ]
    store.upsert(name, points)
    only = models.Filter(
        must=[models.FieldCondition(key="entity_value", match=models.MatchValue(value="c1"))]
    )
    assert store.client.count(name, count_filter=only, exact=True).count == 1


def test_moving_a_live_collection_to_ram_locks_no_reader_out(store):
    name = store.new_name()
    store.ensure_collection(name, DIM, layout=LAYOUT)
    store.client.update_collection(
        name,
        hnsw_config=models.HnswConfigDiff(on_disk=False),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
        ),
    )
    config = store.client.get_collection(name).config
    assert (config.quantization_config.scalar.always_ram, config.hnsw_config.on_disk) == (True, False)
    store.check_collection(name, DIM, layout=LAYOUT)


def test_named_vector_upsert(store):
    name = store.new_name()
    store.ensure_collection(name, DIM, layout=LAYOUT)
    point = models.PointStruct(
        id=1,
        vector={"dense": [0.1] * DIM, "bm25": models.SparseVector(indices=[1, 5], values=[1.0, 2.0])},
        payload={"text": "x"},
    )
    assert store.upsert(name, [point]) == 1
    assert store.count(name) == 1


def test_a_collection_without_quantisation_is_a_mismatch(store):
    name = store.new_name()
    store.client.create_collection(
        name,
        vectors_config=_dense(),
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=True)
            )
        },
        on_disk_payload=True,
    )
    with pytest.raises(CollectionMismatchError, match="no quantisation"):
        store.check_collection(name, DIM, layout=LAYOUT)
    with pytest.raises(CollectionMismatchError, match="no quantisation"):
        store.ensure_collection(name, DIM, layout=LAYOUT)
    store.check_collection(name, DIM, layout=CollectionLayout(quantization=None))


def test_a_collection_without_idf_is_a_mismatch(store):
    name = store.new_name()
    store.client.create_collection(
        name,
        vectors_config=_dense(),
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=True))
        },
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
        ),
        on_disk_payload=True,
    )
    with pytest.raises(CollectionMismatchError, match="(?i)idf"):
        store.check_collection(name, DIM, layout=LAYOUT)


def test_a_collection_without_on_disk_payload_is_a_mismatch(store):
    name = store.new_name()
    store.ensure_collection(name, DIM, layout=CollectionLayout(payload_on_disk=False))
    with pytest.raises(CollectionMismatchError, match="on_disk_payload"):
        store.check_collection(name, DIM, layout=LAYOUT)
