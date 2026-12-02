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
    assert (layout.quantization, layout.quantization_always_ram) == ("int8", True)
    assert (layout.vectors_on_disk, layout.payload_on_disk) == (True, True)
    assert CollectionLayout(quantization=None).quantization is None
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
    store._create("hy", DIM, CollectionLayout())
    store._create("off", DIM, CollectionLayout(payload_on_disk=False, quantization_always_ram=False))
    store._create("none", DIM, CollectionLayout(quantization=None))
    assert calls[0]["on_disk_payload"] is True
    assert calls[0]["quantization_config"] == models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
    )
    assert calls[1]["on_disk_payload"] is False
    assert calls[1]["quantization_config"].scalar.always_ram is False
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
        "entity_value", "doc_type", "sec_form", "section", "section_kind", "language",
    }  # fmt: skip
    assert {k for k, v in kinds.items() if v == "datetime"} == {"date_start", "date_end", "accepted_at"}
    assert {k for k, v in kinds.items() if v == "integer"} == {"year"}
    store.ensure_collection("hy", DIM, layout=CollectionLayout())
    # Local mode keeps no payload indexes, so only the first call is observable.
    assert store.ensure_payload_indexes("hy", COMPANY_INDEXES) == [f for f, _ in COMPANY_INDEXES]
