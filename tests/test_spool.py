"""The spool: a filing's points written once, loaded anywhere, refused when damaged."""

from __future__ import annotations

import json

import numpy as np
import pytest
from qdrant_client import models

from rag_engine import spool as spool_module
from rag_engine.sections import SectionPoints
from rag_engine.spool import SPOOL_FORMAT, SPOOL_REASONS, SpoolError, load_spool, read_spool, write_spool
from rag_engine.store import CollectionLayout, QdrantStore

DIM = 4
KW = {"doc_id": "d1", "model": "fake", "model_revision": "r1", "chunking": "v2"}
SPARSE_PARAMETERS = {"model": "bm25", "k": 1.2}


def _points(n=3, dim=DIM, sparse=True):
    rng = np.random.default_rng(0)
    dense = rng.random((n, dim), dtype=np.float32)
    vectors = (
        [models.SparseVector(indices=[1, 7 + i], values=[0.5, 1.25]) for i in range(n)] if sparse else []
    )
    if sparse and n > 1:
        vectors[1] = models.SparseVector(indices=[], values=[])  # a passage without any term
    return SectionPoints(
        ids=[100 + i for i in range(n)],
        dense=dense,
        sparse=vectors,
        payloads=[{"doc_id": "d1", "text": f"chunk {i}", "page": 0, "section": "Item 1"} for i in range(n)],
        coverage={"lines": 9, "missing": 0, "chunks": n, "skipped_sections": [], "empty_sections": []},
    )


def _write(path, points=None, **kwargs):
    points = _points() if points is None else points
    return write_spool(path, points, **{**KW, "sparse_parameters": SPARSE_PARAMETERS, **kwargs})


@pytest.fixture
def store(tmp_path):
    s = QdrantStore.local(tmp_path / "q")
    yield s
    s.client.close()


def _same(a: SectionPoints, b: SectionPoints):
    assert a.ids == b.ids
    assert a.dense.dtype == b.dense.dtype == np.float32
    assert np.array_equal(a.dense, b.dense)
    assert a.sparse == b.sparse
    assert a.payloads == b.payloads
    assert a.coverage == b.coverage


def test_roundtrip_identical(tmp_path):
    path = tmp_path / "d1.spool.npz"
    points = _points()
    size = _write(path, points)
    assert size == path.stat().st_size > 0
    assert not (tmp_path / "d1.spool.npz.tmp").exists()
    back, meta = read_spool(path)
    _same(points, back)
    assert meta["format"] == SPOOL_FORMAT == 1
    assert {k: meta[k] for k in ("doc_id", "model", "model_revision", "chunking")} == KW
    assert meta["sparse_parameters"] == SPARSE_PARAMETERS
    assert meta["layout"] == {"dense": "dense", "sparse": "bm25", "dim": DIM}


def test_compress_option_roundtrips(tmp_path):
    points = _points()
    _write(tmp_path / "c.npz", points, compress=True)
    _same(points, read_spool(tmp_path / "c.npz")[0])


def test_dense_only_roundtrip(tmp_path):
    points = _points(sparse=False)
    _write(tmp_path / "d.npz", points, sparse_parameters=None, layout=CollectionLayout(sparse=None))
    back, meta = read_spool(tmp_path / "d.npz")
    _same(points, back)
    assert back.sparse == []
    assert meta["sparse_parameters"] is None
    assert meta["layout"] == {"dense": "dense", "sparse": None, "dim": DIM}


def test_truncated_file_refused(tmp_path):
    path = tmp_path / "t.npz"
    _write(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "unreadable"
    assert info.value.path == path
    with pytest.raises(SpoolError) as info:
        load_spool(path, store=None, collection="c", layout=CollectionLayout())
    assert info.value.reason == "unreadable"


def test_missing_file_and_garbage_refused(tmp_path):
    with pytest.raises(SpoolError) as info:
        read_spool(tmp_path / "nope.npz")
    assert info.value.reason == "unreadable"
    (tmp_path / "g.npz").write_bytes(b"not a zip at all")
    with pytest.raises(SpoolError) as info:
        read_spool(tmp_path / "g.npz")
    assert info.value.reason == "unreadable"


def _rewrite(path, **changes):
    """Re-save the spool at ``path`` with some arrays replaced (or removed with None)."""
    with np.load(path, allow_pickle=False) as npz:
        arrays = {name: npz[name] for name in npz.files}
    for name, value in changes.items():
        if value is None:
            arrays.pop(name)
        else:
            arrays[name] = value
    np.savez(path.with_suffix(".tmp.npz"), **arrays)
    path.with_suffix(".tmp.npz").replace(path)


def _meta_bytes(path, **changes):
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["meta"]).decode("utf-8"))
    meta.update(changes)
    return np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)


def test_unknown_format_refused(tmp_path):
    path = tmp_path / "f.npz"
    _write(path)
    _rewrite(path, meta=_meta_bytes(path, format=2))
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "format"


@pytest.mark.parametrize(
    "changes",
    [
        {"ids": np.arange(2, dtype=np.int64)},
        {"dense": np.zeros((2, DIM), dtype=np.float32)},
        {"sparse_offsets": np.array([0, 2, 2, 5], dtype=np.int64)},  # last != len(indices)
        {"sparse_offsets": np.array([0, 3, 2, 4], dtype=np.int64)},  # not monotonic
        {"sparse_offsets": np.array([0, 2], dtype=np.int64)},  # wrong length
        {"sparse_values": np.zeros(1, dtype=np.float32)},  # != len(indices)
        {"ids": np.arange(3, dtype=np.int32)},  # dtype
        {"dense": np.zeros((3, DIM), dtype=np.float64)},  # dtype
        {"sparse_indices": np.zeros(4, dtype=np.int64)},  # dtype
        {"sparse_values": None},  # missing array
    ],
)
def test_inconsistent_arrays_refused(tmp_path, changes):
    path = tmp_path / "i.npz"
    _write(path)
    _rewrite(path, **changes)
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"


def test_payload_count_mismatch_refused(tmp_path):
    path = tmp_path / "p.npz"
    _write(path)
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["meta"]).decode("utf-8"))
    meta["payloads"] = meta["payloads"][:2]
    _rewrite(path, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"


def test_reasons_are_a_closed_set():
    assert SPOOL_REASONS == ("unreadable", "format", "inconsistent", "layout", "identity")
    with pytest.raises(ValueError):
        SpoolError("x", "because")
    assert sorted(spool_module.__all__) == sorted(
        ["SPOOL_FORMAT", "SPOOL_REASONS", "SpoolError", "load_spool", "read_spool", "write_spool"]
    )


def test_write_leaves_no_tmp_and_replaces(tmp_path):
    path = tmp_path / "w.npz"
    _write(path, _points(2))
    _write(path, _points(3))
    assert len(read_spool(path)[0].ids) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["w.npz"]


def test_load_upserts_all_points(tmp_path, store):
    path = tmp_path / "l.npz"
    points = _points()
    _write(path, points)
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    assert load_spool(path, store=store, collection="c", layout=layout, batch_size=2) == len(points.ids)
    assert store.client.count("c", exact=True).count == len(points.ids)
    got = store.client.retrieve("c", ids=[points.ids[0]], with_vectors=True, with_payload=True)[0]
    assert got.payload == points.payloads[0]
    assert set(got.vector) == {"dense", "bm25"}
    sent = points.dense[0] / np.linalg.norm(points.dense[0])  # cosine collections store unit vectors
    assert np.allclose(got.vector["dense"], sent, atol=1e-5)
    assert got.vector["bm25"].indices == [1, 7]


def test_reload_is_idempotent(tmp_path, store):
    path = tmp_path / "r.npz"
    _write(path)
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    assert load_spool(path, store=store, collection="c", layout=layout) == 3
    assert load_spool(path, store=store, collection="c", layout=layout) == 3
    assert store.client.count("c", exact=True).count == 3


def _ids_of(store, collection, doc_id):
    selector = models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
    )
    points, _ = store.client.scroll(collection, scroll_filter=selector, limit=100)
    return sorted(point.id for point in points)


def test_reload_of_a_shorter_spool_rewrites_the_document_in_place(tmp_path, store):
    """A filing re-embedded with fewer chunks loses its old tail; other documents are untouched."""
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    other = _points(2)
    other.ids = [900, 901]
    other.payloads = [{**payload, "doc_id": "d2"} for payload in other.payloads]
    _write(tmp_path / "other.npz", other, doc_id="d2")
    load_spool(tmp_path / "other.npz", store=store, collection="c", layout=layout)
    _write(tmp_path / "five.npz", _points(5))
    assert load_spool(tmp_path / "five.npz", store=store, collection="c", layout=layout) == 5
    assert _ids_of(store, "c", "d1") == [100, 101, 102, 103, 104]
    _write(tmp_path / "three.npz", _points(3))
    assert load_spool(tmp_path / "three.npz", store=store, collection="c", layout=layout) == 3
    assert _ids_of(store, "c", "d1") == [100, 101, 102]
    assert _ids_of(store, "c", "d2") == [900, 901]
    assert store.client.count("c", exact=True).count == 5


def test_reload_of_a_zero_chunk_spool_leaves_no_point_of_the_document(tmp_path, store):
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    _write(tmp_path / "three.npz", _points(3))
    load_spool(tmp_path / "three.npz", store=store, collection="c", layout=layout)
    empty = SectionPoints(
        ids=[], dense=np.zeros((0, DIM), dtype=np.float32), sparse=[], payloads=[], coverage={}
    )
    write_spool(tmp_path / "zero.npz", empty, **KW, dim=DIM)
    assert load_spool(tmp_path / "zero.npz", store=store, collection="c", layout=layout) == 0
    assert _ids_of(store, "c", "d1") == []


def test_dense_only_spool_into_dense_only_layout(tmp_path, store):
    path = tmp_path / "do.npz"
    layout = CollectionLayout(sparse=None)
    _write(path, _points(sparse=False), sparse_parameters=None, layout=layout)
    store.ensure_collection("c", DIM, layout=layout)
    assert load_spool(path, store=store, collection="c", layout=layout) == 3
    got = store.client.retrieve("c", ids=[100], with_vectors=True)[0]
    assert set(got.vector) == {"dense"}


def test_dense_only_spool_into_hybrid_layout_refused(tmp_path, store):
    path = tmp_path / "do.npz"
    _write(path, _points(sparse=False), sparse_parameters=None, layout=CollectionLayout(sparse=None))
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    with pytest.raises(SpoolError) as info:
        load_spool(path, store=store, collection="c", layout=layout)
    assert info.value.reason == "layout"
    assert store.client.count("c", exact=True).count == 0


def test_layout_mismatch_refused(tmp_path, store):
    path = tmp_path / "lm.npz"
    _write(path)  # dense / bm25
    other = CollectionLayout(dense="embedding", sparse="lexical")
    store.ensure_collection("c", DIM, layout=other)
    with pytest.raises(SpoolError) as info:
        load_spool(path, store=store, collection="c", layout=other)
    assert info.value.reason == "layout"
    message = str(info.value)
    assert "dense" in message and "embedding" in message and "bm25" in message and "lexical" in message
    assert store.client.count("c", exact=True).count == 0


def test_different_dim_refused(tmp_path, store):
    path = tmp_path / "dim.npz"
    _write(path)  # 4-d
    layout = CollectionLayout()
    store.ensure_collection("c", 8, layout=layout)
    with pytest.raises(SpoolError) as info:
        load_spool(path, store=store, collection="c", layout=layout)
    assert info.value.reason == "layout"
    assert "4" in str(info.value) and "8" in str(info.value)
    assert store.client.count("c", exact=True).count == 0


def test_zero_chunk_filing_roundtrips_and_loads_zero_points(tmp_path, store):
    empty = SectionPoints(ids=[], dense=np.zeros((0,), dtype=np.float32), sparse=[], payloads=[], coverage={})
    path = tmp_path / "z.npz"
    with pytest.raises(ValueError, match="dim"):
        write_spool(path, empty, **KW)
    write_spool(path, empty, **KW, dim=DIM)
    back, meta = read_spool(path)
    assert back.ids == [] and back.dense.shape == (0, DIM) and back.sparse == []
    assert meta["layout"] == {"dense": "dense", "sparse": "bm25", "dim": DIM}
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    assert load_spool(path, store=store, collection="c", layout=layout) == 0


def test_sparse_name_comes_from_the_layout_not_the_data(tmp_path):
    # sparse points with a dense-only layout, dense-only points with a hybrid layout: refused at write
    with pytest.raises(ValueError, match="sparse"):
        write_spool(tmp_path / "a.npz", _points(), **KW, layout=CollectionLayout(sparse=None))
    with pytest.raises(ValueError, match="sparse"):
        write_spool(tmp_path / "b.npz", _points(sparse=False), **KW)
    assert not list(tmp_path.iterdir())


def test_identity_checked_at_load(tmp_path, store):
    path = tmp_path / "id.npz"
    _write(path)
    layout = CollectionLayout()
    store.ensure_collection("c", DIM, layout=layout)
    good = {**KW, "sparse_parameters": SPARSE_PARAMETERS}
    assert load_spool(path, store=store, collection="c", layout=layout, expected=good) == 3
    wrong = (("model", "other"), ("chunking", "v1"), ("sparse_parameters", {"k": 9}), ("doc_id", "d2"))
    for key, value in wrong:
        with pytest.raises(SpoolError) as info:
            load_spool(path, store=store, collection="c", layout=layout, expected={key: value})
        assert info.value.reason == "identity" and key in str(info.value)
    with pytest.raises(ValueError):
        load_spool(path, store=store, collection="c", layout=layout, expected={"nope": 1})


def test_payload_of_another_document_refused_at_write(tmp_path):
    points = _points()
    points.payloads[1] = {**points.payloads[1], "doc_id": "intruder"}
    with pytest.raises(ValueError, match="document"):
        _write(tmp_path / "pd.npz", points)
    assert not list(tmp_path.iterdir())


def test_payload_of_another_document_refused_at_read(tmp_path):
    path = tmp_path / "pd.npz"
    _write(path)
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["meta"]).decode("utf-8"))
    meta["payloads"][1]["doc_id"] = "intruder"
    _rewrite(path, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"


def test_write_refuses_what_read_would_refuse(tmp_path):
    def bad_ids(p):
        p.ids[1] = -5

    def bad_dense(p):
        p.dense[0, 0] = np.nan

    def bad_value(p):
        p.sparse[0] = models.SparseVector(indices=[1], values=[float("inf")])

    def repeated(p):
        p.sparse[0] = models.SparseVector(indices=[2, 2], values=[1.0, 1.0])

    for mutate in (bad_ids, bad_dense, bad_value, repeated):
        points = _points()
        mutate(points)
        with pytest.raises(ValueError):
            _write(tmp_path / "x.npz", points)
    assert not list(tmp_path.iterdir())


def test_empty_dense_of_another_width_refused(tmp_path):
    zero = np.zeros((0, 3), dtype=np.float32)
    empty = SectionPoints(ids=[], dense=zero, sparse=[], payloads=[], coverage={})
    with pytest.raises(ValueError, match="dimension"):
        write_spool(tmp_path / "e.npz", empty, **KW, dim=DIM)
    write_spool(tmp_path / "e.npz", empty, **KW)  # width from the array itself
    assert read_spool(tmp_path / "e.npz")[1]["layout"]["dim"] == 3


def test_wrong_dtype_meta_is_inconsistent(tmp_path):
    path = tmp_path / "m.npz"
    _write(path)
    _rewrite(path, meta=np.zeros(3, dtype=np.float32))
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"


@pytest.mark.parametrize(
    "changes",
    [
        {"ids": np.array([100, -1, 102], dtype=np.int64)},
        {"dense": np.array([[np.nan] * DIM] * 3, dtype=np.float32)},
        {"sparse_values": np.array([0.5, np.inf, 0.5, 1.25], dtype=np.float32)},
        {"sparse_indices": np.array([1, 1, 7, 9], dtype=np.uint32)},  # point 0 repeats index 1
    ],
)
def test_invalid_values_refused(tmp_path, changes):
    path = tmp_path / "v.npz"
    _write(path)
    _rewrite(path, **changes)
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"


def test_sparse_values_are_float32_after_roundtrip(tmp_path):
    points = _points(n=1)
    x = 0.1  # not exactly representable in float32
    points.sparse[0] = models.SparseVector(indices=[3], values=[x])
    _write(tmp_path / "f.npz", points)
    back, _ = read_spool(tmp_path / "f.npz")
    assert back.sparse[0].values == [float(np.float32(x))] != [x]


@pytest.mark.parametrize("doc_id", [None, "", 7])
def test_a_spool_without_a_document_id_is_refused(tmp_path, doc_id):
    """load_spool deletes the stale points of the spool's doc_id: it must name a document."""
    empty = SectionPoints(
        ids=[], dense=np.zeros((0, DIM), dtype=np.float32), sparse=[], payloads=[], coverage={}
    )
    with pytest.raises(ValueError, match="doc_id"):
        write_spool(tmp_path / "w.npz", empty, **{**KW, "doc_id": doc_id}, dim=DIM)
    path = tmp_path / "r.npz"
    write_spool(path, empty, **KW, dim=DIM)
    _rewrite(path, meta=_meta_bytes(path, doc_id=doc_id))
    with pytest.raises(SpoolError) as info:
        read_spool(path)
    assert info.value.reason == "inconsistent"
