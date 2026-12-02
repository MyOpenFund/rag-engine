"""The spool: embed once, load anywhere.

The embedding of a corpus may run on a rented GPU with no access to the Qdrant that will serve
it. :func:`write_spool` writes the points of one filing (:class:`~rag_engine.sections.SectionPoints`)
to one self-describing ``.npz`` file; the file is carried back, and :func:`load_spool` upserts it
into a collection later. A damaged spool is refused, and a spool whose layout or dimension does not
match the target collection is refused too, so that vectors are never written into the wrong slots.

**File format 1** (:data:`SPOOL_FORMAT`), the arrays of one ``np.savez`` archive (pickle-free):

- ``ids`` (int64, n) and ``dense`` (float32, n x dim);
- ``sparse_offsets`` (int64, n + 1, or empty for a dense-only spool), ``sparse_indices`` (uint32) and
  ``sparse_values`` (float32): point ``i`` has the terms ``offsets[i]:offsets[i + 1]``;
- ``meta``: UTF-8 JSON as a uint8 array with ``format``, ``doc_id``, ``model``, ``model_revision``,
  ``chunking``, ``sparse_parameters`` (the sparse encoder's parameters, or null), ``layout``
  (``dense`` vector name, ``sparse`` vector name or null, ``dim``), ``payloads`` and ``coverage``.

**Refusals.** Every failure is a :class:`SpoolError` whose ``reason`` is one of
:data:`SPOOL_REASONS`: ``"unreadable"`` (missing, truncated or not an archive, or its meta is not
JSON), ``"format"`` (a ``format`` other than 1), ``"inconsistent"`` (an array missing, of the
wrong dtype or shape, a meta of the wrong type, a negative id, a non-finite value, a repeated sparse
index, a payload of another document, or lengths that do not agree), ``"layout"`` (the spool does
not fit the target collection) and ``"identity"`` (the spool is not the model, chunking or document
the caller expects); the last two are raised by :func:`load_spool` only.
Errors of the store (``CollectionNotFoundError``, ``QdrantAuthError``, ...) propagate unchanged.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import models

from .errors import RagEngineError
from .sections import SectionPoints
from .store import CollectionLayout, CollectionMismatchError, QdrantStore

__all__ = ["SPOOL_FORMAT", "SPOOL_REASONS", "SpoolError", "load_spool", "read_spool", "write_spool"]

#: The only spool file format this module writes and reads.
SPOOL_FORMAT = 1

#: The closed set of :attr:`SpoolError.reason` values.
SPOOL_REASONS: tuple[str, ...] = ("unreadable", "format", "inconsistent", "layout", "identity")

_IDENTITY_KEYS = ("doc_id", "model", "model_revision", "chunking", "sparse_parameters")
_ARRAYS = ("ids", "dense", "sparse_offsets", "sparse_indices", "sparse_values", "meta")


def _content_problem(
    doc_id: Any,
    ids: np.ndarray,
    dense: np.ndarray,
    payloads: list[Any],
    offsets: np.ndarray,
    indices: np.ndarray,
    values: np.ndarray,
) -> str | None:
    """What is wrong with the *values* of a spool, or None; shared by write and read so they agree.

    Checks that ``doc_id`` is a non-blank string and every payload belongs to it, that ids are
    >= 0, that dense and sparse values are finite and that no sparse vector repeats an index
    (``offsets`` may be empty).
    """
    if not isinstance(doc_id, str) or not doc_id.strip():
        return f"doc_id must be a non-blank string, got {doc_id!r}"
    wrong = [i for i, p in enumerate(payloads) if not isinstance(p, dict) or p.get("doc_id") != doc_id]
    if wrong:
        return f"payload(s) {wrong[:3]} do not belong to the document {doc_id!r}"
    if len(ids) and int(ids.min()) < 0:
        return "negative point id"
    if not np.isfinite(dense).all() or not np.isfinite(values).all():
        return "non-finite value in dense or sparse_values"
    if len(offsets):
        bounds = offsets.tolist()
        idx = indices.tolist()
        for a, b in pairwise(bounds):
            if len(set(idx[a:b])) != b - a:
                return "a sparse vector repeats an index"
    return None


class SpoolError(RagEngineError):
    """A spool file is damaged, of an unknown format, or does not fit its target collection.

    ``path`` is the spool, ``reason`` one of :data:`SPOOL_REASONS`, ``detail`` says what is wrong.
    """

    def __init__(self, path: str | os.PathLike[str], reason: str, detail: str = ""):
        if reason not in SPOOL_REASONS:
            raise ValueError(f"reason must be one of {SPOOL_REASONS}, got {reason!r}")
        self.path = Path(path)
        self.reason = reason
        self.detail = detail
        super().__init__(f"spool {self.path} refused ({reason})" + (f": {detail}" if detail else ""))


def write_spool(
    path: str | os.PathLike[str],
    points: SectionPoints,
    *,
    doc_id: str,
    model: str,
    model_revision: str,
    chunking: str,
    sparse_parameters: dict[str, Any] | None = None,
    layout: CollectionLayout | None = None,
    dim: int | None = None,
    compress: bool = False,
) -> int:
    """Write ``points`` to the spool file ``path``; returns its size in bytes.

    ``doc_id``, ``model``, ``model_revision`` and ``chunking`` are recorded as they are.
    ``sparse_parameters`` (``FastembedBm25.parameters``, or ``None`` for a dense-only spool) is
    recorded for later comparison. ``layout`` (default ``CollectionLayout()``, hybrid) gives the
    vector names the spool is meant for, **never inferred from the data**: with a sparse name in
    the layout, ``points.sparse`` must hold one vector per point (an empty filing included); with
    ``sparse=None`` it must be empty, else ``ValueError``. ``dim`` is the dense dimension; it is
    needed only when it cannot be read from ``points.dense`` (a filing with no chunk);
    a 2-D dense of another width is a ``ValueError``.
    What :func:`read_spool` would refuse (a payload of another ``doc_id``, a negative id, a
    non-finite value, a repeated sparse index) is a ``ValueError`` here, and nothing is written.
    ``compress=True`` deflates the arrays (smaller file, slower write); the default stores them as is.

    Durable: the bytes go to ``<path>.tmp``, which is flushed and ``fsync``ed, then
    ``os.replace``d onto ``path``, then the directory is ``fsync``ed, so that a host killed hard
    leaves either the old file or the whole new one, never half of it.
    """
    path = Path(path)
    layout = layout or CollectionLayout()
    n = len(points.ids)
    dense = np.asarray(points.dense, dtype=np.float32)
    if n == 0 and dense.size == 0 and dense.ndim != 2:
        if dim is None:
            raise ValueError("a spool with no point needs dim= (its dense array has no width)")
        dense = dense.reshape(0, dim)
    if dense.ndim != 2 or dense.shape[0] != n or len(points.payloads) != n:
        raise ValueError(
            f"inconsistent points: {n} ids, dense {dense.shape}, {len(points.payloads)} payloads"
        )
    if dim is not None and dense.shape[1] != dim:
        raise ValueError(f"dense has dimension {dense.shape[1]}, dim={dim}")
    has_sparse = layout.sparse is not None
    if has_sparse and len(points.sparse) != n:
        raise ValueError(
            f"the layout has the sparse vector {layout.sparse!r}: {n} ids need {n} sparse vectors, "
            f"got {len(points.sparse)}"
        )
    if not has_sparse and points.sparse:
        raise ValueError("the points have sparse vectors but the layout has no sparse vector (sparse=None)")
    if has_sparse:
        counts = [len(v.indices) for v in points.sparse]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        indices = np.array([i for v in points.sparse for i in v.indices], dtype=np.uint32)
        values = np.array([x for v in points.sparse for x in v.values], dtype=np.float32)
    else:
        offsets = np.zeros(0, dtype=np.int64)
        indices = np.zeros(0, dtype=np.uint32)
        values = np.zeros(0, dtype=np.float32)
    ids_array = np.asarray(points.ids, dtype=np.int64)
    problem = _content_problem(doc_id, ids_array, dense, points.payloads, offsets, indices, values)
    if problem:
        raise ValueError(f"the spool would be refused at read: {problem}")
    meta = {
        "format": SPOOL_FORMAT,
        "doc_id": doc_id,
        "model": model,
        "model_revision": model_revision,
        "chunking": chunking,
        "sparse_parameters": sparse_parameters,
        "layout": {
            "dense": layout.dense,
            "sparse": layout.sparse,
            "dim": int(dense.shape[1]),
        },
        "payloads": points.payloads,
        "coverage": points.coverage,
    }
    meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)
    arrays = {
        "ids": ids_array,
        "dense": dense,
        "sparse_offsets": offsets,
        "sparse_indices": indices,
        "sparse_values": values,
        "meta": meta_bytes,
    }
    save = np.savez_compressed if compress else np.savez
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as handle:
            save(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _fsync_directory(path.parent)
    return path.stat().st_size


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:  # a platform that cannot open a directory: the file itself is already synced
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def read_spool(path: str | os.PathLike[str]) -> tuple[SectionPoints, dict[str, Any]]:
    """Read and validate a spool; returns its points and its meta (without ``payloads``/``coverage``).

    Everything is checked before anything is returned (see the module docstring for the format):
    the format number, the dtype and shape of every array, and that the lengths agree. Any failure
    is a :class:`SpoolError` (``"unreadable"``, ``"format"`` or ``"inconsistent"``).
    """
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as npz:
            missing = [name for name in _ARRAYS if name not in npz.files]
            if missing:
                raise SpoolError(path, "inconsistent", f"missing arrays {missing}")
            arrays = {name: npz[name] for name in _ARRAYS}
        meta_array = arrays["meta"]
        meta = json.loads(bytes(meta_array).decode("utf-8")) if meta_array.dtype == np.uint8 else None
    except SpoolError:
        raise
    except Exception as error:  # truncated, not an archive, bad CRC, bad JSON...
        raise SpoolError(path, "unreadable", f"{type(error).__name__}: {error}") from error
    if not isinstance(meta, dict):
        raise SpoolError(path, "inconsistent", "meta is not a uint8 JSON object")
    if meta.get("format") != SPOOL_FORMAT:
        raise SpoolError(path, "format", f"format {meta.get('format')!r}, expected {SPOOL_FORMAT}")

    def bad(detail: str) -> SpoolError:
        return SpoolError(path, "inconsistent", detail)

    ids, dense = arrays["ids"], arrays["dense"]
    offsets, indices, values = arrays["sparse_offsets"], arrays["sparse_indices"], arrays["sparse_values"]
    for name, array, dtype in (
        ("ids", ids, np.int64),
        ("dense", dense, np.float32),
        ("sparse_offsets", offsets, np.int64),
        ("sparse_indices", indices, np.uint32),
        ("sparse_values", values, np.float32),
    ):
        if array.dtype != dtype:
            raise bad(f"{name} has dtype {array.dtype}, expected {np.dtype(dtype)}")
    n = len(ids)
    payloads, coverage, layout = meta.get("payloads"), meta.get("coverage"), meta.get("layout")
    if ids.ndim != 1 or offsets.ndim != 1 or indices.ndim != 1 or values.ndim != 1:
        raise bad("an array that must be one-dimensional is not")
    if dense.ndim != 2 or dense.shape[0] != n:
        raise bad(f"{n} ids but dense has shape {dense.shape}")
    if not isinstance(payloads, list) or len(payloads) != n:
        raise bad(f"{n} ids but {len(payloads) if isinstance(payloads, list) else 'no'} payloads")
    problem = _content_problem(meta.get("doc_id"), ids, dense, payloads, offsets, indices, values)
    if problem:
        raise bad(problem)
    if not isinstance(coverage, dict):
        raise bad("coverage is not an object")
    if (
        not isinstance(layout, dict)
        or layout.get("dim") != dense.shape[1]
        or not isinstance(layout.get("dense"), str)
        or not (layout.get("sparse") is None or isinstance(layout.get("sparse"), str))
    ):
        raise bad(f"layout {layout!r} does not describe the {dense.shape[1]}-d dense array")
    if len(offsets) == 0:
        if len(indices) or len(values) or layout["sparse"] is not None:
            raise bad("no sparse offsets but sparse terms (or a sparse layout)")
        sparse: list[models.SparseVector] = []
    else:
        if layout["sparse"] is None:
            raise bad("sparse offsets but no sparse vector name in the layout")
        if len(offsets) != n + 1:
            raise bad(f"{n} ids need {n + 1} sparse offsets, got {len(offsets)}")
        if offsets[0] != 0 or bool(np.any(np.diff(offsets) < 0)):
            raise bad("sparse offsets do not start at 0 and increase")
        if not offsets[-1] == len(indices) == len(values):
            raise bad(f"last sparse offset {offsets[-1]}, {len(indices)} indices, {len(values)} values")
        bounds = offsets.tolist()
        idx, val = indices.tolist(), values.tolist()
        sparse = [models.SparseVector(indices=idx[a:b], values=val[a:b]) for a, b in pairwise(bounds)]
    points = SectionPoints(ids=ids.tolist(), dense=dense, sparse=sparse, payloads=payloads, coverage=coverage)
    rest = {k: v for k, v in meta.items() if k not in ("payloads", "coverage")}
    return points, rest


def load_spool(
    path: str | os.PathLike[str],
    *,
    store: QdrantStore,
    collection: str,
    layout: CollectionLayout,
    batch_size: int | None = None,
    expected: Mapping[str, Any] | None = None,
) -> int:
    """Upsert the points of the spool ``path`` into ``collection``; returns how many were written.

    The spool is read and validated first (:func:`read_spool`). It must then fit the target: its
    dense and sparse vector names must be those of ``layout`` (a dense-only spool into a layout
    that expects a sparse vector is refused, so is the opposite), and the collection must have the
    spool's dimension (``store.check_collection``). Any mismatch is a :class:`SpoolError` with
    reason ``"layout"`` naming both sides, raised before anything is written. ``expected``
    (optional) maps some of ``doc_id``, ``model``, ``model_revision``, ``chunking`` and
    ``sparse_parameters`` to the values the caller requires; a key whose value differs from the
    spool's meta is a :class:`SpoolError` with reason ``"identity"``, also before any write.
    Values are compared with the meta as it comes back from JSON, so give JSON-native types
    (str, int, float, bool, None, lists, string-keyed dicts). ``CollectionNotFoundError`` and
    ``QdrantAuthError`` of the store propagate. Each point carries
    ``{layout.dense: [...]}`` plus ``{layout.sparse: SparseVector}`` when the spool has sparse
    vectors; ``batch_size`` is passed to ``store.upsert``.

    **Re-ingesting rewrites in place.** Point ids are deterministic, so the upsert replaces the
    document's points; then the points of the spool's ``doc_id`` that the spool does not hold (the
    tail of an earlier, longer ingestion) are deleted (:meth:`QdrantStore.delete_other_points`), so
    the collection holds exactly the spool's points for that document. The deletion comes after
    the upsert: a load interrupted in between leaves the new points plus some old ones, never a
    document with no point, and loading the spool again finishes it. No other document is
    touched. Loading the same spool twice leaves the collection unchanged.
    """
    path = Path(path)
    points, meta = read_spool(path)
    for key, value in (expected or {}).items():
        if key not in _IDENTITY_KEYS:
            raise ValueError(f"expected: unknown key {key!r}, use one of {_IDENTITY_KEYS}")
        if meta.get(key) != value:
            raise SpoolError(path, "identity", f"{key} is {meta.get(key)!r} in the spool, expected {value!r}")
    spool_layout = meta["layout"]
    wanted = {"dense": layout.dense, "sparse": layout.sparse}
    have = {"dense": spool_layout["dense"], "sparse": spool_layout["sparse"]}
    if have != wanted:
        raise SpoolError(path, "layout", f"the spool has vectors {have}, the target layout has {wanted}")
    dim = spool_layout["dim"]
    try:
        store.check_collection(collection, dim, layout=layout)
    except CollectionMismatchError as error:
        raise SpoolError(
            path, "layout", f"the spool is {dim}-d with vectors {have}; collection {collection!r}: {error}"
        ) from error
    sparse_name = layout.sparse

    def stream():
        for i, point_id in enumerate(points.ids):
            vector: dict[str, Any] = {layout.dense: points.dense[i].tolist()}
            if sparse_name is not None:
                vector[sparse_name] = points.sparse[i]
            yield models.PointStruct(id=point_id, vector=vector, payload=points.payloads[i])

    written = store.upsert(collection, stream(), batch_size=batch_size)
    store.delete_other_points(collection, meta["doc_id"], points.ids)
    return written
