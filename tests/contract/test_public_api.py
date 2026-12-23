"""The public surface of rag-engine (docs/PUBLIC_API.md) stays importable and keeps accepting the
calls its consumers make, so a refactor that would break them fails here (Org 10, decision
2026-12-01 "A library owns its data rules and declares its public surface").

``PUBLIC`` holds ``(module, name, calls)``. ``name`` may be dotted for a class's constructor
method (``ChunkingOptions.v2``). ``calls`` lists the number of positional arguments and the
keyword names the consumers pass at their call sites (data-orchestrator ``30ec4dd``,
myopenfund-mcp ``d38ff3f``, ``src/`` and ``tests/``), one entry per distinct call, or None for a
name they only import (a constant, a type, an exception they only catch) or pass along uncalled.
Entries marked "additive" are the 0.x additions no consumer calls yet (the v3 profile), listed
with the call their adoption makes."""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path

import pytest

DOC = Path(__file__).parent.parent.parent / "docs" / "PUBLIC_API.md"


def call(positional: int = 0, *keywords: str) -> tuple[int, tuple[str, ...]]:
    return positional, keywords


SETTINGS_KEYWORDS = (
    "backend", "date_filter_mode", "date_filter_refresh", "date_filter_retry", "model_cache",
    "onnx_threads", "qdrant_api_key", "qdrant_host", "qdrant_https", "qdrant_port",
    "qdrant_timeout", "search_limit", "search_max_limit",
)  # fmt: skip
HIT_FIELDS = (
    "chunk_number", "corpus", "date", "doc_id", "doc_type", "language", "page", "payload",
    "point_id", "score", "source_code", "text", "title",
)  # fmt: skip
SEARCH_KEYWORDS = (
    "collection", "date_filter_mode", "date_filter_refresh", "date_filter_retry", "embedder",
    "filters", "limit", "max_limit", "store",
)  # fmt: skip
HYBRID_KEYWORDS = ("candidates", "embedder", "filters", "index", "limit", "rrf_k", "selector")

PUBLIC: list[tuple[str, str, list | None]] = [
    ("rag_engine", "__version__", None),
    # chunking
    ("rag_engine.chunking", "Chunk", [call(0, "text", "page")]),
    ("rag_engine.chunking", "ChunkingOptions", None),
    ("rag_engine.chunking", "ChunkingOptions.v2", [call(0)]),
    ("rag_engine.chunking", "ChunkingOptions.v3", [call(0)]),  # additive
    ("rag_engine.chunking", "UNICODE_FORMS", None),  # additive
    ("rag_engine.chunking", "SUPPORTED_EXTENSIONS", None),
    # section= is additive (Backlog RAG 8i): the call the MCP's adoption makes
    ("rag_engine.chunking", "chunk_markdown",
     [call(1, "options", "title", "tokenizer"), call(1, "options", "title", "tokenizer", "section")]),
    ("rag_engine.chunking", "load_tokenizer", [call(2)]),
    ("rag_engine.chunking", "ocr_available", [call(0)]),
    # config
    ("rag_engine.config", "ConfigError", [call(1)]),
    ("rag_engine.config", "Settings",
     [call(0), call(0, *SETTINGS_KEYWORDS), call(0, "batch_size"), call(0, "model_cache"),
      call(0, "model_name"), call(0, "model_dim", "model_name"),
      call(0, "model_cache", "model_dim", "model_name"),
      call(0, "model_cache", "model_dim", "model_name", "passage_prefix"), call(0, "ocr_languages"),
      call(0, "qdrant_api_key", "qdrant_host", "qdrant_https", "qdrant_port", "qdrant_timeout"),
      call(0, "sparse_avg_len")]),
    ("rag_engine.config", "Settings.from_env", [call(1)]),
    # coverage
    ("rag_engine.coverage", "CoverageError", None),
    # embedding
    ("rag_engine.embedding", "Embedder", None),
    ("rag_engine.embedding", "FakeEmbedder", [call(1), call(1, "seed")]),
    ("rag_engine.embedding", "ModelSpec",
     [call(0, "name", "dim", "passage_prefix", "query_prefix"), call(4)]),
    ("rag_engine.embedding", "ModelSpec.from_settings", [call(1)]),
    ("rag_engine.embedding", "ModelDownloadError", [call(1)]),
    ("rag_engine.embedding", "ModelIntegrityError", [call(1)]),
    ("rag_engine.embedding", "ONNX_MODELS", None),
    ("rag_engine.embedding", "ONNX_BATCH_SIZE", None),
    ("rag_engine.embedding", "OnnxEmbedder",
     [call(1, "cache_dir"), call(1, "cache_dir", "provider", "threads")]),
    ("rag_engine.embedding", "make_embedder", [call(1)]),
    # ingest
    ("rag_engine.ingest", "ingest_document",
     [call(3, "batch_size", "collection", "embedder", "ingestion_date", "ocr", "ocr_languages", "store")]),
    # local
    ("rag_engine.local", "LocalIndex", [call(1, "collection", "dim")]),
    ("rag_engine.local", "collection_name", [call(4)]),
    ("rag_engine.local", "hybrid_search",
     [call(1, *HYBRID_KEYWORDS), call(1, *HYBRID_KEYWORDS, "query_form")]),
    # schema
    ("rag_engine.schema", "DERIVED_KEYS", None),
    ("rag_engine.schema", "PAYLOAD_INDEXES", None),
    ("rag_engine.schema", "RESERVED_KEYS", None),
    ("rag_engine.schema", "build_payload",
     [call(2, "chunk_number", "filename", "ingestion_date", "page", "text")]),
    ("rag_engine.schema", "date_fields", [call(2), call(2, "year")]),
    ("rag_engine.schema", "date_interval", [call(2)]),
    ("rag_engine.schema", "page_for_id", [call(1)]),
    ("rag_engine.schema", "point_id", [call(3)]),
    # search
    ("rag_engine.search", "Hit", [call(0, *HIT_FIELDS)]),
    ("rag_engine.search", "SearchError", None),
    ("rag_engine.search", "SearchFilters",
     [call(0), call(0, "doc_ids"), call(0, "date_from", "date_to"),
      call(0, "date_from", "date_to", "include_undated")]),
    ("rag_engine.search", "SearchFilters.from_mapping", [call(1)]),
    ("rag_engine.search", "search",
     [call(1, *SEARCH_KEYWORDS), call(1, *(k for k in SEARCH_KEYWORDS if k != "date_filter_retry")),
      call(1, *SEARCH_KEYWORDS, "query_form")]),
    ("rag_engine.search", "QUERY_FORMS", None),  # additive
    # sections
    ("rag_engine.sections", "Section", [call(0, "end", "kind", "name", "start", "url")]),
    ("rag_engine.sections", "section_points",
     [call(4, "check_digit_lines", "embedder", "filename", "ingestion_date", "max_missing_lines", "options",
           "skip_section", "sparse", "title", "tokenizer")]),
    # select
    ("rag_engine.select", "select_diverse", None),  # passed as hybrid_search's selector
    # sparse
    # from_settings passes its keywords (avg_len= in data-orchestrator's tests) to the constructor,
    # which therefore has to accept them: from_settings's own **options binds anything.
    ("rag_engine.sparse", "FastembedBm25",
     [call(0, "model", "revision", "cache_dir", "language", "k", "b", "avg_len", "token_max_length")]),
    ("rag_engine.sparse", "FastembedBm25.from_settings", [call(1), call(1, "avg_len")]),
    # spool
    ("rag_engine.spool", "SpoolError", [call(3)]),
    ("rag_engine.spool", "load_spool", [call(1, "batch_size", "collection", "expected", "layout", "store")]),
    ("rag_engine.spool", "read_spool", [call(1)]),
    ("rag_engine.spool", "write_spool",
     [call(2, "chunking", "dim", "doc_id", "layout", "model", "model_revision", "sparse_parameters")]),
    # store
    ("rag_engine.store", "COMPANY_INDEXES", None),
    ("rag_engine.store", "CollectionLayout", [call(0), call(0, "tenant_field")]),
    ("rag_engine.store", "CollectionMismatchError", [call(1)]),
    ("rag_engine.store", "CollectionNotFoundError", [call(1)]),
    ("rag_engine.store", "IndexLocked", None),
    ("rag_engine.store", "MissingIndexError", [call(1)]),
    ("rag_engine.store", "QdrantAuthError", [call(1)]),
    ("rag_engine.store", "QdrantStore",
     [call(0, "settings"), call(0, "client"), call(0, "client", "settings"), call(0, "host", "port"),
      call(0, "host", "port", "https"), call(2, "api_key", "https")]),
    ("rag_engine.store", "QdrantStore.from_url", [call(3)]),
    ("rag_engine.store", "QdrantStore.local", [call(1)]),
]  # fmt: skip

_IDS = [f"{m}.{n}" for m, n, _ in PUBLIC]


def _resolve(module: str, name: str):
    target = importlib.import_module(module)
    for part in name.split("."):
        target = getattr(target, part)
    return target


@pytest.mark.parametrize(("module", "name", "calls"), PUBLIC, ids=_IDS)
def test_every_public_name_imports(module, name, calls):
    assert _resolve(module, name) is not None


_CALLED = [p for p in PUBLIC if p[2] is not None]


@pytest.mark.parametrize(("module", "name", "calls"), _CALLED, ids=[f"{m}.{n}" for m, n, _ in _CALLED])
def test_signatures_accept_the_consumers_calls(module, name, calls):
    # bind, not bind_partial: a new required parameter would break the consumers' calls too
    target = _resolve(module, name)
    for positional, keywords in calls:
        arguments, keyword_arguments = [object()] * positional, {k: object() for k in keywords}
        try:
            signature = inspect.signature(target)
        except ValueError:
            # An exception without an __init__ of its own has no signature: build it, as the
            # consumers do (``raise QdrantAuthError("...")``).
            assert isinstance(target, type) and issubclass(target, BaseException), name
            target(*arguments, **keyword_arguments)
        else:
            signature.bind(*arguments, **keyword_arguments)


def test_query_form_defaults_to_nfkd():
    # v1 and v2 collections are searched as before: the default form is never changed in 0.x.
    from rag_engine.eval import evaluate
    from rag_engine.local import hybrid_search
    from rag_engine.search import QUERY_FORMS, search

    assert QUERY_FORMS[0] == "NFKD"
    for function in (search, hybrid_search, evaluate):
        assert inspect.signature(function).parameters["query_form"].default == "NFKD"


#: The names no consumer calls yet (the v3 profile): flagged "additive" in the table.
ADDITIVE = {
    ("rag_engine.chunking", "ChunkingOptions.v3"),
    ("rag_engine.chunking", "UNICODE_FORMS"),
    ("rag_engine.search", "QUERY_FORMS"),
}

_ROW = re.compile(r"^\| `([\w.]+)` \| `([\w.]+)` \|[^|]*\|[^|]*\|([^|]*)\|", re.MULTILINE)


def _rows() -> list[tuple[str, str, str]]:
    rows = [(m, n, flag.strip()) for m, n, flag in _ROW.findall(DOC.read_text(encoding="utf-8"))]
    assert rows, "no table rows parsed from PUBLIC_API.md"
    return rows


def _documented() -> list[tuple[str, str]]:
    return [(m, n) for m, n, _ in _rows()]


def test_the_additive_flags_match():
    assert {(m, n) for m, n, flag in _rows() if flag == "additive"} == ADDITIVE
    assert ADDITIVE <= {(m, n) for m, n, _ in PUBLIC}


def test_list_matches_public_api_md():
    documented = _documented()
    assert len(documented) == len(set(documented)), "a name is listed twice in PUBLIC_API.md"
    assert sorted(documented) == sorted((m, n) for m, n, _ in PUBLIC)
