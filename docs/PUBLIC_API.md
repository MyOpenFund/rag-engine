# Public API

The names below are the public surface of rag-engine: what other MyOpenFund code may import. Two
repositories import rag-engine today, data-orchestrator (ingestion, spool, payload sync) and
myopenfund-mcp (search, the no-vault local index). The list is what they import, at
data-orchestrator `30ec4dd` and myopenfund-mcp `d38ff3f`, read from `src/` and from their tests,
plus the additions of the v3 profile, which no consumer calls yet (marked *additive*).

**Promise.** Each name stays importable at the path below, and keeps accepting the calls listed
in the contract test, within 0.x. A name is deprecated in one release before it is removed or its
call changes. Changes are additive first. Everything else is internal: a module's `__all__`
(pinned by `tests/test_packaging.py` for another reason, the star imports) or a name without a
leading underscore does not make it public.

**Guard.** `tests/contract/test_public_api.py` imports every name in the table. It checks that
the name's signature still accepts the calls the consumers make, meaning the keyword names and
the number of positional arguments read from their call sites. It also checks that its list
equals this table. A refactor that would break a consumer fails rag-engine CI. Adding a name to
the surface means adding it to both.

## Collections of the v3 profile: `query_form`

A collection is searched in the Unicode form its chunks were stored in, and nothing reads that
form from the collection. The caller that knows the profile passes it.

| profile (`ChunkingOptions.version`) | chunk text | pass to `search`, `hybrid_search`, `evaluate` |
|---|---|---|
| `"v1"` (default), `"v2"` | NFKD, as ChunkNorris writes it | nothing: `query_form="NFKD"` is the default |
| `"v3"` (`ChunkingOptions.v3()`) or a label derived from it (`"v3+..."`) | NFKC (`unicode_form="NFKC"`) | `query_form="NFKC"` |

- `search(query, ..., query_form="NFKC")` puts the query in NFKC for the dense side and the BM25
  side alike. `local.hybrid_search(..., query_form="NFKC")` does the same for the dense side and
  for FTS. `eval.evaluate(..., query_form="NFKC")` and `rag-engine eval --query-form NFKC` also
  record the form in the report, as `query_normalization`.
- **A wrong form degrades the search without any error.** An NFKD query on a v3 collection cuts
  Korean into single jamo for the dense side (23 e5 tokens for `삼성전자 영업이익`, 4 composed).
  Its BM25 terms (`search`, hybrid collections) miss every accented word, French included,
  because the sparse tokenizer splits NFKD words at their accents. FTS (`hybrid_search`, SQLite
  `unicode61 remove_diacritics 2`) still matches accented Latin and Vietnamese words and kanji,
  but misses Korean words and words with voiced kana (`データ`).
- `QUERY_FORMS` is `("NFKD", "NFKC")`. Another value is refused (`SearchError`, `EvalError`). So
  is `"NFKC"` with `normalize_query=False`.
- The default stays `"NFKD"` within 0.x, so v1 and v2 collections are searched as before. The
  contract test pins this default.
- A consumer that records the profile of a collection (data-orchestrator writes `chunking` in
  the spool) keeps the form next to it and passes it at search time.

## Names

| module | name | kind | why the consumers use it | flag |
|---|---|---|---|---|
| `rag_engine` | `__version__` | constant | MCP: the engine version reported by its search tool | |
| `rag_engine.chunking` | `Chunk` | class | MCP builds the chunks it adds to its local index; consumer tests build them (`Chunk(text=, page=)`) | |
| `rag_engine.chunking` | `ChunkingOptions` | class | the chunking profile both pass to the engine | |
| `rag_engine.chunking` | `ChunkingOptions.v2` | constructor | the v2 profile (both) | |
| `rag_engine.chunking` | `ChunkingOptions.v3` | constructor | the v3 profile, composed (NFKC) text | additive |
| `rag_engine.chunking` | `UNICODE_FORMS` | constant | the forms of the chunk text (`ChunkingOptions.unicode_form`) | additive |
| `rag_engine.chunking` | `SUPPORTED_EXTENSIONS` | constant | data-orchestrator: the file types it sends to the chunker | |
| `rag_engine.chunking` | `chunk_markdown` | function | MCP: chunks a filing's Markdown for its local index (`options=`, `title=`, `tokenizer=`; `section=` under `section_context`, additive) | |
| `rag_engine.chunking` | `load_tokenizer` | function | the pinned tokenizer of the token cap (`load_tokenizer(cache_dir, model)`), both | |
| `rag_engine.chunking` | `ocr_available` | function | data-orchestrator: whether OCR can run on this host | |
| `rag_engine.config` | `ConfigError` | exception | caught (MCP), raised (data-orchestrator) for bad settings | |
| `rag_engine.config` | `Settings` | class | the engine settings, built from the MCP's own settings (13 keywords) or defaulted | |
| `rag_engine.config` | `Settings.from_env` | constructor | data-orchestrator: the settings from its environment | |
| `rag_engine.coverage` | `CoverageError` | exception | data-orchestrator: a document the chunker lost lines of, quarantined | |
| `rag_engine.embedding` | `Embedder` | class | MCP: the type of the embedder it holds | |
| `rag_engine.embedding` | `FakeEmbedder` | class | data-orchestrator's parity tool and both test suites (`FakeEmbedder(spec, seed=)`) | |
| `rag_engine.embedding` | `ModelSpec` | class | the model description (`name`, `dim`, `passage_prefix`, `query_prefix`) | |
| `rag_engine.embedding` | `ModelSpec.from_settings` | constructor | the model of the settings, both | |
| `rag_engine.embedding` | `ModelDownloadError` | exception | MCP: the model could not be fetched | |
| `rag_engine.embedding` | `ModelIntegrityError` | exception | MCP: the fetched model failed its pinned check | |
| `rag_engine.embedding` | `ONNX_MODELS` | constant | the pinned ONNX models (`.get(name)`, `.items()`), both | |
| `rag_engine.embedding` | `ONNX_BATCH_SIZE` | constant | MCP tests: the batch size of the ONNX embedder | |
| `rag_engine.embedding` | `OnnxEmbedder` | class | MCP: the query embedder of the no-vault mode (`cache_dir=`, `provider=`, `threads=`) | |
| `rag_engine.embedding` | `make_embedder` | function | the embedder of the settings, both | |
| `rag_engine.ingest` | `ingest_document` | function | data-orchestrator: one document chunked, embedded and written | |
| `rag_engine.local` | `LocalIndex` | class | MCP: the on-disk index of the no-vault mode (`LocalIndex(root, collection=, dim=)`) | |
| `rag_engine.local` | `collection_name` | function | MCP: the local collection name (4 positional arguments) | |
| `rag_engine.local` | `hybrid_search` | function | MCP: dense and FTS search over the local index; `query_form=` for v3 chunks | |
| `rag_engine.schema` | `DERIVED_KEYS` | constant | data-orchestrator: the payload keys the engine derives, never sent as metadata | |
| `rag_engine.schema` | `PAYLOAD_INDEXES` | constant | data-orchestrator: the payload indexes of a collection | |
| `rag_engine.schema` | `RESERVED_KEYS` | constant | data-orchestrator: the payload keys a caller may not set | |
| `rag_engine.schema` | `build_payload` | function | data-orchestrator: a point's payload, as `ingest_document` writes it | |
| `rag_engine.schema` | `date_fields` | function | data-orchestrator: `date`, `date_precision`, `year` of a document | |
| `rag_engine.schema` | `date_interval` | function | MCP tests: the `date_start`/`date_end` of a date | |
| `rag_engine.schema` | `page_for_id` | function | consumer tests: the page used in a point id | |
| `rag_engine.schema` | `point_id` | function | consumer tests: a point's id (frozen algorithm: `doc_id`, page, chunk index) | |
| `rag_engine.search` | `Hit` | class | MCP: one search result; its tests build them (13 fields) | |
| `rag_engine.search` | `SearchError` | exception | MCP: a refused search, mapped to its error codes | |
| `rag_engine.search` | `SearchFilters` | class | MCP: the filters of a search (`doc_ids=`, ...) | |
| `rag_engine.search` | `SearchFilters.from_mapping` | constructor | MCP: the filters of a tool call's JSON object | |
| `rag_engine.search` | `search` | function | MCP: the dense search of a server collection; `query_form=` for v3 collections | |
| `rag_engine.search` | `QUERY_FORMS` | constant | the accepted `query_form` values | additive |
| `rag_engine.sections` | `Section` | class | data-orchestrator: one Item section of a filing (`name`, `kind`, `start`, `end`, `url`) | |
| `rag_engine.sections` | `section_points` | function | data-orchestrator: the points of a sectioned filing, dense and sparse | |
| `rag_engine.select` | `select_diverse` | function | MCP: passed as `hybrid_search`'s `selector` (never called by the MCP itself) | |
| `rag_engine.sparse` | `FastembedBm25` | class | data-orchestrator: the BM25 encoder of hybrid collections; `from_settings` passes its keywords (`avg_len=`) to the constructor | |
| `rag_engine.sparse` | `FastembedBm25.from_settings` | constructor | data-orchestrator: the encoder of the settings (`avg_len=` in its tests) | |
| `rag_engine.spool` | `SpoolError` | exception | data-orchestrator: a spool file it refuses (3 positional arguments) | |
| `rag_engine.spool` | `load_spool` | function | data-orchestrator: a spool loaded into a collection | |
| `rag_engine.spool` | `read_spool` | function | data-orchestrator: a spool file read | |
| `rag_engine.spool` | `write_spool` | function | data-orchestrator: a spool file written (`chunking=` records the profile) | |
| `rag_engine.store` | `COMPANY_INDEXES` | constant | data-orchestrator: the payload indexes of the company collection | |
| `rag_engine.store` | `CollectionLayout` | class | the vectors of a collection (`tenant_field=` for the company one), both | |
| `rag_engine.store` | `CollectionMismatchError` | exception | a collection of another dimension or layout, both | |
| `rag_engine.store` | `CollectionNotFoundError` | exception | MCP: the collection does not exist | |
| `rag_engine.store` | `IndexLocked` | exception | MCP: the local index is held by another process | |
| `rag_engine.store` | `MissingIndexError` | exception | a payload index the collection lacks, both | |
| `rag_engine.store` | `QdrantAuthError` | exception | a refused API key, both | |
| `rag_engine.store` | `QdrantStore` | class | the Qdrant access (`QdrantStore(settings=)`; `client=` in tests), both | |
| `rag_engine.store` | `QdrantStore.from_url` | constructor | MCP tests: a store from a URL | |
| `rag_engine.store` | `QdrantStore.local` | constructor | data-orchestrator tests: a store in qdrant-client's local mode | |

Not imported but relied on, so outside the contract test (a change to any of these is announced
in the CHANGELOG as a consumer-facing change):

- **Data.** The payload keys `ingest_document` and `section_points` write, which both consumers
  read or filter on. The point id algorithm (`point_id`, frozen: changing it moves every stored
  point). The spool file format. The `rag-engine` command line.
- **Fields and attributes read.**
  - `Hit`'s fields, `IngestResult.chunks`, and `SectionPoints.ids`,
    `payloads`, `sparse` and `coverage`.
  - `Settings` fields (`model_name`, `model_dim`, also read on the class, `model_cache`, the
    `sparse_*` fields).
  - `ONNX_MODELS[...].revision` and `.hf`.
  - `Embedder.dim` and `model_revision`; `FastembedBm25.parameters`.
- **`ChunkingOptions` fields** given to `dataclasses.replace(ChunkingOptions.v2(), ...)`:
  `min_chunk_word_count`, `version`, `max_chunk_token_count`, `overlap_tokens` and
  `context_max_tokens`.
- **Methods called on the objects above.**
  - `QdrantStore`: `ensure_collection`, `ensure_payload_indexes`, `check_collection`, `count`,
    `set_payload` and `uses_date_intervals`.
  - `Embedder`: `encode_passage` and `release`. `encode_query` is called by the engine itself;
    the MCP implements it in its own embedders.
  - `LocalIndex`: `add`, `delete`, `count` and `close`.
- **Module attributes data-orchestrator's tests monkeypatch:** `rag_engine.ingest.chunk_file`,
  `rag_engine.store.QdrantClient`, and `rag_engine.embedding.TorchEmbedder` (built as
  `(spec, cache_dir=, revision=)`).

**Reach into qdrant-client.** Both consumers read `QdrantStore.client` and call qdrant-client
directly:

- data-orchestrator `reconcile.py`, `reembed.py`, `stages.py`, `sync_metadata.py` and `vault.py`:
  `scroll`, `collection_exists`, `get_collection`, `update_collection`, `delete`;
- myopenfund-mcp `rag/backend.py`: `facet`, `scroll`.

That access is not part of the surface. It ties those consumers to qdrant-client's own API. A
`scroll_document` / `payload_schema` helper in rag-engine would replace it (deep review
2026-12-03).
