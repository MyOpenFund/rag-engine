# Changelog

All notable changes to rag-engine are recorded here. Versions follow [semantic versioning](https://semver.org).

## Unreleased

### Fixed

- **A Qdrant write survives the keep-alive race.** Qdrant closes an idle keep-alive connection after about
  5 s; a request sent on it in that instant failed with `Server disconnected without sending a response`
  (seen on about 1 document in 600 of a long load, after a slow parse). Two changes, both in `QdrantStore`:
  - A write whose connection was dropped this way is sent once more: each upsert batch, and the count and
    delete of `delete_other_points` and of `set_payload`. Only this error (`httpx.RemoteProtocolError`,
    raised bare or wrapped in qdrant-client's `ResponseHandlingException`) is retried; a timeout, a refused
    connection, a reset connection (`httpx.ReadError`), an HTTP error, or a second drop is raised as before.
    The same error class also covers a response cut short, after which the write may have been applied:
    only idempotent requests are retried. Each retry is logged as a WARNING.
    `RAG_ENGINE_QDRANT_WRITE_RETRIES` (`Settings.qdrant_write_retries`, default 1, `0` turns it off).
  - The client's pool drops a connection idle for 4 s, before Qdrant does (httpx's default is 5 s).
    `RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY` (`Settings.qdrant_keepalive_expiry`, default 4). The store now
    gives qdrant-client a `limits=httpx.Limits(...)` with httpx's other defaults (100 connections, 20 kept
    alive); `httpx` is now a declared dependency. For `localhost` and `127.0.0.1` it gives none, and qdrant-client keeps no idle connection there,
    as before. An injected client is not changed.
- **Reads survive it too**: a search, `existing_doc_ids`, `count` and the look at a collection
  (`check_collection`, `ensure_collection`, `has_date_intervals`, `ensure_payload_indexes`) are sent
  again on the same error only, as many times as a write (`RAG_ENGINE_QDRANT_WRITE_RETRIES`).

## 0.4.0 — 2026-12-27

Hybrid collections on disk by default, the v3 chunking profile (composed text for Korean, Vietnamese and
Japanese), fractions and superscripts kept in the stored text, fewer refusals from the coverage gate, and a
declared public surface. No re-ingestion is needed.

### Upgrading from 0.3.x

- **Upgrade the readers of a hybrid collection before creating one with 0.4.0 defaults.** 0.3.x compares
  `quantization_always_ram`, so its `check_collection` and `ensure_collection` with the default layout
  refuse such a collection (`CollectionMismatchError`). To keep 0.3.x readers, create it with
  `CollectionLayout(quantization_always_ram=True)`. Existing collections work with both versions, until
  the quantised vectors of one are moved to disk: 0.3.x readers then refuse it too.
- **A new hybrid collection answers from disk.** To keep the former placement in RAM, pass the layout given
  under *Changed*.
- `qdrant-client` must be 1.11.3 or later, and the default layout needs a Qdrant server 1.11 or later.
- The chunking labels `"v3"` and `"v3+…"` now belong to the v3 profile: `ChunkingOptions` refuses them on
  other options, which 0.3.x accepted. Rename a label of your own that uses them.
- `query_form` stays `"NFKD"`: change it only for a collection chunked with v3.
- A document's stored text gets its fractions and superscripts back only when it is ingested again; its ids
  and vectors do not change, but for the exceptions under *Fixed* and *Compatibility*.

### Changed

- **A hybrid collection is created on disk by default**: the quantised vectors
  (`CollectionLayout.quantization_always_ram`, now `False`), the dense index (`hnsw_on_disk`, new)
  and the payload indexes (`payload_indexes_on_disk`, new) no longer stay in RAM. On 628,692 points
  of 10-Ks, a whole Qdrant server went from 0.85 to 0.33 GB. For the former placement:
  `CollectionLayout(quantization_always_ram=True, hnsw_on_disk=False, payload_indexes_on_disk=False)`.
  **Caveat:** on 12,472,034 points (16,036 10-Ks), a dense search over the whole collection with
  no filter timed out every time (6 of 6 at 60 s), while a search filtered on one company took about
  1 to 2.5 s; the query-time settings (`hnsw_ef`, rescoring) are not exposed yet. The default layout needs
  a Qdrant server 1.11 or later (payload indexes on disk); only 1.20 is tested.
- **`check_collection` and `ensure_collection` no longer compare `quantization_always_ram`**, so
  moving the vectors of a live collection between RAM and disk does not lock its readers out.
- The coverage check counts with a plain search in place of a regular expression: same counts, and
  about four times faster on long filings.
- `qdrant-client` 1.11.3 or later (was 1.10), for the payload indexes on disk.

### Added

- **The section path in the chunk context** (Backlog RAG 8i, opt-in). `chunk_markdown(...,
  section="Item 7")` and `ChunkingOptions.section_context` (new, default `False`): the section a
  text is cut from follows the title, `"<title> › Item 7 › <headings>"`. Converted filings have no
  `#` headings, so their context was the title alone. `section_points` passes each
  `Section.name`. The version label names it (`section_context` is on if and only if `section`
  is a `+` part of `version`: `"v2+section"`), so a recorded label never hides it, and
  `ingest_document` refuses it. Every existing profile, chunk and collection is unchanged.
  `scripts/filings_eval.py` has the profile `v2s` and prints a paired comparison (questions gained
  and lost, bootstrap of the difference).

- **`docs/PUBLIC_API.md`**: the names data-orchestrator and myopenfund-mcp import, the promise
  that they stay importable and keep accepting the consumers' calls within 0.x, and which
  `query_form` each chunking profile's collections are searched with.
  `tests/contract/test_public_api.py` guards it: imports, call signatures read from the
  consumers' call sites, the table itself, and the `"NFKD"` default of `query_form`.

- **The v3 chunking profile: composed text for Korean, Vietnamese and Japanese.**
  `ChunkingOptions.v3()` is `v2()` with `unicode_form="NFKC"` (new field; `UNICODE_FORMS`): the
  NFKD text of ChunkNorris is composed again before the context and the token cap, fractions kept.
  NFKD Korean was embedded as single jamo (23 e5 tokens for `삼성전자 영업이익`, 4 composed).
  `"NFKC"` is accepted under the label `"v3"` and the labels derived from it only (they start with
  `"v3+"` and name an override: `"v3+min_words=0"`), and they need it, so a label never names two
  text forms; `"v3"` itself also needs the context header and a token cap. `ingest_document` accepts
  `"v3"` and `"v3+…"`. The title is put in NFKC too (fractions kept).
  v1 and v2 chunks are unchanged, so existing collections are untouched; a v3 collection is a new
  collection. Search it with the new `query_form="NFKC"` of `search`, `hybrid_search` and
  `evaluate` (`QUERY_FORMS`; `rag-engine eval --query-form`), recorded in the eval report as
  `query_normalization`. **A wrong `query_form` degrades the search silently**, on the BM25 side
  for every accented word too (French included): the sparse tokenizer splits NFKD words at their
  accents. The default stays NFKD.

- `QdrantStore.ensure_payload_indexes(..., layout=)`: the indexes it creates follow the layout's
  `payload_indexes_on_disk` and `tenant_field` (new: the field by which most searches filter, whose
  points Qdrant stores together). Without `layout`, unchanged.
- `CoverageError.start` and `.end`: the character offsets of the failing section in the
  document's Markdown, also in its message (`None` for a whole document).

### Fixed

- **A base64 image nested in another one no longer costs a page** (v1 and v2): ChunkNorris's
  `cleanup_string` removes each base64 image once, so `data:image/pngdata:image/png;base64,A;base64,B`
  left a whole image behind, which `parse_string`'s own cleanup then removed: a `---` right after
  it opened a YAML header and the text up to the next `---` was lost. The cleanup is now repeated
  until it changes nothing before the `---` rules are applied, at most
  `ChunkingOptions.cleanup_max_passes` times (new, default 32, at least 2; a text that needs more, images nested
  deeper than that, is refused with a `ValueError`); the leftover image is removed too. Texts that
  one cleanup pass does not settle chunk differently: a nested image, or a single image whose
  removal leaves whitespace at an end or three line breaks (an indented line after it may lose
  its indent). No word is lost either way, but for one glued to the base64 text left of a nested
  image: in `;base64,Operating income`, `Operating` reads as base64 and goes with the image.
- **Fractions and superscripts are no longer glued to the number before them** (every format, v1 and
  v2, `LocalIndex` included): ChunkNorris puts each line in Unicode NFKD, so the Fed's "4¼ to 4½
  percent" was stored and served as "41⁄4 to 41⁄2 percent", and "10²" as "102". `Chunk.text` and
  `Chunk.context`, so the payloads, now keep these characters. Only what is stored changes: see
  *Compatibility*.
- **The coverage gate no longer refuses filings that lost nothing.** A line short of its count is
  checked a second time by place: the gate overrules the count when the chunks, read in document
  order, skip no line. The count alone refused 783 of 16,037 real 10-Ks, most of them whole: a paragraph repeated
  inside a longer, windowed one, or two headings of the same words in a row.
- **A paragraph the converter marked as a heading is no longer lost** (`section_points`,
  `demote_lost_headings=True`): its words past `context_max_tokens` were in no chunk, and ChunkNorris
  dropped it whole past `max_chunk_word_count` words with nothing under it, so the gate refused the
  filing. Its section is chunked again with that heading read as a paragraph, and named in
  `coverage["demoted_sections"]`.
- `ensure_payload_indexes` with a layout on disk no longer fails on qdrant-client 1.11.3 for a geo,
  text or bool index (that client has no `on_disk` for them): such an index is created in RAM there.

### Compatibility

But for the characters below, the points of a filing that passed the gate are unchanged (ids, texts,
contexts, coverage): no re-ingestion. The gate's two fixes act only on a section it would have refused.
Fractions and superscripts change the stored `text` and `context` alone. Documents are cut at the same
places and `Chunk.embedded_text` still writes these characters out as NFKD does, so ids, dense vectors
and BM25 terms are the ones of before, the labels `v1` and `v2` keep their meaning, and points ingested
before and after may share a collection. Two exceptions, under v2 only: a title given by the caller that
itself holds such a character is now embedded written out, and a run without spaces longer than the
token cap that holds one is cut at other places than before, which can change its number of chunks (6,000
characters: one more or one less). A point already stored keeps its text until its document is ingested
again.
Existing collections keep working and keep their placement: the new defaults apply to a collection,
or a payload index, being created.

## 0.3.1 — 2026-12-03

### Changed

- **A split table whose head is over its token bound repeats its years row alone (v2)**
  (`ChunkingOptions.repeat_year_row_alone`, `True` in `v2()`, `False` and refused under the `"v1"`
  label): when the head rows of a blank-header table (a label row such as `Year Ended December 31,`,
  then the years row) take more than `repeat_head_max_tokens`, the pieces now repeat the years row
  alone if it fits the bound by itself, where 0.3.0 repeated nothing. Real case: AMZN FY2025's
  commitments table, head 93 + 101 e5 tokens over 120, whose `Leases not yet commenced` row lost
  its years (eval question `amzn-fy25-leases-not-commenced`, now held by one chunk). A head whose
  years row alone is over the bound, or with no years row in the `repeat_head_max_rows` scan,
  repeats nothing, as before. **Only a pure years row is repeated alone**: every non-empty cell a
  period (`2025`, `FY2024`, `Fiscal 2023`, `June 30, 2025`, `December 31,`, `Q4 2024`,
  `2023-2024`, `2024 vs. 2023 % Change`) or a short digit-free label (`Total`, `Thereafter`,
  `(In millions)`; at most `year_row_label_max_words` words and `year_row_label_max_chars`
  characters, two new `ChunkingOptions` fields, `6` and `48` in `v2()`, `None` and refused under the
  `"v1"` label), one cell holding a year. The period words are a fixed vocabulary, not an option.
  A row with an amount, `$`, a lone `%`, a split parenthesis, a dash, a link or a long text is a
  data row that holds a date
  (an equity `Balance as of December 31, 2019` row, an exhibit, a share repurchase or a dividend
  row): the fallback repeats nothing rather than copy it on every piece.

### Known limitation

- A head that fits `repeat_head_max_tokens` is repeated whole as in 0.3.0, closed by the first row
  holding a year whatever it is: a data row with a date within the `repeat_head_max_rows` scan (an
  equity balance row under a blank header) is repeated on every piece. Not changed here (the pure
  years-row rule applies to the fallback only); Backlog follow-up.

### Compatibility

v1 output is unchanged (v1 repeats no row). v2 chunks change only for split blank-header tables
whose head is over `repeat_head_max_tokens` and whose years row fits it: a v2 collection ingested
with 0.3.0 needs a clean re-ingestion to get them; `replace(ChunkingOptions.v2(),
repeat_year_row_alone=False)` keeps the 0.3.0 cut. **The `v2` label names both cuts**: a collection
or a spool that records only `version="v2"` does not tell 0.3.0 chunks from 0.3.1 chunks, so a caller
that records the cut must name `repeat_year_row_alone` in its own label (data-orchestrator does),
and `year_row_label_max_words`/`year_row_label_max_chars` when it changes them from `v2()`.
A repeated years row is one more held copy of its words for the coverage gate: like the repeated
head rows of 0.3.0, it can hide a lost short line made of the same words (`coverage.py`, limits).

## 0.3.0 — 2026-12-03

Company filings: chunking v2 ingestion with its context, a coverage gate, tables that keep their year
row, BM25 sparse vectors, a hybrid named-vector collection and hybrid search, section-aware points, a
spool to embed once and load anywhere, and the passage gate against a Qdrant collection. Everything is
opt-in: v1 chunking, the existing collections (single unnamed vector), `ingest_document` with v1 options
and `search` without `mode` behave as in 0.2.1.

### Compatibility

- **v1 is unchanged**: `ChunkingOptions()` and every v1 golden are byte-identical; point ids stay
  `point_id(doc_id, page, chunk_index)`. One exception, a fix that applies to both profiles: a document
  whose YAML header follows a BOM or ends its lines in CRLF is cut differently on re-ingestion (see
  *A BOM or CRLF YAML header* below).
- `SearchFilters` gains `entity_values` (last field, default `None`): existing filters, question files and
  positional construction are unchanged.
- `RESERVED_KEYS` gains `context`, `section` and `section_kind`: `set_payload` refuses them.

### Delivered

- **Chunking v2 ingestion** (`ingest_document(..., chunking_options=ChunkingOptions.v2(), tokenizer=...)`):
  a v2 profile is accepted (it was refused in 0.2.x); a token-capped profile needs `tokenizer=`. Each v2
  point carries `context` (title and headings, `build_payload(..., context=)`), and the embedded text is
  the context then the text. v1 points are unchanged.
- **Coverage gate** (`rag_engine.coverage`: `missing_lines`, `CoverageError`; `section_points(...,
  max_missing_lines=0, check_digit_lines=True)`): the lines with a letter or a digit that no chunk
  (text or context) holds, counted by occurrence; a line the chunker cut into windows is held when
  consecutive chunks cover it in order. A filing whose section loses more lines than that is refused
  before anything is embedded. `check_digit_lines=False` checks lines with a letter only. Limits: extra
  copies in the chunks (window overlap, a context run that comes back, repeated head rows) can hide a
  lost short line, more likely with digit lines; a lost line made of labels of consecutive chunks (a
  heading then its sub-heading) can be stitched by the windows rule.
- **Hybrid collection layout** (`rag_engine.store`: `CollectionLayout`, `SINGLE`, `COMPANY_INDEXES`):
  a named dense vector and a `bm25` sparse vector with the IDF modifier, int8 scalar quantisation kept
  in RAM, vectors, payload and sparse index on disk. `ensure_collection` and `check_collection` take
  `layout=` and compare every part of it; `QdrantStore.query` takes `using=` and sparse vectors.
  `COMPANY_INDEXES` is a complete list for `ensure_payload_indexes`: `doc_id` and `date` included.
- **Hybrid search** (`search(..., mode="hybrid", layout=, sparse=, candidates=50, rrf_k=60)`,
  `SEARCH_MODES`): a dense and a BM25 request with the same filters, fused on the client by Reciprocal
  Rank Fusion, the rule of `rag_engine.local.hybrid_search`. `Hit.score` is then the fused score.
- **BM25 settings**: `RAG_ENGINE_SPARSE_LANGUAGE`, `RAG_ENGINE_SPARSE_K`, `RAG_ENGINE_SPARSE_B`,
  `RAG_ENGINE_SPARSE_AVG_LEN`, `RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH` (`FastembedBm25.from_settings`,
  `FastembedBm25.parameters`): they belong to the collection, passages and queries use the same values.
- **Torch passages pinned to the query side's revision** (`TorchEmbedder(..., revision=None)`,
  `model_revision` on every embedder): `make_embedder` loads a model of `ONNX_MODELS` with the commit the
  onnx backend is pinned to (`SentenceTransformer(revision=...)`), and no revision for any other model. Before,
  the torch backend loaded whatever snapshot of the repository the Hub or the cache held, so two hosts could
  embed one collection from different files unnoticed. `OnnxEmbedder.model_revision` is the pinned commit
  (`None` for a model fastembed defines), `FakeEmbedder.model_revision` is `None`.
- **Section-aware points** (`rag_engine.sections`: `section_points`, `Section`, `SectionPoints`,
  `SECTION_KINDS`): a filing's Markdown cut at its sidecar's sections (which must tile it), each section
  chunked alone, every point carrying its `section` and `section_kind`, behind the coverage gate.
- **Per-section source document** (`Section.url`, optional, last field, default `None`): a section with
  its own source document (an exhibit filed apart from the primary document) gives its points that
  `source_url`, in the place of the metadata's; the other sections keep the metadata's, and `document_url`
  (the primary document) is never changed. `Section` built positionally, and sections without a `url`, give
  the same payloads as before. `source_url` stays caller metadata, not a reserved key.
- **Spool** (`rag_engine.spool`: `write_spool`, `read_spool`, `load_spool`, `SpoolError`, `SPOOL_FORMAT`,
  `SPOOL_REASONS`): the points of one filing in one pickle-free `.npz` with its model, chunking, sparse
  parameters and layout, validated when written and read, and refused at load when it does not fit the
  target collection or is not what the caller expects. Loading rewrites the document in place: after
  the upsert, its points the spool does not hold are deleted (`QdrantStore.delete_other_points`).
- **Passage gate against a Qdrant collection** (`scripts/filings_eval.py --qdrant-collection NAME
  --doc-id-map FILE`): the filings set scored on an existing collection with the same
  `evaluate_passages` and span rules, `--mode {hybrid,dense,all}`, `--filters {none,cik,cik+year,all}`
  (CIK and filing year from the payload), and two gates on hybrid hit@10 without filters:
  `like-for-like` (`--gate-min-hit10` 0.741 minus `--gate-tolerance` 0.03) and `full`
  (`--gate-full-min` 0.65); `--gate` picks the one that sets the exit code (0 pass, 4 fail, 2 refused: a `null` in the map, a
  mapped filing with no point in the collection, ...); the gate lines carry `n` and `k`, and a warning
  when `k` or the question file is not the reference the 0.741 was measured on.
  `eval/filings_v2_doc_ids.json` holds the 20 eval ids, their production ids left `null` for the pilot.
- **`SearchFilters.entity_values`**: filters the payload field `entity_value` (a company's CIK), in Qdrant
  and in the local index.
- **BM25 sparse encoder** (`rag_engine.sparse`: `SparseEncoder`, `FastembedBm25`, `SparseModel`, `SPARSE_MODELS`; settings `RAG_ENGINE_SPARSE_MODEL`, default `Qdrant/bm25`, and `RAG_ENGINE_SPARSE_MODEL_REVISION`): fills the `bm25` sparse vector of a hybrid collection (server-side IDF). Passages carry the saturated term frequency (`passage_embed`), queries a weight of 1.0 per term (`query_embed`), same tokenisation (language `english` by default, `k`, `b`, `avg_len` are keywords). The files fastembed reads (`config.json` and the stopword lists) are pinned to revision `22b8d2af71a76161e18dd432d2cee0eefa66e412` and checked by SHA-256 and size before they are read, like the dense ONNX files.
- **Split tables keep their year row (v2)** (`ChunkingOptions.repeat_first_row_when_blank_header`, bounded by `repeat_head_max_rows` and `repeat_head_max_tokens`; `True`, `3` and `120` in `v2()`, off in v1): when a table split under the token cap has a blank header row (MarkItDown's tables of converted filings), pieces now repeat the head rows through the years row (`19xx`/`20xx`) after the separator; the repeated copies count against `max_chunk_token_count`, and a head over `repeat_head_max_tokens` is not repeated. The two `chunk-split` eval questions are to be re-measured on the pilot. v1 output is unchanged, and so is v2 for any table whose header has a non-blank cell or that is not split.
- **A BOM or CRLF YAML header no longer makes a heading of its last key** (both profiles): the closing `---` of a header after a byte order mark, or ending in `\r`, is now a thematic break, as it already was without them (0.2.1).
- **Filings evaluation v2** (`eval/filings_v2.jsonl`, 92 questions; measured with the 0.2.1 chunker fix, v2/section hybrid hit@10 0.741, results in `eval/filings_README.md`): the v1 set audited question by question (`eval/filings_v2_AUDIT.md`) and extended with retrieval-difficulty levels, table spans carrying their year row, two-filing questions, every alternative answering passage of the 20 filings (self-labelled table rows included), French/English twins, two `chunk-loss` questions on text the section cut loses and two `chunk-split` questions whose table row v2 cuts from its years. v1 and its published numbers are unchanged.
- **Gap spans** (`rag_engine.eval.SPAN_GAP`, `span_held`, `span_parts`): a span holding `[...]` is held by a passage that holds each of its fragments, in order (a table's year row, then its answer row). A span without `[...]` scores exactly as before.
- **Two optional question fields** (`rag_engine.eval`, read by `evaluate_passages` only): `span_match` (`"any"`, the default and the 0.2.0 behaviour, or `"all"`: every span, or every group of alternative spans written as a list inside `expected_spans`, must be found among the first `k` passages; `Question.span_groups`) and `difficulty` (`"easy"`, `"medium"`, `"hard"`). `PassageResult` carries `difficulty` and `language`; `PassageReport.groups(attribute)` splits a report by kind, difficulty or language. Existing question files load and score as before.
- `scripts/filings_eval.py` prints and writes hit@5, hit@10 and MRR@10 by difficulty and by language; `scripts/check_filings_eval.py` checks that every expected filing holds a span, verifies the `absent:` terms of abstentions, takes `--require-difficulty`, prints with `--report` where every span and its wording occur in other filings, measures the retrieval-difficulty factors with `--difficulty` (a contradicting label fails), and with `--reachable v1,v2` reports a question no chunk of its filings can answer (`chunk-loss` and `chunk-split` exempt); `scripts/filings_eval.py --exclude-tag TAGS` prints the headline table again without the questions carrying those tags.

## 0.2.1 — 2026-11-26

A text-loss fix in the Markdown path of the chunker, for both profiles (v1 and v2).

### Fixed

- **Text that starts with `---` lost its first page** (`chunk_markdown`, and `chunk_file` for `.md`, `.txt` and `.pptx`). ChunkNorris's `MarkdownParser.parse_string` reads a string that starts with `---` (once stripped) as YAML front matter and drops everything up to the next `---` line. Filings converted to Markdown have `---` page breaks, and a section cut at an offset often starts on one: on twenty 10-Ks cut by section, 2.4 % of the words were lost (Amazon about 5 %, Alphabet up to 5.8 %, Meta up to 4.8 %), the first page of 54 section pieces. The runs of dashes a text starts with are now removed, with the whitespace and BOM around them, before the parser sees it (after ChunkNorris's own clean-up, so a `---` left by a removed base64 image counts too).
- **A line glued to a rule, or a rule under a rule, lost its words.** ChunkNorris reads a line that starts with `---` or `===` under a non-blank line as a setext underline and drops it whole, text glued to the rule included (`---UNITED STATES`, a page break glued to the next line in converted filings); a second rule under the first replaced the heading the first had made, losing that line. A glued rule is now split from its text, and the text is checked again (`--- ---foo`: what is left is itself a rule); a rule under a rule is separated from it by a blank line (code fences left alone).
- Only dashes and whitespace are removed, never a word; a text neither case applies to is chunked exactly as before (the v1 output of 0.2.0 is unchanged for it). On the same twenty 10-Ks the words lost by the parser go from 2.4 % to none.

### Changed

- **YAML front matter is now kept as plain text.** 0.2.0 dropped it silently (ChunkNorris read it as metadata, which rag-engine never used). Its closing `---` is a thematic break: the last key does not become a heading.

### Known limit

- A pure `---` directly under a paragraph is still a setext underline: the paragraph becomes a heading, as in 0.2.0. In v2 a long heading is cut by `context_max_tokens` in the `context`, and the words past the cut are in no chunk (as in 0.2.0).

### Compatibility

- **Indexes built with 0.2.0 from section cuts, or from any Markdown that starts with `---` or has rules glued to text, should be rebuilt**: their chunks miss text. Chunks of other documents are unchanged.

## 0.2.0 — 2026-11-26

An index on the user's own disk with a hybrid search, an opt-in second chunking profile, a diversity selection kept off by default, and a passage-level evaluation on SEC filings. Everything is opt-in: nothing changes for the existing collections, for `ingest_document` or for `search`.

### Compatibility

- **`ChunkingOptions()` is the v1 profile and its output is unchanged**: the chunks of the default options were verified byte-identical to those of 0.1.0. The new option fields are off by default, and `version="v1"` is refused when any of them is set, so the label cannot misstate the cut.
- **Nothing changes for existing collections or for `ingest_document`.** `ingest_document` now refuses a `chunking_options` whose `version` is not `"v1"` (`ValueError`, before the file is read): its payload has no place for `Chunk.context`, so a v2 chunk would lose its headings. Moving a collection to v2 needs a clean re-ingestion of its document set; that re-ingestion is not part of this release.

### Delivered

- **Chunking v2, opt-in** (`rag_engine.chunking`):
  - New fields of `ChunkingOptions`, all off by default: `max_chunk_token_count` (hard maximum of tokens of an embedded chunk, context included), `table_rows_per_chunk` (rows per piece of a long table; only with `max_chunk_token_count`, refused otherwise), `context_header` (each chunk carries its path of headings), `overlap_tokens` (overlap between the windows of one over-long block), `context_max_tokens` (at most half of the cap; only with `context_header`), and `version` (`"v1"` or `"v2"`, a label a collection records).
  - `ChunkingOptions.v2()`: `max_chunk_token_count=480` (the 512-token window of e5-base minus the special tokens and a margin for the `"passage: "` prefix), `overlap_tokens=32`, `context_max_tokens=120`, `context_header=True`, `table_rows_per_chunk=None` (a long table is split by tokens, its header row and separator line repeated in every piece).
  - `Chunk.context` (`"<title> › <h1> › <h2> …"`, `None` without `context_header`) and `Chunk.embedded_text` (the context, a blank line and the text; the text alone without a context): what a chunk is embedded and token-counted as.
  - `chunk_markdown(text, *, options=None, title=None, tokenizer=None)`: chunk a Markdown string, no file involved; `title` is the first element of the context.
  - `load_tokenizer(cache_dir, model_name)`: the `tokenizer.json` of a pinned model, fetched alone at the pinned revision and checked against its SHA-256 and size (`ModelIntegrityError`) before it is read.
  - `chunk_file(..., tokenizer=None)`: needed when `max_chunk_token_count` is set (`ValueError` without it), ignored otherwise; the context then starts with the file name without its extension.
- **CoreML provider** (`rag_engine.embedding`): `OnnxEmbedder(provider="coreml")` opts into Apple's CoreML execution provider, the CPU provider staying as the fallback for the operators it cannot run; where CoreML is not available the session falls back to the CPU without a word. Its parity with the CPU vectors was **not measured**: use it for local indexes only, never for a collection searched with CPU vectors. `provider="cpu"` stays the default; any other value is a `ValueError`. `OnnxEmbedder.provider` names the provider asked for.
- **Local Qdrant store** (`rag_engine.store`): `QdrantStore.local(path)`, a store on qdrant-client's local mode persisted in a folder, without a server and without reading the environment. The folder is locked while the client is open: a second open, from this process or another, raises `IndexLocked` (a new `StoreError`). Local mode keeps no payload index and has no locking of its own: the caller serialises access.
- **Local index and hybrid search** (`rag_engine.local`, extra `local`):
  - `LocalIndex(root, *, collection, dim)`: Qdrant local mode under `root/qdrant` and an SQLite FTS5 table under `root/fts.sqlite3` (WAL), written together; SQLite is the record of what is served. `add(doc_id, chunks, vectors, payload, *, first_index)` stores the text as given and writes the point ids an ingestion into a server would give; re-adding a document with fewer chunks leaves its surplus chunks, so a replacement calls `delete(doc_id)` first. A string that cannot be encoded as UTF-8 (a lone surrogate) in `doc_id`, a text, a context or the payload is a `StoreError` before anything is written. `delete`, `doc_ids`, `count`, `close`; a context manager. **One client per folder**.
  - `hybrid_search(query, *, index, embedder, filters, limit, candidates=50, rrf_k=60, selector=None, max_terms=64)`: the production `search` on the dense side and BM25 on the FTS side, `candidates` deep each (`DEFAULT_CANDIDATES`), under the same `SearchFilters`, fused by Reciprocal Rank Fusion with `k = 60` (`DEFAULT_RRF_K`, Cormack, Clarke and Büttcher 2009). `selector` receives the fused candidates and their stored vectors.
  - `fts_query(text, *, max_terms=64)`: the words of a query as an FTS5 MATCH string that cannot be read as FTS5 syntax, joined by `OR`; only the first `max_terms` distinct words are kept (`DEFAULT_MAX_TERMS`), so a 200,000-word query costs no more than a short one.
  - `collection_name(model_name, model_revision, chunker_version, provider)`: one collection per embedding setup, so vectors of another model, revision, chunker or provider are never mixed.
  - Scale: qdrant-client advises against local mode above about **20,000 points**, the practical ceiling of a local index (about twenty 10-Ks under v2); beyond it, use a Qdrant server.
- **Diversity selection** (`rag_engine.select`, extra `graph`): `select_diverse(hits, vectors, limit, *, threshold=0.65, keep_top=0, time_limit=2.0, ...)` runs the Supported Diversity of eigenmind 0.2 on the cosine graph of the candidates, then fills up by fused rank; it plugs into `hybrid_search` as `selector=`. **Off by default**: on the filings evaluation it returned the hybrid ranks at the default threshold 0.65, and did worse whenever it selected (higher thresholds). `time_limit` accepts any positive finite real number, NumPy scalars included.
- **Extras**: `local` (`myopenfund-rag-engine[onnx,ingest]`: the ONNX backend and the parsers, no server) and `graph` (`eigenmind>=0.2,<0.3`; the 0.1 API was removed in 0.2).
- **Passage-level evaluation** (`rag_engine.eval`): the optional question field `expected_spans` (1 to 3 short verbatim texts of the answer; ignored by `rag-engine eval`), `span_hit(text, spans)` (NFKD, case, white space and typography folded), `evaluate_passages(questions, run, *, k=10, bootstrap_resamples=1000, interval_min_questions=20)` with `PassageReport`, `PassageResult` and `PassageAbstention`: hit@n and MRR@n with intervals over the questions; a passage counts only when it comes from an expected document.
- **Filings question set**: `eval/filings_v1.jsonl`, 48 questions (43 answering, 5 abstentions) on the 10-Ks of five issuers, fiscal years 2022 to 2025, with `scripts/check_filings_eval.py` and `scripts/filings_eval.py`; see `eval/filings_README.md`. Its results are **provisional, pending the owner's validation of the set**, and its caveats are listed there.

## 0.1.0 — 2026-11-25

First version: ingestion, the two embedding backends, filtered search, and the evaluation of that search.

### Delivered

- **Settings** (`rag_engine.config`): `Settings.from_env()` reads the environment when it is called, never at import; every value is validated, and the Qdrant API key is never printed.
  - `RAG_ENGINE_QDRANT_TIMEOUT` (`Settings.qdrant_timeout`, default 60): the seconds a request to Qdrant may take, a positive finite number (an `int` or a `float` in direct construction). `QdrantStore` reads it when it is built from the settings or from the environment; an explicit `timeout=` wins (`QdrantStore(..., timeout=None)` and `from_url(..., timeout=None)` now mean "the one of the settings"). 60 was the built-in constant, `DEFAULT_TIMEOUT`, so nothing changes for a caller that sets neither. qdrant-client counts whole seconds and rounds a fraction up.
- **Payload schema and point ids** (`rag_engine.schema`): the payload and the deterministic ids the data-orchestrator already writes (schema v1), plus the two derived date keys of schema v2 (see "Date intervals" below). An id is derived from the `doc_id`, the page and the chunk index only.
- **Qdrant store** (`rag_engine.store`): connection, strict collection check or creation (`ensure_collection`), batched writes that report how many points were written before a failure, authentication refusals reported as `QdrantAuthError`.
  - `QdrantStore.check_collection(name, dim)`: the read-only check of a reader. It raises `CollectionNotFoundError` (a new `StoreError`) when the collection does not exist and never creates it, `CollectionMismatchError` when it is not one unnamed cosine vector of size `dim` (the check and the words of `ensure_collection`, the distance included), `QdrantAuthError` on HTTP 401 or 403, and lets every other error through as the client raised it. A search service calls it once at start; it works with a read-only API key (checked on Qdrant 1.20.0: with such a key `ensure_collection` is refused with HTTP 403 as soon as it has to create). `ensure_collection` is unchanged and is the method of a writer.
  - Documented: `qdrant-client` itself imports `fastembed` when that package is installed, so importing the store in an install with the `onnx` extra loads the ONNX runtime, `huggingface_hub` and `tokenizers`.
- **Payload indexes** (`rag_engine.schema.PAYLOAD_INDEXES`, `QdrantStore.ensure_payload_indexes`): keyword indexes on `doc_id`, `source_code`, `doc_type`, `language` and `corpus`, an integer index on `year`, a datetime index on `date`. They are what the search filters rely on. The call creates the missing indexes only, can be repeated, works on a collection that already holds points without rewriting any, and refuses with `CollectionMismatchError` a field already indexed with another kind instead of replacing that index. A `date` that is not a full date (`2016-03`, `2016`, empty, null, absent) is never an error; such a point matches no date range.
  - Documented, as checked on Qdrant 1.20: a value an index cannot read leaves the point stored and searchable, but invisible to a filter on that field (a `year` stored as `"2016"` or `2016.5`, a keyword field stored as a number); the date forms the datetime index reads and those it does not; the value types to check before indexing an existing collection.
  - Documented: the returned list names the fields a create call succeeded for (concurrent callers may each report all of them; local mode always does), and the `points` count of an index is not a check to read right after the creation — count through a filter.
  - Corrected: the documentation said that Qdrant refuses `2016` or `2016-03` as a date bound. The REST API does (HTTP 400); through the Python client `"2016-03"` is a validation error of the client, and `"2016"` is accepted and read as a Unix timestamp (`1970-01-01T00:33:36Z`). `rag_engine.search` accepts only a `datetime.date` or `YYYY-MM-DD` for that reason.
- **Embedders** (`rag_engine.embedding`): the `Embedder` interface, the PyTorch backend (`TorchEmbedder`, extra `torch`), the ONNX backend (`OnnxEmbedder`, extra `onnx`: fastembed on the ONNX runtime, without PyTorch), and a deterministic `FakeEmbedder` for tests. The passage and query prefixes of the model are applied in one place.
- **Pinned and verified ONNX model**: `ONNX_MODELS` pins the ONNX export of `intfloat/multilingual-e5-base` to one Hugging Face revision (`d128750597153bb5987e10b1c3493a34e5a4502a`), with the size and the SHA-256 of every file loaded for the model (`OnnxModel.files`: `onnx/model.onnx`, `config.json`, `special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json`) — the files parity was measured with; the tokenizer decides the vectors as much as the weights do. `OnnxEmbedder` fetches that revision itself (`huggingface_hub.snapshot_download`) and hands the directory to fastembed; with the files in the model cache it makes no request to the Hub. Before the model is built every one of these files is hashed and compared with the table (the four small files at every load; the ONNX file, about one second, once per process for the same path, size and modification time): a different file raises `ModelIntegrityError`, naming the file and both hashes. A model of the table is always loaded from the table, even if fastembed lists the same name; a model only fastembed lists is used as before, with a warning that its files are not pinned or verified. When the files cannot be downloaded, `ModelDownloadError` says which files, from where, and that `RAG_ENGINE_MODEL_CACHE` can point at a directory filled beforehand. Both errors derive from `RagEngineError`.
  - The tokenizer and configuration files are hashed every time an `OnnxEmbedder` is built. They were hashed once per process for a given path, size and modification time, like the ONNX file: a small file altered in place, with the same size and its modification time put back, was accepted by a second embedder of the same process. Only the hash of the 1.1 GB ONNX file is still kept.
  - Documented, in the README and on `OnnxEmbedder`: the check protects against a changed or damaged download and against another export or tokenizer than the one parity was measured with; it does not protect against someone who can write to the model cache while the service runs. On a server the model cache is a dedicated directory, set with `RAG_ENGINE_MODEL_CACHE` and mounted read-only for the service once filled; unset, it is a directory under the system's temporary directory.
- **ONNX backend on CPU, with a thread setting**: the session is created with the CPU execution provider only. New setting `RAG_ENGINE_ONNX_THREADS` (`Settings.onnx_threads`, default unset: the ONNX runtime decides), passed by `make_embedder` to `OnnxEmbedder(threads=...)`; in a container with a CPU limit, set it to the limit.
- **Backend parity**: `RAG_ENGINE_BACKEND=onnx` is meant for a service that embeds search queries against passages embedded with `torch`. A test (marker `models`, CI job `parity`) compares the two backends on 50 fixed multilingual texts and on a small search; it fails below `RAG_ENGINE_PARITY_MIN` (new setting, default 0.999). Measured for `intfloat/multilingual-e5-base`: minimum cosine above 0.99999999 for passages and for queries, identical top-5 rankings. `rag_engine.embedding.cosine_parity` is the measure. The test runs through the pinned and verified files, checks that a copy with one byte changed, in the ONNX file or in `tokenizer.json`, is refused before any inference, and the CI job keys its model cache on the pinned revision and has a time limit.
- **Chunking** (`rag_engine.chunking`): `chunk_file` for PDF, DOCX, XLSX, CSV, PPTX, TXT and MD (extra `ingest`), with an explicit OCR mode (`auto`, `always`, `never`), explicit OCR languages and explicit chunker options.
- **Ingestion** (`rag_engine.ingest`): `ingest_document` chunks one file, embeds its chunks and writes one point per chunk. For the same file and metadata it writes exactly the points the previous pipeline wrote (ids, payloads, vectors): a golden fixture captured from that pipeline pins it.
- **Search** (`rag_engine.search`): `search(query, *, collection, store, embedder, filters=None, limit=None, max_limit=None, normalize_query=True)` embeds the query and returns the closest chunks as `Hit` objects, best first, in one request (`QdrantStore.query`).
  - `SearchFilters`: `source_codes`, `doc_types`, `languages`, `doc_ids` (lists), `date_from`, `date_to`, `corpus`. Fields are combined with AND, the values of a list with OR. Checked at construction: a bare string instead of a list and an empty list are refused (`None` is "no restriction"); an unknown value simply returns nothing.
  - Dates: both bounds inclusive, whole days in UTC; the upper bound is sent as "before the next day", so a document stored with a time of day stays in its day. A bound is a `datetime.date` or a `YYYY-MM-DD` string and nothing else: `"2016"` or `"2016-03"` raise a `SearchError` instead of reaching qdrant-client, which reads `"2016"` as a Unix timestamp. A chunk without a full `date` is left out as soon as a bound is set.
  - `limit` defaults to 10 and may not exceed `max_limit` (default 50): above it the search is refused with an error naming the maximum, never capped silently. `search` reads no settings; the caller passes `settings.search_limit` and `settings.search_max_limit`.
  - The query is put in Unicode NFKD before it is embedded (`normalize_query=True`), the form the chunker stores and embeds the chunks in. Checked on the tokenizer of `intfloat/multilingual-e5-base`: no effect in French, German, Spanish or Greek; in Japanese (voiced kana), Korean and Vietnamese only the NFKD query is cut into the tokens of the stored passages.
  - A query must hold at least one letter, number, symbol or punctuation mark (Unicode categories L, N, S, P), as given and once normalised: a query made only of combining marks, zero-width, format or control characters is refused ("the query has no searchable character"). Numbers, symbols and tickers (`2016`, `€`, `$AAPL`) and punctuation alone (`???`) are accepted.
  - A string that cannot be encoded as UTF-8 (a lone surrogate, which a JSON escape such as `"\ud800"` gives) is refused with a `SearchError` naming the field — a filter value, `corpus`, the query or the collection — instead of failing later inside the Qdrant client.
  - `Hit`: `text`, `score`, `doc_id`, `title`, `date`, `source_code`, `doc_type`, `language`, `page` (`None` without pages), `chunk_number`, `corpus`, plus `point_id` and the full `payload`; `to_dict()` for JSON.
  - `SearchFilters.from_mapping(mapping)`: the filters of a JSON-like mapping, as a tool of an MCP server or a question file provides them. A missing key and a `None` value are "not set"; a key that is not a field raises a `SearchError` naming every unknown key and listing the fields, where `SearchFilters(**mapping)` raises a bare `TypeError`; the values are checked as the constructor checks them. The evaluation reads the filters of a question with it (same messages as before).
- **Search evaluation** (`rag_engine.eval`): `load_questions(path)` reads a JSON Lines question file (`id`, `question`, `expected_doc_ids`, optional `filters` with the field names of `SearchFilters`, optional `kind`, `tags`, `language`, `rationale`) and checks it strictly: a duplicate id, an empty `expected_doc_ids`, an unknown field or filter, a bad date, a question that holds nothing to search for once put in NFKD raise an `EvalError` naming the line. `evaluate(questions, *, collection, store, embedder, k=10, chunk_limit=50, max_limit=None, normalize_query=True, bootstrap_resamples=1000, interval_min_documents=20)` runs the search for every question and returns an `EvalReport`; `format_report` prints it, `to_dict()` / `to_json()` hold every detail.
  - Scoring is on documents: `chunk_limit` chunks are asked for and collapsed into documents, each at the place of its best chunk; the metrics look at the first `k`. Per question: the rank of the best-placed expected document, hit@1, hit@k, the reciprocal rank (0 beyond `k`), recall@k. The misses come with the three best documents returned and their titles.
  - Aggregates (`Aggregate`), per `kind`, per tag, for the headline and for all questions pooled: the number of questions and of distinct expected documents, the means over the questions, and the means over the documents (`per_document`: the questions of one document averaged first), since the questions of one document are correlated.
  - Intervals: the kinds and the headline get a 95% interval of the per-document hit@1, hit@k and MRR, from resampling the documents with replacement (standard library `random`, fixed seed `BOOTSTRAP_SEED`, `bootstrap_resamples` draws). A group with fewer than `interval_min_documents` documents gets none and is marked `few_documents`.
  - Headline: `EvalReport.headline` is the kinds asked without filters, per document; a kind with a question that carries filters is a filtered kind (`filtered_kinds`), kept out of it, because filters that leave fewer than `k` documents make hit@k and recall@k true by construction. `EvalReport.overall` stays the pooled mean of all scored questions and is labelled as such. The text report prints the kinds first, then the headline, then the pooled line, with a legend; rates to two decimals, exact values in the JSON.
  - Equal scores: the chunks returned are ordered by score, `doc_id` and `chunk_number` before they are collapsed, so the same chunks always give the same ranking; a question whose hit@1 or hit@k hangs on the order of documents of exactly the same score is marked `tied_at_decision`, and the report counts them. Ties at the edge of the chunk budget remain Qdrant's choice.
  - `chunk_limit` may not exceed the search maximum (refused, not lowered), nor `k` exceed `chunk_limit`. When the chunks hold fewer than `k` documents the report counts the questions concerned, and those among them that used the whole chunk budget.
  - A question none of whose expected documents is in the collection is reported under `not_in_collection` and left out of the metrics instead of being counted as a miss; partially absent documents are listed, and recall counts the documents present. The lookup is one batched pass before any search: new `QdrantStore.existing_doc_ids(collection, doc_ids)`.
  - The report records what it ran with: collection, `k`, `chunk_limit`, model, backend, query prefix and normalisation, the path and SHA-256 of the question file, the resampling parameters, the engine version.
  - `rag_engine.search.is_searchable(text, *, normalized=False)`: the rule of a query (one letter, number, symbol or punctuation mark), as given or in its NFKD form, as a public function; the harness uses it instead of a private name.
  - Fixed: the line of the text report that names the question file is cut so that the whole line fits 110 characters, keeping the end of the path (the file name) after an ellipsis. It used to cut the path alone to 110 characters, from its end: with a long path the line exceeded the width of the report and lost the file name.
- **Command line** (`rag_engine.cli`, console script `rag-engine`): `rag-engine eval --questions FILE --collection NAME [--k 10] [--chunk-limit 50] [--backend torch|onnx] [--output report.json] [--fail-under-hit-at-k X] [--bootstrap-resamples 1000] [--allow-empty]` builds the store and the embedder from the environment (`Settings.from_env()`), prints the report and optionally writes it as JSON. Exit code 0; 1 when `--fail-under-hit-at-k` is given and not met; 2 when the evaluation could not run (arguments, settings, question file, unreachable server, missing collection or backend, a collection of another dimension or with named vectors, a collection without any expected document, a failure midway). `rag-engine --version`.
  - `--fail-under-hit-at-k` looks at the headline (the kinds asked without filters, per document), not at the pooled mean.
  - The dimension of the collection is checked against `RAG_ENGINE_DIM` before the embedding model is loaded; a collection with named vectors is refused with a message that says so.
  - A collection that holds none of the expected documents is an error (exit code 2) instead of an empty report with exit code 0; `--allow-empty` runs the evaluation all the same, with a warning.
  - The collection check of the command is `QdrantStore.check_collection`. It now also refuses a collection whose distance is not cosine (Dot, Euclid, Manhattan), with a message that names the distance found, exit code 2: the copy of the check the command had did not look at the distance, and reported scores that were not cosines.
  - Documented: `RAG_ENGINE_MODEL_CACHE` in the README section of the command, and the download of about 1.1 GB on the first run with the `onnx` backend.
- **Analytical questions**: `eval/analytical_v2.jsonl`, 91 questions on the content of the policy core (72 answerable, 4 with a false premise, 15 the corpus cannot answer), each checked against the documents; 424 documents named; 184 requirements, 94 of them either-of groups. A fact that several documents state is an either-of group of all the documents found to state it (the £895 billion target of `an-23`: thirteen documents), `must_not_include` holds, for a scored question, only statements the documents show to be false (for a question the corpus cannot answer: the answer from memory, which must not be asserted from the corpus), and the rationales claim no exclusivity over the corpus; `eval/README.md` lists the four questions that the one-group-per-document rule leaves stricter than the documents (`an-26`, `an-29`, `an-38`, `an-48`). The texts read were those of the live catalogue URLs, not the ingested copies; there was one verification pass and an independent second check of 16 questions. `eval/README.md` gives the measured limits of the batch (87 questions name the bank, 65 give a year; two (bank, doc type) cells and the years before 2003 never appear in a requirement; 65 pairs of questions share a required document) and says which numbers to read.
  - Twelve of the fifteen questions that abstain (`an-71` to `an-82`) have a true answer that the collection does not carry: five on a central bank that is not in it (tag `absent-bank`: Riksbank, Czech National Bank, Bank of Korea, Swiss National Bank, Norges Bank) and seven on a period or a document missing for a bank that is (tag `coverage-gap`: Bank of Japan, Bank of Canada, Bank of England, Federal Reserve); two are French. A bank outside the collection is not enough, since another bank's minutes can report its decision (`an-55`, `an-57`): the questions ask for a named dissenter, a vote split, the argument of a paragraph or a cell of a table. Each rationale gives the true answer and the address of its source on the bank's own site. The absence was checked in the manifests and in the text of 773 of the 2,566 documents of the scope (for each question, the minutes, accounts, reports and press-conference documents of the six banks for the month of the fact and the two that follow: 177 documents); the other 1,793 were not read, and `eval/README.md` says so.
- **Question files** (`eval/`, kept in the source distribution, not in the wheel): `eval/known_item_v1.jsonl`, 797 automatic known-item questions on the policy core of the central-bank corpus (PDF documents of types A1, A2, A3, B1, E1, F1 of six central banks; 12 documents per bank and doc type, a stratified sample whose averages are per cell, not corpus-weighted; all documents are English, so the French questions measure cross-lingual retrieval). `eval/make_known_item.py` (standard library only) builds it from the corpus manifests, deterministically for a seed.
  - Four kinds: `title` (a real title, the wording of the bank), `label` (a catalogue label made by the scraper, told by its ISO date: 158 of the 194 titles of the sample), a description by bank, type and date in English and in French, and that description with filters.
  - The words of a doc type are a table per (bank, doc type), with a default per doc type: the ECB documents of type B1 are the combined decisions and statement, not transcripts; its E1 documents are staff projections; the E1 of the Federal Reserve is the Monetary Policy Report of the Board to the Congress.
  - What a date is the date of is a table per (bank, doc type) (`meeting`, `publication`, `period`, `unknown`), with its evidence in `eval/README.md`; the wording follows it (`… of 20 June 2012`, `…, published in October 2025`), in natural French as well, and every question is tagged `date-meaning:`. A date is never stated more precisely than the manifest knows it (a date on 1 January is read as a year, a first of the month as a month).
  - No French question is a French prefix on an English title: a document that only its title describes has an English description only.
  - Equivalent documents: a question about an ECB decision or statement also expects the combined document of the same day, and a question about the combined document its parts, in every kind; the `doc_types` filter of `described+filters` admits the types of every expected document. 72 questions are concerned.
  - Every `described+filters` question is tagged with the number of documents of the scope that pass its filters (`filter-candidates:1`, `2-3`, `4-10`, `>10`): for 183 of the 210 at most ten pass, so only hit@1 and MRR are informative for that kind.
  - Every document that fits an ambiguous question is expected, or the question is left out.
  - `eval/fixtures/` holds a 13-document corpus and 13 questions on which the test suite checks the exact metrics, among them a tie of two documents of the same score. See `eval/README.md`.
- **Question format v2** (`rag_engine.eval`): seven optional fields, for questions on the content of the documents. A file that uses none of them is read and scored exactly as before: same results, same text report, and every key of the JSON report keeps its name, its value and its place (keys were added, none changed).
  - `expected_behavior`: `"answer"` (the default), `"correct_premise"` or `"abstain"`. `essential_ids` and `acceptable_ids`: two lists of documents without a common one; `expected_doc_ids` is then the two together, may be left out, and if given must name the same documents in any order (an `EvalError` with the line otherwise). `expected_doc_ids` may be empty only for a question that abstains. `must_include`, `must_not_include`: lists of non-blank strings. `run_unfiltered`: a boolean, `true` only on a question with filters. Unknown fields are still refused. `Question` exposes all of them.
  - `essential_any_of`: groups of documents that carry the same fact; the answer needs any one document of each group. A *requirement* is one document of `essential_ids` or one group (`Question.requirements`), satisfied when one of its documents is among the first `k`; a requirement whose documents are all absent from the collection is left out. A document is in one group at most and in neither of the two other lists; the members of the groups are expected documents. Per result: `essential_any_of`, `requirements_present`, `requirements_satisfied`. A question states its essential documents as soon as one of `essential_ids`, `essential_any_of` and `acceptable_ids` is present, even as an empty list: `"essential_any_of": []` alone means what `"essential_ids": []` alone means.
  - The loader also refuses a key given twice in one object, a document id with a space before or after it, a text in both `must_include` and `must_not_include`, and a `kind` that ends with `#unfiltered`.
  - `must_include` and `must_not_include` are **carried, not scored**: the engine returns documents and writes no answer. They are validated and written for each question in the JSON report, so that one file serves this harness and a scorer of the answers a client generates.
  - Essential metrics: per question `essential_recall_at_k` (the share of its requirements satisfied among the first `k`) and `all_essential_at_k`; `None` for a question that does not state its essential documents or has no requirement to look for, and such a question is left out of the means, not counted as zero. Every aggregate carries them (`Aggregate.essential`, an `EssentialAggregate`): `all_essential_at_k`, **always the share of questions** (with `all_essential_questions`), `essential_recall_at_k` as the mean over the questions, `pooled_essential_recall_at_k` over the requirements (`requirements_satisfied` / `requirements`), and on the kinds and the headline `question_intervals`, 95% intervals from resampling the questions (at least `interval_min_questions` of them, default 20, a new argument of `evaluate`). The text report prints these, each defined in one line of its legend. `per_document`, `intervals` and `few_documents` are kept in the JSON report with their first meaning (means over the documents of the requirements, where a question counts once per document) and are no longer printed. hit@1, hit@k, MRR and recall@k are unchanged and look at the expected documents, essential and acceptable alike: an acceptable document at rank 1 is a hit.
  - A question with more requirements than `k` can never have them all among the first `k`: it is marked (`essential_unreachable`), counted per group and in the summary, and listed in the text report. `k` is bounded by `chunk_limit`, itself by the search maximum.
  - Per question next to per document: in a report of the second version, the first table is followed by the same lines as means over the questions, with a legend that says which to read, and by the questions that expect more documents than `k` (`expected_beyond_k` per result and in `summary`): their recall@k cannot reach 1. A first table wider than 110 characters puts its intervals on a line of their own.
  - `run_unfiltered`: the question is scored a second time without its filters. The second result is kept in `EvalReport.unfiltered_reruns` under `<id>#unfiltered`, in a kind of its own (`<kind>#unfiltered`) that is asked without filters and therefore in the headline, with the tags of its question and `unfiltered-rerun`. It is not counted in the kind of its question, nor in `overall`, which counts each question once. `EvalReport.filter_effect` and a table of the text report compare the two runs of these questions (hit@1, hit@k, MRR, essential recall).
  - A question that abstains is searched, never scored, and left out of every mean, of the headline, the kinds, the tags and the behaviours, whether it lists documents or not. The documents it lists are context documents (`acceptable_ids`, or `expected_doc_ids` alone); an essential document or a group on such a question is an `EvalError` with the line. `EvalReport.abstentions` gives the first document returned, its score, the number of documents ranked at or above each of `score_levels` (new argument of `evaluate`, default `DEFAULT_SCORE_LEVELS` = 0.7, 0.75, 0.8, 0.85, 0.9; `--score-levels` on the command line), and how many of the context documents are among the first `k` (`context_doc_ids`, `absent_context_doc_ids`, `context_at_k`). `EvalReport.top_scores` gives the lowest, median and highest top score of the scored questions, to compare with. No threshold is applied and nothing passes or fails. A `correct_premise` question is scored on its documents like any question; `EvalReport.by_behavior` gives one aggregate per expected behaviour that is scored, and the table of the text report keeps a line for `abstain` with its count.
  - JSON report, added keys: `metrics.by_expected_behavior`; `essential` in every aggregate; `unfiltered_reruns`, `filter_effect`, `abstentions` at the top; `unfiltered_reruns`, `abstentions`, `essential_unreachable` in `summary`; `score_levels` in `parameters`; per result `expected_behavior`, `essential_ids`, `acceptable_ids`, `must_include`, `must_not_include`, `essential_present`, `essential_recall_at_k`, `all_essential_at_k`, `essential_unreachable`, `rerun_of`, `essential_any_of`, `requirements_present`, `requirements_satisfied`, `expected_beyond_k`; `interval_min_questions` in `parameters`; `expected_beyond_k` in `summary`; in every `essential`: `all_essential_questions`, `requirements`, `requirements_satisfied`, `pooled_essential_recall_at_k`, `question_intervals`, `few_questions`; per abstention `context_doc_ids`, `absent_context_doc_ids`, `context_documents_at_k`.
  - `rag-engine eval` no longer refuses, as "the wrong collection", a file whose questions all abstain, with or without context documents.
- **`rag-engine eval-check`** (`rag_engine.eval_check`): `rag-engine eval-check --questions FILE [--manifests GLOB ...] [--doc-types TYPE ...] [--mime TYPE ...] [--k 10]` checks a question file without any collection, model or setting. It prints the questions per kind, tag, expected behaviour and language, how many carry filters and are scored again without them, how many abstain, how many scored questions have how many requirements and expected documents, the question texts used twice (their number and the first ten), the kinds that mix questions with and without filters (such a kind is kept whole out of the headline), and the questions with more requirements, or more expected documents, than `k`. Its first line is cut to 110 characters whatever the path of the file. With `--manifests` (JSON Lines catalogue files with `doc_id`, `mime_type`, `doc_type`), every document named is looked up and the missing ones are listed with the questions that name them; `--doc-types` and `--mime` also report the documents outside the scope that was ingested. Exit code 0, or 2 for a file that breaks a rule, a document not found, an unreadable manifest. `check_questions`, `load_catalogue` and `format_check` are the functions behind it.
  - `eval/fixtures/questions_v2.jsonl`: 13 questions on the fixture corpus that use every new field, with exactly known values (an acceptable document first, thirteen essential documents for `k = 10`, filters that leave an essential document out, two either-of groups, two second runs, a premise to correct, abstentions with and without context documents).
- **No telemetry from the ONNX runtime by default.** onnxruntime (1.32.0, official Linux wheel) sends telemetry unless told otherwise: its import creates a device identifier and an event store under `$HOME/.cache/Microsoft/DeveloperTools/.onnxruntime/` and connects to `mobile.events.data.microsoft.com:443`. It reads `ORT_DISABLE_TELEMETRY` when it is imported, not when a session is created. `import rag_engine` now sets `ORT_DISABLE_TELEMETRY=1` when the variable is not set (`os.environ.setdefault`: a value the user gave, `0` included, is kept), before any module of the engine can import the runtime, and the `onnx` backend sets the same default before it imports fastembed. Measured behind a proxy that refuses and records every request, with a complete model cache: four `CONNECT` to that host in 75 seconds with the variable forced to `0`, none with the default of the engine, and nothing written under `$HOME`. A process that imports `qdrant_client` (which imports `fastembed` when it is installed), `fastembed` or `onnxruntime` before `rag_engine` is not covered, and a tool that sorts imports alphabetically produces that order: `import rag_engine` then warns once (`RuntimeWarning`, when `onnxruntime` is already loaded and the variable is not set), and a service should export the variable, and `HF_HUB_OFFLINE=1` once its model cache is filled. The tests of the repository set the variable themselves (first statement of `tests/conftest.py`, and the `env` of the CI workflow): their helper modules imported `qdrant_client` before the engine, and with the `onnx` extra installed a test run left the telemetry on.
- **Errors** (`rag_engine.errors`): every exception class of the engine derives from `RagEngineError`: `ConfigError`, `StoreError` with `QdrantAuthError`, `CollectionMismatchError` and `CollectionNotFoundError`, `UnsupportedFormatError`, `SearchError`, `EvalError`, `ModelIntegrityError` and `ModelDownloadError`. `ConfigError`, `UnsupportedFormatError`, `SearchError` and `EvalError` are also `ValueError`. The README lists them with the module and the case of each, and, for a caller that builds a service, the errors that are not `RagEngineError`: the `UnexpectedResponse` of the Qdrant client (404 for a missing collection, 400 for a vector of another dimension, 422 for a name the server does not accept, as answered by Qdrant 1.20.0), its `ResponseHandlingException` for a server that cannot be reached, `ImportError` for a missing extra, `RuntimeError` for an embedder used after `release()`.
- **Packaging**: light base install (`qdrant-client>=1.10`, the first release with the query API; `numpy`), optional extras (`fastembed` bounded to the minor version the parity test passed on, `>=0.9,<0.10`), `py.typed` marker, `__all__` in every module, console script `rag-engine`. The package root exposes `__version__` only.
  - The guarantee on imports is stated as what the engine controls: its modules import no embedding backend and no parser at import time, and `torch` is never imported unless the torch backend is built. `qdrant-client` itself imports `fastembed` when that package is installed, so the former wording ("no heavy dependency is loaded") was false in an install with the `onnx` extra, and the test of it failed there. The test now records who imports what: it fails when a module of the engine imports a backend or a parser, when `torch`, `sentence-transformers` or a parser is loaded at all, or when `fastembed` is loaded by anything but `qdrant-client`; it passes in the light, `ingest` and `torch,onnx` installs.
  - `onnx` extra: `huggingface_hub>=0.20` is declared. The ONNX backend imports it (`snapshot_download`) and only received it through fastembed; 0.20 is the lower bound of fastembed 0.9 and has every argument the backend uses.
  - `torch` extra: `sentence-transformers>=6,<7`, the major version parity was measured on (6.3.0). It was unbounded although the stored vectors depend on it. The bound admits 6.0.0 to 6.3.0 and later 6.x releases, and leaves out 5.x (up to 5.7.0, August 2026) and 7.x: an environment that still holds 5.x is upgraded when the extra is installed. Raise it only after `pytest -m models` has passed on the new version. The cache directory is passed as `cache_folder`, the name `SentenceTransformer` takes in 6.0 as in 6.3; a test of the real model checks that loading through it reports nothing deprecated.
  - Tests: the suite no longer reads the settings of the host (`QDRANT_*`, `RAG_ENGINE_*`, `ENABLE_OCR`, `TESSDATA_PREFIX` are taken out of the environment for the run; `RAG_ENGINE_IT_QDRANT_URL`, `RAG_ENGINE_IT_QDRANT_API_KEY`, `RAG_ENGINE_MODEL_CACHE` and `RAG_ENGINE_PARITY_MIN` reach the tests of their marker only), so a `QDRANT_PORT=abc` of the developer breaks nothing. It no longer depends on the order of the tests: two identical searches are compared on ids and order exactly and on scores within 1e-6, because qdrant-client's local mode answers the first query of a fresh collection about 1e-8 away from the later ones. The test of an altered ONNX file removes its 1.1 GB copy when it ends instead of leaving it in pytest's temporary directory for three runs.

- **Date intervals: payload schema v2** (`rag_engine.schema`, `rag_engine.search`, `rag_engine.store`). A document known to the month or to the year only (stored at the first day of its period, with `date_precision`) is now found by any date range that touches its period, and a search can ask for the undated documents.
  - **Payload.** `build_payload`, and therefore `ingest_document`, writes two more keys when the metadata holds a readable `date`: `date_start` and `date_end`, derived from `date` and `date_precision` by `date_interval` (`day`: the day; `month`: the first to the last day of the month; `year`: 1 January to 31 December; absent, null or any other value: a day). Both are RFC 3339 strings at midnight UTC, and `date_end` is the last day itself, included. They come after every key of version 1, whose values and order do not change. A document without a readable date gets neither. `date_precision` and `date_kind` are ordinary metadata, copied as given. New names: `PAYLOAD_SCHEMA_VERSION` (2; the name of the layout, not stored in the points), `DERIVED_KEYS`, `DATE_PRECISIONS`, `date_interval`, `date_interval_fields`.
  - **Indexes.** `PAYLOAD_INDEXES` gains datetime indexes on `date_start` and `date_end`; `ensure_payload_indexes` creates them on a collection that does not have them, without rewriting a point.
  - **Search.** New parameter `date_filter_mode` of `search` (setting `RAG_ENGINE_DATE_FILTER_MODE`, `Settings.date_filter_mode`): `interval` keeps a chunk when `date_start <= date_to` and `date_end >= date_from`, or when its `date` is in the range; `legacy` is the filter on `date` sent until now, unchanged; `auto`, the default, is `interval` on a collection where `date_start` and `date_end` are both indexed and `legacy` on any other. The store reads the payload schema of the collection (`QdrantStore.has_date_intervals`, one read request) and keeps the answer for `date_filter_refresh` seconds (parameter of `search`; setting `RAG_ENGINE_DATE_FILTER_REFRESH`, default 300; `0` asks every time), so a collection upgraded while a service runs is followed within that time, without a restart. Each change of mode is logged once. A search without a date bound sends no extra request.
  - **Nothing is lost on a collection that is half upgraded.** The interval filter keeps the legacy condition as a second way in, so a chunk that has a `date` and no interval yet passes as before. For every range and whatever part of a collection has its intervals, the chunks the legacy filter returns are returned.
  - **Undated documents.** `SearchFilters.include_undated` (default `False`; a strict boolean, accepted by `from_mapping`): with a date bound, the chunks without any readable date pass too, in both modes. Without a bound it changes nothing.
  - **`QdrantStore.set_payload(collection, doc_id, fields)`** sets payload keys on every point of a document and returns their number (0, and no write, for a document without points). No vector is sent, read or rewritten. A `None` removes the key. The reserved keys (`doc_id`, `filename`, `chunk_number`, `ingestion_date`, `text`, `page`) are refused with `ReservedKeyError`, a new `StoreError` that is also a `ValueError`. It must not run alongside an ingestion of the same document (it counts, then writes).
  - **A date is changed with `date_fields`.** `rag_engine.schema.date_fields(date, date_precision=None, *, year=...)` returns the four keys a search reads (`date`, `date_precision`, `date_start`, `date_end`: `DATE_KEYS`) and `year` when it is given. `set_payload` refuses, with `DateFieldsError` (a `StoreError` and a `ValueError`), a call that sets one of the four without the others or an interval that is not the one of the date and precision of the same call: written apart, they left a document found under a date it no longer had. `date_fields(None)` withdraws a date and its interval. `year` is neither derived nor checked; left out, the points keep theirs.
  - **`auto` adds no failure point.** When the read of the collection fails or times out, a search with a date bound is sent with the last answer known for the collection, or with the legacy filter; one WARNING per change of state; the read is tried again after `date_filter_retry` seconds (parameter of `search`; setting `RAG_ENGINE_DATE_FILTER_RETRY`, default 30). `QdrantStore.uses_date_intervals` is that reading; `has_date_intervals` raises.
  - **Strict mode.** A collection that refuses a filter on a field without an index (HTTP 400) raises `MissingIndexError`, a new `StoreError` that names the field and `ensure_payload_indexes`, from `set_payload`, `query` (a search forced to `interval` mode without the two indexes) and `existing_doc_ids`.
  - **Documented:** the engine's reader of `date` is not the one of Qdrant; the supported input is `YYYY-MM-DD`, a date with a time counts for its UTC day, and the few forms one reads and the other does not are listed in the README.
  - **Tests.** A dated corpus with adversarial documents (a year document at the edge of a range, a month document and a one-day range inside it, a garbage precision, datetime strings with offsets, every way of having no date), several hundred ranges and an oracle in plain Python, in local mode and on a real Qdrant 1.20, on collections of version 1, version 2, half upgraded and unindexed; an upgrade step by step under a running reader, with the vectors compared byte for byte. The golden capture of the previous pipeline (`expected.json`) is unchanged; `expected_v2_keys.json` pins the two keys added to its points.
  - **What a caller of an earlier commit sees.**
    1. Every payload written from now on has `date_start` and `date_end` when its metadata has a readable `date`. `Hit.payload` shows them; no field of `Hit` changes.
    2. Metadata that sets `date_start` or `date_end` is refused by `build_payload` and `ingest_document` with a `ValueError` (they were copied like any other key).
    3. `ensure_payload_indexes` creates two more indexes and returns their names: `['date_start', 'date_end']` on a collection that had the seven earlier ones, where it returned `[]`.
    4. Once those two indexes exist on a collection, a search with a date bound in the default mode uses the intervals. Results can only grow: the month and year documents whose period touches the range. `date_filter_mode="legacy"` keeps the earlier answers exactly.
    5. A search with a date bound in the default mode reads the collection info once per `date_filter_refresh` seconds: one more read request. If that read fails (a store double that has no `get_collection`, a server error, a timeout), the search is sent with the legacy filter and a warning is logged. `date_filter_mode="legacy"` or `"interval"` sends the query alone, as before.
    6. `SearchFilters` has one more field, `include_undated`, the last one: `dataclasses.asdict`, `fields` and the message of an unknown filter list it; `FILTER_FIELDS` of the evaluation too. A question file may use it; a report shows it only when it is `true`, so the reports of the existing question files are byte for byte the same.
    7. `Settings` has three more fields (`date_filter_mode`, `date_filter_refresh`, `date_filter_retry`) and three more variables; an invalid value is a `ConfigError` like any other.
    8. Unchanged: point ids, vectors, every earlier payload key and its order, the signature and defaults of every earlier argument of `search`, `SearchFilters`, `ingest_document` and `QdrantStore`, and the answers of a search on a collection that has no index on `date_start` and `date_end`.

### Differences from the previous engine

For a valid document and valid metadata the points written are the same. What differs:

- **OCR languages are explicit.** The previous engine used every language found in the tessdata directory. The languages are now a value the caller passes (`ocr_languages`, from `RAG_ENGINE_OCR_LANGUAGES`, default `eng`). To keep the previous result on a host with several languages installed, list them, for example `eng+fra`.
- **Invalid UTF-8 is replaced, not dropped.** In a `.txt` or `.md` file, each invalid byte sequence becomes `�` (U+FFFD) and a warning is logged; the previous engine dropped those bytes silently. The chunks that contain such bytes differ from the ones ingested before.
- **OCR switches are read at each call.** `ENABLE_OCR` and `TESSDATA_PREFIX` are read each time a file is chunked; the previous engine read `ENABLE_OCR` once, at import. With `ocr="always"`, a `TESSDATA_PREFIX` set to the parent of a `tessdata` folder is now corrected too, whatever `ENABLE_OCR` says.
- **Reserved payload keys in the caller's metadata are refused.** Metadata that sets `filename`, `chunk_number`, `ingestion_date`, `text` or `page`, or a `doc_id` different from the document's, raises `ValueError` before the file is read. The previous pipeline accepted such metadata without a word: its own `filename`, `chunk_number`, `ingestion_date`, `text` and `page` replaced the caller's, and a `doc_id` in the metadata replaced the document's in the payload. A `doc_id` equal to the document's id is accepted, as the vault source sends it.
