#!/usr/bin/env python
"""Passage-level evaluation of the local index on SEC filings: chunking x retrieval.

For a directory of Markdown filings (``<doc_id>.md`` and a sidecar ``<doc_id>.json`` holding
``company`` or ``title``, ``form`` and ``date``) and a question file with ``expected_spans``
(``eval/filings_README.md``), the script builds one local index per chunking profile (v1 and v2) in
a temporary directory (``--profiles``, default v1 and v2; ``v2s`` is v2 with the section path in
the context, Backlog RAG 8i), runs every question through dense, hybrid and hybrid + eigenmind retrieval,
and prints hit@5, hit@10 and MRR@10 with intervals, the seconds each 10-K took to index, and the
milliseconds each search took. It then applies the two decision rules of the plan::

    v2 >= v1 on hit@10 (hybrid), and
    eigenmind is the default only if hybrid+eigenmind beats hybrid on hit@10 with an interval
    that does not overlap the interval of hybrid (otherwise it stays off).

Run it::

    python scripts/filings_eval.py FILINGS_DIR eval/filings_v1.jsonl --backend onnx
    python scripts/filings_eval.py FILINGS_DIR QUESTIONS --backend fake      # smoke test, no model
    python scripts/filings_eval.py FILINGS_DIR QUESTIONS --cuts document,section

``--cuts section`` chunks each Item section of a filing on its own, as the no-vault MCP indexes
(``myopenfund_mcp.filings.indexer.document_chunks``): the Markdown is cut at the boundaries the
sidecar's ``sections`` gives (``[{"name", "start", "end"}]``, character offsets into the Markdown,
the ``FilingDocument.sections`` of company-corpus), the text outside every section is cut at them
too, and each piece is chunked alone, so no chunk spans two sections. Its rows are labelled
``<profile>/section``; ``--cuts document`` (the default) chunks the whole Markdown at once.

``--exclude-tag chunk-loss`` prints the headline table a second time without the questions carrying
one of the tags (and writes it as ``excluding`` in the JSON): the same runs, fewer questions. The
first table always scores every question, as their ``difficulty`` stays as measured.

``--backend fake`` embeds with a hash-based ``FakeEmbedder`` and counts tokens by words: it checks
the plumbing, its numbers mean nothing. Every threshold is an option; the sweeps
(``--sweep-threshold``, ``--sweep-keep-top``, ``--sweep-solver``) add one eigenmind row per
combination.

**The gate against a Qdrant collection** (``--qdrant-collection NAME``) scores the same questions on
a collection that already exists (the production hybrid collection, ``company-e5b-v2``) instead of
local indexes: no FILINGS_DIR, nothing is built, created or written::

    python scripts/filings_eval.py eval/filings_v2.jsonl --qdrant-collection company-e5b-v2 \
        --doc-id-map eval/filings_v2_doc_ids.json --gate like-for-like --mode all --filters all

The store, the dense model and the BM25 encoder come from ``Settings.from_env()`` (``QDRANT_URL``,
``QDRANT_API_KEY``, ``RAG_ENGINE_BACKEND``, ``RAG_ENGINE_MODEL_CACHE``, the ``RAG_ENGINE_SPARSE_*``
settings); the collection is checked (never created) with the hybrid ``CollectionLayout()``.
``--doc-id-map`` maps each eval document id to its production ``doc_id``: a hit counts when its
payload ``doc_id`` is the mapped id of an expected filing (``evaluate_passages`` and the span rules
are unchanged). ``--mode`` is ``hybrid`` (default), ``dense`` or ``all``; ``--filters`` is ``none``
(default), ``cik`` (the CIKs of the question's expected filings, payload ``entity_value``),
``cik+year`` (plus their filing years, as date bounds) or ``all``. Two gates read hybrid hit@10
without filters: ``like-for-like`` (``--gate-min-hit10`` 0.741 minus ``--gate-tolerance`` 0.03) and
``full`` (``--gate-full-min`` 0.65); both are printed, ``--gate`` chooses the one that sets the exit
code: 0 when it passes, 4 when it fails.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import re
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

from rag_engine.chunking import Chunk, ChunkingOptions, chunk_markdown, load_tokenizer
from rag_engine.config import Settings
from rag_engine.embedding import Embedder, FakeEmbedder, ModelSpec, make_embedder
from rag_engine.errors import RagEngineError
from rag_engine.eval import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_INTERVAL_MIN_QUESTIONS,
    PassageReport,
    Question,
    evaluate_passages,
    load_questions,
)
from rag_engine.local import DEFAULT_CANDIDATES, DEFAULT_RRF_K, LocalIndex, collection_name, hybrid_search
from rag_engine.search import Hit, SearchFilters, search
from rag_engine.select import DEFAULT_THRESHOLD, select_diverse
from rag_engine.store import CollectionLayout

#: The chunking profiles compared, by label.
PROFILES: dict[str, Callable[[], ChunkingOptions]] = {
    "v1": ChunkingOptions,
    "v2": ChunkingOptions.v2,
    # v2 with the section path in the context (Backlog RAG 8i): "<title> › Item 7 › ...". It
    # differs from v2 with the section cut only: a whole document has no section name.
    "v2s": lambda: replace(ChunkingOptions.v2(), section_context=True, version="v2+section"),
}
#: The paired comparisons ``decisions`` prints: (before, after) profiles.
PAIRED = (("v2", "v2s"),)
#: The seed of the paired bootstrap of a difference (questions resampled; ``--resamples`` draws).
PAIRED_SEED = 8
#: How a filing is cut before chunking: whole (``document``) or one Item section at a time (``section``).
CUTS = ("document", "section")
#: The depth of the passages scored (hit@5 and hit@10 are read from it).
DEFAULT_K = 10
#: The smallest ``k`` the table can be printed with: it reads hit@10.
MIN_K = 10
#: The metric the two decision rules read.
DECISION_METRIC = "hit_at_10"
#: The depth of that metric (``MIN_K`` keeps every run at least this deep).
DECISION_DEPTH = 10
#: The question attributes the breakdown tables split every row by.
BREAKDOWNS = ("difficulty", "language")
_FAKE_SPEC = ModelSpec(name="fake", dim=16, passage_prefix="passage: ", query_prefix="query: ")

#: The gate against Qdrant (spec 5.7 and B2). Like-for-like: the local v2/section hybrid hit@10 ...
DEFAULT_GATE_MIN_HIT10 = 0.741
#: ... minus what the Qdrant BM25 tokeniser may cost against SQLite FTS5.
DEFAULT_GATE_TOLERANCE = 0.03
#: Full: inside the big collection, every other filing a distractor (the local interval's lower bound).
DEFAULT_GATE_FULL_MIN = 0.65
#: The two gates; ``--gate`` names the one that sets the exit code.
GATES = ("like-for-like", "full")
#: The exit code of a gate that fails.
GATE_FAILED = 4
#: The retrievals scored on Qdrant, the gated one first.
QDRANT_MODES = ("hybrid", "dense")
#: The payload filters derived from a question's expected filings, the gated one (none) first.
FILTER_KINDS = ("none", "cik", "cik+year")
#: What the 0.741 was measured on (``eval/filings_README.md``, Results of v2): ``k`` and the first 12
#: hex digits of the sha256 of ``filings_v2.jsonl``. Another ``k`` or file warns that the like-for-like
#: threshold no longer compares like with like (``--gate-reference-sha256`` for a new reference).
GATE_REFERENCE_K = 10
DEFAULT_GATE_REFERENCE_SHA256 = "ada062c38036"
#: The exit code of a refused run (bad map, absent filing, missing collection): one line on stderr.
REFUSED = 2


class EvalInputError(ValueError):
    """An input this script refuses (question file, filings, doc-id map, collection contents,
    options). ``--qdrant-collection`` turns it into one stderr line and :data:`REFUSED`; any other
    exception, a bug included, keeps its traceback."""


#: The doc_id a hit of a production document outside the map is scored under: never an eval id.
UNMAPPED_PREFIX = "unmapped:"


class _WordTokenizer:
    """Counts a word as a token: the stand-in of the model tokenizer with ``--backend fake``."""

    def encode(self, text: str) -> list[str]:
        return text.split()


@dataclass(frozen=True)
class Filing:
    """One filing: its id, Markdown text and the metadata of its sidecar."""

    doc_id: str
    text: str
    title: str
    form: str
    date: str
    #: ``(name, start, end)`` of each Item section (sidecar ``sections``), ``None`` when not given.
    sections: tuple[tuple[str, int, int], ...] | None = None


@dataclass
class Row:
    """One line of the table: a chunking x a retrieval, with what it cost."""

    chunking: str
    retrieval: str
    report: PassageReport
    seconds_per_filing: float
    ms_per_search: float
    chunks: int
    params: dict[str, Any] = field(default_factory=dict)
    #: The same run scored without the questions of the excluded tags (``--exclude-tag``), or ``None``.
    excluding: PassageReport | None = None


def filing_title(company: str, form: str, report_date: str | None, filed: str | None) -> str:
    """The title the no-vault MCP gives a filing's chunks, which is their context (embedded and
    FTS-indexed): ``<company> <form> for the period ended <report_date>, filed <filed>``, ISO
    dates, a missing date leaving its clause out. It mirrors ``myopenfund_mcp.filings.indexer.
    filing_title`` (ruling R40): keep the two in step, or the eval no longer measures what ships."""
    title = f"{company} {form}"
    if report_date:
        title += f" for the period ended {report_date}"
    if filed:
        title += f", filed {filed}"
    return title


def load_filings(directory: str | Path) -> list[Filing]:
    """Every ``<doc_id>.md`` of ``directory`` with its ``<doc_id>.json`` sidecar, sorted by id.

    The sidecar holds ``form`` and ``date`` (the filing date, ``YYYY-MM-DD``), both required, and
    ``company`` (the SEC name, e.g. ``AMAZON COM INC``) or ``title``. With ``company``, the title is
    built as the MCP builds it (``filing_title``, with the optional ``report_date``); a ``title``
    given too must equal it. It may hold ``sections`` (a list of ``{"name", "start", "end"}``,
    character offsets into the Markdown) for ``--cuts section``. ``ValueError`` names the file when
    one is missing or malformed, or the directory holds no filing.
    """
    root = Path(directory)
    filings = []
    for path in sorted(root.glob("*.md")):
        sidecar = path.with_suffix(".json")
        if not sidecar.is_file():
            raise EvalInputError(f"{path}: no sidecar {sidecar.name} (company or title, form, date)")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        missing = [key for key in ("form", "date") if not isinstance(meta.get(key), str)]
        if missing:
            raise EvalInputError(f"{sidecar}: missing or not a string: {', '.join(missing)}")
        title = _title(sidecar, meta)
        text = path.read_text(encoding="utf-8")
        sections = _sections(sidecar, meta, len(text))
        filings.append(Filing(path.stem, text, title, meta["form"], meta["date"], sections))
    if not filings:
        raise EvalInputError(f"{root}: no Markdown filing")
    return filings


def _title(sidecar: Path, meta: dict[str, Any]) -> str:
    company, title = meta.get("company"), meta.get("title")
    if not isinstance(company, str):
        if isinstance(title, str):
            return title
        raise EvalInputError(f"{sidecar}: missing or not a string: title or company")
    report_date = meta.get("report_date") if isinstance(meta.get("report_date"), str) else None
    built = filing_title(company, meta["form"], report_date, meta["date"])
    if title is not None and title != built:
        raise EvalInputError(f"{sidecar}: title {title!r} is not the MCP title {built!r} of its company")
    return built


def _sections(sidecar: Path, meta: dict[str, Any], length: int) -> tuple[tuple[str, int, int], ...] | None:
    raw = meta.get("sections")
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise EvalInputError(f"{sidecar}: 'sections' must be a list of {{name, start, end}}")
    out = []
    for item in raw:
        ok = (
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and all(type(item.get(key)) is int for key in ("start", "end"))
        )
        if not ok or not 0 <= item["start"] <= item["end"] <= length:
            raise EvalInputError(f"{sidecar}: bad section {item!r} (name, 0 <= start <= end <= {length})")
        out.append((item["name"], item["start"], item["end"]))
    return tuple(out)


def section_pieces(text: str, sections: Sequence[tuple[str, int, int]]) -> list[tuple[str | None, str]]:
    """``text`` cut at the boundaries of ``sections``, as the no-vault MCP cuts a filing.

    The same rule as ``myopenfund_mcp.filings.indexer.document_chunks``: sections in order of
    start, each clipped to start after the previous one, the text before, between and after them
    kept as pieces without a name, blank pieces dropped.
    """
    pieces: list[tuple[str | None, int, int]] = []
    cursor = 0
    for name, start, end in sorted(sections, key=lambda s: s[1]):
        start, end = max(start, cursor), min(end, len(text))
        if start >= end:
            continue
        if start > cursor:
            pieces.append((None, cursor, start))
        pieces.append((name, start, end))
        cursor = end
    if cursor < len(text):
        pieces.append((None, cursor, len(text)))
    return [(name, text[start:end]) for name, start, end in pieces if text[start:end].strip()]


def filing_chunks(filing: Filing, *, options: ChunkingOptions, tokenizer: Any, cut: str) -> list[Chunk]:
    """The chunks of ``filing``: the whole Markdown at once (``document``) or section by section."""
    if cut == "document":
        return chunk_markdown(filing.text, options=options, title=filing.title, tokenizer=tokenizer)
    if filing.sections is None:
        raise EvalInputError(f"{filing.doc_id}: --cuts section needs 'sections' in the sidecar")
    chunks: list[Chunk] = []
    for name, piece in section_pieces(filing.text, filing.sections):
        # As the MCP will once it adopts the section context: the piece's section name, None for
        # the text outside every section (ignored by a profile without section_context).
        chunks.extend(
            chunk_markdown(piece, options=options, title=filing.title, tokenizer=tokenizer, section=name)
        )
    return chunks


def label_of(profile: str, cut: str) -> str:
    """The chunking label of a row: the profile, with ``/section`` for the per-section cut."""
    return profile if cut == "document" else f"{profile}/{cut}"


def build_index(
    root: Path,
    filings: Sequence[Filing],
    *,
    label: str,
    embedder: Embedder,
    tokenizer: Any,
    model_name: str,
    cut: str = "document",
) -> tuple[LocalIndex, float, int]:
    """Chunk, embed and write ``filings`` with the profile ``label`` and the ``cut``; returns the
    index, the mean seconds per filing and the number of chunks."""
    options = PROFILES[label]()
    name = collection_name(model_name, "eval", f"{label}-{cut}", "cpu")
    index = LocalIndex(root / f"{label}-{cut}", collection=name, dim=embedder.spec.dim)
    chunks_total = 0
    started = time.perf_counter()
    for filing in filings:
        chunks = filing_chunks(filing, options=options, tokenizer=tokenizer, cut=cut)
        if not chunks:
            continue
        vectors = embedder.encode_passage([chunk.embedded_text for chunk in chunks])
        payload = {"title": filing.title, "doc_type": filing.form, "date": filing.date}
        index.add(filing.doc_id, chunks, vectors, payload, first_index=0)
        chunks_total += len(chunks)
    seconds = (time.perf_counter() - started) / len(filings)
    return index, seconds, chunks_total


def retrievals(
    index: LocalIndex,
    embedder: Embedder,
    *,
    k: int,
    candidates: int,
    rrf_k: int,
    thresholds: Sequence[float],
    keep_tops: Sequence[int],
    solvers: Sequence[str],
    time_limit: float,
) -> dict[str, tuple[Callable[[Question], list[Hit]], dict[str, Any]]]:
    """The retrievals to compare, by name, each with its parameters: dense, hybrid and one
    hybrid+eigenmind per combination of the sweeps."""

    def dense(question: Question) -> list[Hit]:
        return search(
            question.question,
            collection=index.collection,
            store=index.store,
            embedder=embedder,
            filters=question.filters,
            limit=k,
            max_limit=max(k, candidates),
        )

    def hybrid(question: Question, selector: Any = None) -> list[Hit]:
        return hybrid_search(
            question.question,
            index=index,
            embedder=embedder,
            filters=question.filters,
            limit=k,
            candidates=candidates,
            rrf_k=rrf_k,
            selector=selector,
        )

    result: dict[str, tuple[Callable[[Question], list[Hit]], dict[str, Any]]] = {
        "dense": (dense, {}),
        "hybrid": (hybrid, {"candidates": candidates, "rrf_k": rrf_k}),
    }
    for threshold, keep_top, solver in itertools.product(thresholds, keep_tops, solvers):
        params = {"threshold": threshold, "keep_top": keep_top, "solver": solver, "time_limit": time_limit}
        selector = partial(
            select_diverse, threshold=threshold, keep_top=keep_top, solver=solver, time_limit=time_limit
        )
        name = f"hybrid+eigenmind[t={threshold:g},keep={keep_top},{solver}]"
        result[name] = (
            partial(hybrid, selector=selector),
            {"candidates": candidates, "rrf_k": rrf_k, **params},
        )
    return result


def check_inputs(
    questions: Sequence[Question],
    profiles: Sequence[str],
    k: int,
    cuts: Sequence[str] = ("document",),
    filings: Sequence[Filing] | None = None,
) -> None:
    """``ValueError`` before any work when the run could not finish or would be meaningless.

    Every profile and cut is known, ``k`` is at least :data:`MIN_K` (the table reads hit@5,
    hit@10 and MRR@10), every question that does not abstain has ``expected_spans``, and with
    the ``section`` cut every filing (when given) has its sections.
    """
    unknown = [p for p in profiles if p not in PROFILES]
    if unknown:
        raise EvalInputError(f"unknown chunking profile {', '.join(unknown)} (known: {', '.join(PROFILES)})")
    bad_cuts = [c for c in cuts if c not in CUTS]
    if bad_cuts or not cuts:
        raise EvalInputError(f"unknown or no cut {', '.join(bad_cuts)} (known: {', '.join(CUTS)})")
    if "section" in cuts and filings is not None:
        bare_filings = [f.doc_id for f in filings if f.sections is None]
        if bare_filings:
            raise EvalInputError(
                f"--cuts section: no 'sections' in the sidecar of {', '.join(bare_filings[:5])}"
            )
    if not isinstance(k, int) or k < MIN_K:
        raise EvalInputError(f"k must be an integer >= {MIN_K} (the table reads hit@10), got {k!r}")
    bare = [q.id for q in questions if q.expected_behavior != "abstain" and not q.expected_spans]
    if bare:
        raise EvalInputError(
            f"questions without expected_spans: {', '.join(bare[:5])}{' ...' if len(bare) > 5 else ''}"
        )


def run_matrix(
    filings: Sequence[Filing],
    questions: Sequence[Question],
    embedder: Embedder,
    tokenizer: Any,
    *,
    model_name: str,
    profiles: Sequence[str] = ("v1", "v2"),
    cuts: Sequence[str] = ("document",),
    k: int = DEFAULT_K,
    candidates: int = DEFAULT_CANDIDATES,
    rrf_k: int = DEFAULT_RRF_K,
    thresholds: Sequence[float] = (DEFAULT_THRESHOLD,),
    keep_tops: Sequence[int] = (0,),
    solvers: Sequence[str] = ("milp",),
    time_limit: float = 2.0,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    interval_min_questions: int = DEFAULT_INTERVAL_MIN_QUESTIONS,
    exclude_tags: Sequence[str] = (),
) -> list[Row]:
    """Build one index per cut x profile in a temporary directory and score every retrieval on it.

    With ``exclude_tags``, every row also carries the same run scored without the questions holding
    one of those tags (:attr:`Row.excluding`): the headline with and without, say, ``chunk-loss``."""
    check_inputs(questions, profiles, k, cuts, filings)
    kept = without_tags(questions, exclude_tags) if exclude_tags else None
    # One encode before any timer: the first call of a model loads and warms it.
    embedder.encode_passage(["warm-up"])
    embedder.encode_query("warm-up")
    rows: list[Row] = []
    with tempfile.TemporaryDirectory(prefix="filings_eval_") as tmp:
        for cut, label in itertools.product(cuts, profiles):
            index, seconds, chunks = build_index(
                Path(tmp),
                filings,
                label=label,
                embedder=embedder,
                tokenizer=tokenizer,
                model_name=model_name,
                cut=cut,
            )
            try:
                for name, (run, params) in retrievals(
                    index,
                    embedder,
                    k=k,
                    candidates=candidates,
                    rrf_k=rrf_k,
                    thresholds=thresholds,
                    keep_tops=keep_tops,
                    solvers=solvers,
                    time_limit=time_limit,
                ).items():
                    started = time.perf_counter()
                    hits = {question.id: run(question) for question in questions}
                    ms = 1000.0 * (time.perf_counter() - started) / max(len(questions), 1)
                    reports = [
                        evaluate_passages(
                            subset,
                            lambda question, hits=hits: hits[question.id],
                            k=k,
                            bootstrap_resamples=bootstrap_resamples,
                            interval_min_questions=interval_min_questions,
                        )
                        for subset in ((questions,) if kept is None else (questions, kept))
                    ]
                    rows.append(
                        Row(label_of(label, cut), name, reports[0], seconds, ms, chunks, params,
                            reports[1] if kept is not None else None)
                    )  # fmt: skip
            finally:
                index.close()
    return rows


def without_tags(questions: Sequence[Question], tags: Sequence[str]) -> list[Question]:
    """``questions`` less those carrying one of ``tags``; ``ValueError`` when no answering one is left."""
    unwanted = set(tags)
    kept = [question for question in questions if not unwanted & set(question.tags)]
    if not any(question.expected_behavior != "abstain" for question in kept):
        raise EvalInputError(f"--exclude-tag {','.join(tags)}: no answering question left")
    return kept


def _cell(report: PassageReport, metric: str) -> str:
    value = report.value(metric)
    interval = report.interval(metric)
    if interval is None:
        return f"{value:.3f}"
    return f"{value:.3f} [{interval[0]:.2f},{interval[1]:.2f}]"


def format_table(rows: Sequence[Row]) -> str:
    """The rows as an aligned table: hit@5, hit@10, MRR@10 with intervals, cost, abstention tops."""
    header = ("chunking", "retrieval", "hit@5", "hit@10", "MRR@10", "s/10-K", "ms/search", "chunks")
    body = [
        (
            row.chunking,
            row.retrieval,
            _cell(row.report, "hit_at_5"),
            _cell(row.report, "hit_at_10"),
            _cell(row.report, "mrr_10"),
            f"{row.seconds_per_filing:.1f}",
            f"{row.ms_per_search:.0f}",
            str(row.chunks),
        )
        for row in rows
    ]
    widths = [max(len(line[i]) for line in (header, *body)) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))
        for line in (header, *body)
    ]
    return "\n".join(lines)


def breakdown(report: PassageReport, attribute: str) -> dict[str, dict[str, Any]]:
    """hit@5, hit@10 and MRR@10 of ``report`` per value of ``attribute`` (``difficulty``,
    ``language``): ``{label: {"questions": n, "hit_at_5": ..., "hit_at_10": ..., "mrr_10": ...}}``.
    Groups are small: their values carry no interval and are read as indications."""
    return {
        label: {"questions": len(group.results)}
        | {metric: group.value(metric) for metric in ("hit_at_5", "hit_at_10", "mrr_10")}
        for label, group in report.groups(attribute).items()
    }


def format_breakdown(rows: Sequence[Row], attribute: str) -> str:
    """One line per row and value of ``attribute``: the questions of that group and their metrics."""
    header = ("chunking", "retrieval", attribute, "n", "hit@5", "hit@10", "MRR@10")
    body = [
        (row.chunking, row.retrieval, label, str(m["questions"]),
         f"{m['hit_at_5']:.3f}", f"{m['hit_at_10']:.3f}", f"{m['mrr_10']:.3f}")
        for row in rows
        for label, m in breakdown(row.report, attribute).items()
    ]  # fmt: skip
    widths = [max(len(line[i]) for line in (header, *body)) for i in range(len(header))]
    lines = (
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))
        for line in (header, *body)
    )
    return "\n".join(lines)


def eigenmind_verdict(
    hybrid: PassageReport, eigenmind: PassageReport, metric: str = DECISION_METRIC
) -> tuple[bool, str]:
    """Whether eigenmind passes the default rule against ``hybrid``, and why.

    On only if its ``metric`` is higher than hybrid's **and** its interval lies wholly above
    hybrid's (no overlap); an interval missing (too few questions) means no.
    """
    a, b = hybrid.value(metric), eigenmind.value(metric)
    low_a, low_b = hybrid.interval(metric), eigenmind.interval(metric)
    if low_a is None or low_b is None:
        return False, f"undetermined: too few questions for an interval ({a:.3f} vs {b:.3f})"
    if b > a and low_b[0] > low_a[1]:
        return True, f"better with a non-overlapping interval ({a:.3f} -> {b:.3f})"
    if b > a:
        return False, f"better but the intervals overlap ({a:.3f} -> {b:.3f})"
    return False, f"not better ({a:.3f} -> {b:.3f})"


def _hit(rank: int | None, depth: int) -> float:
    return 1.0 if rank is not None and rank <= depth else 0.0


def _reciprocal(rank: int | None, depth: int) -> float:
    return 1.0 / rank if rank is not None and rank <= depth else 0.0


def paired_difference(
    before: PassageReport,
    after: PassageReport,
    metric: Callable[[int | None], float],
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> tuple[float, float, float, int]:
    """``(mean, low, high, n)`` of ``after - before`` on ``metric`` over the ``n`` questions both
    scored (matched by id), resampled together: a paired bootstrap, ``resamples`` draws, 95 %."""
    import random

    ranks = {r.id: r.rank for r in before.results}
    diffs = [metric(r.rank) - metric(ranks[r.id]) for r in after.results if r.id in ranks]
    if not diffs:
        return 0.0, 0.0, 0.0, 0
    rng = random.Random(PAIRED_SEED)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(resamples))
    low, high = means[int(0.025 * len(means))], means[max(0, int(0.975 * len(means)) - 1)]
    return sum(diffs) / len(diffs), low, high, len(diffs)


def paired_line(
    before: PassageReport,
    after: PassageReport,
    what: str,
    *,
    depth: int = DECISION_DEPTH,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
) -> str:
    """One line: the questions gained and lost on hit@``depth``, the paired differences of
    hit@``depth`` and MRR@``depth``, and the stop rule of chantier 8i: the hit interval wholly
    below zero, or 2 questions or more lost net."""
    ranks = {r.id: r.rank for r in before.results}
    shared = [r for r in after.results if r.id in ranks]
    gained = sorted(r.id for r in shared if _hit(r.rank, depth) > _hit(ranks[r.id], depth))
    lost = sorted(r.id for r in shared if _hit(r.rank, depth) < _hit(ranks[r.id], depth))
    hit, hit_low, hit_high, n = paired_difference(before, after, partial(_hit, depth=depth), resamples)
    mrr, mrr_low, mrr_high, _ = paired_difference(before, after, partial(_reciprocal, depth=depth), resamples)
    worse = hit_high < 0 or len(lost) - len(gained) >= 2
    verdict = "WORSE (stop)" if worse else ("BETTER" if hit_low > 0 else "flat")
    return (
        f"{what}: {verdict} over {n} questions; hit@{depth} {hit:+.3f} [{hit_low:+.3f},{hit_high:+.3f}], "
        f"MRR@{depth} {mrr:+.3f} [{mrr_low:+.3f},{mrr_high:+.3f}]; gained {len(gained)} {gained}, "
        f"lost {len(lost)} {lost}"
    )


def decisions(rows: Sequence[Row], *, resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES) -> list[str]:
    """The two rules of the plan, applied to ``rows`` (the first once per cut)."""
    lines = []
    by = {(r.chunking, r.retrieval): r for r in rows}
    for cut in CUTS:
        a, b = label_of("v1", cut), label_of("v2", cut)
        if (a, "hybrid") in by and (b, "hybrid") in by:
            v1 = by[(a, "hybrid")].report.value(DECISION_METRIC)
            v2 = by[(b, "hybrid")].report.value(DECISION_METRIC)
            where = "" if cut == "document" else f", {cut} cut"
            verdict = "PASS" if v2 >= v1 else "FAIL"
            lines.append(f"v2 >= v1 on hit@10 (hybrid{where}): {verdict} ({v1:.3f} -> {v2:.3f})")
    for before, after in PAIRED:
        # The section cut only: a whole document has no section name, so v2s is v2 there.
        for cut in ("section",):
            for retrieval in ("hybrid", "dense"):
                a, b = by.get((label_of(before, cut), retrieval)), by.get((label_of(after, cut), retrieval))
                if a is not None and b is not None:
                    what = f"{before} -> {after} ({retrieval}, {cut} cut)"
                    lines.append(paired_line(a.report, b.report, what, resamples=resamples))
    for chunking in dict.fromkeys(r.chunking for r in rows):
        hybrid = by.get((chunking, "hybrid"))
        for row in rows:
            if row.chunking == chunking and hybrid is not None and "eigenmind" in row.retrieval:
                ok, why = eigenmind_verdict(hybrid.report, row.report)
                lines.append(f"eigenmind ON for {chunking} {row.retrieval}: {'YES' if ok else 'no'}, {why}")
    return lines


# --- the gate against a Qdrant collection ---------------------------------------------------------


@dataclass(frozen=True)
class FilingFacts:
    """What a filing's payload says of it, for the filters: its CIK and its filing year."""

    cik: str
    year: int


@dataclass(frozen=True)
class Gate:
    """One gate: its threshold on hit@10, the hit@10 measured over ``n`` questions at depth ``k``,
    and whether it passes."""

    name: str
    threshold: float
    hit_at_10: float
    passed: bool
    n: int
    k: int

    def line(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return (
            f"GATE {self.name}: {verdict} (hit@10 {self.hit_at_10:.3f} >= {self.threshold:.3f}) "
            f"n={self.n} k={self.k}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "hit_at_10": self.hit_at_10,
            "passed": self.passed,
            "n": self.n,
            "k": self.k,
        }


def load_doc_id_map(path: str | Path) -> dict[str, str]:
    """The map of eval document ids to production ``doc_id``s, a JSON object.

    ``ValueError`` (an :class:`EvalInputError`) when the file cannot be read or is not JSON, when a
    value is ``null`` (the pilot has not filled it: a run would score
    nothing), when a key or value is not a non-blank string, or when two eval ids share a
    production id (the hits could not be told apart), or when a key is written twice (JSON keeps
    the last silently)."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        twice = sorted({key for key in keys if keys.count(key) > 1})
        if twice:
            raise EvalInputError(f"{path}: key {', '.join(twice)} written twice")
        return dict(pairs)

    try:
        mapping = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    except OSError as exc:
        raise EvalInputError(f"{path}: cannot read the doc-id map: {exc.strerror or exc}") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise EvalInputError(f"{path}: the doc-id map is not valid JSON: {exc}") from exc
    if not isinstance(mapping, dict) or not mapping:
        raise EvalInputError(f"{path}: the doc-id map must be a non-empty JSON object (eval id -> doc_id)")
    nulls = sorted(key for key, value in mapping.items() if value is None)
    if nulls:
        raise EvalInputError(
            f"{path}: null production doc_id for {', '.join(nulls)}: fill the map (the pilot does) "
            "before scoring against Qdrant"
        )
    bad = [(k, v) for k, v in mapping.items() if not k.strip() or not isinstance(v, str) or not v.strip()]
    if bad:
        raise EvalInputError(f"{path}: not a non-blank string: {bad[:5]!r}")
    shared = sorted({v for v in mapping.values() if list(mapping.values()).count(v) > 1})
    if shared:
        raise EvalInputError(f"{path}: production doc_id mapped from two eval ids: {', '.join(shared)}")
    return dict(mapping)


def check_doc_id_map(mapping: dict[str, str], questions: Sequence[Question]) -> None:
    """``ValueError`` when an expected filing of ``questions`` has no entry in ``mapping``."""
    expected = {doc_id for question in questions for doc_id in question.expected_doc_ids or ()}
    missing = sorted(expected - set(mapping))
    if missing:
        raise EvalInputError(f"the doc-id map has no entry for {', '.join(missing)}")


def check_present(store: Any, collection: str, mapping: dict[str, str]) -> None:
    """``ValueError`` naming the eval and production ids of every filing of ``mapping`` that has no
    point in ``collection`` (an incomplete load, a typo in the map): scored, it would be a miss of
    the retrieval and pass or fail the gate for the wrong reason."""
    found = store.existing_doc_ids(collection, sorted(set(mapping.values())))
    absent = [f"{eval_id} -> {doc_id}" for eval_id, doc_id in sorted(mapping.items()) if doc_id not in found]
    if absent:
        raise EvalInputError(f"{collection}: no point of {len(absent)} mapped filing(s): {', '.join(absent)}")


def filing_facts(store: Any, collection: str, mapping: dict[str, str]) -> dict[str, FilingFacts]:
    """The CIK (payload ``entity_value``) and filing year (of payload ``date``, the filing day) of
    every filing of ``mapping``, read from one point of its production ``doc_id`` in
    ``collection``: the values the filters are compared with. ``ValueError`` when a document has
    no point or its point lacks them."""
    from qdrant_client import models

    facts = {}
    for eval_id, doc_id in mapping.items():
        points, _next = store.client.scroll(
            collection_name=collection,
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            ),
            limit=1,
            with_payload=["doc_id", "entity_value", "date"],
            with_vectors=False,
        )
        if not points:
            raise EvalInputError(f"{collection}: no point of doc_id {doc_id!r} (eval id {eval_id!r})")
        payload = points[0].payload or {}
        cik, date = payload.get("entity_value"), payload.get("date")
        if not isinstance(cik, str) or not cik.strip():
            raise EvalInputError(
                f"{collection}: doc_id {doc_id!r}: entity_value {cik!r} is not a non-blank string (a CIK)"
            )
        try:
            year = datetime.date.fromisoformat(date[:10]).year if isinstance(date, str) else None
        except ValueError:
            year = None
        if year is None or not isinstance(date, str) or len(date) < 10:
            raise EvalInputError(
                f"{collection}: doc_id {doc_id!r}: date {date!r} is not a YYYY-MM-DD filing day"
            )
        facts[eval_id] = FilingFacts(cik=cik, year=year)
    return facts


def question_filters(question: Question, kind: str, facts: dict[str, FilingFacts]) -> SearchFilters | None:
    """The filters a question is searched with under ``kind``.

    ``none``: the question's own (``None`` for the filings set). ``cik``: the CIKs of its expected
    filings (``entity_values``). ``cik+year``: plus their filing years, as the date bounds of the
    first January of the earliest to the last December of the latest (a union of non-adjacent
    years therefore admits the years between). The question's own filters are kept otherwise; a
    question without expected filings (an abstention) is searched with its own filters only."""
    if kind not in FILTER_KINDS:
        raise EvalInputError(f"unknown filters {kind!r} (known: {', '.join(FILTER_KINDS)})")
    if kind == "none" or not question.expected_doc_ids:  # an abstention names no filing
        return question.filters
    filings = [facts[doc_id] for doc_id in question.expected_doc_ids]
    derived: dict[str, Any] = {"entity_values": [f.cik for f in filings]}
    if kind == "cik+year":
        years = [f.year for f in filings]
        derived |= {
            "date_from": datetime.date(min(years), 1, 1),
            "date_to": datetime.date(max(years), 12, 31),
        }
    return replace(question.filters or SearchFilters(), **derived)


def eval_hits(hits: Sequence[Hit], reverse: dict[str, str]) -> list[Hit]:
    """``hits`` with their production ``doc_id`` replaced by its eval id, so that ``evaluate_passages``
    compares it with the expected filings; a document outside the map is scored under
    :data:`UNMAPPED_PREFIX` + its id, which no question expects."""
    return [
        replace(hit, doc_id=reverse.get(hit.doc_id or "", f"{UNMAPPED_PREFIX}{hit.doc_id}")) for hit in hits
    ]


def qdrant_resources(modes: Sequence[str]) -> tuple[Any, Embedder, Any]:
    """The store, dense embedder and (for hybrid) BM25 encoder, all from ``Settings.from_env()``."""
    from rag_engine.sparse import FastembedBm25
    from rag_engine.store import QdrantStore

    settings = Settings.from_env()
    store = QdrantStore(settings=settings)
    embedder = make_embedder(settings)
    sparse = FastembedBm25.from_settings(settings) if "hybrid" in modes else None
    return store, embedder, sparse


def run_qdrant(
    questions: Sequence[Question],
    *,
    store: Any,
    embedder: Embedder,
    sparse: Any,
    collection: str,
    mapping: dict[str, str],
    modes: Sequence[str] = ("hybrid",),
    filter_kinds: Sequence[str] = ("none",),
    layout: CollectionLayout | None = None,
    k: int = DEFAULT_K,
    candidates: int = DEFAULT_CANDIDATES,
    rrf_k: int = DEFAULT_RRF_K,
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    interval_min_questions: int = DEFAULT_INTERVAL_MIN_QUESTIONS,
    exclude_tags: Sequence[str] = (),
) -> list[Row]:
    """Score every mode x filters on ``collection``, which must exist with ``layout`` (default the
    hybrid ``CollectionLayout()``): checked, never created or written. Rows are labelled
    ``chunking`` = the collection, ``retrieval`` = ``<mode>/<filters>``; ``chunks`` is the
    collection's point count, ``seconds_per_filing`` 0 (nothing is indexed).

    The caller has checked ``questions`` (:func:`check_inputs`) and ``mapping``
    (:func:`check_doc_id_map`), as :func:`main_qdrant` does before any model is loaded. Before any
    search, every expected filing must have points in the collection (:func:`check_present`)."""
    layout = layout or CollectionLayout()
    kept = without_tags(questions, exclude_tags) if exclude_tags else None
    store.check_collection(collection, embedder.dim, layout=layout)
    points = store.count(collection)
    expected = {d for q in questions for d in q.expected_doc_ids or ()}
    needed = {eval_id: mapping[eval_id] for eval_id in sorted(expected)}
    check_present(store, collection, needed)
    facts = filing_facts(store, collection, needed) if set(filter_kinds) - {"none"} else {}
    reverse = {doc_id: eval_id for eval_id, doc_id in mapping.items()}
    embedder.encode_query("warm-up")
    rows: list[Row] = []
    for mode, kind in itertools.product(modes, filter_kinds):

        def run(question: Question, mode: str = mode, kind: str = kind) -> list[Hit]:
            hits = search(
                question.question,
                collection=collection,
                store=store,
                embedder=embedder,
                filters=question_filters(question, kind, facts),
                limit=k,
                max_limit=max(k, candidates),
                layout=layout,
                sparse=sparse if mode == "hybrid" else None,
                mode=mode,
                candidates=candidates,
                rrf_k=rrf_k,
            )
            return eval_hits(hits, reverse)

        started = time.perf_counter()
        hits = {question.id: run(question) for question in questions}
        ms = 1000.0 * (time.perf_counter() - started) / max(len(questions), 1)
        reports = [
            evaluate_passages(
                subset,
                lambda question, hits=hits: hits[question.id],
                k=k,
                bootstrap_resamples=bootstrap_resamples,
                interval_min_questions=interval_min_questions,
            )
            for subset in ((questions,) if kept is None else (questions, kept))
        ]
        params = {
            "collection": collection,
            "mode": mode,
            "filters": kind,
            "candidates": candidates,
            "rrf_k": rrf_k,
        }
        rows.append(
            Row(collection, f"{mode}/{kind}", reports[0], 0.0, ms, points, params,
                reports[1] if kept is not None else None)
        )  # fmt: skip
    return rows


def gates(
    report: PassageReport,
    *,
    min_hit10: float = DEFAULT_GATE_MIN_HIT10,
    tolerance: float = DEFAULT_GATE_TOLERANCE,
    full_min: float = DEFAULT_GATE_FULL_MIN,
) -> dict[str, Gate]:
    """Both gates on the hit@10 of ``report`` (thresholds rounded to 6 places: 0.741 - 0.03 is 0.711)."""
    value = report.value(DECISION_METRIC)
    n, k = len(report.results), report.k
    thresholds = {"like-for-like": round(min_hit10 - tolerance, 6), "full": round(full_min, 6)}
    return {name: Gate(name, t, value, value >= t, n, k) for name, t in thresholds.items()}


def gate_warnings(k: int, questions_sha256: str, reference_sha256: str) -> list[str]:
    """Why the like-for-like threshold may not compare like with like: another ``k``, or a question
    file other than the one the reference hit@10 was measured on (``reference_sha256`` is a prefix)."""
    warnings = []
    if k != GATE_REFERENCE_K:
        warnings.append(f"k = {k}: the gate reference was measured at k = {GATE_REFERENCE_K}")
    if not questions_sha256.startswith(reference_sha256.lower()):
        warnings.append(
            f"the questions file sha256 {questions_sha256[:12]} is not the reference {reference_sha256}: "
            "the like-for-like threshold was measured on another question set"
        )
    return warnings


def gated_row(rows: Sequence[Row]) -> Row:
    """The row the gates read: hybrid, without filters."""
    return next(r for r in rows if r.params.get("mode") == "hybrid" and r.params.get("filters") == "none")


def format_qdrant_table(rows: Sequence[Row]) -> str:
    """The Qdrant rows: mode, filters, hit@5, hit@10, MRR@10 with intervals, and the search time."""
    header = ("mode", "filters", "hit@5", "hit@10", "MRR@10", "ms/search")
    body = [
        (row.params["mode"], row.params["filters"], _cell(row.report, "hit_at_5"),
         _cell(row.report, "hit_at_10"), _cell(row.report, "mrr_10"), f"{row.ms_per_search:.0f}")
        for row in rows
    ]  # fmt: skip
    widths = [max(len(line[i]) for line in (header, *body)) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True))
        for line in (header, *body)
    )


def _choices(value: str, known: Sequence[str]) -> list[str]:
    return list(known) if value == "all" else [value]


def main_qdrant(args: argparse.Namespace, p: argparse.ArgumentParser) -> int:
    """``--qdrant-collection``: score the collection, print both gates, exit 0 or :data:`GATE_FAILED`;
    a refused run (an unusable question file or map, an absent filing or collection, a refused key)
    prints one line on stderr and exits :data:`REFUSED`."""
    try:
        return _main_qdrant(args, p)
    except (EvalInputError, RagEngineError) as exc:
        message = " ".join(str(exc).split())
        print(f"filings_eval.py: refused: {type(exc).__name__}: {message}", file=sys.stderr)
        return REFUSED


def _main_qdrant(args: argparse.Namespace, p: argparse.ArgumentParser) -> int:
    if args.filings is not None:
        p.error("FILINGS_DIR is not read with --qdrant-collection: give the question file only")
    if args.doc_id_map is None:
        p.error("--qdrant-collection needs --doc-id-map (eval id -> production doc_id)")
    modes = _choices(args.mode, QDRANT_MODES)
    kinds = _choices(args.filters, FILTER_KINDS)
    if "hybrid" not in modes or "none" not in kinds:
        p.error("the gates read hybrid hit@10 without filters: --mode hybrid or all, --filters none or all")
    try:
        questions = load_questions(args.questions)
    except OSError as exc:
        reason = exc.strerror or exc
        raise EvalInputError(f"{args.questions}: cannot read the question file: {reason}") from exc
    check_inputs(questions, [], args.k)
    exclude_tags = [t.strip() for t in args.exclude_tag.split(",") if t.strip()]
    if exclude_tags:
        without_tags(questions, exclude_tags)
    mapping = load_doc_id_map(args.doc_id_map)
    check_doc_id_map(mapping, questions)
    store, embedder, sparse = qdrant_resources(modes)
    rows = run_qdrant(
        questions,
        store=store,
        embedder=embedder,
        sparse=sparse,
        collection=args.qdrant_collection,
        mapping=mapping,
        modes=modes,
        filter_kinds=kinds,
        k=args.k,
        candidates=args.candidates,
        rrf_k=args.rrf_k,
        bootstrap_resamples=args.resamples,
        interval_min_questions=args.min_questions,
        exclude_tags=exclude_tags,
    )
    gated = gated_row(rows)
    result = gates(
        gated.report,
        min_hit10=args.gate_min_hit10,
        tolerance=args.gate_tolerance,
        full_min=args.gate_full_min,
    )
    questions_sha256 = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    print(
        f"collection {args.qdrant_collection} ({rows[0].chunks} points), {len(questions)} questions "
        f"({args.questions}, sha256 {questions_sha256[:12]}), doc-id map {args.doc_id_map}\n"
    )
    print(format_qdrant_table(rows))
    for attribute in BREAKDOWNS:
        print(f"\nby {attribute} (no interval: small groups)\n")
        print(format_breakdown(rows, attribute))
    if exclude_tags:
        excluded = [replace(row, report=row.excluding) for row in rows if row.excluding is not None]
        left = len(excluded[0].report.results) if excluded else 0
        print(f"\nwithout the questions tagged {', '.join(exclude_tags)} ({left} answering questions left)\n")
        print(format_qdrant_table(excluded))
    warnings = gate_warnings(args.k, questions_sha256, args.gate_reference_sha256)
    print()
    for warning in warnings:
        print(f"WARNING: {warning}")
    for gate in result.values():
        print(gate.line())
    print(f"gate applied: {args.gate}")
    if args.json:
        payload = [
            {"chunking": r.chunking, "retrieval": r.retrieval, "params": r.params, "chunks": r.chunks,
             "seconds_per_filing": r.seconds_per_filing, "ms_per_search": r.ms_per_search,
             "questions_sha256": questions_sha256, "report": r.report.to_dict(),
             **{f"by_{a}": breakdown(r.report, a) for a in BREAKDOWNS},
             **({"excluding": {"tags": exclude_tags, "report": r.excluding.to_dict()}}
                if r.excluding is not None else {}),
             "collection": args.qdrant_collection, "mode": r.params["mode"], "filters": r.params["filters"],
             "gate": ({"applied": args.gate, **{n: g.to_dict() for n, g in result.items()},
                       "warnings": warnings}
                      if r is gated else None)}
            for r in rows
        ]  # fmt: skip
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return 0 if result[args.gate].passed else GATE_FAILED


def _sha256_prefix(text: str) -> str:
    """A sha256 or a prefix of one: 12 to 64 hex digits, lower-cased (an empty prefix would match all)."""
    value = text.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{12,64}", value):
        raise argparse.ArgumentTypeError(f"expected 12 to 64 hex digits of a sha256, got {text!r}")
    return value


def _non_negative(text: str) -> float:
    """A finite float >= 0 (a gate threshold or tolerance)."""
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"expected a number >= 0, got {text!r}")
    return value


def _floats(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def _ints(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "filings",
        type=Path,
        nargs="?",
        help="directory of <doc_id>.md filings with <doc_id>.json sidecars (none with --qdrant-collection)",
    )
    p.add_argument("questions", type=Path, help="question file with expected_spans (JSON Lines)")
    p.add_argument("--backend", choices=("onnx", "fake"), default="onnx")
    p.add_argument("--model", default=Settings().model_name, help="embedding model (default: the engine's)")
    p.add_argument("--model-cache", default=None, help="directory of the model files")
    p.add_argument("--profiles", default="v1,v2", help="chunking profiles to compare (default: v1,v2)")
    p.add_argument(
        "--cuts",
        default="document",
        help="how filings are cut before chunking: document, section, or both (default: document)",
    )
    p.add_argument("--k", type=int, default=DEFAULT_K, help="passages read per question (default: 10)")
    p.add_argument(
        "--candidates", type=int, default=DEFAULT_CANDIDATES, help="candidates per side of the fusion"
    )
    p.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF constant")
    p.add_argument(
        "--sweep-threshold",
        type=_floats,
        default=[DEFAULT_THRESHOLD],
        help="select_diverse thresholds, e.g. 0.5,0.65,0.8",
    )
    p.add_argument(
        "--sweep-keep-top", type=_ints, default=[0], help="select_diverse keep_top values, e.g. 0,1,2"
    )
    p.add_argument("--sweep-solver", default="milp", help="solvers, e.g. milp,lp_greedy")
    p.add_argument("--time-limit", type=float, default=2.0, help="seconds of the MILP stage")
    p.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES, help="bootstrap draws")
    p.add_argument(
        "--min-questions",
        type=int,
        default=DEFAULT_INTERVAL_MIN_QUESTIONS,
        help="fewest questions for an interval",
    )
    p.add_argument(
        "--exclude-tag",
        default="",
        help="comma-separated tags (e.g. chunk-loss): also print the headline without their questions",
    )
    p.add_argument("--json", type=Path, default=None, help="also write the rows as JSON to this file")
    q = p.add_argument_group("gate against a Qdrant collection (the options above for indexing are not read)")
    q.add_argument(
        "--qdrant-collection",
        default=None,
        help="score this existing collection instead of local indexes (store, models from the environment)",
    )
    q.add_argument(
        "--doc-id-map", type=Path, default=None, help="JSON object: eval doc id -> production doc_id"
    )
    q.add_argument(
        "--mode", choices=(*QDRANT_MODES, "all"), default="hybrid", help="retrieval (default: hybrid)"
    )
    q.add_argument(
        "--filters",
        choices=(*FILTER_KINDS, "all"),
        default="none",
        help="payload filters from each question's expected filings (default: none)",
    )
    q.add_argument("--gate", choices=GATES, default="like-for-like", help="the gate that sets the exit code")
    q.add_argument(
        "--gate-min-hit10",
        type=_non_negative,
        default=DEFAULT_GATE_MIN_HIT10,
        help="like-for-like reference: the local v2/section hybrid hit@10 (default: 0.741)",
    )
    q.add_argument(
        "--gate-tolerance",
        type=_non_negative,
        default=DEFAULT_GATE_TOLERANCE,
        help="like-for-like allowance for the Qdrant BM25 backend (default: 0.03)",
    )
    q.add_argument(
        "--gate-full-min",
        type=_non_negative,
        default=DEFAULT_GATE_FULL_MIN,
        help="full gate, inside the big collection (default: 0.65)",
    )
    q.add_argument(
        "--gate-reference-sha256",
        type=_sha256_prefix,
        default=DEFAULT_GATE_REFERENCE_SHA256,
        help="sha256 (a prefix of at least 12 hex digits) of the question file the reference was "
        "measured on; another warns",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.qdrant_collection is not None:
        return main_qdrant(args, p)
    if args.filings is None:
        p.error("FILINGS_DIR is required (or --qdrant-collection)")
    filings = load_filings(args.filings)
    questions = load_questions(args.questions)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    cuts = [c.strip() for c in args.cuts.split(",") if c.strip()]
    check_inputs(questions, profiles, args.k, cuts, filings)
    exclude_tags = [t.strip() for t in args.exclude_tag.split(",") if t.strip()]
    if exclude_tags:
        without_tags(questions, exclude_tags)  # fails before any work when nothing would be left
    if args.backend == "fake":
        embedder: Embedder = FakeEmbedder(_FAKE_SPEC)
        tokenizer: Any = _WordTokenizer()
        model_name = _FAKE_SPEC.name
    else:
        settings = Settings(backend="onnx", model_name=args.model, model_cache=args.model_cache)
        embedder = make_embedder(settings)
        tokenizer = load_tokenizer(args.model_cache, args.model)
        model_name = args.model
    rows = run_matrix(
        filings,
        questions,
        embedder,
        tokenizer,
        model_name=model_name,
        profiles=profiles,
        cuts=cuts,
        k=args.k,
        candidates=args.candidates,
        rrf_k=args.rrf_k,
        thresholds=args.sweep_threshold,
        keep_tops=args.sweep_keep_top,
        solvers=[s.strip() for s in args.sweep_solver.split(",") if s.strip()],
        time_limit=args.time_limit,
        bootstrap_resamples=args.resamples,
        interval_min_questions=args.min_questions,
        exclude_tags=exclude_tags,
    )
    questions_sha256 = hashlib.sha256(args.questions.read_bytes()).hexdigest()
    print(
        f"{len(filings)} filings, {len(questions)} questions ({args.questions}, "
        f"sha256 {questions_sha256[:12]}), backend {args.backend}\n"
    )
    print(format_table(rows))
    for attribute in BREAKDOWNS:
        print(f"\nby {attribute} (no interval: small groups)\n")
        print(format_breakdown(rows, attribute))
    print()
    print("\n".join(decisions(rows, resamples=args.resamples)))
    if exclude_tags:
        excluded = [replace(row, report=row.excluding) for row in rows if row.excluding is not None]
        left = len(excluded[0].report.results) if excluded else 0
        print(f"\nwithout the questions tagged {', '.join(exclude_tags)} ({left} answering questions left)\n")
        print(format_table(excluded))
        print()
        print("\n".join(decisions(excluded, resamples=args.resamples)))
    if args.json:
        payload = [
            {"chunking": r.chunking, "retrieval": r.retrieval, "params": r.params, "chunks": r.chunks,
             "seconds_per_filing": r.seconds_per_filing, "ms_per_search": r.ms_per_search,
             "questions_sha256": questions_sha256, "report": r.report.to_dict(),
             **{f"by_{a}": breakdown(r.report, a) for a in BREAKDOWNS},
             **({"excluding": {"tags": exclude_tags, "report": r.excluding.to_dict()}}
                if r.excluding is not None else {})}
            for r in rows
        ]  # fmt: skip
        args.json.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
