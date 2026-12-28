"""The points of one filing, section by section, behind the coverage gate.

A 10-K comes from company-corpus as a Markdown file and a sidecar listing its sections: an Item,
an exhibit or anything else (``kind`` is ``"item"``, ``"exhibit"`` or ``"other"``), each a span
``[start, end)`` of code-point offsets into the Markdown. The sections tile the whole Markdown,
with no gap and no overlap; :func:`section_points` checks it, since the producer is another
repository.

Each kept section is chunked alone (``chunk_markdown`` with the filing's title), so that no chunk
straddles two sections and every chunk knows its section. Then **the coverage gate**: every line of
a section must be held by one of its chunks (:func:`rag_engine.coverage.missing_lines`). A section
that loses more than ``max_missing_lines`` lines refuses the whole filing with a
:class:`~rag_engine.coverage.CoverageError`, before anything is embedded, so nothing of a filing
the chunker damaged is ever written.

**Company filings need a chunking profile with** ``min_chunk_word_count=0``
(``dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0)``): otherwise ChunkNorris
drops every chunk under 15 words, and a short section ("Item 4. Mine Safety Disclosures — Not
applicable.") is refused by the coverage gate, and the filing with it.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from qdrant_client import models

from .chunking import Chunk, ChunkingOptions, chunk_markdown
from .coverage import CoverageError, checked_lines, lost_in_order, missing_lines
from .embedding import Embedder
from .schema import build_payload, page_for_id, point_id
from .sparse import SparseEncoder

if TYPE_CHECKING:
    from chunknorris.chunkers.markdown_chunker import SupportsEncode

__all__ = ["SECTION_KINDS", "Section", "SectionPoints", "section_points"]

#: The kinds of section the company-corpus sidecar writes: an Item of the form, an exhibit, anything else.
SECTION_KINDS: tuple[str, ...] = ("item", "exhibit", "other")


@dataclass(frozen=True)
class Section:
    """One section of a filing, as the company-corpus sidecar gives it.

    ``name`` is the section's name (``"Item 7"``, ``"EX-31"``); ``kind`` is ``"item"``,
    ``"exhibit"`` or ``"other"``; ``start`` and ``end`` are Python code-point offsets into the
    Markdown, ``end`` excluded.

    ``url`` (optional, last so that positional construction is unchanged) is the address of the
    section's own source document, for example an exhibit filed as a document of its own:
    :func:`section_points` writes it as the ``source_url`` of the section's points. ``None``
    (the default) leaves the ``source_url`` of the filing's metadata, if any.
    """

    name: str
    kind: str
    start: int
    end: int
    url: str | None = None


@dataclass
class SectionPoints:
    """The points of one filing, ready to be upserted into a hybrid collection.

    The four lists are aligned: point ``i`` has id ``ids[i]``, dense vector ``dense[i]``, sparse
    vector ``sparse[i]`` and payload ``payloads[i]``.

    - ``ids``: ``point_id(doc_id, 0, n)`` for chunk numbers ``n`` = 0..len-1.
    - ``dense``: ``float32`` array of shape ``(len(ids), dim)``.
    - ``sparse``: one ``models.SparseVector`` per point, **an empty list** when
      :func:`section_points` was given no sparse encoder (a dense-only collection).
    - ``payloads``: the schema v2 payload plus ``section`` and ``section_kind``.
    - ``coverage``: ``lines`` (lines checked, over the kept sections), ``missing`` (lines held by
      no chunk, at most ``max_missing_lines`` per section), ``chunks``, ``skipped_sections`` and
      ``empty_sections`` (names, in document order); ``demoted_sections`` too when there is one.
    """

    ids: list[int]
    dense: np.ndarray
    sparse: list[models.SparseVector]
    payloads: list[dict[str, Any]]
    coverage: dict[str, Any] = field(default_factory=dict)


def _check_tiling(markdown: str, sections: Sequence[Section], doc_id: str) -> list[Section]:
    """``sections`` sorted by (start, end); ``ValueError`` unless each has a name and a kind of
    :data:`SECTION_KINDS` and together they tile ``markdown`` exactly."""
    for section in sections:
        if not isinstance(section, Section):
            raise TypeError(
                f"sections must hold Section objects, got {type(section).__name__} (document {doc_id!r})"
            )
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (section.start, section.end)):
            raise TypeError(f"section {section.name!r} has non-integer offsets (document {doc_id!r})")
        if not isinstance(section.name, str) or not section.name.strip():
            raise ValueError(
                f"section [{section.start}, {section.end}) has no name, got {section.name!r} "
                f"(document {doc_id!r})"
            )
        if section.kind not in SECTION_KINDS:
            raise ValueError(
                f"section {section.name!r} has kind {section.kind!r}, not one of "
                f"{', '.join(SECTION_KINDS)} (document {doc_id!r})"
            )
        if section.url is not None and (not isinstance(section.url, str) or not section.url.strip()):
            raise ValueError(
                f"section {section.name!r} has url {section.url!r}: None or a non-blank string "
                f"(document {doc_id!r})"
            )
    # By (start, end): a zero-length section sharing its offset with the next one comes first,
    # whatever the order given.
    ordered = sorted(sections, key=lambda section: (section.start, section.end))
    if not ordered:
        if markdown:
            raise ValueError(f"no section given for a non-empty Markdown (document {doc_id!r})")
        return ordered
    expected = 0
    for section in ordered:
        if section.start != expected or section.end < section.start:
            raise ValueError(
                f"sections do not tile the Markdown: section {section.name!r} spans "
                f"[{section.start}, {section.end}) where offset {expected} was expected (document {doc_id!r})"
            )
        expected = section.end
    if expected != len(markdown):
        raise ValueError(
            f"sections do not tile the Markdown: they end at {expected}, the Markdown at "
            f"{len(markdown)} (document {doc_id!r})"
        )
    return ordered


#: What makes ChunkNorris read a line as a heading: its marks, a list dash before them allowed.
_HEADING_MARKS = re.compile(r"^(?:[\s-]*#+\s*)+")


def _demote_headings(text: str, lost: Sequence[str]) -> str:
    """``text`` with the headings among the ``lost`` lines turned into paragraphs, no word changed.

    A ``#`` heading loses its marks; a line underlined by a rule (``---``, ``===``) gets a blank line
    under it. Unchanged when no lost line is a heading."""
    wanted = set(lost)
    out = []
    lines = text.split("\n")
    for number, line in enumerate(lines):
        if line.strip() not in wanted:
            out.append(line)
            continue
        out.append(_HEADING_MARKS.sub("", line))
        if number + 1 < len(lines) and lines[number + 1].startswith(("---", "===")):
            out.append("")
    return "\n".join(out)


def _chunk_section(
    text: str,
    *,
    options: ChunkingOptions,
    title: str,
    tokenizer: SupportsEncode,
    digit_lines: bool,
    demote: bool,
    allowed: int = 0,
    section: str | None = None,
) -> tuple[list[Chunk], list[str], bool]:
    """``(chunks, lost lines, whether headings were demoted)`` of one section.

    A converted filing may mark a whole paragraph as a heading. The chunker keeps a heading in the
    context only, cut at ``context_max_tokens``, and drops one of more than ``max_chunk_word_count``
    words that has nothing under it: the words are lost. With ``demote``, the headings that lost
    words are read as the paragraphs they are and the section is chunked again, until nothing more
    can be recovered. A section that loses at most ``allowed`` lines is chunked once, exactly as without
    ``demote``."""
    source, demoted = text, False
    while True:
        chunks = chunk_markdown(source, options=options, title=title, tokenizer=tokenizer, section=section)
        lost = missing_lines(text, chunks, digit_lines=digit_lines)
        if len(lost) <= allowed or not demote:
            return chunks, lost, demoted
        # The lost lines of the text as it is now: a demoted line no longer has its marks.
        short = missing_lines(source, chunks, digit_lines=digit_lines)
        changed = _demote_headings(source, lost_in_order(source, chunks, short))
        if changed == source:
            return chunks, lost, demoted
        source, demoted = changed, True


def section_points(
    markdown: str,
    sections: Sequence[Section],
    doc_id: str,
    metadata: Mapping[str, Any],
    *,
    title: str,
    filename: str,
    embedder: Embedder,
    sparse: SparseEncoder | None,
    options: ChunkingOptions,
    tokenizer: SupportsEncode,
    skip_section: Callable[[Section], bool] = lambda s: False,
    max_missing_lines: int = 0,
    check_digit_lines: bool = True,
    ingestion_date: str | None = None,
    demote_lost_headings: bool = True,
) -> SectionPoints:
    """Chunk, check and embed one filing; return its points, or raise and embed nothing.

    - Each section needs a non-blank ``name`` and a ``kind`` of :data:`SECTION_KINDS`, and
      together they must tile ``markdown`` (sorted by ``(start, end)``, the first at 0, each
      starting where the previous one ends, the last ending at ``len(markdown)``): ``ValueError``
      naming ``doc_id`` otherwise. They are taken in document order, whatever the order given.
    - A section for which ``skip_section`` is true is left out (``coverage["skipped_sections"]``):
      not chunked, not checked, never embedded.
    - A kept section whose text is blank, or which gives no chunk and loses no line (rules; page
      numbers too when ``check_digit_lines`` is False), is not a coverage failure: it is reported
      in ``coverage["empty_sections"]``. A section that gives no chunk and loses lines within
      ``max_missing_lines`` is not empty: its lines are counted in ``coverage["missing"]``.
    - Every other kept section is chunked alone, ``chunk_markdown(text, options=options,
      title=title, tokenizer=tokenizer, section=section.name)`` (the name is in the context only
      under ``options.section_context``: ``"<title> › Item 7 › …"``), and checked with
      ``missing_lines``. More than
      ``max_missing_lines`` lines held by no chunk (default 0: the ``coverage_max_missing_lines``
      setting) raises :class:`~rag_engine.coverage.CoverageError` with the section's name and
      ``doc_id``. All sections are checked **before any embedder call**, dense or sparse.
      Company filings need ``options`` with ``min_chunk_word_count=0``; under plain v2 a section
      of fewer than 15 words gives no chunk and is refused here, a section holding only a page
      number included (digit lines are checked by default).
    - ``demote_lost_headings`` (default True): a section that loses words of its headings (a
      paragraph the converter marked as a heading, too long for a context) is chunked again with
      those headings read as paragraphs; its name is then in ``coverage["demoted_sections"]``, a
      key present only when there is one. A section that loses no more
      than ``max_missing_lines`` lines is not touched, so the
      points of a filing that passed without this option are the same with it.
    - ``check_digit_lines`` (default True): lines of digits without a letter (a numeric table
      row, a page number) are checked too; False checks lines with a letter only. Rules and
      blank lines are never checked.
    - Chunk numbers run 0..n-1 over the kept sections in order; the id of chunk ``n`` is
      ``point_id(doc_id, 0, n)`` (a Markdown filing has no pages).
    - The payload is ``build_payload(doc_id, metadata, filename=filename, chunk_number=n,
      ingestion_date=..., text=chunk.text, page=None, context=chunk.context)`` plus ``section``
      and ``section_kind``. A section with a ``url`` gives its points that ``source_url`` (the
      source document of the section), in the place of the metadata's own, which the
      other sections keep; ``document_url`` (the filing's primary document) is never changed. A
      ``url`` is checked with the tiling (None or a non-blank string), skipped sections included.
      ``metadata`` may not set a reserved key (``section``, ``section_kind`` and ``context``
      included): ``ValueError`` naming it, before anything is chunked.
    - The dense vectors (``embedder.encode_passage``) and the sparse ones
      (``sparse.encode_passages``) are both computed from ``chunk.embedded_text``, the context
      and the text, so a heading is searchable by both. ``sparse=None`` gives an empty
      ``SectionPoints.sparse`` (dense-only collection). A filing without any chunk calls neither
      encoder; its ``dense`` has shape ``(0, embedder.dim)``.
    - ``ingestion_date``: written on every point; ``None`` means now
      (``datetime.datetime.now().isoformat()``, read once per filing).
    """
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"doc_id must be a non-blank string, got {doc_id!r}")
    if isinstance(max_missing_lines, bool) or not isinstance(max_missing_lines, int) or max_missing_lines < 0:
        raise ValueError(
            f"max_missing_lines must be an integer >= 0, got {max_missing_lines!r} (document {doc_id!r})"
        )
    if not isinstance(check_digit_lines, bool):
        raise TypeError(
            f"check_digit_lines must be True or False, got {check_digit_lines!r} (document {doc_id!r})"
        )
    if not isinstance(demote_lost_headings, bool):
        raise TypeError(
            f"demote_lost_headings must be True or False, got {demote_lost_headings!r} (document {doc_id!r})"
        )
    if ingestion_date is not None and (not isinstance(ingestion_date, str) or not ingestion_date.strip()):
        raise ValueError(
            f"ingestion_date must be a non-blank ISO 8601 string or None, got {ingestion_date!r}"
        )
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping, got {type(metadata).__name__} (document {doc_id!r})")
    # A reserved key in the metadata is the caller's error: found on a payload thrown away.
    build_payload(doc_id, metadata, filename=filename, chunk_number=0, ingestion_date="", text="", page=None)
    ordered = _check_tiling(markdown, sections, doc_id)

    kept: list[tuple[Section, Chunk]] = []
    skipped: list[str] = []
    empty: list[str] = []
    demoted: list[str] = []
    lines = missing = 0
    for section in ordered:
        if skip_section(section):
            skipped.append(section.name)
            continue
        text = markdown[section.start : section.end]
        if not text.strip():
            empty.append(section.name)
            continue
        chunks, lost, was_demoted = _chunk_section(
            text,
            options=options,
            title=title,
            tokenizer=tokenizer,
            digit_lines=check_digit_lines,
            demote=demote_lost_headings,
            allowed=max_missing_lines,
            section=section.name,
        )
        if was_demoted:
            demoted.append(section.name)
        if len(lost) > max_missing_lines:
            raise CoverageError(
                lost, section=section.name, doc_id=doc_id, start=section.start, end=section.end
            )
        lines += len(checked_lines(text, digit_lines=check_digit_lines))
        missing += len(lost)
        # Nothing a chunk must hold (rules; page numbers when digit lines are not checked): no
        # point, no failure.
        if not chunks and not lost:
            empty.append(section.name)
        kept.extend((section, chunk) for chunk in chunks)

    texts = [chunk.embedded_text for _, chunk in kept]
    if not texts:  # no chunk: no encoder call, and a dense array of the documented shape
        dense = np.zeros((0, embedder.dim), dtype=np.float32)
    else:
        dense = np.asarray(embedder.encode_passage(texts), dtype=np.float32)
    if len(dense) != len(texts):
        raise ValueError(
            f"the embedder returned {len(dense)} vectors for {len(texts)} chunks (document {doc_id!r})"
        )
    sparse_vectors = list(sparse.encode_passages(texts)) if sparse is not None and texts else []
    if sparse is not None and len(sparse_vectors) != len(texts):
        raise ValueError(
            f"the sparse encoder returned {len(sparse_vectors)} vectors for {len(texts)} chunks "
            f"(document {doc_id!r})"
        )

    when = ingestion_date if ingestion_date is not None else datetime.datetime.now().isoformat()
    ids: list[int] = []
    payloads: list[dict[str, Any]] = []
    for number, (section, chunk) in enumerate(kept):
        ids.append(point_id(doc_id, page_for_id(None), number))
        payload = build_payload(
            doc_id,
            metadata,
            filename=filename,
            chunk_number=number,
            ingestion_date=when,
            text=chunk.text,
            page=None,
            context=chunk.context,
        )
        if section.url is not None:
            # In the place of the metadata's source_url, if it has one: the key order is kept.
            payload["source_url"] = section.url
        payload["section"] = section.name
        payload["section_kind"] = section.kind
        payloads.append(payload)
    return SectionPoints(
        ids=ids,
        dense=dense,
        sparse=sparse_vectors,
        payloads=payloads,
        coverage={
            "lines": lines,
            "missing": missing,
            "chunks": len(kept),
            "skipped_sections": skipped,
            "empty_sections": empty,
            **({"demoted_sections": demoted} if demoted else {}),
        },
    )
