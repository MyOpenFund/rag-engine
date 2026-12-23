"""Chunking: one file in, its text chunks out.

Every supported format is first turned into a markdown document, then split by ChunkNorris's
``MarkdownChunker``, so chunks have the same granularity whatever the source format.

Why the cut must stay stable. The id of a point does not depend on the text of its chunk: it
is derived from the ``doc_id``, the page the chunk starts on and the position of the chunk
(:func:`rag_engine.schema.point_id`). So when a document is ingested again after anything
changed where it is cut (a chunker option, a parser option, the line-spacing measure, a
release of ChunkNorris):

* the points that have the same (page, index) as before are overwritten, with another text
  and another vector;
* the (page, index) pairs of the old cut that the new cut no longer produces are not touched:
  they stay in the collection as stale points, with the old text.

Nothing detects this. A change of chunking therefore requires a clean re-ingestion of the
document set (its old points removed first, or a new collection), not a re-run over it.

The parsing libraries (``chunknorris``, ``markitdown``) belong to the ``ingest`` extra and are
imported inside the functions: importing this module loads neither of them.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rag_engine.config import valid_ocr_languages
from rag_engine.errors import RagEngineError

if TYPE_CHECKING:
    from chunknorris.chunkers.markdown_chunker import SupportsEncode

__all__ = [
    "ENABLE_OCR_ENV",
    "HEADER_LEVELS",
    "OCR_MODES",
    "PDF_ADD_HEADERS",
    "PDF_BODY_LINE_SPACING",
    "PDF_ENABLE_ML_FEATURES",
    "PDF_EXTRACT_TABLES",
    "SUPPORTED_EXTENSIONS",
    "TESSDATA_PREFIX_ENV",
    "UNICODE_FORMS",
    "Chunk",
    "ChunkingOptions",
    "UnsupportedFormatError",
    "check_ocr_languages",
    "chunk_file",
    "chunk_markdown",
    "load_tokenizer",
    "ocr_available",
]

logger = logging.getLogger(__name__)

#: Extensions :func:`chunk_file` reads, lower-case with the dot.
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".docx", ".xlsx", ".csv", ".pptx", ".txt", ".md")

#: Accepted values of the ``ocr`` argument of :func:`chunk_file`.
OCR_MODES: tuple[str, ...] = ("auto", "always", "never")

#: Host switch for OCR, read by :func:`ocr_available`. OCR counts as available only when it is
#: ``true`` (any case). It only decides what ``ocr="auto"`` does.
ENABLE_OCR_ENV = "ENABLE_OCR"
#: Where Tesseract's ``*.traineddata`` files are; PyMuPDF reads this variable itself.
TESSDATA_PREFIX_ENV = "TESSDATA_PREFIX"

#: Accepted values of :attr:`ChunkingOptions.max_headers_to_use`.
HEADER_LEVELS: tuple[str, ...] = ("h1", "h2", "h3", "h4", "h5", "h6")

#: The Unicode forms of the chunk text (:attr:`ChunkingOptions.unicode_form`): ``"NFKD"``, the
#: form ChunkNorris writes every line in (v1, v2), and ``"NFKC"``, that text composed again (v3).
UNICODE_FORMS: tuple[str, ...] = ("NFKD", "NFKC")


def _names_section(version: str) -> bool:
    """Whether the label ``version`` names the section context: ``"section"`` is one of its
    ``+``-separated parts (``"v2+section"``, ``"v2+min_words=0+section"``)."""
    return "section" in version.split("+")[1:]


def _is_v3_label(version: str) -> bool:
    """Whether ``version`` names composed (NFKC) text: ``"v3"``, or a label derived from it,
    ``"v3+..."``, by which a caller names what it changed (``"v3+min_words=0"``)."""
    return version == "v3" or version.startswith("v3+")


# What ``PdfParser`` is built with, besides the OCR mode and languages. These are the defaults
# of ChunkNorris 1.3.7 and 1.5.0, which production documents were parsed with; they are passed
# by name so that a release changing a default does not change the chunks. They are constants,
# not arguments of chunk_file: changing one changes where PDFs are cut, which requires a clean
# re-ingestion of the documents (see the module docstring). ``table_finder`` is the one
# PdfParser argument left to the library: its default is an object (``TableFinder()``), not a
# value that can be written here.
#: Tables are extracted and written as markdown tables.
PDF_EXTRACT_TABLES = True
#: Headers are looked for (table of contents of the document or of its metadata) and marked.
PDF_ADD_HEADERS = True
#: Line spacing of the body text; ``None``: measured per document (see :func:`_safe_line_spacing`).
PDF_BODY_LINE_SPACING = None
#: ChunkNorris's page classifier model is not loaded.
PDF_ENABLE_ML_FEATURES = False

# ``MarkdownChunker`` can also split on a token count, given a tokenizer. The engine counts in
# words only; passed by name for the same reason as above. The token cap of the v2 profile is
# enforced by :func:`_enforce_token_cap` instead: ChunkNorris's own token split cuts a table
# anywhere and does not repeat its header row.
_CHUNKER_HARD_MAX_TOKEN_COUNT = None

_INSTALL_HINT = "document parsing needs the ingest extra: pip install 'myopenfund-rag-engine[ingest]'"

_patch_warning_logged = False

#: The fractions and superscripts of Unicode. NFKD, the form ChunkNorris puts every line in, writes
#: them as plain digits, which run into the number before them: ``4¼`` becomes ``41⁄4`` and ``10²``
#: becomes ``102``. ``Chunk.text`` and ``Chunk.context`` keep them (:func:`_patch_markdown_line`).
_NUMBER_CHARACTERS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅟↉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"
_NUMBER_CHARACTER = re.compile(f"([{_NUMBER_CHARACTERS}])")
_WRITTEN_OUT = str.maketrans({c: unicodedata.normalize("NFKD", c) for c in _NUMBER_CHARACTERS})
#: Where a ``MarkdownLine`` keeps its text with these characters (set only on a line that has one).
_KEPT_TEXT = "_rag_engine_kept_text"


def _written_out(text: str) -> str:
    """``text`` with its fractions and superscripts as NFKD writes them (``4¼`` gives ``41⁄4``).

    The form the cut, the embedding and the lexical indexes work on, as before ``text`` kept them:
    neither the chunks nor their vectors depend on whether a collection's text was repaired.
    """
    return text.translate(_WRITTEN_OUT)


@dataclass(frozen=True)
class Chunk:
    """One piece of a document.

    ``text`` is the chunk as the chunker produced it, in Unicode NFKD (v1, v2) or NFKD composed
    again with NFC (v3, :attr:`ChunkingOptions.unicode_form`), but for the fractions and
    superscripts, kept as the document has them (``4¼``, ``10²``). ``page`` is the page the chunk
    starts on, as numbered by ChunkNorris (from 0), or ``None`` for a format without pages.

    ``context`` is the path of headings the chunk sits under, ``"<title> › <h1> › <h2> …"``;
    ``None`` unless the chunking profile has ``context_header`` (v2). A chunk is embedded as
    :attr:`embedded_text`, so that every consumer (indexing, token counting) agrees.
    """

    text: str
    page: int | None
    context: str | None = None

    @property
    def embedded_text(self) -> str:
        """The text to embed: ``context + "\\n\\n" + text``, ``text`` alone without a context.

        Fractions and superscripts are written out as NFKD does (``4¼`` is embedded as ``41⁄4``), so
        that the vectors are those of the points stored before ``text`` kept these characters.
        """
        if self.context is None:
            return _written_out(self.text)
        return _written_out(f"{self.context}\n\n{self.text}")


@dataclass(frozen=True)
class ChunkingOptions:
    """Sizes the chunker works with; the defaults are the ones production documents were chunked with.

    They are ChunkNorris's own ``MarkdownChunker`` arguments, same names, and its defaults in
    1.3.7 and 1.5.0. Sizes are counted in words.

    - ``max_headers_to_use``: deepest header level a document is split on, ``"h1"`` to ``"h6"``.
    - ``max_chunk_word_count``: soft maximum. A longer chunk is split only where it has deeper
      headers to split on.
    - ``hard_max_chunk_word_count``: hard maximum. A longer chunk is always split.
    - ``min_chunk_word_count``: a chunk with fewer words is dropped.

    Changing a value changes where documents are cut. The ids do not follow the text (they
    come from ``doc_id``, page and chunk index), so re-ingesting a document with other options
    overwrites the points that keep their (page, index) with another text and vector, and
    leaves the surplus (page, index) pairs of the old cut behind as stale points. A collection
    is to be ingested with one set of options; changing them requires a clean re-ingestion of
    the document set. ``ValueError`` for a value that cannot be used.

    The fields below are off by default: ``ChunkingOptions()`` is the v1 profile, the one
    production collections were ingested with, and cuts documents as it always did. They make the
    v2 profile (:meth:`v2`) and need a tokenizer (see :func:`chunk_markdown`):

    - ``max_chunk_token_count``: hard maximum of tokens of an embedded chunk (its context
      included), ``None`` for no token limit. It is checked with the tokenizer given by the
      caller, so it needs to be the one of the embedding model.
    - ``table_rows_per_chunk``: a markdown table longer than the cap is cut into chunks of this
      many rows, each starting with the header row and the separator line. ``None``: as many
      rows as fit under the cap. Only with ``max_chunk_token_count`` (refused otherwise: the
      tables are cut by the token splitter alone).
    - ``context_header``: each chunk carries ``context``, its path of headings, and the
      heading lines at the top of its text are dropped (the context says the same).
    - ``context_max_tokens``: most tokens a context may take. A longer one loses its middle
      heading levels, then words of its last label and of its title, then characters, until it
      fits. At most half of ``max_chunk_token_count`` (so at least half of the cap is left for the
      text), and only with ``context_header``; both are refused otherwise.
      ``None``: no limit of its own (it still has to leave room for text under the cap:
      ``ValueError`` at chunking time when not even one character fits).
    - ``overlap_tokens``: when one over-long block (a paragraph, a line, a table row) is cut in
      windows of words, the end of a window is repeated at the start of the next, up to this
      many tokens. There is no overlap between the pieces of a table, nor between paragraphs or
      lines packed together; only between the windows of a single block.
    - ``repeat_first_row_when_blank_header``: when a table is split and its header row is blank
      (every cell empty or whitespace, as MarkItDown writes the tables of converted filings, whose
      years sit in the first data rows), the head rows of the table are repeated after the
      separator line in every piece, so that a row cut from the top of its table keeps its years.
      The head rows are the leading non-blank data rows up to and including the first one with a
      year-like cell (``19xx`` or ``20xx`` as a word), looked for in the first
      ``repeat_head_max_rows`` non-blank rows; blank rows are skipped and never repeated. With no
      such row there, or with ``repeat_head_max_rows`` unset, the head is the first non-blank row
      alone (a table whose rows are all blank repeats nothing). The repeated copies count against
      ``max_chunk_token_count``; they are not counted in ``table_rows_per_chunk``. A piece whose
      first row does not fit beside the header and the head gets the header alone. A table whose
      header has a non-blank cell, or that fits whole, is cut as before. Only with
      ``max_chunk_token_count`` (refused otherwise: there is no table split without it).
    - ``repeat_head_max_rows``: the most non-blank rows the head may hold (the years row included);
      ``None``: the first non-blank row alone.
      Unused without ``repeat_first_row_when_blank_header`` (one switch turns repetition off).
    - ``repeat_head_max_tokens``: the most tokens the head rows may take (counted by the tokenizer,
      its special tokens included); a longer head is not repeated whole: the pieces get the
      header and, with ``repeat_year_row_alone``, its years row alone, else the header alone.
      ``None``: no bound of its own.
      Unused without ``repeat_first_row_when_blank_header`` (one switch turns repetition off).
    - ``repeat_year_row_alone``: when the head rows take more than ``repeat_head_max_tokens`` and
      end with a years row (found within the ``repeat_head_max_rows`` scan), that years row alone
      is repeated, if it is a pure years row and fits the bound by itself; else nothing is
      repeated. Pure: every non-empty cell a period (``2025``, ``FY2024``, ``June 30, 2025``,
      ``Q4 2024``, ``2024 vs. 2023 % Change``) or a short digit-free label (``Total``,
      ``(In millions)``), one of them a year; an amount, ``$``, a link or a long text makes it a
      data row (an equity balance, a dividend or an exhibit row with a date), never repeated.
      A head of one row (a years row first, or no years row in the scan) has nothing to fall
      back on.
      Unused without ``repeat_first_row_when_blank_header`` (one switch turns repetition off).
    - ``year_row_label_max_words``, ``year_row_label_max_chars``: the longest label cell a pure
      years row may hold for ``repeat_year_row_alone``, in words and in characters (a column name
      such as ``Thereafter`` or ``(In millions)``, not a sentence); a longer cell makes the row a
      data row. ``None``: no bound of its own. Unused without ``repeat_year_row_alone``.
    - ``version``: a label of the profile, ``"v1"`` or ``"v2"``, for a collection to record
      what it was ingested with. It changes nothing in the cut, and ``"v1"`` is refused when
      any of the fields above is set, so it cannot claim a v1 cut that is not; ``"v2"`` names
      every v2 cut (0.3.0 and 0.3.1 differ by ``repeat_year_row_alone``): a caller that records
      the cut names the fields that tell them apart. ``"v3"`` is v2 with ``unicode_form="NFKC"``.
      A label derived from it names what the caller changed: ``"v3+min_words=0"`` for
      ``dataclasses.replace(ChunkingOptions.v3(), min_chunk_word_count=0, version=...)``.
    - ``cleanup_max_passes``: the most times ChunkNorris's markdown cleanup is run on a text
      before the ``---`` rules are applied (every profile; it changes no chunk of a text that
      needs fewer). A pass removes one level of base64 images nested in one another, so a text
      that needs more passes is refused (``ValueError``) instead of being parsed on a string the
      rules were not checked on, which could lose a page; the bound also keeps a crafted text from
      costing a pass per nesting level of its whole length. Real documents need 1 or 2 passes (a
      single image whose removal leaves an indent or three line breaks needs 2), hence the
      minimum of 2: no text the cleanup settled before this bound existed is refused.
    - ``unicode_form``: the Unicode form of the chunk text, one of :data:`UNICODE_FORMS`.
      ``"NFKD"`` (v1, v2) is the text as ChunkNorris writes it. ``"NFKC"`` (v3) composes it again
      (NFC), after the fractions are put back and before the context and the token cap: the
      ``intfloat/multilingual-e5-base`` tokenizer does not compose, so NFKD Korean is cut into
      single jamo (23 tokens for ``삼성전자 영업이익``, 4 composed), and Vietnamese and voiced kana
      lose tokens too; Latin text gets the same e5 tokens, but not the same BM25 terms (the sparse
      tokenizer splits at combining marks). A collection of NFKC chunks is searched with
      ``query_form="NFKC"`` (:func:`rag_engine.search.search`). The version label follows the
      form: ``"NFKC"`` is accepted under ``"v3"`` and the labels that start with ``"v3+"`` only,
      and they need it; ``"v3"`` itself also needs the context header and a token cap. The title
      is put in NFKC too, fractions and superscripts kept. Any other label is free and always
      NFKD text (``ingest_document`` accepts ``"v1"`` and ``"v2"`` alone of these).
    - ``section_context``: the name of the section a text is cut from (``chunk_markdown``'s
      ``section``, ``"Item 7"``) follows the title in the context, ``"<title> › Item 7 › <h1> …"``
      (Backlog RAG 8i: converted filings have no ``#`` headings, so their context was the title
      alone). It needs ``context_header``, and the version label names it: it is on if and only
      if ``section`` is one of the ``+``-separated parts of ``version`` (``"v2+section"``,
      ``"v3+section"``, ``"v2+min_words=0+section"``). ``ingest_document`` refuses it (no sections).
    """

    max_headers_to_use: str = "h4"
    max_chunk_word_count: int = 200
    hard_max_chunk_word_count: int = 400
    min_chunk_word_count: int = 15
    max_chunk_token_count: int | None = None
    table_rows_per_chunk: int | None = None
    context_header: bool = False
    overlap_tokens: int = 0
    context_max_tokens: int | None = None
    repeat_first_row_when_blank_header: bool = False
    repeat_head_max_rows: int | None = None
    repeat_head_max_tokens: int | None = None
    repeat_year_row_alone: bool = False
    year_row_label_max_words: int | None = None
    year_row_label_max_chars: int | None = None
    version: str = "v1"
    cleanup_max_passes: int = 32
    unicode_form: str = "NFKD"
    section_context: bool = False

    @classmethod
    def v2(cls) -> ChunkingOptions:
        """The v2 profile: chunks that fit the 512-token window of e5-base, with a context.

        - ``max_chunk_token_count=480``: 512 (the window of e5-base) minus 2 special tokens
          minus a margin for the ``"passage: "`` prefix and for differences between token counts.
        - ``table_rows_per_chunk=None``: a long table is split by tokens, the header row and the
          separator line repeated in every piece.
        - ``context_header=True``: the title and headings above a chunk are embedded with it.
        - ``overlap_tokens=32``: overlap between the windows of an over-long block.
        - ``context_max_tokens=120``: a quarter of the cap (the most allowed is half), so that the
          context never crowds the text out.
        - ``repeat_first_row_when_blank_header=True``: a split table with a blank header row repeats
          its head rows, through the years row of a converted filing's table, in every piece.
        - ``repeat_head_max_rows=3``: a label row (``Year Ended December 31,``), a unit row and the
          years row, the most seen in converted 10-Ks.
        - ``repeat_head_max_tokens=120``: as ``context_max_tokens``, a quarter of the cap.
        - ``repeat_year_row_alone=True``: a head over that bound (a wide label row over a wide
          years row, as in AMZN's commitments table) still repeats its years row when that row
          fits the bound alone, if it is a pure years row (no amount, link or long text).
        - ``year_row_label_max_words=6``, ``year_row_label_max_chars=48``: the longest label of a
          pure years row: they hold MSFT's ``(In millions, issuance by calendar year)`` (6 words,
          40 characters) and refuse a sentence such as a fair-value table's ``Quoted Prices in
          Active Markets for Identical Assets``.

        A collection ingested with v1 needs a clean re-ingestion to move to v2.
        """
        return cls(
            max_chunk_token_count=480,
            table_rows_per_chunk=None,
            context_header=True,
            overlap_tokens=32,
            context_max_tokens=120,
            repeat_first_row_when_blank_header=True,
            repeat_head_max_rows=3,
            repeat_head_max_tokens=120,
            repeat_year_row_alone=True,
            year_row_label_max_words=6,
            year_row_label_max_chars=48,
            version="v2",
        )

    @classmethod
    def v3(cls) -> ChunkingOptions:
        """The v3 profile: :meth:`v2` with the chunk text composed (``unicode_form="NFKC"``).

        For Korean, Vietnamese and Japanese text, which the tokenizer of e5-base cuts into more,
        rarer tokens in NFKD. A v3 collection is a new collection, searched with
        ``query_form="NFKC"``; v1 and v2 collections are unchanged.
        """
        return dataclasses.replace(cls.v2(), unicode_form="NFKC", version="v3")

    def __post_init__(self) -> None:
        if self.max_headers_to_use not in HEADER_LEVELS:
            raise ValueError(
                f"max_headers_to_use must be one of {', '.join(HEADER_LEVELS)}, "
                f"got {self.max_headers_to_use!r}"
            )
        for name, minimum in (
            ("max_chunk_word_count", 1),
            ("hard_max_chunk_word_count", 1),
            ("min_chunk_word_count", 0),
            ("cleanup_max_passes", 2),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
        if self.max_chunk_word_count > self.hard_max_chunk_word_count:
            raise ValueError(
                f"max_chunk_word_count ({self.max_chunk_word_count}) must not exceed "
                f"hard_max_chunk_word_count ({self.hard_max_chunk_word_count})"
            )
        for name, minimum, nullable in (
            ("max_chunk_token_count", 8, True),
            ("table_rows_per_chunk", 1, True),
            ("overlap_tokens", 0, False),
            ("context_max_tokens", 1, True),
            ("repeat_head_max_rows", 1, True),
            ("repeat_head_max_tokens", 1, True),
            ("year_row_label_max_words", 1, True),
            ("year_row_label_max_chars", 1, True),
        ):
            value = getattr(self, name)
            if value is None and nullable:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}, got {value!r}")
        if self.max_chunk_token_count is not None and self.overlap_tokens >= self.max_chunk_token_count:
            raise ValueError(
                f"overlap_tokens ({self.overlap_tokens}) must be below max_chunk_token_count "
                f"({self.max_chunk_token_count})"
            )
        if (
            self.max_chunk_token_count is not None
            and self.context_max_tokens is not None
            and self.context_max_tokens > self.max_chunk_token_count // 2
        ):
            raise ValueError(
                f"context_max_tokens ({self.context_max_tokens}) must be at most half of "
                f"max_chunk_token_count ({self.max_chunk_token_count}), so that at least half of the "
                "cap is left for the text"
            )
        if self.table_rows_per_chunk is not None and self.max_chunk_token_count is None:
            raise ValueError(
                "table_rows_per_chunk cuts tables under the token cap: it needs max_chunk_token_count"
            )
        if self.context_max_tokens is not None and not self.context_header:
            raise ValueError("context_max_tokens limits the context: it needs context_header=True")
        if not isinstance(self.context_header, bool):
            raise ValueError(f"context_header must be a bool, got {self.context_header!r}")  # noqa: TRY004
        if not isinstance(self.repeat_first_row_when_blank_header, bool):
            raise ValueError(  # noqa: TRY004
                "repeat_first_row_when_blank_header must be a bool, "
                f"got {self.repeat_first_row_when_blank_header!r}"
            )
        if not isinstance(self.repeat_year_row_alone, bool):
            raise ValueError(  # noqa: TRY004
                f"repeat_year_row_alone must be a bool, got {self.repeat_year_row_alone!r}"
            )
        if self.repeat_first_row_when_blank_header and self.max_chunk_token_count is None:
            raise ValueError(
                "repeat_first_row_when_blank_header repeats a row in the pieces of a table split under "
                "the token cap: it needs max_chunk_token_count"
            )
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError(f"version must be a non-empty string, got {self.version!r}")
        if not isinstance(self.unicode_form, str) or self.unicode_form not in UNICODE_FORMS:
            raise ValueError(
                f"unicode_form must be one of {', '.join(UNICODE_FORMS)}, got {self.unicode_form!r}"
            )
        if self.unicode_form != "NFKD" and not _is_v3_label(self.version):
            raise ValueError(
                'unicode_form="NFKC" is for the version "v3" and the labels derived from it ("v3+...") '
                f"only, got version {self.version!r} (use v3())"
            )
        if self.version == "v3" and (
            self.unicode_form != "NFKC" or not self.context_header or self.max_chunk_token_count is None
        ):
            raise ValueError(
                'version "v3" is the v2 cut (context header, token cap) with unicode_form="NFKC" (use v3())'
            )
        if not isinstance(self.section_context, bool):
            raise ValueError(f"section_context must be a bool, got {self.section_context!r}")  # noqa: TRY004
        if self.section_context != _names_section(self.version):
            raise ValueError(
                "section_context is on if and only if the version label names it, as one of its "
                f'"+" parts ("v2+section"): got section_context={self.section_context} and version '
                f"{self.version!r}"
            )
        if self.section_context and not self.context_header:
            raise ValueError("section_context puts the section in the context: it needs context_header=True")
        if _is_v3_label(self.version) and self.unicode_form != "NFKC":
            raise ValueError(
                f'version {self.version!r} is derived from "v3": it needs unicode_form="NFKC" (derive it '
                "from v3())"
            )
        if self.version == "v1" and (
            self.max_chunk_token_count is not None
            or self.table_rows_per_chunk is not None
            or self.context_header
            or self.overlap_tokens
            or self.context_max_tokens is not None
            or self.repeat_first_row_when_blank_header
            or self.repeat_head_max_rows is not None
            or self.repeat_head_max_tokens is not None
            or self.repeat_year_row_alone
            or self.year_row_label_max_words is not None
            or self.year_row_label_max_chars is not None
        ):
            raise ValueError(
                'version "v1" is the profile without any v2 field: set version="v2" (or use v2())'
            )


class UnsupportedFormatError(RagEngineError, ValueError):
    """The file's extension is not one of :data:`SUPPORTED_EXTENSIONS`.

    A ``ValueError``, so code written before this class existed still catches it, and a
    :class:`rag_engine.errors.RagEngineError`. The parsing
    libraries raise plain ``ValueError`` of their own (an empty CSV, for instance): catch this
    class to tell "not a format the engine reads" from "a file the parser could not read".
    """


def check_ocr_languages(ocr_languages: object) -> str:
    """Return ``ocr_languages`` when it is a usable Tesseract language string, else ``ValueError``.

    The rule is :func:`rag_engine.config.valid_ocr_languages`, the one :class:`Settings`
    applies: codes joined by ``+``, no whitespace (``"eng"``, ``"eng+fra"``). :func:`chunk_file`
    and ``ingest_document`` both call this, so a value refused by the settings is refused by
    them too, and the reverse.
    """
    if not valid_ocr_languages(ocr_languages):
        raise ValueError(
            "ocr_languages must be Tesseract language codes joined by '+', without whitespace "
            f"(for example 'eng+fra'), got {ocr_languages!r}"
        )
    return ocr_languages  # type: ignore[return-value]  # a str: valid_ocr_languages checked it


def ocr_available() -> bool:
    """Whether OCR can be used on this host, which is what ``ocr="auto"`` depends on.

    True when the environment variable ``ENABLE_OCR`` is ``true`` (any case; unset means off)
    and ``TESSDATA_PREFIX`` is set. Both are read at each call, and nothing is changed. No
    Tesseract binary is looked for: PyMuPDF has its own Tesseract engine and only needs the
    language data.
    """
    if os.environ.get(ENABLE_OCR_ENV, "false").lower() != "true":
        return False
    return bool(os.environ.get(TESSDATA_PREFIX_ENV))


def _point_tessdata_prefix_at_language_data() -> None:
    """Change ``TESSDATA_PREFIX``, for this process, to its ``tessdata`` sub-folder if it has one.

    PyMuPDF expects ``TESSDATA_PREFIX`` to be the folder holding the ``*.traineddata`` files.
    Some systems set it to the parent folder, and OCR then fails with "eng.traineddata file not
    found". Called by :func:`chunk_file` when OCR may run on a PDF, and only then. Nothing is
    done when the variable is unset or has no ``tessdata`` sub-folder.
    """
    prefix = os.environ.get(TESSDATA_PREFIX_ENV)
    if not prefix:
        return
    nested = os.path.join(prefix, "tessdata")
    if os.path.isdir(nested):
        os.environ[TESSDATA_PREFIX_ENV] = nested


def chunk_file(
    path: str | os.PathLike[str],
    *,
    ocr: str = "auto",
    ocr_languages: str = "eng",
    options: ChunkingOptions | None = None,
    tokenizer: SupportsEncode | None = None,
) -> list[Chunk]:
    """Parse the file at ``path`` and return its chunks, in document order.

    The format is chosen by the file extension, whatever its case; see
    :data:`SUPPORTED_EXTENSIONS`. PDF, DOCX, XLSX and CSV are parsed by ChunkNorris; PPTX is
    converted to markdown by MarkItDown; TXT and MD are read as UTF-8 text, invalid bytes
    being replaced by U+FFFD with a warning.

    ``ocr`` and ``ocr_languages`` only matter for PDF:

    - ``"auto"``: when OCR is available on the host (:func:`ocr_available`), ChunkNorris
      decides page by page whether to run it; when it is not, no OCR.
    - ``"always"``: OCR is run on every page, whatever :func:`ocr_available` says: the
      ``ENABLE_OCR`` switch is not looked at. The language data must still be found by PyMuPDF,
      through ``TESSDATA_PREFIX``.
    - ``"never"``: no OCR.

    When OCR may run (``"always"``, or ``"auto"`` on a host where OCR is available), a
    ``TESSDATA_PREFIX`` set to the parent of a ``tessdata`` folder is changed to that folder
    for the running process. The environment is never changed otherwise.

    ``ocr_languages`` is the Tesseract language string (``"eng"``, ``"eng+fra"``); it is given
    by the caller (``Settings.ocr_languages``), never read from the environment here. It is
    checked for every format, with the rule of the settings (:func:`check_ocr_languages`).

    ``options`` are the chunker's sizes, for every format; ``None`` means ``ChunkingOptions()``,
    the values production documents were chunked with. ``tokenizer`` is needed when
    ``options.max_chunk_token_count`` is set (``ValueError`` without), and ignored otherwise;
    see :func:`chunk_markdown`. The context of a chunk then starts with the file's name, without
    its extension. ``ValueError`` too for a text whose base64 images are nested deeper than
    ``options.cleanup_max_passes`` allows (markdown, text and slides).

    Chunks whose text is empty or whitespace are left out. A document with no extractable text
    (an empty file, a scanned PDF read without OCR) gives ``[]``.

    Raises :class:`UnsupportedFormatError` (a ``ValueError``) for an unsupported extension,
    plain ``ValueError`` for an unknown ``ocr`` mode, an ``ocr_languages`` that is not a list
    of language codes joined by ``+``, or an
    ``options`` that is not a :class:`ChunkingOptions`, and ``ImportError`` when the ``ingest``
    extra is not installed. Any error of the parsing libraries, other than "no text found", is
    raised unchanged, whatever its type (an empty CSV gives the parser's own ``ValueError``).
    """
    if not isinstance(ocr, str) or ocr not in OCR_MODES:
        raise ValueError(f"ocr must be one of {', '.join(OCR_MODES)}, got {ocr!r}")
    check_ocr_languages(ocr_languages)
    if options is None:
        options = ChunkingOptions()
    elif not isinstance(options, ChunkingOptions):
        raise ValueError(f"options must be a ChunkingOptions or None, got {options!r}")
    _check_tokenizer(options, tokenizer)
    filepath = os.fspath(path)
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFormatError(
            f"format {ext!r} is not supported: {filepath!r} (supported: {', '.join(SUPPORTED_EXTENSIONS)})"
        )

    try:
        from chunknorris.chunkers import MarkdownChunker
        from chunknorris.core.components import MarkdownLine
        from chunknorris.exceptions import TextNotFoundException
        from chunknorris.parsers import CSVParser, DocxParser, ExcelParser, MarkdownParser, PdfParser
    except ImportError as error:
        raise _missing_dependency(error) from error
    _patch_line_spacing(PdfParser)
    _patch_markdown_line(MarkdownLine)

    try:
        if ext == ".pptx":
            document = _parse_markdown(
                MarkdownParser, _pptx_to_markdown(filepath), options.cleanup_max_passes
            )
        elif ext in (".txt", ".md"):
            # MarkdownParser.parse_file is strict about the encoding; the text is read here.
            document = _parse_markdown(MarkdownParser, _read_text(filepath), options.cleanup_max_passes)
        elif ext == ".pdf":
            use_ocr = ("auto" if ocr_available() else "never") if ocr == "auto" else ocr
            if use_ocr != "never":
                # OCR may run: a forced "always" needs the language data as much as "auto",
                # whatever the ENABLE_OCR switch says.
                _point_tessdata_prefix_at_language_data()
            document = PdfParser(
                use_ocr=use_ocr,
                ocr_language=ocr_languages,
                extract_tables=PDF_EXTRACT_TABLES,
                add_headers=PDF_ADD_HEADERS,
                body_line_spacing=PDF_BODY_LINE_SPACING,
                enable_ml_features=PDF_ENABLE_ML_FEATURES,
            ).parse_file(filepath)
        elif ext == ".docx":
            document = DocxParser().parse_file(filepath)
        elif ext == ".xlsx":
            document = ExcelParser().parse_file(filepath)
        else:
            # .csv: the delimiter is detected by the parser.
            document = CSVParser().parse_file(filepath)
        raw_chunks = _markdown_chunker(MarkdownChunker, options).chunk(document)
    except TextNotFoundException:
        # ChunkNorris raises instead of returning nothing when a document has no text at all
        # (a PDF without a text layer read with OCR off, for instance). Not an error here.
        return []

    title = os.path.splitext(os.path.basename(filepath))[0]
    return _to_chunks(raw_chunks, options, title, tokenizer)


def chunk_markdown(
    text: str,
    *,
    options: ChunkingOptions | None = None,
    title: str | None = None,
    tokenizer: SupportsEncode | None = None,
    section: str | None = None,
) -> list[Chunk]:
    """Chunk a markdown string, in document order; no file is involved.

    ``options`` as in :func:`chunk_file` (``None``: v1). ``tokenizer`` is any object with an
    ``encode(text) -> list`` method (see :func:`load_tokenizer`); it is required when
    ``options.max_chunk_token_count`` is set, and ``ValueError`` is raised without it.
    ``ValueError`` too for a text whose base64 images are nested deeper than
    ``options.cleanup_max_passes`` allows.

    With a token cap, no chunk has more than ``max_chunk_token_count`` tokens once embedded
    (:attr:`Chunk.embedded_text`, the tokenizer's special tokens included). A chunk under the cap
    is left as ChunkNorris cut it. A longer one is split: a markdown table into pieces that each
    repeat its header row and separator line (and its head rows, through the years row, under a
    blank header, with ``repeat_first_row_when_blank_header``), other text by paragraphs, a
    paragraph longer than the cap by windows of words with ``overlap_tokens`` of overlap. Pieces
    keep the page of the chunk they come from.

    With ``context_header``, ``title`` is the first element of ``Chunk.context`` (the first
    heading is not repeated when it is the title); without a title the context is the headings.
    ``section`` is the name of the section ``text`` was cut from (``"Item 7"``): under
    ``options.section_context`` it follows the title (``"<title> › Item 7 › <h1> …"``), and a
    first heading equal to it is not repeated; otherwise it is ignored. A blank ``section`` is
    none; one that is not a string is a ``ValueError``.

    No front matter is read: a text that starts with ``---`` (a page break, a YAML header) keeps
    all its words, and so does a line glued to a rule (``"---UNITED STATES"``). A YAML header is
    plain text, its closing ``---`` a thematic break.
    """
    if options is None:
        options = ChunkingOptions()
    elif not isinstance(options, ChunkingOptions):
        raise ValueError(f"options must be a ChunkingOptions or None, got {options!r}")
    _check_tokenizer(options, tokenizer)
    if section is not None and not isinstance(section, str):
        raise ValueError(f"section must be a string or None, got {section!r}")
    section = section.strip() or None if section is not None and options.section_context else None
    try:
        from chunknorris.chunkers import MarkdownChunker
        from chunknorris.core.components import MarkdownLine
        from chunknorris.exceptions import TextNotFoundException
        from chunknorris.parsers import MarkdownParser
    except ImportError as error:
        raise _missing_dependency(error) from error
    _patch_markdown_line(MarkdownLine)
    try:
        raw_chunks = _markdown_chunker(MarkdownChunker, options).chunk(
            _parse_markdown(MarkdownParser, text, options.cleanup_max_passes)
        )
    except TextNotFoundException:
        return []
    return _to_chunks(raw_chunks, options, title, tokenizer, section)


#: The runs of three dashes or more a text starts with, the whitespace (a BOM included) around them.
_LEADING_RULES = re.compile(r"\A[\s\ufeff]*(?:-{3,}[\s\ufeff]*)+")

#: A word character, the test for text glued to a rule.
_WORD_CHARACTER = re.compile(r"\w")


def _is_setext_rule(line: str) -> bool:
    """Whether ChunkNorris reads ``line`` as a setext underline when the line above is not blank."""
    return line.startswith(("---", "==="))


def _toggles_code_fence(line: str) -> bool:
    """Whether ChunkNorris's ``convert_setext_to_atx`` opens or closes a code block on ``line``."""
    return line.startswith("```") and "```" not in line[3:]


def _split_glued_rule(line: str) -> tuple[str, str] | None:
    """``(rule, text)`` for a setext ``line`` glued to text with a word in it; ``None`` otherwise.

    ``rule`` is the run of ``-`` or ``=`` the line starts with; the spaces and tabs after it are
    dropped. Linear in the length of the line (no backtracking regex).
    """
    run_end = len(line) - len(line.lstrip(line[0]))
    text = line[run_end:].lstrip(" \t")
    if _WORD_CHARACTER.search(text) is None:
        return None
    return line[:run_end], text


#: What may stand before the opening ``---`` of a YAML header: whitespace and a byte order mark.
_BEFORE_YAML = " \t\r\n\ufeff"
#: The lines that close a YAML header: ``---``, with the ``\r`` of a CRLF text.
_YAML_CLOSINGS = frozenset({"---", "---\r"})


def _yaml_closing_line(text: str) -> int | None:
    """The index of the line that closes the YAML header ``text`` starts with, ``None`` for none.

    The line ChunkNorris's ``parse_metadata`` reads as the end of a YAML header: the first ``---``
    line after the opening one. A byte order mark (and whitespace) before the opening ``---``, and
    the ``\r`` of CRLF line ends, are allowed: ``parse_metadata`` does not see such a header, but
    :func:`_markdown_for_parser` strips the opening dashes all the same, and the closing line
    would then make a heading of the last key.
    """
    opening = text.lstrip(_BEFORE_YAML)
    if not opening.startswith("---"):
        return None
    lines = text.split("\n")
    first = text.count("\n", 0, len(text) - len(opening))
    return next((index for index in range(first + 1, len(lines)) if lines[index] in _YAML_CLOSINGS), None)


def _markdown_for_parser(text: str) -> str:
    """``text`` changed so that ChunkNorris's ``MarkdownParser.parse_string`` drops no word.

    ``text`` is the output of ``MarkdownParser.cleanup_string`` (see :func:`_parse_markdown`), the
    string the next steps of the parser see. Two of them (ChunkNorris 1.3.7 to 1.5.0) lose text
    on lines that start with ``---``. Converted filings have ``---`` page breaks, sometimes glued
    to the next line (``"---UNITED STATES"``) or stacked, and a section cut at an offset often
    starts on one.

    - Front matter. ``parse_metadata`` drops, when the string starts with ``---`` and a later line
      is exactly ``---``, everything up to that line as YAML. rag-engine never reads front matter
      (documents are not Jekyll pages): the runs of dashes the text starts with are removed, with
      the whitespace (a BOM included) around them, so a YAML header is kept as plain text. The
      line that would have closed it gets a blank line above it: it is then a thematic break,
      not the underline of a heading made of the line above (the last key of a header).
    - Setext headings. ``convert_setext_to_atx`` reads a line that starts with ``---`` or
      ``===`` under a non-blank line as the underline of a heading: it drops the line whole,
      text glued to the rule included, and replaces the line it has output last with a heading.
      A rule glued to text is split in two, the rule then the text, and the text goes through
      the same check (``"--- ---foo"``: the text ``"---foo"`` is itself a rule, under the rule
      split off). A rule under another rule is separated from it by a blank line, since the line
      output last is then the heading made by the rule above and its text would be lost. Code
      fences are tracked as ChunkNorris tracks them, and left alone.

    A pure rule under a line stays an underline: a paragraph directly above a ``---`` page break
    is a heading, as ChunkNorris always made it. Only dashes and whitespace are removed, never a
    word. A text no rule applies to is returned unchanged. Linear in the length of the text.
    """
    closing = _yaml_closing_line(text)
    if (match := _LEADING_RULES.match(text)) is not None:
        removed = text[: match.end()]
        text = text[match.end() :]
        if closing is not None:
            closing -= removed.count("\n")
            closing = closing if closing > 0 else None
    else:
        closing = None
    out: list[str] = []
    within_code_block = False
    for index, line in enumerate(text.split("\n")):
        if index == closing and not within_code_block and out and out[-1].strip():
            out.append("")
        while True:
            if _toggles_code_fence(line):
                within_code_block = not within_code_block
            if within_code_block or not _is_setext_rule(line) or not out or not out[-1].strip():
                out.append(line)
            elif _is_setext_rule(out[-1]):
                out.extend(("", line))
            elif (glued := _split_glued_rule(line)) is not None:
                rule, line = glued
                out.append(rule)
                continue
            else:
                out.append(line)
            break
    return "\n".join(out)


def _parse_markdown(parser_class, text: str, max_passes: int):
    """``parser_class().parse_string`` of ``text``, no word dropped (:func:`_markdown_for_parser`).

    The rules are looked for in the text cleaned up as ``parse_string`` cleans it (stripped, runs
    of blank lines shortened, base64 images removed), where the parser finds them. The cleanup is
    repeated until it changes nothing: ``cleanup_string`` removes each base64 image once, so an
    image cut in two by another one (``data:image/pngdata:image/png;base64,A;base64,B``) is whole
    again after a pass, and ``parse_string``'s own cleanup would remove it from a string the rules
    were not checked on (a ``---`` behind it then reads as front matter). A single image can need
    a second pass too, when its removal leaves whitespace at an end or three line breaks. When the
    text cleans in one pass and no rule applies, ``text`` itself is parsed, unchanged; otherwise
    the changed text, which ``parse_string`` cleans again without changing it. ``ValueError``
    when ``max_passes`` passes do not settle the text (``ChunkingOptions.cleanup_max_passes``).
    """
    once = cleaned = parser_class.cleanup_string(text)
    passes = 1
    while (again := parser_class.cleanup_string(cleaned)) != cleaned:
        passes += 1
        if passes > max_passes:
            raise ValueError(
                f"the markdown cleanup does not settle in {max_passes} passes (cleanup_max_passes): "
                "base64 images nested deeper than that; the text is refused rather than parsed on a "
                "string the front-matter rules were not checked on"
            )
        cleaned = again
    changed = _markdown_for_parser(cleaned)
    return parser_class().parse_string(text if changed == once else changed)


def _check_tokenizer(options: ChunkingOptions, tokenizer: object) -> None:
    if tokenizer is None and (
        options.max_chunk_token_count is not None or options.context_max_tokens is not None
    ):
        raise ValueError(
            "max_chunk_token_count and context_max_tokens need a tokenizer "
            "(see rag_engine.chunking.load_tokenizer); none was given"
        )


def _markdown_chunker(chunker_class, options: ChunkingOptions):
    return chunker_class(
        max_headers_to_use=options.max_headers_to_use,
        max_chunk_word_count=options.max_chunk_word_count,
        hard_max_chunk_word_count=options.hard_max_chunk_word_count,
        min_chunk_word_count=options.min_chunk_word_count,
        hard_max_chunk_token_count=_CHUNKER_HARD_MAX_TOKEN_COUNT,
    )


def _nfkc_keeping_numbers(text: str) -> str:
    """``text`` in NFKC, its fractions and superscripts kept (as :func:`_patch_markdown_line`)."""
    parts = _NUMBER_CHARACTER.split(text)
    return "".join(p if i % 2 else unicodedata.normalize("NFKC", p) for i, p in enumerate(parts))


def _to_chunks(
    raw_chunks, options: ChunkingOptions, title: str | None, tokenizer, section: str | None = None
) -> list[Chunk]:
    """ChunkNorris chunks to :class:`Chunk` objects, applying the v2 steps the options ask for."""
    chunks: list[Chunk] = []
    compose = options.unicode_form == "NFKC"
    if compose and title is not None:
        # NFKC, the form the rest of the context ends in (ChunkNorris's NFKD, composed): a file
        # name in NFD (macOS) or with compatibility characters (㈜, full-width digits) otherwise
        # keeps a form no query is put in, and a first heading equal to it is not dropped.
        # The fractions and superscripts are kept, as in the text (_patch_markdown_line).
        title = _nfkc_keeping_numbers(title)
    if compose and section is not None:
        section = _nfkc_keeping_numbers(section)
    for raw in raw_chunks:
        _put_kept_text_back(raw)
        text = raw.get_text()
        if not text.strip():
            continue
        if compose:
            # After the fractions are put back (that step compares NFKD lines).
            text = unicodedata.normalize("NFC", text)
        page = getattr(raw, "start_page", None)
        if not options.context_header and options.max_chunk_token_count is None:
            chunks.append(Chunk(text=text, page=page))
            continue
        headers = [h.text for h in getattr(raw, "headers", None) or []]
        if compose:
            headers = [unicodedata.normalize("NFC", h) for h in headers]
        chunks.extend(_v2_chunks(text, page, headers, options, title, tokenizer, section))
    return chunks


def _missing_dependency(error: ImportError) -> ImportError:
    """The ImportError to raise when a parsing library cannot be imported; names what failed."""
    return ImportError(f"{_INSTALL_HINT} (import failed: {error})", name=error.name, path=error.path)


def _read_text(filepath: str) -> str:
    """The file as UTF-8 text; invalid bytes become U+FFFD and are reported in the log.

    The warning gives no count: the U+FFFD characters of the decoded text may include some that
    were in the file already.
    """
    try:
        with open(filepath, encoding="utf-8") as file:
            return file.read()
    except UnicodeDecodeError:
        with open(filepath, encoding="utf-8", errors="replace") as file:
            text = file.read()
    logger.warning("%s is not valid UTF-8: its invalid bytes were replaced by U+FFFD", filepath)
    return text


def _pptx_to_markdown(filepath: str) -> str:
    """A .pptx deck as markdown, through MarkItDown (no image captioning)."""
    try:
        from markitdown import MarkItDown
    except ImportError as error:
        raise _missing_dependency(error) from error
    return MarkItDown().convert(filepath).text_content


def _safe_line_spacing(lines) -> float:
    """The most common vertical gap between consecutive lines; 0.0 when there is none to count.

    Replaces ``PdfParser._get_line_spacing``. This is a parity pin, not only a crash guard: the
    value decides where ChunkNorris cuts a page into text blocks, so where PDF chunks begin and
    end.

    ChunkNorris (1.3.7 and 1.5.0) ships another method: it counts only the gaps between lines
    of the body font and skips negative gaps, where this one counts every pair of consecutive
    lines. On most documents both give the same value; on others they do not (a list in a
    larger font above two-line paragraphs, for instance) and the chunk texts differ. Production
    documents were chunked with this function, not with the library's.

    Removing or changing it therefore moves the chunk boundaries of some PDFs. Point ids come
    from ``doc_id``, page and chunk index, not from the text: re-ingesting such a PDF would
    overwrite the points that keep their (page, index) with another text and vector, and leave
    the surplus (page, index) pairs of the old cut behind as stale points. Treat a change here
    as a change of chunking: it needs a comparison on real documents and a clean re-ingestion
    of the document set.

    It also returns 0.0 on a document with fewer than two lines, where the method of 1.3.7
    fails with ``ValueError: max() arg is an empty sequence``.
    """
    linespace_counts = Counter(
        round(curr_line.bbox.y0 - prev_line.bbox.y1, 1) for curr_line, prev_line in zip(lines[1:], lines[:-1])
    )
    if not linespace_counts:
        return 0.0
    return max(linespace_counts, key=linespace_counts.get)


_SAFE_LINE_SPACING = staticmethod(_safe_line_spacing)


def _patch_line_spacing(pdf_parser_class) -> None:
    """Install :func:`_safe_line_spacing` on ``PdfParser``, once, on first use.

    Needed for PDF chunks to be the ones production has: see :func:`_safe_line_spacing`.

    The method is private to ChunkNorris. If a release no longer has it, nothing is patched
    and a warning is logged once, instead of failing every ingestion; PDF chunk boundaries may
    then differ from those of the documents already ingested.
    """
    global _patch_warning_logged
    if not hasattr(pdf_parser_class, "_get_line_spacing"):
        if not _patch_warning_logged:
            _patch_warning_logged = True
            logger.warning(
                "chunknorris PdfParser has no _get_line_spacing to replace; PDF parsing runs with the "
                "library's own line spacing. PDF chunk boundaries may differ from those of documents "
                "ingested before: compare the chunks before re-ingesting PDFs with this chunknorris release."
            )
        return
    if pdf_parser_class.__dict__.get("_get_line_spacing") is not _SAFE_LINE_SPACING:
        pdf_parser_class._get_line_spacing = _SAFE_LINE_SPACING


def _patch_markdown_line(line_class) -> None:
    """Make ChunkNorris's ``MarkdownLine`` remember its fractions and superscripts, once, on first use.

    Its ``__init__`` puts the text of every line, whatever the format, in NFKD. The text itself is
    left as ChunkNorris makes it, so that words are counted and documents cut exactly as before
    (``4¼`` is one word, ``41⁄4`` two); the line only gets, next to it, the same text with these
    characters kept. :func:`_put_kept_text_back` uses it once the document is cut.

    A ChunkNorris without this class fails at import (``ImportError``); one that no longer writes
    its lines in NFKD keeps its own text, which the tests of the real library catch.
    """
    library_init = line_class.__init__
    if hasattr(library_init, _KEPT_TEXT):
        return

    @functools.wraps(library_init)
    def __init__(self, text, *args, **kwargs):
        library_init(self, text, *args, **kwargs)
        if _NUMBER_CHARACTER.search(text) is None:
            return
        # Split on one group: the characters to keep are at the odd places.
        parts = _NUMBER_CHARACTER.split(text.strip())
        kept = "".join(p if i % 2 else unicodedata.normalize("NFKD", p) for i, p in enumerate(parts))
        if _written_out(kept) == self.text:
            self.__dict__[_KEPT_TEXT] = kept

    setattr(__init__, _KEPT_TEXT, True)
    line_class.__init__ = __init__


def _put_kept_text_back(raw) -> None:
    """Give the lines of the ChunkNorris chunk ``raw``, now cut, their text with its fractions and
    superscripts (:func:`_patch_markdown_line`). A line may be in several chunks (a heading). One
    whose text was changed since it was made keeps the changed text."""
    for line in (*(getattr(raw, "headers", None) or ()), *(getattr(raw, "content", None) or ())):
        kept = line.__dict__.get(_KEPT_TEXT)
        if kept is not None and _written_out(kept) == line.text:
            line.text = kept


# ---------------------------------------------------------------------------
# v2: context header and token cap
# ---------------------------------------------------------------------------

_CONTEXT_SEPARATOR = " › "
_HEADING_MARK = re.compile(r"^\s*#+\s*")


def _context_path(headers: Sequence[str], title: str | None, limit: int | None, count) -> str | None:
    """``"<title> › <h1> › <h2> …"`` for the headings above a chunk, ``None`` when there are none.

    A first heading equal to the title is not repeated. With ``limit`` (tokens), the middle
    levels are dropped, then the last label is cut, until the path fits.
    """
    parts = [title.strip()] if title and title.strip() else []
    for header in headers:
        label = _HEADING_MARK.sub("", header).strip()
        if label and not (not parts[1:] and parts and label == parts[0]):
            parts.append(label)
    if not parts:
        return None
    if limit is not None:
        # Drop the middle levels, then words of the last label, then words of the title.
        while count(_CONTEXT_SEPARATOR.join(parts)) > limit:
            if len(parts) > 2:
                del parts[1]
                continue
            words = parts[-1].split() if len(parts) == 2 else []
            if len(words) > 1:
                parts[-1] = " ".join(words[:-1])
                continue
            words = parts[0].split()
            if len(words) > 1:
                parts[0] = " ".join(words[:-1])
                continue
            break
        joined = _CONTEXT_SEPARATOR.join(parts)
        if count(joined) > limit:  # a single long word: cut characters
            low, high = 0, len(joined)
            while low < high:
                middle = (low + high + 1) // 2
                if count(joined[:middle]) <= limit:
                    low = middle
                else:
                    high = middle - 1
            joined = joined[:low].rstrip(" ›")  # no dangling separator
        return joined or None
    return _CONTEXT_SEPARATOR.join(parts)


def _section_context_path(
    headers: Sequence[str], title: str | None, section: str, limit: int | None, count
) -> str:
    """``"<title> › <section> › <h1> › …"`` (``section_context``); never ``None``, a section is given.

    The head (title, section) and the headings are kept apart. A first heading equal to the title
    or to the section is not repeated. With ``limit`` (tokens), the path is shortened until it
    fits, the least telling part first: the middle headings, then words of the last heading,
    then words of the title (its tail is the ``filed …`` clause), then the whole section, never cut
    into words (a bare ``Item`` would match every section), then characters.
    """
    head_title = title.strip() if title and title.strip() else None
    labels: list[str] = []
    for header in headers:
        label = _HEADING_MARK.sub("", header).strip()
        if label and not (not labels and label in (head_title, section)):
            labels.append(label)

    def joined() -> str:
        return _CONTEXT_SEPARATOR.join([p for p in (head_title, section) if p] + labels)

    if limit is not None:
        while count(joined()) > limit:
            if len(labels) > 1:
                del labels[0]
                continue
            words = labels[0].split() if labels else []
            if len(words) > 1:
                labels[0] = " ".join(words[:-1])
                continue
            words = head_title.split() if head_title else []
            if len(words) > 1:
                head_title = " ".join(words[:-1])
                continue
            if section is not None and (head_title or labels):
                section = None
                continue
            break
        path = joined()
        if count(path) > limit:  # a single long word: cut characters
            low, high = 0, len(path)
            while low < high:
                middle = (low + high + 1) // 2
                if count(path[:middle]) <= limit:
                    low = middle
                else:
                    high = middle - 1
            path = path[:low].rstrip(" ›")
        return path
    return joined()


def _v2_chunks(
    text: str,
    page: int | None,
    headers: list[str],
    options: ChunkingOptions,
    title: str | None,
    tokenizer,
    section: str | None = None,
) -> list[Chunk]:
    """The chunks of one ChunkNorris chunk under the v2 options (context and/or token cap)."""
    lead = "\n\n".join(headers)
    if headers and text.startswith(lead):
        body = text[len(lead) :].lstrip("\n")
    else:
        lead, body = "", text
    cap = options.max_chunk_token_count

    def count(value: str) -> int:
        return len(tokenizer.encode(_written_out(value)))

    context = None
    prefix = ""
    if options.context_header:
        if section is None:
            context = _context_path(headers, title, options.context_max_tokens, count)
        else:
            context = _section_context_path(headers, title, section, options.context_max_tokens, count)
        if not body.strip():
            return []
    elif lead:
        prefix = lead + "\n\n"  # no context: the heading lines stay in the text, on every piece

    def make(piece: str) -> Chunk:
        return Chunk(text=prefix + piece, page=page, context=context)

    if cap is None:
        return [make(body)]

    def fits(piece: str) -> bool:
        return count(make(piece).embedded_text) <= cap

    if not fits("x"):
        raise ValueError(
            f"not even one character fits under max_chunk_token_count={cap} with a context of "
            f"{count(context or '')} tokens: raise the cap or set context_max_tokens"
        )
    if fits(body):
        return [make(body)]
    pieces: list[str] = []
    for kind, content in _blocks(body):
        if kind == "table":
            pieces.extend(_split_table(content[0], content[1], fits, count, options))
        else:
            pieces.extend(_split_prose(content, fits, count, options.overlap_tokens))
    return [make(piece) for piece in pieces if piece.strip()]


def _is_separator(line: str) -> bool:
    cells = line.strip().replace("|", "").replace(":", "").replace(" ", "")
    return "|" in line and bool(cells) and set(cells) == {"-"}


def _blocks(body: str) -> list[tuple[str, object]]:
    """The body as ``("prose", text)`` and ``("table", (header_lines, row_lines))`` blocks, in order."""
    lines = body.split("\n")
    blocks: list[tuple[str, object]] = []
    prose: list[str] = []

    def flush() -> None:
        if "".join(prose).strip():
            blocks.append(("prose", "\n".join(prose).strip("\n")))
        prose.clear()

    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            run = lines[i:j]
            if len(run) >= 2 and _is_separator(run[1]):
                flush()
                blocks.append(("table", (run[:2], run[2:])))
            else:
                prose.extend(run)
            i = j
        else:
            prose.append(lines[i])
            i += 1
    flush()
    return blocks


def _is_blank_row(line: str) -> bool:
    """Whether every cell of the table row ``line`` is empty or whitespace (``| | |``)."""
    cells = line.strip().removeprefix("|").removesuffix("|")
    return all(not cell.strip() for cell in cells.split("|"))


#: A year-like cell value: the test for the row of years that closes the head of a table.
_YEAR = re.compile(r"\b(19|20)\d\d\b")

# The pure years row of :func:`_is_years_row` (the only row ``repeat_year_row_alone`` repeats).
#: A year token: ``19xx``/``20xx``, ``FY2024``, ``FY24``.
_YEAR_TOKEN = re.compile(r"(?:19|20)\d\d|FY'?(?:(?:19|20)\d\d|\d\d)", re.IGNORECASE)
#: A token that anchors a period cell: a year token, ``Q1``-``Q4``, ``H1``/``H2`` or a month name.
_PERIOD_ANCHOR = re.compile(
    r"(?:19|20)\d\d|FY'?(?:(?:19|20)\d\d|\d\d)|Q[1-4]|H[12]|"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?",
    re.IGNORECASE,
)
#: The other words a period cell may hold (``Fiscal Year``, ``Three Months Ended``, ``As of``,
#: ``2024 vs. 2023 % Change``). A vocabulary, not a threshold: a module constant, not an option
#: (the thresholds of the rule, the label bounds, are ``ChunkingOptions`` fields).
_PERIOD_WORDS = frozenset(
    [
        "fiscal",
        "year",
        "years",
        "quarter",
        "quarters",
        "month",
        "months",
        "week",
        "weeks",
        "ended",
        "ending",
        "end",
        "as",
        "of",
        "at",
        "one",
        "two",
        "three",
        "four",
        "six",
        "nine",
        "twelve",
        "fifty",
        "first",
        "second",
        "third",
        "fourth",
        "vs",
        "versus",
        "change",
        "%",
        "and",
        "to",
        "through",
        "period",
    ]
)
#: A day of the month, allowed only in a cell that names a month (``June 30,``).
_DAY = re.compile(r"(?:[1-9]|[12]\d|3[01])")
#: A label cell: words without digits (``Total``, ``Thereafter``, ``(In millions)``).
_LABEL_CELL = re.compile(r"[(]?[A-Za-z][A-Za-z &'’.,/()-]*")


def _is_period_cell(cell: str) -> bool:
    """Whether ``cell`` names a period: years, ``FY``/``Q`` forms, month and day, period words only.

    Tokens are words, numbers and ``%``; separators (spaces, commas, dashes, slashes, dots) are
    ignored. Every token must be a year (``19xx``/``20xx``), an ``FY``/``Q``/``H`` form, a month
    name, a day (1-31, only in a cell with a month) or a period word; one must be a year, an
    ``FY``/``Q``/``H`` form or a month.
    """
    tokens = re.findall(r"[A-Za-z]+'?\d*|\d+|%|\S", cell)
    tokens = [t for t in tokens if t not in {",", "-", "–", "—", "/", ".", "'"}]
    anchors = [t for t in tokens if _PERIOD_ANCHOR.fullmatch(t.rstrip("."))]
    if not anchors:
        return False
    has_month = any(t.rstrip(".").isalpha() for t in anchors)  # Q4, H1, FY24 hold a digit
    for token in tokens:
        word = token.rstrip(".")
        if _PERIOD_ANCHOR.fullmatch(word) or word.lower() in _PERIOD_WORDS:
            continue
        if has_month and _DAY.fullmatch(word):
            continue
        return False
    return True


def _is_years_row(line: str, options: ChunkingOptions) -> bool:
    """Whether the table row ``line`` is a pure years row, the one row ``repeat_year_row_alone`` repeats.

    Every non-empty cell is a period (:func:`_is_period_cell`: ``2025``, ``FY2024``, ``Fiscal
    2023``, ``June 30, 2025``, ``December 31,``, ``Q4 2024``, ``2023-2024``, ``2024 vs. 2023 %
    Change``) or a short label: letters only, no digit, at most ``options.year_row_label_max_words``
    words and ``options.year_row_label_max_chars`` characters (``Total``, ``Thereafter``,
    ``(In millions)``; ``None``: no bound); and one cell
    holds a year (``19xx``/``20xx`` or ``FY``). An amount (``19,921``, ``0.62``, a lone number),
    ``$``, a lone ``%``, a split parenthesis, a dash, a link or a long text makes the row a data
    row: an equity balance, an exhibit, a repurchase or a dividend row with a date is not repeated.
    """
    cells = [cell.strip() for cell in line.strip().removeprefix("|").removesuffix("|").split("|")]
    cells = [cell for cell in cells if cell]
    if not cells:
        return False
    has_year = False
    for cell in cells:
        if _is_period_cell(cell):
            has_year = has_year or any(
                _YEAR_TOKEN.fullmatch(t) for t in re.findall(r"[A-Za-z]+'?\d*|\d+", cell)
            )
            continue
        max_words, max_chars = options.year_row_label_max_words, options.year_row_label_max_chars
        if (
            _LABEL_CELL.fullmatch(cell)
            and (max_words is None or len(cell.split()) <= max_words)
            and (max_chars is None or len(cell) <= max_chars)
        ):
            continue
        return False
    return has_year


def _head_rows(header: list[str], rows: list[str], options: ChunkingOptions, count) -> list[int]:
    """The indexes in ``rows`` of the head rows every piece repeats after the separator; ``[]``: none.

    With ``repeat_first_row_when_blank_header`` and a blank header row: the leading non-blank rows
    through the first one with a year (within ``repeat_head_max_rows`` non-blank rows), else the
    first non-blank row alone. When the head takes more than ``repeat_head_max_tokens``: its years
    row alone with ``repeat_year_row_alone``, if the head ends with a pure years row
    (:func:`_is_years_row`) and it fits; else ``[]``. A head that fits is kept whatever its last
    row (the first row with a year: a data row holding a date is a known false positive there).
    """
    if not options.repeat_first_row_when_blank_header or not _is_blank_row(header[0]):
        return []
    rows = [_written_out(row) for row in rows]  # as the cut has always read them
    limit = options.repeat_head_max_rows or 1
    candidates = [index for index, row in enumerate(rows) if not _is_blank_row(row)][:limit]
    if not candidates:
        return []
    through = next((n for n, index in enumerate(candidates, 1) if _YEAR.search(rows[index])), None)
    head = candidates[: through or 1]
    bound = options.repeat_head_max_tokens
    if bound is None or count("\n".join(rows[index] for index in head)) <= bound:
        return head
    if options.repeat_year_row_alone and through is not None and through > 1:
        years = head[-1]
        if _is_years_row(rows[years], options) and count(rows[years]) <= bound:
            return [years]
    return []


def _split_table(header: list[str], rows: list[str], fits, count, options: ChunkingOptions) -> list[str]:
    """Pieces of a table, each starting with its header row and separator line.

    A piece that starts below the head rows (:func:`_head_rows`) has them after the separator
    too, when they fit beside the piece's first row; the pieces up to them have them in place.
    """
    head = "\n".join(header)
    if not fits(head):
        # The header alone is wider than the cap: it cannot be repeated, the table is cut as text.
        return _windows("\n".join([*header, *rows]), fits, count, options.overlap_tokens)
    if not rows:
        return [head]
    head_rows = _head_rows(header, rows, options, count)
    repeat_head = "\n".join([head, *(rows[index] for index in head_rows)])
    after_head = head_rows[-1] if head_rows else len(rows)
    pieces: list[str] = []
    group: list[str] = []
    group_head = head
    per_chunk = options.table_rows_per_chunk
    header_written = False

    def emit() -> None:
        nonlocal header_written
        if group:
            pieces.append(group_head + "\n" + "\n".join(group))
            group.clear()
            header_written = True

    for index, row in enumerate(rows):
        if group and (
            (per_chunk is not None and len(group) >= per_chunk)
            or not fits(group_head + "\n" + "\n".join([*group, row]))
        ):
            emit()
        if not group:
            lead = repeat_head if index > after_head else head
            group_head = lead if fits(lead + "\n" + row) else head
            if not fits(group_head + "\n" + row):
                # A row that does not fit even alone: cut as text, without the header.
                pieces.extend(_windows(row, fits, count, options.overlap_tokens))
                continue
        group.append(row)
    emit()
    if not header_written:
        # Every row was too wide to sit beside the header: the header is still part of the text.
        pieces.insert(0, head)
    return pieces


def _split_prose(text: str, fits, count, overlap_tokens: int) -> list[str]:
    """Pieces of prose: paragraphs packed up to the cap, an over-long paragraph cut in windows."""
    pieces: list[str] = []
    group: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        if not paragraph.strip():
            continue
        if not fits(paragraph):
            if group:
                pieces.append("\n\n".join(group))
                group = []
            pieces.extend(_windows(paragraph, fits, count, overlap_tokens))
        elif group and not fits("\n\n".join([*group, paragraph])):
            pieces.append("\n\n".join(group))
            group = [paragraph]
        else:
            group.append(paragraph)
    if group:
        pieces.append("\n\n".join(group))
    return pieces


def _windows(text: str, fits, count, overlap_tokens: int) -> list[str]:
    """Cut ``text`` into pieces that fit: lines packed together, a line that is too long in windows of words.

    Line breaks are kept (lists, pipe rows); blank lines are dropped.
    """
    pieces: list[str] = []
    group: list[str] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        if not fits(line):
            if group:
                pieces.append("\n".join(group))
                group = []
            pieces.extend(_word_windows(line, fits, count, overlap_tokens))
        elif group and not fits("\n".join([*group, line])):
            pieces.append("\n".join(group))
            group = [line]
        else:
            group.append(line)
    if group:
        pieces.append("\n".join(group))
    return pieces


def _word_windows(text: str, fits, count, overlap_tokens: int) -> list[str]:
    """Cut ``text`` into windows of words that fit, the end of one repeated at the start of the next."""
    specials = count("")
    pieces: list[str] = []
    current: list[str] = []

    def overlap_of(words: list[str]) -> list[str]:
        if overlap_tokens <= 0:
            return []
        taken: list[str] = []
        total = 0
        for word in reversed(words[1:]):  # never the whole window: progress is guaranteed
            total += max(count(word) - specials, 1)
            if total > overlap_tokens:
                break
            taken.append(word)
        return taken[::-1]

    for word in text.split():
        if fits(" ".join([*current, word])):
            current.append(word)
            continue
        if current:
            pieces.append(" ".join(current))
            carried = overlap_of(current)
            current = carried if fits(" ".join([*carried, word])) else []
            if fits(" ".join([*current, word])):
                current.append(word)
                continue
            current = []
        # A word that does not fit alone: cut it by characters.
        rest = word
        while rest and not fits(rest):
            low, high = 1, len(rest)
            while low < high:  # largest prefix that fits (at least one character)
                middle = (low + high + 1) // 2
                if fits(rest[:middle]):
                    low = middle
                else:
                    high = middle - 1
            if low == 1 and not fits(rest[:1]):
                raise ValueError("not even one character fits under the token cap")
            pieces.append(rest[:low])
            rest = rest[low:]
        current = [rest] if rest else []
    if current:
        pieces.append(" ".join(current))
    return pieces


class _EncodingTokenizer:
    """``tokenizers.Tokenizer`` seen as ChunkNorris's ``SupportsEncode``: ``encode(text) -> list[int]``.

    Truncation and padding are switched off, so a count is the true length of the text; the
    special tokens are included, as when the model embeds it.
    """

    def __init__(self, tokenizer) -> None:
        tokenizer.no_truncation()
        tokenizer.no_padding()
        self._tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids


def load_tokenizer(cache_dir: str | os.PathLike[str], model_name: str) -> SupportsEncode:
    """The tokenizer of a pinned embedding model, to count tokens the way the model does.

    ``model_name`` is a model of :data:`rag_engine.embedding.ONNX_MODELS`. Its ``tokenizer.json``
    is looked for in ``cache_dir`` (the model cache), downloaded from the pinned revision when
    it is not there, and checked against the pinned SHA-256 and size before it is read, as
    ``OnnxEmbedder`` does: :class:`rag_engine.embedding.ModelIntegrityError` when it differs.
    Only that file is fetched, not the ONNX weights. ``ValueError`` for a model that is not pinned;
    ``ImportError`` when the ``tokenizers`` package is missing.
    """
    from rag_engine import embedding

    known = embedding._pinned_model(model_name)
    if known is None:
        raise ValueError(
            f"no pinned tokenizer for {model_name!r}: models are {', '.join(sorted(embedding.ONNX_MODELS))}"
        )
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ImportError(
            f"loading a tokenizer needs the tokenizers package (import failed: {error})"
        ) from error
    only = ("tokenizer.json",)
    directory = embedding._pinned_model_dir(model_name, known, os.fspath(cache_dir), only)
    embedding._verify_pinned_files(model_name, known, directory, only)
    return _EncodingTokenizer(Tokenizer.from_file(os.fspath(directory / "tokenizer.json")))
