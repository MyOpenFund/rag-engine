"""Coverage of a text by its chunks: the lines no chunk holds.

A chunker may drop text silently (the 0.2.0 front-matter bug lost the first page of 54 section
pieces of twenty 10-Ks). :func:`missing_lines` is the check that catches it: every line of the
text that carries a letter or a digit (prose, titles, table rows, numeric rows, page numbers; not
rules), in any script, must be held by the chunks at least as many times as the text has it.
``digit_lines=False`` checks lines with a letter only.

How a line is held:

- **Within one line** of a chunk's ``text``, or within one label of a chunk's ``context`` (under
  chunking v2 a heading lives in the context, ``"<title> › <h1> › <h2>"``). A match never
  straddles two lines, nor two labels: a heading ``# EX-31.1 — EX-31.1`` over a line ``EX-31.1``
  is one heading and one line, on both sides. A context counts once per run of consecutive chunks
  that carry it, since v2 repeats it on every chunk under the heading.
- **By windows**, for a line the chunker had to cut (a paragraph or a table row longer than the
  token cap, cut in windows of words with ``overlap_tokens`` of overlap): the line is held when
  whole lines of consecutive chunks (numbers n, n+1, ...), one per chunk and in chunk order, run
  over it from its first word to its last, each starting within or right after the words the
  previous ones held. A dropped window leaves a gap, and the line is missing.

Counting occurrences, rather than testing containment, keeps a lost line from being masked by the
same words elsewhere (a table of contents line and the table row that repeats it). Both sides are
compared after the same folding: Unicode NFKD (the chunker stores its text in NFKD), combining
marks removed, case folded, then words and numbers one space apart, so Markdown markup, spacing
and accents do not count.

Limits (the check can pass a lost line):

- **Extra copies in the chunks mask a lost short line.** Copies the text has once but the chunks
  hold twice count toward a lost line of the same words: the overlap of two windows, a context
  run that comes back (``Note 12``, another heading, ``Note 12`` again), a head row repeated over
  a cut table (``| 1 | 2 | 3 |`` twice hides a lost ``| 1 | 2 |``). Short digit lines (page
  numbers, small numeric rows) are the likeliest to be hidden this way.
- **A lost line made of labels of consecutive chunks** (a heading then its sub-heading, the
  common layout) can be stitched by windows from those labels. It is caught when the lost line
  also raises the count of one of the labels, which a repeat of that label in a later run hides.

**Counting refuses some texts that lost nothing**: a paragraph that also stands inside a longer,
windowed line (a window boundary splits that copy), or two headings of the same words one after the
other (their chunks carry one and the same context). So a line short of its count is checked a second
time, by place: :func:`_lines_lost_in_order` runs the chunks over the text in document order and says
which lines they skip. The count is overruled only when the walk places every line of the text; it
fails closed (chunks it cannot follow lose every line from there on). The walk ignores spaces and
punctuation, so it does not see a word boundary that moved (``1,234 | 56`` against ``1,23 | 456``).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter

from .chunking import Chunk
from .errors import RagEngineError

__all__ = ["CoverageError", "checked_lines", "missing_lines"]

#: A letter, in any script (after folding).
_LETTER = re.compile(r"[^\W\d_]")
#: A letter or a digit, in any script: the test for a line the check holds to account by default
#: (``digit_lines=True``), so a numeric table row or a page number is checked too.
_LETTER_OR_DIGIT = re.compile(r"[^\W_]")
#: A word or a number, in any script.
_WORD = re.compile(r"[^\W_]+")
#: The separator of the labels of a chunk's context (``rag_engine.chunking`` writes it).
_CONTEXT_SEPARATOR = " › "


class CoverageError(RagEngineError):
    """Some lines of a text are held by no chunk; nothing of the document may be written.

    ``missing`` lists the lines, ``section`` names the piece of the document they belong to
    (``None`` for a whole document), and ``start`` and ``end`` are that section's character
    offsets in the document's Markdown (``None`` when not known)."""

    def __init__(
        self,
        missing: Sequence[str],
        *,
        section: str | None = None,
        doc_id: str | None = None,
        start: int | None = None,
        end: int | None = None,
    ):
        self.missing = list(missing)
        self.section = section
        self.doc_id = doc_id
        self.start = start
        self.end = end
        span = f" (characters {start}-{end})" if start is not None and end is not None else ""
        where = " ".join(part for part in (doc_id, f"section {section!r}{span}" if section else None) if part)
        first = self.missing[0][:80] if self.missing else ""
        super().__init__(
            f"{where + ': ' if where else ''}{len(self.missing)} line(s) held by no chunk, first: {first!r}"
        )


def _fold(text: str) -> str:
    """NFKD, without combining marks, case folded: ``"Renée"`` and ``"RENÉE"`` both give ``"renee"``."""
    if text.isascii():
        return text.lower()
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _norm(line: str) -> str:
    """The words and numbers of one line, folded, one space apart, a space at both ends (word bounds)."""
    return " " + " ".join(_WORD.findall(_fold(line))) + " "


def checked_lines(text: str, *, digit_lines: bool = True) -> list[str]:
    """The distinct lines of ``text`` that :func:`missing_lines` checks (stripped, in the order of
    the text): those with a letter or a digit, in any script; with ``digit_lines=False``, those
    with a letter only (a line of digits, a page number or a numeric table row, is then not
    checked). Rules and blank lines are never checked."""
    test = _LETTER_OR_DIGIT if digit_lines else _LETTER
    return list(dict.fromkeys(line.strip() for line in text.splitlines() if test.search(_fold(line))))


def _count(needle: str, haystack: str) -> int:
    """Occurrences of ``needle`` (not empty) in ``haystack``, overlapping ones included: two adjacent
    copies of a phrase share the space between them, which ``str.count`` would see only once."""
    count = 0
    at = haystack.find(needle)
    while at >= 0:
        count += 1
        at = haystack.find(needle, at + 1)
    return count


def _seen_lines(chunks: Sequence[Chunk]) -> list[tuple[int, str]]:
    """``(chunk number, normalised line)`` for every line the chunks hold, in chunk order: the
    labels of a context where a run of chunks carrying it starts, then the lines of each text."""
    seen: list[tuple[int, str]] = []
    previous: str | None = None
    for number, chunk in enumerate(chunks):
        if chunk.context and chunk.context != previous:
            seen.extend((number, _norm(label)) for label in chunk.context.split(_CONTEXT_SEPARATOR))
        previous = chunk.context
        seen.extend((number, _norm(line)) for line in chunk.text.splitlines())
    return seen


def _starts(piece: str, line: str) -> list[int]:
    """The word indexes in ``line`` at which ``piece`` (both normalised) occurs."""
    starts = []
    at = line.find(piece)
    while at >= 0:
        starts.append(line.count(" ", 0, at))
        at = line.find(piece, at + 1)
    return starts


def _window_covers(line: str, seen: list[tuple[int, str]]) -> int:
    """How many times whole lines of successive chunks run over ``line`` (normalised) in order,
    one line per chunk, each starting within or right after the words already held. The chunks
    must follow one another (numbers n, n+1, ...): the chunker windows a long line over
    consecutive chunks, so pieces scattered across the text are not that line."""
    total = len(line.split())
    pieces = [(number, piece) for number, piece in seen if piece.strip() and piece != line and piece in line]
    covers = held = 0
    last = -1
    for number, chunk_pieces in groupby(pieces, key=itemgetter(0)):
        if held and number != last + 1:  # a gap in the chain: start again from this chunk
            held = 0
        # Every piece of the chunk is tried against the words held before it, and against the
        # line's start (a first window opens a chain afresh), and the one that runs furthest is
        # kept: a short line or a label that opens the long line (its heading, the filing title),
        # in this chunk or the one before, must not take the place of the first window.
        ends = [
            start + length
            for _, piece in chunk_pieces
            for length in (len(piece.split()),)
            for start in _starts(piece, line)
            if start == 0 or start <= held < start + length
        ]
        if not ends:
            continue
        held, last = max(ends), number
        if held == total:
            covers, held = covers + 1, 0
    return covers


def _squeeze(line: str) -> str:
    """The letters and digits of one line, folded, nothing between them: a word the chunker cut by
    characters (a long link) is whole again once its pieces are put end to end."""
    return "".join(_WORD.findall(_fold(line)))


def _lines_lost_in_order(text: str, chunks: Sequence[Chunk]) -> set[str]:
    """The lines of ``text`` (normalised) that ``chunks`` skip, read in document order.

    A cursor runs down the lines of the text; each line of the chunks moves it on when it is the
    line at the cursor, or the next window of it (one window per chunk, starting within or right
    after the words held). A line of the text may be passed over only when it is a heading, and a
    whole label of the context of the chunk that comes next (a label answers for one heading per
    chunk): that chunk is the first under the heading, so each copy of a repeated heading answers
    for itself, and a plain line of a heading's words is not taken for it. A chunk line
    the text has had already (a table head repeated on a later piece) does not move the
    cursor. Anything else is a loss: the lines up to the next place that matches, or all that remain
    when none does.
    """
    raw: list[str] = []
    is_heading: list[bool] = []
    below = [*text.splitlines()[1:], ""]
    for line, under in zip(text.splitlines(), below):
        if _LETTER_OR_DIGIT.search(_fold(line)):
            raw.append(line)
            # As ChunkNorris reads headings: marked with #, or underlined by a rule.
            is_heading.append(line.strip().lstrip("- ").startswith("#") or under.startswith(("---", "===")))
    lines = [_squeeze(line) for line in raw]
    total = len(lines)
    lost: set[int] = set()
    had: set[str] = set()  # the lines before the cursor
    at = offset = 0  # the line of the cursor, and how much of it the windows hold so far
    window_chunk = -1  # the chunk that held the last window

    def place(index: int, piece: str) -> bool:
        """Whether line ``index`` is ``piece``, or opens with it (its first window)."""
        return index < total and lines[index].startswith(piece)

    def move(index: int, end: int, number: int) -> None:
        nonlocal at, offset, window_chunk
        had.update(lines[at:index])
        at, offset, window_chunk = index, end, number
        if end == len(lines[index]):
            had.add(lines[index])
            at, offset = index + 1, 0

    for number, chunk in enumerate(chunks):
        if number == window_chunk + 1 and not _LETTER_OR_DIGIT.search(_fold(chunk.text)):
            window_chunk = number  # a window of signs only (a signature line): the next one follows on
        labels = {_squeeze(label) for label in (chunk.context or "").split(_CONTEXT_SEPARATOR)}
        # A heading the chunk holds in its own text is held there: no label answers for it.
        labels -= {_squeeze(line) for line in chunk.text.splitlines() if line.lstrip("- ").startswith("#")}
        for chunk_line in chunk.text.splitlines():
            piece = _squeeze(chunk_line)
            if not piece:
                continue
            if at < total and offset and number == window_chunk + 1:  # the next window of the line
                line = lines[at]
                # From a window whose new words are signs only (nothing past the overlap) onwards.
                starts = range(max(0, offset - len(piece)), offset + 1)
                ends = [start + len(piece) for start in starts if line.startswith(piece, start)]
                if ends:
                    move(at, max(ends), number)
                    continue
            # Past the headings this chunk carries in its context, as far as the line is found: a
            # paragraph that opens with the words of its heading is not the heading.
            found: tuple[int, set[str]] | None = None
            index, passed = at, set()
            while True:
                if place(index, piece):
                    found = index, set(passed)
                if offset or index >= total or not is_heading[index] or lines[index] not in labels - passed:
                    break
                passed.add(lines[index])
                index += 1
            if found is not None:
                labels -= found[1]
                move(found[0], len(piece), number)
                continue
            if piece in had:
                continue
            # A last window may add only punctuation (a closing pipe) to the overlap it repeats.
            if at and not offset and number == window_chunk + 1 and lines[at - 1].endswith(piece):
                continue
            index = next((n for n in range(at, total) if place(n, piece)), total)
            lost.update(range(at, index))
            if index == total:
                return {_norm(raw[n]) for n in lost}
            move(index, len(piece), number)
    lost.update(range(at, total))
    return {_norm(raw[n]) for n in lost}


def lost_in_order(text: str, chunks: Sequence[Chunk], lines: Sequence[str]) -> list[str]:
    """Those of ``lines`` that ``chunks`` skip, read in document order (:func:`_lines_lost_in_order`)."""
    lost = _lines_lost_in_order(text, chunks)
    return [line for line in lines if _norm(line) in lost]


def missing_lines(text: str, chunks: Sequence[Chunk], *, digit_lines: bool = True) -> list[str]:
    """The distinct lines of ``text`` (:func:`checked_lines` with ``digit_lines``) that ``chunks``
    hold fewer times than ``text`` has them, in the order of the text; none when the chunks, read
    in document order, skip no line (:func:`_lines_lost_in_order`). An empty list means every line
    is held."""
    seen = _seen_lines(chunks)
    seen_text = "\n".join(line for _, line in seen)
    source = "\n".join(_norm(line) for line in text.splitlines())
    missing = []
    for line in checked_lines(text, digit_lines=digit_lines):
        needle = _norm(line)
        wanted = _count(needle, source)
        held = _count(needle, seen_text)
        if held < wanted and held + _window_covers(needle, seen) < wanted:
            missing.append(line)
    if not missing:
        return missing
    lost = _lines_lost_in_order(text, chunks)
    if not lost:
        return []
    # The walk may name another line than the count (a lost line whose words stand elsewhere).
    return [line for line in missing if _norm(line) in lost] or missing
