"""Coverage of a text by its chunks: the lines no chunk holds.

A chunker may drop text silently (the 0.2.0 front-matter bug lost the first page of 54 section
pieces of twenty 10-Ks). :func:`missing_lines` is the check that catches it: every line of the
text that carries a letter (prose, titles, table rows; not rules or page numbers) must occur in
the chunks at least as many times as in the text. A chunk's ``text`` and its ``context`` are both
searched: under chunking v2 a heading lives in the context. Each distinct context counts once,
since v2 repeats it on every chunk under the heading.

Counting occurrences, rather than testing containment, keeps a lost line from being masked by the
same words elsewhere (a table of contents line and the table row that repeats it). Words and
numbers are compared lower-case, one space apart, so Markdown markup and spacing do not count.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .chunking import Chunk
from .errors import RagEngineError

__all__ = ["CoverageError", "missing_lines"]

_LETTER = re.compile(r"[A-Za-z]")
_WORD = re.compile(r"[a-z0-9]+")


class CoverageError(RagEngineError):
    """Some lines of a text are held by no chunk; nothing of the document may be written.

    ``missing`` lists the lines, ``section`` names the piece of the document they belong to
    (``None`` for a whole document)."""

    def __init__(self, missing: Sequence[str], *, section: str | None = None, doc_id: str | None = None):
        self.missing = list(missing)
        self.section = section
        self.doc_id = doc_id
        where = " ".join(part for part in (doc_id, f"section {section!r}" if section else None) if part)
        first = self.missing[0][:80] if self.missing else ""
        super().__init__(
            f"{where + ': ' if where else ''}{len(self.missing)} line(s) held by no chunk, first: {first!r}"
        )


def _norm(text: str) -> str:
    """Lower-case words and numbers, one space apart, with a space at both ends (word bounds)."""
    return " " + " ".join(_WORD.findall(text.lower())) + " "


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if _LETTER.search(line)]


def _count(needle: str, haystack: str) -> int:
    """Occurrences of ``needle`` in ``haystack``, overlapping ones included: two adjacent copies of
    a line share the space between them, which ``str.count`` would see only once."""
    return len(re.findall("(?=" + re.escape(needle) + ")", haystack))


def missing_lines(text: str, chunks: Sequence[Chunk]) -> list[str]:
    """The distinct lines of ``text`` that occur fewer times in ``chunks`` than in ``text``, in the
    order of the text. An empty list means every line is held by some chunk."""
    contexts = dict.fromkeys(chunk.context for chunk in chunks if chunk.context)
    seen = _norm("\n".join([chunk.text for chunk in chunks] + list(contexts)))
    source = _norm(text)
    return [
        line
        for line in dict.fromkeys(_lines(text))
        if _count(_norm(line), seen) < _count(_norm(line), source)
    ]
