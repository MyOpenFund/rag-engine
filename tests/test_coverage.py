"""``missing_lines``: the coverage check of a text by its chunks."""

import importlib.util
import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from rag_engine.chunking import Chunk, ChunkingOptions, chunk_markdown
from rag_engine.coverage import CoverageError, checked_lines, missing_lines

TEXT = (
    "# Item 7. Management's Discussion\n\nRevenue grew 12 % in 2024.\n\n---\n\n"
    "Capital expenditures were $3.1 billion.\n\n12\n"
)


def _chunk(text, context=None):
    return Chunk(text=text, page=None, context=context)


def test_full_coverage_returns_empty():
    chunks = [
        _chunk("Revenue grew 12 % in 2024.", "Title › Item 7. Management's Discussion"),
        _chunk("Capital expenditures were $3.1 billion.\n\n12"),
    ]
    assert missing_lines(TEXT, chunks) == []


def test_dropped_line_reported():
    chunks = [_chunk("# Item 7. Management's Discussion\n\nRevenue grew 12 % in 2024.")]
    # The page number "12" is lost with it: digit lines are checked.
    assert missing_lines(TEXT, chunks) == ["Capital expenditures were $3.1 billion.", "12"]


def test_line_in_context_counts():
    chunks = [
        _chunk(
            "Revenue grew 12 % in 2024.\n\nCapital expenditures were $3.1 billion.\n\n12",
            "Title › Item 7. Management's Discussion",
        )
    ]
    assert missing_lines(TEXT, chunks) == []


def test_repeated_line_counted_by_occurrence():
    text = "Risk factors\n\nRisk factors\n"
    assert missing_lines(text, [_chunk("Risk factors")]) == ["Risk factors"]


def test_rules_are_not_lines():
    assert missing_lines("---\n\n***\n", []) == []


def test_digit_only_lines_are_checked_unless_turned_off():
    """A numeric table row or a page number is held to account by default (Marc, 2026-12-02)."""
    text = "Revenue\n\n| $ 41,443 | 37,012 |\n\n12\n"
    assert missing_lines(text, [_chunk("Revenue")]) == ["| $ 41,443 | 37,012 |", "12"]
    assert missing_lines(text, [_chunk("Revenue\n| $ 41,443 | 37,012 |\n12")]) == []
    assert missing_lines(text, [_chunk("Revenue")], digit_lines=False) == []
    assert checked_lines(text, digit_lines=False) == ["Revenue"]


def test_coverage_error_message_names_section_and_count():
    err = CoverageError(["a lost line"], section="Item 7", doc_id="abc")
    assert err.missing == ["a lost line"] and err.section == "Item 7"
    assert "abc" in str(err) and "Item 7" in str(err) and "1 line" in str(err)


# --- C1: no false positives on real filings, no loss let through -------------------------------
#
# Three classes of line the 0.3.0 check refused on every one of 25 real 10-Ks although no word was
# lost: a heading followed by a line of the same words, a name with an accent (the chunker stores
# NFKD), and a paragraph longer than the token cap (the chunker cuts it in overlapping windows).


def test_checked_lines_are_the_distinct_lines_with_a_letter_or_a_digit():
    text = "# Title\n\n---\n\n12\n\nRevenue\nRevenue\nΩμέγα\n"
    assert checked_lines(text) == ["# Title", "12", "Revenue", "Ωμέγα"]
    assert checked_lines(text, digit_lines=False) == ["# Title", "Revenue", "Ωμέγα"]


def test_composed_and_decomposed_accents_match():
    text = "| Renée J. James |  | Director |\n"
    decomposed = unicodedata.normalize("NFKD", text)
    assert decomposed != text
    assert missing_lines(text, [_chunk(decomposed)]) == []
    assert missing_lines(decomposed, [_chunk(text)]) == []


def test_compatibility_characters_match():
    assert missing_lines("ﬁnancial statements\n", [_chunk("financial statements")]) == []


def test_line_of_non_ascii_letters_is_checked():
    text = "Société Générale\n\nΩμέγα Άλφα\n"
    assert missing_lines(text, [_chunk("Société Générale")]) == ["Ωμέγα Άλφα"]


def test_heading_followed_by_a_line_of_the_same_words():
    """``# EX-31.1 — EX-31.1`` then ``EX-31.1``: the heading counts once, the line once."""
    text = "# EX-31.1 — EX-31.1\n\nEX-31.1\nI, Jane Doe, certify that I have reviewed this report.\n"
    chunks = [
        _chunk("EX-31.1\nI, Jane Doe, certify that I have reviewed this report.", "T › EX-31.1 — EX-31.1"),
        _chunk("Signature page.", "T › EX-31.1 — EX-31.1"),
    ]
    assert missing_lines(text, chunks) == []


def test_heading_lost_with_its_chunks_is_reported():
    text = "# EX-31.1 — EX-31.1\n\nEX-31.1\n"
    # The line inside the heading is short of its two copies in the lost heading too.
    assert missing_lines(text, [_chunk("EX-31.1", "T")]) == ["# EX-31.1 — EX-31.1", "EX-31.1"]


def test_a_heading_repeated_under_two_contexts_runs_counts_twice():
    text = "# Overview\n\nFirst part.\n\n# Detail\n\nMiddle.\n\n# Overview\n\nSecond part.\n"
    chunks = [_chunk("First part.", "T › Overview"), _chunk("Middle.", "T › Detail")]
    assert missing_lines(text, chunks) == ["# Overview", "Second part."]
    chunks.append(_chunk("Second part.", "T › Overview"))
    assert missing_lines(text, chunks) == []


def test_a_match_cannot_straddle_two_lines():
    assert missing_lines("Total revenue\n", [_chunk("Total\nrevenue")]) == ["Total revenue"]


def test_a_match_cannot_straddle_two_context_labels():
    assert missing_lines("Item 7 Revenue\n", [_chunk("x", "T › Item 7 › Revenue")]) == ["Item 7 Revenue"]


LONG = " ".join(f"word{n}" for n in range(30))


def _windows(*spans):
    words = LONG.split()
    return [_chunk(" ".join(words[a:b]), "T › Risk Factors") for a, b in spans]


def test_a_long_line_cut_in_overlapping_windows_is_covered():
    assert missing_lines(LONG + "\n", _windows((0, 12), (9, 21), (19, 30))) == []


def test_a_long_line_cut_in_adjacent_windows_is_covered():
    assert missing_lines(LONG + "\n", _windows((0, 10), (10, 20), (20, 30))) == []


def test_a_dropped_window_of_a_long_line_is_reported():
    assert missing_lines(LONG + "\n", _windows((0, 12), (19, 30))) == [LONG]
    assert missing_lines(LONG + "\n", _windows((9, 21), (19, 30))) == [LONG]
    assert missing_lines(LONG + "\n", _windows((0, 12), (9, 21))) == [LONG]


def test_windows_of_non_consecutive_chunks_do_not_cover():
    """A windowed line is cut over successive chunks: pieces scattered across the text are not it."""
    chunks = _windows((0, 12), (9, 21), (19, 30))
    chunks.insert(1, _chunk("an unrelated paragraph", "T › Risk Factors"))
    assert missing_lines(LONG + "\n", chunks) == [LONG]


def test_a_chain_broken_by_a_gap_starts_again_on_a_later_full_chain():
    chunks = (
        _windows((0, 12), (9, 21)) + [_chunk("an unrelated paragraph")] + _windows((0, 12), (9, 21), (19, 30))
    )
    assert missing_lines(LONG + "\nan unrelated paragraph\n", chunks) == []


def test_two_windowed_copies_cover_two_lines():
    text = LONG + "\n\nan unrelated paragraph\n\n" + LONG + "\n"
    windows = _windows((0, 12), (9, 21), (19, 30))
    assert missing_lines(text, windows + [_chunk("an unrelated paragraph")] + windows) == []
    assert missing_lines(LONG + "\n\n" + LONG + "\n", windows + windows) == []  # back to back


def test_one_windowed_copy_for_two_lines_is_reported():
    text = LONG + "\n\nan unrelated paragraph\n\n" + LONG + "\n"
    windows = _windows((0, 12), (9, 21), (19, 30))
    assert missing_lines(text, windows + [_chunk("an unrelated paragraph")]) == [LONG]
    second = _windows((0, 12), (19, 30))  # the second copy lacks its middle window
    assert missing_lines(text, windows + [_chunk("an unrelated paragraph")] + second) == [LONG]


def test_windows_out_of_order_do_not_cover():
    assert missing_lines(LONG + "\n", _windows((19, 30), (9, 21), (0, 12))) == [LONG]


def test_a_long_line_twice_needs_its_windows_twice():
    text = LONG + "\n\n" + LONG + "\n"
    once = _windows((0, 12), (9, 21), (19, 30))
    assert missing_lines(text, once) == [LONG]
    assert missing_lines(text, once + _windows((0, 15), (15, 30))) == []


# Real excerpts, cut from the 25 pilot 10-Ks and chunked by the real chunker (fake word tokenizer).
FIXTURES = Path(__file__).resolve().parent / "fixtures"
needs_chunker = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)
PRODUCTION = replace(ChunkingOptions.v2(), min_chunk_word_count=0)
REAL_TITLE = "REGISTRANT 10-K for the period ended 2024-06-30, filed 2024-07-30"


class WordTokenizer:
    """One token per whitespace word, plus two special tokens."""

    def encode(self, text):
        return [0] * (len(text.split()) + 2)


def _real(name, options=PRODUCTION):
    text = (FIXTURES / name).read_text(encoding="utf-8")
    return text, chunk_markdown(text, options=options, title=REAL_TITLE, tokenizer=WordTokenizer())


#: A cap the 464-word Meta paragraph does not fit under, so the chunker windows it.
SMALL_CAP = replace(PRODUCTION, max_chunk_token_count=200, context_max_tokens=40)


@needs_chunker
def test_real_long_paragraph_windowed_is_covered():
    text, chunks = _real("coverage_long_paragraph_meta_fy2022.md", SMALL_CAP)
    long_line = max(text.splitlines(), key=len)
    held = [c for c in chunks if c.text in long_line]
    assert len(held) >= 3  # the paragraph was windowed
    assert missing_lines(text, chunks) == []


@needs_chunker
def test_real_long_paragraph_with_a_dropped_window_is_refused():
    text, chunks = _real("coverage_long_paragraph_meta_fy2022.md", SMALL_CAP)
    long_line = max(text.splitlines(), key=len)
    windows = [n for n, c in enumerate(chunks) if c.text in long_line]
    for dropped in windows:
        kept = [c for n, c in enumerate(chunks) if n != dropped]
        assert missing_lines(text, kept) == [long_line], dropped


@needs_chunker
def test_real_paragraph_dropped_is_refused():
    text, chunks = _real("coverage_long_paragraph_meta_fy2022.md")
    assert missing_lines(text, chunks) == []
    first = text.split("\n\n")[1].strip()  # the paragraph under the table-of-contents link
    kept = [_chunk(c.text.replace(first, ""), c.context) for c in chunks]
    assert missing_lines(text, kept) == [first]


@needs_chunker
def test_real_exhibit_heading_is_covered():
    text, chunks = _real("coverage_exhibit_heading_googl_fy2022.md")
    assert text.startswith("# EX-4.06 — EX-4.06\n\nEX-4.06\n")
    assert missing_lines(text, chunks) == []


@needs_chunker
def test_real_accented_name_is_covered_and_its_loss_refused():
    text, chunks = _real("coverage_accented_name_orcl_fy2024.md")
    assert "| Renée J. James |  |  |  |  |" in text.splitlines()
    assert missing_lines(text, chunks) == []
    name = unicodedata.normalize("NFKD", "| Renée J. James |  |  |  |  |")
    kept = [_chunk(c.text.replace(name, ""), c.context) for c in chunks]
    assert missing_lines(text, kept) == ["| Renée J. James |  |  |  |  |"]


def test_a_short_line_before_the_first_window_in_its_chunk_does_not_hide_it():
    """A line of the long line's first words, in the chunk of its first window: the window counts."""
    text = "word0 word1\n" + LONG + "\n"
    words = LONG.split()
    chunks = [_chunk("word0 word1\n" + " ".join(words[0:12])), _chunk(" ".join(words[9:21]))]
    chunks.append(_chunk(" ".join(words[19:30])))
    assert missing_lines(text, chunks) == []


def test_a_prefix_line_in_the_chunk_before_the_first_window_does_not_hide_it():
    """A whole line, in chunk n-1, that opens the long line and is as long as its first window."""
    prefix = " ".join(LONG.split()[:15])
    chunks = [_chunk(prefix)] + _windows((0, 15), (12, 24), (21, 30))
    assert missing_lines(prefix + "\n" + LONG + "\n", chunks) == []


#: A paragraph longer than the production cap (480 tokens): the chunker windows it.
LONG_PARAGRAPH = " ".join(f"term{n}" for n in range(900))


@needs_chunker
def test_real_long_paragraph_opening_with_its_heading_words_is_covered():
    text = "## Competition\n\nCompetition " + LONG_PARAGRAPH + "\n"
    chunks = chunk_markdown(text, options=PRODUCTION, title="Acme Corp 10-K 2024", tokenizer=WordTokenizer())
    assert len(chunks) >= 2  # the paragraph was windowed
    assert missing_lines(text, chunks) == []


@needs_chunker
def test_real_long_paragraph_opening_with_the_title_is_covered():
    text = "Acme Corp " + LONG_PARAGRAPH + "\n"
    chunks = chunk_markdown(text, options=PRODUCTION, title="Acme Corp", tokenizer=WordTokenizer())
    assert len(chunks) >= 2
    assert missing_lines(text, chunks) == []
