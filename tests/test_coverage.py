"""``missing_lines``: the coverage check of a text by its chunks."""

from rag_engine.chunking import Chunk
from rag_engine.coverage import CoverageError, missing_lines

TEXT = (
    "# Item 7. Management's Discussion\n\nRevenue grew 12 % in 2024.\n\n---\n\n"
    "Capital expenditures were $3.1 billion.\n\n12\n"
)


def _chunk(text, context=None):
    return Chunk(text=text, page=None, context=context)


def test_full_coverage_returns_empty():
    chunks = [
        _chunk("Revenue grew 12 % in 2024.", "Title › Item 7. Management's Discussion"),
        _chunk("Capital expenditures were $3.1 billion."),
    ]
    assert missing_lines(TEXT, chunks) == []


def test_dropped_line_reported():
    chunks = [_chunk("# Item 7. Management's Discussion\n\nRevenue grew 12 % in 2024.")]
    assert missing_lines(TEXT, chunks) == ["Capital expenditures were $3.1 billion."]


def test_line_in_context_counts():
    chunks = [
        _chunk(
            "Revenue grew 12 % in 2024.\n\nCapital expenditures were $3.1 billion.",
            "Title › Item 7. Management's Discussion",
        )
    ]
    assert missing_lines(TEXT, chunks) == []


def test_repeated_line_counted_by_occurrence():
    text = "Risk factors\n\nRisk factors\n"
    assert missing_lines(text, [_chunk("Risk factors")]) == ["Risk factors"]


def test_rules_and_page_numbers_are_not_lines():
    assert missing_lines("---\n\n12\n", []) == []


def test_coverage_error_message_names_section_and_count():
    err = CoverageError(["a lost line"], section="Item 7", doc_id="abc")
    assert err.missing == ["a lost line"] and err.section == "Item 7"
    assert "abc" in str(err) and "Item 7" in str(err) and "1 line" in str(err)
