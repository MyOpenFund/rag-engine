"""Split tables keep their year row (v2), and BOM or CRLF YAML headers make no heading (Backlog 8k).

Filings converted to Markdown by MarkItDown have tables whose header row is blank (``| | | |``)
and whose first data row holds the years (``| | 2025 | 2024 | 2023 |``). Chunking v2 splits a long
table by tokens and repeats the header row and separator in every piece: without the year row,
the pieces after the first lose their years (``eval/filings_README.md``, ``chunk-split``).
``ChunkingOptions.repeat_first_row_when_blank_header`` (on in ``v2()``, off in v1) repeats the
first non-blank data row after the separator in every piece of such a table.
"""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from rag_engine.chunking import ChunkingOptions, chunk_file, chunk_markdown

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "filing_section_cuts.md"
#: The v1 chunks of ``FIXTURE``, captured before the year-row option existed.
FIXTURE_V1_GOLDEN = ROOT / "tests" / "fixtures" / "filing_section_cuts.v1.json"
TITLE = "CONTOSO CORP 10-K for the period ended 2025-12-31, filed 2026-02-01"
CAP = ChunkingOptions.v2().max_chunk_token_count


class FakeTokenizer:
    """One token per whitespace word, plus two special tokens."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text.split()) + 2)


class CharTokenizer:
    """One token per character, plus two special tokens."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text) + 2)


BLANK_HEADER = "|  |  |  |  |  |  |  |  |  |  |"
SEPARATOR = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
YEAR_ROW = "| Year Ended June 30, |  | 2025 |  |  | 2024 |  |  | 2023 |  |"
BLANK_ROW = "|  |  |  |  |  |  |  |  |  |  |"


def _cash_flow_rows(count: int = 80) -> list[str]:
    """Rows shaped as MarkItDown writes a cash-flow statement: label, ``$`` cells, split parentheses."""
    labels = [
        "Net income",
        "Depreciation, amortization, and other",
        "Stock-based compensation expense",
        "Net recognized losses (gains) on investments and derivatives",
        "Deferred income taxes",
        "Accounts receivable",
        "Inventories",
        "Other current assets",
        "Additions to property and equipment",
        "Acquisition of companies, net of cash acquired",
    ]
    rows = []
    for index in range(count):
        label = f"{labels[index % len(labels)]} (line {index})"
        a, b, c = 1000 + 7 * index, 900 + 5 * index, 800 + 3 * index
        rows.append(f"| {label} | $ | ({a:,} | ) | $ | {b:,} |  | $ | ({c:,} | ) |")
    return rows


ROWS = _cash_flow_rows()


def _document(header: str, lead_rows: list[str], rows: list[str] = ROWS, separator: str = SEPARATOR) -> str:
    table = "\n".join([header, separator, *lead_rows, *rows])
    return (
        "# Item 8. Financial Statements and Supplementary Data\n\n"
        "## Cash Flows Statements\n\n"
        "(In millions)\n\n"
        f"{table}\n\n"
        "Refer to accompanying notes for the reconciliation of cash and cash equivalents.\n"
    )


def _chunks(text: str, options: ChunkingOptions | None = None, tokenizer=None):
    return chunk_markdown(
        text, options=options or ChunkingOptions.v2(), title=TITLE, tokenizer=tokenizer or FakeTokenizer()
    )


def _table_chunks(chunks):
    return [c for c in chunks if "| --- |" in c.text]


def _no_repeat_v2() -> ChunkingOptions:
    return dataclasses.replace(ChunkingOptions.v2(), repeat_first_row_when_blank_header=False)


# --- the option --------------------------------------------------------------------------------


def test_the_option_is_on_in_v2_only():
    v1, v2 = ChunkingOptions(), ChunkingOptions.v2()
    assert v1.repeat_first_row_when_blank_header is False
    assert (v1.repeat_head_max_rows, v1.repeat_head_max_tokens) == (None, None)
    assert v2.repeat_first_row_when_blank_header is True
    assert (v2.repeat_head_max_rows, v2.repeat_head_max_tokens) == (3, 120)
    assert v2.repeat_head_max_tokens == v2.context_max_tokens
    for name in ("repeat_first_row_when_blank_header", "repeat_head_max_rows", "repeat_head_max_tokens"):
        assert name in (ChunkingOptions.__doc__ or "")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeat_first_row_when_blank_header": True, "version": "v2"}, "needs max_chunk_token_count"),
        ({"repeat_first_row_when_blank_header": True, "max_chunk_token_count": 100}, 'version "v1"'),
        (
            {"repeat_first_row_when_blank_header": 1, "max_chunk_token_count": 100, "version": "v2"},
            "must be a bool",
        ),
        ({"repeat_head_max_rows": 3}, 'version "v1"'),
        ({"repeat_head_max_tokens": 120}, 'version "v1"'),
        (
            {
                "max_chunk_token_count": 480,
                "version": "v2",
                "repeat_first_row_when_blank_header": True,
                "repeat_head_max_rows": 0,
            },
            "repeat_head_max_rows must be an integer of at least 1",
        ),
        (
            {
                "max_chunk_token_count": 480,
                "version": "v2",
                "repeat_first_row_when_blank_header": True,
                "repeat_head_max_tokens": True,
            },
            "repeat_head_max_tokens must be an integer of at least 1",
        ),
    ],
    ids=[
        "no-cap",
        "labelled-v1",
        "not-a-bool",
        "rows-labelled-v1",
        "tokens-labelled-v1",
        "rows-zero",
        "tokens-bool",
    ],
)
def test_the_option_is_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChunkingOptions(**kwargs)


# --- split tables ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lead_rows", "repeated"),
    [([YEAR_ROW], YEAR_ROW), ([BLANK_ROW, YEAR_ROW], YEAR_ROW), ([BLANK_ROW, BLANK_ROW, YEAR_ROW], YEAR_ROW)],
    ids=["years-first", "blank-row-then-years", "two-blank-rows-then-years"],
)
def test_split_table_pieces_carry_year_row(lead_rows, repeated):
    chunks = _chunks(_document(BLANK_HEADER, lead_rows))
    pieces = _table_chunks(chunks)
    assert len(pieces) >= 2, "the table must be split for the test to mean anything"
    tok = FakeTokenizer()
    for chunk in chunks:
        assert len(tok.encode(chunk.embedded_text)) <= CAP
    # The first piece is the table as written; every later one repeats the year row after the separator.
    assert pieces[0].text.startswith("\n".join([BLANK_HEADER, SEPARATOR, *lead_rows]) + "\n")
    for piece in pieces[1:]:
        assert piece.text.startswith(f"{BLANK_HEADER}\n{SEPARATOR}\n{repeated}\n"), piece.text[:300]
    for piece in pieces:
        assert repeated in piece.text.splitlines()
    # Every row of the statement is kept exactly once, in order.
    body = [
        line for piece in pieces for line in piece.text.splitlines() if line not in (BLANK_HEADER, SEPARATOR)
    ]
    assert [line for line in body if line not in (YEAR_ROW, BLANK_ROW)] == ROWS


def test_without_the_option_later_pieces_lose_their_years():
    # The problem the option fixes, measured on the same table.
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, [YEAR_ROW]), _no_repeat_v2()))
    assert len(pieces) >= 2
    assert [YEAR_ROW in piece.text for piece in pieces] == [True] + [False] * (len(pieces) - 1)


def test_non_blank_header_not_duplicated():
    header = "| Year Ended June 30, |  | 2025 |  |  | 2024 |  |  | 2023 |  |"
    text = _document(header, [])
    with_option, without_option = _chunks(text), _chunks(text, _no_repeat_v2())
    assert with_option == without_option
    pieces = _table_chunks(with_option)
    assert len(pieces) >= 2
    first_row = ROWS[0]
    assert sum(piece.text.splitlines().count(first_row) for piece in pieces) == 1
    for piece in pieces:
        assert piece.text.startswith(header + "\n" + SEPARATOR + "\n")


def test_a_table_whose_rows_are_all_blank_repeats_nothing():
    text = _document(BLANK_HEADER, [], [BLANK_ROW] * 120)
    options = dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0)
    assert _chunks(text, options, CharTokenizer()) == _chunks(
        text, dataclasses.replace(options, repeat_first_row_when_blank_header=False), CharTokenizer()
    )


def test_a_table_that_fits_is_left_whole():
    rows = ROWS[:5]
    text = _document(BLANK_HEADER, [YEAR_ROW], rows)
    assert _chunks(text) == _chunks(text, _no_repeat_v2())
    assert len(_table_chunks(_chunks(text))) == 1


def test_the_repeated_row_counts_against_the_cap():
    # One token per character: the pieces are packed to the cap, the year row included.
    options = dataclasses.replace(ChunkingOptions.v2(), max_chunk_token_count=400, context_max_tokens=60)
    tok = CharTokenizer()
    chunks = _chunks(_document(BLANK_HEADER, [YEAR_ROW]), options, tok)
    pieces = _table_chunks(chunks)
    assert len(pieces) > 5
    for chunk in chunks:
        assert len(tok.encode(chunk.embedded_text)) <= 400
    for piece in pieces:
        assert YEAR_ROW in piece.text.splitlines()


def test_table_rows_per_chunk_does_not_count_the_repeated_row():
    options = dataclasses.replace(ChunkingOptions.v2(), table_rows_per_chunk=10)
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, [YEAR_ROW]), options))
    assert len(pieces) == 9  # the year row and 80 rows, ten rows a piece
    assert pieces[0].text.splitlines()[2:] == [YEAR_ROW, *ROWS[:9]]
    for index, piece in enumerate(pieces[1:]):
        assert piece.text.splitlines()[2:] == [YEAR_ROW, *ROWS[9 + 10 * index : 19 + 10 * index]]


def test_a_year_row_too_wide_to_repeat_is_written_once_and_nothing_is_lost():
    # The header fits beside a row, the header and the year row beside nothing: no repetition.
    wide_years = "| " + " | ".join(f"FY{year}" for year in range(1900, 1990)) + " |"
    rows = [f"| r{i} | {i} |" for i in range(60)]
    text = _document("|  |  |", [wide_years], rows)
    options = ChunkingOptions(
        max_chunk_token_count=200,
        context_header=True,
        min_chunk_word_count=0,
        version="v2",
        repeat_first_row_when_blank_header=True,
    )
    tok = CharTokenizer()
    chunks = _chunks(text, options, tok)
    assert all(len(tok.encode(c.embedded_text)) <= 200 for c in chunks)
    lines = [line for c in chunks for line in c.text.splitlines()]
    assert [line for line in lines if line in rows] == rows
    assert "FY1900" in "".join(lines) and "FY1989" in "".join(lines)


# --- v1 ----------------------------------------------------------------------------------------


def test_v1_unchanged():
    golden = json.loads(FIXTURE_V1_GOLDEN.read_text(encoding="utf-8"))
    chunks = chunk_markdown(FIXTURE.read_text(encoding="utf-8"), options=ChunkingOptions(), title=TITLE)
    assert [dataclasses.asdict(c) for c in chunks] == golden


def test_v1_of_a_blank_header_table_is_chunknorris_output():
    from chunknorris.chunkers import MarkdownChunker
    from chunknorris.parsers import MarkdownParser

    text = _document(BLANK_HEADER, [YEAR_ROW])
    raw = MarkdownChunker().chunk(MarkdownParser().parse_string(text))
    assert [(c.text, c.page, c.context) for c in chunk_markdown(text)] == [
        (r.get_text(), r.start_page, None) for r in raw
    ]


# --- the two chunk-split questions of the filings eval ------------------------------------------


def _script(name: str, monkeypatch):
    """``scripts/<name>.py`` as a module, in ``sys.modules`` for the test only (``monkeypatch``)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


#: The two questions tagged ``chunk-split``, and the filing each is asked of.
CHUNK_SPLIT = {
    "msft-fy25-capex-table-fr": "msft-10k-fy2025",
    "amzn-fy25-leases-not-commenced": "amzn-10k-fy2025",
}


def _filing_with_split_table(year_fragment: str, answer_fragment: str) -> str:
    """A filing whose long blank-header table holds the span's year row first, its answer row far below.

    The filings themselves are fetched live by ``scripts/filings_eval.py``: the table is rebuilt
    from the span, as MarkItDown writes such a table (blank header, years in the first data row).
    """
    columns = year_fragment.count("|") + 3
    header = "|" + "  |" * columns
    separator = "|" + " --- |" * columns
    years = f"| | | {year_fragment} | |"
    rows = [f"| Contractual obligation {i} | | | {i},{i:03d} | | | {i + 1},{i:03d} | | |" for i in range(70)]
    rows.insert(60, f"| {answer_fragment} |")
    return (
        "---\n\n# Item 8. Financial Statements and Supplementary Data\n\n"
        "The following table summarizes the amounts, in millions.\n\n"
        + "\n".join([header, separator, years, *rows])
        + "\n\nSee the notes for the terms of these obligations.\n"
    )


@pytest.fixture(scope="module")
def chunk_split_setup(tmp_path_factory):
    from rag_engine.eval import SPAN_GAP, load_questions

    questions = [q for q in load_questions(ROOT / "eval" / "filings_v2.jsonl") if q.id in CHUNK_SPLIT]
    assert sorted(q.id for q in questions) == sorted(CHUNK_SPLIT)
    directory = tmp_path_factory.mktemp("filings")
    for question in questions:
        assert "chunk-split" in question.tags
        assert list(question.expected_doc_ids) == [CHUNK_SPLIT[question.id]]
        (span,) = question.expected_spans
        year_fragment, answer_fragment = (part.strip() for part in span.split(SPAN_GAP))
        text = _filing_with_split_table(year_fragment, answer_fragment)
        doc_id = CHUNK_SPLIT[question.id]
        (directory / f"{doc_id}.md").write_text(text, encoding="utf-8")
        start = text.index("# Item 8.")
        sidecar = {
            "title": doc_id,
            "form": "10-K",
            "date": "2026-01-30",
            "sections": [{"name": "Item 8", "start": start, "end": len(text)}],
        }
        (directory / f"{doc_id}.json").write_text(json.dumps(sidecar), encoding="utf-8")
    return directory, questions


@pytest.mark.parametrize("cut", ["document", "section"])
def test_eval_chunk_split_reachable(chunk_split_setup, cut, monkeypatch):
    directory, questions = chunk_split_setup
    # filings_eval first: check_filings_eval's _runner() takes it from sys.modules.
    runner = _script("filings_eval", monkeypatch)
    check = _script("check_filings_eval", monkeypatch)
    tokenizer = runner._WordTokenizer()
    chunks = check.chunk_texts(directory, "v2", cut, tokenizer, sorted(CHUNK_SPLIT.values()))
    for question in questions:
        assert sum("| --- |" in text for text in chunks[CHUNK_SPLIT[question.id]]) >= 2, "table not split"
    problems, notes = check.check_reachable(questions, chunks, runner.label_of("v2", cut))
    assert problems == []
    assert sorted(note.split(":")[0] for note in notes) == sorted(CHUNK_SPLIT)
    assert all("tagged chunk-split but reachable" in note for note in notes)
    # Without the option the rebuilt filings reproduce the eval's measure: no v2 chunk holds the span.
    filings = runner.load_filings(directory)
    before = {
        f.doc_id: [
            c.text for c in runner.filing_chunks(f, options=_no_repeat_v2(), tokenizer=tokenizer, cut=cut)
        ]
        for f in filings
    }
    assert all(not check.reachable(question, before)[0] for question in questions)


# --- Backlog 8k: a BOM or CRLF YAML header makes no heading --------------------------------------

YAML_HEADER = "---\ntitle: Foxtrot Annual Report\ntags: alpha, bravo\n---\nIndia body paragraph here.\n"
YAML_VARIANTS = {
    "bom": "﻿" + YAML_HEADER,
    "crlf": YAML_HEADER.replace("\n", "\r\n"),
    "bom-crlf": "﻿" + YAML_HEADER.replace("\n", "\r\n"),
    "bom-blank-line": "﻿\n" + YAML_HEADER,
}


def _parsed(text: str) -> str:
    from chunknorris.parsers import MarkdownParser

    from rag_engine.chunking import _parse_markdown

    return _parse_markdown(MarkdownParser, text, 32).to_string()


@pytest.mark.parametrize("text", YAML_VARIANTS.values(), ids=YAML_VARIANTS.keys())
def test_bom_and_crlf_do_not_promote_yaml_key(text):
    parsed = _parsed(text)
    assert not [line for line in parsed.splitlines() if line.startswith("#")], parsed
    assert "tags: alpha, bravo" in parsed and "India body paragraph here." in parsed
    for profile in (ChunkingOptions(), ChunkingOptions.v2()):
        options = dataclasses.replace(profile, min_chunk_word_count=0)
        for chunk in chunk_markdown(text, options=options, title="Doc", tokenizer=FakeTokenizer()):
            assert "tags" not in (chunk.context or ""), chunk.context
            assert not [line for line in chunk.text.splitlines() if line.startswith("#")], chunk.text


@pytest.mark.parametrize("profile", ["v1", "v2"])
def test_a_bom_prefixed_md_file_does_not_promote_yaml_key(tmp_path, profile):
    path = tmp_path / "report.md"
    path.write_text(YAML_HEADER, encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    options = ChunkingOptions() if profile == "v1" else ChunkingOptions.v2()
    chunks = chunk_file(
        path, options=dataclasses.replace(options, min_chunk_word_count=0), tokenizer=FakeTokenizer()
    )
    assert chunks
    for chunk in chunks:
        assert "tags" not in (chunk.context or "")
        assert not [line for line in chunk.text.splitlines() if line.startswith("#")], chunk.text


def test_a_yaml_header_without_bom_or_crlf_is_parsed_as_before():
    # The 0.2.1 output, unchanged.
    assert (
        _parsed(YAML_HEADER)
        == "title: Foxtrot Annual Report\ntags: alpha, bravo\n\n---\nIndia body paragraph here."
    )


# --- head rows through the years row (real MarkItDown tables) ----------------------------------

FIXTURES = ROOT / "tests" / "fixtures"


def _real_table(name: str) -> list[str]:
    """The lines of a real MarkItDown table excerpt (public SEC 10-K data)."""
    return (FIXTURES / name).read_text(encoding="utf-8").strip("\n").split("\n")


def _long(table: list[str], extra: int = 80) -> str:
    """``table`` made long enough to be split: its body rows repeated, numbered."""
    filler = [f"| Item {i} of the statement | | | {i:,} | | | {i + 1:,} | |" for i in range(extra)]
    return _document(table[0], [], [*table[2:], *filler], separator=table[1])


def test_amzn_label_row_then_years_row_are_both_repeated():
    table = _real_table("real_table_amzn_fy2025.md")
    label, years = table[3], table[4]
    assert "Year Ended December 31," in label and "2025" in years and "2025" not in label
    pieces = _table_chunks(_chunks(_long(table)))
    assert len(pieces) >= 2
    for piece in pieces[1:]:
        lines = piece.text.splitlines()
        assert lines[:4] == [table[0], table[1], label, years], lines[:5]
    for piece in pieces:
        assert label in piece.text.splitlines() and years in piece.text.splitlines()


def test_msft_label_and_years_in_one_row_unchanged():
    table = _real_table("real_table_msft_fy2026.md")
    years = table[3]
    assert "2026" in years and "In millions" in years
    pieces = _table_chunks(_chunks(_long(table)))
    assert len(pieces) >= 2
    for piece in pieces[1:]:
        assert piece.text.splitlines()[:3] == [table[0], table[1], years]
        assert piece.text.splitlines()[3] != table[5]  # only the years row, not the blank rows below


def test_a_label_a_blank_row_then_years_skips_the_blank_row():
    lead = ["| (In millions) |  |  |  |  |  |  |  |  |  |", BLANK_ROW, YEAR_ROW]
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, lead)))
    assert len(pieces) >= 2
    assert pieces[0].text.splitlines()[2:5] == lead
    for piece in pieces[1:]:
        assert piece.text.splitlines()[:4] == [BLANK_HEADER, SEPARATOR, lead[0], YEAR_ROW]


def test_a_head_over_the_token_bound_repeats_the_years_row_alone():
    # 0.3.1: the head (a 130-word label row and the years row) is over the bound, the years row
    # alone is not (repeat_year_row_alone, on in v2); without the fallback, the header alone.
    wide_label = "| " + " ".join(f"word{i}" for i in range(130)) + " |  |  |  |  |  |  |  |  |  |"
    text = _document(BLANK_HEADER, [wide_label, YEAR_ROW])
    pieces = _table_chunks(_chunks(text))
    assert len(pieces) >= 2
    for piece in pieces[1:]:
        lines = piece.text.splitlines()
        assert lines[:3] == [BLANK_HEADER, SEPARATOR, YEAR_ROW]
        assert wide_label not in lines
    options = dataclasses.replace(ChunkingOptions.v2(), repeat_year_row_alone=False)
    for piece in _table_chunks(_chunks(text, options))[1:]:
        lines = piece.text.splitlines()
        assert lines[:2] == [BLANK_HEADER, SEPARATOR]
        assert wide_label not in lines and YEAR_ROW not in lines


def test_years_past_max_rows_repeat_the_first_non_blank_row_only():
    lead = [f"| Label row {i} |  |  |  |  |  |  |  |  |  |" for i in range(3)] + [YEAR_ROW]
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, lead)))
    assert len(pieces) >= 2
    for piece in pieces[1:]:
        lines = piece.text.splitlines()
        assert lines[:3] == [BLANK_HEADER, SEPARATOR, lead[0]]
        assert lead[1] not in lines and YEAR_ROW not in lines
    # With a bound of four rows the years row is reached: the four rows are repeated.
    options = dataclasses.replace(ChunkingOptions.v2(), repeat_head_max_rows=4)
    for piece in _table_chunks(_chunks(_document(BLANK_HEADER, lead), options))[1:]:
        assert piece.text.splitlines()[2:6] == lead


# --- the year row alone when the head does not fit (0.3.1) -------------------------------------

#: The real AMZN FY2025 commitments table (Note 7, public SEC 10-K data), its note heading, its
#: lead sentence and its footnotes: a label row (``Year Ended December 31,``) over the years row,
#: 93 + 101 e5 tokens, over ``repeat_head_max_tokens`` (120) together, under it apart.
AMZN_COMMITMENTS = FIXTURES / "real_table_amzn_fy2025_commitments.md"
LEASES = "| Leases not yet commenced |"


def _commitments() -> tuple[str, list[str]]:
    text = AMZN_COMMITMENTS.read_text(encoding="utf-8")
    table = [line for line in text.splitlines() if line.startswith("|")]
    return "# Item 8. Financial Statements and Supplementary Data\n\n" + text, table


def test_the_year_row_fallback_is_on_in_v2_only():
    assert ChunkingOptions().repeat_year_row_alone is False
    assert ChunkingOptions.v2().repeat_year_row_alone is True
    assert "repeat_year_row_alone" in (ChunkingOptions.__doc__ or "")
    assert "repeat_year_row_alone" in (ChunkingOptions.v2.__doc__ or "")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeat_year_row_alone": True}, 'version "v1"'),
        (
            {"repeat_year_row_alone": 1, "max_chunk_token_count": 100, "version": "v2"},
            "repeat_year_row_alone must be a bool",
        ),
    ],
    ids=["labelled-v1", "not-a-bool"],
)
def test_the_year_row_fallback_is_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChunkingOptions(**kwargs)


def _commitments_options(**changes) -> ChunkingOptions:
    # One token per word: label row 47 + years row 50 words. A bound of 60 holds the years row
    # alone and not the two rows, as 120 does with the e5 tokenizer; a cap of 300 cuts the table
    # in pieces of one or two rows, as 480 does with e5.
    base = dataclasses.replace(
        ChunkingOptions.v2(),
        min_chunk_word_count=0,
        max_chunk_token_count=300,
        context_max_tokens=60,
        repeat_head_max_tokens=60,
    )
    return dataclasses.replace(base, **changes)


def test_amzn_commitments_repeat_the_year_row_alone_when_the_head_does_not_fit():
    text, table = _commitments()
    label, years = table[3], table[4]
    assert "Year Ended December 31," in label and "| 2026 |" in years and "2026" not in label
    tok = FakeTokenizer()
    assert len(tok.encode(f"{label}\n{years}")) > 60 >= len(tok.encode(years))
    chunks = _chunks(text, _commitments_options(), tok)
    pieces = _table_chunks(chunks)
    assert len(pieces) >= 3
    assert all(len(tok.encode(c.embedded_text)) <= 300 for c in chunks)
    # The piece that holds the head in place is as written; every later one repeats the years row alone.
    in_place = next(n for n, piece in enumerate(pieces) if label in piece.text.splitlines())
    assert years in pieces[in_place].text.splitlines()
    for piece in pieces[in_place + 1 :]:
        lines = piece.text.splitlines()
        assert lines[:3] == [table[0], table[1], years], lines[:4]
        assert label not in lines
    (leases,) = [
        piece for piece in pieces if any(line.startswith(LEASES) for line in piece.text.splitlines())
    ]
    assert years in leases.text.splitlines()
    # Every row of the table is kept once, in order; only the years row is repeated.
    body = [line for piece in pieces for line in piece.text.splitlines()[2:] if line != years]
    assert body == [line for line in table[2:] if line != years]


def test_amzn_commitments_without_the_fallback_repeat_nothing():
    text, table = _commitments()
    pieces = _table_chunks(_chunks(text, _commitments_options(repeat_year_row_alone=False)))
    assert len(pieces) >= 3
    assert sum(table[4] in piece.text.splitlines() for piece in pieces) == 1
    for piece in pieces:
        if table[4] not in piece.text.splitlines():
            assert piece.text.splitlines()[2] not in (table[3], table[4])


def test_a_head_that_fits_is_repeated_whole_whatever_the_fallback():
    text, table = _commitments()
    for fallback in (True, False):
        options = _commitments_options(
            max_chunk_token_count=480,
            context_max_tokens=120,
            repeat_head_max_tokens=120,
            repeat_year_row_alone=fallback,
        )
        pieces = _table_chunks(_chunks(text, options))
        assert len(pieces) >= 2
        for piece in pieces[1:]:
            assert piece.text.splitlines()[:4] == [table[0], table[1], table[3], table[4]]


def test_a_year_row_alone_over_the_bound_repeats_nothing():
    # Bound 40: neither the two rows (97 words) nor the years row alone (50 words) fit.
    text, table = _commitments()
    with_fallback = _chunks(text, _commitments_options(repeat_head_max_tokens=40))
    without = _chunks(text, _commitments_options(repeat_head_max_tokens=40, repeat_year_row_alone=False))
    assert with_fallback == without
    assert sum(table[4] in piece.text.splitlines() for piece in _table_chunks(with_fallback)) == 1


def test_no_year_row_within_the_scan_repeats_nothing_when_the_first_row_does_not_fit():
    # Without a years row in the first repeat_head_max_rows rows the head is the first row alone:
    # too wide for the bound, it is not repeated, and there is no years row to fall back on.
    wide_label = "| " + " ".join(f"word{i}" for i in range(130)) + " |  |  |  |  |  |  |  |  |  |"
    lead = [wide_label] + [f"| Label row {i} |  |  |  |  |  |  |  |  |  |" for i in range(2)] + [YEAR_ROW]
    text = _document(BLANK_HEADER, lead)
    pieces = _table_chunks(_chunks(text))
    assert len(pieces) >= 2
    assert pieces == _table_chunks(
        _chunks(text, dataclasses.replace(ChunkingOptions.v2(), repeat_year_row_alone=False))
    )
    for piece in pieces[1:]:
        assert piece.text.splitlines()[2] not in lead


# --- only a pure years row is repeated alone (0.3.1, fix round 1) ------------------------------

#: Real data rows (pilot 10-Ks, public SEC data) that contain a year and close a head scan: the
#: fallback must not take them for a years row (equity statement, exhibit index, share
#: repurchases, dividends with and without ``$`` cells).
DATA_ROWS_WITH_A_YEAR = {
    "equity-balance": (
        "| Balance as of December 31, 2019 | | | $ | 19,921 |  |  | | | $ | 0 |"
        "  |  | | | $ | 0 |  |  | | | $ | 703 |  |  | | | $ | 20,624 |  |"
    ),
    "exhibit": (
        "| 32.2\\*\\* |  | [Certification of Chief Financial Officer Pursuant to Section 906 "
        "of the Sarbanes-Oxley Act of 2002](msft-ex32_2.htm) |"
        "  | X |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |"
    ),
    "repurchases": (
        "| April 1, 2022 – April 30, 2022 |  |  | 9,124,963 |  |  | | $ | 289.34 |"
        "  |  |  | 9,124,963 |  |  | $ | 45,869 |  |"
    ),
    "dividends": (
        "| June 14, 2022 |  |  | August 18, 2022 |  |  |  | September 8, 2022 |"
        "  |  | $ | 0.62 |  |  | $ | 4,627 |  |"
    ),
    "dividends-no-dollar": (
        "| June 14, 2022 |  |  | August 18, 2022 |  |  |  | September 8, 2022 |"
        "  |  |  | 0.62 |  |  |  | 4,621 |  |"
    ),
}

#: Real years rows (pilot 10-Ks): years with labels, dates, comparisons (one with the no-break
#: space MarkItDown keeps), a unit label.
YEARS_ROWS = {
    "years-and-comparisons": (
        "|  | | | 2021 | | |  | | | 2020 | | |  | | | 2019 | | |  | | | 2021\u00a0vs 2020 % Change |"
        " | |  | | | 2020 vs 2019 % Change | | |"
    ),
    "dates-double-space": "|  |  | June 30,  2025 | | | | | |  | June 30,  2024 | | | | | | |  |",
    "one-date": "| June 30, 2022 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |",
    "unit-and-dates": "| (In millions) |  | June 30,  2026 | |  |  | June 30,  2025 | |  |",
    "range-labels": (
        "|  | | | Total | | |  | | | 2022 | | |  | | | 2023-2024 | | |  | | | 2025-2026 |"
        " | |  | | | Thereafter | | |"
    ),
    "synthetic-label": YEAR_ROW,
}


def _is_years_row(row: str, options: ChunkingOptions | None = None) -> bool:
    from rag_engine.chunking import _is_years_row as is_years_row

    return is_years_row(row, options or ChunkingOptions.v2())


def test_the_label_bounds_are_v2_fields():
    assert ChunkingOptions().year_row_label_max_words is None
    assert ChunkingOptions().year_row_label_max_chars is None
    assert ChunkingOptions.v2().year_row_label_max_words == 6
    assert ChunkingOptions.v2().year_row_label_max_chars == 48
    for name in ("year_row_label_max_words", "year_row_label_max_chars"):
        assert name in (ChunkingOptions.__doc__ or "")
        assert name in (ChunkingOptions.v2.__doc__ or "")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"year_row_label_max_words": 6}, 'version "v1"'),
        ({"year_row_label_max_chars": 48}, 'version "v1"'),
        (
            {"year_row_label_max_words": 0, "max_chunk_token_count": 100, "version": "v2"},
            "year_row_label_max_words must be an integer of at least 1",
        ),
        (
            {"year_row_label_max_chars": True, "max_chunk_token_count": 100, "version": "v2"},
            "year_row_label_max_chars must be an integer of at least 1",
        ),
        (
            {"year_row_label_max_chars": 4.5, "max_chunk_token_count": 100, "version": "v2"},
            "year_row_label_max_chars must be an integer of at least 1",
        ),
    ],
    ids=["words-labelled-v1", "chars-labelled-v1", "words-zero", "chars-bool", "chars-float"],
)
def test_the_label_bounds_are_validated(kwargs, message):
    with pytest.raises(ValueError, match=message):
        ChunkingOptions(**kwargs)


def test_the_label_bounds_change_the_verdict():
    row = YEARS_ROWS["unit-and-dates"]  # (In millions): 2 words, 13 characters
    v2 = ChunkingOptions.v2()
    assert _is_years_row(row, v2)
    assert not _is_years_row(row, dataclasses.replace(v2, year_row_label_max_words=1))
    assert not _is_years_row(row, dataclasses.replace(v2, year_row_label_max_chars=12))
    assert _is_years_row(row, dataclasses.replace(v2, year_row_label_max_chars=13))
    long_label = "| Fiscal 2025 |  | Quoted prices in active markets for identical assets |  |"
    assert not _is_years_row(long_label, v2)
    assert _is_years_row(
        long_label, dataclasses.replace(v2, year_row_label_max_words=8, year_row_label_max_chars=60)
    )
    # None: no bound of its own.
    unbounded = dataclasses.replace(v2, year_row_label_max_words=None, year_row_label_max_chars=None)
    assert _is_years_row(long_label, unbounded)


def test_the_label_bounds_reach_the_cut():
    # A years row whose label is 3 words: repeated alone with v2, nothing with a 2-word bound.
    row = "| Year over year |  | 2025 |  |  | 2024 |  |  | 2023 |  |"
    wide_label = "| " + " ".join(f"word{i}" for i in range(130)) + " |  |  |  |  |  |  |  |  |  |"
    text = _document(BLANK_HEADER, [wide_label, row])
    for piece in _table_chunks(_chunks(text))[1:]:
        assert piece.text.splitlines()[2] == row
    tight = dataclasses.replace(ChunkingOptions.v2(), year_row_label_max_words=2)
    off = dataclasses.replace(ChunkingOptions.v2(), repeat_year_row_alone=False)
    assert _table_chunks(_chunks(text, tight)) == _table_chunks(_chunks(text, off))


@pytest.mark.parametrize("row", DATA_ROWS_WITH_A_YEAR.values(), ids=DATA_ROWS_WITH_A_YEAR.keys())
def test_a_data_row_with_a_year_is_not_a_years_row(row):
    assert not _is_years_row(row)


@pytest.mark.parametrize("row", YEARS_ROWS.values(), ids=YEARS_ROWS.keys())
def test_a_real_years_row_is_a_years_row(row):
    assert _is_years_row(row)


def test_the_amzn_commitments_years_row_is_a_years_row():
    _, table = _commitments()
    assert _is_years_row(table[4])


@pytest.mark.parametrize(
    "row",
    [
        BLANK_ROW,
        "| Thereafter |  | Total |  |",  # labels, no year
        "| 2025 |  | 1,000 |  |",  # a maturity row: amount
        "| 2025 |  | 5 |  |",  # a bare number is no date part
        "| 2025 |  | % |  |",
        "| 2025 |  | (12 | ) |",
        "| 2025 |  | — |  |",
        "| Fiscal 2025 |  | Quoted prices in active markets for identical assets |  |",  # long text
        "| 2025 |  | [Exhibit](ex.htm) |  |",
        "| Weighted average 2025 |  |",  # words outside the period vocabulary next to a year
    ],
    ids=[
        "blank",
        "no-year",
        "amount",
        "bare-number",
        "percent",
        "parenthesis",
        "dash",
        "long-text",
        "link",
        "label-with-year",
    ],
)
def test_a_row_that_is_not_pure_years_is_not_a_years_row(row):
    assert not _is_years_row(row)


@pytest.mark.parametrize(
    "row",
    [
        "| FY2024 |  | FY2023 |",
        "| Fiscal 2023 |  | Fiscal Year 2022 |",
        "| Q4 2024 |  | Q4 2023 |",
        "| 2024 vs. 2023 |  |",
        "| December 31, |  | 2024 |  | 2023 |",
        "| Three Months Ended March 31, 2025 |  |",
        "| As of December 31, |  | 2025 |",
    ],
    ids=["fy", "fiscal", "quarter", "versus", "date-then-years", "months-ended", "as-of"],
)
def test_period_label_forms_are_years_rows(row):
    assert _is_years_row(row)


@pytest.mark.parametrize("row", DATA_ROWS_WITH_A_YEAR.values(), ids=DATA_ROWS_WITH_A_YEAR.keys())
def test_a_data_row_closing_an_over_bound_head_is_not_repeated(row):
    # The scan stops at the first row with a year: a data row. The head is over the bound; the
    # fallback must repeat nothing rather than that data row on every piece.
    wide_label = "| " + " ".join(f"word{i}" for i in range(130)) + " |  |  |  |  |  |  |  |  |  |"
    text = _document(BLANK_HEADER, [wide_label, row])
    pieces = _table_chunks(_chunks(text))
    assert len(pieces) >= 2
    off = dataclasses.replace(ChunkingOptions.v2(), repeat_year_row_alone=False)
    assert pieces == _table_chunks(_chunks(text, off))
    assert sum(row in piece.text.splitlines() for piece in pieces) == 1


@pytest.mark.parametrize("row", YEARS_ROWS.values(), ids=YEARS_ROWS.keys())
def test_a_real_years_row_closing_an_over_bound_head_is_repeated_alone(row):
    wide_label = "| " + " ".join(f"word{i}" for i in range(130)) + " |  |  |  |  |  |  |  |  |  |"
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, [wide_label, row])))
    assert len(pieces) >= 2
    written = row.replace(" ", " ")  # the chunk text has no no-break space
    for piece in pieces[1:]:
        assert piece.text.splitlines()[:3] == [BLANK_HEADER, SEPARATOR, written]


@pytest.mark.parametrize("row", DATA_ROWS_WITH_A_YEAR.values(), ids=DATA_ROWS_WITH_A_YEAR.keys())
def test_a_head_that_fits_is_unchanged_even_when_it_ends_on_a_data_row(row):
    # 0.3.0 behaviour kept for heads that fit: the first row with a year closes the head, pure or
    # not (a known false positive, Backlog follow-up); this fix touches the fallback only.
    pieces = _table_chunks(_chunks(_document(BLANK_HEADER, ["| (In millions) |  |  |  |", row])))
    assert len(pieces) >= 2
    for piece in pieces[1:]:
        assert piece.text.splitlines()[2:4] == ["| (In millions) |  |  |  |", row]


@pytest.mark.models
def test_amzn_leases_not_commenced_span_in_one_chunk_with_e5(tmp_path, monkeypatch):
    """The real case: production profile, e5 tokenizer, the eval span held by one chunk."""
    import os

    from rag_engine.chunking import load_tokenizer
    from rag_engine.eval import load_questions

    tok = load_tokenizer(
        os.environ.get("RAG_ENGINE_MODEL_CACHE") or tmp_path, "intfloat/multilingual-e5-base"
    )
    text, table = _commitments()
    label, years = table[3], table[4]
    assert len(tok.encode(f"{label}\n{years}")) > 120 >= len(tok.encode(years))
    options = dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0)
    check = _script("check_filings_eval", monkeypatch)
    (question,) = [
        q
        for q in load_questions(ROOT / "eval" / "filings_v2.jsonl")
        if q.id == "amzn-fy25-leases-not-commenced"
    ]
    doc_id = question.expected_doc_ids[0]
    title = "AMAZON COM INC 10-K for the period ended 2025-12-31, filed 2026-02-06"
    for fallback, held in ((True, True), (False, False)):
        chunks = chunk_markdown(
            text,
            options=dataclasses.replace(options, repeat_year_row_alone=fallback),
            title=title,
            tokenizer=tok,
        )
        assert all(len(tok.encode("passage: " + c.embedded_text)) <= 512 for c in chunks)
        assert check.reachable(question, {doc_id: [c.text for c in chunks]})[0] is held
