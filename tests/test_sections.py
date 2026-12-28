"""``section_points``: the points of one filing, section by section, behind the coverage gate.

Offline: a fake word tokenizer, ``FakeEmbedder`` and a fake sparse encoder.
"""

import datetime
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import models

from rag_engine import sections as sections_module
from rag_engine.chunking import Chunk, ChunkingOptions
from rag_engine.coverage import CoverageError
from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.schema import RESERVED_KEYS, point_id
from rag_engine.sections import SECTION_KINDS, Section, SectionPoints, section_points

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)

SPEC = ModelSpec(name="fake", dim=8, passage_prefix="passage: ", query_prefix="query: ")
DOC_ID = "contoso-10k-2025"
TITLE = "Contoso Corporation Annual Report on Form 10-K"
METADATA = {"corpus": "company", "doc_type": "10-K", "date": "2025-07-30", "year": 2025}
WHEN = "2026-12-02T10:00:00"

# Each section is long enough for ChunkNorris to keep its chunk (min_chunk_word_count=15).
FRONT = (
    "# Contoso Corporation\n\nAnnual report on Form 10-K for the fiscal year ended June 30, 2025, "
    "filed with the Securities and Exchange Commission by the registrant.\n\n"
)
ITEM1 = (
    "# Item 1. Business\n\nContoso builds cloud software for small businesses in North America, "
    "Europe and Asia, and sells it by subscription through partners.\n\n"
)
ITEM7 = (
    "# Item 7. Management's Discussion and Analysis\n\n"
    "Revenue grew 12 % in fiscal year 2025, driven by cloud services and by the new analytics suite.\n\n"
    "Operating expenses rose 4 %.\n\n"
)
EX31 = (
    "# EX-31 Certification\n\nI, Jane Doe, certify that I have reviewed this annual report on Form 10-K "
    "of Contoso Corporation and that it contains no untrue statement.\n"
)
MARKDOWN = FRONT + ITEM1 + ITEM7 + EX31


def _tile(*parts):
    """Sections tiling ``"".join(text for _, _, text in parts)``."""
    out, start = [], 0
    for name, kind, text in parts:
        out.append(Section(name=name, kind=kind, start=start, end=start + len(text)))
        start += len(text)
    return out


SECTIONS = _tile(
    ("front", "other", FRONT),
    ("Item 1", "item", ITEM1),
    ("Item 7", "item", ITEM7),
    ("EX-31", "exhibit", EX31),
)


class FakeTokenizer:
    """One token per whitespace word, plus two special tokens."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text.split()) + 2)


class FakeSparse:
    """A sparse encoder that records what it was given."""

    def __init__(self):
        self.calls: list[str] = []

    def encode_passages(self, texts):
        self.calls.extend(texts)
        return [models.SparseVector(indices=[len(text)], values=[1.0]) for text in texts]

    def encode_queries(self, texts):  # pragma: no cover - not used here
        return [models.SparseVector(indices=[0], values=[1.0]) for _ in texts]


def _run(markdown=MARKDOWN, sections=SECTIONS, *, embedder=None, sparse="fake", metadata=METADATA, **kwargs):
    embedder = embedder if embedder is not None else FakeEmbedder(SPEC)
    sparse = FakeSparse() if sparse == "fake" else sparse
    kwargs.setdefault("ingestion_date", WHEN)
    kwargs.setdefault("options", ChunkingOptions.v2())
    return section_points(
        markdown,
        sections,
        DOC_ID,
        metadata,
        title=TITLE,
        filename="contoso-10k-2025.md",
        embedder=embedder,
        sparse=sparse,
        tokenizer=FakeTokenizer(),
        **kwargs,
    )


def test_points_carry_section_and_context():
    result = _run()
    assert isinstance(result, SectionPoints)
    assert [p["section"] for p in result.payloads] == ["front", "Item 1", "Item 7", "EX-31"]
    assert [p["section_kind"] for p in result.payloads] == ["other", "item", "item", "exhibit"]
    item7 = result.payloads[2]
    assert item7["context"] == TITLE  # the section's own heading opens its text
    assert item7["text"].startswith("# Item 7. Management's Discussion and Analysis")
    assert "Revenue grew 12 %" in item7["text"]
    assert item7["doc_id"] == DOC_ID and item7["filename"] == "contoso-10k-2025.md"
    assert item7["ingestion_date"] == WHEN and item7["corpus"] == "company"
    assert "page" not in item7
    assert item7["date_start"] == "2025-07-30T00:00:00Z"
    assert [p["chunk_number"] for p in result.payloads] == [0, 1, 2, 3]


def test_ids_stable_across_runs():
    first, second = _run(), _run()
    assert first.ids == second.ids
    assert first.ids == [point_id(DOC_ID, 0, n) for n in range(len(first.payloads))]
    assert np.array_equal(first.dense, second.dense)
    assert first.dense.dtype == np.float32 and first.dense.shape == (4, SPEC.dim)


def test_skipped_section_not_embedded():
    embedder, sparse = FakeEmbedder(SPEC), FakeSparse()
    result = _run(embedder=embedder, sparse=sparse, skip_section=lambda s: s.name == "EX-31")
    assert not any("Jane Doe" in text for text in embedder.calls)
    assert not any("Jane Doe" in text for text in sparse.calls)
    assert [p["section"] for p in result.payloads] == ["front", "Item 1", "Item 7"]
    assert result.coverage["skipped_sections"] == ["EX-31"]


def test_coverage_failure_raises_before_embedding(monkeypatch):
    real = sections_module.chunk_markdown

    def lossy(text, **kwargs):
        chunks = real(text, **kwargs)
        return [Chunk(c.text.replace("Operating expenses rose 4 %.", ""), c.page, c.context) for c in chunks]

    monkeypatch.setattr(sections_module, "chunk_markdown", lossy)
    embedder, sparse = FakeEmbedder(SPEC), FakeSparse()
    with pytest.raises(CoverageError) as raised:
        _run(embedder=embedder, sparse=sparse)
    assert raised.value.section == "Item 7" and raised.value.doc_id == DOC_ID
    assert raised.value.missing == ["Operating expenses rose 4 %."]
    item7 = SECTIONS[2]
    assert (raised.value.start, raised.value.end) == (item7.start, item7.end)
    assert f"characters {item7.start}-{item7.end}" in str(raised.value)
    assert embedder.calls == [] and sparse.calls == []


def test_max_missing_lines_tolerates_that_many(monkeypatch):
    real = sections_module.chunk_markdown

    def lossy(text, **kwargs):
        return [
            Chunk(c.text.replace("Operating expenses rose 4 %.", ""), c.page, c.context)
            for c in real(text, **kwargs)
        ]

    monkeypatch.setattr(sections_module, "chunk_markdown", lossy)
    result = _run(max_missing_lines=1)
    assert result.coverage["missing"] == 1


def test_digit_lines_are_checked_unless_turned_off(monkeypatch):
    real = sections_module.chunk_markdown

    def drops_digit_lines(text, **kwargs):
        return [
            Chunk("\n".join(x for x in c.text.splitlines() if not x.strip().isdigit()), c.page, c.context)
            for c in real(text, **kwargs)
        ]

    monkeypatch.setattr(sections_module, "chunk_markdown", drops_digit_lines)
    item7 = ITEM7 + "2024\n\n"  # a line of digits only
    markdown = FRONT + ITEM1 + item7 + EX31
    sections = _tile(
        ("front", "other", FRONT),
        ("Item 1", "item", ITEM1),
        ("Item 7", "item", item7),
        ("EX-31", "exhibit", EX31),
    )
    with pytest.raises(CoverageError) as raised:
        _run(markdown, sections, options=PRODUCTION)
    assert raised.value.missing == ["2024"]
    assert _run(markdown, sections, options=PRODUCTION, check_digit_lines=False).coverage["missing"] == 0


@pytest.mark.parametrize("bad", [1, None, "yes"])
def test_check_digit_lines_is_checked(bad):
    with pytest.raises(TypeError, match="check_digit_lines"):
        _run(check_digit_lines=bad)


def test_metadata_cannot_set_section():
    assert {"section", "section_kind", "context"} <= set(RESERVED_KEYS)
    embedder = FakeEmbedder(SPEC)
    with pytest.raises(ValueError, match="section"):
        _run(embedder=embedder, metadata={**METADATA, "section": "Item 7"})
    with pytest.raises(ValueError, match="section_kind"):
        _run(metadata={**METADATA, "section_kind": "item"})
    assert embedder.calls == []


def test_dense_and_sparse_come_from_the_embedded_text():
    embedder, sparse = FakeEmbedder(SPEC), FakeSparse()
    result = _run(embedder=embedder, sparse=sparse)
    expected = [f"{p['context']}\n\n{p['text']}" for p in result.payloads]
    assert sparse.calls == expected
    assert embedder.calls == ["passage: " + text for text in expected]
    assert len(result.sparse) == len(result.ids)
    assert any("Item 7. Management's Discussion" in text for text in sparse.calls)


def test_dense_only_without_sparse_encoder():
    result = _run(sparse=None)
    assert result.sparse == [] and len(result.ids) == 4


def test_coverage_report():
    result = _run()
    assert result.coverage == {
        "lines": 9,
        "missing": 0,
        "chunks": 4,
        "skipped_sections": [],
        "empty_sections": [],
    }


def test_blank_section_is_reported_not_a_failure():
    blank = "\n\n   \n"
    sections = _tile(("Item 1", "item", ITEM1), ("Item 1A", "item", blank), ("Item 7", "item", ITEM7))
    result = _run(ITEM1 + blank + ITEM7, sections)
    assert result.coverage["empty_sections"] == ["Item 1A"]
    assert [p["section"] for p in result.payloads] == ["Item 1", "Item 7"]


def test_sections_are_taken_in_document_order():
    result = _run(sections=list(reversed(SECTIONS)))
    assert [p["section"] for p in result.payloads] == ["front", "Item 1", "Item 7", "EX-31"]


@pytest.mark.parametrize(
    "sections",
    [
        [],
        SECTIONS[1:],  # does not start at 0
        SECTIONS[:-1],  # does not reach the end
        [SECTIONS[0], SECTIONS[2], SECTIONS[3]],  # a gap
        [*SECTIONS, Section("dup", "item", SECTIONS[2].start, SECTIONS[2].end)],  # an overlap
        [SECTIONS[0], Section("bad", "item", SECTIONS[1].start, SECTIONS[1].start - 1), *SECTIONS[1:]],
    ],
    ids=["none", "late-start", "short", "gap", "overlap", "reversed"],
)
def test_sections_must_tile_the_markdown(sections):
    embedder = FakeEmbedder(SPEC)
    with pytest.raises(ValueError, match=DOC_ID):
        _run(sections=sections, embedder=embedder)
    assert embedder.calls == []


def test_ingestion_date_defaults_to_now_once():
    result = _run(ingestion_date=None)
    dates = {p["ingestion_date"] for p in result.payloads}
    assert len(dates) == 1
    assert isinstance(datetime.datetime.fromisoformat(dates.pop()), datetime.datetime)


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_max_missing_lines_is_checked(bad):
    with pytest.raises(ValueError, match="max_missing_lines"):
        _run(max_missing_lines=bad)


def test_sections_must_be_section_objects_with_integer_offsets():
    with pytest.raises(TypeError, match=DOC_ID):
        _run(sections=[(s.name, s.kind, s.start, s.end) for s in SECTIONS])
    with pytest.raises(TypeError, match="non-integer offsets"):
        _run(sections=[Section("all", "other", 0, float(len(MARKDOWN)))])


ITEM4 = "Item 4. Mine Safety Disclosures — Not applicable.\n\n"
WITH_ITEM4 = _tile(("Item 1", "item", ITEM1), ("Item 4", "item", ITEM4), ("Item 7", "item", ITEM7))
PRODUCTION = replace(ChunkingOptions.v2(), min_chunk_word_count=0)  # what the orchestrator passes


def test_production_profile_keeps_a_one_line_section():
    result = _run(ITEM1 + ITEM4 + ITEM7, WITH_ITEM4, options=PRODUCTION)
    item4 = [p for p in result.payloads if p["section"] == "Item 4"]
    assert len(item4) == 1 and "Not applicable" in item4[0]["text"]
    assert result.coverage["missing"] == 0
    assert [p["section"] for p in result.payloads] == ["Item 1", "Item 4", "Item 7"]


def test_plain_v2_refuses_a_one_line_section():
    """Why the production profile exists: v2 drops chunks under 15 words, and the gate refuses."""
    embedder = FakeEmbedder(SPEC)
    with pytest.raises(CoverageError) as raised:
        _run(ITEM1 + ITEM4 + ITEM7, WITH_ITEM4, embedder=embedder)
    assert raised.value.section == "Item 4" and embedder.calls == []


def test_section_kinds():
    assert SECTION_KINDS == ("item", "exhibit", "other")


@pytest.mark.parametrize(
    ("section", "match"),
    [
        (Section("Item 1", "part", 0, len(MARKDOWN)), "kind"),
        (Section("  ", "item", 0, len(MARKDOWN)), "name"),
        (Section(None, "item", 0, len(MARKDOWN)), "name"),
    ],
)
def test_section_name_and_kind_are_checked(section, match):
    with pytest.raises(ValueError, match=match) as raised:
        _run(sections=[section])
    assert DOC_ID in str(raised.value)


def test_zero_length_sections_at_a_shared_offset_in_any_order():
    split = SECTIONS[1].start
    marker = Section("Item 1A", "item", split, split)
    forward = [SECTIONS[0], marker, *SECTIONS[1:]]
    backward = [SECTIONS[1], marker, SECTIONS[0], *SECTIONS[2:]]
    for given in (forward, backward):
        result = _run(sections=given)
        assert result.coverage["empty_sections"] == ["Item 1A"]
        assert [p["section"] for p in result.payloads] == ["front", "Item 1", "Item 7", "EX-31"]


def test_section_without_any_chunk_is_reported_empty():
    rule = "---\n\n***\n\n"  # not blank, but no line a chunk must hold (rules only)
    sections = _tile(("Item 1", "item", ITEM1), ("Part II", "other", rule), ("Item 7", "item", ITEM7))
    result = _run(ITEM1 + rule + ITEM7, sections)
    assert result.coverage["empty_sections"] == ["Part II"]
    assert [p["section"] for p in result.payloads] == ["Item 1", "Item 7"]


def test_a_tolerated_section_that_lost_every_line_is_not_reported_empty(monkeypatch):
    """``empty_sections`` names the sections with nothing to hold, not those that lost it all."""
    real = sections_module.chunk_markdown

    def lossy(text, **kwargs):
        chunks = real(text, **kwargs)
        return [] if text == ITEM4 else chunks

    monkeypatch.setattr(sections_module, "chunk_markdown", lossy)
    result = _run(ITEM1 + ITEM4 + ITEM7, WITH_ITEM4, options=PRODUCTION, max_missing_lines=1)
    assert result.coverage["missing"] == 1
    assert result.coverage["empty_sections"] == []
    assert "Item 4" not in {p["section"] for p in result.payloads}


def test_sections_use_the_public_coverage_helpers():
    """No private name of ``rag_engine.coverage`` is imported elsewhere."""
    import ast

    for path in (Path(sections_module.__file__).parent).glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module in ("coverage", "rag_engine.coverage"):
                assert all(not alias.name.startswith("_") for alias in node.names), path.name


def test_a_filing_without_any_chunk_calls_no_encoder_and_has_a_2d_dense():
    class NoCall(FakeEmbedder):
        def encode_passage(self, texts):
            raise AssertionError("encode_passage called for zero chunks")

    class NoSparse(FakeSparse):
        def encode_passages(self, texts):
            raise AssertionError("encode_passages called for zero chunks")

    rule = "---\n\n***\n"
    result = _run(rule, _tile(("Other", "other", rule)), embedder=NoCall(SPEC), sparse=NoSparse())
    assert result.ids == [] and result.sparse == [] and result.payloads == []
    assert result.dense.shape == (0, SPEC.dim) and result.dense.dtype == np.float32
    assert result.coverage["empty_sections"] == ["Other"]


# ---------------------------------------------------------------------------
# Per-section source document: source_url is the source document of the section
# ---------------------------------------------------------------------------
PRIMARY = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/contoso-10k_2025.htm"
INDEX = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/0000000001-25-000001-index.htm"
EXHIBIT = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/ex31.htm"
LINKED = {**METADATA, "document_url": PRIMARY, "source_url": INDEX, "language": "en"}


def _with_url(sections, name, url):
    return [replace(section, url=url) if section.name == name else section for section in sections]


def test_section_url_defaults_to_none_and_positional_construction_still_works():
    section = Section("Item 1", "item", 0, 10)
    assert section.url is None
    assert Section("EX-31", "exhibit", 0, 10, EXHIBIT).url == EXHIBIT


def test_an_exhibit_with_its_own_url_carries_it_as_source_url():
    result = _run(sections=_with_url(SECTIONS, "EX-31", EXHIBIT), metadata=LINKED)
    by_section = {payload["section"]: payload for payload in result.payloads}
    assert by_section["EX-31"]["source_url"] == EXHIBIT
    for name in ("front", "Item 1", "Item 7"):
        assert by_section[name]["source_url"] == INDEX  # the row's url
    # document_url stays the filing's primary document on every point
    assert {payload["document_url"] for payload in result.payloads} == {PRIMARY}


def test_the_section_url_keeps_the_position_of_the_metadata_key():
    result = _run(sections=_with_url(SECTIONS, "EX-31", EXHIBIT), metadata=LINKED)
    plain = _run(metadata=LINKED)
    assert list(result.payloads[3]) == list(plain.payloads[3])


def test_without_section_urls_the_payloads_are_unchanged():
    explicit_none = [replace(section, url=None) for section in SECTIONS]
    assert _run(sections=explicit_none, metadata=LINKED).payloads == _run(metadata=LINKED).payloads


def test_a_section_url_is_written_when_the_metadata_has_no_source_url():
    result = _run(sections=_with_url(SECTIONS, "EX-31", EXHIBIT))
    assert result.payloads[3]["source_url"] == EXHIBIT
    assert all("source_url" not in payload for payload in result.payloads[:3])


@pytest.mark.parametrize("url", ["", "   ", 7, b"https://x"])
def test_a_section_url_must_be_a_non_blank_string(url):
    with pytest.raises(ValueError, match="url") as raised:
        _run(sections=_with_url(SECTIONS, "EX-31", url), metadata=LINKED)
    assert DOC_ID in str(raised.value) and "EX-31" in str(raised.value)


def test_a_skipped_section_url_is_still_checked():
    with pytest.raises(ValueError, match="url"):
        _run(sections=_with_url(SECTIONS, "EX-31", ""), skip_section=lambda s: s.kind == "exhibit")


# --- headings that are paragraphs ----------------------------------------------------------------

PRODUCTION = replace(ChunkingOptions.v2(), min_chunk_word_count=0)
CUT = "(b) " + " ".join(f"cut{n}" for n in range(150))  # over context_max_tokens
DROPPED = "(c) " + " ".join(f"dropped{n}" for n in range(260))  # over max_chunk_word_count, no body
SETEXT = " ".join(f"under{n}" for n in range(150))


def _bylaws(heading):
    body = " ".join(f"body{n}" for n in range(220))
    return f"## Bylaws\n\nOpening words.\n\n{heading}\n\n{body}\n\n## End\n\nClosing words.\n"


@pytest.mark.parametrize(
    ("markdown", "long"),
    [
        (_bylaws("### " + CUT), CUT),
        (f"## Bylaws\n\nOpening words.\n\n### {DROPPED}\n\n### (d) Next\n\nText.\n", DROPPED),
        (_bylaws(SETEXT + "\n---"), SETEXT),
    ],
    ids=["cut at context_max_tokens", "dropped by ChunkNorris", "underlined by a page break"],
)
def test_a_paragraph_marked_as_a_heading_is_kept_whole(markdown, long):
    sections = _tile(("EX-3", "exhibit", markdown))
    with pytest.raises(CoverageError):
        _run(markdown, sections, options=PRODUCTION, demote_lost_headings=False)
    result = _run(markdown, sections, options=PRODUCTION)
    assert result.coverage["demoted_sections"] == ["EX-3"] and result.coverage["missing"] == 0
    held = {w for p in result.payloads for w in p["text"].split()}
    assert set(long.split()) <= held


def test_only_the_lost_heading_is_demoted():
    markdown = _bylaws("### " + CUT)
    out = sections_module._demote_headings(markdown, ["### " + CUT])
    assert out == markdown.replace("### (b)", "(b)")
    assert sections_module._demote_headings(markdown, ["no such line"]) == markdown


def test_a_filing_that_loses_nothing_is_the_same_with_and_without_demotion():
    on, off = _run(options=PRODUCTION), _run(options=PRODUCTION, demote_lost_headings=False)
    assert on.ids == off.ids and on.payloads == off.payloads and on.coverage == off.coverage
    assert "demoted_sections" not in on.coverage


def test_demote_lost_headings_is_checked():
    with pytest.raises(TypeError, match="demote_lost_headings"):
        _run(demote_lost_headings="yes")


def test_a_loss_within_max_missing_lines_does_not_demote():
    markdown = _bylaws("### " + CUT)
    result = _run(markdown, _tile(("EX-3", "exhibit", markdown)), options=PRODUCTION, max_missing_lines=1)
    assert result.coverage["missing"] == 1 and "demoted_sections" not in result.coverage


# --- the section path in the context (Backlog RAG 8i) ---------------------------------------------


def _v2s(**changes):
    return replace(ChunkingOptions.v2(), **{"section_context": True, "version": "v2+section", **changes})


@pytest.mark.parametrize(
    "options",
    [_v2s(), _v2s(min_chunk_word_count=0, version="v2+min_words=0+section")],
    ids=["v2+section", "v2+min_words=0+section"],
)
def test_section_context_puts_the_section_name_after_the_title(options):
    result = _run(options=options)
    names = [p["section"] for p in result.payloads]
    assert names == ["front", "Item 1", "Item 7", "EX-31"]
    for payload in result.payloads:
        assert payload["context"] == f"{TITLE} › {payload['section']}"
    assert result.sparse  # computed from embedded_text, which holds the section


def test_without_section_context_the_points_are_unchanged():
    assert _run().payloads == _run(options=ChunkingOptions.v2()).payloads
    assert all(p["context"] == TITLE for p in _run().payloads)


def test_a_demoted_section_keeps_its_section_context():
    # A paragraph the converter marked as a heading, too long for a context: demoted and rechunked.
    long_heading = "# " + " ".join(f"word{i}" for i in range(260))
    body = " ".join(f"Revenue line {i} rose with the cloud business." for i in range(40))
    markdown = f"{long_heading}\n\n{body}\n"
    sections = _tile(("Item 7", "item", markdown))
    result = _run(markdown, sections, options=_v2s(), demote_lost_headings=True)
    assert result.payloads
    assert all(p["context"].startswith(f"{TITLE} › Item 7") for p in result.payloads)
