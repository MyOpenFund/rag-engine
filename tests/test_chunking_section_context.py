"""The section path in the chunk context (Backlog RAG 8i): ``chunk_markdown(..., section=)``.

company-corpus Markdown has no ``#`` headings, so a v2 filing chunk's context was its title
alone. Under ``section_context`` (named in the version label, ``"v2+section"``) the section the
text is cut from (``"Item 7"``) follows the title: ``"<title> › Item 7 › <headings>"``.
"""

import dataclasses
import importlib.util
import unicodedata

import pytest

from rag_engine.chunking import ChunkingOptions, chunk_markdown

needs_chunknorris = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)

TITLE = "AMAZON COM INC 10-K for the period ended 2023-12-31, filed 2024-02-02"
BODY = " ".join(f"Net sales grew in segment {i} because of higher unit volumes." for i in range(6))
#: Over ``max_chunk_word_count`` (200): ChunkNorris only splits, and puts headings in the context,
#: a text too long for one chunk; a short one is one chunk with its headings in its text.
LONG = " ".join(f"Net sales grew in segment {i} because of higher unit volumes." for i in range(30))


def _sections(*headings: str) -> str:
    """One heading per ``LONG`` body, a sibling ``# Other`` after: each heading gets its chunks."""
    head = "".join(f"{h}\n\n" for h in headings)
    return f"{head}{LONG}\n\n# Other\n\n{LONG}\n"


class WordTokenizer:
    """One token per whitespace word, plus two special tokens."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text.split()) + 2)


def v2s(**changes) -> ChunkingOptions:
    return dataclasses.replace(ChunkingOptions.v2(), section_context=True, version="v2+section", **changes)


def _chunks(text, options, **kwargs):
    kwargs.setdefault("title", TITLE)
    return chunk_markdown(text, options=options, tokenizer=WordTokenizer(), **kwargs)


# --- options ---------------------------------------------------------------------------------------


def test_section_context_defaults_to_off():
    assert ChunkingOptions().section_context is False
    assert ChunkingOptions.v2().section_context is False
    assert ChunkingOptions.v3().section_context is False


@pytest.mark.parametrize("version", ["v2+section", "v2+min_words=0+section", "v2+section+x", "v3+section"])
def test_a_label_naming_section_is_accepted(version):
    base = ChunkingOptions.v3() if version.startswith("v3") else ChunkingOptions.v2()
    options = dataclasses.replace(base, section_context=True, version=version)
    assert options.section_context


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v2+min_words=0", "v2+sections", "v2+nosection"])
def test_section_context_needs_section_in_the_label(version):
    base = ChunkingOptions.v3() if version.startswith("v3") else ChunkingOptions.v2()
    with pytest.raises(ValueError, match="section"):
        dataclasses.replace(base, section_context=True, version=version)


@pytest.mark.parametrize("version", ["v2+section", "v2+min_words=0+section", "v3+section"])
def test_a_label_naming_section_needs_section_context(version):
    base = ChunkingOptions.v3() if version.startswith("v3") else ChunkingOptions.v2()
    with pytest.raises(ValueError, match="section_context"):
        dataclasses.replace(base, version=version)


def test_section_context_needs_the_context_header():
    with pytest.raises(ValueError, match="context_header"):
        dataclasses.replace(
            ChunkingOptions.v2(),
            section_context=True,
            version="v2+section",
            context_header=False,
            context_max_tokens=None,
        )


def test_section_context_must_be_a_bool():
    with pytest.raises(ValueError, match="section_context"):
        dataclasses.replace(ChunkingOptions.v2(), section_context=1, version="v2+section")


def test_v3_section_still_needs_nfkc():
    with pytest.raises(ValueError):
        dataclasses.replace(
            ChunkingOptions.v2(), section_context=True, version="v3+section", unicode_form="NFKD"
        )


# --- context -----------------------------------------------------------------------------------------


@needs_chunknorris
def test_the_section_follows_the_title():
    chunks = _chunks(BODY, v2s(min_chunk_word_count=0), section="Item 7")
    assert chunks and all(c.context == f"{TITLE} › Item 7" for c in chunks)
    assert all(c.embedded_text.startswith(f"{TITLE} › Item 7\n\n") for c in chunks)


@needs_chunknorris
def test_headings_follow_the_section():
    chunk = _chunks(_sections("# Liquidity and Capital Resources"), v2s(), section="Item 7")[0]
    assert chunk.context == f"{TITLE} › Item 7 › Liquidity and Capital Resources"


@needs_chunknorris
@pytest.mark.parametrize("heading", ["Item 7", TITLE])
def test_a_first_heading_equal_to_the_section_or_the_title_is_not_repeated(heading):
    chunks = _chunks(_sections(f"# {heading}"), v2s(), section="Item 7")
    assert chunks[0].context == f"{TITLE} › Item 7"
    assert chunks[-1].context == f"{TITLE} › Item 7 › Other"


@needs_chunknorris
@pytest.mark.parametrize(
    ("title", "section", "expected"),
    [
        (TITLE, "Item 7", f"{TITLE} › Item 7 › Liquidity"),
        (TITLE, None, f"{TITLE} › Liquidity"),
        (None, "Item 7", "Item 7 › Liquidity"),
        (None, None, "Liquidity"),  # the profile's own path, section_context or not
    ],
    ids=["title-and-section", "title-only", "section-only", "neither"],
)
def test_title_and_section_presence(title, section, expected):
    chunk = _chunks(_sections("# Liquidity"), v2s(), title=title, section=section)[0]
    assert chunk.context == expected


@needs_chunknorris
@pytest.mark.parametrize("blank", ["", "   ", None])
def test_a_blank_section_is_no_section(blank):
    options = v2s(min_chunk_word_count=0)
    assert _chunks(BODY, options, section=blank) == _chunks(BODY, options)
    assert _chunks(BODY, options)[0].context == TITLE


@pytest.mark.parametrize("bad", [7, b"Item 7", ["Item 7"]])
def test_a_section_that_is_not_a_string_is_refused(bad):
    with pytest.raises(ValueError, match="section"):
        _chunks(BODY, v2s(), section=bad)


@needs_chunknorris
@pytest.mark.parametrize("profile", ["v1", "v2", "v3"])
def test_without_section_context_the_section_changes_nothing(profile):
    options = {"v1": ChunkingOptions(), "v2": ChunkingOptions.v2(), "v3": ChunkingOptions.v3()}[profile]
    text = _sections("# Liquidity", "## Cash flows")
    assert _chunks(text, options, section="Item 7") == _chunks(text, options)


@needs_chunknorris
def test_truncation_drops_middle_headings_then_cuts_the_last_heading():
    text = _sections("# Part II", "## Results of Operations", "### Net Sales by Segment Detail")
    full = f"{TITLE} › Item 7 › Part II › Results of Operations › Net Sales by Segment Detail"
    count = WordTokenizer().encode
    # Room for the title, the section and two words of the last heading.
    limit = len(count(f"{TITLE} › Item 7 › Net Sales"))
    options = v2s(context_max_tokens=limit)
    chunk = _chunks(text, options, section="Item 7")[0]
    assert len(count(full)) > limit
    assert chunk.context == f"{TITLE} › Item 7 › Net Sales"


@needs_chunknorris
def test_truncation_cuts_title_words_before_dropping_the_section_never_cuts_it():
    count = WordTokenizer().encode
    # No heading: room for the section and three words of the title.
    limit = len(count("AMAZON COM INC › Item 7"))
    options = v2s(min_chunk_word_count=0, context_max_tokens=limit)
    (chunk,) = _chunks(BODY, options, section="Item 7")
    assert chunk.context == "AMAZON COM INC › Item 7"
    # Less room than a one-word title and the section: the section goes whole, and the context is
    # the one plain v2 gives, from the uncut title.
    limit = len(count("AMAZON › Item"))
    options = v2s(min_chunk_word_count=0, context_max_tokens=limit)
    (chunk,) = _chunks(BODY, options, section="Item 7")
    (plain,) = _chunks(
        BODY, dataclasses.replace(ChunkingOptions.v2(), min_chunk_word_count=0, context_max_tokens=limit)
    )
    assert "Item" not in chunk.context
    assert chunk.context == plain.context == "AMAZON COM INC"


@needs_chunknorris
def test_a_section_longer_than_the_bound_gives_the_plain_v2_context():
    section = "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations"
    for text in (BODY, _sections("# Liquidity")):
        options = v2s(context_max_tokens=10)
        plain = dataclasses.replace(ChunkingOptions.v2(), context_max_tokens=10)
        got = [c.context for c in _chunks(text, options, section=section)]
        assert got == [c.context for c in _chunks(text, plain)]
        assert all("Item" not in c for c in got)


@needs_chunknorris
def test_truncation_without_a_title():
    count = WordTokenizer().encode
    text = _sections("# Part II", "## Net Sales by Segment Detail")
    limit = len(count("Item 7 › Net Sales"))
    chunk = _chunks(text, v2s(context_max_tokens=limit), title=None, section="Item 7")[0]
    assert chunk.context == "Item 7 › Net Sales"
    # The section alone over the bound, nothing else: no context rather than a cut "Item".
    (chunk,) = _chunks(
        BODY, v2s(min_chunk_word_count=0, context_max_tokens=3), title=None, section="Item 7 b"
    )
    assert chunk.context is None


@needs_chunknorris
def test_whitespace_inside_the_section_name_is_one_space():
    (chunk,) = _chunks(BODY, v2s(min_chunk_word_count=0), section="  Item\n7 \t ")
    assert chunk.context == f"{TITLE} › Item 7"


@needs_chunknorris
def test_every_capped_chunk_fits_with_the_longer_context():
    long_body = " ".join([BODY] * 20)
    options = v2s(min_chunk_word_count=0, max_chunk_token_count=80, context_max_tokens=30, overlap_tokens=8)
    chunks = _chunks(f"# Results\n\n{long_body}\n", options, section="Item 7. Management's Discussion")
    assert len(chunks) > 2
    for chunk in chunks:
        assert len(WordTokenizer().encode(chunk.embedded_text)) <= 80
        assert "Item 7" in chunk.context


@needs_chunknorris
def test_the_section_is_put_in_nfkc_under_a_v3_label():
    options = dataclasses.replace(
        ChunkingOptions.v3(), section_context=True, version="v3+section", min_chunk_word_count=0
    )
    section = unicodedata.normalize("NFD", "제7항 Résultats")
    text = _sections(f"# {unicodedata.normalize('NFC', '제7항 Résultats')}")
    chunk = _chunks(text, options, title="보고서", section=section)[0]
    assert chunk.context == unicodedata.normalize("NFC", "보고서 › 제7항 Résultats")


@needs_chunknorris
def test_the_coverage_check_ignores_the_context():
    from rag_engine.coverage import missing_lines

    chunks = _chunks(BODY, v2s(), section="Item 7")
    assert missing_lines(BODY, chunks) == []
    assert all("Item 7" not in c.text for c in chunks)
