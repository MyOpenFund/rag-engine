"""Fractions and superscripts: kept in the text of the chunks, written out for everything else.

ChunkNorris puts every line in Unicode NFKD, which writes ``4¼`` as ``41⁄4`` and ``10²`` as ``102``.
The text of a chunk keeps these characters; where a document is cut and what is embedded must not
depend on it. The same document typed in NFKD has none of them: its chunks are the reference.
"""

import importlib.util
import random
import unicodedata
from dataclasses import replace
from types import SimpleNamespace

import pytest

from rag_engine import chunking
from rag_engine.chunking import Chunk, ChunkingOptions, chunk_file, chunk_markdown
from rag_engine.coverage import missing_lines

needs_ingest = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)

#: FOMC minutes of 13-14 December 2022, the sentence of the decision.
FOMC = (
    "In support of these goals, the Committee decided to raise the target range for the federal funds "
    "rate to 4¼ to 4½ percent."
)
#: Superscripts glued to a number, and an accent, which stays in NFKD.
NOTES = "Net sales were $75.5 billion¹ in 2023², the plant of Orléans covers 10² km² and lost 10⁻³ of it."


def nfkd(text: str) -> str:
    return unicodedata.normalize("NFKD", text)


class SymbolTokenizer:
    """One token per character that is not a space: ``41⁄4`` counts more than ``4¼``."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len("".join(text.split())) + 2)


def test_the_embedded_text_is_written_out():
    assert Chunk("up to 4¼ percent", None).embedded_text == "up to 41⁄4 percent"
    assert Chunk("10² km²", None, "Note › 2½%").embedded_text == "Note › 21⁄2%\n\n102 km2"
    assert Chunk("Orléans, 4 1/4", None).embedded_text == "Orléans, 4 1/4"  # nothing else is touched


@needs_ingest
def test_markdown_keeps_fractions_and_superscripts():
    (chunk,) = chunk_markdown(f"{FOMC}\n\n{NOTES}")
    assert chunk.text == f"{FOMC}\n\n{NOTES}".replace("é", nfkd("é"))
    assert "41⁄4 to 41⁄2 percent" in chunk.embedded_text
    assert missing_lines(f"{FOMC}\n\n{NOTES}", [chunk]) == []


@needs_ingest
def test_pdf_keeps_fractions_and_superscripts(tmp_path):
    import pymupdf

    document = pymupdf.open()
    text = f"{FOMC} {NOTES}".replace("10⁻³", "10³")  # the built-in font has Latin-1 only
    document.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 300), text, fontsize=11)
    document.save(tmp_path / "minutes.pdf")
    (chunk,) = chunk_file(tmp_path / "minutes.pdf", ocr="never")
    assert " ".join(chunk.text.split()) == text.replace("é", nfkd("é"))
    assert chunk.page == 0


@needs_ingest
def test_v2_keeps_them_in_the_context_and_in_every_piece_of_a_table():
    rows = [f"| Notes due {year} | 4½% | {year}¹ |" for year in range(2025, 2065)]
    text = "\n".join(["# 4½% Senior Notes", "", "| Notes | Rate | Due |", "|---|---|---|", *rows])
    chunks = chunk_markdown(text, options=ChunkingOptions.v2(), title="Filing", tokenizer=SymbolTokenizer())
    assert len(chunks) > 1
    assert {chunk.context for chunk in chunks} == {"Filing › 4½% Senior Notes"}
    assert [line for chunk in chunks for line in chunk.text.splitlines() if "due" in line] == rows


@needs_ingest
def test_the_cut_counts_the_words_of_the_written_out_text():
    # "41⁄4" is two words for ChunkNorris and "4¼" one: 27 paragraphs hold 432 or 378 of them,
    # over or under the maximum of 400.
    text = "\n\n".join(["The range rose to 4¼ to 4½ percent and members agreed on it again."] * 27)
    chunks = chunk_markdown(text)
    assert len(chunks) == len(chunk_markdown(nfkd(text))) == 2
    assert sum(chunk.text.count("4¼ to 4½") for chunk in chunks) == 27


WORDS = (
    "rate", "percent", "net", "of", "2024", "2023", "1,234", "$75.5", "Orléans", "4¼", "4½", "¼", "2½%",
    "3⅛-", "10²", "km²", "2023³", "billion¹", "10⁻³", "2ⁿ", "20²⁴", "Total¹", "FY2⁴", "¼\u0336",
)  # fmt: skip
CELLS = ("", " ", "2024", "June 3¹, 2024", "20²⁴", "Total", "Total¹", "4½%", "(In millions)")


def _document(rng: random.Random) -> str:
    """Headings, paragraphs around the sizes the chunker counts to, lists and tables."""

    def words(count: int) -> str:
        return " ".join(rng.choice(WORDS) for _ in range(count))

    parts = []
    for _ in range(rng.randint(1, 10)):
        kind = rng.choice(["heading", "text", "text", "list", "table"])
        if kind == "heading":
            parts.append("#" * rng.randint(1, 4) + " " + words(rng.randint(1, 8)))
        elif kind == "text":
            parts.append(words(rng.choice([8, 12, 15, 60, 200, 380])))
        elif kind == "list":
            parts.append("\n".join("- " + words(rng.randint(1, 12)) for _ in range(rng.randint(1, 20))))
        else:
            columns = rng.randint(1, 3)
            rows = [[rng.choice(CELLS) for _ in range(columns)] for _ in range(rng.randint(1, 40))]
            table = [[""] * columns, ["---"] * columns, *rows]
            parts.append("\n".join("|" + "|".join(row) + "|" for row in table))
    return "\n\n".join(parts)


V2 = ChunkingOptions.v2()
PROFILES = {
    "v1": ChunkingOptions(),
    "v2": V2,
    "v2 with small caps": replace(
        V2, max_chunk_token_count=120, context_max_tokens=40, overlap_tokens=12, repeat_head_max_tokens=30
    ),
}


@needs_ingest
@pytest.mark.parametrize("profile", PROFILES)
def test_the_cut_and_the_embedded_text_do_not_depend_on_them(profile):
    """So a collection may hold documents ingested before and after ``text`` kept them."""
    options = PROFILES[profile]
    rng = random.Random(20261221)
    kept = 0
    for number in range(60):
        text = _document(rng)
        chunks, reference = (
            chunk_markdown(source, options=options, title="Report 2023", tokenizer=SymbolTokenizer())
            for source in (text, nfkd(text))
        )
        assert [c.embedded_text for c in chunks] == [c.embedded_text for c in reference], number
        assert [c.embedded_text for c in reference] == [
            c.text if c.context is None else f"{c.context}\n\n{c.text}" for c in reference
        ]
        kept += sum(c.text != r.text for c, r in zip(chunks, reference))
    assert kept > 60


@needs_ingest
def test_other_users_of_the_library_see_its_own_text():
    from chunknorris.core.components import MarkdownLine

    chunk_markdown(FOMC)
    init = MarkdownLine.__init__
    chunk_markdown(FOMC)
    assert MarkdownLine.__init__ is init  # patched once
    assert MarkdownLine(text=" 4¼ é ", line_idx=0).text == nfkd("4¼ é")


def _line_class(form: str):
    """A ``MarkdownLine`` of a library that puts its lines in ``form``, patched as the real one."""

    class Line:
        def __init__(self, text):
            self.text = unicodedata.normalize(form, text.strip())

    chunking._patch_markdown_line(Line)
    return Line


def test_a_line_the_library_changed_later_keeps_the_change():
    line_class = _line_class("NFKD")
    heading, changed, untouched = (line_class(text) for text in ("# 4½%", "| 4¼ percent |", "up to 4¼"))
    changed.text = changed.text.strip("| ")
    chunk = SimpleNamespace(headers=[heading], content=[changed, untouched])
    for _ in range(2):  # a line may be in several chunks
        chunking._put_kept_text_back(chunk)
        assert [line.text for line in (heading, changed, untouched)] == ["# 4½%", "41⁄4 percent", "up to 4¼"]


def test_a_library_with_another_normalisation_keeps_its_own_text():
    line = _line_class("NFKC")("Orléans, 4¼ percent")
    assert vars(line) == {"text": "Orléans, 41⁄4 percent"}  # nothing is remembered beside it
    chunking._put_kept_text_back(SimpleNamespace(headers=None, content=[line]))
    assert line.text == "Orléans, 41⁄4 percent"
