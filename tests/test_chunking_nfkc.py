"""The v3 profile: chunk text composed (NFC on ChunkNorris's NFKD, so NFKC) for Korean and others.

ChunkNorris writes every line in NFKD. The e5 tokenizer does not compose: NFKD Korean is cut into
single jamo (23 tokens for ``삼성전자 영업이익``, 4 in NFC). v1 and v2 keep NFKD (existing
collections); v3 composes.
"""

import dataclasses
import importlib.util
import unicodedata

import pytest

from rag_engine.chunking import UNICODE_FORMS, ChunkingOptions, chunk_markdown

needs_chunknorris = pytest.mark.skipif(
    importlib.util.find_spec("chunknorris") is None, reason="needs the ingest extra"
)

KOREAN = "삼성전자 영업이익 증가 보고서 본문 문장 입니다 하나 둘 셋 넷 다섯 여섯 일곱 여덟 아홉 열"
VIETNAMESE = "Hà Nội báo cáo tài chính năm nay tăng trưởng mạnh trong các ngành sản xuất và dịch vụ"
JAPANESE = "デフレ脱却 ガス 料金 の 見通し に ついて 日本 銀行 は 説明 した 今年 も 物価 は 上昇 する"
TEXTS = {"korean": KOREAN, "vietnamese": VIETNAMESE, "japanese": JAPANESE}


class FakeTokenizer:
    """One token per character that is not a space, plus two special tokens: NFKD Hangul counts more."""

    def encode(self, text: str) -> list[int]:
        return [0] * (len(text.replace(" ", "").replace("\n", "")) + 2)


def _options(profile: str) -> ChunkingOptions:
    base = {"v1": ChunkingOptions(), "v2": ChunkingOptions.v2(), "v3": ChunkingOptions.v3()}[profile]
    return dataclasses.replace(base, min_chunk_word_count=0)


def _chunks(text: str, profile: str, **changes):
    options = dataclasses.replace(_options(profile), **changes)
    return chunk_markdown(
        f"# 제목 Tiêu đề\n\n{text}\n", options=options, title="Doc", tokenizer=FakeTokenizer()
    )


def test_v3_is_v2_with_composed_text():
    v2, v3 = ChunkingOptions.v2(), ChunkingOptions.v3()
    assert UNICODE_FORMS == ("NFKD", "NFKC")
    assert (v2.unicode_form, v3.unicode_form, v3.version) == ("NFKD", "NFKC", "v3")
    assert dataclasses.replace(v3, unicode_form="NFKD", version="v2") == v2
    assert ChunkingOptions().unicode_form == "NFKD"


@pytest.mark.parametrize("form", ["NFC", "NFD", "nfkc", "", None, 1])
def test_an_unknown_unicode_form_is_refused(form):
    with pytest.raises(ValueError, match="unicode_form"):
        dataclasses.replace(ChunkingOptions.v3(), unicode_form=form)


V2_FIELDS = {k: v for k, v in dataclasses.asdict(ChunkingOptions.v2()).items() if k != "version"}


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: ChunkingOptions(unicode_form="NFKC"), "v3"),
        (lambda: dataclasses.replace(ChunkingOptions.v2(), unicode_form="NFKC"), "v3"),
        (lambda: dataclasses.replace(ChunkingOptions.v3(), unicode_form="NFKD"), 'version "v3"'),
        (lambda: ChunkingOptions(**{**V2_FIELDS, "unicode_form": "NFKC", "version": "v4"}), "v3"),
        (lambda: ChunkingOptions(**{**V2_FIELDS, "unicode_form": "NFKC", "version": "v3 "}), "v3"),
        (lambda: ChunkingOptions(**{**V2_FIELDS, "unicode_form": "NFKC", "version": "V3"}), "v3"),
        (lambda: ChunkingOptions(version="v3", unicode_form="NFKC"), 'version "v3"'),
        (
            lambda: dataclasses.replace(ChunkingOptions.v3(), context_header=False, context_max_tokens=None),
            'version "v3"',
        ),
    ],
    ids=["v1-nfkc", "v2-nfkc", "v3-nfkd", "v4-nfkc", "padded-v3", "upper-v3", "v3-v1-cut", "v3-no-context"],
)
def test_a_version_label_that_would_lie_about_the_form_is_refused(make, match):
    with pytest.raises(ValueError, match=match):
        make()


@needs_chunknorris
@pytest.mark.parametrize("name", TEXTS)
def test_v3_chunks_are_composed(name):
    text = TEXTS[name]
    chunks = _chunks(text, "v3")
    assert chunks
    for chunk in chunks:
        assert unicodedata.is_normalized("NFC", chunk.text), chunk.text
        assert unicodedata.is_normalized("NFC", chunk.context)
        assert unicodedata.is_normalized("NFC", chunk.embedded_text)
    assert text in " ".join(c.text for c in chunks)
    assert "제목 Tiêu đề" in " ".join(c.text + (c.context or "") for c in chunks)


@needs_chunknorris
def test_v3_context_headings_are_composed():
    body_ko, body_vi = " ".join([KOREAN] * 12), " ".join([VIETNAMESE] * 12)
    text = f"# 제목 Tiêu đề\n\n## 영업 실적\n\n{body_ko}\n\n## 두번째 Nội dung\n\n{body_vi}\n"
    options = dataclasses.replace(ChunkingOptions.v3(), min_chunk_word_count=0)
    title = unicodedata.normalize("NFD", "보고서 Hà Nội")  # a macOS file name
    chunks = chunk_markdown(text, options=options, title=title, tokenizer=FakeTokenizer())
    contexts = [c.context for c in chunks]
    assert all(c.startswith("보고서 Hà Nội") for c in contexts), contexts
    assert any("영업 실적" in c for c in contexts) and any("Nội dung" in c for c in contexts), contexts
    assert all(unicodedata.is_normalized("NFC", c) for c in contexts)


@needs_chunknorris
@pytest.mark.parametrize("profile", ["v1", "v2"])
@pytest.mark.parametrize("name", TEXTS)
def test_v1_and_v2_chunks_stay_in_nfkd(name, profile):
    # Guard (passes on main): existing collections keep their text and vectors.
    chunks = _chunks(TEXTS[name], profile)
    assert unicodedata.normalize("NFKD", TEXTS[name]) in " ".join(c.text for c in chunks)
    assert all(unicodedata.is_normalized("NFKD", c.text) for c in chunks)


@needs_chunknorris
def test_v3_keeps_fractions_next_to_hangul():
    chunks = _chunks("금리 4¼ 퍼센트 그리고 10² 배 증가 영업이익", "v3")
    joined = " ".join(c.text for c in chunks)
    assert "4¼" in joined and "10²" in joined and "영업이익" in joined
    embedded = " ".join(c.embedded_text for c in chunks)
    assert "41⁄4" in embedded and "102" in embedded and "영업이익" in embedded


@needs_chunknorris
def test_v3_token_cap_counts_the_composed_text():
    # 40 Hangul syllables: about 50 tokens composed (heading included), over 100 as jamo.
    text = "가나다라마 바사아자차 카타파하가 나다라마바 가나다라마 바사아자차 카타파하가 나다라마바"
    cap = 70
    v3 = _chunks(text, "v3", max_chunk_token_count=cap, context_max_tokens=None)
    v2 = _chunks(text, "v2", max_chunk_token_count=cap, context_max_tokens=None)
    assert len(v3) == 1, [c.text for c in v3]
    assert len(v2) > 1


@needs_chunknorris
def test_the_title_is_put_in_nfkc_and_a_heading_equal_to_it_is_not_repeated():
    title = "㈜삼성전자 ﬁnance １２"
    text = f"# {unicodedata.normalize('NFKC', title)}\n\n## 영업 실적\n\n" + " ".join([KOREAN] * 12) + "\n"
    options = dataclasses.replace(ChunkingOptions.v3(), min_chunk_word_count=0)
    chunks = chunk_markdown(text, options=options, title=title, tokenizer=FakeTokenizer())
    for chunk in chunks:
        assert unicodedata.is_normalized("NFKC", chunk.context), chunk.context
        assert chunk.context.count("(주)삼성전자 finance 12") == 1, chunk.context


@needs_chunknorris
def test_v3_capped_pieces_with_a_context_and_a_table_are_composed_and_under_the_cap():
    rows = "\n".join(f"| 항목 {i} 영업이익 | {i},000 | Hà Nội {i} |" for i in range(40))
    text = f"# 보고서 Tiêu đề\n\n## 재무 상태표\n\n| 구분 | 금액 | Ghi chú |\n| --- | --- | --- |\n{rows}\n"
    tokenizer = FakeTokenizer()
    options = dataclasses.replace(
        ChunkingOptions.v3(), min_chunk_word_count=0, max_chunk_token_count=120, context_max_tokens=30
    )
    title = unicodedata.normalize("NFD", "연간 보고서 " * 8)
    chunks = chunk_markdown(text, options=options, title=title, tokenizer=tokenizer)
    assert len(chunks) > 2
    for chunk in chunks:
        assert unicodedata.is_normalized("NFC", chunk.embedded_text)
        assert len(tokenizer.encode(chunk.embedded_text)) <= 120


@needs_chunknorris
@pytest.mark.parametrize("name", TEXTS)
def test_the_coverage_check_passes_on_v3_chunks(name):
    from rag_engine.coverage import missing_lines

    table = "| 구분 | Giá trị | 金額 |\n| --- | --- | --- |\n| 영업이익 | 4¼ | ガス |\n"
    text = f"# 제목\n\n{' '.join([TEXTS[name]] * 15)}\n\n{table}\n{TEXTS[name]}\n"
    chunks = chunk_markdown(text, options=ChunkingOptions.v3(), title="Doc", tokenizer=FakeTokenizer())
    assert chunks
    assert missing_lines(text, chunks) == []


def test_section_points_under_v3_encode_the_composed_embedded_text():
    pytest.importorskip("chunknorris")
    from qdrant_client import models

    from rag_engine.embedding import FakeEmbedder, ModelSpec
    from rag_engine.sections import Section, section_points

    class Sparse:
        def __init__(self):
            self.calls: list[str] = []

        def encode_passages(self, texts):
            self.calls.extend(texts)
            return [models.SparseVector(indices=[1], values=[1.0]) for _ in texts]

    body = "# 영업 실적\n\n" + " ".join([KOREAN] * 3) + " société 4¼\n"
    sparse = Sparse()
    embedder = FakeEmbedder(ModelSpec(name="fake", dim=8, passage_prefix="passage: ", query_prefix="query: "))
    points = section_points(
        body,
        [Section(name="Item 1", kind="item", start=0, end=len(body))],
        "doc",
        {"corpus": "company", "doc_type": "10-K", "date": "2025-07-30", "year": 2025},
        title="보고서",
        filename="doc.md",
        embedder=embedder,
        sparse=sparse,
        options=ChunkingOptions.v3(),
        tokenizer=FakeTokenizer(),
        ingestion_date="2026-12-22T10:00:00",
    )
    assert sparse.calls and len(sparse.calls) == len(points.ids)
    for text in sparse.calls:
        assert unicodedata.is_normalized("NFC", text) and "영업" in text and "41⁄4" in text
    assert [c.removeprefix("passage: ") for c in embedder.calls] == sparse.calls
    assert all(unicodedata.is_normalized("NFC", p["text"]) for p in points.payloads)


@needs_chunknorris
def test_the_v3_title_keeps_its_fractions_and_an_equal_first_heading_is_dropped():
    title = "Taux 4¼ CO²"
    text = f"# {title}\n\n## 영업 실적\n\n" + " ".join([KOREAN] * 12) + "\n"
    options = dataclasses.replace(ChunkingOptions.v3(), min_chunk_word_count=0)
    for chunk in chunk_markdown(text, options=options, title=title, tokenizer=FakeTokenizer()):
        assert chunk.context.count("Taux 4¼ CO²") == 1, chunk.context
        assert "41⁄4" not in chunk.context
