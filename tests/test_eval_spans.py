"""Passage-level scoring: ``expected_spans``, :func:`span_hit`, :func:`evaluate_passages`."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from rag_engine.eval import (
    SPAN_GAP,
    EvalError,
    PassageReport,
    PassageResult,
    Question,
    QuestionSet,
    evaluate_passages,
    load_questions,
    span_held,
    span_hit,
)
from rag_engine.search import Hit

EVAL = Path(__file__).resolve().parent.parent / "eval"


def _hit(text, doc_id="d"):
    return Hit(
        text=text, score=1.0, doc_id=doc_id, title=None, date=None, source_code=None, doc_type=None,
        language=None, page=None, chunk_number=0, corpus=None, point_id=1, payload={},
    )  # fmt: skip


def _question(qid, spans, **more):
    return Question(id=qid, question=f"question {qid}", expected_doc_ids=("d",), expected_spans=spans, **more)


def test_existing_files_still_load():
    known = load_questions(EVAL / "known_item_v1.jsonl")
    analytical = load_questions(EVAL / "analytical_v2.jsonl")
    assert (len(known), len(analytical)) == (797, 91)
    assert all(q.expected_spans == () for q in (*known, *analytical))


def test_span_hit_normalises_whitespace_and_case():
    assert span_hit("Net  revenue\n rose\t12% in\nfiscal 2024.", ["NET REVENUE rose 12%"])
    assert span_hit("alpha beta", ["gamma", "beta"])  # any span will do
    assert not span_hit("alpha beta", ["gamma"])
    assert not span_hit("alpha beta", [])
    assert not span_hit(None, ["alpha"])
    assert not span_hit("alpha", ["  "])  # a blank span matches nothing


def test_expected_spans_are_read_checked_and_written_back(tmp_path):
    path = tmp_path / "q.jsonl"
    line = {"id": "a", "question": "q?", "expected_doc_ids": ["d"], "expected_spans": ["one", "two"]}
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    question = load_questions(path)[0]
    assert question.expected_spans == ("one", "two")
    assert question.to_dict()["expected_spans"] == ["one", "two"]
    for bad in ("one", ["one", "one"], [""], [3]):
        line["expected_spans"] = bad
        path.write_text(json.dumps(line) + "\n", encoding="utf-8")
        with pytest.raises(EvalError):
            load_questions(path)


def test_an_abstention_carries_no_span():
    with pytest.raises(EvalError, match="abstain"):
        Question(
            id="a", question="q?", expected_doc_ids=(), expected_behavior="abstain", expected_spans=("x",)
        )


def test_evaluate_passages_hit_at_k():
    runs = {
        "q1": [_hit("nothing"), _hit("the Answer is here")],  # rank 2
        "q2": [_hit("the answer"), _hit("x")],  # rank 1
        "q3": [_hit("a"), _hit("b"), _hit("c"), _hit("d"), _hit("e"), _hit("the answer")],  # rank 6
        "q4": [_hit("a"), _hit("b")],  # miss
    }
    questions = QuestionSet(tuple(_question(q, ("the answer",)) for q in runs))
    report = evaluate_passages(
        questions, lambda q: runs[q.id], k=10, interval_min_questions=4, bootstrap_resamples=200
    )
    assert isinstance(report, PassageReport)
    assert [r.rank for r in report.results] == [2, 1, 6, None]
    assert report.hit_at(5) == 0.5
    assert report.hit_at(10) == 0.75
    assert report.mrr_at(10) == pytest.approx((1 / 2 + 1 + 1 / 6) / 4)
    assert report.mrr_at(5) == pytest.approx((1 / 2 + 1) / 4)
    low, high = report.interval("hit_at_10")
    assert 0 <= low <= 0.75 <= high <= 1
    assert report.to_dict()["hit_at_10"]["value"] == 0.75
    assert "hit@10" in report.format()


def test_hits_beyond_k_are_ignored_and_few_questions_get_no_interval():
    questions = QuestionSet((_question("q", ("x",)),))
    report = evaluate_passages(questions, lambda q: [_hit("a")] * 3 + [_hit("x")], k=3)
    assert report.results[0].rank is None
    assert report.interval("hit_at_3") is None  # one question: under interval_min_questions


def test_abstentions_are_reported_apart():
    questions = QuestionSet(
        (
            _question("ans", ("x",)),
            Question(id="abs", question="unanswerable?", expected_doc_ids=(), expected_behavior="abstain"),
        )
    )
    report = evaluate_passages(questions, lambda q: [_hit("x")], k=5)
    assert len(report.results) == 1 and report.hit_at(5) == 1.0
    assert [a.id for a in report.abstentions] == ["abs"]
    assert report.abstentions[0].returned == 1


def test_a_question_without_span_is_refused():
    questions = QuestionSet((Question(id="n", question="q?", expected_doc_ids=("d",)),))
    with pytest.raises(EvalError, match="expected_spans"):
        evaluate_passages(questions, lambda q: [], k=5)


def test_k_must_be_a_positive_integer():
    with pytest.raises(EvalError):
        evaluate_passages(QuestionSet((_question("q", ("x",)),)), lambda q: [], k=0)


# --- the filings eval script ----------------------------------------------------------------------


def _script():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "filings_eval.py"
    spec = importlib.util.spec_from_file_location("filings_eval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def _synthetic_corpus(root):
    topics = {
        "acme-2024": (
            "Acme Corp 10-K 2024",
            "Liquidity",
            "The company holds cash and marketable securities of 4.2 billion dollars.",
        ),
        "acme-2023": (
            "Acme Corp 10-K 2023",
            "Risk factors",
            "Supply chain disruption could reduce our gross margin in fiscal 2023.",
        ),
        "beta-2024": (
            "Beta Inc 10-K 2024",
            "Legal proceedings",
            "A patent infringement suit was filed against Beta in the Eastern District of Texas.",
        ),
    }
    for doc_id, (title, heading, sentence) in topics.items():
        filler = "\n\n".join(
            f"Paragraph {i} of {doc_id} describes ordinary operations in some detail." for i in range(30)
        )
        body = f"{sentence} " + " ".join(f"{doc_id}-note{i}" for i in range(150))  # long enough to be kept
        (root / f"{doc_id}.md").write_text(
            f"# {title}\n\n## {heading}\n\n{body}\n\n## Operations\n\n{filler}\n", encoding="utf-8"
        )
        (root / f"{doc_id}.json").write_text(
            json.dumps({"title": title, "form": "10-K", "date": "2024-02-01"}), encoding="utf-8"
        )
    questions = [
        {
            "id": "q1",
            "question": "cash and marketable securities",
            "expected_doc_ids": ["acme-2024"],
            "expected_spans": ["cash and marketable securities of 4.2 billion"],
        },
        {
            "id": "q2",
            "question": "supply chain disruption gross margin",
            "expected_doc_ids": ["acme-2023"],
            "expected_spans": ["Supply chain disruption could reduce"],
        },
        {
            "id": "q3",
            "question": "patent infringement suit Eastern District of Texas",
            "expected_doc_ids": ["beta-2024"],
            "expected_spans": ["patent infringement suit was filed"],
        },
        {
            "id": "q4",
            "question": "dividend per share in Mars colony",
            "expected_behavior": "abstain",
            "expected_doc_ids": [],
        },
    ]
    qfile = root / "questions.jsonl"
    qfile.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    return qfile


def test_filings_eval_runs_on_a_synthetic_corpus(tmp_path, capsys):
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    script = _script()
    qfile = _synthetic_corpus(tmp_path)
    out = tmp_path / "rows.json"
    code = script.main(
        [str(tmp_path), str(qfile), "--backend", "fake", "--sweep-threshold", "0.5,0.9"]
        + ["--sweep-keep-top", "0,1", "--sweep-solver", "lp_greedy", "--resamples", "50", "--json", str(out)]
    )  # fmt: skip
    assert code == 0
    printed = capsys.readouterr().out
    for needle in (
        "hit@5",
        "hit@10",
        "MRR@10",
        "s/10-K",
        "dense",
        "hybrid",
        "hybrid+eigenmind[t=0.5,keep=1,lp_greedy]",
        "v2 >= v1",
    ):
        assert needle in printed
    rows = json.loads(out.read_text())
    assert {(r["chunking"], r["retrieval"]) for r in rows} >= {("v1", "dense"), ("v2", "hybrid")}
    # words are shared with the question: the lexical side finds the passage even with meaningless vectors
    hybrid = next(r for r in rows if r["chunking"] == "v1" and r["retrieval"] == "hybrid")
    assert hybrid["report"]["hit_at_10"]["value"] == 1.0
    assert len(hybrid["report"]["abstentions"]) == 1


def test_eigenmind_verdict_needs_a_non_overlapping_interval():
    script = _script()

    def report(ranks):
        results = tuple(PassageResult(f"q{i}", r, 10) for i, r in enumerate(ranks))
        return PassageReport(k=10, results=results, bootstrap_resamples=200, interval_min_questions=5)

    base = report([1] * 10 + [None] * 10)  # hit@10 = 0.5
    better_overlapping = report([1] * 12 + [None] * 8)  # 0.6, intervals overlap
    much_better = report([1] * 40 + [None] * 0)  # 1.0
    assert script.eigenmind_verdict(base, better_overlapping)[0] is False
    assert script.eigenmind_verdict(report([1] * 20 + [None] * 20), much_better)[0] is True
    assert script.eigenmind_verdict(much_better, base)[0] is False
    assert script.eigenmind_verdict(report([1, None]), much_better)[0] is False  # too few questions


# --- review round 1 -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("span", "stored"),
    [
        (
            "The Company\u2019s cash totaled $4.2 billion \u2014 Caf\u00e9\u2122 brand",
            "the company's cash totaled $4.2 billion - cafe\u0301TM brand",
        ),
        ("\u201cquoted\u201d text", '"quoted" text'),
        ("2023\u20132024 growth", "2023-2024 growth"),
        ("zero\u200bwidth and soft\u00adhyphen", "zerowidth and softhyphen"),
    ],
)
def test_span_hit_folds_unicode_typography_on_both_sides(span, stored):
    import unicodedata

    assert span_hit(unicodedata.normalize("NFKD", stored), [span])
    assert span_hit(span, [stored])
    assert span_hit("prefix " + unicodedata.normalize("NFKD", span) + " suffix", [span])


def test_a_hit_must_come_from_an_expected_filing():
    question = _question("q", ("repeated sentence",))
    hits = [_hit("a repeated sentence here", doc_id="fy2023"), _hit("a repeated sentence here", doc_id="d")]
    report = evaluate_passages(QuestionSet((question,)), lambda q: hits, k=5)
    assert report.results[0].rank == 2


def test_k_below_ten_is_refused_before_any_work():
    script = _script()
    with pytest.raises(ValueError, match="k must be"):
        script.check_inputs([_question("q", ("x",))], ["v1"], 5)
    with pytest.raises(ValueError, match="profile"):
        script.check_inputs([_question("q", ("x",))], ["v3"], 10)
    with pytest.raises(ValueError, match="expected_spans"):
        script.check_inputs([Question(id="n", question="q?", expected_doc_ids=("d",))], ["v1"], 10)


def test_an_empty_report_writes_null_not_nan():
    report = PassageReport(k=10, results=())
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["hit_at_10"]["value"] is None


# --- step 5-6: the per-section cut, the span checker, the committed set ---------------------------


def _checker():
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "scripts" / "check_filings_eval.py"
    spec = importlib.util.spec_from_file_location("check_filings_eval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_section_pieces_cut_like_the_mcp():
    script = _script()
    text = "AAAA" + "1111" + "BB" + "2222" + "   " + "3333" + "CC"
    sections = [("Item 2", 10, 14), ("Item 1", 4, 8), ("Item 3", 17, 21), ("Item 1A", 6, 9)]
    sections.append(("Item 9", 40, 50))
    pieces = script.section_pieces(text, sections)
    # sorted by start; Item 1A clipped to start after Item 1 (8..9); blank gap and past-the-end dropped
    assert pieces == [
        (None, "AAAA"),
        ("Item 1", "1111"),
        ("Item 1A", "B"),
        (None, "B"),
        ("Item 2", "2222"),
        ("Item 3", "3333"),
        (None, "CC"),
    ]
    assert "".join(piece for _, piece in pieces) == text.replace("   ", "")
    assert script.section_pieces("plain text", []) == [(None, "plain text")]


def test_section_cut_never_spans_two_sections(tmp_path):
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    script = _script()
    first = "# Item 7\n\n" + " ".join(f"alpha{i}" for i in range(60))
    second = "\n\n# Item 8\n\n" + " ".join(f"omega{i}" for i in range(60))
    text = first + second
    filing = script.Filing("d", text, "T", "10-K", "2024-01-01", (("Item 7", 0, len(first)),))
    options = script.PROFILES["v2"]()
    whole = script.filing_chunks(filing, options=options, tokenizer=script._WordTokenizer(), cut="document")
    split = script.filing_chunks(filing, options=options, tokenizer=script._WordTokenizer(), cut="section")
    assert any("alpha" in c.text and "omega" in c.text for c in whole)
    assert not any("alpha" in c.text and "omega" in c.text for c in split)
    with pytest.raises(ValueError, match="sections"):
        script.filing_chunks(
            script.Filing("d", text, "T", "10-K", "2024-01-01"),
            options=options,
            tokenizer=script._WordTokenizer(),
            cut="section",
        )


def test_load_filings_reads_and_checks_sections(tmp_path):
    script = _script()
    (tmp_path / "d.md").write_text("0123456789", encoding="utf-8")
    meta = {"title": "T", "form": "10-K", "date": "2024-01-01"}
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    assert script.load_filings(tmp_path)[0].sections is None
    meta["sections"] = [{"name": "Item 7", "start": 2, "end": 5}]
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    assert script.load_filings(tmp_path)[0].sections == (("Item 7", 2, 5),)
    for bad in ([{"name": "Item 7", "start": 2, "end": 50}], [{"name": "Item 7", "start": 5, "end": 2}], "x"):
        meta["sections"] = bad
        (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError, match="section"):
            script.load_filings(tmp_path)


def test_filing_title_is_the_mcp_title():
    """The no-vault MCP's `filing_title` (ruling R40): the chunk context, so the eval must match it."""
    script = _script()
    assert script.filing_title("AMAZON COM INC", "10-K", "2022-12-31", "2023-02-03") == (
        "AMAZON COM INC 10-K for the period ended 2022-12-31, filed 2023-02-03"
    )
    without_period = script.filing_title("AMAZON COM INC", "8-K", None, "2023-02-03")
    assert without_period == "AMAZON COM INC 8-K, filed 2023-02-03"


def test_load_filings_builds_the_title_from_the_company(tmp_path):
    script = _script()
    (tmp_path / "d.md").write_text("0123456789", encoding="utf-8")
    meta = {"company": "MICROSOFT CORP", "form": "10-K", "date": "2024-07-30", "report_date": "2024-06-30"}
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    title = "MICROSOFT CORP 10-K for the period ended 2024-06-30, filed 2024-07-30"
    assert script.load_filings(tmp_path)[0].title == title
    del meta["report_date"]
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    assert script.load_filings(tmp_path)[0].title == "MICROSOFT CORP 10-K, filed 2024-07-30"
    meta["title"] = "Microsoft 10-K FY2024"  # a title that is not the built one: refused, not silently used
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="title"):
        script.load_filings(tmp_path)
    meta.pop("title")
    meta.pop("company")
    (tmp_path / "d.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="title or company"):
        script.load_filings(tmp_path)


def test_filings_eval_section_cut_end_to_end(tmp_path, capsys):
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    script = _script()
    qfile = _synthetic_corpus(tmp_path)
    for sidecar in tmp_path.glob("*.json"):
        meta = json.loads(sidecar.read_text())
        text = sidecar.with_suffix(".md").read_text()
        cut = text.index("## Operations")
        meta["sections"] = [{"name": "Item 7", "start": 0, "end": cut}]
        sidecar.write_text(json.dumps(meta))
    out = tmp_path / "rows.json"
    args = [str(tmp_path), str(qfile), "--backend", "fake", "--cuts", "document,section", "--resamples", "50"]
    assert script.main([*args, "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "v2/section" in printed
    assert "v2 >= v1 on hit@10 (hybrid, section cut)" in printed
    rows = json.loads(out.read_text())
    assert {r["chunking"] for r in rows} == {"v1", "v2", "v1/section", "v2/section"}
    assert {len(r["questions_sha256"]) for r in rows} == {64}
    with pytest.raises(ValueError, match="cut"):
        script.check_inputs([_question("q", ("x",))], ["v1"], 10, ["pages"])


def test_section_cut_needs_sections_before_any_work(tmp_path):
    script = _script()
    qfile = _synthetic_corpus(tmp_path)  # sidecars without sections
    with pytest.raises(ValueError, match="no 'sections'"):
        script.main([str(tmp_path), str(qfile), "--backend", "fake", "--cuts", "section"])


def test_span_checker_reports_each_rule(tmp_path, capsys):
    checker = _checker()
    (tmp_path / "a-2024.md").write_text(
        "Cash totaled $4.2 billion at year end.\n\nThe board met.\n\nRepeated boilerplate sentence here.\n"
        "Twice: capital expenditures of $9 billion; again capital expenditures of $9 billion;"
        " thrice capital expenditures of $9 billion.",
        encoding="utf-8",
    )
    (tmp_path / "a-2023.md").write_text("Repeated boilerplate sentence here.", encoding="utf-8")

    def row(id_, doc, span):
        return {"id": id_, "question": "q?", "expected_doc_ids": [doc], "expected_spans": [span]}

    rows = [
        row("ok", "a-2024", "cash  TOTALED $4.2 billion"),
        row("missing", "a-2024", "never written anywhere"),
        row("short", "a-2024", "----------------------"),
        row("shared", "a-2024", "Repeated boilerplate sentence"),
        row("thrice", "a-2024", "capital expenditures of $9 billion"),
        row("nofile", "b-2024", "Cash totaled $4.2 billion"),
        {"id": "abs", "question": "q?", "expected_behavior": "abstain", "expected_doc_ids": []},
    ]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert checker.main([str(qfile), str(tmp_path)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert not any(line.startswith(("ok", "abs")) for line in lines)
    joined = "\n".join(lines)
    assert "missing 'never written anywhere': not found in any expected filing" in joined
    assert "short '" in joined and "too short or no letter" in joined
    assert "also in filings not expected: a-2023" in joined
    assert "found 3 times in a-2024" in joined
    assert "expected filing 'b-2024' not in the directory" in joined
    assert "7 questions (6 answering, 1 abstaining)" in joined
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(rows[0]) + "\n" + json.dumps(rows[-1]) + "\n", encoding="utf-8")
    assert checker.main([str(good), str(tmp_path)]) == 0


def test_the_committed_filings_set_is_well_formed():
    questions = load_questions(EVAL / "filings_v1.jsonl")
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids)) and len(ids) >= 40
    abstaining = [q for q in questions if q.expected_behavior == "abstain"]
    assert len(abstaining) >= 4
    for question in questions:
        if question.expected_behavior != "abstain":
            assert 1 <= len(question.expected_spans) <= 3
            assert question.expected_doc_ids


# --- filings v2: difficulty, span_match "all", breakdowns, the checker's new rules -----------------


def test_span_match_all_needs_every_span_and_ranks_at_the_last_one():
    both = _question("both", ("alpha fact", "omega fact"), span_match="all")
    texts = ("noise", "the alpha fact", "noise", "an omega fact", "alpha fact again")
    hits = [_hit(text) for text in texts]
    report = evaluate_passages(QuestionSet((both,)), lambda q: hits, k=10)
    assert report.results[0].rank == 4  # alpha at 2, omega at 4: answered once both are in
    assert report.hit_at(3) == 0.0 and report.hit_at(5) == 1.0
    one_missing = evaluate_passages(QuestionSet((both,)), lambda q: hits[:3], k=10)
    assert one_missing.results[0].rank is None
    either = _question("either", ("alpha fact", "omega fact"))  # the default: any span will do
    assert evaluate_passages(QuestionSet((either,)), lambda q: hits, k=10).results[0].rank == 2


def test_span_match_all_counts_each_span_only_from_an_expected_filing():
    spans = ("from a", "from b")
    question = Question(
        id="q", question="q?", expected_doc_ids=("a", "b"), expected_spans=spans, span_match="all"
    )
    hits = [_hit("from a", doc_id="a"), _hit("from b", doc_id="other"), _hit("from b", doc_id="b")]
    assert evaluate_passages(QuestionSet((question,)), lambda q: hits, k=10).results[0].rank == 3


def test_span_match_and_difficulty_are_checked_and_written_back(tmp_path):
    path = tmp_path / "q.jsonl"
    line = {
        "id": "a",
        "question": "q?",
        "expected_doc_ids": ["d"],
        "expected_spans": ["one", "two"],
        "span_match": "all",
        "difficulty": "hard",
    }
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    question = load_questions(path)[0]
    assert (question.span_match, question.difficulty) == ("all", "hard")
    assert question.to_dict()["span_match"] == "all" and question.to_dict()["difficulty"] == "hard"
    plain = Question(id="p", question="q?", expected_doc_ids=("d",), expected_spans=("x",))
    assert "span_match" not in plain.to_dict() and "difficulty" not in plain.to_dict()
    bads = (
        {"span_match": "most"},
        {"difficulty": "trivial"},
        {"span_match": "all", "expected_spans": ["one"]},
        {"difficulty": 3},
    )
    for bad in bads:
        path.write_text(json.dumps({**line, **bad}) + "\n", encoding="utf-8")
        with pytest.raises(EvalError):
            load_questions(path)


def test_a_passage_report_splits_by_difficulty_and_language():
    results = (
        PassageResult("e1", 1, 10, "capex", "easy", "en"),
        PassageResult("e2", None, 10, "capex", "easy", "fr"),
        PassageResult("h1", 4, 10, "risk", "hard", "fr"),
        PassageResult("n1", 2, 10, None, None, None),
    )
    report = PassageReport(k=10, results=results, interval_min_questions=2, bootstrap_resamples=50)
    by_difficulty = report.groups("difficulty")
    assert list(by_difficulty) == ["easy", "hard", "(none)"]
    assert by_difficulty["easy"].hit_at(10) == 0.5 and by_difficulty["hard"].mrr_at(10) == 0.25
    assert by_difficulty["hard"].interval("hit_at_10") is None  # one question: no interval
    assert [r.id for r in report.groups("language")["fr"].results] == ["e2", "h1"]
    with pytest.raises(EvalError, match="grouping"):
        report.groups("issuer")


def test_evaluate_passages_carries_difficulty_and_language():
    question = _question("q", ("x",), difficulty="medium", language="fr")
    result = evaluate_passages(QuestionSet((question,)), lambda q: [_hit("x")], k=5).results[0]
    assert (result.difficulty, result.language) == ("medium", "fr")


def test_the_runner_breaks_metrics_down_by_difficulty_and_language():
    script = _script()
    results = (
        PassageResult("a", 1, 10, None, "easy", "en"),
        PassageResult("b", None, 10, None, "hard", "fr"),
        PassageResult("c", 7, 10, None, "hard", "en"),
    )
    report = PassageReport(k=10, results=results)
    assert script.breakdown(report, "difficulty") == {
        "easy": {"questions": 1, "hit_at_5": 1.0, "hit_at_10": 1.0, "mrr_10": 1.0},
        "hard": {"questions": 2, "hit_at_5": 0.0, "hit_at_10": 0.5, "mrr_10": pytest.approx(1 / 14)},
    }
    row = script.Row("v2", "hybrid", report, 1.0, 2.0, 3)
    table = script.format_breakdown([row], "language")
    assert "language" in table.splitlines()[0]
    assert any(line.split()[:4] == ["v2", "hybrid", "fr", "1"] for line in table.splitlines())


def test_the_runner_prints_and_writes_the_breakdowns(tmp_path, capsys):
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    script = _script()
    qfile = _synthetic_corpus(tmp_path)
    lines = [json.loads(line) for line in qfile.read_text().splitlines()]
    labels = [("easy", "en"), ("hard", "fr"), ("hard", "en"), ("easy", "en")]
    for line, (difficulty, language) in zip(lines, labels, strict=True):
        line.update(difficulty=difficulty, language=language)
    qfile.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    out = tmp_path / "rows.json"
    args = [str(tmp_path), str(qfile), "--backend", "fake", "--resamples", "20", "--json", str(out)]
    assert script.main(args) == 0
    printed = capsys.readouterr().out
    assert "by difficulty" in printed and "by language" in printed
    row = json.loads(out.read_text())[0]
    assert set(row["by_difficulty"]) == {"easy", "hard"}  # the abstention is not scored
    assert row["by_difficulty"]["hard"]["questions"] == 2 and set(row["by_language"]) == {"en", "fr"}


def test_span_checker_new_rules(tmp_path, capsys):
    checker = _checker()
    (tmp_path / "acme-2024.md").write_text(
        "Capital expenditures were $9.1 billion in 2024. We hold a stake in Widget Labs.", encoding="utf-8"
    )
    for name, text in (
        ("acme-2023", "Capital expenditures were $7.4 billion in 2023."),
        ("beta-2024", "Our philanthropic work; NovaChip is a supplier."),
    ):
        (tmp_path / f"{name}.md").write_text(text, encoding="utf-8")
    rows = [
        {
            "id": "ok",
            "question": "q?",
            "expected_doc_ids": ["acme-2024"],
            "difficulty": "easy",
            "expected_spans": ["Capital expenditures were $9.1 billion in 2024"],
        },
        {
            "id": "idle-filing",
            "question": "q?",
            "expected_doc_ids": ["acme-2024", "acme-2023"],
            "expected_spans": ["Capital expenditures were $9.1 billion in 2024"],
        },
        {
            "id": "abs-ok",
            "question": "q?",
            "expected_behavior": "abstain",
            "expected_doc_ids": [],
            "difficulty": "hard",
            "tags": ["absent:Gizmo Corp", "absent@beta:anthropic", "absent@acme:NovaChip"],
        },
        {
            "id": "abs-bad",
            "question": "q?",
            "expected_behavior": "abstain",
            "expected_doc_ids": [],
            "difficulty": "hard",
            "tags": ["absent:widget labs", "absent@beta:NovaChip"],
        },
    ]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert checker.main([str(qfile), str(tmp_path), "--require-difficulty", "--report"]) == 1
    out = capsys.readouterr().out
    assert "idle-filing: expected filing 'acme-2023' holds none of the spans" in out
    assert "idle-filing: no difficulty" in out
    assert "abs-bad: absent term 'widget labs' found in acme-2024" in out
    assert "abs-bad: absent term 'NovaChip' (beta filings) found in beta-2024" in out
    assert not any(line.startswith("abs-ok:") for line in out.splitlines())  # 'anthropic' is not a whole word
    # the report: the span is in no other filing, but its wording is (the 2023 sentence, other figures)
    expected_line = (
        "ok: 'Capital expenditures were $9.1 billion in 2024' expected [acme-2024x1] other filings 0"
    )
    assert expected_line in out
    assert "same wording in 1 other filing(s)" in out
    assert checker.wording("Capital expenditures were $9.1 billion in 2024") == "capital expenditures were"
    assert checker.wording("$4.0 billion in April 2026") == ""  # every stretch is under 15 characters


def test_the_committed_v2_set_is_well_formed():
    questions = load_questions(EVAL / "filings_v2.jsonl")
    ids = [q.id for q in questions]
    assert len(ids) == len(set(ids)) and 80 <= len(ids) <= 95
    assert all(q.difficulty in ("easy", "medium", "hard") for q in questions)
    abstaining = [q for q in questions if q.expected_behavior == "abstain"]
    assert 0.07 <= len(abstaining) / len(questions) <= 0.13
    assert {q.difficulty for q in abstaining} == {"easy", "medium", "hard"}
    french = [q for q in questions if q.language == "fr"]
    assert len(french) >= 6 and {q.difficulty for q in french} == {"easy", "medium", "hard"}
    for difficulty, low, high in (("easy", 0.17, 0.35), ("medium", 0.45, 0.62), ("hard", 0.19, 0.3)):
        assert low <= sum(q.difficulty == difficulty for q in questions) / len(questions) <= high
    tables = [q for q in questions if "table" in q.tags]
    assert len(tables) >= 8
    for question in tables:  # every fact has a span "year row [...] answer row" (v2.2)
        for group in question.span_groups:
            assert any(re.match(r"20\d\d\b", span) and SPAN_GAP in span for span in group)
    for question in questions:
        if "table-alt" in question.tags:  # table rows are alternatives: a prose span answers too
            assert "table" not in question.tags and any("|" not in span for span in question.expected_spans)
        elif "table" not in question.tags:
            assert not any(SPAN_GAP in span for span in question.expected_spans)
    for question in questions:
        if question.expected_behavior == "abstain":
            assert not question.expected_spans and any(t.startswith("absent") for t in question.tags)
            continue
        assert 1 <= len(question.expected_spans) <= 10 and question.expected_doc_ids
        if question.span_match == "all":  # two or three facts, each with its alternatives
            assert question.difficulty == "hard" and 2 <= len(question.span_groups) <= 3
    twins = [q for q in questions if "twin" in q.tags]
    for twin in twins:  # the same fact asked in both languages: same filings, same spans
        partners = [
            q for q in twins if q.language != twin.language and q.expected_spans == twin.expected_spans
        ]
        assert len(partners) == 1 and partners[0].expected_doc_ids == twin.expected_doc_ids
    assert len(twins) >= 6
    lost = [q for q in questions if "chunk-loss" in q.tags]
    assert len(lost) == 2 and all("chunk-loss" in (q.rationale or "") for q in lost)
    split = [q for q in questions if "chunk-split" in q.tags]
    assert len(split) == 2 and all("chunk-split" in (q.rationale or "") and "table" in q.tags for q in split)
    issuers_years = {
        (t1, t2)
        for q in questions
        for t1 in q.tags
        if t1.startswith("issuer:")
        for t2 in q.tags
        if t2.startswith("fy:")
    }
    assert len(issuers_years) == 20  # every filing is asked about


# --- filings v2.1: span groups, the reachability check -------------------------------------------


def test_span_groups_are_read_checked_and_written_back(tmp_path):
    path = tmp_path / "q.jsonl"
    line = {
        "id": "a",
        "question": "q?",
        "expected_doc_ids": ["d"],
        "expected_spans": [["one", "uno"], "two"],
        "span_match": "all",
    }
    path.write_text(json.dumps(line) + "\n", encoding="utf-8")
    question = load_questions(path)[0]
    assert question.expected_spans == ("one", "uno", "two")  # flat, groups unrolled in order
    assert question.span_groups == (("one", "uno"), ("two",))
    assert question.to_dict()["expected_spans"] == [["one", "uno"], "two"]
    plain = _question("p", ("x", "y"))
    assert plain.span_groups == (("x",), ("y",)) and plain.to_dict()["expected_spans"] == ["x", "y"]
    rebuilt = Question(
        id="r", question="q?", expected_doc_ids=("d",), span_groups=(("a", "b"), ("c",)), span_match="all"
    )
    assert rebuilt.expected_spans == ("a", "b", "c")
    bads = (
        {"span_match": "any"},  # a group of alternatives means nothing with "any"
        {"expected_spans": [["one", "uno"]]},  # "all" with a single group
        {"expected_spans": [[], "two"]},
        {"expected_spans": [["one", ""], "two"]},
        {"expected_spans": [["one", "two"], "two"]},  # a span twice, across groups
        {"expected_spans": [["one", 3], "two"]},
    )
    for bad in bads:
        path.write_text(json.dumps({**line, **bad}) + "\n", encoding="utf-8")
        with pytest.raises(EvalError):
            load_questions(path)
    with pytest.raises(EvalError, match="same spans"):
        Question(
            id="m", question="q?", expected_doc_ids=("d",), expected_spans=("a", "x"),
            span_groups=(("a",), ("b",)), span_match="all",
        )  # fmt: skip


def test_span_match_all_needs_one_span_of_each_group():
    question = Question(
        id="g",
        question="q?",
        expected_doc_ids=("d",),
        expected_spans=(("alpha fact", "alpha restated"), ("omega fact",)),
        span_match="all",
    )
    hits = [
        _hit("noise"),
        _hit("the alpha restated here"),
        _hit("x"),
        _hit("an omega fact"),
        _hit("alpha fact"),
    ]
    assert evaluate_passages(QuestionSet((question,)), lambda q: hits, k=10).results[0].rank == 4
    only_alpha = [_hit("alpha fact"), _hit("alpha restated")]  # two alternatives of one group: still a miss
    assert evaluate_passages(QuestionSet((question,)), lambda q: only_alpha, k=10).results[0].rank is None


def test_groups_of_one_score_exactly_as_plain_spans():
    import random

    texts = ["alpha", "beta", "gamma", "alpha beta", "noise", "gamma noise"]
    flat = _question("f", ("alpha", "beta", "gamma"), span_match="all")
    grouped = Question(
        id="g", question="q?", expected_doc_ids=("d",), expected_spans=(("alpha",), ("beta",), ("gamma",)),
        span_match="all",
    )  # fmt: skip
    rng = random.Random(7)
    for _ in range(200):
        hits = [_hit(rng.choice(texts)) for _ in range(rng.randint(0, 8))]
        ranks = [
            evaluate_passages(QuestionSet((q,)), lambda q, hits=hits: hits, k=10).results[0].rank
            for q in (flat, grouped)
        ]
        assert ranks[0] == ranks[1]


def test_reachable_reads_spans_and_groups_against_chunks():
    checker = _checker()
    any_q = Question(
        id="a", question="q?", expected_doc_ids=("d",), expected_spans=("held span", "lost span")
    )
    assert checker.reachable(any_q, {"d": ["a held  SPAN here"]}) == (True, ["lost span"])
    assert checker.reachable(any_q, {"other": ["held span"]}) == (False, ["held span", "lost span"])
    all_q = Question(
        id="b", question="q?", expected_doc_ids=("d", "e"),
        expected_spans=(("first", "first again"), ("second",)), span_match="all",
    )  # fmt: skip
    assert checker.reachable(all_q, {"d": ["first again"], "e": ["the second one"]})[0] is True
    assert checker.reachable(all_q, {"d": ["first again", "first"]})[0] is False  # no chunk holds group 2
    lost = Question(
        id="c", question="q?", expected_doc_ids=("d",), expected_spans=("gone",), tags=("chunk-loss",)
    )
    problems, notes = checker.check_reachable([any_q, lost], {"d": ["nothing here"]}, "v2/section")
    assert [p.question_id for p in problems] == ["a"]  # the chunk-loss question is unreachable by design
    assert "a 'held span': held by no v2/section chunk" in notes
    problems, notes = checker.check_reachable([lost], {"d": ["gone"]}, "v2/section")
    assert not problems and notes == ["c: tagged chunk-loss but reachable with v2/section chunks"]


def test_span_checker_reachability_option(tmp_path, capsys):
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    checker = _checker()
    words = " ".join(f"filler{i}" for i in range(1200))  # longer than a v2 chunk
    for doc_id, text in (
        ("a-2024", f"# Item 7\n\nCash totaled $4.2 billion at year end. {words}\n"),
        ("b-2024", f"# Item 7\n\nThe board approved a dividend program. {words}\n"),
    ):
        (tmp_path / f"{doc_id}.md").write_text(text, encoding="utf-8")
        meta = {"company": "X CORP", "form": "10-K", "date": "2024-02-01", "sections": []}
        meta["sections"] = [{"name": "Item 7", "start": 0, "end": len(text)}]
        (tmp_path / f"{doc_id}.json").write_text(json.dumps(meta), encoding="utf-8")
    rows = [
        {
            "id": "ok",
            "question": "q?",
            "expected_doc_ids": ["a-2024"],
            "expected_spans": ["Cash totaled $4.2 billion"],
        },
        {
            "id": "split",  # a span across the chunk boundary: no chunk holds it whole
            "question": "q?",
            "expected_doc_ids": ["b-2024"],
            "expected_spans": [f"approved a dividend program. {words}"],
        },
    ]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    args = [str(qfile), str(tmp_path), "--reachable", "v2", "--word-tokenizer"]
    assert checker.main(args) == 1
    out = capsys.readouterr().out
    assert "split: no v2/section chunk holds a span (unreachable)" in out
    assert not any(line.startswith("ok:") for line in out.splitlines())
    rows[1]["tags"] = ["chunk-loss"]
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert checker.main(args) == 0


def test_span_checker_measures_difficulty(tmp_path, capsys):
    checker = _checker()
    (tmp_path / "acme-2024.md").write_text(
        "Filler. Capital expenditures were $9.1 billion in 2024, mostly for data centers. More filler.",
        encoding="utf-8",
    )
    (tmp_path / "acme-2023.md").write_text(
        "Capital expenditures were $7.4 billion in 2023, mostly for data centers.", encoding="utf-8"
    )
    (tmp_path / "beta-2024.md").write_text(
        "The Widget Labs stake was sold for $3.0 billion.", encoding="utf-8"
    )
    texts = checker.load_markdown(tmp_path)
    year = Question(
        id="y", question="What were Acme's capital expenditures in 2024?", expected_doc_ids=("acme-2024",),
        expected_spans=("Capital expenditures were $9.1 billion in 2024",), difficulty="medium",
    )  # fmt: skip
    rated = checker.difficulty(year, texts)
    assert rated.exposure == 1 and rated.factors == ["year template x1"] and rated.label == "medium"
    unique = Question(
        id="u", question="What was the Widget Labs stake sold for?", expected_doc_ids=("beta-2024",),
        expected_spans=("The Widget Labs stake was sold",), difficulty="hard",
    )  # fmt: skip
    rated = checker.difficulty(unique, texts)
    assert rated.overlap >= checker.OVERLAP_HIGH and rated.factors == [] and rated.label == "easy"
    paraphrase = Question(
        id="p", question="How much did Acme pour into server farms?", expected_doc_ids=("acme-2024",),
        expected_spans=("Capital expenditures were $9.1 billion in 2024",),
    )  # fmt: skip
    assert checker.difficulty(paraphrase, texts).label == "hard"  # low overlap and a year template
    both = Question(
        id="b", question="q?", expected_doc_ids=("acme-2024", "beta-2024"),
        expected_spans=("Capital expenditures were $9.1 billion", "Widget Labs stake was sold"),
        span_match="all",
    )  # fmt: skip
    assert checker.difficulty(both, texts).label == "hard"
    rows = [unique.to_dict(), year.to_dict()]
    qfile = tmp_path / "q.jsonl"
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert checker.main([str(qfile), str(tmp_path), "--difficulty"]) == 1
    out = capsys.readouterr().out
    assert "u: difficulty 'hard', the factors give 'easy'" in out
    assert "y: overlap" in out and not any(line.startswith("y: difficulty") for line in out.splitlines())


def test_span_gap_needs_every_fragment_in_one_passage_in_order():
    table = "|  | 2024 | | 2025 |\n| Land | 1 | | 2 |\n| Buildings | 3 | | 4 |\n| Capex | (5) | | (6) |"
    span = "2024 | | 2025 [...] | Capex | (5) | | (6)"
    assert span_hit(table, [span])
    assert span_hit(table.replace("Buildings", "Leasehold improvements"), [span])  # rows between: any
    assert not span_hit("| Capex | (5) | | (6) |\n| 2024 | | 2025 |", [span])  # order matters
    assert not span_hit("| Capex | (5) | | (6) |", [span])  # cut from its years
    assert span_held("a b c", "a [...] c") and not span_held("a b c", "c [...] a")
    assert not span_held("a b", "a [...] a")  # fragments do not overlap
    assert span_hit("x [...] y", ["x [...] y"]) and not span_hit("abc", [""])
    with pytest.raises(EvalError, match="blank fragment"):
        _question("q", ("2024 [...] ",))
    q = _question("q", (span,))
    years, row = _hit("| 2024 | | 2025 |"), _hit("| Capex | (5) | | (6) |")
    assert evaluate_passages([q], lambda _q: [years, row]).results[0].rank is None  # two passages: no hit
    assert evaluate_passages([q], lambda _q: [years, _hit(table)]).results[0].rank == 2


def test_span_checker_locates_gap_spans_within_a_window(tmp_path):
    checker = _checker()
    filler = " ".join(f"w{i}" for i in range(400))
    text = checker._squash(
        f"| 2024 | 2025 |\n| Land | 1 | 2 |\n| Capex | 5 | 6 |\n{filler}\n| Capex | 5 | 6 |"
    )
    span = "2024 | 2025 [...] | Capex | 5 | 6 |"
    assert len(checker.locate(text, span)) == 2
    assert len(checker.locate(text, span, window=100)) == 1  # the second row is far from any year row
    start, end = checker.locate(text, span)[0]
    assert text[start:].startswith("2024 | 2025") and text[:end].endswith("| capex | 5 | 6 |")
    assert checker.locate(text, "| Land | 1 | 2 |") == [(text.index("| land"), text.index("| land") + 16)]
    (tmp_path / "a-2024.md").write_text(f"| 2024 | 2025 |\n| Capex | 5 | 6 |\n{filler}", encoding="utf-8")
    (tmp_path / "a-2023.md").write_text("| 2023 | 2024 |\n| Capex | 5 | 6 |", encoding="utf-8")
    texts = checker.load_markdown(tmp_path)
    q = Question(
        id="g",
        question="q?",
        expected_doc_ids=("a-2024",),
        expected_spans=("2024 | 2025 [...] | Capex | 5 | 6",),
    )
    assert checker.check_question(q, texts) == []  # the other filing has the row, not the years
    q2 = Question(id="h", question="q?", expected_doc_ids=("a-2023",), expected_spans=("| Capex | 5 | 6 |",))
    assert [p.reason for p in checker.check_question(q2, texts, min_chars=5)] == [
        "also in filings not expected: a-2024"
    ]
    assert checker.reachable(q, {"a-2024": ["| 2024 | 2025 |", "| Capex | 5 | 6 |"]})[0] is False
    assert checker.reachable(q, {"a-2024": ["| 2024 | 2025 | x | Capex | 5 | 6 |"]})[0] is True


def test_span_checker_exposure_reads_every_span_and_issuer(tmp_path):
    checker = _checker()
    (tmp_path / "acme-2024.md").write_text(
        "The Widget Labs stake was sold for $3.0 billion. Capital expenditures were $9.1 billion in 2024.",
        encoding="utf-8",
    )
    (tmp_path / "acme-2023.md").write_text(
        "Capital expenditures were $7.4 billion in 2023.", encoding="utf-8"
    )
    (tmp_path / "beta-2024.md").write_text(
        "Beta repurchased shares for $1.0 billion in 2024.", encoding="utf-8"
    )
    (tmp_path / "beta-2023.md").write_text(
        "Beta repurchased shares for $2.0 billion in 2023.", encoding="utf-8"
    )
    texts = checker.load_markdown(tmp_path)
    q = Question(
        id="e", question="q?", expected_doc_ids=("acme-2024",),
        expected_spans=("The Widget Labs stake was sold", "Capital expenditures were $9.1 billion in 2024"),
    )  # fmt: skip
    assert checker.difficulty(q, texts).exposure == 1  # the second span's wording is in acme-2023
    both = Question(
        id="b", question="q?", expected_doc_ids=("acme-2024", "beta-2024"),
        expected_spans=("The Widget Labs stake was sold", "Beta repurchased shares for $1.0 billion"),
        span_match="all",
    )  # fmt: skip
    assert checker.difficulty(both, texts).exposure == 1  # beta-2023: the second issuer counts too


def test_filings_eval_excludes_tags_from_a_second_headline(tmp_path, capsys):
    script = _script()
    questions = [
        _question("a", ("x",)),
        _question("b", ("y",), tags=("chunk-loss",)),
        Question(
            id="c", question="q?", expected_behavior="abstain", expected_doc_ids=(), tags=("chunk-loss",)
        ),
    ]
    assert [q.id for q in script.without_tags(questions, ["chunk-loss"])] == ["a"]
    assert [q.id for q in script.without_tags(questions, ["other"])] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="no answering question left"):
        script.without_tags(questions[1:], ["chunk-loss"])
    pytest.importorskip("chunknorris")  # the ingest extra (not installed on Python 3.10 in CI)
    qfile = _synthetic_corpus(tmp_path)
    rows = [json.loads(line) for line in qfile.read_text().splitlines()]
    rows[0]["tags"] = ["chunk-loss"]
    qfile.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "rows.json"
    args = [
        str(tmp_path),
        str(qfile),
        "--backend",
        "fake",
        "--resamples",
        "50",
        "--exclude-tag",
        "chunk-loss",
    ]
    assert script.main([*args, "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    answering = sum(1 for r in rows if r.get("expected_behavior") != "abstain")
    assert f"without the questions tagged chunk-loss ({answering - 1} answering questions left)" in printed
    for row in json.loads(out.read_text()):
        assert row["excluding"]["tags"] == ["chunk-loss"]
        assert row["excluding"]["report"]["questions"] == row["report"]["questions"] - 1


def test_span_checker_chunk_split_is_expected_unreachable():
    checker = _checker()
    split = Question(
        id="s", question="q?", expected_doc_ids=("d",), expected_spans=("2025 [...] | Capex | 5",),
        tags=("table", "chunk-split"),
    )  # fmt: skip
    problems, notes = checker.check_reachable([split], {"d": ["| 2025 |", "| Capex | 5 |"]}, "v2/section")
    assert not problems and notes == ["s '2025 [...] | Capex | 5': held by no v2/section chunk"]
    problems, notes = checker.check_reachable([split], {"d": ["| 2025 | x | Capex | 5 |"]}, "v1/section")
    assert not problems and notes == ["s: tagged chunk-split but reachable with v1/section chunks"]


def test_filings_eval_v2s_puts_the_section_in_the_context_and_compares_paired(tmp_path, capsys, monkeypatch):
    pytest.importorskip("chunknorris")
    script = _script()
    qfile = _synthetic_corpus(tmp_path)
    for sidecar in tmp_path.glob("*.json"):
        meta = json.loads(sidecar.read_text())
        text = sidecar.with_suffix(".md").read_text()
        cut = text.index("## Operations")
        meta["sections"] = [{"name": "Item 7", "start": 0, "end": cut}]
        sidecar.write_text(json.dumps(meta))
    seen: list[str | None] = []
    original = script.chunk_markdown

    def spy(text, **kwargs):
        seen.append(kwargs.get("section"))
        return original(text, **kwargs)

    monkeypatch.setattr(script, "chunk_markdown", spy)
    args = [str(tmp_path), str(qfile), "--backend", "fake", "--cuts", "section", "--resamples", "50"]
    assert script.main([*args, "--profiles", "v2,v2s"]) == 0
    printed = capsys.readouterr().out
    assert "v2s/section" in printed
    assert "v2 -> v2s (hybrid, section cut):" in printed and "v2 -> v2s (dense, section cut):" in printed
    assert "Item 7" in seen and None in seen  # the text after the section has no name
    # The v2s chunks carry the section after the title; the v2 ones do not.
    filing = script.load_filings(tmp_path)[0]
    tokenizer = script._WordTokenizer()
    v2s = script.filing_chunks(filing, options=script.PROFILES["v2s"](), tokenizer=tokenizer, cut="section")
    v2 = script.filing_chunks(filing, options=script.PROFILES["v2"](), tokenizer=tokenizer, cut="section")
    assert any(c.context.startswith(f"{filing.title} › Item 7") for c in v2s)
    assert not any("Item 7" in (c.context or "") for c in v2)


def test_paired_line_reports_gains_losses_and_the_stop_rule():
    from types import SimpleNamespace as NS

    script = _script()

    def report(ranks):
        return NS(results=[NS(id=f"q{i}", rank=r) for i, r in enumerate(ranks)])

    before, after = report([1, 2, None, 11, 3]), report([1, None, None, None, 3])
    line = script.paired_line(before, after, "x")  # one lost: not enough to stop
    assert line.startswith("x: flat over 5 questions;") and "lost 1 ['q1']" in line and "gained 0" in line
    before, after = report([1, 2, None, 11, 3]), report([None, None, None, None, 3])
    line = script.paired_line(before, after, "z")  # two lost net
    assert "WORSE (stop)" in line and "lost 2 ['q0', 'q1']" in line
    before, after = report([None, 4, 2]), report([1, 4, 2])
    line = script.paired_line(before, after, "y")
    assert "gained 1 ['q0']" in line and "lost 0" in line and "WORSE" not in line


def test_paired_line_better_the_interval_arm_and_alignment_by_id():
    from types import SimpleNamespace as NS

    script = _script()

    def report(pairs):
        return NS(results=[NS(id=i, rank=r) for i, r in pairs])

    before = report([(f"q{i}", None) for i in range(12)])
    after = report([(f"q{i}", 1) for i in reversed(range(12))])  # every question gained, other order
    assert script.paired_line(before, after, "b").startswith("b: BETTER over 12 questions;")
    # Every question lost: the interval is wholly below zero as well as 12 lost net.
    assert "WORSE (stop)" in script.paired_line(after, before, "w")
    # Questions are matched by id: one only in before, one only in after, are left out.
    before = report([("a", 1), ("b", 1), ("x", None)])
    after = report([("b", 1), ("a", 1), ("y", 1)])
    line = script.paired_line(before, after, "m")
    assert "over 2 questions" in line and "gained 0" in line and "lost 0" in line
    assert script.paired_difference(report([("a", 1)]), report([("z", 1)]), lambda r: 1.0) == (
        0.0,
        0.0,
        0.0,
        0,
    )


def test_the_paired_lines_are_printed_again_without_the_excluded_tags(tmp_path, capsys):
    pytest.importorskip("chunknorris")
    script = _script()
    qfile = _synthetic_corpus(tmp_path)
    for sidecar in tmp_path.glob("*.json"):
        meta = json.loads(sidecar.read_text())
        text = sidecar.with_suffix(".md").read_text()
        meta["sections"] = [{"name": "Item 7", "start": 0, "end": text.index("## Operations")}]
        sidecar.write_text(json.dumps(meta))
    lines = [json.loads(line) for line in qfile.read_text().splitlines() if line.strip()]
    lines[0]["tags"] = ["probe"]  # one question excluded by its tag
    qfile.write_text("".join(json.dumps(line) + "\n" for line in lines))
    tag = "probe"
    args = [str(tmp_path), str(qfile), "--backend", "fake", "--cuts", "section", "--resamples", "50"]
    assert script.main([*args, "--profiles", "v2,v2s", "--exclude-tag", tag]) == 0
    printed = capsys.readouterr().out
    head, excluded = printed.split(f"without the questions tagged {tag}")
    assert "v2 -> v2s (hybrid, section cut):" in head and "v2 -> v2s (hybrid, section cut):" in excluded

    def questions(block):
        line = next(x for x in block.splitlines() if x.startswith("v2 -> v2s (hybrid, section cut):"))
        return int(line.split(" over ")[1].split()[0])

    assert questions(excluded) == questions(head) - 1  # the tagged question is left out
    assert "(hybrid, document cut)" not in printed
