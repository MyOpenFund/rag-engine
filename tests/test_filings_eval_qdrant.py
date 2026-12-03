"""The passage gate of ``scripts/filings_eval.py`` against a Qdrant collection: fake store, no network."""

from __future__ import annotations

import datetime
import importlib.util
import json
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import models

from rag_engine.embedding import FakeEmbedder, ModelSpec
from rag_engine.eval import load_questions
from rag_engine.search import SearchFilters, _qdrant_filter
from rag_engine.store import CollectionLayout

SPEC = ModelSpec(name="fake", dim=8, passage_prefix="passage: ", query_prefix="query: ")
COLLECTION = "company-test"


def _script():
    path = Path(__file__).resolve().parent.parent / "scripts" / "filings_eval.py"
    spec = importlib.util.spec_from_file_location("filings_eval", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


class WordEncoder:
    """One sparse index per distinct word (crc32), every weight 1.0: no model."""

    def encode_query(self, text):
        words = sorted({zlib.crc32(w.encode()) % 100_000 for w in text.lower().split()})
        return models.SparseVector(indices=words, values=[1.0] * len(words))


class FakeClient:
    def __init__(self, facts):
        self.facts = facts

    def scroll(self, *, collection_name, scroll_filter, limit, with_payload, with_vectors):
        (condition,) = scroll_filter.must
        wanted = condition.match.value
        payload = self.facts.get(wanted)
        return ([SimpleNamespace(id=1, payload={"doc_id": wanted, **payload})] if payload else []), None


class FakeStore:
    """Returns the same known points, best first, to every query; records each request."""

    def __init__(self, points, facts=None, present=None):
        self.points = points  # (point id, production doc_id, text)
        self.client = FakeClient(facts or {})
        self.queries = []
        self.checked = None
        # The production documents that have points (default: every one of MAP).
        self.present = set(MAP.values()) if present is None else set(present)

    def existing_doc_ids(self, collection, doc_ids):
        return set(doc_ids) & self.present

    def check_collection(self, name, dim, *, layout=None):
        self.checked = (name, dim, layout)

    def count(self, collection):
        return len(self.points)

    def uses_date_intervals(self, collection, *, max_age=None, retry_after=None):
        return True

    def query(self, collection, vector, *, query_filter=None, limit, using=None):
        self.queries.append(
            {"collection": collection, "using": using, "filter": query_filter, "limit": limit}
        )
        return [
            SimpleNamespace(id=pid, score=1.0 / rank, payload={"doc_id": doc_id, "text": text})
            for rank, (pid, doc_id, text) in enumerate(self.points[:limit], start=1)
        ]


QUESTIONS = [
    {"id": "q-acme", "question": "How much cash did Acme hold?", "expected_doc_ids": ["acme-10k-fy2024"],
     "expected_spans": ["cash of 4.2 billion"], "language": "en", "difficulty": "easy"},
    {"id": "q-beta", "question": "How much debt did Beta issue?", "expected_doc_ids": ["beta-10k-fy2023"],
     "expected_spans": ["notes of 8.5 billion"], "language": "en", "difficulty": "medium"},
    {"id": "q-gamma", "question": "What did Gamma spend on servers?",
     "expected_doc_ids": ["gamma-10k-fy2022"],
     "expected_spans": ["servers of 3.1 billion"], "language": "en", "difficulty": "hard"},
]  # fmt: skip
MAP = {
    "acme-10k-fy2024": "prod-acme-24",
    "beta-10k-fy2023": "prod-beta-23",
    "gamma-10k-fy2022": "prod-gamma-22",
}
FACTS = {
    "prod-acme-24": {"entity_value": "0000000001", "date": "2025-02-01"},
    "prod-beta-23": {"entity_value": "0000000002", "date": "2023-07-28"},
    "prod-gamma-22": {"entity_value": "0000000003", "date": "2023-02-02"},
}
ALL_HIT = [
    (1, "prod-acme-24", "Acme held cash of 4.2 billion at year end."),
    (2, "prod-beta-23", "Beta issued notes of 8.5 billion in May."),
    (3, "prod-gamma-22", "Gamma spent on servers of 3.1 billion."),
]


def _files(tmp_path, questions=QUESTIONS, mapping=MAP):
    qpath = tmp_path / "q.jsonl"
    qpath.write_text("".join(json.dumps(q) + "\n" for q in questions), encoding="utf-8")
    mpath = tmp_path / "map.json"
    mpath.write_text(json.dumps(mapping), encoding="utf-8")
    return qpath, mpath


def _run(monkeypatch, tmp_path, store, *extra, questions=QUESTIONS, mapping=MAP):
    module = _script()
    monkeypatch.setattr(module, "qdrant_resources", lambda modes: (store, FakeEmbedder(SPEC), WordEncoder()))
    qpath, mpath = _files(tmp_path, questions, mapping)
    out = tmp_path / "out.json"
    argv = [
        str(qpath),
        "--qdrant-collection",
        COLLECTION,
        "--doc-id-map",
        str(mpath),
        "--json",
        str(out),
        *extra,
    ]
    code = module.main(argv)
    return code, (json.loads(out.read_text()) if out.exists() else None)


def test_gate_pass_and_fail_exit_codes(monkeypatch, tmp_path, capsys):
    code, rows = _run(monkeypatch, tmp_path, FakeStore(ALL_HIT))
    printed = capsys.readouterr().out
    assert code == 0
    assert "GATE like-for-like: PASS (hit@10 1.000 >= 0.711)" in printed
    assert "GATE full: PASS (hit@10 1.000 >= 0.650)" in printed
    assert "gate applied: like-for-like" in printed
    (row,) = rows
    assert row["mode"] == "hybrid" and row["filters"] == "none"
    assert row["gate"]["applied"] == "like-for-like"
    assert row["gate"]["like-for-like"] == {
        "threshold": 0.711, "hit_at_10": 1.0, "passed": True, "n": 3, "k": 10
    }  # fmt: skip
    assert "GATE like-for-like: PASS (hit@10 1.000 >= 0.711) n=3 k=10" in printed

    # Only Acme's passage is found: hit@10 = 1/3, below both gates.
    code, rows = _run(monkeypatch, tmp_path, FakeStore(ALL_HIT[:1]))
    printed = capsys.readouterr().out
    assert code == 4
    assert "GATE like-for-like: FAIL (hit@10 0.333 >= 0.711)" in printed
    assert "GATE full: FAIL (hit@10 0.333 >= 0.650)" in printed
    assert rows[0]["gate"]["like-for-like"]["passed"] is False


def test_the_gate_applied_decides_the_exit_code(monkeypatch, tmp_path, capsys):
    # Two of three found: 0.667 is below the like-for-like gate (0.711) and above the full one (0.65).
    store = FakeStore(ALL_HIT[:2])
    assert _run(monkeypatch, tmp_path, store)[0] == 4
    code, rows = _run(monkeypatch, tmp_path, store, "--gate", "full")
    printed = capsys.readouterr().out
    assert code == 0
    assert "GATE like-for-like: FAIL" in printed and "GATE full: PASS (hit@10 0.667 >= 0.650)" in printed
    assert "gate applied: full" in printed
    assert rows[0]["gate"]["applied"] == "full"
    # The gate values are parameters.
    code, _ = _run(monkeypatch, tmp_path, store, "--gate-min-hit10", "0.70", "--gate-tolerance", "0.05")
    assert code == 0
    assert "GATE like-for-like: PASS (hit@10 0.667 >= 0.650)" in capsys.readouterr().out
    assert _run(monkeypatch, tmp_path, store, "--gate", "full", "--gate-full-min", "0.7")[0] == 4


def test_doc_id_map_applied(monkeypatch, tmp_path):
    # A distractor whose production doc_id happens to be the eval id holds the span: it is no hit,
    # only the mapped production document counts.
    store = FakeStore(
        [
            (9, "acme-10k-fy2024", "Acme held cash of 4.2 billion at year end."),
            (8, "prod-other", "Beta issued notes of 8.5 billion in May."),
            *ALL_HIT[:1],
        ]
    )
    _, rows = _run(monkeypatch, tmp_path, store)
    report = rows[0]["report"]
    assert report["misses"] == ["q-beta", "q-gamma"]
    assert report["mrr_10"]["value"] == pytest.approx(1 / 3 / 3)  # Acme's mapped passage, at rank 3


def test_doc_id_map_with_a_null_is_refused(monkeypatch, tmp_path, capsys):
    store = FakeStore(ALL_HIT)
    code, _ = _run(monkeypatch, tmp_path, store, mapping={**MAP, "beta-10k-fy2023": None})
    err = capsys.readouterr().err
    assert code == 2
    assert "null production doc_id for beta-10k-fy2023" in err and "Traceback" not in err
    assert len(err.strip().splitlines()) == 1
    assert store.queries == []  # refused before any search


def test_a_mapped_filing_absent_from_the_collection_is_refused(monkeypatch, tmp_path, capsys):
    # An incomplete load or a typo in the map: scoring it as misses would fail (or pass) the gate wrongly.
    store = FakeStore(ALL_HIT, present={"prod-acme-24", "prod-gamma-22"})
    code, rows = _run(monkeypatch, tmp_path, store)  # --filters none, the gated run
    err = capsys.readouterr().err
    assert code == 2 and rows is None
    assert "beta-10k-fy2023" in err and "prod-beta-23" in err
    assert store.queries == []


def test_an_unexpected_error_keeps_its_traceback(monkeypatch, tmp_path):
    # Only input refusals become one line and exit 2: a bug raising a plain ValueError propagates.
    class Broken(FakeStore):
        def check_collection(self, *args, **kwargs):
            raise ValueError("internal bug")

    with pytest.raises(ValueError, match="internal bug"):
        _run(monkeypatch, tmp_path, Broken(ALL_HIT))


def test_doc_id_map_refuses_duplicate_keys(tmp_path):
    module = _script()
    path = tmp_path / "dup.json"
    path.write_text('{"acme-10k-fy2024": "a", "acme-10k-fy2024": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="acme-10k-fy2024.*twice"):
        module.load_doc_id_map(path)


def test_gate_warns_when_not_like_for_like(monkeypatch, tmp_path, capsys):
    store = FakeStore(ALL_HIT)
    # The synthetic question file is not the one the 0.741 was measured on.
    code, rows = _run(monkeypatch, tmp_path, store)
    printed = capsys.readouterr().out
    assert code == 0
    assert "WARNING: the questions file sha256" in printed
    assert any("sha256" in w for w in rows[0]["gate"]["warnings"])
    qpath, _ = _files(tmp_path)
    sha = __import__("hashlib").sha256(qpath.read_bytes()).hexdigest()
    code, rows = _run(monkeypatch, tmp_path, store, "--gate-reference-sha256", sha[:12], "--k", "12")
    printed = capsys.readouterr().out
    assert "WARNING: the questions file sha256" not in printed
    assert "WARNING: k = 12" in printed
    assert rows[0]["gate"]["warnings"] == [w for w in rows[0]["gate"]["warnings"] if "k = 12" in w]
    assert rows[0]["gate"]["like-for-like"]["k"] == 12


def test_doc_id_map_must_name_every_expected_filing_once(tmp_path):
    module = _script()
    qpath, mpath = _files(tmp_path, mapping={"acme-10k-fy2024": "prod-acme-24"})
    with pytest.raises(ValueError, match="beta-10k-fy2023"):
        module.check_doc_id_map(module.load_doc_id_map(mpath), load_questions(qpath))
    _, mpath = _files(tmp_path, mapping={**MAP, "gamma-10k-fy2022": "prod-acme-24"})
    with pytest.raises(ValueError, match="prod-acme-24"):
        module.load_doc_id_map(mpath)


def test_committed_doc_id_map_names_the_twenty_eval_filings():
    module = _script()
    root = Path(__file__).resolve().parent.parent
    mapping = json.loads((root / "eval" / "filings_v2_doc_ids.json").read_text(encoding="utf-8"))
    expected = {d for q in load_questions(root / "eval" / "filings_v2.jsonl") for d in q.expected_doc_ids}
    assert set(mapping) == expected and len(expected) == 20
    # Filled by the cloud pilot (2026-12-03): 20 production doc_ids, none null, none repeated.
    assert all(isinstance(value, str) and value.strip() for value in mapping.values())
    assert len(set(mapping.values())) == 20
    assert module.load_doc_id_map(root / "eval" / "filings_v2_doc_ids.json") == mapping


def test_filters_cik_year_built_from_question(tmp_path):
    module = _script()
    two = dict(QUESTIONS[0], id="q-two", expected_doc_ids=["acme-10k-fy2024", "beta-10k-fy2023"])
    qpath, _ = _files(tmp_path, [two])
    (question,) = load_questions(qpath)
    facts = {
        "acme-10k-fy2024": module.FilingFacts(cik="0000000001", year=2025),
        "beta-10k-fy2023": module.FilingFacts(cik="0000000002", year=2023),
    }
    assert module.question_filters(question, "none", facts) is None
    assert module.question_filters(question, "cik", facts) == SearchFilters(
        entity_values=["0000000001", "0000000002"]
    )
    assert module.question_filters(question, "cik+year", facts) == SearchFilters(
        entity_values=["0000000001", "0000000002"],
        date_from=datetime.date(2023, 1, 1),
        date_to=datetime.date(2025, 12, 31),
    )


def test_an_abstention_is_searched_without_derived_filters(monkeypatch, tmp_path, capsys):
    # It names no filing: there is no CIK to filter on, and an empty list would be refused.
    abstain = {"id": "abs-1", "question": "What did Acme pay in dividends?", "expected_behavior": "abstain",
               "expected_doc_ids": []}  # fmt: skip
    module = _script()
    qpath, _ = _files(tmp_path, [abstain])
    (question,) = load_questions(qpath)
    assert module.question_filters(question, "cik+year", {}) is None
    code, rows = _run(monkeypatch, tmp_path, FakeStore(ALL_HIT, FACTS), "--filters", "all",
                      questions=[*QUESTIONS, abstain])  # fmt: skip
    assert code == 0
    assert all(len(r["report"]["abstentions"]) == 1 for r in rows)


def test_filing_facts_read_from_the_collection():
    module = _script()
    store = FakeStore(ALL_HIT, FACTS)
    facts = module.filing_facts(store, COLLECTION, MAP)
    assert facts["acme-10k-fy2024"] == module.FilingFacts(cik="0000000001", year=2025)
    assert facts["gamma-10k-fy2022"] == module.FilingFacts(cik="0000000003", year=2023)
    with pytest.raises(ValueError, match="prod-missing"):
        module.filing_facts(store, COLLECTION, {"x-10k-fy2020": "prod-missing"})
    bad = FakeStore(ALL_HIT, {"p-year": {"entity_value": "1", "date": "2024"},
                              "p-cik": {"entity_value": 789019, "date": "2024-07-30"}})  # fmt: skip
    with pytest.raises(ValueError, match="p-year.*date '2024'"):
        module.filing_facts(bad, COLLECTION, {"y": "p-year"})
    with pytest.raises(ValueError, match="p-cik.*entity_value 789019"):
        module.filing_facts(bad, COLLECTION, {"c": "p-cik"})


def test_entity_values_filter_the_payload_field_entity_value():
    built = _qdrant_filter(SearchFilters(entity_values=["0000789019"]))
    (condition,) = built.must
    assert condition.key == "entity_value"
    assert condition.match == models.MatchAny(any=["0000789019"])


def test_filters_reach_the_store(monkeypatch, tmp_path):
    store = FakeStore(ALL_HIT, FACTS)
    _, rows = _run(monkeypatch, tmp_path, store, "--filters", "all")
    assert [(r["mode"], r["filters"]) for r in rows] == [("hybrid", k) for k in ("none", "cik", "cik+year")]
    per_row = 2 * len(QUESTIONS)  # a dense and a BM25 request per question
    unfiltered, cik, cik_year = (store.queries[i * per_row] for i in range(3))
    assert unfiltered["filter"] is None
    assert {c.key: c.match for c in cik["filter"].must} == {
        "entity_value": models.MatchAny(any=["0000000001"])
    }
    by_key = {c.key: c for c in cik_year["filter"].must if getattr(c, "key", None)}
    assert by_key["entity_value"].match == models.MatchAny(any=["0000000001"])
    assert "date_start" in str(cik_year["filter"])  # the bounds of the filing year (2025), on the intervals
    assert "datetime(2025, 12, 31" in repr(cik_year["filter"]) and "datetime(2025, 1, 1" in repr(
        cik_year["filter"]
    )


def test_mode_routing(monkeypatch, tmp_path):
    store = FakeStore(ALL_HIT, FACTS)
    _run(monkeypatch, tmp_path, store, "--mode", "all")
    assert store.checked == (COLLECTION, SPEC.dim, CollectionLayout())
    hybrid, dense = store.queries[: 2 * len(QUESTIONS)], store.queries[2 * len(QUESTIONS) :]
    assert [q["using"] for q in hybrid] == ["dense", "bm25"] * len(QUESTIONS)
    assert [q["using"] for q in dense] == ["dense"] * len(QUESTIONS)

    store = FakeStore(ALL_HIT, FACTS)
    code, rows = _run(monkeypatch, tmp_path, store, "--mode", "all", "--filters", "all")
    assert code == 0
    assert [(r["mode"], r["filters"]) for r in rows] == [
        (mode, kind) for mode in ("hybrid", "dense") for kind in ("none", "cik", "cik+year")
    ]
    gated = [r for r in rows if r["gate"] is not None]
    assert [(r["mode"], r["filters"]) for r in gated] == [("hybrid", "none")]
    assert all(r["chunks"] == len(ALL_HIT) for r in rows)


def test_dense_only_run_cannot_be_gated(monkeypatch, tmp_path):
    # The gate reads the hybrid unfiltered row: a run without it is refused before any search.
    with pytest.raises(SystemExit) as raised:
        _run(monkeypatch, tmp_path, FakeStore(ALL_HIT), "--mode", "dense")
    assert raised.value.code == 2


def test_local_mode_still_needs_the_filings_dir(tmp_path):
    module = _script()
    qpath, _ = _files(tmp_path)
    with pytest.raises(SystemExit) as raised:
        module.main([str(qpath)])
    assert raised.value.code == 2


def test_local_index_filters_entity_value_too():
    from rag_engine.local import _filter_sql

    clause, params = _filter_sql(SearchFilters(entity_values=["0000789019"]))
    assert "entity_value" in clause and params == ['["0000789019"]']


def test_end_to_end_on_a_local_qdrant_collection(monkeypatch, tmp_path, capsys):
    """The real store (qdrant-client's local mode): layout check, payload facts, filters, both modes."""
    from rag_engine.store import QdrantStore

    store = QdrantStore.local(tmp_path / "qdrant")
    try:
        layout = CollectionLayout()
        embedder, encoder = FakeEmbedder(SPEC), WordEncoder()
        store.ensure_collection(COLLECTION, SPEC.dim, layout=layout)
        points = [
            models.PointStruct(
                id=pid,
                vector={
                    layout.dense: embedder.encode_passage([text])[0].tolist(),
                    layout.sparse: encoder.encode_query(text),
                },
                payload={"doc_id": doc_id, "text": text, **FACTS[doc_id]},
            )
            for pid, doc_id, text in ALL_HIT
        ]
        store.upsert(COLLECTION, points)
        module = _script()
        monkeypatch.setattr(module, "qdrant_resources", lambda modes: (store, embedder, encoder))
        qpath, mpath = _files(tmp_path)
        out = tmp_path / "out.json"
        code = module.main(
            [str(qpath), "--qdrant-collection", COLLECTION, "--doc-id-map", str(mpath),
             "--mode", "all", "--filters", "all", "--json", str(out)]
        )  # fmt: skip
        rows = json.loads(out.read_text())
        from rag_engine.search import search

        def docs(filters):
            hits = search("cash", collection=COLLECTION, store=store, embedder=embedder, filters=filters,
                          layout=layout)  # fmt: skip
            return sorted(h.doc_id for h in hits)

        assert docs(SearchFilters(entity_values=["0000000001"])) == ["prod-acme-24"]
        year_2023 = SearchFilters(date_from="2023-01-01", date_to="2023-12-31")
        assert docs(year_2023) == ["prod-beta-23", "prod-gamma-22"]
    finally:
        store.client.close()
    assert code == 0  # three documents, k = 10: every passage is in every list
    assert len(rows) == 6 and all(r["report"]["hit_at_10"]["value"] == 1.0 for r in rows)
    assert "GATE like-for-like: PASS (hit@10 1.000 >= 0.711)" in capsys.readouterr().out


def _main_refused(monkeypatch, tmp_path, capsys, *, questions=None, mapping=None, extra=()):
    """Run the Qdrant mode on the given files; return the exit code and stderr."""
    module = _script()
    store = FakeStore(ALL_HIT)
    monkeypatch.setattr(module, "qdrant_resources", lambda modes: (store, FakeEmbedder(SPEC), WordEncoder()))
    qpath, mpath = _files(tmp_path)
    argv = [str(questions or qpath), "--qdrant-collection", COLLECTION, "--doc-id-map", str(mapping or mpath)]
    code = module.main([*argv, *extra])
    assert store.queries == []
    return code, capsys.readouterr().err


@pytest.mark.parametrize("content", ['{"acme-10k-fy2024": ', "not json", ""])
def test_a_malformed_doc_id_map_is_refused_in_one_line(monkeypatch, tmp_path, capsys, content):
    bad = tmp_path / "bad-map.json"
    bad.write_text(content, encoding="utf-8")
    code, err = _main_refused(monkeypatch, tmp_path, capsys, mapping=bad)
    assert code == 2 and "EvalInputError" in err and "bad-map.json" in err
    assert "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_a_missing_doc_id_map_is_refused_in_one_line(monkeypatch, tmp_path, capsys):
    code, err = _main_refused(monkeypatch, tmp_path, capsys, mapping=tmp_path / "absent.json")
    assert code == 2 and "EvalInputError" in err and "absent.json" in err
    assert len(err.strip().splitlines()) == 1


def test_a_missing_question_file_is_refused_in_one_line(monkeypatch, tmp_path, capsys):
    code, err = _main_refused(monkeypatch, tmp_path, capsys, questions=tmp_path / "absent.jsonl")
    assert code == 2 and "EvalInputError" in err and "absent.jsonl" in err
    assert len(err.strip().splitlines()) == 1


@pytest.mark.parametrize("sha", ["", "ada06", "  ", "xyz062c38036", "ada062c3803g"])
def test_the_reference_sha256_needs_twelve_hex_digits(monkeypatch, tmp_path, capsys, sha):
    with pytest.raises(SystemExit) as raised:
        _main_refused(monkeypatch, tmp_path, capsys, extra=("--gate-reference-sha256", sha))
    assert raised.value.code == 2 and "--gate-reference-sha256" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--gate-min-hit10", "--gate-tolerance", "--gate-full-min"])
def test_negative_gate_values_are_refused(monkeypatch, tmp_path, capsys, option):
    with pytest.raises(SystemExit) as raised:
        _main_refused(monkeypatch, tmp_path, capsys, extra=(option, "-0.1"))
    assert raised.value.code == 2 and option in capsys.readouterr().err


def test_a_full_sha256_and_upper_case_are_accepted(monkeypatch, tmp_path, capsys):
    module = _script()
    args = module.parser().parse_args(["q.jsonl", "--gate-reference-sha256", "ADA062C38036" + "0" * 52])
    assert args.gate_reference_sha256 == "ada062c38036" + "0" * 52
