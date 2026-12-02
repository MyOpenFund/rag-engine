"""The BM25 sparse encoder: terms shared by passages and queries, pinned files, no model download.

fastembed's BM25 has no weights: its "model" is a stopword list per language (and an empty
``config.json``). The unit tests therefore run the real fastembed code on a small directory of
fake files, pinned the way production pins the real ones, and download nothing. The real files
are exercised by the test marked ``models`` (``pytest -m models tests/test_sparse.py``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
from qdrant_client import models

import rag_engine.sparse as sparse_mod
from rag_engine.config import Settings
from rag_engine.embedding import ModelIntegrityError
from rag_engine.sparse import SPARSE_MODELS, FastembedBm25, SparseEncoder, SparseModel

REVISION = "0123456789abcdef0123456789abcdef01234567"
FILES = {"config.json": "{}", "english.txt": "the\nof\nand\n", "french.txt": "le\nla\nde\n"}


def _pin(directory: Path) -> dict[str, tuple[str, int]]:
    return {
        name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
        for name in FILES
        for path in [directory / name]
    }


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    """A pinned fake model: the files are in ``tmp_path``, nothing is fetched from the Hub."""
    for name, text in FILES.items():
        (tmp_path / name).write_text(text)
    table = {"Qdrant/bm25": SparseModel(revision=REVISION, files=_pin(tmp_path))}
    monkeypatch.setattr(sparse_mod, "SPARSE_MODELS", table)
    requests = []

    def fake_directory(name, known, cache_dir, only=None):
        requests.append((name, known.revision, cache_dir))
        return tmp_path

    monkeypatch.setattr(sparse_mod, "_pinned_model_dir", fake_directory)
    return tmp_path, requests


def encoder(**options):
    return FastembedBm25(revision=REVISION, **options)


def test_query_and_passage_share_terms(pinned):
    bm25 = encoder()
    (passage,) = bm25.encode_passages(["Capex rose in the third quarter"])
    query = bm25.encode_query("capex")
    assert set(query.indices) <= set(passage.indices)
    assert len(query.indices) == 1


def test_empty_text_gives_empty_vector(pinned):
    bm25 = encoder()
    assert bm25.encode_query("") == models.SparseVector(indices=[], values=[])
    assert bm25.encode_query("   ") == models.SparseVector(indices=[], values=[])
    assert bm25.encode_passages(["", "capex"])[0] == models.SparseVector(indices=[], values=[])
    # Only stopwords and punctuation: nothing is left to index.
    assert bm25.encode_passages(["the of and ..."])[0].indices == []


def test_no_passage_gives_no_vector(pinned):
    assert encoder().encode_passages([]) == []


def test_one_vector_per_passage_in_order(pinned):
    bm25 = encoder()
    vectors = bm25.encode_passages(["capex", "", "revenue growth"])
    assert [len(v.indices) for v in vectors] == [1, 0, 2]
    assert vectors[0] == bm25.encode_passages(["capex"])[0]


def test_vectors_are_plain_sorted_unique_python_numbers(pinned):
    bm25 = encoder()
    passage = bm25.encode_passages(["capex capex revenue growth revenue"])[0]
    for vector in (passage, bm25.encode_query("growth revenue")):
        assert isinstance(vector, models.SparseVector)
        assert all(type(i) is int for i in vector.indices)
        assert all(type(v) is float for v in vector.values)
        assert vector.indices == sorted(set(vector.indices))
        assert len(vector.indices) == len(vector.values)


def test_passage_values_are_term_frequencies_and_query_values_are_binary(pinned):
    bm25 = encoder()
    (passage,) = bm25.encode_passages(["capex capex capex revenue"])
    by_term = dict(zip(passage.indices, passage.values))
    capex, revenue = bm25.encode_query("capex").indices[0], bm25.encode_query("revenue").indices[0]
    assert by_term[capex] > by_term[revenue] > 0  # saturated term frequency: more occurrences, more weight
    assert bm25.encode_query("capex capex revenue").values == [1.0, 1.0]


def test_bm25_parameters_are_arguments(pinned):
    default = encoder().encode_passages(["capex"])[0].values
    saturated = encoder(k=3.0).encode_passages(["capex"])[0].values
    longer_average = encoder(avg_len=2048.0).encode_passages(["capex"])[0].values
    assert default != saturated and default != longer_average


def test_stopwords_and_stemming_follow_the_language(pinned):
    english = encoder()
    assert english.encode_query("the capex") == english.encode_query("capex")
    assert english.encode_query("filings") == english.encode_query("filing")
    french = encoder(language="french")
    assert french.encode_query("la capex") == french.encode_query("capex")
    assert french.encode_query("the capex") != french.encode_query("capex")


def test_encoding_is_deterministic(pinned):
    first, second = encoder(), encoder()
    text = "Capital expenditures were 12.5 billion in fiscal 2025"
    assert first.encode_passages([text]) == second.encode_passages([text]) == first.encode_passages([text])
    assert first.encode_query(text) == second.encode_query(text)


def test_model_directory_is_the_one_of_the_pinned_revision(pinned):
    _, requests = pinned
    encoder(cache_dir="/some/cache")
    assert requests == [("Qdrant/bm25", REVISION, "/some/cache")]


def test_the_default_model_directory_is_the_one_of_fastembed(pinned, monkeypatch):
    _, requests = pinned
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/fastembed")
    encoder()
    assert requests[0][2] == "/fastembed"


def test_a_file_that_is_not_the_pinned_one_is_refused(pinned):
    directory, _ = pinned
    (directory / "english.txt").write_text("the\nof\nand\ncapex\n")
    with pytest.raises(ModelIntegrityError, match=r"'english\.txt'"):
        encoder()


def test_every_pinned_file_is_checked_not_only_the_one_of_the_language(pinned):
    directory, _ = pinned
    (directory / "config.json").write_text('{"a": 1}')
    with pytest.raises(ModelIntegrityError, match=r"'config\.json'"):
        encoder()
    (directory / "config.json").write_text("{}")
    (directory / "french.txt").write_text("le\n")
    with pytest.raises(ModelIntegrityError, match=r"'french\.txt'"):
        encoder()


def test_a_missing_pinned_file_is_refused(pinned):
    directory, _ = pinned
    (directory / "english.txt").unlink()
    with pytest.raises(ModelIntegrityError, match=r"'english\.txt'"):
        encoder()


def test_an_unpinned_model_is_refused(pinned):
    with pytest.raises(ValueError, match=r"not in rag_engine\.sparse\.SPARSE_MODELS.*Qdrant/bm25"):
        encoder(model="someone/else-bm25")


def test_another_revision_than_the_pinned_one_is_refused(pinned):
    with pytest.raises(ValueError, match="revision"):
        FastembedBm25(revision="f" * 40)


def test_a_language_without_a_pinned_stopword_file_is_refused(pinned):
    with pytest.raises(ValueError, match="language 'klingon'"):
        encoder(language="klingon")
    with pytest.raises(ValueError, match="language 'german'"):
        encoder(language="german")  # supported by fastembed, but not pinned in this table


@pytest.mark.parametrize("options", [{"k": 0.0}, {"k": -1.0}, {"b": -0.1}, {"b": 1.1}, {"avg_len": 0.0}])
def test_bm25_parameters_are_validated(pinned, options):
    with pytest.raises(ValueError, match=next(iter(options))):
        encoder(**options)


def test_sparse_model_entry_is_validated():
    good = {"config.json": ("a" * 64, 2)}
    with pytest.raises(ValueError, match="revision"):
        SparseModel(revision="main", files=good)
    with pytest.raises(ValueError, match="files"):
        SparseModel(revision=REVISION, files={})
    with pytest.raises(ValueError, match=r"files\['config.json'\]"):
        SparseModel(revision=REVISION, files={"config.json": ("zz", 2)})
    with pytest.raises(ValueError, match=r"files has no entry for 'config\.json'"):
        SparseModel(revision=REVISION, files={"english.txt": ("a" * 64, 2)})
    with pytest.raises(ValueError, match="not the path of a file"):
        SparseModel(revision=REVISION, files={**good, "../x.txt": ("a" * 64, 2)})


def test_the_pinned_table_holds_the_default_model_and_the_settings_revision():
    settings = Settings()
    entry = SPARSE_MODELS[settings.sparse_model]
    assert entry.revision == settings.sparse_model_revision
    assert "config.json" in entry.files and "english.txt" in entry.files


def test_from_settings_reads_model_revision_and_cache(pinned):
    _, requests = pinned
    settings = Settings(sparse_model_revision=REVISION, model_cache="/the/cache")
    bm25 = FastembedBm25.from_settings(settings, language="french")
    assert requests == [("Qdrant/bm25", REVISION, "/the/cache")]
    assert bm25.language == "french"
    assert bm25.encode_query("capex").indices


def test_the_encoder_satisfies_the_protocol(pinned):
    assert isinstance(encoder(), SparseEncoder)


@pytest.mark.models
def test_real_model_is_deterministic():
    """The real, pinned files: downloaded once, verified, and the encoding is reproducible."""
    settings = Settings.from_env(os.environ)
    first = FastembedBm25.from_settings(settings)
    second = FastembedBm25.from_settings(settings)
    text = "Capital expenditures, or capex, were $12.5 billion; the company raised its capex outlook."
    passage = first.encode_passages([text])[0]
    assert passage.indices and passage == second.encode_passages([text])[0]
    assert first.encode_query("capex") == second.encode_query("capex")
    # A passage and a query holding the same word share its index, stemmed the same way.
    capex = first.encode_query("capex").indices
    assert len(capex) == 1 and capex[0] in passage.indices
    assert first.encode_query("Filings").indices == first.encode_query("filing").indices
    assert first.encode_query("the of and") == models.SparseVector(indices=[], values=[])
    assert first.encode_passages([""])[0] == models.SparseVector(indices=[], values=[])
