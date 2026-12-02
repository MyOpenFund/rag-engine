"""Sparse BM25 vectors for the ``bm25`` vector of a hybrid collection.

The hybrid collection (:class:`rag_engine.store.CollectionLayout`) holds, next to the dense
vector, a sparse vector named ``bm25`` with the ``idf`` modifier: **the server computes the
inverse document frequency, the client sends only the part that depends on the text itself.**
fastembed's ``Qdrant/bm25`` does exactly that, with no weights to load:

* a **passage** is lower-cased, stripped of punctuation, split in words, filtered of the
  stopwords of its language, stemmed (Snowball), and each distinct term gets the saturated
  term frequency ``f * (k + 1) / (f + k * (1 - b + b * |d| / avg_len))``, where ``f`` is the
  number of occurrences of the term in the passage and ``|d|`` the number of its terms;
* a **query** goes through the same tokenisation and gives each distinct term the weight 1.0;
* a term is its index: the absolute value of the 32-bit MurmurHash3 of the stemmed word, so
  that a passage and a query holding the same word share an index with no vocabulary file.

:class:`FastembedBm25` encodes passages with ``passage_embed`` and queries with ``query_embed``
(the two are not interchangeable: a query is binary, a passage is not).

**The files are pinned and verified, as those of the dense ONNX model are.** The "model" is
``config.json`` (an empty object) and one stopword list per language: they decide the terms, so
the vectors. :data:`SPARSE_MODELS` names the Hugging Face revision and the SHA-256 and size of
every file; they are fetched into the model cache (``Settings.model_cache``) and each is hashed
before fastembed reads it (:class:`rag_engine.embedding.ModelIntegrityError` on a difference).
Importing this module is light; ``fastembed`` is imported when an encoder is built.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from qdrant_client import models

from rag_engine.embedding import (
    ModelIntegrityError,
    _file_sha256,
    _is_hexadecimal,
    _is_repository_path,
    _keep_the_runtime_quiet,
    _onnx_cache_dir,
    _pinned_model_dir,
)

if TYPE_CHECKING:
    from rag_engine.config import Settings

__all__ = ["SPARSE_MODELS", "FastembedBm25", "SparseEncoder", "SparseModel"]

logger = logging.getLogger(__name__)

_SPARSE_EXTRA = (
    "the sparse encoder needs the 'fastembed' package: "
    "install it with: pip install 'myopenfund-rag-engine[onnx]'"
)


@dataclass(frozen=True)
class SparseModel:
    """One sparse model the engine vouches for: the revision and the hash of every file read.

    ``revision``
        Commit of the Hugging Face repository (40 lower-case hexadecimal digits, never a
        branch or a tag, which can move).
    ``files``
        Path of every file fastembed reads, inside the repository, to ``(sha256, size)``. It
        must hold ``config.json``. The stopword list of a language is ``<language>.txt``: an
        encoder can be built for the languages listed here only.
    ``hf``
        Hugging Face repository holding the files; ``None`` for the model name itself.
    """

    revision: str
    files: Mapping[str, tuple[str, int]]
    hf: str | None = None

    def __post_init__(self) -> None:
        if not _is_hexadecimal(self.revision, 40):
            raise ValueError(
                f"SparseModel: revision must be 40 lower-case hexadecimal digits, got {self.revision!r}"
            )
        if not isinstance(self.files, Mapping) or not self.files:
            raise ValueError(
                "SparseModel: files must be a non-empty mapping from a path to (sha256, size), "
                f"got {self.files!r}"
            )
        for name, value in self.files.items():
            if not _is_repository_path(name):
                raise ValueError(
                    f"SparseModel: files: {name!r} is not the path of a file inside the repository"
                )
            if (
                not isinstance(value, (tuple, list))
                or len(value) != 2
                or not _is_hexadecimal(value[0], 64)
                or type(value[1]) is not int
                or value[1] < 1
            ):
                raise ValueError(
                    f"SparseModel: files[{name!r}] must be (sha256, size): 64 lower-case hexadecimal "
                    f"digits and a number of bytes of at least 1, got {value!r}"
                )
        if "config.json" not in self.files:
            raise ValueError("SparseModel: files has no entry for 'config.json'")
        ordered = {name: (self.files[name][0], self.files[name][1]) for name in sorted(self.files)}
        object.__setattr__(self, "files", MappingProxyType(ordered))

    def __hash__(self) -> int:
        return hash((self.revision, tuple(self.files.items()), self.hf))

    @property
    def languages(self) -> tuple[str, ...]:
        """The languages whose stopword list is pinned."""
        return tuple(name[:-4] for name in self.files if name.endswith(".txt") and "/" not in name)


SPARSE_MODELS: Mapping[str, SparseModel] = MappingProxyType(
    {
        # The repository Qdrant/bm25 at the commit the files below were hashed at (downloaded
        # once, hashed with sha256sum; see the CHANGELOG). Only the stopword lists of the
        # languages fastembed's BM25 supports and the repository has are listed (Tamil has none).
        # Do not change the revision or a hash without re-reading the stopwords and re-indexing:
        # a term that is no longer a stopword changes the vectors of a collection.
        "Qdrant/bm25": SparseModel(
            revision="22b8d2af71a76161e18dd432d2cee0eefa66e412",
            files={
                "config.json": ("44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a", 2),
                "arabic.txt": ("0df01c0a184d8c15077c6f0ee70e25e0c0308d827b92b14a19f5f819a0c465d0", 6348),
                "danish.txt": ("1bedc9cf5a8830dacf8c4ee0d8b301f0801861756ad0d504431d01047f961b0c", 424),
                "dutch.txt": ("e5a2a7c390fe3ad0c0a132586ed11492b635d66a1f426cd89677f80b07bc76a6", 453),
                "english.txt": ("019f104ba2ed07436d05f9cdd3383034ad66014edc27fc651f837e1a038b6451", 936),
                "finnish.txt": ("952af766edc9b8e7ddc877fc464cbd94b91754b5621fdfdd7020568fd4813fcd", 1579),
                "french.txt": ("58ac7f7c074b70dc0fc86f6fcf40b2c227e9f95627e90e57971d5cce1e30e2e9", 813),
                "german.txt": ("f0c25acd7ec02a31f6679d9664ec5222ca846fdbc58db96160f4e7c0ddb0f7ea", 1362),
                "greek.txt": ("7a97c6dc81144f7e8fcfe976025954ca3731f78a75d1fd86aa87f261fd195dae", 2167),
                "hungarian.txt": ("64a68b5ebaa616b25bd976ac915c326f2ea8cce8b59a0ac8c5728b980ae4fb0c", 1227),
                "italian.txt": ("293d7841f198e4012f49e8e5653c3bfd073a58cea1259fa2c0fcec894167b628", 1654),
                "norwegian.txt": ("f7e5b42208ccf1b1f282f9e0f8570e464272762bda5718b6b26750f510a688dc", 851),
                "portuguese.txt": ("6e7b98378c6b728266a83ebf035d927abf16b9e0d815d6204d81d90d896bcc9b", 1286),
                "romanian.txt": ("0ab53d21cbde00c6bf367706a0243c646140ba564cce7e83ac33d80f8923e957", 1910),
                "russian.txt": ("1743191192b4a4f77fcc216499455dc00c1b8626fdd407076a8deefff80e3d59", 1235),
                "spanish.txt": ("6125eadf28ba664a60bf4296147bcbd40b80be93670056fdb229960ac15e2310", 2176),
                "swedish.txt": ("2a9d9d756bc4257d49329994f805c712cd5ab6746162e2082752238766c1c0c8", 559),
                "turkish.txt": ("f2c7f0c2bd3dba42da700776266831853a3b5f1207fada5c15207334109abb57", 260),
            },
        ),
    }
)
"""The sparse models :class:`FastembedBm25` pins: for each name, one revision and its file hashes."""


@runtime_checkable
class SparseEncoder(Protocol):
    """What the hybrid ingestion and search need to fill and query the ``bm25`` vector."""

    def encode_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        """One sparse vector per text, in order. A text without any term gives an empty vector."""
        ...

    def encode_query(self, text: str) -> models.SparseVector:
        """The sparse vector of a search query (every term weighs 1.0)."""
        ...


def _vector(embedding: Any) -> models.SparseVector:
    """A fastembed ``SparseEmbedding`` as a Qdrant vector: plain numbers, indices ascending."""
    pairs = sorted(zip((int(i) for i in embedding.indices), (float(v) for v in embedding.values)))
    return models.SparseVector(indices=[i for i, _ in pairs], values=[v for _, v in pairs])


def _verify(name: str, known: SparseModel, directory: Path) -> None:
    """Hash every pinned file of ``directory``; the first one that differs is refused."""
    for file, (expected, expected_size) in known.files.items():
        path = directory / file
        try:
            found, size = _file_sha256(path)
        except OSError as exc:
            raise ModelIntegrityError(
                f"sparse model {name!r}: the pinned file {file!r} cannot be read from {os.fspath(path)!r} "
                f"({type(exc).__name__}: {exc}); revision {known.revision} of {known.hf or name!r}"
            ) from exc
        if found != expected or size != expected_size:
            raise ModelIntegrityError(
                f"sparse model {name!r}: the file {file!r} in the model cache, {os.fspath(path)!r}, is not "
                f"the pinned one. Expected sha256 {expected} ({expected_size} bytes), revision "
                f"{known.revision} of {known.hf or name!r}; found sha256 {found} ({size} bytes). The "
                f"terms of the vectors depend on it, so the model is not loaded. If the file is damaged, "
                f"delete {os.path.realpath(path)!r} and it is downloaded again; if the model is meant to "
                "change, rag_engine.sparse.SPARSE_MODELS is updated and the collections re-indexed"
            )


class FastembedBm25:
    """BM25 sparse encoder on fastembed's ``Qdrant/bm25`` (extra ``myopenfund-rag-engine[onnx]``).

    ``model``
        Name of an entry of :data:`SPARSE_MODELS` (``Settings.sparse_model``). Another name is a
        ``ValueError``: its files would not be pinned.
    ``revision``
        Commit the files are taken from (``Settings.sparse_model_revision``). It must be the
        revision of the entry of ``model``: the table holds the hashes of that revision only.
    ``language``
        Language of the stopword list and of the Snowball stemmer, ``"english"`` by default.
        Passages and queries are tokenised the same way. The language must be one whose
        stopword file the entry pins.
    ``cache_dir``
        Directory the files are fetched into (``Settings.model_cache``); ``None`` for fastembed's
        own default (``FASTEMBED_CACHE_PATH``, else a folder under the temporary directory).
    ``k``
        Saturation of the term frequency, above 0 (fastembed's default, 1.2). The larger it is,
        the longer a term keeps gaining weight with each occurrence.
    ``b``
        Weight of the length of the passage, from 0 (ignored) to 1 (full normalisation); 0.75.
    ``avg_len``
        Average number of terms of a passage in the corpus, above 0; 256.0 is fastembed's
        default. It counts **stemmed non-stopword words**, not model (e5) tokens: check the mean
        of the corpus in those words before changing it. The server computes the IDF but not this
        length: a corpus of much shorter or longer chunks should say so here. It changes the
        vectors of the passages, so it must be the same for a whole collection.

    ``token_max_length``
        Words longer than this many characters are dropped, at least 1; 40 (fastembed's default).

    **``language``, ``k``, ``b``, ``avg_len`` and ``token_max_length`` belong to the collection**:
    passages and queries must use the same values. :attr:`parameters` lists them with the model
    and its revision, so that they can be recorded with a collection and compared later;
    :meth:`from_settings` reads them from the ``sparse_*`` settings.

    A passage vector is one weight per distinct term, a query vector gives each distinct term
    the weight 1.0; both list their indices in ascending order. A text without any term (empty,
    stopwords only) gives ``SparseVector(indices=[], values=[])``. Nothing here reads the
    environment: use :meth:`from_settings` to build an encoder from the settings.
    """

    def __init__(
        self,
        *,
        revision: str,
        model: str = "Qdrant/bm25",
        language: str = "english",
        cache_dir: str | os.PathLike[str] | None = None,
        k: float = 1.2,
        b: float = 0.75,
        avg_len: float = 256.0,
        token_max_length: int = 40,
    ) -> None:
        known = SPARSE_MODELS.get(model)
        if known is None:
            raise ValueError(
                f"sparse model {model!r} is not in rag_engine.sparse.SPARSE_MODELS "
                f"({', '.join(sorted(SPARSE_MODELS))}): its files are not pinned, so it is not loaded"
            )
        if revision != known.revision:
            raise ValueError(
                f"sparse model {model!r}: revision {revision!r} is not the pinned one, {known.revision}; "
                "the hashes of rag_engine.sparse.SPARSE_MODELS are those of that revision"
            )
        if f"{language}.txt" not in known.files:
            raise ValueError(
                f"sparse model {model!r}: language {language!r} has no pinned stopword file "
                f"(pinned languages: {', '.join(known.languages)})"
            )
        if not (isinstance(k, (int, float)) and k > 0):
            raise ValueError(f"FastembedBm25: k must be a number above 0, got {k!r}")
        if not (isinstance(b, (int, float)) and 0 <= b <= 1):
            raise ValueError(f"FastembedBm25: b must be a number from 0 to 1, got {b!r}")
        if not (isinstance(avg_len, (int, float)) and avg_len > 0):
            raise ValueError(f"FastembedBm25: avg_len must be a number above 0, got {avg_len!r}")
        if type(token_max_length) is not int or token_max_length < 1:
            raise ValueError(
                f"FastembedBm25: token_max_length must be an integer of at least 1, got {token_max_length!r}"
            )
        _keep_the_runtime_quiet()  # fastembed imports the ONNX runtime
        try:
            from fastembed import SparseTextEmbedding
        except ImportError as exc:
            raise ImportError(_SPARSE_EXTRA) from exc
        self.model_name = model
        self.revision = known.revision
        self.language = language
        self.k, self.b, self.avg_len = float(k), float(b), float(avg_len)
        self.token_max_length = token_max_length
        cache = _onnx_cache_dir(cache_dir)
        directory = _pinned_model_dir(model, known, cache)  # type: ignore[arg-type]
        _verify(model, known, directory)
        logger.info(
            "Loading sparse model %s (revision %s, %d files verified, language %s)",
            model,
            known.revision,
            len(known.files),
            language,
        )
        # specific_model_path: fastembed reads this directory and downloads nothing.
        self._model = SparseTextEmbedding(
            model,
            cache_dir=cache,
            specific_model_path=os.fspath(directory),
            language=language,
            k=self.k,
            b=self.b,
            avg_len=self.avg_len,
            token_max_length=self.token_max_length,
        )

    @classmethod
    def from_settings(cls, settings: Settings, **options: Any) -> FastembedBm25:
        """Build the encoder of ``settings.sparse_model`` at ``settings.sparse_model_revision``.

        The files are cached in ``settings.model_cache``; ``language``, ``k``, ``b``, ``avg_len`` and
        ``token_max_length`` come from the ``sparse_*`` settings. ``options`` (those names and
        ``cache_dir``) given explicitly win.
        """
        options.setdefault("cache_dir", settings.model_cache)
        options.setdefault("language", settings.sparse_language)
        options.setdefault("k", settings.sparse_k)
        options.setdefault("b", settings.sparse_b)
        options.setdefault("avg_len", settings.sparse_avg_len)
        options.setdefault("token_max_length", settings.sparse_token_max_length)
        return cls(model=settings.sparse_model, revision=settings.sparse_model_revision, **options)

    @property
    def parameters(self) -> dict[str, Any]:
        """What the vectors depend on: model, revision, language, ``k``, ``b``, ``avg_len``, token length.

        A new dict at every call, to record with a collection and compare at ingest and search time.
        """
        return {
            "model": self.model_name,
            "revision": self.revision,
            "language": self.language,
            "k": self.k,
            "b": self.b,
            "avg_len": self.avg_len,
            "token_max_length": self.token_max_length,
        }

    def encode_passages(self, texts: Sequence[str]) -> list[models.SparseVector]:
        """One vector per passage, in order: the saturated term frequency of each distinct term.

        ``texts`` is a sequence of strings; a bare ``str`` raises ``TypeError`` (it would be read
        character by character).
        """
        if isinstance(texts, str):
            raise TypeError("encode_passages takes a sequence of texts, not a single str: use encode_query")
        if not texts:
            return []
        return [_vector(e) for e in self._model.passage_embed(list(texts))]

    def encode_query(self, text: str) -> models.SparseVector:
        """The vector of a query: each distinct term of the text weighs 1.0."""
        (embedding,) = self._model.query_embed(text)
        return _vector(embedding)
