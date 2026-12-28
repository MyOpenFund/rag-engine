"""Settings of the engine, read from the environment on request.

Importing this module has no side effect: it reads no environment variable and loads no
``.env`` file. A caller that keeps its configuration in a ``.env`` file loads it itself, then
calls :meth:`Settings.from_env`.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields

from rag_engine.errors import RagEngineError

__all__ = ["BACKENDS", "DATE_FILTER_MODES", "NO_PREFIX", "ConfigError", "Settings", "valid_ocr_languages"]

BACKENDS = ("torch", "onnx")
#: How a date bound of a search is applied (``Settings.date_filter_mode``); the first is the default.
DATE_FILTER_MODES = ("auto", "interval", "legacy")
NO_PREFIX = "none"

#: Revision of ``Qdrant/bm25`` the engine pins (``Settings.sparse_model_revision``); the SHA-256 of its
#: files are in ``rag_engine.sparse.SPARSE_MODELS``, and a test keeps the two in step.
_SPARSE_MODEL_REVISION = "22b8d2af71a76161e18dd432d2cee0eefa66e412"

_ECHO_LIMIT = 80
_HEX = frozenset("0123456789abcdef")

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})
_OCR_LANGUAGES = re.compile(r"[A-Za-z][A-Za-z0-9_/-]*(\+[A-Za-z][A-Za-z0-9_/-]*)*")


class ConfigError(RagEngineError, ValueError):
    """A setting has an invalid value.

    The message names the environment variable of the setting and echoes the value, cut to
    80 characters. The Qdrant API key is the exception: its value is never echoed.

    A ``ValueError``, as it has always been, and a :class:`rag_engine.errors.RagEngineError`.
    """


def valid_ocr_languages(value: object) -> bool:
    """Whether ``value`` is a Tesseract language string the engine accepts.

    Accepted: language codes joined by ``+``, without any whitespace: ``"eng"``,
    ``"eng+fra"``, ``"chi_sim+eng"``, ``"script/Latin"``. Each code starts with a letter and
    holds letters, digits, ``_``, ``/`` and ``-``. Anything else is refused, a value that is
    not a string included.

    This is the one rule of the engine: :class:`Settings`, ``chunk_file`` and
    ``ingest_document`` all apply it, so a value is accepted or refused the same way
    wherever it enters. Whether each language is installed on the host is not checked here.
    """
    return isinstance(value, str) and _OCR_LANGUAGES.fullmatch(value) is not None


def _show(value: object) -> str:
    """``repr`` of a value for an error message, cut so a huge value cannot flood the logs."""
    try:
        text = repr(value)
    except Exception:  # noqa: BLE001 - e.g. an integer too large to print; never mask the ConfigError
        text = f"<{type(value).__name__}>"
    if len(text) > _ECHO_LIMIT:
        return text[:_ECHO_LIMIT] + "…"
    return text


def _text(environ: Mapping[str, str], name: str) -> str | None:
    """Stripped value of ``name``; ``None`` when the variable is unset or blank."""
    return environ.get(name, "").strip() or None


def _int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = _text(environ, name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name}={_show(environ[name])} is not an integer") from None


def _optional_int(environ: Mapping[str, str], name: str) -> int | None:
    """The integer in ``name``; ``None`` when the variable is unset or blank."""
    return None if _text(environ, name) is None else _int(environ, name, 0)


def _float(environ: Mapping[str, str], name: str, default: float) -> float:
    raw = _text(environ, name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name}={_show(environ[name])} is not a number") from None


def _bool(environ: Mapping[str, str], name: str, default: bool) -> bool:
    raw = _text(environ, name)
    if raw is None:
        return default
    text = raw.lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ConfigError(f"{name}={_show(environ[name])} is not a boolean (use true or false)")


def _backend(environ: Mapping[str, str], name: str, default: str) -> str:
    raw = _text(environ, name)
    if raw is None:
        return default
    backend = raw.lower()
    if backend not in BACKENDS:
        raise ConfigError(f"{name}={_show(environ[name])} is not one of {', '.join(BACKENDS)}")
    return backend


def _date_filter_mode(environ: Mapping[str, str], name: str, default: str) -> str:
    raw = _text(environ, name)
    if raw is None:
        return default
    mode = raw.lower()
    if mode not in DATE_FILTER_MODES:
        raise ConfigError(f"{name}={_show(environ[name])} is not one of {', '.join(DATE_FILTER_MODES)}")
    return mode


def _prefix(environ: Mapping[str, str], name: str, default: str) -> str:
    """Unset or empty: the default. ``none``: no prefix. Anything else: the value, verbatim."""
    raw = environ.get(name, "")
    if raw == "":
        return default
    if raw.strip().lower() == NO_PREFIX:
        return ""
    return raw


@dataclass(frozen=True, repr=False)
class Settings:
    """Every tunable of the engine, with its default.

    Build it from the environment with :meth:`from_env`, or directly with keyword arguments
    (tests, callers with their own configuration system). Both paths raise
    :class:`ConfigError` on an invalid value, and apply the same range checks. They differ in
    how lenient they are about the form of a value:

    * :meth:`from_env` parses text: it strips surrounding whitespace, reads integers, numbers
      and booleans from their text form, lower-cases the backend, and replaces a blank value by
      the default. The two prefixes have their own rule, given below.
    * Direct construction takes values as they are and converts nothing: an integer must be an
      ``int`` (not a ``bool``, a ``float`` or a numeric string), ``qdrant_https`` must be a
      ``bool`` (the string ``"false"`` is refused, it would be truthy), ``parity_min`` must be
      a ``float`` (not an ``int``, a ``bool`` or a numeric string), ``qdrant_timeout``,
      ``qdrant_keepalive_expiry``, ``date_filter_refresh`` and ``date_filter_retry`` must be an
      ``int`` or a ``float`` (not a ``bool`` or a numeric string), ``onnx_threads`` must be an
      ``int`` or ``None``,
      every other field must be a ``str``, ``backend`` must be exactly ``"torch"`` or ``"onnx"``, and
      ``date_filter_mode`` exactly ``"auto"``, ``"interval"`` or ``"legacy"``. Strings are
      not stripped. An empty or whitespace-only ``qdrant_host`` or ``model_name`` is
      refused; an empty or whitespace-only
      ``qdrant_api_key`` or ``model_cache`` becomes ``None``.

    The API key is never printed: ``repr()`` and ``str()`` show ``qdrant_api_key=<set>`` or
    ``qdrant_api_key=<unset>``, and no error message echoes it. It is still a plain attribute,
    and ``dataclasses.asdict`` returns it.

    Qdrant connection (same variable names and defaults as the engine this package replaces,
    so existing ``.env`` files keep working):

    ``qdrant_host`` — ``QDRANT_HOST``, default ``"localhost"``
        Host name or address of the Qdrant server.
    ``qdrant_port`` — ``QDRANT_PORT``, default ``6333``
        HTTP port of the Qdrant server, 1 to 65535.
    ``qdrant_api_key`` — ``QDRANT_API_KEY``, default ``None``
        API key, stripped when read from the environment. ``None`` (unset or blank) for a
        server without authentication.
    ``qdrant_https`` — ``QDRANT_HTTPS``, default ``False``
        Whether to connect over TLS. True values: ``1``, ``true``, ``yes``, ``on``; false
        values: ``0``, ``false``, ``no``, ``off``, blank (case-insensitive). The store always
        passes it to the client explicitly: left undecided, the Qdrant client turns TLS on as
        soon as an API key is set.
    ``qdrant_timeout`` — ``RAG_ENGINE_QDRANT_TIMEOUT``, default ``60``
        Seconds a request to Qdrant may take before the client gives up: a positive, finite
        number. :class:`rag_engine.store.QdrantStore` reads it when it is built from the
        settings; a ``timeout`` given to the store explicitly wins. qdrant-client counts in
        whole seconds and rounds a fraction up. A search service that must answer fast
        lowers it; a writer of large batches may need the default.
    ``qdrant_write_retries`` — ``RAG_ENGINE_QDRANT_WRITE_RETRIES``, default ``1``
        How many times :class:`rag_engine.store.QdrantStore` sends a write again (an upsert
        batch, ``delete_other_points``, ``set_payload``), or a read (a search, a scroll, a count,
        the look at a collection), when the server closed the connection without answering
        (``httpx.RemoteProtocolError``, "Server disconnected without sending a response"): an
        integer, 0 or more; ``0`` never retries. Qdrant closes an idle keep-alive connection
        after about 5 s, and a request sent on it in that instant gets this error. Point ids are
        deterministic, so sending a write again is harmless. No other error is retried.
    ``qdrant_keepalive_expiry`` — ``RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY``, default ``4``
        Seconds an idle connection stays in the client's pool before it is dropped: zero or a
        positive, finite number. Below Qdrant's 5 s, so the client never reuses a connection
        the server is about to close. Not used with an injected client, nor for ``localhost``
        and ``127.0.0.1``, where qdrant-client keeps no idle connection at all.

    Embedding model:

    ``model_name`` — ``RAG_ENGINE_MODEL``, default ``"intfloat/multilingual-e5-base"``
        Name of the embedding model.
    ``model_dim`` — ``RAG_ENGINE_DIM``, default ``768``
        Dimension of the vectors the model produces, at least 1. Must match the collection.
    ``passage_prefix`` — ``RAG_ENGINE_PASSAGE_PREFIX``, default ``"passage: "``
        Text put in front of every chunk before it is embedded; the trailing space is part
        of the default. In the environment: an unset or empty variable gives the default
        (a compose file that passes an unset variable through delivers the empty string, and
        must not silently remove the prefix); the value ``none`` (case-insensitive, surrounding
        whitespace ignored) means "no prefix" and gives the empty string; any other value is
        taken verbatim, whitespace included, so a whitespace-only value is a prefix made of
        that whitespace. In direct construction the string is the prefix as it is: ``""`` is
        "no prefix" and ``"none"`` is the literal text. A prefix that differs from the one the
        collection was built with produces vectors that do not match it.
    ``query_prefix`` — ``RAG_ENGINE_QUERY_PREFIX``, default ``"query: "``
        Text put in front of every search query before it is embedded. Same rules as
        ``passage_prefix``.
    ``backend`` — ``RAG_ENGINE_BACKEND``, default ``"torch"``
        Embedding backend, ``torch`` or ``onnx``. Case-insensitive and stripped in the
        environment; matched exactly in direct construction.
    ``model_cache`` — ``RAG_ENGINE_MODEL_CACHE``, default ``None``
        Directory where model files are stored. ``None`` (unset or blank) leaves the
        backend's own default.
    ``onnx_threads`` — ``RAG_ENGINE_ONNX_THREADS``, default ``None``
        Number of threads the ``onnx`` backend runs inference on, at least 1. ``None`` (unset
        or blank) lets the ONNX runtime decide: one thread per physical core of the host. The
        runtime does not see the CPU limit of a container: there, set this to the limit (2 for
        ``--cpus=2``), or inference is slowed down by more threads than CPUs. The ``torch``
        backend does not read it.
    ``sparse_model`` — ``RAG_ENGINE_SPARSE_MODEL``, default ``"Qdrant/bm25"``
        Name of the sparse (BM25) model that fills the ``bm25`` vector of a hybrid collection
        (:class:`rag_engine.sparse.FastembedBm25`). Only a model of ``rag_engine.sparse.SPARSE_MODELS``
        can be loaded: its files are pinned and hash-verified. Not empty.
    ``sparse_model_revision`` — ``RAG_ENGINE_SPARSE_MODEL_REVISION``, default the pinned revision
        Commit of the Hugging Face repository of ``sparse_model`` the files are taken from: 40
        lower-case hexadecimal digits. It must be the revision of the entry of
        ``rag_engine.sparse.SPARSE_MODELS``: the encoder refuses another one, since the table
        holds the hashes of that revision only. The files are fetched into ``model_cache``.
    ``sparse_language`` — ``RAG_ENGINE_SPARSE_LANGUAGE``, default ``"english"``
        Language of the stopwords and of the stemmer of the BM25 encoder, lower-cased in the
        environment. **The BM25 parameters below belong to the collection, not to a call:** passages
        and queries must be encoded with the same values, or the indices (language, token length) or
        the weights (``k``, ``b``, ``avg_len``) no longer match. They are read from here by
        ``FastembedBm25.from_settings``, and ``FastembedBm25.parameters`` lists them for recording.
    ``sparse_k`` — ``RAG_ENGINE_SPARSE_K``, default ``1.2``
        Saturation of the term frequency of BM25, a finite number above 0.
    ``sparse_b`` — ``RAG_ENGINE_SPARSE_B``, default ``0.75``
        Weight of the length of the passage, from 0 to 1.
    ``sparse_avg_len`` — ``RAG_ENGINE_SPARSE_AVG_LEN``, default ``256.0``
        Average length of a passage, in **stemmed non-stopword words** (not model tokens), above 0.
        Check the mean of the corpus before changing it.
    ``sparse_token_max_length`` — ``RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH``, default ``40``
        Words longer than this many characters are dropped, at least 1.
    ``parity_min`` — ``RAG_ENGINE_PARITY_MIN``, default ``0.999``
        Smallest cosine accepted between the vectors the ``torch`` and ``onnx`` backends give
        for the same text, above 0 and at most 1. The engine itself never reads it: it is the
        tolerance of the parity test (``tests/test_parity.py``, marker ``models``), to compare
        with what :func:`rag_engine.embedding.cosine_parity` returns.

    Ingestion:

    ``batch_size`` — ``RAG_ENGINE_BATCH_SIZE``, default ``100``
        Number of points sent to Qdrant per write, at least 1. It sizes the writes only: the
        chunks of a document are all embedded in one call, whatever this value. The default
        is the value of the engine this package replaces.
    ``ocr_languages`` — ``RAG_ENGINE_OCR_LANGUAGES``, default ``"eng"``
        Tesseract languages used when a page is read by OCR: language codes joined by ``+``,
        for example ``"eng+fra"`` (the rule is :func:`valid_ocr_languages`). Nothing reads
        this setting behind the caller's back: the caller passes it on, as
        ``ingest_document(..., ocr_languages=settings.ocr_languages)``. This is the value
        format of the engine this package replaces. That engine had no variable for it: it
        listed every language file found in the ``TESSDATA_PREFIX`` directory, and fell back
        to ``"eng"``. There is therefore no older variable name to fall back to, and
        ``ENABLE_OCR`` / ``TESSDATA_PREFIX`` are not read here: neither holds a language list.

    Search:

    ``search_limit`` — ``RAG_ENGINE_SEARCH_LIMIT``, default ``10``
        Number of hits returned when the caller gives no limit, at least 1.
    ``search_max_limit`` — ``RAG_ENGINE_SEARCH_MAX_LIMIT``, default ``50``
        Largest limit a caller may ask for, at least 1 and not below ``search_limit``.
    ``date_filter_mode`` — ``RAG_ENGINE_DATE_FILTER_MODE``, default ``"auto"``
        How a date bound of a search is applied, one of :data:`DATE_FILTER_MODES`.
        ``interval``: a chunk passes when the interval it is dated to (``date_start`` to
        ``date_end``) overlaps the range. ``legacy``: a chunk passes when its ``date`` is in
        the range, as before the intervals existed. ``auto``: ``interval`` on a collection
        where ``date_start`` and ``date_end`` are both indexed, ``legacy`` on any other one;
        the collection is asked, and the answer kept for ``date_filter_refresh`` seconds.
        Case-insensitive and stripped in the environment; matched exactly in direct
        construction. Like the limits, nothing reads it behind the caller's back: the caller
        passes it on, as ``search(..., date_filter_mode=settings.date_filter_mode)``. The
        ``rag-engine eval`` command does not pass it: an evaluation runs in ``auto``.
    ``date_filter_refresh`` — ``RAG_ENGINE_DATE_FILTER_REFRESH``, default ``300``
        Seconds the answer to "does this collection have the interval indexes?" is kept by a
        store before it is asked again (``auto`` only): zero or a positive, finite number.
        It bounds the time a long-lived search service takes to follow a collection whose
        indexes were created while it runs. ``0`` asks before every search with a date
        bound. The caller passes it on, as
        ``search(..., date_filter_refresh=settings.date_filter_refresh)``.
    ``date_filter_retry`` — ``RAG_ENGINE_DATE_FILTER_RETRY``, default ``30``
        Seconds a store waits before it tries again to read a collection it could not read
        (``auto`` only): zero or a positive, finite number. While the collection cannot be
        read, a search with a date bound is still served, with the last answer the store had
        for that collection, or with the ``legacy`` filter when it never had one; no search
        in between sends the read again. ``0`` tries before every search with a date bound.
        A read that times out costs one search the timeout of the store
        (``qdrant_timeout``) each time it is tried: on a search service keep that timeout
        short. The caller passes it on, as
        ``search(..., date_filter_retry=settings.date_filter_retry)``.

    In the environment, an unset or blank variable gives the default (a blank placeholder
    copied from a template is not an error). The two prefixes follow their own rule above:
    only an unset or empty variable gives the default, a whitespace-only one is a prefix.
    """

    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    qdrant_https: bool = False
    model_name: str = "intfloat/multilingual-e5-base"
    model_dim: int = 768
    passage_prefix: str = "passage: "
    query_prefix: str = "query: "
    backend: str = "torch"
    batch_size: int = 100
    ocr_languages: str = "eng"
    search_limit: int = 10
    search_max_limit: int = 50
    model_cache: str | None = None
    parity_min: float = 0.999
    onnx_threads: int | None = None
    qdrant_timeout: float = 60.0
    qdrant_write_retries: int = 1
    qdrant_keepalive_expiry: float = 4.0
    date_filter_mode: str = "auto"
    date_filter_refresh: float = 300.0
    date_filter_retry: float = 30.0
    sparse_model: str = "Qdrant/bm25"
    sparse_model_revision: str = _SPARSE_MODEL_REVISION
    sparse_language: str = "english"
    sparse_k: float = 1.2
    sparse_b: float = 0.75
    sparse_avg_len: float = 256.0
    sparse_token_max_length: int = 40

    def __post_init__(self) -> None:
        self._check_types()
        if not 1 <= self.qdrant_port <= 65535:
            raise ConfigError(f"QDRANT_PORT={_show(self.qdrant_port)} is not a port (1 to 65535)")
        for name, value in (
            ("RAG_ENGINE_DIM", self.model_dim),
            ("RAG_ENGINE_BATCH_SIZE", self.batch_size),
            ("RAG_ENGINE_SEARCH_LIMIT", self.search_limit),
            ("RAG_ENGINE_SEARCH_MAX_LIMIT", self.search_max_limit),
        ):
            if value < 1:
                raise ConfigError(f"{name}={_show(value)} must be at least 1")
        if self.qdrant_write_retries < 0:
            raise ConfigError(
                f"RAG_ENGINE_QDRANT_WRITE_RETRIES={_show(self.qdrant_write_retries)} must be 0 or more"
            )
        if self.onnx_threads is not None and self.onnx_threads < 1:
            raise ConfigError(f"RAG_ENGINE_ONNX_THREADS={_show(self.onnx_threads)} must be at least 1")
        for name, value in (
            ("QDRANT_HOST", self.qdrant_host),
            ("RAG_ENGINE_MODEL", self.model_name),
            ("RAG_ENGINE_SPARSE_MODEL", self.sparse_model),
        ):
            if not value.strip():
                raise ConfigError(f"{name}={_show(value)} must not be empty")
        if self.backend not in BACKENDS:
            raise ConfigError(f"RAG_ENGINE_BACKEND={_show(self.backend)} is not one of {', '.join(BACKENDS)}")
        if len(self.sparse_model_revision) != 40 or set(self.sparse_model_revision) - _HEX:
            raise ConfigError(
                f"RAG_ENGINE_SPARSE_MODEL_REVISION={_show(self.sparse_model_revision)} is not a commit "
                "(40 lower-case hexadecimal digits)"
            )
        if not self.sparse_language.strip():
            raise ConfigError(f"RAG_ENGINE_SPARSE_LANGUAGE={_show(self.sparse_language)} must not be empty")
        for name, value, ok in (
            ("RAG_ENGINE_SPARSE_K", self.sparse_k, lambda v: v > 0),
            ("RAG_ENGINE_SPARSE_B", self.sparse_b, lambda v: 0 <= v <= 1),
            ("RAG_ENGINE_SPARSE_AVG_LEN", self.sparse_avg_len, lambda v: v > 0),
        ):
            try:
                usable = math.isfinite(value) and ok(value)
            except OverflowError:
                usable = False
            if not usable:
                raise ConfigError(f"{name}={_show(value)} is out of range (see Settings)")
        if self.sparse_token_max_length < 1:
            raise ConfigError(
                f"RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH={_show(self.sparse_token_max_length)} must be at least 1"
            )
        if not valid_ocr_languages(self.ocr_languages):
            raise ConfigError(
                f"RAG_ENGINE_OCR_LANGUAGES={_show(self.ocr_languages)} is not a list of Tesseract "
                "language codes joined by '+' (for example 'eng+fra')"
            )
        if not 0.0 < self.parity_min <= 1.0:  # a NaN fails both comparisons
            raise ConfigError(f"RAG_ENGINE_PARITY_MIN={_show(self.parity_min)} must be above 0 and at most 1")
        try:
            usable = math.isfinite(self.qdrant_timeout) and self.qdrant_timeout > 0
        except OverflowError:  # an integer too large to be a float
            usable = False
        if not usable:
            raise ConfigError(
                f"RAG_ENGINE_QDRANT_TIMEOUT={_show(self.qdrant_timeout)} must be a positive number of seconds"
            )
        if self.date_filter_mode not in DATE_FILTER_MODES:
            raise ConfigError(
                f"RAG_ENGINE_DATE_FILTER_MODE={_show(self.date_filter_mode)} is not one of "
                f"{', '.join(DATE_FILTER_MODES)}"
            )
        for name, value in (
            ("RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY", self.qdrant_keepalive_expiry),
            ("RAG_ENGINE_DATE_FILTER_REFRESH", self.date_filter_refresh),
            ("RAG_ENGINE_DATE_FILTER_RETRY", self.date_filter_retry),
        ):
            try:
                usable = math.isfinite(value) and value >= 0
            except OverflowError:  # an integer too large to be a float
                usable = False
            if not usable:
                raise ConfigError(f"{name}={_show(value)} must be zero or a positive number of seconds")
        if self.search_limit > self.search_max_limit:
            raise ConfigError(
                f"RAG_ENGINE_SEARCH_LIMIT={_show(self.search_limit)} is above "
                f"RAG_ENGINE_SEARCH_MAX_LIMIT={_show(self.search_max_limit)}"
            )

    def _check_types(self) -> None:
        """Refuse a value of the wrong type; turn a blank optional string into ``None``."""
        for name, value in (
            ("QDRANT_HOST", self.qdrant_host),
            ("RAG_ENGINE_MODEL", self.model_name),
            ("RAG_ENGINE_PASSAGE_PREFIX", self.passage_prefix),
            ("RAG_ENGINE_QUERY_PREFIX", self.query_prefix),
            ("RAG_ENGINE_BACKEND", self.backend),
            ("RAG_ENGINE_OCR_LANGUAGES", self.ocr_languages),
            ("RAG_ENGINE_DATE_FILTER_MODE", self.date_filter_mode),
            ("RAG_ENGINE_SPARSE_MODEL", self.sparse_model),
            ("RAG_ENGINE_SPARSE_MODEL_REVISION", self.sparse_model_revision),
            ("RAG_ENGINE_SPARSE_LANGUAGE", self.sparse_language),
        ):
            if not isinstance(value, str):
                raise ConfigError(f"{name}={_show(value)} must be a string, not {type(value).__name__}")
        for name, value in (
            ("QDRANT_PORT", self.qdrant_port),
            ("RAG_ENGINE_DIM", self.model_dim),
            ("RAG_ENGINE_BATCH_SIZE", self.batch_size),
            ("RAG_ENGINE_SEARCH_LIMIT", self.search_limit),
            ("RAG_ENGINE_SEARCH_MAX_LIMIT", self.search_max_limit),
            ("RAG_ENGINE_QDRANT_WRITE_RETRIES", self.qdrant_write_retries),
        ):
            if type(value) is not int:  # a bool is an int subclass, and is not a count
                raise ConfigError(f"{name}={_show(value)} must be an integer, not {type(value).__name__}")
        if self.onnx_threads is not None and type(self.onnx_threads) is not int:
            raise ConfigError(
                f"RAG_ENGINE_ONNX_THREADS={_show(self.onnx_threads)} must be an integer or None, "
                f"not {type(self.onnx_threads).__name__}"
            )
        if type(self.qdrant_https) is not bool:
            raise ConfigError(
                f"QDRANT_HTTPS={_show(self.qdrant_https)} must be a boolean (True or False), "
                f"not {type(self.qdrant_https).__name__}"
            )
        for name, value in (
            ("RAG_ENGINE_SPARSE_K", self.sparse_k),
            ("RAG_ENGINE_SPARSE_B", self.sparse_b),
            ("RAG_ENGINE_SPARSE_AVG_LEN", self.sparse_avg_len),
        ):
            if type(value) not in (int, float):  # a bool is not a number here
                raise ConfigError(
                    f"{name}={_show(value)} must be a number (an int or a float), not {type(value).__name__}"
                )
        if type(self.sparse_token_max_length) is not int:
            raise ConfigError(
                f"RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH={_show(self.sparse_token_max_length)} must be an "
                f"integer, not {type(self.sparse_token_max_length).__name__}"
            )
        if type(self.parity_min) is not float:
            raise ConfigError(
                f"RAG_ENGINE_PARITY_MIN={_show(self.parity_min)} must be a float, "
                f"not {type(self.parity_min).__name__}"
            )
        if type(self.qdrant_timeout) not in (int, float):  # a bool is an int subclass, not a duration
            raise ConfigError(
                f"RAG_ENGINE_QDRANT_TIMEOUT={_show(self.qdrant_timeout)} must be a number of seconds "
                f"(an int or a float), not {type(self.qdrant_timeout).__name__}"
            )
        for name, value in (
            ("RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY", self.qdrant_keepalive_expiry),
            ("RAG_ENGINE_DATE_FILTER_REFRESH", self.date_filter_refresh),
            ("RAG_ENGINE_DATE_FILTER_RETRY", self.date_filter_retry),
        ):
            if type(value) not in (int, float):  # a bool is not a duration
                raise ConfigError(
                    f"{name}={_show(value)} must be a number of seconds (an int or a float), "
                    f"not {type(value).__name__}"
                )
        if self.qdrant_api_key is not None:
            if not isinstance(self.qdrant_api_key, str):
                # The value is deliberately left out: it may be the key in another form.
                raise ConfigError(
                    f"QDRANT_API_KEY must be a string or None, not {type(self.qdrant_api_key).__name__}"
                )
            if not self.qdrant_api_key.strip():
                object.__setattr__(self, "qdrant_api_key", None)
        if self.model_cache is not None:
            if not isinstance(self.model_cache, str):
                raise ConfigError(
                    f"RAG_ENGINE_MODEL_CACHE={_show(self.model_cache)} must be a string or None, "
                    f"not {type(self.model_cache).__name__}"
                )
            if not self.model_cache.strip():
                object.__setattr__(self, "model_cache", None)

    def __repr__(self) -> str:
        """Every field and its value, except the API key: only whether one is set."""
        parts = []
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "qdrant_api_key":
                parts.append(f"{field.name}={'<unset>' if value is None else '<set>'}")
            else:
                parts.append(f"{field.name}={value!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Read the settings from ``environ`` (default: ``os.environ``, read at call time).

        Raises :class:`ConfigError` naming the variable and its value when one is invalid.
        The value is echoed as it was set, cut to 80 characters; the API key is never echoed.
        """
        env = os.environ if environ is None else environ
        return cls(
            qdrant_host=_text(env, "QDRANT_HOST") or cls.qdrant_host,
            qdrant_port=_int(env, "QDRANT_PORT", cls.qdrant_port),
            qdrant_api_key=_text(env, "QDRANT_API_KEY"),
            qdrant_https=_bool(env, "QDRANT_HTTPS", cls.qdrant_https),
            model_name=_text(env, "RAG_ENGINE_MODEL") or cls.model_name,
            model_dim=_int(env, "RAG_ENGINE_DIM", cls.model_dim),
            passage_prefix=_prefix(env, "RAG_ENGINE_PASSAGE_PREFIX", cls.passage_prefix),
            query_prefix=_prefix(env, "RAG_ENGINE_QUERY_PREFIX", cls.query_prefix),
            backend=_backend(env, "RAG_ENGINE_BACKEND", cls.backend),
            batch_size=_int(env, "RAG_ENGINE_BATCH_SIZE", cls.batch_size),
            ocr_languages=_text(env, "RAG_ENGINE_OCR_LANGUAGES") or cls.ocr_languages,
            search_limit=_int(env, "RAG_ENGINE_SEARCH_LIMIT", cls.search_limit),
            search_max_limit=_int(env, "RAG_ENGINE_SEARCH_MAX_LIMIT", cls.search_max_limit),
            model_cache=_text(env, "RAG_ENGINE_MODEL_CACHE"),
            parity_min=_float(env, "RAG_ENGINE_PARITY_MIN", cls.parity_min),
            onnx_threads=_optional_int(env, "RAG_ENGINE_ONNX_THREADS"),
            qdrant_timeout=_float(env, "RAG_ENGINE_QDRANT_TIMEOUT", cls.qdrant_timeout),
            qdrant_write_retries=_int(env, "RAG_ENGINE_QDRANT_WRITE_RETRIES", cls.qdrant_write_retries),
            qdrant_keepalive_expiry=_float(
                env, "RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY", cls.qdrant_keepalive_expiry
            ),
            date_filter_mode=_date_filter_mode(env, "RAG_ENGINE_DATE_FILTER_MODE", cls.date_filter_mode),
            date_filter_refresh=_float(env, "RAG_ENGINE_DATE_FILTER_REFRESH", cls.date_filter_refresh),
            date_filter_retry=_float(env, "RAG_ENGINE_DATE_FILTER_RETRY", cls.date_filter_retry),
            sparse_model=_text(env, "RAG_ENGINE_SPARSE_MODEL") or cls.sparse_model,
            sparse_model_revision=_text(env, "RAG_ENGINE_SPARSE_MODEL_REVISION") or cls.sparse_model_revision,
            sparse_language=(_text(env, "RAG_ENGINE_SPARSE_LANGUAGE") or cls.sparse_language).lower(),
            sparse_k=_float(env, "RAG_ENGINE_SPARSE_K", cls.sparse_k),
            sparse_b=_float(env, "RAG_ENGINE_SPARSE_B", cls.sparse_b),
            sparse_avg_len=_float(env, "RAG_ENGINE_SPARSE_AVG_LEN", cls.sparse_avg_len),
            sparse_token_max_length=_int(
                env, "RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH", cls.sparse_token_max_length
            ),
        )
