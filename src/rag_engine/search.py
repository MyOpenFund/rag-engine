"""Search what was ingested: a dense cosine search (or a hybrid one), narrowed by filters on the payload.

``search`` embeds the query, asks Qdrant for the closest chunks that pass the filters and
returns them as :class:`Hit` objects, best first. The filters are a :class:`SearchFilters`,
checked when it is built: a filter that could be read in two ways is refused instead of
being guessed. :meth:`SearchFilters.from_mapping` builds one from a parsed JSON object.

This module imports no embedding backend and no parser: the embedder is given by the caller,
and ``torch`` is never imported unless the torch backend is built. It imports the store, and
so ``qdrant-client``, which may itself load ``fastembed`` (and with it the ONNX runtime) when
that package is installed.
"""

from __future__ import annotations

import datetime
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

from qdrant_client import models

from .config import DATE_FILTER_MODES, Settings
from .embedding import Embedder
from .errors import RagEngineError
from .sparse import SparseEncoder
from .store import CollectionLayout, QdrantStore

__all__ = [
    "DATE_FILTER_MODES",
    "QUERY_FORMS",
    "QUERY_NORMALIZATION",
    "SEARCH_MODES",
    "Hit",
    "SearchError",
    "SearchFilters",
    "is_searchable",
    "search",
]

#: The Unicode form a query is put in before it is embedded (``normalize_query=True``): the
#: form the text of the chunks is embedded in (``Chunk.embedded_text``).
QUERY_NORMALIZATION = "NFKD"

#: The forms a query may be put in (``query_form``): ``"NFKD"`` for the chunks of the v1 and v2
#: profiles, ``"NFKC"`` for those of v3 and of the labels derived from it, ``"v3+..."``
#: (:data:`rag_engine.chunking.UNICODE_FORMS`).
QUERY_FORMS = ("NFKD", "NFKC")


def _check_query_form(query_form: object, normalize_query: bool, error: type[Exception]) -> str:
    """``query_form`` if it is one of :data:`QUERY_FORMS`, else ``error``; refused, too, when it
    is not the default and ``normalize_query`` is off (it would be ignored)."""
    if not isinstance(query_form, str) or query_form not in QUERY_FORMS:
        raise error(f"query_form must be one of {', '.join(QUERY_FORMS)}, got {query_form!r}")
    if not normalize_query and query_form != QUERY_NORMALIZATION:
        raise error(f"query_form={query_form!r} needs normalize_query=True: the query is not normalised")
    return query_form


#: The ``mode`` values of :func:`search`.
SEARCH_MODES = ("dense", "hybrid")

_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ONE_DAY = datetime.timedelta(days=1)

# The fields of SearchFilters that hold a list of accepted values, in the order of the filter.
_LIST_FIELDS = (
    ("source_codes", "source_code"),
    ("doc_types", "doc_type"),
    ("languages", "language"),
    ("doc_ids", "doc_id"),
    ("entity_values", "entity_value"),
)


class SearchError(RagEngineError, ValueError):
    """A search was asked with an argument or a filter that cannot be used as it is."""


def _encodable(text: str) -> bool:
    """Whether ``text`` can be written as UTF-8: false for a string that holds a lone surrogate."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _not_encodable(name: str, verb: str, text: str) -> SearchError:
    # ascii(): the message can itself be encoded, whatever the string holds.
    return SearchError(
        f"{name} {verb} a string that cannot be encoded as UTF-8 (a lone surrogate, as a JSON "
        f"escape such as \\ud800 gives): {text!a}"
    )


def is_searchable(text: str, *, normalized: bool = False) -> bool:
    """Whether ``text`` holds something to search for: the rule :func:`search` applies to a query.

    True when ``text`` holds at least one letter, number, symbol or punctuation mark (Unicode
    general categories L, N, S and P), in any script; false for a string made only of
    combining marks, of invisible or control characters and of spaces, and for an empty one.

    With ``normalized=True`` the question is asked of ``text`` put in
    :data:`QUERY_NORMALIZATION`, the form a query is embedded in when ``normalize_query`` is
    on (the answer is the same in NFKC, the other ``query_form``): the spacing form of a
    diacritic (``"\u00a8"``, ``"\u00b4"``) is a symbol as given and becomes a space and a
    combining mark. :func:`search` refuses a query unless both
    ``is_searchable(query)`` and, with ``normalize_query=True``,
    ``is_searchable(query, normalized=True)`` hold; a caller that holds many queries can
    check them all before the first search.
    """
    if normalized:
        text = unicodedata.normalize(QUERY_NORMALIZATION, text)
    return any(unicodedata.category(character)[0] in "LNSP" for character in text)


def _values(name: str, value: object) -> tuple[str, ...] | None:
    """One list field of the filters as a tuple without duplicates; ``SearchError`` otherwise."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        # A bare string is a sequence too: it would be read as one value per character.
        raise SearchError(
            f"{name} must be a list of strings, got the single string {value!r}: write [{value!r}]"
        )
    if not isinstance(value, (list, tuple, set, frozenset)):
        raise SearchError(f"{name} must be a list of strings or None, got {type(value).__name__}")
    if not value:
        raise SearchError(
            f"{name} is an empty list, which could mean 'match nothing' as well as 'no restriction': "
            "use None for no restriction"
        )
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise SearchError(f"{name} must hold non-blank strings, got {item!r}")
        if not _encodable(item):
            raise _not_encodable(name, "holds", item)
    ordered = sorted(value) if isinstance(value, (set, frozenset)) else value
    return tuple(dict.fromkeys(ordered))


def _day(name: str, value: object) -> datetime.date | None:
    """One date bound as a ``datetime.date``; ``SearchError`` for anything but a full date."""
    if value is None:
        return None
    # A datetime is a date too, but its time of day and its time zone would be dropped.
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return value
    if isinstance(value, str) and _DATE.fullmatch(value):
        try:
            return datetime.date.fromisoformat(value)
        except ValueError:
            raise SearchError(f"{name} is not a date of the calendar: {value!r}") from None
    raise SearchError(
        f"{name} must be a datetime.date or a string written YYYY-MM-DD (a full date, e.g. '2016-03-10'), "
        f"got {value!r}"
    )


def _midnight(day: datetime.date) -> datetime.datetime:
    return datetime.datetime(day.year, day.month, day.day, tzinfo=datetime.timezone.utc)


@dataclass(frozen=True)
class SearchFilters:
    """Which chunks a search may return. Every field is optional; ``None`` does not restrict.

    ``source_codes``, ``doc_types``, ``languages``, ``doc_ids``
        Accepted values of the payload fields ``source_code``, ``doc_type``, ``language`` and
        ``doc_id``: a list (or tuple, or set) of non-blank strings, compared exactly, as they
        are (case and surrounding whitespace included).
    ``date_from``, ``date_to``
        Bounds on the date of the document, **both inclusive**: a ``datetime.date`` or a
        string written exactly ``YYYY-MM-DD``.
    ``include_undated``
        ``True`` to let a chunk without any date pass the date bounds as well; ``False``,
        the default, leaves it out. A boolean and nothing else. **Without a date bound it
        changes nothing.**
    ``corpus``
        The one accepted value of the payload field ``corpus``: a non-blank string.
    ``entity_values``
        Accepted values of the payload field ``entity_value``, the identifier of the entity a
        document is about (a company's CIK in the company-filings collections, where
        ``entity_scheme`` is ``cik``): a list of non-blank strings, compared exactly, like
        ``doc_ids``.

    How they combine:

    - the fields are combined with AND: a chunk must pass every field that is set;
    - the values of one list are combined with OR: a chunk passes when its value is any of
      them;
    - a value no chunk carries is not an error: the search returns nothing;
    - a chunk whose payload lacks a filtered field does not pass that field.

    Refused at construction, with a :class:`SearchError`:

    - a bare string where a list is expected (``source_codes="ecb"``): it would be read as
      one value per character. Write ``["ecb"]``;
    - **an empty list**: it could mean "match nothing" as well as "no restriction", and the
      two give opposite results. ``None`` is the only way to write "no restriction";
    - a blank or non-string value in a list, a blank or non-string ``corpus``;
    - a value of a list, or a ``corpus``, that cannot be encoded as UTF-8: a string holding a
      lone surrogate, which a JSON escape such as ``"\\ud800"`` gives. No payload holds such a
      value, and the Qdrant client could not send it;
    - a date bound that is not a full date: ``"2016"``, ``"2016-03"``, ``"10/03/2016"``, a
      date with a time, a ``datetime.datetime``, a number, a day that does not exist;
    - ``date_from`` after ``date_to``;
    - an ``include_undated`` that is not ``True`` or ``False``: ``1``, ``"true"``, ``None``
      given to the constructor.

    Dates. A bound is a whole day in UTC, the time zone Qdrant reads a stored date without
    time in: ``date_from="2016-03-10"`` starts at 2016-03-10T00:00:00Z, and
    ``date_to="2016-03-10"`` includes everything up to the end of that day, so a document
    stored as ``2016-03-10`` or as ``2016-03-10T15:30:00Z`` passes both. What a bound is
    compared with depends on the ``date_filter_mode`` of the search (:func:`search` has the
    exact conditions):

    - ``legacy``: the payload field ``date``. A chunk passes when its date is a day of the
      range. A document known to the month or to the year is stored at the first day of its
      period, and is found there only.
    - ``interval``: the interval the chunk is dated to, ``date_start`` to ``date_end``
      (:func:`rag_engine.schema.date_interval`). A chunk passes when that interval and the
      range have at least one day in common: a document of July 2016 passes
      ``date_from="2016-07-14", date_to="2016-07-14"``, and a document of the year 2016
      passes any range that touches 2016. A chunk that has a readable ``date`` and no
      interval yet (written before schema v2 and not upgraded) still passes as in
      ``legacy``.

    **As soon as one bound is set, a chunk without a readable date is left out, unless**
    ``include_undated`` **is true**: no ``date`` key, a null, an empty string, or a partial
    date such as ``2016-03`` or ``2016`` (the engine stores no interval for those either).
    With ``include_undated=True`` those chunks pass every date bound, in both modes; the
    dated chunks outside the range are still left out.

    The filters are stored in a fixed form, whatever was given: the lists as tuples without
    duplicates, the dates as ``datetime.date``. The object is immutable and hashable, and a
    list given by the caller is neither kept nor changed.
    """

    source_codes: tuple[str, ...] | None = None
    doc_types: tuple[str, ...] | None = None
    languages: tuple[str, ...] | None = None
    doc_ids: tuple[str, ...] | None = None
    date_from: datetime.date | None = None
    date_to: datetime.date | None = None
    corpus: str | None = None
    include_undated: bool = False
    entity_values: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for name, _key in _LIST_FIELDS:
            object.__setattr__(self, name, _values(name, getattr(self, name)))
        for name in ("date_from", "date_to"):
            object.__setattr__(self, name, _day(name, getattr(self, name)))
        if self.date_from is not None and self.date_to is not None and self.date_from > self.date_to:
            raise SearchError(
                f"date_from ({self.date_from.isoformat()}) is after date_to ({self.date_to.isoformat()})"
            )
        if self.corpus is not None and (not isinstance(self.corpus, str) or not self.corpus.strip()):
            raise SearchError(f"corpus must be a non-blank string or None, got {self.corpus!r}")
        if self.corpus is not None and not _encodable(self.corpus):
            raise _not_encodable("corpus", "is", self.corpus)
        if type(self.include_undated) is not bool:  # 1, "true", "false": not guessed
            raise SearchError(f"include_undated must be True or False, got {self.include_undated!r}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SearchFilters:
        """The filters written as a mapping, such as a parsed JSON object.

        For a caller that receives its filters as data: the arguments of a tool of an MCP
        server, the ``filters`` of a question file::

            SearchFilters.from_mapping({"source_codes": ["ecb"], "date_from": "2016-03-01"})

        The keys are the names of the fields. A key that is missing, or whose value is
        ``None`` (a JSON ``null``), is not set; an empty mapping restricts nothing. The
        values follow the rules of the constructor, and are refused with the same
        :class:`SearchError`: ``include_undated`` is a JSON ``true`` or ``false``, never
        ``1`` or ``"true"``.

        **A key that is not a field is refused**, with a :class:`SearchError` that names
        every unknown key and lists the fields: a misspelt filter must not be ignored, and
        ``SearchFilters(**mapping)`` would raise a bare ``TypeError`` for it. Anything but a
        mapping is a :class:`SearchError` too. The mapping is neither kept nor changed.
        """
        if not isinstance(mapping, Mapping):
            raise SearchError(
                "filters must be a mapping of filter names to values (a JSON object), "
                f"got {type(mapping).__name__}"
            )
        names = [field.name for field in fields(cls)]
        unknown = [key for key in mapping if key not in names]
        if unknown:
            raise SearchError(
                f"unknown filter{'' if len(unknown) == 1 else 's'} {', '.join(repr(key) for key in unknown)} "
                f"(the filters are: {', '.join(names)})"
            )
        return cls(**{name: value for name, value in mapping.items() if value is not None})


def _readable(key: str) -> models.FieldCondition:
    """The points whose ``key`` holds a date Qdrant reads, whatever the date.

    Written as "on or after 0001-01-01T00:00:00Z", the first instant ``datetime`` has. A
    stored date before it would not count as readable; Qdrant reads none (it refuses the
    year 0000 and negative years), and neither does the engine.
    """
    first = _midnight(datetime.date.min)
    return models.FieldCondition(key=key, range=models.DatetimeRange(gte=first))


def _date_in_range(filters: SearchFilters) -> models.FieldCondition:
    """The legacy condition: the payload field ``date`` is a day of the range."""
    # The bounds are sent as datetimes with their time zone, never as text: given the
    # string "2016", qdrant-client reads a Unix timestamp and matches almost everything.
    lower = _midnight(filters.date_from) if filters.date_from is not None else None
    # Inclusive upper bound = strictly before the next day at 00:00 UTC. A stored date
    # may carry a time ("2016-03-10T15:30:00Z"); "lte 2016-03-10" would mean midnight
    # and leave that document out of its own day, and "lte 23:59:59.999999" depends on
    # the precision dates are stored with. "lt the next day" depends on neither.
    upper = None
    if filters.date_to is not None and filters.date_to < datetime.date.max:
        upper = _midnight(filters.date_to + _ONE_DAY)
    if lower is not None or upper is not None:
        return models.FieldCondition(key="date", range=models.DatetimeRange(gte=lower, lt=upper))
    # date_to is the last day of the calendar and has no next day: every readable
    # date passes, and a chunk without one is still left out.
    return _readable("date")


def _interval_overlaps(filters: SearchFilters) -> models.Filter:
    """The interval condition: ``date_start`` to ``date_end`` has a day in common with the range."""
    # Both fields are stored at midnight UTC and date_end is the last day, included: the
    # overlap of two closed intervals of days is two comparisons, with both bounds included.
    must: list[models.Condition] = []
    if filters.date_to is not None:
        must.append(
            models.FieldCondition(
                key="date_start", range=models.DatetimeRange(lte=_midnight(filters.date_to))
            )
        )
    if filters.date_from is not None:
        must.append(
            models.FieldCondition(
                key="date_end", range=models.DatetimeRange(gte=_midnight(filters.date_from))
            )
        )
    return models.Filter(must=must)


def _date_condition(filters: SearchFilters, intervals: bool) -> models.Condition:
    """What the date bounds of ``filters`` ask of a point, in interval or in legacy mode."""
    in_range = _date_in_range(filters)
    if not intervals:
        if not filters.include_undated:
            return in_range  # the filter of payload schema v1, as it has always been sent
        return models.Filter(should=[in_range, models.Filter(must_not=[_readable("date")])])
    # The legacy condition stays in the union: a point written before schema v2, which has a
    # date and no interval yet, must not disappear when the indexes are created before the
    # points are upgraded. For a point that has its interval the union adds nothing: the day
    # its date falls on is always inside its interval.
    should: list[models.Condition] = [_interval_overlaps(filters), in_range]
    if filters.include_undated:
        should.append(models.Filter(must_not=[_readable("date_start"), _readable("date")]))
    return models.Filter(should=should)


def _qdrant_filter(filters: SearchFilters | None, *, intervals: bool = False) -> models.Filter | None:
    """The Qdrant filter of ``filters``; ``None`` when nothing restricts the search.

    ``intervals`` chooses how the date bounds are applied: on ``date_start`` and ``date_end``
    (``True``) or on ``date`` alone (``False``, the filter of payload schema v1).
    """
    if filters is None:
        return None
    must: list[models.Condition] = []
    if filters.corpus is not None:
        must.append(models.FieldCondition(key="corpus", match=models.MatchValue(value=filters.corpus)))
    for name, key in _LIST_FIELDS:
        accepted = getattr(filters, name)
        if accepted is not None:
            must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(accepted))))
    if filters.date_from is not None or filters.date_to is not None:
        must.append(_date_condition(filters, intervals))
    return models.Filter(must=must) if must else None


def _uses_intervals(store: QdrantStore, collection: str, mode: str, refresh: float, retry: float) -> bool:
    """Whether a date bound is applied to the intervals, for ``mode`` on ``collection``."""
    if mode == "auto":
        return store.uses_date_intervals(collection, max_age=refresh, retry_after=retry)
    return mode == "interval"


def _seconds(name: str, value: object) -> float:
    try:
        usable = type(value) in (int, float) and math.isfinite(value) and value >= 0  # type: ignore[arg-type]
    except OverflowError:  # an integer too large to be a float
        usable = False
    if not usable:
        raise SearchError(f"{name} must be zero or a positive number of seconds, got {value!r}")
    return value  # type: ignore[return-value]


@dataclass(frozen=True)
class Hit:
    """One chunk returned by :func:`search`.

    ``text``
        The text of the chunk, as stored.
    ``score``
        Cosine similarity between the query and the chunk; higher is closer. For a
        ``mode="hybrid"`` search it is the fused Reciprocal Rank Fusion score instead.
    ``doc_id``, ``title``, ``date``, ``source_code``, ``doc_type``, ``language``, ``corpus``
        The payload values of the same name, as stored (``date`` is the publication date, a
        string). ``None`` for a key the payload does not have.
    ``page``
        Page the chunk starts on, counted from 0; ``None`` for a document without pages.
    ``chunk_number``
        0-based position of the chunk in its document.
    ``point_id``
        Id of the point in Qdrant.
    ``payload``
        The whole payload of the point, for the keys that have no field here (``year``,
        ``filename``, ``ingestion_date``, ``sha256``, ``date_precision``, ``date_kind``,
        ``date_start``, ``date_end``, ...). ``date`` alone does not say how precise it is: a
        document of the year 2016 is stored as ``2016-01-01`` with a ``date_precision`` of
        ``year``. It is a plain dict owned by the
        hit; because of it a hit is not hashable.
    """

    text: str | None
    score: float
    doc_id: str | None
    title: str | None
    date: str | None
    source_code: str | None
    doc_type: str | None
    language: str | None
    page: int | None
    chunk_number: int | None
    corpus: str | None
    point_id: int | str
    payload: Mapping[str, Any]

    def to_dict(self, *, include_payload: bool = False) -> dict[str, Any]:
        """The hit as a new dict, ready for ``json.dumps``.

        It holds every field but ``payload``, in the order of the class; ``point_id`` is an
        integer, or a string for a UUID id. ``include_payload=True`` adds a copy of the
        payload under ``"payload"`` (it repeats ``text``, and is as JSON-ready as what was
        stored).
        """
        result = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "payload"}
        if include_payload:
            result["payload"] = dict(self.payload)
        return result


_PAYLOAD_FIELDS = (
    "text",
    "doc_id",
    "title",
    "date",
    "source_code",
    "doc_type",
    "language",
    "page",
    "chunk_number",
    "corpus",
)


def _hit(point: Any) -> Hit:
    payload = dict(point.payload or {})
    point_id = point.id if isinstance(point.id, int) else str(point.id)
    return Hit(
        score=float(point.score),
        point_id=point_id,
        payload=payload,
        **{name: payload.get(name) for name in _PAYLOAD_FIELDS},
    )


def _rrf_fuse(rankings: Sequence[Sequence[int | str]], rrf_k: int) -> list[tuple[int | str, float]]:
    """Reciprocal Rank Fusion: ``(id, score)`` best first, ``score = sum(1 / (rrf_k + rank))``.

    One ranking per list, best first, ranks counted from 1. The one rule of both the local
    index and the hybrid search of Qdrant. Ties keep the order of first appearance: the order of
    the first list, then that of the next lists (``sorted`` is stable).
    """
    scores: dict[int | str, float] = {}
    for ranking in rankings:
        for rank, ident in enumerate(ranking, start=1):
            scores[ident] = scores.get(ident, 0.0) + 1.0 / (rrf_k + rank)
    return [(ident, scores[ident]) for ident in sorted(scores, key=lambda ident: -scores[ident])]


def _limit(name: str, value: object) -> int:
    if type(value) is not int or value < 1:  # a bool is an int subclass, and is not a count
        raise SearchError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def search(
    query: str,
    *,
    collection: str,
    store: QdrantStore,
    embedder: Embedder,
    filters: SearchFilters | None = None,
    limit: int | None = None,
    max_limit: int | None = None,
    normalize_query: bool = True,
    date_filter_mode: str | None = None,
    date_filter_refresh: float | None = None,
    date_filter_retry: float | None = None,
    layout: CollectionLayout | None = None,
    sparse: SparseEncoder | None = None,
    mode: str = "dense",
    candidates: int = 50,
    rrf_k: int = 60,
    query_form: str = QUERY_NORMALIZATION,
) -> list[Hit]:
    """Return the chunks of ``collection`` closest to ``query``, best first.

    The query is embedded with ``embedder.encode_query`` (which adds the query prefix of the
    model), and, in dense mode, Qdrant is asked once for the ``limit`` chunks with the highest cosine
    similarity among those that pass ``filters``. There may be fewer, or none: a filter value
    that no chunk carries is not an error. Hits come in decreasing ``score``; several chunks
    of one document may be returned, nothing is grouped.

    **This function reads no settings and no environment variable.** Its defaults are fixed
    (``Settings.search_limit`` and ``Settings.search_max_limit`` as the class defines them:
    10 and 50); a caller that keeps its configuration in
    :class:`rag_engine.config.Settings` passes the values itself::

        search(query, collection=..., store=store, embedder=embedder,
               limit=settings.search_limit, max_limit=settings.search_max_limit)

    ``RAG_ENGINE_SEARCH_LIMIT`` and ``RAG_ENGINE_SEARCH_MAX_LIMIT`` have no effect otherwise,
    and neither have ``RAG_ENGINE_DATE_FILTER_MODE``, ``RAG_ENGINE_DATE_FILTER_REFRESH`` and
    ``RAG_ENGINE_DATE_FILTER_RETRY`` (``date_filter_mode=settings.date_filter_mode``,
    ``date_filter_refresh=settings.date_filter_refresh``,
    ``date_filter_retry=settings.date_filter_retry``).

    Arguments:

    - ``query``: a non-blank string that holds something to search for: at least one letter,
      number, symbol or punctuation mark (Unicode general categories L, N, S and P), in any
      script. ``"2016"``, ``"€"`` and ``"$AAPL"`` are queries. A query made only of combining
      marks, of zero-width or other format characters, of control characters and of spaces
      is refused: it would be embedded, and a full ranked list returned for a question that
      asks nothing. **Punctuation alone (``"???"``) is accepted**: it is a degenerate query,
      but one that was typed. The rule is applied to the query as given and, when
      ``normalize_query`` is on, to its normalised form too: NFKD writes the spacing form of
      a diacritic (``"¨"``, ``"´"``) as a space and a combining mark, so such a query alone
      is refused, and is accepted with ``normalize_query=False``. The query is embedded as
      given, apart from the normalisation below; it is not stripped.
    - ``collection`` must exist, with the dimension of the embedder. **This function does not
      check it** (no extra request per search): the caller calls
      ``store.check_collection(collection, embedder.dim)`` once, at start. It only reads, so a
      search service with a read-only API key can call it; ``store.ensure_collection`` is for
      the writer that owns the collection. The payload indexes
      (``store.ensure_payload_indexes``, a writer's call too) make the filters fast; the
      answers are the same without them.
    - ``filters``: a :class:`SearchFilters`, or ``None`` for no restriction
      (:meth:`SearchFilters.from_mapping` builds one from a parsed JSON object).
    - ``limit``: the largest number of hits wanted, an integer of at least 1; ``None`` means
      the default, 10.
    - ``max_limit``: the largest ``limit`` accepted, an integer of at least 1; ``None`` means
      the default, 50. **A ``limit`` above it is refused, never lowered silently**: the
      error names the maximum. This holds for the default limit too, when ``max_limit`` is
      set below it.
    - ``normalize_query``: put the query in Unicode NFKD (:data:`QUERY_NORMALIZATION`), or in
      the ``query_form`` given, before embedding it. The text of v1 and v2 chunks is embedded
      in NFKD. For
      most languages the tokenizer of the default model gives the same tokens either way;
      for Japanese (voiced kana), Korean and Vietnamese it does not, and only an NFKD query
      is cut into the tokens the chunks were cut into. Leave it on; ``False`` is for a
      collection whose passages were embedded in another form.
    - ``query_form``: the form ``normalize_query`` puts the query in, one of :data:`QUERY_FORMS`:
      ``"NFKD"`` (the default) for a collection chunked with the v1 or v2 profile, ``"NFKC"`` for
      one chunked with v3 or a label derived from it, ``"v3+..."``
      (``ChunkingOptions.unicode_form``). The dense and the BM25 query both use it. **A wrong
      form degrades the search silently**: an NFKD query on a v3 collection is cut into jamo
      for Korean, and its BM25 terms miss every accented word, French included.
      Nothing reads the form from the collection: the caller that knows its profile passes it.
      A value other than the default with ``normalize_query=False`` is refused.
    - ``date_filter_mode``: how the date bounds of ``filters`` are applied, one of
      :data:`DATE_FILTER_MODES`; ``None`` means the default, ``"auto"``. It matters only
      when ``date_from`` or ``date_to`` is set. See "Date bounds" below.
    - ``date_filter_refresh``: in ``auto`` mode, the number of seconds the store keeps what
      it read of the collection before it asks again: zero or a positive, finite number;
      ``None`` means the default, 300.
    - ``date_filter_retry``: in ``auto`` mode, the number of seconds the store waits before
      it tries again to read a collection it could not read: zero or a positive, finite
      number; ``None`` means the default, 30.

    Hybrid search. ``layout`` is the :class:`rag_engine.store.CollectionLayout` of a collection
    with named vectors (``None``: the single unnamed vector of the production collection, the
    default). ``mode`` is ``"dense"`` (the default: one search, on ``layout.dense`` when there
    is a layout) or ``"hybrid"``, which needs ``layout.sparse`` and a ``sparse`` encoder (else a
    :class:`SearchError`): two requests with the same filter, a dense one (``using=layout.dense``)
    and a BM25 one (``using=layout.sparse``, the vector of ``sparse.encode_query``), each for
    ``candidates`` points (an integer >= 1, default 50), fused on the client by Reciprocal Rank
    Fusion with ``rrf_k`` (an integer >= 1, default 60), and cut to ``limit``: the very rule of
    :func:`rag_engine.local.hybrid_search`, so both fuse by the same rule (the lexical candidate
    lists may differ: SQLite FTS5 bm25 for the local index, the sparse encoder's BM25 for
    Qdrant). A query with no BM25 term (an empty sparse vector) sends no BM25 request: the dense
    order is returned.
    **In hybrid mode ``Hit.score`` is the fused RRF score** (``sum(1 / (rrf_k + rank))``, at most
    ``2 / (rrf_k + 1)``), not a cosine similarity; ``candidates`` below ``limit`` limits the
    number of hits. Both requests use the date bounds as above.

    Date bounds. ``first`` and ``last`` are ``date_from`` and ``date_to`` at 00:00 UTC;
    with one bound only, the conditions on the other are left out.

    - ``"legacy"``, the filter of payload schema v1: a chunk passes when
      ``first <= date < last + 1 day``, ``date`` being the payload field as Qdrant reads it.
    - ``"interval"`` (on a collection in strict mode it needs the indexes on ``date_start``
      and ``date_end``: without them the server refuses the filter, and the error is a
      :class:`rag_engine.store.MissingIndexError`; ``auto`` never sends it there): a chunk
      passes when ``date_start <= last`` **and**
      ``date_end >= first`` (the interval it is dated to has a day in common with the
      range, both bounds included), **or** when it passes the legacy condition. The second
      half is for a collection that is being upgraded: a chunk written under schema v1 has
      a ``date`` and no interval until ``QdrantStore.set_payload`` gives it one, and must
      not disappear in the meantime. For a chunk that has its interval the second half
      adds nothing, because the day of its ``date`` is inside its interval. **Every chunk
      that passes in** ``legacy`` **mode passes in** ``interval`` **mode**, whatever part
      of the collection has been upgraded.
    - ``"auto"``, the default: ``interval`` when the collection has a datetime index on
      both ``date_start`` and ``date_end``, ``legacy`` otherwise
      (:meth:`rag_engine.store.QdrantStore.has_date_intervals`). The store reads the payload
      schema of the collection, one read request, and keeps the answer for
      ``date_filter_refresh`` seconds: a collection upgraded while a search service runs is
      followed after that time at most, without a restart, and a search without a date
      bound never asks. The store logs the mode each time it changes. **Reading the
      collection is never a reason for a search to fail**: when the read fails or times
      out, the search is sent with the last answer the store had for the collection, or
      with the ``legacy`` filter when it had none, a warning is logged once, and the read is
      tried again ``date_filter_retry`` seconds later at the earliest
      (:meth:`rag_engine.store.QdrantStore.uses_date_intervals`). If the server is really
      unreachable or the key refused, the search itself says so.

    With ``include_undated=True`` a chunk also passes when it has no readable date: no
    readable ``date`` in ``legacy`` mode; neither a readable ``date_start`` nor a readable
    ``date`` in ``interval`` mode.

    Errors. :class:`SearchError` (a ``ValueError`` and a ``RagEngineError``), raised before
    the embedder or the store is called: a ``query`` or a ``collection`` that is not a
    non-blank string or that cannot be encoded as UTF-8 (a lone surrogate), a ``query``
    without any searchable character, a ``filters`` that is not a ``SearchFilters``, a ``limit`` or a
    ``max_limit`` that is not an integer >= 1, a ``limit`` above ``max_limit``, a
    ``normalize_query`` that is not a boolean, a ``date_filter_mode`` that is not one of the
    three, a ``date_filter_refresh`` or a ``date_filter_retry`` that is not zero or a
    positive number. Nothing else is caught: an error of the
    embedder is raised unchanged, a refused API key is a
    :class:`rag_engine.store.QdrantAuthError`, and a collection that does not exist, a
    collection of another dimension or an unreachable server is raised as the Qdrant client
    raised it.
    """
    if not isinstance(query, str) or not query.strip():
        raise SearchError(f"query must be a non-blank string, got {query!r}")
    if not _encodable(query):
        raise _not_encodable("query", "is", query)
    if not is_searchable(query):
        raise SearchError(
            "the query has no searchable character: it holds no letter, number, symbol or punctuation "
            f"mark, only combining marks, invisible or control characters and spaces, got {query!a}"
        )
    if not isinstance(collection, str) or not collection.strip():
        raise SearchError(f"collection must be a non-blank string, got {collection!r}")
    if not _encodable(collection):
        raise _not_encodable("collection", "is", collection)
    if filters is not None and not isinstance(filters, SearchFilters):
        raise SearchError(f"filters must be a SearchFilters or None, got {type(filters).__name__}")
    if not isinstance(normalize_query, bool):
        raise SearchError(f"normalize_query must be True or False, got {normalize_query!r}")
    form = _check_query_form(query_form, normalize_query, SearchError)
    date_mode = Settings.date_filter_mode if date_filter_mode is None else date_filter_mode
    if not isinstance(date_mode, str) or date_mode not in DATE_FILTER_MODES:
        raise SearchError(
            f"date_filter_mode must be one of {', '.join(DATE_FILTER_MODES)}, got {date_mode!r}"
        )
    refresh = Settings.date_filter_refresh
    if date_filter_refresh is not None:
        refresh = _seconds("date_filter_refresh", date_filter_refresh)
    retry = Settings.date_filter_retry
    if date_filter_retry is not None:
        retry = _seconds("date_filter_retry", date_filter_retry)
    wanted = Settings.search_limit if limit is None else _limit("limit", limit)
    maximum = Settings.search_max_limit if max_limit is None else _limit("max_limit", max_limit)
    if wanted > maximum:
        raise SearchError(f"limit {wanted} is above the maximum of {maximum}: ask for at most {maximum} hits")

    if mode not in SEARCH_MODES:
        raise SearchError(f"mode must be one of {', '.join(SEARCH_MODES)}, got {mode!r}")
    candidates = _limit("candidates", candidates)
    rrf_k = _limit("rrf_k", rrf_k)
    hybrid = mode == "hybrid"
    if hybrid and (layout is None or layout.sparse is None):
        raise SearchError("mode='hybrid' needs a layout with a sparse vector")
    if hybrid and sparse is None:
        raise SearchError("mode='hybrid' needs a sparse encoder")

    text = unicodedata.normalize(form, query) if normalize_query else query
    if not is_searchable(text):
        # The spacing form of a diacritic is a symbol; its normalised form is a space and a mark.
        raise SearchError(
            f"the query has no searchable character once put in {form}: it holds only "
            "isolated accents or other marks, which become a space and a combining mark, "
            f"got {query!a}"
        )
    # The BM25 query is encoded first: an encoder that fails does so before any request.
    sparse_vector = sparse.encode_query(text) if hybrid and sparse is not None else None
    # Asked before the query is embedded, and only for a search that has a date bound.
    bounded = filters is not None and (filters.date_from is not None or filters.date_to is not None)
    intervals = bounded and _uses_intervals(store, collection, date_mode, refresh, retry)
    vector = embedder.encode_query(text)
    dense_vector = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    query_filter = _qdrant_filter(filters, intervals=intervals)
    if not hybrid:
        points = store.query(
            collection,
            dense_vector,
            query_filter=query_filter,
            limit=wanted,
            using=None if layout is None else layout.dense,
        )
        return [_hit(point) for point in points]
    assert layout is not None and layout.sparse is not None and sparse is not None
    dense_hits = [
        _hit(point)
        for point in store.query(
            collection, dense_vector, query_filter=query_filter, limit=candidates, using=layout.dense
        )
    ]
    assert sparse_vector is not None
    sparse_hits = (
        [
            _hit(point)
            for point in store.query(
                collection, sparse_vector, query_filter=query_filter, limit=candidates, using=layout.sparse
            )
        ]
        if len(sparse_vector.indices) > 0
        else []
    )
    by_id: dict[int | str, Hit] = {}
    for hit in [*sparse_hits, *dense_hits]:
        by_id[hit.point_id] = hit  # the dense hit, when both have the chunk
    ranked = _rrf_fuse([[h.point_id for h in dense_hits], [h.point_id for h in sparse_hits]], rrf_k)
    return [replace(by_id[ident], score=score) for ident, score in ranked[:wanted]]
