"""Exact lookups over the document list the setup file declares.

Search finds passages; it cannot say "how many documents are from 2023" or "which authors
are in this set", because those are questions about the list of documents, not about their
text. A model asked them from search results guesses. The answer loop therefore offers these
lookups as tools, and the model reads exact numbers instead.

Everything here is pure and in memory: `build_catalog` copies the `[[documents]]` entries of a
`CorpusConfig` once, and every function takes that `Catalog` and returns a plain dict. Four
rules, each from a failure of the production system this design comes from:

- A lookup never ignores an argument it does not understand. An unknown filter slot would be
  dropped, the question widened to the whole list, and the answer would report success for a
  different question. Every bad argument raises `CatalogError` instead, with a message that
  names the bad slot and lists the valid ones, because the model reads that message and fixes
  its call.
- A count always carries its domain: `n` of `n_domain`. `list_documents` always reports the
  full match count `n` apart from `n_returned` and `truncated`, so a `limit` (a display cap) is
  never mistaken for the answer.
- Every result starts with `summary`, one plain sentence stating the number and its domain.
  It is the first thing the model reads, so the right number is in its first tokens.
- A lookup that matches nothing is a normal result (`n = 0`), never an error. Only a bad
  argument is an error.

Author handling is deliberately plain: authors are the strings written in the setup file, and
two spellings of one person are two strings. `distinct_values("author")` says so in its summary.
"""

from dataclasses import dataclass

from agentic_rag.config import CorpusConfig
from agentic_rag.matching import not_given

FILTER_SLOTS = ("author", "year", "year_min", "year_max", "source_type", "title_contains")
DIMENSIONS = ("author", "year", "source_type", "title")
# The fields of a record, in the order they are shown. `doc_id` is always included in a listing.
FIELDS = ("title", "authors", "year", "source_type", "url")
SORT_FIELDS = ("doc_id", *FIELDS)

# Ids listed in a "no such id" error: enough for the model to correct itself, bounded so a
# very large document list cannot flood its context.
_MAX_IDS_IN_ERROR = 50


class CatalogError(ValueError):
    """A lookup was called with a bad argument. The message tells the model how to fix it."""


@dataclass(frozen=True)
class CatalogRecord:
    doc_id: str
    title: str | None
    authors: tuple[str, ...]
    year: str | None  # as written in the setup file; a string even when the file has a number
    source_type: str
    url: str | None

    def as_dict(self, fields: tuple[str, ...] = FIELDS) -> dict:
        """The record as plain JSON-ready values: `doc_id` first, then the chosen fields."""
        values = {
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "source_type": self.source_type,
            "url": self.url,
        }
        return {"doc_id": self.doc_id, **{name: values[name] for name in fields}}


@dataclass(frozen=True)
class Catalog:
    records: tuple[CatalogRecord, ...]  # sorted by doc_id


def build_catalog(config: CorpusConfig) -> Catalog:
    """One record per `[[documents]]` entry of the setup file, sorted by `doc_id`."""
    records = tuple(
        sorted(
            (
                CatalogRecord(
                    doc_id=doc.id,
                    title=doc.title,
                    authors=tuple(doc.authors),
                    year=doc.year,
                    source_type=doc.source_type,
                    url=doc.url,
                )
                for doc in config.documents
            ),
            key=lambda record: record.doc_id,
        )
    )
    return Catalog(records=records)


# --- argument handling -------------------------------------------------------------------


def _fold(text: str) -> str:
    """Case-insensitive, whitespace-collapsed form used for every text comparison."""
    return " ".join(text.split()).casefold()


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise CatalogError(f"{name} must be a single string (got {value!r}).")
    return value.strip()


def _whole_number(value: object, name: str, example: str) -> int:
    """An int, or a string of digits. A bool is refused: `True` is not a year."""
    if isinstance(value, bool) or not isinstance(value, int | str):
        raise CatalogError(f"{name} must be a whole number such as {example} (got {value!r}).")
    try:
        return int(value.strip() if isinstance(value, str) else value)
    except ValueError:
        raise CatalogError(
            f"{name} must be a whole number such as {example} (got {value!r})."
        ) from None


def _year_number(year: str | None) -> int | None:
    """A document's year as a number, or None when it has none or it is not a plain number."""
    if year is None:
        return None
    try:
        return int(year.strip())
    except ValueError:
        return None


def _normalize_filters(filters: object) -> dict:
    """The filters actually given, with values checked and coerced. Slots that are not given are
    left out. Any slot name outside `FILTER_SLOTS` is an error, never ignored."""
    if not_given(filters):
        return {}
    if not isinstance(filters, dict):
        raise CatalogError(
            f"filters must be an object whose keys are filter slots (got {filters!r}). "
            f"Valid filter slots: {', '.join(FILTER_SLOTS)}."
        )
    unknown = [slot for slot in filters if slot not in FILTER_SLOTS]
    if unknown:
        raise CatalogError(
            f"Unknown filter slot(s): {', '.join(repr(slot) for slot in unknown)}. "
            f"Valid filter slots: {', '.join(FILTER_SLOTS)}. "
            "A slot that is not listed cannot be filtered on."
        )
    given: dict = {}
    for slot in FILTER_SLOTS:  # fixed order, so summaries read the same every time
        value = filters.get(slot)
        if not_given(value):
            continue
        if slot in ("year", "year_min", "year_max"):
            given[slot] = _whole_number(value, f"filters.{slot}", "2023")
        else:
            given[slot] = _text(value, f"filters.{slot}")
    return given


def _matches(record: CatalogRecord, given: dict) -> bool:
    if "author" in given and _fold(given["author"]) not in {_fold(a) for a in record.authors}:
        return False
    if "source_type" in given and _fold(given["source_type"]) != _fold(record.source_type):
        return False
    if "title_contains" in given and _fold(given["title_contains"]) not in _fold(record.title or ""):
        return False
    year = _year_number(record.year)
    if "year" in given and year != given["year"]:
        return False
    # A document with no numeric year never falls inside a year range.
    if "year_min" in given and (year is None or year < given["year_min"]):
        return False
    return not ("year_max" in given and (year is None or year > given["year_max"]))


def _matching(catalog: Catalog, given: dict) -> list[CatalogRecord]:
    return [record for record in catalog.records if _matches(record, given)]


def _describe_filters(given: dict) -> str:
    """The filters in plain words for a summary, e.g. 'year 2023 and author "Doe, Jane"'."""
    parts = []
    for slot, value in given.items():
        parts.append(
            {
                "author": f'author "{value}"',
                "year": f"year {value}",
                "year_min": f"year {value} or later",
                "year_max": f"year {value} or earlier",
                "source_type": f'source type "{value}"',
                "title_contains": f'title containing "{value}"',
            }[slot]
        )
    return " and ".join(parts)


def _documents(n: int) -> str:
    return f"{n} document{'' if n == 1 else 's'}"


def _match_sentence(n: int, n_domain: int, given: dict) -> str:
    """The one sentence that states a match count with its domain. Zero says plainly that
    nothing in this list matched (a statement about the list, not about the world)."""
    if not given:
        return f"{n} of {_documents(n_domain)} in this document list (no filters given)."
    what = _describe_filters(given)
    if n == 0:
        return f"No documents in this list match {what} (0 of {n_domain})."
    return f"{n} of {_documents(n_domain)} {'matches' if n == 1 else 'match'} {what}."


def _hint_if_author_empty(given: dict, n: int) -> str:
    """An author filter compares whole author strings, so a surname alone finds nothing. A
    zero result with an author filter says where the exact strings can be read."""
    if n == 0 and "author" in given:
        return (
            " Author filters match a whole author string; "
            'distinct_values with dimension "author" lists the exact strings.'
        )
    return ""


# --- lookups -----------------------------------------------------------------------------


def count(catalog: Catalog, filters: dict | None = None) -> dict:
    """How many documents match `filters`, out of all documents in the list."""
    given = _normalize_filters(filters)
    n = len(_matching(catalog, given))
    n_domain = len(catalog.records)
    return {
        "summary": _match_sentence(n, n_domain, given) + _hint_if_author_empty(given, n),
        "n": n,
        "n_domain": n_domain,
    }


def _field_names(fields: object) -> tuple[str, ...]:
    """The record fields to show. A single string is a one-item list; empty means all; `doc_id`
    is accepted and dropped."""
    if not_given(fields):
        return FIELDS
    names = [fields] if isinstance(fields, str) else fields
    if not isinstance(names, list | tuple) or not all(isinstance(name, str) for name in names):
        raise CatalogError(f"fields must be a list of field names (got {fields!r}).")
    # `doc_id` is always included, so asking for it is harmless: accepted and dropped.
    names = [name for name in (name.strip() for name in names) if name != "doc_id"]
    unknown = [name for name in names if name not in FIELDS]
    if unknown:
        raise CatalogError(
            f"Unknown field(s): {', '.join(repr(name) for name in unknown)}. "
            f"Valid fields: {', '.join(FIELDS)} (doc_id is always included)."
        )
    return tuple(dict.fromkeys(names))  # drop repeats, keep order


def _sort_value(record: CatalogRecord, field: str) -> tuple[int, int, str] | None:
    """What a record sorts by for `field`, or None when the field is empty. Years that are
    numbers sort as numbers (so 999 comes before 2023); everything else sorts as folded text."""
    if field == "doc_id":
        return (0, 0, record.doc_id)
    text = "; ".join(record.authors) if field == "authors" else getattr(record, field) or ""
    if not text.strip():
        return None
    if field == "year" and (number := _year_number(text)) is not None:
        return (0, number, "")
    return (1, 0, _fold(text))


def _sorted(records: list[CatalogRecord], sort: object, direction: object) -> list[CatalogRecord]:
    """Deterministic order: `doc_id` ascending unless `sort` is given. Ties always fall back to
    `doc_id` ascending, in both directions, and documents with an empty value come last in both
    directions (so an undated document never looks like the newest)."""
    direction = "asc" if not_given(direction) else direction
    if direction not in ("asc", "desc"):
        raise CatalogError(f"sort_direction must be 'asc' or 'desc' (got {direction!r}).")
    ordered = sorted(records, key=lambda record: record.doc_id)
    if not_given(sort):
        return ordered
    field = _text(sort, "sort")
    if field not in SORT_FIELDS:
        raise CatalogError(
            f"Cannot sort on {field!r}. Valid sort fields: {', '.join(SORT_FIELDS)}."
        )
    present = [r for r in ordered if _sort_value(r, field) is not None]
    missing = [r for r in ordered if _sort_value(r, field) is None]
    # Python's sort is stable even with reverse=True, so equal values stay in doc_id order.
    present.sort(key=lambda r: _sort_value(r, field), reverse=direction == "desc")
    return present + missing


def _limit(limit: object) -> int | None:
    if not_given(limit):
        return None
    number = _whole_number(limit, "limit", "10")
    if number < 1:
        raise CatalogError(
            f"limit must be 1 or more (got {limit!r}). Use count to get the number of matches "
            "without the documents."
        )
    return number


def list_documents(
    catalog: Catalog,
    filters: dict | None = None,
    fields: list[str] | None = None,
    sort: str | None = None,
    sort_direction: str = "asc",
    limit: int | None = None,
) -> dict:
    """The documents matching `filters`, with the chosen fields.

    `n` is always the full match count; `limit` only shortens the `documents` list, and
    `n_returned` and `truncated` say so.
    """
    given = _normalize_filters(filters)
    shown_fields = _field_names(fields)
    cap = _limit(limit)
    matched = _sorted(_matching(catalog, given), sort, sort_direction)

    n = len(matched)
    shown = matched if cap is None else matched[:cap]
    truncated = len(shown) < n
    sentence = _match_sentence(n, len(catalog.records), given)
    if truncated:
        sentence += f" Only the first {len(shown)} are listed (limit {cap}); {n} is the full count."
    elif n:
        sentence += " All are listed."
    return {
        "summary": sentence + _hint_if_author_empty(given, n),
        "n": n,
        "n_returned": len(shown),
        "truncated": truncated,
        "documents": [record.as_dict(shown_fields) for record in shown],
    }


# The name of one value of each dimension, for summaries.
_VALUE_NOUN = {
    "author": "author string",
    "year": "year",
    "source_type": "source type",
    "title": "title",
}


def _values_of(record: CatalogRecord, dimension: str) -> list[str]:
    """The values a document has for a dimension; none when the field is empty. A document
    counts once for a value even if its author list repeats the string."""
    if dimension == "author":
        return list(dict.fromkeys(a for a in record.authors if a.strip()))
    value = getattr(record, dimension)
    return [value] if value and value.strip() else []


def distinct_values(catalog: Catalog, dimension: str, filters: dict | None = None) -> dict:
    """Every distinct value of `dimension` among the documents matching `filters`, with how
    many documents carry each, most common first (ties by value).

    For "author" the values are author STRINGS as written in the setup file, not people: two
    spellings of one person count twice, and the summary says "author strings" to keep that
    in front of the model.
    """
    if not isinstance(dimension, str) or dimension.strip() not in DIMENSIONS:
        raise CatalogError(
            f"Unknown dimension {dimension!r}. Valid dimensions: {', '.join(DIMENSIONS)}."
        )
    dimension = dimension.strip()
    given = _normalize_filters(filters)
    matched = _matching(catalog, given)
    n_matched = len(matched)
    n_domain = len(catalog.records)

    tally: dict[str, int] = {}
    n_without_value = 0
    for record in matched:
        values = _values_of(record, dimension)
        n_without_value += not values
        for value in values:
            tally[value] = tally.get(value, 0) + 1
    values = [
        {"value": value, "count": n}
        for value, n in sorted(tally.items(), key=lambda item: (-item[1], item[0]))
    ]

    noun = _VALUE_NOUN[dimension]
    scope = (
        f"{n_matched} of {_documents(n_domain)}"
        + (f" matching {_describe_filters(given)}" if given else "")
    )
    if n_matched == 0:
        sentence = (
            f"No documents in this list match {_describe_filters(given)} (0 of {n_domain}), "
            f"so there are no {noun}s to list."
        )
    else:
        sentence = f"{len(values)} distinct {noun}{'' if len(values) == 1 else 's'} across {scope}."
        if dimension == "author":
            sentence += " These are author strings as written; two spellings of one person count twice."
        if n_without_value:
            sentence += (
                f" {_documents(n_without_value)} of the {n_matched} matched "
                f"{'has' if n_without_value == 1 else 'have'} no {noun} recorded."
            )
    return {
        "summary": sentence + _hint_if_author_empty(given, n_matched),
        "dimension": dimension,
        "n_values": len(values),
        "n_matched": n_matched,
        "n_domain": n_domain,
        "values": values,
    }


def get_record(catalog: Catalog, doc_id: str) -> dict:
    """One document's full record. An id that is not in the list is an error the model must
    correct; the message lists the ids that are."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise CatalogError(f"doc_id must be a non-empty string (got {doc_id!r}).")
    wanted = doc_id.strip()
    for record in catalog.records:
        if record.doc_id == wanted:
            title = f'"{record.title}"' if record.title else "(no title)"
            year = f" ({record.year})" if record.year else ""
            return {
                "summary": f"Record for {record.doc_id}: {title}{year}.",
                "record": record.as_dict(),
            }
    ids = [record.doc_id for record in catalog.records]
    listed = ", ".join(ids[:_MAX_IDS_IN_ERROR])
    more = f" (first {_MAX_IDS_IN_ERROR} of {len(ids)})" if len(ids) > _MAX_IDS_IN_ERROR else ""
    raise CatalogError(
        f"No document with the id {wanted!r} is in this document list. "
        f"Valid ids{more}: {listed}."
    )


def describe(catalog: Catalog) -> dict:
    """A profile of the whole document list: its size, years, source types and author strings."""
    years = sorted({r.year.strip() for r in catalog.records if r.year and r.year.strip()})
    source_types = sorted({r.source_type for r in catalog.records})
    author_strings = {a for r in catalog.records for a in r.authors if a.strip()}
    n = len(catalog.records)

    if not years:
        span = "no years recorded"
    elif len(years) == 1:
        span = f"year {years[0]}"
    else:
        span = f"years {years[0]} to {years[-1]}"
    types = f"{len(source_types)} source type{'' if len(source_types) == 1 else 's'}"
    authors = f"{len(author_strings)} author string{'' if len(author_strings) == 1 else 's'}"
    return {
        "summary": f"This document list has {_documents(n)}, {span}, {types} and {authors}.",
        "n_documents": n,
        "years": years,
        "source_types": source_types,
        "n_author_strings": len(author_strings),
    }
