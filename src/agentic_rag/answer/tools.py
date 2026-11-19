"""The tools the model can call, their schemas, and the code that runs a call.

Nine tools in three groups: `search` (hybrid search plus rerank for the turn), three readers
inside one document (`read_around`, `list_sections`, `read_section`), and five exact lookups
over the document list (`catalog_*`). The model composes them freely; nothing here decides
which to use.

Two error planes, kept apart on purpose:
- A mistake in the model's arguments (unknown argument, unknown document id, bad passage
  number, bad filter) is caught per call and sent BACK to the model as an `is_error` tool
  result, recorded `ok=False` with a `failure_kind`. The model can correct it next round.
- Anything else (Qdrant down, an embedding failure) is not caught here and propagates to the
  caller: it is not something the model can fix, and a made-up answer would hide it.
A tool that finds nothing is neither: it is a step that WORKED, so `ok=True`, an empty result
and a plain note.
"""

import json

from agentic_rag.answer.state import TurnState, passage_view
from agentic_rag.llm.types import ToolCall, ToolSpec
from agentic_rag.matching import normalize_heading, not_given

# Cap on the summed passage text one read call returns, so a long section cannot flood the
# model's context. The first passage is always returned, whatever its size.
READ_MAX_CHARS = 12000
_MAX_LISTED_SECTIONS = 50  # how many headings a "its sections are ..." note spells out

# --- tool schemas -------------------------------------------------------------

_FILTERS_SCHEMA = {
    "type": "object",
    "description": (
        "Filters over the document list, as a JSON object (not a string), for example "
        '{"author": "<an author string exactly as recorded>", "year": 2023}. All '
        "slots optional; omitted means unfiltered. 'author' must be a WHOLE author string as "
        "recorded (a surname alone matches nothing: use catalog_distinct_values on 'author' "
        "to see the exact strings); 'title_contains' matches part of a title."
    ),
    "properties": {
        "author": {"type": "string"},
        "year": {"type": "integer"},
        "year_min": {"type": "integer"},
        "year_max": {"type": "integer"},
        "source_type": {"type": "string"},
        "title_contains": {"type": "string"},
    },
    "additionalProperties": False,
}
_RECORD_FIELDS = ["title", "authors", "year", "source_type", "url"]

_DEFINITIONS = [
    {
        "name": "search",
        "description": (
            "Search the CONTENT of the documents for the current turn (not the document "
            "list). It always uses the user's latest question (a follow-up is first rewritten "
            "to stand on its own), so there is no query to supply. Leave the fields out to "
            "search every document. 'document_ids' (1 to 5 ids, the doc_id from the catalog "
            "tools) limits it to those documents; 'section' narrows further, to sections with "
            "exactly those headings (case-insensitive), and needs document_ids. Returns the "
            "top-ranked passages; each passage's 'n' is the number to cite it with, like [1]. "
            "Repeating the same scope in a turn returns the identical passages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": "Search only inside these documents. A list, even for one id.",
                },
                "section": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": 'Section headings to search within, as a list even for one, for example ["Method"]; requires document_ids.',
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_around",
        "description": (
            "Read the passages immediately before and after a passage you were already shown "
            "this turn. 'passage' is that passage's citation number n. Passages come back in "
            "document order with their own citation numbers."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "passage": {"type": "integer", "description": "Citation number n."},
                "window": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 3,
                    "description": "Passages on each side (default 1).",
                },
            },
            "required": ["passage"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_sections",
        "description": (
            "List a document's section headings, in document order, with the number of "
            "passages in each. The listing is not a passage and has no citation number."
        ),
        "parameters": {
            "type": "object",
            "properties": {"document_id": {"type": "string"}},
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_section",
        "description": (
            "Read one section of a document in order. 'section' is a heading from "
            "list_sections (matched case-insensitively). Long sections are cut; the result "
            "then gives 'next_start' to pass as 'start' to continue."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string"},
                "section": {"type": "string"},
                "start": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Index of the first passage to return (default 0).",
                },
            },
            "required": ["document_id", "section"],
            "additionalProperties": False,
        },
    },
    {
        "name": "catalog_count",
        "description": 'Exact count of documents in the document list matching filters, as "n of N".',
        "parameters": {
            "type": "object",
            "properties": {"filters": _FILTERS_SCHEMA},
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "catalog_list_documents",
        "description": (
            "The documents in the document list matching filters, with the requested fields. "
            "'n' is ALWAYS the full match count; 'n_returned' and 'truncated' flag a short "
            "list, so never read completeness off the length of the returned list."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "filters": _FILTERS_SCHEMA,
                "fields": {
                    "type": "array",
                    "items": {"type": "string", "enum": _RECORD_FIELDS},
                    "description": "Fields to include per document (doc_id is always included). Omitted means all.",
                },
                "sort": {
                    "type": "string",
                    "enum": ["doc_id", *_RECORD_FIELDS],
                    "description": "Field to sort by. Omitted means doc_id.",
                },
                "sort_direction": {"type": "string", "enum": ["asc", "desc"]},
                "limit": {
                    "type": "integer",
                    "description": "Display truncation only: caps how many documents are returned, never the match count 'n'.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "catalog_distinct_values",
        "description": (
            "Every distinct value one dimension takes across the matching documents, with "
            "counts. For 'author' the values are author STRINGS as recorded, not people: two "
            "spellings of one person count as two values. 'n_values' is the number of distinct "
            "values; 'n_matched' and 'n_domain' are DOCUMENT counts and never the value count."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dimension": {"type": "string", "enum": ["author", "year", "source_type", "title"]},
                "filters": _FILTERS_SCHEMA,
            },
            "required": ["dimension"],
            "additionalProperties": False,
        },
    },
    {
        "name": "catalog_get_record",
        "description": "One document's full record in the document list, by doc_id.",
        "parameters": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "catalog_describe",
        "description": "A profile of the whole document list: how many documents, which years and source types.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
]

# The tools in the repo's neutral format; each connector translates them to its provider's.
TOOLS = [ToolSpec(d["name"], d["description"], d["parameters"]) for d in _DEFINITIONS]

# Allowed argument names per tool, DERIVED from each tool's own schema (the one the model
# sees), never kept as a second hand-written list: two lists drift apart the moment either
# is edited alone.
ALLOWED_ARGS: dict[str, frozenset[str]] = {
    tool.name: frozenset(tool.parameters["properties"]) for tool in TOOLS
}
_REQUIRED_ARGS = {tool.name: tool.parameters["required"] for tool in TOOLS}


def unknown_args(name: str, args: dict) -> list[str]:
    """Sorted argument names `name`'s schema does not declare. The API treats a schema's
    `additionalProperties: false` as advice, not a rule, so the check is ours. It exists
    because a dropped argument once answered a different question than the one asked while
    reporting success: in the production system this design comes from, a distinct-author
    count was requested through an unfiltered count tool and the whole document count came
    back as a clean success."""
    return sorted(args.keys() - ALLOWED_ARGS.get(name, frozenset()))


# --- argument handling -----------------------------------------------------------


class ToolArgError(ValueError):
    """A correctable mistake in a tool's arguments. A subclass of ValueError so an unrelated
    ValueError from a library (which must propagate) is never mistaken for one. `kind` is
    the `failure_kind` the trace records."""

    kind = "bad_request"


class UnknownDocumentError(ToolArgError):
    kind = "missing_document"


def _str_list(value, name: str, *, max_len: int | None = None) -> list[str]:
    """A list of non-empty strings. A single string is accepted as a one-item list: models
    sometimes send `section` as "Method" because read_section takes a string."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
        raise ToolArgError(f"{name} must be a non-empty list of non-empty strings.")
    value = list(dict.fromkeys(value))
    if max_len is not None and len(value) > max_len:
        raise ToolArgError(f"{name} accepts at most {max_len} entries; got {len(value)}.")
    return value


def _int_arg(args: dict, name: str, default: int, low: int, high: int | None = None) -> int:
    value = args.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high and value > high):
        bound = f"from {low} to {high}" if high else f">= {low}"
        raise ToolArgError(f"{name} must be an integer {bound}.")
    return value


def _document(state: TurnState, document_id) -> object:
    """The setup file's entry for a document id, or the correctable unknown-document error."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ToolArgError("document_id must be a non-empty string.")
    for document in state.config.documents:
        if document.id == document_id:
            return document
    known = [d.id for d in state.config.documents]
    raise UnknownDocumentError(
        f"Unknown document id {document_id!r}. Known ids: {known!r}. Find a document's id "
        "with the catalog tools and retry."
    )


def _sections_note(headings: list[str]) -> str:
    shown = headings[:_MAX_LISTED_SECTIONS]
    more = f" (and {len(headings) - len(shown)} more)" if len(headings) > len(shown) else ""
    return f"its sections are {shown!r}{more}" if headings else "it has no section headings"


# --- the page note ---------------------------------------------------------------

_PAGE_NOTE = (
    "A passage's 'page' gives where it sits in the document: 'p.' is the printed page, "
    "'PDF p.' the page of the PDF file. When you quote or point to such a passage you may "
    "give its page in the answer next to the citation, for example (Title, p. 67) [3]; "
    "prefer the printed page when both are given. Never state a page that no passage's "
    "'page' gives."
)


def _with_page_note(result: dict) -> dict:
    """Add `page_note` when any passage carries a page. It rides in the tool result, not
    the system prompt, so a document set with no PDFs never mentions pages at all."""
    if any("page" in p for p in result.get("passages") or []):
        result["page_note"] = _PAGE_NOTE
    return result


# --- passage tools ---------------------------------------------------------------


def _resolve_headings(state: TurnState, ids: list[str], requested: list[str]):
    """Match requested headings to the documents' real spellings, ignoring case and
    whitespace. Returns (spellings to search, requested names that exist nowhere, every
    heading in these documents)."""
    real: list[str] = []
    for document_id in ids:
        for entry in state.ops.list_sections(state.qdrant, state.config.qdrant.collection, document_id):
            if entry["section"] not in real:
                real.append(entry["section"])
    by_key: dict[str, list[str]] = {}
    for heading in real:
        by_key.setdefault(normalize_heading(heading), []).append(heading)
    found = [h for name in requested for h in by_key.get(normalize_heading(name), [])]
    missing = [name for name in requested if normalize_heading(name) not in by_key]
    return list(dict.fromkeys(found)), missing, real


def _tool_search(state: TurnState, catalog, args: dict) -> dict:
    ids = _str_list(args["document_ids"], "document_ids", max_len=5) if "document_ids" in args else None
    requested = _str_list(args["section"], "section") if "section" in args else None
    note = None
    scope = None
    if ids is None:
        if requested:
            note = (
                "The section filter was ignored because it only applies together with "
                "document_ids; this searched every document."
            )
    else:
        for document_id in ids:
            _document(state, document_id)
        headings: list[str] = []
        if requested:
            headings, missing, real = _resolve_headings(state, ids, requested)
            if not headings:
                # Found nothing is a result, not a failure: say what does exist.
                return {
                    "result": {
                        "n_results": 0,
                        "passages": [],
                        "note": "None of the requested section headings exist in these "
                        f"documents, so nothing was searched; {_sections_note(real)}.",
                    },
                    "summary": f"No such section in {len(ids)} document(s)",
                }
            if missing:
                note = (
                    "Some requested section headings do not exist; searched only the ones "
                    f"that do. Sections that exist: {real[:_MAX_LISTED_SECTIONS]!r}."
                )
        scope = (tuple(sorted(ids)), tuple(sorted(headings)))
    passages = state.run_search(scope)["passages"]
    result = {"n_results": len(passages), "passages": passages}
    if note:
        result["note"] = note
    if not passages:
        summary = "0 passages (retrieval found no relevant sources)"
    elif ids is None:
        summary = f"{len(passages)} passages"
    else:
        summary = f"{len(passages)} passages from within {len(ids)} document(s)"
    return {"result": _with_page_note(result), "summary": summary}


def _text_len(chunk: dict) -> int:
    return len(chunk.get("chunk_text") or "")


def _tool_read_around(state: TurnState, catalog, args: dict) -> dict:
    passage = args["passage"]
    anchor = state.registry.chunk_for(passage)
    if anchor is None:
        shown = len(state.registry.sources)
        raise ToolArgError(
            f"passage {passage!r} is not a citation number shown this turn "
            + (f"(numbers shown so far: 1 to {shown})." if shown else "(none shown yet; use search first).")
        )
    window = _int_arg(args, "window", 1, 1, 3)
    neighbors = state.ops.get_neighbors(state.qdrant, state.config.qdrant.collection, anchor, window=window)
    if not neighbors:
        return {
            "result": {"anchor": passage, "passages": [], "note": "No passages were found around that passage."},
            "summary": f"Read around passage {passage} (0 passages)",
        }
    # Keep the anchor, then grow outward one passage at a time until the cap would be passed.
    i = next((k for k, c in enumerate(neighbors) if c.get("chunk_id") == anchor.get("chunk_id")), 0)
    lo = hi = i
    total = _text_len(neighbors[i])
    for k in sorted((k for k in range(len(neighbors)) if k != i), key=lambda k: (abs(k - i), k)):
        if total + _text_len(neighbors[k]) > READ_MAX_CHARS:
            break
        total += _text_len(neighbors[k])
        lo, hi = min(lo, k), max(hi, k)
    kept = neighbors[lo : hi + 1]
    result = {
        "anchor": passage,
        "passages": [passage_view(state.registry.add(c), c) for c in kept],
        "truncated": len(kept) < len(neighbors),
    }
    if result["truncated"]:
        result["note"] = (
            f"The read was cut at {READ_MAX_CHARS} characters; call read_around again on the "
            "edge passage, or use read_section, to continue."
        )
    return {
        "result": _with_page_note(result),
        "summary": f"Read around passage {passage} ({len(kept)} passages)",
    }


def _tool_list_sections(state: TurnState, catalog, args: dict) -> dict:
    document = _document(state, args["document_id"])
    sections = state.ops.list_sections(state.qdrant, state.config.qdrant.collection, document.id)
    result = {
        "document_id": document.id,
        "title": document.title,
        "n_sections": len(sections),
        "sections": sections,
    }
    if not sections:
        result["note"] = "This document has no section headings."
    return {"result": result, "summary": f"Listed {len(sections)} sections of a document"}


def _tool_read_section(state: TurnState, catalog, args: dict) -> dict:
    document = _document(state, args["document_id"])
    section = args["section"]
    if not isinstance(section, str) or not section.strip():
        raise ToolArgError("section must be a non-empty string.")
    start = _int_arg(args, "start", 0, 0)
    matched = state.ops.get_section(state.qdrant, state.config.qdrant.collection, document.id, section)
    if matched is None:
        headings = [e["section"] for e in state.ops.list_sections(state.qdrant, state.config.qdrant.collection, document.id)]
        return {
            "result": {
                "document_id": document.id,
                "section": section,
                "matched": False,
                "passages": [],
                "note": f"no section named {section!r} in this document; {_sections_note(headings)}.",
            },
            "summary": f"Section not found (document has {len(headings)} sections)",
        }
    n_total = len(matched)
    if start >= n_total:
        raise ToolArgError(
            f"start {start} is past the end of the section, which has {n_total} passages "
            f"(valid start: 0 to {n_total - 1})."
        )
    window = matched[start:]
    take, total = 0, 0
    for take, chunk in enumerate(window, 1):
        total += _text_len(chunk)
        if take > 1 and total > READ_MAX_CHARS:
            take -= 1
            break
    truncated = start + take < n_total
    result = {
        "document_id": document.id,
        "section": section,
        "matched": True,
        "n_total": n_total,
        "start": start,
        "n_returned": take,
        "passages": [passage_view(state.registry.add(c), c) for c in window[:take]],
        "truncated": truncated,
        "next_start": start + take if truncated else None,
    }
    if truncated:
        result["note"] = (
            f"The read was cut at {READ_MAX_CHARS} characters; call read_section again with "
            f"start={start + take} to continue."
        )
    return {
        "result": _with_page_note(result),
        "summary": f"Read a section in order ({take} of {n_total} passages)",
    }


# --- catalog tools ---------------------------------------------------------------


def _filters(args: dict):
    """The `filters` object. A JSON string holding an object is accepted: models sometimes
    send the object as text."""
    raw = args.get("filters")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise ToolArgError("filters must be an object (it arrived as text that is not valid JSON).") from None
    return raw


def _catalog_outcome(result: dict) -> dict:
    return {"result": result, "summary": result.get("summary")}


def _tool_catalog_count(state, catalog, args):
    return _catalog_outcome(state.ops.count(catalog, _filters(args)))


def _tool_catalog_list_documents(state, catalog, args):
    return _catalog_outcome(
        state.ops.list_documents(
            catalog,
            _filters(args),
            fields=args.get("fields"),
            sort=args.get("sort"),
            sort_direction=args.get("sort_direction", "asc"),
            limit=args.get("limit"),
        )
    )


def _tool_catalog_distinct_values(state, catalog, args):
    return _catalog_outcome(state.ops.distinct_values(catalog, args["dimension"], _filters(args)))


def _tool_catalog_get_record(state, catalog, args):
    return _catalog_outcome(state.ops.get_record(catalog, args["doc_id"]))


def _tool_catalog_describe(state, catalog, args):
    return _catalog_outcome(state.ops.describe(catalog))


_HANDLERS = {
    "search": _tool_search,
    "read_around": _tool_read_around,
    "list_sections": _tool_list_sections,
    "read_section": _tool_read_section,
    "catalog_count": _tool_catalog_count,
    "catalog_list_documents": _tool_catalog_list_documents,
    "catalog_distinct_values": _tool_catalog_distinct_values,
    "catalog_get_record": _tool_catalog_get_record,
    "catalog_describe": _tool_catalog_describe,
}


# --- running a call ----------------------------------------------------------------


def _failure(error: str, kind: str) -> dict:
    return {"ok": False, "result": None, "summary": None, "error": error, "failure_kind": kind}


def execute_tool_call(name: str, args: dict, *, catalog, state: TurnState) -> dict:
    """Run one tool call end to end: `{ok, result, summary, error, failure_kind}`.
    A mistake in the model's arguments comes back as `ok=False` (the loop sends it to the
    model as a failed tool result); an infrastructure failure is not caught and propagates."""
    if name not in _HANDLERS:
        return _failure(f"Unknown tool {name!r}. Available tools: {sorted(_HANDLERS)!r}.", "bad_request")
    args = args if isinstance(args, dict) else {}
    unknown = unknown_args(name, args)
    if unknown:
        return _failure(
            f"{name} does not accept argument(s) {unknown!r}; valid arguments: "
            f"{sorted(ALLOWED_ARGS[name])!r}. The call was not executed: unrecognized "
            "arguments are rejected rather than silently ignored, because dropping one would "
            "answer a different question than the one asked while still reporting success.",
            "bad_request",
        )
    args = {k: v for k, v in args.items() if not not_given(v)}
    missing = [k for k in _REQUIRED_ARGS[name] if k not in args]
    if missing:
        return _failure(f"{name} is missing required argument(s) {missing!r}.", "bad_request")
    try:
        out = _HANDLERS[name](state, catalog, args)
    except ToolArgError as exc:
        return _failure(str(exc), exc.kind)
    except state.ops.CatalogError as exc:
        return _failure(str(exc), "catalog_error")
    return {
        "ok": True,
        "result": out["result"],
        "summary": out["summary"],
        "error": None,
        "failure_kind": None,
    }


def execute_call(call: ToolCall, *, catalog, state: TurnState) -> dict:
    """`execute_tool_call` for a `ToolCall`. A call whose arguments the provider sent as text
    that was not valid JSON (`raw_arguments` set, `arguments` empty) is a failed step the model
    can retry, never an exception."""
    if call.raw_arguments is not None and not call.arguments:
        return _failure(
            f"The arguments of {call.name} were not valid JSON, so the call was not executed. "
            f"Received: {call.raw_arguments[:300]!r}. Send the arguments as one JSON object.",
            "bad_request",
        )
    return execute_tool_call(call.name, call.arguments, catalog=catalog, state=state)


def tool_result_content(outcome: dict) -> str:
    """The JSON string sent to the model for a successful call. The one-sentence `summary`
    LEADS the payload. In the production system this design comes from, a distinct-author
    count answered with the wrong number: the right figure sat in the summary, but only the
    raw result was sent, where it was buried among two other counts that equalled the
    document count. Leading with the summary puts the right number, and its hedge, in the
    model's first tokens."""
    result = outcome["result"]
    if outcome["summary"] is not None:
        return json.dumps({"summary": outcome["summary"], **result})
    return json.dumps(result)
