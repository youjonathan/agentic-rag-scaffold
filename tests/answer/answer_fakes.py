"""Fakes for the answer tests: a scripted model in the neutral format, and in-memory retrieval and
catalog functions with the same names and signatures as the real ones (`default_ops`).

Nothing here touches the network. Passage ids use the demo corpus's document ids so the
turn's known-document check accepts them."""

import itertools
from types import SimpleNamespace

from agentic_rag.llm.types import Message, ModelReply, ToolCall

PDF_DOC = "nist-ai-100-1"
OTHER_PDF = "nist-ai-600-1"
MD_DOC = "nist-ai-rmf-faqs"


# --- a scripted model in the neutral format --------------------------------------


class ScriptedModel:
    """A `ChatModel` that returns the queued replies in order and records each call (with the
    messages as they were at call time). A queued exception is raised."""

    def __init__(self, *replies):
        self.queue = list(replies)
        self.calls: list[dict] = []

    def complete(self, *, system, messages, tools=None, tools_enabled=True, max_tokens, temperature=None):
        self.calls.append({
            "system": system, "messages": list(messages), "tools": tools, "tools_enabled": tools_enabled,
            "max_tokens": max_tokens, "temperature": temperature,
        })
        if not self.queue:
            raise AssertionError("the fake model was called more times than replies were queued")
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


_ids = itertools.count(1)
_DETAIL = {"end": "end_turn", "max_tokens": "max_tokens", "refused": "refusal", "tool_calls": "tool_use"}


def _reply(text, calls, stop, stop_detail=None):
    return ModelReply(
        text=text,
        tool_calls=calls,
        stop=stop,
        stop_detail=stop_detail or _DETAIL.get(stop, stop),
        model_reported="fake-model-1",
        usage={"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 1},
        message=Message(role="assistant", text=text, tool_calls=calls),
    )


def text_response(text: str, stop: str = "end") -> ModelReply:
    return _reply(text, (), stop)


def tool_response(*calls, text: str = "") -> ModelReply:
    """A reply asking for tools: each call is `(name, arguments_dict)`."""
    made = tuple(ToolCall(id=f"call_{next(_ids)}", name=name, arguments=args) for name, args in calls)
    return _reply(text, made, "tool_calls")


def of(events: list[dict], name: str) -> list[dict]:
    """The events of one kind, in order."""
    return [e for e in events if e["event"] == name]


def tool_results(call: dict) -> list[Message]:
    """The tool messages the loop sent at the end of a recorded call, in order."""
    tail: list[Message] = []
    for message in reversed(call["messages"]):
        if message.role != "tool":
            break
        tail.insert(0, message)
    return tail


# --- in-memory retrieval ---------------------------------------------------------


def passage(document_id, chunk_order, section, text, *, pages=None, title=None, year="2023"):
    chunk = {
        "document_id": document_id,
        "title": title or f"Title of {document_id}",
        "authors": ["National Institute of Standards and Technology"],
        "year": year,
        "url": None,
        "source_type": "nist_publication" if pages else "nist_web_page",
        "chunk_id": f"{document_id}_s0_c{chunk_order}",
        "chunk_text": text,
        "section": section,
        "section_order": 0,
        "chunk_order": chunk_order,
    }
    if pages:
        chunk["pdf_page_start"] = chunk["pdf_page_end"] = pages
    return chunk


PASSAGES = [
    passage(PDF_DOC, 0, "Introduction", "Framing risk is the first step.", pages=5),
    passage(PDF_DOC, 1, "Introduction", "Risk has two parts: likelihood and impact.", pages=6),
    passage(PDF_DOC, 2, "Core Functions", "The core has four functions.", pages=9),
    passage(OTHER_PDF, 0, "Overview", "The profile covers generative systems.", pages=3),
    passage(MD_DOC, 0, "What is the AI RMF?", "It is a voluntary framework."),
    passage(MD_DOC, 1, "What is the AI RMF?", "It was released in January 2023."),
]


class FakeCatalogError(ValueError):
    pass


def _matches(record, filters):
    filters = filters or {}
    if "year" in filters and record["year"] != str(filters["year"]):
        return False
    return not ("author" in filters and filters["author"] not in record["authors"])


def make_ops(passages=None, *, degrade=False) -> SimpleNamespace:
    """Retrieval and catalog functions over `passages`. Records its calls on `ops.calls`
    (name -> list of kwargs); set `ops.fail = {"hybrid_search": exc}` to make one raise."""
    corpus = list(PASSAGES if passages is None else passages)
    calls: dict[str, list] = {}
    fail: dict[str, Exception] = {}

    def record(name, **kw):
        calls.setdefault(name, []).append(kw)
        if name in fail:
            raise fail[name]

    def hybrid_search(client, query, config, *, document_ids=None, section=None, **rest):
        record("hybrid_search", query=query, document_ids=document_ids, section=section)
        hits = [
            {**c, "rrf_score": 0.5}
            for c in corpus
            if (not document_ids or c["document_id"] in document_ids)
            and (not section or c["section"] in section)
        ]
        # A query containing "no-hits" matches nothing.
        return [] if "no-hits" in query else hits

    def rerank(query, candidates, settings):
        record("rerank", query=query)
        out = []
        for i, c in enumerate(candidates[: settings.top_n]):
            c = dict(c)
            if degrade:
                c["rerank_degraded"] = True
            else:
                c["rerank_score"] = round(0.9 - i * 0.1, 2)
            out.append(c)
        return out

    def rerank_degraded(chunks):
        return any(c.get("rerank_degraded") for c in chunks)

    def doc_chunks(document_id):
        return sorted((c for c in corpus if c["document_id"] == document_id), key=lambda c: c["chunk_order"])

    def get_neighbors(client, collection, chunk, window=1):
        record("get_neighbors", chunk_id=chunk["chunk_id"], window=window)
        chunks = doc_chunks(chunk["document_id"])
        i = next(k for k, c in enumerate(chunks) if c["chunk_id"] == chunk["chunk_id"])
        return chunks[max(0, i - window) : i + window + 1]

    def list_sections(client, collection, document_id):
        record("list_sections", document_id=document_id)
        out: list[dict] = []
        for c in doc_chunks(document_id):
            if out and out[-1]["section"] == c["section"]:
                out[-1]["n_passages"] += 1
            else:
                out.append({"section": c["section"], "n_passages": 1})
        return out

    def get_section(client, collection, document_id, section):
        record("get_section", document_id=document_id, section=section)
        found = [c for c in doc_chunks(document_id) if c["section"].lower() == section.lower()]
        return found or None

    records = [
        {"doc_id": PDF_DOC, "title": "Framework", "authors": ["NIST"], "year": "2023", "source_type": "pub"},
        {"doc_id": OTHER_PDF, "title": "Profile", "authors": ["NIST"], "year": "2024", "source_type": "pub"},
        {"doc_id": MD_DOC, "title": "FAQs", "authors": ["NIST"], "year": "2023", "source_type": "web"},
    ]

    def count(catalog, filters=None):
        record("count", filters=filters)
        n = sum(_matches(r, filters) for r in catalog)
        return {"summary": f"{n} of {len(catalog)} documents match.", "n": n, "n_domain": len(catalog)}

    def list_documents(catalog, filters=None, fields=None, sort=None, sort_direction="asc", limit=None):
        record("list_documents", filters=filters, fields=fields, limit=limit)
        docs = [r for r in catalog if _matches(r, filters)]
        return {"summary": f"{len(docs)} documents.", "n": len(docs), "n_returned": len(docs),
                "truncated": False, "documents": docs}

    def distinct_values(catalog, dimension, filters=None):
        record("distinct_values", dimension=dimension)
        values = sorted({r[dimension] if dimension != "author" else r["authors"][0] for r in catalog})
        return {"summary": f"{len(values)} distinct {dimension} values.", "dimension": dimension,
                "n_values": len(values), "values": [{"value": v, "count": 1} for v in values]}

    def get_record(catalog, doc_id):
        record("get_record", doc_id=doc_id)
        for r in catalog:
            if r["doc_id"] == doc_id:
                return {"summary": f"Record for {doc_id}.", "record": r}
        raise FakeCatalogError(f"No document with id {doc_id!r}.")

    def describe(catalog):
        return {"summary": f"{len(catalog)} documents.", "n_documents": len(catalog)}

    return SimpleNamespace(
        hybrid_search=hybrid_search, rerank=rerank, rerank_degraded=rerank_degraded,
        get_neighbors=get_neighbors, list_sections=list_sections, get_section=get_section,
        build_catalog=lambda config: records, CatalogError=FakeCatalogError, count=count,
        list_documents=list_documents, distinct_values=distinct_values, get_record=get_record,
        describe=describe, calls=calls, fail=fail,
    )
