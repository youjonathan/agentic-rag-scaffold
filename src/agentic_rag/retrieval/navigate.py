"""Reading inside one document: by structure, not by similarity.

`hybrid_search` answers "what is relevant". These four functions answer "what is next to the
passage I found", "what sections does this document have" and "what is under this heading".
They read the same payload through Qdrant's `scroll` (a payload filter, no vectors), never a
vector search: none of these is a similarity question, and a similarity search would quietly
accept "close enough" where only an exact structural match is correct.

Every function pages the scroll to completion. Stopping at the default scroll limit would
silently drop the tail of a long document. Sections are flat headings (the `section` payload
field); a heading match ignores case and runs of whitespace but is otherwise exact, because
a wrong section is indistinguishable from the right one once its text is inside an answer.
"""

from typing import TYPE_CHECKING

from qdrant_client import models

from agentic_rag.matching import normalize_heading

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

_SCROLL_PAGE_SIZE = 500


def get_document_chunks(client: "QdrantClient", collection: str, document_id: str) -> list[dict]:
    """Every passage of one document, in `chunk_order`; `[]` if the document is unknown."""
    scroll_filter = models.Filter(
        must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]
    )
    payloads: list[dict] = []
    offset = None
    while True:
        page, offset = client.scroll(
            collection_name=collection,
            scroll_filter=scroll_filter,
            limit=_SCROLL_PAGE_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        payloads.extend(point.payload for point in page)
        if offset is None:
            break
    payloads.sort(key=lambda chunk: chunk["chunk_order"])
    return payloads


def get_neighbors(
    client: "QdrantClient", collection: str, chunk: dict, window: int = 1
) -> list[dict]:
    """The passage itself plus up to `window` passages on each side in its document, in order.

    "Neighbour" is a position in the document's ordered passages, not arithmetic on
    `chunk_order`. Running past either end shrinks the list; `[]` if the passage is not in
    the collection."""
    passages = get_document_chunks(client, collection, chunk["document_id"])
    position = next((i for i, p in enumerate(passages) if p["chunk_id"] == chunk["chunk_id"]), None)
    if position is None:
        return []
    return passages[max(0, position - window) : position + window + 1]


def list_sections(client: "QdrantClient", collection: str, document_id: str) -> list[dict]:
    """The document's headings in document order: `{"section": str, "n_passages": int}`."""
    counts: dict[int, dict] = {}
    for chunk in get_document_chunks(client, collection, document_id):
        entry = counts.setdefault(
            chunk["section_order"], {"section": chunk["section"], "n_passages": 0}
        )
        entry["n_passages"] += 1
    return list(counts.values())


def get_section(
    client: "QdrantClient", collection: str, document_id: str, section: str
) -> list[dict] | None:
    """The passages under one heading, in order; `None` when the document has no such heading
    (the caller then lists the sections instead of guessing a nearest one)."""
    target = normalize_heading(section)
    matched = [
        chunk
        for chunk in get_document_chunks(client, collection, document_id)
        if normalize_heading(chunk["section"]) == target
    ]
    return matched or None
