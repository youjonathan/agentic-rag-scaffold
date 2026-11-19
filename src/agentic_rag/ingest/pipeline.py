"""The ingestion path for one setup file: parse -> passages -> embed -> upsert.

Every document is parsed and cut into passages, and every passage is checked to fit the
embedding model, before anything is embedded or written, so a document that fails (an
unsupported file type, no passages, or a passage the model would cut off) stops the run before
any embedding cost is spent, any collection is touched or any point is written. Point ids come from the passage
ids, so running again overwrites the same points and the count does not grow.

A document edited since the last run that now yields fewer passages leaves its old extra
points behind; ingest with `rebuild=True` after editing a document.
"""

from collections.abc import Callable
from dataclasses import dataclass

from agentic_rag.config import CorpusConfig
from agentic_rag.embeddings import check_passages_fit, embed_passages_dense, embed_passages_sparse
from agentic_rag.ingest.chunk import chunk_document
from agentic_rag.ingest.parse import parse_document
from agentic_rag.store import DENSE, SPARSE, create_collection, get_client, upsert_passages


@dataclass(frozen=True)
class DocumentSummary:
    document_id: str
    passages: int
    pages: int  # distinct PDF pages that have a passage; 0 for sources without pages
    sections: int


@dataclass(frozen=True)
class IngestSummary:
    documents: list[DocumentSummary]
    passages: int  # passages written by this run
    points_in_collection: int  # all points now in the collection (equals `passages` on a rebuild)


def ingest_corpus(
    config: CorpusConfig, *, rebuild: bool = False, report: Callable[[str], None] = print
) -> IngestSummary:
    """Ingest every document of `config` into its Qdrant collection and return the counts."""
    prepared: list[tuple[DocumentSummary, list[dict]]] = []
    for spec in config.documents:
        parsed = parse_document(spec)
        passages = chunk_document(parsed, spec, config.embedding.max_tokens)
        if not passages:
            raise ValueError(
                f"document '{spec.id}' ({spec.file}) produced no passages: the file is empty "
                "or has no extractable text (a scanned PDF needs OCR first)"
            )
        pages = {p["pdf_page_start"] for p in passages if "pdf_page_start" in p}
        summary = DocumentSummary(spec.id, len(passages), len(pages), len(parsed.sections))
        prepared.append((summary, passages))
    # The embed step checks again as a last line of defence; this one runs before any write.
    check_passages_fit([p["chunk_text"] for _, passages in prepared for p in passages], config.embedding)

    client = get_client(config.qdrant, create=True)  # ingestion alone may make the folder
    try:
        create_collection(client, config.qdrant, config.embedding, rebuild=rebuild)

        written = 0
        for summary, passages in prepared:
            texts = [p["chunk_text"] for p in passages]
            dense = embed_passages_dense(texts, config.embedding)
            sparse = embed_passages_sparse(texts)
            # strict: a length mismatch would silently pair passages with the wrong vectors.
            with_vectors = [
                {**passage, DENSE: d, SPARSE: s}
                for passage, d, s in zip(passages, dense, sparse, strict=True)
            ]
            written += upsert_passages(client, config.qdrant.collection, with_vectors)
            report(
                f"{summary.document_id}: {summary.passages} passages, "
                f"{summary.pages} pages, {summary.sections} sections"
            )

        points = client.count(config.qdrant.collection, exact=True).count
    finally:
        # A local-mode folder allows one open client at a time; the query side opens its own
        # after this run, so this one is closed rather than left to garbage collection.
        client.close()
    report(f"total: {written} passages written, {points} points in '{config.qdrant.collection}'")
    return IngestSummary([s for s, _ in prepared], written, points)
