"""Retrieval: hybrid search, then rerank."""

from typing import TYPE_CHECKING

from agentic_rag.config import CorpusConfig

# Imported under another name so the package attribute `agentic_rag.retrieval.rerank` stays the
# submodule, not the function.
from agentic_rag.retrieval.rerank import rerank as rerank_passages
from agentic_rag.retrieval.search import hybrid_search

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


def retrieve(client: "QdrantClient", query: str, config: CorpusConfig, **filters) -> list[dict]:
    """Search then rerank: `hybrid_search` (dense + BM25 fused with RRF), then `rerank` down to
    `config.rerank.top_n`. `filters` are the keyword filters of `hybrid_search`
    (`document_ids`, `section`, `top_k`). Returns
    passage dicts; check `rerank_degraded` on them to see whether the reranker failed."""
    candidates = hybrid_search(client, query, config, **filters)
    return rerank_passages(query, candidates, config.rerank)
