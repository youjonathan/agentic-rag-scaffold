"""Hybrid search: dense vectors and BM25 sparse vectors fused with Reciprocal Rank Fusion.

Qdrant runs both legs and the fusion itself (one `query_points` call), so there is no
score blending to maintain here. Adapted from the production system this design comes from.
"""

import logging
from typing import TYPE_CHECKING

from qdrant_client import models

from agentic_rag.config import CorpusConfig
from agentic_rag.embeddings import embed_query_dense, embed_query_sparse

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)


def _build_payload_filter(
    document_ids: list[str] | None = None,
    section: list[str] | None = None,
) -> models.Filter | None:
    """Combine the optional constraints into one Qdrant filter (all must hold), or None
    when there are none. Each list matches any of its values; `section` is an exact
    heading match, meant to be used together with `document_ids`."""
    conditions: list[models.FieldCondition] = []

    if document_ids:
        conditions.append(
            models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))
        )
    if section:
        conditions.append(models.FieldCondition(key="section", match=models.MatchAny(any=section)))

    return models.Filter(must=conditions) if conditions else None


def hybrid_search(
    client: "QdrantClient",
    query: str,
    config: CorpusConfig,
    *,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    section: list[str] | None = None,
) -> list[dict]:
    """Dense and BM25 prefetch legs of `top_k` each (default `config.search_top_k`), fused with
    Reciprocal Rank Fusion by Qdrant. The optional `document_ids` and `section` filters apply to both legs. Returns
    passage dicts with `rrf_score` added; an empty list is a normal result, not an error."""
    top_k = top_k if top_k is not None else config.search_top_k
    dense = embed_query_dense(query, config.embedding)
    sparse = embed_query_sparse(query)
    payload_filter = _build_payload_filter(document_ids=document_ids, section=section)

    results = client.query_points(
        collection_name=config.qdrant.collection,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=top_k, filter=payload_filter),
            models.Prefetch(
                query=models.SparseVector(indices=sparse["indices"], values=sparse["values"]),
                using="bm25",
                limit=top_k,
                filter=payload_filter,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    chunks = [{**point.payload, "rrf_score": point.score} for point in results.points]
    logger.info("Hybrid search: %d results (dense + BM25 + RRF)", len(chunks))
    return chunks
