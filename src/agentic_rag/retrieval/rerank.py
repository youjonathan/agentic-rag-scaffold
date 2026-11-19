"""Rerank fused candidates, degrading visibly when the reranker fails.

A reranker failure (rate limit, missing key, model that will not load) must not stop the
pipeline from answering, and must not pass unnoticed either: the fallback passages carry
`rerank_degraded: True`, the failure is logged at ERROR, and callers check the flag with
`rerank_degraded()` so it can reach the final result and the CLI output.
"""

import functools
import logging

import cohere

from agentic_rag.config import RerankSettings, api_key

logger = logging.getLogger(__name__)


@functools.cache
def _cohere_client(key: str) -> cohere.ClientV2:
    return cohere.ClientV2(api_key=key)


@functools.cache
def _local_model(model_name: str):
    """The fastembed cross-encoder, built on first use (it downloads the model once)."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=model_name)


def _rerank_cohere(query: str, candidates: list[dict], settings: RerankSettings, top_n: int):
    key = api_key("COHERE_API_KEY")
    if key is None:
        raise RuntimeError("COHERE_API_KEY is not set")
    response = _cohere_client(key).rerank(
        model=settings.model,
        query=query,
        documents=[c["chunk_text"] for c in candidates],
        top_n=top_n,
    )
    return [(r.index, r.relevance_score) for r in response.results]


def _rerank_local(query: str, candidates: list[dict], settings: RerankSettings, top_n: int):
    scores = _local_model(settings.model).rerank(query, [c["chunk_text"] for c in candidates])
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    return [(index, float(score)) for index, score in ranked[:top_n]]


_PROVIDERS = {"cohere": _rerank_cohere, "local": _rerank_local}


def rerank(query: str, candidates: list[dict], settings: RerankSettings) -> list[dict]:
    """The best `settings.top_n` candidates by reranker score, each with
    `rerank_score` added. If the reranker fails, return the first `top_n` candidates stamped
    `rerank_degraded: True` (no `rerank_score`) and log at ERROR. Provider "none" returns the
    first `top_n` unchanged and NOT flagged: it is a chosen setting, not a failure.

    Every returned passage is a copy; the caller's dicts are never changed."""
    top_n = settings.top_n
    if not candidates:
        return []
    if settings.provider == "none":
        return [c.copy() for c in candidates[:top_n]]
    if settings.provider not in _PROVIDERS:
        raise ValueError(f"unknown rerank provider {settings.provider!r}")

    try:
        ranked = _PROVIDERS[settings.provider](
            query, candidates, settings, min(top_n, len(candidates))
        )
        reranked = [{**candidates[index], "rerank_score": score} for index, score in ranked]
    except Exception:
        logger.error(
            "Rerank (%s) failed: citation quality degraded, falling back to the unreranked "
            "fused candidates",
            settings.provider,
            exc_info=True,
        )
        return [{**c, "rerank_degraded": True} for c in candidates[:top_n]]

    logger.info("Reranked %d -> %d candidates", len(candidates), len(reranked))
    return reranked


def rerank_degraded(chunks: list[dict]) -> bool:
    """True if any chunk carries `rerank_degraded`: the signal that `rerank` hit its failure
    fallback and the chunks are in fused-search order, never actually reranked."""
    return any(chunk.get("rerank_degraded") for chunk in chunks)
