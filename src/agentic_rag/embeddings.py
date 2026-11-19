"""Dense and sparse (BM25) embeddings for passages and queries.

Dense vectors come from the provider named in the setup file (`openai` or `local`);
sparse vectors are BM25 through fastembed and need no key. OpenAI calls retry transient
errors with backoff. Models and clients load on first use and are cached, so importing this
module downloads and builds nothing.
"""

import logging
import random
import time
from functools import lru_cache, wraps

import openai
from fastembed import SparseTextEmbedding, TextEmbedding

from agentic_rag.config import EmbeddingSettings, api_key

logger = logging.getLogger(__name__)

BM25_MODEL = "Qdrant/bm25"

_RETRYABLE = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError)


def with_openai_retry(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator: retry transient OpenAI errors (rate limit, timeout, connection) with
    exponential backoff: wait = base_delay * 2**attempt plus up to half a second of jitter.
    Any other error, and the last failure after `max_retries` retries, is re-raised."""

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries + 1):
                try:
                    return fn(*args, **kwargs)
                except _RETRYABLE as exc:
                    if attempt == max_retries:
                        logger.warning(
                            "OpenAI call %s failed after %d retries: %s",
                            fn.__qualname__, max_retries, exc,
                        )
                        raise
                    wait = base_delay * 2**attempt + random.uniform(0, 0.5)
                    logger.warning(
                        "OpenAI call %s: %s (attempt %d/%d), retrying in %.1fs",
                        fn.__qualname__, type(exc).__name__, attempt + 1, max_retries, wait,
                    )
                    time.sleep(wait)

        return wrapper

    return decorator


@lru_cache(maxsize=1)
def _openai_client() -> openai.OpenAI:
    key = api_key("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "embedding.provider is 'openai' but OPENAI_API_KEY is not set. Put it in .env "
            "(see .env.example), or set provider = \"local\" in the setup file."
        )
    return openai.OpenAI(api_key=key)


@lru_cache(maxsize=2)
def _local_model(name: str) -> TextEmbedding:
    return TextEmbedding(name)


@lru_cache(maxsize=1)
def _bm25_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(BM25_MODEL)


@with_openai_retry()
def _openai_batch(texts: list[str], settings: EmbeddingSettings) -> list[list[float]]:
    response = _openai_client().embeddings.create(model=settings.model, input=texts)
    # The API tags each result with the index of its input; sort so order never depends on it.
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def _check_dims(vectors: list[list[float]], settings: EmbeddingSettings) -> None:
    """A vector of the wrong length would be rejected by Qdrant later with a vaguer message,
    or worse, the collection would have been built at the wrong size."""
    for vector in vectors:
        if len(vector) != settings.dims:
            raise ValueError(
                f"embedding model '{settings.model}' returned a vector of {len(vector)} numbers "
                f"but the setup file says dims = {settings.dims}; fix [embedding] dims "
                "(and re-ingest with --rebuild)"
            )


def _check_fits_local_model(texts: list[str], settings: EmbeddingSettings) -> None:
    """Raise if the local model would cut any text off. A local model truncates at its own
    limit, counted in its own tokens, and says nothing; the end of such a passage would then
    be invisible to dense search. fastembed's model object exposes its tokenizer: the
    truncation limit is `tokenizer.truncation["max_length"]`, and an encoding that did not
    fit has `overflowing` pieces. (The splitter counts tiktoken tokens, so `max_tokens` in the
    setup file is only a margin; this is the actual check.)"""
    model = _local_model(settings.model).model
    limit = (getattr(getattr(model, "tokenizer", None), "truncation", None) or {}).get("max_length")
    if limit is None:
        logger.warning(
            "cannot read the input limit of local model '%s'; passages are not checked", settings.model
        )
        return
    for text, encoding in zip(texts, model.tokenize(texts), strict=True):
        if encoding.overflowing:
            own_tokens = len(encoding.ids) + sum(len(piece.ids) for piece in encoding.overflowing)
            raise ValueError(
                f"a passage of {len(text)} characters (about {own_tokens} tokens of model "
                f"'{settings.model}', which accepts {limit}) would be cut off silently, so its end "
                f"could not be found by search. It starts: {text[:60]!r}. Lower [embedding] "
                f"max_tokens in the setup file (now {settings.max_tokens}) and ingest again "
                "with --rebuild."
            )


def check_passages_fit(texts: list[str], settings: EmbeddingSettings) -> None:
    """Raise if the embedding model would cut any of `texts` off. Ingestion calls this for every
    passage before it writes anything, so an over-limit passage in a late document cannot leave
    a half-built index. A no-op for `openai`: its limit is the one the splitter enforces."""
    if settings.provider == "openai":
        return
    for start in range(0, len(texts), settings.batch_size):
        _check_fits_local_model(texts[start : start + settings.batch_size], settings)


def embed_passages_dense(texts: list[str], settings: EmbeddingSettings) -> list[list[float]]:
    """One dense vector per text, in order, `settings.dims` long."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), settings.batch_size):
        batch = texts[start : start + settings.batch_size]
        if settings.provider == "openai":
            vectors.extend(_openai_batch(batch, settings))
        else:
            # `passage_embed` is the model's own passage-side entry point: it adds a passage
            # prefix for model families that expect one and is plain `embed` for the rest.
            _check_fits_local_model(batch, settings)
            model = _local_model(settings.model)
            vectors.extend(v.tolist() for v in model.passage_embed(batch, batch_size=len(batch)))
    if len(vectors) != len(texts):
        raise ValueError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
    _check_dims(vectors, settings)
    return vectors


def embed_query_dense(query: str, settings: EmbeddingSettings) -> list[float]:
    """The dense vector for one search query (query-side prefix applied where the model needs one)."""
    if settings.provider == "openai":
        vectors = _openai_batch([query], settings)
    else:
        vectors = [v.tolist() for v in _local_model(settings.model).query_embed([query])]
    if len(vectors) != 1:
        raise ValueError(f"asked for 1 query embedding, got {len(vectors)}")
    _check_dims(vectors, settings)
    return vectors[0]


def _sparse_dict(embedding) -> dict:
    return {"indices": embedding.indices.tolist(), "values": embedding.values.tolist()}


def embed_passages_sparse(texts: list[str]) -> list[dict]:
    """One BM25 sparse vector per text: `{"indices": [...], "values": [...]}`."""
    return [_sparse_dict(e) for e in _bm25_model().embed(texts)]


def embed_query_sparse(query: str) -> dict:
    """The BM25 sparse vector for one search query, same shape as the passage vectors.
    BM25 weighs query and passage differently (the query side is just the terms), so queries
    must use `query_embed`, not `embed`."""
    return _sparse_dict(next(iter(_bm25_model().query_embed(query))))
