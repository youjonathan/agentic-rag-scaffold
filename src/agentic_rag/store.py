"""Qdrant access: the client factory, collection setup and upserts.

One collection per document set, with named vectors `dense` (cosine) and `bm25` (sparse,
IDF modifier); the payload is the passage dict.
"""

import logging
import uuid

from qdrant_client import QdrantClient, models

from agentic_rag.config import EmbeddingSettings, QdrantSettings, api_key

logger = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
UPSERT_BATCH_SIZE = 100
# The only payload fields a search or a reading tool filters on.
KEYWORD_INDEXES = ("document_id", "section")


class IndexNotFoundError(RuntimeError):
    """The index a query needs does not exist yet: its folder or its collection is missing.
    The message tells the user to run ingestion."""


def get_client(settings: QdrantSettings, *, create: bool = False) -> QdrantClient:
    """A Qdrant client for a server `url` or an on-disk `path` (local mode).

    Only ingestion passes `create=True`, which makes the local folder. On the query side a
    missing folder is an error, not an empty index: a typo in `path` would otherwise quietly
    make a new empty index and every search would find nothing.

    This returns the plain client. The query side wraps a server client in its timeout-retry
    wrapper; ingestion does not retry a timed-out call."""
    if settings.url is not None:
        return QdrantClient(
            url=settings.url, api_key=api_key("QDRANT_API_KEY"), timeout=int(settings.timeout_s)
        )
    if not settings.path.is_dir():
        if not create:
            raise IndexNotFoundError(
                f"the local index folder {settings.path} does not exist. Run scripts/ingest.py "
                "first (it creates the folder), or check 'path' in the setup file."
            )
        settings.path.mkdir(parents=True)
    return QdrantClient(path=str(settings.path))


def require_collection(client, collection: str) -> None:
    """Return if `collection` exists; else close `client` (a local folder allows one open
    client at a time, and the caller is about to give up) and raise `IndexNotFoundError`."""
    try:
        exists = client.collection_exists(collection)
    except BaseException:
        client.close()
        raise
    if not exists:
        client.close()
        raise IndexNotFoundError(
            f"Qdrant collection {collection!r} not found. Run scripts/ingest.py first."
        )


def chunk_id_to_point_id(chunk_id: str) -> str:
    """The deterministic Qdrant point id (a uuid5 string) for a passage's `chunk_id`, so
    ingesting the same document twice overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def _config_problem(
    client: QdrantClient, collection: str, embedding: EmbeddingSettings
) -> str | None:
    """Why an existing collection cannot take this setup's vectors, or None if it can."""
    params = client.get_collection(collection).config.params
    dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
    if dense is None:
        return f"it has no '{DENSE}' vector"
    if dense.size != embedding.dims:
        return f"its '{DENSE}' vectors have {dense.size} dimensions, the setup file says {embedding.dims}"
    if dense.distance != models.Distance.COSINE:
        return f"its '{DENSE}' vectors use {dense.distance} distance, not cosine"
    sparse = (params.sparse_vectors or {}).get(SPARSE)
    if sparse is None:
        return f"it has no sparse '{SPARSE}' vector"
    if sparse.modifier != models.Modifier.IDF:
        return f"its sparse '{SPARSE}' vector lacks the IDF modifier"
    return None


def create_collection(
    client: QdrantClient,
    settings: QdrantSettings,
    embedding: EmbeddingSettings,
    rebuild: bool = False,
) -> None:
    """Create the collection if missing. If it exists with different vector settings, raise
    rather than mix incompatible vectors, unless `rebuild` (then delete and recreate)."""
    name = settings.collection
    if client.collection_exists(name):
        if rebuild:
            logger.warning("--rebuild: deleting and recreating collection '%s'", name)
            client.delete_collection(name)
        else:
            problem = _config_problem(client, name, embedding)
            if problem:
                raise RuntimeError(
                    f"Collection '{name}' exists but {problem}. Re-run with --rebuild to "
                    "delete it and ingest again."
                )
            return

    client.create_collection(
        collection_name=name,
        vectors_config={
            DENSE: models.VectorParams(size=embedding.dims, distance=models.Distance.COSINE)
        },
        # IDF lets Qdrant weigh rare terms higher at query time; passages carry raw term counts.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Local mode ignores payload indexes (and warns), so they are made only for a server.
    if settings.url is not None:
        for field in KEYWORD_INDEXES:
            client.create_payload_index(
                collection_name=name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )


def upsert_passages(client: QdrantClient, collection: str, passages_with_vectors: list[dict]) -> int:
    """Write passages (each a passage dict plus its `dense` and `bm25` vectors); return how many."""
    written = 0
    for start in range(0, len(passages_with_vectors), UPSERT_BATCH_SIZE):
        batch = passages_with_vectors[start : start + UPSERT_BATCH_SIZE]
        points = [
            models.PointStruct(
                id=chunk_id_to_point_id(passage["chunk_id"]),
                vector={DENSE: passage[DENSE], SPARSE: models.SparseVector(**passage[SPARSE])},
                payload={k: v for k, v in passage.items() if k not in (DENSE, SPARSE)},
            )
            for passage in batch
        ]
        client.upsert(collection_name=collection, points=points)
        written += len(points)
    return written
