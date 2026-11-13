"""Helpers shared by the retrieval tests: an in-memory Qdrant seeded with fake passages."""

import uuid
from dataclasses import replace

import pytest
from qdrant_client import QdrantClient, models

COLLECTION = "tiny"


def make_passage(chunk_id: str, document_id: str, section: str, section_order: int, chunk_order: int, **extra):
    return {
        "document_id": document_id,
        "title": document_id.title(),
        "authors": [],
        "year": "2020",
        "url": None,
        "source_type": "document",
        "chunk_id": chunk_id,
        "chunk_text": f"text of {chunk_id}",
        "section": section,
        "section_order": section_order,
        "chunk_order": chunk_order,
        **extra,
    }


def create_collection(client: QdrantClient, collection: str = COLLECTION, dims: int = 4) -> None:
    """The collection layout the ingestion piece writes: a named cosine `dense` vector and a
    sparse `bm25` vector with the IDF modifier."""
    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": models.VectorParams(size=dims, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def add_passages(client: QdrantClient, passages: list[dict], vectors: dict[str, tuple] | None = None):
    """Insert passages; `vectors` maps chunk_id -> (dense list, sparse {indices, values})."""
    points = []
    for passage in passages:
        dense, sparse = (vectors or {}).get(passage["chunk_id"], ([0.0, 0.0, 0.0, 1.0], None))
        vector = {"dense": dense}
        if sparse:
            vector["bm25"] = models.SparseVector(**sparse)
        points.append(
            models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, passage["chunk_id"])), vector=vector, payload=passage)
        )
    client.upsert(collection_name=COLLECTION, points=points)


@pytest.fixture
def memory_client():
    client = QdrantClient(":memory:")
    create_collection(client)
    return client


@pytest.fixture
def config(tmp_corpus):
    """The one-document test corpus (collection `tiny`, rerank provider none)."""
    return tmp_corpus()


@pytest.fixture
def with_rerank(config):
    """Factory: the test config with a different rerank provider."""

    def make(provider: str, model: str | None = "test-rerank-model", top_n: int = 2):
        return replace(config, rerank=replace(config.rerank, provider=provider, model=model, top_n=top_n))

    return make
