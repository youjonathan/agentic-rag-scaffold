from pathlib import Path
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient, models

from agentic_rag import store
from agentic_rag.config import EmbeddingSettings, QdrantSettings

EMBEDDING = EmbeddingSettings(provider="local", model="fake", dims=3)
LOCAL = QdrantSettings(url=None, path=Path("unused"), collection="c")
SERVER = QdrantSettings(url="http://localhost:6333", path=None, collection="c")


@pytest.fixture
def client():
    return QdrantClient(":memory:")


def passage(n: int, **extra) -> dict:
    return {
        "chunk_id": f"d_s0_c{n}", "chunk_text": f"text {n}", "document_id": "d", "section": "S",
        "dense": [1.0, float(n), 0.0], "bm25": {"indices": [n, 99], "values": [1.0, 1.0]},
        **extra,
    }  # fmt: skip


# --- ids and client --------------------------------------------------------------------


def test_point_id_is_a_deterministic_uuid_per_chunk_id():
    first = store.chunk_id_to_point_id("doc_s0_c0")
    assert first == store.chunk_id_to_point_id("doc_s0_c0")
    assert first != store.chunk_id_to_point_id("doc_s0_c1")
    assert len(first) == 36 and first.count("-") == 4


def test_ingestion_creates_the_local_folder(tmp_path):
    settings = QdrantSettings(url=None, path=tmp_path / "a" / "qdrant", collection="c")
    local = store.get_client(settings, create=True)
    assert (tmp_path / "a" / "qdrant").is_dir()
    assert isinstance(local, QdrantClient)
    local.close()


def test_the_query_side_never_creates_the_folder(tmp_path):
    """A typo in `path` used to make a new empty index, and every search then found nothing."""
    missing = tmp_path / "typo" / "qdrant"
    settings = QdrantSettings(url=None, path=missing, collection="c")
    with pytest.raises(store.IndexNotFoundError, match=r"does not exist.*scripts/ingest.py"):
        store.get_client(settings)
    assert not missing.exists() and not missing.parent.exists()


def test_the_query_side_opens_a_folder_ingestion_made(tmp_path):
    settings = QdrantSettings(url=None, path=tmp_path / "q", collection="c")
    store.get_client(settings, create=True).close()
    store.get_client(settings).close()


def test_require_collection_passes_when_it_exists(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    store.require_collection(client, "c")  # no error


def test_require_collection_closes_the_client_before_raising():
    gone = MagicMock()
    gone.collection_exists.return_value = False
    with pytest.raises(store.IndexNotFoundError, match=r"'c' not found.*scripts/ingest.py"):
        store.require_collection(gone, "c")
    gone.close.assert_called_once()

    broken = MagicMock()
    broken.collection_exists.side_effect = ConnectionError("down")
    with pytest.raises(ConnectionError):
        store.require_collection(broken, "c")
    broken.close.assert_called_once()


def test_server_client_gets_url_key_and_timeout(monkeypatch):
    monkeypatch.setenv("QDRANT_API_KEY", "fake-key")
    built = MagicMock()
    monkeypatch.setattr(store, "QdrantClient", built)
    store.get_client(QdrantSettings(**{**SERVER.__dict__, "timeout_s": 12}))
    built.assert_called_once_with(url="http://localhost:6333", api_key="fake-key", timeout=12)


# --- collection ------------------------------------------------------------------------


def test_collection_has_named_dense_and_idf_sparse_vectors(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    params = client.get_collection("c").config.params
    assert params.vectors["dense"].size == 3
    assert params.vectors["dense"].distance == models.Distance.COSINE
    assert params.sparse_vectors["bm25"].modifier == models.Modifier.IDF


def test_creating_twice_is_fine(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    store.upsert_passages(client, "c", [passage(1)])
    store.create_collection(client, LOCAL, EMBEDDING)
    assert client.count("c").count == 1


def test_a_different_dimension_raises_and_points_at_rebuild(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    with pytest.raises(RuntimeError, match=r"3 dimensions.*says 8.*--rebuild"):
        store.create_collection(client, LOCAL, EmbeddingSettings("local", "fake", dims=8))


def test_a_collection_without_the_sparse_vector_raises(client):
    client.create_collection(
        "c", vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)}
    )
    with pytest.raises(RuntimeError, match=r"no sparse 'bm25'.*--rebuild"):
        store.create_collection(client, LOCAL, EMBEDDING)


def test_a_sparse_vector_without_idf_raises(client):
    client.create_collection(
        "c",
        vectors_config={"dense": models.VectorParams(size=3, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams()},
    )
    with pytest.raises(RuntimeError, match=r"IDF.*--rebuild"):
        store.create_collection(client, LOCAL, EMBEDDING)


def test_rebuild_drops_the_old_points_and_accepts_new_settings(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    store.upsert_passages(client, "c", [passage(1)])
    store.create_collection(client, LOCAL, EmbeddingSettings("local", "fake", dims=8), rebuild=True)
    assert client.count("c").count == 0
    assert client.get_collection("c").config.params.vectors["dense"].size == 8


def test_server_collections_get_keyword_indexes_and_local_ones_do_not():
    server_client = MagicMock()
    server_client.collection_exists.return_value = False
    store.create_collection(server_client, SERVER, EMBEDDING)
    indexed = [c.kwargs["field_name"] for c in server_client.create_payload_index.call_args_list]
    assert indexed == ["document_id", "section"]

    local_client = MagicMock()
    local_client.collection_exists.return_value = False
    store.create_collection(local_client, LOCAL, EMBEDDING)
    local_client.create_payload_index.assert_not_called()


# --- upsert ----------------------------------------------------------------------------


def test_upsert_stores_the_payload_without_vectors_and_returns_the_count(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    assert store.upsert_passages(client, "c", [passage(1, pdf_page_start=4), passage(2)]) == 2
    (point,) = client.retrieve("c", [store.chunk_id_to_point_id("d_s0_c1")], with_vectors=True)
    assert point.payload == {
        "chunk_id": "d_s0_c1", "chunk_text": "text 1", "document_id": "d", "section": "S",
        "pdf_page_start": 4,
    }  # fmt: skip
    assert point.vector["dense"] == pytest.approx([0.7071, 0.7071, 0.0], abs=1e-3)  # cosine: unit length
    assert point.vector["bm25"].indices == [1, 99]


def test_upserting_the_same_passages_again_does_not_add_points(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    passages = [passage(n) for n in range(5)]
    store.upsert_passages(client, "c", passages)
    store.upsert_passages(client, "c", passages)
    assert client.count("c").count == 5


def test_upsert_goes_in_batches(client, monkeypatch):
    monkeypatch.setattr(store, "UPSERT_BATCH_SIZE", 4)
    store.create_collection(client, LOCAL, EMBEDDING)
    spy = MagicMock(wraps=client.upsert)
    monkeypatch.setattr(client, "upsert", spy)
    assert store.upsert_passages(client, "c", [passage(n) for n in range(10)]) == 10
    assert [len(c.kwargs["points"]) for c in spy.call_args_list] == [4, 4, 2]
    assert client.count("c").count == 10


def test_nothing_to_upsert_is_zero(client):
    store.create_collection(client, LOCAL, EMBEDDING)
    assert store.upsert_passages(client, "c", []) == 0


# --- what the query side relies on ------------------------------------------------------


def test_local_mode_runs_two_prefetch_legs_fused_with_rrf(client):
    """The retrieval piece depends on this working in local mode, the no-Docker setup."""
    store.create_collection(client, LOCAL, EMBEDDING)
    store.upsert_passages(client, "c", [passage(n) for n in (1, 2, 3)])
    response = client.query_points(
        "c",
        prefetch=[
            models.Prefetch(query=[1.0, 3.0, 0.0], using="dense", limit=3),
            models.Prefetch(
                query=models.SparseVector(indices=[2], values=[1.0]), using="bm25", limit=3
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=3,
        with_payload=True,
    )
    ranked = [p.payload["chunk_id"] for p in response.points]
    # Passage 3 wins the dense leg and passage 2 the sparse leg; RRF puts both above passage 1,
    # which neither leg ranks first.
    assert set(ranked[:2]) == {"d_s0_c2", "d_s0_c3"}
    assert ranked[2] == "d_s0_c1"
