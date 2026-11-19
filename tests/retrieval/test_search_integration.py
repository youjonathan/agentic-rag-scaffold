"""`hybrid_search` against an in-memory Qdrant: both legs run and are fused."""

from agentic_rag.retrieval import search
from agentic_rag.retrieval.search import hybrid_search
from tests.retrieval.conftest import add_passages, make_passage

QUERY_DENSE = [1.0, 0.0, 0.0, 0.0]
QUERY_SPARSE = {"indices": [7], "values": [1.0]}


def _seed(client):
    passages = [
        make_passage("dense-only", "doc-a", "One", 0, 0),
        make_passage("keyword-only", "doc-b", "One", 0, 0, year="2024"),
        make_passage("neither", "doc-a", "Two", 1, 1),
    ]
    add_passages(
        client,
        passages,
        {
            # Closest to the query by meaning; shares no keyword with it.
            "dense-only": ([1.0, 0.0, 0.0, 0.0], {"indices": [3], "values": [1.0]}),
            # Shares the query's keyword; points the opposite way by meaning.
            "keyword-only": ([-1.0, 0.0, 0.0, 0.0], {"indices": [7], "values": [1.0]}),
            "neither": ([0.0, 0.0, 1.0, 0.0], {"indices": [5], "values": [1.0]}),
        },
    )


def _patch_embedders(monkeypatch):
    monkeypatch.setattr(search, "embed_query_dense", lambda query, settings: QUERY_DENSE)
    monkeypatch.setattr(search, "embed_query_sparse", lambda query: QUERY_SPARSE)


def test_passage_found_by_only_one_leg_comes_back_fused(monkeypatch, memory_client, config):
    _seed(memory_client)
    _patch_embedders(monkeypatch)

    # With top_k=2 the dense leg returns dense-only and neither; the keyword leg returns
    # keyword-only alone. Each is first in its own leg, so both outrank `neither`.
    results = hybrid_search(memory_client, "q", config, top_k=2)

    assert {r["chunk_id"] for r in results} == {"dense-only", "keyword-only"}
    assert all("rrf_score" in r and r["rrf_score"] > 0 for r in results)
    assert "vector" not in results[0]


def test_filters_apply_to_both_legs(monkeypatch, memory_client, config):
    _seed(memory_client)
    _patch_embedders(monkeypatch)

    only_b = hybrid_search(memory_client, "q", config, document_ids=["doc-b"])
    assert [r["chunk_id"] for r in only_b] == ["keyword-only"]

    section_two = hybrid_search(memory_client, "q", config, document_ids=["doc-a"], section=["Two"])
    assert [r["chunk_id"] for r in section_two] == ["neither"]


def test_no_match_is_an_empty_list(monkeypatch, memory_client, config):
    _seed(memory_client)
    _patch_embedders(monkeypatch)
    assert hybrid_search(memory_client, "q", config, document_ids=["nope"]) == []
