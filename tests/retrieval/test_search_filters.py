"""Filter construction and the shape of the Qdrant call (a fake client, no network)."""

from types import SimpleNamespace

from qdrant_client import models

from agentic_rag.retrieval import search
from agentic_rag.retrieval.search import _build_payload_filter, hybrid_search


def test_no_constraints_means_no_filter():
    assert _build_payload_filter() is None
    assert _build_payload_filter(document_ids=[], section=[]) is None


def test_each_constraint_is_a_must_condition():
    flt = _build_payload_filter(document_ids=["a", "b"], section=["Intro"])
    by_key = {c.key: c.match.any for c in flt.must}
    assert by_key == {"document_id": ["a", "b"], "section": ["Intro"]}
    assert flt.must_not is None


def test_the_filters_nothing_uses_are_not_accepted():
    """`source_type` and year filters were written but no tool, script or test of the shipped
    code ever passed them, so they were removed rather than kept as untested code."""
    import pytest

    for name in ("source_type", "year_min", "year_max"):
        with pytest.raises(TypeError):
            _build_payload_filter(**{name: 1})


class _RecordingClient:
    def __init__(self):
        self.kwargs = None

    def query_points(self, **kwargs):
        self.kwargs = kwargs
        point = SimpleNamespace(payload={"chunk_id": "x", "chunk_text": "t"}, score=0.5)
        return SimpleNamespace(points=[point])


def test_hybrid_search_builds_two_prefetch_legs_fused_with_rrf(monkeypatch, config):
    monkeypatch.setattr(search, "embed_query_dense", lambda query, settings: [0.1, 0.2])
    monkeypatch.setattr(search, "embed_query_sparse", lambda query: {"indices": [3], "values": [1.5]})
    client = _RecordingClient()

    result = hybrid_search(client, "q", config, top_k=7, document_ids=["tiny-doc"], section=["Intro"])

    kwargs = client.kwargs
    assert kwargs["collection_name"] == "tiny"
    assert kwargs["limit"] == 7
    assert kwargs["query"] == models.FusionQuery(fusion=models.Fusion.RRF)
    dense_leg, bm25_leg = kwargs["prefetch"]
    assert (dense_leg.using, dense_leg.limit, dense_leg.query) == ("dense", 7, [0.1, 0.2])
    assert (bm25_leg.using, bm25_leg.limit) == ("bm25", 7)
    assert bm25_leg.query == models.SparseVector(indices=[3], values=[1.5])
    assert dense_leg.filter == bm25_leg.filter
    assert {c.key for c in dense_leg.filter.must} == {"document_id", "section"}
    assert result == [{"chunk_id": "x", "chunk_text": "t", "rrf_score": 0.5}]


def test_top_k_defaults_to_the_setup_file(monkeypatch, config):
    monkeypatch.setattr(search, "embed_query_dense", lambda query, settings: [0.0])
    monkeypatch.setattr(search, "embed_query_sparse", lambda query: {"indices": [], "values": []})
    client = _RecordingClient()
    hybrid_search(client, "q", config)
    assert client.kwargs["limit"] == config.search_top_k
    assert client.kwargs["prefetch"][0].filter is None


def test_every_field_a_search_filters_on_has_a_payload_index():
    from agentic_rag.store import KEYWORD_INDEXES

    built = _build_payload_filter(document_ids=["a"], section=["S"])
    assert {c.key for c in built.must} == set(KEYWORD_INDEXES)
