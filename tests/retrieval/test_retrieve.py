"""`retrieve` is hybrid search then rerank with the setup file's settings."""

import agentic_rag.retrieval as retrieval


def test_retrieve_chains_search_and_rerank(monkeypatch, config):
    calls = {}

    def fake_search(client, query, cfg, **filters):
        calls["search"] = (client, query, filters)
        return [{"chunk_text": "a"}, {"chunk_text": "b"}]

    def fake_rerank(query, candidates, settings):
        calls["rerank"] = (query, candidates, settings)
        return candidates[:1]

    monkeypatch.setattr(retrieval, "hybrid_search", fake_search)
    monkeypatch.setattr(retrieval, "rerank_passages", fake_rerank)

    result = retrieval.retrieve("client", "q", config, document_ids=["d"], section=["S"])

    assert result == [{"chunk_text": "a"}]
    assert calls["search"] == ("client", "q", {"document_ids": ["d"], "section": ["S"]})
    assert calls["rerank"][2] is config.rerank
