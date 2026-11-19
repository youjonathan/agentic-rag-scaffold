"""Rerank: scores on success, a visible flagged fallback on failure, `none` unflagged."""

import copy
import logging
from types import SimpleNamespace

import pytest

from agentic_rag.retrieval import rerank as rerank_module
from agentic_rag.retrieval.rerank import rerank, rerank_degraded

CANDIDATES = [
    {"chunk_text": "alpha", "title": "Alpha"},
    {"chunk_text": "beta", "title": "Beta"},
    {"chunk_text": "gamma", "title": "Gamma"},
]


class _FakeCohere:
    def __init__(self, results=None, error=None):
        self.results, self.error, self.seen = results, error, None

    def rerank(self, *, model, query, documents, top_n):
        self.seen = {"model": model, "query": query, "documents": documents, "top_n": top_n}
        if self.error:
            raise self.error
        return SimpleNamespace(
            results=[SimpleNamespace(index=i, relevance_score=s) for i, s in self.results[:top_n]]
        )


@pytest.fixture(autouse=True)
def _clear_caches():
    rerank_module._cohere_client.cache_clear()
    rerank_module._local_model.cache_clear()


@pytest.fixture
def cohere_key(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "fake-key")


def test_empty_candidates(with_rerank):
    assert rerank("q", [], with_rerank("cohere").rerank) == []
    assert rerank_degraded([]) is False


def test_cohere_success_scores_and_orders(monkeypatch, cohere_key, with_rerank):
    fake = _FakeCohere([(1, 0.9), (0, 0.3)])
    monkeypatch.setattr(rerank_module, "_cohere_client", lambda key: fake)
    settings = with_rerank("cohere").rerank

    result = rerank("query", CANDIDATES, settings)

    assert [r["title"] for r in result] == ["Beta", "Alpha"]
    assert [r["rerank_score"] for r in result] == [0.9, 0.3]
    assert rerank_degraded(result) is False
    assert fake.seen["top_n"] == 2 and fake.seen["documents"] == ["alpha", "beta", "gamma"]


def test_the_number_kept_is_the_setup_files_top_n(monkeypatch, cohere_key, with_rerank):
    fake = _FakeCohere([(2, 0.9), (1, 0.5), (0, 0.1)])
    monkeypatch.setattr(rerank_module, "_cohere_client", lambda key: fake)
    settings = with_rerank("cohere", top_n=3).rerank
    assert len(rerank("q", CANDIDATES, settings)) == 3
    assert fake.seen["top_n"] == 3


def test_failure_falls_back_flagged_without_touching_the_input(monkeypatch, cohere_key, with_rerank, caplog):
    monkeypatch.setattr(
        rerank_module, "_cohere_client", lambda key: _FakeCohere(error=RuntimeError("rate limit"))
    )
    before = copy.deepcopy(CANDIDATES)

    with caplog.at_level(logging.ERROR, logger=rerank_module.logger.name):
        result = rerank("q", CANDIDATES, with_rerank("cohere").rerank)

    assert [r["title"] for r in result] == ["Alpha", "Beta"]
    assert all(r["rerank_degraded"] is True and "rerank_score" not in r for r in result)
    assert rerank_degraded(result) is True
    assert before == CANDIDATES
    assert all(r is not c for r, c in zip(result, CANDIDATES, strict=False))
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.exc_info is not None and "rate limit" in str(record.exc_info[1])


def test_missing_cohere_key_degrades_the_same_way(monkeypatch, with_rerank, caplog):
    monkeypatch.setattr(rerank_module, "_cohere_client", lambda key: pytest.fail("no key, no call"))
    with caplog.at_level(logging.ERROR, logger=rerank_module.logger.name):
        result = rerank("q", CANDIDATES, with_rerank("cohere").rerank)
    assert rerank_degraded(result) and len(result) == 2
    assert "COHERE_API_KEY" in str(caplog.records[-1].exc_info[1])


def test_provider_none_is_unflagged(with_rerank):
    result = rerank("q", CANDIDATES, with_rerank("none", model=None).rerank)
    assert result == CANDIDATES[:2]
    assert rerank_degraded(result) is False
    assert all("rerank_score" not in r for r in result)


def test_local_success_sorts_by_score(monkeypatch, with_rerank):
    class _Model:
        def rerank(self, query, documents):
            return iter([0.1, 0.8, 0.5])

    monkeypatch.setattr(rerank_module, "_local_model", lambda name: _Model())
    result = rerank("q", CANDIDATES, with_rerank("local").rerank)
    assert [r["title"] for r in result] == ["Beta", "Gamma"]
    assert [r["rerank_score"] for r in result] == [0.8, 0.5]


def test_local_failure_degrades(monkeypatch, with_rerank, caplog):
    def broken(name):
        raise OSError("model could not be loaded")

    monkeypatch.setattr(rerank_module, "_local_model", broken)
    with caplog.at_level(logging.ERROR, logger=rerank_module.logger.name):
        result = rerank("q", CANDIDATES, with_rerank("local").rerank)
    assert rerank_degraded(result) and [r["title"] for r in result] == ["Alpha", "Beta"]
    assert any(r.levelno == logging.ERROR for r in caplog.records)
