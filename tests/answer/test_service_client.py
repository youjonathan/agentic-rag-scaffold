"""`default_qdrant_client`: one shared client per index; a server client is wrapped in the
timeout-retry wrapper exactly once, a local client never."""

from dataclasses import replace

import pytest

from agentic_rag.answer import service
from agentic_rag.retrieval.qdrant_retry import RetryingClient
from agentic_rag.store import IndexNotFoundError


class _PlainClient:
    def __init__(self, exists=True):
        self.exists, self.closed = exists, False

    def collection_exists(self, name):
        return self.exists

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(service, "_qdrant_clients", {})


def _config(demo_config, **qdrant):
    return replace(demo_config, qdrant=replace(demo_config.qdrant, **qdrant))


def test_server_client_is_wrapped_once(demo_config, monkeypatch):
    monkeypatch.setattr("agentic_rag.store.get_client", lambda settings: _PlainClient())
    config = _config(demo_config, url="http://localhost:6333", path=None)
    client = service.default_qdrant_client(config)
    assert isinstance(client, RetryingClient)
    assert not isinstance(client._client, RetryingClient)
    assert service.default_qdrant_client(config) is client  # shared, not wrapped again


def test_local_client_is_not_wrapped(demo_config, monkeypatch):
    plain = _PlainClient()
    monkeypatch.setattr("agentic_rag.store.get_client", lambda settings: plain)
    assert service.default_qdrant_client(demo_config) is plain


def test_a_missing_collection_closes_the_client_before_raising(demo_config, monkeypatch):
    empty = _PlainClient(exists=False)
    monkeypatch.setattr("agentic_rag.store.get_client", lambda settings: empty)
    with pytest.raises(IndexNotFoundError, match="scripts/ingest.py"):
        service.default_qdrant_client(demo_config)
    assert empty.closed  # a local folder allows one open client; this one must not linger
    assert service._qdrant_clients == {}  # nothing was cached
