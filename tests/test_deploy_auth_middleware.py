"""The Modal server's key check (deploy/auth_middleware.py), tested without vLLM or Modal."""

import asyncio
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "auth_middleware", Path(__file__).resolve().parent.parent / "deploy" / "auth_middleware.py"
)
auth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(auth)

KEY = "test-key-123"


def _call(path, headers, key=KEY, scope_type="http", monkeypatch=None):
    if key is None:
        monkeypatch.delenv(auth.KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(auth.KEY_ENV, key)
    reached = []

    async def app(scope, receive, send):
        reached.append(path)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": scope_type, "path": path, "method": "POST", "headers": headers}
    asyncio.run(auth.BearerKeyMiddleware(app)(scope, None, send))
    return reached, sent


def _bearer(value):
    return [(b"authorization", f"Bearer {value}".encode())]


@pytest.mark.parametrize("path", ["/v1/models", "/invocations", "/health", "/docs", "/metrics"])
def test_every_path_needs_the_key(monkeypatch, path):
    reached, sent = _call(path, [], monkeypatch=monkeypatch)
    assert not reached
    assert sent[0]["status"] == 401


@pytest.mark.parametrize("path", ["/v1/models", "/invocations", "/health"])
def test_right_key_passes_on_every_path(monkeypatch, path):
    reached, sent = _call(path, _bearer(KEY), monkeypatch=monkeypatch)
    assert reached == [path]
    assert sent[0]["status"] == 200


@pytest.mark.parametrize(
    "headers",
    [
        _bearer("wrong"),
        _bearer(""),
        [(b"authorization", KEY.encode())],  # no scheme
        [(b"authorization", f"Basic {KEY}".encode())],
    ],
)
def test_wrong_or_malformed_key_refused(monkeypatch, headers):
    reached, sent = _call("/invocations", headers, monkeypatch=monkeypatch)
    assert not reached
    assert sent[0]["status"] == 401


def test_scheme_is_case_insensitive(monkeypatch):
    reached, _ = _call("/v1/models", [(b"authorization", f"bearer {KEY}".encode())], monkeypatch=monkeypatch)
    assert reached


@pytest.mark.parametrize("key", [None, ""])
def test_no_configured_key_refuses_everything(monkeypatch, key):
    reached, sent = _call("/v1/models", _bearer(""), key=key, monkeypatch=monkeypatch)
    assert not reached
    assert sent[0]["status"] == 401


def test_websocket_without_key_is_closed(monkeypatch):
    reached, sent = _call("/v1/realtime", [], scope_type="websocket", monkeypatch=monkeypatch)
    assert not reached
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_lifespan_passes_through(monkeypatch):
    reached, _ = _call("/", [], scope_type="lifespan", monkeypatch=monkeypatch)
    assert reached
