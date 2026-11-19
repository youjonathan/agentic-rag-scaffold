"""RetryingClient retries timeouts only (a fake client, no network)."""

import logging

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from agentic_rag.retrieval.qdrant_retry import RetryingClient, is_timeout


def _timeout():
    return ResponseHandlingException(httpx.ReadTimeout("timed out"))


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.flag = "plain"

    def query_points(self, **kwargs):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_timeout_then_success_retries_once(caplog):
    fake = FakeClient([_timeout(), "ok"])
    with caplog.at_level(logging.WARNING):
        assert RetryingClient(fake, 1).query_points(query="secret words") == "ok"
    assert fake.calls == 2
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "secret words" not in warning.getMessage()


def test_non_timeout_error_is_not_retried():
    fake = FakeClient([UnexpectedResponse(404, "Not Found", b"", httpx.Headers()), "ok"])
    with pytest.raises(UnexpectedResponse):
        RetryingClient(fake, 1).query_points()
    assert fake.calls == 1


def test_connection_refused_is_not_retried():
    fake = FakeClient([ResponseHandlingException(httpx.ConnectError("refused")), "ok"])
    with pytest.raises(ResponseHandlingException):
        RetryingClient(fake, 1).query_points()
    assert fake.calls == 1


def test_retries_exhausted_raises():
    fake = FakeClient([_timeout(), _timeout(), "ok"])
    with pytest.raises(ResponseHandlingException):
        RetryingClient(fake, 1).query_points()
    assert fake.calls == 2


def test_zero_retries_and_attributes_pass_through():
    fake = FakeClient([_timeout()])
    wrapped = RetryingClient(fake, 0)
    assert wrapped.flag == "plain"
    with pytest.raises(ResponseHandlingException):
        wrapped.query_points()
    assert fake.calls == 1


def test_is_timeout_accepts_a_bare_httpx_timeout():
    assert is_timeout(httpx.ConnectTimeout("x"))
    assert not is_timeout(ValueError("x"))
