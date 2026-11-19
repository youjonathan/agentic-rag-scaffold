"""Retry wrapper for a Qdrant server client.

A hosted Qdrant that has sat idle can answer its first searches slowly. The client waits
`timeout_s` per call; a call that still times out is retried `retries` times. Only a
timeout is retried: a 404, a bad request or a refused connection raises at once, because
repeating it cannot help.

qdrant-client's REST path catches every transport error and re-raises it as
`ResponseHandlingException(source)`, so a read timeout arrives as that exception with the
`httpx.TimeoutException` in `.source`. gRPC is not used here.
"""

import logging

import httpx
from qdrant_client.http.exceptions import ResponseHandlingException

logger = logging.getLogger(__name__)


def is_timeout(exc: BaseException) -> bool:
    """True when `exc` is a Qdrant REST call that timed out (not any other failure)."""
    if isinstance(exc, ResponseHandlingException):
        exc = exc.source
    return isinstance(exc, httpx.TimeoutException)


class RetryingClient:
    """Wraps a `QdrantClient`: every method call retries on a timeout, other attributes pass through."""

    def __init__(self, client, retries: int):
        self._client = client
        self._retries = max(0, retries)

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            attempt = 0
            while True:
                try:
                    return attr(*args, **kwargs)
                except Exception as exc:
                    if attempt >= self._retries or not is_timeout(exc):
                        raise
                    attempt += 1
                    logger.warning(
                        "Qdrant %s timed out; retry %d of %d", name, attempt, self._retries
                    )

        return call
