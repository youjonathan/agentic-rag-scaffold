"""Require `Authorization: Bearer <key>` on every request to the vLLM server.

vLLM's own `--api-key` check covers only paths that start with `/v1`; other routes it mounts
(for example `POST /invocations`) answer without a key. This is a pure ASGI middleware that
vLLM loads with `--middleware auth_middleware.BearerKeyMiddleware`, so it wraps the whole app.
There are no exceptions: no path is open, `/health` included (Modal waits for the port to
accept connections and does not need an HTTP health route). If `MODAL_LLM_API_KEY` is missing
or empty, every request is refused.
"""

import hashlib
import hmac
import json
import os

KEY_ENV = "MODAL_LLM_API_KEY"
_BODY = json.dumps({"error": "Unauthorized"}).encode()


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def is_authorized(authorization: str | None, key: str | None) -> bool:
    """True only for `Bearer <key>` with a non-empty key; compared in constant time."""
    if not key or not authorization:
        return False
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return False
    # Hashing first makes both sides the same length, so the comparison leaks nothing.
    return hmac.compare_digest(_digest(token), _digest(key))


class BearerKeyMiddleware:
    def __init__(self, app):
        self.app = app
        self.key = os.environ.get(KEY_ENV, "")

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):  # lifespan etc.
            return await self.app(scope, receive, send)
        authorization = None
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                authorization = value.decode("latin-1")
                break
        if is_authorized(authorization, self.key):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return None
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(_BODY)).encode()),
                    (b"www-authenticate", b"Bearer"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": _BODY})
        return None
