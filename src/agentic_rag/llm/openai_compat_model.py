"""The connector for the OpenAI-style chat-completions format.

OpenAI, Gemini's OpenAI-compatible endpoint, Groq, Together and local servers such as Ollama
all accept this request shape, so one connector covers them: the setup file names the server
with `base_url` and the key variable with `key_env` (`key_env = ""` for a local server that
needs none). It translates the neutral messages of `types.py` to chat-completions messages
and the reply back, using the `openai` SDK the embeddings already use.

Reasoning models put their thinking either inside the content as `<think>...</think>` or in a
separate `reasoning` / `reasoning_content` field. The answer text never contains it; it is
kept only in the reply's `provider_state`, which this connector never sends back.
"""

import functools
import json
import re
import uuid
from typing import TYPE_CHECKING, Any

import openai

from agentic_rag.config import api_key, env_name_for_message
from agentic_rag.llm.base import ModelUnavailableError, TransientModelError
from agentic_rag.llm.types import Message, ModelReply, ToolCall, ToolSpec

if TYPE_CHECKING:
    from agentic_rag.config import ModelSettings

# The OpenAI-style finish reasons, in the neutral words. Any other value maps to "other".
_STOP = {
    "stop": "end",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "length": "max_tokens",
    "content_filter": "refused",
}

# What the SDK accepts when a server needs no key (`key_env = ""`); it refuses to build a
# client with none. A local server ignores it.
_NO_KEY_PLACEHOLDER = "no-key-needed"

_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.DOTALL)


@functools.cache
def _build_client(key: str, base_url: str | None) -> "openai.OpenAI":
    """The SDK client, built on first use and cached per key and address. The SDK's own
    timeout and retry defaults apply: it retries 429 and 5xx answers and connection errors
    itself before raising."""
    return openai.OpenAI(api_key=key, base_url=base_url)


def get_client(key_env: str, base_url: str | None = None) -> "openai.OpenAI":
    """The client for the key held in the environment variable `key_env` ("" means no key is
    needed and no variable is read). A missing key is an error here, at the first use."""
    key = api_key(key_env) if key_env else _NO_KEY_PLACEHOLDER
    if not key:
        raise ModelUnavailableError(
            f"{env_name_for_message(key_env)} is not set. Put it in .env (see .env.example); the model named in "
            'the setup file needs it (or set key_env = "" if the server needs no key).'
        )
    return _build_client(key, base_url)


def split_thinking(content: str | None) -> tuple[str, str]:
    """(answer text, thinking) for a message's content. Handles a closed block, a block cut
    off by the token limit (no closing tag) and a server that already removed the opening tag."""
    content = content or ""
    thinking = [m[len("<think>") : -len("</think>")] for m in _THINK_CLOSED.findall(content)]
    content = _THINK_CLOSED.sub("", content)
    if "<think>" in content:  # never closed
        content, _, rest = content.partition("<think>")
        thinking.append(rest)
    elif "</think>" in content:  # opening tag missing
        rest, _, content = content.rpartition("</think>")
        thinking.append(rest)
    return content.strip(), "\n".join(t.strip() for t in thinking if t.strip())


def _messages_out(system: str, messages: list[Message]) -> list[dict]:
    if not messages:
        raise ValueError("a request needs at least one message")
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m.role == "user":
            out.append({"role": "user", "content": m.text})
        elif m.role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.tool_call_id,
                    "content": f"Error: {m.text}" if m.is_error else m.text,
                }
            )
        else:
            entry: dict[str, Any] = {"role": "assistant", "content": m.text or None}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            out.append(entry)
    return out


def _tool_call_in(raw) -> ToolCall:
    function = raw.function
    text = function.arguments
    arguments: Any = {}
    bad = None
    if isinstance(text, dict):  # some servers send an object instead of a JSON string
        arguments = text
    elif text is None or not str(text).strip():
        arguments = {}  # a call with no arguments
    else:
        try:
            arguments = json.loads(text)
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            bad, arguments = str(text), {}
    return ToolCall(
        id=raw.id or f"call_{uuid.uuid4().hex[:24]}",
        name=function.name,
        arguments=arguments,
        raw_arguments=bad,
    )


def _reply_in(response) -> ModelReply:
    usage = {}
    if getattr(response, "usage", None) is not None:
        usage = {
            "input_tokens": getattr(response.usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(response.usage, "completion_tokens", 0) or 0,
        }
    choices = getattr(response, "choices", None) or []
    if not choices:
        message = Message(role="assistant")
        return ModelReply(
            text="", stop="other", stop_detail="no choices in the reply", usage=usage, message=message
        )
    choice = choices[0]
    raw = choice.message
    text, thinking = split_thinking(getattr(raw, "content", None))
    for name in ("reasoning_content", "reasoning"):
        field = getattr(raw, name, None)
        if isinstance(field, str) and field.strip():
            thinking = "\n".join(p for p in (field.strip(), thinking) if p)
            break
    calls = tuple(_tool_call_in(c) for c in (getattr(raw, "tool_calls", None) or []))
    reason = choice.finish_reason
    # Some local servers answer "stop" with tool calls present; the calls decide.
    stop = "tool_calls" if calls else _STOP.get(reason, "other")
    if calls and reason == "length":
        stop = "max_tokens"  # the calls may be cut off; the loop reports it as truncated
    return ModelReply(
        text=text,
        tool_calls=calls,
        stop=stop,
        stop_detail=str(reason),
        model_reported=getattr(response, "model", None) or None,
        usage=usage,
        message=Message(
            role="assistant",
            text=text,
            tool_calls=calls,
            provider_state={"thinking": thinking} if thinking else None,
        ),
    )


def _has_version_path(base_url: str) -> bool:
    """True when the address ends in a version path (`/v1`, `/v1beta/openai/`, `/openai/`),
    the form chat-completions servers use; a 404 from one without it often means the address
    is wrong, not the model."""
    path = base_url.split("?")[0].rstrip("/")
    return bool(re.search(r"/(?:v\d+\w*|openai)$", path))


class OpenAICompatibleModel:
    """`ChatModel` for one model behind a chat-completions server."""

    def __init__(self, settings: "ModelSettings", *, client=None):
        self._model = settings.model
        self._key_env = settings.key_name
        self._base_url = settings.base_url
        self._request = dict(settings.request)
        self._client = client

    def _where(self) -> str:
        return self._base_url or "the OpenAI API"

    def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        tools_enabled: bool = True,
        max_tokens: int,
        temperature: float | None = None,
    ) -> ModelReply:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": _messages_out(system, messages),
            # `max_tokens`, not `max_completion_tokens`: OpenAI's newer name is rejected by
            # many local and third-party servers, while every server of this format accepts
            # `max_tokens` (OpenAI itself still does for chat models, except its o-series).
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            request["temperature"] = temperature
        if tools and tools_enabled:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ]
        # With tools off, neither `tools` nor `tool_choice` is sent. `tool_choice: "none"` is
        # ignored by Ollama (the model still returns tool calls), so the only dependable way
        # to stop a call is to declare no tools. The history may still hold earlier tool calls
        # and results: Ollama accepts that (checked against qwen3:8b). OpenAI's documentation
        # does not say a `tools` list is required to replay tool messages, but that is not
        # tested here (no paid calls); a server that did insist on `tools` would answer 400,
        # which is raised as it is.
        if self._request:
            # The role's `[<role>.request]` options go in the body as they are. `extra_body`,
            # not top-level arguments: the SDK merges it into the JSON it sends, so an option
            # the SDK has no parameter for (Ollama's `think`, a provider's own field) reaches
            # the server, where a top-level argument it does not know would be a TypeError.
            request["extra_body"] = dict(self._request)
        client = self._client or get_client(self._key_env, self._base_url)
        try:
            response = client.chat.completions.create(**request)
        except openai.AuthenticationError as exc:
            raise ModelUnavailableError(
                f"{self._where()} refused the key in {env_name_for_message(self._key_env) if self._key_env else 'the setup file'}: check it is valid."
            ) from exc
        except openai.APITimeoutError as exc:
            raise TransientModelError(f"{self._where()} did not answer in time: {exc}") from exc
        except openai.APIConnectionError as exc:
            if self._base_url:
                raise ModelUnavailableError(
                    f"cannot reach the model server at {self._base_url} (is it running? "
                    "for Ollama, start it with `ollama serve`)."
                ) from exc
            raise TransientModelError(f"cannot reach {self._where()}: {exc}") from exc
        except openai.RateLimitError as exc:
            raise TransientModelError(f"{self._where()} is rate limiting: {exc}") from exc
        except openai.NotFoundError as exc:
            if not self._base_url:
                hint = " Check the model name in the setup file."
            elif _has_version_path(self._base_url):
                hint = f" Pull it first with `ollama pull {self._model}` if the server is Ollama."
            else:
                hint = (
                    " Check the address too (Ollama's is http://localhost:11434/v1), or pull the model"
                    f" with `ollama pull {self._model}` if the server is Ollama."
                )
            raise ModelUnavailableError(
                f"{self._where()} has no model named {self._model!r} (404).{hint}"
            ) from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise TransientModelError(f"{self._where()} is not answering right now: {exc}") from exc
            raise
        return _reply_in(response)
