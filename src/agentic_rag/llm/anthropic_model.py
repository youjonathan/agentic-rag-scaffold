"""The Claude connector: everything specific to Claude lives in this file and its two data
files (`models.json`, `model_params.py`).

It translates the neutral messages of `types.py` to Claude's request format and the reply
back. It is also the only place the Anthropic client is built (ruff rule TID251 bans the
client classes everywhere else): one place means one set of timeouts, retries and key
handling, and one thing for a test to replace. The production system this design comes from
had the same rule, so that every call (answers, question rewriting, evaluation judges) could
be counted and changed in one file.
"""

import functools
import json
import re
from typing import TYPE_CHECKING, Any

import anthropic

from agentic_rag.config import api_key, env_name_for_message
from agentic_rag.llm.base import ModelUnavailableError, TransientModelError
from agentic_rag.llm.model_params import joined_text, request_kwargs
from agentic_rag.llm.types import Message, ModelReply, ToolCall, ToolSpec

if TYPE_CHECKING:
    from agentic_rag.config import ModelSettings

_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

# Claude's stop reasons, in the neutral words. Any other value maps to "other".
_STOP = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_calls",
    "max_tokens": "max_tokens",
    "refusal": "refused",
}

# What the SDK accepts when a proxy needs no key (`key_env = ""`); it refuses to build a client
# with none.
_NO_KEY_PLACEHOLDER = "no-key-needed"

# The SDK's TypeError for an argument `messages.create` has no parameter for.
_UNEXPECTED_ARGUMENT = re.compile(r"unexpected keyword argument '([^']+)'")


@functools.cache
def _build_client(key: str, base_url: str | None) -> "anthropic.Anthropic":
    """The SDK client, built on first use and cached per key and address. The SDK's own
    timeout and retry defaults apply: transient 429 and 5xx errors are retried by the SDK
    itself."""
    return anthropic.Anthropic(api_key=key, base_url=base_url)


def get_client(key_env: str, base_url: str | None = None) -> "anthropic.Anthropic":
    """The client for the key held in the environment variable `key_env` ("" means no key is
    needed). A missing key is an error here, at the first use, not a confusing authentication
    failure later. (A raised error is not cached, so setting the key and calling again works.)"""
    key = api_key(key_env) if key_env else _NO_KEY_PLACEHOLDER
    if not key:
        raise ModelUnavailableError(
            f"{env_name_for_message(key_env)} is not set. Put it in .env (see .env.example); the Claude model "
            "named in the setup file needs it."
        )
    return _build_client(key, base_url)


def _blocks_out(messages: list[Message]) -> list[dict]:
    """Claude messages for the neutral ones. A run of tool and user messages becomes ONE
    user message (tool results first, in order, because Claude requires them first and
    answered together), so the roles alternate as Claude requires."""
    if not messages:
        raise ValueError("a request needs at least one message")
    out: list[dict] = []
    pending: list[Message] = []  # the current run of user / tool messages

    def flush():
        if not pending:
            return
        if len(pending) == 1 and pending[0].role == "user":
            out.append({"role": "user", "content": pending[0].text})
        else:
            blocks: list[dict] = []
            for m in pending:
                if m.role == "tool":
                    block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.text}
                    if m.is_error:
                        block["is_error"] = True
                    blocks.append(block)
                else:
                    blocks.append({"type": "text", "text": m.text})
            out.append({"role": "user", "content": blocks})
        pending.clear()

    for m in messages:
        if m.role == "assistant":
            flush()
            out.append({"role": "assistant", "content": _assistant_content(m)})
        else:
            pending.append(m)
    flush()
    return out


def _assistant_content(message: Message) -> Any:
    # The reply goes back whole, thinking blocks included: Sonnet 5.5 requires it. That is
    # what `provider_state` holds. A message from another provider (or a stored history) has
    # none and is rebuilt from its text and calls.
    if message.provider_state is not None:
        return message.provider_state
    if not message.tool_calls:
        return message.text
    blocks: list[dict] = [{"type": "text", "text": message.text}] if message.text else []
    blocks += [
        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
        for c in message.tool_calls
    ]
    return blocks


def _reply_in(response) -> ModelReply:
    calls = []
    for block in response.content:
        if getattr(block, "type", None) != "tool_use":
            continue
        arguments = block.input
        raw = None
        if not isinstance(arguments, dict):
            raw, arguments = json.dumps(arguments, default=str), {}
        calls.append(ToolCall(id=block.id, name=block.name, arguments=arguments, raw_arguments=raw))
    text = joined_text(response.content)
    reason = response.stop_reason
    return ModelReply(
        text=text,
        tool_calls=tuple(calls),
        stop=_STOP.get(reason, "other"),
        stop_detail=str(reason),
        model_reported=getattr(response, "model", None) or None,
        usage={f: getattr(response.usage, f, 0) or 0 for f in _USAGE_FIELDS},
        message=Message(
            role="assistant", text=text, tool_calls=tuple(calls), provider_state=response.content
        ),
    )


class AnthropicModel:
    """`ChatModel` for one Claude model."""

    def __init__(self, settings: "ModelSettings", *, client=None):
        self._model = settings.model
        self._key_env = settings.key_name
        self._base_url = settings.base_url
        self._request = dict(settings.request)
        self._client = client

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
            "max_tokens": max_tokens,
            "messages": _blocks_out(messages),
            **request_kwargs(self._model, temperature),
            # The role's `[<role>.request]` options win over the `models.json` ones, so a
            # setup file can set (or override) any `messages.create` argument for its model.
            **self._request,
        }
        if tools:
            request["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
            if not tools_enabled:
                request["tool_choice"] = {"type": "none"}
        if system:
            # Prompt caching in its simplest form: one breakpoint on the system prompt caches
            # the tool list and the prompt together (the prefix order is tools, system,
            # messages). Only a request with tools has a long prefix that repeats on every
            # round, so only it asks for the breakpoint.
            request["system"] = (
                [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
                if tools
                else system
            )
        client = self._client or get_client(self._key_env, self._base_url)
        try:
            response = client.messages.create(**request)
        except TypeError as exc:
            # An option from `[<role>.request]` that the SDK does not accept (options are
            # provider-specific: one written for another provider's server, say). Stop with one
            # clear line instead of failing the same way on every call.
            found = _UNEXPECTED_ARGUMENT.search(str(exc))
            if found and found.group(1) in self._request:
                raise ModelUnavailableError(
                    f"the Claude connector does not accept the request option {found.group(1)!r} "
                    "from the [<role>.request] table in the setup file. Request options are "
                    "specific to a provider: delete or edit that table."
                ) from exc
            raise
        except (anthropic.RateLimitError, anthropic.APIConnectionError) as exc:
            raise TransientModelError(f"Claude is not answering right now: {exc}") from exc
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            where = env_name_for_message(self._key_env) if self._key_env else "the setup file"
            raise ModelUnavailableError(
                f"Claude refused the key in {where}: check it is valid and may use the model "
                f"{self._model!r}."
            ) from exc
        except anthropic.NotFoundError as exc:
            raise ModelUnavailableError(
                f"Claude has no model named {self._model!r} (404). Check the model name in the setup file."
            ) from exc
        except anthropic.APIStatusError as exc:
            # 5xx includes 529, Anthropic's "overloaded" status; a 4xx is our mistake and is
            # raised as it is.
            if exc.status_code >= 500:
                raise TransientModelError(f"Claude is not answering right now: {exc}") from exc
            raise
        return _reply_in(response)
