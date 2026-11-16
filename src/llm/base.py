"""The interface every model connector implements, and the errors callers handle."""

from typing import Protocol

from src.llm.types import Message, ModelReply, ToolSpec


class ModelError(RuntimeError):
    """A model call failed in a way the caller can describe in one line."""


class ModelUnavailableError(ModelError):
    """The provider cannot be used: its key is not set, or it cannot be reached. The scripts
    print the message as one line."""


class TransientModelError(ModelError):
    """A failure that is worth trying again: rate limit, connection trouble, a 5xx status.
    The connector has already used its provider's own retries."""


class ChatModel(Protocol):
    """One model, ready to call. A connector is built for one model name (see
    `src.llm.registry.get_model`), so the name is not a parameter here."""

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
        """One request. `system` may be empty. `tools_enabled=False` with `tools` given means
        the tools are listed but the model may not call them (the history contains earlier
        calls, which some providers only accept if the tools are still declared).
        `temperature=None` sends none; a connector also drops a temperature its model rejects."""
        ...
