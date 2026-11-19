"""The interface every model connector implements, and the errors callers handle."""

from typing import Protocol

from agentic_rag.llm.types import Message, ModelReply, ToolSpec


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
    `agentic_rag.llm.registry.get_model`), so the name is not a parameter here."""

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
        """One request. `system` may be empty. `tools_enabled=False` means the model may not
        call a tool in this reply (the history may still contain earlier calls and results).
        How that is enforced is the connector's business: Claude declares the tools and sets
        `tool_choice` to none, while the chat-completions connector declares no tools, because
        some servers (Ollama) ignore `tool_choice: "none"`. A caller still treats any tool
        call in such a reply as not made: it never runs one.
        `temperature=None` sends none; a connector also drops a temperature its model rejects."""
        ...
