"""The one plain message format the answer loop, the question rewriter and the judge speak.

Nothing here knows any provider's wire format. A connector (`anthropic_model.py`, and others
added beside it) translates these types to its provider's request and back. Four types:

- `ToolSpec`: a tool the model may call, described with a JSON Schema.
- `ToolCall`: one call the model made.
- `Message`: one turn of the conversation (user, assistant or tool result).
- `ModelReply`: what one `ChatModel.complete` call returns.
"""

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict  # a JSON Schema object describing the arguments


@dataclass(frozen=True)
class ToolCall:
    id: str  # the provider's id for the call; the matching tool message repeats it
    name: str
    arguments: dict
    # Set when the provider sent arguments that were not valid JSON (the text as received).
    # `arguments` is then empty. The tool layer reports the call as a failed step instead of
    # the whole turn crashing.
    raw_arguments: str | None = None


@dataclass(frozen=True)
class Message:
    """One turn. `role` is "user", "assistant" or "tool".

    - user: `text`.
    - assistant: `text` (may be empty) and `tool_calls` (the calls it made, if any).
    - tool: the result of one call: `tool_call_id` and `text`; `is_error` marks a call that
      failed. One tool message per call, in the order of the calls.
    """

    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    is_error: bool = False
    # Opaque to everything except the connector that made it: whatever that connector must
    # send back unchanged on a later request (Claude's thinking blocks, for one). Only an
    # assistant message carries it. The loop never looks inside.
    provider_state: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if self.role not in ("user", "assistant", "tool"):
            raise ValueError(f"unknown message role {self.role!r}")
        if self.role == "tool" and not self.tool_call_id:
            raise ValueError("a tool message needs the tool_call_id of the call it answers")
        if self.role != "tool" and (self.tool_call_id or self.is_error):
            raise ValueError("only a tool message has tool_call_id or is_error")
        if self.role != "assistant" and (self.tool_calls or self.provider_state is not None):
            raise ValueError("only an assistant message has tool_calls or provider_state")


@dataclass(frozen=True, kw_only=True)
class ModelReply:
    text: str  # the reply's text, all text parts joined; may be empty
    tool_calls: tuple[ToolCall, ...] = ()
    # Why the model stopped, in words every provider maps onto:
    #   "end"         finished its answer
    #   "tool_calls"  stopped to have tools run (always set when `tool_calls` is non-empty
    #                 and the reply is complete)
    #   "max_tokens"  ran out of room
    #   "refused"     declined to answer
    #   "other"       anything else; `stop_detail` has the provider's own word
    stop: Literal["end", "tool_calls", "max_tokens", "refused", "other"]
    stop_detail: str = ""  # the provider's own stop reason, for messages
    model_reported: str | None = None  # the model name the provider says it ran
    # Token counts for this one call: "input_tokens", "output_tokens" and, where the provider
    # has them, "cache_read_input_tokens" and "cache_creation_input_tokens".
    usage: dict = field(default_factory=dict)
    message: Message  # this reply as a history entry, to append before the next call
