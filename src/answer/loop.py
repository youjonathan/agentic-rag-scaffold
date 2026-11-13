"""The tool-calling answer loop: one conversational turn, as a stream of events.

Each round the model chooses among the tools in `tools.py` (or answers); the loop runs the
calls, feeds the results back, and stops when the model answers or the round cap is reached.
Nothing here decides which tool fits the question: a document-list question needs only
`catalog_*`, a content question only `search`, and a question about one named document
resolves it in the catalog and then searches or reads inside it.

One entry point, `run_conversation_stream`, yields in this order:
  {"event": "tool_call", "i", "op", "args", "ok", "result", "summary", "error", "failure_kind"}
      once per executed call, as it completes;
  {"event": "meta", "retrieved", "used_search", "sources", "query", "condensed", "rerank_degraded"};
  {"event": "delta", "text"}      the whole answer (it is not token-streamed);
  {"event": "done", "answer", "elapsed_s", "status", "truncated", "rounds", "tool_calls",
                    "model", "model_reported", "usage", "round_cap_reached"}; `status` is "ok",
      "round_cap", "no_answer" (the last reply had no text) or "refused" (stop reason refusal);
      `round_cap_reached` is true whenever the cap forced the tools-off call, whatever that
      call returned, so a cap that ended in "no_answer" is still visible.
`service.answer_conversation` drains it into one dict, so there is one loop and no second
copy of the tool-running logic.
"""

import logging
import time

from src.answer.condense import condense_query
from src.answer.prompt import (
    CITATION_MARKER,
    cited_numbers,
    format_sources_list,
    strip_sources_section,
    system_prompt,
)
from src.answer.state import TurnState, default_ops
from src.answer.tools import TOOLS, execute_tool_call, tool_result_content
from src.config import CorpusConfig
from src.llm.claude_client import get_client
from src.llm.model_params import joined_text, request_kwargs

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8

# A reply that cites [n] when nothing was shown this turn (typically a rewrite of the previous
# answer, "make it shorter") carries an earlier turn's numbers with no sources behind them.
# It is sent back once. The model is asked, not forced: Sonnet 5.5 rejects a forced tool call.
_SEARCH_FIRST_NOTICE = (
    "No search or read was run in this turn, so the citations in your reply have no sources "
    "behind them. Call the search tool now, before writing anything (it uses the user's latest "
    "message and the conversation topic). Then write the reply again exactly as the user asked, "
    "citing each claim with [n] from this turn's results. Do not tell the user about this step."
)
# On the last call the model has no tools left. Without this it would still sometimes write
# as if it could keep looking.
ROUND_CAP_NOTICE = (
    "The tool-round cap has been reached; no more tools can be called. Answer the question "
    "now from the tool results above, following every grounding and citation rule, and say "
    "plainly that the answer may be incomplete."
)

# What the user is shown when the last reply has no text at all (an empty end_turn,
# max_tokens reached before any text, a refusal). It is a fixed sentence, never a blank
# answer, and the turn's status says which case it was: "no_answer" or "refused".
NO_ANSWER_TEXT = "The model returned no answer text (stop reason: {reason}), so there is no answer to show."
REFUSED_TEXT = "The model refused to answer (stop reason: refusal), so there is no answer to show."

_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _with_cap_notice(loop_messages: list) -> list:
    """A copy of the messages with the cap notice added to the last user message (the
    previous round's tool results). Tool results must stay first in that message, so the
    notice goes after them."""
    last = loop_messages[-1]
    content = last["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    return [*loop_messages[:-1], {**last, "content": [*content, {"type": "text", "text": ROUND_CAP_NOTICE}]}]


def run_conversation_stream(
    messages: list[dict],
    config: CorpusConfig,
    *,
    model: str | None = None,
    client=None,
    qdrant_client=None,
    catalog=None,
    ops=None,
):
    """Answer the last user turn of `messages` (role/content dicts). `client` is the Anthropic
    client, `qdrant_client` the Qdrant client, `catalog` the document list and `ops` the
    retrieval and catalog functions; each defaults to the real thing, built on first use.
    `model` is used for every call in the loop (default `config.generation.model`)."""
    t0 = time.perf_counter()
    model = model or config.generation.model
    client = client or get_client()
    ops = ops or default_ops()
    if qdrant_client is None:
        from src.answer.service import default_qdrant_client  # lazy: service imports this module

        qdrant_client = default_qdrant_client(config)
    if catalog is None:
        catalog = ops.build_catalog(config)

    # The program appends its own "Sources Used" list to an answer that cites a passage, and
    # answers come back as history; the model must not see (and copy the style of) a list
    # from an earlier turn.
    messages = [
        {**m, "content": strip_sources_section(m["content"])} if m.get("role") == "assistant" else m
        for m in messages
    ]
    query, condensed = condense_query(messages, config.condense, client=client)
    state = TurnState(qdrant_client, config, ops, query)

    # Prompt caching in its simplest form: one breakpoint on the system prompt caches the
    # tool list and the prompt together (the prefix order is tools, system, messages). They
    # are identical on every round of every turn.
    system = [{"type": "text", "text": system_prompt(config), "cache_control": {"type": "ephemeral"}}]
    usage = dict.fromkeys(_USAGE_FIELDS, 0)

    def call(loop_messages: list, **extra):
        response = client.messages.create(
            model=model,
            max_tokens=config.generation.max_tokens,
            system=system,
            tools=TOOLS,
            messages=loop_messages,
            **request_kwargs(model, config.generation.temperature),
            **extra,
        )
        for field in _USAGE_FIELDS:
            usage[field] += getattr(response.usage, field, 0) or 0
        return response

    loop_messages: list = [{"role": m["role"], "content": m["content"]} for m in messages]
    tool_calls: list[dict] = []
    status = "ok"
    round_cap_reached = False
    nudged = False
    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        response = call(loop_messages)

        if response.stop_reason != "tool_use":
            if (
                not nudged
                and round_num < MAX_TOOL_ROUNDS
                and not tool_calls
                and not state.registry.sources
                and CITATION_MARKER.search(joined_text(response.content))
            ):
                nudged = True
                loop_messages.append({"role": "assistant", "content": response.content})
                loop_messages.append({"role": "user", "content": _SEARCH_FIRST_NOTICE})
                continue
            break

        if round_num == MAX_TOOL_ROUNDS:
            # Still asking for tools at the cap. Do NOT run the pending calls: half a process
            # must never pass for a whole one. That reply is usually tool calls with no text,
            # so returning it would show a blank answer and throw away everything already
            # read. Drop it and make one last call with tools off, so the model answers from
            # the results it has. (The tools are still sent: earlier turns contain tool calls.)
            status = "round_cap"
            round_cap_reached = True
            response = call(_with_cap_notice(loop_messages), tool_choice={"type": "none"})
            break

        tool_results = []
        for block in response.content:
            if getattr(block, "type", None) != "tool_use":
                continue
            outcome = execute_tool_call(block.name, block.input, catalog=catalog, state=state)
            if not outcome["ok"]:
                logger.warning("tool call failed: op=%s error=%s", block.name, str(outcome["error"])[:500])
            entry = {
                "op": block.name,
                "args": block.input,
                "ok": outcome["ok"],
                "result": outcome["result"],
                "summary": outcome["summary"],
                "error": outcome["error"],
                "failure_kind": outcome["failure_kind"],
            }
            tool_calls.append(entry)
            yield {"event": "tool_call", "i": len(tool_calls), **entry}
            if outcome["ok"]:
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": tool_result_content(outcome)}
                )
            else:
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": outcome["error"], "is_error": True}
                )
        # The reply goes back whole (thinking blocks included): Sonnet 5.5 requires it.
        loop_messages.append({"role": "assistant", "content": response.content})
        loop_messages.append({"role": "user", "content": tool_results})

    sources = state.registry.sources
    answer = strip_sources_section(joined_text(response.content))
    refusal = response.stop_reason == "refusal"
    if refusal:
        status = "refused"
    if not answer:
        # Also covers the tools-off call at the round cap. Without this the turn would
        # return an empty answer with status "ok".
        status = "refused" if refusal else "no_answer"
        answer = REFUSED_TEXT if refusal else NO_ANSWER_TEXT.format(reason=response.stop_reason)
    elif cited_numbers(answer, len(sources)):
        # The full list, so entry n is still source [n]. An answer that cites no shown
        # passage (a decline, a document-list answer) gets no list; the meta and done events
        # and the service result still carry every passage that was shown.
        answer = f"{answer}\n\n{format_sources_list(sources)}"

    yield {
        "event": "meta",
        "retrieved": state.retrieved,
        "used_search": bool(state.searches),
        "sources": sources,
        "query": query,
        "condensed": condensed,
        "rerank_degraded": state.rerank_degraded,
    }
    yield {"event": "delta", "text": answer}
    yield {
        "event": "done",
        "answer": answer,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "status": status,
        "round_cap_reached": round_cap_reached,
        # The last reply stopped because it ran out of room, not because it was finished.
        "truncated": response.stop_reason == "max_tokens",
        "rounds": round_num,
        "tool_calls": tool_calls,
        "model": model,
        "model_reported": getattr(response, "model", None) or None,
        "usage": usage,
    }
