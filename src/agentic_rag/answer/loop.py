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
      "round_cap", "no_answer" (the last reply had no text) or "refused" (the model refused);
      `round_cap_reached` is true whenever the cap forced the tools-off call, whatever that
      call returned, so a cap that ended in "no_answer" is still visible.
`service.answer_conversation` drains it into one dict, so there is one loop and no second
copy of the tool-running logic.
"""

import logging
import time

from agentic_rag.answer.condense import condense_query
from agentic_rag.answer.prompt import (
    CITATION_MARKER,
    cited_numbers,
    format_sources_list,
    strip_sources_section,
    system_prompt,
)
from agentic_rag.answer.state import TurnState, default_ops
from agentic_rag.answer.tools import TOOLS, execute_call, tool_result_content
from agentic_rag.config import CorpusConfig
from agentic_rag.llm.base import ChatModel
from agentic_rag.llm.registry import get_model
from agentic_rag.llm.types import Message, ModelReply

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8

# A reply that cites [n] when nothing was shown this turn (typically a rewrite of the previous
# answer, "make it shorter") carries an earlier turn's numbers with no sources behind them.
# It is sent back once. The model is asked, not forced: some models reject a forced tool call.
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
REFUSED_TEXT = "The model refused to answer (stop reason: {reason}), so there is no answer to show."

_USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def run_conversation_stream(
    messages: list[dict],
    config: CorpusConfig,
    *,
    llm: ChatModel | None = None,
    condense_llm: ChatModel | None = None,
    qdrant_client=None,
    catalog=None,
    ops=None,
):
    """Answer the last user turn of `messages` (role/content dicts). `llm` is the answering
    model and `condense_llm` the question rewriter (each a `ChatModel`), `qdrant_client` the
    Qdrant client, `catalog` the document list and `ops` the retrieval and catalog functions;
    each defaults to the real thing, built on first use from `config`. Every call in the loop
    uses `llm`."""
    t0 = time.perf_counter()
    model = config.generation.model
    llm = llm or get_model(config.generation)
    ops = ops or default_ops()
    if qdrant_client is None:
        # lazy: service imports this module
        from agentic_rag.answer.service import default_qdrant_client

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
    query, condensed = condense_query(messages, config.condense, llm=condense_llm)
    state = TurnState(qdrant_client, config, ops, query)

    system = system_prompt(config)
    usage = dict.fromkeys(_USAGE_FIELDS, 0)

    def call(history: list[Message], *, tools_enabled: bool = True) -> ModelReply:
        reply = llm.complete(
            system=system,
            messages=history,
            tools=TOOLS,
            tools_enabled=tools_enabled,
            max_tokens=config.generation.max_tokens,
            temperature=config.generation.temperature,
        )
        for field, count in reply.usage.items():
            usage[field] = usage.get(field, 0) + (count or 0)
        return reply

    history = [Message(role=m["role"], text=m["content"]) for m in messages]
    tool_calls: list[dict] = []
    status = "ok"
    round_cap_reached = False
    nudged = False
    for round_num in range(1, MAX_TOOL_ROUNDS + 1):
        reply = call(history)

        if not (reply.stop == "tool_calls" and reply.tool_calls):
            if (
                not nudged
                and round_num < MAX_TOOL_ROUNDS
                and not tool_calls
                and not state.registry.sources
                and CITATION_MARKER.search(reply.text)
            ):
                nudged = True
                history.append(reply.message)
                history.append(Message(role="user", text=_SEARCH_FIRST_NOTICE))
                continue
            break

        if round_num == MAX_TOOL_ROUNDS:
            # Still asking for tools at the cap. Do NOT run the pending calls: half a process
            # must never pass for a whole one. That reply is usually tool calls with no text,
            # so returning it would show a blank answer and throw away everything already
            # read. Drop it and make one last call with tools off, so the model answers from
            # the results it has. Whatever tool calls that last reply still carries (a server
            # may ignore "no tools") are never run: only its text is used, and with no text
            # the fixed no-answer sentence below applies.
            status = "round_cap"
            round_cap_reached = True
            reply = call([*history, Message(role="user", text=ROUND_CAP_NOTICE)], tools_enabled=False)
            break

        results = []
        for tool_call in reply.tool_calls:
            outcome = execute_call(tool_call, catalog=catalog, state=state)
            if not outcome["ok"]:
                logger.warning("tool call failed: op=%s error=%s", tool_call.name, str(outcome["error"])[:500])
            entry = {
                "op": tool_call.name,
                "args": tool_call.arguments,
                "ok": outcome["ok"],
                "result": outcome["result"],
                "summary": outcome["summary"],
                "error": outcome["error"],
                "failure_kind": outcome["failure_kind"],
            }
            tool_calls.append(entry)
            yield {"event": "tool_call", "i": len(tool_calls), **entry}
            results.append(
                Message(
                    role="tool",
                    tool_call_id=tool_call.id,
                    text=tool_result_content(outcome) if outcome["ok"] else outcome["error"],
                    is_error=not outcome["ok"],
                )
            )
        # The reply goes back whole (the connector keeps whatever it needs in it).
        history.append(reply.message)
        history.extend(results)

    sources = state.registry.sources
    answer = strip_sources_section(reply.text)
    refusal = reply.stop == "refused"
    if refusal:
        status = "refused"
    if not answer:
        # Also covers the tools-off call at the round cap. Without this the turn would
        # return an empty answer with status "ok".
        status = "refused" if refusal else "no_answer"
        template = REFUSED_TEXT if refusal else NO_ANSWER_TEXT
        answer = template.format(reason=reply.stop_detail)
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
        "truncated": reply.stop == "max_tokens",
        "rounds": round_num,
        "tool_calls": tool_calls,
        "model": model,
        "model_reported": reply.model_reported or None,
        "usage": usage,
    }
