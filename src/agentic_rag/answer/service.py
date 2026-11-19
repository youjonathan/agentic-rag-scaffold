"""One conversation turn as a function call: drains the loop's events into one dict."""

import atexit

from agentic_rag.answer.loop import run_conversation_stream
from agentic_rag.config import CorpusConfig

# One Qdrant client per index for the life of the process. Local mode (an on-disk folder)
# lets only one client open the folder at a time, and a server client keeps its connections
# open, so every turn shares the same one.
_qdrant_clients: dict[tuple, object] = {}


def default_qdrant_client(config: CorpusConfig):
    """The shared Qdrant client for this document set, built on first use. Raises
    `IndexNotFoundError` (after closing the client) if the folder or the collection does not
    exist, that is, if nothing was ingested yet."""
    settings = config.qdrant
    key = (settings.url, settings.path, settings.collection)
    if key not in _qdrant_clients:
        from agentic_rag.retrieval.qdrant_retry import RetryingClient
        from agentic_rag.store import get_client, require_collection

        client = get_client(settings)
        # `get_client` returns the plain client. A server client is wrapped here, once, so a
        # timed-out call is retried; a local client is never wrapped (it has no timeouts).
        if settings.url is not None:
            client = RetryingClient(client, settings.timeout_retries)
        require_collection(client, settings.collection)
        # Closed while the interpreter is still whole: a local client left to garbage
        # collection at shutdown prints a confusing traceback.
        atexit.register(client.close)
        _qdrant_clients[key] = client
    return _qdrant_clients[key]


def answer_conversation(
    messages: list[dict],
    config: CorpusConfig,
    *,
    llm=None,
    condense_llm=None,
    qdrant_client=None,
    catalog=None,
    ops=None,
) -> dict:
    """Answer the last user turn of `messages`. Returns `answer`, `chunks` (every passage shown
    this turn, in citation-number order, whether or not the answer cites any: the answer text
    carries a "Sources Used" list only when it cites one), `query` (what search used),
    `condensed`, `rerank_degraded`, `used_search`, `status` ("ok", "round_cap", "no_answer" or
    "refused"), `round_cap_reached` (true whenever the round cap forced the tools-off call, even
    when that call returned no text and `status` says so), `truncated`, `rounds`, `tool_calls`
    (the trace), `model`, `model_reported`, `retrieved` and `usage` (token counts, summed over
    every call in the turn, the question rewrite not included)."""
    result: dict = {"query": messages[-1]["content"], "chunks": []}
    for event in run_conversation_stream(
        messages,
        config,
        llm=llm,
        condense_llm=condense_llm,
        qdrant_client=qdrant_client,
        catalog=catalog,
        ops=ops,
    ):
        if event["event"] == "meta":
            result["chunks"] = event["sources"]
            for key in ("query", "condensed", "rerank_degraded", "used_search", "retrieved"):
                result[key] = event[key]
        elif event["event"] == "done":
            for key in (
                "answer", "status", "round_cap_reached", "truncated", "rounds", "tool_calls", "model", "model_reported", "usage",
            ):
                result[key] = event[key]
    return result

