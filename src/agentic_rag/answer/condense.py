"""Rewrite a follow-up question into one standalone search query.

A first turn has nothing to condense against and passes through with no model call. A
follow-up ("what did the second one measure?") is rewritten by a cheap model so search sees
a query with no pronouns left in it.

The conversation is flattened into ONE user message rather than forwarded turn by turn:
forwarding the real messages put the model in the assistant seat, so it replied to the user
instead of rewriting, again and again in the production system this design comes from. The rewrite is also checked before it is trusted, and on any failure the raw last user
turn is used and `condensed` is False: degrade visibly, never silently.
"""

import logging

from agentic_rag.answer.prompt import strip_sources_section
from agentic_rag.config import CondenseSettings
from agentic_rag.llm.base import ChatModel
from agentic_rag.llm.registry import get_model
from agentic_rag.llm.types import Message

logger = logging.getLogger(__name__)

CONDENSE_SYSTEM_PROMPT = """You rewrite a user's latest message into a single standalone search query for a document collection.

You will be given prior conversation turns for context, followed by the latest user message. Resolve pronouns and other references in the latest user message so the rewritten query stands on its own without any conversational context. When the user refers to a specific document or author mentioned earlier (for example "the second one you mentioned"), identify that exact referent in the prior turns and name it in the query (title, authors, year, topic) rather than substituting a generic topical phrase.

Leave out instructions about the reply's length, format, tone or layout; the query carries only the topic. If the latest message is only such an instruction about the previous answer, the query is the previous answer's topic.

Never answer the question, never refuse, never comment on your own capabilities. Your entire output is the rewritten query itself: a single line, at most 30 words, no quotation marks, no preamble, no explanation."""

# Openers that mark the output as an answer or refusal, not a query. Each was seen in a real
# row where the rewrite silently failed. Compared case-insensitively after leading `*` and `#`.
_ANSWER_OPENERS = (
    "i appreciate", "i cannot", "i can't", "i don't", "i do not", "i need to", "i'm sorry",
    "i am sorry", "i apologize", "you're right", "you are right", "here's", "here is", "sure",
    "certainly", "unfortunately",
)
_MAX_QUERY_WORDS = 40  # the prompt asks for 30; a little slack, anything longer is an answer
_MAX_ASSISTANT_CHARS = 2500  # long earlier answers must not push the real question out


def _looks_like_answer(text: str) -> bool:
    """True when `text` reads like an answer or refusal rather than a search query."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if len(lines) > 1 and lines[0].endswith(":"):  # a heading followed by a list
        return True
    if lines[0].lstrip("*#").strip().lower().startswith(_ANSWER_OPENERS):
        return True
    return len(text.split()) > _MAX_QUERY_WORDS


def _flatten_transcript(messages: list[dict]) -> str:
    """Prior turns plus the latest user message as ONE user-role string."""
    lines = []
    for turn in messages[:-1]:
        content = turn.get("content", "")
        if turn.get("role") == "assistant":
            content = strip_sources_section(content)
            if len(content) > _MAX_ASSISTANT_CHARS:
                content = content[:_MAX_ASSISTANT_CHARS] + "…"
            lines.append(f"Assistant: {content}")
        else:
            lines.append(f"User: {content}")
    return (
        "Here is a conversation between a user and an assistant, for context only:\n\n"
        + "\n".join(lines)
        + f"\n\nLatest user message:\n{messages[-1]['content']}\n\n"
        "Rewrite the latest user message as a standalone search query."
    )


def condense_query(
    messages: list[dict], settings: CondenseSettings, *, llm: ChatModel | None = None
) -> tuple[str, bool]:
    """`(search_query, condensed)` for the last user turn of `messages` (role/content dicts).
    `condensed` is False when no rewrite happened: a first turn, an API failure, an empty
    rewrite, or a rewrite that looks like an answer or is too long. `llm` defaults to the
    model named in `settings`."""
    last = messages[-1]["content"]
    if not any(m.get("role") == "assistant" for m in messages):
        return last, False
    try:
        reply = (llm or get_model(settings)).complete(
            system=CONDENSE_SYSTEM_PROMPT,
            messages=[Message(role="user", text=_flatten_transcript(messages))],
            max_tokens=settings.max_tokens,
            temperature=0,
        )
        rewrite = reply.text.strip()
        if not rewrite:
            logger.warning("condense: empty rewrite; using the raw last user turn")
            return last, False
        if _looks_like_answer(rewrite):
            logger.warning("condense: rewrite looks like an answer; using the raw turn: %r", rewrite[:120])
            return last, False
        # A clean query may be followed by chatter; the first non-empty line is the query.
        return next(line.strip() for line in rewrite.splitlines() if line.strip()), True
    except Exception:
        logger.warning("condense: call failed; using the raw last user turn", exc_info=True)
        return last, False
