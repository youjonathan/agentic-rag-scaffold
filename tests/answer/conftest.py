import pytest
from answer_fakes import make_ops

from agentic_rag.answer.loop import run_conversation_stream


@pytest.fixture
def ops():
    return make_ops()


@pytest.fixture
def run(claude_config, ops):
    """`run(llm, messages=None, **kw)` -> the list of events from one turn. `llm` answers and
    rewrites questions alike (replies are taken in order). Retrieval and catalog are fakes; the
    Qdrant client is a placeholder the fakes ignore."""

    def go(llm, messages=None, **kw):
        kw.setdefault("ops", ops)
        kw.setdefault("condense_llm", llm)
        kw.setdefault("qdrant_client", object())
        messages = messages or [{"role": "user", "content": "What is risk?"}]
        return list(run_conversation_stream(messages, claude_config, llm=llm, **kw))

    return go
