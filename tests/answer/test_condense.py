"""Question rewriting: first-turn passthrough, a good rewrite, and each fallback."""

import pytest
from answer_fakes import FakeAnthropic, text_response

from src.answer.condense import CONDENSE_SYSTEM_PROMPT, _looks_like_answer, condense_query
from src.config import CondenseSettings

SETTINGS = CondenseSettings(model="claude-haiku-5-5", max_tokens=200)
FOLLOW_UP = [
    {"role": "user", "content": "What is the framework?"},
    {"role": "assistant", "content": "A voluntary framework."},
    {"role": "user", "content": "Who wrote it?"},
]


def test_first_turn_passes_through_with_no_model_call():
    client = FakeAnthropic()
    assert condense_query([{"role": "user", "content": "Hi"}], SETTINGS, client=client) == ("Hi", False)
    assert client.calls == []


def test_follow_up_is_rewritten_in_one_user_message():
    client = FakeAnthropic(text_response("  Who wrote the AI RMF?\n\nIt was written by NIST.  "))
    assert condense_query(FOLLOW_UP, SETTINGS, client=client) == ("Who wrote the AI RMF?", True)
    call = client.calls[0]
    assert "temperature" not in call and call["thinking"] == {"type": "disabled"}
    (message,) = call["messages"]
    assert message["role"] == "user"
    assert "A voluntary framework." in message["content"] and "Who wrote it?" in message["content"]
    assert call["system"] == CONDENSE_SYSTEM_PROMPT  # the rewrite call carries the rewrite prompt, not the answer prompt


@pytest.mark.parametrize(
    "reply",
    [
        RuntimeError("api down"),
        text_response("   \n"),
        text_response("I cannot browse the web, but I can say the framework is voluntary."),
        text_response("Here is the query: who wrote it"),
        text_response("Heading:\n- one\n- two"),
        text_response("word " * 41),
    ],
    ids=["api-error", "empty", "refusal", "answer-opener", "heading-then-list", "too-long"],
)
def test_every_failure_falls_back_to_the_raw_turn(reply):
    client = FakeAnthropic(reply)
    assert condense_query(FOLLOW_UP, SETTINGS, client=client) == ("Who wrote it?", False)


def test_looks_like_answer_accepts_a_plain_query():
    assert not _looks_like_answer("Who wrote the AI RMF?")
