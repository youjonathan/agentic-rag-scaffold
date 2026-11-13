"""Judge prompts and parsing, and the retrying default judge function (SDK and client faked)."""

import json

import anthropic
import httpx
import pytest

from src.evaluation import judge

REQUEST = httpx.Request("POST", "https://example.invalid/v1/messages")


# --- parsing -----------------------------------------------------------------------------


def test_parse_good_reply():
    reply = json.dumps({"label": "answered", "reason": "states a figure"})
    assert judge.parse_judge_json(reply, "label", judge.TERMINAL_LABELS) == {
        "label": "answered", "reason": "states a figure",
    }


def test_parse_strips_code_fences():
    reply = '```json\n{"verdict": "partially_correct", "reason": "omits one"}\n```'
    parsed = judge.parse_judge_json(reply, "verdict", judge.CORRECTNESS_VERDICTS)
    assert parsed["verdict"] == "partially_correct"
    assert judge.parse_judge_json('```\n{"label": "declined"}\n```', "label", judge.TERMINAL_LABELS) == {
        "label": "declined", "reason": "",
    }


def test_parse_rejects_a_label_outside_the_set():
    with pytest.raises(judge.JudgeError):
        judge.parse_judge_json('{"label": "maybe", "reason": "x"}', "label", judge.TERMINAL_LABELS)
    with pytest.raises(judge.JudgeError):  # a verdict is not a label
        judge.parse_judge_json('{"verdict": "correct"}', "label", judge.TERMINAL_LABELS)


@pytest.mark.parametrize("raw", ["", "I think it answered.", "{not json", "[1, 2]", '"answered"', "null"])
def test_parse_rejects_garbage_instead_of_guessing(raw):
    with pytest.raises(judge.JudgeError):
        judge.parse_judge_json(raw, "label", judge.TERMINAL_LABELS)


def test_judge_functions_fill_the_prompts_and_parse():
    seen = []

    def fake(prompt):
        seen.append(prompt)
        if "ANSWERED" in prompt:
            return '{"label": "answered", "reason": "r"}'
        return '{"verdict": "correct", "reason": "r"}'

    assert judge.judge_terminal("Q-text?", "A-text.", fake)["label"] == "answered"
    assert judge.judge_correctness("Q-text?", "A-text.", "G-text.", fake)["verdict"] == "correct"
    assert seen[0].endswith("Question: Q-text?\nReply: A-text.")
    assert seen[1].endswith("Question: Q-text?\nReference: G-text.\nReply: A-text.")


def test_prompts_use_this_repos_wording():
    assert "sources/corpus" not in judge.TERMINAL_PROMPT
    assert "{question}" in judge.TERMINAL_PROMPT and "{answer}" in judge.TERMINAL_PROMPT
    assert "{gold_answer}" in judge.CORRECTNESS_PROMPT


# --- default_judge_fn ----------------------------------------------------------------------


class FakeMessages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def fake_claude(monkeypatch):
    def install(outcomes):
        messages = FakeMessages(outcomes)
        client = type("Client", (), {"messages": messages})()
        monkeypatch.setattr("src.llm.claude_client.get_client", lambda: client)
        monkeypatch.setattr("src.llm.model_params.request_kwargs", lambda model, t: {"temperature": t})
        monkeypatch.setattr(
            "src.llm.model_params.joined_text", lambda content: "".join(b["text"] for b in content)
        )
        return messages

    return install


def reply(text):
    return type("Response", (), {"content": [{"text": text}]})()


def test_default_judge_fn_sends_prompt_and_model(fake_claude):
    messages = fake_claude([reply("{}")])
    assert judge.default_judge_fn("judge-model")("the prompt") == "{}"
    call = messages.calls[0]
    assert call["model"] == "judge-model"
    assert call["messages"] == [{"role": "user", "content": "the prompt"}]
    assert call["temperature"] == 0


def test_default_judge_fn_retries_transient_errors_with_backoff(fake_claude):
    server_error = anthropic.InternalServerError(
        "overloaded", response=httpx.Response(529, request=REQUEST), body=None
    )
    messages = fake_claude([anthropic.APIConnectionError(request=REQUEST), server_error, reply("ok")])
    sleeps = []
    assert judge.default_judge_fn("m", sleep=sleeps.append)("p") == "ok"
    assert len(messages.calls) == 3
    assert sleeps == [2.0, 6.0]


def test_default_judge_fn_gives_up_after_three_attempts(fake_claude):
    errors = [anthropic.APIConnectionError(request=REQUEST) for _ in range(3)]
    messages = fake_claude(errors)
    with pytest.raises(anthropic.APIConnectionError):
        judge.default_judge_fn("m", sleep=lambda s: None)("p")
    assert len(messages.calls) == 3


def test_default_judge_fn_does_not_retry_a_client_error(fake_claude):
    bad = anthropic.BadRequestError("bad", response=httpx.Response(400, request=REQUEST), body=None)
    messages = fake_claude([bad, reply("never reached")])
    with pytest.raises(anthropic.BadRequestError):
        judge.default_judge_fn("m", sleep=lambda s: None)("p")
    assert len(messages.calls) == 1
