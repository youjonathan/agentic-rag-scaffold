"""Judge prompts and parsing, and the retrying default judge function (on a scripted model)."""

import json

import pytest
from answer_fakes import ScriptedModel, text_response

from agentic_rag.evaluation import judge
from agentic_rag.llm.base import TransientModelError
from agentic_rag.llm.types import Message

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


def test_default_judge_fn_sends_the_prompt_as_one_user_message_at_temperature_zero():
    llm = ScriptedModel(text_response("{}"))
    assert judge.default_judge_fn(llm)("the prompt") == "{}"
    call = llm.calls[0]
    assert call["messages"] == [Message(role="user", text="the prompt")]
    assert call["system"] == "" and call["tools"] is None
    assert call["temperature"] == 0 and call["max_tokens"] == 300


def test_default_judge_fn_uses_the_max_tokens_it_is_given():
    llm = ScriptedModel(text_response("{}"))
    judge.default_judge_fn(llm, max_tokens=900)("p")
    assert llm.calls[0]["max_tokens"] == 900


def test_a_full_run_builds_the_judge_with_the_setup_files_max_tokens(demo_config, tmp_path, monkeypatch):
    from dataclasses import replace

    from agentic_rag.evaluation import runner

    seen = {}

    def fake_default_judge_fn(llm, **kw):
        seen.update(kw)
        return lambda prompt: "{}"

    monkeypatch.setattr(judge, "default_judge_fn", fake_default_judge_fn)
    monkeypatch.setattr("agentic_rag.llm.registry.get_model", lambda settings: object())
    config = replace(demo_config, judge=replace(demo_config.judge, max_tokens=777))
    runner.run(config, [], answer_fn=lambda m, c: {}, out_path=tmp_path / "r.jsonl")
    assert seen == {"max_tokens": 777}


def test_default_judge_fn_retries_transient_errors_with_backoff():
    llm = ScriptedModel(TransientModelError("rate limited"), TransientModelError("overloaded"), text_response("ok"))
    sleeps = []
    assert judge.default_judge_fn(llm, sleep=sleeps.append)("p") == "ok"
    assert len(llm.calls) == 3
    assert sleeps == [2.0, 6.0]


def test_default_judge_fn_gives_up_after_three_attempts():
    llm = ScriptedModel(*[TransientModelError("down") for _ in range(3)])
    with pytest.raises(TransientModelError):
        judge.default_judge_fn(llm, sleep=lambda s: None)("p")
    assert len(llm.calls) == 3


def test_default_judge_fn_does_not_retry_any_other_error():
    llm = ScriptedModel(ValueError("bad request"), text_response("never reached"))
    with pytest.raises(ValueError, match="bad request"):
        judge.default_judge_fn(llm, sleep=lambda s: None)("p")
    assert len(llm.calls) == 1
