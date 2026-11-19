"""The command-line scripts' error paths: one clear line and a non-zero exit, never a traceback."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import pytest

from agentic_rag.store import IndexNotFoundError

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ask(monkeypatch, demo_config):
    module = load_script("ask")
    monkeypatch.setattr(module, "load_corpus", lambda path: demo_config)
    monkeypatch.setattr(module, "require_api_keys", lambda *names: None)
    return module


def _events(status, answer="An answer [1].", truncated=False, round_cap_reached=False):
    meta = {"event": "meta", "retrieved": 0, "used_search": False, "sources": [], "query": "q",
            "condensed": False, "rerank_degraded": False}
    done = {"event": "done", "answer": answer, "elapsed_s": 0.1, "status": status, "round_cap_reached": round_cap_reached,
            "truncated": truncated,
            "rounds": 1, "tool_calls": [], "model": "m", "model_reported": None, "usage": {}}
    return [meta, {"event": "delta", "text": answer}, done]


def test_ask_on_a_missing_index_prints_one_line_and_exits_1(ask, monkeypatch, capsys):
    def stream(messages, config):
        raise IndexNotFoundError("Qdrant collection 'demo' not found. Run scripts/ingest.py first.")
        yield  # pragma: no cover  (makes this a generator, like the real stream)

    monkeypatch.setattr(ask, "run_conversation_stream", stream)
    assert ask.main(["a question"]) == 1
    out = capsys.readouterr().out
    assert out == "Error: Qdrant collection 'demo' not found. Run scripts/ingest.py first.\n"


@pytest.mark.parametrize(
    ("status", "loud_line"),
    [
        ("no_answer", "NO ANSWER TEXT"),
        ("refused", "REFUSED"),
    ],
)
def test_ask_prints_the_status_and_a_loud_line_for_each_unusual_status(ask, monkeypatch, capsys, status, loud_line):
    monkeypatch.setattr(ask, "run_conversation_stream", lambda messages, config: iter(_events(status)))
    assert ask.main(["q"]) == 0
    out = capsys.readouterr().out
    assert f"status: {status}," in out and loud_line in out


@pytest.mark.parametrize("status", ["ok", "round_cap", "no_answer"])
def test_ask_reports_the_round_cap_from_the_boolean_whatever_the_status(ask, monkeypatch, capsys, status):
    events = _events(status, round_cap_reached=True)
    monkeypatch.setattr(ask, "run_conversation_stream", lambda messages, config: iter(events))
    ask.main(["q"])
    out = capsys.readouterr().out
    assert f"status: {status}, round cap reached," in out and "ROUND CAP REACHED" in out


def test_ask_status_ok_prints_no_loud_line(ask, monkeypatch, capsys):
    monkeypatch.setattr(ask, "run_conversation_stream", lambda messages, config: iter(_events("ok")))
    ask.main(["q"])
    out = capsys.readouterr().out
    assert "status: ok," in out
    assert not any(word in out for word in ("NO ANSWER TEXT", "REFUSED", "ROUND CAP", "DEGRADED"))


def test_the_key_list_for_ask_comes_from_the_one_shared_function(monkeypatch, claude_config):
    module = load_script("ask")
    asked = []
    hosted = replace(claude_config, embedding=replace(claude_config.embedding, provider="openai"))
    monkeypatch.setattr(module, "load_corpus", lambda path: hosted)

    def stop_after_recording(*names):
        asked.append(names)
        raise SystemExit(1)

    monkeypatch.setattr(module, "require_api_keys", stop_after_recording)
    with pytest.raises(SystemExit):
        module.main(["q"])
    assert asked == [("ANTHROPIC_API_KEY", "OPENAI_API_KEY")]


def test_run_eval_refuses_a_malformed_evaluation_set_before_any_call(monkeypatch, demo_config, tmp_path, capsys):
    run_eval = load_script("run_eval")
    bad = tmp_path / "set.json"
    bad.write_text(json.dumps({"entries": [{"id": "x", "question": "q?", "kind": "single_passage",
                                            "class": "answerable", "min_tool_calls": "two"}]}))
    monkeypatch.setattr(run_eval, "load_corpus", lambda path: replace(demo_config, eval_set=bad))
    monkeypatch.setattr(run_eval.runner, "run", lambda *a, **k: pytest.fail("a call was made"))
    assert run_eval.main(["run", "--retrieval-only"]) == 1
    out = capsys.readouterr().out
    assert "entry x: field 'min_tool_calls'" in out


def test_run_eval_on_a_missing_index_prints_one_line_and_exits_1(monkeypatch, demo_config, capsys, tmp_path):
    run_eval = load_script("run_eval")
    monkeypatch.setattr(run_eval, "load_corpus", lambda path: demo_config)

    def no_index(*args, **kwargs):
        raise IndexNotFoundError("the local index folder /x does not exist. Run scripts/ingest.py first.")

    monkeypatch.setattr(run_eval.runner, "run", no_index)
    assert run_eval.main(["run", "--retrieval-only", "--out", str(tmp_path / "r.jsonl")]) == 1
    assert capsys.readouterr().out == "Error: the local index folder /x does not exist. Run scripts/ingest.py first.\n"


def test_a_full_eval_with_an_unavailable_model_prints_one_line_and_exits_1(monkeypatch, demo_config, capsys, tmp_path):
    import agentic_rag.answer.service
    from agentic_rag.llm.base import ModelUnavailableError

    run_eval = load_script("run_eval")
    entries = tmp_path / "set.json"
    entries.write_text(json.dumps({"entries": [
        {"id": "x", "question": "q?", "kind": "single_passage", "class": "answerable"},
        {"id": "y", "question": "r?", "kind": "single_passage", "class": "answerable"},
    ]}))
    monkeypatch.setattr(run_eval, "load_corpus", lambda path: replace(demo_config, eval_set=entries))
    asked = []

    def down(messages, config):
        asked.append(messages)
        raise ModelUnavailableError("http://localhost:11434/v1 has no model named 'qwen3:8b' (404).")

    monkeypatch.setattr(agentic_rag.answer.service, "answer_conversation", down)
    assert run_eval.main(["run", "--out", str(tmp_path / "r.jsonl")]) == 1
    assert capsys.readouterr().out == "Error: http://localhost:11434/v1 has no model named 'qwen3:8b' (404).\n"
    assert len(asked) == 1


def test_ask_when_the_model_cannot_be_used_prints_one_line_and_exits_1(ask, monkeypatch, capsys):
    from agentic_rag.llm.base import ModelUnavailableError

    def stream(messages, config):
        raise ModelUnavailableError("MY_KEY is not set. Put it in .env (see .env.example).")
        yield  # pragma: no cover  (makes this a generator, like the real stream)

    monkeypatch.setattr(ask, "run_conversation_stream", stream)
    assert ask.main(["a question"]) == 1
    assert capsys.readouterr().out == "Error: MY_KEY is not set. Put it in .env (see .env.example).\n"


def test_a_full_eval_asks_for_the_judges_key_too_and_a_retrieval_run_for_none(monkeypatch, claude_config, tmp_path):
    run_eval = load_script("run_eval")
    entries = tmp_path / "set.json"
    entries.write_text(json.dumps({"entries": [{"id": "x", "question": "q?", "kind": "single_passage", "class": "answerable"}]}))
    config = replace(
        claude_config, eval_set=entries, judge=replace(claude_config.judge, key_env="JUDGE_KEY"),
    )
    monkeypatch.setattr(run_eval, "load_corpus", lambda path: config)
    asked = []

    def stop_after_recording(*names):
        asked.append(names)
        raise SystemExit(1)

    monkeypatch.setattr(run_eval, "require_api_keys", stop_after_recording)
    with pytest.raises(SystemExit):
        run_eval.main(["run"])
    assert asked == [("ANTHROPIC_API_KEY", "JUDGE_KEY")]
    monkeypatch.setattr(run_eval.runner, "run", lambda *a, **k: None)
    monkeypatch.setattr(run_eval, "format_report", lambda paths: "")
    run_eval.main(["run", "--retrieval-only", "--out", str(tmp_path / "r.jsonl")])
    assert asked == [("ANTHROPIC_API_KEY", "JUDGE_KEY")]  # no further ask
