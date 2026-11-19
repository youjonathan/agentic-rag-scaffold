"""A full fake run: the run file, per-entry errors, retrieval-only mode, and the load/select helpers."""

import json
from dataclasses import replace

import pytest
from evalfakes import DOC_A_CHUNK, DOC_B_CHUNK, ENTRIES, fake_answer_fn, fake_judge_fn

from agentic_rag.evaluation import runner
from agentic_rag.llm.base import ModelUnavailableError


def read(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return records[0], {r["id"]: r for r in records[1:]}


@pytest.fixture
def full_run(demo_config, entries, tmp_path):
    path = runner.run(
        demo_config, entries, answer_fn=fake_answer_fn, judge_fn=fake_judge_fn,
        out_path=tmp_path / "runs" / "full.jsonl",
    )
    return read(path)


def test_header_records_settings_and_hashes(full_run, demo_config):
    header, _ = full_run
    assert header["record"] == "header"
    assert header["n_entries"] == len(ENTRIES)
    assert header["retrieval_only"] is False
    assert header["models"]["answer"] == demo_config.generation.model
    assert header["models"]["judge"] == demo_config.judge.model
    assert header["providers"] == {"embedding": "local", "rerank": "local"}
    assert len(header["eval_set_sha256"]) == 64
    assert len(header["setup_sha256"]) == 64
    assert header["run_id"].endswith("Z") and header["started_at"].endswith("+00:00")
    assert len(header["prompts"]["terminal_sha256"]) == 64


def test_one_line_per_entry_with_the_answer_trace_and_sources(full_run):
    _, by_id = full_run
    assert list(by_id) == [e["id"] for e in ENTRIES]
    m1 = by_id["m1"]
    assert m1["kind"] == "multi_step" and m1["answer"] == "Other text [2]."
    assert [t["op"] for t in m1["trace"]] == ["search", "read_section"]
    assert m1["rounds"] == 2 and m1["rerank_degraded"] is True and m1["usage"]["input_tokens"] == 10
    assert [s["document_id"] for s in m1["sources"]] == ["doc-a", "doc-b"]
    assert m1["sources"][0]["pdf_page_start"] == 5 and m1["sources"][0]["text_head"].startswith("The alpha")
    assert m1["cited"] == [2] and m1["score"]["cited_right_passage"] is True
    assert by_id["f1"]["condensed"] is True and by_id["f1"]["has_history"] is True


def test_answer_fn_gets_history_plus_the_question(demo_config, entries, tmp_path):
    seen = []

    def spy(messages, config):
        seen.append((messages, config))
        return fake_answer_fn(messages, config)

    runner.run(demo_config, [e for e in entries if e["id"] == "f1"], answer_fn=spy,
               judge_fn=fake_judge_fn, out_path=tmp_path / "r.jsonl")
    messages, config = seen[0]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[-1]["content"] == "And the other one?"
    assert config is demo_config


def test_a_failing_answer_is_recorded_and_the_run_continues(full_run):
    _, by_id = full_run
    failed = by_id["e1"]
    assert failed["error"] == "answer: RuntimeError: model unavailable"
    assert failed["answer"] is None and failed["sources"] == [] and failed["terminal"] is None
    # every score that applies to it counts as not passed, none is dropped
    assert failed["score"]["retrieval_hit"] is False and failed["score"]["correct"] is False
    assert failed["score"]["declined_when_not_covered"] is None
    assert by_id["n2"]["error"] is None  # the entries after it still ran


def test_an_unavailable_model_stops_the_whole_run_from_the_answer_step(demo_config, entries, tmp_path):
    asked = []

    def down(messages, config):
        asked.append(messages[-1]["content"])
        raise ModelUnavailableError("the model server is not running")

    with pytest.raises(ModelUnavailableError, match="not running"):
        runner.run(demo_config, entries, answer_fn=down, judge_fn=fake_judge_fn, out_path=tmp_path / "r.jsonl")
    assert len(asked) == 1  # the run did not go on to the next question


def test_an_unavailable_judge_stops_the_whole_run_too(demo_config, entries, tmp_path):
    asked = []

    def down(prompt):
        asked.append(prompt)
        raise ModelUnavailableError("the judge model is not pulled")

    with pytest.raises(ModelUnavailableError, match="not pulled"):
        runner.run(demo_config, entries, answer_fn=fake_answer_fn, judge_fn=down, out_path=tmp_path / "r.jsonl")
    assert len(asked) == 1


def test_judge_replies_that_do_not_parse_are_judge_errors_never_guesses(demo_config, entries, tmp_path):
    def garbage_for_s1(prompt):
        return "no idea" if "What is the rule?" in prompt else fake_judge_fn(prompt)

    path = runner.run(demo_config, entries[:2], answer_fn=fake_answer_fn, judge_fn=garbage_for_s1,
                      out_path=tmp_path / "r.jsonl")
    _, by_id = read(path)
    assert by_id["s1"]["error"].startswith("judge: JudgeError")
    assert by_id["s1"]["terminal"] is None
    assert by_id["s1"]["score"]["answered_when_answerable"] is False
    assert by_id["s1"]["score"]["correct"] is False
    assert by_id["s2"]["error"] is None


def test_a_declined_reply_is_not_sent_to_the_correctness_judge(demo_config, entries, tmp_path):
    prompts = []

    def spy(prompt):
        prompts.append(prompt)
        return json.dumps({"label": "declined", "reason": "r"})

    runner.run(demo_config, entries[:1], answer_fn=fake_answer_fn, judge_fn=spy, out_path=tmp_path / "r.jsonl")
    assert len(prompts) == 1  # terminal only


def test_the_judge_reads_the_answer_body_not_the_appended_sources_list(demo_config, entries, tmp_path):
    prompts = []

    def spy(prompt):
        prompts.append(prompt)
        return fake_judge_fn(prompt)

    with_list = "It is alpha [1].\n\nSources Used:\n[1] A. Writer (2021) | Alpha | Chunk: doc-a_s1_c0"
    answer = {"answer": with_list, "chunks": [DOC_A_CHUNK], "status": "ok", "tool_calls": []}
    runner.run(demo_config, entries[:1], answer_fn=lambda m, c: answer, judge_fn=spy,
               out_path=tmp_path / "r.jsonl")
    assert len(prompts) == 2  # terminal and correctness
    assert all("It is alpha [1]." in p and "Sources Used" not in p and "Chunk:" not in p for p in prompts)


def test_the_file_is_written_as_each_entry_finishes(demo_config, entries, tmp_path):
    def interrupted(messages, config):
        if messages[-1]["content"] == "Which rule applies?":
            raise KeyboardInterrupt
        return fake_answer_fn(messages, config)

    out = tmp_path / "r.jsonl"
    with pytest.raises(KeyboardInterrupt):
        runner.run(demo_config, entries, answer_fn=interrupted, judge_fn=fake_judge_fn, out_path=out)
    header, by_id = read(out)
    assert header["record"] == "header" and list(by_id) == ["s1"]


def test_full_run_scores_match_hand_worked_values(full_run):
    _, by_id = full_run
    assert by_id["s1"]["score"] == {
        "retrieval_hit": True, "passage_hit": True, "cited_right_passage": True,
        "answered_when_answerable": True, "correct": True, "declined_when_not_covered": None,
        "used_expected_tool": None, "met_min_tool_calls": None, "round_cap": False,
    }
    assert by_id["s2"]["score"]["cited_right_passage"] is False and by_id["s2"]["score"]["correct"] is False
    assert by_id["m2"]["score"]["round_cap"] is True and by_id["m2"]["score"]["used_expected_tool"] is False
    assert by_id["n1"]["score"]["declined_when_not_covered"] is True
    assert by_id["n2"]["score"]["declined_when_not_covered"] is False


# --- retrieval-only mode ---------------------------------------------------------------------


def test_retrieval_only_calls_no_model_and_no_judge(demo_config, entries, tmp_path):
    calls = []

    def fake_retrieve(client, question, config):
        calls.append((client, question, config))
        return [DOC_A_CHUNK] if question in ("What is the rule?", "And the other one?") else [DOC_B_CHUNK]

    def forbidden(*args, **kwargs):
        raise AssertionError("no model and no judge in a retrieval-only run")

    path = runner.run(
        demo_config, entries, answer_fn=forbidden, judge_fn=forbidden, retrieve_fn=fake_retrieve,
        qdrant_client="CLIENT", out_path=tmp_path / "r.jsonl", retrieval_only=True,
    )
    header, by_id = read(path)
    assert header["retrieval_only"] is True and header["models"]["answer"] is None
    # asked with the raw question, the client passed through, config last
    assert calls[0] == ("CLIENT", "What is the rule?", demo_config)
    assert by_id["s1"]["score"] == {"retrieval_hit": True, "passage_hit": True}
    assert by_id["s1"]["raw_follow_up"] is False
    assert by_id["f1"]["raw_follow_up"] is True and by_id["f1"]["score"] == {"retrieval_hit": True, "passage_hit": None}
    assert by_id["m1"]["score"] == {"retrieval_hit": True, "passage_hit": True}
    # s2 expects doc-a but got doc-b: neither score passes
    assert by_id["s2"]["score"]["passage_hit"] is False and by_id["s2"]["score"]["retrieval_hit"] is False


def test_retrieval_only_skips_document_list_and_not_covered_entries(demo_config, entries, tmp_path):
    path = runner.run(demo_config, entries, retrieve_fn=lambda c, q, cfg: [], out_path=tmp_path / "r.jsonl",
                      retrieval_only=True)
    _, by_id = read(path)
    for skipped in ("d1", "n1", "n2"):
        assert by_id[skipped]["skipped"] and by_id[skipped]["score"] == {"retrieval_hit": None, "passage_hit": None}
    assert "skipped" not in by_id["s1"]


def test_retrieval_only_records_a_failing_retrieval(demo_config, entries, tmp_path):
    def broken(client, question, config):
        raise ConnectionError("index unreachable")

    path = runner.run(demo_config, entries[:1], retrieve_fn=broken, out_path=tmp_path / "r.jsonl",
                      retrieval_only=True)
    _, by_id = read(path)
    assert by_id["s1"]["error"] == "retrieve: ConnectionError: index unreachable"
    assert by_id["s1"]["score"] == {"retrieval_hit": False, "passage_hit": False}


# --- loading and selecting ------------------------------------------------------------------


def write_set(tmp_path, entries):
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"header": {"version": "t"}, "entries": entries}))
    return path


def test_load_eval_set_returns_header_and_entries(tmp_path, entries):
    header, loaded = runner.load_eval_set(write_set(tmp_path, entries))
    assert header == {"version": "t"} and [e["id"] for e in loaded] == [e["id"] for e in entries]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda e: e[0].pop("question"), "'question'"),
        (lambda e: e[0].update(kind="mystery"), "field 'kind' must be one of"),
        (lambda e: e[0].update({"class": "maybe"}), "field 'class' must be one of"),
        (lambda e: e[1].update(id="s1"), "duplicate entry id"),
    ],
)
def test_load_eval_set_names_the_bad_entry(tmp_path, entries, edit, message):
    edit(entries)
    with pytest.raises(ValueError, match=message):
        runner.load_eval_set(write_set(tmp_path, entries))


@pytest.mark.parametrize(
    ("edit", "entry_id", "field"),
    [
        (lambda e: e.update(question=" "), "s1", "question"),
        (lambda e: e.update(history="earlier"), "s1", "history"),
        (lambda e: e.update(history=[{"role": "robot", "content": "x"}]), "s1", "history"),
        (lambda e: e.pop("history"), "f1", "history"),  # a follow-up needs its earlier turns
        (lambda e: e.update(gold_answer=5), "s1", "gold_answer"),
        (lambda e: e.update(expected_document_ids="doc-a"), "s1", "expected_document_ids"),
        (lambda e: e.update(expected_passages={"contains": "x"}), "s1", "expected_passages"),
        (lambda e: e.update(expected_passages=[{"document_id": "doc-a"}]), "s1", "expected_passages[0].contains"),
        (lambda e: e.update(expected_passages=[{"contains": "x"}]), "s1", "expected_passages[0].document_id"),
        (lambda e: e.update(expected_passages=[{"document_id": "d", "contains": "x", "pdf_page": "5"}]), "s1",
         "expected_passages[0].pdf_page"),
        (lambda e: e.update(min_tool_calls="2"), "m1", "min_tool_calls"),
        (lambda e: e.update(min_tool_calls=0), "m1", "min_tool_calls"),
        (lambda e: e.update(min_tool_calls=True), "m1", "min_tool_calls"),
        (lambda e: e.update(expect_tools="search"), "m1", "expect_tools"),
        (lambda e: e.update(expect_tools=["serch"]), "m1", "expect_tools"),
    ],
)
def test_load_eval_set_checks_every_entry_field_before_any_call(tmp_path, entries, edit, entry_id, field):
    edit(next(e for e in entries if e["id"] == entry_id))
    with pytest.raises(ValueError) as exc:
        runner.load_eval_set(write_set(tmp_path, entries))
    assert f"entry {entry_id}: field '{field}'" in str(exc.value)


def test_load_eval_set_rejects_an_entry_that_is_not_an_object_and_bad_json(tmp_path, entries):
    with pytest.raises(ValueError, match="entry #1 must be an object"):
        runner.load_eval_set(write_set(tmp_path, [entries[0], "oops"]))
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        runner.load_eval_set(broken)


def test_select_entries_by_kind_or_id(entries):
    assert [e["id"] for e in runner.select_entries(entries, ["not_covered", "s1"])] == ["s1", "n1", "n2"]
    assert runner.select_entries(entries, None) == entries
    with pytest.raises(ValueError, match="no entry id or kind named typo"):
        runner.select_entries(entries, ["s1", "typo"])


def test_eval_set_hash_follows_the_file(demo_config, entries, tmp_path):
    first = replace(demo_config, eval_set=write_set(tmp_path, entries))
    a = read(runner.run(first, entries[:1], answer_fn=fake_answer_fn, judge_fn=fake_judge_fn,
                        out_path=tmp_path / "a.jsonl"))[0]
    entries[0]["question"] = "What is the rule?"  # same content: same hash
    write_set(tmp_path, entries)
    b = read(runner.run(first, entries[:1], answer_fn=fake_answer_fn, judge_fn=fake_judge_fn,
                        out_path=tmp_path / "b.jsonl"))[0]
    assert a["eval_set_sha256"] == b["eval_set_sha256"]
    entries[0]["gold_answer"] = "changed"
    write_set(tmp_path, entries)
    c = read(runner.run(first, entries[:1], answer_fn=fake_answer_fn, judge_fn=fake_judge_fn,
                        out_path=tmp_path / "c.jsonl"))[0]
    assert c["eval_set_sha256"] != a["eval_set_sha256"]


@pytest.mark.parametrize("status", ["no_answer", "refused"])
@pytest.mark.parametrize("kind", ["answerable", "not_covered"])
def test_a_turn_with_no_reply_is_not_judged_and_passes_nothing(demo_config, entries, tmp_path, status, kind):
    """The fixed sentence the program writes for an empty or refused turn must not be
    labelled a decline (nor answered, nor correct); it is not sent to the judge at all."""
    prompts = []

    def spy(prompt):
        prompts.append(prompt)
        return json.dumps({"label": "declined", "reason": "r", "verdict": "correct"})

    base = next(e for e in entries if e["id"] == ("s1" if kind == "answerable" else "n1"))
    e = {**base, "gold_answer": "Alpha."}
    reply = {"answer": "The model returned no answer text.", "chunks": [], "status": status, "tool_calls": []}
    path = runner.run(demo_config, [e], answer_fn=lambda m, c: reply, judge_fn=spy, out_path=tmp_path / "r.jsonl")
    record = read(path)[1][e["id"]]
    assert prompts == []
    assert record["terminal"] is None and record["correctness"] is None
    assert status in record["not_judged"]
    score = record["score"]
    assert score["correct"] is False
    assert score["answered_when_answerable"] is (False if kind == "answerable" else None)
    assert score["declined_when_not_covered"] is (False if kind == "not_covered" else None)
    from agentic_rag.evaluation import report

    summary = report.summarize(path)
    assert summary["ran"] == 1  # still counted in the denominators
    key = "answered_when_answerable" if kind == "answerable" else "declined_when_not_covered"
    assert summary["scores"][key]["overall"] == [0, 1]


def test_a_model_paragraph_starting_with_sources_used_is_kept_and_judged(demo_config, entries, tmp_path):
    prompts = []

    def spy(prompt):
        prompts.append(prompt)
        return fake_judge_fn(prompt)

    own = "It is alpha [1].\n\nSources Used: the passage on the alpha rule [1]."
    listing = "Sources Used:\n[1] A. Writer (2021) | Alpha | Chunk: doc-a_s1_c0"
    answer = {"answer": f"{own}\n\n{listing}", "chunks": [DOC_A_CHUNK], "status": "ok", "tool_calls": []}
    runner.run(demo_config, entries[:1], answer_fn=lambda m, c: answer, judge_fn=spy,
               out_path=tmp_path / "r.jsonl")
    assert len(prompts) == 2
    assert all("Sources Used: the passage on the alpha rule [1]." in p and "Chunk:" not in p for p in prompts)
