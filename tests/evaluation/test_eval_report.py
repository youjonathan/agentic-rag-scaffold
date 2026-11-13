"""The report: exact passed/denominator strings, grouping by kind, errors, and run comparison."""

import json
import re
from dataclasses import replace

import pytest
from evalfakes import DOC_A_CHUNK, ENTRIES, fake_answer_fn, fake_judge_fn

from src.evaluation import report, runner


def has(text: str, label: str, fraction: str) -> bool:
    """Is there a line `<label>  <fraction>` (the table pads with spaces)?"""
    return re.search(rf"^\s*{re.escape(label)}\s+{re.escape(fraction)}(?:\s|$)", text, re.MULTILINE) is not None


def make_run(config, entries, path, **kw):
    kw.setdefault("answer_fn", fake_answer_fn)
    kw.setdefault("judge_fn", fake_judge_fn)
    return runner.run(config, entries, out_path=path, **kw)


@pytest.fixture
def run_path(demo_config, entries, tmp_path):
    return make_run(demo_config, entries, tmp_path / "full.jsonl")


def test_summarize_gives_passed_and_denominator_pairs(run_path):
    s = report.summarize(run_path)
    assert s["n_entries"] == 9 and s["errors"] == 1 and s["judge_errors"] == 0 and s["skipped"] == 0
    assert {k: v["overall"] for k, v in s["scores"].items()} == {
        "retrieval_hit": [5, 6],
        "passage_hit": [4, 5],
        "cited_right_passage": [2, 5],
        "answered_when_answerable": [6, 7],
        "correct": [4, 7],
        "declined_when_not_covered": [1, 2],
        "used_expected_tool": [2, 3],
        "met_min_tool_calls": [1, 2],
    }
    assert s["scores"]["correct"]["by_kind"]["single_passage"]["score"] == [1, 3]
    assert s["round_cap"] == 1 and s["rerank_degraded"] == 1 and s["rewritten"] == 1 and s["follow_ups"] == 1
    assert s["ran"] == 8 and s["tool_calls"] == {"median": 1, "max": 2, "n": 8}
    assert s["labels"] == {"answered": 7, "declined": 1, "partial": 0} and s["n_judged"] == 8


def test_report_prints_every_score_with_its_denominator(run_path):
    text = report.format_report([run_path])
    assert has(text, "retrieved a source from an expected document", "5/6")
    assert has(text, "retrieved an expected passage", "4/5")
    assert has(text, "cited the right passage", "2/5")
    assert has(text, "answered when answerable", "6/7")
    assert has(text, "correct", "4/7")
    assert has(text, "declined when not covered", "1/2")
    assert has(text, "used an expected tool when one was expected", "2/3")
    assert has(text, "needed 2+ distinct successful tool calls and made them", "1/2")


def test_report_groups_by_kind_with_the_kinds_own_denominators(run_path):
    text = report.format_report([run_path])
    single = text.split("single_passage (3 entries)")[1].split("\n\n")[0]
    assert has(single, "correct", "1/3") and has(single, "cited the right passage", "1/3")
    multi = text.split("multi_step (2 entries)")[1].split("\n\n")[0]
    assert has(multi, "needed 2+ distinct successful tool calls and made them", "1/2")
    document_list = text.split("document_list (1 entries)")[1].split("\n\n")[0]
    assert has(document_list, "used a document-list lookup when expected", "1/1")
    not_covered = text.split("not_covered (2 entries)")[1].split("\n\n")[0]
    assert has(not_covered, "declined when not covered", "1/2")
    assert "correct" not in not_covered  # a score with no applicable entry is left out, not shown as 0/0


def test_report_counts_errors_cap_hits_degraded_rewrites_and_tool_calls(run_path):
    text = report.format_report([run_path])
    assert has(text, "entries errored", "1/9")
    assert has(text, "of which judge errors", "0/9")
    assert has(text, "entries skipped", "0/9")
    assert has(text, "reached the round cap", "1/8")
    assert has(text, "rerank degraded", "1/8")
    assert has(text, "follow-ups rewritten", "1/1")
    assert "median 1, max 2 over 8 questions" in text
    assert "answered 7/8, declined 1/8, partial 0/8" in text


def test_report_never_prints_a_percentage(run_path, tmp_path, demo_config, entries):
    other = make_run(demo_config, entries, tmp_path / "other.jsonl")
    text = report.format_report([run_path, other], per_question=True)
    assert "%" not in text


def test_judge_errors_are_counted_as_errors(demo_config, entries, tmp_path):
    def garbage(prompt):
        return "unparseable" if "What is the rule?" in prompt else fake_judge_fn(prompt)

    path = make_run(demo_config, entries[:2], tmp_path / "r.jsonl", judge_fn=garbage)
    text = report.format_report([path])
    assert has(text, "entries errored", "1/2") and has(text, "of which judge errors", "1/2")
    assert has(text, "correct", "0/2")  # the unjudged entry counts as not passed


def test_per_question_table_has_a_row_per_entry(run_path):
    text = report.format_report([run_path], per_question=True)
    table = text.split("Per question.")[1]
    for e in ENTRIES:
        assert re.search(rf"^\s*{e['id']}\s+{e['kind']}\s", table, re.MULTILINE)
    assert re.search(r"^\s*e1\s+single_passage\s+NODOC NOPASSAGE NOCITE WRONG - t0 ERROR$", table, re.MULTILINE)
    assert re.search(r"^\s*s1\s+single_passage\s+doc passage cited ok ans t1$", table, re.MULTILINE)


def test_retrieval_only_report_shows_only_retrieval_scores(demo_config, entries, tmp_path):
    path = runner.run(
        demo_config, entries, retrieve_fn=lambda c, q, cfg: [], out_path=tmp_path / "r.jsonl", retrieval_only=True
    )
    text = report.format_report([path])
    assert has(text, "retrieved a source from an expected document", "0/6")
    assert has(text, "retrieved an expected passage", "0/5")
    assert has(text, "entries skipped", "3/9")
    assert has(text, "rerank degraded", "0/6")  # shown for a retrieval-only run too
    assert "WARNING" not in text
    assert "retrieval only" in text
    for absent in ("correct", "declined when not covered", "reached the round cap", "tool calls per question"):
        assert absent not in text


def test_two_runs_print_side_by_side_and_note_differing_settings(demo_config, entries, tmp_path):
    first = make_run(demo_config, entries, tmp_path / "a.jsonl")
    other_config = replace(demo_config, generation=replace(demo_config.generation, model="another-answer-model"))
    second = make_run(other_config, entries[:2], tmp_path / "b.jsonl")
    text = report.format_report([first, second])
    assert "NOTE: these runs differ in answer model (A claude-sonnet-5-5, B another-answer-model)" in text
    assert "judge model" not in text.split("NOTE:")[1].split("\n")[0]
    # the two runs ran different numbers of entries, and that is noted too
    assert "number of entries run (A 9, B 2)" in text
    assert re.search(r"^\s*correct\s+4/7\s+1/2$", text, re.MULTILINE)  # B: s1 correct, s2 not
    assert "run A" in text and "run B" in text


def test_two_alike_runs_say_so_instead_of_a_note(demo_config, entries, tmp_path):
    a = make_run(demo_config, entries, tmp_path / "a.jsonl")
    b = make_run(demo_config, entries, tmp_path / "b.jsonl")
    text = report.format_report([a, b])
    assert "NOTE" not in text
    assert "These runs use the same models, providers, evaluation set and judge prompts." in text


def test_a_run_comparison_notes_retrieval_only_against_full(demo_config, entries, tmp_path):
    full = make_run(demo_config, entries, tmp_path / "a.jsonl")
    ret = runner.run(demo_config, entries, retrieve_fn=lambda c, q, cfg: [], out_path=tmp_path / "b.jsonl",
                     retrieval_only=True)
    text = report.format_report([full, ret])
    assert "retrieval-only (A False, B True)" in text


def test_read_run_rejects_a_file_without_a_header(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"record": "entry"}) + "\n")
    with pytest.raises(ValueError, match="no header line"):
        report.read_run(bad)


def test_retrieval_only_run_records_and_reports_a_degraded_reranker(demo_config, entries, tmp_path):
    """A broken reranker returns fused-search order with each passage stamped; a retrieval-only
    run used to throw the stamp away and report the scores as if the reranker had worked."""

    def degraded_for_s1(client, question, config):
        chunk = {**DOC_A_CHUNK, "rerank_degraded": True} if question == "What is the rule?" else DOC_A_CHUNK
        return [chunk]

    path = runner.run(demo_config, entries, retrieve_fn=degraded_for_s1, out_path=tmp_path / "r.jsonl",
                      retrieval_only=True)
    records = {r["id"]: r for r in map(json.loads, path.read_text().splitlines()[1:])}
    assert records["s1"]["rerank_degraded"] is True and records["s2"]["rerank_degraded"] is False
    assert "rerank_degraded" not in records["d1"]  # skipped entries ran nothing
    assert report.summarize(path)["rerank_degraded"] == 1
    text = report.format_report([path])
    assert has(text, "rerank degraded", "1/6")
    assert "WARNING: the reranker failed on 1 of 6 entries" in text


def test_a_failed_retrieval_is_not_counted_as_a_degraded_reranker(demo_config, entries, tmp_path):
    def broken(client, question, config):
        raise ConnectionError("down")

    path = runner.run(demo_config, entries[:2], retrieve_fn=broken, out_path=tmp_path / "r.jsonl",
                      retrieval_only=True)
    assert report.summarize(path)["rerank_degraded"] == 0


def test_replies_with_no_answer_text_or_a_refusal_are_counted(demo_config, entries, tmp_path):
    from evalfakes import result

    sentence = "The model returned no answer text (stop reason: end_turn), so there is no answer to show."
    outcomes = {
        "What is the rule?": result(sentence, [], [], status="no_answer"),
        "Which rule applies?": result("The model refused to answer (stop reason: refusal), so there is no answer to show.",
                                      [], [], status="refused"),
    }
    path = runner.run(demo_config, entries[:3], answer_fn=lambda m, c: outcomes.get(m[-1]["content"])
                      or fake_answer_fn(m, c), judge_fn=fake_judge_fn, out_path=tmp_path / "r.jsonl")
    s = report.summarize(path)
    assert s["no_answer"] == 1 and s["refused"] == 1 and s["ran"] == 3
    text = report.format_report([path])
    assert has(text, "no answer text from the model", "1/3")
    assert has(text, "refused by the model", "1/3")
