"""The answer loop on a scripted llm and fake retrieval: event order, citation numbers,
the two error planes, the search-first nudge and the round cap."""

import json

import pytest
from answer_fakes import (
    MD_DOC,
    PDF_DOC,
    ScriptedModel,
    make_ops,
    of,
    passage,
    text_response,
    tool_response,
    tool_results,
)

from agentic_rag.answer.loop import MAX_TOOL_ROUNDS, NO_ANSWER_TEXT, REFUSED_TEXT, ROUND_CAP_NOTICE
from agentic_rag.answer.prompt import system_prompt
from agentic_rag.llm.types import Message, ModelReply, ToolCall


def test_one_round_answer_with_no_tools(run):
    llm = ScriptedModel(text_response("Hello there."))
    events = run(llm)
    assert [e["event"] for e in events] == ["meta", "delta", "done"]
    meta, delta, done = events
    assert delta["text"] == done["answer"] == "Hello there."  # no sources list when none were shown
    assert meta["sources"] == [] and meta["used_search"] is False and meta["retrieved"] == 0
    assert done["status"] == "ok" and done["rounds"] == 1 and done["tool_calls"] == []
    assert done["usage"] == {
        "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 1,
    }
    assert done["model"] == "claude-sonnet-5-5" and done["model_reported"] == "fake-model-1"  # configured name, then the model's own
    assert done["truncated"] is False


def test_the_loop_sends_the_prompt_the_tools_and_the_generation_settings(run, demo_config):
    llm = ScriptedModel(text_response("Hi."))
    run(llm)
    call = llm.calls[0]
    assert call["system"] == system_prompt(demo_config)  # plain text: caching is the connector's business
    assert {t.name for t in call["tools"]} >= {"search", "read_section", "catalog_count"}
    assert call["tools_enabled"] is True
    assert call["max_tokens"] == demo_config.generation.max_tokens
    assert call["temperature"] == demo_config.generation.temperature
    assert [(m.role, m.text) for m in call["messages"]] == [("user", "What is risk?")]


def test_search_then_answer_numbers_match_sources_used_order(run, ops):
    llm = ScriptedModel(
        tool_response(("search", {})),
        text_response("Risk has two parts [2]. Framing comes first [1]."),
    )
    events = run(llm)
    names = [e["event"] for e in events]
    assert names == ["tool_call", "meta", "delta", "done"]
    meta, done = of(events, "meta")[0], of(events, "done")[0]
    assert [s["chunk_id"] for s in meta["sources"]][:2] == [PDF_DOC + "_s0_c0", PDF_DOC + "_s0_c1"]
    lines = done["answer"].split("\n\nSources Used:\n")[1].splitlines()
    assert lines[0].startswith("[1] ") and PDF_DOC + "_s0_c0" in lines[0] and "| Page: PDF p. 5 |" in lines[0]
    assert lines[1].startswith("[2] ") and PDF_DOC + "_s0_c1" in lines[1]
    assert meta["used_search"] and meta["retrieved"] == 6
    # the model saw the numbers, with the summary leading the JSON
    content = tool_results(llm.calls[1])[0].text
    assert content.startswith('{"summary": "6 passages"')
    seen = json.loads(content)["passages"]
    assert [p["n"] for p in seen] == [1, 2, 3, 4, 5, 6]
    assert ops.calls["hybrid_search"][0]["query"] == "What is risk?"


def test_page_only_when_passage_has_one_and_page_note_only_then(run):
    llm = ScriptedModel(
        tool_response(("search", {"document_ids": [MD_DOC]}), ("search", {"document_ids": [PDF_DOC]})),
        text_response("Done."),
    )
    run(llm)
    md, pdf = (json.loads(r.text) for r in tool_results(llm.calls[1]))
    assert all("page" not in p for p in md["passages"]) and "page_note" not in md
    assert all("page" in p for p in pdf["passages"]) and "Never state a page" in pdf["page_note"]


def test_catalog_only_question_has_no_citations_or_sources_list(run, ops):
    llm = ScriptedModel(
        tool_response(("catalog_count", {"filters": {"year": 2023}})),
        text_response("This document list records 2 of 3 documents from 2023."),
    )
    events = run(llm)
    done, meta = of(events, "done")[0], of(events, "meta")[0]
    assert "Sources Used" not in done["answer"] and "[1]" not in done["answer"]
    assert meta["sources"] == [] and meta["used_search"] is False
    assert done["tool_calls"][0]["summary"] == "2 of 3 documents match."
    assert ops.calls["count"][0]["filters"] == {"year": 2023}


def test_two_step_turn_catalog_lookup_then_search_inside_one_document(run, ops):
    llm = ScriptedModel(
        tool_response(("catalog_get_record", {"doc_id": MD_DOC})),
        tool_response(("search", {"document_ids": [MD_DOC]})),
        text_response("It is voluntary [1]."),
    )
    events = run(llm)
    done = of(events, "done")[0]
    assert [c["op"] for c in done["tool_calls"]] == ["catalog_get_record", "search"]
    assert done["rounds"] == 3
    assert ops.calls["hybrid_search"][0]["document_ids"] == [MD_DOC]
    assert [s["document_id"] for s in of(events, "meta")[0]["sources"]] == [MD_DOC, MD_DOC]


def test_reading_tools_and_a_passage_shown_twice_keeps_its_number(run):
    llm = ScriptedModel(
        tool_response(("read_section", {"document_id": PDF_DOC, "section": "introduction"})),
        tool_response(("read_around", {"passage": 2})),
        tool_response(("list_sections", {"document_id": PDF_DOC})),
        text_response("Done."),
    )
    events = run(llm)
    calls = {c["op"]: c for c in of(events, "done")[0]["tool_calls"]}
    section = calls["read_section"]["result"]
    assert section["matched"] and section["n_total"] == 2 and section["next_start"] is None
    assert [p["n"] for p in section["passages"]] == [1, 2]
    around = calls["read_around"]["result"]
    assert [(p["n"], p["document_id"]) for p in around["passages"]] == [(1, PDF_DOC), (2, PDF_DOC), (3, PDF_DOC)]
    assert calls["list_sections"]["result"]["sections"] == [
        {"section": "Introduction", "n_passages": 2}, {"section": "Core Functions", "n_passages": 1},
    ]
    assert len(of(events, "meta")[0]["sources"]) == 3  # nothing was numbered twice


def test_read_section_cut_gives_next_start(demo_config):
    big = [passage(PDF_DOC, i, "Long", "x" * 5000, pages=1) for i in range(5)]
    llm = ScriptedModel(
        tool_response(("read_section", {"document_id": PDF_DOC, "section": "Long"})),
        tool_response(("read_section", {"document_id": PDF_DOC, "section": "Long", "start": 2})),
        text_response("Done."),
    )
    from agentic_rag.answer.loop import run_conversation_stream

    events = list(run_conversation_stream(
        [{"role": "user", "content": "q"}], demo_config, llm=llm, condense_llm=llm, qdrant_client=object(), ops=make_ops(big)))
    first, second = (c["result"] for c in of(events, "done")[0]["tool_calls"])
    assert first["n_returned"] == 2 and first["truncated"] and first["next_start"] == 2
    assert second["start"] == 2 and second["n_returned"] == 2 and second["next_start"] == 4


def test_unknown_argument_is_rejected_before_running_and_fed_back(run, ops):
    llm = ScriptedModel(
        tool_response(("search", {"query": "risk"})),
        text_response("Sorry."),
    )
    done = of(run(llm), "done")[0]
    entry = done["tool_calls"][0]
    assert entry["ok"] is False and entry["failure_kind"] == "bad_request" and "query" in entry["error"]
    assert "hybrid_search" not in ops.calls  # never executed
    (result,) = tool_results(llm.calls[1])
    assert result.is_error is True and "was not executed" in result.text


def test_string_where_list_expected_is_accepted(run, ops):
    llm = ScriptedModel(tool_response(("search", {"document_ids": PDF_DOC})), text_response("ok"))
    entry = of(run(llm), "done")[0]["tool_calls"][0]
    assert entry["ok"] and ops.calls["hybrid_search"][0]["document_ids"] == [PDF_DOC]


def test_empty_list_means_not_given(run, ops):
    llm = ScriptedModel(tool_response(("search", {"document_ids": [], "section": []})), text_response("ok"))
    entry = of(run(llm), "done")[0]["tool_calls"][0]
    assert entry["ok"] and ops.calls["hybrid_search"][0]["document_ids"] is None


def test_unknown_document_id_is_a_correctable_error(run):
    llm = ScriptedModel(
        tool_response(("list_sections", {"document_id": "nope"}), ("search", {"document_ids": ["nope"]})),
        text_response("ok"),
    )
    calls = of(run(llm), "done")[0]["tool_calls"]
    assert [c["failure_kind"] for c in calls] == ["missing_document", "missing_document"]
    assert PDF_DOC in calls[0]["error"]  # the error lists the ids that do exist
    assert all(r.is_error for r in tool_results(llm.calls[1]))


def test_catalog_error_is_a_correctable_error(run):
    llm = ScriptedModel(tool_response(("catalog_get_record", {"doc_id": "nope"})), text_response("ok"))
    entry = of(run(llm), "done")[0]["tool_calls"][0]
    assert entry["ok"] is False and entry["failure_kind"] == "catalog_error"


def test_a_tool_that_finds_nothing_is_ok_with_a_note(run):
    llm = ScriptedModel(
        tool_response(
            ("read_section", {"document_id": PDF_DOC, "section": "Appendix Z"}),
            ("search", {"document_ids": [PDF_DOC], "section": ["Appendix Z"]}),
            ("search", {}),
        ),
        text_response("Found no matches."),
    )
    events = run(llm, messages=[{"role": "user", "content": "no-hits please"}])
    section, scoped, whole = of(events, "done")[0]["tool_calls"]
    assert section["ok"] and section["result"]["matched"] is False and section["result"]["passages"] == []
    assert "no section named 'Appendix Z' in this document; its sections are" in section["result"]["note"]
    assert scoped["ok"] and scoped["result"]["n_results"] == 0 and "nothing was searched" in scoped["result"]["note"]
    assert whole["ok"] and whole["result"]["passages"] == [] and whole["summary"].startswith("0 passages")
    done = of(events, "done")[0]
    assert "Sources Used" not in done["answer"] and done["status"] == "ok"


def test_search_section_resolves_headings_ignoring_case(run, ops):
    llm = ScriptedModel(
        tool_response(("search", {"document_ids": [PDF_DOC], "section": "core functions"})), text_response("ok"))
    entry = of(run(llm), "done")[0]["tool_calls"][0]
    assert ops.calls["hybrid_search"][0]["section"] == ["Core Functions"]
    assert entry["result"]["n_results"] == 1


def test_infrastructure_failure_propagates(run, ops):
    ops.fail["hybrid_search"] = RuntimeError("qdrant is down")
    llm = ScriptedModel(tool_response(("search", {})), text_response("never reached"))
    with pytest.raises(RuntimeError, match="qdrant is down"):
        run(llm)


def test_search_first_nudge_fires_once_only(run):
    llm = ScriptedModel(
        text_response("Shorter version [3]."),
        text_response("Still citing [3]."),
    )
    events = run(llm)
    assert len(llm.calls) == 2  # nudged once, then the second reply is accepted
    assert llm.calls[1]["messages"][-1].text.startswith("No search or read was run")
    assert of(events, "done")[0]["answer"] == "Still citing [3]."


def test_nudge_then_search_gives_a_sourced_answer(run):
    llm = ScriptedModel(
        text_response("Shorter [1]."), tool_response(("search", {})), text_response("Properly cited [1]."))
    done = of(run(llm), "done")[0]
    assert done["rounds"] == 3 and "Sources Used:" in done["answer"]


def test_no_nudge_without_a_citation_or_after_a_tool_ran(run):
    llm = ScriptedModel(text_response("Thanks, glad to help."))
    run(llm)
    assert len(llm.calls) == 1
    llm = ScriptedModel(tool_response(("catalog_describe", {})), text_response("Only prose [9]."))
    run(llm)
    assert len(llm.calls) == 2  # a tool ran, so no nudge even though [9] has no source


def test_round_cap_runs_no_pending_calls_and_makes_one_tools_off_call(run, ops):
    rounds = [tool_response(("catalog_describe", {})) for _ in range(MAX_TOOL_ROUNDS - 1)]
    pending = tool_response(("search", {}))  # round 8 still asks for tools
    llm = ScriptedModel(*rounds, pending, text_response("Partial answer; it may be incomplete."))
    events = run(llm)
    done = of(events, "done")[0]
    assert done["status"] == "round_cap" and done["round_cap_reached"] is True
    assert done["rounds"] == MAX_TOOL_ROUNDS
    assert len(done["tool_calls"]) == MAX_TOOL_ROUNDS - 1
    assert "hybrid_search" not in ops.calls  # the pending search was NOT run
    assert len(llm.calls) == MAX_TOOL_ROUNDS + 1
    assert all(c["tools_enabled"] for c in llm.calls[:-1])
    last = llm.calls[-1]
    assert last["tools_enabled"] is False and last["tools"]  # still listed, not callable
    assert (last["messages"][-1].role, last["messages"][-1].text) == ("user", ROUND_CAP_NOTICE)
    assert last["messages"][-2].role == "tool"  # the notice follows the last round's results
    assert done["answer"].startswith("Partial answer")


def test_rerank_degraded_surfaces_in_meta_and_service_dict(demo_config):
    from agentic_rag.answer.service import answer_conversation

    llm = ScriptedModel(tool_response(("search", {})), text_response("Answer [1]."))
    result = answer_conversation(
        [{"role": "user", "content": "q"}], demo_config, llm=llm, condense_llm=llm, qdrant_client=object(),
        ops=make_ops(degrade=True),
    )
    assert result["rerank_degraded"] is True
    assert "rerank_score" not in result["chunks"][0] and result["chunks"][0]["rerank_degraded"]


def test_model_written_sources_section_is_stripped_and_replaced(run):
    llm = ScriptedModel(
        tool_response(("search", {"document_ids": [MD_DOC]})),
        text_response("It is voluntary [1].\n\n## Sources Used\n[1] Made up | Invented"),
    )
    answer = of(run(llm), "done")[0]["answer"]
    assert "Made up" not in answer and answer.count("Sources Used") == 1
    assert answer.startswith("It is voluntary [1].\n\nSources Used:\n[1] ")


def test_truncated_when_the_last_reply_stopped_at_max_tokens(run):
    llm = ScriptedModel(text_response("Cut off mid", stop="max_tokens"))
    done = of(run(llm), "done")[0]
    assert done["truncated"] is True and done["status"] == "ok"


def test_follow_up_is_condensed_and_search_uses_the_rewrite(run, ops):
    history = [
        {"role": "user", "content": "What is the framework?"},
        {"role": "assistant", "content": "A voluntary framework [1].\n\nSources Used:\n[1] x"},
        {"role": "user", "content": "And when was it released?"},
    ]
    llm = ScriptedModel(
        text_response("When was the AI RMF released?"),
        tool_response(("search", {})),
        text_response("January 2023 [1]."),
    )
    events = run(llm, messages=history)
    meta = of(events, "meta")[0]
    assert meta["condensed"] is True and meta["query"] == "When was the AI RMF released?"
    assert ops.calls["hybrid_search"][0]["query"] == "When was the AI RMF released?"
    rewrite_call, answer_call = llm.calls[0], llm.calls[1]
    assert rewrite_call["max_tokens"] == 200 and rewrite_call["temperature"] == 0 and rewrite_call["tools"] is None
    assert len(rewrite_call["messages"]) == 1 and rewrite_call["messages"][0].role == "user"
    # generation sees the real history and the raw question, with the old sources list cut
    assert [m.role for m in answer_call["messages"]] == ["user", "assistant", "user"]
    assert answer_call["messages"][1].text == "A voluntary framework [1]."
    assert answer_call["messages"][2].text == "And when was it released?"


def test_service_dict_has_the_contracted_keys(demo_config):
    from agentic_rag.answer.service import answer_conversation

    llm = ScriptedModel(text_response("Hi."))
    result = answer_conversation(
        [{"role": "user", "content": "Hello"}], demo_config, llm=llm, condense_llm=llm, qdrant_client=object(), ops=make_ops())
    assert set(result) == {
        "answer", "chunks", "query", "condensed", "rerank_degraded", "used_search", "status",
        "round_cap_reached", "truncated", "rounds", "tool_calls", "model", "model_reported", "retrieved", "usage",
    }
    assert result["query"] == "Hello" and result["chunks"] == []


# --- the Sources Used list only follows an answer that cites a shown passage ----------------


def test_an_answer_that_cites_nothing_gets_no_sources_list_but_the_sources_stay_in_meta(run):
    llm = ScriptedModel(tool_response(("search", {})), text_response("The documents do not say."))
    events = run(llm)
    meta, done = of(events, "meta")[0], of(events, "done")[0]
    assert done["answer"] == "The documents do not say." == of(events, "delta")[0]["text"]
    assert len(meta["sources"]) == 6 and meta["used_search"] is True  # still carried, for the trace


def test_a_citation_of_a_shown_passage_brings_the_full_numbered_list(run):
    llm = ScriptedModel(tool_response(("search", {})), text_response("Risk has two parts [2]."))
    answer = of(run(llm), "done")[0]["answer"]
    lines = [ln for ln in answer.splitlines() if ln.startswith("[")]
    assert len(lines) == 6 and lines[1].startswith("[2] ")  # all six shown, in registry order


def test_a_number_with_no_source_and_a_bracketed_year_are_not_citations(run):
    llm = ScriptedModel(tool_response(("search", {})), text_response("See [9] and the 2023 text [2023]."))
    assert "Sources Used" not in of(run(llm), "done")[0]["answer"]  # only 6 sources: [9] cites none


def test_a_year_in_brackets_does_not_trigger_the_search_first_nudge(run):
    llm = ScriptedModel(text_response("It was published in [2023]."))
    run(llm)
    assert len(llm.calls) == 1


def test_service_result_carries_all_shown_sources_even_when_the_answer_lists_none(demo_config):
    from agentic_rag.answer.service import answer_conversation

    llm = ScriptedModel(tool_response(("search", {})), text_response("Retrieval found no relevant passages."))
    result = answer_conversation(
        [{"role": "user", "content": "q"}], demo_config, llm=llm, condense_llm=llm, qdrant_client=object(), ops=make_ops())
    assert len(result["chunks"]) == 6 and "Sources Used" not in result["answer"]


# --- a blank answer is impossible -------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "status", "sentence"),
    [
        (text_response(""), "no_answer", NO_ANSWER_TEXT.format(reason="end_turn")),
        (text_response("  \n "), "no_answer", NO_ANSWER_TEXT.format(reason="end_turn")),
        (text_response("", stop="max_tokens"), "no_answer", NO_ANSWER_TEXT.format(reason="max_tokens")),
        (text_response("", stop="refused"), "refused", REFUSED_TEXT.format(reason="refusal")),
        # a reply that was only a sources list the program strips leaves no answer either
        (text_response("## Sources\n- made up"), "no_answer", NO_ANSWER_TEXT.format(reason="end_turn")),
    ],
)
def test_a_reply_with_no_text_returns_a_fixed_sentence_and_a_distinct_status(run, reply, status, sentence):
    events = run(ScriptedModel(reply))
    done = of(events, "done")[0]
    assert done["answer"] == sentence == of(events, "delta")[0]["text"]
    assert done["status"] == status
    assert sentence.startswith("The model ") and "stop reason" in sentence


def test_no_answer_status_flows_to_the_service_result(demo_config):
    from agentic_rag.answer.service import answer_conversation

    result = answer_conversation(
        [{"role": "user", "content": "q"}], demo_config, llm=ScriptedModel(text_response("")), condense_llm=None,
        qdrant_client=object(), ops=make_ops())
    assert result["status"] == "no_answer" and result["answer"] == NO_ANSWER_TEXT.format(reason="end_turn")


def test_a_refusal_that_has_some_text_keeps_the_text_but_is_marked_refused(run):
    done = of(run(ScriptedModel(text_response("I can't help with that.", stop="refused"))), "done")[0]
    assert done["answer"] == "I can't help with that." and done["status"] == "refused"


def test_the_tools_off_call_at_the_round_cap_is_guarded_too(run):
    rounds = [tool_response(("catalog_describe", {})) for _ in range(MAX_TOOL_ROUNDS - 1)]
    llm = ScriptedModel(*rounds, tool_response(("search", {})), text_response("", stop="max_tokens"))
    done = of(run(llm), "done")[0]
    assert done["status"] == "no_answer" and done["answer"] == NO_ANSWER_TEXT.format(reason="max_tokens")
    assert done["round_cap_reached"] is True  # status says no_answer; the cap is still reported
    assert done["rounds"] == MAX_TOOL_ROUNDS and done["truncated"] is True


def test_tool_calls_on_the_tools_off_call_are_never_run_and_their_text_is_the_answer(run, ops):
    # A server may ignore "no tools" (Ollama ignores tool_choice none): the reply still carries
    # calls. They are dropped; the text it came with is the answer.
    rounds = [tool_response(("catalog_describe", {})) for _ in range(MAX_TOOL_ROUNDS - 1)]
    llm = ScriptedModel(
        *rounds, tool_response(("search", {})),
        tool_response(("search", {}), text="Here is what I found; it may be incomplete."),
    )
    events = run(llm)
    done = of(events, "done")[0]
    assert done["answer"] == "Here is what I found; it may be incomplete."
    assert done["status"] == "round_cap" and done["round_cap_reached"] is True
    assert len(done["tool_calls"]) == MAX_TOOL_ROUNDS - 1  # neither pending search ran
    assert "hybrid_search" not in ops.calls
    assert len(of(events, "tool_call")) == MAX_TOOL_ROUNDS - 1


def test_tool_calls_and_no_text_on_the_tools_off_call_give_the_fixed_no_answer_sentence(run, ops):
    rounds = [tool_response(("catalog_describe", {})) for _ in range(MAX_TOOL_ROUNDS - 1)]
    llm = ScriptedModel(*rounds, tool_response(("search", {})), tool_response(("search", {})))
    done = of(run(llm), "done")[0]
    assert done["status"] == "no_answer" and done["round_cap_reached"] is True
    assert done["answer"] == NO_ANSWER_TEXT.format(reason="tool_use")
    assert len(done["tool_calls"]) == MAX_TOOL_ROUNDS - 1 and "hybrid_search" not in ops.calls


def test_the_refused_sentence_uses_the_replys_own_stop_reason(run):
    reply = ModelReply(
        text="", stop="refused", stop_detail="content_filter", message=Message(role="assistant")
    )
    done = of(run(ScriptedModel(reply)), "done")[0]
    assert done["status"] == "refused"
    assert "content_filter" in done["answer"] and "refusal" not in done["answer"]


# --- the messages the loop sends ----------------------------------------------------------


def test_two_calls_in_one_round_return_their_results_in_order_one_tool_message_each(run):
    reply = tool_response(
        ("list_sections", {"document_id": "nope"}),  # fails: the result is an error, still in place
        ("search", {"document_ids": [PDF_DOC]}),
        ("catalog_describe", {}),
    )
    ids = [c.id for c in reply.tool_calls]
    llm = ScriptedModel(reply, text_response("Done."))
    run(llm)
    sent = llm.calls[1]["messages"]
    assert [m.role for m in sent] == ["user", "assistant", "tool", "tool", "tool"]
    assert sent[1] is reply.message  # the reply goes back whole
    assert [m.tool_call_id for m in sent[2:]] == ids
    assert [m.is_error for m in sent[2:]] == [True, False, False]


def test_raw_arguments_with_no_parsed_arguments_is_a_failed_step_not_an_exception(run, ops):
    broken = ToolCall(id="call_x", name="search", arguments={}, raw_arguments='{"document_ids": [')
    reply = ModelReply(
        text="", tool_calls=(broken,), stop="tool_calls",
        message=Message(role="assistant", tool_calls=(broken,)),
    )
    llm = ScriptedModel(reply, text_response("Sorry."))
    events = run(llm)
    entry = of(events, "done")[0]["tool_calls"][0]
    assert entry["ok"] is False and entry["failure_kind"] == "bad_request" and entry["args"] == {}
    assert "not valid JSON" in entry["error"] and '{"document_ids": [' in entry["error"]
    assert "hybrid_search" not in ops.calls  # never executed
    (result,) = tool_results(llm.calls[1])
    assert result.is_error and result.tool_call_id == "call_x"
    assert of(events, "done")[0]["status"] == "ok"


def test_raw_arguments_alongside_parsed_ones_run_normally(run, ops):
    call = ToolCall(id="call_y", name="search", arguments={"document_ids": [PDF_DOC]}, raw_arguments="{...}")
    reply = ModelReply(text="", tool_calls=(call,), stop="tool_calls", message=Message(role="assistant", tool_calls=(call,)))
    entry = of(run(ScriptedModel(reply, text_response("ok"))), "done")[0]["tool_calls"][0]
    assert entry["ok"] and ops.calls["hybrid_search"][0]["document_ids"] == [PDF_DOC]


def test_a_reply_that_stopped_for_tools_with_no_calls_is_the_final_answer(run):
    reply = ModelReply(text="Just text.", stop="tool_calls", message=Message(role="assistant", text="Just text."))
    done = of(run(ScriptedModel(reply)), "done")[0]
    assert done["answer"] == "Just text." and done["rounds"] == 1


def test_a_reply_cut_off_mid_call_is_not_executed(run, ops):
    call = ToolCall(id="call_z", name="search", arguments={})
    reply = ModelReply(
        text="", tool_calls=(call,), stop="max_tokens", stop_detail="max_tokens",
        message=Message(role="assistant", tool_calls=(call,)),
    )
    done = of(run(ScriptedModel(reply)), "done")[0]
    assert done["tool_calls"] == [] and done["status"] == "no_answer" and done["truncated"] is True
    assert "hybrid_search" not in ops.calls


def test_the_message_history_has_the_expected_shape_after_the_search_first_nudge(run):
    llm = ScriptedModel(
        text_response("Shorter [1]."),
        tool_response(("search", {})),
        text_response("Properly cited [1]."),
    )
    run(llm)
    first, second, third = (c["messages"] for c in llm.calls)
    assert [m.role for m in first] == ["user"]
    assert [m.role for m in second] == ["user", "assistant", "user"]
    assert second[-1].text.startswith("No search or read was run")
    # after the nudge the model searched: its tool results follow its tool call, then it answers
    assert [m.role for m in third] == ["user", "assistant", "user", "assistant", "tool"]
    assert third[-1].tool_call_id == third[-2].tool_calls[0].id
