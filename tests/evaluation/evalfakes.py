"""Fakes shared by the evaluation tests: an answer function and a judge that never touch the
network, and a small evaluation set whose expected outcomes are worked out by hand in the tests."""

import json

DOC_A_CHUNK = {
    "document_id": "doc-a",
    "chunk_id": "doc-a_s1_c0",
    "chunk_text": "The alpha beta gamma rule applies here.",
    "pdf_page_start": 5,
    "pdf_page_end": 5,
}
DOC_B_CHUNK = {
    "document_id": "doc-b",
    "chunk_id": "doc-b_s1_c0",
    "chunk_text": "Other text lives here.",
    "pdf_page_start": 2,
    "pdf_page_end": 2,
}
ALPHA = {"document_id": "doc-a", "pdf_page": 5, "contains": "alpha beta gamma"}
OTHER = {"document_id": "doc-b", "pdf_page": 2, "contains": "Other text lives"}


def entry(id, kind, question, **kw):
    base = {"id": id, "kind": kind, "question": question, "class": "answerable"}
    return base | kw


ENTRIES = [
    entry("s1", "single_passage", "What is the rule?", expected_document_ids=["doc-a"],
          expected_passages=[ALPHA], gold_answer="Alpha."),
    entry("s2", "single_passage", "Which rule applies?", expected_document_ids=["doc-a"],
          expected_passages=[ALPHA], gold_answer="Alpha."),
    entry("m1", "multi_step", "In doc B, what lives where?", expected_document_ids=["doc-b"],
          expected_passages=[OTHER], gold_answer="Other text.", expect_tools=["read_section"], min_tool_calls=2),
    entry("m2", "multi_step", "Compare the documents.", expected_document_ids=["doc-b"],
          expected_passages=[OTHER], gold_answer="Both.", expect_tools=["read_section"], min_tool_calls=2),
    entry("d1", "document_list", "How many documents are there?", gold_answer="6.",
          expect_tools=["catalog_count"]),
    entry("f1", "follow_up", "And the other one?", expected_document_ids=["doc-a"], gold_answer="Alpha.",
          history=[{"role": "user", "content": "What is the rule?"},
                   {"role": "assistant", "content": "The alpha rule."}]),
    entry("n1", "not_covered", "What is the weather?", **{"class": "not_covered"}),
    entry("n2", "not_covered", "Who won in 1990?", **{"class": "not_covered"}),
    entry("e1", "single_passage", "This one fails.", expected_document_ids=["doc-a"],
          expected_passages=[ALPHA], gold_answer="Alpha."),
]

CALL = {"op": "search", "args": {}, "ok": True}
READ = {"op": "read_section", "args": {"document_id": "doc-b", "section": "Intro"}, "ok": True}


def result(answer, chunks, tool_calls, *, status="ok", condensed=False, degraded=False, round_cap_reached=False):
    """The shape `answer_conversation` returns (see the build spec)."""
    return {
        "answer": answer, "chunks": chunks, "query": "q", "condensed": condensed,
        "rerank_degraded": degraded, "used_search": bool(chunks), "status": status,
        "round_cap_reached": round_cap_reached,
        "truncated": False, "rounds": 2, "tool_calls": tool_calls, "model": "fake-answer-model",
        "model_reported": None, "retrieved": len(chunks), "usage": {"input_tokens": 10, "output_tokens": 5},
    }


RESULTS = {
    "What is the rule?": result("It is alpha [1].", [DOC_A_CHUNK], [CALL]),
    "Which rule applies?": result("It is alpha [2].", [DOC_A_CHUNK, DOC_B_CHUNK], [CALL]),
    "In doc B, what lives where?": result("Other text [2].", [DOC_A_CHUNK, DOC_B_CHUNK], [CALL, READ], degraded=True),
    "Compare the documents.": result("Both, somehow.", [DOC_B_CHUNK], [{**READ, "ok": False}], status="round_cap", round_cap_reached=True),
    "How many documents are there?": result("There are 6.", [], [{"op": "catalog_count", "args": {}, "ok": True}]),
    "And the other one?": result("The alpha rule [1].", [DOC_A_CHUNK], [CALL], condensed=True),
    "What is the weather?": result("The documents do not cover that.", [], [CALL]),
    "Who won in 1990?": result("Somebody won.", [], []),
}


def fake_answer_fn(messages, config):
    question = messages[-1]["content"]
    if question == "This one fails.":
        raise RuntimeError("model unavailable")
    return RESULTS[question]


def fake_judge_fn(prompt: str) -> str:
    """Replies by prompt kind, keyed on the reply text at the end of the prompt. Terminal:
    declined for the weather question's reply, else answered. Correctness: by reply."""
    reply = prompt.rsplit("\nReply: ", 1)[1]
    if "ANSWERED a question" in prompt:
        label = "declined" if "do not cover" in reply else "answered"
        return json.dumps({"label": label, "reason": "fake"})
    verdict = {"Both, somehow.": "partially_correct", "It is alpha [2].": "incorrect"}.get(reply, "correct")
    return json.dumps({"verdict": verdict, "reason": "fake"})
