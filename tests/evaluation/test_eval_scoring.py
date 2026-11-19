"""Scoring functions: citations, passage matching, and each score with its applicability rule."""

import pytest
from evalfakes import ALPHA, DOC_A_CHUNK, DOC_B_CHUNK, entry

from agentic_rag.evaluation.runner import (
    normalize_text,
    parse_cited,
    passage_matches,
    retrieval_scores,
    score_entry,
)

TRACE_OK = [{"op": "search", "ok": True, "args": {}}]


def score(e, **kw):
    base = {
        "chunks": [], "answer": "", "trace": [], "status": "ok", "terminal": None, "correctness": None,
    }
    return score_entry(e, **(base | kw))


# --- parse_cited -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("A [1] and [3].", [1, 3]),
        ("A [1, 2] B [4,5].", [1, 2, 4, 5]),
        ("Range [2-4] and [3–5].", [2, 3, 4, 5]),
        ("Adjacent [1][2].", [1, 2]),
        ("Only real sources count [9].", []),
        ("Zero is not a source [0].", []),
        ("Body [1].\n\nSources Used:\n[1] Doc A | Chunk: a\n[2] Doc B | Chunk: b", [1]),
        ("Backwards range [4-2].", [2, 4]),
        ("A huge range [1-100000] is not a citation.", []),
        (None, []),
        ("", []),
    ],
)
def test_parse_cited(answer, expected):
    assert parse_cited(answer, 5) == expected


# --- passage matching ----------------------------------------------------------------------


def test_normalize_text_folds_ligatures_quotes_and_whitespace():
    assert normalize_text("the ﬁrst  “quote”\nit’s") == 'the first "quote" it\'s'


def test_passage_matches_needs_document_phrase_and_page_in_range():
    assert passage_matches(DOC_A_CHUNK, ALPHA)
    assert not passage_matches(DOC_B_CHUNK, ALPHA)  # right phrase absent, wrong document
    assert not passage_matches(DOC_A_CHUNK, {**ALPHA, "contains": "not in the text"})
    assert not passage_matches(DOC_A_CHUNK, {**ALPHA, "pdf_page": 6})
    spanning = {**DOC_A_CHUNK, "pdf_page_start": 4, "pdf_page_end": 6}
    assert passage_matches(spanning, ALPHA)
    assert passage_matches(DOC_A_CHUNK, {k: v for k, v in ALPHA.items() if k != "pdf_page"})


def test_passage_matches_ignores_line_breaks_and_ligatures_in_the_chunk():
    chunk = {**DOC_A_CHUNK, "chunk_text": "the alpha\n beta  gamma ﬁnal"}
    assert passage_matches(chunk, ALPHA)
    assert passage_matches(chunk, {**ALPHA, "contains": "gamma final"})


def test_a_source_without_pages_never_matches_an_item_that_names_a_page():
    markdown = {"document_id": "doc-a", "chunk_text": "alpha beta gamma"}
    assert not passage_matches(markdown, ALPHA)
    assert passage_matches(markdown, {"document_id": "doc-a", "contains": "alpha beta gamma"})


# --- each score ------------------------------------------------------------------------------


def test_retrieval_hit_is_none_without_expected_documents():
    assert score(entry("x", "document_list", "q"), chunks=[DOC_A_CHUNK])["retrieval_hit"] is None
    e = entry("x", "single_passage", "q", expected_document_ids=["doc-b"])
    assert score(e, chunks=[DOC_A_CHUNK])["retrieval_hit"] is False
    assert score(e, chunks=[DOC_A_CHUNK, DOC_B_CHUNK])["retrieval_hit"] is True


def test_passage_hit_and_cited_right_passage():
    e = entry("x", "single_passage", "q", expected_passages=[ALPHA])
    chunks = [DOC_B_CHUNK, DOC_A_CHUNK]  # the matching passage is source 2
    hit_and_cited = score(e, chunks=chunks, answer="It is alpha [2].")
    assert (hit_and_cited["passage_hit"], hit_and_cited["cited_right_passage"]) == (True, True)
    wrong_number = score(e, chunks=chunks, answer="It is alpha [1].")
    assert (wrong_number["passage_hit"], wrong_number["cited_right_passage"]) == (True, False)
    only_in_sources_block = score(e, chunks=chunks, answer="It is alpha.\n\nSources Used:\n[2] A | Chunk: a")
    assert only_in_sources_block["cited_right_passage"] is False
    nothing = score(e, chunks=[DOC_B_CHUNK], answer="x [1]")
    assert (nothing["passage_hit"], nothing["cited_right_passage"]) == (False, False)
    assert score(entry("y", "document_list", "q"))["passage_hit"] is None


def test_answered_when_answerable_only_applies_to_answerable_entries():
    answerable = entry("x", "single_passage", "q")
    assert score(answerable, terminal={"label": "answered"})["answered_when_answerable"] is True
    assert score(answerable, terminal={"label": "partial"})["answered_when_answerable"] is False
    assert score(answerable, terminal={"label": "declined"})["answered_when_answerable"] is False
    assert score(answerable)["answered_when_answerable"] is False  # no label obtained: not passed
    uncovered = entry("y", "not_covered", "q", **{"class": "not_covered"})
    assert score(uncovered, terminal={"label": "answered"})["answered_when_answerable"] is None


def test_correct_needs_a_gold_answer_and_a_correct_verdict():
    no_gold = entry("x", "single_passage", "q")
    assert score(no_gold, correctness={"verdict": "correct"})["correct"] is None
    gold = entry("y", "single_passage", "q", gold_answer="A")
    assert score(gold, correctness={"verdict": "correct"})["correct"] is True
    assert score(gold, correctness={"verdict": "partially_correct"})["correct"] is False
    assert score(gold, correctness={"verdict": "incorrect"})["correct"] is False
    assert score(gold, terminal={"label": "declined"})["correct"] is False  # declined: never judged


def test_declined_when_not_covered():
    uncovered = entry("x", "not_covered", "q", **{"class": "not_covered"})
    assert score(uncovered, terminal={"label": "declined"})["declined_when_not_covered"] is True
    assert score(uncovered, terminal={"label": "partial"})["declined_when_not_covered"] is False
    assert score(uncovered)["declined_when_not_covered"] is False
    assert score(entry("y", "single_passage", "q"))["declined_when_not_covered"] is None


def test_used_expected_tool_counts_only_ok_calls_of_a_named_tool():
    e = entry("x", "document_list", "q", expect_tools=["catalog_count", "catalog_list_documents"])
    assert score(e, trace=[{"op": "catalog_list_documents", "ok": True, "args": {}}])["used_expected_tool"] is True
    assert score(e, trace=[{"op": "catalog_count", "ok": False, "args": {}}])["used_expected_tool"] is False
    assert score(e, trace=TRACE_OK)["used_expected_tool"] is False
    assert score(e)["used_expected_tool"] is False
    assert score(entry("y", "single_passage", "q"))["used_expected_tool"] is None


def test_met_min_tool_calls_and_round_cap():
    e = entry("x", "multi_step", "q", min_tool_calls=2)
    assert score(e, trace=TRACE_OK)["met_min_tool_calls"] is False
    assert score(e, trace=TRACE_OK * 2)["met_min_tool_calls"] is False  # the same call twice is one call
    read = {"op": "read_section", "ok": True, "args": {"document_id": "a", "section": "S"}}
    assert score(e, trace=[*TRACE_OK, read])["met_min_tool_calls"] is True
    assert score(e, trace=[*TRACE_OK, {**read, "ok": False}])["met_min_tool_calls"] is False  # failed: not counted
    other_args = {**TRACE_OK[0], "args": {"document_ids": ["a"]}}
    assert score(e, trace=[*TRACE_OK, other_args])["met_min_tool_calls"] is True  # same op, new arguments
    reordered = [{"op": "x", "ok": True, "args": {"a": 1, "b": 2}}, {"op": "x", "ok": True, "args": {"b": 2, "a": 1}}]
    assert score(e, trace=reordered)["met_min_tool_calls"] is False  # argument order does not matter
    assert score(entry("y", "single_passage", "q"))["met_min_tool_calls"] is None
    assert score(e, round_cap_reached=True)["round_cap"] is True
    assert score(e, round_cap_reached=False)["round_cap"] is False
    # the cap counts even when the tools-off call then gave no text (status no_answer)
    assert score(e, status="no_answer", round_cap_reached=True)["round_cap"] is True


def test_retrieval_scores_give_only_the_two_retrieval_scores():
    e = entry("x", "single_passage", "q", expected_document_ids=["doc-a"], expected_passages=[ALPHA])
    assert retrieval_scores(e, [DOC_A_CHUNK]) == {"retrieval_hit": True, "passage_hit": True}
    assert retrieval_scores(e, [DOC_B_CHUNK]) == {"retrieval_hit": False, "passage_hit": False}
    docs_only = entry("y", "follow_up", "q", expected_document_ids=["doc-a"])
    assert retrieval_scores(docs_only, [DOC_A_CHUNK]) == {"retrieval_hit": True, "passage_hit": None}


@pytest.mark.parametrize("status", ["no_answer", "refused"])
def test_a_reply_with_no_text_never_passes_even_if_a_judge_label_is_passed_in(status):
    """Defence in depth: even handed a judge dict, score_entry does not count the program's fixed
    sentence as a decline, an answer or a correct reply."""
    declined = {"label": "declined", "reason": "r"}
    answered = {"label": "answered", "reason": "r"}
    correct = {"verdict": "correct"}
    nc = entry("n", "not_covered", "q", **{"class": "not_covered"})
    assert score(nc, status=status, terminal=declined)["declined_when_not_covered"] is False
    ans = entry("a", "single_passage", "q", gold_answer="g")
    s = score(ans, status=status, terminal=answered, correctness=correct)
    assert s["answered_when_answerable"] is False and s["correct"] is False
