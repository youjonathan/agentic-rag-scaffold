"""Tool schemas, argument tables, result content, prompt text, page labels, sources list."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

from answer_fakes import PASSAGES, passage

from agentic_rag.answer.prompt import (
    CITATION_MARKER,
    cited_numbers,
    format_sources_list,
    page_label,
    split_appended_sources,
    strip_sources_section,
    system_prompt,
)
from agentic_rag.answer.state import CitationRegistry
from agentic_rag.answer.tools import ALLOWED_ARGS, TOOLS, tool_result_content, unknown_args

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_allowed_args_are_derived_from_the_schemas():
    for tool in TOOLS:
        assert ALLOWED_ARGS[tool.name] == set(tool.parameters["properties"])
    assert unknown_args("search", {"document_ids": ["a"], "query": "x", "bogus": 1}) == ["bogus", "query"]
    assert unknown_args("no_such_tool", {"a": 1}) == ["a"]
    assert {t.name for t in TOOLS} == {
        "search", "read_around", "list_sections", "read_section", "catalog_count",
        "catalog_list_documents", "catalog_distinct_values", "catalog_get_record", "catalog_describe",
    }


def test_tool_result_content_leads_with_the_summary():
    text = tool_result_content({"result": {"n": 3, "n_domain": 9}, "summary": "3 of 9 documents match."})
    assert text.startswith('{"summary": "3 of 9 documents match."')
    assert json.loads(text)["n_domain"] == 9
    assert json.loads(tool_result_content({"result": {"a": 1}, "summary": None})) == {"a": 1}


def test_registry_dedupes_by_chunk_id_and_keeps_the_search_copy():
    registry = CitationRegistry()
    a, b = PASSAGES[0], PASSAGES[1]
    assert (registry.add(a), registry.add(b), registry.add(dict(a))) == (1, 2, 1)
    registry.add({**a, "rerank_score": 0.7}, from_search=True)
    assert registry.chunk_for(1)["rerank_score"] == 0.7 and registry.chunk_for(3) is None
    assert registry.chunk_for(True) is None and registry.chunk_for("1") is None


def test_system_prompt_uses_the_setup_file_and_carries_the_rules(demo_config):
    text = system_prompt(demo_config)
    assert demo_config.assistant_name in text and demo_config.description in text
    for rule in ("never attach a [n]", "this document list", "found no matches", "<n> of <total> documents",
                 "One number per bracket", "returns an error", "tool-round limit"):
        assert rule.lower() in text.lower()
    # the program, not a page, appends the sources list (there is no page)
    assert "program appends its own list" in text and "The page adds" not in text


def test_nothing_in_src_prompts_or_schemas_is_specific_to_the_demo_documents(tmp_corpus):
    """The prompt and the tool schemas are used with any document set. Their examples must not
    carry the demo's author, document count or titles. (A different set's own description
    is used here, so only text written in `src/` can fail this.)"""
    shipped = system_prompt(tmp_corpus()) + json.dumps([asdict(t) for t in TOOLS])
    for demo_only in ("National Institute", "NIST", "Standards and Technology", "6 documents", "AI RMF"):
        assert demo_only not in shipped, demo_only


def test_page_label_forms():
    assert page_label({"pdf_page_start": 4, "pdf_page_end": 4}) == "PDF p. 4"
    assert page_label({"pdf_page_start": 4, "pdf_page_end": 5}) == "PDF pp. 4–5"
    both = {"printed_page_start": "67", "printed_page_end": "67", "pdf_page_start": 89, "pdf_page_end": 89}
    assert page_label(both) == "p. 67 (PDF p. 89)"
    assert page_label(passage("d", 0, "S", "t")) is None
    assert page_label({"pdf_page_start": 0, "pdf_page_end": "none"}) is None


def test_format_sources_list_and_strip():
    assert format_sources_list([]) == ""
    listing = format_sources_list(PASSAGES[:2])
    assert listing.splitlines()[0] == "Sources Used:" and listing.splitlines()[2].startswith("[2] ")
    assert strip_sources_section("Answer [1].\n\nSources:\n[1] x") == "Answer [1]."
    assert strip_sources_section("**References**\n- x") == ""
    assert strip_sources_section("Plain answer.  ") == "Plain answer."
    assert strip_sources_section("It lists sources of error in prose.") == "It lists sources of error in prose."


def test_a_lone_sources_line_inside_an_answer_does_not_cut_the_answer():
    answer = "Risk has two parts [1].\n\nSources\n\nIn the 1990s the sources of funding changed [2]."
    assert strip_sources_section(answer) == answer
    # only the trailing list-like heading is cut, even when a lone heading came earlier
    answer_then_list = answer + "\n\nReferences\n- Smith 2020\n[2] Jones 2021\n3. Lee 2022\n"
    assert strip_sources_section(answer_then_list) == answer
    # a heading followed by a list and then a paragraph is not a trailing list
    middle = "A.\n\nSources\n- one\n- two\n\nThe rest of the answer."
    assert strip_sources_section(middle) == middle
    assert strip_sources_section("A [1].\n\n**Sources Used:**\n[1] x | y\n\n[2] z") == "A [1]."


def test_cited_numbers_reads_markers_and_ignores_years_and_unknown_numbers():
    assert cited_numbers("A [1] and [3].", 5) == [1, 3]
    assert cited_numbers("A [ 1, 2 ] B [4;5] C [2-4] D [3–5].", 5) == [1, 2, 3, 4, 5]
    assert cited_numbers("Published in [2023], see [9].", 5) == []  # a year; a number with no source
    assert cited_numbers("Zero is not a source [0].", 5) == []
    assert cited_numbers(None, 5) == [] and cited_numbers("[1]", 0) == []
    assert CITATION_MARKER.search("in [2023] and [1999-2001]") is None
    assert CITATION_MARKER.search("in [2023] and [12]").group(1) == "12"


def test_ask_script_describes_steps_in_plain_words():
    spec = importlib.util.spec_from_file_location("ask_script", REPO_ROOT / "scripts" / "ask.py")
    ask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ask)

    def entry(op, args, result=None, ok=True, **kw):
        return {"op": op, "args": args, "ok": ok, "result": result, "summary": kw.get("summary"),
                "error": kw.get("error"), "failure_kind": kw.get("kind")}

    assert ask.describe_step(entry("read_section", {"document_id": "d1", "section": "3.1 X"},
                                   {"passages": [1, 2, 3, 4]})) == 'read_section(document d1, "3.1 X") -> 4 passages'
    assert ask.describe_step(entry("read_section", {"document_id": "d1", "section": "Z"},
                                   {"passages": []})).endswith("-> found nothing")
    assert ask.describe_step(entry("search", {}, {"passages": [1]})) == "search(every document) -> 1 passages"
    assert ask.describe_step(entry("catalog_count", {}, {"n": 2}, summary="2 of 3 documents match.")) == (
        "catalog_count() -> 2 of 3 documents match.")
    assert "ERROR (bad_request): nope" in ask.describe_step(
        entry("search", {"x": 1}, ok=False, error="nope", kind="bad_request"))


def test_split_appended_sources_cuts_exactly_the_block_the_program_appends():
    listing = format_sources_list(PASSAGES[:2])
    assert split_appended_sources(f"Alpha [1].\n\n{listing}") == ("Alpha [1].", listing)
    assert split_appended_sources("Alpha.") == ("Alpha.", "")
    assert split_appended_sources(None) == ("", "")
    # the model's own paragraph that starts with the same words is answer text, not the list
    own = "Alpha [1].\n\nSources Used: the framework text itself, in section 2."
    assert split_appended_sources(own) == (own, "")
    # and so is a heading with a list that is not the program's block, with the real block after it
    mixed = f"A.\n\nSources Used:\n[1] my own entry\n\nMore text.\n\n{listing}"
    assert split_appended_sources(mixed) == (mixed[: -len(listing)].rstrip(), listing)


def test_strip_sources_section_keeps_a_wrapped_line_inside_a_model_list_with_it():
    wrapped = "Answer [1].\n\nSources:\n- Smith 2020, https://example.org/a/very/long/\n    path/to/the-paper.pdf\n- Lee 2022\n"
    assert strip_sources_section(wrapped) == "Answer [1]."
    # an indented line right after the heading, before any entry, is ordinary text
    code = "Answer.\n\nSources\n    indented paragraph\n- one"
    assert strip_sources_section(code) == code
