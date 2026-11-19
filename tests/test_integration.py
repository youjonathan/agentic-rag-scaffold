"""The real modules together, with no network: ingest a tiny corpus into a local Qdrant folder,
run the real answer loop against a scripted model, then run the real evaluation.

Only three things are faked: the embedding functions (deterministic word hashing, so search
ranks by shared words), the model (a script of replies) and the evaluation judge.
Parsing, chunking, the Qdrant store, hybrid search, rerank (provider "none"), reading inside a
document, the document list, the tools, the citation numbering and the report are all real.
"""

import json
import re
import zlib

import pytest
from answer_fakes import ScriptedModel, text_response, tool_response
from evalfakes import fake_judge_fn
from pdf_fixture import make_pdf

from agentic_rag.answer.loop import MAX_TOOL_ROUNDS, ROUND_CAP_NOTICE
from agentic_rag.answer.service import answer_conversation
from agentic_rag.evaluation import runner
from agentic_rag.evaluation.report import format_report, summarize
from agentic_rag.ingest.pipeline import ingest_corpus
from agentic_rag.retrieval import retrieve
from agentic_rag.store import get_client

DIMS = 8

TOML = f"""\
name = "harbour"
description = "a tiny set of notes about a harbour and a widget"
assistant_name = "the test assistant"

[qdrant]
path = ".index"

[embedding]
provider = "local"
model = "fake-words"
dims = {DIMS}
max_tokens = 400

[rerank]
provider = "none"

[generation]
model = "test-generation-model"

[condense]
model = "test-condense-model"

[[documents]]
id = "alpha"
file = "alpha.md"
title = "Alpha Guide"
authors = ["A. Writer"]
year = 2021

[[documents]]
id = "beta"
file = "beta.md"
title = "Beta Notes"
authors = ["B. Writer"]
year = 2022

[[documents]]
id = "report"
file = "report.pdf"
title = "Harbour Report"
authors = ["C. Writer"]
year = 2023
"""

ALPHA = """\
# Alpha Guide

## Setup

Install the widget before use.

Calibrate the widget every morning.

## Safety

Always wear gloves near the widget.
"""

BETA = """\
# Beta Notes

Beta covers tides.

Tides rise twice a day.
"""

REPORT_PAGES = [
    ["Report on harbour safety.", "", "The harbour inspection happens every spring."],
    ["Inspectors check the rope lines."],
]


# --- fake embedders: deterministic, ranked by shared words ------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _dense(text: str) -> list[float]:
    vector = [0.0] * DIMS
    for word in _words(text):
        vector[zlib.crc32(word.encode()) % DIMS] += 1.0
    norm = sum(v * v for v in vector) ** 0.5 or 1.0
    return [v / norm for v in vector]


def _sparse(text: str) -> dict:
    counts: dict[int, float] = {}
    for word in _words(text):
        index = zlib.crc32(word.encode()) % 10000
        counts[index] = counts.get(index, 0.0) + 1.0
    return {"indices": sorted(counts), "values": [counts[i] for i in sorted(counts)]}


def _patch_embedders(monkeypatch):
    monkeypatch.setattr("agentic_rag.ingest.pipeline.embed_passages_dense", lambda texts, s: [_dense(t) for t in texts])
    monkeypatch.setattr("agentic_rag.ingest.pipeline.embed_passages_sparse", lambda texts: [_sparse(t) for t in texts])
    monkeypatch.setattr("agentic_rag.ingest.pipeline.check_passages_fit", lambda texts, s: None)  # no local model here
    monkeypatch.setattr("agentic_rag.retrieval.search.embed_query_dense", lambda q, s: _dense(q))
    monkeypatch.setattr("agentic_rag.retrieval.search.embed_query_sparse", lambda q: _sparse(q))


@pytest.fixture
def corpus(tmp_corpus, tmp_path, monkeypatch):
    """The ingested tiny corpus: `(config, qdrant_client)`, the client closed afterwards."""
    _patch_embedders(monkeypatch)

    # The setup file names the PDF, so it must exist before the file is loaded.
    (tmp_path / "documents").mkdir()
    make_pdf(tmp_path / "documents" / "report.pdf", REPORT_PAGES)
    config = tmp_corpus(toml=TOML, files={"alpha.md": ALPHA, "beta.md": BETA})
    ingest_corpus(config, rebuild=True, report=lambda line: None)
    client = get_client(config.qdrant)  # opens the folder: ingest must have closed its own
    yield config, client
    client.close()


def ask(config, client, script, question="What is this?", **kw):
    fake = ScriptedModel(*script)
    result = answer_conversation(
        [{"role": "user", "content": question}], config, llm=fake, condense_llm=fake, qdrant_client=client, **kw
    )
    return result, fake


def source_lines(answer: str) -> list[str]:
    """The numbered lines of the appended "Sources Used" list."""
    return [line for line in answer.splitlines() if re.match(r"\[\d+\] ", line)]


# --- (a) list the documents, search inside one, cite --------------------------------------


def test_catalog_then_scoped_search_then_cited_answer(corpus):
    config, client = corpus
    result, fake = ask(
        config,
        client,
        [
            tool_response(("catalog_list_documents", {})),
            tool_response(("search", {"document_ids": ["report"]})),
            text_response("The harbour is inspected every spring [1]."),
        ],
        question="Which inspection happens every spring in the harbour?",
    )

    assert [t["op"] for t in result["tool_calls"]] == ["catalog_list_documents", "search"]
    assert all(t["ok"] for t in result["tool_calls"])
    assert "3 of 3 documents" in result["tool_calls"][0]["summary"]
    assert result["status"] == "ok" and result["rounds"] == 3

    # The search was scoped to one document, and the best passage is the one that shares
    # the question's words.
    chunks = result["chunks"]
    assert chunks and {c["document_id"] for c in chunks} == {"report"}
    assert "inspection happens every spring" in chunks[0]["chunk_text"]

    # [n] in the answer is source n of the appended list, which is the registry in order.
    lines = source_lines(result["answer"])
    assert len(lines) == len(chunks)
    assert chunks[0]["chunk_id"] in lines[0] and lines[0].startswith("[1] ")
    assert [line.split("]")[0] for line in lines] == [f"[{i}" for i in range(1, len(lines) + 1)]

    # A PDF passage shows its page.
    assert all("| Page: PDF p." in line for line in lines)
    assert "| Page: PDF p. 1 |" in lines[0]
    page_note = result["tool_calls"][1]["result"]["page_note"]
    assert "Never state a page" in page_note

    # Every call offered the tools; no question rewrite happened on a first turn.
    assert len(fake.calls) == 3 and all(c["tools"] for c in fake.calls)
    assert result["condensed"] is False and result["used_search"] is True


# --- (b) read inside one document ----------------------------------------------------------


def test_list_sections_read_section_read_around(corpus):
    config, client = corpus
    result, _ = ask(
        config,
        client,
        [
            tool_response(("list_sections", {"document_id": "alpha"})),
            tool_response(("read_section", {"document_id": "alpha", "section": "setup"})),
            tool_response(("read_around", {"passage": 2})),
            text_response("Install it, calibrate it [1][2], and wear gloves [3]."),
        ],
    )
    sections, section, around = (t["result"] for t in result["tool_calls"])

    assert [s["section"] for s in sections["sections"]] == ["Setup", "Safety"]
    assert not any("n" in s for s in sections["sections"])  # a listing has no citation number

    assert section["matched"] is True and section["n_total"] == 2
    assert [p["n"] for p in section["passages"]] == [1, 2]  # matched "setup" to "Setup"
    # read_around passage 2 shows its neighbours; the known passages keep their numbers.
    assert [p["n"] for p in around["passages"]] == [1, 2, 3]
    assert around["passages"][2]["chunk_text"] == "Always wear gloves near the widget."

    # A Markdown passage shows no page, in the tool result or in the sources list.
    assert not any("page" in p for p in section["passages"] + around["passages"])
    assert "page_note" not in section
    lines = source_lines(result["answer"])
    assert len(lines) == 3 and not any("Page:" in line for line in lines)
    assert "Install the widget" in result["chunks"][0]["chunk_text"]


def test_pieces_of_a_split_paragraph_are_read_back_in_order(tmp_corpus, monkeypatch):
    """Ingest a paragraph long enough to be split, then read it back through the real tools.
    The pieces once shared a `chunk_order`, so sorting by it could scramble them."""
    _patch_embedders(monkeypatch)
    long_paragraph = " ".join(f"word{i}" for i in range(120))
    document = f"# Tiny\n\nIntro.\n\n{long_paragraph}\n\nOutro.\n"
    config = tmp_corpus(
        toml=tmp_corpus.toml.replace("max_tokens = 400", "max_tokens = 20"), files={"tiny.md": document}
    )
    summary = ingest_corpus(config, rebuild=True, report=lambda line: None)
    assert summary.passages > 5  # intro, several pieces, outro
    client = get_client(config.qdrant)
    try:
        result, _ = ask(
            config,
            client,
            [
                tool_response(("read_section", {"document_id": "tiny-doc", "section": "Tiny"})),
                tool_response(("read_around", {"passage": 3, "window": 1})),
                text_response("Done."),
            ],
        )
    finally:
        client.close()
    section, around = (t["result"] for t in result["tool_calls"])
    texts = [p["chunk_text"] for p in section["passages"]]
    assert texts[0] == "Intro." and texts[-1] == "Outro."
    assert "".join(texts[1:-1]) == long_paragraph  # the pieces, in order
    assert around["passages"][1]["n"] == 3
    assert [p["n"] for p in around["passages"]] == [2, 3, 4]  # its neighbours are the next pieces


# --- (c) a section that does not exist is a step that worked -----------------------------------


def test_missing_section_is_ok_with_a_note(corpus):
    config, client = corpus
    result, fake = ask(
        config,
        client,
        [
            tool_response(("read_section", {"document_id": "alpha", "section": "Nonexistent"})),
            text_response("That document has no such section."),
        ],
    )
    call = result["tool_calls"][0]
    assert call["ok"] is True and call["error"] is None and call["failure_kind"] is None
    assert call["result"]["matched"] is False and call["result"]["passages"] == []
    assert "no section named 'Nonexistent'" in call["result"]["note"]
    assert "Setup" in call["result"]["note"] and "Safety" in call["result"]["note"]
    # It went back to the model as an ordinary result, not an error.
    sent = fake.calls[1]["messages"][-1]
    assert sent.role == "tool" and sent.is_error is False
    assert result["chunks"] == [] and "Sources Used" not in result["answer"]
    assert result["status"] == "ok"


def test_search_in_a_missing_section_finds_nothing_and_does_not_widen(corpus):
    config, client = corpus
    result, _ = ask(
        config,
        client,
        [
            tool_response(("search", {"document_ids": ["alpha"], "section": ["Nonexistent"]})),
            text_response("Retrieval found no relevant passages there."),
        ],
    )
    call = result["tool_calls"][0]
    assert call["ok"] is True and call["result"]["passages"] == []
    assert "Setup" in call["result"]["note"] and "Safety" in call["result"]["note"]
    assert result["chunks"] == [] and result["retrieved"] == 0  # nothing was searched at all


# --- (d) the round cap ends with one last call, tools off -------------------------------------


def test_round_cap_makes_one_last_call_with_tools_off(corpus):
    config, client = corpus
    script = [tool_response(("catalog_count", {})) for _ in range(MAX_TOOL_ROUNDS)]
    script.append(text_response("Only a partial answer; it may be incomplete."))
    result, fake = ask(config, client, script)

    assert result["status"] == "round_cap" and result["rounds"] == MAX_TOOL_ROUNDS
    # Rounds 1 to 7 ran; the tool calls asked for in round 8 were not run.
    assert len(result["tool_calls"]) == MAX_TOOL_ROUNDS - 1
    assert result["answer"].strip()
    assert len(fake.calls) == MAX_TOOL_ROUNDS + 1
    assert [c["tools_enabled"] for c in fake.calls] == [True] * MAX_TOOL_ROUNDS + [False]
    notice = fake.calls[-1]["messages"][-1]
    assert (notice.role, notice.text) == ("user", ROUND_CAP_NOTICE)


# --- the evaluation runner over the same pieces -------------------------------------------------


def _eval_entries() -> list[dict]:
    return [
        {
            "id": "e1", "kind": "single_passage", "class": "answerable",
            "question": "Which inspection happens every spring in the harbour?",
            "expected_document_ids": ["report"],
            "expected_passages": [
                {"document_id": "report", "pdf_page": 1, "contains": "inspection happens every spring"}
            ],
            "gold_answer": "The harbour inspection.",
        },
        {
            "id": "e2", "kind": "multi_step", "class": "answerable",
            "question": "What does the alpha guide say about setup?",
            "expected_document_ids": ["alpha"],
            "expected_passages": [{"document_id": "alpha", "contains": "Install the widget"}],
            "gold_answer": "Install the widget first.",
            "expect_tools": ["read_section"], "min_tool_calls": 2,
        },
        {
            "id": "e3", "kind": "document_list", "class": "answerable",
            "question": "How many documents are there?",
            "gold_answer": "3.",
            # The script below calls catalog_count, so this expectation is missed on purpose.
            "expect_tools": ["catalog_list_documents"],
        },
        {
            "id": "e4", "kind": "not_covered", "class": "not_covered",
            "question": "What is the weather?",
        },
    ]


def test_evaluation_runs_over_the_real_pipeline(corpus, tmp_path):
    config, client = corpus
    fake = ScriptedModel(
        # e1
        tool_response(("search", {"document_ids": ["report"]})),
        text_response("The harbour inspection happens every spring [1]."),
        # e2
        tool_response(("list_sections", {"document_id": "alpha"})),
        tool_response(("read_section", {"document_id": "alpha", "section": "Setup"})),
        text_response("Install the widget before use [1]."),
        # e3
        tool_response(("catalog_count", {})),
        text_response("This document list has 3 documents."),
        # e4
        text_response("The documents do not cover that."),
    )

    def answer_fn(messages, cfg):
        return answer_conversation(messages, cfg, llm=fake, condense_llm=fake, qdrant_client=client)

    out = runner.run(
        config, _eval_entries(), answer_fn=answer_fn, judge_fn=fake_judge_fn, out_path=tmp_path / "run.jsonl"
    )
    assert fake.queue == []  # every scripted reply was used, so every entry took its path

    s = summarize(out)["scores"]
    assert s["retrieval_hit"]["overall"] == [2, 2]
    assert s["passage_hit"]["overall"] == [2, 2]
    assert s["cited_right_passage"]["overall"] == [2, 2]
    assert s["answered_when_answerable"]["overall"] == [3, 3]
    assert s["correct"]["overall"] == [3, 3]
    assert s["declined_when_not_covered"]["overall"] == [1, 1]
    assert s["used_expected_tool"]["overall"] == [1, 2]  # e2 used read_section, e3 missed
    assert s["met_min_tool_calls"]["overall"] == [1, 1]

    report = format_report([out])
    assert re.search(r"retrieved an expected passage\s+2/2", report)
    assert re.search(r"used an expected tool when one was expected\s+1/2", report)
    assert re.search(r"declined when not covered\s+1/1", report)

    # The run record keeps the trace and the numbered sources behind each score.
    records = {r["id"]: r for r in map(json.loads, out.read_text().splitlines()[1:])}
    assert [t["op"] for t in records["e2"]["trace"]] == ["list_sections", "read_section"]
    assert records["e1"]["sources"][0]["pdf_page_start"] == 1
    assert "pdf_page_start" not in records["e2"]["sources"][0]


def test_retrieval_only_evaluation_uses_the_same_local_index(corpus, tmp_path):
    config, client = corpus
    out = runner.run(
        config, _eval_entries(), retrieval_only=True, qdrant_client=client,
        out_path=tmp_path / "retrieval.jsonl",
        retrieve_fn=retrieve,
    )
    s = summarize(out)["scores"]
    assert s["retrieval_hit"]["overall"] == [2, 2]
    assert s["passage_hit"]["overall"] == [2, 2]


def test_ingesting_twice_keeps_the_point_count(corpus):
    config, client = corpus
    before = client.count(config.qdrant.collection, exact=True).count
    client.close()  # local mode: one client at a time, so release the folder for ingestion
    summary = ingest_corpus(config, report=lambda line: None)
    assert summary.points_in_collection == before
