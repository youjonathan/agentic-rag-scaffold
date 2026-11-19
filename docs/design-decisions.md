# Design decisions

The choices behind agentic-rag-scaffold, each with what goes wrong in this code without it and where it lives. Back to the [README](../README.md).

**1. One paragraph is one passage.**
- Choice: the chunker cuts at paragraph boundaries and never merges short paragraphs; only a paragraph longer than `embedding.max_tokens` is split, on token boundaries of tiktoken's `cl100k_base`. Every passage, each piece of a split paragraph included, has its own `chunk_order`, so sorting by it is document order. Passage ids are `{document_id}_s{section}_c{chunk_order}` (`_p{n}` added to a piece), so ingesting twice overwrites the same points.
- What is guaranteed about the embedding limit: with `openai`, nothing sent is over the model's limit, because the splitter counts the model's own tokens. With `local`, the cap in the setup file is a margin (the splitter's tokens are not the model's), and every passage is checked against the model's own tokenizer limit in the first (prepare) pass of ingestion, before any collection is touched or point written (and again inside the embed call): a text it would cut raises an error naming the setting to lower, so a passage's end is never silently dropped and a failing document never leaves a half-built index. The loader refuses a `local` setup that does not set `max_tokens`.
- Without it: a passage would no longer be one whole thought that can be quoted and cited as a unit, and ids built from positions in a merged text would change whenever the merge changed.
- Where: `src/agentic_rag/ingest/chunk.py` (`chunk_document`, `split_to_cap`), `src/agentic_rag/ingest/parse.py` (`_paragraph_breaks`), `src/agentic_rag/embeddings.py` (`check_passages_fit`, `_check_fits_local_model`), `src/agentic_rag/ingest/pipeline.py` (`ingest_corpus`), `src/agentic_rag/config.py` (`_embedding`), `src/agentic_rag/store.py` (`chunk_id_to_point_id`).

**2. Two searches, fused, then reranked.**
- Choice: every search runs a dense (meaning) leg and a BM25 (exact words) leg of `search_top_k` candidates each, fused by Qdrant with Reciprocal Rank Fusion, then a reranker cuts the list to `top_n`.
- Without it: a question that depends on an exact term (a function name, an id) would rely on meaning alone, and a question phrased differently from the text would rely on words alone; and the ranking among candidates would be whatever fusion produced.
- Where: `src/agentic_rag/retrieval/search.py` (`hybrid_search`), `src/agentic_rag/retrieval/rerank.py` (`rerank`), `src/agentic_rag/retrieval/__init__.py` (`retrieve`).

**3. A reranker failure is visible, not silent.**
- Choice: if the reranker raises, the first `top_n` fused candidates are returned, each stamped `rerank_degraded: True`, the failure is logged at ERROR with its traceback, and the flag reaches: the turn's `meta` event and service result, `ask.py` and `search.py` output, the evaluation record of both a full and a retrieval-only run, and the report (a `rerank degraded x/y` count in every report, and a WARNING line when it is not zero). It does not reach the model or the answer text. Provider `none` is a chosen setting and is not flagged.
- Without it: a broken reranker would look like a working one, and the answers would be quietly worse with nothing to say why.
- Where: `src/agentic_rag/retrieval/rerank.py` (`rerank`, `rerank_degraded`), `src/agentic_rag/answer/state.py` (`TurnState.run_search`), `scripts/search.py` (`DEGRADED_LINE`), `scripts/ask.py`, `src/agentic_rag/evaluation/runner.py` (`rerank_degraded` in the run record), `src/agentic_rag/evaluation/report.py` (`summarize`, `format_report`).

**4. Follow-up questions are rewritten, checked, and fall back to the raw turn.**
- Choice: a first turn is searched as typed, with no model call. A follow-up is rewritten by a cheap model into one standalone query; the conversation is flattened into a single user message so the model rewrites instead of answering. The rewrite is rejected if it is empty, opens like an answer or refusal, is too long, or is a heading followed by a list; then the user's raw last message is used and `condensed` is `False`. The answering model always sees the real history and the raw question.
- Without it: a question such as "Why does it happen?" would be searched with no topic, and a rewrite that turned into an answer would be searched as if it were a query.
- Where: `src/agentic_rag/answer/condense.py` (`condense_query`, `_flatten_transcript`, `_looks_like_answer`), used in `src/agentic_rag/answer/loop.py` (`run_conversation_stream`).

**5. `search` takes no query argument.**
- Choice: the model chooses where to search (`document_ids`, `section`) but not what to search for; the query is always the user's latest question, rewritten to stand alone if it was a follow-up.
- Without it: the model could search for its own paraphrase and cite passages that answer a different question than the one asked, and results could not be shared across repeated calls in a turn.
- Where: `src/agentic_rag/answer/tools.py` (`TOOLS`, the `search` schema), `src/agentic_rag/answer/state.py` (`TurnState.query`, `TurnState.run_search`).

**6. Arguments are forgiving; unknown arguments are rejected before the tool runs.**
- Choice: a single string where a list is expected is read as a one-item list; an empty list, object or blank string means "not given"; filters sent as JSON text are parsed; a requested field that is always included (`doc_id` in `fields`) is accepted and dropped. An argument name the tool's schema does not declare is refused before anything runs, with a message telling the model the valid names. The allowed names are taken from each tool's own schema, not from a second list.
- Without it: a harmless formatting slip would cost a round, and a dropped, unrecognised argument would run a wider question than the one asked while the step still showed success.
- Where: `src/agentic_rag/answer/tools.py` (`_str_list`, `_filters`, `unknown_args`, `ALLOWED_ARGS`, `execute_tool_call`), `src/agentic_rag/matching.py` (`not_given`, one rule shared with `src/agentic_rag/catalog.py`'s `_normalize_filters`).

**7. A tool that finds nothing is a step that ran and found nothing.**
- Choice: when the model asks for a section the document does not have, the step is recorded as having run: `ok` is true, `read_section` returns `matched: false` and no passages, and `search` with a `section` returns zero results, in both cases with a note that lists the document's real headings. The model sees an ordinary result, not an error; the trace shows an empty step.
- Without it: the step would be recorded as a failed call, or the code would quietly search the whole document instead, and the trace would hide that the requested section was empty.
- Where: `src/agentic_rag/answer/tools.py` (`_tool_read_section`, `_tool_search`, `_sections_note`), `src/agentic_rag/retrieval/navigate.py` (`get_section` returns `None` for no such heading), and the tests in `tests/test_integration.py`.

**8. Two kinds of error, kept apart.**
- Choice: a mistake in the model's arguments (unknown argument, unknown document id, bad passage number, bad filter) goes back to the model as an `is_error` tool result and is recorded `ok=False` with a `failure_kind`, so it can correct itself. A failure of the infrastructure (Qdrant, an embedding call) is not caught in the tools and propagates to the caller.
- Without it: either the model would be shown errors it cannot fix, or an outage would be turned into an answer written without the sources.
- Where: `src/agentic_rag/answer/tools.py` (`ToolArgError`, `execute_tool_call`), `src/agentic_rag/answer/loop.py` (`run_conversation_stream`, the `is_error` result).

**9. One citation numbering per turn.**
- Choice: every passage shown by any passage tool gets the next number once, deduplicated by `chunk_id`; the "Sources Used" list is that registry in order, written by the program, and appended only when the answer cites at least one number that was shown (a bracketed year such as `[2023]` is not a citation). The model's own sources list is stripped only when a sources or references heading is followed, to the end of the text, by nothing but list entries; a lone "Sources" line with ordinary paragraphs after it is answer text and stays, and an indented line after an entry (a wrapped URL) belongs to that entry. The evaluation separates the model's text from the program's list with `split_appended_sources`, which cuts only the exact block the program appended, so a model paragraph that starts with "Sources Used:" is judged like the rest of the answer.
- Without it: `[2]` in the answer could point at a different passage than entry 2 in the list, and a passage seen twice could carry two numbers.
- Where: `src/agentic_rag/answer/state.py` (`CitationRegistry`, `passage_view`), `src/agentic_rag/answer/prompt.py` (`cited_numbers`, `format_sources_list`, `split_appended_sources`, `strip_sources_section`), `src/agentic_rag/answer/loop.py` (the end of `run_conversation_stream`).

**10. Page numbers come only from a passage's own labels, never guessed.**
- Choice: only PDF passages carry page fields, taken from the file's page positions (and its printed page labels when they differ). A page appears in a tool result and in the sources list only when the passage has one, and the note that explains pages is added to a tool result only when some passage carries a page.
- Without it: a Markdown passage could be shown with a made-up page, and the prompt would talk about pages in a document set that has none.
- Where: `src/agentic_rag/ingest/parse.py` (`PageSpan`, `_span`), `src/agentic_rag/ingest/chunk.py` (`chunk_document`), `src/agentic_rag/answer/prompt.py` (`page_label`), `src/agentic_rag/answer/state.py` (`passage_view`), `src/agentic_rag/answer/tools.py` (`_with_page_note`).

**11. The round cap ends with one last call, tools off; an answer is never blank.**
- Choice: if round eight still asks for tools, those calls are not run. One more call is made with tools switched off (`tools_enabled=False`) and a notice that the answer may be incomplete. The chat-completions connector declares no tools at all on that call, because Ollama ignores `tool_choice: "none"`; if a reply still carries tool calls, the loop never runs them and uses the reply's text; the turn's status is `round_cap` and `round_cap_reached` is true. Whenever the final reply has no text (an empty reply that ended normally, the token limit reached before any text, a refusal, a reply that was only a sources list), the answer is a fixed sentence naming the stop reason and the status is `no_answer` (`refused` for a refusal); a refusal that did carry text keeps the text and the status `refused`. The status and the boolean `round_cap_reached` reach the service result, the `ask.py` status line, the evaluation record and the report; the report's "reached the round cap" count uses the boolean, because the status of a capped turn can be `no_answer`.
- Without it: the last reply would usually be tool calls with no text, so the user would get a blank answer reported as `ok`, and everything already read would be thrown away; or half a process would be run.
- Where: `src/agentic_rag/answer/loop.py` (`MAX_TOOL_ROUNDS`, `ROUND_CAP_NOTICE`, `NO_ANSWER_TEXT`, `REFUSED_TEXT`, `run_conversation_stream`), `scripts/ask.py`, `src/agentic_rag/evaluation/report.py`.

**12. Document-list lookups answer count and list questions that passage search cannot.**
- Choice: five exact lookups over the `[[documents]]` list (count, list, distinct values, one record, describe). Every result starts with a one-sentence `summary` that states its number and its domain ("2 of 6 documents"); `list_documents` always reports the full match count apart from how many it returned; a filter slot the code does not know is an error, not ignored; a zero count is a normal result.
- Without it: "how many documents are from 2024?" would have to be guessed from whichever passages search returned, which says nothing about the list.
- Where: `src/agentic_rag/catalog.py` (`count`, `list_documents`, `distinct_values`, `get_record`, `describe`, `build_catalog`), `src/agentic_rag/answer/tools.py` (the `catalog_*` entries of `TOOLS`, `tool_result_content`).

**13. The model can read inside one document.**
- Choice: three tools read by structure, not by similarity: `list_sections` (a document's headings), `read_section` (one section in order, capped at 12,000 characters with `next_start` to continue) and `read_around` (the passages next to one already shown). They read through Qdrant's scroll, never a vector search, and a heading matches only exactly (case and spacing ignored, through `normalize_heading` in `src/agentic_rag/matching.py`).
- Without it: a question about "the section on X in document Y" could only be answered by whichever passages a similarity search happened to return, and the neighbours of a found passage could not be read.
- Where: `src/agentic_rag/retrieval/navigate.py` (`get_document_chunks`, `get_neighbors`, `list_sections`, `get_section`), `src/agentic_rag/answer/tools.py` (`_tool_list_sections`, `_tool_read_section`, `_tool_read_around`).

**14. Evaluation: scores with denominators, decline cases, multi-step questions.**
- Choice: every score prints as `passed/total`, where the total counts only the entries the score applies to; there is no bare percentage. The demo set includes questions the documents do not cover (the right result is a decline, judged `declined`), questions that need more than one tool call (`min_tool_calls`, which counts distinct successful calls) and document-list questions (`expect_tools`). A judge labels each reply answered, declined or partial; a second judge call checks correctness against a reference answer. A turn that ended with status `no_answer` or `refused` has no reply: it is not sent to the judge, is recorded with a reason, passes no score (not as a decline either) and stays in every denominator. Every number is computed from a saved run file.
- Without it: a score such as "90%" would hide that it rests on a handful of questions, and a system that never declines, or never needs a second tool call, would look as good as one that does.
- Where: `src/agentic_rag/evaluation/report.py` (`_frac`, `summarize`, `format_report`), `src/agentic_rag/evaluation/runner.py` (`load_eval_set`, `score_entry`, `distinct_successful_calls`, `KINDS`, `run`), `src/agentic_rag/evaluation/judge.py` (`judge_terminal`, `judge_correctness`), `corpora/demo/eval_set.json`.

**15. Each connector builds its client in one place.**
- Choice: `get_client()` in `src/agentic_rag/llm/anthropic_model.py` is the only code that builds the Anthropic client, and a lint rule (ruff `TID251`) bans building it anywhere else; `src/agentic_rag/llm/openai_compat_model.py` builds its own client in its own `get_client()`. Per-model request options for Claude (for example a model that rejects `temperature`) are data in `models.json`.
- Without it: timeouts, retries and key handling would be set in several files, and a test would have to replace the client in each.
- Where: `src/agentic_rag/llm/anthropic_model.py` (`get_client`), `src/agentic_rag/llm/openai_compat_model.py` (`get_client`), `pyproject.toml` (`[tool.ruff.lint.flake8-tidy-imports.banned-api]`), `src/agentic_rag/llm/model_params.py` (`request_kwargs`), `src/agentic_rag/llm/models.json`.

**16. The loop speaks one neutral message format; a connector per model family translates.**
- Choice: the answer loop, the rewriter and the judge build `Message` and `ToolSpec` values and read `ModelReply`; they call `ChatModel.complete`. What only one provider needs sent back unchanged (Claude's thinking blocks, for one) rides in `Message.provider_state`, which the loop never opens. The setup file's `provider` picks the connector through `get_model`.
- Without it: provider wire formats (tool-call shapes, stop reasons, history rules) would run through the loop, and trying another model would mean editing the loop.
- Where: `src/agentic_rag/llm/types.py` (`ToolSpec`, `ToolCall`, `Message`, `ModelReply`), `src/agentic_rag/llm/base.py` (`ChatModel`), `src/agentic_rag/llm/registry.py` (`PROVIDERS`, `get_model`), `src/agentic_rag/answer/loop.py` (`run_conversation_stream`), `src/agentic_rag/answer/condense.py`, `src/agentic_rag/evaluation/judge.py`.

## Other choices

- **Search first.** If a reply cites `[n]` although no tool ran this turn, it is sent back once with a notice to search. The model is asked to search, not forced to; the second reply is accepted whatever it does.
- **Section listings carry no citation number.** A listing from `list_sections` is not a passage, so nothing in it can be cited.
- **Headings in PDFs come only from the PDF's outline.** They are never guessed from the text, so a PDF without an outline is one section named `Body`.
- **Evaluation runs in-process.** It calls the answer function directly, and judge calls are synchronous; it does not call a deployed website.
- **The document list comes from the `[[documents]]` blocks of the setup file,** not from a separate registry database.
- **PDFs are parsed with `pypdf`, page by page,** not with a dedicated scholarly-PDF parser.
- **Qdrant can be a plain folder on disk** (local mode) as well as a server.

## What is deliberately not here

A web server or user interface, sign-in and user roles, redaction of internal documents, spoken or avatar answers, highlighting the sentence that backs a claim, nested chapter-and-section paths for books, author-spelling handling and co-author lookups, aliases for document-list values, a search-then-answer path without tools, file attachments, figures and tables, hosting configuration, cost tracking, a batch mode for the model API, heavyweight PDF parsers, staging and promotion of document sets, and per-document hide flags.

## Known limits

- **Tables and reference lists in PDFs.** Tables are read as lines of text, not as tables. On the demo set this shows as fragments: of 1,829 passages, 89 are under 8 tokens (for example `Key words`, `CODEN: NSPUE2`, one cell of a table). The other end is the reference lists: because one paragraph is one passage and a reference list has no blank lines the parser can use, such a stretch is one very long paragraph. The splitter cuts any paragraph over the demo's cap of 350 tokens into pieces on token boundaries, which can fall in mid-sentence or mid-reference: 39 demo paragraphs became 80 pieces, and no passage is longer than 350 tokens (56 are over 300). Passage texts that appear more than once, counted as identical text across all 1,829 passages of the six documents: 48 texts, 116 extra copies in all. Mostly the repeated header row of the Generative AI Profile's action tables (`Action ID Suggested Action GAI Risks`, 48 times), `Continued on next page` (7) and repeated title lines. No merge step exists, by design (see decision 1). A page-of-total marker such as `iv/77` or `12/64` that is a block of its own mid-page is dropped only when the same total (`/77`) stands alone as a block on at least three different pages, as a running marker does; a fraction such as `24/7` or `3/4` in a table does not repeat that way and is kept; a lone number or roman numeral (`12`, `iv`) is dropped only as the first or last line of a page, so one-word paragraphs elsewhere (`2023`, `civil`) are kept, and a real one-word paragraph that looks like a page number at the very top or bottom of a page is lost. Other fragments are kept.
- **Headings only from the PDF outline.** A PDF with no outline puts everything under one section named `Body`; headings are never guessed from the text. Some PDFs also have `Body` passages before their first outline heading.
- **Local Qdrant allows one client at a time.** A second process (or a second client in the same one) opening the same folder fails. Stop one script before starting another, or use a Qdrant server.
- **Changing `embedding.max_tokens` shifts passage ids.** The splitter cuts at that size, so a different value (or an index built by older code that cut differently) gives different `_p{n}` pieces and ids. Ingest again with `--rebuild`; without it the old passages stay beside the new ones.
- **Editing a document needs `--rebuild`.** Ingesting again overwrites passages with the same ids, but if an edited document now has fewer passages, the old extra ones stay in the collection.
- **The answer loop is not token-streamed.** The loop yields each tool step as it finishes, then the whole answer at once.
- **A heading must match exactly.** `read_section` and the `section` filter match a heading ignoring case and spacing, nothing looser; a near miss returns the real headings instead of guessing.
- **Retrieval misses exist.** On the demo set the search-only run finds the expected passage in 13 of 17 questions (see Evaluation in the README); the four misses were not tuned away.
