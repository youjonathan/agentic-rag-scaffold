# agentic-rag-scaffold

A scaffold of design decisions for agentic RAG, learned building a production retrieval-and-answer system and packaged to work with any documents and any model. The model chooses its own search steps, cites its sources or declines to answer, and evaluation is built in.

Two aims shape it. The model is chosen in the setup file, through one connector per model family. And every paid piece has a free option, so the demo runs with no keys at all and anyone can try it.

<!-- CREDIT: owner decides how to describe where this design comes from -->

RAG means retrieval-augmented generation: before a language model answers, the program looks up passages from your own documents and gives them to the model, so the answer comes from your documents and not from the model's memory. "Agentic" here means the model is not handed one fixed search. It is given a set of tools (search, read inside a document, look up the document list) and decides, round by round, which to call.

## What it does

The running example is a real question from the demo set: **"What four functions make up the AI RMF Core?"** The demo documents are six public NIST publications on AI risk management.

1. **A document becomes passages.** `scripts/ingest.py` reads each file. A PDF is read page by page; a Markdown or text file is read by its headings and blank lines. Every paragraph becomes one passage (a passage is the unit that is searched, shown to the model and cited); a paragraph longer than the embedding cap is split into pieces, each its own passage. A passage remembers its document, its section heading and, for a PDF, its page. The Core question's answer sits in one paragraph of the AI RMF 1.0 PDF.
2. **Passages are indexed twice.** Each passage gets a dense vector (a list of numbers that places the passage's meaning on a map, so similar meanings are close) and a BM25 vector (a count of the passage's exact words, weighted so rare words matter more). Both go into one Qdrant collection (Qdrant is the database that stores and searches the vectors), here a folder on disk, so no server is needed.
3. **A question is searched two ways and fused.** The question is turned into both kinds of vector. Qdrant runs both searches and merges the two ranked lists with Reciprocal Rank Fusion (a passage that ranks high in either list, and especially in both, ends up near the top). The candidates then go to a reranker (a second model that reads the question and each candidate together and re-scores them), which keeps the best ten.
4. **The model picks tools round by round.** `scripts/ask.py` gives the model nine tools and the question. The tools allow these paths (the prompt describes them; this repo's output has not shown a real model choosing): for the Core question, one `search` and then an answer; for "How many documents here are from 2024?", a document-list tool (`catalog_count`) and no search; for "What does the Generative AI Profile's section on confabulation list?", `list_sections` on that document, then `read_section`. The loop runs each call, feeds the result back, and asks the model again, up to eight rounds. A follow-up such as "Which of those is described as cross-cutting?" is first rewritten by a cheap model into a question that stands alone (something like "Which of the AI RMF Core's four functions is described as cross-cutting?"), and that is what `search` uses.
5. **The answer cites `[n]`.** Every passage shown to the model in the turn gets a number, once. The answer cites `[1]`, `[2]`; when the answer cites at least one passage that was shown, the program (not the model) appends a "Sources Used" list built from the same numbering, so `[2]` in the answer is entry 2 in the list. The list holds every passage shown in the turn, not only the cited ones. A PDF passage shows its page in that list (`Page: p. 20 (PDF p. 25)` where the PDF prints its own page numbers, else `Page: PDF p. 25`); a Markdown passage shows no page, because it has none.
6. **When nothing is found,** a search returns an empty list and the model is told so. The system prompt tells it to say "retrieval found no relevant passages" and not to claim the world has no such thing. An answer that cites no shown passage (a decline, or a document-list answer) has no Sources Used list, although the turn's result still carries every passage that was shown.
7. **At the round cap,** if the eighth round still asks for tools, those calls are not run. One last call is made with tools switched off and a notice that the answer may be incomplete, and the status is reported as `round_cap`. A separate boolean, `round_cap_reached`, is true in the `done` event and the service result whenever the cap forced that last call, so a cap whose last call then returned no text (status `no_answer`) is still visible. If that reply (or any final reply) has no text, the user is shown a fixed sentence naming the stop reason instead, with status `no_answer`, or `refused` for a refusal.
8. **Evaluation** (`scripts/run_eval.py`) asks every question in an evaluation set, saves a run file, and prints a report in which every score is `passed/total`.

```text
 INGEST (once)
 documents (.pdf .md .txt)
   -> parse (pages, headings, paragraphs)
   -> one paragraph = one passage
   -> dense vector + BM25 vector
   -> Qdrant collection (local folder or server)

 QUESTION
 user question (+ earlier turns)
   -> rewrite into a standalone query (follow-ups only; falls back to the raw question)
   -> loop, up to 8 rounds. Each round the model picks tools or answers:
        search            dense + BM25 -> fuse (RRF) -> rerank
        read inside one   list_sections | read_section | read_around
          document
        document-list     catalog_count | catalog_list_documents |
          lookups         catalog_distinct_values | catalog_get_record | catalog_describe
      (round cap: one last call with tools off)
   -> answer with [n] citations + program-written "Sources Used" list

 EVALUATION
 eval_set.json -> run every question through the loop -> judge -> report (x/y)
```

## Models

Three jobs call a language model: the answer loop, the rewriter that turns a follow-up into a standalone query, and the judge in the evaluation. Each is set in `corpus.toml` with a `provider`, a `model`, and, when the server is not the provider's own, a `base_url` and `key_env` (the name of the environment variable holding the key; `""` means no key).

- **One neutral message format.** The loop, the rewriter and the judge never see a provider's request shape. They speak four small types in `src/llm/types.py` (`ToolSpec`, `ToolCall`, `Message`, `ModelReply`).
- **One small file per model family.** A connector translates those types into its provider's request and the reply back, and implements the one-method interface `ChatModel` in `src/llm/base.py`. `src/llm/registry.py` lists the connectors, one line each, and imports one only when a setup file uses it.
- **Picked in the setup file.** Changing a role's model is a change to that role's table in `corpus.toml`; no code changes.
- **Extra request options per role.** A `[<role>.request]` sub-table (for example `[condense.request]`) holds options sent to the provider exactly as written. With `openai_compatible` they go in the request body as extra fields; with `anthropic` they are extra arguments to the messages call and win over `src/llm/models.json`. The demo uses it to switch qwen3's thinking off for the rewriter and the judge (`reasoning_effort = "none"`), because the thinking is counted against `max_tokens` and used up all of it. Request options are specific to a provider, so a role switched to another provider has its `.request` table deleted or edited: the Claude connector stops with one line naming the option when the SDK does not accept it.
- **Why no multi-model library.** The translation is where providers differ: how a tool call is written, how its result goes back, why a reply stopped, what must be sent back unchanged on the next request. A connector keeps that in one short file you can read, rather than inside a dependency.

Two connectors ship:

| `provider` | File | Covers |
|---|---|---|
| `anthropic` | `src/llm/anthropic_model.py` | Claude. Default key variable `ANTHROPIC_API_KEY`. |
| `openai_compatible` | `src/llm/openai_compat_model.py` | Any service that accepts the OpenAI chat format: OpenAI itself (no `base_url`), Gemini's OpenAI-compatible endpoint, Groq, Together, and local models through Ollama (`http://localhost:11434/v1`). Default key variable `OPENAI_API_KEY`; `key_env = ""` for a server that needs none. |

The demo's comments in `corpora/demo/corpus.toml` give the `base_url` and `key_env` to use for OpenAI, Gemini and Groq.

**To add a third connector:** write a class in a new file in `src/llm/` that takes the role's `ModelSettings` (`src/config.py`) and implements `ChatModel.complete`, translating `Message` and `ToolSpec` to the provider's request and the reply to a `ModelReply`; add one line to `PROVIDERS` in `src/llm/registry.py` (the setup-file loader takes its list of allowed providers from there); write its tests with a stand-in for the provider's SDK, as `tests/llm/test_anthropic_model.py` does for Claude; then name it as `provider` in a role's table.

## Free and paid

Every component has a free option that runs on your machine, and a paid option for production.

| Component | Free option | Paid option |
|---|---|---|
| Embeddings | Local fastembed model `BAAI/bge-small-en-v1.5` (`embedding.provider = "local"`) | OpenAI `text-embedding-3-large` (`"openai"`, needs `OPENAI_API_KEY`) |
| Rerank | Local cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` (`rerank.provider = "local"`), or `"none"` to skip | Cohere `rerank-v3.5` (`"cohere"`, needs `COHERE_API_KEY`) |
| Vector store | Qdrant as a folder on disk (`[qdrant] path`), no server | A Qdrant server (`[qdrant] url`; a hosted one may need `QDRANT_API_KEY`) |
| Answer model | `qwen3:8b` through Ollama (`provider = "openai_compatible"`, `key_env = ""`) | Claude (`anthropic`), OpenAI, Gemini or Groq |
| Question rewriter | `qwen3:8b` through Ollama | The same services; a small, cheap model is enough (the demo's comment names `claude-haiku-5-5`) |
| Judge | `qwen3:8b` through Ollama | The same services; a stronger model gives scores worth more |

The demo's `corpus.toml` uses the free option in every row, with the paid setting written as a comment beside it. A machine without the memory for `qwen3:8b` can use `corpus.modal.toml` instead, which serves the same model family on a rented GPU (see below).

### Run the free model on a cloud GPU (Modal)

`qwen3:8b` needs more memory than a small laptop has. `deploy/modal_vllm.py` serves the same model family (`Qwen/Qwen3-8B`) with vLLM on one rented GPU on [Modal](https://modal.com), behind an OpenAI-compatible address, and `corpora/demo/corpus.modal.toml` is the demo setup pointed at it. The existing `openai_compatible` connector talks to it as to any other server; nothing in `src/` changes.

- **Cost.** An L4 is about $0.80 an hour, an A10 a little more and an L40S about $1.95; the file asks for them in that order and takes the first Modal has free, billed per second only while the container runs. It starts on the first request (a cold start of a few minutes) and stops after 5 idle minutes; at most one container runs. Modal's free monthly credit covers casual use.
- **Deploy.** Put a random key in `.env` as `MODAL_LLM_API_KEY`, store the same value as the Modal Secret `modal-llm-api-key` (`modal secret create modal-llm-api-key MODAL_LLM_API_KEY=...`), run `modal setup` once, then `modal deploy deploy/modal_vllm.py`. The endpoint is a public URL. A small check in `deploy/auth_middleware.py` answers 401 to every request, on every path, that lacks the key (vLLM's own check covers only `/v1` paths). Any request, even a refused one, can wake a stopped container, which costs a cold start; `max_containers=1` caps the bill at one GPU. Put the printed URL, plus `/v1`, in the three `base_url` lines of `corpus.modal.toml`.
- **Use.** `.venv/bin/python scripts/ask.py --corpus corpora/demo/corpus.modal.toml "What four functions make up the AI RMF Core?"`. The embeddings, rerank and index stay local and are shared with the demo's index.
- **Stop.** It scales to zero by itself when idle. `modal app stop agentic-rag-qwen3` takes the app and its address offline until the next `modal deploy`.

## Quick start, fully free

This runs everything on your machine with no key and no paid service: ingestion, search, the answer loop and the evaluation. Embeddings, rerank and the Qdrant index are local; the answer model, question rewriter and judge are `qwen3:8b` served by Ollama. The first run downloads two small open models (about 150 MB in all) for embeddings and rerank, and Ollama's pull downloads the language model (several GB).

Install Ollama from https://ollama.com, then make sure its server is running (the desktop app starts it; otherwise run `ollama serve`):

```bash
ollama pull qwen3:8b

uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt --python .venv/bin/python

.venv/bin/python scripts/ingest.py --corpus corpora/demo/corpus.toml --rebuild
.venv/bin/python scripts/search.py --corpus corpora/demo/corpus.toml "What four functions make up the AI RMF Core?"
.venv/bin/python scripts/ask.py "What four functions make up the AI RMF Core?"
.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml
```

`ingest.py` and `search.py` never call a language model, so they work without Ollama. `ask.py` and a full `run_eval.py run` need the Ollama server running with `qwen3:8b` pulled, and stop with a one-line message if it is not reachable.

**What this run shows.** A small local model answers and judges worse than a frontier model: it may pick weaker search steps, miss a citation or mislabel a decline, and its judge scores are weaker evidence. The free demo proves that every piece runs end to end. It does not show the best answer quality the design can give; for that, switch a role to a larger model (see Models above).

Saved output of the search-only run, trimmed. The full files are in `docs/demo-run/`; each starts with its exact command (the evaluation's includes `--out runs/demo-retrieval.jsonl`), the date and the git commit.

Ingestion (`docs/demo-run/ingest.txt`; about five minutes on a laptop CPU, models already downloaded). Running it again without `--rebuild` prints the same counts and the same total, because passage ids are fixed and the same passages overwrite the same points:

```text
nist-ai-100-1: 298 passages, 46 pages, 29 sections
nist-ai-600-1: 568 passages, 64 pages, 26 sections
nist-ai-rmf-faqs: 14 passages, 0 pages, 11 sections
nist-sp-1270: 466 passages, 84 pages, 19 sections
nist-ai-100-5: 234 passages, 38 pages, 31 sections
nist-ir-8312: 249 passages, 42 pages, 27 sections
total: 1829 passages written, 1829 points in 'demo'
```

Search (`docs/demo-run/search.txt`), the first three of ten results for "What four functions make up the AI RMF Core?". The score is the reranker's; `p. 20 (PDF p. 25)` is the page printed on the page and its position in the PDF file:

```text
1. score=9.9384  Artificial Intelligence Risk Management Framework (AI RMF 1.0)  | AI RMF Core  | p. 20 (PDF p. 25)
   The AI RMF Core provides outcomes and actions that enable dialogue, understanding, and activities to manage AI risks and responsibly develop trustworthy AI systems. As illustrated in Figure5, the Core
2. score=5.1492  Artificial Intelligence Risk Management Framework (AI RMF 1.0)  | Executive Summary  | p. 3 (PDF p. 8)
   Part 2 comprises the "Core" of the Framework. It describes four specific functions to help organizations address the risks of AI systems in practice. These functions - GOVERN, MAP, MEASURE, and MANAGE
3. score=4.7485  Artificial Intelligence Risk Management Framework (AI RMF 1.0)  | AI RMF Core  | pp. 20–21 (PDF pp. 25–26)
   Risk management should be continuous, timely, and performed throughout the AI system lifecycle dimensions. AI RMF Core functions should be carried out in a way that reflects diverse and multidisciplin
```

Retrieval-only evaluation (`.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml --retrieval-only`; `docs/demo-run/eval-retrieval-only.txt`). It asks each of the 17 answerable questions that have expected documents or passages as a search (no model, no judge) and checks the ten reranked passages. The 8 document-list and not-covered questions have nothing to retrieve and are skipped; follow-ups are searched with their raw wording because the rewrite needs a model:

```text
Overall (passed/entries the score applies to)
  retrieved a source from an expected document  17/17
  retrieved an expected passage                 13/17

single_passage (9 entries)
  retrieved a source from an expected document  9/9
  retrieved an expected passage                 7/9

multi_step (5 entries)
  retrieved a source from an expected document  5/5
  retrieved an expected passage                 3/5

follow_up (3 entries)
  retrieved a source from an expected document  3/3
  retrieved an expected passage                 3/3

Counts
  rerank degraded          0/17
```

The four passage misses are real misses and were not tuned away. In each, the expected phrase does exist in a passage the parser produces; the reranker did not put that passage in the top ten (`single-rmf-voluntary`, `single-genai-risk-count`, `multi-genai-confabulation-characteristics`, `multi-explainability-tier-and-document`). Three of the four expected passages are short, 51 to 372 characters.

## Asking questions and the full evaluation

```bash
.venv/bin/python scripts/ask.py "What does the framework say about trustworthiness?"
.venv/bin/python scripts/ask.py --history chat.json "And its limits?"   # chat.json: [{"role": "user", "content": "..."}, ...]
.venv/bin/python scripts/ask.py --trace "..."                           # also prints every step's arguments and result
.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml
.venv/bin/python scripts/run_eval.py report runs/<file>.jsonl [runs/<other>.jsonl] [--per-question]
```

Keys go in a `.env` file (copy `.env.example`); never in `corpus.toml`, which refuses a key-looking field. Which keys you need depends on the provider each role uses:

| Key | Needed when |
|---|---|
| none | The demo as shipped: local embeddings, local rerank, local Qdrant folder, and `qwen3:8b` through Ollama with `key_env = ""` |
| `ANTHROPIC_API_KEY` | a model role has `provider = "anthropic"` |
| `OPENAI_API_KEY` | a model role has `provider = "openai_compatible"` and no `key_env` (OpenAI itself), or `embedding.provider = "openai"` |
| another variable, named by `key_env` | a model role points at another service, for example Gemini or Groq |
| `COHERE_API_KEY` | `rerank.provider = "cohere"` |
| `QDRANT_API_KEY` | only for a hosted Qdrant that needs one |

A command stops at once with a message naming any key it needs and cannot find. With the demo's Ollama setting, a server that is not running or a model that is not pulled stops `ask.py` and a full `run_eval.py run` with a one-line message. In an evaluation run this ends the whole run at the first such error; any other error on one question is recorded on that question and the run goes on. A `key_env` that is not an uppercase variable name (a pasted key, for one) is refused when the file loads, without printing the value.

The saved output in `docs/demo-run/` comes from three runs. The search-only files (`ingest.txt`, `search.txt`, `eval-retrieval-only.txt`) need no language model. `eval-free-full.txt` is a full evaluation with `qwen3:8b` through Ollama answering, rewriting and judging, with no keys: every entry ran without an error and every not-covered question was declined, but only 3 of 21 answerable questions were judged correct. Most misses came from the small model asking the document-list tool for `doc_id`, getting a refusal, and stopping instead of searching; that request is accepted since commit `5f9efef`, and the saved run predates it (its commit line says `82dd524`). `eval-free-modal.txt` is the same evaluation on the final code, with the same open model family (`Qwen/Qwen3-8B`) served by vLLM on a Modal GPU through `corpora/demo/corpus.modal.toml` (commit `eb9e26b`, 25 minutes): 0 of 25 entries errored, 7 of 21 answerable questions were judged correct, and every not-covered question was declined. Retrieval scores stay low (an expected document in 4 of 17) because the 8B model often answers or declines after a single tool call without searching; the search-only run shows the search itself finds the expected document 17 of 17. A small open model shows that every piece runs, not frontier answer quality.

## Point it at your own documents

1. Copy `corpora/demo/` to `corpora/<name>/`. Delete the demo's files in `documents/`, `SOURCES.md` and `eval_set.json`, and put your own files in `documents/`.
2. Edit `corpora/<name>/corpus.toml`, block by block:
   - top level: `name` (also the collection name), `description` (one line the prompt uses to say what the sources are), `assistant_name`, `documents_dir`, `search_top_k` (candidates per search leg before fusion), `eval_set`.
   - `[qdrant]`: exactly one of `path` (a local folder, no Docker) or `url` (a server); optional `collection`, `timeout_s`, `timeout_retries`.
   - `[embedding]`: `provider` (`local` or `openai`), `model`, `dims` (must equal the model's output size; changing it later needs `ingest.py --rebuild`), optional `batch_size`, and `max_tokens`: optional for `openai` (default 8191, the model's limit, counted in the same tokens the splitter counts), **required for `local`**, because a local model cuts its input at its own limit in its own tokens and the splitter counts a different kind. Choose it with a margin; the demo's comment shows the measurement.
   - `[rerank]`: `provider` (`local`, `cohere` or `none`), `model`, `top_n` (passages kept; these become the numbered sources).
   - `[generation]`, `[condense]`, `[judge]`: each names a `provider` (`anthropic` or `openai_compatible`), a `model` and, optionally, `base_url` and `key_env` (see Models). `[generation]` also takes `temperature` and `max_tokens`; `[condense]` is the small model that rewrites follow-ups and takes `max_tokens`. `[judge]` also takes `max_tokens` (default 300). Each of the three may have a `[<role>.request]` sub-table of extra request options (see Models); it may not repeat `model`, `messages`, `system`, `max_tokens`, `tools`, `tool_choice` or `stream`, and it may not carry headers or transport settings (`extra_headers`, `extra_query`, `extra_body`, `timeout`, `api_key`, `base_url`) or any key-looking name in any spelling, nested tables included. A missing `[judge]` table means the judge is the answering model. Per-model request options for Claude live in `src/llm/models.json`. A `key_env` must be an uppercase variable name such as `GROQ_API_KEY`.
   - one `[[documents]]` table per file: `id` (lowercase letters, digits, hyphens; unique), `file`, and optional `title`, `authors`, `year`, `url`, `source_type`, `license`. These feed the document-list lookups and the source headers shown with every passage; the only search filters are `document_ids` and `section`, which use no document field.
   - Every relative path is relative to the `corpus.toml` file. A misspelled setting is an error.
3. Run `scripts/ingest.py --corpus corpora/<name>/corpus.toml`.

**File types:** `.pdf` (read page by page; headings only from the PDF's own outline), `.md` (`#` headings start sections) and `.txt` (one section). Anything else is an error that names the file.

**Writing an evaluation set.** `eval_set.json` is `{"header": {...}, "entries": [...]}`. Each entry has `id`, `question`, `kind`, `class` (`answerable` or `not_covered`) and optionally:

- `history`: earlier turns, a list of `{"role", "content"}`, for follow-ups.
- `expected_document_ids`: documents a good retrieval touches.
- `expected_passages`: a list of `{"document_id", "contains": "short exact phrase", "pdf_page": 12}`; `pdf_page` is optional and is the 1-based position in the file.
- `gold_answer`: a reference answer the judge compares the reply to.
- `expect_tools`: tool names, any one of which must appear, successful, in the trace; `min_tool_calls`: a minimum number of distinct successful calls (the same tool with the same arguments counts once; a failed call does not count).

Every entry is checked when the file is loaded (required fields, types, known `kind`, `class` and tool names, unique ids), so a typo stops a run with a message naming the entry and the field before any model call.

The five kinds:

| kind | what it tests |
|---|---|
| `single_passage` | one fact in one passage of one document |
| `multi_step` | needs more than one tool call (find a document in the document list, then read inside it; or compare two). Its `expect_tools` names the document-list or read-inside tools that make it multi-step, never bare `search` |
| `document_list` | answered from the document list alone; no passages expected |
| `follow_up` | only makes sense with the earlier turns in `history` |
| `not_covered` | the documents do not answer it; the right behaviour is to decline |

## Design decisions

Each entry gives the choice, what goes wrong in this code without it, and where it lives. Names were checked against the files.

**1. One paragraph is one passage.**
- Choice: the chunker cuts at paragraph boundaries and never merges short paragraphs; only a paragraph longer than `embedding.max_tokens` is split, on token boundaries of tiktoken's `cl100k_base`. Every passage, each piece of a split paragraph included, has its own `chunk_order`, so sorting by it is document order. Passage ids are `{document_id}_s{section}_c{chunk_order}` (`_p{n}` added to a piece), so ingesting twice overwrites the same points.
- What is guaranteed about the embedding limit: with `openai`, nothing sent is over the model's limit, because the splitter counts the model's own tokens. With `local`, the cap in the setup file is a margin (the splitter's tokens are not the model's), and every passage is checked against the model's own tokenizer limit in the first (prepare) pass of ingestion, before any collection is touched or point written (and again inside the embed call): a text it would cut raises an error naming the setting to lower, so a passage's end is never silently dropped and a failing document never leaves a half-built index. The loader refuses a `local` setup that does not set `max_tokens`.
- Without it: a passage would no longer be one whole thought that can be quoted and cited as a unit, and ids built from positions in a merged text would change whenever the merge changed.
- Where: `src/ingest/chunk.py` (`chunk_document`, `split_to_cap`), `src/ingest/parse.py` (`_paragraph_breaks`), `src/embeddings.py` (`check_passages_fit`, `_check_fits_local_model`), `src/ingest/pipeline.py` (`ingest_corpus`), `src/config.py` (`_embedding`), `src/store.py` (`chunk_id_to_point_id`).

**2. Two searches, fused, then reranked.**
- Choice: every search runs a dense (meaning) leg and a BM25 (exact words) leg of `search_top_k` candidates each, fused by Qdrant with Reciprocal Rank Fusion, then a reranker cuts the list to `top_n`.
- Without it: a question that depends on an exact term (a function name, an id) would rely on meaning alone, and a question phrased differently from the text would rely on words alone; and the ranking among candidates would be whatever fusion produced.
- Where: `src/retrieval/search.py` (`hybrid_search`), `src/retrieval/rerank.py` (`rerank`), `src/retrieval/__init__.py` (`retrieve`).

**3. A reranker failure is visible, not silent.**
- Choice: if the reranker raises, the first `top_n` fused candidates are returned, each stamped `rerank_degraded: True`, the failure is logged at ERROR with its traceback, and the flag reaches: the turn's `meta` event and service result, `ask.py` and `search.py` output, the evaluation record of both a full and a retrieval-only run, and the report (a `rerank degraded x/y` count in every report, and a WARNING line when it is not zero). It does not reach the model or the answer text. Provider `none` is a chosen setting and is not flagged.
- Without it: a broken reranker would look like a working one, and the answers would be quietly worse with nothing to say why.
- Where: `src/retrieval/rerank.py` (`rerank`, `rerank_degraded`), `src/answer/state.py` (`TurnState.run_search`), `scripts/search.py` (`DEGRADED_LINE`), `scripts/ask.py`, `src/evaluation/runner.py` (`rerank_degraded` in the run record), `src/evaluation/report.py` (`summarize`, `format_report`).

**4. Follow-up questions are rewritten, checked, and fall back to the raw turn.**
- Choice: a first turn is searched as typed, with no model call. A follow-up is rewritten by a cheap model into one standalone query; the conversation is flattened into a single user message so the model rewrites instead of answering. The rewrite is rejected if it is empty, opens like an answer or refusal, is too long, or is a heading followed by a list; then the user's raw last message is used and `condensed` is `False`. The answering model always sees the real history and the raw question.
- Without it: a question such as "Why does it happen?" would be searched with no topic, and a rewrite that turned into an answer would be searched as if it were a query.
- Where: `src/answer/condense.py` (`condense_query`, `_flatten_transcript`, `_looks_like_answer`), used in `src/answer/loop.py` (`run_conversation_stream`).

**5. `search` takes no query argument.**
- Choice: the model chooses where to search (`document_ids`, `section`) but not what to search for; the query is always the user's latest question, rewritten to stand alone if it was a follow-up.
- Without it: the model could search for its own paraphrase and cite passages that answer a different question than the one asked, and results could not be shared across repeated calls in a turn.
- Where: `src/answer/tools.py` (`TOOLS`, the `search` schema), `src/answer/state.py` (`TurnState.query`, `TurnState.run_search`).

**6. Arguments are forgiving; unknown arguments are rejected before the tool runs.**
- Choice: a single string where a list is expected is read as a one-item list; an empty list, object or blank string means "not given"; filters sent as JSON text are parsed; a requested field that is always included (`doc_id` in `fields`) is accepted and dropped. An argument name the tool's schema does not declare is refused before anything runs, with a message telling the model the valid names. The allowed names are taken from each tool's own schema, not from a second list.
- Without it: a harmless formatting slip would cost a round, and a dropped, unrecognised argument would run a wider question than the one asked while the step still showed success.
- Where: `src/answer/tools.py` (`_str_list`, `_filters`, `unknown_args`, `ALLOWED_ARGS`, `execute_tool_call`), `src/matching.py` (`not_given`, one rule shared with `src/catalog.py`'s `_normalize_filters`).
<!-- MEASURED RESULT: owner decides whether to cite the production figure here -->

**7. A tool that finds nothing is a step that ran and found nothing.**
- Choice: when the model asks for a section the document does not have, the step is recorded as having run: `ok` is true, `read_section` returns `matched: false` and no passages, and `search` with a `section` returns zero results, in both cases with a note that lists the document's real headings. The model sees an ordinary result, not an error; the trace shows an empty step.
- Without it: the step would be recorded as a failed call, or the code would quietly search the whole document instead, and the trace would hide that the requested section was empty.
- Where: `src/answer/tools.py` (`_tool_read_section`, `_tool_search`, `_sections_note`), `src/retrieval/navigate.py` (`get_section` returns `None` for no such heading), and the tests in `tests/test_integration.py`.

**8. Two kinds of error, kept apart.**
- Choice: a mistake in the model's arguments (unknown argument, unknown document id, bad passage number, bad filter) goes back to the model as an `is_error` tool result and is recorded `ok=False` with a `failure_kind`, so it can correct itself. A failure of the infrastructure (Qdrant, an embedding call) is not caught in the tools and propagates to the caller.
- Without it: either the model would be shown errors it cannot fix, or an outage would be turned into an answer written without the sources.
- Where: `src/answer/tools.py` (`ToolArgError`, `execute_tool_call`), `src/answer/loop.py` (`run_conversation_stream`, the `is_error` result).

**9. One citation numbering per turn.**
- Choice: every passage shown by any passage tool gets the next number once, deduplicated by `chunk_id`; the "Sources Used" list is that registry in order, written by the program, and appended only when the answer cites at least one number that was shown (a bracketed year such as `[2023]` is not a citation). The model's own sources list is stripped only when a sources or references heading is followed, to the end of the text, by nothing but list entries; a lone "Sources" line with ordinary paragraphs after it is answer text and stays, and an indented line after an entry (a wrapped URL) belongs to that entry. The evaluation separates the model's text from the program's list with `split_appended_sources`, which cuts only the exact block the program appended, so a model paragraph that starts with "Sources Used:" is judged like the rest of the answer.
- Without it: `[2]` in the answer could point at a different passage than entry 2 in the list, and a passage seen twice could carry two numbers.
- Where: `src/answer/state.py` (`CitationRegistry`, `passage_view`), `src/answer/prompt.py` (`cited_numbers`, `format_sources_list`, `split_appended_sources`, `strip_sources_section`), `src/answer/loop.py` (the end of `run_conversation_stream`).

**10. Page numbers come only from a passage's own labels, never guessed.**
- Choice: only PDF passages carry page fields, taken from the file's page positions (and its printed page labels when they differ). A page appears in a tool result and in the sources list only when the passage has one, and the note that explains pages is added to a tool result only when some passage carries a page.
- Without it: a Markdown passage could be shown with a made-up page, and the prompt would talk about pages in a document set that has none.
- Where: `src/ingest/parse.py` (`PageSpan`, `_span`), `src/ingest/chunk.py` (`chunk_document`), `src/answer/prompt.py` (`page_label`), `src/answer/state.py` (`passage_view`), `src/answer/tools.py` (`_with_page_note`).

**11. The round cap ends with one last call, tools off; an answer is never blank.**
- Choice: if round eight still asks for tools, those calls are not run. One more call is made with tools switched off (`tools_enabled=False`) and a notice that the answer may be incomplete. The chat-completions connector declares no tools at all on that call, because Ollama ignores `tool_choice: "none"`; if a reply still carries tool calls, the loop never runs them and uses the reply's text; the turn's status is `round_cap` and `round_cap_reached` is true. Whenever the final reply has no text (an empty reply that ended normally, the token limit reached before any text, a refusal, a reply that was only a sources list), the answer is a fixed sentence naming the stop reason and the status is `no_answer` (`refused` for a refusal); a refusal that did carry text keeps the text and the status `refused`. The status and the boolean `round_cap_reached` reach the service result, the `ask.py` status line, the evaluation record and the report; the report's "reached the round cap" count uses the boolean, because the status of a capped turn can be `no_answer`.
- Without it: the last reply would usually be tool calls with no text, so the user would get a blank answer reported as `ok`, and everything already read would be thrown away; or half a process would be run.
- Where: `src/answer/loop.py` (`MAX_TOOL_ROUNDS`, `ROUND_CAP_NOTICE`, `NO_ANSWER_TEXT`, `REFUSED_TEXT`, `run_conversation_stream`), `scripts/ask.py`, `src/evaluation/report.py`.

**12. Document-list lookups answer count and list questions that passage search cannot.**
- Choice: five exact lookups over the `[[documents]]` list (count, list, distinct values, one record, describe). Every result starts with a one-sentence `summary` that states its number and its domain ("2 of 6 documents"); `list_documents` always reports the full match count apart from how many it returned; a filter slot the code does not know is an error, not ignored; a zero count is a normal result.
- Without it: "how many documents are from 2024?" would have to be guessed from whichever passages search returned, which says nothing about the list.
- Where: `src/catalog.py` (`count`, `list_documents`, `distinct_values`, `get_record`, `describe`, `build_catalog`), `src/answer/tools.py` (the `catalog_*` entries of `TOOLS`, `tool_result_content`).

**13. The model can read inside one document.**
- Choice: three tools read by structure, not by similarity: `list_sections` (a document's headings), `read_section` (one section in order, capped at 12,000 characters with `next_start` to continue) and `read_around` (the passages next to one already shown). They read through Qdrant's scroll, never a vector search, and a heading matches only exactly (case and spacing ignored, through `normalize_heading` in `src/matching.py`).
- Without it: a question about "the section on X in document Y" could only be answered by whichever passages a similarity search happened to return, and the neighbours of a found passage could not be read.
- Where: `src/retrieval/navigate.py` (`get_document_chunks`, `get_neighbors`, `list_sections`, `get_section`), `src/answer/tools.py` (`_tool_list_sections`, `_tool_read_section`, `_tool_read_around`).

**14. Evaluation: scores with denominators, decline cases, multi-step questions.**
- Choice: every score prints as `passed/total`, where the total counts only the entries the score applies to; there is no bare percentage. The demo set includes questions the documents do not cover (the right result is a decline, judged `declined`), questions that need more than one tool call (`min_tool_calls`, which counts distinct successful calls) and document-list questions (`expect_tools`). A judge labels each reply answered, declined or partial; a second judge call checks correctness against a reference answer. A turn that ended with status `no_answer` or `refused` has no reply: it is not sent to the judge, is recorded with a reason, passes no score (not as a decline either) and stays in every denominator. Every number is computed from a saved run file.
- Without it: a score such as "90%" would hide that it rests on a handful of questions, and a system that never declines, or never needs a second tool call, would look as good as one that does.
- Where: `src/evaluation/report.py` (`_frac`, `summarize`, `format_report`), `src/evaluation/runner.py` (`load_eval_set`, `score_entry`, `distinct_successful_calls`, `KINDS`, `run`), `src/evaluation/judge.py` (`judge_terminal`, `judge_correctness`), `corpora/demo/eval_set.json`.
<!-- MEASURED RESULT: owner decides whether to cite the production figure here -->

**15. Each connector builds its client in one place.**
- Choice: `get_client()` in `src/llm/anthropic_model.py` is the only code that builds the Anthropic client, and a lint rule (ruff `TID251`) bans building it anywhere else; `src/llm/openai_compat_model.py` builds its own client in its own `get_client()`. Per-model request options for Claude (for example a model that rejects `temperature`) are data in `models.json`.
- Without it: timeouts, retries and key handling would be set in several files, and a test would have to replace the client in each.
- Where: `src/llm/anthropic_model.py` (`get_client`), `src/llm/openai_compat_model.py` (`get_client`), `pyproject.toml` (`[tool.ruff.lint.flake8-tidy-imports.banned-api]`), `src/llm/model_params.py` (`request_kwargs`), `src/llm/models.json`.

**16. The loop speaks one neutral message format; a connector per model family translates.**
- Choice: the answer loop, the rewriter and the judge build `Message` and `ToolSpec` values and read `ModelReply`; they call `ChatModel.complete`. What only one provider needs sent back unchanged (Claude's thinking blocks, for one) rides in `Message.provider_state`, which the loop never opens. The setup file's `provider` picks the connector through `get_model`.
- Without it: provider wire formats (tool-call shapes, stop reasons, history rules) would run through the loop, and trying another model would mean editing the loop.
- Where: `src/llm/types.py` (`ToolSpec`, `ToolCall`, `Message`, `ModelReply`), `src/llm/base.py` (`ChatModel`), `src/llm/registry.py` (`PROVIDERS`, `get_model`), `src/answer/loop.py` (`run_conversation_stream`), `src/answer/condense.py`, `src/evaluation/judge.py`.

## What is deliberately not here

A web server or user interface, sign-in and user roles, redaction of internal documents, spoken or avatar answers, highlighting the sentence that backs a claim, nested chapter-and-section paths for books, author-spelling handling and co-author lookups, aliases for document-list values, a search-then-answer path without tools, file attachments, figures and tables, hosting configuration, cost tracking, a batch mode for the model API, heavyweight PDF parsers, staging and promotion of document sets, and per-document hide flags.

## Differences from the system this came from

- PDFs are parsed with `pypdf`, page by page, not with a dedicated scholarly-PDF parser.
- Qdrant can be a plain folder on disk (local mode) as well as a server.
- A free option exists for every paid piece: `embedding.provider = "local"` and `rerank.provider = "local"` run small open models on your machine, and the answer model, rewriter and judge can be a local model through Ollama.
- The model is a setup-file choice, one connector per model family; the original system called one provider.
- The document list comes from the `[[documents]]` blocks of the setup file, not a separate registry database.
- Evaluation runs in-process (it calls the answer function directly) and judge calls are synchronous; it does not call a deployed website.
- After the "search first" notice (a reply that cites `[n]` although no tool ran this turn is sent back once), the model is asked to search, not forced to; the second reply is accepted whatever it does.
- Section listings from `list_sections` carry no citation number, because a listing is not a passage.
- A reply with no text is never returned blank: it becomes a fixed sentence with status `no_answer` or `refused`. The original system had the same gap and returned an empty answer with status `ok`.
- The "Sources Used" list is appended only when the answer cites a shown passage. The original appended it whenever any passage had been shown, so a declined answer still ended with a list of sources.
- Headings in PDFs come only from the PDF's outline.

## Known limits

- **Tables and reference lists in PDFs.** Tables are read as lines of text, not as tables. On the demo set this shows as fragments: of 1,829 passages, 89 are under 8 tokens (for example `Key words`, `CODEN: NSPUE2`, one cell of a table). The other end is the reference lists: because one paragraph is one passage and a reference list has no blank lines the parser can use, such a stretch is one very long paragraph. The splitter cuts any paragraph over the demo's cap of 350 tokens into pieces on token boundaries, which can fall in mid-sentence or mid-reference: 39 demo paragraphs became 80 pieces, and no passage is longer than 350 tokens (56 are over 300). Passage texts that appear more than once, counted as identical text across all 1,829 passages of the six documents: 48 texts, 116 extra copies in all. Mostly the repeated header row of the Generative AI Profile's action tables (`Action ID Suggested Action GAI Risks`, 48 times), `Continued on next page` (7) and repeated title lines. No merge step exists, by design (see decision 1). A page-of-total marker such as `iv/77` or `12/64` that is a block of its own mid-page is dropped only when the same total (`/77`) stands alone as a block on at least three different pages, as a running marker does; a fraction such as `24/7` or `3/4` in a table does not repeat that way and is kept; a lone number or roman numeral (`12`, `iv`) is dropped only as the first or last line of a page, so one-word paragraphs elsewhere (`2023`, `civil`) are kept, and a real one-word paragraph that looks like a page number at the very top or bottom of a page is lost. Other fragments are kept.
- **Headings only from the PDF outline.** A PDF with no outline puts everything under one section named `Body`; headings are never guessed from the text. Some PDFs also have `Body` passages before their first outline heading.
- **Local Qdrant allows one client at a time.** A second process (or a second client in the same one) opening the same folder fails. Stop one script before starting another, or use a Qdrant server.
- **Changing `embedding.max_tokens` shifts passage ids.** The splitter cuts at that size, so a different value (or an index built by older code that cut differently) gives different `_p{n}` pieces and ids. Ingest again with `--rebuild`; without it the old passages stay beside the new ones.
- **Editing a document needs `--rebuild`.** Ingesting again overwrites passages with the same ids, but if an edited document now has fewer passages, the old extra ones stay in the collection.
- **The answer loop is not token-streamed.** The loop yields each tool step as it finishes, then the whole answer at once.
- **A heading must match exactly.** `read_section` and the `section` filter match a heading ignoring case and spacing, nothing looser; a near miss returns the real headings instead of guessing.
- **Retrieval misses exist.** On the demo set the search-only run finds the expected passage in 13 of 17 questions (see above). The answer loop and judge have not been run on the demo in this repo's saved output.

## Reading order

1. `corpora/demo/corpus.toml`: the whole setup of a document set, with a comment on every setting. Read the comments first; they are the manual.
2. `src/config.py`: turns the file into frozen dataclasses. Look for how every error names the file and the field, how unknown settings are refused, how keys are kept out of the file, and how `max_tokens` is required for a local embedding model.
   `src/matching.py`: the two tiny rules (what counts as "argument not given", how a heading is compared) that the tools, the document list and the section readers share.
3. `src/ingest/parse.py`: one file into sections of paragraphs, each with its page. Look for the outline-based headings, the running-header stripping and where a PDF paragraph is joined across a page break.
4. `src/ingest/chunk.py`: paragraph to passage and the passage ids. Look for how page keys are written only when the source has pages.
5. `src/embeddings.py`: dense and BM25 vectors. Look for `query_embed` versus `embed` and the dimension check.
6. `src/store.py`: the Qdrant client, the collection layout (named `dense` and `bm25` vectors) and the uuid5 point ids.
7. `src/ingest/pipeline.py`: parse and check everything first, then embed and write; look for the `finally` that closes the local client.
8. `src/retrieval/search.py`: one `query_points` call with two prefetch legs and RRF fusion. Then `src/retrieval/rerank.py`: look for the degraded fallback and `rerank_degraded`. Then `src/retrieval/__init__.py`, `src/retrieval/qdrant_retry.py` and `src/retrieval/navigate.py`.
9. `src/catalog.py`: the document-list lookups. Look for `summary` leading every result, `n` against `n_domain`, and errors that tell the model how to fix the call.
10. `src/answer/prompt.py`: the system prompt (each grounding rule), `page_label` and the Sources Used list.
11. `src/answer/state.py`: the citation registry, the passage as the model sees it and the per-turn memoised search.
12. `src/answer/tools.py`: the nine tool schemas, argument handling, the two error planes and found-nothing results. The longest file; read `execute_tool_call` first, then the handlers.
13. `src/answer/condense.py`: follow-up rewriting and its checks.
14. `src/answer/loop.py`: the round loop, the search-first notice and the round cap. The heart of the repo.
15. `src/answer/service.py`: one turn as a function call, and the shared Qdrant client (`default_qdrant_client`).
16. `src/llm/types.py`, `src/llm/base.py`, `src/llm/registry.py`: the neutral message format, the `ChatModel` interface and the provider list. Then `src/llm/anthropic_model.py` and `src/llm/openai_compat_model.py`, the two connectors (look at how each translates tool calls and stop reasons), and `src/llm/model_params.py` with `src/llm/models.json` (Claude's per-model request options).
17. `src/evaluation/runner.py`: the eval set loader, scoring per entry, the run file. Then `judge.py` and `report.py`.
18. `scripts/ingest.py`, `search.py`, `ask.py`, `run_eval.py`: thin command-line wrappers.
19. Tests worth reading: `tests/test_integration.py` (the real modules together, no hosted service), `tests/answer/test_loop.py` (the loop's rules one by one), `tests/answer/answer_fakes.py` (the scripted model stand-in), `tests/ingest/test_ingest_parse.py` (what the parser does to a PDF), `tests/evaluation/test_eval_scoring.py` (how each score is decided).

## Repository layout

```text
corpora/demo/          corpus.toml, six documents, SOURCES.md, eval_set.json (the local index goes in .index/, not in git)
docs/demo-run/         real output of the search-only run, shown above
scripts/               ingest.py, search.py, ask.py, run_eval.py
src/config.py          setup-file loader
src/matching.py        two small rules shared by the tools and the document list (not_given, normalize_heading)
src/embeddings.py      dense and BM25 vectors
src/store.py           Qdrant client, collection, upserts
src/ingest/            parse.py, chunk.py, pipeline.py
src/retrieval/         search.py, rerank.py, qdrant_retry.py, navigate.py
src/catalog.py         document-list lookups
src/answer/            prompt.py, state.py, tools.py, loop.py, service.py, condense.py
src/llm/               types.py, base.py, registry.py, anthropic_model.py, openai_compat_model.py, model_params.py, models.json
src/evaluation/        runner.py, judge.py, report.py
tests/                 unit tests per folder, plus test_integration.py
runs/                  evaluation run files (kept out of git)
```

## Tests, lint, secrets scan

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
gitleaks detect --source . --no-banner     # whole git history
gitleaks dir --no-banner .                 # working tree
```

Tests use no keys and call no hosted service and no Ollama: `tests/conftest.py` removes the key variables, and every model, embedding and rerank call is a stand-in. One file is downloaded: tiktoken fetches its `cl100k_base` encoding the first time text is split on a machine and caches it (the chunker loads it on first use, never at import). Only the tests that chunk text need it, `tests/ingest/test_ingest_chunk.py`, `tests/ingest/test_ingest_pipeline.py` and `tests/test_integration.py`; the rest of the suite runs with no network at all. The file is not vendored.

## Demo documents and licence

The six documents in `corpora/demo/documents/` are public NIST publications and a NIST web page, unmodified except for light edits to the Markdown page. Where each came from, its checksum and the licence statement NIST publishes for it are in `corpora/demo/SOURCES.md`.

## License

<!-- LICENSE: owner decides -->
