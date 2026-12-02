# agentic-rag-scaffold

A scaffold for agentic RAG: hybrid search over your documents, a model that picks its own search steps and cites sources, and built-in evaluation.

It runs end to end with no API keys.

**RAG** (retrieval-augmented generation): before the model answers, the program finds the relevant passages in your documents and hands them over, so the answer rests on your documents rather than on the model's memory. **Agentic**: instead of running one fixed search, the model gets a set of tools (search, read a section, look up the document list) and decides each round which one to use next.

Two aims shape it. The model is chosen in the setup file, through one connector per model family. And every paid piece has a free option, so the demo runs with no keys at all.

The design comes from my own work and experience building RAG systems.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/) (used to make the virtual environment).
- For the free demo: [Ollama](https://ollama.com) with the `qwen3:8b` model (several GB), plus about 150 MB of small embedding and rerank models, downloaded on first use. `ingest.py` and `search.py` need only Python.
- For paid models: the API key of each provider you choose (see Configuration).

## Quickstart (free, no keys)

Embeddings, rerank and the Qdrant index run on your machine. The answer model, question rewriter and judge are `qwen3:8b` served by Ollama.

Make sure the Ollama server is running (the desktop app starts it; otherwise `ollama serve`), then:

```bash
ollama pull qwen3:8b

uv venv --python 3.12 .venv
uv pip install -r requirements-dev.txt --python .venv/bin/python

.venv/bin/python scripts/ingest.py --corpus corpora/demo/corpus.toml --rebuild
.venv/bin/python scripts/search.py --corpus corpora/demo/corpus.toml "What four functions make up the AI RMF Core?"
.venv/bin/python scripts/ask.py "What four functions make up the AI RMF Core?"
.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml
```

`ingest.py` and `search.py` call no language model, so they work without Ollama. `ask.py` and a full `run_eval.py run` need Ollama running with `qwen3:8b` pulled, and stop with a one-line message if it is not. Saved output of these commands is in `docs/demo-run/`; each file starts with its exact command, date and git commit.

## How it works

The running example is a question from the demo set: **"What four functions make up the AI RMF Core?"** The demo documents are five NIST publications and one NIST web page on AI risk management.

1. **Ingest.** `scripts/ingest.py` reads each file (PDF page by page, Markdown by its headings) and makes one passage per paragraph. A passage remembers its document, section and, for a PDF, its page. The answer to the example sits in one paragraph of the AI RMF 1.0 PDF.
2. **Index twice.** Each passage gets a dense vector (its meaning, as numbers) and a BM25 vector (its exact words, weighted so rare words count more). Both go into one Qdrant collection.
3. **Hybrid search and rerank.** The question is searched both ways; Qdrant merges the two ranked lists with Reciprocal Rank Fusion; a reranker model re-scores the candidates against the question and keeps the best ten.
4. **Tool-calling loop.** `scripts/ask.py` gives the model the question and nine tools: `search`, five document-list lookups (count, list, distinct values, one record, describe), and three that read inside one document (`list_sections`, `read_section`, `read_around`). The loop runs each call, feeds the result back and asks again, up to eight rounds, then makes one last call with tools off. A follow-up question is first rewritten into one that stands alone.
5. **Cited answer.** Each passage shown to the model gets a number once. The answer cites `[1]`, `[2]`; the program, not the model, appends a "Sources Used" list with the same numbering. If the documents do not cover the question, the model declines.

```text
documents -> passages -> dense + BM25 vectors -> Qdrant        (ingest, once)

question -> [rewrite if follow-up]
         -> loop, up to 8 rounds: model picks search | read inside a document | document-list lookup
              search = dense + BM25 -> fuse (RRF) -> rerank
         -> answer with [n] citations + Sources Used list

eval_set.json -> every question through the loop -> judge -> report (passed/total)
```

## Project layout

```text
src/agentic_rag/   the package
  config.py          corpus.toml loader        embeddings.py   dense and BM25 vectors
  store.py           Qdrant client             catalog.py      document-list lookups
  matching.py        small rules shared by tools and catalog
  ingest/            parse, chunk, pipeline
  retrieval/         hybrid search, rerank, reading inside a document
  answer/            prompt, tools, citation state, the loop, follow-up rewrite
  llm/               neutral message types and one connector per model family
  evaluation/        runner, judge, report
scripts/           ingest.py, search.py, ask.py, run_eval.py
corpora/demo/      corpus.toml, corpus.modal.toml, six documents, eval_set.json
deploy/            optional Modal GPU server for the free model
runs/              raw evaluation outputs (.jsonl)
docs/              demo-run/ (saved terminal output), design-decisions.md
tests/             pytest suite, all mocked
```

Where to start reading: `corpora/demo/corpus.toml` (every setting is commented), `src/agentic_rag/config.py`, `src/agentic_rag/answer/loop.py` (the round loop), `src/agentic_rag/answer/tools.py`, `src/agentic_rag/llm/base.py` with `registry.py`, and `src/agentic_rag/evaluation/report.py`.

## Configuration

One `corpora/<name>/corpus.toml` describes a document set; nothing about a document set is hardcoded in `src/`. Three language-model roles are each set with a `provider`, a `model` and, optionally, `base_url` and `key_env`: `[generation]` (the answer loop), `[condense]` (the follow-up rewriter) and `[judge]` (the evaluation). Changing a model is a change to that table; no code changes.

| Provider | Covers | Key read from |
|---|---|---|
| `anthropic` | Claude | `ANTHROPIC_API_KEY` |
| `openai_compatible` | OpenAI, Gemini, Groq, Together, local models through Ollama | `OPENAI_API_KEY`, or the variable named by `key_env`; `key_env = ""` needs none |

Other keys: `OPENAI_API_KEY` for `embedding.provider = "openai"`, `COHERE_API_KEY` for `rerank.provider = "cohere"`, `QDRANT_API_KEY` for a hosted Qdrant. Keys go in `.env` (copy `.env.example`), never in `corpus.toml`, which refuses a key-looking field. The demo as shipped needs none. Free and paid options sit side by side in the demo's `corpus.toml`, the paid setting as a comment.

**Your own documents.** Copy `corpora/demo/` to `corpora/<name>/` without its `.index/` folder, replace the files in `documents/`, drop `SOURCES.md`, edit `corpus.toml` (set `name`, which is also the Qdrant collection name; one `[[documents]]` table per file; supported types `.pdf`, `.md`, `.txt`; a local embedding model needs `[embedding] max_tokens`), write your own `eval_set.json`, then run `scripts/ingest.py --corpus corpora/<name>/corpus.toml --rebuild`. Relative paths are relative to the `corpus.toml`; a misspelled setting is an error that names the field.

**Optional GPU.** A machine too small for `qwen3:8b` can rent a GPU: `deploy/modal_vllm.py` serves `Qwen/Qwen3-8B` with vLLM on [Modal](https://modal.com) behind an OpenAI-compatible address (`modal deploy deploy/modal_vllm.py`), and `corpora/demo/corpus.modal.toml` points the demo at it. It needs a key, requires it on every path, and scales to zero after 5 idle minutes; `modal app stop agentic-rag-qwen3` takes it offline.

## Evaluation

`scripts/run_eval.py run` asks every question in `eval_set.json` (25 in the demo: single-passage, multi-step, document-list, follow-up and not-covered), saves a run file, and judges each answer. `report` prints every score as `passed/total`, counting only the entries the score applies to; there is no bare percentage. `--retrieval-only` skips the model and checks only whether search found the expected document and passage.

Saved results (`docs/demo-run/`, "Overall" lines, as saved). The demo index holds 1829 passages (`ingest.txt`).

| Score | Retrieval only | Free full run, `qwen3:8b` on Ollama | Free full run, `Qwen3-8B` on Modal GPU |
|---|---|---|---|
| Date, commit | 2026-11-13, `46bed22` | 2026-11-16, `82dd524` | 2026-11-17, `eb9e26b` |
| Retrieved a source from an expected document | 17/17 | 4/17 | 4/17 |
| Retrieved an expected passage | 13/17 | 3/17 | 3/17 |
| Cited the right passage | - | 2/17 | 3/17 |
| Answered when answerable | - | 7/21 | 10/21 |
| Correct | - | 3/21 | 7/21 |
| Declined when not covered | - | 4/4 | 4/4 |
| Used an expected tool when one was expected | - | 6/9 | 7/9 |
| Needed 2+ distinct successful tool calls and made them | - | 3/5 | 3/5 |

The small free model scores low on answers. Search itself finds the expected document 17/17 times, but the 8B model often answers or declines after one tool call without searching. In the `qwen3:8b` run, many misses came from the model asking the document-list tool for `doc_id`, being refused, and stopping; that request has been accepted since commit `5f9efef`, and the run predates it. The four passage misses in the retrieval-only run were not tuned away. The free demo shows every piece runs end to end, not the best answer quality the design can give; switch a role to a larger model for that.

## Testing

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
gitleaks detect --source . --no-banner     # whole git history
gitleaks dir --no-banner .                 # working tree
```

Tests use no keys and call no hosted service or Ollama: every model, embedding and rerank call is a stand-in. The one download is tiktoken's `cl100k_base` encoding, fetched on first use by the tests that chunk text.

## Design decisions

Sixteen decisions, each with the choice, what goes wrong without it and where it lives, are in [docs/design-decisions.md](docs/design-decisions.md). Among them: one paragraph is one passage, hybrid search then rerank, `search` takes no query argument so the model cannot search for a paraphrase, a failed reranker is flagged and never silent, one citation numbering per turn, and every score printed with its denominator. The same file lists what is deliberately not here (no web server or user interface, sign-in, or file attachments) and the known limits (PDF tables read as text lines, PDF headings only from the outline, local Qdrant allows one open client, editing a document needs `--rebuild`).

## Contributing and questions

Questions and bug reports go in the repository's issue tracker. Before proposing a change, run the three checks under Testing; the suite must pass and `ruff` and `gitleaks` must be clean.

## Demo documents and licence note

The six documents in `corpora/demo/documents/` are public NIST publications and a NIST web page, unmodified except for light edits to the Markdown page. Where each came from, its checksum and the licence statement NIST publishes for it are in `corpora/demo/SOURCES.md`.

## License

MIT. See `LICENSE`.
