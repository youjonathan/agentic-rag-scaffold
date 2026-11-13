# agentic-rag-scaffold

A document set is described by one `corpora/<name>/corpus.toml`, read by `src/config.py`. Nothing about a document set is hardcoded in `src/`. `README.md` explains the design and gives a reading order.

## Setup

- Python 3.12 venv at `.venv`: `uv venv --python 3.12 .venv`, then `uv pip install -r requirements-dev.txt --python .venv/bin/python`.
- Imports are `from src... import ...`; pytest puts the repo root and the three test helper folders on the path (`pythonpath` in `pyproject.toml`) and scripts add the repo root to `sys.path`.

## Scripts (run from the repo root; `--corpus` defaults to `$CORPUS_CONFIG`, else the demo)

- `scripts/ingest.py [--rebuild]`: parse, embed and index the documents. `--rebuild` is needed after editing a document or changing the embedding model or `dims`.
- `scripts/search.py "question"`: hybrid search plus rerank, no model call for an answer.
- `scripts/ask.py "question" [--history FILE] [--trace]`: the tool-calling answer loop. Needs `ANTHROPIC_API_KEY`.
- `scripts/run_eval.py run [--retrieval-only] [--only KIND_OR_ID ...]` and `scripts/run_eval.py report RUN.jsonl [RUN2.jsonl]`: the evaluation. A full run needs `ANTHROPIC_API_KEY`; `--retrieval-only` needs no key with the demo's local providers.

## The no-key run (demo corpus, local models, local Qdrant folder)

1. `.venv/bin/python scripts/ingest.py --corpus corpora/demo/corpus.toml --rebuild` (downloads two small open models on first use)
2. `.venv/bin/python scripts/search.py --corpus corpora/demo/corpus.toml "What four functions make up the AI RMF Core?"`
3. `.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml --retrieval-only`

Output of a real run is saved in `docs/demo-run/`. `ask.py` and a full `run_eval.py run` stop with a message naming `ANTHROPIC_API_KEY` when it is missing.

## Checks

- Tests: `.venv/bin/python -m pytest -q`
- Lint: `.venv/bin/python -m ruff check .`
- Secrets, whole git history: `gitleaks detect --source . --no-banner` (8.30.1 still accepts `detect`; `gitleaks git --no-banner .` is the current form).
- Secrets, working tree: `gitleaks dir --no-banner .`

## Keys

- Keys live in `.env` (gitignored). `.env.example` lists the names with empty values. Keys are read from the environment through `src.config.api_key`, never from a `corpus.toml`; a key-looking field there is refused.
- Tests never use real keys: `tests/conftest.py` removes the key variables and disables `load_dotenv` for every test, and all model, embedding and rerank calls in tests are mocks or fakes.
- Network in tests: no test calls a paid or hosted service. One download exists: tiktoken fetches its `cl100k_base` encoding file the first time text is split on a machine and caches it (`src/ingest/chunk.py` loads it on first use, not at import). Only the tests that chunk text need it: `tests/ingest/test_ingest_chunk.py`, `tests/ingest/test_ingest_pipeline.py` and `tests/test_integration.py`. The rest of the suite runs with no network.

## Rules

- One place builds the Anthropic client: `src/llm/claude_client.py`. Ruff rule TID251 bans the client classes everywhere else.
- `src/store.get_client` returns a plain Qdrant client, and makes the local folder only when ingestion passes `create=True`; a missing folder or collection on the query side raises `IndexNotFoundError` (the scripts print it as one line and exit 1). The query side (`src/answer/service.default_qdrant_client`, `scripts/search.py`) wraps a server client in `RetryingClient` once and never a local one. A local Qdrant folder allows one open client at a time, so code that opens one closes it (ingestion does).
- Every relative path in a `corpus.toml` is relative to that file's folder.
- A local embedding model sets `[embedding] max_tokens` itself (the loader refuses a local setup without it): the model cuts its input at its own limit in its own tokens, and the splitter counts tiktoken tokens. `src/embeddings.py` also refuses any text the local model would cut.
- `docs/demo-run/` files start with the exact command (every flag, `--out` included), the date and the commit.
- The local Qdrant index of the demo is `corpora/demo/.index/qdrant`; `.gitignore` covers it.
- Local commits only until the owner says otherwise.
