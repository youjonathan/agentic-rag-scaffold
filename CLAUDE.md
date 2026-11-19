# agentic-rag-scaffold

A document set is described by one `corpora/<name>/corpus.toml`, read by `src/agentic_rag/config.py`. Nothing about a document set is hardcoded in `src/`. `README.md` explains the design and gives a reading order.

## Setup

- Python 3.12 venv at `.venv`: `uv venv --python 3.12 .venv`, then `uv pip install -r requirements-dev.txt --python .venv/bin/python`.
- Imports are `from agentic_rag... import ...`; pytest puts `src` and the three test helper folders on the path (`pythonpath` in `pyproject.toml`) and scripts add `src` to `sys.path`.

## Scripts (run from the repo root; `--corpus` defaults to `$CORPUS_CONFIG`, else the demo)

- `scripts/ingest.py [--rebuild]`: parse, embed and index the documents. `--rebuild` is needed after editing a document or changing the embedding model or `dims`.
- `scripts/search.py "question"`: hybrid search plus rerank, no model call for an answer.
- `scripts/ask.py "question" [--history FILE] [--trace]`: the tool-calling answer loop. Needs the key of the provider each model role uses (none for the demo's Ollama setting, which needs a running Ollama server with `qwen3:8b` pulled).
- `scripts/run_eval.py run [--retrieval-only] [--only KIND_OR_ID ...]` and `scripts/run_eval.py report RUN.jsonl [RUN2.jsonl]`: the evaluation. A full run needs the same model access as `ask.py`; `--retrieval-only` calls no language model and needs no key with the demo's local providers.

## The free run (demo corpus, local embeddings and rerank, local Qdrant folder, Ollama for answers)

1. `ollama pull qwen3:8b`, with the Ollama server running (the demo's `[generation]`, `[condense]` and `[judge]` use it through `provider = "openai_compatible"`, `base_url = "http://localhost:11434/v1"`, `key_env = ""`).
2. `.venv/bin/python scripts/ingest.py --corpus corpora/demo/corpus.toml --rebuild` (downloads two small open models on first use)
3. `.venv/bin/python scripts/search.py --corpus corpora/demo/corpus.toml "What four functions make up the AI RMF Core?"`
4. `.venv/bin/python scripts/ask.py "What four functions make up the AI RMF Core?"`
5. `.venv/bin/python scripts/run_eval.py run --corpus corpora/demo/corpus.toml`

Steps 2 and 3, and `run_eval.py run --retrieval-only`, call no language model and work without Ollama. Output of the search-only run is saved in `docs/demo-run/`. `ask.py` and a full `run_eval.py run` stop with a one-line message naming a missing or refused key, an unreachable server, a wrong server address or a model that is not pulled or does not exist (both connectors) (in an evaluation run the first such error ends the whole run; other per-question errors are recorded and the run goes on).

## Run the free model on a cloud GPU (Modal)

- `deploy/modal_vllm.py` serves `Qwen/Qwen3-8B` with vLLM (pinned in the file) on one Modal GPU behind an OpenAI-compatible address; `corpora/demo/corpus.modal.toml` is the demo setup pointed at it (same documents, local embeddings and rerank, same index path; the document list is duplicated, so edit both files together). The GPU list is L4 (about $0.80 an hour), then A10, then L40S (about $1.95), whichever Modal has free (L4 and A10 often have none); cost accrues only while a container exists; it scales to zero after 5 idle minutes and never runs more than one container.
- Deploy: `modal deploy deploy/modal_vllm.py`. It scales to zero by itself; `modal app stop agentic-rag-qwen3` takes the app and its address offline until the next deploy. `modal` is in `requirements-dev.txt` only.
- The endpoint is public; `deploy/auth_middleware.py` (vLLM `--middleware`) answers 401 on every path without `Authorization: Bearer <MODAL_LLM_API_KEY>`, `/health` included (vLLM's own check covers only `/v1`). Any request, even a refused one, can wake a container (a cold start's cost; `max_containers=1` caps it). The key is kept in `.env` and in the Modal Secret `modal-llm-api-key`. `corpus.modal.toml` holds the endpoint URL (it contains the Modal workspace name).
- vLLM flags: `--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`. Thinking is switched off per request with `[<role>.request] chat_template_kwargs = { enable_thinking = false }`.

## Checks

- Tests: `.venv/bin/python -m pytest -q`
- Lint: `.venv/bin/python -m ruff check .`
- Secrets, whole git history: `gitleaks detect --source . --no-banner` (8.30.1 still accepts `detect`; `gitleaks git --no-banner .` is the current form).
- Secrets, working tree: `gitleaks dir --no-banner .`

## Keys

- Keys live in `.env` (gitignored). `.env.example` lists the names with empty values. Keys are read from the environment through `agentic_rag.config.api_key`, never from a `corpus.toml`; a key-looking field there is refused.
- Which keys a run needs depends on each role's provider: `anthropic` reads `ANTHROPIC_API_KEY`; `openai_compatible` reads `OPENAI_API_KEY` unless the role's `key_env` names another variable, and `key_env = ""` needs none (the demo's Ollama setting). `key_env` must be an uppercase variable name (`^[A-Z_][A-Z0-9_]*$`); anything else, a pasted key included, is refused at load and never printed. `OPENAI_API_KEY` is also read by `embedding.provider = "openai"`, `COHERE_API_KEY` by `rerank.provider = "cohere"`, `QDRANT_API_KEY` by a hosted Qdrant. The demo as shipped needs no key.
- Tests never use real keys: `tests/conftest.py` removes the key variables and disables `load_dotenv` for every test, and all model, embedding and rerank calls in tests are mocks or fakes. No test reaches Ollama or any hosted service.
- Network in tests: no test calls a paid or hosted service. One download exists: tiktoken fetches its `cl100k_base` encoding file the first time text is split on a machine and caches it (`src/agentic_rag/ingest/chunk.py` loads it on first use, not at import). Only the tests that chunk text need it: `tests/ingest/test_ingest_chunk.py`, `tests/ingest/test_ingest_pipeline.py` and `tests/test_integration.py`. The rest of the suite runs with no network.

## Rules

- One place builds the Anthropic client: `src/agentic_rag/llm/anthropic_model.py` (`get_client`). Ruff rule TID251 bans the client classes everywhere else. Each connector in `src/agentic_rag/llm/` builds its own SDK client in its own file.
- The answer loop, the rewriter and the judge use only the neutral types in `src/agentic_rag/llm/types.py` and the `ChatModel` interface in `src/agentic_rag/llm/base.py`; a provider's request format lives in its connector alone. A new connector is one file plus one line in `PROVIDERS` in `src/agentic_rag/llm/registry.py`.
- Each role table (`[generation]`, `[condense]`, `[judge]`) may have a `[<role>.request]` sub-table of request options that a connector sends as written (the chat-completions connector in `extra_body`, the Claude connector merged over `models.json`). The demo sets `reasoning_effort = "none"` there for condense and judge, because qwen3's thinking counts against `max_tokens`; `think = false` has no effect on Ollama's OpenAI-compatible endpoint. Request options belong to one provider: a role switched to `anthropic` drops its `.request` table, and the Claude connector turns an option the SDK rejects into a `ModelUnavailableError` naming it. A request table may not hold headers or transport settings (`extra_headers`, `extra_query`, `extra_body`, `timeout`, `api_key`, `base_url`) or a key-looking name (any spelling, nested tables included). `[judge]` has `max_tokens` (default 300).
- A call with `tools_enabled=False` sends no tools from the chat-completions connector (Ollama ignores `tool_choice: "none"`); the loop never runs a tool call that such a reply still carries.
- `src/agentic_rag/store.get_client` returns a plain Qdrant client, and makes the local folder only when ingestion passes `create=True`; a missing folder or collection on the query side raises `IndexNotFoundError` (the scripts print it as one line and exit 1). The query side (`src/agentic_rag/answer/service.default_qdrant_client`, `scripts/search.py`) wraps a server client in `RetryingClient` once and never a local one. A local Qdrant folder allows one open client at a time, so code that opens one closes it (ingestion does).
- Every relative path in a `corpus.toml` is relative to that file's folder.
- A local embedding model sets `[embedding] max_tokens` itself (the loader refuses a local setup without it): the model cuts its input at its own limit in its own tokens, and the splitter counts tiktoken tokens. `src/agentic_rag/embeddings.py` also refuses any text the local model would cut.
- `docs/demo-run/` files start with the exact command (every flag, `--out` included), the date and the commit.
- The local Qdrant index of the demo is `corpora/demo/.index/qdrant`; `.gitignore` covers it.
- Local commits only until the owner says otherwise.
