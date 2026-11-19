"""Shared fixtures. No test may make a paid call: keys are removed and `.env` is never read."""

import textwrap
from dataclasses import replace
from pathlib import Path

import pytest

from agentic_rag.config import (
    CondenseSettings,
    CorpusConfig,
    GenerationSettings,
    JudgeSettings,
    load_corpus,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

_KEY_NAMES = (
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "COHERE_API_KEY", "QDRANT_API_KEY",
    "GEMINI_API_KEY", "GROQ_API_KEY", "MODAL_LLM_API_KEY",
)


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Every test starts with no key in the environment and with `load_dotenv` disabled, so a
    developer's real `.env` can never reach a test. A test that needs a key sets a fake one."""
    for name in (*_KEY_NAMES, "CORPUS_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("agentic_rag.config.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)


@pytest.fixture
def demo_config() -> CorpusConfig:
    """The shipped demo corpus, loaded from `corpora/demo/corpus.toml`."""
    return load_corpus(REPO_ROOT / "corpora" / "demo" / "corpus.toml")


@pytest.fixture
def claude_config(demo_config) -> CorpusConfig:
    """The demo corpus with all three model roles on Claude (the production-style setting the
    demo file shows in comments). The demo as shipped uses a local model and needs no key; tests
    of Claude's key derivation and model names use this."""
    return replace(
        demo_config,
        generation=GenerationSettings(model="claude-sonnet-5-5", temperature=0.2, max_tokens=4096),
        condense=CondenseSettings(model="claude-haiku-5-5", max_tokens=200),
        judge=JudgeSettings(model="claude-sonnet-5-5"),
    )


_TINY_TOML = """\
name = "tiny"
description = "a tiny test corpus"
assistant_name = "the test assistant"

[qdrant]
path = ".index"

[embedding]
provider = "local"
model = "test-model"
dims = 8
max_tokens = 400

[rerank]
provider = "none"

[generation]
model = "test-generation-model"

[condense]
model = "test-condense-model"

[[documents]]
id = "tiny-doc"
file = "tiny.md"
title = "Tiny"
"""

_TINY_DOC = """\
# Tiny

First paragraph of the tiny document.

Second paragraph of the tiny document.
"""


@pytest.fixture
def tmp_corpus(tmp_path):
    """Factory: `tmp_corpus()` writes a one-document corpus into `tmp_path` and returns its
    loaded config. `tmp_corpus(toml=...)` replaces the setup file text, `tmp_corpus(files=...)`
    the document files (name -> text) written under `documents/`."""

    def make(toml: str = _TINY_TOML, files: dict[str, str] | None = None) -> CorpusConfig:
        documents = tmp_path / "documents"
        documents.mkdir(exist_ok=True)
        for name, text in (files or {"tiny.md": _TINY_DOC}).items():
            (documents / name).write_text(text, encoding="utf-8")
        setup = tmp_path / "corpus.toml"
        setup.write_text(textwrap.dedent(toml), encoding="utf-8")
        return load_corpus(setup)

    make.toml = _TINY_TOML  # tests edit this text to make one field wrong at a time
    return make
