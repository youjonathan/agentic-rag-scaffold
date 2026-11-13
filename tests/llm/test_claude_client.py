import re
from pathlib import Path

import pytest

from src.llm import claude_client

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fresh_cache():
    claude_client.get_client.cache_clear()
    yield
    claude_client.get_client.cache_clear()


def test_missing_key_is_a_clear_error_and_is_not_cached(monkeypatch):
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        claude_client.get_client()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert claude_client.get_client() is not None


def test_client_is_built_once(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert claude_client.get_client() is claude_client.get_client()


# Class names are spelled from pieces so this file itself does not match its own scan.
_BUILDERS = "|".join(prefix + name for prefix, name in [("", "Anthropic"), ("Async", "Anthropic"), ("", "Client")])
_CONSTRUCTION = re.compile(rf"\b(?:{_BUILDERS})\s*\(|from anthropic import[^\n]*\b(?:{_BUILDERS})\b")


def test_no_other_file_builds_an_anthropic_client():
    offenders = []
    for folder in ("src", "scripts", "tests"):
        for path in (REPO_ROOT / folder).rglob("*.py"):
            if path.name in ("claude_client.py", "test_claude_client.py"):
                continue
            if _CONSTRUCTION.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
