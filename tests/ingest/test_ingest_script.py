import importlib.util
import sys

import pytest

from agentic_rag.config import REPO_ROOT


@pytest.fixture
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("ingest_script", REPO_ROOT / "scripts" / "ingest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.calls = []
    monkeypatch.setattr(
        module, "ingest_corpus", lambda config, rebuild: module.calls.append((config.name, rebuild))
    )
    return module


def run(monkeypatch, script, *args):
    monkeypatch.setattr(sys, "argv", ["ingest.py", *args])
    script.main()


def test_local_providers_need_no_key_and_rebuild_is_passed_on(
    script, monkeypatch, tmp_corpus, tmp_path
):
    tmp_corpus()  # provider = "local"
    run(monkeypatch, script, "--corpus", str(tmp_path / "corpus.toml"), "--rebuild")
    assert script.calls == [("tiny", True)]


def test_the_openai_provider_requires_its_key(script, monkeypatch, tmp_corpus, tmp_path, capsys):
    tmp_corpus(toml=tmp_corpus.toml.replace('provider = "local"', 'provider = "openai"'))
    with pytest.raises(SystemExit):
        run(monkeypatch, script, "--corpus", str(tmp_path / "corpus.toml"))
    assert "OPENAI_API_KEY" in capsys.readouterr().out
    assert script.calls == []
