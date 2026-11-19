"""The search-only CLI: output format and the visible degraded line (no network)."""

import importlib.util
from pathlib import Path

import pytest

from agentic_rag.retrieval.qdrant_retry import RetryingClient

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "search.py"


@pytest.fixture
def cli():
    spec = importlib.util.spec_from_file_location("search_cli", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _passage(**extra):
    return {
        "document_id": "doc",
        "title": "A Title",
        "section": "Intro",
        "chunk_text": "x" * 300,
        "rrf_score": 0.25,
        **extra,
    }


def _run(cli, monkeypatch, config, passages, argv=("question",)):
    monkeypatch.setattr(cli, "load_corpus", lambda path: config)
    monkeypatch.setattr(cli, "get_client", lambda settings: "client")
    monkeypatch.setattr(cli, "require_collection", lambda client, collection: None)
    monkeypatch.setattr(cli, "retrieve", lambda client, query, cfg, **filters: passages)
    return cli.main(["--corpus", "unused.toml", *argv])


def test_prints_rank_score_title_section_and_first_200_characters(cli, monkeypatch, config, capsys):
    assert _run(cli, monkeypatch, config, [_passage()]) == 0
    out = capsys.readouterr().out
    assert "1. score=0.2500  A Title  | Intro\n" in out
    assert "   " + "x" * 200 + "\n" in out and "x" * 201 not in out
    assert "RERANK DEGRADED" not in out
    assert "p. " not in out


def test_page_label_only_when_the_passage_has_pages(cli, monkeypatch, config, capsys):
    passages = [
        _passage(pdf_page_start=4, pdf_page_end=5),
        _passage(pdf_page_start=7, pdf_page_end=7, printed_page_start="iv", printed_page_end="iv"),
    ]
    _run(cli, monkeypatch, config, passages)
    out = capsys.readouterr().out
    # The same labels the answer's Sources Used list uses: a file position is always "PDF p.".
    assert "| Intro  | PDF pp. 4–5" in out
    assert "| Intro  | p. iv (PDF p. 7)" in out


def test_degraded_results_print_the_warning_line(cli, monkeypatch, config, capsys):
    _run(cli, monkeypatch, config, [_passage(rerank_degraded=True)])
    assert "RERANK DEGRADED: results are in fused-search order, not reranked" in capsys.readouterr().out


def test_reranked_score_is_shown_in_place_of_the_fused_one(cli, monkeypatch, config, capsys):
    _run(cli, monkeypatch, config, [_passage(rerank_score=0.9)])
    assert "score=0.9000" in capsys.readouterr().out


def test_top_n_and_document_ids_reach_retrieve(cli, monkeypatch, config):
    seen = {}

    def fake_retrieve(client, query, cfg, **filters):
        seen.update(top_n=cfg.rerank.top_n, filters=filters)
        return []

    monkeypatch.setattr(cli, "load_corpus", lambda path: config)
    monkeypatch.setattr(cli, "get_client", lambda settings: "client")
    monkeypatch.setattr(cli, "require_collection", lambda client, collection: None)
    monkeypatch.setattr(cli, "retrieve", fake_retrieve)
    cli.main(["q", "--top-n", "3", "--document-id", "a", "--document-id", "b"])
    assert seen == {"top_n": 3, "filters": {"document_ids": ["a", "b"]}}


def test_only_a_server_client_is_wrapped_in_the_retry_client(cli, monkeypatch, config, tmp_corpus):
    from dataclasses import replace

    got = {}
    monkeypatch.setattr(cli, "get_client", lambda settings: "raw-client")
    monkeypatch.setattr(cli, "require_collection", lambda client, collection: None)
    monkeypatch.setattr(cli, "retrieve", lambda client, q, cfg, **f: got.setdefault("client", client) and [])

    monkeypatch.setattr(cli, "load_corpus", lambda path: config)  # local path: not wrapped
    cli.main(["q"])
    assert got.pop("client") == "raw-client"

    server = replace(config, qdrant=replace(config.qdrant, url="http://localhost:6333", path=None))
    monkeypatch.setattr(cli, "load_corpus", lambda path: server)
    cli.main(["q"])
    assert isinstance(got["client"], RetryingClient)


def test_search_script_uses_the_answer_codes_page_label(cli):
    from agentic_rag.answer.prompt import page_label

    assert cli.page_label is page_label  # one page-label rule, not a second copy


def test_a_missing_index_folder_is_one_clear_line_and_exit_1(cli, monkeypatch, config, capsys, tmp_path):
    from dataclasses import replace

    missing = tmp_path / "typo"
    config = replace(config, qdrant=replace(config.qdrant, path=missing))
    monkeypatch.setattr(cli, "load_corpus", lambda path: config)
    assert cli.main(["q"]) == 1
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and out.startswith("Error: the local index folder") and "ingest.py" in out
    assert not missing.exists()  # the query side made nothing


def test_a_missing_collection_is_one_clear_line_and_exit_1(cli, monkeypatch, config, capsys):
    closed = []

    class Empty:
        def collection_exists(self, name):
            return False

        def close(self):
            closed.append(True)

    monkeypatch.setattr(cli, "load_corpus", lambda path: config)
    monkeypatch.setattr(cli, "get_client", lambda settings: Empty())
    assert cli.main(["q"]) == 1
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "collection 'tiny' not found" in out and closed == [True]
