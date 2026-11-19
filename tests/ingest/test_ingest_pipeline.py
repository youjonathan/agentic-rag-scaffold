import hashlib

import pytest
from qdrant_client import QdrantClient

from agentic_rag.ingest import pipeline
from tests.ingest.pdf_fixture import make_pdf

TOML = """\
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
id = "notes"
file = "notes.md"

[[documents]]
id = "paper"
file = "paper.pdf"
"""

NOTES = "# Notes\n\nFirst note.\n\nSecond note.\n\n## More\n\nThird note.\n"


class FakeEmbedders:
    """Deterministic 8-number vectors and 2-term sparse vectors; counts how often it is called."""

    def __init__(self):
        self.calls = 0

    def dense(self, texts, settings):
        self.calls += 1
        return [[b / 255 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts]

    def sparse(self, texts):
        return [{"indices": [i, 1000 + len(t)], "values": [1.0, 1.0]} for i, t in enumerate(texts)]


@pytest.fixture
def setup(monkeypatch, tmp_path, tmp_corpus):
    """A two-document corpus (Markdown and a generated PDF) with fake embedders and an
    in-memory Qdrant that the test can look into."""
    documents = tmp_path / "documents"
    documents.mkdir()
    make_pdf(
        documents / "paper.pdf",
        [["Chapter One", "", "Page one paragraph.", "", "Another one."], ["Page two paragraph."]],
        outline=[("Chapter One", 0)],
    )
    config = tmp_corpus(toml=TOML, files={"notes.md": NOTES})
    fakes = FakeEmbedders()
    qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(pipeline, "embed_passages_dense", fakes.dense)
    monkeypatch.setattr(pipeline, "embed_passages_sparse", fakes.sparse)
    monkeypatch.setattr(pipeline, "check_passages_fit", lambda texts, settings: None)  # no model here
    asked = []
    monkeypatch.setattr(pipeline, "get_client", lambda settings, create=False: asked.append(create) or qdrant)
    qdrant.asked_to_create = asked
    # Ingestion closes its client when it finishes; the tests look into this one afterwards.
    monkeypatch.setattr(qdrant, "close", lambda: None)
    return config, qdrant, fakes


def payloads(qdrant):
    points, _ = qdrant.scroll("tiny", limit=100, with_payload=True)
    return [p.payload for p in points]


def test_ingest_writes_every_passage_and_reports_per_document(setup):
    config, qdrant, _ = setup
    lines = []
    summary = pipeline.ingest_corpus(config, report=lines.append)
    assert [(d.document_id, d.passages, d.pages, d.sections) for d in summary.documents] == [
        ("notes", 3, 0, 2),
        ("paper", 3, 2, 1),
    ]
    assert summary.passages == 6 and summary.points_in_collection == 6
    assert qdrant.count("tiny").count == 6
    assert lines[0] == "notes: 3 passages, 0 pages, 2 sections"
    assert lines[-1] == "total: 6 passages written, 6 points in 'tiny'"


def test_ingestion_alone_may_create_the_local_folder(setup):
    config, qdrant, _ = setup
    pipeline.ingest_corpus(config, report=lambda line: None)
    assert qdrant.asked_to_create == [True]


def test_ingest_closes_its_client_even_when_it_fails(setup, monkeypatch):
    """A local-mode Qdrant folder allows one open client; the query side opens its own after
    ingestion, so a client left open (or open after a failure) would lock it out."""
    config, qdrant, _ = setup
    closed = []
    monkeypatch.setattr(qdrant, "close", lambda: closed.append(True))
    pipeline.ingest_corpus(config, report=lambda line: None)
    assert closed == [True]

    def fail(texts, settings):
        raise RuntimeError("embedding service down")

    monkeypatch.setattr(pipeline, "embed_passages_dense", fail)
    with pytest.raises(RuntimeError, match="embedding service down"):
        pipeline.ingest_corpus(config, report=lambda line: None)
    assert closed == [True, True]


def test_running_twice_leaves_the_same_number_of_points(setup):
    config, qdrant, _ = setup
    first = pipeline.ingest_corpus(config, report=lambda line: None)
    before = sorted(p["chunk_id"] for p in payloads(qdrant))
    second = pipeline.ingest_corpus(config, report=lambda line: None)
    assert first.points_in_collection == second.points_in_collection == 6
    assert sorted(p["chunk_id"] for p in payloads(qdrant)) == before


def test_rebuild_starts_from_an_empty_collection(setup):
    config, qdrant, _ = setup
    pipeline.ingest_corpus(config, report=lambda line: None)
    summary = pipeline.ingest_corpus(config, rebuild=True, report=lambda line: None)
    assert summary.points_in_collection == 6


def test_markdown_passages_carry_no_page_keys_and_pdf_passages_do(setup):
    config, qdrant, _ = setup
    pipeline.ingest_corpus(config, report=lambda line: None)
    by_doc = {"notes": [], "paper": []}
    for payload in payloads(qdrant):
        by_doc[payload["document_id"]].append(payload)
    assert all("page" not in key for p in by_doc["notes"] for key in p)
    assert {p["pdf_page_start"] for p in by_doc["paper"]} == {1, 2}
    # The payload is the passage dict only: no vectors leak into it.
    assert all("dense" not in p and "bm25" not in p for p in payloads(qdrant))


def test_a_document_with_no_passages_is_a_loud_error_before_any_embedding(setup):
    config, qdrant, fakes = setup
    (config.documents_dir / "notes.md").write_text("# Only a heading\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"'notes'.*no passages"):
        pipeline.ingest_corpus(config, report=lambda line: None)
    assert fakes.calls == 0
    assert not qdrant.collection_exists("tiny")


def test_an_unsupported_file_type_stops_the_run_before_anything_is_written(setup):
    config, qdrant, fakes = setup
    odd = config.documents_dir / "odd.docx"
    odd.write_bytes(b"x")
    spec = type(config.documents[0])(**{**config.documents[0].__dict__, "id": "odd", "file": odd})
    config = type(config)(**{**config.__dict__, "documents": [spec]})
    with pytest.raises(ValueError, match=r"odd\.docx.*unsupported"):
        pipeline.ingest_corpus(config, report=lambda line: None)
    assert fakes.calls == 0
    assert not qdrant.collection_exists("tiny")


def test_mismatched_vector_counts_are_an_error_not_a_silent_truncation(setup, monkeypatch):
    config, _, fakes = setup
    monkeypatch.setattr(pipeline, "embed_passages_sparse", lambda texts: fakes.sparse(texts)[:-1])
    with pytest.raises(ValueError, match="zip"):
        pipeline.ingest_corpus(config, report=lambda line: None)


@pytest.mark.demo
def test_demo_corpus_cuts_into_passages_with_the_right_page_keys(demo_config):
    from agentic_rag.ingest.chunk import _encoder, chunk_document
    from agentic_rag.ingest.parse import parse_document

    cap = demo_config.embedding.max_tokens
    for spec in demo_config.documents:
        passages = chunk_document(parse_document(spec), spec, cap)
        assert passages
        # no passage is longer than the cap, so none reaches the local model over its limit
        assert all(len(_encoder().encode(p["chunk_text"])) <= cap for p in passages)
        has_pages = [("pdf_page_start" in p) for p in passages]
        assert all(has_pages) if spec.file.suffix == ".pdf" else not any(has_pages)


def test_an_over_limit_passage_in_a_later_document_stops_the_run_before_any_write(setup, monkeypatch):
    """The fit check runs for every passage in the prepare pass: an over-limit passage in the
    second document must not leave the first written, nor touch the existing collection even
    with rebuild."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from agentic_rag import embeddings

    config, qdrant, fakes = setup
    pipeline.ingest_corpus(config, report=lambda line: None)
    before = sorted(p["chunk_id"] for p in payloads(qdrant))
    calls = fakes.calls

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.enable_truncation(max_length=5)  # one word = one token
    inner = type("Inner", (), {"tokenizer": tokenizer, "tokenize": tokenizer.encode_batch})()
    monkeypatch.setattr(embeddings, "_local_model", lambda name: type("M", (), {"model": inner})())
    monkeypatch.setattr(pipeline, "check_passages_fit", embeddings.check_passages_fit)  # the real one
    make_pdf(
        config.documents_dir / "paper.pdf",
        [["One two three four five six seven eight nine."]],
    )
    with pytest.raises(ValueError, match="would be cut off silently"):
        pipeline.ingest_corpus(config, rebuild=True, report=lambda line: None)
    assert fakes.calls == calls
    assert sorted(p["chunk_id"] for p in payloads(qdrant)) == before
