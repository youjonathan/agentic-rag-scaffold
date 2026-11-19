from agentic_rag.config import DocumentSpec
from agentic_rag.ingest.chunk import _encoder, chunk_document
from agentic_rag.ingest.parse import PageSpan, Paragraph, ParsedDocument, Section

SPEC = DocumentSpec(
    id="doc-a", file=None, title="A Title", authors=["Ann Author"], year="2020",
    url="https://example.org/a", source_type="report", license=None,
)  # fmt: skip


def parsed(*sections: Section) -> ParsedDocument:
    return ParsedDocument("doc-a", list(sections))


def test_one_paragraph_is_one_passage_with_deterministic_ids():
    doc = parsed(
        Section("Intro", [Paragraph("one", None), Paragraph("two", None)]),
        Section("Methods", [Paragraph("three", None)]),
    )
    passages = chunk_document(doc, SPEC, max_tokens=100)
    assert [p["chunk_id"] for p in passages] == ["doc-a_s0_c0", "doc-a_s0_c1", "doc-a_s1_c2"]
    assert [p["chunk_text"] for p in passages] == ["one", "two", "three"]
    assert [(p["section"], p["section_order"], p["chunk_order"]) for p in passages] == [
        ("Intro", 0, 0), ("Intro", 0, 1), ("Methods", 1, 2),
    ]  # fmt: skip


def test_passage_matches_the_contract_exactly_for_a_source_without_pages():
    (passage,) = chunk_document(parsed(Section("S", [Paragraph("text", None)])), SPEC, 100)
    assert passage == {
        "document_id": "doc-a", "title": "A Title", "authors": ["Ann Author"], "year": "2020",
        "url": "https://example.org/a", "source_type": "report", "chunk_id": "doc-a_s0_c0",
        "chunk_text": "text", "section": "S", "section_order": 0, "chunk_order": 0,
    }  # fmt: skip


def test_page_keys_only_when_the_paragraph_has_pages():
    doc = parsed(
        Section(
            "S",
            [
                Paragraph("plain", PageSpan(3, 3)),
                Paragraph("labelled", PageSpan(4, 5, "iv", "v")),
                Paragraph("none", None),
            ],
        )
    )
    plain, labelled, none = chunk_document(doc, SPEC, 100)
    assert (plain["pdf_page_start"], plain["pdf_page_end"]) == (3, 3)
    assert not any(key.startswith("printed_") for key in plain)
    assert (labelled["pdf_page_start"], labelled["pdf_page_end"]) == (4, 5)
    assert (labelled["printed_page_start"], labelled["printed_page_end"]) == ("iv", "v")
    assert not any("page" in key for key in none)


def test_short_paragraphs_are_not_merged():
    doc = parsed(Section("S", [Paragraph("a", None), Paragraph("b", None)]))
    assert len(chunk_document(doc, SPEC, max_tokens=1000)) == 2


def test_only_an_oversized_paragraph_is_split_on_token_boundaries():
    long_text = "word " * 50
    doc = parsed(
        Section("S", [Paragraph("short one", None), Paragraph(long_text, PageSpan(2, 2)),
                      Paragraph("short two", None)])
    )  # fmt: skip
    passages = chunk_document(doc, SPEC, max_tokens=20)
    assert [p["chunk_id"] for p in passages] == [
        "doc-a_s0_c0", "doc-a_s0_c1_p0", "doc-a_s0_c2_p1", "doc-a_s0_c3_p2", "doc-a_s0_c4",
    ]  # fmt: skip
    pieces = [p for p in passages if "_p" in p["chunk_id"]]
    assert all(len(_encoder().encode(p["chunk_text"])) <= 20 for p in pieces)
    assert "".join(p["chunk_text"] for p in pieces) == long_text
    assert {p["pdf_page_start"] for p in pieces} == {2}  # every piece keeps the paragraph's pages


def test_every_passage_has_its_own_chunk_order_so_sorting_gives_document_order():
    """Pieces of one split paragraph once shared a chunk_order, so a sort on it alone could
    return them scrambled (read_section and read_around sort that way)."""
    doc = parsed(Section("S", [Paragraph("short", None), Paragraph("word " * 50, None),
                               Paragraph("tail", None)]))  # fmt: skip
    passages = chunk_document(doc, SPEC, max_tokens=20)
    orders = [p["chunk_order"] for p in passages]
    assert orders == list(range(len(passages)))
    assert len({p["chunk_id"] for p in passages}) == len(passages)


def test_importing_chunk_loads_no_encoding_until_the_first_split(monkeypatch):
    """Tests and imports need no network: the tiktoken file is fetched on first use."""
    import importlib
    import sys

    import tiktoken

    from agentic_rag.ingest import chunk

    def refuse(name):
        raise AssertionError("encoding loaded at import")

    with monkeypatch.context() as m:
        m.setattr(tiktoken, "get_encoding", refuse)
        importlib.reload(chunk)  # a fresh import with the loader disabled must still succeed
    importlib.reload(chunk)  # put the module back
    assert sys.modules["agentic_rag.ingest.chunk"] is chunk


def test_paragraph_exactly_at_the_cap_is_not_split():
    text = " ".join(["word"] * 20)  # exactly 20 tokens
    (passage,) = chunk_document(parsed(Section("S", [Paragraph(text, None)])), SPEC, 20)
    assert passage["chunk_id"] == "doc-a_s0_c0"


def test_blank_paragraphs_are_skipped_without_leaving_a_gap_in_chunk_order():
    doc = parsed(Section("S", [Paragraph("  ", None), Paragraph("real", None)]))
    (passage,) = chunk_document(doc, SPEC, 100)
    assert passage["chunk_id"] == "doc-a_s0_c0"
