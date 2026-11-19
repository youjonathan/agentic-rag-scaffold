"""Reading inside one document, against an in-memory Qdrant (no payload index needed)."""

from agentic_rag.retrieval import navigate
from tests.retrieval.conftest import COLLECTION, add_passages, make_passage


def _seed(client):
    # Inserted out of order on purpose: results must come back in chunk_order.
    passages = [
        make_passage("a_s1_c3", "doc-a", "Methods", 1, 3),
        make_passage("a_s0_c0", "doc-a", "Intro", 0, 0),
        make_passage("a_s1_c2", "doc-a", "Methods", 1, 2),
        make_passage("a_s0_c1", "doc-a", "Intro", 0, 1),
        make_passage("a_s2_c4", "doc-a", "Results", 2, 4),
        make_passage("b_s0_c0", "doc-b", "Intro", 0, 0),
    ]
    add_passages(client, passages)
    return {p["chunk_id"]: p for p in passages}


def _ids(chunks):
    return [c["chunk_id"] for c in chunks]


def test_document_chunks_in_chunk_order_and_only_that_document(memory_client):
    _seed(memory_client)
    chunks = navigate.get_document_chunks(memory_client, COLLECTION, "doc-a")
    assert _ids(chunks) == ["a_s0_c0", "a_s0_c1", "a_s1_c2", "a_s1_c3", "a_s2_c4"]


def test_unknown_document_is_empty(memory_client):
    _seed(memory_client)
    assert navigate.get_document_chunks(memory_client, COLLECTION, "nope") == []


def test_paging_reads_past_one_page(memory_client, monkeypatch):
    _seed(memory_client)
    monkeypatch.setattr(navigate, "_SCROLL_PAGE_SIZE", 2)
    chunks = navigate.get_document_chunks(memory_client, COLLECTION, "doc-a")
    assert len(chunks) == 5


def test_neighbors_include_the_passage_and_clip_at_the_ends(memory_client):
    by_id = _seed(memory_client)
    middle = navigate.get_neighbors(memory_client, COLLECTION, by_id["a_s1_c2"])
    assert _ids(middle) == ["a_s0_c1", "a_s1_c2", "a_s1_c3"]
    first = navigate.get_neighbors(memory_client, COLLECTION, by_id["a_s0_c0"], window=2)
    assert _ids(first) == ["a_s0_c0", "a_s0_c1", "a_s1_c2"]
    only_self = navigate.get_neighbors(memory_client, COLLECTION, by_id["a_s2_c4"], window=0)
    assert _ids(only_self) == ["a_s2_c4"]


def test_neighbors_of_a_passage_not_in_the_collection_is_empty(memory_client):
    _seed(memory_client)
    ghost = make_passage("a_s9_c9", "doc-a", "Ghost", 9, 9)
    assert navigate.get_neighbors(memory_client, COLLECTION, ghost) == []


def test_list_sections_in_document_order_with_counts(memory_client):
    _seed(memory_client)
    assert navigate.list_sections(memory_client, COLLECTION, "doc-a") == [
        {"section": "Intro", "n_passages": 2},
        {"section": "Methods", "n_passages": 2},
        {"section": "Results", "n_passages": 1},
    ]
    assert navigate.list_sections(memory_client, COLLECTION, "nope") == []


def test_get_section_matches_case_and_whitespace_only(memory_client):
    _seed(memory_client)
    found = navigate.get_section(memory_client, COLLECTION, "doc-a", "  METHODS ")
    assert _ids(found) == ["a_s1_c2", "a_s1_c3"]


def test_get_section_miss_is_none_not_a_nearest_guess(memory_client):
    _seed(memory_client)
    assert navigate.get_section(memory_client, COLLECTION, "doc-a", "Method") is None
    assert navigate.get_section(memory_client, COLLECTION, "nope", "Intro") is None
