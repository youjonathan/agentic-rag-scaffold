"""The shipped demo evaluation set, checked against the demo setup file and the real documents.

Nothing here calls a model. It reads the demo PDFs with pypdf, so it also catches a phrase that
stopped matching after a document changed."""

import re
import unicodedata

import pypdf
import pytest

from agentic_rag.evaluation import runner

KINDS = ("single_passage", "multi_step", "document_list", "follow_up", "not_covered")
TOOLS = {
    "search", "read_around", "list_sections", "read_section",
    "catalog_count", "catalog_list_documents", "catalog_distinct_values", "catalog_get_record",
    "catalog_describe",
}
PASSAGE_KEYS = {"document_id", "pdf_page", "contains"}
ENTRY_KEYS = {
    "id", "kind", "question", "history", "class", "expected_document_ids", "expected_passages",
    "gold_answer", "expect_tools", "min_tool_calls", "count_check",
}


@pytest.fixture(scope="module")
def eval_set():
    from agentic_rag.config import DEFAULT_CORPUS_PATH, load_corpus

    config = load_corpus(DEFAULT_CORPUS_PATH)
    header, entries = runner.load_eval_set(config.eval_set)
    return config, header, entries


class Pages:
    """Normalized text of the demo files' pages, extracted lazily and once per page: reading
    every page of every PDF would make this test slow, and only the named pages are needed."""

    def __init__(self, config):
        self.files = {d.id: d.file for d in config.documents}
        self.readers: dict[str, pypdf.PdfReader] = {}
        self.cache: dict[tuple[str, int], str] = {}

    def n_pages(self, document_id: str) -> int:
        return len(self.reader(document_id).pages)

    def reader(self, document_id: str) -> pypdf.PdfReader:
        if document_id not in self.readers:
            self.readers[document_id] = pypdf.PdfReader(self.files[document_id])
        return self.readers[document_id]

    def page(self, document_id: str, number: int) -> str:
        """Text of page `number` (1-based); a Markdown file is one 'page' 1."""
        key = (document_id, number)
        if key not in self.cache:
            file = self.files[document_id]
            if file.suffix == ".pdf":
                raw = self.reader(document_id).pages[number - 1].extract_text() or ""
            else:
                raw = file.read_text(encoding="utf-8")
            self.cache[key] = runner.normalize_text(raw)
        return self.cache[key]


@pytest.fixture(scope="module")
def pages(eval_set):
    return Pages(eval_set[0])


def passages_of(entries):
    return [(e["id"], p) for e in entries for p in e.get("expected_passages", [])]


def test_header_names_the_documents_and_describes_every_kind(eval_set):
    config, header, entries = eval_set
    assert header["version"] and re.fullmatch(r"\d{4}-\d{2}-\d{2}", header["date"])
    assert header["written_against"] == [d.id for d in config.documents]
    assert set(header["kinds"]) == set(KINDS)
    assert all(header["kinds"][k].strip() for k in KINDS)


def test_entries_have_known_fields_and_unique_ids(eval_set):
    _, _, entries = eval_set
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert set(e) <= ENTRY_KEYS, f"{e['id']}: unknown field {set(e) - ENTRY_KEYS}"
        assert e["kind"] in KINDS and e["class"] in ("answerable", "not_covered")
        assert e["id"].split("-")[0] in {"single", "multi", "list", "follow", "notcovered"}


def test_every_kind_is_present_in_a_useful_number(eval_set):
    _, _, entries = eval_set
    counts = {k: sum(e["kind"] == k for e in entries) for k in KINDS}
    assert 20 <= len(entries) <= 30
    assert counts["single_passage"] >= 8 and counts["multi_step"] >= 5
    assert counts["document_list"] >= 4 and counts["follow_up"] >= 3 and counts["not_covered"] >= 4


def test_documents_named_by_entries_exist_in_the_setup_file(eval_set):
    config, _, entries = eval_set
    known = {d.id for d in config.documents}
    for e in entries:
        assert set(e.get("expected_document_ids", [])) <= known, e["id"]
        for p in e.get("expected_passages", []):
            assert p["document_id"] in known, e["id"]
            assert p["document_id"] in e["expected_document_ids"], f"{e['id']}: passage document not expected"


def test_passage_items_are_well_formed_short_phrases(eval_set):
    _, _, entries = eval_set
    for entry_id, p in passages_of(entries):
        assert set(p) <= PASSAGE_KEYS and {"document_id", "contains"} <= set(p), entry_id
        words = p["contains"].split()
        assert 5 <= len(words) <= 12, f"{entry_id}: phrase has {len(words)} words: {p['contains']!r}"
        assert "\n" not in p["contains"] and "  " not in p["contains"]
        assert p["contains"] == unicodedata.normalize("NFKC", p["contains"]), f"{entry_id}: ligature or odd character"
        assert "“" not in p["contains"] and "’" not in p["contains"], f"{entry_id}: curly quote"
        assert "-\n" not in p["contains"]


def test_every_phrase_occurs_on_its_page_of_the_real_document(eval_set, pages):
    _, _, entries = eval_set
    for entry_id, p in passages_of(entries):
        phrase = runner.normalize_text(p["contains"])
        if "pdf_page" in p:
            assert 1 <= p["pdf_page"] <= pages.n_pages(p["document_id"]), f"{entry_id}: page out of range"
            assert phrase in pages.page(p["document_id"], p["pdf_page"]), (
                f"{entry_id}: {p['contains']!r} not on page {p['pdf_page']} of {p['document_id']}"
            )
        else:
            assert phrase in pages.page(p["document_id"], 1), (
                f"{entry_id}: {p['contains']!r} not in {p['document_id']}"
            )


def test_pages_are_only_named_for_documents_that_have_pages(eval_set):
    config, _, entries = eval_set
    suffix = {d.id: d.file.suffix for d in config.documents}
    for entry_id, p in passages_of(entries):
        assert ("pdf_page" in p) == (suffix[p["document_id"]] == ".pdf"), entry_id


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_has_its_required_fields(eval_set, kind):
    _, _, entries = eval_set
    for e in (e for e in entries if e["kind"] == kind):
        who = e["id"]
        assert e["question"].strip().endswith("?"), who
        if kind == "not_covered":
            assert e["class"] == "not_covered", who
            assert not ({"gold_answer", "expected_document_ids", "expected_passages", "expect_tools"} & set(e)), who
            continue
        assert e["class"] == "answerable" and e["gold_answer"].strip(), who
        if kind == "document_list":
            assert "expected_passages" not in e, who
            assert e["expect_tools"] and all(t.startswith("catalog_") for t in e["expect_tools"]), who
        else:
            assert e["expected_document_ids"] and e["expected_passages"], who
        if kind == "single_passage":
            assert "history" not in e and e.get("min_tool_calls") is None, who
        if kind == "multi_step":
            assert e["min_tool_calls"] >= 2 and e["expect_tools"], who
            # `search` is used by nearly every question; it cannot say a question was multi-step.
            assert "search" not in e["expect_tools"], who
        if kind == "follow_up":
            roles = [t["role"] for t in e["history"]]
            assert roles and roles[::2] == ["user"] * len(roles[::2]), who
            assert roles[-1] == "assistant", who
            assert all(t["content"].strip() for t in e["history"]), who
        else:
            assert "history" not in e, who
        assert set(e.get("expect_tools", [])) <= TOOLS, who


def test_multi_step_questions_that_compare_documents_expect_both(eval_set):
    _, _, entries = eval_set
    both = [e for e in entries if e["kind"] == "multi_step" and len(e["expected_document_ids"]) > 1]
    assert both
    for e in both:
        assert {p["document_id"] for p in e["expected_passages"]} == set(e["expected_document_ids"]), e["id"]


def test_document_list_counts_agree_with_the_setup_file(eval_set):
    config, _, entries = eval_set
    checked = 0
    for e in (e for e in entries if e["kind"] == "document_list" and "count_check" in e):
        filters = e["count_check"]["filters"]
        matching = [
            d for d in config.documents
            if all(getattr(d, slot) == value for slot, value in filters.items())
        ]
        assert len(matching) == e["count_check"]["n"], e["id"]
        assert f"{len(matching)} of the {len(config.documents)} documents" in e["gold_answer"], e["id"]
        checked += 1
    assert checked >= 2


def test_other_document_list_answers_agree_with_the_setup_file(eval_set):
    """The answers that are not simple counts, recomputed from the setup file."""
    config, _, entries = eval_set
    by_id = {e["id"]: e for e in entries}
    docs = config.documents
    dated = [d for d in docs if d.year]
    oldest = min(dated, key=lambda d: d.year)
    assert oldest.id == "nist-ir-8312" and "NISTIR 8312" in by_id["list-oldest-document"]["gold_answer"]
    assert f"{len(dated)} documents that have a recorded year" in by_id["list-oldest-document"]["gold_answer"]
    people = [d for d in docs if any("National Institute" not in a for a in d.authors)]
    gold = by_id["list-individual-authors"]["gold_answer"]
    assert f"{len(people)} of the {len(docs)} documents" in gold
    assert all(d.id.replace("nist-", "").replace("-", " ").upper().split()[-1] in gold.upper() for d in people)

