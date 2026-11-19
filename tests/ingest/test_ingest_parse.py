from pathlib import Path

import pytest

from agentic_rag.config import DocumentSpec
from agentic_rag.ingest.parse import BODY_HEADING, parse_document
from tests.ingest.pdf_fixture import make_pdf


def spec_for(path: Path, doc_id: str = "doc") -> DocumentSpec:
    return DocumentSpec(
        id=doc_id, file=path, title=None, authors=[], year=None, url=None,
        source_type="document", license=None,
    )  # fmt: skip


def texts(parsed) -> list[list[str]]:
    return [[p.text for p in section.paragraphs] for section in parsed.sections]


# --- Markdown and text -----------------------------------------------------------------


def test_markdown_headings_start_sections_and_blank_lines_split_paragraphs(tmp_path):
    path = tmp_path / "a.md"
    path.write_text(
        "Opening words.\n\n# Title\n\nFirst para\nwrapped over two lines.\n\n"
        "## Part two\n\nSecond para.\n\nThird para.\n",
        encoding="utf-8",
    )
    parsed = parse_document(spec_for(path))
    assert [s.heading for s in parsed.sections] == [BODY_HEADING, "Title", "Part two"]
    assert texts(parsed) == [
        ["Opening words."],
        ["First para wrapped over two lines."],
        ["Second para.", "Third para."],
    ]


def test_markdown_and_text_have_no_pages(tmp_path):
    for name in ("a.md", "a.txt"):
        path = tmp_path / name
        path.write_text("# H\n\nOne.\n\nTwo.\n", encoding="utf-8")
        parsed = parse_document(spec_for(path))
        assert all(p.pages is None for s in parsed.sections for p in s.paragraphs)


def test_text_files_do_not_treat_hash_lines_as_headings(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("# not a heading\n\nBody.\n", encoding="utf-8")
    parsed = parse_document(spec_for(path))
    assert [s.heading for s in parsed.sections] == [BODY_HEADING]
    assert texts(parsed) == [["# not a heading", "Body."]]


def test_markdown_list_keeps_its_line_breaks(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("Intro.\n\n- one\n- two\n", encoding="utf-8")
    assert texts(parse_document(spec_for(path))) == [["Intro.", "- one\n- two"]]


def test_empty_sections_are_dropped(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Empty\n\n# Full\n\nText.\n", encoding="utf-8")
    assert [s.heading for s in parse_document(spec_for(path)).sections] == ["Full"]


def test_unsupported_extension_names_the_file(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match=r"notes\.docx.*unsupported"):
        parse_document(spec_for(path))


# --- PDF -------------------------------------------------------------------------------


def test_pdf_joins_wrapped_lines_and_splits_on_blank_lines(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [["First line of one paragraph", "wrapped onto a second line.", "", "A second paragraph."]],
    )
    parsed = parse_document(spec_for(pdf))
    assert texts(parsed) == [
        ["First line of one paragraph wrapped onto a second line.", "A second paragraph."]
    ]
    assert [s.heading for s in parsed.sections] == [BODY_HEADING]


def test_pdf_pages_are_one_based_positions(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [["Page one text."], ["Page two text."]])
    spans = [p.pages for s in parse_document(spec_for(pdf)).sections for p in s.paragraphs]
    assert [(s.start, s.end) for s in spans] == [(1, 1), (2, 2)]
    # Labels equal to the positions are not repeated as printed pages.
    assert all(s.printed_start is None and s.printed_end is None for s in spans)


def test_pdf_page_labels_become_printed_pages(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf", [["Front matter."], ["More front matter."]], labels=[(0, "/r")]
    )
    spans = [p.pages for s in parse_document(spec_for(pdf)).sections for p in s.paragraphs]
    assert [(s.printed_start, s.printed_end) for s in spans] == [("i", "i"), ("ii", "ii")]
    assert [(s.start, s.end) for s in spans] == [(1, 1), (2, 2)]


def test_pdf_outline_entries_become_sections_even_when_numbered_in_the_text(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [
            ["Opening paragraph.", "", "3.1 Valid and Reliable", "", "Text under it."],
            ["Second body paragraph."],
        ],
        outline=[("Valid and Reliable", 0)],
    )
    parsed = parse_document(spec_for(pdf))
    assert [s.heading for s in parsed.sections] == [BODY_HEADING, "Valid and Reliable"]
    assert texts(parsed) == [["Opening paragraph."], ["Text under it.", "Second body paragraph."]]


def test_pdf_without_outline_has_no_headings_beyond_body(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [["1.1 Looks like a heading", "", "Text."]])
    parsed = parse_document(spec_for(pdf))
    assert [s.heading for s in parsed.sections] == [BODY_HEADING]
    assert texts(parsed) == [["1.1 Looks like a heading", "Text."]]


def test_pdf_drops_running_headers_and_bare_page_numbers(tmp_path):
    pages = [[f"Running Title {n}", "", f"Body of page {n}.", "", str(n)] for n in range(1, 6)]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", pages)))
    assert texts(parsed) == [[f"Body of page {n}." for n in range(1, 6)]]


def test_pdf_drops_a_page_of_total_marker_that_sits_mid_page(tmp_path):
    pages = [
        ["Alpha text.", "", "iv/77", "", "More alpha."],
        ["Beta text.", "", "v/77", "", "More beta."],
        ["Gamma text.", "", "1/77", "", "More gamma."],
    ]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", pages)))
    assert texts(parsed) == [["Alpha text.", "More alpha.", "Beta text.", "More beta.", "Gamma text.", "More gamma."]]


def test_pdf_keeps_a_fraction_that_does_not_repeat_as_a_page_total(tmp_path):
    """"24/7", "3/4" and "1/2" are real blocks (a table cell); only a total that stands alone
    on three different pages is a running page marker."""
    pages = [
        ["Opening.", "", "3/4", "", "Closing."],
        ["Two.", "", "24/7", "", "Closing two."],
        ["Three.", "", "1/2", "", "3/4", "", "Closing three."],  # same total twice on one page: still one page
    ]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", pages)))
    assert texts(parsed) == [["Opening.", "3/4", "Closing.", "Two.", "24/7", "Closing two.",
                              "Three.", "1/2", "3/4", "Closing three."]]


def test_pdf_keeps_one_word_paragraphs_that_are_not_page_numbers(tmp_path):
    """The marker rule once dropped any lone number or roman-numeral-like word: "2023", "50",
    "civil", "Mid", "DC" and "mix" are all real one-token paragraphs."""
    words = ["2023", "50", "civil", "Mid", "DC", "mix"]
    lines = ["Opening text."]
    for word in words:
        lines += ["", word]
    lines += ["", "Closing text."]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", [lines, ["Second page."]])))
    assert texts(parsed) == [["Opening text.", *words, "Closing text.", "Second page."]]


def test_pdf_still_drops_a_lone_number_or_roman_numeral_at_the_top_or_bottom_of_a_page(tmp_path):
    pages = [["iv", "", "Body of page 1.", "", "12"], ["Body of page 2.", "", "xii"]]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", pages)))
    assert texts(parsed) == [["Body of page 1.", "Body of page 2."]]


def test_pdf_drops_a_page_of_total_marker_whatever_it_looks_like(tmp_path):
    pages = [
        ["Alpha text.", "", "12/64", "", "More alpha."],
        ["Beta text.", "", "iv/64", "", "More beta."],
        ["Gamma text.", "", "7/64", "", "More gamma."],
    ]
    parsed = parse_document(spec_for(make_pdf(tmp_path / "a.pdf", pages)))
    assert texts(parsed) == [["Alpha text.", "More alpha.", "Beta text.", "More beta.", "Gamma text.", "More gamma."]]


def test_pdf_rejoins_a_word_broken_at_the_line_end_but_keeps_real_hyphens(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [["An institu-", "tional habit of high-", "or low-risk work."]],
    )
    assert texts(parse_document(spec_for(pdf))) == [
        ["An institutional habit of high- or low-risk work."]
    ]


def test_pdf_paragraph_open_at_a_page_break_is_joined_with_both_pages(tmp_path):
    pdf = make_pdf(
        tmp_path / "a.pdf",
        [["A sentence that does not end", "on this page"], ["but finishes here.", "", "Next one."]],
    )
    parsed = parse_document(spec_for(pdf))
    first, second = parsed.sections[0].paragraphs
    assert first.text == "A sentence that does not end on this page but finishes here."
    assert (first.pages.start, first.pages.end) == (1, 2)
    assert (second.pages.start, second.pages.end) == (2, 2)


def test_pdf_paragraph_that_ended_is_not_joined_to_the_next_page(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [["A finished sentence."], ["and a lower case start."]])
    paragraphs = parse_document(spec_for(pdf)).sections[0].paragraphs
    assert len(paragraphs) == 2


def test_pdf_contents_page_is_skipped(tmp_path):
    contents = [f"Chapter {n} {n * 3}" for n in range(1, 10)]
    pdf = make_pdf(tmp_path / "a.pdf", [contents, ["Real text."]])
    assert texts(parse_document(spec_for(pdf))) == [["Real text."]]


@pytest.mark.demo
def test_demo_documents_parse_into_sane_passage_counts(demo_config):
    by_id = {s.id: parse_document(s) for s in demo_config.documents}
    for doc_id in ("nist-ai-100-1", "nist-ai-600-1"):
        paragraphs = [p for s in by_id[doc_id].sections for p in s.paragraphs]
        assert 100 < len(paragraphs) < 2000
        assert all(p.pages and p.pages.start >= 1 for p in paragraphs)
        assert len(by_id[doc_id].sections) > 5
    markdown = [p for s in by_id["nist-ai-rmf-faqs"].sections for p in s.paragraphs]
    assert 5 < len(markdown) < 100
    assert all(p.pages is None for p in markdown)
