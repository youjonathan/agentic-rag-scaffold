"""Parsing: one document file -> ordered sections of paragraphs, each paragraph knowing its page.

Three source kinds:

- PDF (`pypdf`, page by page). pypdf's `layout` extraction keeps the blank lines between
  paragraphs that its plain extraction drops, so paragraphs are found from that. Section
  headings come from the PDF's own outline (bookmarks), the one reliable source; a PDF with
  no outline puts everything under "Body" rather than guessing headings from the text.
- Markdown: `#` headings start sections, blank lines separate paragraphs.
- Plain text: blank lines separate paragraphs, one "Body" section.

Only PDFs carry page numbers. Markdown and text paragraphs have `pages = None`, and the
chunker then writes no page keys at all, so no later stage can invent one.

Known limit, by design: a paragraph that runs across a page break is joined to the next
page's opening text only when that text starts in lower case and the paragraph has no
sentence end. Tables come out as text lines, not as tables (table extraction is out of scope).
"""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from agentic_rag.config import DocumentSpec

BODY_HEADING = "Body"


@dataclass
class PageSpan:
    """Where a paragraph sits in a PDF: 1-based file positions and, when the PDF defines page
    labels that differ from the positions, the printed labels (strings, e.g. "iv" or "12")."""

    start: int
    end: int
    printed_start: str | None = None
    printed_end: str | None = None


@dataclass
class Paragraph:
    text: str
    pages: PageSpan | None  # None for sources without pages


@dataclass
class Section:
    heading: str
    paragraphs: list[Paragraph]


@dataclass
class ParsedDocument:
    document_id: str
    sections: list[Section]  # only sections with at least one paragraph, in document order


def parse_document(spec: DocumentSpec) -> ParsedDocument:
    """Parse one document by its file extension; an unsupported extension is an error."""
    suffix = spec.file.suffix.lower()
    if suffix == ".pdf":
        sections = _parse_pdf(spec.file)
    elif suffix == ".md":
        sections = _parse_text(spec.file, headings=True)
    elif suffix == ".txt":
        sections = _parse_text(spec.file, headings=False)
    else:
        raise ValueError(
            f"{spec.file}: unsupported file type '{suffix}' for document '{spec.id}'; "
            "use .pdf, .md or .txt"
        )
    return ParsedDocument(spec.id, [s for s in sections if s.paragraphs])


# --- Markdown and text -----------------------------------------------------------------

_MD_HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
# A block that contains list items, table rows or quotes keeps its line breaks.
_STRUCTURED_LINE = re.compile(r"^\s*(?:[-*+]\s|\d+[.)]\s|\||>)")


def _parse_text(path: Path, *, headings: bool) -> list[Section]:
    sections = [Section(BODY_HEADING, [])]
    block: list[str] = []

    def flush() -> None:
        if not block:
            return
        structured = any(_STRUCTURED_LINE.match(line) for line in block)
        text = ("\n" if structured else " ").join(line.strip() for line in block)
        sections[-1].paragraphs.append(Paragraph(text, None))
        block.clear()

    for line in path.read_text(encoding="utf-8").splitlines():
        match = _MD_HEADING.match(line) if headings else None
        if match:
            flush()
            sections.append(Section(match.group(1), []))
        elif line.strip():
            block.append(line)
        else:
            flush()
    flush()
    return sections


# --- PDF -------------------------------------------------------------------------------

# A well-formed roman numeral, i to xcix, in either case. A pattern such as `[ivxlcdm]+` would
# also match the words "civil", "mix" and "Mid" and the abbreviation "DC".
_ROMAN = r"(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})"
# A page-of-total marker such as "iv/77" or "12/64", when it is a block of its own mid-page.
# A running marker repeats its total on page after page; a fraction in a table ("3/4", "24/7")
# does not, so a total counts as a marker only when it stands alone on this many pages.
_MIN_MARKER_PAGES = 3
_PAGE_OF_TOTAL = re.compile(rf"(?:\d{{1,4}}|(?=[ivxlc]){_ROMAN})\s*/\s*\d{{1,4}}", re.IGNORECASE)
# A lone page number or "Page 12" line. A one-word paragraph is often real text ("2023", "civil"),
# so this is dropped only where a page number sits: the first or last line of a page.
_PAGE_NUMBER_LINE = re.compile(
    rf"(?:page\s+)?(?:\d{{1,3}}|(?=[ivxlc]){_ROMAN})(?:\s*/\s*\d{{1,4}})?", re.IGNORECASE
)
_BULLET = re.compile(r"^(?:[•●▪◦\-–]\s|\d{1,3}[.)]\s)")
_SENTENCE_END = (".", "?", "!", ":", ";", '"', "”", ")")
# After a line ends like this with a hard "-", the dash is a real hyphen (a suspended
# compound such as "high- or low-probability"), not a word broken at the line end.
_KEEP_HYPHEN_BEFORE = {"and", "or", "to", "nor"}
# Pages whose lines mostly end in a number are a contents page or an index.
_TOC_LINE = re.compile(r".*\s\d{1,3}$")


def _clean(line: str) -> str:
    """NFKC turns ligatures like 'ﬁ' into 'fi'; whitespace runs collapse to one space."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", line)).strip()


def _heading_key(text: str) -> str:
    """Compare headings loosely: no leading numbering ("3.1", "A.2."), no case, no spaces or
    punctuation. The outline says "Valid and Reliable", the page says "3.1Valid and Reliable"."""
    text = re.sub(r"^(?:[A-Za-z]\.)?\d+(?:\.\d+)*\.?", "", _clean(text))
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _outline_headings(reader: PdfReader) -> list[tuple[str, str]]:
    """Outline entries in document order: (match key, display heading). Entries whose title is
    only numbering (the key is empty) cannot be matched to text and are skipped. Only the order
    is used, not the page an entry points at: some PDFs point their first entries at the wrong page."""
    found: list[tuple[str, str]] = []

    def walk(items: list) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item)
                continue
            title = _clean(item.title or "")
            if _heading_key(title):
                found.append((_heading_key(title), title))

    walk(reader.outline)
    return found


def _running_lines(page_lines: list[list[str]]) -> set[str]:
    """Header and footer text repeated on many pages: the first or last non-blank line of a
    page, digits ignored, seen on at least a quarter of the pages (and at least three)."""
    seen: Counter[str] = Counter()
    for lines in page_lines:
        text = [line for line in lines if line]
        for line in {text[0], text[-1]} if text else ():
            seen[re.sub(r"\d+", "#", line)] += 1
    floor = max(3, len(page_lines) // 4)
    return {line for line, count in seen.items() if count >= floor}


def _strip_running(lines: list[str], running: set[str]) -> list[str]:
    """Drop a running header/footer or bare page number at the top or bottom of a page."""
    lines = list(lines)
    for end in (0, -1):
        while lines:
            text = lines[end]
            if text and not (
                re.sub(r"\d+", "#", text) in running or _PAGE_NUMBER_LINE.fullmatch(text)
            ):
                break
            lines.pop(end)
    return lines


def _drop_page_footer(line: str, position: int, label: str) -> str:
    """Remove this page's own "Page N" footer from a line. Some PDFs place it mid-page or at
    the end of a text line; only the page's own number (position or label) is removed, so a
    cross-reference like "see Page 12" survives."""
    return re.sub(rf"(?:^|\s)Page (?:{position}|{re.escape(label)})$", "", line)


def _is_toc_page(lines: list[str]) -> bool:
    text = [line for line in lines if line]
    return len(text) >= 8 and sum(bool(_TOC_LINE.match(line)) for line in text) > 0.6 * len(text)


def _join_lines(lines: list[str]) -> str:
    """Join hard-wrapped lines. A word broken with a hyphen at the line end is rejoined
    ("institu-" + "tional"), except before a short function word, where the hyphen is real."""
    out = lines[0]
    for line in lines[1:]:
        first_word = line.split(" ", 1)[0].lower()
        if out.endswith("-") and line[:1].islower() and first_word not in _KEEP_HYPHEN_BEFORE:
            out = out[:-1] + line
        else:
            out += " " + line
    return out


def _paragraph_breaks(lines: list[str]) -> list[list[str]]:
    """Group a page's lines into paragraphs. A blank line always breaks. Without one, a break
    falls after a line that ends a sentence and is clearly shorter than the page's longest
    line (the last line of a paragraph), or before a bullet or numbered item that follows a
    sentence end."""
    widest = max((len(line) for line in lines), default=0)
    paragraphs: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not line:
            if current:
                paragraphs.append(current)
            current = []
            continue
        if current:
            previous = current[-1]
            ended = previous.endswith(_SENTENCE_END)
            if ended and (len(previous) < 0.7 * widest or _BULLET.match(line)):
                paragraphs.append(current)
                current = []
        current.append(line)
    if current:
        paragraphs.append(current)
    return paragraphs


# How many outline entries ahead of the last matched one a heading may be: an entry that never
# shows up in the text (a heading drawn as an image) must not block the ones after it.
_OUTLINE_LOOKAHEAD = 3


def _page_blocks(lines: list[str], outline: list[tuple[str, str]]) -> list[list[str] | str]:
    """A page's content in order: paragraphs (lists of lines) and headings (strings). A run of
    up to three lines that matches one of the next few outline entries is a heading; matched
    entries are removed from `outline`, so a phrase repeated in running text cannot match twice."""
    blocks: list[list[str] | str] = []
    pending: list[str] = []
    i = 0
    while i < len(lines):
        hit = None
        if lines[i]:
            for k in (1, 2, 3):
                key = _heading_key(" ".join(lines[i : i + k]))
                hit = next(
                    (n for n, (want, _) in enumerate(outline[:_OUTLINE_LOOKAHEAD]) if want == key),
                    None,
                )
                if hit is not None:
                    break
        if hit is None:
            pending.append(lines[i])
            i += 1
            continue
        blocks.extend(_paragraph_breaks(pending))
        pending = []
        blocks.append(outline[hit][1])
        del outline[: hit + 1]
        i += k
    blocks.extend(_paragraph_breaks(pending))
    return blocks


def _parse_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)
    labels = reader.page_labels
    outline = _outline_headings(reader)
    page_lines = [
        [_clean(line) for line in page.extract_text(extraction_mode="layout").split("\n")]
        for page in reader.pages
    ]
    running = _running_lines(page_lines)

    pages: list[tuple[int, list[list[str] | str]]] = []
    for number, raw_lines in enumerate(page_lines, start=1):
        lines = _strip_running(raw_lines, running)
        lines = [_drop_page_footer(line, number, labels[number - 1]) for line in lines]
        if _is_toc_page(lines):
            continue
        pages.append((number, _page_blocks(lines, outline)))

    # Which `/N` totals stand alone as a block on enough different pages to be a running marker.
    marker_pages: dict[str, set[int]] = {}
    for number, blocks in pages:
        for block in blocks:
            if not isinstance(block, str) and _PAGE_OF_TOTAL.fullmatch(text := _join_lines(block)):
                marker_pages.setdefault(_marker_total(text), set()).add(number)
    markers = {total for total, on in marker_pages.items() if len(on) >= _MIN_MARKER_PAGES}

    sections: list[Section] = []
    for number, blocks in pages:
        first_text_block = True
        for block in blocks:
            if isinstance(block, str):
                sections.append(Section(block, []))
                first_text_block = False
                continue
            text = _join_lines(block)
            if _PAGE_OF_TOTAL.fullmatch(text) and _marker_total(text) in markers:
                continue  # a running page-of-total marker that sat mid-page
            if first_text_block and _continues_previous(sections, text, number):
                last = sections[-1].paragraphs[-1]
                last.text = f"{last.text} {text}"
                last.pages = _span(last.pages.start, number, labels)
            else:
                if not sections:
                    sections.append(Section(BODY_HEADING, []))
                sections[-1].paragraphs.append(Paragraph(text, _span(number, number, labels)))
            first_text_block = False
    return sections


def _marker_total(text: str) -> str:
    """The `N` of a page-of-total marker `x/N`."""
    return text.split("/")[1].strip()


def _span(start: int, end: int, labels: list[str]) -> PageSpan:
    """The page span for file positions start..end; printed labels are added only when the PDF
    labels its pages differently from their position (front matter numbered i, ii, ...)."""
    first, last = labels[start - 1], labels[end - 1]
    if first == str(start) and last == str(end):
        return PageSpan(start, end)
    return PageSpan(start, end, first, last)


def _continues_previous(sections: list[Section], text: str, page: int) -> bool:
    """True when `text` (the first paragraph of `page`) finishes a sentence the previous page
    left open: it starts in lower case and the last paragraph, which must end on the previous
    page, has no sentence end."""
    if not sections or not sections[-1].paragraphs or not text[:1].islower():
        return False
    last = sections[-1].paragraphs[-1]
    return last.pages.end == page - 1 and not last.text.endswith(_SENTENCE_END)
