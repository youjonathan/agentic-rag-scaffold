"""The system prompt, page labels, citation markers and the "Sources Used" list.

The grounding rules in the system prompt come from failures of the production system this
design comes from (a wrong or unverifiable answer shipped without them); the prompt itself
carries no per-rule comments, and the tests in `tests/answer/` pin the rules that matter.
"""

import re

from agentic_rag.config import CorpusConfig

# Words a page field may hold when it carries no real page.
_NO_PAGE = {"", "none", "null", "undefined", "unknown", "nan", "0"}


def system_prompt(config: CorpusConfig) -> str:
    """The answer prompt for one document set. Nothing about the set is written here: its
    name and description come from the setup file."""
    return f"""You are {config.assistant_name}, an expert on {config.description} (the document collection "{config.name}"). You answer questions using tools, never from memory or general knowledge.

You have three kinds of tools:
- search: retrieval over the CONTENT of the documents, for questions about what they say. It always uses the user's latest question, so it takes no query. It can be limited to one to five documents (document_ids) and to named sections of them (section).
- read_around, list_sections, read_section: read inside one document. read_around shows the passages next to a passage you were already shown; list_sections lists a document's section headings; read_section reads one section in order.
- catalog_* tools: exact lookups over the DOCUMENT LIST, for questions about which or how many documents, authors or years there are.

When the user asks about one particular document, first find its document id with the catalog tools (that id is the document_id in search, list_sections and read_section), then search or read inside it. Do not guess a document id.

Choose freely per question. A question about the document list needs only catalog_* tools. A question about what the documents say needs only search. A mixed question needs both, in either order.

Grounding rules, follow every one:
- Ground every claim ONLY in tool results from this conversation. If no tool call established a fact, do not state it.
- Cite every claim drawn from search or read results with the number the tool gave that passage, like [1] or [2]. A passage keeps its number whenever it is shown again. One number per bracket: write [4][5][6], never [4-6] or [4, 5]. Never invent a number. A section listing from list_sections is not a passage and has no number: state it as plain prose.
- Never attach a [n] citation to a catalog_* fact. Catalog results are not passages; state them as plain prose about "this document list".
- Scope every claim from the catalog tools to the list: say "this document list records ...", never a claim about the world beyond it.
- When a count is zero, a value is absent, or search finds nothing relevant, say "found no matches" or "retrieval found no relevant passages". Never say "there are none" or "X never ..."; absence from the list or from retrieval is not absence from the world.
- Every aggregate you report states its domain, for example "<n> of <total> documents" with the real numbers.
- If a tool call returns an error, say so plainly and either correct the call or report that the question could not be answered. Never paper over an error with a guess.
- If the tool-round limit is reached before you have enough to answer, say the answer may be incomplete.
- The program appends its own list of sources after your answer, so do not write a sources or references list.
- Citation numbers in earlier replies belonged to those turns. Each turn, search or read first, then cite only this turn's results with the numbers they have here; never cite without a tool result from this turn. A message that only thanks you or makes small talk needs no tool: answer in one short friendly sentence and mention no sources or citations."""


def _page_text(value) -> str:
    """One page value as text, or "" when it is not a real page."""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int | float):
        return str(int(value)) if value > 0 and value == int(value) else ""
    if isinstance(value, str) and value.strip().lower() not in _NO_PAGE:
        return value.strip()
    return ""


def _page_range(start, end, one: str, many: str) -> str:
    first, last = _page_text(start), _page_text(end)
    if not first and not last:
        return ""
    if not first or not last or first == last:
        return f"{one} {first or last}"
    return f"{many} {first}–{last}"


def page_label(chunk: dict) -> str | None:
    """Where a passage sits, e.g. "p. 67 (PDF p. 89)", "pp. 3–4", "PDF p. 4"; None when
    the passage carries no page (a Markdown or text source). Nothing downstream ever
    invents a page: the label is built only from the passage's own page fields. The printed
    page (the PDF's own page label) appears only when the PDF defines one that differs."""
    printed = _page_range(
        chunk.get("printed_page_start"), chunk.get("printed_page_end"), "p.", "pp."
    )
    pdf = _page_range(chunk.get("pdf_page_start"), chunk.get("pdf_page_end"), "PDF p.", "PDF pp.")
    if printed and pdf:
        return f"{printed} ({pdf})"
    return printed or pdf or None


def _authors(authors: list[str] | None) -> str:
    if not authors:
        return "Unknown"
    shown = ", ".join(authors[:3])
    return shown + (" et al." if len(authors) > 3 else "")


def format_sources_list(chunks: list[dict]) -> str:
    """The numbered "Sources Used" section appended to an answer: entry i is the passage the
    answer cites as [i], because the list is the citation registry in number order. Empty
    when nothing was shown (a document-list answer, or nothing found, has no sources)."""
    if not chunks:
        return ""
    lines = ["Sources Used:"]
    for i, chunk in enumerate(chunks, 1):
        line = (
            f"[{i}] {_authors(chunk.get('authors'))} ({chunk.get('year') or 'n.d.'}) | "
            f"{chunk.get('title') or 'Untitled'} | Section: {chunk.get('section') or 'Unknown section'}"
        )
        if page := page_label(chunk):
            line += f" | Page: {page}"
        lines.append(line + f" | Chunk: {chunk.get('chunk_id', 'unknown')}")
    return "\n".join(lines)


# The block `format_sources_list` produces, as it sits at the very end of a final answer: a
# blank line, the exact heading, then one `[n] ... | Chunk: id` line per source.
_APPENDED_LIST = re.compile(r"\n\nSources Used:(?:\n\[\d+\] [^\n]* \| Chunk: [^\n]*)+\Z")


def split_appended_sources(answer: str | None) -> tuple[str, str]:
    """A final answer as `(body, appended list)`. The list is the exact block the program
    appended with `format_sources_list` (empty when the answer has none, because it cites no
    passage); the body is what the model wrote. A paragraph of the model's own that happens to
    start with "Sources Used:" is body, not list, so the evaluation judges it."""
    match = _APPENDED_LIST.search(answer or "")
    if not match:
        return (answer or "").rstrip(), ""
    return answer[: match.start()].rstrip(), answer[match.start() :].strip()


# A citation marker such as [3], [ 3 ], [1, 2] or [4-6]. One to three digits, so a bracketed
# year such as [2023] is not a citation.
CITATION_MARKER = re.compile(r"\[\s*(\d{1,3}(?:\s*[,;–-]\s*\d{1,3})*)\s*\]")
_MAX_CITATION_RANGE = 200  # a wider range such as [1-900] is not a citation


def cited_numbers(text: str | None, n_sources: int) -> list[int]:
    """The source numbers `text` cites, sorted: [3], [3, 5], [3,5], [3-5], [3–5], [3][5]. Only
    numbers that exist (1 to `n_sources`) count, so `[9]` with three sources cites nothing."""
    found: set[int] = set()
    for match in CITATION_MARKER.finditer(text or ""):
        for part in re.split(r"[,;]", match.group(1)):
            ends = [int(x) for x in re.split(r"[-–]", part)]
            if len(ends) == 2 and ends[0] <= ends[1]:
                if ends[1] - ends[0] > _MAX_CITATION_RANGE:
                    continue
                found.update(range(ends[0], ends[1] + 1))
            else:
                found.update(ends)
    return sorted(n for n in found if 1 <= n <= n_sources)


# A heading line on its own ("Sources Used:", "## References", "**Sources**"): where a list
# the model wrote itself begins. The program appends its own list after the answer and
# answers are sent back as history, so the same cut also cleans earlier turns.
_SOURCES_HEADING = re.compile(
    r"^[ \t#*_]*(?:sources?[ \t]*used|sources?|references|works cited|bibliography)[ \t#*_:]*$",
    re.IGNORECASE | re.MULTILINE,
)
# A line a sources list is made of: a dash, bullet, number or [number] entry. Blank lines are
# allowed too, so they are checked apart.
_LIST_LINE = re.compile(r"^\s*(?:(?:[-*•–]|\d{1,3}[.)])\s+|\[\s*\d{1,3}\s*\]\s*)\S")


def strip_sources_section(text: str) -> str:
    """The text up to a sources/references heading line, when that heading is followed to the
    end of the text by nothing but list entries and blank lines; unchanged (but trimmed) when
    there is none. A lone "Sources" line with ordinary paragraphs after it is answer text and
    stays. An indented line after an entry belongs to it (a URL wrapped onto the next line).
    The program writes the one true sources list from the citation registry, so a list the
    model wrote could disagree with it."""
    for match in _SOURCES_HEADING.finditer(text):
        in_entry = False
        for line in text[match.end() :].splitlines():
            if _LIST_LINE.match(line):
                in_entry = True
            elif line.strip() and not (in_entry and line[0] in " \t"):
                break
        else:
            return text[: match.start()].rstrip()
    return text.rstrip()
