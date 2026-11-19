"""What the tools share within one conversational turn: the citation registry, the
memoized searches, and the seam to the retrieval and catalog functions."""

from dataclasses import dataclass, field
from types import SimpleNamespace

from agentic_rag.answer.prompt import page_label
from agentic_rag.config import CorpusConfig


def default_ops() -> SimpleNamespace:
    """The real retrieval and catalog functions, gathered in one object so a test can hand
    the turn fakes instead (the same names, the same signatures). Imported here, not at the
    top of the module, so importing the answer code needs neither Qdrant nor the catalog."""
    from agentic_rag import catalog
    from agentic_rag.retrieval import navigate
    from agentic_rag.retrieval.rerank import rerank, rerank_degraded
    from agentic_rag.retrieval.search import hybrid_search

    return SimpleNamespace(
        hybrid_search=hybrid_search,
        rerank=rerank,
        rerank_degraded=rerank_degraded,
        get_neighbors=navigate.get_neighbors,
        list_sections=navigate.list_sections,
        get_section=navigate.get_section,
        build_catalog=catalog.build_catalog,
        CatalogError=catalog.CatalogError,
        count=catalog.count,
        list_documents=catalog.list_documents,
        distinct_values=catalog.distinct_values,
        get_record=catalog.get_record,
        describe=catalog.describe,
    )


class CitationRegistry:
    """The per-turn ordered list of every passage shown to the model. A passage keeps its
    number when shown again (deduplicated by `chunk_id`), so `[n]` in the answer always
    equals entry n of `sources`, which is also the order of the final "Sources Used" list."""

    def __init__(self) -> None:
        self.sources: list[dict] = []
        self._number_by_chunk_id: dict[str, int] = {}

    def add(self, chunk: dict, *, from_search: bool = False) -> int:
        """The passage's number, registering it first if it is new. A passage first read
        and later found by a search is stored with the search's copy, which carries the
        rerank score and any `rerank_degraded` flag."""
        chunk_id = chunk.get("chunk_id")
        n = self._number_by_chunk_id.get(chunk_id)
        if n is None:
            self.sources.append(chunk)
            n = len(self.sources)
            self._number_by_chunk_id[chunk_id] = n
        elif from_search:
            self.sources[n - 1] = chunk
        return n

    def chunk_for(self, n) -> dict | None:
        """The passage numbered `n`, or None when `n` is not a number shown this turn."""
        if isinstance(n, int) and not isinstance(n, bool) and 1 <= n <= len(self.sources):
            return self.sources[n - 1]
        return None


def passage_view(n: int, chunk: dict, *, relevance: float | None = None) -> dict:
    """The passage as the model sees it (and the trace records it); the same for search and
    reads. `n` is the citation number. `page` is present only when the passage has one:
    the model must never be handed a page that does not exist."""
    passage = {
        "n": n,
        "title": chunk.get("title"),
        "authors": chunk.get("authors"),
        "year": chunk.get("year"),
        "section": chunk.get("section"),
        "source_type": chunk.get("source_type"),
        "document_id": chunk.get("document_id"),
        "relevance_score": relevance,
        "chunk_text": chunk.get("chunk_text"),
    }
    if page := page_label(chunk):
        passage["page"] = page
    return passage


@dataclass
class TurnState:
    qdrant: object  # the Qdrant client, shared for the whole turn
    config: CorpusConfig
    ops: SimpleNamespace  # retrieval and catalog functions: `default_ops()` or a test's fakes
    query: str  # what `search` searches: the user's latest question, standing alone
    registry: CitationRegistry = field(default_factory=CitationRegistry)
    # scope -> {"passages": [...], "candidates_n": int}. Scope is None for the whole set,
    # else (sorted document ids, sorted headings).
    searches: dict = field(default_factory=dict)
    rerank_degraded: bool = False

    def run_search(self, scope: tuple | None) -> dict:
        """Search and rerank once per distinct scope in a turn. The same scope again returns
        the identical passages with the same numbers: it costs nothing, and the model cannot
        change what the answer cites by repeating itself."""
        if scope not in self.searches:
            filters = {}
            if scope is not None:
                ids, headings = scope
                filters = {"document_ids": list(ids), "section": list(headings) or None}
            candidates = self.ops.hybrid_search(self.qdrant, self.query, self.config, **filters)
            chunks = self.ops.rerank(self.query, candidates, self.config.rerank)
            self.rerank_degraded = self.rerank_degraded or self.ops.rerank_degraded(chunks)
            passages = [
                passage_view(
                    self.registry.add(chunk, from_search=True),
                    chunk,
                    relevance=chunk.get("rerank_score"),
                )
                for chunk in chunks
            ]
            self.searches[scope] = {"passages": passages, "candidates_n": len(candidates)}
        return self.searches[scope]

    @property
    def retrieved(self) -> int:
        """Candidates fetched by all searches this turn, before reranking."""
        return sum(s["candidates_n"] for s in self.searches.values())
