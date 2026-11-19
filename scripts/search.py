"""Search-only command line: hybrid search and rerank, no model call for an answer.

    python scripts/search.py --corpus corpora/demo/corpus.toml "your question" [--top-n 5]
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_rag.answer.prompt import page_label  # noqa: E402  (imports only agentic_rag.config: light)
from agentic_rag.config import (  # noqa: E402
    api_key,
    load_corpus,
    require_api_keys,
    required_api_keys,
    resolve_corpus_path,
)
from agentic_rag.retrieval import retrieve  # noqa: E402
from agentic_rag.retrieval.qdrant_retry import RetryingClient  # noqa: E402
from agentic_rag.retrieval.rerank import rerank_degraded  # noqa: E402
from agentic_rag.store import IndexNotFoundError, get_client, require_collection  # noqa: E402

DEGRADED_LINE = "RERANK DEGRADED: results are in fused-search order, not reranked"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--corpus", help="path to a corpus.toml (default: CORPUS_CONFIG or the demo)")
    parser.add_argument("--top-n", type=int, help="passages to show (default: the setup file's)")
    parser.add_argument("--document-id", action="append", help="only this document; repeatable")
    args = parser.parse_args(argv)

    config = load_corpus(resolve_corpus_path(args.corpus))
    # No answering model here, and a Cohere reranker without a key degrades visibly (below).
    require_api_keys(*required_api_keys(config, answering=False, rerank=False))
    if config.rerank.provider == "cohere" and not api_key("COHERE_API_KEY"):
        print("Note: COHERE_API_KEY is not set; the rerank step will degrade.", file=sys.stderr)

    try:
        client = get_client(config.qdrant)
        require_collection(client, config.qdrant.collection)
    except IndexNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    # `get_client` returns the plain client: wrap a server client once, never a local one.
    if config.qdrant.url:
        client = RetryingClient(client, config.qdrant.timeout_retries)

    if args.top_n:
        config = replace(config, rerank=replace(config.rerank, top_n=args.top_n))

    passages = retrieve(client, args.question, config, document_ids=args.document_id)
    if rerank_degraded(passages):
        print(DEGRADED_LINE)
    if not passages:
        print("No passages found.")
    for rank, passage in enumerate(passages, start=1):
        score = passage.get("rerank_score", passage.get("rrf_score"))
        label = page_label(passage)
        print(
            f"{rank}. score={score:.4f}  {passage.get('title') or passage['document_id']}"
            f"  | {passage['section']}" + (f"  | {label}" if label else "")
        )
        print(f"   {passage['chunk_text'][:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
