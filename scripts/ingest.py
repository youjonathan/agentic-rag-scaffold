"""Ingest a document set into its Qdrant collection.

    python scripts/ingest.py --corpus corpora/demo/corpus.toml [--rebuild]

Safe to run again: the same passages overwrite the same points. `--rebuild` drops the
collection first (needed after changing the embedding model or `dims`, or after editing a
document).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_rag.config import load_corpus, require_api_keys, required_api_keys, resolve_corpus_path  # noqa: E402
from agentic_rag.ingest.pipeline import ingest_corpus  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--corpus", help="path to a corpus.toml (default: $CORPUS_CONFIG or the demo)")
    parser.add_argument("--rebuild", action="store_true", help="drop and recreate the collection first")
    args = parser.parse_args()

    config = load_corpus(resolve_corpus_path(args.corpus))
    # Only the dense provider needs a key here; BM25 and local models run on this machine.
    require_api_keys(*required_api_keys(config, answering=False, rerank=False))
    ingest_corpus(config, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
