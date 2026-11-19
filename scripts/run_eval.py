"""Run the evaluation set and print a report, or print the report of saved runs.

    python scripts/run_eval.py run [--corpus corpora/demo/corpus.toml] [--retrieval-only]
                                   [--only KIND_OR_ID ...] [--out runs/NAME.jsonl]
    python scripts/run_eval.py report RUN.jsonl [RUN2.jsonl] [--per-question]

A full run asks every question through the answering pipeline and judges each reply, so it
needs the keys of the model providers named in the setup file (and of any non-local embedding or
rerank providers).
`--retrieval-only` calls no model and no judge and scores only retrieval, which needs no paid
key with the local providers. Run files go under runs/, which git ignores.
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_rag.config import (  # noqa: E402
    REPO_ROOT,
    load_corpus,
    require_api_keys,
    required_api_keys,
    resolve_corpus_path,
)
from agentic_rag.evaluation import runner  # noqa: E402
from agentic_rag.evaluation.report import format_report  # noqa: E402
from agentic_rag.llm.base import ModelError  # noqa: E402
from agentic_rag.store import IndexNotFoundError  # noqa: E402


def _progress(record: dict) -> None:
    status = "skipped" if record.get("skipped") else ("ERROR" if record.get("error") else "done")
    print(f"{record['id']}: {status} {record.get('elapsed_s', 0):.1f}s", file=sys.stderr)


def cmd_run(args) -> int:
    setup_path = resolve_corpus_path(args.corpus)
    config = load_corpus(setup_path)
    if config.eval_set is None or not config.eval_set.is_file():
        print(f"Error: the setup file names no evaluation set file that exists ({config.eval_set})")
        return 1
    try:
        _, entries = runner.load_eval_set(config.eval_set)  # every entry is checked before any call
        entries = runner.select_entries(entries, args.only)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    if not args.retrieval_only:
        require_api_keys(*required_api_keys(config, judging=True))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = "retrieval" if args.retrieval_only else "full"
    out_path = Path(args.out) if args.out else REPO_ROOT / "runs" / f"{stamp}-{config.name}-{suffix}.jsonl"
    try:
        runner.run(
            config,
            entries,
            out_path=out_path,
            retrieval_only=args.retrieval_only,
            setup_path=setup_path,
            eval_set_path=config.eval_set,
            progress=_progress,
        )
    except (IndexNotFoundError, ModelError) as exc:  # nothing ingested, or a model is unreachable: one clear line, not a traceback
        print(f"Error: {exc}")
        return 1
    print(f"run file: {out_path}\n")
    print(format_report([out_path]))
    return 0


def cmd_report(args) -> int:
    if len(args.runs) > 2:
        print("Error: report takes one run file, or two to compare")
        return 1
    print(format_report(args.runs, per_question=args.per_question))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the evaluation set and print its report")
    run.add_argument("--corpus", help="path to a corpus.toml (default: CORPUS_CONFIG, else the demo)")
    run.add_argument("--retrieval-only", action="store_true", help="score retrieval only: no model, no judge")
    run.add_argument("--only", nargs="+", metavar="KIND_OR_ID", help="run only these entry kinds or ids")
    run.add_argument("--out", help="run file to write (default: runs/<time>-<corpus>-<full|retrieval>.jsonl)")
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="print the report of one saved run, or compare two")
    report.add_argument("runs", nargs="+", type=Path, metavar="RUN.jsonl")
    report.add_argument("--per-question", action="store_true", help="add one row per question")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
