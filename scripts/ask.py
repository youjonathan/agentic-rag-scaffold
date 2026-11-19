"""Ask one question and watch the answer being built.

    python scripts/ask.py "What does the framework say about trustworthiness?"
    python scripts/ask.py --corpus corpora/demo/corpus.toml --history chat.json "And its limits?"

Each tool step prints as it happens, then the answer (with its Sources Used list when it
cites a passage), then a status line. `--history` is a JSON file holding earlier turns, a list of
{"role": "user" | "assistant", "content": "..."}. `--trace` also prints every step's full
arguments and result.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_rag.answer.loop import run_conversation_stream  # noqa: E402
from agentic_rag.config import load_corpus, require_api_keys, required_api_keys, resolve_corpus_path  # noqa: E402
from agentic_rag.llm.base import ModelError  # noqa: E402
from agentic_rag.store import IndexNotFoundError  # noqa: E402


def describe_step(entry: dict) -> str:
    """One plain-words line for a tool call, for example
    `read_section(document nist-ai-100-1, "3.1 Risk") -> 4 passages`."""
    op, args = entry["op"], entry["args"]
    if op == "search":
        scope = "every document"
        if args.get("document_ids"):
            ids = args["document_ids"] if isinstance(args["document_ids"], list) else [args["document_ids"]]
            scope = "documents " + ", ".join(ids)
            if args.get("section"):
                scope += f", sections {args['section']!r}"
        shown = f"search({scope})"
    elif op == "read_around":
        shown = f"read_around(passage {args.get('passage')}, window {args.get('window', 1)})"
    elif op == "list_sections":
        shown = f"list_sections(document {args.get('document_id')})"
    elif op == "read_section":
        shown = f'read_section(document {args.get("document_id")}, "{args.get("section")}")'
    else:
        shown = f"{op}({json.dumps(args)})" if args else f"{op}()"

    if not entry["ok"]:
        return f"{shown} -> ERROR ({entry['failure_kind']}): {entry['error']}"
    result = entry["result"]
    if "passages" in result:
        n = len(result["passages"])
        return f"{shown} -> {n} passages" if n else f"{shown} -> found nothing"
    if op == "list_sections":
        n = result["n_sections"]
        return f"{shown} -> {n} sections" if n else f"{shown} -> found nothing"
    return f"{shown} -> {entry['summary']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--corpus", help="path to a corpus.toml (default: CORPUS_CONFIG, else the demo)")
    parser.add_argument("--history", help="JSON file with earlier turns (role/content list)")
    parser.add_argument("--trace", action="store_true", help="print each step's full arguments and result")
    args = parser.parse_args(argv)

    config = load_corpus(resolve_corpus_path(args.corpus))
    require_api_keys(*required_api_keys(config))

    history = json.loads(Path(args.history).read_text(encoding="utf-8")) if args.history else []
    messages = [*history, {"role": "user", "content": args.question}]

    meta = done = None
    try:
        for event in run_conversation_stream(messages, config):
            if event["event"] == "tool_call":
                print(f"step {event['i']}: {describe_step(event)}")
                if args.trace:
                    print(json.dumps({k: event[k] for k in ("args", "result", "error")}, indent=2))
            elif event["event"] == "meta":
                meta = event
            elif event["event"] == "delta":
                print(f"\n{event['text']}\n")
            elif event["event"] == "done":
                done = event
    except (IndexNotFoundError, ModelError) as exc:  # nothing ingested, or the model is unreachable: one clear line, not a traceback
        print(f"Error: {exc}")
        return 1

    rewrite = f'rewritten to "{meta["query"]}"' if meta["condensed"] else "not rewritten"
    cap = ", round cap reached" if done["round_cap_reached"] else ""
    print(f"status: {done['status']}{cap}, {done['rounds']} rounds, {len(done['tool_calls'])} tool calls, question {rewrite}")
    if meta["rerank_degraded"]:
        print("RERANK DEGRADED: the reranker failed; passages are in search order, not ranked.")
    if done["round_cap_reached"]:
        print("ROUND CAP REACHED: the answer may be incomplete.")
    if done["status"] == "no_answer":
        print("NO ANSWER TEXT: the model returned none (the sentence above says why).")
    if done["status"] == "refused":
        print("REFUSED: the model refused to answer.")
    if done["truncated"]:
        print("ANSWER CUT OFF: it ran out of room (raise max_tokens in the setup file).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
