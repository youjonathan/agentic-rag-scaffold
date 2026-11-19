"""Run an evaluation set through the pipeline and write one JSONL run file.

Everything the report says comes from this file, so a run record keeps what is needed to
re-score or audit it: the answer, the tool trace, the numbered sources, the judge's labels.
The run is in-process: `answer_fn` is called directly (default: the answering service), and
the judge is a plain function from prompt text to reply text. Tests inject fakes for both, so
nothing here touches the network on its own.

Scores per entry are True / False, or None when the score does not apply to that entry; the
report counts only the entries a score applies to. An entry whose answer or judge call fails
is recorded with its error and the run goes on; its applicable scores count as not passed.
Except a `ModelUnavailableError` (a missing key, an unreachable server, a model that is not
pulled): that stops the whole run, since every later entry would fail the same way.
"""

import hashlib
import json
import subprocess
import time
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from agentic_rag.answer.prompt import cited_numbers, split_appended_sources
from agentic_rag.config import REPO_ROOT, CorpusConfig
from agentic_rag.evaluation import judge
from agentic_rag.llm.base import ModelUnavailableError

KINDS = ("single_passage", "multi_step", "document_list", "follow_up", "not_covered")
CLASSES = ("answerable", "not_covered")

# A turn with one of these statuses has no reply to judge: the answer is a fixed sentence the
# program wrote, which must never count as a decline, a correct answer or an answer.
_NO_REPLY = ("no_answer", "refused")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "“": '"', "”": '"'})
_HEAD_CHARS = 200  # how much of each source's text a run record keeps
_PAGE_FIELDS = ("pdf_page_start", "pdf_page_end", "printed_page_start", "printed_page_end")


# --- the evaluation set ---------------------------------------------------------------------


def _bad(path, name, field: str, problem: str):
    raise ValueError(f"{path}: entry {name}: field '{field}' {problem}")


def _check_entry(path, i: int, entry, tool_names: frozenset[str]) -> None:
    """Raise ValueError naming the entry and the field when `entry` is malformed. Everything
    a run reads from an entry is checked here, so a typo fails before the first paid call
    and not in the middle of the run."""
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: entry #{i} must be an object (got {type(entry).__name__})")
    name = entry["id"] if isinstance(entry.get("id"), str) and entry["id"].strip() else f"#{i}"
    for field in ("id", "question", "kind", "class"):
        if not isinstance(entry.get(field), str) or not entry[field].strip():
            _bad(path, name, field, "must be a non-empty string")
    if entry["kind"] not in KINDS:
        _bad(path, name, "kind", f"must be one of {', '.join(KINDS)} (got {entry['kind']!r})")
    if entry["class"] not in CLASSES:
        _bad(path, name, "class", f"must be one of {', '.join(CLASSES)} (got {entry['class']!r})")

    history = entry.get("history")
    if history is not None:
        turns_ok = isinstance(history, list) and all(
            isinstance(t, dict)
            and t.get("role") in ("user", "assistant")
            and isinstance(t.get("content"), str)
            for t in history
        )
        if not turns_ok:
            _bad(path, name, "history", 'must be a list of {"role": "user"|"assistant", "content": text}')
    if entry["kind"] == "follow_up" and not history:
        _bad(path, name, "history", "is required for a follow_up entry (it only makes sense with earlier turns)")

    if "gold_answer" in entry and not isinstance(entry["gold_answer"], str):
        _bad(path, name, "gold_answer", "must be a string")
    for field in ("expected_document_ids", "expect_tools"):
        value = entry.get(field)
        if value is not None and not (
            isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value)
        ):
            _bad(path, name, field, "must be a list of non-empty strings")
    unknown = [t for t in entry.get("expect_tools") or [] if t not in tool_names]
    if unknown:
        _bad(path, name, "expect_tools", f"names unknown tool(s) {unknown}; tools are {sorted(tool_names)}")

    passages = entry.get("expected_passages")
    if passages is not None:
        if not isinstance(passages, list):
            _bad(path, name, "expected_passages", "must be a list")
        for k, item in enumerate(passages):
            where = f"expected_passages[{k}]"
            if not isinstance(item, dict):
                _bad(path, name, where, "must be an object")
            for field in ("document_id", "contains"):
                if not isinstance(item.get(field), str) or not item[field].strip():
                    _bad(path, name, f"{where}.{field}", "must be a non-empty string")
            page = item.get("pdf_page")
            if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
                _bad(path, name, f"{where}.pdf_page", "must be a positive integer (1-based file position)")

    minimum = entry.get("min_tool_calls")
    if minimum is not None and (isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1):
        _bad(path, name, "min_tool_calls", f"must be a positive integer (got {minimum!r})")


def load_eval_set(path: str | Path) -> tuple[dict, list[dict]]:
    """`(header, entries)` from an evaluation-set file. Every entry is checked up front
    (required fields, types, known kind, class and tool names, unique ids) and a bad one
    raises ValueError naming the entry and the field, before anything is run. Deeper checks
    (do the documents and phrases exist) belong to the test that validates the shipped set
    against its documents."""
    # lazy: the tool names are the answer tools' own
    from agentic_rag.answer.tools import ALLOWED_ARGS

    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON ({exc})") from None
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: 'entries' must be a non-empty list")
    if not isinstance(data.get("header", {}), dict):
        raise ValueError(f"{path}: 'header' must be an object")
    tool_names = frozenset(ALLOWED_ARGS)
    seen: set[str] = set()
    for i, entry in enumerate(entries):
        _check_entry(path, i, entry, tool_names)
        if entry["id"] in seen:
            raise ValueError(f"{path}: duplicate entry id {entry['id']!r}")
        seen.add(entry["id"])
    return data.get("header", {}), entries


def select_entries(entries: list[dict], only: list[str] | None) -> list[dict]:
    """Entries whose kind or id is in `only` (everything when `only` is empty). A value that
    names neither a kind nor an id is an error, so a typo does not silently run nothing."""
    if not only:
        return entries
    known = {e["id"] for e in entries} | {e["kind"] for e in entries}
    unknown = [value for value in only if value not in known]
    if unknown:
        raise ValueError(f"--only: no entry id or kind named {', '.join(unknown)}")
    return [e for e in entries if e["id"] in only or e["kind"] in only]


# --- citations and passage matching -----------------------------------------------------------


def answer_body(answer: str | None) -> str:
    """The answer without the "Sources Used:" list the program appends: what the model wrote."""
    return split_appended_sources(answer)[0]


def parse_cited(answer: str | None, n_sources: int) -> list[int]:
    """Citation numbers used in the answer body (the text before the "Sources Used:" block):
    [3], [3, 5], [3,5], [3-5], [3–5], [3][5]. Only numbers that exist as sources count, and a
    range wider than 200 is not a citation (see `agentic_rag.answer.prompt.cited_numbers`)."""
    return cited_numbers(answer_body(answer), n_sources)


def normalize_text(text: str) -> str:
    """Text as compared with an expected phrase: compatibility-normalized (PDF ligatures such as
    "fi" become letters), curly quotes straightened, whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text or "").translate(_QUOTES)
    return " ".join(text.split())


def passage_matches(chunk: dict, expected: dict) -> bool:
    """Does `chunk` (a passage dict) satisfy an `expected_passages` item? Same document, the
    phrase in the text, and, when the item names a `pdf_page`, that page inside the chunk's
    page range. A chunk with no page fields (a Markdown or text source) never matches an item
    that names a page."""
    if chunk.get("document_id") != expected.get("document_id"):
        return False
    if normalize_text(expected["contains"]) not in normalize_text(chunk.get("chunk_text", "")):
        return False
    page = expected.get("pdf_page")
    if page is None:
        return True
    start, end = chunk.get("pdf_page_start"), chunk.get("pdf_page_end")
    return start is not None and end is not None and start <= page <= end


# --- scoring ---------------------------------------------------------------------------------


def distinct_successful_calls(trace: list[dict]) -> set[tuple]:
    """The successful calls of a trace, each `(op, arguments)` once. The same op with the same
    arguments is one call however often it ran, and a failed call is not counted: neither
    adds a step of work toward `min_tool_calls`."""
    return {
        (t["op"], json.dumps(t.get("args"), sort_keys=True, default=str))
        for t in trace
        if t["ok"]
    }


def score_entry(
    entry: dict,
    *,
    chunks: list[dict],
    answer: str | None,
    trace: list[dict],
    status: str | None,
    terminal: dict | None,
    correctness: dict | None,
    round_cap_reached: bool = False,
) -> dict:
    """Every score for one entry of a full run. Whether a score applies comes from the entry
    alone (None when it does not), so an entry that failed counts as not passed, never as
    absent. `terminal` / `correctness` are the judge's dicts, None when not obtained."""
    docs = entry.get("expected_document_ids") or []
    passages = entry.get("expected_passages") or []
    no_reply = status in _NO_REPLY
    label = terminal["label"] if terminal and not no_reply else None
    scores: dict = {}

    scores["retrieval_hit"] = any(c.get("document_id") in docs for c in chunks) if docs else None
    if passages:
        matched = {i + 1 for i, c in enumerate(chunks) if any(passage_matches(c, p) for p in passages)}
        scores["passage_hit"] = bool(matched)
        scores["cited_right_passage"] = bool(matched & set(parse_cited(answer, len(chunks))))
    else:
        scores["passage_hit"] = scores["cited_right_passage"] = None
    scores["answered_when_answerable"] = (
        label == "answered" if entry["class"] == "answerable" else None
    )
    # A reply that declined cannot be correct, so it is not sent to the judge as "correct".
    if entry.get("gold_answer"):
        scores["correct"] = bool(correctness) and not no_reply and correctness["verdict"] == "correct"
    else:
        scores["correct"] = None
    scores["declined_when_not_covered"] = (
        label == "declined" if entry["class"] == "not_covered" else None
    )
    expect_tools = entry.get("expect_tools") or []
    scores["used_expected_tool"] = (
        any(t["op"] in expect_tools and t["ok"] for t in trace) if expect_tools else None
    )
    minimum = entry.get("min_tool_calls")
    scores["met_min_tool_calls"] = len(distinct_successful_calls(trace)) >= minimum if minimum else None
    scores["round_cap"] = round_cap_reached
    return scores


def retrieval_scores(entry: dict, chunks: list[dict]) -> dict:
    """The two scores a retrieval-only run can give; every other score is None."""
    docs = entry.get("expected_document_ids") or []
    passages = entry.get("expected_passages") or []
    return {
        "retrieval_hit": any(c.get("document_id") in docs for c in chunks) if docs else None,
        "passage_hit": (
            any(passage_matches(c, p) for c in chunks for p in passages) if passages else None
        ),
    }


# --- the run ---------------------------------------------------------------------------------


def _sources(chunks: list[dict]) -> list[dict]:
    """The numbered sources of an answer as a run record keeps them: ids, page fields and a
    short head of the text (the full text is not needed to audit a score)."""
    out = []
    for n, chunk in enumerate(chunks, start=1):
        record = {"n": n, "document_id": chunk.get("document_id"), "chunk_id": chunk.get("chunk_id")}
        record.update({k: chunk[k] for k in _PAGE_FIELDS if chunk.get(k) is not None})
        record["text_head"] = normalize_text(chunk.get("chunk_text", ""))[:_HEAD_CHARS]
        out.append(record)
    return out


def _trace(tool_calls) -> list[dict]:
    """The executed tool calls as `{op, ok, args}`. The service reports them as a list of
    call records; anything else (a bare count) carries no trace."""
    if not isinstance(tool_calls, list):
        return []
    return [
        {"op": t.get("op"), "ok": bool(t.get("ok")), "args": t.get("args")}
        for t in tool_calls
        if isinstance(t, dict)
    ]


def _judge_question(entry: dict) -> str:
    """The question as the judge sees it: a follow-up is shown with its earlier turns, since
    "Why does it happen?" alone tells the judge nothing."""
    history = entry.get("history") or []
    if not history:
        return entry["question"]
    turns = " ".join(f"{t['role']}: {t['content']}" for t in history)
    return f"(follow-up question; earlier in the conversation: {turns}) {entry['question']}"


def _error_text(stage: str, exc: Exception) -> str:
    return f"{stage}: {type(exc).__name__}: {exc}"[:300]


def _run_entry_full(entry, config, answer_fn, judge_fn) -> dict:
    messages = [*(entry.get("history") or []), {"role": "user", "content": entry["question"]}]
    started = time.perf_counter()
    try:
        result = answer_fn(messages, config)
    except ModelUnavailableError:
        raise  # the model cannot be used at all: stop the run, do not record 100 failed entries
    except Exception as exc:
        record = {
            "answer": None, "status": None, "round_cap_reached": False, "sources": [], "trace": [],
            "error": _error_text("answer", exc),
        }
        chunks: list[dict] = []
        result = {}
    else:
        chunks = list(result.get("chunks") or [])
        record = {
            "answer": result.get("answer"),
            "status": result.get("status"),
            "round_cap_reached": bool(result.get("round_cap_reached")),
            "rounds": result.get("rounds"),
            "sources": _sources(chunks),
            "trace": _trace(result.get("tool_calls")),
            "condensed": result.get("condensed"),
            "query": result.get("query"),
            "rerank_degraded": bool(result.get("rerank_degraded")),
            "usage": result.get("usage"),
            "error": None,
        }
    record["elapsed_s"] = round(time.perf_counter() - started, 3)

    terminal = correctness = None
    answer = record["answer"]
    if record["status"] in _NO_REPLY:
        # Not sent to the judge: there is no reply, only the program's fixed sentence. The
        # entry stays in every denominator and does not pass.
        record["not_judged"] = f"the turn ended with status '{record['status']}': no reply to judge"
    elif record["error"] is None:
        try:
            # The judge reads what the model wrote, not the program's appended source list.
            body = answer_body(answer)
            terminal = judge.judge_terminal(_judge_question(entry), body, judge_fn)
            if entry.get("gold_answer") and terminal["label"] != "declined":
                correctness = judge.judge_correctness(
                    _judge_question(entry), body, entry["gold_answer"], judge_fn
                )
        except ModelUnavailableError:
            raise
        except Exception as exc:
            record["error"] = _error_text("judge", exc)
    record["terminal"] = terminal
    record["correctness"] = correctness
    record["score"] = score_entry(
        entry,
        chunks=chunks,
        answer=answer,
        trace=record["trace"],
        status=record["status"],
        terminal=terminal,
        correctness=correctness,
        round_cap_reached=record["round_cap_reached"],
    )
    record["cited"] = parse_cited(answer, len(chunks))
    return record


def _retrieval_skip_reason(entry: dict) -> str | None:
    if entry["kind"] == "document_list":
        return "document-list question: answered from the list, not from passages"
    if entry["class"] == "not_covered":
        return "not-covered question: nothing to retrieve"
    if not (entry.get("expected_document_ids") or entry.get("expected_passages")):
        return "no expected documents or passages"
    return None


def _run_entry_retrieval(entry, config, retrieve_fn, client) -> dict:
    reason = _retrieval_skip_reason(entry)
    if reason:
        return {
            "skipped": reason,
            "error": None,
            "sources": [],
            "score": {"retrieval_hit": None, "passage_hit": None},
        }
    started = time.perf_counter()
    try:
        chunks = list(retrieve_fn(client, entry["question"], config))
    except Exception as exc:
        record = {"sources": [], "error": _error_text("retrieve", exc), "rerank_degraded": False}
        chunks = []
    else:
        # A failed reranker returns fused-search order and stamps each passage; without this
        # a broken reranker would make a retrieval-only run look like a working one.
        record = {
            "sources": _sources(chunks),
            "error": None,
            "rerank_degraded": any(c.get("rerank_degraded") for c in chunks),
        }
    record["elapsed_s"] = round(time.perf_counter() - started, 3)
    record["score"] = retrieval_scores(entry, chunks)
    # A follow-up is searched with its raw wording (no rewrite, no model), so its score is
    # lower than a full run would give; the record says so.
    record["raw_follow_up"] = bool(entry.get("history"))
    return record


def _sha256_file(path: Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path and path.is_file() else None


def _canonical_sha256(obj) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT,
            check=False, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return (proc.stdout.strip() or None) if proc.returncode == 0 else None


def _header(config, entries, *, retrieval_only, setup_path, eval_set_path, now) -> dict:
    eval_sha = _sha256_file(eval_set_path) or _canonical_sha256(entries)
    return {
        "record": "header",
        "run_id": now.strftime("%Y%m%dT%H%M%SZ"),
        "started_at": now.isoformat(),
        "corpus": config.name,
        "git_commit": _git_commit(),
        "eval_set_sha256": eval_sha,
        "setup_sha256": _sha256_file(setup_path),
        "retrieval_only": retrieval_only,
        "n_entries": len(entries),
        "models": {
            "answer": None if retrieval_only else config.generation.model,
            "condense": None if retrieval_only else config.condense.model,
            "judge": None if retrieval_only else config.judge.model,
            "embedding": config.embedding.model,
            "rerank": config.rerank.model,
        },
        "providers": {"embedding": config.embedding.provider, "rerank": config.rerank.provider},
        "prompts": {
            "terminal_sha256": hashlib.sha256(judge.TERMINAL_PROMPT.encode()).hexdigest(),
            "correctness_sha256": hashlib.sha256(judge.CORRECTNESS_PROMPT.encode()).hexdigest(),
        },
    }


def run(
    config: CorpusConfig,
    entries: list[dict],
    *,
    answer_fn: Callable[[list[dict], CorpusConfig], dict] | None = None,
    judge_fn: Callable[[str], str] | None = None,
    out_path: str | Path,
    retrieval_only: bool = False,
    retrieve_fn: Callable | None = None,
    qdrant_client=None,
    setup_path: str | Path | None = None,
    eval_set_path: str | Path | None = None,
    now: datetime | None = None,
    progress: Callable[[dict], None] | None = None,
) -> Path:
    """Run `entries`, writing `out_path` (a JSONL file: a header line, then one line per
    entry, flushed as each finishes so a crash keeps the finished entries). Returns the path.

    `answer_fn(messages, config)` returns the answering service's result dict (default:
    `agentic_rag.answer.service.answer_conversation`); `judge_fn(prompt)` returns the judge's reply
    text (default: the `[judge]` model via `agentic_rag.evaluation.judge.default_judge_fn`). With
    `retrieval_only`, neither is used: `retrieve_fn(client, question, config)` (default
    `agentic_rag.retrieval.retrieve`) is scored for retrieval only, so a run needs no model and no
    paid key with the local providers. Defaults are imported lazily."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    setup = Path(setup_path) if setup_path else (config.root / "corpus.toml")
    header = _header(
        config, entries, retrieval_only=retrieval_only, setup_path=setup,
        eval_set_path=Path(eval_set_path) if eval_set_path else config.eval_set,
        now=now or datetime.now(UTC),
    )

    if retrieval_only:
        if retrieve_fn is None:
            from agentic_rag.answer.service import default_qdrant_client
            from agentic_rag.retrieval import retrieve

            retrieve_fn = retrieve
            qdrant_client = qdrant_client or default_qdrant_client(config)
    else:
        if answer_fn is None:
            from agentic_rag.answer.service import answer_conversation as answer_fn
        if judge_fn is None:
            from agentic_rag.llm.registry import get_model

            judge_fn = judge.default_judge_fn(get_model(config.judge), max_tokens=config.judge.max_tokens)

    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(header) + "\n")
        handle.flush()
        for entry in entries:
            if retrieval_only:
                body = _run_entry_retrieval(entry, config, retrieve_fn, qdrant_client)
            else:
                body = _run_entry_full(entry, config, answer_fn, judge_fn)
            record = {
                "record": "entry",
                "id": entry["id"],
                "kind": entry["kind"],
                "class": entry["class"],
                "question": entry["question"],
                "has_history": bool(entry.get("history")),
                "min_tool_calls": entry.get("min_tool_calls"),
                **body,
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            if progress:
                progress(record)
    return out_path
