"""Turn saved run files into a plain-text report.

Every number is printed as `passed/denominator`, where the denominator counts only the
entries the score applies to ("correct 9/13" means 13 questions had a reference answer and 9
replies matched it). There is no bare percentage anywhere: a percentage hides how few
questions stand behind it. Counts that are not scores say what they were counted over
("median 2, max 5 over 24 questions").

Comparing runs puts them side by side and says when their settings differ (models,
providers, evaluation set, judge prompts), so two unlike runs are not read as a trend.
"""

import json
import statistics
from pathlib import Path

from agentic_rag.evaluation.runner import KINDS

SCORE_LABELS = {
    "retrieval_hit": "retrieved a source from an expected document",
    "passage_hit": "retrieved an expected passage",
    "cited_right_passage": "cited the right passage",
    "answered_when_answerable": "answered when answerable",
    "correct": "correct",
    "declined_when_not_covered": "declined when not covered",
    "used_expected_tool": "used an expected tool when one was expected",
    "met_min_tool_calls": "made the distinct successful tool calls it needed",
}
# Header settings whose difference makes two runs unlike: (label, path into the header).
_COMPARED = (
    ("answer model", ("models", "answer")),
    ("condense model", ("models", "condense")),
    ("judge model", ("models", "judge")),
    ("embedding model", ("models", "embedding")),
    ("rerank model", ("models", "rerank")),
    ("embedding provider", ("providers", "embedding")),
    ("rerank provider", ("providers", "rerank")),
    ("evaluation set", ("eval_set_sha256",)),
    ("number of entries run", ("n_entries",)),
    ("setup file", ("setup_sha256",)),
    ("judge prompts", ("prompts",)),
    ("retrieval-only", ("retrieval_only",)),
)


def read_run(path: str | Path) -> tuple[dict, list[dict]]:
    """`(header, entry records)` of a run file."""
    with open(path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records or records[0].get("record") != "header":
        raise ValueError(f"{path}: not a run file (no header line)")
    return records[0], [r for r in records[1:] if r.get("record") == "entry"]


def _tally(entries: list[dict], key: str) -> list[int] | None:
    """`[passed, denominator]` of one score over `entries`; None when it applies to none."""
    values = [e["score"][key] for e in entries if e.get("score", {}).get(key) is not None]
    return [sum(values), len(values)] if values else None


def _min_calls_label(entries: list[dict]) -> str:
    minimums = {e["min_tool_calls"] for e in entries if e.get("min_tool_calls")}
    if len(minimums) == 1:
        return f"needed {minimums.pop()}+ distinct successful tool calls and made them"
    return "needed several distinct successful tool calls and made them"


def _score_label(key: str, entries: list[dict], kind: str | None) -> str:
    if key == "met_min_tool_calls":
        return _min_calls_label(entries)
    if key == "used_expected_tool" and kind == "document_list":
        return "used a document-list lookup when expected"
    return SCORE_LABELS[key]


def summarize(run_path: str | Path) -> dict:
    """The numbers of one run as a dict. Scores are `[passed, denominator]` pairs, present only
    when they apply to at least one entry; `by_kind` repeats them per kind."""
    header, entries = read_run(run_path)
    n = len(entries)
    skipped = [e for e in entries if e.get("skipped")]
    ran = [e for e in entries if not e.get("skipped") and not (e.get("error") or "").startswith(("answer:", "retrieve:"))]
    full_run = not header.get("retrieval_only")
    kinds = [k for k in KINDS if any(e["kind"] == k for e in entries)]
    kinds += sorted({e["kind"] for e in entries} - set(kinds))

    scores: dict = {}
    for key in SCORE_LABELS:
        overall = _tally(entries, key)
        if overall is None:
            continue
        scores[key] = {
            "label": _score_label(key, entries, None),
            "overall": overall,
            "by_kind": {
                k: {"label": _score_label(key, [e for e in entries if e["kind"] == k], k), "score": t}
                for k in kinds
                if (t := _tally([e for e in entries if e["kind"] == k], key))
            },
        }

    calls = [len(e["trace"]) for e in ran if full_run]
    follow_ups = [e for e in ran if e.get("has_history")]
    labels = [e["terminal"]["label"] for e in entries if e.get("terminal")]
    return {
        "header": header,
        "n_entries": n,
        "kinds": {k: sum(e["kind"] == k for e in entries) for k in kinds},
        "skipped": len(skipped),
        "errors": sum(1 for e in entries if e.get("error")),
        "judge_errors": sum(1 for e in entries if (e.get("error") or "").startswith("judge:")),
        "scores": scores,
        "labels": {label: labels.count(label) for label in ("answered", "declined", "partial")},
        "n_judged": len(labels),
        "ran": len(ran),
        "round_cap": sum(bool(e["score"].get("round_cap")) for e in ran) if full_run else None,
        "no_answer": sum(e.get("status") == "no_answer" for e in ran) if full_run else None,
        "refused": sum(e.get("status") == "refused" for e in ran) if full_run else None,
        # Counted for both run types: a retrieval-only run can hide a broken reranker too.
        "rerank_degraded": sum(bool(e.get("rerank_degraded")) for e in ran),
        "follow_ups": len(follow_ups) if full_run else None,
        "rewritten": sum(bool(e.get("condensed")) for e in follow_ups) if full_run else None,
        "tool_calls": (
            {"median": statistics.median(calls), "max": max(calls), "n": len(calls)} if calls else None
        ),
    }


def _frac(pair: list[int] | None) -> str:
    return "-" if pair is None else f"{pair[0]}/{pair[1]}"


def _table(rows: list[list[str]], indent: str = "  ") -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [indent + "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]


def _lookup(header: dict, path: tuple[str, ...]):
    value = header
    for part in path:
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _short(value) -> str:
    text = "-" if value is None else str(value)
    return text[:12] if len(text) == 64 else text  # a sha256 is shown by its first 12 characters


def _differences(summaries: list[dict], names: list[str]) -> list[str]:
    """One line per compared setting whose value is not the same in every run."""
    lines = []
    for label, path in _COMPARED:
        values = [_lookup(s["header"], path) for s in summaries]
        if any(v != values[0] for v in values[1:]):
            shown = ", ".join(f"{name} {_short(v)}" for name, v in zip(names, values, strict=True))
            lines.append(f"{label} ({shown})")
    return lines


def _count_rows(summaries: list[dict]) -> list[list[str]]:
    def pair(s, key, over_key):
        return "-" if s[key] is None else f"{s[key]}/{s[over_key]}"

    rows = [
        ["entries errored", *[f"{s['errors']}/{s['n_entries']}" for s in summaries]],
        ["  of which judge errors", *[f"{s['judge_errors']}/{s['n_entries']}" for s in summaries]],
        ["entries skipped", *[f"{s['skipped']}/{s['n_entries']}" for s in summaries]],
        ["reached the round cap", *[pair(s, "round_cap", "ran") for s in summaries]],
        ["no answer text from the model", *[pair(s, "no_answer", "ran") for s in summaries]],
        ["refused by the model", *[pair(s, "refused", "ran") for s in summaries]],
        ["rerank degraded", *[pair(s, "rerank_degraded", "ran") for s in summaries]],
        ["follow-ups rewritten", *[pair(s, "rewritten", "follow_ups") for s in summaries]],
    ]
    calls = [
        "-" if s["tool_calls"] is None
        else f"median {s['tool_calls']['median']:g}, max {s['tool_calls']['max']} over {s['tool_calls']['n']} questions"
        for s in summaries
    ]
    rows.append(["tool calls per question (every call, repeats and failures included)", *calls])
    labels = [
        "-" if not s["n_judged"]
        else ", ".join(f"{k} {v}/{s['n_judged']}" for k, v in s["labels"].items())
        for s in summaries
    ]
    rows.append(["reply labels (judged replies)", *labels])
    return [r for r in rows if any(c != "-" for c in r[1:])]


def _cell(entry: dict | None) -> str:
    """One run's result for one question, as short flags."""
    if entry is None:
        return "-"
    if entry.get("skipped"):
        return "skipped"
    score = entry["score"]

    def flag(key, yes, no):
        return "-" if score.get(key) is None else (yes if score[key] else no)

    parts = [
        flag("retrieval_hit", "doc", "NODOC"),
        flag("passage_hit", "passage", "NOPASSAGE"),
        flag("cited_right_passage", "cited", "NOCITE"),
        flag("correct", "ok", "WRONG"),
    ]
    label = (entry.get("terminal") or {}).get("label")
    parts.append({"answered": "ans", "declined": "decl", "partial": "part"}.get(label, "-"))
    if "trace" in entry:
        parts.append(f"t{len(entry['trace'])}")
    if entry.get("error"):
        parts.append("ERROR")
    return " ".join(parts)


def format_report(run_paths: list[str | Path], per_question: bool = False) -> str:
    """The text report for one run, or several side by side. `per_question` adds one row per
    question with a short flag string per run."""
    runs = [read_run(p) for p in run_paths]
    summaries = [summarize(p) for p in run_paths]
    names = [chr(ord("A") + i) for i in range(len(runs))] if len(runs) > 1 else [""]
    heads = [f"run {n}".strip() for n in names]
    out: list[str] = []

    for name, s in zip(heads, summaries, strict=True):
        h = s["header"]
        kinds = ", ".join(f"{k} {v}" for k, v in s["kinds"].items())
        out.append(f"{name}: {h['run_id']}  corpus {h['corpus']}  commit {_short(h.get('git_commit'))[:7]}"
                   f"  {'retrieval only' if h.get('retrieval_only') else 'full run'}")
        out.append(f"   {s['n_entries']} entries ({kinds})")
        models = h.get("models", {})
        out.append(
            f"   answer {models.get('answer') or '-'}, judge {models.get('judge') or '-'}, "
            f"embedding {h.get('providers', {}).get('embedding')}/{models.get('embedding')}, "
            f"rerank {h.get('providers', {}).get('rerank')}/{models.get('rerank')}, "
            f"evaluation set {_short(h.get('eval_set_sha256'))}"
        )
    if len(summaries) > 1:
        differences = _differences(summaries, names)
        out.append("")
        out.append(
            "NOTE: these runs differ in " + "; ".join(differences) + ". Read differences in the scores with care."
            if differences
            else "These runs use the same models, providers, evaluation set and judge prompts."
        )

    def section(title: str, rows: list[list[str]]) -> None:
        out.append("")
        out.append(title)
        out.extend(_table([["", *heads], *rows]) if len(runs) > 1 else _table(rows))

    keys = [k for k in SCORE_LABELS if any(k in s["scores"] for s in summaries)]
    rows = [
        [next(s["scores"][k]["label"] for s in summaries if k in s["scores"]),
         *[_frac(s["scores"].get(k, {}).get("overall")) for s in summaries]]
        for k in keys
    ]
    section("Overall (passed/entries the score applies to)", rows)

    kinds = [k for k in KINDS if any(k in s["kinds"] for s in summaries)]
    kinds += sorted({k for s in summaries for k in s["kinds"]} - set(kinds))
    for kind in kinds:
        rows = []
        for k in keys:
            cells = [s["scores"].get(k, {}).get("by_kind", {}).get(kind) for s in summaries]
            present = next((c for c in cells if c), None)
            if present:
                rows.append([present["label"], *[_frac(c["score"]) if c else "-" for c in cells]])
        if rows:
            counts = ", ".join(f"{s['kinds'].get(kind, 0)}" for s in summaries)
            section(f"{kind} ({counts} entries)", rows)

    section("Counts", _count_rows(summaries))

    for name, s in zip(heads, summaries, strict=True):
        if s["rerank_degraded"]:
            out.append("")
            out.append(
                f"WARNING{f' ({name})' if len(runs) > 1 else ''}: the reranker failed on {s['rerank_degraded']} of "
                f"{s['ran']} entries; their passages are in search order, not reranked, so the "
                "scores for those entries do not describe the reranker."
            )

    if per_question:
        by_run = [{e["id"]: e for e in entries} for _, entries in runs]
        ids = list(dict.fromkeys(e["id"] for _, entries in runs for e in entries))
        kind_of = {e["id"]: e["kind"] for _, entries in runs for e in entries}
        out.append("")
        out.append(
            "Per question. doc/passage: expected document / passage retrieved; cited: right passage cited; "
            "ok/WRONG: judged against the reference; ans/decl/part: reply label; tN: tool calls made"
        )
        rows = [["question", "kind", *heads]] if len(runs) > 1 else [["question", "kind", "result"]]
        rows += [[i, kind_of[i], *[_cell(b.get(i)) for b in by_run]] for i in ids]
        out.extend(_table(rows))
    return "\n".join(out) + "\n"
