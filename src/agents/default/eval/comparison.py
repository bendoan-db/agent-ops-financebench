"""Compare a candidate eval run against a baseline run.

Used by evaluate_agent.py to report what a change does: a model bump, a new
prompt version, or a code change. It answers three things:

- what changed between the two agent versions (model endpoint, prompt version, ...)
- how each metric moved, and whether the gates in gates.yml still hold
- which individual questions flipped (fixed or regressed)

Runs are handled as flat dicts shaped like mlflow.search_runs rows:
{"run_id": ..., "metrics.<key>": ..., "params.<key>": ..., "tags.<key>": ...}.
"""

import hashlib
import math
import re

# Fields that define an agent version, as (label, key in a run row).
CONFIG_FIELDS = [
    ("LLM endpoint", "tags.llm_endpoint"),
    ("Prompt version", "params.prompt_version"),
    ("Retrieval index", "tags.vector_search_index"),
    ("Agent version", "tags.agent_version"),
]

# Cost and latency, reported next to the quality metrics (never gated).
PERFORMANCE_METRICS = [
    ("latency_seconds/mean", "latency, mean (s)"),
    ("latency_seconds/p90", "latency, p90 (s)"),
    ("total_tokens/mean", "tokens per question"),
]


def question_id(question: str) -> str:
    """Stable id for an eval question; tagged on each eval trace to pair rows across runs."""
    return hashlib.sha1(question.encode()).hexdigest()[:12]


def run_row(run_id: str) -> dict:
    import mlflow

    run = mlflow.get_run(run_id)
    row = {"run_id": run.info.run_id, "experiment_id": run.info.experiment_id}
    row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
    row.update({f"params.{k}": v for k, v in run.data.params.items()})
    row.update({f"tags.{k}": v for k, v in run.data.tags.items()})
    return row


def config_changes(baseline: dict, candidate: dict) -> list[dict]:
    """One entry per CONFIG_FIELDS field: its value in each run and whether it changed."""
    changes = []
    for label, key in CONFIG_FIELDS:
        old, new = baseline.get(key), candidate.get(key)
        if old is None and new is None:
            continue
        changes.append({"field": label, "baseline": old, "candidate": new, "changed": old != new})
    return changes


def describe_change(changes: list[dict]) -> str:
    """Headline for the report, e.g. 'model bump: `a` → `b`'."""
    changed = {c["field"]: c for c in changes if c["changed"]}
    parts = []
    if c := changed.get("LLM endpoint"):
        parts.append(f"model bump: `{c['baseline']}` → `{c['candidate']}`")
    if c := changed.get("Prompt version"):
        parts.append(f"prompt bump: v{c['baseline']} → v{c['candidate']}")
    if c := changed.get("Retrieval index"):
        parts.append(f"index change: `{c['baseline']}` → `{c['candidate']}`")
    if not parts:
        return "code change" if "Agent version" in changed else "same agent version"
    return ", ".join(parts)


_RUN_SOURCES = {"JOB": "a Databricks job", "LOCAL": "a local script", "NOTEBOOK": "a notebook"}


def environment_notes(baseline: dict, candidate: dict) -> list[str]:
    """Caveats for comparing two runs that weren't made under the same conditions.

    Where a run executes changes its latency (the same configuration measured 9.4 s
    per question as a workspace job and 13.6 s from a laptop), and judge and agent
    packages can differ between a laptop, CI and the eval job.
    """
    notes = []
    sources = [row.get("tags.mlflow.source.type") for row in (baseline, candidate)]
    if all(sources) and sources[0] != sources[1]:
        where = [_RUN_SOURCES.get(s, s.lower()) for s in sources]
        notes.append(
            f"The baseline ran as {where[0]} and the candidate as {where[1]}. Latency depends on where an "
            "evaluation runs, so the latency change here is not an effect of the change under test."
        )
    packages = [row.get("tags.eval_packages") for row in (baseline, candidate)]
    if all(packages) and packages[0] != packages[1]:
        notes.append(f"Package versions differ. Baseline: {packages[0]}. Candidate: {packages[1]}.")
    return notes


# --- Performance (latency, tokens) --------------------------------------------


def performance_metrics(traces: list) -> dict:
    """Latency and token usage over a run's traces, keyed like scorer metrics."""
    seconds = sorted(
        t.info.execution_duration / 1000 for t in traces if getattr(t.info, "execution_duration", None)
    )
    tokens = [
        usage["total_tokens"]
        for t in traces
        if (usage := getattr(t.info, "token_usage", None)) and usage.get("total_tokens")
    ]
    metrics = {}
    if seconds:
        metrics["latency_seconds/mean"] = sum(seconds) / len(seconds)
        metrics["latency_seconds/p90"] = seconds[min(len(seconds) - 1, math.ceil(0.9 * len(seconds)) - 1)]
    if tokens:
        metrics["total_tokens/mean"] = sum(tokens) / len(tokens)
    return metrics


# --- Row-level flips ------------------------------------------------------------

_PASS_VALUES = {"yes": True, "no": False, "true": True, "false": False}


def _passed(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value >= 1
    return _PASS_VALUES.get(str(value).strip().lower())


def _question_text(trace) -> str:
    preview = str(getattr(trace.info, "request_preview", "") or "")
    match = re.search(r'"content":\s*"(.*)', preview, flags=re.DOTALL)
    text = (match.group(1) if match else preview).replace("\\n", " ").replace('\\"', '"')
    return re.sub(r'"\s*}\s*]\s*}\s*$', "", text).strip()


def passes_by_question(traces: list, metric: str) -> dict:
    """{question_id: (passed, question text)} for rows with a usable score on `metric`."""
    results = {}
    for trace in traces:
        qid = (trace.info.tags or {}).get("question_id")
        if not qid:
            continue
        verdicts = [
            _passed(a.feedback.value)
            for a in trace.info.assessments
            if a.name == metric and getattr(a, "feedback", None) is not None and not a.feedback.error
        ]
        verdicts = [v for v in verdicts if v is not None]
        if verdicts:
            results[qid] = (all(verdicts), _question_text(trace))
    return results


def row_flips(baseline_traces: list, candidate_traces: list, metric: str) -> dict | None:
    """Questions whose `metric` verdict differs between the runs, or None if the
    runs can't be paired (e.g. the baseline predates question ids)."""
    before = passes_by_question(baseline_traces, metric)
    after = passes_by_question(candidate_traces, metric)
    common = sorted(before.keys() & after.keys())
    if not common:
        return None
    fixed = [after[q][1] for q in common if not before[q][0] and after[q][0]]
    regressed = [after[q][1] for q in common if before[q][0] and not after[q][0]]
    return {
        "metric": metric,
        "compared": len(common),
        "fixed": fixed,
        "regressed": regressed,
        "both_pass": sum(1 for q in common if before[q][0] and after[q][0]),
        "both_fail": sum(1 for q in common if not before[q][0] and not after[q][0]),
    }


# --- Report -----------------------------------------------------------------------


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, (int, float)):
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.{digits}f}"
    return str(value)


def _delta(old, new, relative: bool = False) -> str:
    if old is None or new is None:
        return "–"
    if relative:
        return f"{(new - old) / old:+.0%}" if old else "–"
    return f"{new - old:+.3f}"


def render_report(
    agent: str,
    candidate: dict,
    baseline: dict | None,
    gate_results: list[dict],
    verdict: str,
    flips: dict | None = None,
    notes: list[str] | None = None,
    links: dict | None = None,
    max_listed: int = 8,
) -> str:
    """Markdown report for one agent: candidate run vs baseline run."""
    changes = config_changes(baseline, candidate) if baseline else []
    title = describe_change(changes) if baseline else "no baseline to compare against"
    lines = [f"### `{agent}` agent — {title}", "", f"**{verdict}**", ""]
    for note in notes or []:
        lines.append(f"> {note}")
    if notes:
        lines.append("")

    if baseline:
        lines += ["| | Baseline | Candidate |", "|---|---|---|"]
        for change in changes:
            mark = "" if change["changed"] else " (unchanged)"
            lines.append(f"| {change['field']} | `{change['baseline']}` | `{change['candidate']}`{mark} |")
        lines.append(
            f"| Eval run | {_link(baseline['run_id'], links, 'baseline')} "
            f"| {_link(candidate['run_id'], links, 'candidate')} |"
        )
        lines.append("")

    lines += ["| Metric | Gate | Baseline | Candidate | Change | Result |", "|---|---|---|---|---|---|"]
    for r in gate_results:
        gate = r["tier"] + (f", floor {r['floor']}" if r.get("floor") is not None else "")
        if r["tier"] == "warn" and r.get("tolerance"):
            gate += f", tolerance {r['tolerance']:.0%}"
        lines.append(
            f"| {r['scorer']} | {gate} | {_fmt(r.get('champion'))} | {_fmt(r.get('challenger'))} "
            f"| {_delta(r.get('champion'), r.get('challenger'))} | {r['status']} |"
        )
    for key, label in PERFORMANCE_METRICS:
        new = candidate.get(f"metrics.{key}")
        old = baseline.get(f"metrics.{key}") if baseline else None
        if new is None and old is None:
            continue
        digits = 0 if "tokens" in key else 1
        lines.append(
            f"| {label} | not gated | {_fmt(old, digits)} | {_fmt(new, digits)} | {_delta(old, new, relative=True)} | – |"
        )
    lines.append("")

    if flips:
        lines.append(
            f"**Question-level ({flips['metric']}, {flips['compared']} questions scored in both runs):** "
            f"{len(flips['fixed'])} fixed, {len(flips['regressed'])} regressed, "
            f"{flips['both_pass']} correct in both, {flips['both_fail']} wrong in both."
        )
        for label, questions in (("Regressed", flips["regressed"]), ("Fixed", flips["fixed"])):
            if questions:
                lines += ["", f"{label}:"]
                lines += [f"- {q[:240]}" for q in questions[:max_listed]]
                if len(questions) > max_listed:
                    lines.append(f"- … and {len(questions) - max_listed} more")
        lines.append("")
    elif baseline:
        lines += ["Question-level comparison unavailable: the runs' traces could not be paired.", ""]
    return "\n".join(lines)


def _link(run_id: str, links: dict | None, which: str) -> str:
    url = (links or {}).get(which)
    return f"[{run_id[:8]}]({url})" if url else f"`{run_id[:8]}`"
