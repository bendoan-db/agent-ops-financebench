"""Evaluation gate utilities for default.

Provides validation, scorer collection, and champion/challenger comparison
logic used by evaluate_agent.py. Kept separate so it can be unit-tested
without running a notebook.
"""

import yaml
from pathlib import Path

from mlflow.genai.scorers import (
    Completeness,
    Correctness,
    Fluency,
    RelevanceToQuery,
    RetrievalGroundedness,
    RetrievalRelevance,
    RetrievalSufficiency,
    Safety,
    ToolCallCorrectness,
    get_scorer,
)

# Fallback map for built-in scorers (used if not yet registered).
# Gate name -> scorer class. Retrieval scorers read the agent's RETRIEVER spans;
# correctness / retrieval_sufficiency need expectations.expected_response.
BUILTIN_SCORERS = {
    "correctness": Correctness,
    "retrieval_groundedness": RetrievalGroundedness,
    "retrieval_sufficiency": RetrievalSufficiency,
    "retrieval_relevance": RetrievalRelevance,
    "completeness": Completeness,
    "fluency": Fluency,
    "relevance": RelevanceToQuery,
    "safety": Safety,
    "tool_call_correctness": ToolCallCorrectness,
}

# Fallback gate name -> MLflow metric key, for when apply_gates() isn't given
# the scorer instances' names (collect_scorers() returns those).
METRIC_NAME_MAP = {
    "relevance": "relevance_to_query",
}


def retry_keychain_token_lookups(attempts: int = 4) -> None:
    """Make local runs reliable with `databricks auth login` (U2M) credentials.

    MLflow builds a new SDK client for every REST request, and with CLI auth each
    one shells out to `databricks auth token`, which reads the OS keychain. Under
    the evaluation's concurrency about 1% of those reads fail ("OS keyring
    unreachable"). MLflow then sends that request unauthenticated (401), and the
    row's trace or scores are lost. The failure is transient, so retry it.

    Only the keyring error is retried, and the token itself is never touched here.
    A no-op for other auth types (tokens or service principals, as in CI and Apps)
    and if the SDK's internals have moved.
    """
    import time

    try:
        from databricks.sdk.credentials_provider import CliTokenSource

        original = CliTokenSource._exec_cli_command
    except (ImportError, AttributeError):
        return
    if getattr(original, "_retries_keychain", False):
        return

    def exec_cli_command(self, cmd):
        for attempt in range(attempts):
            try:
                return original(self, cmd)
            except OSError as e:
                if "keyring" not in str(e).lower() or attempt == attempts - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))

    exec_cli_command._retries_keychain = True
    CliTokenSource._exec_cli_command = exec_cli_command


def final_response_text(response) -> str:
    """Text of the last assistant message in a ResponsesAgentResponse.

    Earlier message items (e.g. "let me search...") and tool-call items are
    skipped; scorers judge the final answer.
    """
    items = response.output if hasattr(response, "output") else response.get("output", [])
    for item in reversed(items):
        item = item if isinstance(item, dict) else item.model_dump()
        if item.get("type") == "message" and item.get("role", "assistant") == "assistant":
            return "".join(c.get("text", "") for c in item.get("content", []) if isinstance(c, dict))
    return ""


# Retrieval scorers can't score a row where the agent never retrieved (e.g. it
# asked a clarifying question). That's agent behavior, judged by correctness and
# expected_filing_recall, not a scoring failure.
NOT_APPLICABLE_ERRORS = ("No retrieval context found",)


def load_run_traces(run_id: str, experiment_id: str) -> list:
    """Persisted traces (with assessments, without spans) for an eval run.

    Coverage is checked against what was actually recorded: the in-memory
    result_df is built from a search issued right after scoring and can miss
    traces/assessments still being written, and assessment writes can fail
    independently of scoring.
    """
    import mlflow

    mlflow.flush_trace_async_logging()
    return mlflow.search_traces(
        locations=[experiment_id], run_id=run_id, return_type="list", include_spans=False
    )


def coverage_from_traces(traces: list, metric_names: dict, expected_rows: int) -> dict:
    """Per gate: rows without a usable recorded score.

    `failed` counts rows whose trace is missing or errored, or that have no
    recorded non-error assessment for the scorer (judge 429s, auth errors,
    unlogged assessments). `na` counts rows the scorer doesn't apply to.
    Retrieval scorers log one assessment per retrieval span; a row counts as
    scored if any of them succeeded.
    """
    missing = max(expected_rows - len(traces), 0)
    predict_errors = sum(1 for t in traces if str(t.info.state).endswith("ERROR"))
    coverage = {"_predictions": {"failed": missing + predict_errors, "na": 0, "total": expected_rows}}

    for gate, metric in metric_names.items():
        failed, na = missing, 0
        for t in traces:
            feedback = [
                a for a in t.info.assessments
                if a.name == metric and getattr(a, "feedback", None) is not None
            ]
            if any(not a.feedback.error for a in feedback):
                continue
            messages = [str(a.feedback.error.error_message or "") for a in feedback]
            if messages and all(any(m in msg for m in NOT_APPLICABLE_ERRORS) for msg in messages):
                na += 1
            else:
                failed += 1
        coverage[gate] = {"failed": failed, "na": na, "total": expected_rows}
    return coverage


def check_scoring_coverage(coverage: dict, max_error_rate: float) -> tuple[bool, list[str]]:
    """(complete, report). Incomplete runs are invalid: their means only cover
    the rows that happened to score, so they must not gate or become champion."""
    complete = True
    report = []
    for name, c in coverage.items():
        rate = c["failed"] / c["total"] if c["total"] else 1.0
        label = "predictions" if name == "_predictions" else name
        na = f", {c['na']} n/a" if c.get("na") else ""
        if rate > max_error_rate:
            complete = False
            report.append(
                f"  INCOMPLETE  {label}: {c['failed']}/{c['total']} rows unscored "
                f"({rate:.1%} > {max_error_rate:.0%}){na}"
            )
        elif c["failed"] or c.get("na"):
            report.append(f"  ok          {label}: {c['failed']}/{c['total']} rows unscored ({rate:.1%}){na}")
    return complete, report


def load_gates(gates_path: Path) -> dict:
    """Load and return the gates config from a YAML file."""
    with open(gates_path) as f:
        return yaml.safe_load(f)


def validate_gates(config: dict) -> tuple[list[str], list[str]]:
    """Check gates config for conflicts and misconfigurations.

    Returns (errors, warnings).
    """
    errors = []
    warnings = []
    seen = {}

    max_error_rate = config.get("max_error_rate", 0.05)
    if not isinstance(max_error_rate, (int, float)) or not 0 <= max_error_rate <= 1:
        errors.append(f"max_error_rate must be between 0 and 1, got: {max_error_rate}")

    min_questions = config.get("min_questions", 0)
    if isinstance(min_questions, bool) or not isinstance(min_questions, int) or min_questions < 0:
        errors.append(f"min_questions must be a whole number >= 0, got: {min_questions}")

    for tier in ("block", "warn", "info"):
        entries = config.get(tier, []) or []
        for entry in entries:
            if isinstance(entry, str):
                scorer_name = entry
                opts = {}
            elif isinstance(entry, dict):
                scorer_name = list(entry.keys())[0]
                opts = entry[scorer_name] or {}
            else:
                errors.append(f"Invalid entry in '{tier}': {entry}")
                continue

            ds_filter = opts.get("dataset_filter")
            key = (scorer_name, ds_filter)

            if key in seen:
                prev_tier = seen[key]
                errors.append(
                    f"Conflict: '{scorer_name}' appears in both '{prev_tier}' and "
                    f"'{tier}' with the same dataset_filter ({ds_filter or 'all'}). "
                    f"A scorer can only be in one tier per filter slice."
                )
            else:
                seen[key] = tier

            if tier == "block" and "tolerance" in opts:
                warnings.append(
                    f"'{scorer_name}' in 'block' has tolerance={opts['tolerance']}. "
                    f"Block scorers use floor for absolute minimums — "
                    f"tolerance is ignored for block tier."
                )

            if "floor" in opts and not isinstance(opts["floor"], (int, float)):
                errors.append(
                    f"'{scorer_name}' floor must be a number, got: {opts['floor']}"
                )

            if "tolerance" in opts:
                tol = opts["tolerance"]
                if not isinstance(tol, (int, float)) or tol < 0 or tol > 1:
                    errors.append(
                        f"'{scorer_name}' tolerance must be between 0 and 1, got: {tol}"
                    )

    return errors, warnings


def collect_scorers(config: dict, local_scorers: dict | None = None) -> dict:
    """Resolve every scorer named in the gate tiers.

    Returns {gate name: scorer instance}. Resolution order: scorers registered
    in the active experiment (get_scorer — call mlflow.set_experiment first),
    then `local_scorers` (code-defined custom scorers, e.g. financebench.py),
    then built-in classes. The scorer's `.name` is its MLflow metric key.
    """
    scorer_names = []
    for tier in ("block", "warn", "info"):
        for entry in config.get(tier, []) or []:
            name = entry if isinstance(entry, str) else list(entry.keys())[0]
            if name not in scorer_names:
                scorer_names.append(name)

    local_scorers = local_scorers or {}
    scorers = {}
    for name in scorer_names:
        try:
            scorers[name] = get_scorer(name=name)
            continue
        except Exception:
            pass

        if name in local_scorers:
            scorers[name] = local_scorers[name]
        elif name in BUILTIN_SCORERS:
            scorers[name] = BUILTIN_SCORERS[name]()
        else:
            print(f"WARNING: Unknown scorer '{name}', skipping.")

    return scorers


def find_champion(experiment_id: str, dataset: str | None = None) -> dict | None:
    """Find the latest passing full eval run (the champion).

    Pilot runs (see is_pilot_run) are tagged eval_result='pilot' and never
    match. When `dataset` is given, only runs on the same evaluation dataset
    count, so a dataset change doesn't compare scores across different questions.

    Returns a pandas Series or None if no champion exists.
    """
    import mlflow

    filter_string = "tags.eval_result = 'pass'"
    if dataset:
        filter_string += f" AND tags.eval_dataset = '{dataset}'"
    champion_runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=1,
    )
    if len(champion_runs) == 0:
        return None
    return champion_runs.iloc[0]


def _number(value):
    """None for missing values (search_runs rows use NaN for metrics a run lacks)."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    return value


def gate_results(
    config: dict,
    challenger_metrics: dict,
    champion=None,
    metric_names: dict | None = None,
) -> list[dict]:
    """Evaluate every gate in the config. One dict per scorer:

    scorer, tier, metric_key, challenger, champion (values or None), floor,
    tolerance, threshold, status (PASS / FAIL / WARN / INFO / SKIP), blocking
    (True when this result fails the overall gate) and line (printable summary).

    `champion` is the baseline run as a mapping with "metrics.<key>" entries, or
    None. `metric_names` maps gate name -> MLflow metric name (the scorer's
    `.name`). Scores are means over rows: yes/no judges aggregate to a 0-1 pass rate.
    """
    results = []
    metric_names = metric_names or {}

    for tier in ("block", "warn", "info"):
        for entry in config.get(tier, []) or []:
            if isinstance(entry, str):
                scorer_name, opts = entry, {}
            else:
                scorer_name = list(entry.keys())[0]
                opts = entry[scorer_name] or {}

            mlflow_name = metric_names.get(scorer_name) or METRIC_NAME_MAP.get(scorer_name, scorer_name)
            metric_key = f"{mlflow_name}/mean"
            challenger_val = _number(challenger_metrics.get(metric_key))
            champion_val = _number(champion.get(f"metrics.{metric_key}")) if champion is not None else None
            floor = opts.get("floor")
            tolerance = opts.get("tolerance", 0.0) if tier == "warn" else 0.0
            result = {
                "scorer": scorer_name, "tier": tier, "metric_key": metric_key,
                "challenger": challenger_val, "champion": champion_val,
                "floor": floor, "tolerance": tolerance, "threshold": None, "blocking": False,
            }

            if challenger_val is None:
                # A blocking gate that produced no score (scorer errored on every
                # row, or isn't configured) must not pass silently.
                result["status"] = "FAIL" if tier == "block" else "SKIP"
                result["blocking"] = tier == "block"
                result["line"] = f"  {result['status']}  {scorer_name} — no metric '{metric_key}' found"
            elif floor is not None and challenger_val < floor:
                # Absolute minimum, with or without a champion.
                result["status"] = "FAIL" if tier == "block" else "WARN"
                result["blocking"] = tier == "block"
                result["line"] = f"  {result['status']}  {scorer_name}: {challenger_val:.3f} < floor {floor}"
            elif champion is None:
                result["status"] = "PASS"
                result["line"] = f"  PASS  {scorer_name}: {challenger_val:.3f} (first run, no champion)"
            elif champion_val is None:
                result["status"] = "PASS"
                result["line"] = f"  PASS  {scorer_name}: {challenger_val:.3f} (no champion baseline)"
            else:
                threshold = champion_val * (1 - tolerance)
                result["threshold"] = threshold
                if challenger_val < threshold:
                    result["status"] = "FAIL" if tier in ("block", "warn") else "INFO"
                    result["blocking"] = tier in ("block", "warn")
                    result["line"] = (
                        f"  {result['status']}  {scorer_name}: {challenger_val:.3f} < "
                        f"{threshold:.3f} (champion={champion_val:.3f}, tolerance={tolerance:.0%})"
                    )
                else:
                    result["status"] = "PASS"
                    result["line"] = (
                        f"  PASS  {scorer_name}: {challenger_val:.3f} >= "
                        f"{threshold:.3f} (champion={champion_val:.3f})"
                    )
            results.append(result)

    return results


def apply_gates(
    config: dict,
    challenger_metrics: dict,
    champion=None,
    metric_names: dict | None = None,
) -> tuple[bool, list[str]]:
    """(passed, report lines) for the gate config. See gate_results()."""
    results = gate_results(config, challenger_metrics, champion, metric_names)
    return not any(r["blocking"] for r in results), [r["line"] for r in results]


def find_reusable_run(experiment_id: str, agent_version: str, dataset: str, limit: int | None):
    """Latest complete eval run of this exact agent version on this dataset and row
    selection, or None. Lets a comparison reuse an earlier measurement of the same
    configuration (e.g. the production baseline) instead of re-running it.
    """
    import mlflow

    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=(
            f"tags.agent_version = '{agent_version}' AND tags.eval_dataset = '{dataset}' "
            f"AND tags.eval_limit = '{limit or 'all'}' AND tags.eval_complete = 'true'"
        ),
        order_by=["start_time DESC"],
        max_results=1,
    )
    return None if len(runs) == 0 else runs.iloc[0]["run_id"]


def package_versions(*names: str) -> str:
    """Installed versions as "mlflow 3.18.0, langgraph 1.2.24", for logs and run tags."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in names:
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            found.append(f"{name} (not installed)")
    return ", ".join(found)


def eval_run_name(llm_endpoint: str, prompt) -> str:
    """Eval runs are named for what gets compared: the model and the prompt version,
    e.g. "claude-sonnet-4-5-prompt-v1". A prompt that isn't from the registry (PR
    checks evaluate the branch's prompt file) is "prompt-file".
    """
    version = f"v{prompt.version}" if prompt.version is not None else "file"
    return f"{llm_endpoint.removeprefix('databricks-')}-prompt-{version}"


def is_pilot_run(rows: int, dataset_rows: int, min_questions: int = 0) -> bool:
    """A pilot is informational: its gates are reported but decide nothing.

    That is a run on part of its dataset (EVAL_LIMIT), or on fewer questions than
    gates.yml's `min_questions`, where one answer moves a mean by more than the
    gate tolerances (the 10-question sample dataset).
    """
    return rows < dataset_rows or rows < min_questions


def eval_result_tag(passed: bool, pilot: bool = False, complete: bool = True, what_if: bool = False) -> str:
    """'pass' marks a champion candidate; only complete, full gate runs qualify.

    What-if runs evaluate a configuration that isn't deployed (e.g. a candidate
    model), so they never become the champion that later changes are held to.
    """
    if pilot:
        return "pilot"
    if not complete:
        return "invalid"
    if what_if:
        return "what-if"
    return "pass" if passed else "fail"


def tag_eval_run(
    run_id: str, passed: bool, pilot: bool = False, complete: bool = True, what_if: bool = False
):
    """Tag an eval run with its result and git SHA if available.

    eval_result is 'pass' / 'fail' for complete full gate runs, 'pilot' for runs
    too small to gate on, 'invalid' for runs with too many unscored rows and 'what-if' for
    candidate evaluations. Only 'pass' can become the champion. The raw gate
    outcome goes in eval_gate, and eval_complete marks a reusable measurement.
    """
    import mlflow
    import subprocess

    client = mlflow.MlflowClient()
    client.set_tag(run_id, "eval_gate", "pass" if passed else "fail")
    client.set_tag(run_id, "eval_complete", "true" if complete else "false")
    client.set_tag(run_id, "eval_result", eval_result_tag(passed, pilot, complete, what_if))

    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        client.set_tag(run_id, "git_sha", git_sha)
    except Exception:
        pass
