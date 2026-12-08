# Databricks notebook source

# MAGIC %md
# MAGIC # Evaluate — default
# MAGIC
# MAGIC Evaluates one agent version (model endpoint + prompt version + code) on an
# MAGIC MLflow evaluation dataset of FinanceBench questions, compares it against a
# MAGIC baseline, and applies the gates defined in `gates.yml`.
# MAGIC
# MAGIC - **Gate run** (default): the baseline is the champion, i.e. the last passing full
# MAGIC   run. A passing run becomes the new champion. This is what CI/CD runs.
# MAGIC - **What-if run** (`EVAL_WHAT_IF=true`): evaluates a configuration that isn't
# MAGIC   deployed, such as a candidate model. Same comparison and gates, but the run
# MAGIC   never becomes the champion. `scripts/bump_eval.py` drives this for model and
# MAGIC   prompt bumps.
# MAGIC
# MAGIC Runs as a Databricks notebook (the bundle's `default_eval` job), or as a
# MAGIC script from the agent directory (`uv run python eval/evaluate_agent.py`, as CI
# MAGIC does). Parameters come from notebook widgets / job parameters, else
# MAGIC environment variables:
# MAGIC
# MAGIC | Parameter | Default | Purpose |
# MAGIC |---|---|---|
# MAGIC | `EVAL_DATASET` | `finance_research_full` | MLflow evaluation dataset: a full `<catalog>.<schema>.<table>` name, or a bare name in the project schema (`$CATALOG.$SCHEMA`). `finance_research_sample` has 10 of the questions for quick runs. The `financebench_setup` job builds both; `eval/build_datasets.py` rebuilds them |
# MAGIC | `EVAL_LIMIT` | all records | Evaluate a fixed random subset of N records |
# MAGIC | `EVAL_EXPERIMENT_NAME` | `/Shared/sec_research_agent_default_eval` | MLflow experiment for eval runs |
# MAGIC | `LLM_ENDPOINT` | from `.env` / env, else the agent's default | Model Serving endpoint the agent calls. Set it to a candidate endpoint to evaluate a model bump |
# MAGIC | `SYSTEM_PROMPT_NAME` | from `.env` / env | UC prompt (`<catalog>.<schema>.default_system_prompt`). Required: `gates.yml` holds the `registered_prompt` gate, so the harness refuses to evaluate text that is not a registry version |
# MAGIC | `EVAL_PROMPT_ALIAS` | `candidate` | Prompt alias to evaluate. The resolved version is pinned for the whole run |
# MAGIC | `EVAL_PROMPT_VERSION` | — | Evaluate this exact prompt version instead of an alias |
# MAGIC | `PROMOTE_PROMPT` | `false` | If `true` and a complete full gate run passes, point `production` at the evaluated version (old one kept as `previous`) |
# MAGIC | `EVAL_WHAT_IF` | `false` | What-if run: compare and gate, but never become the champion |
# MAGIC | `EVAL_BASELINE_RUN_ID` | — | Compare against this eval run instead of the champion |
# MAGIC | `EVAL_REUSE` | `false` | If this exact agent version already has a complete run on this dataset, reuse it instead of evaluating again |
# MAGIC | `EVAL_RESULT_FILE` | — | Write a JSON summary (status, run, agent version, metrics, report) to this path |
# MAGIC | `VECTOR_SEARCH_INDEX`, `SEC_FILINGS_VOLUME` | from `.env` / env, else `sec_filings_chunks_index` and `sec_filings` in the project schema (`$CATALOG.$SCHEMA`) | Retrieval corpus. The eval job (`resources/eval_job.yml`) passes the bundle's values |
# MAGIC
# MAGIC A run on fewer questions than `min_questions` in `gates.yml` (the sample dataset,
# MAGIC or an `EVAL_LIMIT` subset) is a **pilot**: the comparison and gates are reported,
# MAGIC but it is tagged `eval_result=pilot`, never becomes the champion and never fails
# MAGIC the job.

# COMMAND ----------

# MAGIC %pip install -qqq "mlflow[databricks]>=3.10.0" "databricks-agents>=1.9.3" "databricks-langchain[memory]>=0.19.0" "langgraph>=1.1.0" "mcp<2" "fastapi>=0.129.0" "uvicorn>=0.41.0" databricks-vectorsearch databricks-sdk pyyaml python-dotenv nest-asyncio
# MAGIC %restart_python

# COMMAND ----------

import json
import os
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
AGENT_DIR = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(AGENT_DIR))

from dotenv import load_dotenv

# Local runs: pick up the agent's .env (DATABRICKS_CONFIG_PROFILE, endpoints).
load_dotenv(AGENT_DIR / ".env", override=False)
# Eval questions are independent and single-turn: run without Lakebase memory
# so examples can't leak into each other and eval doesn't depend on Lakebase.
os.environ.pop("LAKEBASE_ENDPOINT", None)


def get_param(name: str, default: str = "") -> str:
    """Notebook widget / job parameter if set, else environment variable."""
    try:
        value = dbutils.widgets.get(name)  # noqa: F821 — Databricks notebook global
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name) or default


def get_flag(name: str) -> bool:
    return get_param(name, "false").strip().lower() in ("1", "true", "yes")


from comparison import (
    describe_change,
    config_changes,
    environment_notes,
    performance_metrics,
    question_id,
    render_report,
    row_flips,
    run_row,
)
from financebench import dataset_name, dataset_records, expected_filing_recall, sample_records
from prompt_policy import UNREGISTERED_PROMPT, registered_prompt, requires_registered_prompt
from utils import (
    load_gates,
    validate_gates,
    collect_scorers,
    find_champion,
    find_reusable_run,
    gate_results,
    is_pilot_run,
    package_versions,
    tag_eval_run,
    eval_result_tag,
    eval_run_name,
    final_response_text,
    load_run_traces,
    coverage_from_traces,
    check_scoring_coverage,
    retry_keychain_token_lookups,
)

# Local runs with `databricks auth login` credentials: see the function's docstring.
retry_keychain_token_lookups()

EVAL_DATASET = dataset_name(get_param("EVAL_DATASET"))
EVAL_LIMIT = int(get_param("EVAL_LIMIT", "0") or 0) or None
EXPERIMENT_NAME = get_param("EVAL_EXPERIMENT_NAME", "/Shared/sec_research_agent_default_eval")
WHAT_IF = get_flag("EVAL_WHAT_IF")
BASELINE_RUN_ID = get_param("EVAL_BASELINE_RUN_ID")
REUSE = get_flag("EVAL_REUSE")
RESULT_FILE = get_param("EVAL_RESULT_FILE")

# The model and retrieval corpus under evaluation. The agent code reads these from
# the environment (graph.py reads LLM_ENDPOINT when it is imported, below), so a
# widget / job parameter has to reach the environment first.
for name in ("LLM_ENDPOINT", "VECTOR_SEARCH_INDEX", "SEC_FILINGS_VOLUME"):
    if value := get_param(name):
        os.environ[name] = value

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Load and validate gates

# COMMAND ----------

gates_config = load_gates(EVAL_DIR / "gates.yml")

errors, warnings = validate_gates(gates_config)
for w in warnings:
    print(f"WARNING: {w}")
if errors:
    for e in errors:
        print(f"ERROR: {e}")
    raise ValueError(f"Gates config has {len(errors)} error(s). Fix gates.yml before running evaluation.")

print("Gates config is valid.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Set experiment and collect scorers

# COMMAND ----------

import mlflow

# Scripts default to a local store; eval runs, champions and managed judges
# live in the Databricks workspace.
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "databricks")
experiment = mlflow.set_experiment(EXPERIMENT_NAME)

# The experiment must be set first: registered scorers are looked up in it.
scorers = collect_scorers(
    gates_config,
    local_scorers={"expected_filing_recall": expected_filing_recall, "registered_prompt": registered_prompt},
)
metric_names = {gate: s.name for gate, s in scorers.items()}
print(f"Scorers to run: {metric_names}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Resolve the agent version under evaluation
# MAGIC
# MAGIC An agent version is the model endpoint, the prompt version and the code
# MAGIC (`agent_version.py`). It is recorded as an MLflow LoggedModel, and this run's
# MAGIC traces and metrics are linked to it.

# COMMAND ----------

from prompt_registry import CANDIDATE_ALIAS, PRODUCTION_ALIAS, load_system_prompt, promote

PROMPT_NAME = get_param("SYSTEM_PROMPT_NAME")
EVAL_PROMPT_VERSION = get_param("EVAL_PROMPT_VERSION")
EVAL_PROMPT_ALIAS = get_param("EVAL_PROMPT_ALIAS", CANDIDATE_ALIAS)
PROMOTE_PROMPT = get_flag("PROMOTE_PROMPT")

if PROMPT_NAME:
    os.environ["SYSTEM_PROMPT_NAME"] = PROMPT_NAME
    requested_uri = (
        f"prompts:/{PROMPT_NAME}/{EVAL_PROMPT_VERSION}" if EVAL_PROMPT_VERSION
        else f"prompts:/{PROMPT_NAME}@{EVAL_PROMPT_ALIAS}"
    )
    os.environ["SYSTEM_PROMPT_URI"] = requested_uri
    # strict: never silently evaluate a different prompt than the one reported.
    evaluated_prompt = load_system_prompt(strict=True)
    # Pin the resolved version so every row uses it, even if the alias moves mid-run.
    os.environ["SYSTEM_PROMPT_URI"] = f"prompts:/{PROMPT_NAME}/{evaluated_prompt.version}"
    print(f"Prompt: {PROMPT_NAME} v{evaluated_prompt.version} (requested {requested_uri})")
elif requires_registered_prompt(gates_config):
    # Policy (eval/prompt_policy.py): stop before spending an evaluation on a
    # configuration that cannot pass the `registered_prompt` gate.
    raise RuntimeError(UNREGISTERED_PROMPT)
else:
    evaluated_prompt = load_system_prompt()
    print("WARNING: SYSTEM_PROMPT_NAME not set. Evaluating the bundled prompts/system_prompt.md "
          "(no registry lineage; PROMOTE_PROMPT is ignored).")

from agent_version import ensure_agent_version
from graph import LLM_ENDPOINT

# strict: the comparison and the champion are keyed on the agent version, so a
# run that can't record it must not proceed.
agent_version = ensure_agent_version(LLM_ENDPOINT, evaluated_prompt, strict=True)
print(f"Model: {LLM_ENDPOINT}")
# Judges and the agent loop live in these packages, so runs made with different
# versions (laptop, CI, the eval job) aren't strictly comparable.
eval_packages = package_versions("mlflow", "databricks-agents", "databricks-langchain", "langgraph")
print(f"Packages: {eval_packages}")
print(f"Agent version: {agent_version.name} ({agent_version.model_id})")

reused_run_id = None
if REUSE:
    reused_run_id = find_reusable_run(experiment.experiment_id, agent_version.name, EVAL_DATASET, EVAL_LIMIT)
    if reused_run_id:
        print(f"Reusing run {reused_run_id}: this agent version is already evaluated on this dataset.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Load eval dataset

# COMMAND ----------

import mlflow.genai.datasets

is_pilot = False  # a reused run's own tags say whether it was a pilot (section 5)
if reused_run_id is None:
    # Fail loudly if the dataset can't be read: gating on a stand-in dataset would
    # produce a meaningless (and possibly "passing") champion.
    try:
        dataset = mlflow.genai.datasets.get_dataset(name=EVAL_DATASET)
    except Exception as e:
        raise RuntimeError(
            f"Could not load evaluation dataset {EVAL_DATASET}: {e}\n"
            "Build the datasets with `databricks bundle run financebench_setup`, or `uv run python eval/build_datasets.py`."
        ) from e
    all_records = dataset_records(dataset)
    if not all_records:
        raise RuntimeError(f"Evaluation dataset {EVAL_DATASET} has no records.")
    records = sample_records(all_records, EVAL_LIMIT)
    is_subset = len(records) < len(all_records)
    is_pilot = is_pilot_run(len(records), len(all_records), gates_config.get("min_questions", 0))
    # Passing the dataset itself links the run to it (the run is listed on the
    # dataset in the experiment's Datasets tab). A subset is passed as plain records.
    eval_data = records if is_subset else dataset

    print(f"Loaded {len(all_records)} records from {EVAL_DATASET}")
    if is_pilot:
        reason = (
            f"a subset of the dataset (EVAL_LIMIT={EVAL_LIMIT})" if is_subset
            else f"fewer than min_questions={gates_config.get('min_questions', 0)} in gates.yml"
        )
        print(f"PILOT: evaluating {len(records)} questions, {reason}; gates are informational.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run evaluation

# COMMAND ----------

from mlflow.entities import SpanType
from mlflow.types.responses import ResponsesAgentRequest

# The served handler (agent.py), not just the graph: evaluate what ships.
# Importing it also enables mlflow.langchain.autolog() for full traces,
# including the RETRIEVER spans the retrieval scorers read.
from agent import invoke_handler
import retrieval

# predict_fn is traced explicitly below, so skip MLflow's trace-detection
# pre-flight (it would invoke the agent one extra time on the first record).
os.environ.setdefault("MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION", "true")

# Concurrency. MLflow's defaults (10 rows x 10 scorers) allow ~100 concurrent
# judge calls, which tripped the workspace's concurrent-request limit (429
# REQUEST_LIMIT_EXCEEDED) on ~20% of assessments. 4 x 2 keeps it at <= 8.
# Override via env for workspaces with higher limits.
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "4")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS", "2")
os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_RETRIES", "6")
# Trace readback (coverage check) downloads in parallel; keep it modest too.
os.environ.setdefault("MLFLOW_SEARCH_TRACES_MAX_THREADS", "2")


@mlflow.trace(name="predict_fn", span_type=SpanType.AGENT)
async def predict_fn(input: list[dict]) -> str:
    """Send the record's Responses API `input` to the agent; return the final answer.

    Traced as the root span so each eval trace shows the request and final
    answer, with the LangGraph run nested under it. MLflow runs async
    predict_fns per row with a timeout (MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT, 300s).
    The question_id tag pairs this row with the same question in other runs.
    """
    mlflow.update_current_trace(tags={"question_id": question_id(input[-1]["content"])})
    response = await invoke_handler(ResponsesAgentRequest(input=input))
    return final_response_text(response)


run_id = reused_run_id
complete, coverage_report = True, []
if reused_run_id is None:
    # Named for the model and prompt version, so runs read as a comparison in the
    # Evaluation runs tab. Dataset, pilot and what-if status are in the tags below.
    with mlflow.start_run(run_name=eval_run_name(LLM_ENDPOINT, evaluated_prompt)) as run:
        mlflow.set_tags(
            {
                "eval_dataset": EVAL_DATASET,
                "eval_rows": str(len(records)),
                "eval_limit": str(EVAL_LIMIT or "all"),
                "eval_mode": "what-if" if WHAT_IF else "gate",
                "agent": "default",
                "agent_version": agent_version.name,
                "agent_version_id": agent_version.model_id,
                "llm_endpoint": LLM_ENDPOINT,
                "vector_search_index": retrieval.vector_search_index(),
                "prompt_source": evaluated_prompt.source,
                "eval_packages": eval_packages,
            }
        )
        if evaluated_prompt.version is not None:
            # The agent's per-request load_prompt() calls also link this version to
            # the run (and to each trace); the params make it a comparable column.
            mlflow.log_params({"prompt_name": evaluated_prompt.name, "prompt_version": evaluated_prompt.version})
        # model_id attaches the run's metrics to the agent version. Pilots are
        # left out, so a version's metrics always describe an evaluation large
        # enough to gate on.
        # (Traces link to the version either way: the agent does that per request.)
        metrics_model_id = None if is_pilot else agent_version.model_id
        results = mlflow.genai.evaluate(
            data=eval_data,
            predict_fn=predict_fn,
            scorers=list(scorers.values()),
            model_id=metrics_model_id,
        )
    run_id = results.run_id

    # Scoring coverage: means over a partially-scored run aren't comparable.
    # Checked against the persisted traces; if they can't be read, fail closed.
    try:
        persisted = load_run_traces(run_id, experiment.experiment_id)
        coverage = coverage_from_traces(persisted, metric_names, expected_rows=len(records))
        complete, coverage_report = check_scoring_coverage(coverage, gates_config.get("max_error_rate", 0.05))
        # Latency and token usage: part of what a model bump changes.
        mlflow.log_metrics(performance_metrics(persisted), run_id=run_id, model_id=metrics_model_id)
    except Exception as e:
        complete, coverage_report = False, [f"  INCOMPLETE  could not read the run's traces to verify coverage: {e}"]

candidate = run_row(run_id)
if reused_run_id:
    is_pilot = candidate.get("tags.eval_result") == "pilot"
candidate_metrics = {k.removeprefix("metrics."): v for k, v in candidate.items() if k.startswith("metrics.")}
print(f"Run ID: {run_id}")
for key, value in sorted(candidate_metrics.items()):
    print(f"  {key}: {value:.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Compare against the baseline and apply gates

# COMMAND ----------

if BASELINE_RUN_ID:
    baseline = run_row(BASELINE_RUN_ID)
    print(f"Baseline run: {BASELINE_RUN_ID} (EVAL_BASELINE_RUN_ID)")
else:
    champion = find_champion(experiment.experiment_id, dataset=EVAL_DATASET)
    baseline = run_row(champion["run_id"]) if champion is not None else None
    print(f"Champion run: {baseline['run_id']}" if baseline else "No champion found for this dataset.")

gates = gate_results(gates_config, candidate_metrics, baseline, metric_names)
passed = not any(g["blocking"] for g in gates)

notes = []
flips = None
if baseline is not None and baseline["run_id"] != run_id:
    question_sets = [
        f"{row.get('tags.eval_dataset')} ({row.get('tags.eval_limit', 'all')} questions)" for row in (baseline, candidate)
    ]
    if question_sets[0] != question_sets[1]:
        notes.append(
            f"The baseline covers a different question set: {question_sets[0]} vs {question_sets[1]}. "
            "Metric changes are indicative only."
        )
    notes += environment_notes(baseline, candidate)
    try:
        flip_metric = metric_names.get("correctness") or next(iter(metric_names.values()))
        flips = row_flips(
            load_run_traces(baseline["run_id"], baseline["experiment_id"]),
            load_run_traces(run_id, experiment.experiment_id),
            flip_metric,
        )
    except Exception as e:
        notes.append(f"Question-level comparison failed: {e}")
if reused_run_id:
    notes.append("Reused an existing evaluation of this agent version; nothing was re-run.")
notes += [line.strip() for line in coverage_report if "INCOMPLETE" in line]

result_tag = eval_result_tag(passed, is_pilot, complete, WHAT_IF)
if not complete:
    verdict = "INVALID — too many questions went unscored, so the metrics are not comparable. Rerun."
elif is_pilot:
    verdict = (f"PILOT on {candidate.get('tags.eval_rows', EVAL_LIMIT)} questions — gates would "
               f"{'pass' if passed else 'FAIL'}. Informational only; evaluate the full dataset to decide.")
elif WHAT_IF:
    verdict = ("PASSED — the candidate meets every gate against the baseline." if passed
               else "FAILED — the candidate regresses beyond what the gates allow.")
else:
    verdict = "PASSED — all gates hold." if passed else "FAILED — the gates do not hold."


def run_url(row: dict) -> str | None:
    try:
        from databricks.sdk import WorkspaceClient

        host = WorkspaceClient().config.host.rstrip("/")
        return f"{host}/ml/experiments/{row['experiment_id']}/evaluation-runs?selectedRunUuid={row['run_id']}"
    except Exception:
        return None


links = {"candidate": run_url(candidate), "baseline": run_url(baseline) if baseline else None}
report = render_report("default", candidate, baseline, gates, verdict, flips=flips, notes=notes, links=links)

print("=" * 60)
print("EVALUATION GATE RESULTS" + (" (PILOT — informational only)" if is_pilot else ""))
print("=" * 60)
print("Scoring coverage:" + ("" if coverage_report else " every row scored by every scorer"))
for line in coverage_report:
    print(line)
print("Gates:")
for g in gates:
    print(g["line"])
print("=" * 60)
print(report)
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Tag and finalize

# COMMAND ----------

if reused_run_id is None:
    tag_eval_run(run_id, passed, pilot=is_pilot, complete=complete, what_if=WHAT_IF)
    print(f"Tagged run {run_id}: eval_result={result_tag}")
    if complete and not is_pilot:
        # Shown on the agent version in the experiment's Versions tab.
        mlflow.set_logged_model_tags(
            agent_version.model_id,
            {"eval_result": result_tag, "eval_gate": "pass" if passed else "fail", "eval_run_id": run_id},
        )

status = "invalid" if not complete else ("passed" if passed else "failed")
summary = {
    "agent": "default",
    "status": status,
    "mode": "what-if" if WHAT_IF else "gate",
    "pilot": is_pilot,
    "reused": bool(reused_run_id),
    "run_id": run_id,
    "run_url": links["candidate"],
    "baseline_run_id": baseline["run_id"] if baseline else None,
    "agent_version": {"name": agent_version.name, "model_id": agent_version.model_id, "params": agent_version.params},
    "change": describe_change(config_changes(baseline, candidate)) if baseline else None,
    "metrics": candidate_metrics,
    "gates": [{k: v for k, v in g.items() if k != "line"} for g in gates],
    "report_markdown": report,
}
if RESULT_FILE:
    Path(RESULT_FILE).write_text(json.dumps(summary, indent=2, default=str))
if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(step_summary, "a") as f:
        f.write(report + "\n")

if is_pilot:
    print("Pilot run complete. Evaluate the full dataset to gate promotion."
          + (" PROMOTE_PROMPT ignored for pilot runs." if PROMOTE_PROMPT else ""))
elif not complete:
    raise RuntimeError(
        "Evaluation INVALID: too many rows were not scored (see 'Scoring coverage' above). "
        "This is usually judge rate limiting or auth errors, not agent quality. Rerun, "
        "lowering MLFLOW_GENAI_EVAL_MAX_WORKERS / MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS if needed."
    )
elif not passed:
    raise RuntimeError(
        "Evaluation gates FAILED. Review the report above. "
        + ("The candidate configuration does not meet the quality bar." if WHAT_IF
           else "The challenger agent does not meet the quality bar for promotion.")
    )
elif WHAT_IF:
    print("What-if run passed. Nothing was promoted: adopt the change through a PR so the gate run of record does."
          + (" PROMOTE_PROMPT ignored for what-if runs." if PROMOTE_PROMPT else ""))
else:
    print("All gates passed. Agent is ready for promotion.")
    if PROMOTE_PROMPT and reused_run_id:
        print("PROMOTE_PROMPT set, but this run was reused rather than evaluated; nothing promoted.")
    elif PROMOTE_PROMPT and evaluated_prompt.source == "registry":
        replaced = promote(PROMPT_NAME, evaluated_prompt.version)
        mlflow.MlflowClient().set_tag(run_id, "prompt_promoted", f"{PRODUCTION_ALIAS}=v{evaluated_prompt.version}")
        print(f"Promoted {PROMPT_NAME}@{PRODUCTION_ALIAS} -> v{evaluated_prompt.version}"
              + (f" (was v{replaced}; kept as @previous)" if replaced else " (already current)"))
    elif PROMOTE_PROMPT:
        print("PROMOTE_PROMPT set, but the evaluated prompt isn't from the registry; nothing promoted.")
