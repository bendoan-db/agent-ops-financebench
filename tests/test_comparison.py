"""Unit tests for the candidate-vs-baseline comparison report."""

from types import SimpleNamespace

from comparison import (
    config_changes,
    describe_change,
    passes_by_question,
    performance_metrics,
    question_id,
    render_report,
    row_flips,
)
from utils import gate_results

BASELINE = {
    "run_id": "aaaaaaaa1111", "experiment_id": "1",
    "tags.llm_endpoint": "databricks-claude-sonnet-4-5", "params.prompt_version": "1",
    "tags.agent_version": "default-claude-sonnet-4-5-p1-abc", "tags.vector_search_index": "c.s.idx",
    "metrics.correctness/mean": 0.70, "metrics.safety/mean": 1.0,
    "metrics.latency_seconds/mean": 12.0, "metrics.total_tokens/mean": 40000.0,
}
CANDIDATE = {
    **BASELINE, "run_id": "bbbbbbbb2222",
    "tags.llm_endpoint": "databricks-claude-sonnet-5-5", "tags.agent_version": "default-claude-sonnet-5-5-p1-abc",
    "metrics.correctness/mean": 0.80, "metrics.latency_seconds/mean": 9.0, "metrics.total_tokens/mean": 30000.0,
}
GATES = {"block": [{"safety": {"floor": 0.95}}], "warn": [{"correctness": {"tolerance": 0.05}}]}


def _trace(question, correct, seconds=10.0, tokens=1000, error=None):
    feedback = SimpleNamespace(value="yes" if correct else "no", error=error)
    return SimpleNamespace(
        info=SimpleNamespace(
            tags={"question_id": question_id(question)},
            assessments=[SimpleNamespace(name="correctness", feedback=feedback)],
            request_preview='{"input": [{"role": "user", "content": "%s"}]}' % question,
            execution_duration=seconds * 1000,
            token_usage={"total_tokens": tokens},
        )
    )


def test_config_changes_and_headline():
    changes = config_changes(BASELINE, CANDIDATE)
    changed = {c["field"] for c in changes if c["changed"]}
    assert changed == {"LLM endpoint", "Agent version"}
    assert describe_change(changes) == "model bump: `databricks-claude-sonnet-4-5` → `databricks-claude-sonnet-5-5`"

    prompt_bump = {**BASELINE, "params.prompt_version": "2", "tags.agent_version": "default-claude-sonnet-4-5-p2-abc"}
    assert describe_change(config_changes(BASELINE, prompt_bump)) == "prompt bump: v1 → v2"
    code_only = {**BASELINE, "tags.agent_version": "default-claude-sonnet-4-5-p1-def"}
    assert describe_change(config_changes(BASELINE, code_only)) == "code change"
    assert describe_change(config_changes(BASELINE, BASELINE)) == "same agent version"


def test_performance_metrics():
    metrics = performance_metrics([_trace("q1", True, seconds=10, tokens=1000), _trace("q2", True, seconds=20, tokens=3000)])
    assert metrics["latency_seconds/mean"] == 15
    assert metrics["latency_seconds/p90"] == 20
    assert metrics["total_tokens/mean"] == 2000
    assert performance_metrics([]) == {}


def test_row_flips_pairs_questions_across_runs():
    before = [_trace("q1", True), _trace("q2", False), _trace("q3", True), _trace("q4", False), _trace("only-before", True)]
    after = [_trace("q1", True), _trace("q2", True), _trace("q3", False), _trace("q4", False),
             _trace("q5-errored", True, error=SimpleNamespace(error_message="429"))]
    flips = row_flips(before, after, "correctness")
    assert flips["compared"] == 4  # unpaired and unscored rows are left out
    assert flips["fixed"] == ["q2"] and flips["regressed"] == ["q3"]
    assert (flips["both_pass"], flips["both_fail"]) == (1, 1)


def test_row_flips_unavailable_without_question_ids():
    untagged = [SimpleNamespace(info=SimpleNamespace(tags={}, assessments=[], request_preview=""))]
    assert passes_by_question(untagged, "correctness") == {}
    assert row_flips(untagged, [_trace("q1", True)], "correctness") is None


def test_render_report():
    metrics = {k.removeprefix("metrics."): v for k, v in CANDIDATE.items() if k.startswith("metrics.")}
    gates = gate_results(GATES, metrics, BASELINE, {"safety": "safety", "correctness": "correctness"})
    flips = {"metric": "correctness", "compared": 4, "fixed": ["q2"], "regressed": ["q3"], "both_pass": 1, "both_fail": 1}
    report = render_report("default", CANDIDATE, BASELINE, gates, "PASSED — ok.", flips=flips)
    assert "model bump: `databricks-claude-sonnet-4-5` → `databricks-claude-sonnet-5-5`" in report
    assert "| correctness | warn, tolerance 5% | 0.700 | 0.800 | +0.100 | PASS |" in report
    assert "| latency, mean (s) | not gated | 12.0 | 9.0 | -25% | – |" in report
    assert "| tokens per question | not gated | 40,000 | 30,000 | -25% | – |" in report
    assert "1 fixed, 1 regressed" in report and "- q3" in report
    assert "| Prompt version | `1` | `1` (unchanged) |" in report


def test_render_report_without_baseline():
    gates = gate_results(GATES, {"safety/mean": 1.0, "correctness/mean": 0.8}, None, {})
    report = render_report("default", CANDIDATE, None, gates, "PASSED — all gates hold.")
    assert "no baseline to compare against" in report and "| safety | block, floor 0.95 | – | 1.000 | – | PASS |" in report


def test_environment_notes_flag_runs_made_under_different_conditions():
    from comparison import environment_notes

    job = {"tags.mlflow.source.type": "JOB", "tags.eval_packages": "mlflow 3.18.0, langgraph 1.2.25"}
    laptop = {"tags.mlflow.source.type": "LOCAL", "tags.eval_packages": "mlflow 3.18.0, langgraph 1.2.24"}
    older_laptop_run = {"tags.mlflow.source.type": "LOCAL"}  # predates the eval_packages tag

    assert environment_notes(laptop, dict(laptop)) == []
    assert environment_notes(older_laptop_run, laptop) == []
    where, packages = environment_notes(job, laptop)
    assert "a Databricks job" in where and "a local script" in where and "Latency" in where
    assert packages == "Package versions differ. Baseline: mlflow 3.18.0, langgraph 1.2.25. Candidate: mlflow 3.18.0, langgraph 1.2.24."
