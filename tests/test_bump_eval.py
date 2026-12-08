"""Unit tests for scripts/bump_eval.py (the harness subprocess is faked)."""

import argparse
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "bump_eval.py"
spec = importlib.util.spec_from_file_location("bump_eval", SCRIPT)
bump_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump_eval)


def _args(**overrides):
    defaults = dict(llm_endpoint=None, prompt_alias=None, prompt_version=None, baseline_llm_endpoint=None,
                    agents=None, dataset=None, limit=None, no_reuse=False, report_file=None, log_dir=None)
    return argparse.Namespace(**{**defaults, **overrides})


def _summary(status, version, run_id, **extra):
    return {"status": status, "reused": False, "pilot": False, "run_id": run_id, "change": "model bump",
            "agent_version": {"name": version}, "report_markdown": f"report for {version}", **extra}


def test_finds_agents_with_a_harness():
    assert [a.name for a in bump_eval.find_agents(None)] == ["default"]
    with pytest.raises(SystemExit):
        bump_eval.find_agents(["missing"])


def test_baseline_is_production_and_candidate_applies_the_bump():
    args = _args(llm_endpoint="new-model")
    assert bump_eval.baseline_env(args) == {
        "EVAL_PROMPT_ALIAS": "production", "EVAL_PROMPT_VERSION": "", "EVAL_WHAT_IF": "false", "EVAL_BASELINE_RUN_ID": "",
    }
    candidate = bump_eval.candidate_env(args, "run-base")
    assert candidate["LLM_ENDPOINT"] == "new-model"
    assert candidate["EVAL_WHAT_IF"] == "true" and candidate["EVAL_BASELINE_RUN_ID"] == "run-base"
    assert candidate["EVAL_PROMPT_ALIAS"] == "production"  # model bump keeps the production prompt

    prompt_bump = bump_eval.candidate_env(_args(prompt_alias="candidate", baseline_llm_endpoint="old-model"), "run-base")
    assert prompt_bump["EVAL_PROMPT_ALIAS"] == "candidate" and prompt_bump["LLM_ENDPOINT"] == "old-model"


@pytest.mark.parametrize(
    "baseline, candidate, expected_status",
    [
        (_summary("passed", "v-old", "r1"), _summary("passed", "v-new", "r2"), "passed"),
        (_summary("failed", "v-old", "r1"), _summary("failed", "v-new", "r2"), "failed"),  # baseline's own gate doesn't matter
        (_summary("invalid", "v-old", "r1"), None, "error"),
        (None, None, "error"),
        (_summary("passed", "v-old", "r1"), None, "error"),
    ],
)
def test_evaluate_agent(monkeypatch, tmp_path, baseline, candidate, expected_status):
    results = iter([baseline, candidate])
    seen = []

    def fake_run(agent_dir, overrides, args, log_file):
        seen.append(overrides)
        return next(results)

    monkeypatch.setattr(bump_eval, "run_harness", fake_run)
    outcome = bump_eval.evaluate_agent(bump_eval.PROJECT_ROOT / "src" / "agents" / "default", _args(llm_endpoint="new"), tmp_path)
    assert outcome["status"] == expected_status
    if expected_status in ("passed", "failed"):
        assert seen[1]["EVAL_BASELINE_RUN_ID"] == "r1"
        assert outcome["report"] == "report for v-new"


def test_run_harness_passes_the_dataset_only_when_given(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(bump_eval.subprocess, "run", lambda cmd, env, **kwargs: seen.append(env))
    monkeypatch.delenv("EVAL_DATASET", raising=False)

    bump_eval.run_harness(tmp_path, {}, _args(dataset="finance_research_sample"), tmp_path / "a.log")
    bump_eval.run_harness(tmp_path, {}, _args(), tmp_path / "b.log")
    assert seen[0]["EVAL_DATASET"] == "finance_research_sample"
    assert "EVAL_DATASET" not in seen[1]  # the harness default (the full dataset) applies
