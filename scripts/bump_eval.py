#!/usr/bin/env python3
"""Evaluate a model or prompt bump against what is in production, for every agent.

    python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5
    python scripts/bump_eval.py --prompt-alias candidate
    python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5 --dataset finance_research_sample   # quick pilot

For each agent under src/agents/ that has an eval harness, this:

1. Gets a baseline: the production configuration (current LLM endpoint, prompt
   @production). If that exact agent version already has a complete evaluation
   on the dataset, it is reused; otherwise it is evaluated now. The dataset is
   an MLflow evaluation dataset: the full one by default, or --dataset.
2. Evaluates the candidate configuration against that baseline as a what-if run:
   same questions, same scorers, same gates (eval/gates.yml). What-if runs never
   become the champion, so nothing changes for the deployed agent.
3. Prints a report per agent: what changed, every metric side by side, latency
   and token usage, and which questions were fixed or regressed.

Nothing is deployed or promoted. To adopt a bump, change `llm_endpoint` in
databricks.yml (or promote the prompt) through a PR; CI then runs the gate.

Exit code: 0 if every candidate passes its gates, 1 if any fails, 2 if an
evaluation could not be completed. Pilot runs (the 10-question sample dataset,
or --limit) are informational and only return 2 on errors.

Needs `uv` and Databricks auth (DATABRICKS_CONFIG_PROFILE, or DATABRICKS_HOST and
DATABRICKS_TOKEN), like the harness itself. Standard library only.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HARNESS = Path("eval") / "evaluate_agent.py"


def find_agents(only: list[str] | None) -> list[Path]:
    agents = sorted(p.parents[1] for p in (PROJECT_ROOT / "src" / "agents").glob(f"*/{HARNESS}"))
    if only:
        missing = set(only) - {a.name for a in agents}
        if missing:
            sys.exit(f"No eval harness found for agent(s): {', '.join(sorted(missing))}")
        agents = [a for a in agents if a.name in only]
    return agents


def baseline_env(args) -> dict:
    """The production configuration: current endpoint, prompt @production."""
    env = {
        "EVAL_PROMPT_ALIAS": "production",
        "EVAL_PROMPT_VERSION": "",
        "EVAL_WHAT_IF": "false",
        "EVAL_BASELINE_RUN_ID": "",
    }
    if args.baseline_llm_endpoint:
        env["LLM_ENDPOINT"] = args.baseline_llm_endpoint
    return env


def candidate_env(args, baseline_run_id: str) -> dict:
    """The production configuration with the bump applied, compared to the baseline run."""
    env = {
        "EVAL_PROMPT_ALIAS": args.prompt_alias or "production",
        "EVAL_PROMPT_VERSION": args.prompt_version or "",
        "EVAL_WHAT_IF": "true",
        "EVAL_BASELINE_RUN_ID": baseline_run_id,
    }
    if endpoint := (args.llm_endpoint or args.baseline_llm_endpoint):
        env["LLM_ENDPOINT"] = endpoint
    return env


def run_harness(agent_dir: Path, overrides: dict, args, log_file: Path) -> dict | None:
    """Run the agent's eval harness; return its JSON summary, or None if it produced none."""
    result_file = log_file.with_suffix(".json")
    env = {
        **os.environ,
        **overrides,
        **({"EVAL_DATASET": args.dataset} if args.dataset else {}),
        "EVAL_LIMIT": str(args.limit or ""),
        "EVAL_REUSE": "false" if args.no_reuse else "true",
        "EVAL_RESULT_FILE": str(result_file),
        "PROMOTE_PROMPT": "false",
        "GITHUB_STEP_SUMMARY": "",  # this script writes the combined summary
    }
    with open(log_file, "w") as log:
        subprocess.run(
            ["uv", "run", "python", str(HARNESS)], cwd=agent_dir, env=env, stdout=log, stderr=subprocess.STDOUT
        )
    return json.loads(result_file.read_text()) if result_file.exists() else None


def evaluate_agent(agent_dir: Path, args, log_dir: Path) -> dict:
    """Baseline then candidate for one agent. Returns {agent, status, report, ...}."""
    name = agent_dir.name
    outcome = {"agent": name, "status": "error", "report": ""}

    print(f"[{name}] baseline: production configuration ...", flush=True)
    baseline_log = log_dir / f"{name}-baseline.log"
    baseline = run_harness(agent_dir, baseline_env(args), args, baseline_log)
    if baseline is None or baseline["status"] == "invalid":
        outcome["report"] = (
            f"### `{name}` agent\n\n**ERROR — the baseline could not be evaluated"
            f"{' (too many unscored questions)' if baseline else ''}.** See {baseline_log}."
        )
        return outcome
    print(
        f"[{name}]   {baseline['agent_version']['name']} "
        f"({'reused run' if baseline['reused'] else 'evaluated, run'} {baseline['run_id'][:8]})",
        flush=True,
    )

    print(f"[{name}] candidate ...", flush=True)
    candidate_log = log_dir / f"{name}-candidate.log"
    candidate = run_harness(agent_dir, candidate_env(args, baseline["run_id"]), args, candidate_log)
    if candidate is None:
        outcome["report"] = (
            f"### `{name}` agent\n\n**ERROR — the candidate evaluation crashed before producing a result.** "
            f"See {candidate_log}."
        )
        return outcome
    print(
        f"[{name}]   {candidate['agent_version']['name']} "
        f"({'reused run' if candidate['reused'] else 'evaluated, run'} {candidate['run_id'][:8]}): "
        f"{candidate['status']}",
        flush=True,
    )

    outcome.update(
        status=candidate["status"],
        pilot=candidate["pilot"],
        change=candidate.get("change"),
        baseline_version=baseline["agent_version"]["name"],
        candidate_version=candidate["agent_version"]["name"],
        report=candidate["report_markdown"],
    )
    if outcome["baseline_version"] == outcome["candidate_version"]:
        outcome["report"] += (
            "\n> The candidate is the production configuration, so any difference between the two runs "
            "is run-to-run noise.\n"
        )
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm-endpoint", help="candidate Model Serving endpoint (model bump)")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt-alias", help="candidate prompt alias, e.g. candidate (prompt bump)")
    prompt.add_argument("--prompt-version", help="candidate prompt version (prompt bump)")
    parser.add_argument("--baseline-llm-endpoint", help="production endpoint (default: $LLM_ENDPOINT, else each agent's default)")
    parser.add_argument("--agents", help="comma-separated agent names (default: all with an eval harness)")
    parser.add_argument("--dataset", help="MLflow evaluation dataset (default: each agent's full dataset), "
                                          "e.g. finance_research_sample for a quick pilot on 10 questions")
    parser.add_argument("--limit", type=int, help="pilot: evaluate a fixed subset of N questions from the dataset")
    parser.add_argument("--no-reuse", action="store_true", help="re-evaluate even if an identical agent version was already evaluated")
    parser.add_argument("--report-file", help="write the Markdown report here")
    parser.add_argument("--log-dir", help="directory for per-agent harness logs (default: a temp dir)")
    args = parser.parse_args()
    if not (args.llm_endpoint or args.prompt_alias or args.prompt_version):
        parser.error("nothing to evaluate: pass --llm-endpoint and/or --prompt-alias / --prompt-version")

    agents = find_agents(args.agents.split(",") if args.agents else None)
    if not agents:
        sys.exit("No agents with an eval harness found under src/agents/.")
    log_dir = Path(args.log_dir or tempfile.mkdtemp(prefix="bump-eval-"))
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"Evaluating {len(agents)} agent(s): {', '.join(a.name for a in agents)}. Logs: {log_dir}", flush=True)

    outcomes = [evaluate_agent(agent, args, log_dir) for agent in agents]

    bump = " + ".join(
        part for part in (
            f"model `{args.llm_endpoint}`" if args.llm_endpoint else "",
            f"prompt @{args.prompt_alias}" if args.prompt_alias else "",
            f"prompt v{args.prompt_version}" if args.prompt_version else "",
        ) if part
    )
    scope = ", ".join(
        part for part in (
            f"dataset `{args.dataset}`" if args.dataset else "",
            f"a fixed subset of {args.limit} questions" if args.limit else "",
        ) if part
    )
    lines = [f"## Bump evaluation: {bump}" + (f" ({scope})" if scope else ""), ""]
    lines += ["| Agent | Change | Result |", "|---|---|---|"]
    for o in outcomes:
        result = o["status"].upper() + (" (pilot, informational)" if o.get("pilot") else "")
        lines.append(f"| `{o['agent']}` | {o.get('change') or '–'} | {result} |")
    lines.append("")
    for o in outcomes:
        lines += [o["report"], ""]
    report = "\n".join(lines)

    print("\n" + report)
    if args.report_file:
        Path(args.report_file).write_text(report)
    if step_summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(step_summary, "a") as f:
            f.write(report + "\n")

    if any(o["status"] in ("error", "invalid") for o in outcomes):
        return 2
    if any(o["status"] == "failed" and not o.get("pilot") for o in outcomes):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
