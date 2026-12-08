"""Policy: an agent may only run on a prompt registered in the MLflow Prompt Registry.

The eval gate enforces it, so it holds wherever the harness runs: PR checks, the
staging and prod deploys, the bundle's eval job and scripts/bump_eval.py.

1. Before evaluating, the harness refuses a prompt that is not a registry version
   (UNREGISTERED_PROMPT). Nothing is spent on a configuration that cannot pass.
2. The `registered_prompt` scorer checks every evaluated request: its trace must be
   linked to a registry version, and the system message that reached the model must
   be that version's text. gates.yml holds it in the block tier with floor 1.0, so a
   single request on an unregistered prompt fails the gate. This is what catches a
   prompt hardcoded in agent code, or a silent fallback to bundled text.

scripts/check_prompt_policy.py checks, without running anything, that every agent
in the repository is set up this way.

To bring an eval run made before the gate existed under it, score it from its
recorded traces (from the agent directory):

    uv run python eval/prompt_policy.py --run <run id> [--run <run id> ...]
"""

import functools
import json
import re

import mlflow
from mlflow.entities import Feedback, SpanType
from mlflow.genai.scorers import scorer

GATE = "registered_prompt"
LINKED_PROMPTS_TAG = "mlflow.linkedPrompts"  # set by MLflow when a prompt is loaded inside a trace

UNREGISTERED_PROMPT = (
    "POLICY VIOLATION: this agent must be evaluated on a prompt version from the MLflow Prompt "
    f"Registry (gate `{GATE}` in eval/gates.yml), but SYSTEM_PROMPT_NAME is not set, so the "
    "unregistered text in prompts/system_prompt.md would be used.\n"
    "Register it and point the harness at the registry:\n"
    "  SYSTEM_PROMPT_NAME=<catalog>.<schema>.default_system_prompt uv run python prompts/register.py"
)


def requires_registered_prompt(gates_config: dict) -> bool:
    """True when gates.yml holds the `registered_prompt` gate in the block tier."""
    for entry in gates_config.get("block") or []:
        if (entry if isinstance(entry, str) else next(iter(entry))) == GATE:
            return True
    return False


@functools.lru_cache(maxsize=64)
def registered_template(name: str, version: str):
    """Template of a registry version, or None if the registry has no such version."""
    if not mlflow.get_registry_uri().startswith("databricks-uc"):
        mlflow.set_registry_uri("databricks-uc")
    try:
        prompt_version = mlflow.MlflowClient().get_prompt_version(name, version)
    except Exception as e:
        if "not found" in str(e).lower() or "does not exist" in str(e).lower():
            return None
        raise
    return None if prompt_version is None else prompt_version.template


def linked_prompts(trace) -> list[dict]:
    """Registry versions MLflow linked to the trace: [{"name": ..., "version": ...}]."""
    try:
        items = json.loads((trace.info.tags or {}).get(LINKED_PROMPTS_TAG) or "[]")
    except ValueError:
        return []
    return [i for i in items if isinstance(i, dict) and i.get("name") and i.get("version")]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content blocks
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def _messages(value):
    """Message dicts anywhere in a model call's inputs (flat or nested lists)."""
    if isinstance(value, dict) and ("role" in value or "type" in value) and "content" in value:
        yield value
    elif isinstance(value, dict):
        yield from _messages(value.get("messages"))
    elif isinstance(value, list):
        for item in value:
            yield from _messages(item)


def model_messages(trace) -> list[tuple[str, str]]:
    """(role, text) of every message sent to a model in this trace."""
    sent = []
    for span_type in (SpanType.CHAT_MODEL, SpanType.LLM):
        for span in trace.search_spans(span_type=span_type):
            for message in _messages(span.inputs):
                sent.append((message.get("role") or message.get("type"), _text(message.get("content"))))
    return sent


def template_matches(template, text: str) -> bool:
    """Is `text` the registered template, with any {{variables}} filled in?"""
    if not isinstance(template, str):  # chat prompt: compare its system messages
        return any(
            template_matches(m.get("content") or "", text)
            for m in template or []
            if isinstance(m, dict) and m.get("role") == "system"
        )
    literal_parts = re.split(r"\{\{\s*[\w.]+\s*\}\}", template.strip())
    pattern = ".*".join(re.escape(part) for part in literal_parts)
    return re.fullmatch(pattern, text.strip(), flags=re.DOTALL) is not None


def check_trace(trace, load_template=registered_template) -> tuple[bool, str]:
    """(complies, why) for one request."""
    linked = linked_prompts(trace)
    if not linked:
        return False, (
            "No Prompt Registry version is linked to this request, so its prompt did not come from the registry."
        )
    templates = {f"{p['name']} v{p['version']}": load_template(p["name"], str(p["version"])) for p in linked}
    missing = [label for label, template in templates.items() if template is None]
    if missing:
        return False, f"The request is linked to a version the registry does not have: {', '.join(missing)}."

    labels = ", ".join(templates)
    sent = model_messages(trace)
    for role, text in sent:
        if role == "system" and not any(template_matches(t, text) for t in templates.values()):
            return False, (
                f"The model received a system prompt that is not {labels}. It starts: {text.strip()[:120]!r}"
            )
    if not any(template_matches(t, text) for _, text in sent for t in templates.values()):
        return False, f"{labels} is linked to the request, but its text never reached the model."
    return True, f"The prompt sent to the model is {labels} from the Prompt Registry."


@scorer
def registered_prompt(trace) -> Feedback:
    """Did this request run on a prompt version from the MLflow Prompt Registry?

    Deterministic, no judge. See check_trace for what is compared.
    """
    complies, why = check_trace(trace)
    return Feedback(value=complies, rationale=why)


# --- Scoring an existing run -------------------------------------------------------


def score_run(run_id: str) -> dict:
    """Apply the scorer to an eval run from its recorded traces.

    Logs a `registered_prompt` assessment on each trace that lacks one and the
    run's `registered_prompt/mean`. Safe to repeat.
    """
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    run = mlflow.get_run(run_id)
    traces = mlflow.search_traces(
        locations=[run.info.experiment_id], run_id=run_id, return_type="list", include_spans=True
    )
    if not traces:
        raise RuntimeError(f"Run {run_id} has no traces to score.")

    verdicts, added = [], 0
    for trace in traces:
        existing = [a for a in trace.info.assessments if a.name == GATE and getattr(a, "feedback", None)]
        if existing:
            verdicts.append(bool(existing[-1].feedback.value))
            continue
        complies, why = check_trace(trace)
        mlflow.log_feedback(
            trace_id=trace.info.trace_id,
            name=GATE,
            value=complies,
            rationale=why,
            source=AssessmentSource(source_type=AssessmentSourceType.CODE, source_id=GATE),
        )
        verdicts.append(complies)
        added += 1

    mean = sum(verdicts) / len(verdicts)
    tags = run.data.tags
    # Like the harness: only runs large enough to gate on describe the agent version.
    model_id = None if tags.get("eval_result") == "pilot" else tags.get("agent_version_id")
    mlflow.log_metrics({f"{GATE}/mean": mean}, run_id=run_id, model_id=model_id)
    return {"run_id": run_id, "traces": len(traces), "scored_now": added, "mean": mean}


if __name__ == "__main__":
    import argparse
    import os
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    from utils import retry_keychain_token_lookups

    parser = argparse.ArgumentParser(description="Score existing eval runs against the registered-prompt policy.")
    parser.add_argument("--run", action="append", required=True, help="MLflow run id (repeatable)")
    args = parser.parse_args()

    retry_keychain_token_lookups()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "databricks")
    for run_id in args.run:
        result = score_run(run_id)
        print(
            f"{result['run_id']}: {GATE}/mean = {result['mean']:.3f} over {result['traces']} traces "
            f"({result['scored_now']} scored now)"
        )
