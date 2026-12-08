#!/usr/bin/env python3
"""Policy check: every agent must run on a prompt registered in the MLflow Prompt Registry.

    uv run python ../../../scripts/check_prompt_policy.py      # from an agent directory

Static: it reads the repository and runs nothing, so it fails a pull request in
seconds. For every agent under src/agents/ it requires:

1. Eval gate. eval/gates.yml holds `registered_prompt` in the block tier with
   floor 1.0. That gate checks every evaluated request against the registry
   (eval/prompt_policy.py), so the pipeline cannot promote an agent that ran on
   anything else.
2. Bundle wiring. Each app in the bundle that serves the agent gets
   SYSTEM_PROMPT_NAME, the Unity Catalog name of its registered prompt.
3. Code. The agent loads prompts with mlflow.genai.load_prompt and does not
   hardcode a system prompt (a SystemMessage or a {"role": "system"} message built
   from a string literal).

Exit code 1 if any agent violates the policy. Needs PyYAML, which every agent's
environment has.
"""

import ast
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GATE = "registered_prompt"
SKIPPED_DIRS = {".venv", "__pycache__", "eval", "tests", ".ruff_cache"}


def agent_dirs(root: Path) -> list[Path]:
    """Every directory under src/agents/ that holds Python source."""
    agents = root / "src" / "agents"
    return sorted(d for d in agents.iterdir() if d.is_dir() and any(d.glob("*.py"))) if agents.is_dir() else []


# --- 1. Eval gate ------------------------------------------------------------------


def check_gate(agent_dir: Path) -> list[str]:
    gates_file = agent_dir / "eval" / "gates.yml"
    if not gates_file.exists():
        return ["eval/gates.yml is missing, so nothing checks the agent's prompt before promotion."]
    config = yaml.safe_load(gates_file.read_text()) or {}
    for entry in config.get("block") or []:
        name, options = (entry, {}) if isinstance(entry, str) else next(iter(entry.items()))
        if name == GATE:
            floor = (options or {}).get("floor")
            if isinstance(floor, (int, float)) and not isinstance(floor, bool) and floor >= 1:
                return []
            return [f"eval/gates.yml: `{GATE}` must have floor 1.0 (found {floor!r}); every request must comply."]
    return [f"eval/gates.yml: `{GATE}` is not in the block tier."]


# --- 2. Bundle wiring ----------------------------------------------------------------


def bundle_apps(root: Path) -> dict:
    """App resources from databricks.yml and the files it includes."""
    bundle_file = root / "databricks.yml"
    if not bundle_file.exists():
        return {}
    bundle = yaml.safe_load(bundle_file.read_text()) or {}
    apps = dict((bundle.get("resources") or {}).get("apps") or {})
    for pattern in bundle.get("include") or []:
        for path in sorted(root.glob(pattern)):
            included = yaml.safe_load(path.read_text()) or {}
            apps.update((included.get("resources") or {}).get("apps") or {})
    return apps


def check_bundle(agent_dir: Path, root: Path) -> list[str]:
    problems = []
    for key, app in bundle_apps(root).items():
        source = app.get("source_code_path")
        if not source or (root / source).resolve() != agent_dir.resolve():
            continue
        env = {e.get("name"): e for e in (app.get("config") or {}).get("env") or [] if isinstance(e, dict)}
        entry = env.get("SYSTEM_PROMPT_NAME")
        if not entry or not (entry.get("value") or entry.get("value_from")):
            problems.append(
                f"databricks.yml: app `{key}` does not set SYSTEM_PROMPT_NAME, so it would serve the "
                "unregistered text bundled with the code."
            )
    return problems


# --- 3. Code -------------------------------------------------------------------------

SYSTEM_MESSAGE_CALLS = {"SystemMessage", "SystemMessagePromptTemplate"}


def _is_literal_text(node) -> bool:
    return isinstance(node, ast.JoinedStr) or (isinstance(node, ast.Constant) and isinstance(node.value, str))


def _is_system(node) -> bool:
    return isinstance(node, ast.Constant) and node.value == "system"


def hardcoded_system_prompts(source: str) -> list[int]:
    """Line numbers where a system prompt is built from a string literal."""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            func = node.func.value if isinstance(node.func, ast.Attribute) and node.func.attr.startswith("from_") else node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            arguments = [*node.args[:1], *(k.value for k in node.keywords if k.arg in ("content", "template"))]
            if name in SYSTEM_MESSAGE_CALLS and any(_is_literal_text(a) for a in arguments):
                lines.append(node.lineno)
        elif isinstance(node, ast.Dict):
            items = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
            if _is_system(items.get("role")) and _is_literal_text(items.get("content")):
                lines.append(node.lineno)
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            if _is_system(node.elts[0]) and _is_literal_text(node.elts[1]):
                lines.append(node.lineno)
    return sorted(set(lines))


def agent_sources(agent_dir: Path) -> list[Path]:
    return sorted(
        p for p in agent_dir.rglob("*.py") if not SKIPPED_DIRS & set(p.relative_to(agent_dir).parts[:-1])
    )


def check_code(agent_dir: Path) -> list[str]:
    problems, loads_from_registry = [], False
    for path in agent_sources(agent_dir):
        source = path.read_text()
        loads_from_registry = loads_from_registry or "load_prompt(" in source
        for line in hardcoded_system_prompts(source):
            problems.append(
                f"{path.relative_to(agent_dir)}:{line}: a system prompt is hardcoded in code. "
                "Load it from the registry (mlflow.genai.load_prompt)."
            )
    if not loads_from_registry:
        problems.append("No call to mlflow.genai.load_prompt: the agent does not read its prompt from the registry.")
    return problems


# --- Report --------------------------------------------------------------------------

CHECKS = [
    ("eval gate", "`registered_prompt` is a block gate with floor 1.0", lambda agent, root: check_gate(agent)),
    ("bundle", "the app that serves it is given SYSTEM_PROMPT_NAME", check_bundle),
    ("code", "prompts are loaded from the registry, none hardcoded", lambda agent, root: check_code(agent)),
]


def check_agent(agent_dir: Path, root: Path = PROJECT_ROOT) -> dict:
    """{check name: [problems]} for one agent."""
    return {name: check(agent_dir, root) for name, _, check in CHECKS}


def main(root: Path = PROJECT_ROOT) -> int:
    agents = agent_dirs(root)
    if not agents:
        print("No agents found under src/agents/.")
        return 1
    print("Policy: every agent must run on a prompt registered in the MLflow Prompt Registry.\n")
    violations = 0
    for agent in agents:
        print(f"{agent.name}")
        results = check_agent(agent, root)
        for name, passing, _ in CHECKS:
            problems = results[name]
            violations += len(problems)
            if not problems:
                print(f"  PASS  {name}: {passing}")
            for problem in problems:
                print(f"  FAIL  {name}: {problem}")
    print(f"\n{'OK' if not violations else 'POLICY VIOLATION'}: {len(agents)} agent(s) checked, {violations} problem(s).")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
