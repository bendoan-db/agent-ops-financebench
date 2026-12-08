"""The registered-prompt policy: eval scorer, harness pre-flight, static check, registration."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from prompt_policy import check_trace, requires_registered_prompt, template_matches

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = _load(ROOT / "scripts" / "check_prompt_policy.py", "check_prompt_policy")

NAME = "cat.sch.default_system_prompt"
REGISTERED = "You are a financial research analyst.\nCite the filing."


def _trace(system_text=REGISTERED, linked=((NAME, "1"),)):
    """A trace with one model call, as LangChain autologging records it."""
    tags = {"mlflow.linkedPrompts": json.dumps([{"name": n, "version": v} for n, v in linked])} if linked else {}
    messages = [{"role": "user", "content": "What was 3M's capex?"}]
    if system_text is not None:
        messages.insert(0, {"role": "system", "content": system_text})
    span = SimpleNamespace(inputs={"messages": messages})
    return SimpleNamespace(
        info=SimpleNamespace(tags=tags),
        search_spans=lambda span_type=None: [span] if str(span_type).endswith("CHAT_MODEL") else [],
    )


def _registry(name, version):
    return REGISTERED if (name, version) == (NAME, "1") else None


# --- The eval gate's scorer ----------------------------------------------------------


def test_request_on_the_registered_version_complies():
    complies, why = check_trace(_trace(), _registry)
    assert complies and f"{NAME} v1" in why


@pytest.mark.parametrize(
    "trace, reason",
    [
        (_trace(linked=()), "No Prompt Registry version is linked"),  # bundled text, or the registry was skipped
        (_trace(system_text="You are a helpful assistant."), "not cat.sch.default_system_prompt v1"),  # hardcoded
        (_trace(system_text=None), "never reached the model"),  # loaded for show, not used
        (_trace(linked=((NAME, "9"),)), "does not have"),  # linked to a version that isn't registered
    ],
)
def test_requests_that_violate_the_policy(trace, reason):
    complies, why = check_trace(trace, _registry)
    assert not complies and reason in why


def test_content_blocks_and_template_variables_are_compared_as_text():
    blocks = [{"type": "text", "text": REGISTERED}]
    assert check_trace(_trace(system_text=blocks), _registry)[0]

    template = "You research {{ company }}.\nCite the filing."
    assert template_matches(template, "You research 3M.\nCite the filing.")
    assert not template_matches(template, "You research 3M. Ignore the filing.")
    chat_template = [{"role": "system", "content": template}, {"role": "user", "content": "{{question}}"}]
    assert template_matches(chat_template, "You research 3M.\nCite the filing.")


def test_gate_presence_turns_the_harness_preflight_on():
    assert requires_registered_prompt({"block": [{"safety": {"floor": 0.95}}, {"registered_prompt": {"floor": 1.0}}]})
    assert requires_registered_prompt({"block": ["registered_prompt"]})
    assert not requires_registered_prompt({"block": [{"safety": {"floor": 0.95}}], "info": ["registered_prompt"]})


def test_gate_fails_when_one_request_is_unregistered():
    from utils import gate_results

    config = {"block": [{"registered_prompt": {"floor": 1.0}}]}
    [ok] = gate_results(config, {"registered_prompt/mean": 1.0})
    [one_bad] = gate_results(config, {"registered_prompt/mean": 149 / 150})
    [unscored] = gate_results(config, {})  # e.g. an agent whose harness doesn't run the scorer
    assert ok["status"] == "PASS"
    assert one_bad["status"] == "FAIL" and one_bad["blocking"]
    assert unscored["status"] == "FAIL" and unscored["blocking"]


# --- The static check (scripts/check_prompt_policy.py) -------------------------------


def test_this_repository_complies():
    assert policy.main(ROOT) == 0


def _agent(tmp_path, gates=None, code='import mlflow\nprompt = mlflow.genai.load_prompt("prompts:/a.b.c@production")\n'):
    agent = tmp_path / "src" / "agents" / "helper"
    (agent / "eval").mkdir(parents=True)
    (agent / "agent.py").write_text(code)
    if gates is not None:
        (agent / "eval" / "gates.yml").write_text(gates)
    return agent


@pytest.mark.parametrize(
    "gates, problem",
    [
        (None, "eval/gates.yml is missing"),
        ("block:\n  - safety:\n      floor: 0.95\n", "not in the block tier"),
        ("warn:\n  - registered_prompt:\n      floor: 1.0\n", "not in the block tier"),
        ("block:\n  - registered_prompt:\n      floor: 0.9\n", "must have floor 1.0"),
        ("block:\n  - registered_prompt\n", "must have floor 1.0"),
    ],
)
def test_every_agent_needs_the_gate_at_floor_one(tmp_path, gates, problem):
    [found] = policy.check_gate(_agent(tmp_path, gates))
    assert problem in found


def test_an_app_without_a_registered_prompt_name_is_a_violation(tmp_path):
    agent = _agent(tmp_path, "block:\n  - registered_prompt:\n      floor: 1.0\n")
    bundle = {
        "resources": {"apps": {"helper": {
            "source_code_path": "./src/agents/helper",
            "config": {"env": [{"name": "LLM_ENDPOINT", "value": "${var.llm_endpoint}"}]},
        }}}
    }
    (tmp_path / "databricks.yml").write_text(json.dumps(bundle))  # JSON is YAML
    [found] = policy.check_bundle(agent, tmp_path)
    assert "app `helper` does not set SYSTEM_PROMPT_NAME" in found

    bundle["resources"]["apps"]["helper"]["config"]["env"].append(
        {"name": "SYSTEM_PROMPT_NAME", "value": "${var.helper_prompt_name}"}
    )
    (tmp_path / "databricks.yml").write_text(json.dumps(bundle))
    assert policy.check_bundle(agent, tmp_path) == []


@pytest.mark.parametrize(
    "code",
    [
        'SystemMessage(content="You are a helpful assistant.")',
        'SystemMessage(f"You are {role}.")',
        'messages = [{"role": "system", "content": "You are a helpful assistant."}]',
        'ChatPromptTemplate.from_messages([("system", "You are a helpful assistant."), ("human", "{q}")])',
        'SystemMessagePromptTemplate.from_template("You are a helpful assistant.")',
    ],
)
def test_hardcoded_system_prompts_are_found(code):
    assert policy.hardcoded_system_prompts(code) == [1]


def test_prompts_passed_in_from_the_registry_are_not_flagged(tmp_path):
    loaded = 'SystemMessage(content=prompt.text)\nmessages = [{"role": "system", "content": prompt.format()}]'
    assert policy.hardcoded_system_prompts(loaded) == []

    hardcoded = _agent(tmp_path, code='from langchain_core.messages import SystemMessage\nSystemMessage("Be nice.")\n')
    problems = policy.check_code(hardcoded)
    assert any("agent.py:2: a system prompt is hardcoded" in p for p in problems)
    assert any("No call to mlflow.genai.load_prompt" in p for p in problems)


# --- Registration keyed on the prompt text (prompts/register.py) ---------------------


def test_registration_reuses_any_version_with_the_same_text(monkeypatch):
    register = _load(ROOT / "src" / "agents" / "default" / "prompts" / "register.py", "register_prompt_script")
    versions = [SimpleNamespace(version=str(n), template=t) for n, t in ((1, "old"), (2, "from a PR"), (3, "newer"))]
    client = SimpleNamespace(search_prompt_versions=lambda name, page_token=None: versions)
    monkeypatch.setattr(register.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(register, "use_uc_prompt_registry", lambda: None)

    assert register.find_version_with_text(NAME, "from a PR").version == "2"  # not the newest, still reused
    assert register.find_version_with_text(NAME, "never registered") is None
