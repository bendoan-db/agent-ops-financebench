"""Unit tests for agent versioning (MLflow calls faked; no workspace access)."""

from types import SimpleNamespace

import mlflow
import pytest

import agent_version as av
from prompt_registry import ResolvedPrompt

PROMPT_V1 = ResolvedPrompt(text="You are an analyst.", source="registry", name="cat.sch.prompt", version=1)
PROMPT_V2 = ResolvedPrompt(text="You are a careful analyst.", source="registry", name="cat.sch.prompt", version=2)
BUNDLED = ResolvedPrompt(text="You are an analyst.", source="bundled")


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    # The fingerprint includes the Vector Search index, which defaults to the project schema.
    monkeypatch.setenv("CATALOG", "cat")
    monkeypatch.setenv("SCHEMA", "sch")
    monkeypatch.delenv("VECTOR_SEARCH_INDEX", raising=False)
    monkeypatch.setattr(av, "_recorded", {})
    monkeypatch.setattr(av, "_retry_after", {})
    monkeypatch.setattr(av, "served_model_params", lambda endpoint: {"llm_model": f"system.ai.{endpoint}"})


def test_name_identifies_model_prompt_and_code():
    version = av.describe_agent_version("databricks-claude-sonnet-4-5", PROMPT_V1)
    assert version.name == f"default-claude-sonnet-4-5-p1-{av.fingerprint()}"
    assert version.params["llm_endpoint"] == "databricks-claude-sonnet-4-5"
    assert version.params["prompt_version"] == "1"
    assert not set('/:.%"\'') & set(version.name)  # valid LoggedModel name


def test_model_bump_and_prompt_bump_each_change_the_version():
    base = av.describe_agent_version("databricks-claude-sonnet-4-5", PROMPT_V1).name
    assert av.describe_agent_version("databricks-claude-sonnet-5-5", PROMPT_V1).name != base
    assert av.describe_agent_version("databricks-claude-sonnet-4-5", PROMPT_V2).name != base
    assert av.describe_agent_version("databricks-claude-sonnet-4-5", PROMPT_V1).name == base  # deterministic


def test_bundled_prompt_is_identified_by_content():
    a = av.describe_agent_version("ep", BUNDLED).name
    b = av.describe_agent_version("ep", ResolvedPrompt(text="Different text.", source="bundled")).name
    assert "-pfile" in a and a != b


def test_fingerprint_follows_code_and_index(monkeypatch):
    before = av.fingerprint()
    monkeypatch.setenv("VECTOR_SEARCH_INDEX", "cat.sch.other_index")
    assert av.fingerprint() != before


def _fake_mlflow(monkeypatch, existing=()):
    calls = {"created": [], "linked": []}
    monkeypatch.setattr(mlflow, "search_logged_models", lambda **kw: list(existing))

    def create(name, params, model_type):
        calls["created"].append((name, params, model_type))
        return SimpleNamespace(model_id="m-new", params=params, creation_timestamp=1)

    monkeypatch.setattr(mlflow, "create_external_model", create)
    client = SimpleNamespace(link_prompt_version_to_model=lambda **kw: calls["linked"].append(kw))
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: client)
    return calls


def test_ensure_creates_once_and_links_prompt(monkeypatch):
    calls = _fake_mlflow(monkeypatch)
    first = av.ensure_agent_version("databricks-claude-sonnet-4-5", PROMPT_V1)
    second = av.ensure_agent_version("databricks-claude-sonnet-4-5", PROMPT_V1)
    assert first.model_id == "m-new" and second is first
    assert len(calls["created"]) == 1  # cached after the first request
    name, params, model_type = calls["created"][0]
    assert model_type == "agent" and params["llm_model"] == "system.ai.databricks-claude-sonnet-4-5"
    assert calls["linked"] == [{"name": "cat.sch.prompt", "version": "1", "model_id": "m-new"}]


def test_ensure_reuses_existing_version(monkeypatch):
    existing = [
        SimpleNamespace(model_id="m-newer", params={"llm_endpoint": "x"}, creation_timestamp=20),
        SimpleNamespace(model_id="m-oldest", params={"llm_endpoint": "x"}, creation_timestamp=10),
    ]
    calls = _fake_mlflow(monkeypatch, existing)
    assert av.ensure_agent_version("x", PROMPT_V1).model_id == "m-oldest"
    assert calls["created"] == []


def test_ensure_fails_soft_unless_strict(monkeypatch):
    def boom(**kw):
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(mlflow, "search_logged_models", boom)
    version = av.ensure_agent_version("ep", PROMPT_V1)
    assert version.model_id is None and version.name.startswith("default-ep-p1-")  # traces still get the name
    with pytest.raises(ConnectionError):
        av.ensure_agent_version("ep", PROMPT_V1, strict=True)
