"""Unit tests for prompt_registry (registry calls faked; no workspace access)."""

from types import SimpleNamespace

import mlflow
import pytest

import prompt_registry as pr

NAME = "cat.sch.default_system_prompt"


def _pv(version, template="You are an analyst."):
    return SimpleNamespace(name=NAME, version=version, template=template, format=lambda: template)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    for var in ("SYSTEM_PROMPT_NAME", "SYSTEM_PROMPT_ALIAS", "SYSTEM_PROMPT_URI"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(pr, "use_uc_prompt_registry", lambda: None)


def test_bundled_prompt_is_a_plain_template():
    text = pr.bundled_system_prompt()
    assert "search_sec_filings" in text
    assert "{{" not in text  # no template variables, so format() returns it unchanged


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, None),
        ({"SYSTEM_PROMPT_NAME": NAME}, f"prompts:/{NAME}@production"),
        ({"SYSTEM_PROMPT_NAME": NAME, "SYSTEM_PROMPT_ALIAS": "staging"}, f"prompts:/{NAME}@staging"),
        ({"SYSTEM_PROMPT_NAME": NAME, "SYSTEM_PROMPT_URI": f"prompts:/{NAME}/7"}, f"prompts:/{NAME}/7"),
    ],
)
def test_system_prompt_uri(monkeypatch, env, expected):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert pr.system_prompt_uri() == expected


def test_load_unconfigured_uses_bundled():
    p = pr.load_system_prompt()
    assert (p.source, p.version, p.text) == ("bundled", None, pr.bundled_system_prompt())
    with pytest.raises(RuntimeError):
        pr.load_system_prompt(strict=True)


def test_load_from_registry(monkeypatch):
    monkeypatch.setenv("SYSTEM_PROMPT_NAME", NAME)
    seen = []
    monkeypatch.setattr(mlflow.genai, "load_prompt", lambda uri, **kw: seen.append(uri) or _pv(3, "v3 text"))
    p = pr.load_system_prompt()
    assert (p.source, p.version, p.text, p.name) == ("registry", 3, "v3 text", NAME)
    assert seen == [f"prompts:/{NAME}@production"]


def test_load_registry_failure(monkeypatch):
    monkeypatch.setenv("SYSTEM_PROMPT_NAME", NAME)

    def boom(*a, **k):
        raise ConnectionError("registry down")

    monkeypatch.setattr(mlflow.genai, "load_prompt", boom)
    p = pr.load_system_prompt()
    assert p.source == "bundled-fallback" and p.text == pr.bundled_system_prompt()
    with pytest.raises(ConnectionError):
        pr.load_system_prompt(strict=True)


@pytest.mark.parametrize(
    "latest, expect_created",
    [(None, True), (_pv(1, "same"), False), (_pv(1, "old"), True)],
)
def test_register_if_changed(monkeypatch, latest, expect_created):
    registered = []
    monkeypatch.setattr(pr, "latest_version", lambda name: latest)
    monkeypatch.setattr(
        mlflow.genai, "register_prompt",
        lambda **kw: registered.append(kw) or _pv(2, kw["template"]),
    )
    version, created = pr.register_if_changed(NAME, "same", "msg", {"git_sha": "abc"})
    assert created is expect_created
    assert len(registered) == int(expect_created)
    if not expect_created:
        assert version is latest


def test_latest_version_picks_highest_and_handles_missing(monkeypatch):
    class Page(list):  # PagedList-like: iterable with a continuation token
        token = None

    class FakeClient:
        def search_prompt_versions(self, name, page_token=None):
            if name.endswith("missing"):
                raise Exception("RESOURCE_DOES_NOT_EXIST: NOT_FOUND: Prompt does not exist.")
            return Page([_pv(2), _pv(5), _pv(3)])

    monkeypatch.setattr(mlflow, "MlflowClient", FakeClient)
    assert pr.latest_version(NAME).version == 5
    assert pr.latest_version("cat.sch.missing") is None


@pytest.mark.parametrize(
    "current, target, expected_calls, expected_return",
    [
        (None, 1, [("production", 1)], None),  # first promotion
        (4, 4, [], None),  # already current: no-op
        (4, 6, [("previous", 4), ("production", 6)], 4),  # keep rollback target
    ],
)
def test_promote(monkeypatch, current, target, expected_calls, expected_return):
    calls = []
    monkeypatch.setattr(pr, "alias_version", lambda name, alias: current)
    monkeypatch.setattr(
        mlflow.genai, "set_prompt_alias",
        lambda name, alias, version: calls.append((alias, version)),
    )
    assert pr.promote(NAME, target) == expected_return
    assert calls == expected_calls
