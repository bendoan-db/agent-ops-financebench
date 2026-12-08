"""The agent's system prompt, versioned in the MLflow Prompt Registry (Unity Catalog).

Lifecycle:

- Source of truth for the text is ``prompts/system_prompt.md`` in git, reviewed like code.
- ``prompts/register.py`` registers it as a new immutable version when the text changed
  and points the ``candidate`` alias at it.
- The eval harness evaluates a pinned version; when a full run passes the gates it can
  promote that version to ``production`` (the previous one is kept as ``previous``).
- The served agent loads ``prompts:/<name>@production`` per request. MLflow caches alias
  lookups for ``MLFLOW_ALIAS_PROMPT_CACHE_TTL_SECONDS`` (60s), so promoting or rolling back
  reaches running apps within a minute, with no redeploy.

Configuration (env):

- ``SYSTEM_PROMPT_NAME``  UC name, ``<catalog>.<schema>.default_system_prompt``
- ``SYSTEM_PROMPT_ALIAS`` alias to serve (default ``production``)
- ``SYSTEM_PROMPT_URI``   full override, e.g. ``prompts:/<name>/7``; the eval harness pins
  versions this way

Loading inside a trace links the prompt version to it (``mlflow.linkedPrompts``), and inside
an MLflow run links it to the run, so traces and eval runs record exactly which version ran.
"""

from __future__ import annotations

import functools
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import mlflow

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_PROMPT_FILE = PROMPTS_DIR / "system_prompt.md"
SYSTEM_PROMPT_BASENAME = "default_system_prompt"

PRODUCTION_ALIAS = "production"  # what the app serves
CANDIDATE_ALIAS = "candidate"  # latest registered from git, awaiting evaluation
PREVIOUS_ALIAS = "previous"  # production before the last promotion (rollback target)


@dataclass(frozen=True)
class ResolvedPrompt:
    text: str
    source: str  # "registry" | "bundled" (not configured) | "bundled-fallback" (registry failed)
    uri: str | None = None  # what was requested, e.g. prompts:/<name>@production
    name: str | None = None
    version: int | None = None


@functools.lru_cache(maxsize=1)
def bundled_system_prompt() -> str:
    """The prompt text shipped with the code (prompts/system_prompt.md)."""
    return SYSTEM_PROMPT_FILE.read_text()


def system_prompt_name() -> str | None:
    return os.environ.get("SYSTEM_PROMPT_NAME") or None


def system_prompt_uri() -> str | None:
    if uri := os.environ.get("SYSTEM_PROMPT_URI"):
        return uri
    if name := system_prompt_name():
        return f"prompts:/{name}@{os.environ.get('SYSTEM_PROMPT_ALIAS') or PRODUCTION_ALIAS}"
    return None


def use_uc_prompt_registry() -> None:
    """Prompts live in Unity Catalog. Tracking may be local (e.g. local dev), so set
    the registry explicitly unless the environment chose one."""
    if not os.environ.get("MLFLOW_REGISTRY_URI"):
        mlflow.set_registry_uri("databricks-uc")


def load_system_prompt(strict: bool = False) -> ResolvedPrompt:
    """Resolve the system prompt for one request.

    Not configured -> the bundled text. Registry error -> the bundled text with
    source="bundled-fallback" (a warning is logged and callers tag the trace),
    unless strict=True, in which case the error propagates (the eval harness must
    never silently evaluate a different prompt than it reports).
    """
    uri = system_prompt_uri()
    if uri is None:
        if strict:
            raise RuntimeError("No prompt configured: set SYSTEM_PROMPT_NAME or SYSTEM_PROMPT_URI.")
        return ResolvedPrompt(text=bundled_system_prompt(), source="bundled")

    use_uc_prompt_registry()
    try:
        prompt = mlflow.genai.load_prompt(uri)
    except Exception as e:
        if strict:
            raise
        logger.warning("Could not load %s from the prompt registry (%s); using the bundled prompt.", uri, e)
        return ResolvedPrompt(text=bundled_system_prompt(), source="bundled-fallback", uri=uri)
    return ResolvedPrompt(
        text=prompt.format(), source="registry", uri=uri, name=prompt.name, version=int(prompt.version)
    )


# --- Registration and promotion (deploy-time; used by prompts/register.py and eval) ---


def _load_or_none(uri: str):
    try:
        return mlflow.genai.load_prompt(uri, allow_missing=True, cache_ttl_seconds=0)
    except Exception as e:  # a missing alias raises on some backends instead of returning None
        if "not found" in str(e).lower() or "does not exist" in str(e).lower():
            return None
        raise


def latest_version(name: str):
    """Newest PromptVersion of `name`, or None if the prompt doesn't exist.

    (The `@latest` alias isn't supported by the Unity Catalog backend; it resolves
    to None, which would make every registration look like the first.)
    """
    use_uc_prompt_registry()
    client = mlflow.MlflowClient()
    newest, token = None, None
    try:
        while True:
            page = client.search_prompt_versions(name, page_token=token)
            for pv in page:
                if newest is None or int(pv.version) > int(newest.version):
                    newest = pv
            token = getattr(page, "token", None) or getattr(page, "next_page_token", None)
            if not token:
                return newest
    except Exception as e:
        if "NOT_FOUND" in str(e) or "does not exist" in str(e).lower():
            return None
        raise


def register_if_changed(name: str, template: str, commit_message: str, tags: dict | None = None):
    """Register `template` as a new version unless it equals the newest version.

    Returns (prompt_version, created). Idempotent, so CI can run it on every deploy
    without creating duplicate versions.
    """
    use_uc_prompt_registry()
    latest = latest_version(name)
    if latest is not None and latest.template == template:
        return latest, False
    created = mlflow.genai.register_prompt(
        name=name, template=template, commit_message=commit_message, tags=tags or {}
    )
    return created, True


def alias_version(name: str, alias: str) -> int | None:
    use_uc_prompt_registry()
    prompt = _load_or_none(f"prompts:/{name}@{alias}")
    return int(prompt.version) if prompt is not None else None


def promote(name: str, version: int, alias: str = PRODUCTION_ALIAS, previous_alias: str = PREVIOUS_ALIAS):
    """Point `alias` at `version`, keeping the version it replaces under `previous_alias`.

    Returns the replaced version (None if the alias was unset or already there).
    Roll back with: promote(name, alias_version(name, "previous")).
    """
    use_uc_prompt_registry()
    current = alias_version(name, alias)
    if current == int(version):
        return None
    if current is not None:
        mlflow.genai.set_prompt_alias(name=name, alias=previous_alias, version=current)
    mlflow.genai.set_prompt_alias(name=name, alias=alias, version=int(version))
    return current
