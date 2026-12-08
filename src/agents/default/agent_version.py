"""Agent versions: which model, prompt and code produced a trace or an eval result.

An agent version is an MLflow LoggedModel in the active experiment. It is an
"external" model: metadata only, since the code itself is deployed by the bundle.
Its name is the configuration that determines behavior:

    <agent>-<llm endpoint>-p<prompt version>-<fingerprint>
    e.g. default-claude-sonnet-4-5-p1-3fa9c1d2

so bumping the model endpoint, promoting a prompt version, or changing the code
each produce a new version, and the same configuration always maps to the same
version: in evaluation, in CI and in the deployed app. The LoggedModel carries the
configuration as params, is linked to its Prompt Registry version, and collects
the traces and evaluation metrics produced by that configuration. The experiment's
Versions tab then shows every agent version side by side.

The name uses the endpoint *name*. If you route models behind a stable endpoint
name (for example a gateway route), bump the route name with the model, or the
version will not change. The served model is recorded as a param (`llm_model`).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import mlflow

from prompt_registry import ResolvedPrompt
from retrieval import vector_search_index

logger = logging.getLogger(__name__)

AGENT_NAME = "default"
AGENT_DIR = Path(__file__).resolve().parent
RETRY_AFTER_FAILURE_SECONDS = 300


@dataclass(frozen=True)
class AgentVersion:
    name: str
    params: dict = field(default_factory=dict)
    model_id: str | None = None  # LoggedModel id; None when it couldn't be recorded


@functools.lru_cache(maxsize=1)
def code_fingerprint() -> str:
    """Hash of the agent's runtime source files (prompt text and eval code excluded:
    the prompt is versioned by the registry, and eval code doesn't change behavior)."""
    digest = hashlib.sha256()
    for path in sorted([*AGENT_DIR.glob("*.py"), *(AGENT_DIR / "app").glob("*.py")]):
        digest.update(path.relative_to(AGENT_DIR).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def fingerprint() -> str:
    """Code plus the non-model, non-prompt configuration that changes behavior."""
    return hashlib.sha256(f"{code_fingerprint()}\0{vector_search_index()}".encode()).hexdigest()[:8]


def _prompt_id(prompt: ResolvedPrompt) -> str:
    if prompt.version is not None:
        return f"p{prompt.version}"
    # Not from the registry: identify the bundled text by content.
    return "pfile" + hashlib.sha256(prompt.text.encode()).hexdigest()[:6]


def _slug(value: str) -> str:
    """LoggedModel names can't contain / : . % or quotes."""
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in value)


def describe_agent_version(llm_endpoint: str, prompt: ResolvedPrompt) -> AgentVersion:
    """Name and params of the version for this configuration. No MLflow calls."""
    name = "-".join(
        [AGENT_NAME, _slug(llm_endpoint.removeprefix("databricks-")), _prompt_id(prompt), fingerprint()]
    )
    params = {
        "agent": AGENT_NAME,
        "llm_endpoint": llm_endpoint,
        "prompt_source": prompt.source,
        "vector_search_index": vector_search_index(),
        "fingerprint": fingerprint(),
    }
    if prompt.version is not None:
        params["prompt_name"] = prompt.name
        params["prompt_version"] = str(prompt.version)
    return AgentVersion(name=name, params=params)


def served_model_params(llm_endpoint: str) -> dict:
    """What the endpoint serves, e.g. {"llm_model": "system.ai.databricks-claude-sonnet-4-5"}.
    Best effort: empty if the endpoint can't be described."""
    try:
        from databricks.sdk import WorkspaceClient

        endpoint = WorkspaceClient().serving_endpoints.get(llm_endpoint)
        entity = endpoint.config.served_entities[0]
        if entity.foundation_model is not None:
            return {"llm_model": entity.foundation_model.name}
        if entity.external_model is not None:
            return {"llm_model": f"{entity.external_model.provider}:{entity.external_model.name}"}
        params = {"llm_model": entity.entity_name}
        if entity.entity_version:
            params["llm_model_version"] = str(entity.entity_version)
        return params
    except Exception as e:
        logger.info("Could not describe serving endpoint %s: %s", llm_endpoint, e)
        return {}


_lock = threading.Lock()
_recorded: dict[str, AgentVersion] = {}
_retry_after: dict[str, float] = {}


def ensure_agent_version(llm_endpoint: str, prompt: ResolvedPrompt, strict: bool = False) -> AgentVersion:
    """Get or create the LoggedModel for this configuration in the active experiment.

    Cached per process, so only the first request for a configuration pays for the
    lookup. If MLflow can't record it, returns the version without a model_id
    (callers still tag traces with the name) and retries after a few minutes,
    unless strict=True, in which case the error propagates.
    """
    version = describe_agent_version(llm_endpoint, prompt)
    with _lock:
        if version.name in _recorded:
            return _recorded[version.name]
        if not strict and time.monotonic() < _retry_after.get(version.name, 0):
            return version
        try:
            recorded = _get_or_create(version, llm_endpoint, prompt)
        except Exception as e:
            if strict:
                raise
            logger.warning("Could not record agent version %s in MLflow: %s", version.name, e)
            _retry_after[version.name] = time.monotonic() + RETRY_AFTER_FAILURE_SECONDS
            return version
        _recorded[version.name] = recorded
        return recorded


def _get_or_create(version: AgentVersion, llm_endpoint: str, prompt: ResolvedPrompt) -> AgentVersion:
    existing = mlflow.search_logged_models(
        filter_string=f"name = '{version.name}'", max_results=10, output_format="list"
    )
    if existing:
        # Names aren't unique in MLflow; if a race created two, always use the oldest.
        model = min(existing, key=lambda m: m.creation_timestamp)
        return dataclasses.replace(version, model_id=model.model_id, params=dict(model.params or version.params))

    params = {**version.params, **served_model_params(llm_endpoint)}
    model = mlflow.create_external_model(name=version.name, params=params, model_type="agent")
    if prompt.version is not None:
        # Shows the prompt version on the agent version in the Versions tab.
        mlflow.MlflowClient().link_prompt_version_to_model(
            name=prompt.name, version=str(prompt.version), model_id=model.model_id
        )
    logger.info("Recorded agent version %s (%s)", version.name, model.model_id)
    return dataclasses.replace(version, model_id=model.model_id, params=params)
