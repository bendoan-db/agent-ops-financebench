# sec_research_agent

Instructions for AI coding agents working in this project. Tool-agnostic — applies to Claude Code, Cursor, Genie Code, GitHub Copilot, and any other assistant that reads project conventions.

## What this project is

An AgentOps Stacks project: a Declarative Automation Bundle scaffold for production-ready AI solutions. The structure, CI/CD wiring, and Unity Catalog configuration are pre-built; the user develops their AI solution on top.

The solution built on it is an SEC filings research agent evaluated on FinanceBench. The project is standalone: nothing in it names a particular workspace or catalog, and `scripts/bootstrap.sh --profile <profile> --catalog <catalog>` takes a workspace from a fresh clone to a deployed agent with its data, index and evaluation datasets (see `docs/setup.md` section 6).

## Project structure

- **`src/`** — user's AI solution code. Organize however suits the project; the scaffold doesn't prescribe an internal layout.
  - `src/agents/default/` — the agent: handlers, graph, tools, retrieval, prompts, evaluation harness.
  - `src/data/financebench/` — the `financebench_setup` job's notebooks and their helper module (see [FinanceBench data pipeline](#financebench-data-pipeline)).
- **`resources/`** — DAB resource declarations (YAML). One file per concern. When adding a new resource (job, dashboard, app, pipeline, model serving, vector search), create a new YAML file here.
- **`scripts/`** — `bootstrap.sh` (one-command setup), `load_financebench_local.py` (download fallback), `bump_eval.py`, `check_prompt_policy.py`, usage policy helpers.
- **`tests/`** — pytest tests. `databricks-connect` is available as a dev dep for running against a remote cluster.
- **`docs/`** — project documentation. See `docs/setup.md` for the configuration guide and `docs/financebench-data.md` for the data.
- **`.agentops-stacks/`** — agentops-stacks metadata. Do not edit by hand.

## Unity Catalog conventions

One catalog per environment with a single schema per catalog. The defaults:

- dev → `sec_research_agent_dev.sec_research_agent`
- staging → `sec_research_agent_staging.sec_research_agent`
- prod → `sec_research_agent_prod.sec_research_agent`

A deployment can use another catalog without editing tracked files: `scripts/bootstrap.sh --catalog <name>` writes it to the git-ignored `.databricks/bundle/<target>/variable-overrides.json`. Never write a specific catalog name or workspace URL into code, YAML or docs; use `${var.catalog}` / `${var.schema}` and `<catalog>` placeholders.

The schema holds all UC resources for the project: traces, models, artifacts, the registered prompt, the evaluation datasets, the filings volume, the parsed-filings and chunk tables, and the Vector Search index.

Reference UC resources in code via env-specific values, not hardcoded names. The catalog name follows `<project>_<env>` by convention. When you add a job/app/endpoint resource, wire `DATABRICKS_CATALOG` and `DATABRICKS_SCHEMA` into the resource's `env` block — bundle variables resolve there at deploy time. (The default agent's app, its evaluation harness and the setup job already use the shorter names `CATALOG` and `SCHEMA`; keep to those when you extend them.)

```yaml
# in resources/<your-resource>.yml
env:
  DATABRICKS_CATALOG: ${var.catalog}
  DATABRICKS_SCHEMA: ${var.schema}
```

Then read at runtime:

```python
catalog = os.environ["DATABRICKS_CATALOG"]
schema = os.environ["DATABRICKS_SCHEMA"]
table = f"{catalog}.{schema}.my_table"
```

## MLflow 3 conventions

MLflow 3's default registry URI is `databricks-uc`. Model registration is automatically Unity Catalog–managed:

```python
import mlflow
mlflow.register_model(model_uri, name=f"{catalog}.{schema}.my_model")
```

### Trace storage in Unity Catalog

The bundled experiment resource (`resources/experiment.yml`) only sets `artifact_location` — traces land in the workspace-default location. To route traces to a UC table instead, configure it where you set the experiment in code:

```python
mlflow.set_experiment(
    name=f"/Shared/sec_research_agent_{env}",
    location_url=f"{catalog}.{schema}.traces",
)
```

### Experiment artifacts

Artifacts are logged to the UC volume defined in `resources/volumes.yml` automatically — the experiment's `artifact_location` already points at it.

## Recommended next steps

This is a fresh AgentOps Stacks scaffold. The CI/CD pipelines are wired but the production patterns below are not yet applied — they're applied as the solution develops.

### Patterns to apply (proactively offer these to the user)

| Pattern | What to add | Why |
|---|---|---|
| **Eval gates** | `evaluation/thresholds.yml` + `evaluation/gate.py` | CI workflows auto-detect them and refuse to promote when thresholds are breached |
| **Governance posture** | `governance/posture.md` (DASF mapping) and `governance/data_flows.md` | Prod-promotion workflow verifies posture is documented |
| **Monitoring** | Trace destination configured in code + alert rules per serving endpoint | Production observability and on-call response |

The agentops-stacks plugin will eventually provide interactive commands for each (`/add-eval-gate`, `/audit-governance`, `/add-monitoring`). Until the plugin is available, apply patterns manually — the conventions in this file are sufficient guidance.

### When a coding agent first opens this project

Offer the user:

1. **Verify configuration is complete.** Open `docs/setup.md` and confirm: a catalog they can use exists, a CLI profile is configured, and, for staging and prod, the workspace URLs (repository variables or `workspace.host` in `databricks.yml`) and CI/CD credentials are set up. Surface anything missing. Ask which CLI profile to use; never pick one for them.
2. **Help them validate.** Run `databricks bundle validate -t dev --profile <dev-profile>`. Resolve any errors.
3. **Offer to bootstrap the workspace.** If the project has not been deployed there yet, `scripts/bootstrap.sh --profile <profile> --catalog <catalog>` deploys the bundle, runs the `financebench_setup` job (filings, index, evaluation datasets, prompt, app grants), starts the app and runs a 10-question smoke evaluation. It creates billable resources (a Vector Search endpoint, an app, model calls while parsing), so confirm before running it.
4. **Ask what they want to build.** The solution code goes in `src/`.
5. **Recommend the first production pattern.** Once they have working code, suggest adding eval gates (the lightest-weight production pattern and the one CI workflows are already wired for).

### Prompts

Agent prompts are versioned in the MLflow Prompt Registry (Unity Catalog), not hardcoded. For the default agent:

- Edit the text in `src/agents/default/prompts/system_prompt.md`. Don't inline prompt strings in `graph.py`.
- Load prompts through `prompt_registry.load_system_prompt()`, which resolves `SYSTEM_PROMPT_NAME@SYSTEM_PROMPT_ALIAS` and links the version to the trace.
- Register with `prompts/register.py`. It's idempotent (keyed on the prompt text) and moves `candidate`; PR checks pass `--no-alias`. Only promote `production` after an eval gate passes; the harness does this with `PROMOTE_PROMPT=true`.
- **Policy: every agent must run on a registered prompt.** `scripts/check_prompt_policy.py` runs in PR checks and requires, for each agent under `src/agents/`: the `registered_prompt` gate in the block tier of `eval/gates.yml` with floor 1.0, `SYSTEM_PROMPT_NAME` in the app's env in the bundle, and no system prompt built from a string literal. Never hardcode a prompt, remove that gate, or lower its floor. A new agent needs all three plus `eval/prompt_policy.py`'s scorer in its harness.
- The prompt's UC name is the bundle variable `system_prompt_name` (`${var.catalog}.${var.schema}.default_system_prompt`), wired into the app env in `databricks.yml`.

### Evaluation datasets

- Agents are evaluated on MLflow evaluation datasets in the project schema: `finance_research_full` (gates deployment) and `finance_research_sample` (10 questions, pilots only). Their source is FinanceBench's questions file, `_financebench/financebench_open_source.jsonl` in the filings volume. Don't read that file in the harness; the harness reads the datasets.
- The `financebench_setup` job builds them (task `build_eval_datasets`). To rebuild by hand, run `src/agents/default/eval/build_datasets.py`; it writes only new or changed records and deletes nothing. Select a dataset with `EVAL_DATASET` (harness) or `--dataset` (`scripts/bump_eval.py`); a bare name resolves in `$CATALOG.$SCHEMA`.
- The record shape is fixed by `eval/financebench.py` (`to_eval_records`): `inputs.input` is the question as Responses API messages; `expectations` holds `expected_response`, `expected_retrieved_context` (`content`, `doc_uri`) and `expected_filings`. An evaluation dataset stores only those two fields per context item and drops any other key, so don't add more there; put extra data under its own expectation key. Changing the shape rewrites every record on the next build, so change it deliberately.
- Runs on fewer than `min_questions` (`eval/gates.yml`) are pilots: reported, never gated, never the champion. Don't lower it to make a small dataset "pass".
- The harness is also deployed as the bundle job `default_eval` (`resources/eval_job.yml`). Its job parameters mirror the harness parameters and default to bundle variables; when you add a harness parameter, add it there too. Packages the agent imports must be in the notebook's `%pip` cell as well as `pyproject.toml`.

### FinanceBench data pipeline

The agent's corpus and its evaluation data are loaded by the bundle job `financebench_setup` (`resources/financebench_setup_job.yml`); the code is in `src/data/financebench/`. `docs/financebench-data.md` is the reference.

- The job's tasks are notebooks: `download`, `parse_and_chunk`, `create_index`, `build_eval_datasets`, `register_prompt`, `grant_app_access`. Pure logic lives in `corpus.py` (standard library only, unit tested in `tests/test_financebench_corpus.py`); keep it importable without Spark or the workspace.
- What it creates in the project schema: the filing PDFs at the root of the `sec_filings` volume (`_financebench/` beside them holds the questions file, `manifest.json` and `ingest_report.json`), the tables `sec_filings_parsed` and `sec_filings_chunks`, the Vector Search index `sec_filings_chunks_index`, the evaluation datasets and the registered prompt. It also creates the Vector Search endpoint (`vector_search_endpoint`, a STANDARD endpoint) if it is missing.
- The data comes from github.com/patronus-ai/financebench at a pinned commit (bundle variable `financebench_ref`). Never commit the PDFs or the JSONL files to this repository.
- The default corpus is 100 filings (`financebench_pdf_limit`): the 84 the questions cite, always, plus a fixed draw from the rest. Don't change the default or the selection seed casually: evaluation scores from different corpora are not comparable.
- **The index and the endpoint are created by the job, not declared in the bundle.** A Delta Sync index needs its source table, which exists only after the job has parsed the filings. Don't add them as bundle resources.
- **The app's Unity Catalog grants come from the job** (`grant_app_access`): `USE SCHEMA` and `EXECUTE` on the schema, `READ VOLUME` on the filings volume, `SELECT` on the index, and `USE CATALOG` where the job's identity may grant it. Don't declare them on the schema in `resources/schemas.yml` or as app resources: the schema would then depend on the app and the app on an index that does not exist yet, which blocks a first deploy. If the agent needs access to a new UC object, add the grant to that task.
- Every task must stay safe to re-run and incremental. The deploy workflows run the job after every deploy.
- The index's column contract is shared by `parse_and_chunk.py`, `create_index.py` and `src/agents/default/retrieval.py` (`chunk_id`, `file_name`, `source_uri`, `chunk_to_retrieve`, embedding source `chunk_to_embed`). Change all three together. The endpoint must stay STANDARD while `retrieval.py` filters with dictionary-form `filters_json`.
- Job parameters default to bundle variables. When you add a parameter a notebook reads, add it to the job's `parameters` too, and to `scripts/bootstrap.sh` if users should be able to set it there.

### Agent memory (Lakebase)

Agent memory is optional and off by default. `resources/lakebase.yml` is not included unless the user uncomments its line under `include` in `databricks.yml`; it creates the Lakebase project and, per target, adds `LAKEBASE_ENDPOINT` and the database binding to the app. Don't make any other feature depend on Lakebase, and don't define the app in a second resource file (a bundle resource can be defined in only one file; a target may add to it, which is how `lakebase.yml` does it). The agent must keep working when `LAKEBASE_ENDPOINT` is unset.

### Models and agent versions

- The chat model is the bundle variable `llm_endpoint` (`databricks.yml`). Don't hardcode endpoint names in agent code or workflows; agents read `LLM_ENDPOINT`.
- Evaluate a model or prompt bump with `scripts/bump_eval.py` before changing the variable or promoting a prompt. It compares the candidate against the production configuration for every agent and never changes what is deployed.
- Agent versions (`agent_version.py`) are derived from the configuration: model endpoint, prompt version and a fingerprint of the agent's source. Don't name versions by hand. Code that changes agent behavior must live in the fingerprinted files (`src/agents/<agent>/*.py`, `app/*.py`) so it produces a new version.
- Model output differs across models: message content can be a string or a list of content blocks (reasoning + text). Read text through `app.utils.message_text`.

## Coding agent guidance

- In DAB resource YAML, reference catalog/schema via `${var.catalog}` and `${var.schema}` — never hardcode. In Python code at runtime, read them from env vars wired by the resource's `env` block (see UC conventions above).
- Do not add inline secrets to `databricks.yml` or workflow files. Use Databricks secret scopes or platform secret stores (GitHub Secrets, GitLab CI/CD variables, Azure DevOps variable groups).
- Production code must not use user-scoped workspace paths (`/Users/...`) — DAB production mode rejects them.
- Prefer YAML resource definitions over Python (pydabs) unless there's a specific reason; YAML stays readable for non-coders.
- Defer to ai-dev-kit's `databricks-bundles` skill (or equivalent platform-specific guidance) when authoring new DAB resources.
- When adding a new resource, also confirm the production patterns above are still complete — e.g., if the resource handles data subject to governance, update `governance/data_flows.md`.
- Keep the project standalone: no workspace URL, catalog name, user name or run link from a particular workspace in code, YAML or docs. The one exception is `docs/demo-bump-evaluation.md`, a recorded walkthrough whose run links are labelled as opening only in the workspace where it was recorded. `retrieval.py` has no built-in corpus; it resolves the index and the filings volume from `VECTOR_SEARCH_INDEX` / `SEC_FILINGS_VOLUME`, else from `CATALOG` and `SCHEMA`, and raises a configuration error otherwise.
- App names are unique per workspace and limited to 30 characters. The app's name is the bundle variable `app_name` (dev default `sec-agent-<deployer>`); don't hardcode it in scripts or docs, read it from the bundle.
