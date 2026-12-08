# sec_research_agent

AgentOps Stacks project — a Declarative Automation Bundle scaffold for production-ready AI solutions.

This project ships the structure, CI/CD wiring, and Unity Catalog configuration to take an AI solution to production. Build your solution under `src/` and apply evaluation, governance, and monitoring patterns as you go — manually, with a coding assistant, or via the agentops-stacks plugin.

## Quick start

You need the Databricks CLI, `python3`, a CLI profile for your workspace, and a Unity Catalog catalog you can create a schema in. Then, from a clone of this repository:

```bash
databricks auth login --host https://<your-workspace> --profile <profile>
scripts/bootstrap.sh --profile <profile> --catalog <catalog>
```

`scripts/bootstrap.sh` takes the workspace from empty to a working agent:

1. Checks the CLI, authentication, the catalog, and the chat and embedding endpoints.
2. Deploys the bundle to the `dev` target: schema, volumes, jobs, experiment, app.
3. Runs the `financebench_setup` job, which downloads the FinanceBench filings into a volume, parses and chunks them, builds the Vector Search index, creates the evaluation datasets, registers the system prompt and grants the app access. This is the long step.
4. Starts the app.
5. Runs a 10-question evaluation as a smoke test.

Every step can be repeated; a re-run skips what is already done. `scripts/bootstrap.sh --help` lists the options (`--schema`, `--pdf-limit`, `--local-download`, `--bind-existing-schema`, `--skip-app`, `--skip-eval`, `--target`). `--catalog` is saved to the git-ignored `.databricks/bundle/<target>/variable-overrides.json`, so no tracked file changes; without it the dev target uses `sec_research_agent_dev`.

If the schema `<catalog>.sec_research_agent` already exists and this bundle did not create it, the script stops before deploying and asks you to choose: pass `--schema <new_name>` to let the bundle create its own, or `--bind-existing-schema` to hand the existing schema to the bundle. A bound schema is managed by the bundle from then on, so `databricks bundle destroy` would delete it and its contents.

Where to go next:

- **[`docs/setup.md`](docs/setup.md)**: the configuration guide (catalogs and grants, CLI profiles, service principals, CI/CD credentials, optional agent memory).
- **[`docs/financebench-data.md`](docs/financebench-data.md)**: where the data comes from, what the setup job creates, how to change the corpus, and what to check in a new workspace.

To run the agent on your machine against the deployed data:

```bash
cd src/agents/default
uv sync                      # uv.lock is committed; CI caches against it
cp .env.example .env         # set the CLI profile and CATALOG
uv run python app/start_server.py
```

## Project layout

| Path | Purpose |
|------|---------|
| `databricks.yml` | Bundle root: variables, targets, resource includes, the agent's app |
| `resources/` | DAB resource definitions: experiment, schema, volumes, the evaluation job, the FinanceBench setup job, the Vector Search variables, and the optional Lakebase file |
| `scripts/` | `bootstrap.sh` (one-command setup), `load_financebench_local.py` (download fallback), `bump_eval.py`, `check_prompt_policy.py`, usage policy helpers |
| `.agentops-stacks/manifest.yml` | agentops-stacks recognition marker, contract version, agent registry |
| `src/agents/<name>/` | Per-agent code: `agent.py`, `graph.py`, `tools.py`, `retrieval.py`, `app/`, `eval/`, `prompts/` |
| `src/data/financebench/` | The setup job's notebooks: download, parse and chunk, index, evaluation datasets, prompt, app grants |
| `src/components/` | Shared components (`eval/scorers.py`) |
| `tests/` | Unit tests |
| `docs/` | Project documentation; `docs/setup.md` is the configuration guide |
| `.github/` | CI/CD workflows (GitHub Actions) |
| `AGENTS.md` | Project conventions for AI coding agents (tool-agnostic) |

## Deployment targets

| Target | Mode | Workspace | Default catalog | Trigger |
|--------|------|-----------|-----------------|---------|
| dev | none (see below) | The CLI profile you deploy with | `sec_research_agent_dev` | Manual: `scripts/bootstrap.sh` or `databricks bundle deploy -t dev` |
| staging | production | Repository variable `STAGING_WORKSPACE_HOST`, or `workspace.host` in `databricks.yml` | `sec_research_agent_staging` | CI/CD on push to `main` |
| prod | production | Repository variable `PROD_WORKSPACE_HOST`, or `workspace.host` in `databricks.yml` | `sec_research_agent_prod` | CI/CD on tag matching `v*` |

Each target has its own catalog, and no workspace URL is committed. The dev target does not use `mode: development`, so resource names are not prefixed with the deployer's name and the project schema keeps its plain name. The exception is the app, whose name must be unique in a workspace: on dev it is `sec-agent-<deployer>` (bundle variable `app_name`), on staging and prod `sec-research-agent-default`. The dev target is meant for one deployment per workspace and catalog; for per-developer isolation see the comment on the dev target in `databricks.yml`. Production mode rejects user-scoped paths and uses fixed names.

## Production patterns

Evaluation gates are pre-scaffolded under `src/agents/<name>/eval/`. Governance and monitoring are applied as the project matures:

- **Evaluation gates** — `eval/gates.yml` defines quality thresholds; `eval/evaluate_agent.py` runs the harness. CI workflows auto-detect and gate promotion on them. Run locally from `src/agents/default` with `uv run python eval/evaluate_agent.py` (add `EVAL_DATASET=finance_research_sample` for a 10-question pilot). See [The default agent](#the-default-agent) below.
- **Governance posture** — apply by adding `governance/posture.md` and `governance/data_flows.md`; the prod-promotion workflow checks for presence.
- **Monitoring** — apply per-resource as you deploy them (trace destination in code, alert rules per endpoint, etc.).
- **Usage tracking** — resources are tagged with `project`, `environment`, and `agent` for cost attribution in `system.billing.usage`. Serverless usage is tagged through a serverless usage policy. See [`docs/usage-tracking.md`](docs/usage-tracking.md).

The agentops-stacks plugin for coding assistants (Claude Code, Cursor, Genie Code) gives interactive guidance for these patterns. It is not shipped in this repository; until you have it, apply the patterns by hand using the conventions in `AGENTS.md`.

## The default agent

A LangGraph tool-calling agent that answers questions about public companies from their SEC filings (FinanceBench corpus: 10-K, 10-Q, 8-K and earnings releases for about 40 companies).

**Data** (`src/data/financebench/`, `resources/financebench_setup_job.yml`). The `financebench_setup` job loads everything the agent and its evaluation need into the project schema. By default it loads 100 filings: the 84 that the evaluation questions cite plus 16 more, a fixed draw. They go into the `sec_filings` volume, are parsed and chunked into the `sec_filings_chunks` table, and are served from the Vector Search index `sec_filings_chunks_index`. The job also builds the evaluation datasets, registers the system prompt and grants the app's service principal access. The data is downloaded from the public FinanceBench repository at a pinned commit and is never committed here. See [`docs/financebench-data.md`](docs/financebench-data.md) for the details, including the licence note and how to load more filings or add your own.

**Retrieval** (`src/agents/default/retrieval.py`, `tools.py`). The model calls `search_sec_filings(query, company, fiscal_years, filing_types)`, a hybrid search over the index `<catalog>.<schema>.sec_filings_chunks_index`. Company and year are resolved to exact `file_name` filters through a filings catalog built from the listing of the `sec_filings` volume. Scoping matters here: 10-Ks repeat near-identical language every year, so an unscoped "3M FY2018 capex" search returns chunks from several different 3M 10-Ks. `list_sec_filings` shows what's in the corpus. Each search is traced as a `RETRIEVER` span, which the retrieval scorers read. The index and the volume default to those names in `<CATALOG>.<SCHEMA>`; `VECTOR_SEARCH_INDEX` and `SEC_FILINGS_VOLUME` override them (`resources/vector_search.yml`). With neither those nor `CATALOG` and `SCHEMA` set, retrieval raises a configuration error; there is no built-in corpus.

**Memory** (optional, off by default). The agent can keep conversation history and per-user facts in Lakebase. The bundle does not create a Lakebase project unless you include `resources/lakebase.yml`; without it the agent answers normally and the memory tools report that memory is not configured. See [`docs/setup.md` §2e](docs/setup.md#2e-agent-memory-on-lakebase-optional).

**Evaluation** (`src/agents/default/eval/`). The agent is evaluated on [MLflow evaluation datasets](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/eval-datasets), which live in the project schema and appear on the eval experiment's **Datasets** tab:

| Dataset | Questions | Use |
|---|---|---|
| `<catalog>.sec_research_agent.finance_research_full` | 150 | Gates deployment (the default) |
| `<catalog>.sec_research_agent.finance_research_sample` | 10 of the 150 | Quick pilot runs |

`eval/build_datasets.py` builds both from FinanceBench's questions file, `financebench_open_source.jsonl`, which the setup job puts in the filings volume under `_financebench/`. Each question becomes an MLflow 3 record: `inputs.input` is the question as Responses API messages; `expectations` holds `expected_response` (the ground-truth answer), `expected_retrieved_context` (each evidence passage with its filing's path in the volume) and `expected_filings` (the evidence filings' file names). The setup job runs it as its `build_eval_datasets` task; run it by hand from `src/agents/default` to rebuild the datasets. Re-running it writes only new or changed records and deletes nothing.

`evaluate_agent.py` loads the dataset named by `EVAL_DATASET` (default `finance_research_full`; a bare name is looked up in `$CATALOG.$SCHEMA`) and evaluates the served `invoke_handler` with the scorers listed in `gates.yml`: safety, the registered-prompt policy, correctness, retrieval groundedness, relevance, retrieval sufficiency, deterministic filing recall, and fluency. Each run is named for the model and prompt version it evaluated (for example `claude-sonnet-4-5-prompt-v1`) and linked to the dataset it used. A run compares against the last passing full run on the same dataset (the champion). A run on fewer than `min_questions` (50, in `gates.yml`) is a pilot: it is tagged `eval_result=pilot`, never becomes the champion and never fails the job. That covers the sample dataset and `EVAL_LIMIT` subsets, where one answer moves a metric by more than the gate tolerances. A run where more than `max_error_rate` (5%) of rows went unscored for any scorer is tagged `invalid` and fails, because its means would cover only the rows that happened to score. Unscored rows come from judge 429s, agent errors, or traces that were never logged. Judge concurrency is capped at 4 rows × 2 scorers because MLflow's defaults (10 × 10) exceeded the concurrent-request limit of the workspace this was calibrated on. Raise the caps with `MLFLOW_GENAI_EVAL_MAX_WORKERS` / `MLFLOW_GENAI_EVAL_MAX_SCORER_WORKERS` if your workspace allows more. Outside a notebook the harness logs to the Databricks tracking server, so set `DATABRICKS_CONFIG_PROFILE` (via `.env`) or `DATABRICKS_HOST`/`DATABRICKS_TOKEN`.

The bundle also deploys the harness as a serverless job, `default_eval` (`resources/eval_job.yml`). Its parameters are the harness parameters and default to the bundle's values, so it evaluates the same model endpoint, prompt and retrieval index the bundle deploys:

```bash
databricks bundle deploy -t dev --select jobs.default_eval     # the job only; omit --select to deploy everything
databricks bundle run default_eval -t dev                      # full dataset, gate run; the run fails if the gates fail
databricks bundle run default_eval -t dev --params EVAL_DATASET=<catalog>.sec_research_agent.finance_research_sample   # 10-question pilot
```

The job installs its packages with the notebook's `%pip` cell, which is not pinned to `uv.lock`. Each eval run records the versions it used in the `eval_packages` tag.

**Prompts** (`src/agents/default/prompt_registry.py`, `prompts/`). The system prompt is versioned in the MLflow Prompt Registry in Unity Catalog as `<catalog>.sec_research_agent.default_system_prompt`. Its text lives in git (`prompts/system_prompt.md`), so changes are reviewed like code.
- `prompts/register.py` registers a new immutable version only when the text changed, and points `candidate` at it. The first registration in an environment also sets `production`, so a new deployment has a prompt to serve; the setup job's `register_prompt` task does this.
- The eval harness evaluates a pinned version (`EVAL_PROMPT_ALIAS` / `EVAL_PROMPT_VERSION`). With `PROMOTE_PROMPT=true`, a complete, passing full run moves `production` to it and keeps the old version as `previous`. Staging and prod CD run register → eval → promote on every deploy.
- The app loads `@production` once per request with MLflow's 60-second alias cache, so a promotion or a `prompts/register.py --rollback` reaches it within a minute without a redeploy.
- Each trace is linked to the prompt version that produced it (`mlflow.linkedPrompts`, `system_prompt_version`), and each eval run records `prompt_version`.
- If the registry is unavailable, the agent answers with the bundled text and tags the trace `system_prompt_source=bundled-fallback`.
- **Requirement: registered prompts only.** Every agent must run on a prompt registered in the registry, and the pipeline enforces it. `scripts/check_prompt_policy.py` (first PR job) checks each agent's setup. The eval harness refuses unregistered text, and its `registered_prompt` gate (block tier, floor 1.0) verifies on every evaluated request that the system message sent to the model is the registered version's text. See [the walkthrough](docs/demo-bump-evaluation.md#requirement-registered-prompts-only).
- PR checks register the branch's prompt (`prompts/register.py --no-alias`, which moves no alias) and evaluate that version. Registration is keyed on the text, so the deploy after the merge evaluates and promotes the same version.

See [`docs/setup.md` §2f](docs/setup.md#2f-prompt-registry-mlflow-unity-catalog).

**Agent versions** (`src/agents/default/agent_version.py`). An agent version is the model endpoint, the prompt version and the code, recorded as an MLflow LoggedModel named for example `default-claude-sonnet-4-5-p1-d7555c45`. Bumping the model, promoting a prompt or changing the code each give a new version; the same configuration always maps to the same one, in evaluation, CI and the deployed app. Each version carries its configuration as params (`llm_endpoint`, the served `llm_model`, `prompt_version`), is linked to its Prompt Registry version, and collects the traces and evaluation metrics it produced. The experiment's **Versions** tab shows them side by side, and every trace is linked to the version that answered it.

**Model and prompt bumps** (`scripts/bump_eval.py`). The chat model is one bundle variable, `llm_endpoint` in `databricks.yml`: every agent's app gets it as `LLM_ENDPOINT` and is granted `CAN_QUERY` on it. To test a new model before changing anything:

```bash
python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5    # model bump
python scripts/bump_eval.py --prompt-alias candidate                       # prompt bump
python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5 --dataset finance_research_sample   # 10-question pilot
```

For every agent this evaluates the production configuration (or reuses its last evaluation), evaluates the candidate on the same questions as a what-if run, and reports what changed, each metric side by side with its gate, latency and tokens, and which questions were fixed or regressed. What-if runs never become the champion, so nothing changes for the deployed agent. The same script runs from GitHub Actions (`sec_research_agent-bump-eval.yml`). To adopt a bump, change `llm_endpoint` (or promote the prompt) in a PR: the PR checks evaluate the branch's configuration and gate it against the champion. See [`docs/demo-bump-evaluation.md`](docs/demo-bump-evaluation.md) for the walkthrough.

Data gaps: a filing that fails to parse has no chunks in the index, and questions that cite it will score low on correctness. The setup job lists such filings in `_financebench/ingest_report.json` in the filings volume, flagging any that the evaluation questions cite, and retries them on its next run. See [`docs/financebench-data.md`](docs/financebench-data.md#re-running-and-resuming).

## Resources

- [Declarative Automation Bundles](https://docs.databricks.com/dev-tools/bundles/)
- [MLflow 3 + Unity Catalog](https://docs.databricks.com/mlflow3/)
- [Direct deployment engine](https://docs.databricks.com/dev-tools/bundles/direct)
