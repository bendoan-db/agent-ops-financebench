# Setup guide — sec_research_agent

End-to-end configuration to get this project deploying.

**The short path, for one workspace.** With a CLI profile and a catalog you can use, one command deploys the dev target and loads the data:

```bash
scripts/bootstrap.sh --profile <profile> --catalog <catalog>
```

Section 6 describes what it does. The rest of this guide covers what it assumes (sections 1 to 3) and what you add for staging, prod and CI/CD (sections 2c, 2d, 4 and 5).

1. [Prerequisites](#1-prerequisites) — what your account/workspace need to have first
2. [Unity Catalog setup](#2-unity-catalog-setup) — catalogs, grants, run-as identities, optional agent memory, prompts, data
3. [Local development](#3-local-development) — Databricks CLI profiles for dev work
4. [Configure `databricks.yml`](#4-configure-databricksyml) — catalogs, workspaces, run-as, app name
5. [CI/CD credentials](#5-cicd-credentials) — secrets and variables for the chosen platform
6. [First deploy](#6-first-deploy) — bootstrap the dev target

---

## 1. Prerequisites

- A Databricks workspace with Unity Catalog. One workspace is enough to run the dev target. Staging and prod are separate targets; they can be separate workspaces or one workspace, as long as you can scope catalogs and identities per environment.
- A catalog you can create a schema in, or permission to create catalogs (or someone who can create them for you).
- In the workspace: serverless jobs, Databricks Apps, Vector Search (permission to create an endpoint, or an existing STANDARD endpoint), the chat and embedding model endpoints, and the `ai_parse_document` and `ai_prep_search` functions. [`financebench-data.md`](financebench-data.md#what-differs-between-workspaces) lists how to check each and what to change if one is missing.
- The Databricks CLI and `python3` locally. `scripts/bootstrap.sh` needs CLI v0.295.0 or later. If CI also deploys the target, use the version CI pins (v1.26.0, set in the `databricks/setup-cli` steps of the workflow files): bundle deployment state written by a newer CLI cannot be read by an older one, so upgrade the CI pin whenever you upgrade the CLI used to deploy shared targets.
- For staging and prod: a Databricks account or workspace admin who can create service principals, and a GitHub repository to push this project to.

---

## 2. Unity Catalog setup

### 2a. Create catalogs

This project expects one catalog per environment, with a single project schema (`sec_research_agent`) in it:

| Environment | Default catalog name |
|---|---|
| dev | `sec_research_agent_dev` |
| staging | `sec_research_agent_staging` |
| prod | `sec_research_agent_prod` |

In each workspace, as a metastore or catalog admin:

```sql
CREATE CATALOG IF NOT EXISTS sec_research_agent_dev;
CREATE CATALOG IF NOT EXISTS sec_research_agent_staging;
CREATE CATALOG IF NOT EXISTS sec_research_agent_prod;
```

To use a catalog you already have instead:

- **dev:** pass `--catalog <name>` to `scripts/bootstrap.sh`. It saves the value in `.databricks/bundle/dev/variable-overrides.json`, which is git-ignored, so no tracked file changes. `--var catalog=<name>` on a single `databricks bundle` command does the same for that command.
- **staging and prod:** change the `catalog` value under the target in `databricks.yml`, so CI and everyone else use it too.

The dev target runs without `mode: development` so that the schema keeps its plain name (see the comment on the dev target in `databricks.yml`).

### 2b. Grant permissions to the deploying identity

The user (for dev) or service principal (for staging/prod) that runs `databricks bundle deploy` and the setup job needs these grants on the relevant catalog:

```sql
GRANT USE CATALOG ON CATALOG <catalog> TO `<identity>`;
GRANT CREATE SCHEMA ON CATALOG <catalog> TO `<identity>`;
```

The bundle creates the schema (`sec_research_agent`) inside the catalog on first deploy. As the schema's owner, the deploying identity can then create everything the project keeps there: the two volumes, the parsed-filings and chunk tables, the Vector Search index, the evaluation datasets and the registered prompt.

If an admin creates the schema ahead of time instead, grant the deploying identity what it needs inside it:

```sql
GRANT USE SCHEMA, CREATE VOLUME, CREATE TABLE, CREATE FUNCTION, EXECUTE, MANAGE
  ON SCHEMA <catalog>.sec_research_agent TO `<identity>`;
```

`MANAGE` lets it register prompts and grant the app access to the schema. A schema that already exists has to be handed to the bundle before the first deploy; `scripts/bootstrap.sh --bind-existing-schema` does that (section 6).

`WRITE VOLUME` on the `artifacts` volume is granted automatically to the volume's creator. If you delegate volume creation, grant `WRITE VOLUME` explicitly to whoever runs MLflow.

### 2c. Create service principals (staging + prod)

Production-mode targets in `databricks.yml` use `run_as` to define who the bundle's resources execute as. The default is the deploying user (you), which is fine for getting started but not for real production.

For AWS:

1. In the Databricks account console → Service principals → Add. Create one SP for staging and one for prod.
2. Generate an OAuth secret (client ID + client secret) for each SP.
3. Add each SP to the appropriate workspace and grant the Unity Catalog permissions from step 2b.
4. Update `databricks.yml` to reference the SP in `run_as`:

   ```yaml
   targets:
     staging:
       run_as:
         service_principal_name: <staging-sp-application-id>
     prod:
       run_as:
         service_principal_name: <prod-sp-application-id>
   ```


### 2d. Grant each SP workspace and `/Shared/` access

After the SPs exist, they need to be wired into the corresponding workspaces. In **each workspace** (staging in the staging workspace, prod in the prod workspace), as a workspace admin:

1. **Add the SP as a workspace service principal.** Admin Settings → Identity and access → Service principals → Add. Use the Application ID (from step 2c) as the SP's identifier. Grant **Workspace access: Can use**.
2. **Grant `/Shared/` write access.** The bundle creates an MLflow experiment under `/Shared/`. The SP needs `Can Manage` on `/Shared/` to create the experiment. Workspace browser → `/Shared/` → ⋮ menu → Permissions → Add → select the SP → `Can Manage`.
3. **Apply the Unity Catalog grants from step 2b**, substituting the SP's Application ID for `<identity>`. Use backticks around the Application ID in SQL:

   ```sql
   GRANT USE CATALOG ON CATALOG sec_research_agent_staging TO `<staging-app-id>`;
   GRANT CREATE SCHEMA ON CATALOG sec_research_agent_staging TO `<staging-app-id>`;
   ```

4. **Check what the setup job creates in the workspace.** The deploy workflows run the `financebench_setup` job as the SP (section 2h). It creates a Vector Search endpoint the first time, so the SP needs permission to create one; otherwise point the bundle variable `vector_search_endpoint` at an existing STANDARD endpoint the SP can use.

Repeat for prod against the prod catalog and prod SP.

---

## 2e. Agent memory on Lakebase (optional)

Agent memory is optional and **off by default**. Out of the box the bundle creates
no Lakebase project, the app has no `LAKEBASE_ENDPOINT`, and the agent answers
normally; the memory tools reply that memory is not available. Nothing else in the
project depends on it, and evaluation always runs without memory.

To turn it on, uncomment one line under `include` in `databricks.yml` and deploy:

```yaml
include:
  # ...
  - ./resources/lakebase.yml
```

`resources/lakebase.yml` then does three things on `databricks bundle deploy`:

- creates a Lakebase Autoscaling project (`postgres_projects.memory`), its
  `production` branch, and a read-write compute endpoint (0.5–2 CU; scale-to-zero
  after 5 min idle on dev, always-on in staging/prod);
- adds `LAKEBASE_ENDPOINT` and `DATABRICKS_EMBEDDING_ENDPOINT` to the app's
  environment;
- gives the app's service principal `CAN_CONNECT_AND_CREATE` on the database.

To turn it off again, comment the line out and deploy. That deploy deletes the
Lakebase project and the memory stored in it.

For local runs, set `LAKEBASE_ENDPOINT` in `src/agents/default/.env` (it is
commented out in `.env.example`).

The rest of this section applies only when memory is enabled. It provides **both**
kinds of memory:

- **Short-term memory** — a LangGraph Postgres checkpointer
  (`databricks_langchain.AsyncCheckpointSaver`) that preserves conversation history
  within a session. Pass `session_id` in the request's `custom_inputs` (or a
  `conversation_id` context) to resume a thread.

- **Long-term memory** — a per-user semantic store
  (`databricks_langchain.AsyncDatabricksStore`) surfaced to the agent through the
  `get_user_memory` / `save_user_memory` / `delete_user_memory` tools. Pass
  `user_id` in the request's `custom_inputs` to scope memories per user; without it
  the tools no-op. Semantic search uses the embedding endpoint set by
  `DATABRICKS_EMBEDDING_ENDPOINT` (default `databricks-gte-large-en`, 1024 dims).

Prerequisites and notes:

- The deploying identity needs **CAN MANAGE on Lakebase projects** in the workspace.
- The app connects with a short-lived, Lakebase-scoped OAuth credential minted by
  the `databricks-langchain` memory SDK — no static password. The app resource in
  `resources/lakebase.yml` grants the app service principal `CAN_CONNECT_AND_CREATE`.
- Long-term memory queries the embedding endpoint, so the app service principal
  needs **CAN QUERY** on `databricks-gte-large-en` (or whatever
  `DATABRICKS_EMBEDDING_ENDPOINT` points to).
- **Grant the app service principal `CREATE` on schema `public` (one-time, required).**
  On a fresh Lakebase project, schema `public` is owned by `pg_database_owner`. The
  bundle's `CAN_CONNECT_AND_CREATE` app-resource grant lets the app SP *connect* and
  gives it `USAGE`, but **not** `CREATE ON SCHEMA public` — so the memory SDK's
  first-run `CREATE TABLE ... migrations` fails with `permission denied for schema
  public`, and the agent silently runs *without* memory (it still answers; the memory
  tools just no-op). This is the most common reason memory "doesn't work" after a
  clean deploy. Fix it once, connected as the database owner (the deploying user):

  ```sql
  GRANT USAGE, CREATE ON SCHEMA public TO "<app-service-principal-client-id>";
  ```

  Find the app SP client id with `databricks apps get <app-name>` (field
  `service_principal_client_id`; the app name is the bundle variable `app_name`,
  `sec-agent-<deployer>` on dev). The app retries setup on every request, so
  memory starts working on the next invocation — no redeploy or restart needed.
- **Deploy the app before connecting locally.** If you connect from your laptop
  first, *your* user owns the memory schema and the deployed app then hits
  `permission denied`. Deploy first so the app SP owns its tables. See the
  `lakebase-ops` skill to recover if this happens.
- `LAKEBASE_ENDPOINT` in `resources/lakebase.yml` comes prefilled with the derivable
  path to the auto-created read-write endpoint
  (`projects/sec-research-agent-memory/branches/production/endpoints/primary`).
  You normally don't need to touch it. If you renamed the branch or created a custom
  endpoint, verify the exact path with:

  ```bash
  databricks postgres list-endpoints projects/sec-research-agent-memory/branches/production
  ```

---

## 2f. Prompt registry (MLflow, Unity Catalog)

The agent's system prompt is versioned in the [MLflow Prompt Registry](https://docs.databricks.com/aws/en/mlflow3/genai/prompt-version-mgmt/prompt-registry/) as `<catalog>.<schema>.default_system_prompt` (bundle variable `system_prompt_name`). The text lives in git at `src/agents/default/prompts/system_prompt.md`.

| Step | Who/what | Alias |
|---|---|---|
| Register: new version only if the text changed | `prompts/register.py` (the setup job's `register_prompt` task and CD run it on every deploy) | `candidate`; the first registration also sets `production` |
| Evaluate the pinned version | `eval/evaluate_agent.py` (`EVAL_PROMPT_ALIAS=candidate`) | — |
| Promote if a complete full run passes the gates | `PROMOTE_PROMPT=true` (CD), or `prompts/register.py --promote <n>` | `production` (old one becomes `previous`) |
| Serve | the app loads `@production` per request (60 s cache) | — |
| Roll back | `prompts/register.py --rollback` | `production` ← `previous` |

Privileges, granted on the schema since UC prompts have no securable of their own:

- **Registering and promoting** (you, the CD identity): `CREATE FUNCTION`, `EXECUTE` and `MANAGE` on the schema, plus `USE CATALOG`.
- **Serving** (the app's service principal): `USE SCHEMA` + `EXECUTE` on the schema and `USE CATALOG` on the catalog. The setup job's `grant_app_access` task grants these (section 2h).

If the registry is unreachable or the prompt is missing, the app answers with the bundled `system_prompt.md` and tags the trace `system_prompt_source=bundled-fallback`; search traces for that tag to detect it. Every trace served from the registry carries `mlflow.linkedPrompts` and `system_prompt_version`.

## 2g. Evaluation datasets (MLflow, Unity Catalog)

The eval harness reads [MLflow evaluation datasets](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/concepts/eval-datasets) from the project schema.

| Dataset | Contents |
|---|---|
| `<catalog>.<schema>.finance_research_full` | Every FinanceBench question (150). The eval gate runs on this one. |
| `<catalog>.<schema>.finance_research_sample` | 10 of those questions, a fixed random draw, for quick pilot runs. |

The `financebench_setup` job builds both as its `build_eval_datasets` task (section 2h), so a bootstrapped environment already has them. The source is FinanceBench's questions file, which the job downloads to `_financebench/financebench_open_source.jsonl` in the filings volume.

To rebuild them by hand, from `src/agents/default`:

```bash
uv run python eval/build_datasets.py     # needs CATALOG and SCHEMA (.env), and CREATE TABLE on the schema
```

| Argument | Default |
|---|---|
| `--source` | `<filings volume>/_financebench/financebench_open_source.jsonl`. A `/Volumes/...` path is read through the Files API when run off Databricks (needs `READ VOLUME`); any other path is a local file |
| `--catalog`, `--schema` | `$CATALOG`, `$SCHEMA` |
| `--experiment` | `$EVAL_EXPERIMENT_NAME`, else `/Shared/sec_research_agent_default_eval` |
| `--filings-path` | The filings volume's `/Volumes/...` path. Used for the `doc_uri` of each expected evidence passage |

Both datasets are attached to the eval experiment and appear on its **Datasets** tab, where records can also be added or edited. Re-running writes only new or changed records and deletes nothing; a record whose expectations differ from the questions file is reset to the file.

The identity that runs evaluations (you, or the CI service principal) must be able to read both dataset tables. That has only been exercised as the schema owner so far.

## 2h. FinanceBench data, index and app access

The agent's corpus and everything its evaluation needs are loaded into the project schema by the `financebench_setup` job (`resources/financebench_setup_job.yml`). `scripts/bootstrap.sh` runs it after deploying the bundle, and so do the staging and prod deploy workflows.

```bash
databricks bundle run financebench_setup -t <target> --profile <profile>
```

| Task | Result |
|---|---|
| `download` | FinanceBench filings (100 by default) and the questions file in the `sec_filings` volume |
| `parse_and_chunk` | Tables `sec_filings_parsed` and `sec_filings_chunks` |
| `create_index` | Vector Search endpoint `sec-research-agent-vs` (if missing) and index `sec_filings_chunks_index` |
| `build_eval_datasets` | The two evaluation datasets (section 2g) |
| `register_prompt` | The system prompt in the Prompt Registry (section 2f) |
| `grant_app_access` | The app's Unity Catalog access (below) |

[`financebench-data.md`](financebench-data.md) is the reference: provenance and licence, parameters, how to change the corpus, re-running, the fallback for workspaces that cannot reach GitHub, clean-up and troubleshooting.

**App access.** The app's service principal needs four things in Unity Catalog:

| Privilege | On | Why |
|---|---|---|
| `USE CATALOG` | the catalog | Reach anything below it |
| `USE SCHEMA`, `EXECUTE` | the project schema | Load the system prompt |
| `READ VOLUME` | the `sec_filings` volume | List the filings |
| `SELECT` | the Vector Search index | Search the filings |

The `grant_app_access` task grants them. They are not declared in the bundle: the index only exists after the job has run, and the service principal only exists once the app is deployed, so a bundle-declared grant would block a first deploy. The app's workspace-level permissions (its experiment, the chat endpoint, the embedding endpoint) are still declared on the app in `databricks.yml`.

Two cases need a follow-up:

- **`USE CATALOG`.** Only a catalog owner, or someone with `MANAGE` on the catalog, can grant it. If the identity running the job cannot, the task prints the statement for an admin to run and carries on. Skip it if the service principal already has the privilege, for example through a group.
- **The app was deployed after the job ran.** The task grants nothing when the app does not exist yet. Run it again:

  ```bash
  databricks bundle run financebench_setup -t <target> --profile <profile> --only grant_app_access
  ```

---

## 3. Local development

Configure a Databricks CLI profile for your dev workspace so you can run `databricks bundle validate` and `databricks bundle deploy` from your machine.

```bash
databricks auth login --host https://<your-dev-workspace>.cloud.databricks.com --profile dev
```

This stores credentials in `~/.databrickscfg`. Verify with `databricks current-user me --profile dev`.

Optional: profiles for staging and prod can be configured the same way if you need to inspect or troubleshoot those workspaces locally. Day-to-day deploys to staging and prod go through CI/CD, not your machine.

Sync dependencies:

```bash
uv sync
```

This generates `uv.lock` (the resolved dependency tree). **Commit `uv.lock` to git** — CI workflows cache against it, and committing it gives deterministic builds across local and CI environments.

To run the agent or the evaluation harness from your machine, give it the profile and the project schema. From `src/agents/default`:

```bash
cp .env.example .env     # then set DATABRICKS_CONFIG_PROFILE and CATALOG (and SCHEMA if you changed it)
uv run python app/start_server.py
```

The agent finds its corpus from `CATALOG` and `SCHEMA`: the index defaults to `<CATALOG>.<SCHEMA>.sec_filings_chunks_index` and the filings volume to `<CATALOG>.<SCHEMA>.sec_filings`. Set `VECTOR_SEARCH_INDEX` or `SEC_FILINGS_VOLUME` only if yours live elsewhere. With none of these set, retrieval raises a configuration error.

`databricks-connect` is a dev dependency — pin it in `pyproject.toml` to match your cluster's runtime version if you'll be running Spark code locally against a remote cluster. Nothing in the project requires it.

---

## 4. Configure `databricks.yml`

Nothing in `databricks.yml` is specific to a workspace, and the dev target needs no edits: the CLI profile you deploy with decides the workspace, and `--catalog` on `scripts/bootstrap.sh` decides the catalog (section 2a).

For staging and prod, settle four things.

**Workspace.** Either set the repository variables `STAGING_WORKSPACE_HOST` and `PROD_WORKSPACE_HOST` (section 5), which the workflows pass to the CLI as `DATABRICKS_HOST`, or commit the URLs:

```yaml
targets:
  staging:
    workspace:
      host: https://<your-staging-workspace>.cloud.databricks.com
  prod:
    workspace:
      host: https://<your-prod-workspace>.cloud.databricks.com
```

A host in `databricks.yml` takes precedence over the repository variable.

**Catalog.** The defaults are `sec_research_agent_staging` and `sec_research_agent_prod`. Change `catalog` under the target if yours are named differently.

**App name.** App names are unique in a workspace and at most 30 characters (lowercase letters, digits, hyphens). The bundle variable `app_name` defaults to `sec-agent-<deployer>` on dev, so several people can deploy dev to one workspace, and is `sec-research-agent-default` on staging and prod. If the resolved dev name is too long or already taken, set a shorter one in `.databricks/bundle/dev/variable-overrides.json`:

```json
{ "catalog": "<catalog>", "app_name": "sec-agent-<short-name>" }
```

**Run-as.** If you set up service principals in step 2c, update `run_as` for staging and prod:

```yaml
targets:
  staging:
    run_as:
      service_principal_name: <staging-sp-application-id>
  prod:
    run_as:
      service_principal_name: <prod-sp-application-id>
```

---

## 5. CI/CD credentials

### GitHub Actions

Add the following secrets to the repository. Either via the UI — **Settings → Secrets and variables → Actions** — or via the GitHub CLI:

| Secret | Value |
|---|---|
| `STAGING_WORKSPACE_TOKEN` | Personal access token (or M2M OAuth token) for the staging workspace's service principal |
| `PROD_WORKSPACE_TOKEN` | Personal access token (or M2M OAuth token) for the prod workspace's service principal |

Via `gh` CLI:

```bash
gh secret set STAGING_WORKSPACE_TOKEN --repo <org>/<repo> --body "<token>"
gh secret set PROD_WORKSPACE_TOKEN --repo <org>/<repo> --body "<token>"
```

Add the workspace URLs as repository **variables** (same page, **Variables** tab), unless you committed `workspace.host` for the targets in `databricks.yml` (section 4):

| Variable | Value |
|---|---|
| `STAGING_WORKSPACE_HOST` | `https://<your-staging-workspace>.cloud.databricks.com` |
| `PROD_WORKSPACE_HOST` | `https://<your-prod-workspace>.cloud.databricks.com` |

```bash
gh variable set STAGING_WORKSPACE_HOST --repo <org>/<repo> --body "https://<your-staging-workspace>.cloud.databricks.com"
gh variable set PROD_WORKSPACE_HOST --repo <org>/<repo> --body "https://<your-prod-workspace>.cloud.databricks.com"
```

Under **Settings → Actions → General → Workflow permissions**, enable "Read and write permissions" so jobs can comment on PRs if you extend the workflows to do so.

The staging and prod deploy workflows run the `financebench_setup` job after every deploy (section 2h), so a new environment gets its data, index, evaluation datasets and prompt from the first push. That first run parses the filings and is long. If the Actions job times out, the Databricks job keeps running; re-run the workflow once it has finished and the setup step completes quickly. The PR checks evaluate against staging, so they need staging to have been deployed once.


---

## 6. First deploy

From your machine, with the profile from step 3:

```bash
scripts/bootstrap.sh --profile <profile> --catalog <catalog>
```

| Option | Purpose |
|---|---|
| `--profile NAME` | CLI profile to deploy with (required) |
| `--target NAME` | Bundle target (default `dev`) |
| `--catalog NAME`, `--schema NAME` | Catalog and schema to use, saved to the git-ignored `.databricks/bundle/<target>/variable-overrides.json`. Without them the bundle's values apply (`sec_research_agent_dev`, `sec_research_agent`) |
| `--pdf-limit N` | Number of filings to load (default 100; `0` loads every filing in FinanceBench's document index). The 84 filings the evaluation questions cite are always included |
| `--local-download` | Download the filings on this machine and upload them, for workspaces whose serverless compute cannot reach GitHub |
| `--bind-existing-schema` | If the project schema already exists, hand it to this bundle (see below) |
| `--skip-app`, `--skip-eval` | Do not start the app; do not run the smoke evaluation |

What it does, in order:

1. **Checks** the CLI version and that the profile is authenticated.
2. **Saves** `--catalog` and `--schema`, if given, as variable overrides for the target.
3. **Validates** the bundle and checks the workspace: the catalog exists, the chat and embedding endpoints exist, and the app name is valid. If the project schema already exists and this bundle does not manage it (for example an admin created it), the script stops here and asks you to choose, because a deploy would try to create the schema again.
4. **Deploys** the bundle: the project schema, the `artifacts` and `sec_filings` volumes, the MLflow experiment `/Shared/sec_research_agent_<target>`, the evaluation job, the setup job, and the app.
5. **Runs the `financebench_setup` job** (section 2h). This is the long step.
6. **Starts the app.**
7. **Runs a smoke evaluation** on the 10-question sample. It is a pilot: reported, never gated.

Every step can be repeated. Running the script again after a failure picks up where it stopped: the deploy is incremental and each task of the setup job skips what it already did.

**When the schema already exists.** The script never takes over an existing schema on its own. It stops at step 3 with two choices:

| Choice | Command | Effect |
|---|---|---|
| Use a schema the bundle creates | `scripts/bootstrap.sh ... --schema <new_name>` | The existing schema is left alone; the project lives in `<catalog>.<new_name>` |
| Hand the existing schema to the bundle | `scripts/bootstrap.sh ... --bind-existing-schema` | The script runs `databricks bundle deployment bind project_schema <catalog>.<schema>` and carries on. The schema's current contents stay |

> **A bound schema is managed by the bundle.** `databricks bundle destroy` would then delete that schema and what is in it. To hand it back without deleting it, run `databricks bundle deployment unbind project_schema -t <target> --profile <profile>` first.

The same thing by hand, for when you want one step at a time:

```bash
databricks bundle validate -t dev --profile <profile>
databricks bundle deploy -t dev --profile <profile>
databricks bundle run financebench_setup -t dev --profile <profile>
databricks bundle run default -t dev --profile <profile>               # start the app
databricks bundle run default_eval -t dev --profile <profile> \
  --params EVAL_DATASET=<catalog>.<schema>.finance_research_sample     # 10-question pilot
databricks bundle run default_eval -t dev --profile <profile>          # full evaluation, gated
```

Add `--var catalog=<catalog>` to each command if you are not using the default catalog and have no overrides file.

To deploy and run only the evaluation job, without the app:

```bash
databricks bundle deploy -t dev --select jobs.default_eval --profile <profile>
databricks bundle run default_eval -t dev --profile <profile>
```

It needs the evaluation datasets, the index and the registered prompt, all of which the setup job creates.

After this, pushes to `main` deploy to staging via CI/CD, and tags matching `v*` deploy to prod. Each deploy workflow deploys the bundle, runs the setup job, then registers the prompt, evaluates it and promotes it if the gates pass.

---

## Troubleshooting

**`token refresh: Refresh token is invalid`** — your CLI profile's OAuth token has expired. Re-run `databricks auth login --profile <name>`.

**App deployment fails with `Error installing packages`** (step 6 of the bootstrap, or `databricks bundle run default`). The app is built from `src/agents/default/uv.lock`, and a lock file records the package index it was resolved against. `databricks apps logs <app-name>` shows which download failed. If the URL is not `files.pythonhosted.org`, the lock was generated on a machine configured for a private package index that the app runtime cannot reach. `scripts/bootstrap.sh` warns about this before deploying. Regenerate the lock against the public index, from a machine that is allowed to reach it, and commit it:

```bash
cd src/agents/default
uv lock --default-index https://pypi.org/simple
```

To keep the lock on the public index whatever a developer's machine is configured for, pin the index in `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pypi"
url = "https://pypi.org/simple"
default = true
```

The CI workflows install with `uv sync --frozen`, so they need the same fix.

**`schema does not exist` or `volume does not exist`** — the bundle creates these on deploy. If you destroyed the bundle (`bundle destroy`) and now deploy fails, run `bundle deploy` again; it will recreate them.

**`CREATE SCHEMA permission denied`** — the deploying identity needs `CREATE SCHEMA` on the catalog. See section 2b.

**`catalog '...' does not exist or you cannot use it`** (from `scripts/bootstrap.sh`) — the dev default is `sec_research_agent_dev`. Create it, or pass a catalog you can use with `--catalog <name>` (section 2a).

**`schema ... already exists and is not managed by this bundle`** (from `scripts/bootstrap.sh`), or a deploy fails because the schema already exists — the schema was created outside the bundle. Either use another schema name (`--schema <new_name>`), or hand the existing one to the bundle: re-run with `--bind-existing-schema`, or by hand run `databricks bundle deployment bind project_schema <catalog>.<schema> -t <target> --profile <profile>` and then deploy. See section 6 for what binding means for `bundle destroy`.

**`app name '...' must be 2-30 lowercase letters, digits or hyphens`, or the app name is already taken** — set a shorter or different `app_name` in `.databricks/bundle/<target>/variable-overrides.json` (section 4).

**`serving endpoint '...' is not available in this workspace`** — the chat or embedding endpoint named in the bundle does not exist here. List what does with `databricks serving-endpoints list`, then set `llm_endpoint` in `databricks.yml` or `vector_search_embedding_endpoint` in `resources/vector_search.yml`.

**The app's searches fail with a permission or not-found error, it cannot list filings, or its traces are tagged `system_prompt_source=bundled-fallback`** — the app's service principal lacks its Unity Catalog access, or the setup job has not run. Run the setup job, or just its last task: `databricks bundle run financebench_setup -t <target> --only grant_app_access`. If the task reports that it could not grant `USE CATALOG`, a catalog admin has to (section 2h).

**`Retrieval isn't configured`** (local run) — set `CATALOG` and `SCHEMA` in `src/agents/default/.env` (section 3).

**Anything in the setup job** (download, parsing, the index) — see [`financebench-data.md`](financebench-data.md#troubleshooting).

**`run_as.service_principal_name not found`** — the SP must exist in the workspace as a service principal user (not just in the IdP). See section 2c.

**Production mode rejected my deploy** — `mode: production` enforces that the bundle doesn't use user-scoped paths and that `run_as` is set. If you haven't set up service principals yet, change `run_as` to use your username temporarily, or deploy to dev only.

**`Parent directory does not exist: /Shared/...`** — the MLflow experiment is being placed under a workspace folder that doesn't exist. The template uses a flat path (`/Shared/<bundle.name>_<bundle.target>`) to avoid this — if you customized the experiment `name` in `resources/experiment.yml` to a nested path, either create the parent folder in the workspace or revert to a single-level path.

**`The experiment was created with a bad artifact location`** — the `artifact_location` in `resources/experiment.yml` must have an explicit URI scheme (`dbfs:/Volumes/...`), not just `/Volumes/...`. `bundle validate` accepts either; only deploy enforces the scheme.

**CI error: `Unable to verify checksums signature: openpgp: key expired` during Terraform download** — your pinned Databricks CLI in CI is too old for `bundle: engine: direct` and is falling back to the Terraform engine. Bump the pinned `databricks/setup-cli` commit in your CI files to v0.295.0 or later.

**CD error: `state version N is newer than supported version M; upgrade the CLI`** — someone deployed this target with a newer Databricks CLI than CI's, and CI cannot read the state it wrote. Bump every `databricks/setup-cli` pin in the generated CI files to at least the version that deployed. Resolve the desired tag to its immutable SHA with `gh api repos/databricks/setup-cli/git/refs/tags/<tag> -q .object.sha`, replace every occurrence, and update the adjacent version comment.

**The memory tools answer "Memory not available"** — agent memory is off by default. Enable it by including `resources/lakebase.yml` (section 2e).

**Agent memory is enabled but silently doesn't work — app logs show `permission denied for schema public` / `CREATE TABLE ... checkpoint_migrations` / `store_migrations`** — the app service principal can connect to Lakebase but lacks `CREATE ON SCHEMA public`, so the memory SDK can't create its tables and the agent degrades to running without memory. Grant it once as the database owner — see the grant step in section 2e.

**`This endpoint databricks-... is deprecated` (400) on every agent invocation** — the chat model set by the bundle variable `llm_endpoint` (in `databricks.yml`; the app receives it as `LLM_ENDPOINT`) has been retired on your workspace. Pick a current one from `databricks serving-endpoints list`, evaluate it with `scripts/bump_eval.py`, update `llm_endpoint`, then redeploy.

**`project slug already exists in the workspace` when deploying the Lakebase memory project** (only when agent memory is enabled) — Lakebase Postgres project slugs (here `sec-research-agent-memory`) are unique per workspace and reserved through a **7-day soft-delete retention window**. If you previously deployed then deleted the project (e.g. `bundle destroy`), the slug stays reserved until its `purge_time`, and a redeploy fails even though the project no longer appears in `databricks postgres list-projects`. Inspect the soft-deleted project and force an early purge to free the slug:

```bash
# Confirm it's soft-deleted (shows delete_time and purge_time):
databricks api get "/api/2.0/postgres/projects/sec-research-agent-memory"

# Purge now instead of waiting for purge_time:
databricks api delete "/api/2.0/postgres/projects/sec-research-agent-memory?purge=true"
```

Then redeploy. Alternatively, wait until `purge_time` and the slug frees itself.

