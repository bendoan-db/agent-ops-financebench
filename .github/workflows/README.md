# CI/CD — GitHub Actions

GitHub Actions workflows for validating and deploying **sec_research_agent** as a Declarative Automation Bundle.

## Workflows

| File | Trigger | What it does |
|------|---------|-------------|
| `sec_research_agent-bundle-ci.yml` | Pull request | Prompt registry policy check, unit tests, bundle validate (staging), conditional eval gate against staging |
| `sec_research_agent-bundle-cd-staging.yml` | Push to `main` | Validate + deploy to staging + run the `financebench_setup` job + post-deploy eval gate |
| `sec_research_agent-bundle-cd-prod.yml` | Tag matching `v*` | Validate + deploy to prod + run the `financebench_setup` job + eval gate + governance check |
| `sec_research_agent-bump-eval.yml` | Manual (`workflow_dispatch`) | Evaluate a candidate model endpoint or prompt alias against the target's production configuration for every agent; report in the job summary. Promotes nothing |

## Setup

1. Create service principals for staging and prod workspaces and grant them the Unity Catalog and workspace permissions in [`docs/setup.md`](../../docs/setup.md) (sections 2b to 2d).
2. Add repository secrets:
   - **Azure:** `STAGING_AZURE_SP_TENANT_ID`, `STAGING_AZURE_SP_APPLICATION_ID`, `STAGING_AZURE_SP_CLIENT_SECRET` (and prod equivalents)
   - **AWS / GCP:** `STAGING_WORKSPACE_TOKEN`, `PROD_WORKSPACE_TOKEN`
3. Add repository variables (Settings → Secrets and variables → Actions → Variables) with the workspace URLs:
   - `STAGING_WORKSPACE_HOST`, for example `https://<your-staging-workspace>.cloud.databricks.com`
   - `PROD_WORKSPACE_HOST`

   The workflows pass them to the CLI as `DATABRICKS_HOST`. No workspace URL is committed in `databricks.yml`. If you prefer to commit them, set `targets.<target>.workspace.host` there and leave the variables unset; a host in `databricks.yml` takes precedence.
4. Under Repo Settings → Actions → General → Workflow permissions, enable read + write so the eval-gate job can comment on PRs if you extend it to do so.

## Data setup on deploy

The staging and prod deploy workflows run `databricks bundle run financebench_setup -t <target>` right after `bundle deploy`. That job loads the FinanceBench filings, builds the Vector Search index and the evaluation datasets, registers the system prompt and grants the app access (see [`docs/financebench-data.md`](../../docs/financebench-data.md)). The eval gate that follows needs what it builds.

- The job is idempotent. On later deploys it only picks up what changed and finishes quickly.
- The first run on a new workspace parses every filing and is long. If the Actions job times out, the Databricks job keeps running in the workspace. Wait for it to finish, then re-run the workflow.
- The PR checks evaluate against staging, so they need one staging deploy to have completed first.
- If the workspace's serverless compute cannot reach GitHub, the job's `download` task fails. Upload the files once with `scripts/load_financebench_local.py`, and add `--params SKIP_DOWNLOAD=true` to the setup step in the workflow.

## Requirement: registered prompts only

Every agent must run on a prompt registered in the MLflow Prompt Registry. The pipelines enforce it at three points:

| Where | What it checks | Fails when |
|---|---|---|
| PR, `unit_tests` job: `scripts/check_prompt_policy.py` | Each agent's setup, without running it | An agent lacks the `registered_prompt` gate, its app has no `SYSTEM_PROMPT_NAME`, or its code hardcodes a system prompt |
| PR, `eval_gate` job | Registers the branch's prompt (no alias moves), evaluates that version, applies `eval/gates.yml` | Any evaluated request ran on something other than the registered version |
| Staging and prod deploy | Registers, evaluates the registered version, promotes it to `production` only if the gates pass | Same gate; nothing is promoted |

See [`docs/demo-bump-evaluation.md`](../../docs/demo-bump-evaluation.md#requirement-registered-prompts-only).

## Conditional jobs

A small `detect_patterns` job decides which optional jobs run. `eval_gate` runs when any agent has `src/agents/<agent>/eval/gates.yml` (the default agent does). `governance_check`, in the prod workflow, runs when `governance/posture.md` exists. They skip when those files aren't present, so the pipelines run cleanly until you apply the eval and governance patterns.

For project-level setup details, see the [project README](../../README.md).
