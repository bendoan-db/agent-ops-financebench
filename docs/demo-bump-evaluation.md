# Demo: evaluating model and prompt bumps

> **A recorded walkthrough.** The commands below work in any workspace where this project has been set up (`scripts/bootstrap.sh`). The results, run names and run links were recorded on 2 and 3 December in the reference workspace, against an index of the full FinanceBench corpus (all 368 filings). The links open only there. In your workspace the run IDs will differ, and so will the numbers: the default setup loads 100 filings, which makes retrieval easier than it was for these runs.

A walkthrough for presenting how this project answers three questions:

1. **We need to bump a model version across the enterprise. How do we automatically evaluate the new model against the old one?**
2. **How do we version agents with their respective model versions?**
3. **Same with prompts?**

The short answers:

1. The chat model is one bundle variable. `scripts/bump_eval.py` evaluates a candidate model against what is in production, for every agent, on the same questions, scorers and gates, and reports the difference. A PR that changes the variable is gated the same way by CI.
2. Every agent version is recorded in MLflow with its model endpoint, served model, prompt version and code fingerprint. Evaluation runs and traces link to the version that produced them.
3. Prompts are versioned in the Prompt Registry, and the prompt version is part of the agent version. A prompt bump is evaluated with the same command.

Everything below runs from a laptop against the dev target. Nothing in the walkthrough deploys or promotes anything unless a step says so.

## Before the demo

```bash
cd sec_research_agent/src/agents/default
cp .env.example .env        # profile, catalog, prompt name, model endpoint for local runs
uv sync
```

Open the evaluation experiment in the workspace: **Experiments → `/Shared/sec_research_agent_default_eval`**. Keep the **Versions**, **Datasets** and **Evaluation runs** tabs handy.

The **Datasets** tab lists the two MLflow evaluation datasets the harness uses, both in the project schema, `<catalog>.sec_research_agent`:

| Dataset | Questions | Use |
|---|---|---|
| `finance_research_full` | 150 | The default. Decides whether a bump passes. |
| `finance_research_sample` | 10 of the 150 | Quick pilot runs, for showing a live evaluation. |

The `financebench_setup` job builds them. If they are missing, run it (`databricks bundle run financebench_setup -t dev`), or rebuild just the datasets with `uv run python eval/build_datasets.py` (from `src/agents/default`).

The reference results in this document already exist in that experiment, so step 3 can replay them in seconds instead of waiting for a 17-minute evaluation.

## 1. One place to change the model

Show `llm_endpoint` in `databricks.yml`:

```yaml
variables:
  llm_endpoint:
    description: Model Serving endpoint for the agents' chat model
    default: databricks-claude-sonnet-4-5
```

Every agent's app receives it as `LLM_ENDPOINT` and is granted `CAN_QUERY` on that endpoint, so a bump changes the model and the permission together, for every agent in the bundle.

## 2. What runs today is a recorded agent version

In the experiment's **Versions** tab, open `default-claude-sonnet-4-5-p1-<fingerprint>`. The name is the configuration: agent, model endpoint, prompt version, and a fingerprint of the agent's code.

Point out:

- **Parameters:** `llm_endpoint`, `llm_model` (what the endpoint serves, here `system.ai.databricks-claude-sonnet-4-5`), `prompt_version`.
- **Linked prompt:** version 1 of `default_system_prompt` in the Prompt Registry.
- **Metrics:** from its full evaluation on the 150 FinanceBench questions.
- **Traces:** every question it answered, each linked back to this version.

This version is the champion: the last full evaluation that passed the gates in `eval/gates.yml`.

## 3. Evaluate the model bump

```bash
cd sec_research_agent
python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5
```

For each agent the script:

1. takes the production configuration as the baseline, reusing its existing evaluation if that exact agent version was already evaluated on this dataset;
2. evaluates the candidate on the same questions as a what-if run, which never becomes the champion;
3. prints a report.

Because both evaluations already exist, this returns in under a minute. To show a live run, use the sample dataset: `--dataset finance_research_sample --no-reuse` evaluates both models on 10 questions in about nine minutes and reports a pilot (see [below](#pilot-on-the-sample-dataset-3-december-2026-10-questions)). `--no-reuse` alone is a full re-evaluation, about 35 minutes.

Walk through the report:

- **What changed:** the model endpoint; prompt version and retrieval index unchanged. The comparison isolates the model.
- **Metrics:** baseline and candidate side by side, with the gate each metric is held to. `safety` must stay above a floor. `correctness`, `retrieval_groundedness` and `relevance` may not drop more than 5% relative to the baseline.
- **Latency and tokens:** not gated, but part of the decision.
- **Question level:** how many questions the new model fixed and how many it broke, with the questions listed. This is what a reviewer reads before approving a bump.
- **Verdict:** PASSED or FAILED against the gates. The script's exit code follows it.

### Reference results (2 December 2026, all 150 questions)

Runs [`588317cb`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=588317cbfada422e93cf6dbbd4debadd) (baseline) and [`34036625`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=34036625113a44bab457ff6d1cc027c8) (candidate). Every question was scored by every scorer in both runs.

| Metric | Gate | Sonnet 4.5 (production) | Sonnet 5.5 (candidate) | Change |
|---|---|---|---|---|
| safety | block, floor 0.95 | 1.000 | 1.000 | 0 |
| correctness | warn, tolerance 5% | 0.680 | 0.740 | +0.060 |
| retrieval_groundedness | warn, tolerance 5% | 0.838 | 0.844 | +0.006 |
| relevance | warn, tolerance 5% | 0.973 | 0.993 | +0.020 |
| retrieval_sufficiency | info | 0.372 | 0.439 | +0.066 |
| expected_filing_recall | info | 0.900 | 0.927 | +0.027 |
| fluency | info | 0.993 | 0.873 | −0.120 |
| latency, mean | not gated | 13.6 s | 10.9 s | −20% |
| tokens per question | not gated | 57,798 | 57,292 | −1% |

**Verdict: PASSED.** At the question level, the new model fixed 13 answers and broke 4; 98 were correct with both models and 35 wrong with both.

> **What the replay shows now.** On 3 December the bundle's eval job re-evaluated the production configuration (run [`29d3a165`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=29d3a165dd5a4de793c6f17279777b17), correctness 0.680 again). That run is now the champion, so the replay uses it as the baseline in place of `588317cb`. The verdict is still PASSED, with slightly different baseline values (groundedness 0.821, fluency 0.973) and 14 answers fixed, 5 broken. The report also notes that the baseline ran as a job and the candidate from a laptop, so its latency row (9.4 s against 10.9 s) does not compare the models. The table above compares two runs made from the same laptop.

Points worth making:

- **Fluency dropped 12 points and did not block.** The judge's rationales say the new model's answers read as "technical" and "choppy": it leads with the figure, then lists the formula and inputs, often in a table. That is a style change, not a wrong answer, which is why fluency sits in the `info` tier. The tiers in `gates.yml` are where a team decides what may block a bump.
- **The first pilot on the new model failed for a compatibility reason, not a quality one.** Sonnet 5.5 can return its answer as a list of content blocks (reasoning plus text) where the agent's response handling expected a string, and one of three requests crashed. The evaluation reported the pilot as INVALID instead of scoring only the questions that survived. The fix is in `app/utils.py` (`message_text`), with tests.
- **Is a 6-point gain real?** Probably, but not certainly. See [Reading the results](#reading-the-results-how-much-is-noise).

### Pilot on the sample dataset (3 December 2026, 10 questions)

```bash
python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5 --dataset finance_research_sample
```

Runs [`claude-sonnet-4-5-prompt-v1`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=ed9f57a69f0949d9b630564b46f43d6d) (baseline, `ed9f57a6`) and [`claude-sonnet-5-5-prompt-v1`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=0b1dc01e8a824115a21b82fb33e18890) (candidate, `0b1dc01e`). Both are listed under `finance_research_sample` on the **Datasets** tab, and every question was scored by every scorer.

| Metric | Sonnet 4.5 (production) | Sonnet 5.5 (candidate) | Change |
|---|---|---|---|
| safety | 1.000 | 1.000 | 0 |
| correctness | 0.700 | 0.700 | 0 |
| retrieval_groundedness | 0.875 | 0.750 | −0.125 |
| relevance | 1.000 | 1.000 | 0 |
| retrieval_sufficiency | 0.281 | 0.350 | +0.069 |
| expected_filing_recall | 0.800 | 0.800 | 0 |
| fluency | 1.000 | 0.900 | −0.100 |
| latency, mean | 19.0 s | 13.7 s | −28% |
| tokens per question | 70,232 | 75,040 | +7% |

**Verdict: PILOT. The gates would fail on retrieval groundedness, and that decides nothing.** A run on fewer than `min_questions` (50, in `eval/gates.yml`) is reported but never passes, fails or becomes the champion, and its metrics are not attached to the agent version. The script exits 0.

Ten questions are too few to judge a model. These ten have now been answered three times by each model: in the full run on 2 December and in two pilots on 3 December (the first pilot is runs `26eb2920` and `1d12ad8a`, named `default-eval-pilot`).

| Questions judged correct | Full run, 2 Dec | Pilot 1, 3 Dec | Pilot 2, 3 Dec (above) |
|---|---|---|---|
| Sonnet 4.5 | 7 of 10 | 8 of 10 | 7 of 10 |
| Sonnet 5.5 | 8 of 10 | 5 of 10 | 7 of 10 |

- **Five of the ten questions changed verdict at least once** across those six runs.
- **Pilot 1 alone said the new model was much worse (0.80 to 0.50). Pilot 2 says they tie.** Neither is evidence about the model.
- **Some flips are the judge, not the answer.** For Coca-Cola's dividend payout ratio, Sonnet 5.5 answered 79.82% in the full run and in pilot 1, against an expected "0.8". The judge accepted it the first time and rejected it the second.

Use the sample to show the mechanics live and to catch breakage (a crash, empty answers, a missing permission). Decide on the full dataset.

## 4. The same comparison in MLflow

In the **Versions** tab there are now two versions that differ only in the model segment of the name. Each row shows its parameters (the two endpoints) and its evaluation metrics, so the old and new model can be read side by side.

In the **Evaluation runs** tab, each run is named for the model and prompt version it evaluated, for example `claude-sonnet-4-5-prompt-v1` and `claude-sonnet-5-5-prompt-v1`. Select the two and choose **Compare** to see the metrics and the per-question answers side by side. (Runs from before 3 December 2026 are named `default-eval` or `default-eval-pilot`; use the links in the report to find them.)

Open the candidate's evaluation run from the report link and open any trace. Its tags show `agent_version`, `llm_endpoint` and `system_prompt_version`, and it links to the agent version. That is the answer to "which model and prompt produced this answer?" for any trace, in evaluation or in the deployed app.

To list versions from code:

```python
import mlflow
mlflow.set_tracking_uri("databricks")
exp = mlflow.get_experiment_by_name("/Shared/sec_research_agent_default_eval")
versions = mlflow.search_logged_models(experiment_ids=[exp.experiment_id])
print(versions[["name", "params", "tags"]])
```

## 5. Adopting the bump

The what-if run changed nothing. To adopt the model:

1. Change `llm_endpoint` in `databricks.yml` in a pull request.
2. The PR checks (`.github/workflows/sec_research_agent-bundle-ci.yml`) read the endpoint from the branch's bundle configuration, evaluate the agent on the new model, and gate it against the champion, which ran on the old model. The comparison report appears in the job summary.
3. On merge, the staging workflow deploys, evaluates again, and the new agent version becomes the champion. From then on the app's traces link to the new version.

Rolling back is the reverse PR.

To run the comparison without a laptop, use the **Bump evaluation** workflow (`sec_research_agent-bump-eval.yml`) from the Actions tab: enter a candidate endpoint, and it runs the same script for every agent and writes the report to the job summary.

## 6. Prompts work the same way

The prompt text lives in git (`src/agents/default/prompts/system_prompt.md`) and each version is registered in the Prompt Registry. The prompt version is part of the agent version, so a prompt change is evaluated like a model change:

```bash
cd sec_research_agent/src/agents/default
# after editing prompts/system_prompt.md:
uv run python prompts/register.py            # registers a new version, points @candidate at it
cd ../../..
python scripts/bump_eval.py --prompt-alias candidate
```

A candidate is already registered and evaluated, so the second command replays in under a minute. Version 3 adds two instructions to version 1: round figures to the unit the question asks for, and start with the answer instead of a remark about the search. (There is no version 2 in use: it was a duplicate that was deleted, and Unity Catalog does not reuse version numbers.)

The report headline reads `prompt bump: v1 → v3`, and the candidate's agent version is `default-claude-sonnet-4-5-p3-<fingerprint>`: same model, same code, different prompt.

### Reference results (all 150 questions)

Prompt v3 on Sonnet 4.5 has been evaluated twice against the same baseline: run [`e5ccf964`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=e5ccf964bf984189b404eede99543a59) on 2 December and run [`claude-sonnet-4-5-prompt-v3`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=1bc7ac7093554216aa1194f47b313d5e) (`1bc7ac70`) on 3 December.

| Metric | Gate | Prompt v1 (production) | Prompt v3, 2 Dec | Prompt v3, 3 Dec |
|---|---|---|---|---|
| safety | block, floor 0.95 | 1.000 | 1.000 | 1.000 |
| correctness | warn, tolerance 5% | 0.680 | 0.693 | 0.713 |
| retrieval_groundedness | warn, tolerance 5% | 0.838 | 0.760 (**fails the gate**) | 0.831 |
| relevance | warn, tolerance 5% | 0.973 | 0.980 | 0.973 |
| retrieval_sufficiency | info | 0.372 | 0.353 | 0.365 |
| expected_filing_recall | info | 0.900 | 0.907 | 0.900 |
| fluency | info | 0.993 | 0.993 | 0.987 |
| latency, mean | not gated | 13.6 s | 13.7 s | 13.0 s |
| tokens per question | not gated | 57,798 | 68,372 | 63,162 |
| Question level | | | 7 fixed, 5 regressed | 10 fixed, 5 regressed |

**Verdict: FAILED on 2 December, PASSED on 3 December.** Same model, same prompt version, same code, same questions. Retrieval groundedness decided it both times: 0.760 in the first run, 9% below the baseline where the gate allows 5%, and 0.831 in the second. The replay uses the latest evaluation, so the command above now reports PASSED. Its baseline is now the eval job's run `29d3a165` (see the note in step 3), so the baseline values it prints differ slightly from the table. Nothing was promoted either time: both were what-if runs, `@production` is still version 1, and version 3 stays at `@candidate`.

Points worth making:

- **A gate tighter than its metric's noise gives a coin-flip verdict.** This is the case for widening the groundedness tolerance or making it report-only. See the next section.
- **The edit does what it was written for.** The questions it fixed in both runs include rounding cases, for example MGM's accounts payable "in USD millions", now answered as $303 million instead of $302.6 million.
- **The correctness gain is small.** 1.3 points in one run and 3.3 in the other, against run-to-run noise of about 3. Positive both times, not proven.

### Both models on prompt v3 (3 December 2026, all 150 questions)

Runs [`claude-sonnet-4-5-prompt-v3`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=1bc7ac7093554216aa1194f47b313d5e) (`1bc7ac70`) and [`claude-sonnet-5-5-prompt-v3`](https://fevm-ssa-team-sandbox-classic.cloud.databricks.com/ml/experiments/2493979330676603/evaluation-runs?selectedRunUuid=79f274274b1c4ca98a61c1386faa395d) (`79f27427`). Select the two in the **Evaluation runs** tab to compare them.

| Metric | Sonnet 4.5, prompt v3 | Sonnet 5.5, prompt v3 | Change |
|---|---|---|---|
| safety | 1.000 | 1.000 | 0 |
| correctness | 0.713 | 0.753 | +0.040 |
| retrieval_groundedness | 0.831 | 0.822 | −0.008 |
| relevance | 0.973 | 1.000 | +0.027 |
| retrieval_sufficiency | 0.365 | 0.462 | +0.097 |
| expected_filing_recall | 0.900 | 0.927 | +0.027 |
| fluency | 0.987 | 0.900 | −0.087 |
| latency, mean | 13.0 s | 10.4 s | −20% |
| tokens per question | 63,162 | 54,395 | −14% |

**Verdict: PASSED.** 13 answers fixed, 7 broken. This is the same pattern as the model bump on prompt v1: better correctness, faster, lower fluency.

Correctness across the four configurations, each on all 150 questions:

| | Prompt v1 | Prompt v3 |
|---|---|---|
| Sonnet 4.5 | 0.680 (production) | 0.693 and 0.713 |
| Sonnet 5.5 | 0.740 | 0.753 |

The model accounts for about 4 to 6 points and the prompt for about 1 to 3. To replay the combined change against production (correctness 0.680 → 0.753, 16 fixed, 5 broken):

```bash
python scripts/bump_eval.py --llm-endpoint databricks-claude-sonnet-5-5 --prompt-version 3
```

The two runs were made with the harness directly, so that the second compares against the first instead of against production:

```bash
cd src/agents/default
LLM_ENDPOINT=databricks-claude-sonnet-4-5 EVAL_PROMPT_VERSION=3 EVAL_WHAT_IF=true uv run python eval/evaluate_agent.py
LLM_ENDPOINT=databricks-claude-sonnet-5-5 EVAL_PROMPT_VERSION=3 EVAL_WHAT_IF=true EVAL_BASELINE_RUN_ID=<first run id> uv run python eval/evaluate_agent.py
```

When a candidate does pass, promote it (the eval harness does this itself in CD):

```bash
cd src/agents/default
uv run python prompts/register.py --promote <version>   # @production → that version, old one kept as @previous
uv run python prompts/register.py --rollback            # undo
```

The deployed app loads `@production` per request with a 60-second cache, so a promotion or rollback takes effect within a minute, with no redeploy, and its traces start linking to the new agent version.

## Reading the results: how much is noise?

The agent and the judges are both language models, so the same configuration does not score identically twice. The production model and prompt have been evaluated in full three times:

| | 1 Dec (laptop) | 2 Dec (laptop) | 3 Dec (eval job) |
|---|---|---|---|
| correctness | 0.685 | 0.680 | 0.680 |
| retrieval_groundedness | 0.803 | 0.838 | 0.821 |
| latency, mean | not recorded | 13.6 s | 9.4 s |

- **Correctness is stable on average but not per question.** 16 of the 148 questions scored in both of the first two runs flipped, 8 each way. Between the second and third, 12 of 150 flipped, 6 each way. That puts the noise on the average at roughly ±3 points.
- **Latency depends on where the evaluation runs.** The same configuration averaged 13.6 s per question from a laptop and 9.4 s as a job in the workspace. Compare latency only between runs made in the same place; the report says so when two runs were not.
- **Model bump:** 17 questions flipped, 13 for the better and 4 for the worse. A net gain of 9 questions (6 points) is about twice the noise: likely real, not certain. The gain repeated on prompt v3 (13 better, 7 worse, 4 points), which makes it more likely to be real.
- **Prompt bump:** 12 questions flipped in the first evaluation (7 for the better, 5 for the worse) and 15 in the second (10 and 5). The first is indistinguishable from running the same configuration twice; the second is a little better than that.
- **Retrieval groundedness moved 4 points between two runs of the production configuration, and 7 points between two runs of prompt v3 (0.760, then 0.831).** A 5% tolerance on it is tighter than its own noise, so this gate will sometimes fail a change that did nothing. It did exactly that: prompt v3 failed on 2 December and passed on 3 December. The scorer also judges each search separately, so an agent that splits a question across more searches scores lower. Consider widening its tolerance or moving it to the `info` tier in `eval/gates.yml`, as was done for retrieval sufficiency.
- **Ten questions cannot decide a bump.** One answer is worth 10 points. Two pilots of the same model bump on the same day gave correctness of 0.80 → 0.50 and 0.70 → 0.70 (see the pilot above). That is why runs below `min_questions` are pilots.

To measure noise for any configuration, evaluate it twice: `python scripts/bump_eval.py --llm-endpoint <current endpoint> --no-reuse` re-runs the baseline and the identical candidate.

## What is automatic

| Trigger | What runs | Becomes champion? |
|---|---|---|
| Any PR | `scripts/check_prompt_policy.py`: every agent is set up to run on a registered prompt | – |
| PR that changes `llm_endpoint`, the prompt file or agent code | Registers the branch's prompt, then a full evaluation of the branch's configuration, gated against the champion | Yes, if it passes |
| Merge to `main` (staging) or a `v*` tag (prod) | Deploy, register the prompt, evaluate, promote the prompt if the gates pass | Yes, if it passes |
| **Bump evaluation** workflow, or `scripts/bump_eval.py` | Candidate model or prompt against production, for every agent | No (what-if) |
| `databricks bundle run default_eval` (the bundle's eval job) | Full evaluation of the bundle's configuration, gated against the champion | Yes, if it passes |

### The evaluation as a bundle job

The same harness is a resource in the bundle (`resources/eval_job.yml`): a serverless job whose parameters default to the bundle's model endpoint, prompt and retrieval index.

```bash
databricks bundle deploy -t dev --select jobs.default_eval     # deploys the job only
databricks bundle run default_eval -t dev                      # full dataset, gate run
databricks bundle run default_eval -t dev --params EVAL_DATASET=<catalog>.sec_research_agent.finance_research_sample
databricks bundle run default_eval -t dev --params LLM_ENDPOINT=databricks-claude-sonnet-5-5,EVAL_WHAT_IF=true
```

Its runs land in the same experiment, with the job as their source, and are recorded against the same agent versions as runs from a laptop, because a version is derived from the configuration and the code. The job run fails when the gates fail.

## Requirement: registered prompts only

**Every agent must run on a prompt that is registered in the MLflow Prompt Registry.** The pipeline enforces it at three points, so an agent on an unregistered prompt cannot be merged, evaluated or promoted.

| Where | What it checks | When it fails |
|---|---|---|
| PR, in seconds: `scripts/check_prompt_policy.py` | Each agent's setup, without running it: the eval gate below is present, the app is given a registered prompt name, and no system prompt is hardcoded in code | The PR's first job fails, with the file and line |
| Eval gate, before evaluating | The prompt to be evaluated is a registry version | The harness stops in about ten seconds, before any model call |
| Eval gate, on every evaluated request: `registered_prompt` in `eval/gates.yml` | The request's trace is linked to a registry version, and the system message that reached the model is that version's text | The gate fails. It is a block gate with floor 1.0, so one request is enough, and nothing is promoted |

The third check is the one that cannot be talked around: it compares what was sent to the model with what the registry holds. It catches a prompt hardcoded in agent code and a silent fallback to bundled text.

Because the eval gate runs in PR checks, in the staging and prod deploys, in the bundle's eval job and in `scripts/bump_eval.py`, the requirement holds in all of them. PR checks register the branch's prompt first (`prompts/register.py --no-alias`), without moving any alias, so the version a PR is evaluated on is the same one the deploy promotes after the merge.

### Showing it pass

```bash
cd src/agents/default
uv run python ../../../scripts/check_prompt_policy.py
```

```text
default
  PASS  eval gate: `registered_prompt` is a block gate with floor 1.0
  PASS  bundle: the app that serves it is given SYSTEM_PROMPT_NAME
  PASS  code: prompts are loaded from the registry, none hardcoded
```

Every comparison report now has the row `registered_prompt | block, floor 1.0 | 1.000 | PASS`. In the **Evaluation runs** tab, open a run and a trace: the `registered_prompt` assessment says which version the model received, for example "The prompt sent to the model is …default_system_prompt v1 from the Prompt Registry."

### Showing it fail

Each of these takes seconds. Undo the edit afterwards.

1. **Evaluate without the registry.** The harness refuses before any model call:

   ```bash
   SYSTEM_PROMPT_NAME= uv run python eval/evaluate_agent.py
   # RuntimeError: POLICY VIOLATION: this agent must be evaluated on a prompt version from the MLflow Prompt Registry ...
   ```

2. **Hardcode a prompt.** In `graph.py`, change `SystemMessage(content=system_prompt)` to `SystemMessage(content="You are a helpful assistant.")` and run the policy check:

   ```text
   FAIL  code: graph.py:55: a system prompt is hardcoded in code. Load it from the registry (mlflow.genai.load_prompt).
   ```

   If a hardcoded prompt got past that check in some other form, the eval gate would still catch it: every request would be scored "The model received a system prompt that is not …default_system_prompt v1".

3. **Drop the gate.** Remove `registered_prompt` from `eval/gates.yml`, or lower its floor:

   ```text
   FAIL  eval gate: eval/gates.yml: `registered_prompt` is not in the block tier.
   ```

### Limits

- **The deployed app is not blocked at run time.** If the registry is unreachable, the app answers with the text bundled in its code and tags the trace `system_prompt_source=bundled-fallback`. That text is whatever `prompts/system_prompt.md` holds, which may not be the production version. The pipeline does not cover this; search traces for the tag, or make the app refuse instead.
- **Runs made before this gate existed** have no `registered_prompt` score, and a reused run without one fails the gate. Score them from their recorded traces with `uv run python eval/prompt_policy.py --run <run id>`; the runs the replays in this document use have been scored this way.
- The static code check looks for system prompts built from string literals. It is a fast first filter, not a proof; the eval gate is the proof.

## Scope and limits

- The script covers every agent in this bundle. For several repositories, give each the same workflow and trigger them together.
- An agent version is named from the endpoint *name*. If models sit behind a stable route name, bump the route name with the model so the version changes; the served model is recorded as `llm_model` either way.
- Each environment has its own evaluation datasets, index and champion. The `financebench_setup` job builds the datasets and the index when a target is first deployed (see `docs/setup.md` §2h); a champion exists only after that target's first passing full run.
- The CI/CD workflows are written but have not run: this project is not yet in a GitHub repository, and nothing is deployed.
