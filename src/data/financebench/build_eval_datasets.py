# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup — build the evaluation datasets
# MAGIC
# MAGIC Task `build_eval_datasets` of the `financebench_setup` job. Builds the two MLflow
# MAGIC evaluation datasets the eval harness reads, in the project schema:
# MAGIC
# MAGIC | Dataset | Contents |
# MAGIC |---|---|
# MAGIC | `<CATALOG>.<SCHEMA>.finance_research_full` | every FinanceBench question (150); gates deployment |
# MAGIC | `<CATALOG>.<SCHEMA>.finance_research_sample` | 10 of them, a fixed random draw, for quick runs |
# MAGIC
# MAGIC The source is `_financebench/financebench_open_source.jsonl` in the filings volume,
# MAGIC written by the `download` task. The work is done by the agent's
# MAGIC `eval/build_datasets.py`; this notebook only passes it the job's parameters. Re-running
# MAGIC is safe: only new or changed records are written and nothing is deleted.
# MAGIC
# MAGIC | Parameter | Purpose |
# MAGIC |---|---|
# MAGIC | `CATALOG`, `SCHEMA` | Project schema, where the datasets are created |
# MAGIC | `SEC_FILINGS_VOLUME` | Filings volume (`catalog.schema.volume`). Default: `<CATALOG>.<SCHEMA>.sec_filings` |
# MAGIC | `EVAL_EXPERIMENT_NAME` | Experiment the datasets are attached to. Default: `/Shared/sec_research_agent_default_eval` |

# COMMAND ----------

# MAGIC %pip install -qqq "mlflow[databricks]>=3.10.0" "databricks-agents>=1.9.3" python-dotenv pyyaml
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
from pathlib import Path

# The notebook runs from src/data/financebench; the dataset builder lives with the agent.
HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
AGENT_DIR = HERE.parents[1] / "agents" / "default"
EVAL_DIR = AGENT_DIR / "eval"
if not (EVAL_DIR / "build_datasets.py").exists():
    raise FileNotFoundError(f"Expected the agent's eval code at {EVAL_DIR}; this notebook was moved or run from {HERE}.")
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(EVAL_DIR))


def get_param(name: str, default: str = "") -> str:
    """Notebook widget / job parameter if set, else environment variable."""
    try:
        value = dbutils.widgets.get(name)  # noqa: F821 — Databricks notebook global
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name) or default


CATALOG = get_param("CATALOG")
SCHEMA = get_param("SCHEMA")
if not (CATALOG and SCHEMA):
    raise ValueError("CATALOG and SCHEMA are required: the project schema where the datasets are created.")

# build_datasets.py resolves dataset names and the filings volume from the environment.
os.environ["CATALOG"] = CATALOG
os.environ["SCHEMA"] = SCHEMA
if volume := get_param("SEC_FILINGS_VOLUME"):
    os.environ["SEC_FILINGS_VOLUME"] = volume

argv = ["--catalog", CATALOG, "--schema", SCHEMA]
if experiment := get_param("EVAL_EXPERIMENT_NAME"):
    argv += ["--experiment", experiment]

# COMMAND ----------

import build_datasets

# The script reports failures through its exit status (or SystemExit for bad
# arguments); turn either into an error so the task fails.
try:
    status = build_datasets.main(argv)
except SystemExit as e:
    status = e.code
if status:
    raise RuntimeError(f"build_datasets.py failed (exit status {status}); see the output above.")
