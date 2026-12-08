# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup — register the system prompt
# MAGIC
# MAGIC Task `register_prompt` of the `financebench_setup` job. Registers the agent's
# MAGIC `prompts/system_prompt.md` in the MLflow Prompt Registry as `SYSTEM_PROMPT_NAME` and
# MAGIC points the `candidate` alias at it. If a version with exactly that text already
# MAGIC exists, it is reused, so re-running creates nothing.
# MAGIC
# MAGIC The first registration also sets `production`, the alias the app serves. That is what
# MAGIC gives a new environment a prompt to serve. After that, `production` only moves when
# MAGIC an evaluation passes the gates (`PROMOTE_PROMPT=true`) or by hand
# MAGIC (`prompts/register.py --promote`), never from this task.
# MAGIC
# MAGIC The work is done by the agent's `prompts/register.py`; this notebook only passes it
# MAGIC the job's parameters. The identity running the job needs `CREATE FUNCTION`, `EXECUTE`
# MAGIC and `MANAGE` on the prompt's schema.
# MAGIC
# MAGIC | Parameter | Purpose |
# MAGIC |---|---|
# MAGIC | `SYSTEM_PROMPT_NAME` | Unity Catalog name of the prompt, `<catalog>.<schema>.default_system_prompt` |

# COMMAND ----------

# MAGIC %pip install -qqq "mlflow[databricks]>=3.10.0" python-dotenv
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
from pathlib import Path

# The notebook runs from src/data/financebench; the registration script lives with the agent.
HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
AGENT_DIR = HERE.parents[1] / "agents" / "default"
PROMPTS_DIR = AGENT_DIR / "prompts"
if not (PROMPTS_DIR / "register.py").exists():
    raise FileNotFoundError(f"Expected the agent's prompts at {PROMPTS_DIR}; this notebook was moved or run from {HERE}.")
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(PROMPTS_DIR))


def get_param(name: str, default: str = "") -> str:
    """Notebook widget / job parameter if set, else environment variable."""
    try:
        value = dbutils.widgets.get(name)  # noqa: F821 — Databricks notebook global
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name) or default


SYSTEM_PROMPT_NAME = get_param("SYSTEM_PROMPT_NAME")
if len(SYSTEM_PROMPT_NAME.split(".")) != 3:
    raise ValueError(
        "SYSTEM_PROMPT_NAME is required: the prompt's Unity Catalog name, "
        f"<catalog>.<schema>.default_system_prompt (got '{SYSTEM_PROMPT_NAME}')."
    )

# COMMAND ----------

import register

# register.py exits through SystemExit on bad arguments; turn that into an error
# so the task fails.
try:
    register.main(["--name", SYSTEM_PROMPT_NAME])
except SystemExit as e:
    if e.code:
        raise RuntimeError(f"prompts/register.py failed ({e.code}); see the output above.") from None
