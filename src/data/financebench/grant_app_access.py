# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup: grant the app access
# MAGIC
# MAGIC Last task of the `financebench_setup` job. Gives the agent app's service principal
# MAGIC what it needs in Unity Catalog to answer questions:
# MAGIC
# MAGIC | Privilege | On | Why |
# MAGIC |---|---|---|
# MAGIC | `USE CATALOG` | the catalog | Reach anything below it |
# MAGIC | `USE SCHEMA`, `EXECUTE` | the project schema | Load the system prompt from the MLflow Prompt Registry |
# MAGIC | `READ VOLUME` | the `sec_filings` volume | List the filings (the agent's filings catalog) |
# MAGIC | `SELECT` | the Vector Search index | Search the filings |
# MAGIC
# MAGIC These are granted here rather than in the bundle because they depend on things the
# MAGIC bundle doesn't create in one step: the index is built by this job, and the service
# MAGIC principal exists only once the app is deployed.
# MAGIC
# MAGIC If the app isn't deployed yet, the task succeeds without granting anything. Run it
# MAGIC again after deploying the app:
# MAGIC
# MAGIC ```
# MAGIC databricks bundle run financebench_setup --only grant_app_access
# MAGIC ```
# MAGIC
# MAGIC Safe to re-run: granting a privilege twice changes nothing.
# MAGIC
# MAGIC | Parameter | Default | Purpose |
# MAGIC |---|---|---|
# MAGIC | `APP_NAME` | from the bundle | Databricks App whose service principal gets the grants |
# MAGIC | `CATALOG`, `SCHEMA` | from the bundle | Project schema |
# MAGIC | `SEC_FILINGS_VOLUME` | `<catalog>.<schema>.sec_filings` | Volume with the filing PDFs |
# MAGIC | `VECTOR_SEARCH_INDEX` | `<catalog>.<schema>.sec_filings_chunks_index` | Index the agent searches |

# COMMAND ----------

# MAGIC %pip install -qqq -U databricks-sdk
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
sys.path.insert(0, str(HERE))

import corpus
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, NotFound

spark = globals()["spark"]  # the notebook's SparkSession (a Databricks notebook global)


def get_param(name: str, default: str = "") -> str:
    """Notebook widget / job parameter if set, else environment variable."""
    try:
        value = dbutils.widgets.get(name)  # noqa: F821 — Databricks notebook global
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name) or default


APP_NAME = get_param("APP_NAME")
CATALOG = get_param("CATALOG")
SCHEMA = get_param("SCHEMA")
VOLUME = get_param("SEC_FILINGS_VOLUME") or f"{CATALOG}.{SCHEMA}.sec_filings"
INDEX = get_param("VECTOR_SEARCH_INDEX") or f"{CATALOG}.{SCHEMA}.sec_filings_chunks_index"
RERUN = "databricks bundle run financebench_setup --only grant_app_access"

w = WorkspaceClient()


def find_app(name: str):
    if not name:
        return None
    try:
        return w.apps.get(name)
    except DatabricksError as e:
        text = str(e).lower()
        if isinstance(e, NotFound) or "does not exist" in text or "not found" in text:
            return None
        raise


app = find_app(APP_NAME)
principal = getattr(app, "service_principal_client_id", None) if app else None

# COMMAND ----------

# MAGIC %md
# MAGIC ## Grants

# COMMAND ----------


def grant_index_select(principal: str) -> None:
    """SELECT on the index: SQL first, then the Unity Catalog permissions API."""
    try:
        spark.sql(f"GRANT SELECT ON TABLE {corpus.sql_name(INDEX)} TO `{principal}`")
    except Exception as sql_error:
        try:
            w.api_client.do(
                "PATCH",
                f"/api/2.1/unity-catalog/permissions/table/{INDEX}",
                body={"changes": [{"principal": principal, "add": ["SELECT"]}]},
            )
        except Exception as api_error:
            raise RuntimeError(f"{sql_error}; permissions API: {api_error}") from api_error


if principal is None:
    reason = (
        "APP_NAME is not set"
        if not APP_NAME
        else f"app '{APP_NAME}' has no service principal yet"
        if app
        else f"app '{APP_NAME}' is not deployed in this workspace"
    )
    print(f"Nothing granted: {reason}.")
    print("Deploy the app (`databricks bundle deploy`), then run this task again:")
    print(f"  {RERUN}")
else:
    schema_name = corpus.sql_name(f"{CATALOG}.{SCHEMA}")
    granted, failed = [], []

    # Best effort: only a catalog owner or someone with MANAGE on it can grant this.
    try:
        spark.sql(f"GRANT USE CATALOG ON CATALOG {corpus.sql_name(CATALOG)} TO `{principal}`")
        granted.append(f"USE CATALOG on catalog {CATALOG}")
    except Exception as e:
        print(
            f"Could not grant USE CATALOG on {CATALOG} ({type(e).__name__}). Unless the app's service principal "
            "already has it (for example through a group), ask a catalog admin to run:\n"
            f"  GRANT USE CATALOG ON CATALOG {corpus.sql_name(CATALOG)} TO `{principal}`;"
        )

    required = [
        (f"USE SCHEMA, EXECUTE on schema {CATALOG}.{SCHEMA}",
         lambda: spark.sql(f"GRANT USE SCHEMA, EXECUTE ON SCHEMA {schema_name} TO `{principal}`")),
        (f"READ VOLUME on volume {VOLUME}",
         lambda: spark.sql(f"GRANT READ VOLUME ON VOLUME {corpus.sql_name(VOLUME)} TO `{principal}`")),
        (f"SELECT on index {INDEX}", lambda: grant_index_select(principal)),
    ]
    for description, grant in required:
        try:
            grant()
            granted.append(description)
        except Exception as e:
            failed.append(f"{description}: {type(e).__name__}: {str(e)[:300]}")

    print(f"App {APP_NAME}, service principal {principal}:")
    for description in granted:
        print(f"  granted {description}")
    if failed:
        raise RuntimeError(
            "Some grants failed, so the app cannot use the filings yet:\n  "
            + "\n  ".join(failed)
            + f"\nFix the cause (the index is created by the create_index task) and run: {RERUN}"
        )
