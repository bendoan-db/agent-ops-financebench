# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup: Vector Search index
# MAGIC
# MAGIC Third task of the `financebench_setup` job. Makes sure the agent has an index to
# MAGIC search, built from `<catalog>.<schema>.sec_filings_chunks` (written by
# MAGIC `parse_and_chunk`):
# MAGIC
# MAGIC 1. Creates the Vector Search endpoint if it doesn't exist and waits until it is online.
# MAGIC 2. Creates the Delta Sync index if it doesn't exist; otherwise triggers a sync so
# MAGIC    new or changed chunks are picked up.
# MAGIC 3. Waits until the index is ready and holds every chunk, then runs one hybrid
# MAGIC    query against it as a smoke test.
# MAGIC
# MAGIC The index embeds `chunk_to_embed` with the configured embedding endpoint (managed
# MAGIC embeddings) and returns `chunk_to_retrieve` to the agent. The endpoint is of type
# MAGIC STANDARD because the agent (`retrieval.py`) filters by file name with
# MAGIC dictionary-form `filters_json`, which storage-optimized endpoints don't accept.
# MAGIC
# MAGIC Safe to re-run: nothing is recreated, and a sync with no changes is a no-op.
# MAGIC
# MAGIC | Parameter | Default | Purpose |
# MAGIC |---|---|---|
# MAGIC | `CATALOG`, `SCHEMA` | from the bundle | Project schema |
# MAGIC | `VECTOR_SEARCH_ENDPOINT` | `sec-research-agent-vs` | Endpoint that serves the index (created if missing) |
# MAGIC | `VECTOR_SEARCH_INDEX` | `<catalog>.<schema>.sec_filings_chunks_index` | Index name |
# MAGIC | `VECTOR_SEARCH_EMBEDDING_ENDPOINT` | `databricks-qwen3-embedding-0-6b` | Model Serving endpoint that embeds chunks and queries |

# COMMAND ----------

# MAGIC %pip install -qqq -U databricks-sdk
# MAGIC %restart_python

# COMMAND ----------

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
sys.path.insert(0, str(HERE))

import corpus
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import DatabricksError, NotFound
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest,
    EmbeddingSourceColumn,
    EndpointType,
    PipelineType,
    VectorIndexType,
)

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


CATALOG = get_param("CATALOG")
SCHEMA = get_param("SCHEMA")
ENDPOINT = get_param("VECTOR_SEARCH_ENDPOINT", "sec-research-agent-vs")
INDEX = get_param("VECTOR_SEARCH_INDEX") or f"{CATALOG}.{SCHEMA}.sec_filings_chunks_index"
EMBEDDING_ENDPOINT = get_param("VECTOR_SEARCH_EMBEDDING_ENDPOINT", "databricks-qwen3-embedding-0-6b")
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.sec_filings_chunks"

PRIMARY_KEY = "chunk_id"
EMBEDDING_SOURCE = "chunk_to_embed"
# What the agent asks for (RETURN_COLUMNS in retrieval.py), plus the embedding source.
SYNC_COLUMNS = ["chunk_id", "file_name", "source_uri", "chunk_to_retrieve", "chunk_to_embed"]
QUERY_COLUMNS = ["chunk_id", "file_name", "source_uri", "chunk_to_retrieve"]

ENDPOINT_WAIT_MINUTES = 60
INDEX_WAIT_MINUTES = 100
POLL_SECONDS = 30

w = WorkspaceClient()

chunk_rows = spark.sql(f"SELECT count(*) FROM {corpus.sql_name(CHUNKS_TABLE)}").first()[0]
print(f"Endpoint:     {ENDPOINT}")
print(f"Index:        {INDEX}")
print(f"Source table: {CHUNKS_TABLE} ({chunk_rows} chunks)")
print(f"Embeddings:   {EMBEDDING_ENDPOINT}")
if chunk_rows == 0:
    raise RuntimeError(f"{CHUNKS_TABLE} is empty. Run the parse_and_chunk task first.")


def label(value) -> str:
    """Enum or string as an upper-case string ('' for None)."""
    return str(getattr(value, "value", value) or "").upper()


def is_missing(error: Exception) -> bool:
    text = str(error).lower()
    return isinstance(error, NotFound) or "does not exist" in text or "not found" in text


def get_or_none(fetch, name: str):
    try:
        return fetch(name)
    except DatabricksError as e:
        if is_missing(e):
            return None
        raise


# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Endpoint

# COMMAND ----------

endpoint = get_or_none(w.vector_search_endpoints.get_endpoint, ENDPOINT)
if endpoint is None:
    print(f"Creating Vector Search endpoint {ENDPOINT} (STANDARD). This usually takes 10 to 20 minutes.")
    try:
        w.vector_search_endpoints.create_endpoint(name=ENDPOINT, endpoint_type=EndpointType.STANDARD)
    except DatabricksError as e:
        if "already exists" not in str(e).lower():
            raise
elif label(endpoint.endpoint_type) != "STANDARD":
    raise RuntimeError(
        f"Vector Search endpoint {ENDPOINT} is of type {label(endpoint.endpoint_type)}. The agent filters searches "
        "with dictionary-form filters_json, which needs a STANDARD endpoint. Point VECTOR_SEARCH_ENDPOINT "
        "(bundle variable vector_search_endpoint) at a STANDARD endpoint, or at a name that doesn't exist yet."
    )

deadline = time.time() + ENDPOINT_WAIT_MINUTES * 60
last_state = None
while True:
    endpoint = get_or_none(w.vector_search_endpoints.get_endpoint, ENDPOINT)
    status = endpoint.endpoint_status if endpoint else None
    state = label(status.state if status else None)
    if state != last_state:
        print(f"  endpoint state: {state or 'unknown'} {(status.message or '') if status else ''}".rstrip())
        last_state = state
    if state == "ONLINE":
        break
    if time.time() > deadline:
        raise RuntimeError(
            f"Vector Search endpoint {ENDPOINT} is not online after {ENDPOINT_WAIT_MINUTES} minutes "
            f"(state: {state or 'unknown'}). Re-run this task once it is; nothing needs to be redone."
        )
    time.sleep(POLL_SECONDS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Index

# COMMAND ----------

index = get_or_none(w.vector_search_indexes.get_index, INDEX)
if index is None:
    print(f"Creating Delta Sync index {INDEX} on {ENDPOINT}.")
    w.vector_search_indexes.create_index(
        name=INDEX,
        endpoint_name=ENDPOINT,
        primary_key=PRIMARY_KEY,
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=CHUNKS_TABLE,
            pipeline_type=PipelineType.TRIGGERED,
            embedding_source_columns=[
                EmbeddingSourceColumn(name=EMBEDDING_SOURCE, embedding_model_endpoint_name=EMBEDDING_ENDPOINT)
            ],
            columns_to_sync=SYNC_COLUMNS,
        ),
    )
else:
    spec = index.delta_sync_index_spec
    sources = (spec.embedding_source_columns if spec else None) or []
    existing_embedding = sources[0].embedding_model_endpoint_name if sources else None
    if index.endpoint_name != ENDPOINT:
        print(f"WARNING: the index is served by endpoint {index.endpoint_name}, not {ENDPOINT}. Using it as it is.")
    if spec is None or spec.source_table != CHUNKS_TABLE:
        print(
            f"WARNING: the index reads {spec.source_table if spec else 'no Delta table'}, not {CHUNKS_TABLE}. "
            "It will not pick up the chunks written by this job. Delete the index and re-run this task to rebuild it."
        )
    if existing_embedding and existing_embedding != EMBEDDING_ENDPOINT:
        print(
            f"WARNING: the index embeds with {existing_embedding}, not {EMBEDDING_ENDPOINT}. An index keeps the "
            "embedding endpoint it was created with; delete it and re-run this task to change it."
        )
    try:
        w.vector_search_indexes.sync_index(INDEX)
        print(f"Index {INDEX} exists; sync triggered.")
        time.sleep(POLL_SECONDS)  # give the status time to show the new sync
    except DatabricksError as e:
        print(f"Index {INDEX} exists; a sync was not triggered ({str(e)[:200]}). It is probably still syncing; waiting.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Wait until every chunk is indexed

# COMMAND ----------


def index_status() -> dict:
    """Status from the REST API, which includes detailed_state on every SDK version."""
    try:
        return (w.api_client.do("GET", f"/api/2.0/vector-search/indexes/{INDEX}") or {}).get("status") or {}
    except DatabricksError as e:
        if is_missing(e):
            return {}
        raise


deadline = time.time() + INDEX_WAIT_MINUTES * 60
last_seen, last_change, last_print, failed_polls = None, time.time(), 0.0, 0
while True:
    status = index_status()
    ready = bool(status.get("ready"))
    indexed = int(status.get("indexed_row_count") or 0)
    detailed = label(status.get("detailed_state"))
    seen = (ready, indexed, detailed)
    changed = seen != last_seen
    if changed:
        last_seen, last_change = seen, time.time()
    if changed or time.time() - last_print >= 300:
        print(
            f"  ready={ready} indexed={indexed}/{chunk_rows} state={detailed or 'n/a'} "
            f"{(status.get('message') or '')[:160]}".rstrip()
        )
        last_print = time.time()

    # A failed state right after a sync was triggered can be left over from before it; require it to persist.
    failed_polls = failed_polls + 1 if "FAILED" in detailed else 0
    if failed_polls >= 4:
        raise RuntimeError(
            f"Index {INDEX} is in state {detailed}: {status.get('message')}. Check the index's pipeline in the "
            "Catalog Explorer, then re-run this task."
        )

    updating = bool(detailed) and "NO_PENDING_UPDATE" not in detailed and detailed != "ONLINE"
    if ready and not updating:
        if indexed == chunk_rows:
            break
        # Ready and idle, but the count differs from the table: don't wait forever on a count that won't move.
        if time.time() - last_change >= (10 if detailed else 20) * 60:
            print(
                f"WARNING: the index is ready with {indexed} rows but {CHUNKS_TABLE} has {chunk_rows}. "
                "Continuing; compare the two if searches miss filings."
            )
            break
    if time.time() > deadline:
        raise RuntimeError(
            f"Index {INDEX} was not ready with all {chunk_rows} chunks after {INDEX_WAIT_MINUTES} minutes "
            f"(ready={ready}, indexed={indexed}, state={detailed or 'n/a'}). The sync continues in the background; "
            "re-run this task to wait for it again."
        )
    time.sleep(POLL_SECONDS)

print(f"Index {INDEX} is ready: {indexed} rows.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Smoke query

# COMMAND ----------

QUERY = "consolidated statement of cash flows purchases of property, plant and equipment"
rows, columns, error = [], [], None
for attempt in range(1, 7):
    try:
        response = w.vector_search_indexes.query_index(
            index_name=INDEX,
            columns=QUERY_COLUMNS,
            query_text=QUERY,
            query_type="HYBRID",
            num_results=3,
        )
        columns = [column.name for column in response.manifest.columns]
        rows = (response.result.data_array if response.result else None) or []
        error = None
        if rows:
            break
    except DatabricksError as e:
        error = e
    time.sleep(20)

if error is not None:
    raise RuntimeError(f"The index is ready but a hybrid query against it failed: {error}")
if not rows:
    raise RuntimeError(f"The index is ready but a hybrid query for '{QUERY}' returned nothing.")

top = dict(zip(columns, rows[0]))
print(f"Hybrid query: '{QUERY}'")
print(f"Top hit: {top.get('file_name')} (chunk {top.get('chunk_id')}), {len(rows)} results returned")
print("Next task: grant_app_access")
