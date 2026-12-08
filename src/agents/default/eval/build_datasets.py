"""Build the MLflow evaluation datasets from the FinanceBench questions file.

    uv run python eval/build_datasets.py          # from src/agents/default

Creates or updates two evaluation datasets in the project schema
($CATALOG.$SCHEMA) and attaches them to the eval experiment, where they appear
on the Datasets tab:

    finance_research_full    every question in the file
    finance_research_sample  10 of them (a fixed random draw), for quick runs

The source is FinanceBench's ``financebench_open_source.jsonl`` (150 questions).
The ``financebench_setup`` job downloads it into the filings volume
(``<filings volume>/_financebench/``) and then runs this script as its
``build_eval_datasets`` task, so a bootstrapped environment already has both
datasets. Run it by hand to rebuild them, or with ``--source`` to build from
another copy of the file.

Run it once per environment, and again if the questions file changes. Re-running
is safe: only new or changed records are written and nothing is deleted, so
records added in the UI are kept. A record whose expectations differ from the
file is reset to the file.

Needs Databricks auth and CREATE TABLE on the schema. Off Databricks, a
``/Volumes/...`` source is read through the Files API, so it also needs READ
VOLUME on the filings volume.
"""

import argparse
import json
import os
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
AGENT_DIR = EVAL_DIR.parent
sys.path.insert(0, str(EVAL_DIR))

from dotenv import load_dotenv

load_dotenv(AGENT_DIR / ".env", override=False)

from financebench import (
    FULL_DATASET,
    SAMPLE_DATASET,
    SAMPLE_SIZE,
    dataset_name,
    dataset_records,
    filings_path,
    questions_source,
    sample_records,
    to_eval_records,
)
from utils import retry_keychain_token_lookups

DEFAULT_EXPERIMENT = "/Shared/sec_research_agent_default_eval"


def read_source_text(source: str) -> str:
    """Contents of the questions file.

    A `/Volumes/...` path is read from the filesystem where volumes are mounted
    (Databricks compute) and through the Files API elsewhere (a laptop, CI). Any
    other path is a local file.
    """
    source = source.removeprefix("dbfs:")
    path = Path(source)
    if source.startswith("/Volumes/") and not path.exists():
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.errors import NotFound

        try:
            return WorkspaceClient().files.download(source).contents.read().decode("utf-8")
        except NotFound:
            raise FileNotFoundError(source) from None
    return path.read_text(encoding="utf-8")


def read_questions(source: str) -> list[dict]:
    """Rows of a FinanceBench questions file (JSON Lines), checked for the fields used here."""
    rows = [json.loads(line) for line in read_source_text(source).splitlines() if line.strip()]
    incomplete = [i for i, row in enumerate(rows, 1) if not (row.get("question") and row.get("answer"))]
    if incomplete:
        raise ValueError(
            f"{source}: {len(incomplete)} rows have no question or no answer (first: line {incomplete[0]}). "
            "Expected FinanceBench's financebench_open_source.jsonl."
        )
    return rows


def record_key(record: dict) -> str:
    """A dataset holds one record per distinct `inputs`."""
    return json.dumps(record["inputs"], sort_keys=True)


def expectations_key(record: dict) -> str:
    """Expectations as comparable text."""
    return json.dumps(record["expectations"], sort_keys=True)


def plan_sync(existing: list[dict], target: list[dict]) -> dict:
    """What to write so the dataset holds every target record.

    Returns the target records that are missing ("new") or stored with different
    expectations ("changed"), and how many stored records aren't in the target
    ("extra"; those are left alone).
    """
    stored = {record_key(r): expectations_key(r) for r in existing}
    plan = {"new": [], "changed": [], "extra": len(stored.keys() - {record_key(r) for r in target})}
    for record in target:
        key = record_key(record)
        if key not in stored:
            plan["new"].append(record)
        elif stored[key] != expectations_key(record):
            plan["changed"].append(record)
    return plan


def sync_dataset(name: str, target: list[dict], experiment_id: str) -> str:
    """Create the dataset if needed and write the target records into it. Returns a summary line."""
    import mlflow.genai.datasets
    from databricks.sdk.errors import NotFound

    try:
        dataset, state = mlflow.genai.datasets.get_dataset(name=name), "updated"
    except NotFound:  # no such table yet
        dataset, state = mlflow.genai.datasets.create_dataset(name=name, experiment_id=experiment_id), "created"

    plan = plan_sync(dataset_records(dataset), target)
    if plan["new"] or plan["changed"]:
        dataset = dataset.merge_records(plan["new"] + plan["changed"])
        # Read back: the dataset must now hold the target records exactly as given.
        remaining = plan_sync(dataset_records(dataset), target)
        if remaining["new"] or remaining["changed"]:
            raise RuntimeError(
                f"{name}: {len(remaining['new'])} records are missing and {len(remaining['changed'])} "
                "differ from the questions file after the write."
            )
    elif state == "updated":
        state = "up to date"

    total = len(target) + plan["extra"]
    summary = f"{name}: {state}, {total} records ({len(plan['new'])} added, {len(plan['changed'])} changed)"
    if plan["extra"]:
        summary += f"\n  NOTE: {plan['extra']} of them are not in this build's selection and were left in place."
    return summary


def main(argv: list[str] | None = None) -> int:
    """Build both datasets. `argv` defaults to the command line; a notebook passes a list."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source",
        help="questions file (JSON Lines): a /Volumes/... path or a local file "
        "(default: <filings path>/_financebench/financebench_open_source.jsonl)",
    )
    parser.add_argument("--catalog", help="catalog of the project schema (default: $CATALOG)")
    parser.add_argument("--schema", help="project schema, where the datasets are created (default: $SCHEMA)")
    parser.add_argument("--experiment", help=f"experiment to attach the datasets to (default: $EVAL_EXPERIMENT_NAME, else {DEFAULT_EXPERIMENT})")
    parser.add_argument(
        "--filings-path",
        help="/Volumes/... path of the filings volume, used for the expected doc_uri of each evidence item "
        "(default: $SEC_FILINGS_VOLUME, else <CATALOG>.<SCHEMA>.sec_filings)",
    )
    args = parser.parse_args(argv)

    # Dataset names and the default paths below resolve in $CATALOG.$SCHEMA.
    if args.catalog:
        os.environ["CATALOG"] = args.catalog
    if args.schema:
        os.environ["SCHEMA"] = args.schema
    try:
        filings = (args.filings_path or filings_path()).rstrip("/")
        targets = [dataset_name(FULL_DATASET), dataset_name(SAMPLE_DATASET)]
    except ValueError as e:
        parser.error(str(e))
    source = args.source or questions_source(filings)

    retry_keychain_token_lookups()

    try:
        rows = read_questions(source)
    except FileNotFoundError:
        print(
            f"Questions file not found: {source}\n"
            "The financebench_setup job's download task puts it there (databricks bundle run "
            "financebench_setup), or pass --source with another copy of financebench_open_source.jsonl.",
            file=sys.stderr,
        )
        return 1

    records = to_eval_records(rows, filings)
    duplicates = len(records) - len({record_key(r) for r in records})
    if duplicates:
        print(
            f"{source} has {duplicates} rows that repeat another row's question. An evaluation "
            "dataset holds one record per question; deduplicate the file first.",
            file=sys.stderr,
        )
        return 1
    print(f"Read {len(records)} questions from {source}")

    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "databricks")
    experiment = mlflow.set_experiment(args.experiment or os.environ.get("EVAL_EXPERIMENT_NAME") or DEFAULT_EXPERIMENT)

    for name, target in zip(targets, (records, sample_records(records, SAMPLE_SIZE))):
        print(sync_dataset(name, target, experiment.experiment_id))
    print(f"Attached to experiment {experiment.name} (Datasets tab).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
