"""FinanceBench evaluation data and scorers for the default agent.

The agent is evaluated on MLflow evaluation datasets (Unity Catalog tables that
show up on the eval experiment's Datasets tab). eval/build_datasets.py builds
two of them from the FinanceBench questions file:

    finance_research_full    every question; the dataset that gates deployment
    finance_research_sample  10 of those questions, for quick runs

The questions file is ``data/financebench_open_source.jsonl`` from the
FinanceBench repository (github.com/patronus-ai/financebench). The
``financebench_setup`` job copies it next to the filings, into the filings
volume: ``<filings volume>/_financebench/financebench_open_source.jsonl``. It is
JSON Lines, one question per line; the fields used here are:

    question   STRING  -- the question
    answer     STRING  -- ground-truth answer
    doc_name   STRING  -- the filing the question is about, e.g. "3M_2018_10K"
    evidence   ARRAY   -- {"evidence_text", "doc_name", "evidence_page_num" (zero-indexed), ...}

``to_eval_records`` maps each row to an MLflow 3 GenAI evaluation record:

    {"inputs": {"input": [{"role": "user", "content": <question>}]},
     "expectations": {"expected_response": <answer>,
                      "expected_retrieved_context": [{"content", "doc_uri"}, ...],
                      "expected_filings": ["3M_2018_10K.pdf", ...]}}

``inputs`` mirrors the agent's Responses API request body, so
``predict_fn(input=...)`` sends exactly what the served endpoint receives.
``doc_uri`` is the evidence filing's path in the filings volume, the same value
the agent's retriever reports for passages from that filing. ``expected_filings``
are the evidence filings' file names, for the deterministic
``expected_filing_recall`` scorer.
"""

import os
import random
from collections.abc import Iterable, Mapping

from mlflow.entities import Feedback, SpanType
from mlflow.genai.scorers import scorer

FULL_DATASET = "finance_research_full"
SAMPLE_DATASET = "finance_research_sample"
SAMPLE_SIZE = 10

# Where the financebench_setup job puts the corpus, in the project schema.
FILINGS_VOLUME_NAME = "sec_filings"  # same default as retrieval.py
SOURCE_DIR = "_financebench"  # folder in the filings volume holding the repository's data files
QUESTIONS_FILE = "financebench_open_source.jsonl"


def dataset_name(name: str | None = None) -> str:
    """Full Unity Catalog name of an evaluation dataset (default: the full dataset).

    A bare name such as "finance_research_sample" is looked up in the project
    schema, $CATALOG.$SCHEMA, where build_datasets.py creates the datasets.
    """
    name = name or FULL_DATASET
    parts = name.split(".")
    if len(parts) == 3 and all(parts):
        return name
    catalog, schema = os.environ.get("CATALOG"), os.environ.get("SCHEMA")
    if len(parts) != 1 or not (catalog and schema):
        raise ValueError(
            f"Can't resolve evaluation dataset '{name}'. Pass a full <catalog>.<schema>.<table> name, "
            "or a bare table name with CATALOG and SCHEMA set (see .env.example)."
        )
    return f"{catalog}.{schema}.{name}"


def filings_path() -> str:
    """`/Volumes/...` path of the filings volume.

    SEC_FILINGS_VOLUME (`catalog.schema.volume` or a `/Volumes/...` path) if set,
    else `<CATALOG>.<SCHEMA>.sec_filings`. The same rule as retrieval.py's
    filings_volume_path(), kept here so that building datasets doesn't import
    the agent's runtime modules; tests/test_eval_harness.py checks that the two agree.
    """
    volume = os.environ.get("SEC_FILINGS_VOLUME")
    if not volume:
        catalog, schema = os.environ.get("CATALOG"), os.environ.get("SCHEMA")
        if not (catalog and schema):
            raise ValueError(
                "Can't locate the filings volume. Set SEC_FILINGS_VOLUME, or CATALOG and SCHEMA so it "
                f"defaults to <CATALOG>.<SCHEMA>.{FILINGS_VOLUME_NAME} (see .env.example)."
            )
        volume = f"{catalog}.{schema}.{FILINGS_VOLUME_NAME}"
    path = volume if volume.startswith("/Volumes/") else "/Volumes/" + volume.replace(".", "/")
    return path.rstrip("/")


def questions_source(path: str | None = None) -> str:
    """Path of the FinanceBench questions file in the filings volume (default: filings_path())."""
    return f"{(path or filings_path()).rstrip('/')}/{SOURCE_DIR}/{QUESTIONS_FILE}"


def dataset_records(dataset) -> list[dict]:
    """The records of an MLflow evaluation dataset as {"inputs", "expectations"} dicts."""
    return [
        {"inputs": row["inputs"], "expectations": row.get("expectations") or {}}
        for row in dataset.to_df().to_dict("records")
    ]


def filing_name(doc_name: str) -> str:
    """Corpus file name of a FinanceBench document: "3M_2018_10K" -> "3M_2018_10K.pdf"."""
    return doc_name if doc_name.lower().endswith(".pdf") else f"{doc_name}.pdf"


def to_eval_records(rows: Iterable[Mapping], filings_path: str) -> list[dict]:
    """MLflow evaluation records for rows of the FinanceBench questions file.

    `filings_path` is the `/Volumes/...` path of the filings volume; each
    evidence item's `doc_uri` is its filing's path there.
    """
    root = filings_path.rstrip("/")
    records = []
    for row in rows:
        # Only "content" and "doc_uri": an evaluation dataset stores exactly these
        # two fields per expected-context item and drops any other key (the
        # evidence page number, for one), which would make every record look
        # changed on the next build.
        context = []
        for item in row.get("evidence") or []:
            # The file uses "doc_name"; the repository's README calls it "evidence_doc_name".
            doc_name = item.get("doc_name") or item.get("evidence_doc_name") or row.get("doc_name")
            context.append(
                {
                    "content": item.get("evidence_text") or "",
                    "doc_uri": f"{root}/{filing_name(doc_name)}" if doc_name else "",
                }
            )
        filings = {c["doc_uri"].rsplit("/", 1)[-1] for c in context if c["doc_uri"]}
        if not filings and row.get("doc_name"):  # no evidence listed: fall back to the question's filing
            filings = {filing_name(row["doc_name"])}
        records.append(
            {
                "inputs": {"input": [{"role": "user", "content": row["question"]}]},
                "expectations": {
                    "expected_response": row["answer"],
                    "expected_retrieved_context": context,
                    "expected_filings": sorted(filings),
                },
            }
        )
    return records


def sample_records(records: list[dict], limit: int | None, seed: int = 0) -> list[dict]:
    """Deterministic random subset (stable across runs for the same set of questions)."""
    if not limit or limit >= len(records):
        return records
    ordered = sorted(records, key=lambda r: r["inputs"]["input"][0]["content"])
    return random.Random(seed).sample(ordered, limit)


# --- Scorers ------------------------------------------------------------------


def retrieved_filings(trace) -> set[str]:
    """File names of every passage returned by RETRIEVER spans in the trace."""
    names = set()
    for span in trace.search_spans(span_type=SpanType.RETRIEVER):
        for doc in span.outputs or []:
            metadata = (doc or {}).get("metadata") or {}
            if metadata.get("file_name"):
                names.add(metadata["file_name"])
    return names


@scorer
def expected_filing_recall(trace, expectations) -> Feedback:
    """Fraction of the ground-truth evidence filings the agent retrieved passages from.

    Document-level recall: deterministic, no judge model. FinanceBench's evidence
    text is the annotators' own extract of the PDF page, not the index's chunks,
    so passages can't be matched chunk-for-chunk, but the filing they came from can.
    """
    expected = set((expectations or {}).get("expected_filings") or [])
    if not expected:
        raise ValueError("Record has no expected_filings to score against.")
    retrieved = retrieved_filings(trace)
    hit = expected & retrieved
    return Feedback(
        value=len(hit) / len(expected),
        rationale=(
            f"Expected filings: {sorted(expected)}. Retrieved from: {sorted(retrieved) or 'nothing'}. "
            f"Missing: {sorted(expected - retrieved) or 'none'}."
        ),
    )
