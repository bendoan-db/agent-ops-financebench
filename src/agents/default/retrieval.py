"""Retrieval over the SEC filings Vector Search index.

Two pieces:

- ``FilingsCatalog`` — the filings in the corpus, parsed from their file names.
  Used to turn "3M, FY2018" into an exact ``file_name`` filter. Vector Search
  filters only match exact values, and the corpus naming is irregular
  (``JOHNSON_JOHNSON``, ``PG_E``, ``Pfizer``, ``ACTIVSIONBLIZZARD``), so the
  model can't be expected to guess file names.
- ``search_filings()`` — a hybrid (keyword + vector) query against the index,
  traced as a RETRIEVER span so MLflow retrieval scorers (groundedness,
  sufficiency) and the trace UI can see exactly what was retrieved.

Scoping matters for this corpus: 10-Ks repeat near-identical language every
year, so an unscoped "3M FY2018 capex" search returns chunks from the 2015,
2020 and 2021 filings alongside 2018.

Configuration (env vars). The corpus lives in the project schema, where the
``financebench_setup`` job builds it, so both default to objects in
``<CATALOG>.<SCHEMA>``:

- ``VECTOR_SEARCH_INDEX``  — fully qualified index name
  (default ``<CATALOG>.<SCHEMA>.sec_filings_chunks_index``)
- ``SEC_FILINGS_VOLUME``   — UC volume holding the source PDFs (``catalog.schema.volume``
  or ``/Volumes/...`` path); its listing is the filings catalog
  (default ``<CATALOG>.<SCHEMA>.sec_filings``)
- ``CATALOG``, ``SCHEMA``  — the project schema, used for the defaults above

There is no built-in corpus: with neither the specific variable nor ``CATALOG`` and
``SCHEMA`` set, the lookup raises ``RetrievalConfigError``.
"""

from __future__ import annotations

import difflib
import functools
import json
import logging
import os
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow.entities import Document, SpanType

logger = logging.getLogger(__name__)

# Names in the project schema (<CATALOG>.<SCHEMA>), created by the financebench_setup job.
INDEX_NAME = "sec_filings_chunks_index"
FILINGS_VOLUME_NAME = "sec_filings"

# Index columns. `chunk_to_embed` (header + content) drives the embedding;
# `chunk_to_retrieve` is the clean passage text handed to the LLM.
TEXT_COLUMN = "chunk_to_retrieve"
RETURN_COLUMNS = ["chunk_id", "file_name", "source_uri", TEXT_COLUMN]

MAX_RESULTS = 20
CATALOG_TTL_SECONDS = 3600


class RetrievalConfigError(RuntimeError):
    """The retrieval corpus isn't configured (see the module docstring)."""


def _in_project_schema(name: str, variable: str) -> str:
    """`<CATALOG>.<SCHEMA>.<name>`, the default for `variable` when it isn't set."""
    catalog, schema = os.environ.get("CATALOG"), os.environ.get("SCHEMA")
    if not (catalog and schema):
        raise RetrievalConfigError(
            f"Retrieval isn't configured: set {variable}, or set CATALOG and SCHEMA so it "
            f"defaults to <CATALOG>.<SCHEMA>.{name} (see .env.example)."
        )
    return f"{catalog}.{schema}.{name}"


def vector_search_index() -> str:
    return os.environ.get("VECTOR_SEARCH_INDEX") or _in_project_schema(INDEX_NAME, "VECTOR_SEARCH_INDEX")


def filings_volume_path() -> str:
    volume = os.environ.get("SEC_FILINGS_VOLUME") or _in_project_schema(FILINGS_VOLUME_NAME, "SEC_FILINGS_VOLUME")
    return volume if volume.startswith("/Volumes/") else "/Volumes/" + volume.replace(".", "/")


@functools.lru_cache(maxsize=1)
def _workspace_client() -> WorkspaceClient:
    # Default auth chain: CLI profile locally, app service principal in Apps,
    # host + token in CI.
    return WorkspaceClient()


# --- Filings catalog --------------------------------------------------------


def normalize(text: str) -> str:
    """Uppercase alphanumerics only: 'Johnson & Johnson' -> 'JOHNSONJOHNSON'."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def normalize_filing_type(text: str) -> str:
    t = normalize(text)
    if "10K" in t:
        return "10-K"
    if "10Q" in t:
        return "10-Q"
    if "8K" in t:
        return "8-K"
    if "EARNINGS" in t:
        return "EARNINGS"
    if "ANNUALREPORT" in t:
        return "ANNUAL REPORT"
    return "OTHER"


@dataclass(frozen=True)
class Filing:
    file_name: str
    company: str  # as written in the file name, e.g. "JOHNSON_JOHNSON"
    year: int | None  # fiscal year label: the FY2018 10-K is "<CO>_2018_10K.pdf"
    period: str | None  # "Q2" for quarterly documents
    filing_type: str

    @property
    def company_key(self) -> str:
        return normalize(self.company)

    def describe(self) -> str:
        when = f"FY{self.year}" if self.year else "undated"
        if self.period:
            when += f" {self.period}"
        return f"{self.file_name} ({self.filing_type}, {when})"


# <COMPANY>_<YYYY>[Q<n>]<rest>.pdf, e.g. 3M_2023Q2_10Q.pdf, PG_E_2022_10K.pdf
_FILING_RE = re.compile(r"^(?P<company>.+?)_(?P<year>\d{4})(?P<period>Q[1-4])?(?P<rest>.*)\.pdf$", re.IGNORECASE)


def parse_filing(file_name: str) -> Filing:
    m = _FILING_RE.match(file_name)
    if m:
        return Filing(
            file_name=file_name,
            company=m["company"],
            year=int(m["year"]),
            period=m["period"].upper() if m["period"] else None,
            filing_type=normalize_filing_type(m["rest"]),
        )
    # No _YYYY segment, e.g. MCDONALDS_8K_dated-2023-01-06.pdf
    stem = file_name.rsplit(".", 1)[0]
    company = stem.split("_", 1)[0]
    year = re.search(r"\d{4}", stem)
    return Filing(
        file_name=file_name,
        company=company,
        year=int(year.group()) if year else None,
        period=None,
        filing_type=normalize_filing_type(stem[len(company):]),
    )


# Corporate suffixes the model tends to include ("3M Company", "AES Corporation").
_SUFFIX_RE = re.compile(
    r"\b(THE|INC|INCORPORATED|CORP|CORPORATION|COMPANY|CO|HOLDINGS|GROUP|PLC|LTD|LLC)\b\.?", re.IGNORECASE
)


class FilingsCatalog:
    def __init__(self, file_names: list[str]):
        self.filings = [parse_filing(f) for f in sorted(file_names)]
        self.by_company: dict[str, list[Filing]] = defaultdict(list)
        for f in self.filings:
            self.by_company[f.company_key].append(f)

    def match_companies(self, company: str) -> list[str]:
        """Company keys matching a free-text company name.

        Exact match, then substring either way ('JPMorgan Chase' -> JPMORGAN,
        'American Water' -> AMERICANWATERWORKS), plus close spellings so name
        typos in the corpus (ACTIVSIONBLIZZARD) are still found.
        """
        q = normalize(_SUFFIX_RE.sub(" ", company)) or normalize(company)
        if not q:
            return []
        keys = list(self.by_company)
        matches = {k for k in keys if k == q}
        matches |= {k for k in keys if len(q) >= 2 and (q in k or k in q)}
        matches |= {k for k in keys if difflib.SequenceMatcher(None, q, k).ratio() >= 0.85}
        return sorted(matches)

    def select(
        self,
        company: str | None = None,
        fiscal_years: list[int] | None = None,
        filing_types: list[str] | None = None,
    ) -> tuple[list[Filing], str | None]:
        """Filings matching the scope, or ([], message explaining what exists)."""
        candidates = self.filings
        if company:
            keys = self.match_companies(company)
            if not keys:
                return [], (
                    f"No filings found for company '{company}'. Companies in the corpus: "
                    f"{', '.join(self.company_names())}. Retry with one of these names."
                )
            candidates = [f for k in keys for f in self.by_company[k]]

        scoped = candidates
        if fiscal_years:
            years = {int(y) for y in fiscal_years}
            scoped = [f for f in scoped if f.year in years]
        if filing_types:
            types = {normalize_filing_type(t) for t in filing_types}
            scoped = [f for f in scoped if f.filing_type in types]

        if not scoped:
            who = f" for '{company}'" if company else ""
            available = candidates if company else []
            msg = f"No filings{who} match fiscal_years={fiscal_years} filing_types={filing_types}."
            if available:
                msg += " Available filings: " + "; ".join(f.describe() for f in available)
            return [], msg
        return scoped, None

    def company_names(self) -> list[str]:
        return sorted({fs[0].company for fs in self.by_company.values()})

    def summary(self) -> str:
        lines = []
        for key in sorted(self.by_company):
            fs = self.by_company[key]
            years = sorted({f.year for f in fs if f.year})
            span = f"FY{years[0]}-FY{years[-1]}" if years else "undated"
            types = ", ".join(sorted({f.filing_type for f in fs}))
            lines.append(f"- {fs[0].company}: {len(fs)} filings, {span} ({types})")
        return "\n".join(lines)


_catalog: FilingsCatalog | None = None
_catalog_loaded_at = 0.0
_catalog_lock = threading.Lock()


def get_filings_catalog() -> FilingsCatalog:
    """Catalog of filings from the source-PDF volume listing, cached for an hour.

    The listing can include PDFs that failed parsing and have no indexed
    chunks; search_sec_filings reports those as "no indexed passages".
    """
    global _catalog, _catalog_loaded_at
    with _catalog_lock:
        if _catalog is None or time.monotonic() - _catalog_loaded_at > CATALOG_TTL_SECONDS:
            path = filings_volume_path()
            entries = _workspace_client().files.list_directory_contents(path)
            names = [e.name for e in entries if not e.is_directory and e.name.lower().endswith(".pdf")]
            _catalog = FilingsCatalog(names)
            _catalog_loaded_at = time.monotonic()
            logger.info("Loaded filings catalog: %d filings from %s", len(names), path)
        return _catalog


# --- Vector Search ------------------------------------------------------------


@mlflow.trace(name="sec_filings_vector_search", span_type=SpanType.RETRIEVER)
def search_filings(query: str, file_names: list[str] | None = None, num_results: int = 8) -> list[Document]:
    """Hybrid search over the filings index, optionally restricted to exact file names."""
    kwargs = {
        "index_name": vector_search_index(),
        "columns": RETURN_COLUMNS,
        "query_text": query,
        "query_type": "HYBRID",
        "num_results": max(1, min(int(num_results), MAX_RESULTS)),
    }
    if file_names:
        kwargs["filters_json"] = json.dumps({"file_name": sorted(set(file_names))})

    response = _workspace_client().vector_search_indexes.query_index(**kwargs)
    columns = [c.name for c in response.manifest.columns]
    rows = (response.result.data_array if response.result else None) or []

    docs = []
    for row in rows:
        rec = dict(zip(columns, row))
        docs.append(
            Document(
                page_content=rec.get(TEXT_COLUMN) or "",
                metadata={
                    "doc_uri": (rec.get("source_uri") or "").removeprefix("dbfs:"),
                    "file_name": rec.get("file_name"),
                    "chunk_id": rec.get("chunk_id"),
                    "score": rec.get("score"),
                },
                id=rec.get("chunk_id"),
            )
        )
    return docs
