# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup: download
# MAGIC
# MAGIC First task of the `financebench_setup` job (`resources/financebench_setup_job.yml`).
# MAGIC Downloads the FinanceBench questions and filing PDFs from GitHub, at a pinned
# MAGIC commit, into the project's `sec_filings` volume:
# MAGIC
# MAGIC ```
# MAGIC <volume>/<FILING>.pdf                 filing PDFs, at the volume root
# MAGIC <volume>/_financebench/*.jsonl        the 150 questions and the document index
# MAGIC <volume>/_financebench/manifest.json  what was downloaded, from which commit
# MAGIC ```
# MAGIC
# MAGIC Every filing the questions cite is always included. `PDF_LIMIT` tops the corpus up
# MAGIC to that many filings with a fixed random draw from the rest (`0` loads all of them).
# MAGIC Re-running is cheap: filings already in the volume with the recorded size are
# MAGIC skipped, and nothing in the volume is ever deleted.
# MAGIC
# MAGIC | Parameter | Default | Purpose |
# MAGIC |---|---|---|
# MAGIC | `CATALOG`, `SCHEMA` | from the bundle | Project schema |
# MAGIC | `SEC_FILINGS_VOLUME` | `<catalog>.<schema>.sec_filings` | Volume that receives the files |
# MAGIC | `FINANCEBENCH_REPO` | `patronus-ai/financebench` | GitHub repository |
# MAGIC | `FINANCEBENCH_REF` | pinned commit | Commit, tag or branch to download |
# MAGIC | `PDF_LIMIT` | `100` | Number of filings to load; `0` = all |
# MAGIC | `SKIP_DOWNLOAD` | `false` | `true`: download nothing and only check that the files are there. Use it after `scripts/load_financebench_local.py`, when this compute cannot reach GitHub |

# COMMAND ----------

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
sys.path.insert(0, str(HERE))

import corpus


def get_param(name: str, default: str = "") -> str:
    """Notebook widget / job parameter if set, else environment variable."""
    try:
        value = dbutils.widgets.get(name)  # noqa: F821 — Databricks notebook global
        if value:
            return value
    except Exception:
        pass
    return os.environ.get(name) or default


def get_flag(name: str) -> bool:
    return get_param(name, "false").strip().lower() in ("1", "true", "yes")


CATALOG = get_param("CATALOG")
SCHEMA = get_param("SCHEMA")
VOLUME = get_param("SEC_FILINGS_VOLUME") or f"{CATALOG}.{SCHEMA}.sec_filings"
REPO = get_param("FINANCEBENCH_REPO", corpus.DEFAULT_REPO)
REF = get_param("FINANCEBENCH_REF", corpus.DEFAULT_REF)
PDF_LIMIT = corpus.parse_limit(get_param("PDF_LIMIT", str(corpus.DEFAULT_PDF_LIMIT)))
SKIP_DOWNLOAD = get_flag("SKIP_DOWNLOAD")

VOLUME_PATH = corpus.volume_path(VOLUME)
META_PATH = f"{VOLUME_PATH}/{corpus.META_DIR}"

print(f"Volume:  {VOLUME_PATH}")
print(f"Source:  https://github.com/{REPO} @ {REF}")
print(f"Filings: {'all' if not PDF_LIMIT else PDF_LIMIT}" + (" (SKIP_DOWNLOAD: checking only)" if SKIP_DOWNLOAD else ""))

if not os.path.isdir(VOLUME_PATH):
    raise RuntimeError(
        f"Volume {VOLUME} does not exist or is not readable. Deploy the bundle first "
        "(`databricks bundle deploy`): it creates the volume."
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Download (or check) the files

# COMMAND ----------

if SKIP_DOWNLOAD:
    questions_path = f"{META_PATH}/{corpus.QUESTIONS_FILE}"
    absent = [name for name in (corpus.QUESTIONS_FILE, corpus.DOC_INFO_FILE) if not corpus.file_size(f"{META_PATH}/{name}")]
    if absent:
        raise RuntimeError(
            f"SKIP_DOWNLOAD is set but {', '.join(absent)} is missing from {META_PATH}. "
            f"Upload the files first with {corpus.LOCAL_LOADER}."
        )
    questions = corpus.load_jsonl(questions_path)
    missing = corpus.missing_cited(VOLUME_PATH, questions)
    manifest = corpus.read_manifest(f"{META_PATH}/{corpus.MANIFEST_FILE}")
    if missing:
        raise RuntimeError(
            f"{len(missing)} of the {len(corpus.cited_filings(questions))} filings the questions cite are not in "
            f"{VOLUME_PATH}: {', '.join(missing[:10])}{' ...' if len(missing) > 10 else ''}. "
            f"Upload them with {corpus.LOCAL_LOADER}."
        )
else:
    try:
        manifest = corpus.download_corpus(REPO, REF, PDF_LIMIT, VOLUME_PATH, META_PATH)
    except corpus.DownloadError as e:
        raise RuntimeError(
            f"Could not download FinanceBench from GitHub: {e}\n"
            "If this compute has no outbound access to raw.githubusercontent.com, download on a machine that "
            f"does and upload to the volume with {corpus.LOCAL_LOADER}, then re-run this job with SKIP_DOWNLOAD=true."
        ) from e
    questions = corpus.load_jsonl(f"{META_PATH}/{corpus.QUESTIONS_FILE}")
    missing = corpus.missing_cited(VOLUME_PATH, questions)
    if missing:
        raise RuntimeError(f"Cited filings missing after the download: {', '.join(missing)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

pdfs = sorted(name for name in os.listdir(VOLUME_PATH) if name.lower().endswith(".pdf"))
total_mb = sum(corpus.file_size(f"{VOLUME_PATH}/{name}") or 0 for name in pdfs) / 1e6
recorded = corpus.manifest_files(manifest)
cited = corpus.cited_filings(questions)

print(f"Questions:            {len(questions)} ({META_PATH}/{corpus.QUESTIONS_FILE})")
print(f"Filings they cite:    {len(cited)}, all present")
print(f"PDFs in the volume:   {len(pdfs)} ({total_mb:,.0f} MB)")
print(f"  from FinanceBench:  {sum(1 for name in pdfs if name in recorded)} (recorded in {corpus.MANIFEST_FILE})")
other = [name for name in pdfs if name not in recorded]
if other:
    print(f"  not in the manifest: {len(other)} (added by hand or by an earlier run; they are parsed too)")
print("Next task: parse_and_chunk")
