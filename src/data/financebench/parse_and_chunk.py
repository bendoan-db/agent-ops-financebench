# Databricks notebook source

# MAGIC %md
# MAGIC # FinanceBench setup: parse and chunk
# MAGIC
# MAGIC Second task of the `financebench_setup` job. Turns every PDF at the root of the
# MAGIC `sec_filings` volume into retrieval chunks:
# MAGIC
# MAGIC 1. `ai_parse_document` reads each PDF (text, tables, section headers) into
# MAGIC    `<catalog>.<schema>.sec_filings_parsed`, one row per filing (or per 500-page
# MAGIC    part of a longer filing).
# MAGIC 2. `ai_prep_search` splits each parsed filing into chunks and adds context
# MAGIC    (company, document type, section, page) to the text that gets embedded. The
# MAGIC    chunks land in `<catalog>.<schema>.sec_filings_chunks`, the source table of
# MAGIC    the Vector Search index (next task, `create_index`).
# MAGIC
# MAGIC The corpus is whatever is in the volume, so filings you add by hand are picked
# MAGIC up too. The run is incremental: filings already parsed are skipped, filings whose
# MAGIC file changed are redone, and a filing that fails is recorded and retried on the
# MAGIC next run without stopping this one. Both functions call models, so the first run
# MAGIC over 100 filings takes a while; later runs only do what is new.
# MAGIC
# MAGIC | Parameter | Default | Purpose |
# MAGIC |---|---|---|
# MAGIC | `CATALOG`, `SCHEMA` | from the bundle | Project schema (tables are created here) |
# MAGIC | `SEC_FILINGS_VOLUME` | `<catalog>.<schema>.sec_filings` | Volume with the PDFs |
# MAGIC | `PARSE_BATCH_SIZE` | `8` | Filings per statement. Progress is saved after each batch |
# MAGIC | `PARSE_LIMIT` | all | Debugging: handle at most this many filings in this run |

# COMMAND ----------

# MAGIC %pip install -qqq pypdf
# MAGIC %restart_python

# COMMAND ----------

import functools
import io
import logging
import os
import sys
import time
from collections import defaultdict, namedtuple
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in dir() else Path(".").resolve()
sys.path.insert(0, str(HERE))

import corpus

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
VOLUME = get_param("SEC_FILINGS_VOLUME") or f"{CATALOG}.{SCHEMA}.sec_filings"
BATCH_SIZE = int(get_param("PARSE_BATCH_SIZE", "8") or 8)
PARSE_LIMIT = int(get_param("PARSE_LIMIT", "0") or 0) or None

VOLUME_PATH = corpus.volume_path(VOLUME)
META_PATH = f"{VOLUME_PATH}/{corpus.META_DIR}"
URI_PREFIX = f"dbfs:{VOLUME_PATH}/"  # source_uri = URI_PREFIX + file_name; retrieval.py strips "dbfs:"
PARSED_TABLE = f"{CATALOG}.{SCHEMA}.sec_filings_parsed"
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.sec_filings_chunks"
PARSED = corpus.sql_name(PARSED_TABLE)
CHUNKS = corpus.sql_name(CHUNKS_TABLE)

# ai_parse_document options. Figure descriptions are off: they cost a model call
# per figure and add little for financial statements.
PARSE_OPTIONS = "'version', '2.0', 'descriptionElementTypes', ''"

print(f"Volume: {VOLUME_PATH}")
print(f"Tables: {PARSED_TABLE}, {CHUNKS_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Tables

# COMMAND ----------

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {PARSED} (
        file_name   STRING    COMMENT 'PDF file name in the sec_filings volume',
        path        STRING    COMMENT 'dbfs:/Volumes/... path of the PDF',
        part        INT       COMMENT '0 for a filing parsed in one call; 0, 1, ... for 500-page parts of a longer one',
        page_range  STRING    COMMENT 'Pages of this part (1-indexed, inclusive); NULL = whole document',
        file_bytes  BIGINT    COMMENT 'Size of the PDF when it was parsed; a different size triggers a re-parse',
        parsed      VARIANT   COMMENT 'ai_parse_document output; NULL if parsing failed',
        error       STRING    COMMENT 'Why parsing failed (the filing is retried on the next run)',
        chunk_count INT       COMMENT 'Chunks written to sec_filings_chunks; NULL = not chunked yet',
        parsed_at   TIMESTAMP
    )
    COMMENT 'SEC filings parsed with ai_parse_document. Written by the financebench_setup job.'
""")
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {CHUNKS} (
        chunk_id          STRING COMMENT 'Primary key: <file stem>-<part>-<chunk position>',
        file_name         STRING COMMENT 'PDF the chunk comes from; the agent filters searches on it',
        source_uri        STRING COMMENT 'dbfs:/Volumes/... path of the PDF',
        part              INT,
        chunk_position    INT    COMMENT 'Order of the chunk within its part',
        chunk_to_retrieve STRING COMMENT 'Passage text returned to the model',
        chunk_to_embed    STRING COMMENT 'Passage text with document context; the embedding source',
        page_start        INT    COMMENT 'First page the chunk covers (zero-indexed)',
        page_end          INT    COMMENT 'Last page the chunk covers (zero-indexed)'
    )
    COMMENT 'Retrieval chunks of the SEC filings; source table of the Vector Search index.'
    TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")
# Delta Sync indexes need the change data feed; make sure a pre-existing table has it.
spark.sql(f"ALTER TABLE {CHUNKS} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Work out what needs doing

# COMMAND ----------

Item = namedtuple("Item", "file_name part page_range file_bytes")


def in_list(names) -> str:
    return ", ".join(corpus.sql_str(name) for name in names)


def key_condition(keys) -> str:
    """SQL condition matching (file_name, part) pairs."""
    by_part = defaultdict(list)
    for name, part in keys:
        by_part[part].append(name)
    return " OR ".join(f"(part = {part} AND file_name IN ({in_list(names)}))" for part, names in sorted(by_part.items()))


files = {
    name: os.path.getsize(f"{VOLUME_PATH}/{name}")
    for name in sorted(os.listdir(VOLUME_PATH))
    if name.lower().endswith(".pdf") and os.path.isfile(f"{VOLUME_PATH}/{name}")
}
if not files:
    raise RuntimeError(f"No PDFs in {VOLUME_PATH}. Run the download task first (or upload filings to the volume).")

state = spark.sql(
    f"SELECT file_name, part, page_range, file_bytes, parsed IS NOT NULL AS ok, chunk_count FROM {PARSED}"
).collect()
rows_by_file = defaultdict(list)
for row in state:
    rows_by_file[row.file_name].append(row)

# A filing whose file changed is redone from scratch.
stale = sorted(
    name for name in files if any(row.file_bytes != files[name] for row in rows_by_file.get(name, []))
)
for batch in corpus.batches(stale, 200):
    spark.sql(f"DELETE FROM {CHUNKS} WHERE file_name IN ({in_list(batch)})")
    spark.sql(f"DELETE FROM {PARSED} WHERE file_name IN ({in_list(batch)})")
    for name in batch:
        rows_by_file.pop(name, None)

# A filing removed from the volume leaves the index. Its parsed row is kept, so
# putting the file back only costs a re-chunk, not a re-parse.
removed = sorted(name for name, rows in rows_by_file.items() if name not in files and any(r.chunk_count for r in rows))
for batch in corpus.batches(removed, 200):
    spark.sql(f"DELETE FROM {CHUNKS} WHERE file_name IN ({in_list(batch)})")
    spark.sql(f"UPDATE {PARSED} SET chunk_count = NULL WHERE file_name IN ({in_list(batch)})")

ok_parts = {name: {row.part: row for row in rows_by_file.get(name, []) if row.ok} for name in files}
# Parsed in one call = done. Everything else needs its page count to plan the parts.
to_plan = [name for name in files if not any(row.page_range is None for row in ok_parts[name].values())]

logging.getLogger("pypdf").setLevel(logging.ERROR)


def count_pages(name: str) -> int | None:
    """Page count, or None if the PDF can't be read here (it is then parsed in one call)."""
    try:
        from pypdf import PdfReader

        with open(f"{VOLUME_PATH}/{name}", "rb") as f:
            reader = PdfReader(io.BytesIO(f.read()), strict=False)
        if reader.is_encrypted:
            reader.decrypt("")
        return len(reader.pages)
    except Exception:
        return None


sized = [name for name in to_plan if files[name] <= corpus.MAX_PARSE_BYTES]
with ThreadPoolExecutor(max_workers=8) as pool:
    page_counts = dict(zip(sized, pool.map(count_pages, sized)))

work: list[Item] = []
too_large: list[str] = []
for name in to_plan:
    if files[name] > corpus.MAX_PARSE_BYTES:
        too_large.append(name)
        continue
    for part, page_range in enumerate(corpus.split_page_ranges(page_counts.get(name))):
        done = ok_parts[name].get(part)
        if done is None or done.page_range != page_range:
            work.append(Item(name, part, page_range, files[name]))

outstanding = {item.file_name for item in work}
if PARSE_LIMIT:
    keep = sorted(outstanding)[:PARSE_LIMIT]
    work = [item for item in work if item.file_name in keep]

# Parsed earlier but not chunked (an interrupted run): chunk these without re-parsing.
working_on = {(item.file_name, item.part) for item in work}
pending_chunks = [
    (row.file_name, row.part)
    for name in files
    for row in rows_by_file.get(name, [])
    if row.ok and row.chunk_count is None and (row.file_name, row.part) not in working_on
]

long_filings = sorted({item.file_name for item in work if item.page_range})
print(f"PDFs in the volume:       {len(files)}")
print(f"Already parsed:           {len(files) - len(outstanding) - len(too_large)}")
print(f"To parse in this run:     {len({item.file_name for item in work})} filings, {len(work)} parse calls")
if PARSE_LIMIT and len(outstanding) > PARSE_LIMIT:
    print(f"  PARSE_LIMIT={PARSE_LIMIT}: {len(outstanding) - PARSE_LIMIT} more filings are left for a later run")
if long_filings:
    print(f"  over {corpus.MAX_PARSE_PAGES} pages, parsed in parts: {', '.join(long_filings)}")
if stale:
    print(f"Changed since last parse: {len(stale)} (redone): {', '.join(stale[:10])}")
if removed:
    print(f"Removed from the volume:  {len(removed)} (their chunks were deleted): {', '.join(removed[:10])}")
if pending_chunks:
    print(f"Parsed but not chunked:   {len(pending_chunks)} (chunked now)")
if too_large:
    print(f"Over the 100 MB limit:    {len(too_large)} (skipped): {', '.join(too_large)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Parse and chunk, batch by batch

# COMMAND ----------


def record_error(item: Item, message: str) -> None:
    """Replace this part's row with an error row; it has no parsed output, so the next run retries it."""
    range_sql = corpus.sql_str(item.page_range) if item.page_range else "CAST(NULL AS STRING)"
    spark.sql(f"DELETE FROM {PARSED} WHERE part = {item.part} AND file_name = {corpus.sql_str(item.file_name)}")
    spark.sql(f"""
        INSERT INTO {PARSED} (file_name, path, part, page_range, file_bytes, parsed, error, chunk_count, parsed_at)
        SELECT {corpus.sql_str(item.file_name)}, {corpus.sql_str(URI_PREFIX + item.file_name)}, {item.part},
               {range_sql}, {item.file_bytes}, CAST(NULL AS VARIANT), {corpus.sql_str(message[:2000])},
               CAST(NULL AS INT), current_timestamp()
    """)


def parse_items(items: list[Item]) -> None:
    """Parse items that share a part number and page range, in one statement."""
    part, page_range = items[0].part, items[0].page_range
    names = [item.file_name for item in items]
    options = PARSE_OPTIONS + (f", 'pageRange', {corpus.sql_str(page_range)}" if page_range else "")
    range_sql = corpus.sql_str(page_range) if page_range else "CAST(NULL AS STRING)"

    # One single-file scan per PDF, with the file name as a literal, so nothing
    # depends on how Spark renders the path of a file.
    scans = [
        spark.read.format("binaryFile")
        .load(f"{VOLUME_PATH}/{name}")
        .selectExpr(f"{corpus.sql_str(name)} AS file_name", "length AS file_bytes", "content")
        for name in names
    ]
    functools.reduce(lambda a, b: a.unionByName(b), scans).createOrReplaceTempView("financebench_parse_batch")

    spark.sql(f"DELETE FROM {PARSED} WHERE part = {part} AND file_name IN ({in_list(names)})")
    spark.sql(f"""
        INSERT INTO {PARSED} (file_name, path, part, page_range, file_bytes, parsed, error, chunk_count, parsed_at)
        SELECT file_name, concat({corpus.sql_str(URI_PREFIX)}, file_name), {part}, {range_sql}, file_bytes,
               ai_parse_document(content, map({options})),
               CAST(NULL AS STRING), CAST(NULL AS INT), current_timestamp()
        FROM financebench_parse_batch
    """)
    spark.sql(f"""
        UPDATE {PARSED} SET error = 'ai_parse_document returned no result'
        WHERE parsed IS NULL AND error IS NULL AND part = {part} AND file_name IN ({in_list(names)})
    """)


def chunk_keys(keys: list[tuple[str, int]]) -> int:
    """(Re)build the chunks of parsed (file_name, part) rows. Returns the number of chunks written."""
    condition = key_condition(keys)
    spark.sql(f"DELETE FROM {CHUNKS} WHERE {condition}")
    # chunk_id is our own: deterministic, so re-chunking a filing replaces its
    # rows in the index instead of adding new ones.
    spark.sql(f"""
        INSERT INTO {CHUNKS}
            (chunk_id, file_name, source_uri, part, chunk_position, chunk_to_retrieve, chunk_to_embed, page_start, page_end)
        WITH prepped AS (
            SELECT file_name, path, part, ai_prep_search(parsed) AS prep
            FROM {PARSED}
            WHERE parsed IS NOT NULL AND ({condition})
        ),
        exploded AS (
            SELECT file_name, path, part, pos, chunk
            FROM prepped
            LATERAL VIEW posexplode(try_variant_get(prep, '$.document.contents', 'ARRAY<VARIANT>')) c AS pos, chunk
        ),
        shaped AS (
            SELECT file_name, path, part, pos,
                   try_variant_get(chunk, '$.chunk_to_retrieve', 'STRING') AS chunk_to_retrieve,
                   try_variant_get(chunk, '$.chunk_to_embed', 'STRING') AS chunk_to_embed,
                   transform(try_variant_get(chunk, '$.pages', 'ARRAY<VARIANT>'),
                             p -> try_variant_get(p, '$.page_id', 'INT')) AS pages
            FROM exploded
        )
        SELECT concat(regexp_replace(file_name, '(?i)[.]pdf$', ''), '-', CAST(part AS STRING), '-',
                      lpad(CAST(pos AS STRING), 5, '0')),
               file_name, path, part, pos, chunk_to_retrieve, chunk_to_embed, array_min(pages), array_max(pages)
        FROM shaped
        WHERE trim(coalesce(chunk_to_embed, '')) <> '' AND trim(coalesce(chunk_to_retrieve, '')) <> ''
    """)
    counts = {
        (row.file_name, row.part): row.n
        for row in spark.sql(
            f"SELECT file_name, part, count(*) AS n FROM {CHUNKS} WHERE {condition} GROUP BY file_name, part"
        ).collect()
    }
    values = ", ".join(f"({corpus.sql_str(name)}, {part}, {counts.get((name, part), 0)})" for name, part in keys)
    spark.sql(f"""
        MERGE INTO {PARSED} AS p
        USING (SELECT * FROM VALUES {values} AS t(file_name, part, n)) AS s
        ON p.file_name = s.file_name AND p.part = s.part
        WHEN MATCHED AND p.parsed IS NOT NULL THEN UPDATE SET p.chunk_count = s.n
    """)
    return sum(counts.values())


def one_at_a_time(action, entries, on_error) -> list:
    """Run `action([entry])` for each entry; report failures to on_error. Returns the entries that worked."""
    worked = []
    for entry in entries:
        try:
            action([entry])
            worked.append(entry)
        except Exception as e:
            on_error(entry, f"{type(e).__name__}: {e}")
    return worked


def chunk_group(keys: list[tuple[str, int]]) -> int:
    """Chunk a group; if the statement fails, fall back to one filing at a time."""
    if not keys:
        return 0
    try:
        return chunk_keys(keys)
    except Exception as e:
        if len(keys) == 1:
            print(f"  chunking failed for {keys[0][0]} (retried on the next run): {type(e).__name__}: {str(e)[:300]}")
            return 0
        print(f"  chunking the batch failed ({type(e).__name__}); retrying one filing at a time")
        return sum(chunk_group([key]) for key in keys)


def parse_group(items: list[Item]) -> list[Item]:
    """Parse a group; if the statement fails, fall back to one filing at a time. Returns what was parsed."""

    def report(item: Item, message: str) -> None:
        print(f"  parsing failed for {item.file_name} (retried on the next run): {message[:300]}")
        record_error(item, message)

    try:
        parse_items(items)
        return items
    except Exception as e:
        if len(items) == 1:
            report(items[0], f"{type(e).__name__}: {e}")
            return []
        print(f"  parsing the batch failed ({type(e).__name__}); retrying one filing at a time")
        return one_at_a_time(parse_items, items, report)


for name in too_large:
    record_error(
        Item(name, 0, None, files[name]),
        f"File is {files[name] / 1e6:.0f} MB; ai_parse_document accepts at most {corpus.MAX_PARSE_BYTES // (1024 * 1024)} MB.",
    )

if pending_chunks:
    for batch in corpus.batches(pending_chunks, BATCH_SIZE):
        started = time.time()
        written = chunk_group(batch)
        print(f"Chunked {len(batch)} previously parsed parts: {written} chunks in {time.time() - started:.0f}s")

# Whole documents go in batches; a part of a long filing has its own page range, so it goes alone.
groups = corpus.batches([item for item in work if item.page_range is None], BATCH_SIZE)
groups += [[item] for item in work if item.page_range is not None]

run_started = time.time()
for number, group in enumerate(groups, 1):
    started = time.time()
    parsed_items = parse_group(group)
    parsed_seconds = time.time() - started
    written = chunk_group([(item.file_name, item.part) for item in parsed_items])
    label = group[0].file_name + (f" pages {group[0].page_range}" if group[0].page_range else "")
    if len(group) > 1:
        label += f" ... {group[-1].file_name}"
    print(
        f"[{number}/{len(groups)}] {label}: parsed {len(parsed_items)}/{len(group)} in {parsed_seconds:.0f}s, "
        f"{written} chunks in {time.time() - started - parsed_seconds:.0f}s "
        f"(elapsed {(time.time() - run_started) / 60:.0f} min)"
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Report

# COMMAND ----------

per_file = spark.sql(f"""
    SELECT file_name,
           count(*) AS parts,
           sum(CASE WHEN parsed IS NOT NULL THEN 1 ELSE 0 END) AS parts_parsed,
           sum(coalesce(array_size(try_variant_get(parsed, '$.document.pages', 'ARRAY<VARIANT>')), 0)) AS pages,
           sum(coalesce(array_size(try_variant_get(parsed, '$.error_status', 'ARRAY<VARIANT>')), 0)) AS page_errors,
           sum(coalesce(chunk_count, 0)) AS chunks,
           sum(CASE WHEN parsed IS NOT NULL AND chunk_count IS NULL THEN 1 ELSE 0 END) AS parts_not_chunked,
           concat_ws(' | ', collect_list(error)) AS errors
    FROM {PARSED}
    GROUP BY file_name
""").collect()
by_name = {row.file_name: row for row in per_file}
total_chunks, indexed_files = spark.sql(f"SELECT count(*), count(DISTINCT file_name) FROM {CHUNKS}").first()

questions_path = f"{META_PATH}/{corpus.QUESTIONS_FILE}"
cited = set(corpus.cited_filings(corpus.load_jsonl(questions_path))) if os.path.isfile(questions_path) else set()

report_files = []
for name in sorted(files):
    row = by_name.get(name)
    report_files.append(
        {
            "file_name": name,
            "bytes": files[name],
            "cited": name in cited,
            "parts": row.parts if row else 0,
            "parts_parsed": row.parts_parsed if row else 0,
            "pages": row.pages if row else 0,
            "page_errors": row.page_errors if row else 0,
            "chunks": row.chunks if row else 0,
            "status": (
                "not parsed yet" if row is None
                else "failed" if row.parts_parsed == 0
                else "not chunked yet" if row.parts_not_chunked
                else "no chunks" if row.chunks == 0
                else "partial" if row.parts_parsed < row.parts
                else "ok"
            ),
            "errors": (row.errors if row else "") or "",
        }
    )

without_chunks = [f["file_name"] for f in report_files if f["chunks"] == 0]
cited_without_chunks = [name for name in without_chunks if name in cited]
report = {
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "volume": VOLUME_PATH,
    "parsed_table": PARSED_TABLE,
    "chunks_table": CHUNKS_TABLE,
    "files_in_volume": len(files),
    "files_with_chunks": len(files) - len(without_chunks),
    "chunks": total_chunks,
    "pages": sum(f["pages"] for f in report_files),
    "files_without_chunks": without_chunks,
    "cited_files_without_chunks": cited_without_chunks,
    "files": report_files,
}
corpus.write_json(f"{META_PATH}/{corpus.REPORT_FILE}", report)

width = max(len(name) for name in files)
print(f"{'file':<{width}}  parts  pages  chunks  status")
for f in report_files:
    line = f"{f['file_name']:<{width}}  {f['parts']:>5}  {f['pages']:>5}  {f['chunks']:>6}  {f['status']}"
    if f["page_errors"]:
        line += f" ({f['page_errors']} pages with errors)"
    if f["errors"]:
        line += f" — {f['errors'][:200]}"
    print(line)

print()
print(f"Filings in the volume:  {len(files)}")
print(f"Filings with chunks:    {report['files_with_chunks']} ({report['pages']} pages, {total_chunks} chunks in {CHUNKS_TABLE})")
if without_chunks:
    print(f"Filings without chunks: {len(without_chunks)}: {', '.join(without_chunks)}")
    print("  They are listed by the agent's filings catalog but return no passages. Failed filings are retried on the next run.")
if cited_without_chunks:
    print(
        f"WARNING: {len(cited_without_chunks)} of these are cited by the evaluation questions, so those questions "
        f"can't be answered from the index: {', '.join(cited_without_chunks)}"
    )
print(f"Report written to {META_PATH}/{corpus.REPORT_FILE}")

if total_chunks == 0:
    raise RuntimeError(
        f"{CHUNKS_TABLE} is empty: no filing produced chunks. See the errors above "
        f"(also in the `error` column of {PARSED_TABLE})."
    )
