# FinanceBench data: filings, index and evaluation datasets

The agent answers questions from SEC filings and is evaluated on FinanceBench questions. Both come from the public FinanceBench repository and are loaded into the project schema by one job, `financebench_setup`. Nothing in this repository contains the data itself.

- [Where the data comes from](#where-the-data-comes-from)
- [What gets created](#what-gets-created)
- [The setup job](#the-setup-job)
- [Changing the corpus](#changing-the-corpus)
- [Re-running and resuming](#re-running-and-resuming)
- [When the workspace cannot reach GitHub](#when-the-workspace-cannot-reach-github)
- [What differs between workspaces](#what-differs-between-workspaces)
- [Clean-up](#clean-up)
- [Troubleshooting](#troubleshooting)

## Where the data comes from

| | |
|---|---|
| Repository | [github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench) |
| Pinned commit | `cc39aeb4afdf33909ee1412188bf89035950c2eb` (bundle variable `financebench_ref`, in `resources/financebench_setup_job.yml`) |
| Filings | `pdfs/`: 368 PDFs, 705 MB in total, the largest 38.5 MB. 10-K, 10-Q, 8-K and earnings releases for about 40 companies |
| Questions | `data/financebench_open_source.jsonl`: 150 questions with a ground-truth answer and the evidence passages, each naming a filing and a zero-indexed page |
| Document index | `data/financebench_document_information.jsonl`: company, sector, document type, period and source link for 360 of the filings |

The 150 questions cite 84 distinct filings (166 MB). Every one of them has a PDF in `pdfs/`.

Files are fetched one by one from `raw.githubusercontent.com/<repository>/<commit>/...`. Pinning the commit means every environment gets the same questions and the same corpus.

**Licence.** The GitHub repository has no licence file. The copy of the dataset on Hugging Face (`PatronusAI/financebench`) is tagged CC BY-NC 4.0. This project downloads the data at setup time into your workspace and never commits it to the repository. Whether your use fits non-commercial terms is for you, as the deployer, to decide.

## What gets created

Everything lives in the project schema, `<catalog>.<schema>` (`sec_research_agent` by default).

| Object | Name | Created by |
|---|---|---|
| Volume for the filings | `sec_filings` | The bundle (`resources/volumes.yml`) |
| Filing PDFs | `/Volumes/<catalog>/<schema>/sec_filings/<FILING>.pdf`, at the volume root | `download` task |
| Questions, document index | `sec_filings/_financebench/*.jsonl` | `download` task |
| Download manifest | `sec_filings/_financebench/manifest.json` | `download` task |
| Ingest report | `sec_filings/_financebench/ingest_report.json` | `parse_and_chunk` task |
| Parsed filings | table `sec_filings_parsed` | `parse_and_chunk` task |
| Retrieval chunks | table `sec_filings_chunks` (change data feed on) | `parse_and_chunk` task |
| Vector Search endpoint | `sec-research-agent-vs`, type STANDARD (bundle variable `vector_search_endpoint`) | `create_index` task, if it doesn't exist |
| Vector Search index | `sec_filings_chunks_index`: Delta Sync, triggered, managed embeddings on `databricks-qwen3-embedding-0-6b` | `create_index` task |
| Evaluation datasets | `finance_research_full` (150 questions), `finance_research_sample` (10 of them) | `build_eval_datasets` task |
| System prompt | `default_system_prompt` in the MLflow Prompt Registry | `register_prompt` task |

The PDFs sit at the volume root because the agent builds its filings catalog from a listing of that directory (`retrieval.py`). The `_financebench/` folder is ignored by that listing.

The endpoint and the index are created by the job, not declared in the bundle. A Delta Sync index needs its source table to exist, and that table only exists once the job has parsed the filings.

### The chunk table

`sec_filings_chunks` is the source table of the index.

| Column | Contents |
|---|---|
| `chunk_id` | Primary key: `<file stem>-<part>-<position>`, for example `3M_2018_10K-0-00042`. Deterministic, so re-chunking a filing replaces its rows |
| `file_name` | The PDF the chunk comes from. The agent filters searches on it |
| `source_uri` | `dbfs:/Volumes/...` path of the PDF |
| `part`, `chunk_position` | Which part of the filing (0 unless the filing is over 500 pages) and the chunk's order within it |
| `chunk_to_retrieve` | The passage text returned to the model |
| `chunk_to_embed` | The passage with document context (company, document type, section, page). This is what gets embedded |
| `page_start`, `page_end` | Pages the chunk covers, zero-indexed like FinanceBench's `evidence_page_num` |

The index syncs `chunk_id`, `file_name`, `source_uri`, `chunk_to_retrieve` and `chunk_to_embed`.

## The setup job

`resources/financebench_setup_job.yml` defines the job; its code is in `src/data/financebench/`. The tasks are serverless notebook tasks.

```
download ──> parse_and_chunk ──> create_index ──> grant_app_access
    └──────> build_eval_datasets
register_prompt
```

```bash
databricks bundle run financebench_setup -t dev --profile <profile>
```

`scripts/bootstrap.sh` runs it for you after deploying the bundle. The staging and prod deploy workflows run it after every deploy.

| Task | What it does |
|---|---|
| `download` | Fetches the two JSONL files into `_financebench/`, selects the filings to load, and downloads the ones not already in the volume. Writes `manifest.json` (repository, commit, and each file's size and SHA-256). Fails if any filing the questions cite is missing afterwards |
| `parse_and_chunk` | Parses every PDF at the volume root with `ai_parse_document` into `sec_filings_parsed`, then splits each parsed filing into chunks with `ai_prep_search` and writes them to `sec_filings_chunks`. Writes `ingest_report.json`. This is the long task: both functions call models |
| `create_index` | Creates the Vector Search endpoint if it doesn't exist and waits until it is online. Creates the index, or triggers a sync if it exists. Waits until the index holds every chunk, then runs one hybrid query as a check |
| `build_eval_datasets` | Runs the agent's `eval/build_datasets.py` on the questions file: creates or updates `finance_research_full` and `finance_research_sample` and attaches them to the evaluation experiment |
| `register_prompt` | Runs the agent's `prompts/register.py`: registers `prompts/system_prompt.md` if no version has that text yet and points `candidate` at it. The first registration also sets `production`, which gives a new environment a prompt to serve |
| `grant_app_access` | Grants the app's service principal `USE SCHEMA` and `EXECUTE` on the schema, `READ VOLUME` on the filings volume and `SELECT` on the index, and tries to grant `USE CATALOG` on the catalog |

### How long the first run takes

One measured first run with the default 100 filings (about 14,000 pages, 14,500 chunks): `parse_and_chunk` took 34 minutes and the whole job about 40 minutes on a workspace where the Vector Search endpoint already existed. Creating the endpoint and the first index added about 20 minutes on the run that had to. Treat these as one data point, not a guarantee; parsing time scales with the number of pages. A re-run with nothing new to parse takes a few minutes.

### Parameters

Job parameters reach every task. Their defaults come from the bundle, so the job builds what the app and the evaluation job are wired to. Override one for a single run with `--params NAME=value`.

| Parameter | Default | Purpose |
|---|---|---|
| `CATALOG`, `SCHEMA` | `${var.catalog}`, `${var.schema}` | The project schema |
| `SEC_FILINGS_VOLUME` | `<catalog>.<schema>.sec_filings` | Volume that holds the filings |
| `FINANCEBENCH_REPO` | `patronus-ai/financebench` | GitHub repository |
| `FINANCEBENCH_REF` | the pinned commit (`${var.financebench_ref}`) | Commit, tag or branch to download |
| `PDF_LIMIT` | `100` (`${var.financebench_pdf_limit}`) | Number of filings to load; `0` loads every filing in the document index |
| `SKIP_DOWNLOAD` | `false` | `true`: download nothing, only check that the files are in the volume |
| `PARSE_BATCH_SIZE` | `8` | Filings per parse statement. Progress is saved after each batch |
| `PARSE_LIMIT` | empty (no limit) | Debugging: parse at most this many filings in this run |
| `VECTOR_SEARCH_ENDPOINT` | `sec-research-agent-vs` | Endpoint that serves the index |
| `VECTOR_SEARCH_INDEX` | `<catalog>.<schema>.sec_filings_chunks_index` | Index name |
| `VECTOR_SEARCH_EMBEDDING_ENDPOINT` | `databricks-qwen3-embedding-0-6b` | Embeds chunks and queries |
| `SYSTEM_PROMPT_NAME` | `<catalog>.<schema>.default_system_prompt` | Prompt to register |
| `EVAL_EXPERIMENT_NAME` | `/Shared/sec_research_agent_default_eval` | Experiment the datasets are attached to |
| `APP_NAME` | `${var.app_name}` | App whose service principal gets the grants |

To change a default for every run, set the bundle variable instead: `financebench_pdf_limit` and `financebench_ref` in `resources/financebench_setup_job.yml`, the Vector Search ones in `resources/vector_search.yml`.

## Changing the corpus

**How the default 100 filings are chosen.** The 84 filings the questions cite are always loaded, because the questions can't be answered without them. The other 16 are a random draw, with a fixed seed, from the rest of the document index. The same commit and limit always give the same corpus.

| `PDF_LIMIT` | Filings loaded |
|---|---|
| `100` (default) | The 84 cited filings plus 16 others |
| 84 or less | Exactly the 84 cited filings |
| Between 84 and 360 | The 84 cited filings plus a fixed draw from the others |
| `0` | All 360 filings in the document index. Eight PDFs in the repository have no entry in the index and are not loaded |

```bash
# One run with a larger corpus:
databricks bundle run financebench_setup -t dev --profile <profile> --params PDF_LIMIT=0
# Or from the start:
scripts/bootstrap.sh --profile <profile> --catalog <catalog> --pdf-limit 0
```

A larger corpus makes retrieval harder: more filings from the same company and neighbouring years compete for the same query. Evaluation scores from corpora of different sizes are not comparable, so keep one size per environment once you have a champion run.

**Adding your own filings.** The corpus is whatever PDFs are at the root of the volume. Copy a PDF there and run the job (or just `--only parse_and_chunk+`, which also runs the tasks after it); it is parsed, chunked and indexed like the rest. Name files the way FinanceBench does, `<COMPANY>_<YEAR>[Q<n>]_<TYPE>.pdf`, for example `ACME_2024_10K.pdf` or `ACME_2024Q2_10Q.pdf`: the agent derives company, fiscal year and filing type from the file name.

```bash
databricks fs cp ./ACME_2024_10K.pdf dbfs:/Volumes/<catalog>/<schema>/sec_filings/ --profile <profile>
databricks bundle run financebench_setup -t dev --profile <profile> --only parse_and_chunk+
```

**Removing filings.** Delete the PDF from the volume and run the job. Its chunks are removed from the chunk table and, on the next sync, from the index. The download task never deletes anything, but it will download a FinanceBench filing again if it is part of the selection, so lower `PDF_LIMIT` rather than deleting selected files.

## Re-running and resuming

Every task can be run again safely.

| Task | On a re-run |
|---|---|
| `download` | Skips a filing that is in the volume with the size the manifest recorded. Changing `FINANCEBENCH_REF` downloads everything again |
| `parse_and_chunk` | Skips filings already parsed. A filing whose file size changed is redone. A filing that failed is retried. A filing parsed but not yet chunked (an interrupted run) is chunked without parsing it again |
| `create_index` | Creates nothing that exists; triggers a sync, which does nothing if no chunk changed |
| `build_eval_datasets` | Writes only new or changed records and deletes nothing, so records added in the UI are kept |
| `register_prompt` | Reuses the version with the same text. Never moves `production` after the first registration |
| `grant_app_access` | Granting a privilege twice changes nothing |

If a run stops part-way through parsing, run the job again: it continues from the last saved batch. To run one task, or a task and everything after it:

```bash
databricks bundle run financebench_setup -t dev --profile <profile> --only grant_app_access
databricks bundle run financebench_setup -t dev --profile <profile> --only parse_and_chunk+
```

**Checking what was ingested.** `_financebench/ingest_report.json` lists every filing with its pages, parts, chunk count and errors, and names the filings that produced no chunks, flagging any that the evaluation questions cite. The `error` column of `sec_filings_parsed` holds the reason a filing failed. One failed filing does not stop the run; the task fails only if no filing produced chunks.

```bash
databricks fs cat dbfs:/Volumes/<catalog>/<schema>/sec_filings/_financebench/ingest_report.json --profile <profile>
```

**Parsing limits.** `ai_parse_document` accepts at most 500 pages and 100 MB per call. Filings over 500 pages are parsed in 500-page parts. A PDF over 100 MB is skipped and reported; none of the FinanceBench filings is that large.

## When the workspace cannot reach GitHub

The `download` task needs outbound access from serverless compute to `raw.githubusercontent.com`. Where that is blocked, download on a machine that has access and upload:

```bash
# After `databricks bundle deploy` (it creates the volume):
python3 scripts/load_financebench_local.py --profile <profile> --catalog <catalog>
databricks bundle run financebench_setup -t dev --profile <profile> --params SKIP_DOWNLOAD=true
```

`scripts/bootstrap.sh --local-download` does both steps as part of the bootstrap.

The script makes the same selection as the job (`--pdf-limit`, default 100), keeps the downloads in `.financebench_cache/` (git-ignored) so a second run only fetches what is missing, and copies them to the volume with `databricks fs cp`. It needs Python 3.9 or later and the Databricks CLI, and takes `--schema`, `--volume`, `--ref` and `--workdir` if yours differ from the defaults.

With `SKIP_DOWNLOAD=true` the `download` task fetches nothing. It checks that the two JSONL files and every cited filing are in the volume, and fails with the list of what is missing if not.

## What differs between workspaces

Check these before the first run in a new workspace. `scripts/bootstrap.sh` checks the first two for you.

| Requirement | How to check, and what to do if it isn't met |
|---|---|
| The chat model endpoint (`databricks-claude-sonnet-4-5`) | `databricks serving-endpoints get <name>`. Set `llm_endpoint` in `databricks.yml` to one your workspace has |
| The embedding endpoint (`databricks-qwen3-embedding-0-6b`) | Same check. Set `vector_search_embedding_endpoint` in `resources/vector_search.yml`. An index keeps the embedding model it was created with, so choose before the first run |
| `ai_parse_document` and `ai_prep_search` | Both are region-restricted and need current serverless compute. The parse task has no other parser, so the job cannot run where they are unavailable |
| Outbound access to `raw.githubusercontent.com` from serverless compute | If blocked, use the [local download](#when-the-workspace-cannot-reach-github) |
| Permission to create a Vector Search endpoint | Or point `vector_search_endpoint` at an existing STANDARD endpoint you may use. The index needs a STANDARD endpoint: the agent filters by file name with dictionary-form filters, which storage-optimized endpoints do not accept |
| Unity Catalog privileges for the identity that runs the job | In the project schema: create volumes, tables and functions, plus `EXECUTE` and `MANAGE` for the Prompt Registry. See [`setup.md`](setup.md#2-unity-catalog-setup) |
| Granting `USE CATALOG` to the app | Only a catalog owner, or someone with `MANAGE` on it, can. If the job cannot, it prints the statement for an admin to run |

## Clean-up

`databricks bundle destroy` removes what the bundle deployed. It does not remove what the job created: the Vector Search endpoint, the index, and the tables `sec_filings_parsed` and `sec_filings_chunks`. The evaluation datasets and the registered prompt are not bundle resources either. Drop them yourself, and do it before destroying the bundle, since a schema that still holds objects may not be deletable:

```bash
databricks vector-search-indexes delete-index <catalog>.<schema>.sec_filings_chunks_index --profile <profile>
databricks vector-search-endpoints delete-endpoint sec-research-agent-vs --profile <profile>
```

```sql
DROP TABLE IF EXISTS <catalog>.<schema>.sec_filings_chunks;
DROP TABLE IF EXISTS <catalog>.<schema>.sec_filings_parsed;
```

Delete the endpoint only if nothing else uses it. An endpoint is billed while it exists, whether or not it is queried.

If you handed an existing schema to the bundle (`scripts/bootstrap.sh --bind-existing-schema`), the bundle manages that schema from then on, and `bundle destroy` would delete it and its contents. To hand it back first, run `databricks bundle deployment unbind project_schema -t <target>`. The script never binds an existing schema unless you pass that flag; see [`setup.md`](setup.md#6-first-deploy).

## Troubleshooting

**`Could not download FinanceBench from GitHub`.** The task's compute has no outbound access, or GitHub was unreachable. Run the job again for a transient failure; files that did download are recorded and skipped. Otherwise use the [local download](#when-the-workspace-cannot-reach-github).

**`SKIP_DOWNLOAD is set but ... is missing`, or cited filings are not in the volume.** The upload did not finish or went to another volume. Run `scripts/load_financebench_local.py` again with the same `--catalog`, `--schema` and `--volume` the job uses.

**`Volume ... does not exist or is not readable`.** The bundle creates the volume. Run `databricks bundle deploy` before the job.

**The parse task fails on `ai_parse_document` or `ai_prep_search`.** The function is not available in the workspace's region or on its serverless compute. There is no alternative parser in this project.

**Some filings have no chunks.** Open `ingest_report.json` and the `error` column of `sec_filings_parsed`. Run the job again: failed filings are retried. If a filing the questions cite still has no chunks, the questions about it can't be answered from the index and will score low on correctness.

**`Vector Search endpoint ... is of type ...`.** `vector_search_endpoint` names an existing endpoint that is not STANDARD, and the agent's file-name filters need a STANDARD one. Point it at a STANDARD endpoint, or at a name that does not exist yet so the job creates one.

**The index is not ready after the wait.** The first sync embeds every chunk. Run `--only create_index` again; it picks up the sync in progress.

**`WARNING: the index embeds with ...`.** The index already existed with a different embedding endpoint. An index keeps its embedding model. To change it, delete the index and run `--only create_index+`.

**`Some grants failed`, or the app cannot list or search filings.** Run `--only grant_app_access` after the app is deployed and the index exists. If the message is about `USE CATALOG`, a catalog admin has to grant it; the task prints the statement.

**`Retrieval isn't configured` in a local run.** Set `CATALOG` and `SCHEMA` in `src/agents/default/.env`. The index and the volume default to `<CATALOG>.<SCHEMA>.sec_filings_chunks_index` and `<CATALOG>.<SCHEMA>.sec_filings`.
