"""FinanceBench corpus selection and download helpers.

Standard library only, so the same code runs in the setup job's notebooks
(download.py, parse_and_chunk.py) and on a laptop (scripts/load_financebench_local.py).

The corpus comes from https://github.com/patronus-ai/financebench at a pinned
commit: the filing PDFs under pdfs/ and two JSONL files under data/ (the 150
questions and a document index). Nothing from that repository is committed here;
it is downloaded at setup time.

Layout in the Unity Catalog volume (`<catalog>.<schema>.sec_filings`):

    <volume>/<FILING>.pdf                                   filing PDFs, at the root
    <volume>/_financebench/financebench_open_source.jsonl   the questions
    <volume>/_financebench/financebench_document_information.jsonl
    <volume>/_financebench/manifest.json                    what was downloaded, from which commit
    <volume>/_financebench/ingest_report.json               written by parse_and_chunk.py
"""

from __future__ import annotations

import hashlib
import http.client
import json
import random
import shutil
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REPO = "patronus-ai/financebench"
DEFAULT_REF = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
DEFAULT_PDF_LIMIT = 100

QUESTIONS_FILE = "financebench_open_source.jsonl"
DOC_INFO_FILE = "financebench_document_information.jsonl"
META_DIR = "_financebench"
MANIFEST_FILE = "manifest.json"
REPORT_FILE = "ingest_report.json"

# Sent with every download. Deliberately generic: no user or workspace details.
USER_AGENT = "financebench-loader"

# ai_parse_document limits per call.
MAX_PARSE_PAGES = 500
MAX_PARSE_BYTES = 100 * 1024 * 1024

LOCAL_LOADER = "scripts/load_financebench_local.py"


class DownloadError(RuntimeError):
    """A file could not be downloaded (after retries) or was not what was expected."""


# --- Names and paths ----------------------------------------------------------


def volume_path(volume: str) -> str:
    """'/Volumes/cat/sch/vol' for a three-part volume name (or an existing /Volumes path)."""
    volume = volume.strip().rstrip("/")
    if volume.startswith("/Volumes/"):
        return volume
    parts = volume.split(".")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Expected a volume as <catalog>.<schema>.<volume> or /Volumes/..., got '{volume}'.")
    return "/Volumes/" + "/".join(parts)


def sql_name(full_name: str) -> str:
    """Backtick-quote each part of a dotted Unity Catalog name: a.b.c -> `a`.`b`.`c`."""
    return ".".join("`" + part.replace("`", "``") + "`" for part in full_name.split("."))


def sql_str(value: str) -> str:
    """A Spark SQL string literal for `value`."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def raw_url(repo: str, ref: str, path: str) -> str:
    """URL of one file in a GitHub repository at a commit, branch or tag."""
    return f"https://raw.githubusercontent.com/{repo}/{ref}/{path.lstrip('/')}"


def pdf_name(doc_name: str) -> str:
    """FinanceBench doc_name -> file name in pdfs/ ('3M_2018_10K' -> '3M_2018_10K.pdf')."""
    return doc_name if doc_name.lower().endswith(".pdf") else f"{doc_name}.pdf"


def chunk_id(file_name: str, part: int, position: int) -> str:
    """Primary key of a chunk: '<file stem>-<part>-<position, 5 digits>'.

    Deterministic, so re-chunking a filing replaces its chunks instead of adding
    new ones. parse_and_chunk.py builds the same value in SQL.
    """
    stem = file_name[:-4] if file_name.lower().endswith(".pdf") else file_name
    return f"{stem}-{part}-{position:05d}"


# --- Selection ----------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cited_filings(questions: Iterable[Mapping]) -> list[str]:
    """File names of every filing the questions cite as evidence, sorted."""
    names = set()
    for question in questions:
        for evidence in question.get("evidence") or []:
            if evidence.get("doc_name"):
                names.add(pdf_name(evidence["doc_name"]))
    return sorted(names)


def parse_limit(value) -> int | None:
    """PDF_LIMIT as a number: None means every filing ('', '0', 'all', None)."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "0", "all", "none"):
        return None
    limit = int(text)
    if limit < 0:
        raise ValueError(f"PDF limit must be 0 (all) or a positive number, got {value!r}.")
    return limit or None


def select_filings(
    questions: Iterable[Mapping], doc_info: Iterable[Mapping], limit: int | None, seed: int = 0
) -> list[str]:
    """The filings to load: always every cited filing, topped up to `limit`.

    - limit None or 0: every filing in the document index.
    - limit at or below the number of cited filings: exactly the cited ones
      (the evaluation questions can't be answered without them).
    - otherwise: the cited filings plus a seeded random draw from the rest, so
      the same commit and limit always give the same corpus.
    """
    cited = cited_filings(questions)
    others = sorted({pdf_name(d["doc_name"]) for d in doc_info if d.get("doc_name")} - set(cited))
    if not limit:
        return sorted(cited + others)
    if limit <= len(cited):
        return cited
    extra = random.Random(seed).sample(others, min(limit - len(cited), len(others)))
    return sorted(cited + extra)


# --- Page ranges --------------------------------------------------------------


def split_page_ranges(page_count: int | None, max_pages: int = MAX_PARSE_PAGES) -> list[str | None]:
    """ai_parse_document `pageRange` values (1-indexed, inclusive) covering a document.

    [None] means "parse the whole document in one call": the document fits in one
    call, or its page count is unknown.
    """
    if not page_count or page_count <= max_pages:
        return [None]
    return [
        f"{start}-{min(start + max_pages - 1, page_count)}" for start in range(1, page_count + 1, max_pages)
    ]


def batches(items: Sequence, size: int) -> list[list]:
    size = max(1, int(size))
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


# --- Files --------------------------------------------------------------------


def file_size(path: str | Path) -> int | None:
    try:
        return Path(path).stat().st_size
    except OSError:
        return None


def is_pdf(path: str | Path) -> bool:
    """True if the file starts like a PDF (the %PDF marker may follow a few junk bytes)."""
    try:
        with open(path, "rb") as f:
            return b"%PDF" in f.read(1024)
    except OSError:
        return False


def copy_file(src: str | Path, dest: str | Path) -> int:
    """Copy with one sequential write (Unity Catalog volumes accept nothing else) and check the size."""
    with open(src, "rb") as fin, open(dest, "wb") as fout:
        shutil.copyfileobj(fin, fout, 1 << 20)
    size, copied = file_size(src), file_size(dest)
    if size != copied:
        raise DownloadError(f"{dest}: copied {copied} of {size} bytes")
    return size or 0


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(
    url: str,
    dest: str | Path,
    *,
    retries: int = 5,
    backoff: float = 2.0,
    timeout: float = 120,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Download `url` to `dest` and return the number of bytes written.

    Retries network errors, rate limits and server errors with exponential
    backoff. A 404 is not retried. A response shorter than its Content-Length
    counts as a failure, so a dropped connection never leaves a truncated file.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener(request, timeout=timeout) as response, open(partial, "wb") as out:
                expected = response.headers.get("Content-Length")
                shutil.copyfileobj(response, out, 1 << 20)
            size = partial.stat().st_size
            if expected and int(expected) != size:
                raise DownloadError(f"{url}: got {size} of {expected} bytes")
            partial.replace(dest)
            return size
        except urllib.error.HTTPError as e:
            if e.code == 404:
                partial.unlink(missing_ok=True)
                raise DownloadError(f"{url}: not found (HTTP 404). Check the repository, commit and file name.") from e
            last_error = e
        except (urllib.error.URLError, http.client.HTTPException, OSError, DownloadError) as e:
            last_error = e
        if attempt < retries:
            sleep(backoff * 2 ** (attempt - 1))
    partial.unlink(missing_ok=True)
    raise DownloadError(f"{url}: failed after {retries} attempts: {last_error}")


# --- Manifest -----------------------------------------------------------------


def manifest_entry(name: str, size: int, sha256: str, cited: bool) -> dict:
    return {"name": name, "bytes": size, "sha256": sha256, "cited": cited}


def manifest_files(manifest: Mapping | None) -> dict[str, dict]:
    return {entry["name"]: entry for entry in (manifest or {}).get("files") or []}


def read_manifest(path: str | Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def usable_manifest(manifest: Mapping | None, repo: str, ref: str) -> dict:
    """The manifest if it describes this repository and commit, else an empty one.

    Sizes recorded for another commit say nothing about this one, so a change of
    FINANCEBENCH_REF downloads everything again.
    """
    if manifest and manifest.get("repo") == repo and manifest.get("ref") == ref:
        return dict(manifest)
    return {}


def needs_download(name: str, manifest: Mapping | None, actual_size: int | None) -> bool:
    """Whether a selected file has to be downloaded.

    Only a file that is present with the size the manifest recorded is skipped.
    A file with no manifest entry may be a copy that was cut short, so it is
    downloaded again.
    """
    if not actual_size:
        return True
    entry = manifest_files(manifest).get(name)
    return entry is None or entry.get("bytes") != actual_size


def build_manifest(
    repo: str, ref: str, pdf_limit: int | None, selected: Sequence[str], cited: Sequence[str], files: Iterable[Mapping]
) -> dict:
    files = sorted(files, key=lambda entry: entry["name"])
    present = {entry["name"] for entry in files}
    return {
        "repo": repo,
        "ref": ref,
        "pdf_limit": pdf_limit or 0,
        "selected": len(selected),
        "cited": len(cited),
        "downloaded": len(present & set(selected)),
        "missing": sorted(set(selected) - present),
        "bytes": sum(entry["bytes"] for entry in files),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": list(files),
    }


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


# --- Download -----------------------------------------------------------------


def download_corpus(
    repo: str,
    ref: str,
    limit: int | None,
    pdf_dir: str | Path,
    meta_dir: str | Path,
    *,
    workers: int = 8,
    fetcher: Callable[[str, Path], int] = fetch,
    log: Callable[[str], None] = print,
) -> dict:
    """Download the questions, the document index and the selected filings.

    Each file is downloaded to a local temporary directory, checked, and then
    copied to `pdf_dir` / `meta_dir`, which can be a Unity Catalog volume path.
    Filings already present with the size recorded in the manifest are skipped,
    and nothing already in `pdf_dir` is ever deleted. The manifest is written
    even when some downloads fail, so a re-run only fetches what is missing.

    Returns the manifest. Raises DownloadError if anything could not be fetched.
    """
    pdf_dir, meta_dir = Path(pdf_dir), Path(meta_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="financebench_") as tmp:
        staging = Path(tmp)
        for name in (QUESTIONS_FILE, DOC_INFO_FILE):
            fetcher(raw_url(repo, ref, f"data/{name}"), staging / name)
            copy_file(staging / name, meta_dir / name)
        questions = load_jsonl(staging / QUESTIONS_FILE)
        doc_info = load_jsonl(staging / DOC_INFO_FILE)

        selected = select_filings(questions, doc_info, limit)
        cited = cited_filings(questions)
        cited_set = set(cited)
        previous = usable_manifest(read_manifest(meta_dir / MANIFEST_FILE), repo, ref)
        entries = manifest_files(previous)
        todo = [name for name in selected if needs_download(name, previous, file_size(pdf_dir / name))]
        log(
            f"{len(questions)} questions cite {len(cited)} filings. Selected {len(selected)} filings "
            f"({'all' if not limit else f'limit {limit}'}); {len(selected) - len(todo)} already in place, "
            f"{len(todo)} to download."
        )

        def download_one(name: str) -> dict:
            staged = staging / name
            size = fetcher(raw_url(repo, ref, f"pdfs/{name}"), staged)
            if not is_pdf(staged):
                raise DownloadError(f"{name}: the downloaded file is not a PDF")
            entry = manifest_entry(name, size, sha256_file(staged), name in cited_set)
            copy_file(staged, pdf_dir / name)
            staged.unlink(missing_ok=True)
            return entry

        failures: dict[str, str] = {}
        if todo:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = {pool.submit(download_one, name): name for name in todo}
                for done, future in enumerate(as_completed(futures), 1):
                    name = futures[future]
                    try:
                        entries[name] = future.result()
                    except Exception as e:  # recorded, reported below
                        entries.pop(name, None)
                        failures[name] = str(e)
                    if done % 10 == 0 or done == len(todo):
                        log(f"  {done}/{len(todo)} downloads finished")

    # Keep entries only for files that are really there (earlier, larger selections included).
    files = [entry for name, entry in entries.items() if file_size(pdf_dir / name) == entry.get("bytes")]
    manifest = build_manifest(repo, ref, limit, selected, cited, files)
    write_json(meta_dir / MANIFEST_FILE, manifest)

    if failures:
        detail = "; ".join(f"{name}: {error}" for name, error in sorted(failures.items())[:5])
        raise DownloadError(
            f"{len(failures)} of {len(todo)} downloads failed ({detail}). Files that did download are "
            "recorded in the manifest; run again to fetch the rest."
        )
    return manifest


def missing_cited(pdf_dir: str | Path, questions: Iterable[Mapping]) -> list[str]:
    """Cited filings that are not in `pdf_dir`."""
    return [name for name in cited_filings(questions) if not file_size(Path(pdf_dir) / name)]
