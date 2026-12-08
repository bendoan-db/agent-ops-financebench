"""Unit tests for the FinanceBench corpus helpers (no network, no workspace)."""

import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "src" / "data" / "financebench"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

import corpus  # noqa: E402

REPO, REF = "patronus-ai/financebench", "abc123"


def question(*doc_names):
    return {"question": "q", "evidence": [{"doc_name": name, "evidence_page_num": 1} for name in doc_names]}


# Three cited filings (one cited twice), seven that no question cites, one duplicate index row.
QUESTIONS = [question("3M_2018_10K"), question("AMD_2022_10K", "3M_2018_10K"), question("PEPSICO_2022_10K")]
DOC_INFO = [
    {"doc_name": name}
    for name in [
        "3M_2018_10K", "AMD_2022_10K", "PEPSICO_2022_10K",
        "3M_2017_10K", "3M_2019_10K", "AMD_2021_10K", "BOEING_2022_10K",
        "COSTCO_2021_10K", "NIKE_2023_10K", "PFIZER_2021_10K", "PFIZER_2021_10K",
    ]
]
CITED = ["3M_2018_10K.pdf", "AMD_2022_10K.pdf", "PEPSICO_2022_10K.pdf"]


# --- Selection ----------------------------------------------------------------


def test_cited_filings_are_sorted_distinct_file_names():
    assert corpus.cited_filings(QUESTIONS) == CITED
    assert corpus.cited_filings([{"question": "no evidence"}]) == []


@pytest.mark.parametrize("limit", [None, 0])
def test_select_without_a_limit_takes_every_filing(limit):
    selected = corpus.select_filings(QUESTIONS, DOC_INFO, limit)
    assert len(selected) == 10  # the duplicate index row counts once
    assert selected == sorted(selected)
    assert set(CITED) <= set(selected)


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_select_at_or_below_the_cited_count_takes_exactly_the_cited_filings(limit):
    assert corpus.select_filings(QUESTIONS, DOC_INFO, limit) == CITED


@pytest.mark.parametrize("limit", [4, 6, 9])
def test_select_tops_up_to_the_limit_and_always_keeps_cited(limit):
    selected = corpus.select_filings(QUESTIONS, DOC_INFO, limit)
    assert len(selected) == limit == len(set(selected))
    assert set(CITED) <= set(selected)
    assert selected == sorted(selected)


def test_select_is_deterministic_and_seeded():
    first = corpus.select_filings(QUESTIONS, DOC_INFO, 6)
    assert first == corpus.select_filings(list(reversed(QUESTIONS)), list(reversed(DOC_INFO)), 6)
    draws = {tuple(corpus.select_filings(QUESTIONS, DOC_INFO, 6, seed=seed)) for seed in range(20)}
    assert len(draws) > 1  # the seed decides which uncited filings are drawn


def test_select_limit_above_the_corpus_takes_everything():
    assert len(corpus.select_filings(QUESTIONS, DOC_INFO, 500)) == 10


def test_select_keeps_cited_filings_missing_from_the_document_index():
    selected = corpus.select_filings([question("ONLY_IN_QUESTIONS_2020_10K")], DOC_INFO, 0)
    assert "ONLY_IN_QUESTIONS_2020_10K.pdf" in selected


@pytest.mark.parametrize(
    "value, expected",
    [("100", 100), (100, 100), ("0", None), ("", None), (None, None), ("all", None), (" 84 ", 84)],
)
def test_parse_limit(value, expected):
    assert corpus.parse_limit(value) == expected


@pytest.mark.parametrize("value", ["-1", "many"])
def test_parse_limit_rejects_bad_values(value):
    with pytest.raises(ValueError):
        corpus.parse_limit(value)


# --- Names --------------------------------------------------------------------


def test_raw_url():
    assert (
        corpus.raw_url(REPO, REF, "pdfs/3M_2018_10K.pdf")
        == "https://raw.githubusercontent.com/patronus-ai/financebench/abc123/pdfs/3M_2018_10K.pdf"
    )
    assert corpus.raw_url(REPO, REF, "/data/x.jsonl").endswith("/abc123/data/x.jsonl")


def test_volume_path():
    assert corpus.volume_path("cat.sch.sec_filings") == "/Volumes/cat/sch/sec_filings"
    assert corpus.volume_path("/Volumes/cat/sch/sec_filings/") == "/Volumes/cat/sch/sec_filings"
    with pytest.raises(ValueError):
        corpus.volume_path("sch.sec_filings")


def test_sql_helpers():
    assert corpus.sql_name("my-cat.sch.tbl") == "`my-cat`.`sch`.`tbl`"
    assert corpus.sql_str("O'Reilly_2022_10K.pdf") == "'O\\'Reilly_2022_10K.pdf'"
    assert corpus.sql_str("a\\b") == "'a\\\\b'"


def test_chunk_id_is_stable_and_sortable():
    assert corpus.chunk_id("3M_2018_10K.pdf", 0, 12) == "3M_2018_10K-0-00012"
    assert corpus.chunk_id("MCDONALDS_8K_dated-2023-01-06.PDF", 1, 0) == "MCDONALDS_8K_dated-2023-01-06-1-00000"


# --- Page ranges --------------------------------------------------------------


@pytest.mark.parametrize(
    "pages, expected",
    [
        (None, [None]),
        (0, [None]),
        (1, [None]),
        (500, [None]),
        (501, ["1-500", "501-501"]),
        (730, ["1-500", "501-730"]),
        (1000, ["1-500", "501-1000"]),
        (1201, ["1-500", "501-1000", "1001-1201"]),
    ],
)
def test_split_page_ranges(pages, expected):
    assert corpus.split_page_ranges(pages) == expected


def test_split_page_ranges_cover_every_page_once():
    ranges = corpus.split_page_ranges(1234, max_pages=100)
    pages = [p for r in ranges for p in range(int(r.split("-")[0]), int(r.split("-")[1]) + 1)]
    assert pages == list(range(1, 1235))


def test_batches():
    assert corpus.batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert corpus.batches([], 8) == []
    assert corpus.batches([1, 2], 0) == [[1], [2]]


# --- Files and manifest -------------------------------------------------------


def test_is_pdf_and_sha256(tmp_path):
    pdf, junk_then_pdf, html = tmp_path / "a.pdf", tmp_path / "b.pdf", tmp_path / "c.pdf"
    pdf.write_bytes(b"%PDF-1.7\n...")
    junk_then_pdf.write_bytes(b"\xef\xbb\xbf\n%PDF-1.4\n...")
    html.write_bytes(b"<html>rate limited</html>")
    assert corpus.is_pdf(pdf) and corpus.is_pdf(junk_then_pdf)
    assert not corpus.is_pdf(html)
    assert not corpus.is_pdf(tmp_path / "missing.pdf")
    assert corpus.sha256_file(html) == hashlib.sha256(b"<html>rate limited</html>").hexdigest()
    assert corpus.file_size(pdf) == 12 and corpus.file_size(tmp_path / "missing.pdf") is None


def test_needs_download():
    manifest = {"files": [corpus.manifest_entry("a.pdf", 100, "x", True)]}
    assert not corpus.needs_download("a.pdf", manifest, 100)  # present, size as recorded
    assert corpus.needs_download("a.pdf", manifest, 99)  # present, wrong size
    assert corpus.needs_download("a.pdf", manifest, None)  # absent
    assert corpus.needs_download("a.pdf", manifest, 0)  # empty file
    assert corpus.needs_download("b.pdf", manifest, 100)  # present but never recorded: may be cut short
    assert corpus.needs_download("a.pdf", {}, 100)
    assert corpus.needs_download("a.pdf", None, 100)


def test_usable_manifest_requires_the_same_repo_and_commit():
    manifest = {"repo": REPO, "ref": REF, "files": []}
    assert corpus.usable_manifest(manifest, REPO, REF) == manifest
    assert corpus.usable_manifest(manifest, REPO, "other") == {}
    assert corpus.usable_manifest(manifest, "someone/else", REF) == {}
    assert corpus.usable_manifest({}, REPO, REF) == {}
    assert corpus.usable_manifest(None, REPO, REF) == {}


def test_build_manifest_counts_and_reports_missing():
    files = [corpus.manifest_entry("b.pdf", 20, "y", False), corpus.manifest_entry("a.pdf", 10, "x", True)]
    manifest = corpus.build_manifest(REPO, REF, 3, ["a.pdf", "b.pdf", "c.pdf"], ["a.pdf"], files)
    assert (manifest["repo"], manifest["ref"], manifest["pdf_limit"]) == (REPO, REF, 3)
    assert (manifest["selected"], manifest["cited"], manifest["downloaded"]) == (3, 1, 2)
    assert manifest["missing"] == ["c.pdf"]
    assert manifest["bytes"] == 30
    assert [f["name"] for f in manifest["files"]] == ["a.pdf", "b.pdf"]
    assert corpus.build_manifest(REPO, REF, None, [], [], [])["pdf_limit"] == 0


def test_read_manifest_tolerates_missing_and_broken_files(tmp_path):
    assert corpus.read_manifest(tmp_path / "nope.json") == {}
    (tmp_path / "bad.json").write_text("{not json")
    assert corpus.read_manifest(tmp_path / "bad.json") == {}


# --- fetch --------------------------------------------------------------------


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, content_length=None):
        super().__init__(body)
        self.headers = {} if content_length is None else {"Content-Length": str(content_length)}


def http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "error", {}, None)


def test_fetch_writes_the_file_and_sends_a_generic_user_agent(tmp_path):
    seen = []

    def opener(request, timeout):
        seen.append(request)
        return FakeResponse(b"%PDF-data", content_length=9)

    dest = tmp_path / "sub" / "a.pdf"
    assert corpus.fetch("https://example.invalid/a.pdf", dest, opener=opener) == 9
    assert dest.read_bytes() == b"%PDF-data"
    assert not dest.with_name("a.pdf.part").exists()
    assert seen[0].get_header("User-agent") == corpus.USER_AGENT


def test_fetch_retries_transient_failures(tmp_path):
    outcomes = [http_error(503), urllib.error.URLError("reset"), FakeResponse(b"abc", content_length=3)]
    sleeps = []

    def opener(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert corpus.fetch("https://example.invalid/a", tmp_path / "a", opener=opener, sleep=sleeps.append) == 3
    assert sleeps == [2.0, 4.0]  # exponential backoff between attempts


def test_fetch_retries_a_truncated_response(tmp_path):
    outcomes = [FakeResponse(b"ab", content_length=3), FakeResponse(b"abc", content_length=3)]
    dest = tmp_path / "a"
    assert corpus.fetch("https://example.invalid/a", dest, opener=lambda r, timeout: outcomes.pop(0), sleep=lambda s: None) == 3
    assert dest.read_bytes() == b"abc"


def test_fetch_does_not_retry_a_404(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append(request)
        raise http_error(404)

    with pytest.raises(corpus.DownloadError, match="404"):
        corpus.fetch("https://example.invalid/a", tmp_path / "a", opener=opener, sleep=lambda s: None)
    assert len(calls) == 1


def test_fetch_gives_up_after_the_retries(tmp_path):
    calls = []

    def opener(request, timeout):
        calls.append(request)
        raise urllib.error.URLError("no route to host")

    with pytest.raises(corpus.DownloadError, match="3 attempts"):
        corpus.fetch("https://example.invalid/a", tmp_path / "a", retries=3, opener=opener, sleep=lambda s: None)
    assert len(calls) == 3
    assert not (tmp_path / "a").exists() and not (tmp_path / "a.part").exists()


# --- download_corpus ----------------------------------------------------------


def jsonl(rows) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


class FakeGitHub:
    """Serves the fixture repository; records what was fetched."""

    def __init__(self, bad=(), not_pdf=()):
        self.fetched, self.bad, self.not_pdf = [], set(bad), set(not_pdf)

    def __call__(self, url, dest):
        prefix = f"https://raw.githubusercontent.com/{REPO}/{REF}/"
        assert url.startswith(prefix)
        path = url[len(prefix):]
        self.fetched.append(path)
        name = path.split("/")[-1]
        if name in self.bad:
            raise corpus.DownloadError(f"{url}: failed after 5 attempts")
        if path == f"data/{corpus.QUESTIONS_FILE}":
            body = jsonl(QUESTIONS)
        elif path == f"data/{corpus.DOC_INFO_FILE}":
            body = jsonl(DOC_INFO)
        elif name in self.not_pdf:
            body = b"<html>429</html>"
        else:
            body = b"%PDF-1.7 " + name.encode()
        Path(dest).write_bytes(body)
        return len(body)

    def pdfs(self):
        return sorted(path[len("pdfs/"):] for path in self.fetched if path.startswith("pdfs/"))


def test_download_corpus_writes_files_and_manifest(tmp_path):
    github, log = FakeGitHub(), []
    pdf_dir, meta_dir = tmp_path / "volume", tmp_path / "volume" / corpus.META_DIR
    manifest = corpus.download_corpus(REPO, REF, 5, pdf_dir, meta_dir, fetcher=github, log=log.append)

    selected = corpus.select_filings(QUESTIONS, DOC_INFO, 5)
    assert github.pdfs() == selected
    assert sorted(p.name for p in pdf_dir.glob("*.pdf")) == selected
    assert corpus.load_jsonl(meta_dir / corpus.QUESTIONS_FILE) == QUESTIONS
    assert corpus.load_jsonl(meta_dir / corpus.DOC_INFO_FILE) == DOC_INFO

    on_disk = corpus.read_manifest(meta_dir / corpus.MANIFEST_FILE)
    assert on_disk == manifest
    assert (manifest["repo"], manifest["ref"], manifest["pdf_limit"]) == (REPO, REF, 5)
    assert (manifest["selected"], manifest["cited"], manifest["downloaded"], manifest["missing"]) == (5, 3, 5, [])
    entries = corpus.manifest_files(manifest)
    assert sorted(entries) == selected
    assert {name for name, entry in entries.items() if entry["cited"]} == set(CITED)
    for name, entry in entries.items():
        assert entry["bytes"] == (pdf_dir / name).stat().st_size
        assert entry["sha256"] == corpus.sha256_file(pdf_dir / name)
    assert corpus.missing_cited(pdf_dir, QUESTIONS) == []
    assert any("5 to download" in line for line in log)


def test_download_corpus_second_run_downloads_nothing_and_keeps_other_files(tmp_path):
    pdf_dir, meta_dir = tmp_path / "volume", tmp_path / "volume" / corpus.META_DIR
    corpus.download_corpus(REPO, REF, 5, pdf_dir, meta_dir, fetcher=FakeGitHub(), log=lambda m: None)
    (pdf_dir / "MY_OWN_2024_10K.pdf").write_bytes(b"%PDF-own")

    github = FakeGitHub()
    manifest = corpus.download_corpus(REPO, REF, 5, pdf_dir, meta_dir, fetcher=github, log=lambda m: None)
    assert github.pdfs() == []
    assert manifest["downloaded"] == 5
    assert (pdf_dir / "MY_OWN_2024_10K.pdf").exists()  # nothing in the volume is ever deleted
    assert "MY_OWN_2024_10K.pdf" not in corpus.manifest_files(manifest)


def test_download_corpus_refetches_missing_changed_and_unrecorded_files(tmp_path):
    pdf_dir, meta_dir = tmp_path / "volume", tmp_path / "volume" / corpus.META_DIR
    corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=FakeGitHub(), log=lambda m: None)
    (pdf_dir / "3M_2018_10K.pdf").unlink()  # deleted
    (pdf_dir / "AMD_2022_10K.pdf").write_bytes(b"%PDF-cut")  # cut short

    github = FakeGitHub()
    corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=github, log=lambda m: None)
    assert github.pdfs() == ["3M_2018_10K.pdf", "AMD_2022_10K.pdf"]

    # No manifest: files in the volume can't be checked, so they are fetched again.
    (meta_dir / corpus.MANIFEST_FILE).unlink()
    unrecorded = FakeGitHub()
    corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=unrecorded, log=lambda m: None)
    assert unrecorded.pdfs() == CITED

    # Another commit: recorded sizes say nothing about it, so everything is fetched again.
    other = FakeGitHub()
    other_ref = "def456"

    def fetch_other(url, dest):
        return other(url.replace(f"/{other_ref}/", f"/{REF}/"), dest)

    manifest = corpus.download_corpus(REPO, other_ref, 3, pdf_dir, meta_dir, fetcher=fetch_other, log=lambda m: None)
    assert other.pdfs() == CITED
    assert manifest["ref"] == other_ref


def test_download_corpus_growing_the_limit_only_fetches_the_new_filings(tmp_path):
    pdf_dir, meta_dir = tmp_path / "volume", tmp_path / "volume" / corpus.META_DIR
    corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=FakeGitHub(), log=lambda m: None)
    github = FakeGitHub()
    manifest = corpus.download_corpus(REPO, REF, 0, pdf_dir, meta_dir, fetcher=github, log=lambda m: None)
    assert len(github.pdfs()) == 7 and not set(github.pdfs()) & set(CITED)
    assert manifest["downloaded"] == 10 and manifest["pdf_limit"] == 0


def test_download_corpus_records_what_worked_when_a_download_fails(tmp_path):
    pdf_dir, meta_dir = tmp_path / "volume", tmp_path / "volume" / corpus.META_DIR
    github = FakeGitHub(bad={"AMD_2022_10K.pdf"}, not_pdf={"PEPSICO_2022_10K.pdf"})
    with pytest.raises(corpus.DownloadError, match="2 of 3 downloads failed"):
        corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=github, log=lambda m: None)

    manifest = corpus.read_manifest(meta_dir / corpus.MANIFEST_FILE)
    assert sorted(corpus.manifest_files(manifest)) == ["3M_2018_10K.pdf"]
    assert manifest["missing"] == ["AMD_2022_10K.pdf", "PEPSICO_2022_10K.pdf"]
    assert not (pdf_dir / "PEPSICO_2022_10K.pdf").exists()  # a non-PDF payload never reaches the volume
    assert corpus.missing_cited(pdf_dir, QUESTIONS) == ["AMD_2022_10K.pdf", "PEPSICO_2022_10K.pdf"]

    # The re-run fetches only what is missing.
    retry = FakeGitHub()
    corpus.download_corpus(REPO, REF, 3, pdf_dir, meta_dir, fetcher=retry, log=lambda m: None)
    assert retry.pdfs() == ["AMD_2022_10K.pdf", "PEPSICO_2022_10K.pdf"]


def test_download_corpus_fails_fast_when_the_questions_are_unreachable(tmp_path):
    github = FakeGitHub(bad={corpus.QUESTIONS_FILE})
    with pytest.raises(corpus.DownloadError):
        corpus.download_corpus(REPO, REF, 3, tmp_path / "v", tmp_path / "v" / corpus.META_DIR, fetcher=github)
    assert github.pdfs() == []


def test_selection_on_the_pinned_commit_shape():
    """84 cited filings out of 360: a limit of 100 adds 16, as the setup job's default does."""
    questions = [question(f"CITED_{i:03d}_10K") for i in range(84)]
    doc_info = [{"doc_name": f"CITED_{i:03d}_10K"} for i in range(84)] + [
        {"doc_name": f"OTHER_{i:03d}_10K"} for i in range(276)
    ]
    selected = corpus.select_filings(questions, doc_info, 100)
    assert len(selected) == 100
    assert sum(name.startswith("CITED_") for name in selected) == 84
