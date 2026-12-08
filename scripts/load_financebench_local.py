#!/usr/bin/env python3
"""Download FinanceBench on this machine and upload it to the sec_filings volume.

Use this when the workspace's serverless compute cannot reach GitHub, so the
`download` task of the financebench_setup job fails. It does the same thing from
here: downloads the questions and the selected filings (every filing the
questions cite, topped up to --pdf-limit) from the pinned commit, then copies
them to the volume with the Databricks CLI.

    python3 scripts/load_financebench_local.py --profile <profile> --catalog <catalog>

Then run the rest of the setup job without its download step:

    databricks bundle run financebench_setup -t dev --profile <profile> --params SKIP_DOWNLOAD=true

Deploy the bundle first (`databricks bundle deploy`): it creates the volume.
Needs Python 3.9+ and the Databricks CLI; no other packages. Downloads are kept
in --workdir (git-ignored), so a second run only fetches what is missing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src" / "data" / "financebench"))

import corpus  # noqa: E402


def run_cli(args: list[str], profile: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["databricks", *args, "--profile", profile], check=check, text=True, capture_output=not check)


def stage_upload(workdir: Path, selected: list[str], manifest: dict) -> Path:
    """A directory laid out like the volume, holding only the selected filings.

    The download directory can hold filings from an earlier, larger selection;
    staging keeps the upload to what was asked for. Files are hard-linked where
    the file system allows it, so nothing is duplicated on disk.
    """
    upload = workdir / "upload"
    shutil.rmtree(upload, ignore_errors=True)
    (upload / corpus.META_DIR).mkdir(parents=True)
    for name in selected:
        source, target = workdir / "pdfs" / name, upload / name
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    for name in (corpus.QUESTIONS_FILE, corpus.DOC_INFO_FILE):
        shutil.copyfile(workdir / corpus.META_DIR / name, upload / corpus.META_DIR / name)
    entries = corpus.manifest_files(manifest)
    corpus.write_json(
        upload / corpus.META_DIR / corpus.MANIFEST_FILE,
        corpus.build_manifest(
            manifest["repo"],
            manifest["ref"],
            manifest["pdf_limit"],
            selected,
            [name for name in selected if entries[name]["cited"]],
            [entries[name] for name in selected],
        ),
    )
    return upload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, help="Databricks CLI profile of the target workspace")
    parser.add_argument("--catalog", required=True, help="Unity Catalog catalog of the project")
    parser.add_argument("--schema", default="sec_research_agent", help="project schema (default: %(default)s)")
    parser.add_argument("--volume", default="sec_filings", help="volume for the filings (default: %(default)s)")
    parser.add_argument("--repo", default=corpus.DEFAULT_REPO, help="GitHub repository (default: %(default)s)")
    parser.add_argument("--ref", default=corpus.DEFAULT_REF, help="commit, tag or branch (default: the pinned commit)")
    parser.add_argument(
        "--pdf-limit",
        default=str(corpus.DEFAULT_PDF_LIMIT),
        help="number of filings to load; the cited ones are always included; 0 = all (default: %(default)s)",
    )
    parser.add_argument("--workdir", default=".financebench_cache", help="local download directory (default: %(default)s)")
    parser.add_argument("--target", default="dev", help="bundle target, used only in the printed follow-up command")
    args = parser.parse_args(argv)

    if shutil.which("databricks") is None:
        sys.exit("The Databricks CLI (`databricks`) is not on PATH. Install it, then run this again.")

    volume = f"{args.catalog}.{args.schema}.{args.volume}"
    volume_uri = "dbfs:" + corpus.volume_path(volume)
    if run_cli(["volumes", "read", volume], args.profile, check=False).returncode != 0:
        sys.exit(
            f"Volume {volume} was not found with profile '{args.profile}'. Deploy the bundle first "
            f"(`databricks bundle deploy -t {args.target} --profile {args.profile}`); it creates the volume."
        )

    workdir = Path(args.workdir)
    pdf_dir, meta_dir = workdir / "pdfs", workdir / corpus.META_DIR
    print(f"Downloading https://github.com/{args.repo} @ {args.ref} to {workdir}/")
    try:
        manifest = corpus.download_corpus(args.repo, args.ref, corpus.parse_limit(args.pdf_limit), pdf_dir, meta_dir)
    except corpus.DownloadError as e:
        sys.exit(f"Download failed: {e}")
    selected = corpus.select_filings(
        corpus.load_jsonl(meta_dir / corpus.QUESTIONS_FILE),
        corpus.load_jsonl(meta_dir / corpus.DOC_INFO_FILE),
        corpus.parse_limit(args.pdf_limit),
    )
    upload = stage_upload(workdir, selected, manifest)
    size_mb = sum(corpus.file_size(upload / name) or 0 for name in selected) / 1e6
    print(f"Selected {len(selected)} filings ({size_mb:,.0f} MB).")

    # `fs cp -r` copies the files inside the source directory into the target
    # directory, keeping sub-directories: PDFs land at the volume root, the JSONL
    # files and the manifest under _financebench/.
    print(f"Uploading to {volume_uri}/")
    try:
        run_cli(["fs", "cp", "-r", str(upload), f"{volume_uri}/", "--overwrite"], args.profile)
    except subprocess.CalledProcessError as e:
        sys.exit(f"Upload failed (databricks fs cp exited with {e.returncode}). Fix the cause above and run this again.")
    shutil.rmtree(upload, ignore_errors=True)

    print("Done. Now run the setup job without its download step:")
    print(
        f"  databricks bundle run financebench_setup -t {args.target} --profile {args.profile} "
        "--params SKIP_DOWNLOAD=true"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
