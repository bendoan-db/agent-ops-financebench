"""Register the agent's system prompt in the MLflow Prompt Registry.

Run from src/agents/default:

    uv run python prompts/register.py                              # -> alias "candidate"
    uv run python prompts/register.py --no-alias --print-version   # PR checks: prints the version

Registers prompts/system_prompt.md as a new version of SYSTEM_PROMPT_NAME, unless a
version with exactly that text already exists, in which case that version is reused.
Then points --alias at it. Keying on the text means a prompt registered by a PR check
is the same version the deploy evaluates and promotes after the merge.

PR checks pass --no-alias: they register the branch's prompt so that it can be
evaluated as a registry version (the `registered_prompt` gate requires one), without
moving any alias that an app or another pipeline reads.

The first registration with an alias also sets "production" so the app has a version
to serve. That is how a new environment gets its prompt: the financebench_setup job
runs this script as its register_prompt task (src/data/financebench/register_prompt.py
calls main()). Promotion to production after that is the eval harness's job
(PROMOTE_PROMPT=true) or manual:

    uv run python prompts/register.py --promote <version>     # production -> <version>
    uv run python prompts/register.py --rollback              # production -> previous
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(AGENT_DIR / ".env", override=False)

import mlflow  # noqa: E402

from prompt_registry import (  # noqa: E402
    CANDIDATE_ALIAS,
    PREVIOUS_ALIAS,
    PRODUCTION_ALIAS,
    SYSTEM_PROMPT_FILE,
    alias_version,
    bundled_system_prompt,
    promote,
    register_if_changed,
    system_prompt_name,
    use_uc_prompt_registry,
)


def find_version_with_text(name: str, text: str):
    """Newest registered version of `name` whose template is exactly `text`, or None."""
    use_uc_prompt_registry()
    client = mlflow.MlflowClient()
    match, token = None, None
    try:
        while True:
            page = client.search_prompt_versions(name, page_token=token)
            for pv in page:
                if pv.template == text and (match is None or int(pv.version) > int(match.version)):
                    match = pv
            token = getattr(page, "token", None) or getattr(page, "next_page_token", None)
            if not token:
                return match
    except Exception as e:
        if "NOT_FOUND" in str(e) or "does not exist" in str(e).lower():
            return None
        raise


def _git(*args: str) -> str | None:
    """Output of a git command, or None where there is no git or no checkout
    (e.g. the financebench_setup job, which runs from the bundle's deployed files)."""
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip() or None
    except Exception:
        return None


def main(argv: list[str] | None = None) -> None:
    """Register the prompt. `argv` defaults to the command line; a notebook passes a list."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default=system_prompt_name(), help="UC prompt name (default: $SYSTEM_PROMPT_NAME)")
    parser.add_argument("--alias", default=CANDIDATE_ALIAS, help="alias to point at the registered version")
    parser.add_argument("--no-alias", action="store_true", help="register only; move no alias (PR checks)")
    parser.add_argument("--print-version", action="store_true",
                        help="print only the version number on stdout; messages go to stderr")
    parser.add_argument("--message", help="commit message (default: last git commit subject)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--promote", type=int, metavar="VERSION", help=f"point '{PRODUCTION_ALIAS}' at VERSION")
    group.add_argument("--rollback", action="store_true", help=f"point '{PRODUCTION_ALIAS}' back at '{PREVIOUS_ALIAS}'")
    args = parser.parse_args(argv)
    if not args.name:
        parser.error("set SYSTEM_PROMPT_NAME (e.g. in .env) or pass --name <catalog>.<schema>.default_system_prompt")

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "databricks")

    if args.promote or args.rollback:
        target = args.promote or alias_version(args.name, PREVIOUS_ALIAS)
        if target is None:
            sys.exit(f"No '{PREVIOUS_ALIAS}' version to roll back to for {args.name}.")
        replaced = promote(args.name, target)
        print(f"{args.name}@{PRODUCTION_ALIAS}: {replaced} -> {target}" if replaced else
              f"{args.name}@{PRODUCTION_ALIAS} -> {target}")
        return

    sha = _git("rev-parse", "HEAD")
    tags = {"source_file": str(SYSTEM_PROMPT_FILE.relative_to(AGENT_DIR.parents[2]))}
    if sha:
        tags["git_sha"] = sha
    message = args.message or _git("log", "-1", "--format=%s") or "Update system prompt"

    log = sys.stderr if args.print_version else sys.stdout
    text = bundled_system_prompt()
    version, created = find_version_with_text(args.name, text), False
    if version is None:  # no version has this text (so the newest doesn't either)
        version, created = register_if_changed(args.name, text, message, tags)
    print(f"{'Registered new' if created else 'Already registered, reusing'} version {version.version} "
          f"of {args.name}", file=log)

    if not args.no_alias:
        mlflow.genai.set_prompt_alias(name=args.name, alias=args.alias, version=int(version.version))
        print(f"  {args.alias} -> v{version.version}", file=log)
        if alias_version(args.name, PRODUCTION_ALIAS) is None:
            promote(args.name, version.version)
            print(f"  {PRODUCTION_ALIAS} -> v{version.version} (first registration)", file=log)
    if args.print_version:
        print(version.version)


if __name__ == "__main__":
    main()
