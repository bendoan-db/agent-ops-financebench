#!/usr/bin/env bash
# Bootstrap sec_research_agent in a Databricks workspace.
#
#   scripts/bootstrap.sh --profile <cli-profile> [--catalog <catalog>] [options]
#
# One command from a fresh clone to a working agent on the FinanceBench corpus:
#
#   1. checks the CLI, authentication, the catalog and the model endpoints
#   2. deploys the bundle (schema, volumes, jobs, experiment, app)
#   3. runs the `financebench_setup` job: downloads the filing PDFs into the
#      `sec_filings` volume, parses and chunks them, creates the Vector Search
#      index, builds the evaluation datasets, registers the system prompt and
#      grants the app access
#   4. starts the app
#   5. runs a 10-question evaluation as a smoke test
#
# Every step is safe to repeat: re-running skips what is already done. Needs the
# Databricks CLI and python3 on this machine; everything else runs in the workspace.
#
# Options:
#   --profile NAME      Databricks CLI profile to deploy with (required)
#   --target NAME       bundle target (default: dev)
#   --catalog NAME      Unity Catalog to use, saved to the git-ignored
#                       .databricks/bundle/<target>/variable-overrides.json
#   --schema NAME       schema to use (default: sec_research_agent), saved the same way
#   --pdf-limit N       number of filings to load (default: 100; 0 = all 360 in the index file).
#                       The 84 filings the evaluation questions cite are always included
#   --local-download    download the filings on this machine and upload them, for
#                       workspaces whose serverless compute cannot reach GitHub
#   --bind-existing-schema
#                       if the schema already exists (for example an admin created
#                       it), hand it to this bundle. The bundle then manages it:
#                       `databricks bundle destroy` would delete it and its contents
#   --skip-app          do not start the app
#   --skip-eval         do not run the smoke evaluation
#   -h, --help          show this help
set -euo pipefail

TARGET="dev"
PROFILE=""
CATALOG=""
SCHEMA=""
PDF_LIMIT=""
LOCAL_DOWNLOAD="false"
BIND_SCHEMA="false"
SKIP_APP="false"
SKIP_EVAL="false"
MIN_CLI_VERSION="0.295.0"

usage() { sed -n '2,36p' "$0" | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 1; }
step() { echo; echo "==> $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift 2 ;;
    --target) TARGET="${2:-}"; shift 2 ;;
    --catalog) CATALOG="${2:-}"; shift 2 ;;
    --schema) SCHEMA="${2:-}"; shift 2 ;;
    --pdf-limit) PDF_LIMIT="${2:-}"; shift 2 ;;
    --local-download) LOCAL_DOWNLOAD="true"; shift ;;
    --bind-existing-schema) BIND_SCHEMA="true"; shift ;;
    --skip-app) SKIP_APP="true"; shift ;;
    --skip-eval) SKIP_EVAL="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die "unknown option: $1" ;;
  esac
done

[ -n "$PROFILE" ] || { usage >&2; die "--profile is required (list profiles with: databricks auth profiles)"; }
command -v databricks >/dev/null || die "the Databricks CLI is not installed: https://docs.databricks.com/dev-tools/cli/install"
command -v python3 >/dev/null || die "python3 is required"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Read one value from JSON on stdin: json_get a.b.c  (empty string if missing).
json_get() {
  python3 -c '
import json, sys
node = json.load(sys.stdin)
for key in sys.argv[1].split("."):
    node = node.get(key) if isinstance(node, dict) else None
    if node is None:
        break
print("" if node is None else node)
' "$1"
}

dbx() { databricks "$@" --profile "$PROFILE"; }

# --- 1. CLI and authentication ----------------------------------------------
step "1/7 Checking the Databricks CLI and authentication"
cli_version="$(databricks --version | sed -E 's/.*v([0-9]+\.[0-9]+\.[0-9]+).*/\1/')"
python3 - "$cli_version" "$MIN_CLI_VERSION" <<'PY' || die "Databricks CLI v$cli_version is too old; upgrade to v$MIN_CLI_VERSION or later"
import sys
have, need = (tuple(int(p) for p in v.split(".")) for v in sys.argv[1:3])
sys.exit(0 if have >= need else 1)
PY
user="$(dbx current-user me -o json | json_get userName)" \
  || die "profile '$PROFILE' is not authenticated; run: databricks auth login --profile $PROFILE"
echo "CLI v$cli_version, profile '$PROFILE', user $user"

# --- 2. Catalog / schema overrides -------------------------------------------
if [ -n "$CATALOG" ] || [ -n "$SCHEMA" ]; then
  step "2/7 Saving variable overrides for target '$TARGET'"
  overrides=".databricks/bundle/$TARGET/variable-overrides.json"
  mkdir -p "$(dirname "$overrides")"
  python3 - "$overrides" "$CATALOG" "$SCHEMA" <<'PY'
import json, sys
from pathlib import Path

path, catalog, schema = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
values = json.loads(path.read_text()) if path.exists() else {}
if catalog:
    values["catalog"] = catalog
if schema:
    values["schema"] = schema
path.write_text(json.dumps(values, indent=2) + "\n")
print(f"{path}: {values}")
PY
else
  step "2/7 No --catalog or --schema given; using the bundle's values for target '$TARGET'"
fi

# --- 3. Validate and preflight ------------------------------------------------
step "3/7 Validating the bundle and checking the workspace"
bundle_json="$(dbx bundle validate -t "$TARGET" -o json)" || die "bundle validation failed (see above)"
var() { echo "$bundle_json" | json_get "variables.$1.value"; }
CATALOG="$(var catalog)"
SCHEMA="$(var schema)"
LLM_ENDPOINT="$(var llm_endpoint)"
EMBEDDING_ENDPOINT="$(var vector_search_embedding_endpoint)"
APP_NAME="$(var app_name)"
INDEX="$(var vector_search_index)"
echo "catalog.schema : $CATALOG.$SCHEMA"
echo "app            : $APP_NAME"
echo "chat model     : $LLM_ENDPOINT"
echo "embeddings     : $EMBEDDING_ENDPOINT"
echo "index          : $INDEX"

if ! [[ "$APP_NAME" =~ ^[a-z0-9-]{2,30}$ ]]; then
  die "app name '$APP_NAME' must be 2-30 lowercase letters, digits or hyphens. Set a shorter one:
  add \"app_name\": \"<name>\" to .databricks/bundle/$TARGET/variable-overrides.json"
fi
dbx catalogs get "$CATALOG" >/dev/null 2>&1 || die "catalog '$CATALOG' does not exist or you cannot use it.
  Create it (CREATE CATALOG $CATALOG) or pass an existing one with --catalog <name>."
for endpoint in "$LLM_ENDPOINT" "$EMBEDDING_ENDPOINT"; do
  dbx serving-endpoints get "$endpoint" >/dev/null 2>&1 || die "serving endpoint '$endpoint' is not available in this workspace.
  List what is: databricks serving-endpoints list --profile $PROFILE
  Then set llm_endpoint (databricks.yml) or vector_search_embedding_endpoint (resources/vector_search.yml)."
done

# The app is built from each agent's uv.lock, which records the package index the
# lock was resolved against. If that is not the public index, the app's build
# only works where the app runtime can reach that host; say so before deploying,
# because the failure itself ("Error installing packages") does not.
for lock in src/agents/*/uv.lock; do
  [ -f "$lock" ] || continue
  other_hosts="$(grep -o 'registry = "https://[^/"]*' "$lock" | sed 's|.*https://||' | sort -u | grep -v '^pypi\.org$' || true)"
  if [ -n "$other_hosts" ]; then
    echo "WARNING: $lock pins packages to $(echo $other_hosts), not the public index (pypi.org)."
    echo "  The app's deployment fails with 'Error installing packages' if the workspace cannot reach it."
    echo "  Fix: regenerate the lock against https://pypi.org/simple (docs/setup.md, Troubleshooting)."
  fi
done

# A schema that already exists but was not created by this bundle (for example
# one an admin pre-created) can't be deployed as is: the deploy would try to
# create it again. Handing it to the bundle is the deployer's decision, because
# `bundle destroy` would then delete the schema and everything in it.
if dbx schemas get "$CATALOG.$SCHEMA" >/dev/null 2>&1; then
  managed="$(dbx bundle summary -t "$TARGET" -o json 2>/dev/null | json_get resources.schemas.project_schema.id || true)"
  if [ -z "$managed" ]; then
    if [ "$BIND_SCHEMA" = "true" ]; then
      echo "Schema $CATALOG.$SCHEMA already exists; binding it to this bundle (--bind-existing-schema)."
      echo "NOTE: the bundle now manages this schema, and 'databricks bundle destroy' would delete it."
      dbx bundle deployment bind project_schema "$CATALOG.$SCHEMA" -t "$TARGET" --auto-approve
    else
      die "schema $CATALOG.$SCHEMA already exists and is not managed by this bundle. Either
  - use a schema the bundle creates: --schema <new_name>, or
  - hand the existing schema to the bundle: re-run with --bind-existing-schema
    (the bundle then manages it; 'databricks bundle destroy' would delete it and its contents)."
    fi
  fi
fi

# --- 4. Deploy ----------------------------------------------------------------
step "4/7 Deploying the bundle to target '$TARGET'"
dbx bundle deploy -t "$TARGET"

# --- 5. Data, index, evaluation datasets, prompt, grants ------------------------
step "5/7 Loading FinanceBench: filings, index, evaluation datasets, prompt (this is the long step)"
params=()
[ -z "$PDF_LIMIT" ] || params+=("PDF_LIMIT=$PDF_LIMIT")
if [ "$LOCAL_DOWNLOAD" = "true" ]; then
  local_args=(--profile "$PROFILE" --catalog "$CATALOG" --schema "$SCHEMA")
  [ -z "$PDF_LIMIT" ] || local_args+=(--pdf-limit "$PDF_LIMIT")
  python3 scripts/load_financebench_local.py "${local_args[@]}"
  params+=("SKIP_DOWNLOAD=true")
fi
if [ ${#params[@]} -gt 0 ]; then
  dbx bundle run financebench_setup -t "$TARGET" --params "$(IFS=,; echo "${params[*]}")"
else
  dbx bundle run financebench_setup -t "$TARGET"
fi

# --- 6. App ---------------------------------------------------------------------
if [ "$SKIP_APP" = "true" ]; then
  step "6/7 Skipping the app start (--skip-app)"
else
  step "6/7 Starting the app '$APP_NAME'"
  dbx bundle run default -t "$TARGET"
fi

# --- 7. Smoke evaluation --------------------------------------------------------
if [ "$SKIP_EVAL" = "true" ]; then
  step "7/7 Skipping the smoke evaluation (--skip-eval)"
else
  step "7/7 Smoke evaluation on the 10-question sample (a pilot: reported, never gated)"
  dbx bundle run default_eval -t "$TARGET" --params "EVAL_DATASET=$CATALOG.$SCHEMA.finance_research_sample"
fi

echo
echo "Done. sec_research_agent is set up in $CATALOG.$SCHEMA (target '$TARGET')."
echo "  Filings volume      : /Volumes/$CATALOG/$SCHEMA/sec_filings"
echo "  Vector Search index : $INDEX"
echo "  Evaluation datasets : $CATALOG.$SCHEMA.finance_research_full / finance_research_sample"
echo "  App                 : databricks apps get $APP_NAME --profile $PROFILE"
echo "  Full evaluation     : databricks bundle run default_eval -t $TARGET --profile $PROFILE"
