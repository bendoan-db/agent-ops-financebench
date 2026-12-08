"""Unit tests for the eval harness: data mapping, filing recall, gates."""

import json
from types import SimpleNamespace

import pytest
from financebench import (
    expected_filing_recall,
    filing_name,
    sample_records,
    to_eval_records,
)
from utils import apply_gates, final_response_text, find_champion

FILINGS = "/Volumes/cat/sch/sec_filings"

# One row of FinanceBench's financebench_open_source.jsonl (the fields the harness uses,
# plus one it ignores).
ROW = {
    "financebench_id": "financebench_id_03029",
    "company": "3M",
    "doc_name": "3M_2018_10K",
    "question": "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
    "answer": "$1577.00",
    "evidence": [
        {
            "evidence_text": "Purchases of property, plant and equipment (PP&E) (1,577)",
            "doc_name": "3M_2018_10K",
            "evidence_page_num": 59,
            "evidence_text_full_page": "3M Company and Subsidiaries\nConsolidated Statement of Cash Flows ...",
        }
    ],
}


def records_for(*rows):
    return to_eval_records(rows, FILINGS)


def test_filing_name():
    assert filing_name("3M_2018_10K") == "3M_2018_10K.pdf"
    assert filing_name("MCDONALDS_8K_dated-2023-01-06") == "MCDONALDS_8K_dated-2023-01-06.pdf"
    assert filing_name("PEPSICO_2022_10K.pdf") == "PEPSICO_2022_10K.pdf"  # already a file name


def test_to_eval_records_shape():
    [record] = records_for(ROW)
    assert record == {
        "inputs": {"input": [{"role": "user", "content": ROW["question"]}]},
        "expectations": {
            "expected_response": "$1577.00",
            "expected_retrieved_context": [
                {
                    "content": "Purchases of property, plant and equipment (PP&E) (1,577)",
                    "doc_uri": "/Volumes/cat/sch/sec_filings/3M_2018_10K.pdf",
                }
            ],
            "expected_filings": ["3M_2018_10K.pdf"],
        },
    }
    # A trailing slash on the filings path doesn't double up in doc_uri.
    assert to_eval_records([ROW], FILINGS + "/") == [record]


def test_to_eval_records_lists_each_evidence_filing_once():
    evidence = [
        {"evidence_text": "a", "doc_name": "3M_2018_10K", "evidence_page_num": 59},
        {"evidence_text": "b", "doc_name": "3M_2018_10K", "evidence_page_num": 61},
        {"evidence_text": "c", "doc_name": "3M_2017_10K", "evidence_page_num": 3},
    ]
    [record] = records_for({**ROW, "evidence": evidence})
    exp = record["expectations"]
    assert exp["expected_filings"] == ["3M_2017_10K.pdf", "3M_2018_10K.pdf"]
    # A dataset stores only these two fields per item; anything else would be
    # dropped on write and make the record look changed on every build.
    assert all(set(c) == {"content", "doc_uri"} for c in exp["expected_retrieved_context"])


def test_to_eval_records_without_evidence_expects_the_questions_filing():
    [record] = records_for({**ROW, "evidence": []})
    assert record["expectations"]["expected_retrieved_context"] == []
    assert record["expectations"]["expected_filings"] == ["3M_2018_10K.pdf"]


def test_sample_records_is_deterministic_subset():
    records = records_for(*[{**ROW, "question": f"q{i}"} for i in range(20)])
    a, b = sample_records(records, 5), sample_records(records, 5)
    assert a == b and len(a) == 5
    assert sample_records(records, None) is records


def _trace_with_retrieved(*file_names):
    span = SimpleNamespace(outputs=[{"page_content": "x", "metadata": {"file_name": f}} for f in file_names])
    return SimpleNamespace(search_spans=lambda span_type=None: [span])


def test_expected_filing_recall():
    expectations = {"expected_filings": ["3M_2018_10K.pdf", "3M_2017_10K.pdf"]}
    feedback = expected_filing_recall(trace=_trace_with_retrieved("3M_2018_10K.pdf", "3M_2021_10K.pdf"), expectations=expectations)
    assert feedback.value == 0.5
    assert "3M_2017_10K.pdf" in feedback.rationale


def test_final_response_text_takes_last_assistant_message():
    response = {"output": [
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me search."}]},
        {"type": "function_call", "name": "search_sec_filings", "arguments": "{}"},
        {"type": "function_call_output", "output": "..."},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "$1,577 million"}]},
    ]}
    assert final_response_text(response) == "$1,577 million"


GATES = {"block": [{"safety": {"floor": 0.95}}], "warn": [{"correctness": {"tolerance": 0.05}}], "info": ["fluency"]}
NAMES = {"safety": "safety", "correctness": "correctness", "fluency": "fluency"}


def test_gates_pass_on_pass_rate_scale():
    passed, _ = apply_gates(GATES, {"safety/mean": 1.0, "correctness/mean": 0.7, "fluency/mean": 1.0}, None, NAMES)
    assert passed


def test_gates_block_floor_fails():
    passed, report = apply_gates(GATES, {"safety/mean": 0.9, "correctness/mean": 0.7}, None, NAMES)
    assert not passed and any("FAIL  safety" in line for line in report)


def test_gates_missing_block_metric_fails():
    passed, report = apply_gates(GATES, {"correctness/mean": 0.7}, None, NAMES)
    assert not passed and any("FAIL  safety" in line for line in report)


def test_gates_warn_regression_beyond_tolerance_fails():
    champion = {"metrics.safety/mean": 1.0, "metrics.correctness/mean": 0.80}
    passed, _ = apply_gates(GATES, {"safety/mean": 1.0, "correctness/mean": 0.70}, champion, NAMES)
    assert not passed
    passed, _ = apply_gates(GATES, {"safety/mean": 1.0, "correctness/mean": 0.77}, champion, NAMES)
    assert passed  # within 5% of champion


def test_gates_use_registered_scorer_metric_names():
    # A scorer registered as "relevance" reports relevance/mean, not relevance_to_query/mean
    gates = {"warn": [{"relevance": {"tolerance": 0.05}}]}
    _, report = apply_gates(gates, {"relevance/mean": 1.0}, None, {"relevance": "relevance"})
    assert report[0].startswith("  PASS  relevance")


def test_find_champion_filters_by_dataset(monkeypatch):
    import mlflow
    import pandas as pd

    captured = {}

    def fake_search_runs(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame()

    monkeypatch.setattr(mlflow, "search_runs", fake_search_runs)
    assert find_champion("123", dataset="cat.sch.tbl") is None
    assert captured["filter_string"] == "tags.eval_result = 'pass' AND tags.eval_dataset = 'cat.sch.tbl'"


def _assessment(name, value=None, error=None):
    err = SimpleNamespace(error_message=error) if error else None
    return SimpleNamespace(name=name, feedback=SimpleNamespace(value=value, error=err))


def _trace(*assessments, state="OK"):
    return SimpleNamespace(info=SimpleNamespace(state=state, assessments=list(assessments)))


def test_coverage_counts_errors_missing_and_unlogged():
    from utils import check_scoring_coverage, coverage_from_traces

    traces = (
        [_trace(_assessment("safety", "yes")) for _ in range(120)]
        + [_trace(_assessment("safety", error="429 REQUEST_LIMIT_EXCEEDED")) for _ in range(20)]
        + [_trace() for _ in range(3)]  # assessment never logged
        + [_trace(_assessment("safety", "yes"), state="TraceState.ERROR") for _ in range(2)]
    )  # 145 of 150 traces persisted
    cov = coverage_from_traces(traces, {"safety": "safety"}, expected_rows=150)
    assert cov["safety"] == {"failed": 28, "na": 0, "total": 150}
    assert cov["_predictions"] == {"failed": 7, "na": 0, "total": 150}
    complete, report = check_scoring_coverage(cov, max_error_rate=0.05)
    assert not complete and any("INCOMPLETE  safety" in line for line in report)


def test_coverage_complete_run():
    from utils import check_scoring_coverage, coverage_from_traces

    traces = [_trace(_assessment("safety", "yes")) for _ in range(150)]
    cov = coverage_from_traces(traces, {"safety": "safety"}, expected_rows=150)
    assert check_scoring_coverage(cov, max_error_rate=0.05) == (True, [])


def test_coverage_retrieval_scorer_not_applicable_and_per_span():
    from utils import check_scoring_coverage, coverage_from_traces

    no_ctx = "No retrieval context found in the trace. The RetrievalGroundedness scorer requires..."
    traces = (
        # one span errored, another scored: the row counts as scored
        [_trace(_assessment("retrieval_groundedness", error="429"), _assessment("retrieval_groundedness", "yes"))]
        + [_trace(_assessment("retrieval_groundedness", error=no_ctx)) for _ in range(3)]  # agent didn't retrieve
        + [_trace(_assessment("retrieval_groundedness", "no")) for _ in range(96)]
    )
    cov = coverage_from_traces(traces, {"retrieval_groundedness": "retrieval_groundedness"}, expected_rows=100)
    assert cov["retrieval_groundedness"] == {"failed": 0, "na": 3, "total": 100}
    complete, report = check_scoring_coverage(cov, max_error_rate=0.05)
    assert complete and "3 n/a" in report[0]


@pytest.mark.parametrize(
    "passed, pilot, complete, what_if, tag",
    [(True, False, True, False, "pass"), (False, False, True, False, "fail"),
     (True, False, False, False, "invalid"), (True, True, False, False, "pilot"),
     # What-if runs evaluate a configuration that isn't deployed: never the champion.
     (True, False, True, True, "what-if"), (True, True, True, True, "pilot"), (True, False, False, True, "invalid")],
)
def test_eval_result_tag(passed, pilot, complete, what_if, tag):
    from utils import eval_result_tag

    assert eval_result_tag(passed, pilot, complete, what_if) == tag


def test_gate_results_are_structured():
    from utils import gate_results

    champion = {"metrics.safety/mean": 1.0, "metrics.correctness/mean": 0.80, "metrics.fluency/mean": float("nan")}
    results = {r["scorer"]: r for r in gate_results(GATES, {"safety/mean": 1.0, "correctness/mean": 0.70, "fluency/mean": 0.9}, champion, NAMES)}
    assert results["correctness"]["status"] == "FAIL" and results["correctness"]["blocking"]
    assert results["correctness"]["threshold"] == pytest.approx(0.76)
    assert results["safety"]["status"] == "PASS" and not results["safety"]["blocking"]
    assert results["fluency"]["champion"] is None  # NaN from search_runs means "no value"


def test_find_reusable_run_matches_version_dataset_and_rows(monkeypatch):
    import mlflow
    import pandas as pd
    from utils import find_reusable_run

    captured = {}

    def fake_search_runs(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame([{"run_id": "r-1"}])

    monkeypatch.setattr(mlflow, "search_runs", fake_search_runs)
    assert find_reusable_run("123", "default-x-p1-abc", "cat.sch.tbl", None) == "r-1"
    assert captured["filter_string"] == (
        "tags.agent_version = 'default-x-p1-abc' AND tags.eval_dataset = 'cat.sch.tbl' "
        "AND tags.eval_limit = 'all' AND tags.eval_complete = 'true'"
    )
    monkeypatch.setattr(mlflow, "search_runs", lambda **kw: pd.DataFrame())
    assert find_reusable_run("123", "v", "t", 10) is None


def test_keychain_retry_only_retries_keyring_errors(monkeypatch):
    from databricks.sdk.credentials_provider import CliTokenSource
    from utils import retry_keychain_token_lookups

    calls = {"n": 0}

    def flaky(self, cmd):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("cannot get access token: Error: cache: OS keyring unreachable: exit status 44")
        return "token-object"

    monkeypatch.setattr(CliTokenSource, "_exec_cli_command", flaky)
    monkeypatch.setattr("time.sleep", lambda s: None)
    retry_keychain_token_lookups()
    assert CliTokenSource._exec_cli_command(None, ["databricks"]) == "token-object" and calls["n"] == 3

    def denied(self, cmd):
        raise OSError("cannot get access token: not logged in")

    monkeypatch.setattr(CliTokenSource, "_exec_cli_command", denied)
    retry_keychain_token_lookups()
    with pytest.raises(OSError, match="not logged in"):
        CliTokenSource._exec_cli_command(None, ["databricks"])


# --- Evaluation datasets --------------------------------------------------------


def test_dataset_name_resolves_bare_names_in_the_project_schema(monkeypatch):
    from financebench import dataset_name

    monkeypatch.setenv("CATALOG", "cat")
    monkeypatch.setenv("SCHEMA", "sch")
    assert dataset_name() == "cat.sch.finance_research_full"
    assert dataset_name("finance_research_sample") == "cat.sch.finance_research_sample"
    assert dataset_name("other.place.questions") == "other.place.questions"
    with pytest.raises(ValueError):
        dataset_name("sch.questions")  # neither a bare name nor a full one

    monkeypatch.delenv("CATALOG")
    with pytest.raises(ValueError, match="CATALOG and SCHEMA"):
        dataset_name("finance_research_sample")
    assert dataset_name("other.place.questions") == "other.place.questions"


def test_dataset_records_keep_only_inputs_and_expectations():
    import pandas as pd
    from financebench import dataset_records

    [record] = records_for(ROW)
    stored = pd.DataFrame([{**record, "dataset_record_id": "r-1", "tags": {}, "source": None}])
    assert dataset_records(SimpleNamespace(to_df=lambda: stored)) == [record]


def test_plan_sync_writes_only_new_and_changed_records():
    from build_datasets import plan_sync

    a, b, c = records_for(*[{**ROW, "question": q} for q in ("a", "b", "c")])
    b_edited = {**b, "expectations": {**b["expectations"], "expected_response": "$9"}}
    [added_in_ui] = records_for({**ROW, "question": "added in the UI"})

    plan = plan_sync(existing=[a, b_edited, added_in_ui], target=[a, b, c])
    assert plan == {"new": [c], "changed": [b], "extra": 1}
    assert plan_sync(existing=[a, b, c], target=[c, a, b]) == {"new": [], "changed": [], "extra": 0}


# --- Locating and reading the FinanceBench questions file ------------------------


@pytest.fixture
def no_corpus_env(monkeypatch):
    """No corpus configuration, whatever the developer's shell or .env set.

    Each variable is set before it is removed so that monkeypatch records it:
    build_datasets.main() writes CATALOG and SCHEMA to os.environ itself, and
    that must not leak into later tests.
    """
    for name in ("CATALOG", "SCHEMA", "SEC_FILINGS_VOLUME", "VECTOR_SEARCH_INDEX", "EVAL_EXPERIMENT_NAME"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return monkeypatch


def test_filings_path_defaults_to_the_project_schema(no_corpus_env):
    from financebench import filings_path, questions_source

    with pytest.raises(ValueError, match="SEC_FILINGS_VOLUME.*CATALOG and SCHEMA"):
        filings_path()

    no_corpus_env.setenv("CATALOG", "cat")
    no_corpus_env.setenv("SCHEMA", "sch")
    assert filings_path() == "/Volumes/cat/sch/sec_filings"
    assert questions_source() == "/Volumes/cat/sch/sec_filings/_financebench/financebench_open_source.jsonl"

    no_corpus_env.setenv("SEC_FILINGS_VOLUME", "other.place.filings")
    assert filings_path() == "/Volumes/other/place/filings"
    no_corpus_env.setenv("SEC_FILINGS_VOLUME", "/Volumes/other/place/filings/")
    assert filings_path() == "/Volumes/other/place/filings"
    assert questions_source("/Volumes/a/b/c/") == "/Volumes/a/b/c/_financebench/financebench_open_source.jsonl"


@pytest.mark.parametrize(
    "env",
    [
        {"CATALOG": "cat", "SCHEMA": "sch"},
        {"SEC_FILINGS_VOLUME": "other.place.filings"},
        {"SEC_FILINGS_VOLUME": "/Volumes/other/place/filings", "CATALOG": "cat", "SCHEMA": "sch"},
    ],
)
def test_filings_path_agrees_with_the_agents_retrieval(no_corpus_env, env):
    """financebench.py repeats retrieval.py's rule for locating the filings volume."""
    from financebench import filings_path

    from retrieval import filings_volume_path

    for name, value in env.items():
        no_corpus_env.setenv(name, value)
    assert filings_path() == filings_volume_path()


def _write_questions(path, *rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n")  # trailing blank line, as in the repository
    return str(path)


def test_read_questions_from_a_local_file(tmp_path):
    from build_datasets import read_questions

    source = _write_questions(tmp_path / "questions.jsonl", ROW, {**ROW, "question": "q2"})
    assert [row["question"] for row in read_questions(source)] == [ROW["question"], "q2"]
    with pytest.raises(FileNotFoundError):
        read_questions(str(tmp_path / "missing.jsonl"))


def test_read_questions_rejects_rows_without_question_or_answer(tmp_path):
    from build_datasets import read_questions

    source = _write_questions(tmp_path / "questions.jsonl", ROW, {"request": "legacy table row"})
    with pytest.raises(ValueError, match="1 rows have no question or no answer \\(first: line 2\\)"):
        read_questions(source)


def test_volume_source_is_downloaded_where_volumes_are_not_mounted(monkeypatch):
    """Off Databricks, /Volumes/... doesn't exist locally: read it through the Files API."""
    import io

    import databricks.sdk
    from build_datasets import read_questions
    from databricks.sdk.errors import NotFound

    requested = []

    class Files:
        def download(self, path):
            requested.append(path)
            if "missing" in path:
                raise NotFound("no such file")
            return SimpleNamespace(contents=io.BytesIO((json.dumps(ROW) + "\n").encode()))

    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", lambda: SimpleNamespace(files=Files()))
    source = "/Volumes/cat/sch/sec_filings/_financebench/financebench_open_source.jsonl"
    assert read_questions("dbfs:" + source) == [ROW]
    assert requested == [source]
    with pytest.raises(FileNotFoundError):
        read_questions("/Volumes/cat/sch/sec_filings/_financebench/missing.jsonl")


def test_volume_source_is_read_directly_where_volumes_are_mounted(monkeypatch, tmp_path):
    """On Databricks compute the volume is a directory: no Files API call."""
    from pathlib import Path

    import build_datasets
    import databricks.sdk

    mounted = _write_questions(tmp_path / "financebench_open_source.jsonl", ROW)
    source = "/Volumes/cat/sch/sec_filings/_financebench/financebench_open_source.jsonl"
    monkeypatch.setattr(build_datasets, "Path", lambda p: Path(mounted) if p == source else Path(p))
    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", lambda: pytest.fail("should not call the Files API"))
    assert build_datasets.read_questions(source) == [ROW]


@pytest.fixture
def build(no_corpus_env):
    """build_datasets.main with the workspace calls replaced; returns (main, calls)."""
    import build_datasets
    import mlflow

    calls = {"synced": [], "experiment": []}

    def set_experiment(name):
        calls["experiment"].append(name)
        return SimpleNamespace(experiment_id="exp-1", name=name)

    def sync_dataset(name, target, experiment_id):
        calls["synced"].append((name, target, experiment_id))
        return f"{name}: created, {len(target)} records"

    no_corpus_env.setattr(mlflow, "set_tracking_uri", lambda uri: None)
    no_corpus_env.setattr(mlflow, "set_experiment", set_experiment)
    no_corpus_env.setattr(build_datasets, "sync_dataset", sync_dataset)
    no_corpus_env.setattr(build_datasets, "retry_keychain_token_lookups", lambda: None)
    return build_datasets.main, calls


def test_build_writes_the_full_and_sample_datasets(build, tmp_path, capsys):
    main, calls = build
    source = _write_questions(tmp_path / "q.jsonl", *[{**ROW, "question": f"q{i:02d}"} for i in range(25)])

    assert main(["--source", source, "--catalog", "cat", "--schema", "sch", "--experiment", "/Shared/exp"]) == 0

    assert calls["experiment"] == ["/Shared/exp"]
    (full_name, full, exp_id), (sample_name, sample, _) = calls["synced"]
    assert (full_name, sample_name) == ("cat.sch.finance_research_full", "cat.sch.finance_research_sample")
    assert exp_id == "exp-1"
    assert len(full) == 25 and len(sample) == 10
    assert all(record in full for record in sample)
    # doc_uri points into the project schema's filings volume, where the agent retrieves from.
    assert full[0]["expectations"]["expected_retrieved_context"][0]["doc_uri"] == (
        "/Volumes/cat/sch/sec_filings/3M_2018_10K.pdf"
    )
    assert "Read 25 questions" in capsys.readouterr().out


def test_build_defaults_come_from_the_environment(build, tmp_path, no_corpus_env):
    main, calls = build
    no_corpus_env.setenv("CATALOG", "cat")
    no_corpus_env.setenv("SCHEMA", "sch")
    no_corpus_env.setenv("SEC_FILINGS_VOLUME", "other.place.filings")
    source = _write_questions(tmp_path / "q.jsonl", ROW)

    assert main(["--source", source]) == 0
    assert calls["experiment"] == ["/Shared/sec_research_agent_default_eval"]
    [(name, [record], _), _] = calls["synced"]
    assert name == "cat.sch.finance_research_full"
    assert record["expectations"]["expected_retrieved_context"][0]["doc_uri"] == (
        "/Volumes/other/place/filings/3M_2018_10K.pdf"
    )

    # --filings-path overrides where doc_uri points; EVAL_EXPERIMENT_NAME is the experiment default.
    calls["synced"].clear()
    no_corpus_env.setenv("EVAL_EXPERIMENT_NAME", "/Shared/from_env")
    assert main(["--source", source, "--filings-path", "/Volumes/x/y/z/"]) == 0
    assert calls["experiment"][-1] == "/Shared/from_env"
    assert calls["synced"][0][1][0]["expectations"]["expected_retrieved_context"][0]["doc_uri"] == (
        "/Volumes/x/y/z/3M_2018_10K.pdf"
    )


def test_build_default_source_is_the_questions_file_in_the_filings_volume(build, monkeypatch):
    import build_datasets

    main, _ = build
    read = []
    monkeypatch.setattr(build_datasets, "read_questions", lambda source: read.append(source) or [ROW])
    assert main(["--catalog", "cat", "--schema", "sch"]) == 0
    assert read == ["/Volumes/cat/sch/sec_filings/_financebench/financebench_open_source.jsonl"]


def test_build_fails_without_writing_anything(build, tmp_path, capsys):
    main, calls = build
    args = ["--catalog", "cat", "--schema", "sch"]

    assert main(["--source", str(tmp_path / "missing.jsonl"), *args]) == 1
    assert "financebench_setup" in capsys.readouterr().err

    duplicated = _write_questions(tmp_path / "q.jsonl", ROW, {**ROW, "answer": "$1"})
    assert main(["--source", duplicated, *args]) == 1
    assert "repeat another row's question" in capsys.readouterr().err

    assert calls == {"synced": [], "experiment": []}


def test_build_needs_a_project_schema(build, tmp_path, capsys):
    main, calls = build
    source = _write_questions(tmp_path / "q.jsonl", ROW)
    with pytest.raises(SystemExit) as exit_info:
        main(["--source", source])
    assert exit_info.value.code == 2
    assert "CATALOG and SCHEMA" in capsys.readouterr().err
    assert calls["synced"] == []


@pytest.mark.parametrize(
    "rows, dataset_rows, min_questions, pilot",
    [
        (150, 150, 50, False),  # the full dataset gates
        (10, 10, 50, True),     # the sample dataset is too small to gate on
        (100, 150, 50, True),   # an EVAL_LIMIT subset is a pilot whatever its size
        (10, 10, 0, False),     # no minimum configured
    ],
)
def test_is_pilot_run(rows, dataset_rows, min_questions, pilot):
    from utils import is_pilot_run

    assert is_pilot_run(rows, dataset_rows, min_questions) is pilot


def test_validate_gates_checks_min_questions():
    from utils import validate_gates

    assert validate_gates({"min_questions": 50}) == ([], [])
    for bad in (-1, 0.5, "50", True):
        errors, _ = validate_gates({"min_questions": bad})
        assert any("min_questions" in e for e in errors), bad


def test_eval_run_name_is_the_model_and_prompt_version():
    from utils import eval_run_name

    assert eval_run_name("databricks-claude-sonnet-4-5", SimpleNamespace(version=1)) == "claude-sonnet-4-5-prompt-v1"
    assert eval_run_name("databricks-claude-sonnet-5-5", SimpleNamespace(version=3)) == "claude-sonnet-5-5-prompt-v3"
    assert eval_run_name("my-endpoint", SimpleNamespace(version=None)) == "my-endpoint-prompt-file"


def test_package_versions_reports_installed_and_missing():
    import mlflow
    from utils import package_versions

    assert package_versions("mlflow", "no-such-package-xyz") == f"mlflow {mlflow.__version__}, no-such-package-xyz (not installed)"
