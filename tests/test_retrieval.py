"""Unit tests for the filings catalog (no workspace access needed)."""

import pytest

from retrieval import (
    FilingsCatalog,
    RetrievalConfigError,
    filings_volume_path,
    normalize_filing_type,
    parse_filing,
    vector_search_index,
)

# A slice of the real corpus naming, irregularities included.
FILES = [
    "3M_2017_10K.pdf",
    "3M_2018_10K.pdf",
    "3M_2023Q2_10Q.pdf",
    "ACTIVISIONBLIZZARD_2022_10K.pdf",
    "ACTIVSIONBLIZZARD_2023Q2_10Q.pdf",
    "AMERICANEXPRESS_2022_10K.pdf",
    "AMERICANWATERWORKS_2022_10K.pdf",
    "JOHNSON_JOHNSON_2022_10K.pdf",
    "JOHNSON_JOHNSON_2023_8K_dated-2023-08-23.pdf",
    "JPMORGAN_2022Q2_10Q.pdf",
    "MCDONALDS_8K_dated-2023-01-06.pdf",
    "MCDONALDS_2022_10K.pdf",
    "PFIZER_2022_10K.pdf",
    "Pfizer_2023Q2_10Q.pdf",
    "PG_E_2022_10K.pdf",
    "AMD_2022_annualreport.pdf",
    "COSTCO_2023Q1_EARNINGS.pdf",
]


@pytest.fixture(scope="module")
def catalog():
    return FilingsCatalog(FILES)


@pytest.mark.parametrize(
    "name, company, year, period, filing_type",
    [
        ("3M_2018_10K.pdf", "3M", 2018, None, "10-K"),
        ("3M_2023Q2_10Q.pdf", "3M", 2023, "Q2", "10-Q"),
        ("JOHNSON_JOHNSON_2022_10K.pdf", "JOHNSON_JOHNSON", 2022, None, "10-K"),
        ("PG_E_2022_10K.pdf", "PG_E", 2022, None, "10-K"),
        ("JOHNSON_JOHNSON_2023_8K_dated-2023-08-23.pdf", "JOHNSON_JOHNSON", 2023, None, "8-K"),
        ("MCDONALDS_8K_dated-2023-01-06.pdf", "MCDONALDS", 2023, None, "8-K"),
        ("AMD_2022_annualreport.pdf", "AMD", 2022, None, "ANNUAL REPORT"),
        ("COSTCO_2023Q1_EARNINGS.pdf", "COSTCO", 2023, "Q1", "EARNINGS"),
    ],
)
def test_parse_filing(name, company, year, period, filing_type):
    f = parse_filing(name)
    assert (f.company, f.year, f.period, f.filing_type) == (company, year, period, filing_type)


@pytest.mark.parametrize(
    "query, expected",
    [
        ("3M", ["3M"]),
        ("3M Company", ["3M"]),
        ("Johnson & Johnson", ["JOHNSONJOHNSON"]),
        ("JPMorgan Chase", ["JPMORGAN"]),
        ("Pfizer Inc.", ["PFIZER"]),  # PFIZER and Pfizer collapse to one key
        ("PG&E", ["PGE"]),
        ("McDonald's", ["MCDONALDS"]),
        # Corpus typo for the 2023 10-Q is still found
        ("Activision Blizzard", ["ACTIVISIONBLIZZARD", "ACTIVSIONBLIZZARD"]),
        ("American", ["AMERICANEXPRESS", "AMERICANWATERWORKS"]),
        ("Netflix", []),
    ],
)
def test_match_companies(catalog, query, expected):
    assert catalog.match_companies(query) == expected


def test_select_by_company_and_year(catalog):
    filings, problem = catalog.select("3M", fiscal_years=[2018])
    assert problem is None
    assert [f.file_name for f in filings] == ["3M_2018_10K.pdf"]


def test_select_by_filing_type(catalog):
    filings, _ = catalog.select("Pfizer", filing_types=["10-Q"])
    assert [f.file_name for f in filings] == ["Pfizer_2023Q2_10Q.pdf"]


def test_select_unknown_company_lists_companies(catalog):
    filings, problem = catalog.select("Netflix")
    assert filings == []
    assert "Companies in the corpus" in problem and "JOHNSON_JOHNSON" in problem


def test_select_missing_year_lists_available_filings(catalog):
    filings, problem = catalog.select("3M", fiscal_years=[2010])
    assert filings == []
    assert "3M_2018_10K.pdf" in problem


@pytest.mark.parametrize("text, expected", [("10-K", "10-K"), ("10k", "10-K"), ("earnings", "EARNINGS"), ("8-K", "8-K")])
def test_normalize_filing_type(text, expected):
    assert normalize_filing_type(text) == expected


# --- Where the corpus lives ------------------------------------------------------


@pytest.fixture
def no_corpus_env(monkeypatch):
    """No corpus configuration, whatever the developer's shell or .env set."""
    for name in ("CATALOG", "SCHEMA", "VECTOR_SEARCH_INDEX", "SEC_FILINGS_VOLUME"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_filings_volume_path(monkeypatch):
    monkeypatch.setenv("SEC_FILINGS_VOLUME", "cat.sch.vol")
    assert filings_volume_path() == "/Volumes/cat/sch/vol"
    monkeypatch.setenv("SEC_FILINGS_VOLUME", "/Volumes/cat/sch/vol")
    assert filings_volume_path() == "/Volumes/cat/sch/vol"


def test_corpus_defaults_to_the_project_schema(no_corpus_env):
    no_corpus_env.setenv("CATALOG", "cat")
    no_corpus_env.setenv("SCHEMA", "sch")
    assert vector_search_index() == "cat.sch.sec_filings_chunks_index"
    assert filings_volume_path() == "/Volumes/cat/sch/sec_filings"


def test_explicit_index_and_volume_win_over_the_project_schema(no_corpus_env):
    no_corpus_env.setenv("CATALOG", "cat")
    no_corpus_env.setenv("SCHEMA", "sch")
    no_corpus_env.setenv("VECTOR_SEARCH_INDEX", "other.place.filings_index")
    no_corpus_env.setenv("SEC_FILINGS_VOLUME", "other.place.filings")
    assert vector_search_index() == "other.place.filings_index"
    assert filings_volume_path() == "/Volumes/other/place/filings"


def test_explicit_index_and_volume_need_no_project_schema(no_corpus_env):
    no_corpus_env.setenv("VECTOR_SEARCH_INDEX", "other.place.filings_index")
    no_corpus_env.setenv("SEC_FILINGS_VOLUME", "/Volumes/other/place/filings")
    assert vector_search_index() == "other.place.filings_index"
    assert filings_volume_path() == "/Volumes/other/place/filings"


@pytest.mark.parametrize(
    "lookup, variable, default",
    [
        (vector_search_index, "VECTOR_SEARCH_INDEX", "<CATALOG>.<SCHEMA>.sec_filings_chunks_index"),
        (filings_volume_path, "SEC_FILINGS_VOLUME", "<CATALOG>.<SCHEMA>.sec_filings"),
    ],
)
@pytest.mark.parametrize("partial", [{}, {"CATALOG": "cat"}, {"SCHEMA": "sch"}, {"CATALOG": "cat", "SCHEMA": ""}])
def test_unconfigured_corpus_is_an_error_that_says_what_to_set(no_corpus_env, lookup, variable, default, partial):
    """There is no built-in corpus to fall back to."""
    for name, value in partial.items():
        no_corpus_env.setenv(name, value)
    with pytest.raises(RetrievalConfigError) as error:
        lookup()
    message = str(error.value)
    assert variable in message and "CATALOG and SCHEMA" in message
    assert default in message and ".env.example" in message
