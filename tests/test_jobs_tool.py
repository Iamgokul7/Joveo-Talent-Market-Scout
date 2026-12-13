"""
Unit tests for the Adzuna LangChain @tool (`search_adzuna_jobs`), schema
validation, normalization, LLM tool binding, HTTP 429 rate-limit handling,
and timeout handling using mocked HTTP responses.
"""

import httpx
import pytest
from pydantic import ValidationError

from app.agent.graph import get_bound_jobs_llm
from app.config import ConfigurationError
from app.tools.jobs_api import (
    AdzunaAPIError,
    AdzunaSearchInput,
    normalize_adzuna_job,
    search_adzuna_jobs,
)


def test_tool_metadata_and_llm_binding(clear_mock_llm):
    """Verify `search_adzuna_jobs` is a real LangChain @tool bindable via `llm.bind_tools`."""
    assert search_adzuna_jobs.name == "search_adzuna_jobs"
    assert search_adzuna_jobs.args_schema is AdzunaSearchInput
    assert "Adzuna" in search_adzuna_jobs.description

    bound = get_bound_jobs_llm(clear_mock_llm)
    assert len(bound.bound_tools) == 1
    assert bound.bound_tools[0].name == "search_adzuna_jobs"


def test_search_tool_input_schema_validation():
    """Verify AdzunaSearchInput validates country codes, query length, and pagination bounds."""
    valid = AdzunaSearchInput(what="Data Analyst", where="Bangalore", country="IN", results_per_page=30)
    assert valid.country == "in"
    assert valid.where == "Bangalore"

    with pytest.raises(ValidationError):
        AdzunaSearchInput(what="A", country="us")

    with pytest.raises(ValidationError):
        AdzunaSearchInput(what="Data Analyst", country="xx")

    with pytest.raises(ValidationError):
        AdzunaSearchInput(what="Data Analyst", country="us", results_per_page=100)


def test_normalize_adzuna_job_excludes_predicted_salaries_and_detects_hourly():
    """
    Predicted salaries from Adzuna (`salary_is_predicted == '1'`) must not be treated
    as employer-disclosed pay, and hourly rates must be tagged as 'hourly'.
    """
    predicted_raw = {
        "id": "job-101",
        "title": "<strong>Data Analyst</strong>",
        "company": {"display_name": "Acme Analytics"},
        "location": {"display_name": "Bengaluru, Karnataka"},
        "description": "Looking for SQL and Python analyst.",
        "salary_min": 900000,
        "salary_max": 1200000,
        "salary_is_predicted": "1",
        "redirect_url": "https://example.com/job-101",
    }
    norm_predicted = normalize_adzuna_job(predicted_raw, country_code="in")
    assert norm_predicted["title"] == "Data Analyst"
    assert norm_predicted["salary_min"] is None
    assert norm_predicted["salary_max"] is None
    assert norm_predicted["currency"] is None
    assert norm_predicted["salary_period"] is None

    hourly_raw = {
        "id": "job-202",
        "title": "Contract Software Engineer",
        "company": {"display_name": "Lone Star Tech"},
        "location": {"display_name": "Austin, Travis County"},
        "description": "Pay rate is $65 - $80 per hour on W2 contract.",
        "salary_min": 65,
        "salary_max": 80,
        "salary_is_predicted": "0",
    }
    norm_hourly = normalize_adzuna_job(hourly_raw, country_code="us")
    assert norm_hourly["salary_min"] == 65.0
    assert norm_hourly["salary_max"] == 80.0
    assert norm_hourly["currency"] == "USD"
    assert norm_hourly["salary_period"] == "hourly"


def test_search_tool_missing_credentials_raises_clean_error(monkeypatch):
    """Calling `search_adzuna_jobs` without Adzuna credentials raises ConfigurationError."""
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="ADZUNA_APP_ID"):
        search_adzuna_jobs.invoke({"what": "Data Analyst", "where": "Bangalore", "country": "in"})


def test_search_tool_invokes_http_and_normalizes_response(monkeypatch):
    """Mock httpx.Client to verify tool request building and response normalization."""
    monkeypatch.setenv("ADZUNA_APP_ID", "test_app_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test_app_key")

    captured_request: dict = {}

    class DummyResponse:
        status_code = 200

        def json(self):
            return {
                "count": 1,
                "results": [
                    {
                        "id": "adz-9001",
                        "title": "Backend Software Engineer",
                        "company": {"display_name": "Austin Cloud Corp"},
                        "location": {"display_name": "Austin, Texas"},
                        "description": "Build FastAPI and PostgreSQL microservices.",
                        "salary_min": 130000,
                        "salary_max": 160000,
                        "salary_is_predicted": "0",
                        "contract_time": "full_time",
                        "created": "2026-12-01T10:00:00Z",
                        "redirect_url": "https://example.com/adz-9001",
                    }
                ],
            }

    class DummyClient:
        def __init__(self, *args, **kwargs):
            captured_request["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            captured_request["url"] = url
            captured_request["params"] = params
            return DummyResponse()

    monkeypatch.setattr(httpx, "Client", DummyClient)

    result = search_adzuna_jobs.invoke(
        {
            "what": "Backend Software Engineer",
            "where": "Austin, Texas",
            "country": "us",
            "employment_type": "full_time",
        }
    )

    assert "/us/search/1" in captured_request["url"]
    assert captured_request["params"]["what"] == "Backend Software Engineer"
    assert captured_request["params"]["where"] == "Austin, Texas"
    assert captured_request["params"]["full_time"] == 1
    assert result["returned_count"] == 1
    job = result["jobs"][0]
    assert job["job_id"] == "adz-9001"
    assert job["company"] == "Austin Cloud Corp"
    assert job["salary_min"] == 130000.0
    assert job["salary_period"] == "annual"
    assert job["currency"] == "USD"


def test_search_tool_handles_rate_limit_and_timeout(monkeypatch):
    """Verify HTTP 429 and timeout errors raise meaningful AdzunaAPIError exceptions."""
    monkeypatch.setenv("ADZUNA_APP_ID", "test_app_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test_app_key")

    class RateLimitedResponse:
        status_code = 429

    class RateLimitedClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            return RateLimitedResponse()

    monkeypatch.setattr(httpx, "Client", RateLimitedClient)
    # Speed up test by patching time.sleep during 429 retry
    monkeypatch.setattr("app.tools.jobs_api.time.sleep", lambda _: None)

    with pytest.raises(AdzunaAPIError, match="429") as exc_429:
        search_adzuna_jobs.invoke({"what": "Engineer", "country": "us"})
    assert exc_429.value.status_code == 429
    assert exc_429.value.retryable is True

    class TimeoutClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "Client", TimeoutClient)

    with pytest.raises(AdzunaAPIError, match="timed out") as exc_timeout:
        search_adzuna_jobs.invoke({"what": "Engineer", "country": "us"})
    assert exc_timeout.value.retryable is True
