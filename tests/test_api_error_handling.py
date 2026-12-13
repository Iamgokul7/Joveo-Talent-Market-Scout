"""Phase D tests: error handling — empty results, API failures, config errors, 429, 409, 500."""

import uuid
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.tools import tool

from app.agent.schemas import AmbiguityAssessment, SearchPlan
from app.api.main import create_app
from app.tools.jobs_api import AdzunaAPIError, AdzunaSearchInput
from tests.api_helpers import (
    VALID_REQUEST,
    BlockingGraph,
    BrokenStateGraph,
    make_client,
    start_and_settle,
    wait_until_settled,
)
from tests.conftest import MockStructuredLLM, build_mock_jobs_tool


def _llm() -> MockStructuredLLM:
    return MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Data Analyst",
            alternative_titles=["BI Analyst"],
            target_location="Bangalore",
            country_code="in",
        ),
    )


def test_empty_search_results_complete_with_zero_result_report(monkeypatch):
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")
    client = make_client(_llm(), build_mock_jobs_tool([]))
    thread_id, status = start_and_settle(client)

    assert status["status"] == "completed"
    assert status["progress"]["unique_postings"] == 0
    assert status["progress"]["retry_count"] == 2  # broadened the maximum of two times
    assert any("Zero matching job postings" in m for m in status["warnings"]["data_limitations"])

    report = client.get(f"/api/reports/{thread_id}").json()
    assert report["brief"]["hiring_outlook"] == "Hard to fill"
    assert report["brief"]["compensation_insights"]["median_salary"] is None
    assert client.get(f"/api/reports/{thread_id}/markdown").status_code == 200


def test_jobs_api_failures_become_warnings_not_crashes(monkeypatch):
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def rate_limited_tool(
        what: str,
        where: str | None = None,
        country: str = "us",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 25,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Always fails like a rate-limited Adzuna API."""
        raise AdzunaAPIError("Adzuna API rate limit exceeded (HTTP 429).", status_code=429, retryable=True)

    client = make_client(_llm(), rate_limited_tool)
    thread_id, status = start_and_settle(client)

    assert status["status"] == "completed"
    assert any("429" in w for w in status["warnings"]["collection"])
    assert all(q["status"] == "error" for q in status["progress"]["queries"])
    assert client.get(f"/api/reports/{thread_id}").status_code == 200


def test_missing_llm_credentials_report_a_clear_failed_status(monkeypatch):
    """Real (un-mocked) graph with no Gemini key must fail cleanly — and never call a live API."""
    from app.agent.graph import build_scout_graph

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    client = TestClient(create_app(graph=build_scout_graph()), raise_server_exceptions=False)

    thread_id, status = start_and_settle(client)
    assert status["status"] == "failed"
    assert "GEMINI_API_KEY" in status["error"]
    assert "Traceback" not in status["error"]
    assert client.get(f"/api/reports/{thread_id}").status_code == 409


def test_too_many_active_sessions_returns_429_and_resume_while_running_is_409():
    graph = BlockingGraph()
    client = TestClient(create_app(graph=graph, max_active_sessions=1), raise_server_exceptions=False)
    try:
        first = client.post("/api/scout/run", json=VALID_REQUEST)
        assert first.status_code == 202
        assert client.post("/api/scout/run", json=VALID_REQUEST).status_code == 429
        # The first run is still running, so it cannot be resumed.
        thread_id = first.json()["thread_id"]
        assert client.post(f"/api/scout/{thread_id}/resume", json={"answers": "x"}).status_code == 409
    finally:
        graph.release.set()
    assert wait_until_settled(client, first.json()["thread_id"])["status"] == "completed"


def test_unexpected_server_error_returns_generic_500_without_leaking_details():
    client = TestClient(create_app(graph=BrokenStateGraph()), raise_server_exceptions=False)
    thread_id = client.post("/api/scout/run", json=VALID_REQUEST).json()["thread_id"]

    response = client.get(f"/api/scout/{thread_id}")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
    assert "secret-internal-detail" not in response.text
    assert "Traceback" not in response.text


def test_malformed_and_unknown_ids_everywhere(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    unknown = str(uuid.uuid4())
    assert client.get(f"/api/scout/{unknown}").status_code == 404
    assert client.get("/api/scout/%20").status_code in (400, 404)
    assert client.get("/api/scout/12345").status_code == 400
    assert client.get(f"/api/reports/{unknown}/json").status_code == 404


def test_cors_only_allows_configured_origins(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:8000"})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8000"
    blocked = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in blocked.headers
