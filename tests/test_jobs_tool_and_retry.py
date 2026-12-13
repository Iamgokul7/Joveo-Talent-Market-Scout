"""
Phase C tests for Stage 3 job collection, tool calling, pagination, multi-query
deduplication, missing job fields, API error resilience, and Conditional Edge 2
search broadening retries (0, 1, 2, max-2 cap, and 0-result termination).
"""

from datetime import datetime, timezone
from typing import Any
import httpx
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_scout_graph
from app.agent.schemas import AmbiguityAssessment, SearchPlan
from app.services.job_service import analyze_demand, deduplicate_jobs, normalize_job_record
from app.tools.jobs_api import AdzunaAPIError, AdzunaSearchInput
from tests.conftest import MockStructuredLLM, make_sample_jobs


def test_deduplication_merges_by_id_url_and_title_company_location():
    """
    Overlapping postings from multiple search queries must be deduplicated across
    ID, canonical URL (ignoring tracking query strings), and (title, company, location),
    while preserving the richer duplicate copy.
    """
    raw_list = [
        # Copy 1: sparse (no salary)
        {
            "job_id": "id-1",
            "title": "Data Analyst",
            "company": "Flipkart",
            "location": "Bengaluru",
            "country_code": "in",
            "description": "SQL role",
            "source_url": "https://adzuna.in/jobs/details/1001?utm_source=feedA",
        },
        # Copy 2: same title+company+location under different job_id, WITH disclosed salary
        {
            "job_id": "id-999",
            "title": "  data   analyst! ",
            "company": "FLIPKART",
            "location": "Bengaluru",
            "country_code": "in",
            "description": "SQL, Python, and Power BI analytics role at Flipkart.",
            "salary_min": 1000000,
            "salary_max": 1400000,
            "currency": "INR",
            "salary_period": "annual",
            "source_url": "https://adzuna.in/jobs/details/9999",
        },
        # Copy 3: duplicate canonical URL (only query string differs)
        {
            "job_id": "id-777",
            "title": "Senior BI Analyst",
            "company": "Flipkart",
            "location": "Bengaluru",
            "country_code": "in",
            "description": "Different title, same canonical redirect path.",
            "source_url": "https://adzuna.in/jobs/details/1001?utm_source=feedB",
        },
        # Distinct posting
        {
            "job_id": "id-2",
            "title": "Data Analyst",
            "company": "Razorpay",
            "location": "Bengaluru",
            "country_code": "in",
            "description": "Fintech analytics.",
        },
    ]

    unique, removed = deduplicate_jobs(raw_list, default_country="in")
    assert len(unique) == 2
    assert removed == 2
    # Verify richer copy (with salary_min=1,000,000) was retained for Flipkart
    flipkart_job = next(j for j in unique if j["company"].lower() == "flipkart")
    assert flipkart_job["salary_min"] == 1000000.0


def test_missing_job_fields_and_invalid_items_handled_safely():
    """Missing company, description, salary, and date fields normalize cleanly without crashing."""
    sparse = normalize_job_record({"id": "", "title": ""}, default_country="us")
    assert sparse is not None
    assert sparse["title"] == "Untitled Role"
    assert sparse["company"] == "Unknown Employer"
    assert sparse["location"] == "Unspecified"
    assert sparse["description"] == ""
    assert sparse["salary_min"] is None
    assert sparse["posted_at"] is None
    assert normalize_job_record("not-a-dict-item") is None


def test_demand_analysis_deterministic_counts_and_recency():
    """Verify deterministic employer counts, unknown-employer exclusion, and recency buckets."""
    ref_now = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)
    postings = [
        {
            "job_id": "j1",
            "title": "Data Analyst",
            "company": "Swiggy",
            "location": "Bangalore",
            "country_code": "in",
            "employment_type": "full_time",
            "posted_at": "2026-12-10T10:00:00Z",  # 2 days old
        },
        {
            "job_id": "j2",
            "title": "Product Data Analyst",
            "company": "Swiggy",
            "location": "Bangalore",
            "country_code": "in",
            "employment_type": "full_time",
            "posted_at": "2026-12-01T10:00:00Z",  # 11 days old
        },
        {
            "job_id": "j3",
            "title": "BI Analyst",
            "company": "Unknown Employer",
            "location": "Whitefield, Bangalore",
            "country_code": "in",
            "employment_type": "contract",
            "posted_at": None,
        },
    ]

    stats = analyze_demand(postings, reference_now=ref_now)
    assert stats["total_postings"] == 3
    assert stats["unique_employers"] == 1  # 'Unknown Employer' is NOT counted as a named company
    assert stats["unknown_employer_postings"] == 1
    assert stats["top_employers"][0]["company"] == "Swiggy"
    assert stats["top_employers"][0]["postings_count"] == 2
    assert stats["recency"]["last_7_days"] == 1
    assert stats["recency"]["last_14_days"] == 2
    assert stats["recency"]["unknown_date"] == 1


def test_collect_jobs_pagination_and_multiple_search_queries(monkeypatch):
    """
    When page 1 fills `results_per_page` and `total_available_estimate` shows more
    results exist on Adzuna, `collect_jobs` automatically fetches page 2, and also
    executes additional LLM-chosen title queries.
    """
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")
    pages_called: list[tuple[str, int]] = []

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def paginated_tool(
        what: str,
        where: str | None = None,
        country: str = "in",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 5,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Paginated mock Adzuna tool."""
        pages_called.append((what, page))
        if what == "Data Analyst" and page == 1:
            jobs = make_sample_jobs(count=5, country_code="in", role_prefix="Data Analyst P1")
            return {"total_available_estimate": 9, "returned_count": 5, "jobs": jobs}
        if what == "Data Analyst" and page == 2:
            jobs = make_sample_jobs(count=4, country_code="in", role_prefix="Data Analyst P2")
            for idx, j in enumerate(jobs, start=100):
                j["job_id"] = f"p2-{idx}"
                j["source_url"] = f"https://example.com/p2/{idx}"
            return {"total_available_estimate": 9, "returned_count": 4, "jobs": jobs}
        # Second query chosen by LLM ('BI Analyst')
        jobs = make_sample_jobs(count=3, country_code="in", role_prefix="BI Analyst")
        for idx, j in enumerate(jobs, start=200):
            j["job_id"] = f"bi-{idx}"
            j["source_url"] = f"https://example.com/bi/{idx}"
        return {"total_available_estimate": 3, "returned_count": 3, "jobs": jobs}

    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Data Analyst",
            alternative_titles=["BI Analyst"],
            target_location="Bangalore",
            country_code="in",
            target_postings_count=15,
        ),
        tool_call_args=[
            {"what": "Data Analyst", "where": "Bangalore", "country": "in", "results_per_page": 5, "page": 1},
            {"what": "BI Analyst", "where": "Bangalore", "country": "in", "results_per_page": 5, "page": 1},
        ],
    )

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=paginated_tool)
    state = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        config={"configurable": {"thread_id": "thread-pagination-1"}},
    )

    assert ("Data Analyst", 1) in pages_called
    assert ("Data Analyst", 2) in pages_called
    assert ("BI Analyst", 1) in pages_called
    assert len(state["unique_jobs"]) == 12
    assert state["retry_count"] == 0
    assert state["search_attempts"] == 1


def test_first_retry_succeeds_and_stops_broadening(monkeypatch):
    """
    If Attempt 1 returns too few postings (3 < 10), Conditional Edge 2 routes to
    `broaden_search` (Retry 1). When Attempt 2 reaches >= 10 unique postings,
    it stops retrying (`retry_count == 1`, `search_attempts == 2`).
    """
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")
    call_counter = {"n": 0}

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def retry_once_tool(
        what: str,
        where: str | None = None,
        country: str = "us",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 25,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Returns 3 postings on call 1, then 9 more unique postings on call 2."""
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            jobs = make_sample_jobs(count=3, country_code="us", currency="USD", role_prefix="A1")
            return {"total_available_estimate": 3, "returned_count": 3, "jobs": jobs}
        jobs = make_sample_jobs(count=9, country_code="us", currency="USD", role_prefix="A2")
        for idx, j in enumerate(jobs, start=50):
            j["job_id"] = f"retry1-{idx}"
            j["source_url"] = f"https://example.com/r1/{idx}"
        return {"total_available_estimate": 9, "returned_count": 9, "jobs": jobs}

    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Senior ML Ops Engineer",
            alternative_titles=["Machine Learning Engineer"],
            target_location="Austin, Texas",
            country_code="us",
        ),
    )

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=retry_once_tool)
    state = graph.invoke(
        {"raw_request": {"role": "Senior ML Ops Engineer", "location": "Austin, Texas"}},
        config={"configurable": {"thread_id": "thread-retry-1"}},
    )

    assert state["retry_count"] == 1
    assert state["search_attempts"] == 2
    assert state["has_sufficient_postings"] is True
    assert len(state["unique_jobs"]) == 12


def test_second_retry_succeeds_on_third_attempt(monkeypatch):
    """
    If Attempt 1 (2 jobs) and Attempt 2 / Retry 1 (total 5 jobs) are both < 10,
    Conditional Edge 2 performs Retry 2 (`retry_count == 2`, `search_attempts == 3`)
    and marks `has_sufficient_postings = True` when Attempt 3 reaches >= 10 jobs.
    """
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")
    call_counter = {"n": 0}

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def retry_twice_tool(
        what: str,
        where: str | None = None,
        country: str = "us",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 25,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Returns 2 jobs on Attempt 1, 3 jobs on Attempt 2, and 7 jobs on Attempt 3."""
        call_counter["n"] += 1
        n = call_counter["n"]
        batch_len = 2 if n == 1 else (3 if n == 2 else 7)
        jobs = make_sample_jobs(count=batch_len, country_code="us", currency="USD", role_prefix=f"Pass{n}")
        for idx, j in enumerate(jobs):
            j["job_id"] = f"pass{n}-{idx}"
            j["source_url"] = f"https://example.com/pass{n}/{idx}"
        return {"total_available_estimate": batch_len, "returned_count": batch_len, "jobs": jobs}

    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Principal Robotics Engineer",
            alternative_titles=["Robotics Software Engineer"],
            target_location="Austin, Texas",
            country_code="us",
        ),
    )

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=retry_twice_tool)
    state = graph.invoke(
        {"raw_request": {"role": "Principal Robotics Engineer", "location": "Austin, Texas"}},
        config={"configurable": {"thread_id": "thread-retry-2"}},
    )

    assert state["retry_count"] == 2
    assert state["search_attempts"] == 3
    assert state["has_sufficient_postings"] is True
    assert len(state["unique_jobs"]) == 12


def test_max_two_retries_enforced_on_persistent_low_and_zero_results(monkeypatch):
    """
    When searches consistently return 0 postings (or fewer than threshold), the
    graph must broaden AT MOST TWICE (`retry_count == 2`, `search_attempts == 3`),
    never enter an infinite loop, and complete with an explicit limitation note.
    """
    monkeypatch.setenv("MIN_SUFFICIENT_POSTINGS", "10")
    monkeypatch.setenv("MAX_BROADEN_RETRIES", "2")

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def zero_results_tool(
        what: str,
        where: str | None = None,
        country: str = "us",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 25,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Always returns 0 jobs."""
        return {"total_available_estimate": 0, "returned_count": 0, "jobs": []}

    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Quantum Compiler Architect",
            alternative_titles=["Compiler Engineer"],
            target_location="Marfa, Texas",
            country_code="us",
        ),
    )

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=zero_results_tool)
    state = graph.invoke(
        {"raw_request": {"role": "Quantum Compiler Architect", "location": "Marfa, Texas"}},
        config={"configurable": {"thread_id": "thread-zero-max-retries"}},
    )

    assert state["retry_count"] == 2
    assert state["search_attempts"] == 3
    assert state["unique_jobs"] == []
    assert state["current_stage"] == "generate_brief"
    assert any("Zero matching job postings" in lim for lim in state["data_limitations"])
    assert state["market_brief"]["run_notes"]["retries_used"] == 2
    assert state["market_brief"]["run_notes"]["unique_postings"] == 0


def test_api_timeout_429_and_malformed_json_do_not_crash_workflow(monkeypatch):
    """
    When Adzuna encounters timeouts, HTTP 429 rate limits, or malformed JSON during
    collection, `collect_jobs` logs warnings in `collection_warnings` and finishes
    gracefully instead of crashing the application.
    """
    monkeypatch.setenv("ADZUNA_APP_ID", "test_id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test_key")
    monkeypatch.setattr("app.tools.jobs_api.time.sleep", lambda _: None)

    attempt_state = {"call": 0}

    class FaultyResponse:
        def __init__(self, status_code: int, bad_json: bool = False):
            self.status_code = status_code
            self._bad_json = bad_json

        def json(self):
            if self._bad_json:
                raise ValueError("Malformed JSON body")
            return {"results": []}

    class FaultyClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            attempt_state["call"] += 1
            if attempt_state["call"] == 1:
                raise httpx.ReadTimeout("Simulated timeout")
            if attempt_state["call"] in (2, 3):
                return FaultyResponse(status_code=429)
            return FaultyResponse(status_code=200, bad_json=True)

    monkeypatch.setattr(httpx, "Client", FaultyClient)

    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Data Analyst",
            alternative_titles=["BI Analyst"],
            target_location="Bangalore",
            country_code="in",
        ),
    )

    # Uses real `search_adzuna_jobs` tool against FaultyClient HTTP layer
    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm)
    state = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        config={"configurable": {"thread_id": "thread-faulty-http"}},
    )

    assert state["current_stage"] == "generate_brief"
    joined_warnings = " | ".join(state["collection_warnings"])
    assert "timed out" in joined_warnings
    assert "429" in joined_warnings
    assert "invalid JSON" in joined_warnings
    assert all(h["status"] == "error" for h in state["search_history"])
