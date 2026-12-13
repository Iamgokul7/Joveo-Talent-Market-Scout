"""
Shared pytest fixtures and explicit mock LLM / tool doubles for offline unit testing.

IMPORTANT:
These mock classes are ONLY used inside automated unit tests so the full 9-node
LangGraph workflow, `interrupt()` / `Command(resume=...)`, retry routing, batch
processing, and structured brief validation can run deterministically offline
without live API keys. Production code in `app/` never uses mock responses.
"""

from typing import Any
from langchain_core.tools import tool
import pytest

from app.agent.schemas import (
    AmbiguityAssessment,
    BatchSkillsExtractionResult,
    MarketBrief,
    MarketInsight,
    PostingSkillsExtraction,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from app.tools.jobs_api import AdzunaSearchInput


class DummyAIMessage:
    """Minimal message object carrying `tool_calls` like LangChain's AIMessage."""

    def __init__(self, tool_calls: list[dict[str, Any]]):
        self.content = ""
        self.tool_calls = tool_calls


def make_sample_jobs(
    count: int = 12,
    country_code: str = "in",
    currency: str = "INR",
    base_salary: float = 900000.0,
    location: str = "Bengaluru, Karnataka",
    role_prefix: str = "Data Analyst",
) -> list[dict[str, Any]]:
    """Generate `count` realistic normalized job dicts for deterministic unit tests."""
    employers = [
        "Flipkart",
        "Swiggy",
        "Razorpay",
        "Infosys",
        "Accenture",
        "Target Tech",
    ]
    jobs: list[dict[str, Any]] = []
    for i in range(1, count + 1):
        has_pay = i % 2 == 0
        jobs.append(
            {
                "job_id": f"mock-{country_code}-{i}",
                "title": f"{role_prefix} ({i})",
                "company": employers[(i - 1) % len(employers)],
                "location": location,
                "country_code": country_code,
                "description": (
                    "Seeking candidate skilled in Python, SQL, Postgres, PowerBI, "
                    "and strong communication and problem-solving skills."
                ),
                "salary_min": base_salary + (i * 25000.0) if has_pay else None,
                "salary_max": base_salary + (i * 40000.0) if has_pay else None,
                "currency": currency if has_pay else None,
                "salary_period": "annual" if has_pay else None,
                "employment_type": "full_time",
                "posted_at": "2026-12-05T09:00:00Z",
                "source_url": f"https://example.com/jobs/{country_code}/{i}",
                "source_platform": "Adzuna",
            }
        )
    return jobs


def build_mock_jobs_tool(jobs_to_return: list[dict[str, Any]]):
    """Wrap a deterministic list of normalized jobs inside a genuine LangChain @tool."""

    @tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
    def _mock_search_adzuna_jobs(
        what: str,
        where: str | None = None,
        country: str = "us",
        what_or: list[str] | None = None,
        max_days_old: int = 30,
        results_per_page: int = 25,
        page: int = 1,
        employment_type: str | None = None,
    ) -> dict[str, Any]:
        """Mock Adzuna search tool used strictly inside automated pytest runs."""
        return {
            "query": {
                "what": what,
                "where": where,
                "country": country,
                "page": page,
                "max_days_old": max_days_old,
                "employment_type": employment_type,
            },
            "total_available_estimate": len(jobs_to_return),
            "returned_count": len(jobs_to_return),
            "jobs": list(jobs_to_return),
        }

    return _mock_search_adzuna_jobs


class MockStructuredLLM:
    """
    Deterministic test double mimicking LangChain's `.with_structured_output()`
    and `.bind_tools()` interfaces across all 5 workflow stages.

    Tracks every call (`self.calls`) so tests can assert exact node invocation
    order and verify that resuming after `interrupt()` does NOT re-run earlier nodes.
    """

    def __init__(
        self,
        ambiguity_result: AmbiguityAssessment,
        search_plan_result: SearchPlan,
        tool_call_args: list[dict[str, Any]] | None = None,
        brief_result: MarketBrief | None = None,
    ):
        self.ambiguity_result = ambiguity_result
        self.search_plan_result = search_plan_result
        self.tool_call_args = tool_call_args
        self.brief_result = brief_result
        self.calls: list[dict[str, Any]] = []
        self.bound_tools: list[Any] = []

    def with_structured_output(self, schema: Any):
        parent = self

        class _Runner:
            def invoke(self, messages: Any) -> Any:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)
                parent.calls.append({"schema": schema.__name__, "prompt": prompt_text})

                if schema is AmbiguityAssessment:
                    return parent.ambiguity_result

                if schema is SearchPlan:
                    return parent.search_plan_result

                if schema is BatchSkillsExtractionResult:
                    # Extract [job_id=...] markers from batch prompt for realistic extraction
                    import re

                    job_ids = re.findall(r"\[job_id=([^\]]+)\]", prompt_text)
                    return BatchSkillsExtractionResult(
                        postings=[
                            PostingSkillsExtraction(
                                job_id=jid,
                                technical_skills=["Python", "SQL", "Postgres", "PowerBI"],
                                professional_skills=["Communication", "Problem-Solving"],
                            )
                            for jid in job_ids
                        ]
                    )

                if schema is MarketBrief:
                    if parent.brief_result is not None:
                        return parent.brief_result
                    return MarketBrief(
                        market_summary=(
                            f"Active demand observed for {parent.search_plan_result.primary_title} "
                            f"in {parent.search_plan_result.target_location} across multiple employers."
                        ),
                        market_insights=[
                            MarketInsight(
                                finding="Core analytical and engineering stack dominates open postings.",
                                supporting_evidence="Python, SQL, and PostgreSQL lead skill mentions across collected ads.",
                                postings_count=10,
                                confidence_level="Medium",
                                confidence_explanation="Consistent pattern across the analysed postings.",
                            )
                        ],
                        recommendations=Recommendations(
                            recommended_job_title=parent.search_plan_result.primary_title,
                            suggested_salary_band="Align with observed 25th-75th percentile market range.",
                            priority_skills=["Python", "SQL", "PostgreSQL"],
                            hiring_recommendations=[
                                "Disclose transparent pay bands to improve applicant conversion.",
                            ],
                            data_vs_recommendation_note=(
                                "Counts, percentiles, and skill shares are observed directly; title and band framing are strategic recommendations."
                            ),
                        ),
                        hiring_outlook="Competitive",
                        hiring_outlook_explanation="Multiple active employers compete for candidates with Python and SQL proficiency.",
                        run_notes=RunNotes(
                            original_request={"role": parent.search_plan_result.primary_title, "location": parent.search_plan_result.target_location},
                            search_plan=parent.search_plan_result.model_dump(),
                            postings_collected=12,
                            postings_analysed=12,
                            unique_employers=6,
                            search_attempts=1,
                        ),
                    )

                raise AssertionError(f"Unexpected structured schema requested in mock: {schema}")

        return _Runner()

    def bind_tools(self, tools: list[Any]):
        parent = self
        parent.bound_tools = list(tools)

        class _BoundRunner:
            bound_tools = parent.bound_tools

            def invoke(self, messages: Any) -> DummyAIMessage:
                prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)
                parent.calls.append({"schema": "ToolBoundLLM", "prompt": prompt_text})
                if parent.tool_call_args is not None:
                    calls = [
                        {"name": "search_adzuna_jobs", "args": dict(a), "id": f"call-{idx}"}
                        for idx, a in enumerate(parent.tool_call_args, start=1)
                    ]
                else:
                    calls = [
                        {
                            "name": "search_adzuna_jobs",
                            "args": {
                                "what": parent.search_plan_result.primary_title,
                                "where": parent.search_plan_result.target_location,
                                "country": parent.search_plan_result.country_code,
                                "results_per_page": 25,
                                "page": 1,
                            },
                            "id": "call-1",
                        }
                    ]
                return DummyAIMessage(tool_calls=calls)

        return _BoundRunner()


@pytest.fixture
def mock_bangalore_jobs_tool():
    """Mock jobs tool returning 12 Bangalore Data Analyst postings."""
    return build_mock_jobs_tool(
        make_sample_jobs(
            count=12,
            country_code="in",
            currency="INR",
            base_salary=800000.0,
            location="Bengaluru, Karnataka",
            role_prefix="Data Analyst",
        )
    )


@pytest.fixture
def mock_austin_jobs_tool():
    """Mock jobs tool returning 12 Austin Software Engineer postings."""
    return build_mock_jobs_tool(
        make_sample_jobs(
            count=12,
            country_code="us",
            currency="USD",
            base_salary=125000.0,
            location="Austin, Texas",
            role_prefix="Backend Software Engineer",
        )
    )


@pytest.fixture
def clear_mock_llm() -> MockStructuredLLM:
    """Mock LLM configured for a clear request ('Data Analyst, Bangalore')."""
    return MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(
            is_clear=True,
            ambiguity_reasons=[],
            clarifying_questions=[],
        ),
        search_plan_result=SearchPlan(
            primary_title="Data Analyst",
            alternative_titles=["Business Intelligence Analyst", "Product Data Analyst"],
            target_location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_postings_count=50,
        ),
    )


@pytest.fixture
def ambiguous_mock_llm() -> MockStructuredLLM:
    """Mock LLM configured for an ambiguous request ('Engineer, Texas')."""
    return MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(
            is_clear=False,
            ambiguity_reasons=[
                "'Engineer' is overly broad across software, mechanical, civil, and electrical fields.",
                "'Texas' spans multiple distinct metro markets (Austin, Dallas, Houston).",
            ],
            clarifying_questions=[
                "Which engineering discipline are you hiring for (e.g., Backend Software, Data, Civil)?",
                "Are you targeting a specific city in Texas (such as Austin or Dallas) or statewide/remote?",
                "What experience level should we target (Entry-level, Mid-level, or Senior)?",
            ],
        ),
        search_plan_result=SearchPlan(
            primary_title="Backend Software Engineer",
            alternative_titles=["Python Backend Developer", "Software Engineer - Backend"],
            target_location="Austin, Texas",
            country_code="us",
            experience_level="Mid-level",
            max_days_old=30,
            target_postings_count=50,
        ),
    )
