"""
Opt-in LIVE external API integration tests (Gemini + Adzuna).

These tests are marked `@pytest.mark.live` and are DESELECTED by default via
`pytest.ini` (`addopts = -m "not live"`) so normal `pytest` runs never consume
Gemini or Adzuna API quota.

Run explicitly when live `.env` credentials are configured:
    .venv\\Scripts\\python.exe -m pytest -v -m live
"""

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.prompts import (
    AMBIGUITY_DETECTION_SYSTEM_PROMPT,
    AMBIGUITY_DETECTION_USER_TEMPLATE,
)
from app.agent.schemas import AmbiguityAssessment
from app.config import get_llm, get_settings
from app.services.job_service import deduplicate_jobs
from app.tools.jobs_api import search_adzuna_jobs


@pytest.mark.live
def test_live_adzuna_controlled_bangalore_search():
    """Verify live Adzuna authentication, retrieval, normalization, and deduplication."""
    cfg = get_settings()
    if not (cfg.adzuna_app_id and cfg.adzuna_app_key):
        pytest.skip("Live Adzuna credentials are not configured in .env.")

    result = search_adzuna_jobs.invoke(
        {
            "what": "Data Analyst",
            "where": "Bangalore",
            "country": "in",
            "results_per_page": 5,
            "max_days_old": 30,
            "page": 1,
        }
    )
    assert isinstance(result, dict)
    assert result["returned_count"] >= 1
    unique_jobs, _ = deduplicate_jobs(result["jobs"], default_country="in")
    assert len(unique_jobs) >= 1
    first = unique_jobs[0]
    assert first["job_id"]
    assert first["title"]
    assert first["country_code"] == "in"


@pytest.mark.live
def test_live_gemini_structured_output_and_tool_binding():
    """Verify live Gemini model initialization, Pydantic structured output, and @tool binding."""
    cfg = get_settings()
    if not cfg.gemini_api_key:
        pytest.skip("Live GEMINI_API_KEY is not configured in .env.")

    llm = get_llm(cfg)
    assessment = llm.with_structured_output(AmbiguityAssessment).invoke(
        [
            SystemMessage(content=AMBIGUITY_DETECTION_SYSTEM_PROMPT),
            HumanMessage(
                content=AMBIGUITY_DETECTION_USER_TEMPLATE.format(
                    role="Engineer",
                    location="Texas",
                    experience_level="Not specified",
                    employment_type="Not specified",
                    work_arrangement="Not specified",
                    currency="USD",
                    additional_requirements="None",
                )
            ),
        ]
    )
    assert isinstance(assessment, AmbiguityAssessment)
    assert assessment.is_clear is False
    assert 1 <= len(assessment.clarifying_questions) <= 3

    bound = llm.bind_tools([search_adzuna_jobs])
    ai_msg = bound.invoke(
        "Call search_adzuna_jobs for 5 Data Analyst jobs in Bangalore, India (country='in')."
    )
    assert len(ai_msg.tool_calls) >= 1
    assert ai_msg.tool_calls[0]["name"] == "search_adzuna_jobs"
