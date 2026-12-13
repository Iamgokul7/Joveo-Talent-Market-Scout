"""
Unit tests for Phase B configuration, environment validation, imports,
and Pydantic schemas.
"""

import pytest
from pydantic import ValidationError

from app.agent.schemas import (
    AmbiguityAssessment,
    HiringRequest,
    MarketBrief,
    MarketInsight,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from app.config import (
    ConfigurationError,
    get_llm,
    get_settings,
    require_adzuna_credentials,
)


def test_core_module_imports():
    """Verify all Phase B and Phase C modules import cleanly without side-effect errors."""
    import app.agent.graph  # noqa: F401
    import app.agent.nodes  # noqa: F401
    import app.agent.prompts  # noqa: F401
    import app.agent.routing  # noqa: F401
    import app.agent.schemas  # noqa: F401
    import app.agent.state  # noqa: F401
    import app.config  # noqa: F401
    import app.services.job_service  # noqa: F401
    import app.services.report_service  # noqa: F401
    import app.services.salary_analysis  # noqa: F401
    import app.services.skills_analysis  # noqa: F401
    import app.tools.jobs_api  # noqa: F401


def test_valid_hiring_request_normalization():
    """Valid HiringRequest strips whitespace and uppercases currency."""
    req = HiringRequest(
        role="  Data Analyst  ",
        location="  Bangalore  ",
        currency="inr",
        experience_level="  Mid-level ",
        additional_requirements="   ",
    )
    assert req.role == "Data Analyst"
    assert req.location == "Bangalore"
    assert req.currency == "INR"
    assert req.experience_level == "Mid-level"
    assert req.additional_requirements is None


@pytest.mark.parametrize(
    "bad_payload,expected_field",
    [
        ({"role": " ", "location": "Bangalore"}, "role"),
        ({"role": "12345", "location": "Bangalore"}, "role"),
        ({"role": "Data Analyst", "location": ""}, "location"),
        ({"role": "Data Analyst", "location": "999"}, "location"),
        ({"role": "Data Analyst", "location": "Bangalore", "currency": "RUPEES"}, "currency"),
        ({"role": "Data Analyst", "location": "Bangalore", "currency": "XYZ"}, "currency"),
    ],
)
def test_invalid_hiring_request_raises_validation_error(bad_payload, expected_field):
    """Invalid role, location, or currency must fail Pydantic validation with clear errors."""
    with pytest.raises(ValidationError) as exc_info:
        HiringRequest.model_validate(bad_payload)
    error_locs = [err["loc"][0] for err in exc_info.value.errors()]
    assert expected_field in error_locs


def test_ambiguity_assessment_question_bounds():
    """Ambiguous assessments require >=1 question and cap questions at 3."""
    with pytest.raises(ValidationError):
        AmbiguityAssessment(is_clear=False, clarifying_questions=[])

    trimmed = AmbiguityAssessment(
        is_clear=False,
        clarifying_questions=["Q1?", "Q2?", "Q3?", "Q4?"],
    )
    assert len(trimmed.clarifying_questions) == 3

    clear = AmbiguityAssessment(is_clear=True, clarifying_questions=["Should be cleared?"])
    assert clear.clarifying_questions == []


def test_search_plan_and_market_brief_validation():
    """Verify SearchPlan and MarketBrief Pydantic schemas enforce required structure."""
    plan = SearchPlan(
        primary_title="Data Analyst",
        alternative_titles=["BI Analyst", "bi analyst", "Product Analyst"],
        target_location="Bangalore",
        country_code="IN",
    )
    assert plan.country_code == "in"
    # Case-insensitive duplicate alternative title ("bi analyst") removed
    assert plan.alternative_titles == ["BI Analyst", "Product Analyst"]

    brief = MarketBrief(
        market_summary="Strong demand for Data Analysts in Bangalore across tech and fintech employers.",
        market_insights=[
            MarketInsight(
                finding="SQL and Python appear in the majority of postings.",
                supporting_evidence="34 of 45 analysed postings explicitly request SQL and Python.",
                postings_count=34,
                confidence_level="High",
                confidence_explanation="Consistent pattern across 45 real postings.",
            )
        ],
        recommendations=Recommendations(
            recommended_job_title="Data Analyst (SQL & Python)",
            suggested_salary_band="INR 8,00,000 - 14,00,000 per annum",
            priority_skills=["SQL", "Python", "Power BI"],
            hiring_recommendations=["Highlight hybrid flexibility and modern BI stack."],
            data_vs_recommendation_note="Salary median is observed from 18 postings; band positioning is our strategic advice.",
        ),
        hiring_outlook="Competitive",
        hiring_outlook_explanation="Multiple employers actively compete for SQL/Python analysts in Bangalore.",
        run_notes=RunNotes(
            original_request={"role": "Data Analyst", "location": "Bangalore"},
            search_plan=plan.model_dump(),
            postings_collected=45,
            postings_analysed=45,
            unique_employers=31,
            search_attempts=1,
        ),
    )
    assert brief.hiring_outlook == "Competitive"
    assert brief.market_insights[0].confidence_level == "High"


def test_missing_api_credentials_and_placeholder_rejection(monkeypatch):
    """Missing keys or .env.example placeholders must raise clear ConfigurationError messages."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.setenv("ADZUNA_APP_KEY", "   ")

    settings = get_settings()
    assert settings.gemini_api_key is None
    assert settings.adzuna_app_id is None
    assert settings.adzuna_app_key is None

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        get_llm(settings)

    with pytest.raises(ConfigurationError, match="ADZUNA_APP_ID"):
        require_adzuna_credentials(settings)


def test_invalid_provider_and_numeric_config_errors(monkeypatch):
    """Unsupported LLM_PROVIDER or malformed numeric settings raise ConfigurationError."""
    monkeypatch.setenv("LLM_PROVIDER", "unsupported_vendor")
    with pytest.raises(ConfigurationError, match="Unsupported LLM_PROVIDER"):
        get_settings()

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("ADZUNA_TIMEOUT_SECONDS", "-5")
    with pytest.raises(ConfigurationError, match="ADZUNA_TIMEOUT_SECONDS"):
        get_settings()
