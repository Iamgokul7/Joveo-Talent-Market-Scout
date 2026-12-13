"""
Phase C tests for Stage 5 Structured MarketBrief generation, evidence-integrity
enforcement, confidence calibration, zero-result & LLM-failure fallbacks, and
JSON / Markdown report exports.
"""

from typing import Any
from langgraph.checkpoint.memory import MemorySaver

from app.agent.graph import build_scout_graph
from app.agent.schemas import (
    AmbiguityAssessment,
    MarketBrief,
    MarketInsight,
    Recommendations,
    RunNotes,
    SearchPlan,
)
from app.services.report_service import (
    calibrate_confidence,
    enforce_brief_data_integrity,
    export_brief_to_json,
    export_brief_to_markdown,
)
from tests.conftest import MockStructuredLLM, build_mock_jobs_tool, make_sample_jobs


def test_confidence_calibration_thresholds():
    """Verify deterministic High / Medium / Low confidence thresholds."""
    level_high, _ = calibrate_confidence(supporting_count=15, total_postings=30)
    assert level_high == "High"

    level_med, _ = calibrate_confidence(supporting_count=5, total_postings=12)
    assert level_med == "Medium"

    level_low, _ = calibrate_confidence(supporting_count=2, total_postings=5)
    assert level_low == "Low"


def test_enforce_brief_data_integrity_clamps_exaggerated_llm_numbers():
    """
    If an LLM draft exaggerates `postings_count` (e.g., claims 99 postings when only
    6 unique postings exist) or claims 'High' confidence on 6 postings,
    `enforce_brief_data_integrity` must clamp counts to <= 6, down-cap confidence
    to 'Medium'/'Low', and pin compensation/skills/run_notes to exact Python figures.
    """
    exaggerated_draft = MarketBrief(
        market_summary="Niche market summary across 6 collected postings in Austin.",
        market_insights=[
            MarketInsight(
                finding="Python is requested in postings.",
                supporting_evidence="Observed in collected postings.",
                postings_count=99,  # Exaggerated beyond actual 6 unique jobs!
                confidence_level="High",  # Invalid for a 6-posting sample!
                confidence_explanation="LLM overconfident label.",
            )
        ],
        recommendations=Recommendations(
            recommended_job_title="Backend Engineer",
            suggested_salary_band="USD 130,000 - 150,000",
            priority_skills=["Python"],
            hiring_recommendations=["Highlight Python stack."],
            data_vs_recommendation_note="Observed counts vs advice.",
        ),
        hiring_outlook="Hard to fill",
        hiring_outlook_explanation="Small local posting pool of 6 ads.",
        run_notes=RunNotes(
            original_request={"role": "Backend Engineer", "location": "Austin"},
            search_plan={"primary_title": "Backend Engineer"},
            postings_collected=999,  # Wrong LLM figure — must be overwritten!
            postings_analysed=999,
            unique_employers=999,
            search_attempts=1,
        ),
    )

    state: dict[str, Any] = {
        "raw_request": {"role": "Backend Engineer", "location": "Austin", "currency": "USD"},
        "validated_request": {"role": "Backend Engineer", "location": "Austin", "currency": "USD"},
        "search_plan": {"primary_title": "Backend Engineer", "target_location": "Austin"},
        "normalized_jobs": make_sample_jobs(count=6, country_code="us", currency="USD"),
        "unique_jobs": make_sample_jobs(count=6, country_code="us", currency="USD"),
        "demand_analysis": {"unique_employers": 4},
        "salary_analysis": {
            "currency": "USD",
            "disclosed_postings_count": 3,
            "total_postings_count": 6,
            "disclosure_percentage": 50.0,
            "min_salary": 130000.0,
            "p25_salary": 135000.0,
            "median_salary": 140000.0,
            "p75_salary": 145000.0,
            "max_salary": 150000.0,
            "middle_50_range": "USD 135,000 - USD 145,000 per year",
            "normalization_notes": [],
        },
        "skills_analysis": {
            "top_technical_skills": [
                {"skill": "Python", "category": "technical", "postings_count": 6, "percentage_of_postings": 100.0}
            ],
            "top_professional_skills": [],
            "total_unique_skills_detected": 1,
            "technical_skill_mentions": 6,
            "professional_skill_mentions": 0,
            "batches_processed": 1,
            "failed_batches_count": 0,
        },
        "search_attempts": 3,
        "retry_count": 2,
        "assumptions": ["Retry 1 broadened titles."],
        "data_limitations": ["Limited sample size: 6 postings."],
        "collection_warnings": [],
    }

    verified = enforce_brief_data_integrity(exaggerated_draft, state)  # type: ignore[arg-type]

    assert verified.market_insights[0].postings_count == 6
    assert verified.market_insights[0].confidence_level == "Low"
    assert verified.run_notes.unique_postings == 6
    assert verified.run_notes.postings_analysed == 6
    assert verified.run_notes.unique_employers == 4
    assert verified.run_notes.retries_used == 2
    assert verified.compensation_insights.median_salary == 140000.0


def test_llm_brief_failure_recovers_with_deterministic_fallback_and_exports():
    """
    If the LLM throws an error during Stage 5 `MarketBrief` generation, `generate_brief`
    falls back cleanly to a deterministic `MarketBrief` and exports valid JSON & Markdown.
    """

    class BriefFailingLLM(MockStructuredLLM):
        def with_structured_output(self, schema: Any):
            if schema is MarketBrief:
                class _FailingRunner:
                    def invoke(self, messages: Any):
                        raise RuntimeError("Simulated malformed LLM MarketBrief response")

                return _FailingRunner()
            return super().with_structured_output(schema)

    llm = BriefFailingLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Data Analyst",
            alternative_titles=["BI Analyst"],
            target_location="Bangalore",
            country_code="in",
        ),
    )
    tool_double = build_mock_jobs_tool(
        make_sample_jobs(count=12, country_code="in", currency="INR", base_salary=800000.0)
    )

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=tool_double)
    state = graph.invoke(
        {"raw_request": {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}},
        config={"configurable": {"thread_id": "thread-brief-fallback"}},
    )

    assert state["current_stage"] == "generate_brief"
    assert any("fallback brief" in err for err in state["analysis_errors"])

    # JSON export must validate cleanly back into MarketBrief
    parsed_from_json = MarketBrief.model_validate_json(state["report_json"])
    assert parsed_from_json.run_notes.unique_postings == 12
    assert parsed_from_json.compensation_insights.disclosed_postings_count == 6

    # Markdown export must contain all CSM sections and tables
    md = state["report_markdown"]
    assert "# Talent Market Brief:" in md
    assert "## 1. Market Summary" in md
    assert "## 4. Compensation Analysis" in md
    assert "## 5. Skills Demand Analysis" in md
    assert "## 6. Campaign & Job Description Recommendations" in md
    assert "## 7. Run Notes & Provenance" in md


def test_zero_result_report_json_and_markdown_exports():
    """Zero-posting run produces valid JSON and Markdown without fabricated numbers."""
    llm = MockStructuredLLM(
        ambiguity_result=AmbiguityAssessment(is_clear=True),
        search_plan_result=SearchPlan(
            primary_title="Niche Role",
            alternative_titles=[],
            target_location="Small Town",
            country_code="us",
        ),
    )
    empty_tool = build_mock_jobs_tool([])

    graph = build_scout_graph(checkpointer=MemorySaver(), llm=llm, jobs_tool=empty_tool)
    state = graph.invoke(
        {"raw_request": {"role": "Niche Role", "location": "Small Town", "currency": "USD"}},
        config={"configurable": {"thread_id": "thread-zero-export"}},
    )

    brief = MarketBrief.model_validate(state["market_brief"])
    assert brief.hiring_outlook == "Hard to fill"
    assert brief.compensation_insights.median_salary is None
    assert brief.skills_insights.top_technical_skills == []

    json_str = export_brief_to_json(brief)
    assert MarketBrief.model_validate_json(json_str).run_notes.unique_postings == 0

    md_str = export_brief_to_markdown(brief, demand_analysis=state["demand_analysis"])
    assert "No employer-disclosed salaries were present" in md_str
    assert "0 raw -> 0 deduplicated" in md_str
