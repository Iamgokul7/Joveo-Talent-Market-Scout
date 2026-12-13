"""
Phase F deliverable verification tests (offline — zero external API calls).

Verifies that both genuine live sample runs (`samples/clear_research/` and
`samples/human_in_the_loop/`) validate cleanly against the `MarketBrief`
Pydantic schema, match their paired deterministic `analysis_summary.json`
metrics, and that all mandatory documentation deliverables exist.
"""

import json
from pathlib import Path

from app.agent.schemas import MarketBrief

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_clear_research_sample_validates_and_matches_analysis():
    sample_dir = PROJECT_ROOT / "samples" / "clear_research"
    brief = MarketBrief.model_validate_json(
        (sample_dir / "market_brief.json").read_text(encoding="utf-8")
    )
    analysis = json.loads((sample_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    md = (sample_dir / "market_brief.md").read_text(encoding="utf-8")

    assert brief.run_notes.clarifying_questions_asked == []
    assert brief.run_notes.unique_postings == analysis["demand"]["total_postings"]
    assert brief.run_notes.unique_employers == analysis["demand"]["unique_employers"]
    assert (
        brief.compensation_insights.disclosed_postings_count
        == analysis["salary"]["disclosed_postings_count"]
    )
    assert brief.compensation_insights.median_salary == analysis["salary"]["median_salary"]
    assert "# Talent Market Brief:" in md


def test_human_in_the_loop_sample_validates_and_records_clarification():
    sample_dir = PROJECT_ROOT / "samples" / "human_in_the_loop"
    brief = MarketBrief.model_validate_json(
        (sample_dir / "market_brief.json").read_text(encoding="utf-8")
    )
    analysis = json.loads((sample_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    exchange = json.loads((sample_dir / "clarification_exchange.json").read_text(encoding="utf-8"))
    md = (sample_dir / "market_brief.md").read_text(encoding="utf-8")

    assert exchange["resumed_on_same_thread_id"] is True
    assert 1 <= len(brief.run_notes.clarifying_questions_asked) <= 3
    assert brief.run_notes.clarification_answers_provided is not None
    assert brief.run_notes.unique_postings == analysis["demand"]["total_postings"]
    assert brief.run_notes.unique_employers == analysis["demand"]["unique_employers"]
    assert brief.compensation_insights.median_salary == analysis["salary"]["median_salary"]
    assert "Clarifying Questions Asked:" in md


def test_mandatory_submission_docs_exist():
    required_files = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".env.example",
        PROJECT_ROOT / ".gitignore",
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "pytest.ini",
        PROJECT_ROOT / "samples" / "README.md",
        PROJECT_ROOT / "docs" / "technical_writeup.md",
        PROJECT_ROOT / "docs" / "demo_script.md",
        PROJECT_ROOT / "docs" / "screenshots" / "README.md",
    ]
    for path in required_files:
        assert path.is_file(), f"Missing required deliverable: {path}"
        assert len(path.read_text(encoding="utf-8").strip()) > 100
