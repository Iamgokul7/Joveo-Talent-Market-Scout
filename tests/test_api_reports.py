"""Phase D tests: report retrieval and JSON / Markdown downloads."""

import uuid

from app.agent.schemas import MarketBrief
from tests.api_helpers import make_client, start_and_settle


def test_report_endpoint_returns_validated_brief(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    thread_id, _ = start_and_settle(client)

    response = client.get(f"/api/reports/{thread_id}")
    assert response.status_code == 200
    body = response.json()
    brief = MarketBrief.model_validate(body["brief"])  # still a valid MarketBrief
    assert body["thread_id"] == thread_id
    assert brief.run_notes.unique_postings == 12
    assert brief.run_notes.unique_employers == body["analysis"]["demand"]["unique_employers"]
    assert brief.compensation_insights.disclosed_postings_count == 6
    assert body["analysis"]["skills"]["top_technical_skills"]


def test_json_download_has_attachment_header_and_valid_content(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    thread_id, _ = start_and_settle(client)

    response = client.get(f"/api/reports/{thread_id}/json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert thread_id[:8] in disposition and disposition.endswith('.json"')
    assert MarketBrief.model_validate_json(response.text).run_notes.unique_postings == 12


def test_markdown_download_has_attachment_header_and_sections(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    thread_id, _ = start_and_settle(client)

    response = client.get(f"/api/reports/{thread_id}/markdown")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    disposition = response.headers["content-disposition"]
    assert thread_id[:8] in disposition and disposition.endswith('.md"')
    assert response.text.startswith("# Talent Market Brief:")
    assert "## 4. Compensation Analysis" in response.text
    assert "Top Hiring Employer" in response.text  # demand table came from the stored analysis


def test_each_report_belongs_to_its_own_session(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    first, _ = start_and_settle(client, {"role": "Data Analyst", "location": "Bangalore"})
    second, _ = start_and_settle(client, {"role": "Business Analyst", "location": "Pune"})

    first_json = client.get(f"/api/reports/{first}/json").json()
    second_json = client.get(f"/api/reports/{second}/json").json()
    assert first_json["run_notes"]["original_request"]["role"] == "Data Analyst"
    assert second_json["run_notes"]["original_request"]["role"] == "Business Analyst"
    assert second_json["run_notes"]["original_request"]["location"] == "Pune"


def test_reports_unavailable_before_completion_or_for_unknown_sessions(ambiguous_mock_llm, mock_austin_jobs_tool):
    client = make_client(ambiguous_mock_llm, mock_austin_jobs_tool)
    thread_id, paused = start_and_settle(client, {"role": "Engineer", "location": "Texas"})
    assert paused["status"] == "awaiting_clarification"

    for suffix in ("", "/json", "/markdown"):
        assert client.get(f"/api/reports/{thread_id}{suffix}").status_code == 409
        assert client.get(f"/api/reports/{uuid.uuid4()}{suffix}").status_code == 404
        assert client.get(f"/api/reports/not-a-uuid{suffix}").status_code == 400
