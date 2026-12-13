"""Phase D tests: starting research, thread IDs, validation, status retrieval, LangGraph use."""

import uuid

from tests.api_helpers import VALID_REQUEST, make_client, start_and_settle


def test_valid_request_runs_real_graph_to_completion(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)

    response = client.post("/api/scout/run", json=VALID_REQUEST)
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "running"
    assert body["status_url"] == f"/api/scout/{body['thread_id']}"
    uuid.UUID(body["thread_id"])  # a valid UUID thread id was generated

    thread_id, status = start_and_settle(client)
    assert status["status"] == "completed"
    assert status["report_available"] is True
    assert status["progress"]["unique_postings"] == 12
    assert status["progress"]["search_attempts"] == 1
    assert status["analysis"]["demand"]["total_postings"] == 12
    assert "traceable_job_ids" not in status["analysis"]["demand"]
    assert "supporting_job_ids" not in status["analysis"]["salary"]
    assert status["clarification"] is None
    for node in ("intake_and_validate", "detect_ambiguity", "plan_search", "collect_jobs", "analyze_market", "generate_brief"):
        assert node in status["completed_stages"]
    assert "clarify_request" not in status["completed_stages"]

    # The existing LangGraph nodes really ran against our mock LLM.
    schemas_called = [c["schema"] for c in clear_mock_llm.calls]
    assert "AmbiguityAssessment" in schemas_called
    assert "ToolBoundLLM" in schemas_called  # collect_jobs used llm.bind_tools
    assert "MarketBrief" in schemas_called


def test_each_run_gets_a_unique_thread_id(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    first, _ = start_and_settle(client)
    second, _ = start_and_settle(client)
    assert first != second
    listing = client.get("/api/scout").json()["sessions"]
    assert {s["thread_id"] for s in listing} == {first, second}
    assert all(s["summary"]["unique_postings"] == 12 for s in listing)


def test_search_preferences_override_the_search_plan(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    body = {**VALID_REQUEST, "country_code": "in", "target_postings_count": 120, "max_days_old": 14}
    thread_id, status = start_and_settle(client, body)
    plan = status["progress"]["search_plan"]
    assert plan["target_postings_count"] == 120
    assert plan["max_days_old"] == 14
    assert plan["country_code"] == "in"
    assumptions = client.get(f"/api/reports/{thread_id}").json()["brief"]["run_notes"]["assumptions"]
    assert any("User-specified search preferences" in a for a in assumptions)


def test_invalid_requests_are_rejected_with_422(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    bad_bodies = [
        {"location": "Bangalore"},                                   # missing role
        {"role": "", "location": "Bangalore"},                        # empty role
        {"role": "Data Analyst", "location": "12345"},                # location without letters
        {"role": "Data Analyst", "location": "Bangalore", "currency": "XYZ"},
        {"role": "Data Analyst", "location": "Bangalore", "country_code": "zz"},
        {"role": "Data Analyst", "location": "Bangalore", "target_postings_count": 5000},
        {"role": "Data Analyst", "location": "Bangalore", "max_days_old": 0},
    ]
    for body in bad_bodies:
        response = client.post("/api/scout/run", json=body)
        assert response.status_code == 422, body
        assert "detail" in response.json()
    assert client.get("/api/scout").json()["sessions"] == []  # nothing was started


def test_status_for_unknown_and_malformed_thread_ids(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    assert client.get(f"/api/scout/{uuid.uuid4()}").status_code == 404
    assert client.get("/api/scout/not-a-uuid").status_code == 400
