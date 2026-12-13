"""Phase D tests: human-in-the-loop over HTTP (interrupt -> resume on the same thread)."""

import uuid

from tests.api_helpers import make_client, start_and_settle

AMBIGUOUS_REQUEST = {"role": "Engineer", "location": "Texas", "currency": "USD"}


def test_ambiguous_request_pauses_then_resumes_same_thread(ambiguous_mock_llm, mock_austin_jobs_tool):
    client = make_client(ambiguous_mock_llm, mock_austin_jobs_tool)
    thread_id, paused = start_and_settle(client, AMBIGUOUS_REQUEST)

    # --- paused by interrupt() ---
    assert paused["status"] == "awaiting_clarification"
    assert paused["current_stage"] == "clarify_request"
    questions = paused["clarification"]["questions"]
    assert 1 <= len(questions) <= 3
    assert paused["report_available"] is False
    assert "clarify_request" not in paused["completed_stages"]
    assert [c["schema"] for c in ambiguous_mock_llm.calls] == ["AmbiguityAssessment"]

    # --- resume with Command(resume=...) on the SAME thread_id ---
    answers = {
        questions[0]: "Backend Software Engineer",
        questions[1]: "Austin, Texas",
        questions[2]: "Mid-level",
    }
    resume = client.post(f"/api/scout/{thread_id}/resume", json={"answers": answers})
    assert resume.status_code == 202
    assert resume.json()["thread_id"] == thread_id

    # Wait for the resumed run to finish (poll the same endpoint).
    import time
    deadline = time.time() + 10
    while time.time() < deadline:
        done = client.get(f"/api/scout/{thread_id}").json()
        if done["status"] != "running":
            break
        time.sleep(0.05)

    assert done["status"] == "completed"
    assert done["thread_id"] == thread_id
    assert "clarify_request" in done["completed_stages"]
    assert done["progress"]["unique_postings"] == 12
    # The workflow was NOT restarted: ambiguity detection ran exactly once.
    schemas_called = [c["schema"] for c in ambiguous_mock_llm.calls]
    assert schemas_called.count("AmbiguityAssessment") == 1
    assert "Backend Software Engineer" in ambiguous_mock_llm.calls[1]["prompt"]
    report = client.get(f"/api/reports/{thread_id}").json()
    assert report["brief"]["run_notes"]["clarification_answers_provided"] == answers


def test_resume_rejected_when_session_is_not_paused(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    thread_id, status = start_and_settle(client)
    assert status["status"] == "completed"
    response = client.post(f"/api/scout/{thread_id}/resume", json={"answers": "anything"})
    assert response.status_code == 409


def test_duplicate_resume_is_rejected(ambiguous_mock_llm, mock_austin_jobs_tool):
    client = make_client(ambiguous_mock_llm, mock_austin_jobs_tool)
    thread_id, _ = start_and_settle(client, AMBIGUOUS_REQUEST)
    first = client.post(f"/api/scout/{thread_id}/resume", json={"answers": "Backend Software Engineer in Austin"})
    assert first.status_code == 202
    second = client.post(f"/api/scout/{thread_id}/resume", json={"answers": "again"})
    assert second.status_code == 409  # already running or already finished


def test_resume_validation_and_unknown_threads(clear_mock_llm, mock_bangalore_jobs_tool):
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)
    assert client.post(f"/api/scout/{uuid.uuid4()}/resume", json={"answers": "x"}).status_code == 404
    assert client.post("/api/scout/bad-id/resume", json={"answers": "x"}).status_code == 400
    assert client.post(f"/api/scout/{uuid.uuid4()}/resume", json={}).status_code == 422
    too_long = {"answers": "a" * 5000}
    assert client.post(f"/api/scout/{uuid.uuid4()}/resume", json=too_long).status_code == 422


def test_vague_answer_still_completes_without_reasking(ambiguous_mock_llm, mock_austin_jobs_tool):
    client = make_client(ambiguous_mock_llm, mock_austin_jobs_tool)
    thread_id, _ = start_and_settle(client, AMBIGUOUS_REQUEST)
    assert client.post(f"/api/scout/{thread_id}/resume", json={"answers": ""}).status_code == 202
    import time
    deadline = time.time() + 10
    while time.time() < deadline:
        done = client.get(f"/api/scout/{thread_id}").json()
        if done["status"] != "running":
            break
        time.sleep(0.05)
    assert done["status"] == "completed"
    assert done["clarification"] is None
