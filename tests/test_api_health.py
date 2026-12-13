"""Phase D tests: app initialization, health endpoint, settings endpoint."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.main import app, create_app
from tests.api_helpers import make_client


def test_app_initializes_with_expected_routes():
    assert isinstance(app, FastAPI)
    paths = set(app.openapi()["paths"])
    for expected in (
        "/api/health",
        "/api/scout/run",
        "/api/scout/{thread_id}",
        "/api/scout/{thread_id}/resume",
        "/api/reports/{thread_id}",
        "/api/reports/{thread_id}/json",
        "/api/reports/{thread_id}/markdown",
    ):
        assert expected in paths


def test_health_endpoint_returns_exact_payload():
    client = TestClient(create_app(graph=object()))
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "Joveo Talent Market Scout Agent",
    }


def test_settings_endpoint_never_exposes_secrets(monkeypatch, clear_mock_llm, mock_bangalore_jobs_tool):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key-for-test-123")
    monkeypatch.setenv("ADZUNA_APP_ID", "fake-adzuna-id-456")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake-adzuna-key-789")
    client = make_client(clear_mock_llm, mock_bangalore_jobs_tool)

    response = client.get("/api/settings")
    assert response.status_code == 200
    body = response.json()
    assert body["llm_key_configured"] is True
    assert body["adzuna_configured"] is True
    for secret in ("fake-gemini-key-for-test-123", "fake-adzuna-id-456", "fake-adzuna-key-789"):
        assert secret not in response.text
    assert client.get("/api/health").text.count("fake-") == 0
