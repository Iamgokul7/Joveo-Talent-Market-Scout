"""Phase D tests: HTML pages and static assets are served and contain no secrets."""

from pathlib import Path

import pytest

from tests.api_helpers import make_client

PAGES = {
    "/": "Welcome to the Talent Market Scout",
    "/research": "Research request",
    "/analytics": "Job demand",
    "/reports": "Research session",
    "/settings": "Configuration status",
}
STATIC_ASSETS = [
    "/static/css/app.css",
    "/static/js/common.js",
    "/static/js/research.js",
    "/static/js/overview.js",
    "/static/js/analytics.js",
    "/static/js/reports.js",
    "/static/js/settings.js",
]


@pytest.fixture
def client(clear_mock_llm, mock_bangalore_jobs_tool):
    return make_client(clear_mock_llm, mock_bangalore_jobs_tool)


@pytest.mark.parametrize("path,marker", list(PAGES.items()))
def test_pages_render(client, path, marker):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert marker in response.text
    assert "Joveo" in response.text
    # Sidebar navigation is present on every page
    for label in ("Overview", "New Market Research", "Market Analytics", "Reports", "Settings"):
        assert label in response.text


@pytest.mark.parametrize("asset", STATIC_ASSETS)
def test_static_assets_are_served(client, asset):
    assert client.get(asset).status_code == 200


def test_unknown_page_is_404(client):
    assert client.get("/does-not-exist").status_code == 404


def test_no_credentials_appear_in_pages_or_scripts(client, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key-for-test-123")
    monkeypatch.setenv("ADZUNA_APP_KEY", "fake-adzuna-key-789")
    for path in list(PAGES) + STATIC_ASSETS:
        text = client.get(path).text
        assert "fake-gemini-key-for-test-123" not in text
        assert "fake-adzuna-key-789" not in text
        assert "GEMINI_API_KEY" not in text and "ADZUNA_APP_KEY" not in text


def test_js_files_do_not_use_hardcoded_mock_results():
    js_dir = Path(__file__).resolve().parent.parent / "app" / "static" / "js"
    combined = "".join(p.read_text(encoding="utf-8") for p in js_dir.glob("*.js")).lower()
    assert "mockdata" not in combined and "sample_data" not in combined and "lorem ipsum" not in combined
