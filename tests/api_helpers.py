"""Helpers shared by the Phase D API tests (mock LLM / tool only — no live API calls)."""

import threading
import time
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from app.agent.graph import build_scout_graph
from app.api.main import create_app

VALID_REQUEST = {"role": "Data Analyst", "location": "Bangalore", "currency": "INR"}


def make_client(llm: Any, jobs_tool: Any, max_active_sessions: int = 5) -> TestClient:
    """TestClient over the REAL LangGraph workflow wired with mock LLM + mock jobs tool."""
    graph = build_scout_graph(llm=llm, jobs_tool=jobs_tool)
    app = create_app(graph=graph, max_active_sessions=max_active_sessions)
    # raise_server_exceptions=False lets us assert on the JSON 500 handler.
    return TestClient(app, raise_server_exceptions=False)


def wait_until_settled(client: TestClient, thread_id: str, timeout: float = 10.0) -> dict[str, Any]:
    """Poll the status endpoint until the run is no longer 'running'."""
    deadline = time.time() + timeout
    payload: dict[str, Any] = {}
    while time.time() < deadline:
        payload = client.get(f"/api/scout/{thread_id}").json()
        if payload["status"] != "running":
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Session did not settle within {timeout}s: {payload.get('status')}")


def start_and_settle(client: TestClient, body: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    response = client.post("/api/scout/run", json=body or VALID_REQUEST)
    assert response.status_code == 202, response.text
    thread_id = response.json()["thread_id"]
    return thread_id, wait_until_settled(client, thread_id)


class BlockingGraph:
    """Fake graph whose stream() blocks until released — used to test concurrency rules."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def stream(self, graph_input: Any, config: Any = None, stream_mode: str = "updates"):
        self.release.wait(timeout=10)
        yield {"intake_and_validate": {}}

    def get_state(self, config: Any) -> Any:
        return SimpleNamespace(next=(), values={}, tasks=())


class BrokenStateGraph:
    """Fake graph whose get_state() raises, to exercise the generic 500 handler."""

    def stream(self, graph_input: Any, config: Any = None, stream_mode: str = "updates"):
        return iter(())

    def get_state(self, config: Any) -> Any:
        raise RuntimeError("secret-internal-detail")
