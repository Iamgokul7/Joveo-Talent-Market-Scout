"""
Phase G automated tests for LangGraph Store persistent memory, user isolation,
authentication, CSRF protection, and session ownership.
"""

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from app.agent.graph import build_scout_graph
from app.api.main import create_app
from app.services.memory_service import MemoryService
from tests.api_helpers import VALID_REQUEST, wait_until_settled


def test_memory_service_crud_and_user_isolation():
    store = InMemoryStore()
    mem = MemoryService(store)

    # Save & retrieve for user_a
    saved = mem.save_preferences(
        "user_a",
        {
            "preferred_roles": ["Data Analyst", "BI Analyst"],
            "preferred_locations": ["Bangalore"],
            "experience_level": "Entry-level",
            "technical_skills": ["Python", "SQL"],
            "preferred_industries": ["FinTech"],
            "salary_expectations": "INR 10,00,000+",
        },
    )
    assert saved["preferred_roles"] == ["Data Analyst", "BI Analyst"]
    assert saved["technical_skills"] == ["Python", "SQL"]

    # User B must see zero preferences from User A
    assert mem.get_preferences("user_b") == {}

    # Update single preference
    updated = mem.update_preference("user_a", "experience_level", "Mid-level")
    assert updated["experience_level"] == "Mid-level"

    # Delete single preference
    after_del = mem.delete_preference("user_a", "preferred_industries")
    assert "preferred_industries" not in after_del
    assert "technical_skills" in after_del

    # Clear all preferences
    mem.clear_preferences("user_a")
    assert mem.get_preferences("user_a") == {}


def test_disabled_memory_does_not_save_or_retrieve():
    mem = MemoryService(InMemoryStore())
    mem.save_preferences("u1", {"preferred_roles": ["Data Analyst"]})
    mem.set_memory_enabled("u1", False)

    assert mem.is_memory_enabled("u1") is False
    assert mem.get_preferences("u1", respect_toggle=True) == {}
    # Saving while disabled (respect_toggle=True) is a no-op
    assert mem.save_preferences("u1", {"preferred_locations": ["Austin"]}, respect_toggle=True) == {}

    # Re-enabling restores previously saved preferences without the ignored write
    mem.set_memory_enabled("u1", True)
    restored = mem.get_preferences("u1", respect_toggle=True)
    assert restored["preferred_roles"] == ["Data Analyst"]
    assert "preferred_locations" not in restored


def test_preferences_injected_across_separate_sessions_and_restart(
    clear_mock_llm, mock_bangalore_jobs_tool
):
    """
    Simulate an app restart by instantiating two separate `create_app()` instances
    sharing the same Store & Checkpointer (as PostgresStore + PostgresSaver do).
    """
    shared_store = InMemoryStore()
    shared_cp = MemorySaver()

    # App instance 1: User logs in and saves preferences
    g1 = build_scout_graph(checkpointer=shared_cp, store=shared_store, llm=clear_mock_llm, jobs_tool=mock_bangalore_jobs_tool)
    app1 = create_app(graph=g1, store=shared_store, auth_enabled=True)
    c1 = TestClient(app1)

    login1 = c1.post("/api/auth/login", json={"username": "demo", "password": "joveo-demo-2026"})
    assert login1.status_code == 200
    csrf1 = login1.json()["csrf_token"]

    put_res = c1.put(
        "/api/memory",
        json={"preferred_locations": ["Bangalore"], "technical_skills": ["Python", "SQL"]},
        headers={"X-CSRF-Token": csrf1},
    )
    assert put_res.status_code == 200

    # App instance 2 (simulated restart): preferences persist & are injected into new run
    g2 = build_scout_graph(checkpointer=shared_cp, store=shared_store, llm=clear_mock_llm, jobs_tool=mock_bangalore_jobs_tool)
    app2 = create_app(graph=g2, store=shared_store, auth_enabled=True)
    c2 = TestClient(app2)

    login2 = c2.post("/api/auth/login", json={"username": "demo", "password": "joveo-demo-2026"})
    assert login2.status_code == 200
    csrf2 = login2.json()["csrf_token"]

    mem_get = c2.get("/api/memory").json()
    assert mem_get["preferences"]["technical_skills"] == ["Python", "SQL"]

    run_res = c2.post("/api/scout/run", json=VALID_REQUEST, headers={"X-CSRF-Token": csrf2})
    assert run_res.status_code == 202
    tid = run_res.json()["thread_id"]
    settled = wait_until_settled(c2, tid)
    assert settled["status"] == "completed"

    # Verify saved preferences were injected into the LLM prompt
    assert any("Python, SQL" in call["prompt"] for call in clear_mock_llm.calls)


def test_auth_csrf_and_user_session_isolation(clear_mock_llm, mock_bangalore_jobs_tool):
    shared_store = InMemoryStore()
    graph = build_scout_graph(store=shared_store, llm=clear_mock_llm, jobs_tool=mock_bangalore_jobs_tool)
    app = create_app(graph=graph, store=shared_store, auth_enabled=True)

    anon = TestClient(app)
    assert anon.get("/", follow_redirects=False).status_code == 302
    assert anon.get("/api/scout").status_code == 401
    assert anon.get("/api/memory").status_code == 401
    assert anon.post("/api/auth/login", json={"username": "demo", "password": "wrong"}).status_code == 401

    # User 1 logs in and starts a research session
    user1 = TestClient(app)
    l1 = user1.post("/api/auth/login", json={"username": "demo", "password": "joveo-demo-2026"})
    assert l1.status_code == 200
    csrf1 = l1.json()["csrf_token"]

    # Missing CSRF header must return 403
    assert user1.post("/api/scout/run", json=VALID_REQUEST).status_code == 403

    r1 = user1.post("/api/scout/run", json=VALID_REQUEST, headers={"X-CSRF-Token": csrf1})
    assert r1.status_code == 202
    tid1 = r1.json()["thread_id"]
    wait_until_settled(user1, tid1)

    # User 2 logs in and must NOT see User 1's session, report, or memory
    user2 = TestClient(app)
    l2 = user2.post("/api/auth/login", json={"username": "recruiter", "password": "joveo-recruiter-2026"})
    assert l2.status_code == 200

    assert user2.get("/api/scout").json()["sessions"] == []
    assert user2.get(f"/api/scout/{tid1}").status_code == 404
    assert user2.get(f"/api/reports/{tid1}").status_code == 404
    assert user2.get("/api/memory").json()["preferences"] == {}
