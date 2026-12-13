"""
Unit tests for the complete LangGraph workflow, Conditional Edge 1, MemorySaver
checkpointing, `interrupt()` pause, and `Command(resume=...)` same-thread resumption.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import ValidationError
import pytest

from app.agent.graph import build_scout_graph


def test_clear_request_skips_clarification_pause(clear_mock_llm, mock_bangalore_jobs_tool):
    """
    A clear request (e.g., 'Data Analyst, Bangalore') must skip `clarify_request`,
    never trigger `interrupt()`, and run straight through to `generate_brief`.
    """
    checkpointer = MemorySaver()
    graph = build_scout_graph(
        checkpointer=checkpointer,
        llm=clear_mock_llm,
        jobs_tool=mock_bangalore_jobs_tool,
    )
    config = {"configurable": {"thread_id": "thread-clear-bangalore-1"}}

    final_state = graph.invoke(
        {
            "raw_request": {
                "role": "Data Analyst",
                "location": "Bangalore",
                "currency": "INR",
            }
        },
        config=config,
    )

    assert "__interrupt__" not in final_state
    assert final_state["is_clear"] is True
    assert final_state["clarifying_questions"] == []
    assert final_state["clarification_completed"] is False
    assert final_state["search_plan"]["primary_title"] == "Data Analyst"
    assert final_state["search_plan"]["country_code"] == "in"
    assert len(final_state["unique_jobs"]) == 12
    assert final_state["current_stage"] == "generate_brief"
    assert final_state["market_brief"] is not None
    assert final_state["report_json"] is not None
    assert final_state["report_markdown"] is not None

    snapshot = graph.get_state(config)
    assert snapshot.next == ()


def test_ambiguous_request_triggers_interrupt_and_resumes_on_same_thread(
    ambiguous_mock_llm,
    mock_austin_jobs_tool,
):
    """
    An ambiguous request (e.g., 'Engineer, Texas') must:
    1. Pause inside `clarify_request` using LangGraph `interrupt()`.
    2. Surface 1-3 clarifying questions to the caller.
    3. Preserve checkpointed state under the same `thread_id` in `MemorySaver`.
    4. Resume from `clarify_request` via `Command(resume=...)` WITHOUT re-running
       `intake_and_validate` or `detect_ambiguity`, and complete the full pipeline
       through `generate_brief`.
    """
    checkpointer = MemorySaver()
    graph = build_scout_graph(
        checkpointer=checkpointer,
        llm=ambiguous_mock_llm,
        jobs_tool=mock_austin_jobs_tool,
    )
    thread_id = "thread-ambiguous-texas-42"
    config = {"configurable": {"thread_id": thread_id}}

    # Step 1: Initial run should pause at clarify_request
    paused_result = graph.invoke(
        {
            "raw_request": {
                "role": "Engineer",
                "location": "Texas",
                "currency": "USD",
            }
        },
        config=config,
    )

    assert "__interrupt__" in paused_result
    interrupts = paused_result["__interrupt__"]
    assert len(interrupts) == 1

    interrupt_payload = interrupts[0].value
    assert interrupt_payload["type"] == "clarification_required"
    assert 1 <= len(interrupt_payload["questions"]) <= 3
    assert "discipline" in interrupt_payload["questions"][0].lower()

    # Verify MemorySaver holds the paused checkpoint at `clarify_request` on THIS thread_id
    paused_snapshot = graph.get_state(config)
    assert paused_snapshot.next == ("clarify_request",)
    assert paused_snapshot.config["configurable"]["thread_id"] == thread_id
    assert paused_snapshot.values["validated_request"]["role"] == "Engineer"

    # A different thread_id must have NO saved state in MemorySaver
    other_snapshot = graph.get_state({"configurable": {"thread_id": "different-thread-999"}})
    assert other_snapshot.values == {}

    # Exactly 1 LLM call happened before the pause (AmbiguityAssessment)
    assert len(ambiguous_mock_llm.calls) == 1
    assert ambiguous_mock_llm.calls[0]["schema"] == "AmbiguityAssessment"

    # Step 2: Resume the SAME thread_id using Command(resume=...)
    user_answers = {
        interrupt_payload["questions"][0]: "Backend Software Engineer (Python)",
        interrupt_payload["questions"][1]: "Austin, Texas",
        interrupt_payload["questions"][2]: "Mid-level (3-5 years)",
    }
    resumed_state = graph.invoke(Command(resume=user_answers), config=config)

    # Verify graph completed without re-running detect_ambiguity!
    assert "__interrupt__" not in resumed_state
    assert resumed_state["clarification_completed"] is True
    assert resumed_state["is_clear"] is True
    assert resumed_state["clarification_answers"] == user_answers
    assert resumed_state["validated_request"]["role"] == "Engineer"
    assert resumed_state["search_plan"]["primary_title"] == "Backend Software Engineer"
    assert resumed_state["search_plan"]["target_location"] == "Austin, Texas"
    assert len(resumed_state["unique_jobs"]) == 12
    assert resumed_state["current_stage"] == "generate_brief"
    assert resumed_state["market_brief"]["run_notes"]["unique_postings"] == 12

    # Verify `AmbiguityAssessment` ran ONLY once (before pause), and immediately
    # after resume the next LLM call was `SearchPlan`.
    schemas_called = [c["schema"] for c in ambiguous_mock_llm.calls]
    assert schemas_called.count("AmbiguityAssessment") == 1
    assert schemas_called[1] == "SearchPlan"
    assert "Backend Software Engineer (Python)" in ambiguous_mock_llm.calls[1]["prompt"]

    final_snapshot = graph.get_state(config)
    assert final_snapshot.next == ()


def test_vague_clarification_answer_does_not_loop_infinitely(
    ambiguous_mock_llm,
    mock_austin_jobs_tool,
):
    """
    If a user submits an empty or incomplete clarification answer, the graph must
    record an explicit assumption and move forward through `generate_brief` rather
    than trapping the user in a repeated questioning loop.
    """
    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        llm=ambiguous_mock_llm,
        jobs_tool=mock_austin_jobs_tool,
    )
    config = {"configurable": {"thread_id": "thread-vague-answer-1"}}

    paused = graph.invoke(
        {"raw_request": {"role": "Engineer", "location": "Texas"}},
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(Command(resume=""), config=config)
    assert "__interrupt__" not in resumed
    assert resumed["clarification_completed"] is True
    assert resumed["current_stage"] == "generate_brief"
    assert any("brief or partial" in a for a in resumed["assumptions"])


def test_invalid_graph_input_raises_validation_error(clear_mock_llm, mock_bangalore_jobs_tool):
    """Submitting invalid raw_request data into the graph raises a clean error at intake."""
    graph = build_scout_graph(
        checkpointer=MemorySaver(),
        llm=clear_mock_llm,
        jobs_tool=mock_bangalore_jobs_tool,
    )

    with pytest.raises(ValidationError):
        graph.invoke(
            {"raw_request": {"role": "", "location": "Bangalore"}},
            config={"configurable": {"thread_id": "thread-invalid-role"}},
        )

    with pytest.raises(ValueError, match="raw_request"):
        graph.invoke(
            {},
            config={"configurable": {"thread_id": "thread-missing-raw-request"}},
        )
