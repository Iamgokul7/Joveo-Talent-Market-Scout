"""
Research session manager: runs the existing LangGraph workflow in background threads.

Why threads?
  `graph.stream()` is synchronous and can take a minute (LLM + Adzuna calls).
  Calling it inside an `async def` endpoint would freeze the whole web server,
  so each run is submitted to a ThreadPoolExecutor and the endpoint returns
  immediately. The browser then polls the status endpoint.

How state is kept:
  * LangGraph state/checkpoints live in the graph's MemorySaver, keyed by thread_id.
  * This manager keeps a small in-memory SessionRecord per thread_id (status,
    finished nodes, interrupt payload, error). Both are lost on server restart.
"""

import logging
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from langgraph.types import Command

from app.config import ConfigurationError

logger = logging.getLogger("joveo.sessions")

STATUS_RUNNING = "running"
STATUS_AWAITING = "awaiting_clarification"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

THREAD_ID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

# Human-readable labels for each real graph node (used by the progress UI).
STAGE_LABELS: dict[str, str] = {
    "intake_and_validate": "Validating Request",
    "detect_ambiguity": "Understanding Search Intent",
    "clarify_request": "Awaiting Clarification",
    "plan_search": "Planning Search",
    "collect_jobs": "Collecting Job Postings",
    "evaluate_sufficiency": "Evaluating Search Results",
    "broaden_search": "Broadening Search",
    "analyze_market": "Analyzing Market (Demand, Compensation, Skills)",
    "generate_brief": "Generating Market Brief",
}


class InvalidThreadIdError(ValueError):
    """The thread_id is not a valid UUID."""


class SessionNotFoundError(KeyError):
    """No session exists for this thread_id."""


class SessionConflictError(RuntimeError):
    """The requested action is not allowed in the session's current state."""


class TooManyActiveSessionsError(RuntimeError):
    """Too many workflows are running at the same time."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _friendly_workflow_error(exc: Exception) -> str:
    """
    Map common upstream LLM / network failures to safe, actionable user messages
    without exposing internal stack traces or secret values.
    """
    text = f"{exc.__class__.__name__}: {exc}".upper()
    if "API_KEY_INVALID" in text or "PERMISSION_DENIED" in text or "401" in text or "403" in text:
        return (
            "LLM authentication failed (HTTP 401/403 or invalid API key). "
            "Please verify GEMINI_API_KEY in your server .env file."
        )
    if "RESOURCE_EXHAUSTED" in text or "429" in text or "QUOTA" in text or "RATE" in text:
        return (
            "LLM API rate limit or quota exceeded (HTTP 429). "
            "Please wait a minute and try your research request again."
        )
    if "NOT_FOUND" in text or "404" in text:
        return (
            "Configured LLM model was not found (HTTP 404). "
            "Check GEMINI_MODEL in your .env file (recommended: gemini-3.5-flash-lite)."
        )
    if "TIMEOUT" in text or "TIMED OUT" in text or "DEADLINE_EXCEEDED" in text:
        return "The upstream AI model request timed out. Please try again."
    return "The research workflow failed unexpectedly. Please try again; details are in the server log."


@dataclass
class SessionRecord:
    """Lightweight bookkeeping for one research session (one LangGraph thread)."""

    thread_id: str
    request: dict[str, Any]
    owner_id: str = "local-dev"
    status: str = STATUS_RUNNING
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    completed_nodes: list[str] = field(default_factory=list)
    active_node: str | None = "intake_and_validate"
    clarification: dict[str, Any] | None = None
    error: str | None = None
    failed_node: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def touch(self) -> None:
        self.updated_at = _now()


class SessionManager:
    """Starts, resumes, and reports on LangGraph research sessions."""

    def __init__(self, graph: Any, max_workers: int = 4, max_active_sessions: int = 5):
        self._graph = graph
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="scout")
        self._max_active_sessions = max_active_sessions
        self._records: dict[str, SessionRecord] = {}
        self._registry_lock = threading.Lock()

    # ----- lookups -------------------------------------------------------
    def get_record(self, thread_id: str, user_id: str | None = None) -> SessionRecord:
        if not THREAD_ID_PATTERN.match(thread_id or ""):
            raise InvalidThreadIdError("thread_id must be a valid UUID.")
        record = self._records.get(thread_id)
        if record is None:
            raise SessionNotFoundError(thread_id)
        if user_id is not None and record.owner_id != user_id:
            raise SessionNotFoundError(thread_id)
        return record

    def get_values(self, thread_id: str) -> dict[str, Any]:
        """Return the checkpointed LangGraph state values for a session."""
        self.get_record(thread_id)
        snapshot = self._graph.get_state(self._config(thread_id))
        return dict(snapshot.values or {})

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    # ----- start / resume ------------------------------------------------
    def start_session(
        self,
        raw_request: dict[str, Any],
        user_id: str = "local-dev",
        memory_enabled: bool = True,
        user_preferences: dict[str, Any] | None = None,
    ) -> str:
        with self._registry_lock:
            active = sum(1 for r in self._records.values() if r.status == STATUS_RUNNING)
            if active >= self._max_active_sessions:
                raise TooManyActiveSessionsError(
                    f"{active} research sessions are already running. Please wait for one to finish."
                )
            thread_id = str(uuid.uuid4())
            record = SessionRecord(
                thread_id=thread_id,
                request=dict(raw_request),
                owner_id=user_id,
            )
            self._records[thread_id] = record

        logger.info("Starting research session %s for user=%s", thread_id, user_id)
        initial_state: dict[str, Any] = {
            "raw_request": dict(raw_request),
            "user_id": user_id,
            "memory_enabled": bool(memory_enabled),
            "user_preferences": dict(user_preferences or {}),
        }
        self._executor.submit(self._run_graph, record, initial_state)
        return thread_id

    def resume_session(self, thread_id: str, answers: dict[str, str] | str) -> None:
        record = self.get_record(thread_id)
        with record.lock:
            # Guards against duplicate resumes and resuming sessions that are not paused.
            if record.status != STATUS_AWAITING:
                raise SessionConflictError(
                    f"Session is '{record.status}', not waiting for clarification."
                )
            record.status = STATUS_RUNNING
            record.clarification = None
            record.active_node = "clarify_request"
            record.touch()

        logger.info("Resuming research session %s", thread_id)
        # Same thread_id + Command(resume=...) continues the paused graph run.
        self._executor.submit(self._run_graph, record, Command(resume=answers))

    # ----- background worker ---------------------------------------------
    def _run_graph(self, record: SessionRecord, graph_input: Any) -> None:
        config = self._config(record.thread_id)
        try:
            for chunk in self._graph.stream(graph_input, config=config, stream_mode="updates"):
                for node_name in chunk:
                    if not node_name.startswith("__"):
                        record.completed_nodes.append(node_name)
                record.active_node = self._next_node(config)
                record.touch()

            snapshot = self._graph.get_state(config)
            if snapshot.next:
                record.clarification = self._interrupt_payload(snapshot)
                record.active_node = "clarify_request"
                record.status = STATUS_AWAITING
            else:
                record.active_node = None
                record.status = STATUS_COMPLETED
        except ConfigurationError as exc:
            # Missing .env credentials etc. — the message is written for end users.
            self._fail(record, str(exc))
        except Exception as exc:  # noqa: BLE001 - never let a worker thread die silently
            logger.exception("Research session %s failed", record.thread_id)
            self._fail(record, _friendly_workflow_error(exc))
        finally:
            record.touch()
            logger.info("Session %s is now '%s'", record.thread_id, record.status)

    def _fail(self, record: SessionRecord, message: str) -> None:
        record.failed_node = record.active_node
        record.error = message
        record.status = STATUS_FAILED
        record.active_node = None

    def _next_node(self, config: dict[str, Any]) -> str | None:
        try:
            upcoming = self._graph.get_state(config).next
            return upcoming[0] if upcoming else None
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _interrupt_payload(snapshot: Any) -> dict[str, Any]:
        for task in getattr(snapshot, "tasks", ()) or ():
            for item in getattr(task, "interrupts", ()) or ():
                if isinstance(item.value, dict):
                    return item.value
        values = snapshot.values or {}
        return {
            "type": "clarification_required",
            "questions": list(values.get("clarifying_questions") or []),
            "ambiguity_reasons": list(values.get("ambiguity_reasons") or []),
        }

    # ----- payload builders ----------------------------------------------
    def status_payload(self, thread_id: str) -> dict[str, Any]:
        record = self.get_record(thread_id)
        values = self.get_values(thread_id)

        analysis = None
        if values.get("demand_analysis") or values.get("salary_analysis") or values.get("skills_analysis"):
            analysis = analysis_view(values)

        queries = [
            {
                "attempt": h.get("attempt"),
                "what": h.get("what"),
                "where": h.get("where"),
                "country": h.get("country"),
                "page": h.get("page", 1),
                "returned_count": h.get("returned_count", 0),
                "status": h.get("status"),
            }
            for h in (values.get("search_history") or [])
        ]

        return {
            "thread_id": record.thread_id,
            "status": record.status,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "request": record.request,
            "current_stage": record.active_node,
            "current_stage_label": STAGE_LABELS.get(record.active_node or "", None),
            "completed_stages": list(record.completed_nodes),
            "failed_stage": record.failed_node,
            "clarification": record.clarification,
            "progress": {
                "search_attempts": values.get("search_attempts", 0),
                "retry_count": values.get("retry_count", 0),
                "raw_postings": len(values.get("normalized_jobs") or []),
                "unique_postings": len(values.get("unique_jobs") or []),
                "has_sufficient_postings": values.get("has_sufficient_postings"),
                "search_plan": values.get("search_plan") or None,
                "queries": queries,
            },
            "warnings": {
                "collection": list(values.get("collection_warnings") or []),
                "data_limitations": list(values.get("data_limitations") or []),
                "analysis_errors": list(values.get("analysis_errors") or []),
            },
            "analysis": analysis,
            "report_available": bool(values.get("market_brief")) and record.status == STATUS_COMPLETED,
            "error": record.error,
        }

    def list_summaries(self, user_id: str | None = None) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for record in sorted(self._records.values(), key=lambda r: r.created_at, reverse=True):
            if user_id is not None and record.owner_id != user_id:
                continue
            item: dict[str, Any] = {
                "thread_id": record.thread_id,
                "status": record.status,
                "created_at": record.created_at,
                "role": record.request.get("role"),
                "location": record.request.get("location"),
                "summary": None,
            }
            if record.status == STATUS_COMPLETED:
                try:
                    brief = self.get_values(record.thread_id).get("market_brief") or {}
                    if brief:
                        skills = (brief.get("skills_insights") or {}).get("top_technical_skills") or []
                        comp = brief.get("compensation_insights") or {}
                        notes = brief.get("run_notes") or {}
                        item["summary"] = {
                            "unique_postings": notes.get("unique_postings", 0),
                            "unique_employers": notes.get("unique_employers", 0),
                            "median_salary": comp.get("median_salary"),
                            "currency": comp.get("currency"),
                            "top_skills": [s.get("skill") for s in skills[:3]],
                            "hiring_outlook": brief.get("hiring_outlook"),
                        }
                except Exception:  # noqa: BLE001
                    logger.exception("Could not summarise session %s", record.thread_id)
            summaries.append(item)
        return summaries


def analysis_view(values: dict[str, Any]) -> dict[str, Any]:
    """Return the Phase C analysis dicts without bulky per-posting id lists."""
    demand = dict(values.get("demand_analysis") or {})
    demand.pop("traceable_job_ids", None)
    salary = dict(values.get("salary_analysis") or {})
    salary.pop("supporting_job_ids", None)
    return {
        "demand": demand,
        "salary": salary,
        "skills": dict(values.get("skills_analysis") or {}),
    }
