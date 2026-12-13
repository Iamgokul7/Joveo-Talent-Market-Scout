"""Endpoints that start, monitor, and resume research sessions (user-isolated)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.agent.schemas import HiringRequest
from app.api.deps import find_session, get_current_user, get_memory, get_sessions, require_csrf
from app.api.schemas import ResumeRequest
from app.api.sessions import (
    SessionConflictError,
    SessionManager,
    TooManyActiveSessionsError,
)
from app.services.memory_service import MemoryService

router = APIRouter(prefix="/api/scout", tags=["scout"])


@router.post("/run", status_code=202, dependencies=[Depends(require_csrf)])
async def start_research(
    payload: HiringRequest,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    """Start a new research session, injecting saved user preferences when memory is enabled."""
    memory_enabled = memory.is_memory_enabled(user_id)
    prefs = memory.get_preferences(user_id, respect_toggle=True)
    try:
        thread_id = sessions.start_session(
            payload.model_dump(exclude_none=True),
            user_id=user_id,
            memory_enabled=memory_enabled,
            user_preferences=prefs,
        )
    except TooManyActiveSessionsError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return {
        "thread_id": thread_id,
        "status": "running",
        "status_url": f"/api/scout/{thread_id}",
    }


@router.get("")
def list_research(
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> dict[str, Any]:
    """List sessions owned by the current user (newest first)."""
    return {"sessions": sessions.list_summaries(user_id=user_id)}


@router.get("/{thread_id}")
def get_research_status(
    thread_id: str,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> dict[str, Any]:
    """Current status, progress, warnings, clarification request, and analysis for a session."""
    find_session(sessions, thread_id, user_id=user_id)
    return sessions.status_payload(thread_id)


@router.post("/{thread_id}/resume", status_code=202, dependencies=[Depends(require_csrf)])
async def resume_research(
    thread_id: str,
    payload: ResumeRequest,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> dict[str, Any]:
    """Resume a paused session with clarification answers (LangGraph Command(resume=...))."""
    find_session(sessions, thread_id, user_id=user_id)
    try:
        sessions.resume_session(thread_id, payload.answers)
    except SessionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "thread_id": thread_id,
        "status": "running",
        "status_url": f"/api/scout/{thread_id}",
    }
