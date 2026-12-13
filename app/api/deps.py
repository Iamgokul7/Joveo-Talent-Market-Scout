"""Shared FastAPI dependencies: session/memory lookup, auth, CSRF, and error translation."""

import hmac
from typing import Any

from fastapi import HTTPException, Request

from app.api.auth import CSRF_COOKIE_NAME, SESSION_COOKIE_NAME, verify_session_token
from app.api.sessions import (
    InvalidThreadIdError,
    SessionManager,
    SessionNotFoundError,
    SessionRecord,
)
from app.services.memory_service import MemoryService


def get_sessions(request: Request) -> SessionManager:
    """Return the application's single SessionManager."""
    return request.app.state.sessions


def get_memory(request: Request) -> MemoryService:
    """Return the application's MemoryService backed by LangGraph Store."""
    return request.app.state.memory


def get_current_user(request: Request) -> str:
    """
    Return the authenticated `user_id` from the signed session cookie.
    When `app.state.auth_enabled` is False (e.g., offline unit tests without
    cookies), returns `'local-dev'`.
    """
    if not getattr(request.app.state, "auth_enabled", True):
        return "local-dev"

    token = request.cookies.get(SESSION_COOKIE_NAME)
    secret = request.app.state.auth_secret_key
    user_id = verify_session_token(token, secret)
    if not user_id:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user_id


def require_csrf(request: Request) -> None:
    """Verify double-submit CSRF cookie vs. `X-CSRF-Token` header on state-changing routes."""
    if not getattr(request.app.state, "auth_enabled", True):
        return
    cookie_token = request.cookies.get(CSRF_COOKIE_NAME)
    header_token = request.headers.get("X-CSRF-Token")
    if not cookie_token or not header_token or not hmac.compare_digest(cookie_token, header_token):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")


def find_session(
    sessions: SessionManager,
    thread_id: str,
    user_id: str | None = None,
) -> SessionRecord:
    """Look up a session, enforcing user isolation and translating errors to 400/404."""
    try:
        return sessions.get_record(thread_id, user_id=user_id)
    except InvalidThreadIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Research session not found. Sessions are kept in memory and reset when the server restarts.",
        ) from exc


def error_body(detail: str) -> dict[str, Any]:
    return {"detail": detail}
