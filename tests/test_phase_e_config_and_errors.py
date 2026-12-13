"""
Phase E mocked unit tests for retired Gemini model remapping and safe,
meaningful upstream LLM error translation in SessionManager.
"""

from app.api.sessions import _friendly_workflow_error
from app.config import DEFAULT_GEMINI_MODEL, get_settings


def test_retired_gemini_2_5_flash_remaps_to_supported_default(monkeypatch):
    """Existing .env files specifying retired 'gemini-2.5-flash' remap cleanly."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    cfg = get_settings()
    assert cfg.gemini_model == DEFAULT_GEMINI_MODEL


def test_explicit_modern_gemini_model_is_preserved(monkeypatch):
    """Explicit non-retired Gemini model names in .env are preserved verbatim."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    cfg = get_settings()
    assert cfg.gemini_model == "gemini-3.5-flash"


def test_friendly_workflow_error_maps_auth_429_404_and_timeout_safely():
    """Verify upstream LLM errors produce clear user guidance without leaking secrets."""
    auth_msg = _friendly_workflow_error(RuntimeError("403 PERMISSION_DENIED API_KEY_INVALID"))
    assert "401/403" in auth_msg and "GEMINI_API_KEY" in auth_msg

    quota_msg = _friendly_workflow_error(RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded"))
    assert "429" in quota_msg

    not_found_msg = _friendly_workflow_error(RuntimeError("404 NOT_FOUND model missing"))
    assert "404" in not_found_msg and "GEMINI_MODEL" in not_found_msg

    timeout_msg = _friendly_workflow_error(TimeoutError("DEADLINE_EXCEEDED timed out"))
    assert "timed out" in timeout_msg.lower()

    generic_msg = _friendly_workflow_error(ValueError("internal_secret_token_xyz"))
    assert "internal_secret_token_xyz" not in generic_msg


def test_httpx_logger_silenced_so_adzuna_query_keys_never_leak_to_logs():
    """
    Adzuna passes `app_id` and `app_key` as URL query params; verify `create_app()`
    keeps `httpx` and `httpcore` loggers at WARNING or higher so keys never enter INFO logs.
    """
    import logging
    from app.api.main import create_app

    create_app(graph=object())
    assert logging.getLogger("httpx").getEffectiveLevel() >= logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() >= logging.WARNING

