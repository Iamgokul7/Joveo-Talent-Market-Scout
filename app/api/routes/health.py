"""Health-check and non-secret configuration status endpoints."""

from fastapi import APIRouter

from app.config import get_settings

router = APIRouter(prefix="/api", tags=["health"])

APPLICATION_NAME = "Joveo Talent Market Scout Agent"


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness probe. Never exposes configuration or secrets."""
    return {"status": "healthy", "application": APPLICATION_NAME}


@router.get("/settings")
async def settings_status() -> dict[str, object]:
    """Non-secret configuration summary for the Settings page (booleans only for keys)."""
    cfg = get_settings()
    active_model = {
        "gemini": cfg.gemini_model,
        "openai": cfg.openai_model,
        "anthropic": cfg.anthropic_model,
    }.get(cfg.llm_provider)
    return {
        "application": APPLICATION_NAME,
        "llm_provider": cfg.llm_provider,
        "llm_model": active_model,
        "llm_key_configured": bool(
            {
                "gemini": cfg.gemini_api_key,
                "openai": cfg.openai_api_key,
                "anthropic": cfg.anthropic_api_key,
            }.get(cfg.llm_provider)
        ),
        "adzuna_configured": bool(cfg.adzuna_app_id and cfg.adzuna_app_key),
        "adzuna_timeout_seconds": cfg.adzuna_timeout_seconds,
        "min_sufficient_postings": cfg.min_sufficient_postings,
        "max_broaden_retries": cfg.max_broaden_retries,
        "skills_batch_size": cfg.skills_batch_size,
        "persistence_backend": (
            "PostgreSQL (PostgresSaver + PostgresStore)"
            if cfg.database_url
            else "In-Memory (MemorySaver + InMemoryStore)"
        ),
        "auth_enabled": cfg.auth_enabled,
        "session_storage": (
            "PostgreSQL persistent checkpoints & store"
            if cfg.database_url
            else "in-memory (MemorySaver); sessions reset when the server restarts"
        ),
    }
