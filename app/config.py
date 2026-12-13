"""
Application configuration and LLM provider setup.

All secrets and environment settings are loaded from environment variables
(or a local .env file via python-dotenv). No API keys are ever hardcoded.
"""

from dataclasses import dataclass
import logging
import os
from dotenv import load_dotenv

logger = logging.getLogger("joveo.config")

# Load variables from .env into os.environ if a .env file is present.
# Existing OS environment variables are preserved by default (override=False).
load_dotenv()

SUPPORTED_LLM_PROVIDERS = ("gemini", "openai", "anthropic")
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Google retired `gemini-2.5-flash` for new API keys in favour of `gemini-3.5-flash-lite`.
# Remapping transparently keeps existing `.env` files copied from older templates working.
RETIRED_GEMINI_MODEL_ALIASES: dict[str, str] = {
    "gemini-2.5-flash": DEFAULT_GEMINI_MODEL,
    "models/gemini-2.5-flash": DEFAULT_GEMINI_MODEL,
}

# Common placeholder values from .env.example that should be treated as unset.
_PLACEHOLDER_PREFIXES = ("your_", "<your", "replace_", "changeme", "todo")


class ConfigurationError(RuntimeError):
    """Raised when required environment variables or API credentials are missing or invalid."""


def _clean_secret(raw_value: str | None) -> str | None:
    """Return None if an environment variable is blank or still has a template placeholder."""
    if raw_value is None:
        return None
    cleaned = raw_value.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if any(lower.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return None
    return cleaned


@dataclass(frozen=True)
class Settings:
    """Typed container for runtime configuration loaded from environment variables."""

    llm_provider: str
    gemini_api_key: str | None
    gemini_model: str
    openai_api_key: str | None
    openai_model: str
    anthropic_api_key: str | None
    anthropic_model: str
    llm_temperature: float

    adzuna_app_id: str | None
    adzuna_app_key: str | None
    adzuna_base_url: str
    adzuna_timeout_seconds: float

    app_host: str
    app_port: int
    min_sufficient_postings: int
    max_broaden_retries: int
    skills_batch_size: int
    # Origins allowed by CORS (comma-separated CORS_ALLOW_ORIGINS in .env)
    cors_allow_origins: tuple[str, ...] = ()
    # Phase G: PostgreSQL persistence & authentication
    database_url: str | None = None
    auth_enabled: bool = True
    auth_secret_key: str = "local-dev-insecure-secret-change-in-prod"
    cookie_secure: bool = False
    demo_users_json: str | None = None


def get_settings() -> Settings:
    """Read current environment variables and build a validated Settings object."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in SUPPORTED_LLM_PROVIDERS:
        raise ConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. "
            f"Supported providers are: {', '.join(SUPPORTED_LLM_PROVIDERS)}."
        )

    try:
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    except ValueError as exc:
        raise ConfigurationError("LLM_TEMPERATURE must be a valid float (e.g., 0.1).") from exc

    try:
        timeout_seconds = float(os.getenv("ADZUNA_TIMEOUT_SECONDS", "15"))
    except ValueError as exc:
        raise ConfigurationError("ADZUNA_TIMEOUT_SECONDS must be a positive number.") from exc

    if timeout_seconds <= 0:
        raise ConfigurationError("ADZUNA_TIMEOUT_SECONDS must be greater than 0.")

    try:
        app_port = int(os.getenv("APP_PORT", "8000"))
        min_postings = int(os.getenv("MIN_SUFFICIENT_POSTINGS", "10"))
        max_retries = int(os.getenv("MAX_BROADEN_RETRIES", "2"))
        skills_batch_size = int(os.getenv("SKILLS_BATCH_SIZE", "40"))
    except ValueError as exc:
        raise ConfigurationError(
            "APP_PORT, MIN_SUFFICIENT_POSTINGS, MAX_BROADEN_RETRIES, and SKILLS_BATCH_SIZE must be integers."
        ) from exc

    if skills_batch_size < 1:
        raise ConfigurationError("SKILLS_BATCH_SIZE must be at least 1.")

    raw_gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    resolved_gemini_model = RETIRED_GEMINI_MODEL_ALIASES.get(
        raw_gemini_model.lower(), raw_gemini_model
    )
    if resolved_gemini_model != raw_gemini_model:
        logger.warning(
            "Configured GEMINI_MODEL='%s' is retired by the Gemini API for new keys; "
            "using '%s' instead.",
            raw_gemini_model,
            resolved_gemini_model,
        )

    return Settings(
        llm_provider=provider,
        gemini_api_key=_clean_secret(os.getenv("GEMINI_API_KEY")),
        gemini_model=resolved_gemini_model,
        openai_api_key=_clean_secret(os.getenv("OPENAI_API_KEY")),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        anthropic_api_key=_clean_secret(os.getenv("ANTHROPIC_API_KEY")),
        anthropic_model=(
            os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest").strip()
            or "claude-3-5-haiku-latest"
        ),
        llm_temperature=temperature,
        adzuna_app_id=_clean_secret(os.getenv("ADZUNA_APP_ID")),
        adzuna_app_key=_clean_secret(os.getenv("ADZUNA_APP_KEY")),
        adzuna_base_url=(
            os.getenv("ADZUNA_BASE_URL", "https://api.adzuna.com/v1/api/jobs").strip().rstrip("/")
        ),
        adzuna_timeout_seconds=timeout_seconds,
        app_host=os.getenv("APP_HOST", "127.0.0.1").strip() or "127.0.0.1",
        app_port=app_port,
        min_sufficient_postings=max(1, min_postings),
        max_broaden_retries=max(0, min(max_retries, 2)),
        skills_batch_size=skills_batch_size,
        cors_allow_origins=tuple(
            origin.strip()
            for origin in os.getenv(
                "CORS_ALLOW_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
            ).split(",")
            if origin.strip()
        ),
        database_url=_clean_secret(os.getenv("DATABASE_URL")),
        auth_enabled=os.getenv("AUTH_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on"),
        auth_secret_key=(
            _clean_secret(os.getenv("AUTH_SECRET_KEY"))
            or "local-dev-insecure-secret-change-in-prod"
        ),
        cookie_secure=os.getenv("COOKIE_SECURE", "false").strip().lower() in ("1", "true", "yes"),
        demo_users_json=_clean_secret(os.getenv("DEMO_USERS_JSON")),
    )


def require_adzuna_credentials(settings: Settings | None = None) -> tuple[str, str]:
    """
    Return (app_id, app_key) for Adzuna or raise a clear ConfigurationError.

    Keeping validation lazy allows unit tests and app startup checks to run
    without crashing at import time when .env has not been filled in yet.
    """
    cfg = settings or get_settings()
    missing: list[str] = []
    if not cfg.adzuna_app_id:
        missing.append("ADZUNA_APP_ID")
    if not cfg.adzuna_app_key:
        missing.append("ADZUNA_APP_KEY")

    if missing:
        raise ConfigurationError(
            f"Missing Adzuna API credentials: {', '.join(missing)}. "
            "Register for a free key at https://developer.adzuna.com/ and set them in your .env file."
        )
    return cfg.adzuna_app_id, cfg.adzuna_app_key  # type: ignore[return-value]


def get_llm(settings: Settings | None = None):
    """
    Instantiate and return the configured LangChain ChatModel.

    Gemini is the primary supported provider out of the box.
    OpenAI and Anthropic hooks are cleanly isolated so switching providers in
    the future only requires installing the matching langchain-* package and
    setting LLM_PROVIDER in .env.
    """
    cfg = settings or get_settings()

    if cfg.llm_provider == "gemini":
        if not cfg.gemini_api_key:
            raise ConfigurationError(
                "Missing GEMINI_API_KEY for LLM_PROVIDER='gemini'. "
                "Create an API key at https://aistudio.google.com/apikey and add it to your .env file."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.gemini_api_key,
            temperature=cfg.llm_temperature,
        )

    if cfg.llm_provider == "openai":
        if not cfg.openai_api_key:
            raise ConfigurationError(
                "Missing OPENAI_API_KEY for LLM_PROVIDER='openai'. "
                "Add OPENAI_API_KEY to your .env file."
            )
        try:
            from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ConfigurationError(
                "LLM_PROVIDER is set to 'openai', but 'langchain-openai' is not installed. "
                "Install it with: pip install langchain-openai"
            ) from exc
        return ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=cfg.llm_temperature,
        )

    if cfg.llm_provider == "anthropic":
        if not cfg.anthropic_api_key:
            raise ConfigurationError(
                "Missing ANTHROPIC_API_KEY for LLM_PROVIDER='anthropic'. "
                "Add ANTHROPIC_API_KEY to your .env file."
            )
        try:
            from langchain_anthropic import ChatAnthropic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ConfigurationError(
                "LLM_PROVIDER is set to 'anthropic', but 'langchain-anthropic' is not installed. "
                "Install it with: pip install langchain-anthropic"
            ) from exc
        return ChatAnthropic(
            model=cfg.anthropic_model,
            api_key=cfg.anthropic_api_key,
            temperature=cfg.llm_temperature,
        )

    raise ConfigurationError(f"Unsupported LLM_PROVIDER: '{cfg.llm_provider}'.")
