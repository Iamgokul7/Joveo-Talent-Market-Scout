"""
FastAPI application factory with PostgreSQL / In-Memory persistence,
LangGraph Store long-term memory, and lightweight session authentication.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.agent.graph import build_scout_graph, create_persistence_backends
from app.api.auth import load_user_hashes
from app.api.routes import auth_routes, health, memory, pages, reports, scout
from app.api.sessions import SessionManager
from app.config import ConfigurationError, get_settings
from app.services.memory_service import MemoryService

APP_DIR = Path(__file__).resolve().parent.parent  # .../app
logger = logging.getLogger("joveo.api")


def create_app(
    graph: Any | None = None,
    store: BaseStore | None = None,
    max_active_sessions: int = 5,
    auth_enabled: bool | None = None,
) -> FastAPI:
    """
    Build the FastAPI app.

    When `graph` is None (production), initializes `PostgresSaver` + `PostgresStore`
    if `DATABASE_URL` is set, otherwise `MemorySaver` + `InMemoryStore`.
    When `graph` is injected in unit tests, `auth_enabled` defaults to False unless
    explicitly overridden so existing offline API tests continue running seamlessly.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    settings = get_settings()

    cleanup_fn = lambda: None
    if graph is not None:
        active_graph = graph
        active_store = store if store is not None else InMemoryStore()
    else:
        checkpointer, pg_store, cleanup_fn = create_persistence_backends(settings.database_url)
        active_store = store if store is not None else pg_store
        active_graph = build_scout_graph(checkpointer=checkpointer, store=active_store)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        try:
            yield
        finally:
            cleanup_fn()

    app = FastAPI(
        title=health.APPLICATION_NAME,
        description="Evidence-backed talent market briefs from real job postings.",
        version="1.1.0",
        lifespan=lifespan,
    )

    resolved_auth = (
        auth_enabled
        if auth_enabled is not None
        else (False if graph is not None else settings.auth_enabled)
    )
    app.state.auth_enabled = resolved_auth
    app.state.auth_secret_key = settings.auth_secret_key
    app.state.user_hashes = load_user_hashes(settings)
    app.state.memory = MemoryService(active_store)
    app.state.sessions = SessionManager(
        active_graph,
        max_active_sessions=max_active_sessions,
    )
    app.state.templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-CSRF-Token"],
    )

    app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

    app.include_router(health.router)
    app.include_router(auth_routes.router)
    app.include_router(memory.router)
    app.include_router(scout.router)
    app.include_router(reports.router)
    app.include_router(pages.router)

    @app.exception_handler(ConfigurationError)
    async def configuration_error_handler(request: Request, exc: ConfigurationError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    return app


app = create_app()
