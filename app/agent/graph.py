"""
Complete LangGraph StateGraph assembly, persistent PostgreSQL / in-memory
checkpointer (`PostgresSaver` / `MemorySaver`), and LangGraph Store
(`PostgresStore` / `InMemoryStore`).
"""

import logging
from typing import Any, Callable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.agent.nodes import (
    make_analyze_market_node,
    make_broaden_search_node,
    make_clarify_request_node,
    make_collect_jobs_node,
    make_detect_ambiguity_node,
    make_evaluate_sufficiency_node,
    make_generate_brief_node,
    make_intake_and_validate_node,
    make_plan_search_node,
)
from app.agent.routing import route_after_ambiguity, route_after_sufficiency
from app.agent.state import ScoutState
from app.tools.jobs_api import search_adzuna_jobs

logger = logging.getLogger("joveo.graph")


def get_bound_jobs_llm(llm: Any):
    """Bind the `search_adzuna_jobs` LangChain @tool to the provided ChatModel."""
    return llm.bind_tools([search_adzuna_jobs])


def create_persistence_backends(
    database_url: str | None = None,
) -> tuple[BaseCheckpointSaver, BaseStore, Callable[[], None]]:
    """
    Initialize LangGraph checkpointer and Store backends.

    - When `database_url` is provided (PostgreSQL in production), creates a
      `psycopg_pool.ConnectionPool`, runs `.setup()` migrations for both
      `PostgresSaver` and `PostgresStore`, and returns a cleanup callback.
    - When `database_url` is None (local dev / offline tests), returns
      `MemorySaver()` and `InMemoryStore()`.
    """
    if not database_url:
        logger.info("DATABASE_URL not set; using in-memory MemorySaver + InMemoryStore.")
        return MemorySaver(), InMemoryStore(), lambda: None

    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        conninfo=database_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    store = PostgresStore(pool)
    checkpointer.setup()
    store.setup()
    logger.info("Initialized PostgreSQL PostgresSaver and PostgresStore with migrations.")

    def _close() -> None:
        pool.close()

    return checkpointer, store, _close


def build_scout_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    llm: Any | None = None,
    jobs_tool: Any | None = None,
):
    """
    Construct and compile the complete Talent Market Scout LangGraph `StateGraph`.
    """
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else InMemoryStore()

    builder = StateGraph(ScoutState)

    # Stage 1 & Stage 2 nodes
    builder.add_node("intake_and_validate", make_intake_and_validate_node())
    builder.add_node("detect_ambiguity", make_detect_ambiguity_node(llm=llm))
    builder.add_node("clarify_request", make_clarify_request_node())

    # Stage 3 nodes
    builder.add_node("plan_search", make_plan_search_node(llm=llm))
    builder.add_node("collect_jobs", make_collect_jobs_node(llm=llm, jobs_tool=jobs_tool))
    builder.add_node("evaluate_sufficiency", make_evaluate_sufficiency_node())
    builder.add_node("broaden_search", make_broaden_search_node(llm=llm))

    # Stage 4 & Stage 5 nodes
    builder.add_node("analyze_market", make_analyze_market_node(llm=llm))
    builder.add_node("generate_brief", make_generate_brief_node(llm=llm))

    builder.add_edge(START, "intake_and_validate")
    builder.add_edge("intake_and_validate", "detect_ambiguity")

    builder.add_conditional_edges(
        "detect_ambiguity",
        route_after_ambiguity,
        {
            "clarify_request": "clarify_request",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify_request", "plan_search")

    builder.add_edge("plan_search", "collect_jobs")
    builder.add_edge("collect_jobs", "evaluate_sufficiency")
    builder.add_conditional_edges(
        "evaluate_sufficiency",
        route_after_sufficiency,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )
    builder.add_edge("broaden_search", "collect_jobs")

    builder.add_edge("analyze_market", "generate_brief")
    builder.add_edge("generate_brief", END)

    return builder.compile(checkpointer=active_checkpointer, store=active_store)
