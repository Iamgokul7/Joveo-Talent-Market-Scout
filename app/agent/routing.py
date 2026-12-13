"""
Conditional edge routing functions for the Talent Market Scout StateGraph.

Keeping routing decisions in pure, small functions makes both mandatory graph
branches easy to inspect, unit test, and explain in an interview.
"""

from typing import Literal
from app.agent.state import ScoutState
from app.config import get_settings


def route_after_ambiguity(
    state: ScoutState,
) -> Literal["clarify_request", "plan_search"]:
    """
    Decision 1: Should the agent pause to ask clarifying questions or proceed?

    Routes to:
    - "plan_search" if the request is clear OR if we already completed one
      clarification round (preventing infinite questioning loops).
    - "clarify_request" if the request is ambiguous and has not been clarified yet.
    """
    if state.get("clarification_completed", False):
        return "plan_search"

    if state.get("is_clear", False):
        return "plan_search"

    return "clarify_request"


def route_after_sufficiency(
    state: ScoutState,
) -> Literal["broaden_search", "analyze_market"]:
    """
    Decision 2: Did we collect enough unique postings, or should we broaden and retry?

    Routes to:
    - "analyze_market" if `has_sufficient_postings` is True OR if `retry_count`
      has reached the configured maximum (hard-capped at 2 retries).
    - "broaden_search" when postings are below threshold AND retries remain.
    """
    if state.get("has_sufficient_postings", False):
        return "analyze_market"

    settings = get_settings()
    max_retries = min(2, max(0, settings.max_broaden_retries))
    current_retries = int(state.get("retry_count", 0))

    if current_retries >= max_retries:
        return "analyze_market"

    return "broaden_search"
