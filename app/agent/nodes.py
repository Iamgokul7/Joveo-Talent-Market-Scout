"""
LangGraph node implementations for the Talent Market Scout Agent.

Complete 9-node workflow across Stages 1 through 5:
1. intake_and_validate   — Validates raw input via Pydantic and initializes state.
2. detect_ambiguity      — Uses structured LLM output to check if clarification is needed.
3. clarify_request       — Pauses via LangGraph `interrupt()` and merges resumed answers.
4. plan_search           — Produces a structured SearchPlan incorporating clarifications.
5. collect_jobs          — Binds `search_adzuna_jobs` (@tool) to the LLM, executes tool calls,
                           handles pagination/errors, normalizes, and deduplicates postings.
6. evaluate_sufficiency  — Checks unique job count against minimum threshold and retry cap.
7. broaden_search        — Broadens titles/location/date window (at most 2 retries).
8. analyze_market        — Runs deterministic demand & salary math + batched LLM skill analysis.
9. generate_brief        — Produces Pydantic-validated MarketBrief + JSON & Markdown exports.
"""

import json
import re
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from app.agent.prompts import (
    AMBIGUITY_DETECTION_SYSTEM_PROMPT,
    AMBIGUITY_DETECTION_USER_TEMPLATE,
    BRIEF_GENERATION_SYSTEM_PROMPT,
    BRIEF_GENERATION_USER_TEMPLATE,
    BROADEN_SEARCH_SYSTEM_PROMPT,
    BROADEN_SEARCH_USER_TEMPLATE,
    JOB_COLLECTION_SYSTEM_PROMPT,
    JOB_COLLECTION_USER_TEMPLATE,
    SEARCH_PLANNING_SYSTEM_PROMPT,
    SEARCH_PLANNING_USER_TEMPLATE,
)
from app.agent.schemas import AmbiguityAssessment, HiringRequest, MarketBrief, SearchPlan
from app.agent.state import ScoutState
from app.config import ConfigurationError, get_llm, get_settings
from app.services.job_service import analyze_demand, deduplicate_jobs, normalize_job_record
from app.services.memory_service import MemoryService
from app.services.report_service import (
    build_fallback_market_brief,
    enforce_brief_data_integrity,
    export_brief_to_json,
    export_brief_to_markdown,
)
from app.services.salary_analysis import analyze_salaries
from app.services.skills_analysis import analyze_skills_in_batches
from app.tools.jobs_api import AdzunaAPIError, AdzunaSearchInput, search_adzuna_jobs

MAX_TOOL_CALLS_PER_PASS = 4


def _normalize_clarification_payload(
    raw_resume_value: Any,
    questions: list[str],
) -> tuple[dict[str, str] | str, bool]:
    """
    Clean the user's clarification payload returned from `Command(resume=...)`.

    Returns `(cleaned_answers, is_incomplete)` so `clarify_request` can record
    a transparent assumption when the user skips or gives a brief answer rather
    than crashing or looping back into another interrupt.
    """
    if raw_resume_value is None:
        return {}, True

    if isinstance(raw_resume_value, str):
        cleaned = raw_resume_value.strip()
        return cleaned, len(cleaned) < 2

    if isinstance(raw_resume_value, dict):
        if "answers" in raw_resume_value and len(raw_resume_value) == 1:
            return _normalize_clarification_payload(raw_resume_value["answers"], questions)

        cleaned_dict: dict[str, str] = {}
        non_empty_count = 0
        for key, val in raw_resume_value.items():
            str_key = str(key).strip()
            str_val = "" if val is None else str(val).strip()
            cleaned_dict[str_key] = str_val
            if len(str_val) >= 2:
                non_empty_count += 1

        is_incomplete = non_empty_count == 0 or (
            len(questions) > 0 and non_empty_count < len(questions)
        )
        return cleaned_dict, is_incomplete

    if isinstance(raw_resume_value, list):
        mapped: dict[str, str] = {}
        non_empty_count = 0
        for idx, item in enumerate(raw_resume_value):
            q_label = questions[idx] if idx < len(questions) else f"Question {idx + 1}"
            ans_str = "" if item is None else str(item).strip()
            mapped[q_label] = ans_str
            if len(ans_str) >= 2:
                non_empty_count += 1
        is_incomplete = non_empty_count == 0
        return mapped, is_incomplete

    text_fallback = str(raw_resume_value).strip()
    return text_fallback, len(text_fallback) < 2


def _normalize_employment_type_for_adzuna(
    raw_emp_type: str | None,
) -> str | None:
    """Map user-entered employment type labels onto Adzuna's valid filter literals."""
    if not raw_emp_type:
        return None
    lowered = raw_emp_type.strip().lower().replace("-", "_").replace(" ", "_")
    if "full" in lowered:
        return "full_time"
    if "part" in lowered:
        return "part_time"
    if "contract" in lowered or "freelance" in lowered:
        return "contract"
    if "perm" in lowered:
        return "permanent"
    return None


def _query_signature(args: dict[str, Any]) -> tuple[Any, ...]:
    """Build a normalized tuple key to prevent repeating identical tool calls."""
    return (
        str(args.get("what") or "").strip().lower(),
        str(args.get("where") or "").strip().lower(),
        str(args.get("country") or "us").strip().lower(),
        int(args.get("page") or 1),
        str(args.get("employment_type") or ""),
    )


def make_intake_and_validate_node():
    """Create the Stage 1 intake and input validation node."""

    def intake_and_validate(state: ScoutState) -> dict[str, Any]:
        raw_request = state.get("raw_request")
        if not isinstance(raw_request, dict):
            raise ValueError(
                "Graph input must contain a 'raw_request' dictionary with at least 'role' and 'location'."
            )

        validated_model = HiringRequest.model_validate(raw_request)

        return {
            "validated_request": validated_model.model_dump(),
            "is_clear": False,
            "ambiguity_reasons": [],
            "clarifying_questions": [],
            "clarification_answers": None,
            "clarification_completed": bool(state.get("clarification_completed", False)),
            "search_plan": {},
            "search_attempts": 0,
            "retry_count": 0,
            "search_history": [],
            "search_results": [],
            "normalized_jobs": [],
            "unique_jobs": [],
            "has_sufficient_postings": False,
            "collection_warnings": [],
            "demand_analysis": {},
            "salary_analysis": {},
            "skills_analysis": {},
            "analysis_errors": [],
            "market_brief": None,
            "report_json": None,
            "report_markdown": None,
            "assumptions": list(state.get("assumptions", [])),
            "data_limitations": list(state.get("data_limitations", [])),
            "current_stage": "intake_and_validate",
        }

    return intake_and_validate


def make_detect_ambiguity_node(llm: Any | None = None):
    """Create the Stage 2 ambiguity detection node."""

    def detect_ambiguity(state: ScoutState) -> dict[str, Any]:
        if state.get("clarification_completed", False):
            return {
                "is_clear": True,
                "current_stage": "detect_ambiguity",
            }

        req = state["validated_request"]
        active_llm = llm if llm is not None else get_llm()
        structured_llm = active_llm.with_structured_output(AmbiguityAssessment)

        messages = [
            SystemMessage(content=AMBIGUITY_DETECTION_SYSTEM_PROMPT),
            HumanMessage(
                content=AMBIGUITY_DETECTION_USER_TEMPLATE.format(
                    role=req.get("role"),
                    location=req.get("location"),
                    experience_level=req.get("experience_level") or "Not specified",
                    employment_type=req.get("employment_type") or "Not specified",
                    work_arrangement=req.get("work_arrangement") or "Not specified",
                    currency=req.get("currency", "USD"),
                    additional_requirements=req.get("additional_requirements") or "None",
                    user_preferences=MemoryService.format_preferences_for_prompt(
                        state.get("user_preferences") or {}
                    )
                    if state.get("memory_enabled", True)
                    else "Disabled by user",
                )
            ),
        ]

        assessment = structured_llm.invoke(messages)
        if not isinstance(assessment, AmbiguityAssessment):
            assessment = AmbiguityAssessment.model_validate(assessment)

        return {
            "is_clear": assessment.is_clear,
            "ambiguity_reasons": assessment.ambiguity_reasons,
            "clarifying_questions": assessment.clarifying_questions,
            "current_stage": "detect_ambiguity",
        }

    return detect_ambiguity


def make_clarify_request_node():
    """Create the Stage 2 Human-in-the-Loop clarification node using `interrupt()`."""

    def clarify_request(state: ScoutState) -> dict[str, Any]:
        questions = state.get("clarifying_questions", [])
        reasons = state.get("ambiguity_reasons", [])

        interrupt_payload = {
            "type": "clarification_required",
            "questions": questions,
            "ambiguity_reasons": reasons,
            "original_role": state["validated_request"].get("role"),
            "original_location": state["validated_request"].get("location"),
        }

        resumed_value = interrupt(interrupt_payload)

        cleaned_answers, is_incomplete = _normalize_clarification_payload(
            resumed_value, questions
        )

        assumptions = list(state.get("assumptions", []))
        if is_incomplete:
            assumptions.append(
                "Clarification response was brief or partial; proceeding with broader market defaults where unspecified."
            )

        return {
            "clarification_answers": cleaned_answers,
            "clarification_completed": True,
            "is_clear": True,
            "assumptions": assumptions,
            "current_stage": "clarify_request",
        }

    return clarify_request


def make_plan_search_node(llm: Any | None = None):
    """Create the Stage 3 search planning node."""

    def plan_search(state: ScoutState) -> dict[str, Any]:
        req = state["validated_request"]
        questions = state.get("clarifying_questions", [])
        answers = state.get("clarification_answers")
        assumptions = list(state.get("assumptions", []))

        active_llm = llm if llm is not None else get_llm()
        structured_llm = active_llm.with_structured_output(SearchPlan)

        assumptions_text = "\n".join(f"- {a}" for a in assumptions) if assumptions else "None"

        messages = [
            SystemMessage(content=SEARCH_PLANNING_SYSTEM_PROMPT),
            HumanMessage(
                content=SEARCH_PLANNING_USER_TEMPLATE.format(
                    role=req.get("role"),
                    location=req.get("location"),
                    experience_level=req.get("experience_level") or "Not specified",
                    employment_type=req.get("employment_type") or "Not specified",
                    work_arrangement=req.get("work_arrangement") or "Not specified",
                    currency=req.get("currency", "USD"),
                    additional_requirements=req.get("additional_requirements") or "None",
                    clarifying_questions=questions if questions else "None asked (request was clear)",
                    clarification_answers=answers if answers else "None",
                    assumptions=assumptions_text,
                    user_preferences=MemoryService.format_preferences_for_prompt(
                        state.get("user_preferences") or {}
                    )
                    if state.get("memory_enabled", True)
                    else "Disabled by user",
                )
            ),
        ]

        plan = structured_llm.invoke(messages)
        if not isinstance(plan, SearchPlan):
            plan = SearchPlan.model_validate(plan)

        # Apply explicit user search preferences (country, target count, max age) over the
        # LLM's guesses. Values were already validated by HiringRequest.
        overrides: dict[str, Any] = {}
        if req.get("country_code"):
            overrides["country_code"] = req["country_code"]
        if req.get("target_postings_count"):
            overrides["target_postings_count"] = req["target_postings_count"]
        if req.get("max_days_old"):
            overrides["max_days_old"] = req["max_days_old"]
        if overrides:
            plan = plan.model_copy(update=overrides)
            assumptions.append(
                "User-specified search preferences applied to the search plan: "
                + ", ".join(f"{k}={v}" for k, v in overrides.items())
                + "."
            )

        return {
            "search_plan": plan.model_dump(),
            "assumptions": assumptions,
            "current_stage": "plan_search",
        }

    return plan_search


def make_collect_jobs_node(llm: Any | None = None, jobs_tool: Any | None = None):
    """
    Create the Stage 3 job collection node using genuine LangChain tool calling.

    The configured LLM is bound to `search_adzuna_jobs` via `llm.bind_tools(...)`,
    chooses the search tool arguments (`what`, `where`, `country`, `page`, etc.),
    and the node executes those tool calls, handles pagination & API errors,
    normalizes records, and deduplicates postings across attempts.
    """

    def collect_jobs(state: ScoutState) -> dict[str, Any]:
        plan = state.get("search_plan") or {}
        attempt_number = int(state.get("search_attempts", 0)) + 1
        retry_count = int(state.get("retry_count", 0))

        search_history = list(state.get("search_history", []))
        search_results = list(state.get("search_results", []))
        normalized_jobs = list(state.get("normalized_jobs", []))
        existing_unique = list(state.get("unique_jobs", []))
        warnings = list(state.get("collection_warnings", []))

        active_llm = llm if llm is not None else get_llm()
        active_tool = jobs_tool if jobs_tool is not None else search_adzuna_jobs

        bound_llm = active_llm.bind_tools([active_tool])

        prev_queries_str = (
            "\n".join(
                f"- what='{h.get('what')}', where='{h.get('where')}', "
                f"country='{h.get('country')}', page={h.get('page', 1)} -> {h.get('returned_count', 0)} results"
                for h in search_history
            )
            if search_history
            else "None yet"
        )

        emp_filter = _normalize_employment_type_for_adzuna(plan.get("employment_type"))

        messages = [
            SystemMessage(content=JOB_COLLECTION_SYSTEM_PROMPT),
            HumanMessage(
                content=JOB_COLLECTION_USER_TEMPLATE.format(
                    attempt_number=attempt_number,
                    retry_count=retry_count,
                    primary_title=plan.get("primary_title", ""),
                    alternative_titles=plan.get("alternative_titles", []),
                    target_location=plan.get("target_location", ""),
                    country_code=plan.get("country_code", "us"),
                    employment_type=emp_filter or "Any",
                    max_days_old=plan.get("max_days_old", 30),
                    target_postings_count=plan.get("target_postings_count", 50),
                    current_unique_count=len(existing_unique),
                    previous_queries=prev_queries_str,
                )
            ),
        ]

        planned_tool_args: list[dict[str, Any]] = []
        try:
            ai_msg = bound_llm.invoke(messages)
            raw_tool_calls = getattr(ai_msg, "tool_calls", None) or []
            for tc in raw_tool_calls[:MAX_TOOL_CALLS_PER_PASS]:
                args = tc.get("args") if isinstance(tc, dict) else getattr(tc, "args", None)
                if isinstance(args, dict):
                    planned_tool_args.append(dict(args))
        except ConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001
            warnings.append(
                f"Attempt {attempt_number}: LLM tool-selection encountered {exc.__class__.__name__} ({exc}); "
                "falling back to SearchPlan parameters."
            )

        default_country = str(plan.get("country_code") or "us").lower()
        executed_signatures = {
            _query_signature(h) for h in search_history if h.get("status") == "ok"
        }

        # Keep only tool calls that have not already been executed in an earlier attempt
        fresh_tool_args: list[dict[str, Any]] = []
        for candidate_args in planned_tool_args:
            candidate_copy = dict(candidate_args)
            candidate_copy.setdefault("country", default_country)
            if _query_signature(candidate_copy) not in executed_signatures:
                fresh_tool_args.append(candidate_copy)
        planned_tool_args = fresh_tool_args

        # Fallback if the LLM emitted no fresh tool calls on this turn
        if not planned_tool_args:
            candidate_titles = [
                plan.get("primary_title") or state["validated_request"]["role"],
                *(plan.get("alternative_titles") or []),
            ]
            chosen_call: dict[str, Any] | None = None
            for title_option in candidate_titles:
                if not title_option:
                    continue
                trial = {
                    "what": title_option,
                    "where": plan.get("target_location") or state["validated_request"]["location"],
                    "country": default_country,
                    "max_days_old": int(plan.get("max_days_old") or 30),
                    "results_per_page": min(50, max(25, int(plan.get("target_postings_count") or 50))),
                    "page": 1,
                }
                if emp_filter:
                    trial["employment_type"] = emp_filter
                if _query_signature(trial) not in executed_signatures:
                    chosen_call = trial
                    break

            # Final country-wide fallback if all city-scoped title variants were already tried
            if chosen_call is None:
                chosen_call = {
                    "what": plan.get("primary_title") or state["validated_request"]["role"],
                    "country": default_country,
                    "max_days_old": max(60, int(plan.get("max_days_old") or 60)),
                    "results_per_page": 50,
                    "page": 1,
                }

            planned_tool_args.append(chosen_call)
            warnings.append(
                f"Attempt {attempt_number}: Used active SearchPlan query '{chosen_call.get('what')}' "
                "because LLM emitted no unexecuted tool_calls."
            )

        target_count = int(plan.get("target_postings_count") or 50)
        newly_normalized: list[dict[str, Any]] = []

        # Use an index loop so pagination can enqueue page 2 when needed
        idx = 0
        while idx < len(planned_tool_args) and idx < MAX_TOOL_CALLS_PER_PASS:
            raw_args = planned_tool_args[idx]
            idx += 1

            # Fill missing country from SearchPlan if omitted by LLM
            raw_args.setdefault("country", default_country)
            if "employment_type" in raw_args and raw_args["employment_type"] is not None:
                raw_args["employment_type"] = _normalize_employment_type_for_adzuna(
                    str(raw_args["employment_type"])
                )

            try:
                validated_args = AdzunaSearchInput.model_validate(raw_args)
            except ValidationError as exc:
                warnings.append(
                    f"Attempt {attempt_number}: Skipped invalid tool arguments {raw_args}: {exc.errors()[0]['msg']}"
                )
                continue

            clean_args = validated_args.model_dump(exclude_none=True)
            sig = _query_signature(clean_args)
            if sig in executed_signatures:
                continue

            try:
                result_payload = active_tool.invoke(clean_args)
            except ConfigurationError:
                # Surface missing .env API credentials directly rather than hiding setup errors
                raise
            except AdzunaAPIError as exc:
                warnings.append(f"Attempt {attempt_number}: {exc}")
                search_history.append(
                    {
                        "attempt": attempt_number,
                        **clean_args,
                        "returned_count": 0,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue
            except Exception as exc:  # noqa: BLE001
                warnings.append(
                    f"Attempt {attempt_number}: Unexpected tool error ({exc.__class__.__name__}: {exc})."
                )
                search_history.append(
                    {
                        "attempt": attempt_number,
                        **clean_args,
                        "returned_count": 0,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue

            executed_signatures.add(sig)

            if not isinstance(result_payload, dict):
                warnings.append(
                    f"Attempt {attempt_number}: Tool returned non-dict response ({type(result_payload).__name__})."
                )
                continue

            raw_jobs = result_payload.get("jobs")
            if not isinstance(raw_jobs, list):
                raw_jobs = []

            batch_norm: list[dict[str, Any]] = []
            for item in raw_jobs:
                norm = normalize_job_record(item, default_country=validated_args.country)
                if norm is not None:
                    batch_norm.append(norm)

            newly_normalized.extend(batch_norm)
            total_est = int(result_payload.get("total_available_estimate") or len(batch_norm))

            search_results.append(
                {
                    "attempt": attempt_number,
                    "query": clean_args,
                    "total_available_estimate": total_est,
                    "returned_count": len(batch_norm),
                }
            )
            search_history.append(
                {
                    "attempt": attempt_number,
                    **clean_args,
                    "returned_count": len(batch_norm),
                    "total_available_estimate": total_est,
                    "status": "ok",
                }
            )

            # Automatic pagination: if page 1 filled the page, more exist on Adzuna,
            # and we still need postings to reach target_count, enqueue page 2.
            current_total_collected = len(existing_unique) + len(newly_normalized)
            if (
                validated_args.page == 1
                and len(batch_norm) >= validated_args.results_per_page
                and total_est > len(batch_norm)
                and current_total_collected < target_count
                and len(planned_tool_args) < MAX_TOOL_CALLS_PER_PASS
            ):
                next_page_args = dict(clean_args)
                next_page_args["page"] = 2
                if _query_signature(next_page_args) not in executed_signatures:
                    planned_tool_args.append(next_page_args)

        normalized_jobs.extend(newly_normalized)
        unique_jobs, _ = deduplicate_jobs(
            existing_unique + newly_normalized,
            default_country=default_country,
        )

        return {
            "search_attempts": attempt_number,
            "search_history": search_history,
            "search_results": search_results,
            "normalized_jobs": normalized_jobs,
            "unique_jobs": unique_jobs,
            "collection_warnings": warnings,
            "current_stage": "collect_jobs",
        }

    return collect_jobs


def make_evaluate_sufficiency_node():
    """Create the Stage 3 sufficiency evaluation node feeding Conditional Edge 2."""

    def evaluate_sufficiency(state: ScoutState) -> dict[str, Any]:
        settings = get_settings()
        min_needed = settings.min_sufficient_postings
        max_retries = min(2, max(0, settings.max_broaden_retries))

        unique_count = len(state.get("unique_jobs") or [])
        retry_count = int(state.get("retry_count", 0))
        attempts = int(state.get("search_attempts", 1))
        limitations = list(state.get("data_limitations", []))

        is_sufficient = unique_count >= min_needed

        if not is_sufficient and retry_count >= max_retries:
            if unique_count == 0:
                msg = (
                    f"Zero matching job postings were found after {attempts} search attempt(s) "
                    f"(including {retry_count} broadened retry attempt(s))."
                )
            else:
                msg = (
                    f"Limited sample size: only {unique_count} unique posting(s) were found after "
                    f"{attempts} search attempt(s) ({retry_count} broadening retries), below the target "
                    f"threshold of {min_needed} postings. Interpret findings with caution."
                )
            if msg not in limitations:
                limitations.append(msg)

        return {
            "has_sufficient_postings": is_sufficient,
            "data_limitations": limitations,
            "current_stage": "evaluate_sufficiency",
        }

    return evaluate_sufficiency


def _deterministic_broaden_plan(
    current_plan: dict[str, Any],
    retry_number: int,
) -> SearchPlan:
    """
    Deterministic broadening guarantee applied if an LLM broadening call fails
    or returns an identical SearchPlan.
    """
    primary = str(current_plan.get("primary_title") or "Specialist").strip()
    alts = list(current_plan.get("alternative_titles") or [])
    location = str(current_plan.get("target_location") or "").strip()
    country = str(current_plan.get("country_code") or "us").strip().lower()
    old_days = int(current_plan.get("max_days_old") or 30)
    target_count = int(current_plan.get("target_postings_count") or 50)

    # Strip narrow seniority prefixes when broadening
    stripped_primary = re.sub(
        r"^(senior|sr\.?|junior|jr\.?|lead|principal|staff|entry[- ]level)\s+",
        "",
        primary,
        flags=re.IGNORECASE,
    ).strip()

    if retry_number == 1:
        new_primary = alts[0] if alts and alts[0].lower() != primary.lower() else (stripped_primary or primary)
        new_days = max(old_days, 60)
        new_location = location
        note = f"Retry 1 broadening: expanded title focus to '{new_primary}' and date window to {new_days} days."
    else:
        # Retry 2: widen location from 'City, Region' -> 'Region' if comma-separated
        if "," in location:
            broader_loc = location.split(",")[-1].strip()
            new_location = broader_loc if len(broader_loc) >= 2 else location
        else:
            new_location = location
        new_primary = stripped_primary or primary
        new_days = max(old_days, 90)
        note = (
            f"Retry 2 broadening: expanded location scope to '{new_location}', "
            f"title '{new_primary}', and date window to {new_days} days, dropping strict contract filters."
        )

    merged_alts = [t for t in ([primary] + alts) if t.lower() != new_primary.lower()]

    return SearchPlan(
        primary_title=new_primary,
        alternative_titles=merged_alts,
        target_location=new_location or "Nationwide",
        country_code=country,
        experience_level=None if retry_number >= 2 else current_plan.get("experience_level"),
        employment_type=None,
        max_days_old=new_days,
        target_postings_count=target_count,
        broadening_notes=note,
    )


def make_broaden_search_node(llm: Any | None = None):
    """Create the Stage 3 search broadening node (executed at most twice)."""

    def broaden_search(state: ScoutState) -> dict[str, Any]:
        settings = get_settings()
        new_retry_count = int(state.get("retry_count", 0)) + 1
        current_plan = dict(state.get("search_plan") or {})
        unique_count = len(state.get("unique_jobs") or [])
        search_history = list(state.get("search_history") or [])
        assumptions = list(state.get("assumptions") or [])

        prev_queries_str = (
            "\n".join(
                f"- what='{h.get('what')}', where='{h.get('where')}', country='{h.get('country')}' -> {h.get('returned_count', 0)}"
                for h in search_history
            )
            if search_history
            else "None"
        )

        active_llm = llm if llm is not None else get_llm()
        broadened_plan: SearchPlan | None = None

        try:
            structured_llm = active_llm.with_structured_output(SearchPlan)
            messages = [
                SystemMessage(content=BROADEN_SEARCH_SYSTEM_PROMPT),
                HumanMessage(
                    content=BROADEN_SEARCH_USER_TEMPLATE.format(
                        retry_number=new_retry_count,
                        validated_request=state.get("validated_request"),
                        current_plan=current_plan,
                        unique_count=unique_count,
                        min_target=settings.min_sufficient_postings,
                        previous_queries=prev_queries_str,
                    )
                ),
            ]
            candidate = structured_llm.invoke(messages)
            if not isinstance(candidate, SearchPlan):
                candidate = SearchPlan.model_validate(candidate)

            # If the LLM returned the exact same primary_title, target_location, and max_days_old,
            # apply deterministic broadening so we don't waste a retry on a duplicate plan.
            unchanged = (
                candidate.primary_title.strip().lower()
                == str(current_plan.get("primary_title") or "").strip().lower()
                and candidate.target_location.strip().lower()
                == str(current_plan.get("target_location") or "").strip().lower()
                and candidate.max_days_old <= int(current_plan.get("max_days_old") or 30)
            )
            broadened_plan = (
                _deterministic_broaden_plan(current_plan, new_retry_count)
                if unchanged
                else candidate
            )
        except ConfigurationError:
            raise
        except Exception:  # noqa: BLE001
            broadened_plan = _deterministic_broaden_plan(current_plan, new_retry_count)

        note = broadened_plan.broadening_notes or (
            f"Retry {new_retry_count}: broadened search to '{broadened_plan.primary_title}' in "
            f"'{broadened_plan.target_location}' ({broadened_plan.max_days_old}-day window)."
        )
        assumptions.append(note)

        return {
            "retry_count": new_retry_count,
            "search_plan": broadened_plan.model_dump(),
            "assumptions": assumptions,
            "current_stage": "broaden_search",
        }

    return broaden_search


def make_analyze_market_node(llm: Any | None = None):
    """
    Create the Stage 4 market analysis node across Demand, Compensation, and Skills.
    """

    def analyze_market(state: ScoutState) -> dict[str, Any]:
        settings = get_settings()
        unique_jobs = list(state.get("unique_jobs") or [])
        req = state.get("validated_request") or {}
        target_currency = str(req.get("currency") or "USD")

        assumptions = list(state.get("assumptions") or [])
        limitations = list(state.get("data_limitations") or [])
        analysis_errors = list(state.get("analysis_errors") or [])

        # 1. Deterministic Demand & Employer Volume analysis
        demand_stats = analyze_demand(unique_jobs)

        # 2. Deterministic Salary normalization & percentile analysis
        salary_stats = analyze_salaries(unique_jobs, target_currency=target_currency)
        for note in salary_stats.get("normalization_notes") or []:
            if note not in assumptions:
                assumptions.append(note)
        for lim in salary_stats.get("limitations") or []:
            if lim not in limitations:
                limitations.append(lim)

        # 3. Batched LLM + Canonical-Alias Skills analysis (handles >200 postings safely)
        active_llm = None
        if len(unique_jobs) > 0:
            active_llm = llm if llm is not None else get_llm()

        skills_stats = analyze_skills_in_batches(
            unique_jobs=unique_jobs,
            llm=active_llm,
            batch_size=settings.skills_batch_size,
        )
        for err in skills_stats.get("batch_errors") or []:
            if err not in analysis_errors:
                analysis_errors.append(err)

        return {
            "demand_analysis": demand_stats,
            "salary_analysis": salary_stats,
            "skills_analysis": skills_stats,
            "analysis_errors": analysis_errors,
            "assumptions": assumptions,
            "data_limitations": limitations,
            "current_stage": "analyze_market",
        }

    return analyze_market


def make_generate_brief_node(llm: Any | None = None):
    """
    Create the Stage 5 structured Market Brief synthesis and export node.
    """

    def generate_brief(state: ScoutState) -> dict[str, Any]:
        unique_jobs = list(state.get("unique_jobs") or [])
        analysis_errors = list(state.get("analysis_errors") or [])
        limitations = list(state.get("data_limitations") or [])

        # Zero postings: skip LLM prose synthesis so zero numbers can ever be fabricated
        if len(unique_jobs) == 0:
            verified_brief = build_fallback_market_brief(state)
        else:
            active_llm = llm if llm is not None else get_llm()
            structured_llm = active_llm.with_structured_output(MarketBrief)

            # Build compact JSON context of verified Python numbers for the LLM
            demand_for_prompt = dict(state.get("demand_analysis") or {})
            demand_for_prompt.pop("traceable_job_ids", None)

            salary_for_prompt = dict(state.get("salary_analysis") or {})
            salary_for_prompt.pop("supporting_job_ids", None)

            skills_for_prompt = {
                k: v
                for k, v in (state.get("skills_analysis") or {}).items()
                if k in (
                    "total_postings_analysed",
                    "batches_processed",
                    "top_technical_skills",
                    "top_professional_skills",
                    "total_unique_skills_detected",
                )
            }

            messages = [
                SystemMessage(content=BRIEF_GENERATION_SYSTEM_PROMPT),
                HumanMessage(
                    content=BRIEF_GENERATION_USER_TEMPLATE.format(
                        validated_request=json.dumps(state.get("validated_request") or {}, indent=2),
                        search_plan=json.dumps(state.get("search_plan") or {}, indent=2),
                        demand_analysis=json.dumps(demand_for_prompt, indent=2),
                        salary_analysis=json.dumps(salary_for_prompt, indent=2),
                        skills_analysis=json.dumps(skills_for_prompt, indent=2),
                        assumptions=json.dumps(state.get("assumptions") or [], indent=2),
                        limitations=json.dumps(limitations + analysis_errors, indent=2),
                    )
                ),
            ]

            try:
                draft_brief = structured_llm.invoke(messages)
                if not isinstance(draft_brief, MarketBrief):
                    draft_brief = MarketBrief.model_validate(draft_brief)
                verified_brief = enforce_brief_data_integrity(draft_brief, state)
            except ConfigurationError:
                raise
            except Exception as exc:  # noqa: BLE001
                err_msg = (
                    f"LLM structured MarketBrief generation failed ({exc.__class__.__name__}: {exc}); "
                    "generated deterministic evidence-backed fallback brief."
                )
                if err_msg not in analysis_errors:
                    analysis_errors.append(err_msg)
                verified_brief = build_fallback_market_brief(state, fallback_reason=err_msg)

        json_report = export_brief_to_json(verified_brief)
        md_report = export_brief_to_markdown(
            verified_brief,
            demand_analysis=state.get("demand_analysis"),
        )

        return {
            "market_brief": verified_brief.model_dump(),
            "report_json": json_report,
            "report_markdown": md_report,
            "analysis_errors": analysis_errors,
            "data_limitations": list(verified_brief.run_notes.data_limitations),
            "current_stage": "generate_brief",
        }

    return generate_brief
