"""
Typed LangGraph state definition for the Talent Market Scout Agent.

Every node in our StateGraph reads from this shared dictionary and returns a
partial dictionary containing only the fields it wants to update.

===============================================================================
STATE FIELD REFERENCE (Purpose, Type, Readers, Updaters)
===============================================================================

1. raw_request
   - Purpose: Original user input payload preserved untouched for Run Notes.
   - Data Type: dict[str, Any]
   - Read by: intake_and_validate, generate_brief
   - Updated by: caller (initial graph input)

2. validated_request
   - Purpose: Cleaned, Pydantic-validated HiringRequest dictionary (role,
     location, experience_level, employment_type, work_arrangement, currency,
     additional_requirements).
   - Data Type: dict[str, Any]
   - Read by: detect_ambiguity, clarify_request, plan_search, collect_jobs,
     broaden_search, analyze_market, generate_brief
   - Updated by: intake_and_validate

3. is_clear
   - Purpose: Indicates whether the hiring request is specific enough to skip
     human-in-the-loop clarification.
   - Data Type: bool
   - Read by: route_after_ambiguity (Conditional Edge 1)
   - Updated by: intake_and_validate, detect_ambiguity, clarify_request

4. ambiguity_reasons
   - Purpose: Human-readable reasons why the request was marked ambiguous.
   - Data Type: list[str]
   - Read by: clarify_request, plan_search
   - Updated by: intake_and_validate, detect_ambiguity

5. clarifying_questions
   - Purpose: 1 to 3 targeted questions shown to the user during interrupt().
   - Data Type: list[str]
   - Read by: clarify_request, plan_search, generate_brief
   - Updated by: intake_and_validate, detect_ambiguity

6. clarification_answers
   - Purpose: User's answers supplied via Command(resume=...) on the same thread.
   - Data Type: dict[str, str] | str | None
   - Read by: plan_search, broaden_search, analyze_market, generate_brief
   - Updated by: intake_and_validate, clarify_request

7. clarification_completed
   - Purpose: Single-pass guard ensuring the agent pauses for clarification AT
     MOST ONCE so brief/partial answers never trigger an infinite question loop.
   - Data Type: bool
   - Read by: detect_ambiguity, route_after_ambiguity
   - Updated by: intake_and_validate, clarify_request

8. search_plan
   - Purpose: Active SearchPlan dictionary (primary_title, alternative_titles,
     target_location, country_code, max_days_old, target_postings_count, etc.).
   - Data Type: dict[str, Any]
   - Read by: collect_jobs, broaden_search, analyze_market, generate_brief
   - Updated by: intake_and_validate, plan_search, broaden_search

9. search_attempts
   - Purpose: Total number of collection passes run (1 initial + up to 2 retries).
   - Data Type: int
   - Read by: collect_jobs, evaluate_sufficiency, generate_brief
   - Updated by: intake_and_validate (init 0), collect_jobs (incremented)

10. retry_count
    - Purpose: Number of search-broadening retries executed so far (capped at 2).
    - Data Type: int
    - Read by: collect_jobs, evaluate_sufficiency, route_after_sufficiency,
      broaden_search, generate_brief
    - Updated by: intake_and_validate (init 0), broaden_search (incremented)

11. search_history
    - Purpose: Ordered audit trail of every search_adzuna_jobs tool query run
      (arguments chosen by the LLM, attempt number, returned count, status).
    - Data Type: list[dict[str, Any]]
    - Read by: collect_jobs (avoids duplicate tool calls), broaden_search,
      generate_brief
    - Updated by: intake_and_validate (init []), collect_jobs

12. search_results
    - Purpose: Raw tool response metadata batches returned by search_adzuna_jobs.
    - Data Type: list[dict[str, Any]]
    - Read by: collect_jobs, generate_brief
    - Updated by: intake_and_validate (init []), collect_jobs

13. normalized_jobs
    - Purpose: Cumulative list of normalized job posting dicts gathered across
      all tool calls prior to cross-query deduplication.
    - Data Type: list[dict[str, Any]]
    - Read by: collect_jobs, generate_brief
    - Updated by: intake_and_validate (init []), collect_jobs

14. unique_jobs
    - Purpose: Deduplicated list of normalized real job postings used as the
      single source of truth for sufficiency checks and market analysis.
    - Data Type: list[dict[str, Any]]
    - Read by: collect_jobs, evaluate_sufficiency, broaden_search,
      analyze_market, generate_brief
    - Updated by: intake_and_validate (init []), collect_jobs

15. has_sufficient_postings
    - Purpose: Boolean flag set by evaluate_sufficiency indicating whether
      len(unique_jobs) meets MIN_SUFFICIENT_POSTINGS.
    - Data Type: bool
    - Read by: route_after_sufficiency (Conditional Edge 2), generate_brief
    - Updated by: intake_and_validate (init False), evaluate_sufficiency

16. collection_warnings
    - Purpose: Non-fatal warnings from Stage 3 job collection (e.g., HTTP 429
      rate limits, request timeouts, fallback tool invocation, empty pages).
    - Data Type: list[str]
    - Read by: evaluate_sufficiency, generate_brief
    - Updated by: intake_and_validate (init []), collect_jobs

17. demand_analysis
    - Purpose: Deterministic Python demand & volume metrics (total relevant
      postings, unique employers, top hiring companies, recency, location and
      employment-type distributions).
    - Data Type: dict[str, Any]
    - Read by: generate_brief
    - Updated by: intake_and_validate (init {}), analyze_market

18. salary_analysis
    - Purpose: Deterministic Python compensation statistics (annualized &
      currency-normalized min, p25, median, p75, max, middle 50% range, and
      salary disclosure percentage).
    - Data Type: dict[str, Any]
    - Read by: generate_brief
    - Updated by: intake_and_validate (init {}), analyze_market

19. skills_analysis
    - Purpose: Batched LLM + alias-normalized skills metrics (per-posting
      deduplicated counts, percentages, technical vs. professional breakdown).
    - Data Type: dict[str, Any]
    - Read by: generate_brief
    - Updated by: intake_and_validate (init {}), analyze_market

20. analysis_errors
    - Purpose: Non-fatal errors recorded during Stage 4 analysis or Stage 5
      brief generation (e.g., failed LLM skill batch handled via fallback).
    - Data Type: list[str]
    - Read by: generate_brief
    - Updated by: intake_and_validate (init []), analyze_market, generate_brief

21. market_brief
    - Purpose: Validated MarketBrief Pydantic object serialized as a Python dict.
    - Data Type: dict[str, Any] | None
    - Read by: API layer / frontend / tests
    - Updated by: intake_and_validate (init None), generate_brief

22. report_json
    - Purpose: Indented JSON string export of the final validated MarketBrief.
    - Data Type: str | None
    - Read by: API layer / frontend download / sample exporter
    - Updated by: intake_and_validate (init None), generate_brief

23. report_markdown
    - Purpose: Formatted, CSM-ready Markdown document generated from MarketBrief.
    - Data Type: str | None
    - Read by: API layer / frontend viewer & download / sample exporter
    - Updated by: intake_and_validate (init None), generate_brief

24. assumptions
    - Purpose: Running audit list of explicit assumptions made during execution
      (clarification defaults, broadening decisions, period/currency conversions).
    - Data Type: list[str]
    - Read by: plan_search, broaden_search, analyze_market, generate_brief
    - Updated by: intake_and_validate, clarify_request, broaden_search,
      analyze_market

25. data_limitations
    - Purpose: Running list of data quality caveats (low sample size after max
      retries, low salary disclosure share, static FX conversion notice).
    - Data Type: list[str]
    - Read by: generate_brief
    - Updated by: intake_and_validate, evaluate_sufficiency, analyze_market,
      generate_brief

26. current_stage
    - Purpose: Name of the most recently completed graph node for UI status
      tracking and automated test assertions.
    - Data Type: str
    - Read by: API layer / frontend / tests
    - Updated by: every node
===============================================================================
"""

from typing import Any, TypedDict


class ScoutState(TypedDict, total=False):
    """Typed state dictionary carried through every node of the LangGraph workflow."""

    # Stage 1: Intake & validation
    raw_request: dict[str, Any]
    validated_request: dict[str, Any]
    user_id: str
    memory_enabled: bool
    user_preferences: dict[str, Any]

    # Stage 2: Ambiguity detection & human-in-the-loop clarification
    is_clear: bool
    ambiguity_reasons: list[str]
    clarifying_questions: list[str]
    clarification_answers: dict[str, str] | str | None
    clarification_completed: bool

    # Stage 3: Search planning, tool-based job collection & broadening loop
    search_plan: dict[str, Any]
    search_attempts: int
    retry_count: int
    search_history: list[dict[str, Any]]
    search_results: list[dict[str, Any]]
    normalized_jobs: list[dict[str, Any]]
    unique_jobs: list[dict[str, Any]]
    has_sufficient_postings: bool
    collection_warnings: list[str]

    # Stage 4: Market analysis (Demand, Compensation, Skills)
    demand_analysis: dict[str, Any]
    salary_analysis: dict[str, Any]
    skills_analysis: dict[str, Any]
    analysis_errors: list[str]

    # Stage 5: Final structured Market Brief & formatted exports
    market_brief: dict[str, Any] | None
    report_json: str | None
    report_markdown: str | None
    assumptions: list[str]
    data_limitations: list[str]
    current_stage: str
