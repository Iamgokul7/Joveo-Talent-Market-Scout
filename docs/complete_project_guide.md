# Joveo Talent Market Scout Agent – Complete Technical Documentation & Fresher Learning Guide

**Project:** Joveo Talent Market Scout Agent  
**Author:** AI Enablement Fellow Assessment Submission  
**Runtime:** Python 3.12.9 · LangGraph 1.1 · LangChain Core 1.9 · Google Gemini (`gemini-3.5-flash-lite`) · Adzuna Jobs API · FastAPI · Bootstrap 5 · Chart.js  
**Document Purpose:** Complete end-to-end architectural, implementation, and technical interview preparation guide based directly on the verified source code.

---

## Table of Contents

1. [Chapter 1 – Project Introduction](#chapter-1--project-introduction)
2. [Chapter 2 – Problem Statement and Solution](#chapter-2--problem-statement-and-solution)
3. [Chapter 3 – Complete Technology Stack](#chapter-3--complete-technology-stack)
4. [Chapter 4 – Complete System Architecture](#chapter-4--complete-system-architecture)
5. [Chapter 5 – LangGraph Architecture](#chapter-5--langgraph-architecture)
6. [Chapter 6 – State Management](#chapter-6--state-management)
7. [Chapter 7 – Google Gemini Integration](#chapter-7--google-gemini-integration)
8. [Chapter 8 – Adzuna Jobs API Integration](#chapter-8--adzuna-jobs-api-integration)
9. [Chapter 9 – Job Collection and Data Processing](#chapter-9--job-collection-and-data-processing)
10. [Chapter 10 – Salary and Market Analysis](#chapter-10--salary-and-market-analysis)
11. [Chapter 11 – Skills Analysis](#chapter-11--skills-analysis)
12. [Chapter 12 – Human-in-the-Loop Implementation](#chapter-12--human-in-the-loop-implementation)
13. [Chapter 13 – FastAPI Backend](#chapter-13--fastapi-backend)
14. [Chapter 14 – Frontend Dashboard](#chapter-14--frontend-dashboard)
15. [Chapter 15 – Report Generation](#chapter-15--report-generation)
16. [Chapter 16 – Security Implementation](#chapter-16--security-implementation)
17. [Chapter 17 – Testing and Validation](#chapter-17--testing-and-validation)
18. [Chapter 18 – Complete Project Directory Structure](#chapter-18--complete-project-directory-structure)
19. [Chapter 19 – Real Project Execution Examples](#chapter-19--real-project-execution-examples)
20. [Chapter 20 – Installation and Execution Guide](#chapter-20--installation-and-execution-guide)
21. [Chapter 21 – Limitations and Future Improvements](#chapter-21--limitations-and-future-improvements)
22. [Chapter 22 – Technical Interview Preparation](#chapter-22--technical-interview-preparation)
23. [Chapter 23 – Technical Glossary](#chapter-23--technical-glossary)

---

## Chapter 1 – Project Introduction

### 1.1 What is Joveo Talent Market Scout Agent?
The **Joveo Talent Market Scout Agent** is a human-in-the-loop (HITL) AI web application that transforms a hiring request—such as *"Data Analyst, Bangalore"* or *"Engineer, Texas"*—into an **evidence-backed Talent Market Brief** built from real, live job postings. Instead of relying on a single LLM prompt that might hallucinate job counts or salaries, the system orchestrates a 9-node **LangGraph** workflow that validates user input, pauses to ask clarifying questions when a request is ambiguous, queries the **Adzuna Jobs API** through a LangChain `@tool`, performs deterministic statistical calculations in **Python**, and outputs a **Pydantic-validated** report in both **JSON** and **Markdown** formats alongside an interactive **FastAPI + Bootstrap 5** analytics dashboard.

### 1.2 What Problem Does It Solve?
Before launching or optimizing a recruitment advertising campaign, Joveo Customer Success Managers (CSMs) and recruitment teams must answer recurring client questions:
- *How many relevant jobs are currently open in this target location?*
- *Which employers are actively hiring for this role?*
- *What salary ranges are employers actually offering?*
- *Which technical and professional skills should lead the job description?*
- *How competitive is the hiring market (Favourable, Competitive, or Hard to fill)?*

Doing this research manually across multiple job boards takes hours per role and rarely produces traceable, auditable numbers. Conversely, asking a general-purpose chatbot to write a market report without live data leads to fabricated statistics.

### 1.3 Why Is This an AI Agent Rather Than a Conventional Web App?
A conventional web application follows a fixed, hardcoded script: take input, call an API, return a template. By contrast, this project is an **AI-powered agent** because:
1. **Dynamic Reasoning & Routing**: The agent evaluates whether a request is clear or ambiguous (`detect_ambiguity`) and dynamically routes execution (`route_after_ambiguity`).
2. **Human-in-the-Loop Pausing**: When uncertain, the agent pauses mid-execution (`interrupt()`), asks targeted questions, and resumes the exact same workflow (`Command(resume=...)`).
3. **Autonomous Tool Selection**: The LLM is bound to `search_adzuna_jobs` via `llm.bind_tools(...)` and decides which job titles, locations, and filters to query.
4. **Adaptive Retry Loop**: If initial results are insufficient, the agent broadens its search strategy (`broaden_search`) up to two times before proceeding.

### 1.4 Real-World Walkthrough Example
Imagine a CSM enters **"Engineer, Texas"**:
1. **Intake & Validation**: `HiringRequest` validates that role, location, and currency (`USD`) are well-formed.
2. **Ambiguity Detection**: Gemini recognizes that *"Engineer"* (software, civil, mechanical?) and *"Texas"* (Austin, Dallas, or statewide?) are too broad.
3. **Human-in-the-Loop Pause**: The graph pauses at `clarify_request` and displays 2 targeted questions in the UI.
4. **Resume**: The user answers *"Backend Software Engineer"* and *"Austin, Texas"*. Execution resumes on the **same `thread_id`** without restarting earlier nodes.
5. **Collection & Analysis**: Gemini calls `search_adzuna_jobs` for Austin, retrieves 18 real postings, Python computes exact employer counts and USD salary percentiles (`Median: USD 170,425`), and Gemini extracts skills in batches.
6. **Structured Brief**: The CSM views interactive Chart.js charts and downloads the validated JSON/Markdown brief.

---

## Chapter 2 – Problem Statement and Solution

### 2.1 Functional & Technical Requirements
The assessment required building an end-to-end LangGraph + LangChain agent with:
- Explicit `StateGraph` and typed `ScoutState` schema.
- Mandatory Stage 2 Human-in-the-Loop clarification using `interrupt()`, `Command(resume=...)`, and `MemorySaver` on the same `thread_id`.
- Real jobs API integration exposed as a LangChain `@tool` bound to the LLM.
- Bounded search-broadening loop (maximum 2 retries) via conditional edges.
- Deterministic demand, normalized compensation (annualized, excluding predicted pay), and batched skill analysis (>200 postings).
- Pydantic-validated `MarketBrief` exported as JSON and Markdown.
- Clean FastAPI + Bootstrap 5 web interface, comprehensive `pytest` suite, security hygiene, two live sample runs, technical write-up, and demo script.

### 2.2 Requirement-to-Implementation Mapping

| Requirement | Implemented Module(s) | Key Mechanism |
| :--- | :--- | :--- |
| Typed Graph State | `app/agent/state.py` | `ScoutState(TypedDict)` with 26 documented fields |
| Input & Output Schemas | `app/agent/schemas.py` | `HiringRequest`, `AmbiguityAssessment`, `SearchPlan`, `MarketBrief` |
| Explicit LangGraph Workflow | `app/agent/graph.py`, `nodes.py`, `routing.py` | 9-node `StateGraph` + 2 conditional edges + `MemorySaver` |
| Human-in-the-Loop Pause | `app/agent/nodes.py` (`clarify_request`), `app/api/sessions.py` | `interrupt()` + `Command(resume=...)` + `clarification_completed` guard |
| Jobs API Tool Calling | `app/tools/jobs_api.py`, `nodes.py` (`collect_jobs`) | `@tool("search_adzuna_jobs")` bound via `llm.bind_tools()` |
| Deduplication & Demand | `app/services/job_service.py` | Multi-key dedupe (ID, URL, title+company+location) + demand stats |
| Salary Normalization | `app/services/salary_analysis.py` | `hourly×2080`, `daily×260`, `monthly×12`, static FX table, percentiles |
| Batched Skills (>200 jobs) | `app/services/skills_analysis.py` | `SKILLS_BATCH_SIZE=40`, `CANONICAL_SKILL_ALIASES`, per-job `set`s |
| Data Integrity & Exports | `app/services/report_service.py` | `enforce_brief_data_integrity()`, JSON & Markdown exporters |
| Web Backend & UI | `app/api/`, `app/templates/`, `app/static/` | FastAPI `ThreadPoolExecutor` + 5-page Bootstrap 5 / Chart.js UI |
| Automated Testing | `tests/` | 85 offline mocked tests + 2 opt-in `@pytest.mark.live` tests |

---

## Chapter 3 – Complete Technology Stack

### 3.1 Frameworks vs. Libraries vs. APIs vs. Tools
- **Framework** (*FastAPI, LangGraph, Bootstrap 5*): Provides the overall structure and lifecycle control ("inversion of control"—the framework calls your code).
- **Library** (*Pydantic, HTTPX, Chart.js, python-dotenv*): Reusable utility functions/classes that your code calls directly.
- **External API** (*Google Gemini API, Adzuna Jobs REST API*): Remote HTTP services providing AI inference and live job data.
- **Development Tools** (*Python 3.12.9, Uvicorn, Pytest, Git, GitHub*): Runtime, ASGI server, test runner, and version control.

### 3.2 Technology Stack Table

| Technology | Version / Source | Role in Project | Where Used | Why Selected & Alternatives |
| :--- | :--- | :--- | :--- | :--- |
| **Python** | `3.12.9` (`.venv`) | Core language & runtime | Entire backend & tests | Strong AI/data ecosystem, clean type hints; avoids Python 3.14 wheel issues |
| **LangGraph** | `>=1.1.0,<2.0.0` | Stateful agent orchestration, `interrupt()`, `MemorySaver` | `app/agent/graph.py`, `nodes.py`, `routing.py` | Explicit graph control & native HITL vs. linear scripts or CrewAI |
| **LangChain Core** | `>=1.2.0,<2.0.0` | `@tool`, `SystemMessage`/`HumanMessage`, `with_structured_output` | `app/tools/jobs_api.py`, `nodes.py` | Standard LLM abstraction; decouples prompts/tools from vendor SDK |
| **langchain-google-genai** | `>=4.0.0,<5.0.0` | Gemini ChatModel adapter (`gemini-3.5-flash-lite`) | `app/config.py` | Free-tier friendly, fast structured output & tool calling; swappable for OpenAI/Anthropic |
| **Pydantic** | `>=2.9.0,<3.0.0` | Input validation & structured LLM/API schemas | `app/agent/schemas.py`, `app/api/schemas.py` | Runtime type enforcement; native FastAPI & LangChain integration |
| **FastAPI** | `>=0.115.0,<1.0.0` | REST API & Jinja2 page serving | `app/api/main.py`, `routes/` | Automatic OpenAPI docs (`/docs`), Pydantic validation, clean async/background support |
| **Uvicorn** | `>=0.32.0,<1.0.0` | ASGI web server | CLI launch (`uvicorn app.api.main:app`) | Fast, standard ASGI server for FastAPI |
| **HTTPX** | `>=0.27.0,<1.0.0` | Synchronous HTTP client for Adzuna & `TestClient` | `app/tools/jobs_api.py`, `tests/` | Clean timeout/redirect handling; replaces `requests` |
| **Jinja2** | `>=3.1.4,<4.0.0` | Server-side HTML template inheritance | `app/templates/*.html` | Shared `base.html` sidebar/topbar across 5 pages |
| **Bootstrap 5 & Chart.js** | CDN (`5.3.3` / `4.4.3`) | Responsive UI layout & interactive charts | `app/templates/`, `app/static/js/analytics.js` | Clean SaaS look without Node.js/React build complexity |
| **python-dotenv** | `>=1.0.1,<2.0.0` | Loads `.env` secrets into `os.environ` | `app/config.py` | Keeps API keys out of source code |
| **Pytest** | `>=8.3.0,<9.0.0` | Automated unit, API, and live integration testing | `tests/`, `pytest.ini` | Simple fixtures, `monkeypatch`, and `-m live` marker isolation |

---

## Chapter 4 – Complete System Architecture

### 4.1 Overall System Architecture
The application is organized into four clean layers: **Presentation (Bootstrap 5 + Chart.js)** $\rightarrow$ **Web API & Session Manager (FastAPI + ThreadPoolExecutor)** $\rightarrow$ **Agent Orchestration (LangGraph StateGraph + MemorySaver)** $\rightarrow$ **External APIs & Deterministic Services (Gemini, Adzuna, Python Math)**.

<!-- DIAGRAM:system_architecture -->

### 4.2 Component Responsibilities
1. **Frontend Dashboard (`app/templates/`, `app/static/`)**: Five HTML pages backed by modular ES6 JavaScript (`common.js`, `overview.js`, `research.js`, `analytics.js`, `reports.js`, `settings.js`). Communicates exclusively via `fetch()` JSON calls.
2. **FastAPI Application (`app/api/main.py`)**: Initializes the single shared `SessionManager` (holding one compiled `StateGraph` with `MemorySaver`), mounts `/static`, configures CORS (`CORS_ALLOW_ORIGINS`), and registers global `ConfigurationError` (503) and `Exception` (500) handlers.
3. **SessionManager (`app/api/sessions.py`)**: Submits synchronous `graph.stream(..., stream_mode="updates")` calls to a 4-worker `ThreadPoolExecutor` so HTTP requests never block. Tracks `running`, `awaiting_clarification`, `completed`, and `failed` states.
4. **LangGraph Workflow (`app/agent/`)**: Executes the 9-node `StateGraph` and persists checkpoints in `MemorySaver` keyed by UUID `thread_id`.
5. **External Integrations & Python Services**: Gemini handles reasoning/extraction; Adzuna provides live postings; Python services (`job_service.py`, `salary_analysis.py`, `skills_analysis.py`, `report_service.py`) perform all exact arithmetic and integrity clamping.

### 4.3 Request Lifecycle (Submission to Final Brief)

<!-- DIAGRAM:request_lifecycle -->

---

## Chapter 5 – LangGraph Architecture

### 5.1 LangGraph Fundamentals for Beginners
- **LangGraph**: A Python framework for building stateful, multi-step AI workflows as directed graphs.
- **StateGraph**: A graph builder parameterized by a typed state (`StateGraph(ScoutState)`). Every node receives the current state and returns a partial dictionary of updates.
- **Nodes & Edges**: Nodes are Python functions; edges connect them (`START` $\rightarrow$ nodes $\rightarrow$ `END`).
- **Conditional Edges**: Functions that inspect state and return the name of the next node to execute.
- **Checkpointer & `MemorySaver`**: Saves a snapshot of the state after every node, keyed by `thread_id`, enabling pause-and-resume (`interrupt()` / `Command(resume=...)`).

### 5.2 Complete LangGraph Workflow Diagram

<!-- DIAGRAM:langgraph_workflow -->

### 5.3 All 9 Implemented Nodes & 2 Conditional Edges

| # | Node / Edge | File | Input Read | Processing | Output Updated | Next |
|---|---|---|---|---|---|---|
| 1 | `intake_and_validate` | `nodes.py` | `raw_request` | Validates via `HiringRequest` Pydantic model; initializes counters/lists | `validated_request`, `search_attempts=0`, `retry_count=0`, etc. | `detect_ambiguity` |
| 2 | `detect_ambiguity` | `nodes.py` | `validated_request`, `clarification_completed` | Calls Gemini `with_structured_output(AmbiguityAssessment)` (skips if already clarified) | `is_clear`, `ambiguity_reasons`, `clarifying_questions` | `route_after_ambiguity` |
| — | *Edge 1:* `route_after_ambiguity` | `routing.py` | `clarification_completed`, `is_clear` | Returns `"plan_search"` if clear or already clarified; else `"clarify_request"` | — | `clarify_request` or `plan_search` |
| 3 | `clarify_request` | `nodes.py` | `clarifying_questions`, `ambiguity_reasons` | Calls `interrupt(payload)`; on resume normalizes answers & sets `clarification_completed=True` | `clarification_answers`, `clarification_completed=True`, `is_clear=True` | `plan_search` |
| 4 | `plan_search` | `nodes.py` | `validated_request`, `clarification_answers` | Calls Gemini `with_structured_output(SearchPlan)` and applies user overrides | `search_plan`, `assumptions` | `collect_jobs` |
| 5 | `collect_jobs` | `nodes.py` | `search_plan`, `search_history`, `unique_jobs` | Binds `search_adzuna_jobs` to Gemini, validates args, paginates, normalizes & deduplicates | `search_attempts`, `search_history`, `unique_jobs`, `collection_warnings` | `evaluate_sufficiency` |
| 6 | `evaluate_sufficiency` | `nodes.py` | `unique_jobs`, `retry_count` | Checks `len(unique_jobs) >= MIN_SUFFICIENT_POSTINGS`; logs low-sample caveat if retries exhausted | `has_sufficient_postings`, `data_limitations` | `route_after_sufficiency` |
| — | *Edge 2:* `route_after_sufficiency` | `routing.py` | `has_sufficient_postings`, `retry_count` | Returns `"broaden_search"` if insufficient & `retry_count < 2`; else `"analyze_market"` | — | `broaden_search` or `analyze_market` |
| 7 | `broaden_search` | `nodes.py` | `search_plan`, `retry_count` | Increments `retry_count`; widens titles, date window (`60`/`90`d), or location (with deterministic fallback) | `retry_count`, `search_plan`, `assumptions` | `collect_jobs` |
| 8 | `analyze_market` | `nodes.py` | `unique_jobs`, `validated_request` | Runs `analyze_demand()`, `analyze_salaries()`, and `analyze_skills_in_batches()` | `demand_analysis`, `salary_analysis`, `skills_analysis`, `analysis_errors` | `generate_brief` |
| 9 | `generate_brief` | `nodes.py` | All analysis & run-note fields | Synthesizes `MarketBrief` via Gemini (or deterministic fallback), runs `enforce_brief_data_integrity()`, exports JSON & MD | `market_brief`, `report_json`, `report_markdown` | `END` |

---

## Chapter 6 – State Management

### 6.1 `ScoutState` (`app/agent/state.py`)
`ScoutState` is a `TypedDict(total=False)` with 26 fields grouped into 5 lifecycle categories:
1. **Stage 1 (Intake)**: `raw_request`, `validated_request`.
2. **Stage 2 (HITL Clarification)**: `is_clear`, `ambiguity_reasons`, `clarifying_questions`, `clarification_answers`, `clarification_completed`.
3. **Stage 3 (Collection & Retries)**: `search_plan`, `search_attempts`, `retry_count`, `search_history`, `search_results`, `normalized_jobs`, `unique_jobs`, `has_sufficient_postings`, `collection_warnings`.
4. **Stage 4 (Market Analysis)**: `demand_analysis`, `salary_analysis`, `skills_analysis`, `analysis_errors`.
5. **Stage 5 (Brief & Provenance)**: `market_brief`, `report_json`, `report_markdown`, `assumptions`, `data_limitations`, `current_stage`.

### 6.2 Checkpointing, `thread_id`, and Server Restarts
Every run is assigned a UUID `thread_id` (e.g., `22d2e7a5-71f5-491b-9c6c-c26bb4a1a9f3`). `MemorySaver` stores checkpoints in Python process memory keyed by `{"configurable": {"thread_id": thread_id}}`. **Limitation**: Because `MemorySaver` and `SessionManager._records` live in RAM, restarting Uvicorn clears all active and historical sessions.

---

## Chapter 7 – Google Gemini Integration

### 7.1 Provider Configuration & Model Selection (`app/config.py`)
The application uses Google Gemini via `langchain-google-genai` (`ChatGoogleGenerativeAI`). Credentials are loaded lazily from `.env` using `python-dotenv` (`load_dotenv()`). Placeholder values such as `"your_gemini_api_key_here"` are rejected by `_clean_secret()`, and `get_llm()` raises a clear `ConfigurationError` if `GEMINI_API_KEY` is missing.
- **Default Model**: `gemini-3.5-flash-lite` (`temperature=0.1`).
- **Retired Model Alias Handling**: During Phase E live testing, `gemini-2.5-flash` returned HTTP `404 NOT_FOUND` for new API keys. `app/config.py` includes `RETIRED_GEMINI_MODEL_ALIASES` to transparently remap `"gemini-2.5-flash"` to `"gemini-3.5-flash-lite"` without breaking existing `.env` files.
- **Extensibility**: `get_llm()` isolates `gemini`, `openai`, and `anthropic` branches so switching providers only requires changing `LLM_PROVIDER` in `.env` and installing the corresponding `langchain-*` package.

### 7.2 Structured Output & Tool Binding
1. **Structured Output (`with_structured_output`)**: Used in `detect_ambiguity` (`AmbiguityAssessment`), `plan_search` (`SearchPlan`), `broaden_search` (`SearchPlan`), `analyze_skills_in_batches` (`BatchSkillsExtractionResult`), and `generate_brief` (`MarketBrief`).
2. **Tool Binding (`bind_tools`)**: In `collect_jobs`, `active_llm.bind_tools([search_adzuna_jobs])` exposes the Adzuna tool's JSON schema (`AdzunaSearchInput`) to Gemini, allowing the model to choose `what`, `where`, `country`, `page`, and `results_per_page`.

---

## Chapter 8 – Adzuna Jobs API Integration

### 8.1 Why Adzuna & How Authentication Works
Adzuna provides a free, legitimate public REST API covering 17+ countries (`us`, `in`, `gb`, `ca`, `au`, `sg`, `de`, `fr`, `nl`, `pl`, `br`, `za`, `nz`, `at`, `ch`, `it`, `es`). Requests authenticate via query parameters `app_id` and `app_key` against `https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`.

### 8.2 Normalization, Predicted Salary Exclusion & Error Handling (`app/tools/jobs_api.py`)
`normalize_adzuna_job()` converts raw Adzuna JSON into a validated `JobPosting` dictionary:
- **HTML Stripping**: Removes `<strong>` and other HTML tags from titles and descriptions using `re.sub(r"<[^>]+>", ...)`.
- **Predicted Salary Exclusion**: Checks `raw_item.get("salary_is_predicted") == "1"`. If true, `salary_min` and `salary_max` are forced to `None` so Adzuna estimates are never mixed with employer-disclosed pay.
- **Period Inference**: `_infer_salary_period()` inspects numeric thresholds and regex cues (`/hr`, `/day`, `/month`) to tag `hourly`, `daily`, `monthly`, or `annual`.
- **Resilience**: `fetch_adzuna_postings()` uses `httpx.Client(timeout=settings.adzuna_timeout_seconds)`, retries HTTP `429` once with backoff, and raises `AdzunaAPIError` on `401/403`, `4xx/5xx`, timeouts, or invalid JSON.

---

## Chapter 9 – Job Collection and Data Processing

<!-- DIAGRAM:job_pipeline -->

### 9.1 Deduplication & Sufficiency Loop (`app/services/job_service.py`, `nodes.py`)
- **Pagination & Multi-Query**: `collect_jobs` deduplicates tool calls against `search_history` and automatically enqueues `page=2` when `page=1` fills `results_per_page` and `total_available_estimate` indicates more postings exist.
- **3-Key Deduplication (`deduplicate_jobs`)**: Merges duplicates matching **(1)** `(country_code, job_id)`, **(2)** tracking-stripped canonical `source_url`, or **(3)** normalized `(title, company, location)` (keeping whichever copy has richer salary/description fields).
- **Demand Analysis (`analyze_demand`)**: Computes `total_postings`, `unique_employers` (excluding `"Unknown Employer"`), `top_employers`, `recency` (`last_7_days`, `last_14_days`, `last_30_days`, `older_than_30_days`, `unknown_date`), `employment_type_distribution`, and `location_distribution` in pure Python.
- **Bounded Retries**: `evaluate_sufficiency` + `route_after_sufficiency` trigger `broaden_search` at most **2 times** (`retry_count < 2`), widening titles, date windows (`30 → 60 → 90` days), and location scope.

---

## Chapter 10 – Salary and Market Analysis

### 10.1 Deterministic Compensation Math (`app/services/salary_analysis.py`)
All salary math is performed in pure Python—never by the LLM:
- **Annualization Multipliers**: `hourly × 2080`, `daily × 260`, `monthly × 12`, `annual × 1`.
- **Missing & Predicted Salaries**: Excluded completely (never treated as `0`).
- **Static Reference FX Table**: `DEFAULT_REFERENCE_RATES_PER_USD` (overridable via `CURRENCY_RATES_JSON`) converts foreign currencies only when needed and always appends a static-FX limitation warning. Unknown currencies are isolated and excluded.
- **Percentiles**: `compute_percentile()` calculates linear-interpolated `min`, `p25`, `median` (`p50`), `p75`, `max`, `middle_50_range`, and `disclosure_percentage`.

---

## Chapter 11 – Skills Analysis

### 11.1 Batched Extraction, Alias Merging & Per-Posting Deduplication (`app/services/skills_analysis.py`)
- **Batching (>200 Postings)**: `split_into_batches(unique_jobs, batch_size=40)` chunks postings (truncating descriptions to 1,200 chars) so large datasets never overflow the LLM context window.
- **Canonical Alias Map (`CANONICAL_SKILL_ALIASES`)**: Merges variants such as `JS` $\rightarrow$ `JavaScript`, `Postgres`/`Postgre`/`psql` $\rightarrow$ `PostgreSQL`, `Node` $\rightarrow$ `Node.js`, `PowerBI` $\rightarrow$ `Power BI`, `AI` $\rightarrow$ `Artificial Intelligence`.
- **At-Most-Once Counting**: Stores skills in per-posting `set`s (`tech_by_job[job_id]`, `prof_by_job[job_id]`), guaranteeing a skill mentioned 5 times in one ad is counted **once**.
- **Failed Batch Fallback**: If an LLM batch raises an exception, `analyze_skills_in_batches()` logs the error and runs `_extract_skills_fallback_for_job()` (compiled word-boundary regexes) so zero postings are lost.

---

## Chapter 12 – Human-in-the-Loop Implementation

<!-- DIAGRAM:hitl_workflow -->

### 12.1 How `interrupt()` and `Command(resume=...)` Work
1. **Pause**: When `detect_ambiguity` sets `is_clear=False`, `route_after_ambiguity` routes to `clarify_request`. Calling `interrupt(interrupt_payload)` halts graph execution immediately and saves `ScoutState` in `MemorySaver` under the session's `thread_id`.
2. **Surface to UI**: `SessionManager._run_graph()` detects `snapshot.next` is non-empty, extracts the `interrupt_payload`, and sets `status = "awaiting_clarification"`.
3. **Resume**: The user submits answers via `POST /api/scout/{thread_id}/resume`. `SessionManager.resume_session()` verifies `status == "awaiting_clarification"` (returning HTTP `409` otherwise) and calls `graph.stream(Command(resume=answers), config={"configurable": {"thread_id": thread_id}})`.
4. **Continue Without Restart**: LangGraph reloads the checkpoint, re-enters `clarify_request` where `interrupt()` returns `answers`, sets `clarification_completed=True` (preventing infinite loops even on blank answers), and advances to `plan_search`.

---

## Chapter 13 – FastAPI Backend

### 13.1 Application & Background Execution (`app/api/main.py`, `sessions.py`)
FastAPI serves both HTML pages (`pages.py`) and JSON/download endpoints (`health.py`, `scout.py`, `reports.py`). Because `graph.stream()` is synchronous and can take 20–60 seconds, `SessionManager` executes runs in a 4-worker `ThreadPoolExecutor` (`max_active_sessions=5`, returning HTTP `429` if exceeded) and returns HTTP `202` immediately.

### 13.2 Complete API Endpoint Reference

| Method | Path | Purpose | Request / Params | Response & Status Codes |
|---|---|---|---|---|
| `GET` | `/api/health` | Liveness probe | None | `200 {"status": "healthy", "application": "Joveo Talent Market Scout Agent"}` |
| `GET` | `/api/settings` | Non-secret config status | None | `200` (booleans for API keys, model, batch size, memory note) |
| `POST` | `/api/scout/run` | Start research session | `HiringRequest` JSON | `202 {thread_id, status, status_url}`; `422` invalid; `429` busy |
| `GET` | `/api/scout` | List in-memory sessions | None | `200 {"sessions": [...]}` |
| `GET` | `/api/scout/{thread_id}` | Poll status & progress | UUID `thread_id` | `200` status/stages/clarification/warnings/analysis; `400`/`404` |
| `POST` | `/api/scout/{thread_id}/resume` | Resume paused session | `ResumeRequest` (`{"answers": ...}`) | `202 {thread_id, status, status_url}`; `400`/`404`/`409`/`422` |
| `GET` | `/api/reports/{thread_id}` | Get brief & analysis | UUID `thread_id` | `200 {thread_id, brief, analysis}`; `400`/`404`/`409` |
| `GET` | `/api/reports/{thread_id}/json` | Download JSON brief | UUID `thread_id` | `200 application/json` (`Content-Disposition: attachment`) |
| `GET` | `/api/reports/{thread_id}/markdown` | Download Markdown brief | UUID `thread_id` | `200 text/markdown` (`Content-Disposition: attachment`) |

---

## Chapter 14 – Frontend Dashboard

<!-- DIAGRAM:frontend_backend -->

All 5 pages inherit from `app/templates/base.html` (dark navy sidebar, topbar with active session chip, Bootstrap 5.3 CDN) and load page-specific ES6 scripts:
1. **Overview (`/`, `overview.js`)**: Shows latest completed KPI cards and session table (or clean empty state).
2. **New Market Research (`/research`, `research.js`)**: Validated intake form, adaptive polling (`1.5s` $\rightarrow$ `3s`), live stage checklist, yellow HITL clarification card, warnings box, and completion summary.
3. **Market Analytics (`/analytics`, `analytics.js`)**: Chart.js 4.4 charts for Top Employers, Posting Recency, Employment Type, Geographic Distribution, Salary Percentiles (`chartSalary`), and Technical/Professional Skills.
4. **Reports (`/reports`, `reports.js`)**: Renders `MarketBrief` with `VERIFIED · computed from postings` vs. `AI-GENERATED` badges, confidence tags, provenance table, and JSON/Markdown download buttons.
5. **Settings (`/settings`, `settings.js`)**: Displays read-only non-secret configuration diagnostics.

---

## Chapter 15 – Report Generation

<!-- DIAGRAM:report_pipeline -->

`generate_brief` calls `llm.with_structured_output(MarketBrief)` and passes the draft through `enforce_brief_data_integrity()` (`app/services/report_service.py`), which overwrites `compensation_insights`, `skills_insights`, and `run_notes` with exact Python values, clamps `postings_count <= unique_postings`, and caps `confidence_level` (`High`: $\ge 20$ total & $\ge 10$ supporting; `Medium`: $\ge 8$ & $\ge 4$; else `Low`). Zero-posting runs and malformed LLM outputs fall back to `build_fallback_market_brief()`. `export_brief_to_json()` and `export_brief_to_markdown()` serialize the validated brief.

---

## Chapter 16 – Security Implementation

### 16.1 Implemented Security Measures
- **Environment-Only Credentials**: `GEMINI_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` are loaded via `python-dotenv` from `.env` and never hardcoded.
- **Git Exclusion (`.gitignore`)**: Excludes `.env`, `.env.*` (except `.env.example`), `.venv/`, `__pycache__/`, `.pytest_cache/`, and `Joveo_Talent_Agent_Assessment.pdf`.
- **Outbound Log Redaction**: Because Adzuna passes `app_id` and `app_key` as URL query parameters, `app/tools/jobs_api.py` and `app/api/main.py` elevate `httpx` and `httpcore` loggers to `WARNING` so query-string credentials never appear in `INFO` logs.
- **Input Validation & Error Sanitization**: Pydantic validates all inputs (`HiringRequest`, `ResumeRequest`, `AdzunaSearchInput`), `/api/settings` exposes only boolean flags, `unhandled_error_handler` returns generic `{"detail": "Internal server error."}` on HTTP `500`, and `common.js` escapes all dynamic HTML via `esc()`.
- **CORS**: Restricted to `CORS_ALLOW_ORIGINS` (`http://127.0.0.1:8000,http://localhost:8000` by default).
- **Honest Gaps**: There is **no user authentication** or rate-limiting per user; the app is designed for local single-user execution.

---

## Chapter 17 – Testing and Validation

### 17.1 Mocked Offline Suite vs. Opt-In Live Tests
- **Offline Mocked Suite (`85 passed, 2 deselected` via `pytest -v`)**: `pytest.ini` sets `addopts = -m "not live"`, deselecting live tests by default so routine runs consume **zero** API quota. Covers schemas/config, `interrupt()`/resume, tool schemas, deduplication, retry caps, salary math, >200-posting skill batching, FastAPI routes, error codes, and Phase F deliverable integrity.
- **Opt-In Live Integration Tests (`2 passed` in Phase E via `pytest -v -m live`)**: `tests/test_live_integration.py` verifies real Adzuna India retrieval and real Gemini structured output + `bind_tools`.
- **What Tests Do Not Verify**: Mocked tests prove internal logic, not live external API uptime; automated browser DOM/Chart.js visual rendering was **BLOCKED** because Chrome remote debugging (`DevToolsActivePort`) was inactive on the host.

---

## Chapter 18 – Complete Project Directory Structure

- `app/config.py`: `.env` loader, placeholder rejection, retired Gemini model remapping, `get_llm()` factory.
- `app/agent/state.py`: 26-field `ScoutState(TypedDict)`.
- `app/agent/schemas.py`: Pydantic v2 models (`HiringRequest`, `AmbiguityAssessment`, `SearchPlan`, `JobPosting`, `MarketBrief`, etc.).
- `app/agent/prompts.py`: Modular system/user prompts.
- `app/agent/nodes.py`: All 9 LangGraph node factories.
- `app/agent/routing.py`: Conditional Edge 1 (`route_after_ambiguity`) and Edge 2 (`route_after_sufficiency`).
- `app/agent/graph.py`: `build_scout_graph()` compiling `StateGraph` with `MemorySaver`.
- `app/tools/jobs_api.py`: Adzuna HTTP client, normalization, `@tool("search_adzuna_jobs")`.
- `app/services/`: `job_service.py` (dedupe & demand), `salary_analysis.py` (annualization & percentiles), `skills_analysis.py` (40-job batching & aliases), `report_service.py` (integrity clamping & JSON/MD exports).
- `app/api/`: `main.py` (app factory), `sessions.py` (`ThreadPoolExecutor` `SessionManager`), `deps.py`, `schemas.py`, `routes/` (`health.py`, `scout.py`, `reports.py`, `pages.py`).
- `app/templates/` & `app/static/`: Bootstrap 5 templates, CSS, and 6 ES6 JS modules.
- `samples/`, `reports/phase_e/`, `docs/`, `tests/`: Live sample runs, Phase E artifacts, documentation, and 16 `pytest` modules.

---

## Chapter 19 – Real Project Execution Examples

### 19.1 Example 1: Clear Request (`samples/clear_research/`)
- **Input**: `Data Analyst`, `Bangalore`, `country_code="in"`, `currency="INR"`.
- **Execution**: Skipped `clarify_request`; 1 search attempt (`50` raw $\rightarrow$ **`49` unique postings**, **`44` employers**, `0` retries).
- **Verified Results**: `6` of `49` (`12.2%`) disclosed pay (`INR 600,000`–`2,000,000`, **Median `INR 1,275,000`**, Middle 50% `INR 1,100,000 - INR 1,562,500 per year`); top skills: `SQL` (`8.2%`), `Stakeholder Management` (`12.2%`); outlook: `Competitive`.

### 19.2 Example 2: Human-in-the-Loop (`samples/human_in_the_loop/`)
- **Input**: `Engineer`, `Texas`, `currency="USD"`.
- **Pause (`thread_id="22d2e7a5-71f5-491b-9c6c-c26bb4a1a9f3"`)**: `detect_ambiguity` flagged broad role/state; `clarify_request` paused via `interrupt()` with 2 questions.
- **Resume**: User answered *"Backend Software Engineer (Python, REST APIs, cloud services)"* and *"Austin, Texas (hybrid or remote within Austin metro)"* via `Command(resume=...)` on the **same `thread_id`**.
- **Verified Results**: **`18` unique postings**, **`13` employers** (`Charles Schwab`, `Coinbase`, `Trend Micro`, `Oracle`, etc.), `6` disclosing pay (`33.3%`, **Median `USD 170,425`**, Middle 50% `USD 128,125 - USD 178,338 per year`), outlook: `Competitive`.

---

## Chapter 20 – Installation and Execution Guide

```powershell
cd "S:\Joveo – AI Enablement Fellow - Assessment"
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
Copy-Item .env.example .env   # Add GEMINI_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY

# Start server (http://127.0.0.1:8000)
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload

# Run offline tests (0 quota) vs. live tests
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m pytest -v -m live
```
Press `Ctrl+C` in PowerShell to stop the server.

---

## Chapter 21 – Limitations and Future Improvements

### 21.1 Current Limitations
- **In-Memory Persistence (`MemorySaver`)**: Sessions reset on server restart; no multi-worker sharing.
- **No Authentication**: Local-only single-user design.
- **Adzuna Snippets & Sparse Pay**: ~500-char snippets undercount full-JD skills; non-transparency markets have low pay disclosure.
- **Static Reference FX Table**: Cross-currency conversion uses static rates, not live spot FX.
- **Browser Visual QA**: Automated Chrome DevTools check was blocked (`DevToolsActivePort` absent).

### 21.2 Future Improvements (Not Yet Implemented)
- Persistent `SqliteSaver`/`PostgresSaver` checkpointer + LangGraph `Store` for cross-run preferences.
- Parallel skill batching via LangGraph's `Send` API.
- Multi-source job API aggregation, live FX feeds, and user authentication.

---

## Chapter 22 – Technical Interview Preparation

### 22.1 Two-Minute & Five-Minute Explanations
- **2-Minute Pitch**: Explain the CSM problem, the 9-node LangGraph `StateGraph`, `interrupt()`/`Command(resume=...)` HITL pause, `@tool` Adzuna integration, strict separation between Gemini reasoning and Python math, and FastAPI + Bootstrap 5 dashboard.
- **5-Minute Deep Dive**: Walk through `ScoutState`, Conditional Edges 1 & 2, `MemorySaver` checkpointing, `salary_is_predicted` exclusion, `SKILLS_BATCH_SIZE=40` + per-posting `set`s, `enforce_brief_data_integrity()`, and `ThreadPoolExecutor` background execution.

### 22.2 35 Technical Interview Questions & Answers

1. **Why use LangGraph instead of a single LLM prompt?** A single prompt cannot pause mid-way for human clarification, retry insufficient API searches, or guarantee deterministic math; LangGraph provides explicit state, conditional edges, and checkpointed `interrupt()`.
2. **What is `ScoutState`?** A 26-field `TypedDict(total=False)` shared across all 9 nodes, storing raw input, clarification state, search history, deduplicated jobs, Python analyses, and final exports.
3. **How does `interrupt()` work in `clarify_request`?** Calling `interrupt(payload)` halts graph execution, saves the checkpoint in `MemorySaver` under `thread_id`, and returns the questions to FastAPI.
4. **How does `Command(resume=...)` resume without restarting?** Passing `Command(resume=answers)` with the **same `thread_id`** reloads the checkpoint and re-enters `clarify_request`, where `interrupt()` returns `answers` directly.
5. **How do you prevent infinite clarification loops?** `clarification_completed` is set to `True` on resume, and `route_after_ambiguity` always routes to `plan_search` once `clarification_completed` is `True`.
6. **What happens if a user submits an empty clarification answer?** `_normalize_clarification_payload()` flags `is_incomplete=True`, logs an assumption, and proceeds to `plan_search`.
7. **Why use `MemorySaver`, and what is its limitation?** It is zero-setup for local HITL checkpointing, but state is lost on server restart and cannot be shared across multiple worker processes.
8. **How is the Adzuna API integrated with the LLM?** `search_adzuna_jobs` is decorated with `@tool(args_schema=AdzunaSearchInput)` and bound via `llm.bind_tools([search_adzuna_jobs])`.
9. **How does pagination work in `collect_jobs`?** If page 1 fills `results_per_page` and `total_available_estimate` exceeds page 1 while under `target_postings_count`, `collect_jobs` enqueues `page=2`.
10. **How do you prevent duplicate tool calls across retries?** `_query_signature()` hashes `(what, where, country, page, employment_type)` against `search_history`.
11. **How does Conditional Edge 2 (`route_after_sufficiency`) work?** If `len(unique_jobs) < MIN_SUFFICIENT_POSTINGS` and `retry_count < 2`, it routes to `broaden_search`; otherwise it proceeds to `analyze_market`.
12. **What happens if 0 postings are found after 2 retries?** `evaluate_sufficiency` logs a zero-posting limitation and `generate_brief` builds a truthful deterministic fallback brief without calling the LLM to invent numbers.
13. **How are duplicate job postings removed?** `deduplicate_jobs()` checks `(country_code, job_id)`, tracking-stripped `source_url`, and normalized `(title, company, location)`, keeping the copy with richer salary/description data.
14. **Why exclude `salary_is_predicted == "1"`?** Adzuna's predicted salaries are algorithmic estimates, not employer-disclosed pay; excluding them keeps compensation stats grounded in real offers.
15. **How are hourly, daily, and monthly salaries normalized?** Multiplied by `2080`, `260`, and `12` respectively to produce annual equivalents.
16. **How are missing salaries handled?** They are excluded from salary percentiles (`None` is never treated as `0`) and reflected in `disclosure_percentage`.
17. **How are cross-currency salaries handled?** Using `DEFAULT_REFERENCE_RATES_PER_USD` (with an explicit static-FX limitation note); unknown currencies are excluded rather than mixed.
18. **How are >200 postings handled in skills analysis?** `split_into_batches()` chunks them into batches of `40` (`SKILLS_BATCH_SIZE`), truncating descriptions to 1,200 chars so context limits are never exceeded.
19. **How do you avoid counting `"Postgres"` and `"PostgreSQL"` separately or twice in one job?** `CANONICAL_SKILL_ALIASES` maps both to `"PostgreSQL"`, and each job's skills are stored in a Python `set`.
20. **What if one LLM skill batch fails?** `analyze_skills_in_batches()` catches the exception, logs it in `analysis_errors`, and runs a word-boundary regex fallback on that batch.
21. **How do you prevent the LLM from hallucinating numbers in `MarketBrief`?** `enforce_brief_data_integrity()` overwrites `compensation_insights`, `skills_insights`, and `run_notes` with Python values and clamps insight counts.
22. **How are `High`, `Medium`, and `Low` confidence levels assigned?** `High`: $\ge 20$ total & $\ge 10$ supporting; `Medium`: $\ge 8$ & $\ge 4$; else `Low`.
23. **Why run LangGraph in a `ThreadPoolExecutor` inside FastAPI?** `graph.stream()` is synchronous and slow; running it in background threads lets `POST /api/scout/run` return HTTP `202` immediately without blocking the event loop.
24. **How does the frontend show live progress?** `SessionManager` records each completed node from `graph.stream(..., stream_mode="updates")`, and `research.js` polls `GET /api/scout/{thread_id}`.
25. **What HTTP status codes does the API return?** `200` OK, `202` Accepted, `400` malformed UUID, `404` not found, `409` invalid state, `422` validation error, `429` concurrency limit, `500` internal error, `503` missing config.
26. **How are API keys protected?** Stored in git-ignored `.env`, never sent to the browser (`/api/settings` returns booleans only), and `httpx` logger is set to `WARNING` so Adzuna URL query keys are never logged.
27. **How is XSS prevented in the dashboard?** `common.js` escapes all dynamic strings with `esc()` before inserting into `innerHTML`.
28. **Why was `gemini-2.5-flash` remapped in `config.py`?** Google retired `gemini-2.5-flash` for new API keys (`404 NOT_FOUND`); remapping to `gemini-3.5-flash-lite` keeps older `.env` files working.
29. **What is the difference between `pytest -v` and `pytest -v -m live`?** `pytest.ini` deselects `@pytest.mark.live` by default so 85 offline mocked tests run with zero API quota; `-m live` runs the 2 real-API tests.
30. **Why did you use Pydantic v2?** It validates user inputs (`HiringRequest`), tool arguments (`AdzunaSearchInput`), and LLM structured outputs (`MarketBrief`) with clear error messages.
31. **How does `HiringRequest` handle country and target count overrides?** `plan_search` applies user-specified `country_code`, `target_postings_count`, and `max_days_old` over the LLM's `SearchPlan` and logs an assumption.
32. **What happens on `HTTP 429` from Adzuna?** `fetch_adzuna_postings()` retries once after backoff, then raises `AdzunaAPIError(retryable=True)`, which `collect_jobs` logs as a warning without crashing.
33. **How is `Hiring Outlook` (`Favourable` / `Competitive` / `Hard to fill`) chosen?** Grounded in unique posting volume, employer competition, and disclosure rate, with a one-line evidence-backed explanation.
34. **Why separate `analysis_summary.json` from `market_brief.json`?** `analysis_summary.json` preserves full deterministic demand/salary/skills breakdowns for charts, while `market_brief.json` is the validated `MarketBrief` deliverable.
35. **What would you improve with more time?** Replace `MemorySaver` with `PostgresSaver`, parallelize skill batches with LangGraph `Send`, add user authentication, and integrate live FX rates.

---

## Chapter 23 – Technical Glossary

- **Agent**: An AI system that reasons, calls tools, and routes dynamically across steps rather than following a single static prompt.
- **AJAX / `fetch()`**: Asynchronous browser HTTP requests that update the page without full reloads.
- **API / REST**: Application Programming Interface; REST exposes resources over standard HTTP methods (`GET`, `POST`).
- **Background Execution**: Running slow tasks in a `ThreadPoolExecutor` so the web server responds immediately (`202 Accepted`).
- **Checkpointer / `MemorySaver`**: LangGraph's state-persistence mechanism; `MemorySaver` stores checkpoints in RAM.
- **Conditional Routing**: Graph edges that choose the next node dynamically based on state (`route_after_ambiguity`, `route_after_sufficiency`).
- **CORS**: Cross-Origin Resource Sharing; restricts which browser origins can call the API.
- **Deduplication**: Removing duplicate job postings across overlapping queries using ID, URL, and `(title, company, location)`.
- **Endpoint**: A specific URL + HTTP method exposed by FastAPI (e.g., `POST /api/scout/run`).
- **Environment Variable**: Configuration value stored outside code (in `.env`) and read via `os.getenv()`.
- **HTTP Status Codes**: Standard 3-digit response codes (`200`, `202`, `400`, `404`, `409`, `422`, `429`, `500`, `503`).
- **Human-in-the-Loop (HITL)**: Pausing an automated workflow (`interrupt()`) for human input before resuming (`Command(resume=...)`).
- **Integration Testing**: Testing multiple components together (or against live external APIs with `-m live`).
- **Interrupt / Resume**: LangGraph's native pause-and-continue mechanism keyed by `thread_id`.
- **JSON**: JavaScript Object Notation; structured data format used by REST APIs and `market_brief.json`.
- **LangGraph / `StateGraph`**: Graph-based agent orchestration framework where nodes read/update a typed state.
- **LLM**: Large Language Model (here, Google Gemini `gemini-3.5-flash-lite`).
- **Median / Percentile**: `P50` (middle value) and `P25`/`P75` (25th/75th percentiles defining the middle 50% range).
- **Mocking**: Replacing external APIs/LLMs with deterministic test doubles in `pytest` so tests run offline.
- **Node / Edge**: A processing step (function) and a transition between steps in a `StateGraph`.
- **Normalization**: Converting messy inputs (HTML descriptions, hourly/monthly pay, skill aliases) into a consistent format.
- **Pydantic / Schema**: Python data validation library and the class definitions (`HiringRequest`, `MarketBrief`) it enforces.
- **Structured Output**: Constraining an LLM (`with_structured_output`) to return data matching a Pydantic schema.
- **Thread ID**: Unique UUID identifying one LangGraph conversation/execution thread.
- **Tool Calling**: Binding Python functions (`@tool`) to an LLM (`bind_tools`) so the model can invoke them with validated arguments.
