# Joveo Talent Market Scout Agent — Technical Write-Up

## 1. Project Overview & Problem Statement
When launching a recruitment campaign, Joveo Customer Success Managers (CSMs) must quickly answer client questions: *How many competing jobs are open? Who is hiring? What pay is competitive? Which skills should lead the job description? How hard will this role be to fill?* Answering manually across job boards takes hours and rarely links numbers to traceable evidence. The **Talent Market Scout Agent** automates this research through a human-in-the-loop **LangGraph** workflow that queries real job postings and produces a verified JSON and Markdown market brief.

## 2. Solution Architecture & Separation of Responsibilities
Rather than prompting an LLM once to guess market statistics, responsibilities are strictly separated:
- **LangGraph (`app/agent/`)** orchestrates a stateful, multi-stage graph with conditional routing and checkpointed pauses.
- **Google Gemini (`gemini-3.5-flash-lite`)** handles ambiguity reasoning, search planning, `@tool` argument selection, batched skill extraction from prose, and narrative synthesis.
- **Adzuna Jobs API (`app/tools/jobs_api.py`)** supplies live, public job postings.
- **Deterministic Python Services (`app/services/`)** perform all deduplication, employer/recency counting, salary period/currency normalization, percentile math, skill alias merging, and post-LLM data-integrity enforcement.
- **FastAPI (`app/api/`)** runs synchronous graph executions in a background `ThreadPoolExecutor` and exposes REST endpoints for session polling, clarification resumption, and report downloads.
- **Bootstrap 5 + Chart.js (`app/templates/`, `app/static/`)** provide a clean analytics dashboard that visually distinguishes verified Python statistics from AI-written narrative.

## 3. Technology Stack
Python 3.12.9 · LangGraph 1.1 · LangChain Core 1.9 · `langchain-google-genai` 4.0 (`gemini-3.5-flash-lite`) · Pydantic v2 · `httpx` · `python-dotenv` · FastAPI · Uvicorn · Jinja2 · Bootstrap 5 · Chart.js · `pytest`.

## 4. LangGraph Workflow & State Design
The workflow is compiled in `app/agent/graph.py` over a 26-field `ScoutState(TypedDict)` (`app/agent/state.py`) using **9 single-responsibility nodes** and **2 conditional edges**:

```text
START → intake_and_validate → detect_ambiguity
          ├─(ambiguous & not yet clarified)─► clarify_request [interrupt()] ─┐
          └─(clear OR already clarified)─────────────────────────────────────┴─► plan_search
      → collect_jobs [@tool] → evaluate_sufficiency
          ├─(unique_jobs < threshold & retry_count < 2)─► broaden_search ──► collect_jobs
          └─(sufficient OR retry_count >= 2)───────────► analyze_market ──► generate_brief → END
```

Keeping raw inputs, search history, raw vs. deduplicated postings, deterministic analyses, assumptions, and data limitations as separate typed fields ensures every downstream step—and the final `RunNotes` audit section—has full provenance without re-parsing LLM chat transcripts.

## 5. Human-in-the-Loop Implementation
When `detect_ambiguity` marks a vague request (e.g., *"Engineer, Texas"*) as `is_clear=False`, `route_after_ambiguity` routes to `clarify_request`. That node invokes LangGraph's native `interrupt(payload)`, which halts execution mid-graph, checkpoints `ScoutState` in `MemorySaver` under the session's UUID `thread_id`, and surfaces 1–3 targeted questions (`status="awaiting_clarification"`). When the user submits answers, `POST /api/scout/{thread_id}/resume` calls `graph.stream(Command(resume=answers), config={"configurable": {"thread_id": thread_id}})`. LangGraph reloads the saved checkpoint without re-running `intake_and_validate` or `detect_ambiguity`, evaluates `interrupt()` to `answers`, sets `clarification_completed=True` (guaranteeing at most one pause even if answers are brief), and proceeds to `plan_search`.

## 6. Gemini & Adzuna Tool Integration, Collection & Deduplication
- **Gemini Configuration (`app/config.py`)**: Provider selection is environment-driven (`LLM_PROVIDER=gemini`, isolated hooks for OpenAI/Anthropic) and transparently remaps retired `gemini-2.5-flash` configurations to `gemini-3.5-flash-lite`.
- **Adzuna Tool (`app/tools/jobs_api.py`)**: `search_adzuna_jobs` is defined via `@tool` with a validated `AdzunaSearchInput` schema, bounded HTTP `429` backoff, and `httpx` timeouts. In `collect_jobs`, the model is bound via `llm.bind_tools([search_adzuna_jobs])` to select queries, with automatic page-2 pagination when page 1 is full and below target count.
- **Deduplication (`app/services/job_service.py`)**: Merges overlapping ads across `(country_code, job_id)`, tracking-stripped `source_url`, and normalized `(title, company, location)`, keeping whichever copy carries richer salary/description data. If unique postings remain below `MIN_SUFFICIENT_POSTINGS` (default 10), `broaden_search` expands title variants, date windows (`30 → 60 → 90` days), and geographic scope for **at most 2 retries**.

## 7. Salary Analysis, Batched Skills Analysis & Data Integrity
- **Compensation (`app/services/salary_analysis.py`)**: Excludes Adzuna's predicted estimates (`salary_is_predicted == "1"`) and missing salaries (never treated as zero). Converts `hourly × 2080`, `daily × 260`, and `monthly × 12` to annual figures, applies a documented static FX reference table only when cross-currency conversion is needed (with explicit caveats), and computes linear-interpolated `min`, `p25`, `median`, `p75`, `max`, and disclosure percentage in Python.
- **Skills (`app/services/skills_analysis.py`)**: Chunks postings into configurable batches (`SKILLS_BATCH_SIZE=40`) so >200 postings stay well within context limits. Extracted skills pass through `CANONICAL_SKILL_ALIASES` (e.g., `Postgres`/`psql` → `PostgreSQL`, `JS` → `JavaScript`, `AI` → `Artificial Intelligence`) into per-posting `set`s so each skill is counted **at most once per job**. Failed batches trigger a word-boundary regex fallback so zero postings are dropped.
- **Data Integrity & Security (`app/services/report_service.py`)**: `generate_brief` uses `llm.with_structured_output(MarketBrief)` and passes the draft through `enforce_brief_data_integrity()`, overwriting quantitative sections with Python values, clamping insight `postings_count <= unique_postings`, and calibrating confidence (`High`: $\ge 20$ total & $\ge 10$ supporting; `Medium`: $\ge 8$ & $\ge 4$; else `Low`). Zero-posting runs and malformed LLM outputs fall back to a deterministic `MarketBrief`. API keys reside strictly in `.env`, `httpx` `INFO` logging is elevated to `WARNING` so Adzuna query-string keys never enter logs, and HTTP `500` responses never expose tracebacks.

## 8. Testing, Honest Failure Modes & What's Next
- **PostgreSQL Persistence (`app/agent/graph.py`, `app/services/memory_service.py`)**: When `DATABASE_URL` is configured, `create_persistence_backends()` initializes a `psycopg_pool.ConnectionPool` and runs `.setup()` migrations for both `PostgresSaver` (workflow checkpoints) and `PostgresStore` (long-term user preferences scoped by `("user_preferences", user_id)`). Locally without `DATABASE_URL`, it falls back to `MemorySaver` + `InMemoryStore`.
- **Authentication & Security (`app/api/auth.py`, `app/api/deps.py`)**: Protects public deployments with PBKDF2-HMAC-SHA256 password hashing, signed `HttpOnly` + `SameSite=Lax` session cookies, double-submit `X-CSRF-Token` validation, and strict `user_id` isolation across sessions, reports, and memory.
- **Cloud Deployment (`render.yaml`)**: Configured as a Render Blueprint with a Python Web Service (`uvicorn app.api.main:app --host 0.0.0.0 --port $PORT`) and managed PostgreSQL (`joveo-scout-db`).
- **Validation**: Verified across **85 offline mocked `pytest` tests** (`0` API quota) and **2 opt-in `@pytest.mark.live` tests**, plus live end-to-end executions for *"Data Analyst, Bangalore"* (`49` unique postings, `44` employers) and *"Engineer, Texas"* $\rightarrow$ *"Backend Software Engineer, Austin, Texas"* (`18` unique postings, `13` employers).
- **Failure Modes & Limitations**:
  1. *In-memory persistence*: `MemorySaver` and `SessionManager` live in RAM; server restarts clear active threads and multi-worker deployments cannot share state.
  2. *Sparse salary disclosure & snippet truncation*: In markets without pay-transparency laws (e.g., only 12.2% of Bangalore ads disclosed pay) and because Adzuna returns ~500-character snippets rather than full descriptions, salary percentiles and per-skill recall undercount full-text JD frequencies.
  3. *Static FX & single-country queries*: Cross-currency conversion uses static reference rates rather than live spot FX, and Adzuna queries one country endpoint per search.
- **What's Next**: Swap `MemorySaver` for `SqliteSaver`/`PostgresSaver` plus LangGraph `Store` for cross-run client preferences, parallelize skill batches via LangGraph's `Send` API, fetch full job descriptions or combine multiple public job APIs, and add authentication before multi-user hosting.
