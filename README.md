# Joveo Talent Market Scout Agent

A human-in-the-loop AI market intelligence agent built with **LangGraph**, **LangChain**, **Google Gemini**, **Adzuna Jobs API**, **FastAPI**, and **Bootstrap 5**. Given a hiring request (for example *"Data Analyst, Bangalore"* or *"Engineer, Texas"*), the agent clarifies ambiguous inputs with the user, collects and deduplicates real live job postings, computes verified demand, compensation, and skills statistics in Python, and generates a structured **JSON** and **Markdown** Talent Market Brief.

---

## Problem Statement

Before launching or optimizing a recruitment campaign, Joveo Customer Success Managers (CSMs) must answer recurring client questions:
- *How many relevant jobs are currently open in this market, and which employers are hiring?*
- *What salary band is competitive based on real disclosed pay?*
- *Which technical and professional skills should lead the job description?*
- *Is the hiring outlook Favourable, Competitive, or Hard to fill?*

Researching job boards by hand takes hours per role and rarely ties recommendations back to auditable posting counts. Prompting an LLM directly without live data risks hallucinated salaries and invented employer statistics. The **Talent Market Scout Agent** solves both problems by pairing a multi-stage LangGraph agent and real Adzuna postings with deterministic Python statistical verification.

---

## Key Features

- **Explicit 9-Node LangGraph `StateGraph`**: Typed 26-field `ScoutState` with two conditional routing edges (clarification check and posting-sufficiency retry loop).
- **Human-in-the-Loop Clarification (`interrupt()` + `Command(resume=...)`)**: Detects ambiguous requests (such as *"Engineer, Texas"*), pauses mid-graph using `MemorySaver`, asks 1–3 targeted questions in the web UI, and resumes the **exact same `thread_id`** without restarting completed nodes or entering infinite question loops.
- **LLM-Driven Tool Calling (`@tool` + `bind_tools`)**: Exposes the Adzuna Jobs API as a structured LangChain `@tool` (`search_adzuna_jobs`) with automatic pagination, bounded HTTP `429` retry/backoff, request timeouts, and up to **2 search-broadening retries**.
- **Zero-Hallucination Quantitative Pipeline**:
  - Excludes Adzuna predicted salary estimates (`salary_is_predicted == "1"`) and never treats missing salaries as zero.
  - Annualizes hourly (`× 2,080`), daily (`× 260`), and monthly (`× 12`) pay and computes exact `min`, `P25`, `median`, `P75`, `max`, and pay-disclosure percentage in Python.
  - Extracts technical and professional skills in configurable batches (`SKILLS_BATCH_SIZE=40`) so datasets exceeding **200+ postings** stay safely inside context limits, merges aliases (`Postgres` → `PostgreSQL`, `JS` → `JavaScript`, `AI` → `Artificial Intelligence`), and counts each skill **at most once per posting**.
- **Pydantic-Validated Brief & Exports**: Synthesizes `MarketBrief` via `llm.with_structured_output(MarketBrief)`, clamps/verifies every metric via `enforce_brief_data_integrity()`, and exports downloadable **JSON** and **Markdown** reports.
- **PostgreSQL Persistence (`PostgresSaver` + `PostgresStore`)**: When `DATABASE_URL` is configured, workflow checkpoints and user-scoped long-term preferences persist in PostgreSQL across server restarts; falls back cleanly to `MemorySaver` + `InMemoryStore` locally.
- **Authentication & User Isolation**: Lightweight PBKDF2-HMAC-SHA256 login (`/login`), signed `HttpOnly` + `SameSite=Lax` session cookies, CSRF protection (`X-CSRF-Token`), and per-user isolation for sessions, reports, and saved preferences.
- **Bootstrap 5 & Chart.js Analytics Dashboard**: Five-page web interface (plus `/login` and **Personalization & Memory** controls on `/settings`) with non-blocking background execution, live stage progress, interactive charts, `[VERIFIED]` vs. `[AI-GENERATED]` provenance tags, and non-secret configuration diagnostics.

---

## Screenshots

All screenshots below are genuine captures from the live application ([`docs/screenshots/`](docs/screenshots/README.md)), demonstrating per-user isolation across the `demo` and `recruiter` assessment accounts.

### Demo User (`Data Analyst — Bangalore, India`)
| View | Screenshot |
| :--- | :--- |
| Overview Dashboard | ![Demo User Overview](docs/screenshots/demo_user/demo_user_overview.png) |
| New Market Research | ![Demo User Research](docs/screenshots/demo_user/demo_user_research.png) |
| Market Analytics | ![Demo User Analytics](docs/screenshots/demo_user/demo_user_analytics.png) |
| Reports & Downloads | ![Demo User Reports](docs/screenshots/demo_user/demo_user_reports.png) |
| Settings & Memory | ![Demo User Settings](docs/screenshots/demo_user/demo_user_settings.png) |

### Recruiter User (`Python Developer — London, UK`)
| View | Screenshot |
| :--- | :--- |
| Overview Dashboard | ![Recruiter User Overview](docs/screenshots/recruiter_user/recruiter_user_overview.png) |
| New Market Research | ![Recruiter User Research](docs/screenshots/recruiter_user/recruiter_user_research.png) |
| Market Analytics | ![Recruiter User Analytics](docs/screenshots/recruiter_user/recruiter_user_analytics.png) |
| Reports & Downloads | ![Recruiter User Reports](docs/screenshots/recruiter_user/recruiter_user_reports.png) |
| Settings & Memory | ![Recruiter User Settings](docs/screenshots/recruiter_user/recruiter_user_settings.png) |

## Live Deployment & Technical Write-Up
- **Live Application**: [https://joveo-talent-market-scout-icog.onrender.com](https://joveo-talent-market-scout-icog.onrender.com) *(Render free-tier Web Service may spin down after inactivity; free PostgreSQL has storage/retention limits)*
- **GitHub Repository**: [https://github.com/Iamgokul7/Joveo-Talent-Market-Scout](https://github.com/Iamgokul7/Joveo-Talent-Market-Scout)
- **One-Page Technical Write-Up**: [PDF](docs/technical_writeup.pdf) · [Markdown](docs/technical_writeup.md)
- **Assessment-Only Demo Credentials**: `demo` / `joveo-demo-2026` and `recruiter` / `joveo-recruiter-2026` *(for assessment demonstration only; override via `DEMO_USERS_JSON` in production)*

---

## Architecture Overview

```text
Browser (Bootstrap 5 + Chart.js)
   │  POST /api/scout/run, GET /api/scout/{thread_id}, POST /api/scout/{thread_id}/resume
   ▼
FastAPI Web Layer (app/api/)
   │  Non-blocking 202 responses; SessionManager runs graph.stream() in ThreadPoolExecutor
   ▼
LangGraph StateGraph + MemorySaver (app/agent/)
   ├── Google Gemini (gemini-3.5-flash-lite): ambiguity check, search plan, @tool selection, skill extraction, brief prose
   ├── Adzuna Jobs API (@tool search_adzuna_jobs): live job listings (in, us, gb, ca, au, ...)
   └── Deterministic Python Services (app/services/): deduplication, demand/salary/skills math, integrity clamping, exports
```

---

## LangGraph Workflow

```text
START
  ↓
intake_and_validate     (Pydantic HiringRequest validation & state initialization)
  ↓
detect_ambiguity        (Gemini structured AmbiguityAssessment)
  ↓
[Conditional Edge 1: route_after_ambiguity]
  ├── Ambiguous & not yet clarified ──► clarify_request (calls interrupt(); resumes via Command(resume=...))
  │                                            ↓
  └── Clear OR already clarified ────────► plan_search (structured SearchPlan + user preference overrides)
                                               ↓
                                          collect_jobs (Gemini bound with @tool search_adzuna_jobs + pagination + dedupe)
                                               ↓
                                      evaluate_sufficiency (checks len(unique_jobs) >= MIN_SUFFICIENT_POSTINGS)
                                               ↓
                           [Conditional Edge 2: route_after_sufficiency]
                             ├── Insufficient & retry_count < 2 ──► broaden_search (expands titles, window, location)
                             │                                             └──► collect_jobs
                             └── Sufficient OR retry_count >= 2
                                               ↓
                                         analyze_market (Python demand & salary math + batched skill extraction)
                                               ↓
                                         generate_brief (Pydantic MarketBrief + enforce_brief_data_integrity + JSON/MD)
                                               ↓
                                              END
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| Runtime | **Python 3.12.9** (local `.venv` virtual environment) |
| Agent & LLM | **LangGraph 1.1**, **LangChain Core 1.9**, **`langchain-google-genai` 4.0** (`gemini-3.5-flash-lite`) |
| Job Market Data | **Adzuna Jobs REST API** (`httpx` 0.29 client wrapped as a LangChain `@tool`) |
| Validation & Config | **Pydantic v2** (2.14), **`python-dotenv`** |
| Backend API | **FastAPI**, **Uvicorn**, **Jinja2** |
| Frontend UI | **HTML5**, **CSS3**, **Vanilla JavaScript (ES6)**, **Bootstrap 5.3** (CDN), **Chart.js 4.4** (CDN) |
| Testing | **`pytest` 8.4** (89 offline mocked unit/API/memory/auth tests + 2 opt-in `@pytest.mark.live` integration tests) |

---

## Project Directory Structure

```text
Joveo – AI Enablement Fellow - Assessment/
├── app/
│   ├── config.py                     # .env loader, validation, and configurable LLM provider factory
│   ├── agent/
│   │   ├── state.py                  # Documented 26-field ScoutState (TypedDict)
│   │   ├── schemas.py                # Pydantic models (HiringRequest, SearchPlan, MarketBrief, etc.)
│   │   ├── prompts.py                # Modular system & user prompt templates
│   │   ├── nodes.py                  # All 9 single-responsibility LangGraph node functions
│   │   ├── routing.py                # Conditional Edge 1 & Conditional Edge 2 functions
│   │   └── graph.py                  # StateGraph compiler with MemorySaver checkpointer
│   ├── tools/
│   │   └── jobs_api.py               # Adzuna HTTP client, normalization, and @tool definition
│   ├── services/
│   │   ├── job_service.py            # Multi-key deduplication & deterministic demand analysis
│   │   ├── salary_analysis.py        # Period/currency normalization & linear-interpolated percentiles
│   │   ├── skills_analysis.py        # Canonical skill aliases, per-job dedupe & 40-job batching
│   │   └── report_service.py         # Integrity clamping, fallback brief, JSON & Markdown exporters
│   ├── api/
│   │   ├── main.py                   # FastAPI app factory, CORS, static mount & error handlers
│   │   ├── sessions.py               # ThreadPoolExecutor SessionManager for non-blocking graph runs
│   │   ├── deps.py                   # Shared FastAPI lookup dependencies
│   │   ├── schemas.py                # ResumeRequest validation schema
│   │   └── routes/                   # health.py, scout.py, reports.py, pages.py
│   ├── templates/                    # base.html, overview.html, research.html, analytics.html, reports.html, settings.html
│   └── static/                       # css/app.css, js/{common,overview,research,analytics,reports,settings}.js
├── samples/
│   ├── clear_research/               # Live Sample 1: Data Analyst — Bangalore, India (JSON, MD, analysis)
│   ├── human_in_the_loop/            # Live Sample 2: Engineer — Texas -> Austin Backend Software Engineer
│   └── README.md                     # Provenance and walkthrough of both genuine live sample runs
├── reports/
│   └── phase_e/                      # Live Phase E validation artifacts
├── docs/
│   ├── technical_writeup.md          # One-page engineering architecture & failure-modes write-up
│   ├── demo_script.md                # 2.5–3 minute screen-recording walkthrough script
│   └── screenshots/                  # Directory for genuine UI screenshots
├── tests/                            # Comprehensive pytest suite (mocked unit/API + opt-in live tests)
├── .env.example                      # Safe configuration template (copy to .env)
├── .gitignore                        # Excludes .env, .venv/, caches, and confidential assessment PDF
├── pytest.ini                        # Deselects @pytest.mark.live by default to protect API quota
├── requirements.txt                  # Pinned compatible Python package ranges
└── README.md
```

---

## Prerequisites & Setup

### 1. Prerequisites
- **Windows PowerShell** (or macOS/Linux shell)
- **Python 3.12+** (developed and verified on **Python 3.12.9**)
- Free **Google Gemini API Key** and **Adzuna Developer API Credentials**

### 2. Python Virtual Environment & Dependency Installation

```powershell
cd "S:\Joveo – AI Enablement Fellow - Assessment"

# Create Python 3.12 virtual environment (Windows py launcher or standard python3.12)
py -3.12 -m venv .venv

# Install dependencies and verify package compatibility
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

### 3. Obtaining API Credentials
1. **Google Gemini API (`GEMINI_API_KEY`)**:
   - Visit https://aistudio.google.com/apikey and generate a free API key.
   - Default model: `gemini-3.5-flash-lite` (note: if an older `.env` specifies retired `gemini-2.5-flash`, `app/config.py` automatically remaps it to `gemini-3.5-flash-lite`).
2. **Adzuna Jobs API (`ADZUNA_APP_ID` & `ADZUNA_APP_KEY`)**:
   - Register for a free developer key at https://developer.adzuna.com/ and open **Applications** to copy your Application ID and Application Key.

### 4. Environment Variable Configuration (`.env`)

```powershell
Copy-Item .env.example .env
```

Edit `.env` and populate your credentials:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `gemini` | Active LLM provider (`gemini` supported out of the box; hooks prepared for `openai` / `anthropic`) |
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini chat model supporting structured outputs and tool calling |
| `LLM_TEMPERATURE` | `0.1` | Low sampling temperature for consistent structured extraction |
| `ADZUNA_APP_ID` | *(required)* | Adzuna Application ID |
| `ADZUNA_APP_KEY` | *(required)* | Adzuna Application Key |
| `ADZUNA_BASE_URL` | `https://api.adzuna.com/v1/api/jobs` | Base Adzuna REST endpoint |
| `ADZUNA_TIMEOUT_SECONDS` | `15` | Per-request HTTP timeout in seconds |
| `APP_HOST` / `APP_PORT` | `127.0.0.1` / `8000` | Local bind host and port |
| `MIN_SUFFICIENT_POSTINGS` | `10` | Minimum unique postings required before skipping search broadening |
| `MAX_BROADEN_RETRIES` | `2` | Maximum search broadening retries (hard-capped at `2`) |
| `SKILLS_BATCH_SIZE` | `40` | Postings sent per LLM skill-extraction batch |
| `DATABASE_URL` | *(optional)* | PostgreSQL connection string for `PostgresSaver` + `PostgresStore` (defaults to in-memory locally) |
| `AUTH_ENABLED` | `true` | Enable/disable login & CSRF protection |
| `AUTH_SECRET_KEY` | *(required in prod)* | Secret key for signing `HttpOnly` session cookies |
| `COOKIE_SECURE` | `false` | Set `true` behind HTTPS in production (e.g., Render) |
| `DEMO_USERS_JSON` | *(optional)* | JSON map of `{"username": "password"}` accounts |
| `CORS_ALLOW_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated allowed browser origins |

---

## Launching the Application

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

- **Web Dashboard:** http://127.0.0.1:8000
- **Interactive OpenAPI Docs:** http://127.0.0.1:8000/docs

---

## API Endpoints

### HTML Dashboard Routes
- `GET /` — Overview dashboard
- `GET /research` — New Market Research form, live progress & clarification UI
- `GET /analytics` — Interactive Chart.js demand, compensation & skills charts
- `GET /reports` — Structured Market Brief viewer & file downloads
- `GET /settings` — Read-only non-secret configuration diagnostics

### REST JSON & Download Endpoints

| Method | Endpoint | Status | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/api/health` | `200` | Health probe (`{"status": "healthy", "application": "Joveo Talent Market Scout Agent"}`) |
| `GET` | `/api/settings` | `200` | Non-secret configuration summary (reports API keys strictly as `true`/`false` booleans) |
| `POST` | `/api/scout/run` | `202` | Validate `HiringRequest`, create UUID `thread_id`, and start background LangGraph run |
| `GET` | `/api/scout` | `200` | List research sessions executed during the current server process |
| `GET` | `/api/scout/{thread_id}` | `200` | Poll workflow status, completed nodes, search progress, warnings, or clarification prompt |
| `POST` | `/api/scout/{thread_id}/resume` | `202` | Submit `{"answers": ...}` to resume an interrupted session via `Command(resume=...)` |
| `GET` | `/api/reports/{thread_id}` | `200` | Retrieve validated `MarketBrief` JSON alongside Python-computed `analysis` |
| `GET` | `/api/reports/{thread_id}/json` | `200` | Download `.json` brief (`Content-Disposition: attachment`) |
| `GET` | `/api/reports/{thread_id}/markdown` | `200` | Download `.md` brief (`Content-Disposition: attachment`) |

---

## Testing (Offline Mocked Suite vs. Opt-In Live Suite)

```powershell
# 1. Run all 89 offline unit, API, memory & auth tests (uses mocks — consumes ZERO API quota)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run opt-in live Gemini + Adzuna integration tests (requires valid .env keys)
.\.venv\Scripts\python.exe -m pytest -v -m live
```

`pytest.ini` configures `addopts = -m "not live"`, ensuring routine test runs never spend external API quota or fail offline.

---

## Sample Workflows & Documentation

- **[`samples/clear_research/`](samples/clear_research/)** — Genuine live run for **`Data Analyst — Bangalore, India`** (`INR`), proceeding straight through without clarification (`50` collected $\rightarrow$ `49` unique postings across `44` employers).
- **[`samples/human_in_the_loop/`](samples/human_in_the_loop/)** — Genuine live run for **`Engineer — Texas`** (`USD`), triggering `interrupt()`, capturing Gemini's clarifying questions and user answers (`Backend Software Engineer` in `Austin, Texas`), and resuming on the same `thread_id`.
- **[`samples/README.md`](samples/README.md)** — Detailed guide to both sample runs.
- **[`docs/technical_writeup.md`](docs/technical_writeup.md)** — One-page technical architecture, HITL mechanics, failure modes, and roadmap.
- **[`docs/demo_script.md`](docs/demo_script.md)** — Concise 2.5–3 minute demonstration script with timestamps.

---

## Security Considerations

- **Zero Hardcoded Secrets**: Credentials are loaded exclusively via `python-dotenv` from `.env`, which is excluded in `.gitignore`.
- **Outbound Log Redaction**: Because Adzuna passes `app_id` and `app_key` as URL query parameters, `httpx` and `httpcore` loggers are explicitly set to `WARNING` so query-string credentials are never written to application logs.
- **Browser Isolation & XSS Prevention**: `/api/settings` exposes only boolean flags (`llm_key_configured`, `adzuna_configured`), all dynamic DOM text is HTML-escaped in `common.js`, HTTP `500` responses hide internal tracebacks, and CORS restricts origins to `CORS_ALLOW_ORIGINS`.

---

## Known Limitations & Future Improvements

### Known Limitations
1. **In-Memory Session Persistence (`MemorySaver`)**: Checkpoints and session records live in server process RAM and reset whenever Uvicorn restarts; multi-worker deployments do not share memory.
2. **Local Single-User Scope**: No authentication or per-user quota limiting is built in; host locally rather than exposing publicly without an auth gateway.
3. **Adzuna Snippet & Pay-Disclosure Constraints**: Adzuna returns ~500-character job description snippets rather than full JDs (so skill percentages reflect snippet mentions), and non-pay-transparency markets often have low salary disclosure rates (explicitly flagged in `data_limitations`).
4. **Static Reference Currency Table**: Cross-currency normalization uses documented static reference rates (`DEFAULT_REFERENCE_RATES_PER_USD`) rather than a live FX feed, and always adds a disclosure note when triggered.

### Future Improvements
- Persist threads and cross-session client preferences with `PostgresSaver` / `SqliteSaver` and LangGraph `Store`.
- Fan out >200-posting skill batches in parallel using LangGraph's `Send` API.
- Add an optional second human-in-the-loop approval pause on `SearchPlan` before executing API calls.
- Aggregate multiple public job sources and live FX feeds behind authenticated user accounts.
