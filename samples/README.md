# Genuine Live Sample Runs (`samples/`)

Both sample packages in this folder were produced from **real external API executions** using the live **LangGraph `StateGraph`**, **Google Gemini (`gemini-3.5-flash-lite`)**, and the **Adzuna Jobs API** (`in` and `us` endpoints). Zero postings, company names, salaries, or skill frequencies were fabricated. Raw job-description text and API credentials are omitted from the saved artifacts.

---

## 1. Clear Research Workflow — [`clear_research/`](clear_research/)

- **Input Request:** `role="Data Analyst"`, `location="Bangalore"`, `country_code="in"`, `currency="INR"`, `max_days_old=30`
- **Graph Path:** `intake_and_validate` → `detect_ambiguity` (`is_clear=True`, **skipped `clarify_request`**) → `plan_search` → `collect_jobs` (`search_adzuna_jobs` `@tool`) → `evaluate_sufficiency` (`49 >= 10`, **0 retries needed**) → `analyze_market` (2 skill batches: `40 + 9`) → `generate_brief` → `END`
- **Key Verified Metrics:**
  - **Postings:** `50` raw postings collected → **`49` unique postings** (`1` duplicate removed) across **`44` unique named employers** (led by Eurofins GSC IT DC, Smiths Detection, Euromonitor, HyrHub).
  - **Compensation (`INR`, annualized):** `6` of `49` postings (`12.2%`) disclosed employer pay (Adzuna predicted estimates excluded). Observed range: **`INR 600,000` – `INR 2,000,000`**, **Median `INR 1,275,000`**, Middle 50% **`INR 1,100,000 - INR 1,562,500 per year`**, accompanied by an automatic low-disclosure caveat.
  - **Hiring Outlook:** `Competitive`
- **Files:**
  - [`clear_research/market_brief.json`](clear_research/market_brief.json) — Pydantic-validated `MarketBrief` JSON export.
  - [`clear_research/market_brief.md`](clear_research/market_brief.md) — CSM-ready Markdown brief.
  - [`clear_research/analysis_summary.json`](clear_research/analysis_summary.json) — Underlying deterministic Python demand, salary, and skills statistics.

---

## 2. Human-in-the-Loop Clarification Workflow — [`human_in_the_loop/`](human_in_the_loop/)

- **Initial Ambiguous Request:** `role="Engineer"`, `location="Texas"`, `currency="USD"`, `max_days_old=30`
- **HITL Pause & Same-Thread Resumption (`thread_id="22d2e7a5-71f5-491b-9c6c-c26bb4a1a9f3"`):**
  1. `detect_ambiguity` flagged `"Engineer"` (missing engineering discipline) and `"Texas"` (state-wide vs. specific metro/remote) as `is_clear=False`.
  2. `clarify_request` called LangGraph `interrupt()`, checkpointing `ScoutState` in `MemorySaver` and returning two clarifying questions:
     - *"What specific engineering discipline are you hiring for (e.g., Software, Civil, Mechanical, Electrical)?"*
     - *"Do you have a specific city or metro area in Texas in mind, or are you looking for remote candidates across the state?"*
  3. Execution resumed on the **exact same `thread_id`** via `Command(resume=...)` with:
     - `"Backend Software Engineer (Python, REST APIs, cloud services)"`
     - `"Austin, Texas (hybrid or remote within Austin metro)"`
  4. `plan_search` narrowed the query to `primary_title="Backend Software Engineer"`, `target_location="Austin, Texas"`, `country_code="us"` without re-running `intake_and_validate` or `detect_ambiguity`.
- **Key Verified Metrics:**
  - **Postings:** **`18` unique postings** across **`13` unique named employers** (Charles Schwab, Coinbase, Trend Micro, Fathom Management LLC, Oracle, Self Financial, Base Power Company, PayPal, etc.).
  - **Compensation (`USD`, annualized):** `6` of `18` postings (`33.3%`) disclosed employer pay. Observed range: **`USD 110,000` – `USD 225,100`**, **Median `USD 170,425`**, Middle 50% **`USD 128,125 - USD 178,338 per year`**.
  - **Hiring Outlook:** `Competitive`
- **Files:**
  - [`human_in_the_loop/clarification_exchange.json`](human_in_the_loop/clarification_exchange.json) — Exact `thread_id`, ambiguity reasons, questions asked during `interrupt()`, human answers passed to `Command(resume=...)`, and resulting `SearchPlan`.
  - [`human_in_the_loop/market_brief.json`](human_in_the_loop/market_brief.json) — Pydantic-validated `MarketBrief` JSON export.
  - [`human_in_the_loop/market_brief.md`](human_in_the_loop/market_brief.md) — CSM-ready Markdown brief.
  - [`human_in_the_loop/analysis_summary.json`](human_in_the_loop/analysis_summary.json) — Underlying deterministic Python demand, salary, and skills statistics.
