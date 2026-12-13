# Dashboard Screenshot Checklist (`docs/screenshots/`)

Use this checklist to capture genuine browser screenshots from a live local run (`http://127.0.0.1:8000`). No synthetic or mocked images are committed here because Chrome remote debugging (`chrome://inspect/#remote-debugging`) was not active on the host during automated validation.

## How to Capture Screenshots Locally

```powershell
cd "S:\Joveo – AI Enablement Fellow - Assessment"
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --reload
```

Open `http://127.0.0.1:8000` in Chrome or Edge (desktop width `1440×900`, zero DevTools console errors) and save each view below into `docs/screenshots/`:

- [ ] **1. Overview Dashboard (`01_overview_dashboard.png`)** — Open `/` after at least one completed run to show the top KPI summary cards (*Jobs analyzed*, *Unique employers*, *Median annual salary*, *Top skills*) and the *Recent research sessions* table (or capture `01a_overview_empty.png` first to show the clean initial empty state).
- [ ] **2. New Research Form (`02_new_research_form.png`)** — Open `/research` showing the hiring request form fields (*Target job title*, *Target location*, *Country*, *Report currency*, *Target job postings*, *Maximum job age*, *Experience*, *Employment*, *Work mode*, *Additional requirements*) and client-side input validation hints.
- [ ] **3. Research Progress (`03_research_progress.png`)** — Submit *"Data Analyst"* in *"Bangalore"* (`India`, `INR`) on `/research` and capture the live LangGraph stage checklist (`Validating Request` → `Understanding Search Intent` → `Planning Search` → `Collecting Job Postings` → `Evaluating Search Results` → `Analyzing Market` → `Generating Market Brief`) and session badge while running or upon completion.
- [ ] **4. Human-in-the-Loop Clarification (`04_hitl_clarification.png`)** — Submit *"Engineer"* in *"Texas"* (`USD`) on `/research` and capture the yellow clarification card (`awaiting clarification`) displaying Gemini's 1–3 targeted clarifying questions and answer inputs before clicking *Submit answers & continue*.
- [ ] **5. Analytics Dashboard (`05_analytics_dashboard.png`)** — Open `/analytics` for a completed session showing the Chart.js visualizations (*Top hiring companies*, *Posting recency*, *Employment type*, *Geographic distribution*, *Salary percentiles* bar chart or honest no-disclosed-pay warning, and *Technical / Professional skills* horizontal bar charts).
- [ ] **6. Market Report (`06_market_report.png`)** — Open `/reports` showing the rendered `MarketBrief` with Hiring Outlook badge, confidence tags (`High` / `Medium` / `Low`), explicit `VERIFIED · computed from postings` vs. `AI-GENERATED` section badges, data limitations, and research provenance table.
- [ ] **7. JSON and Markdown Downloads (`07_report_downloads.png`)** — Capture the top-right *Download JSON* and *Download Markdown* action buttons on `/reports` alongside the browser download tray confirming `talent_market_brief_<id>.json` and `talent_market_brief_<id>.md`.
- [ ] **8. Settings Page (`08_settings_page.png`)** — Open `/settings` showing the read-only configuration status table (`LLM provider`, `LLM model`, green `Configured` boolean badges for `LLM API key` and `Adzuna credentials` with **zero raw keys exposed**, timeout, batch size, and in-memory `MemorySaver` notice).
