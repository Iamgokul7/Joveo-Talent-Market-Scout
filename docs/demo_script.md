# Joveo Talent Market Scout Agent — Demo Walkthrough Script (2.5–3 Minutes)

**Target Duration:** ~2 minutes 45 seconds  
**Tone:** Clear, practical walkthrough spoken as a Computer Science fresher explaining your own engineering decisions while sharing your screen.

---

### [0:00 – 0:25] 1. Introduction & Problem Statement
*(On screen: Dashboard **Overview** page at `http://127.0.0.1:8000`)*

> "Hi, I’m presenting the **Joveo Talent Market Scout Agent**. When a Joveo Customer Success Manager prepares a new recruitment campaign, clients usually ask how many competing jobs are live, what pay is competitive, which skills should lead the job description, and how hard the role will be to fill. Answering that manually takes hours and is rarely backed by traceable data.  
> I built this human-in-the-loop AI agent with **LangGraph, LangChain, Gemini, FastAPI, and the Adzuna Jobs API** to turn a hiring request into an evidence-backed market brief."

---

### [0:25 – 0:45] 2. Overview & Clear Hiring Request Submission
*(On screen: Point briefly to the **Overview** KPI cards and recent sessions table, then click **New Market Research** in the left sidebar)*

> "From the Overview dashboard, we can jump into **New Market Research**. Let’s start with a clear request: **Data Analyst** in **Bangalore**, country **India**, which automatically selects **INR**, targeting postings from the last **30 days**.  
> When I click **Start research**, FastAPI returns HTTP `202` with a unique `thread_id` and runs our 9-node LangGraph `StateGraph` in a background worker thread while the UI polls real stage updates."

---

### [0:45 – 1:15] 3. Live LangGraph Execution & Tool Calling
*(On screen: Progress checklist ticking off stages on `/research`)*

> "Notice each step only ticks off after the backend confirms that graph node finished. Because `'Data Analyst, Bangalore'` is already specific, our first conditional edge skips the clarification pause and moves straight into `plan_search` and `collect_jobs`.  
> In `collect_jobs`, the Adzuna API is exposed as a LangChain `@tool` bound to Gemini with `bind_tools`, so the model selects the search arguments. Python then strips Adzuna’s predicted salary estimates, removes duplicates across job ID, URL, and title-company-location, and checks our second conditional edge—which can broaden titles and location up to two retries if results are thin."

---

### [1:15 – 1:45] 4. Market Analytics & Structured Market Brief
*(On screen: Click **View analytics** `/analytics`, scroll through Demand, Salary, and Skills Chart.js charts, then open **View market brief** `/reports` and click **Download JSON** / **Download Markdown**)*

> "On **Market Analytics**, Chart.js renders live statistics computed entirely in Python: 49 unique Bangalore postings across 44 employers, annualized INR salary percentiles across the postings that actually disclosed pay—with an explicit low-disclosure warning rather than guessed numbers—and canonicalized technical and professional skills counted at most once per posting in batches of 40 so over 200 postings never overflow context.  
> On the **Reports** page, we clearly tag Python-verified statistics separately from AI-written narrative, calibrate confidence tags to actual sample support, and let the CSM download the validated `MarketBrief` directly as **JSON** or **Markdown**."

---

### [1:45 – 2:20] 5. Human-in-the-Loop Clarification (`interrupt()` & `Command(resume=...)`)
*(On screen: Switch to `/research`, submit Role=`Engineer`, Location=`Texas`, show the yellow clarification card, enter `Backend Software Engineer` and `Austin, Texas`, and submit)*

> "Now let’s test an ambiguous request: **Engineer** in **Texas**. Gemini detects that both the discipline and state-wide scope are ambiguous, so the graph enters `clarify_request` and calls LangGraph’s native `interrupt()`.  
> Execution pauses mid-graph, `MemorySaver` checkpoints the state under this `thread_id`, and the UI renders Gemini’s clarifying questions. When I enter **Backend Software Engineer** and **Austin, Texas** and submit, the backend calls `Command(resume=...)` on the **exact same `thread_id`**. It resumes directly from `clarify_request` without restarting earlier nodes, sets a `clarification_completed` guard so it can never loop infinitely, and finishes the Austin market brief."

---

### [2:20 – 2:45] 6. Key Engineering Decisions & Wrap-Up
*(On screen: Quick view of `app/agent/graph.py` and `tests/` in editor or **Settings** page)*

> "The core design decision I want to highlight is **strict separation of responsibilities**: Gemini handles ambiguity detection, tool selection, skill extraction, and recommendations, while deterministic Python handles every count, currency/period conversion, percentile, and post-LLM integrity clamp—so no statistic in the final brief can ever be hallucinated.  
> Everything is backed by 85 offline mocked `pytest` tests plus opt-in live API tests, with all credentials isolated in `.env`. Thank you!"
