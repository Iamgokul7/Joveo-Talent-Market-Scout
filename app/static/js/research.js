/* New Market Research page: submit, poll real backend status, clarify, show results. */
(function () {
  "use strict";
  const { api, esc, showAlert, fmtNumber, fmtMoney } = App;

  const STAGES = [
    { node: "intake_and_validate", label: "Validating Request" },
    { node: "detect_ambiguity", label: "Understanding Search Intent" },
    { node: "clarify_request", label: "Clarification", optional: "Not needed — request was clear" },
    { node: "plan_search", label: "Planning Search" },
    { node: "collect_jobs", label: "Collecting Job Postings" },
    { node: "evaluate_sufficiency", label: "Evaluating Search Results" },
    { node: "broaden_search", label: "Broadening Search", optional: "Not needed — enough postings found" },
    { node: "analyze_market", label: "Analyzing Market (Demand, Compensation, Skills)" },
    { node: "generate_brief", label: "Generating Market Brief" },
  ];
  const COUNTRY_CURRENCY = { us: "USD", in: "INR", gb: "GBP", ca: "CAD", au: "AUD", sg: "SGD", nz: "NZD", pl: "PLN", br: "BRL", za: "ZAR", de: "EUR", fr: "EUR", nl: "EUR", at: "EUR", it: "EUR", es: "EUR", ch: "EUR" };

  const $ = (id) => document.getElementById(id);
  const form = $("researchForm");
  let threadId = null;
  let pollTimer = null;
  let pollCount = 0;
  let submitting = false;

  // Suggest a matching currency when a country is picked (user can still change it).
  $("country").addEventListener("change", (e) => {
    const cur = COUNTRY_CURRENCY[e.target.value];
    if (cur) $("currency").value = cur;
  });

  function setSubmitting(isBusy) {
    submitting = isBusy;
    $("submitBtn").disabled = isBusy;
    $("submitSpinner").hidden = !isBusy;
    $("submitLabel").textContent = isBusy ? "Research in progress…" : "Start research";
  }

  function buildPayload() {
    const payload = {
      role: $("role").value.trim(),
      location: $("location").value.trim(),
      currency: $("currency").value,
      target_postings_count: parseInt($("targetPostings").value, 10),
      max_days_old: parseInt($("maxDaysOld").value, 10),
    };
    const optional = {
      country_code: $("country").value,
      experience_level: $("experience").value,
      employment_type: $("employmentType").value,
      work_arrangement: $("workArrangement").value,
      additional_requirements: $("notes").value.trim(),
    };
    Object.entries(optional).forEach(([k, v]) => { if (v) payload[k] = v; });
    return payload;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitting) return; // prevents duplicate submissions
    form.classList.add("was-validated");
    const target = parseInt($("targetPostings").value, 10);
    const validTarget = target >= 5 && target <= 250;
    $("targetPostings").setCustomValidity(validTarget ? "" : "invalid");
    if (!form.checkValidity() || $("role").value.trim().length < 2) return;

    $("formAlert").innerHTML = "";
    setSubmitting(true);
    try {
      const started = await api("POST", "/api/scout/run", buildPayload());
      threadId = started.thread_id;
      App.setLastThread(threadId);
      App.showSessionChip(threadId);
      $("emptyPanel").hidden = true;
      $("progressPanel").hidden = false;
      $("resultCard").hidden = true;
      $("errorBox").innerHTML = "";
      pollCount = 0;
      poll();
    } catch (err) {
      showAlert($("formAlert"), "danger", err.message);
      setSubmitting(false);
    }
  });

  function schedulePoll() {
    pollCount += 1;
    // Poll every 1.5s at first, then back off to 3s to avoid excessive requests.
    pollTimer = setTimeout(poll, pollCount < 20 ? 1500 : 3000);
  }

  async function poll() {
    clearTimeout(pollTimer);
    try {
      const status = await api("GET", `/api/scout/${threadId}`);
      render(status);
      if (status.status === "running") schedulePoll();
      else if (status.status === "awaiting_clarification") setSubmitting(true); // wait for the user
      else finish(status);
    } catch (err) {
      showAlert($("errorBox"), "danger", err.message);
      if (err.status === 0 || err.status >= 500) schedulePoll(); // transient problem: keep trying
      else setSubmitting(false);
    }
  }

  function stageState(stage, status) {
    const done = status.completed_stages.includes(stage.node);
    if (status.status === "failed" && status.failed_stage === stage.node) return "failed";
    if (stage.node === "clarify_request" && status.status === "awaiting_clarification") return "waiting";
    if (status.status === "running" && status.current_stage === stage.node) return "active";
    if (done) return "done";
    if (stage.optional && status.status === "completed") return "skipped";
    return "pending";
  }

  function render(status) {
    const badge = $("statusBadge");
    badge.textContent = status.status.replace("_", " ");
    badge.className = "badge " + ({ running: "text-bg-primary", awaiting_clarification: "text-bg-warning", completed: "text-bg-success", failed: "text-bg-danger" }[status.status] || "text-bg-secondary");

    const retried = status.progress.retry_count > 0;
    $("stageList").innerHTML = STAGES
      .filter((s) => s.node !== "broaden_search" || retried || status.completed_stages.includes("broaden_search") || status.status !== "completed")
      .map((stage) => {
        const state = stageState(stage, status);
        const mark = { done: "✓", failed: "!", waiting: "?", skipped: "–" }[state] || "";
        const text = state === "skipped" ? `${stage.label} <span class="text-muted small">(${esc(stage.optional)})</span>` : esc(stage.label);
        return `<li class="${state}"><span class="stage-dot">${mark}</span><span>${text}</span></li>`;
      }).join("");

    const p = status.progress;
    const bits = [];
    if (p.search_attempts) bits.push(`Search attempts: ${p.search_attempts}`);
    if (p.retry_count) bits.push(`Broadening retries: ${p.retry_count} of 2`);
    if (p.raw_postings || p.unique_postings) bits.push(`Postings collected: ${p.raw_postings} · unique: ${p.unique_postings}`);
    $("progressMeta").textContent = bits.join("  |  ");

    renderClarification(status);
    renderWarnings(status);
    if (status.status === "failed") showAlert($("errorBox"), "danger", status.error || "The research run failed.");
  }

  function renderClarification(status) {
    const card = $("clarifyCard");
    if (status.status !== "awaiting_clarification" || !status.clarification) { card.hidden = true; return; }
    if (!card.hidden) return; // already showing; don't wipe what the user is typing
    const c = status.clarification;
    $("clarifyReasons").textContent = (c.ambiguity_reasons || []).join(" ");
    $("clarifyFields").innerHTML = (c.questions || []).map((q, i) => `
      <div class="mb-3">
        <label class="form-label" for="answer${i}">${esc(q)}</label>
        <input type="text" class="form-control clarify-answer" id="answer${i}" data-question="${esc(q)}" maxlength="500">
      </div>`).join("");
    $("clarifyAlert").innerHTML = "";
    card.hidden = false;
  }

  $("clarifyForm").addEventListener("submit", async (event) => {
    event.preventDefault();
    const answers = {};
    document.querySelectorAll(".clarify-answer").forEach((el) => { answers[el.dataset.question] = el.value.trim(); });
    if (!Object.values(answers).some((v) => v.length >= 2)) {
      showAlert($("clarifyAlert"), "warning", "Please answer at least one question so the search can be narrowed.");
      return;
    }
    $("clarifyBtn").disabled = true;
    try {
      await api("POST", `/api/scout/${threadId}/resume`, { answers }); // same thread_id
      $("clarifyCard").hidden = true;
      pollCount = 0;
      poll();
    } catch (err) {
      showAlert($("clarifyAlert"), "danger", err.message);
    } finally {
      $("clarifyBtn").disabled = false;
    }
  });

  function renderWarnings(status) {
    const w = status.warnings;
    const messages = [
      ...w.data_limitations.map((m) => ["warning", m]),
      ...w.collection.map((m) => ["warning", m]),
      ...w.analysis_errors.map((m) => ["warning", m]),
    ];
    $("warningsBox").innerHTML = messages.length
      ? `<div class="alert alert-warning py-2"><strong>Warnings</strong><ul class="mb-0 small">${[...new Set(messages.map((m) => m[1]))].map((m) => `<li>${esc(m)}</li>`).join("")}</ul></div>`
      : "";
  }

  async function finish(status) {
    setSubmitting(false);
    if (status.status !== "completed") return;
    try {
      const report = await api("GET", `/api/reports/${threadId}`);
      const notes = report.brief.run_notes;
      const comp = report.brief.compensation_insights;
      const stat = (label, value) => `<div class="col-6 col-md-3"><div class="stat-label">${label}</div><div class="h5 mb-0">${value}</div></div>`;
      $("resultStats").innerHTML =
        stat("Unique postings", fmtNumber(notes.unique_postings)) +
        stat("Employers", fmtNumber(notes.unique_employers)) +
        stat("Median salary", comp.median_salary == null ? "Not disclosed" : fmtMoney(comp.median_salary, comp.currency)) +
        stat("Hiring outlook", esc(report.brief.hiring_outlook));
      $("resultSummary").textContent = report.brief.market_summary;
      $("resultActions").innerHTML = `
        <a class="btn btn-primary" href="/reports?thread_id=${threadId}">View market brief</a>
        <a class="btn btn-outline-primary" href="/analytics?thread_id=${threadId}">View analytics</a>
        <a class="btn btn-outline-secondary" href="/api/reports/${threadId}/json">Download JSON</a>
        <a class="btn btn-outline-secondary" href="/api/reports/${threadId}/markdown">Download Markdown</a>`;
      $("resultCard").hidden = false;
    } catch (err) {
      showAlert($("errorBox"), "danger", err.message);
    }
  }
})();
