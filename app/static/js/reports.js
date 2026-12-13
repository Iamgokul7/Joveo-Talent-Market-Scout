/* Reports page: renders the stored MarketBrief, separating verified numbers from AI text. */
(function () {
  "use strict";
  const { api, esc, fmtNumber, fmtMoney, showAlert } = App;
  const $ = (id) => document.getElementById(id);

  const OUTLOOK_CLASS = { "Favourable": "success", "Competitive": "warning", "Hard to fill": "danger" };
  const CONF_CLASS = { High: "success", Medium: "warning", Low: "secondary" };
  const VERIFIED = `<span class="verified-tag">VERIFIED · computed from postings</span>`;
  const AI = `<span class="ai-tag">AI-GENERATED</span>`;

  const skillTable = (items) => items.length
    ? `<table class="table table-sm mb-0"><thead><tr><th>Skill</th><th class="text-end">Postings</th><th class="text-end">% of postings</th></tr></thead><tbody>
       ${items.map((s) => `<tr><td>${esc(s.skill)}</td><td class="text-end">${s.postings_count}</td><td class="text-end">${s.percentage_of_postings}%</td></tr>`).join("")}</tbody></table>`
    : `<p class="text-muted small mb-0">None extracted.</p>`;

  const list = (items) => items.length ? `<ul class="mb-0">${items.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : `<p class="text-muted small mb-0">None.</p>`;
  const section = (title, tag, body) => `<div class="card mb-3"><div class="card-header">${title}${tag || ""}</div><div class="card-body">${body}</div></div>`;

  function render(report) {
    const b = report.brief;
    const n = b.run_notes;
    const c = b.compensation_insights;
    const demand = report.analysis.demand;
    const plan = n.search_plan || {};
    const rec = b.recommendations;

    let html = `
      <div class="card mb-3"><div class="card-body d-flex flex-wrap justify-content-between align-items-center gap-3">
        <div><div class="stat-label">Research overview</div>
          <h2 class="h5 mb-1">${esc(plan.primary_title || n.original_request.role)} · ${esc(plan.target_location || n.original_request.location)}</h2>
          <div class="small text-muted">${fmtNumber(n.unique_postings)} unique postings · ${fmtNumber(n.unique_employers)} employers · ${n.search_attempts} search attempt(s)</div></div>
        <div class="text-end"><div class="stat-label">Hiring outlook</div>
          <span class="badge fs-6 text-bg-${OUTLOOK_CLASS[b.hiring_outlook] || "secondary"}">${esc(b.hiring_outlook)}</span>
          <div class="small text-muted mt-1" style="max-width:340px">${esc(b.hiring_outlook_explanation)}</div></div>
      </div></div>`;

    html += section("Market summary", AI, `<p class="mb-0">${esc(b.market_summary)}</p>`);

    html += section("Key market insights", AI + `<span class="text-muted small ms-2">counts &amp; confidence are clamped to verified data</span>`,
      b.market_insights.map((i) => `<div class="insight">
        <div class="d-flex justify-content-between gap-2"><strong>${esc(i.finding)}</strong>
          <span class="badge text-bg-${CONF_CLASS[i.confidence_level]}">${esc(i.confidence_level)} confidence</span></div>
        <div class="small mt-1">${esc(i.supporting_evidence)}</div>
        <div class="small text-muted mt-1">Backed by ${i.postings_count} posting(s). ${esc(i.confidence_explanation)}</div></div>`).join(""));

    const emps = (demand.top_employers || []).slice(0, 8);
    const rcy = demand.recency || {};
    html += section("Demand", VERIFIED,
      `<p class="mb-2">${fmtNumber(demand.total_postings)} unique postings from ${fmtNumber(demand.unique_employers)} named employers. Recency: ${rcy.last_7_days || 0} in the last 7 days, ${rcy.last_30_days || 0} in the last 30 days, ${rcy.unknown_date || 0} without a date.</p>` +
      (emps.length ? `<table class="table table-sm mb-0"><thead><tr><th>Employer</th><th class="text-end">Postings</th><th class="text-end">Share</th></tr></thead><tbody>
        ${emps.map((e) => `<tr><td>${esc(e.company)}</td><td class="text-end">${e.postings_count}</td><td class="text-end">${e.share_percentage}%</td></tr>`).join("")}</tbody></table>` : ""));

    let comp = `<p class="small text-muted">Annualized, in ${esc(c.currency)}. Predicted salaries excluded; missing salaries are not estimated.</p>
      <p class="mb-2"><strong>Disclosure:</strong> ${c.disclosure_percentage}% (${c.disclosed_postings_count} of ${c.total_postings_count} postings)</p>`;
    comp += c.median_salary == null
      ? `<div class="alert alert-warning mb-0 py-2">No salary data was disclosed, so no pay statistics are reported.</div>`
      : `<table class="table table-sm mb-2"><tbody>
          <tr><th>Minimum</th><td>${fmtMoney(c.min_salary, c.currency)}</td><th>25th percentile</th><td>${fmtMoney(c.p25_salary, c.currency)}</td></tr>
          <tr><th>Median</th><td>${fmtMoney(c.median_salary, c.currency)}</td><th>75th percentile</th><td>${fmtMoney(c.p75_salary, c.currency)}</td></tr>
          <tr><th>Maximum</th><td>${fmtMoney(c.max_salary, c.currency)}</td><th>Middle 50%</th><td>${esc(c.middle_50_range)}</td></tr></tbody></table>`;
    if (c.normalization_notes.length) comp += `<ul class="small text-muted mb-0">${c.normalization_notes.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
    html += section("Compensation", VERIFIED, comp);

    html += `<div class="row g-3 mb-3">
      <div class="col-lg-6">${section("Technical skills", VERIFIED, skillTable(b.skills_insights.top_technical_skills))}</div>
      <div class="col-lg-6">${section("Professional skills", VERIFIED, skillTable(b.skills_insights.top_professional_skills))}</div></div>`;

    html += section("Recommendations", AI + `<span class="text-muted small ms-2">strategic advice, not observed data</span>`,
      `<dl class="row mb-2"><dt class="col-sm-4">Recommended title</dt><dd class="col-sm-8">${esc(rec.recommended_job_title)}</dd>
        <dt class="col-sm-4">Suggested salary band</dt><dd class="col-sm-8">${esc(rec.suggested_salary_band)}</dd>
        <dt class="col-sm-4">Lead the JD with</dt><dd class="col-sm-8">${esc(rec.priority_skills.join(", ") || "N/A")}</dd></dl>
       ${list(rec.hiring_recommendations)}
       <p class="small text-muted mt-3 mb-0">${esc(rec.data_vs_recommendation_note)}</p>`);

    const limits = [...n.data_limitations, ...n.collection_warnings];
    html += section("Data limitations &amp; warnings", "", limits.length ? list(limits) : `<p class="text-muted small mb-0">No limitations were recorded.</p>`);

    const queries = n.search_queries_executed || [];
    html += section("Research provenance", VERIFIED,
      `<p class="small mb-2"><strong>Request:</strong> ${esc(n.original_request.role)} in ${esc(n.original_request.location)} (currency ${esc(n.original_request.currency || "USD")})</p>
       <p class="small mb-2"><strong>Collected:</strong> ${n.postings_collected} raw → ${n.unique_postings} unique postings · retries used: ${n.retries_used}</p>
       ${n.clarifying_questions_asked.length ? `<p class="small mb-2"><strong>Clarifying questions:</strong> ${esc(n.clarifying_questions_asked.join(" | "))}<br><strong>Answers:</strong> ${esc(typeof n.clarification_answers_provided === "string" ? n.clarification_answers_provided : Object.values(n.clarification_answers_provided || {}).join(" | "))}</p>` : ""}
       ${queries.length ? `<table class="table table-sm"><thead><tr><th>Attempt</th><th>Query</th><th>Location</th><th>Page</th><th class="text-end">Returned</th><th>Status</th></tr></thead><tbody>
         ${queries.map((q) => `<tr><td>${q.attempt}</td><td>${esc(q.what)}</td><td>${esc(q.where || q.country)}</td><td>${q.page || 1}</td><td class="text-end">${q.returned_count}</td><td>${esc(q.status)}</td></tr>`).join("")}</tbody></table>` : ""}
       ${n.assumptions.length ? `<div class="small"><strong>Assumptions</strong>${list(n.assumptions)}</div>` : ""}`);

    $("briefBody").innerHTML = html;
  }

  async function show(threadId) {
    try {
      const report = await api("GET", `/api/reports/${threadId}`);
      App.setLastThread(threadId);
      App.showSessionChip(threadId);
      $("pageAlert").innerHTML = "";
      $("dlJson").href = `/api/reports/${threadId}/json`;
      $("dlMarkdown").href = `/api/reports/${threadId}/markdown`;
      $("downloadButtons").hidden = false;
      render(report);
    } catch (err) {
      $("briefBody").innerHTML = "";
      $("downloadButtons").hidden = true;
      showAlert($("pageAlert"), "danger", err.message);
    }
  }

  async function init() {
    const select = $("sessionSelect");
    const toolbar = $("sessionToolbar");
    try {
      const chosen = await App.populateSessionSelect(select, App.queryThread() || App.getLastThread());
      if (!chosen) {
        if (toolbar) toolbar.hidden = true;
        $("emptyState").hidden = false;
        select.disabled = true;
        return;
      }
      if (toolbar) toolbar.hidden = false;
      select.disabled = false;
      select.addEventListener("change", () => show(select.value));
      show(chosen);
    } catch (err) {
      showAlert($("pageAlert"), "danger", err.message);
    }
  }
  init();
})();
