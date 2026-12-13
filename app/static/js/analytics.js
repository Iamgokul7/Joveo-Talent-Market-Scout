/* Market Analytics page: Chart.js charts built only from backend analysis data. */
(function () {
  "use strict";
  const { api, esc, fmtNumber, fmtMoney, showAlert } = App;
  const $ = (id) => document.getElementById(id);
  const charts = {};
  const PALETTE = ["#111111", "#333333", "#555555", "#777777", "#999999", "#bbbbbb", "#d4d4d4", "#262626"];

  function drawChart(id, type, labels, data, label, horizontal) {
    if (charts[id]) charts[id].destroy();
    const isBar = type === "bar";
    charts[id] = new Chart($(id), {
      type,
      data: { labels, datasets: [{ label, data, backgroundColor: isBar ? "#111111" : PALETTE, borderWidth: 0 }] },
      options: {
        indexAxis: horizontal ? "y" : "x",
        plugins: { legend: { display: !isBar, position: "bottom" } },
        scales: isBar ? { x: { beginAtZero: true, ticks: { precision: 0 } }, y: { beginAtZero: true, ticks: { precision: 0 } } } : {},
      },
    });
  }

  const stat = (label, value) => `<div class="col-6 col-lg-3"><div class="card stat-card"><div class="stat-label">${label}</div><div class="stat-value">${value}</div></div></div>`;

  function renderDemand(d) {
    const rec = d.recency || {};
    $("demandStats").innerHTML =
      stat("Unique postings", fmtNumber(d.total_postings)) +
      stat("Unique employers", fmtNumber(d.unique_employers)) +
      stat("Posted in last 7 days", fmtNumber(rec.last_7_days)) +
      stat("Posted in last 30 days", fmtNumber(rec.last_30_days));

    const emps = d.top_employers || [];
    drawChart("chartEmployers", "bar", emps.map((e) => e.company), emps.map((e) => e.postings_count), "Postings", true);
    $("employersNote").textContent = d.unknown_employer_postings
      ? `${d.unknown_employer_postings} posting(s) with no employer name are not counted as an employer.` : "";

    drawChart("chartRecency", "bar",
      ["≤ 7 days", "≤ 14 days", "≤ 30 days", "> 30 days", "Date unknown"],
      [rec.last_7_days || 0, rec.last_14_days || 0, rec.last_30_days || 0, rec.older_than_30_days || 0, rec.unknown_date || 0], "Postings");

    const emp = d.employment_type_distribution || [];
    drawChart("chartEmployment", "doughnut", emp.map((e) => e.employment_type), emp.map((e) => e.postings_count), "Postings");
    const loc = d.location_distribution || [];
    drawChart("chartLocation", "bar", loc.map((e) => e.location), loc.map((e) => e.postings_count), "Postings", true);
  }

  function renderSalary(s) {
    const c = s.currency;
    const chartWrap = $("salaryChartWrap");
    let html = `<p class="small text-muted mb-3">All figures are <strong>annualized</strong> and reported in <strong>${esc(c)}</strong>. Only employer-disclosed pay is used — Adzuna-predicted salaries are excluded and missing salaries are never treated as zero.</p>`;
    if (!s.disclosed_postings_count) {
      if (charts.chartSalary) { charts.chartSalary.destroy(); delete charts.chartSalary; }
      if (chartWrap) chartWrap.hidden = true;
      html += `<div class="alert alert-warning mb-0">No collected posting disclosed a salary, so no compensation statistics or salary chart are shown.</div>`;
    } else {
      html += `<div class="row g-3 mb-3">
        ${[["Minimum", s.min_salary], ["25th percentile", s.p25_salary], ["Median", s.median_salary], ["75th percentile", s.p75_salary], ["Maximum", s.max_salary]]
          .map(([l, v]) => `<div class="col-6 col-md"><div class="stat-label">${l}</div><div class="h5 mb-0">${fmtMoney(v, c)}</div></div>`).join("")}
      </div>
      <p class="mb-2"><strong>Middle 50% range:</strong> ${esc(s.middle_50_range)}</p>`;
      if (chartWrap) {
        chartWrap.hidden = false;
        drawChart(
          "chartSalary",
          "bar",
          ["Minimum", "25th Percentile", "Median", "75th Percentile", "Maximum"],
          [s.min_salary, s.p25_salary, s.median_salary, s.p75_salary, s.max_salary].map((v) => Math.round(v || 0)),
          `Annualized Salary (${c})`,
          false
        );
      }
    }
    html += `<p class="mb-2"><strong>Salary disclosure:</strong> ${esc(s.disclosure_percentage)}% (${s.disclosed_postings_count} of ${s.total_postings_count} postings)</p>`;
    const notes = [...(s.normalization_notes || []), ...(s.limitations || [])];
    if (notes.length) html += `<ul class="small text-muted mb-0">${notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`;
    $("salaryBody").innerHTML = html;
  }

  function renderSkills(k) {
    const tech = k.top_technical_skills || [];
    const prof = k.top_professional_skills || [];
    const label = (s) => `${s.skill} (${s.percentage_of_postings}%)`;
    $("techEmpty").textContent = tech.length ? "" : "No technical skills were extracted.";
    $("profEmpty").textContent = prof.length ? "" : "No professional skills were extracted.";
    drawChart("chartTech", "bar", tech.map(label), tech.map((s) => s.postings_count), "Postings", true);
    drawChart("chartProf", "bar", prof.map(label), prof.map((s) => s.postings_count), "Postings", true);
    let note = `Each skill is counted at most once per posting, with spelling variants merged (e.g. Postgres → PostgreSQL). Batches processed: ${k.batches_processed}.`;
    if (k.failed_batches_count) note += ` ${k.failed_batches_count} batch(es) failed and used a keyword fallback.`;
    $("skillsNote").textContent = note;
  }

  async function show(threadId) {
    try {
      const report = await api("GET", `/api/reports/${threadId}`);
      App.setLastThread(threadId);
      App.showSessionChip(threadId);
      $("pageAlert").innerHTML = "";
      $("analyticsBody").hidden = false;
      renderDemand(report.analysis.demand);
      renderSalary(report.analysis.salary);
      renderSkills(report.analysis.skills);
    } catch (err) {
      $("analyticsBody").hidden = true;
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
