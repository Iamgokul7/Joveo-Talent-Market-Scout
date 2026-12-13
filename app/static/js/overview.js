/* Overview page: real stats from the latest completed session; empty state otherwise. */
(function () {
  "use strict";
  const { api, esc, fmtNumber, fmtMoney, fmtDate, showAlert } = App;

  const STATUS_BADGE = { running: "primary", awaiting_clarification: "warning", completed: "success", failed: "danger" };

  async function load() {
    const list = document.getElementById("sessionList");
    try {
      const { sessions } = await api("GET", "/api/scout");
      if (!sessions.length) {
        list.innerHTML = `<div class="empty-state"><h3 class="h5">No research yet</h3>
          <p class="text-muted">Start your first market research to see jobs analyzed, salary insights and top skills here.</p>
          <a class="btn btn-primary" href="/research">Start New Market Research</a></div>`;
        return;
      }

      const latest = sessions.find((s) => s.status === "completed" && s.summary);
      if (latest) {
        const s = latest.summary;
        document.getElementById("latestStats").hidden = false;
        document.getElementById("latestLabel").textContent = `Latest completed research: ${latest.role} · ${latest.location}`;
        document.getElementById("statJobs").textContent = fmtNumber(s.unique_postings);
        document.getElementById("statEmployers").textContent = fmtNumber(s.unique_employers);
        document.getElementById("statSalary").innerHTML = s.median_salary == null ? "Not disclosed" : fmtMoney(s.median_salary, s.currency);
        document.getElementById("statSkills").textContent = s.top_skills.length ? s.top_skills.join(", ") : "None extracted";
      }

      list.innerHTML = `<div class="table-responsive"><table class="table table-hover align-middle mb-0">
        <thead><tr><th>Role</th><th>Location</th><th>Status</th><th>Started</th><th></th></tr></thead><tbody>
        ${sessions.map((s) => `<tr>
          <td>${esc(s.role)}</td><td>${esc(s.location)}</td>
          <td><span class="badge text-bg-${STATUS_BADGE[s.status] || "secondary"}">${esc(s.status.replace("_", " "))}</span></td>
          <td class="small text-muted">${esc(fmtDate(s.created_at))}</td>
          <td class="text-end">${s.status === "completed"
            ? `<a class="btn btn-sm btn-outline-primary" href="/reports?thread_id=${esc(s.thread_id)}">Brief</a>
               <a class="btn btn-sm btn-outline-secondary" href="/analytics?thread_id=${esc(s.thread_id)}">Analytics</a>`
            : ""}</td></tr>`).join("")}
        </tbody></table></div>`;
    } catch (err) {
      list.innerHTML = "";
      showAlert(document.getElementById("overviewAlert"), "danger", err.message);
    }
  }
  load();
})();
