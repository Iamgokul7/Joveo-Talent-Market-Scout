/* Settings page: server configuration status + Personalization & Long-Term Memory controls. */
(function () {
  "use strict";
  const { api, esc, showAlert } = App;
  const $ = (id) => document.getElementById(id);

  const yesNo = (ok) => ok
    ? `<span class="badge text-bg-success">Configured</span>`
    : `<span class="badge text-bg-danger">Missing</span>`;

  const PREF_LABELS = {
    preferred_roles: "Preferred roles",
    preferred_locations: "Preferred locations",
    experience_level: "Experience level",
    technical_skills: "Technical skills",
    preferred_industries: "Preferred industries",
    salary_expectations: "Salary expectations",
  };

  function splitCsv(val) {
    return val.split(",").map((s) => s.trim()).filter(Boolean);
  }

  function renderPreferences(data) {
    const toggle = $("memoryToggle");
    toggle.checked = Boolean(data.enabled);
    $("memoryToggleLabel").textContent = data.enabled ? "Enabled" : "Disabled";

    const p = data.preferences || {};
    $("prefRoles").value = (p.preferred_roles || []).join(", ");
    $("prefLocations").value = (p.preferred_locations || []).join(", ");
    $("prefExperience").value = p.experience_level || "";
    $("prefSkills").value = (p.technical_skills || []).join(", ");
    $("prefIndustries").value = (p.preferred_industries || []).join(", ");
    $("prefSalary").value = p.salary_expectations || "";

    const entries = Object.entries(PREF_LABELS).filter(([k]) => {
      const v = p[k];
      return Array.isArray(v) ? v.length > 0 : Boolean(v);
    });

    if (!entries.length) {
      $("savedPrefsList").innerHTML = `<p class="text-muted mb-0">No saved preferences yet.</p>`;
      return;
    }

    $("savedPrefsList").innerHTML = `<table class="table table-sm align-middle mb-0"><tbody>` +
      entries.map(([k, label]) => {
        const val = Array.isArray(p[k]) ? p[k].join(", ") : p[k];
        return `<tr>
          <th class="fw-normal text-muted" style="width:30%">${esc(label)}</th>
          <td>${esc(val)}</td>
          <td class="text-end"><button type="button" class="btn btn-sm btn-outline-danger delete-pref-btn" data-key="${esc(k)}">Delete</button></td>
        </tr>`;
      }).join("") +
      `</tbody></table>`;

    document.querySelectorAll(".delete-pref-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const res = await api("DELETE", `/api/memory/${btn.dataset.key}`);
          renderPreferences({ enabled: $("memoryToggle").checked, preferences: res.preferences });
          showAlert($("memoryAlert"), "success", "Preference removed.");
        } catch (err) {
          showAlert($("memoryAlert"), "danger", err.message);
        }
      });
    });
  }

  async function load() {
    try {
      const s = await api("GET", "/api/settings");
      const rows = [
        ["LLM provider", esc(s.llm_provider)],
        ["LLM model", esc(s.llm_model)],
        ["LLM API key", yesNo(s.llm_key_configured)],
        ["Adzuna credentials", yesNo(s.adzuna_configured)],
        ["Adzuna request timeout", `${esc(s.adzuna_timeout_seconds)} s`],
        ["Minimum postings before analysis", esc(s.min_sufficient_postings)],
        ["Maximum broadening retries", esc(s.max_broaden_retries)],
        ["Skills analysis batch size", esc(s.skills_batch_size)],
        ["Persistence backend", esc(s.persistence_backend || s.session_storage)],
      ];
      document.querySelector("#settingsTable tbody").innerHTML =
        rows.map(([k, v]) => `<tr><th class="fw-normal text-muted" style="width:45%">${k}</th><td>${v}</td></tr>`).join("");
    } catch (err) {
      showAlert($("pageAlert"), "danger", err.message);
    }

    try {
      const mem = await api("GET", "/api/memory");
      renderPreferences(mem);
    } catch (err) {
      showAlert($("memoryAlert"), "danger", err.message);
    }
  }

  $("memoryToggle").addEventListener("change", async (e) => {
    try {
      const res = await api("PUT", "/api/memory/toggle", { enabled: e.target.checked });
      $("memoryToggleLabel").textContent = res.enabled ? "Enabled" : "Disabled";
      showAlert($("memoryAlert"), "info", `Long-term memory ${res.enabled ? "enabled" : "disabled"}.`);
    } catch (err) {
      showAlert($("memoryAlert"), "danger", err.message);
    }
  });

  $("memoryForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      preferred_roles: splitCsv($("prefRoles").value),
      preferred_locations: splitCsv($("prefLocations").value),
      experience_level: $("prefExperience").value.trim() || null,
      technical_skills: splitCsv($("prefSkills").value),
      preferred_industries: splitCsv($("prefIndustries").value),
      salary_expectations: $("prefSalary").value.trim() || null,
    };
    try {
      const res = await api("PUT", "/api/memory", payload);
      renderPreferences(res);
      showAlert($("memoryAlert"), "success", "Preferences saved to LangGraph Store.");
    } catch (err) {
      showAlert($("memoryAlert"), "danger", err.message);
    }
  });

  $("clearMemoryBtn").addEventListener("click", async () => {
    try {
      const res = await api("DELETE", "/api/memory");
      renderPreferences({ enabled: $("memoryToggle").checked, preferences: res.preferences });
      showAlert($("memoryAlert"), "warning", "All saved preferences cleared.");
    } catch (err) {
      showAlert($("memoryAlert"), "danger", err.message);
    }
  });

  load();
})();
