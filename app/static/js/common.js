/* Shared helpers: API client, escaping, formatting, session memory. */
(function () {
  "use strict";

  const LAST_THREAD_KEY = "joveo_last_thread_id";

  class ApiError extends Error {
    constructor(status, message) {
      super(message);
      this.status = status;
    }
  }

  // Escape any text that is inserted into HTML (prevents XSS from job data / LLM text).
  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  const FALLBACK_MESSAGES = {
    400: "The request was not valid.",
    404: "That research session or report was not found. Sessions reset when the server restarts.",
    409: "That action is not available in the session's current state.",
    422: "Some input values are invalid.",
    429: "The server is busy with other research sessions. Please wait a moment and try again.",
    500: "The server hit an unexpected error. Please try again.",
    503: "A required service is not configured on the server.",
  };

  function friendlyMessage(status, data) {
    let detail = data && data.detail;
    if (Array.isArray(detail)) {
      detail = detail
        .map((d) => `${(d.loc || []).filter((x) => x !== "body").join(" → ")}: ${d.msg}`)
        .join("; ");
    }
    return detail || FALLBACK_MESSAGES[status] || `Request failed (HTTP ${status}).`;
  }

  function getCookie(name) {
    const match = document.cookie.match(new RegExp("(?:^|; )" + name + "=([^;]*)"));
    return match ? decodeURIComponent(match[1]) : null;
  }

  async function api(method, url, body) {
    const headers = {};
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (["POST", "PUT", "DELETE"].includes(method.toUpperCase())) {
      const csrf = getCookie("joveo_csrf");
      if (csrf) headers["X-CSRF-Token"] = csrf;
    }
    let response;
    try {
      response = await fetch(url, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
    } catch (err) {
      throw new ApiError(0, "Cannot reach the server. Check that the application is running.");
    }
    if (response.status === 401 && !url.startsWith("/api/auth/")) {
      window.location.href = "/login";
      throw new ApiError(401, "Please sign in.");
    }
    let data = null;
    try { data = await response.json(); } catch (err) { /* non-JSON body */ }
    if (!response.ok) throw new ApiError(response.status, friendlyMessage(response.status, data));
    return data;
  }

  document.addEventListener("DOMContentLoaded", () => {
    const logoutBtn = document.getElementById("logoutBtn");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", async () => {
        try { await api("POST", "/api/auth/logout"); } catch (e) { /* ignore */ }
        window.location.href = "/login";
      });
    }
  });

  function showAlert(container, type, message) {
    container.innerHTML = `<div class="alert alert-${type} py-2" role="alert">${esc(message)}</div>`;
  }

  function fmtNumber(n) {
    return n === null || n === undefined ? "–" : new Intl.NumberFormat().format(Math.round(n));
  }

  function fmtMoney(amount, currency) {
    if (amount === null || amount === undefined) return "–";
    return `${esc(currency || "")} ${new Intl.NumberFormat().format(Math.round(amount))}`.trim();
  }

  function fmtDate(iso) {
    if (!iso) return "–";
    const d = new Date(iso);
    return isNaN(d) ? iso : d.toLocaleString();
  }

  function setLastThread(id) { try { localStorage.setItem(LAST_THREAD_KEY, id); } catch (e) { /* ignore */ } }
  function getLastThread() { try { return localStorage.getItem(LAST_THREAD_KEY); } catch (e) { return null; } }

  function showSessionChip(threadId) {
    const chip = document.getElementById("sessionChip");
    if (chip && threadId) {
      chip.textContent = `Session ${threadId.slice(0, 8)}`;
      chip.hidden = false;
    }
  }

  // Fill a <select> with completed sessions and return the one to show.
  async function populateSessionSelect(select, preferredId) {
    const data = await api("GET", "/api/scout");
    const completed = data.sessions.filter((s) => s.status === "completed");
    select.innerHTML = completed.map((s) =>
      `<option value="${esc(s.thread_id)}">${esc(s.role)} · ${esc(s.location)} · ${esc(fmtDate(s.created_at))}</option>`
    ).join("");
    const ids = completed.map((s) => s.thread_id);
    const chosen = ids.includes(preferredId) ? preferredId : ids[0] || null;
    if (chosen) select.value = chosen;
    return chosen;
  }

  window.App = {
    ApiError, api, esc, showAlert, fmtNumber, fmtMoney, fmtDate,
    setLastThread, getLastThread, showSessionChip, populateSessionSelect,
    queryThread: () => new URLSearchParams(window.location.search).get("thread_id"),
  };
})();
