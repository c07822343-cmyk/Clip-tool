/* Clip-tool frontend — vanilla JS, no build step, no CDN (works offline). */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const api = (path, opts) => fetch(path, opts).then(async (res) => {
    const text = await res.text();
    let data;
    try { data = text ? JSON.parse(text) : {}; } catch (_) { data = { detail: text }; }
    if (!res.ok) {
      const detail = data.detail;
      const msg = Array.isArray(detail)
        ? detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : (typeof detail === "string" ? detail : `Request failed (${res.status})`);
      throw new Error(msg);
    }
    return data;
  });

  const state = {
    jobId: null,
    polling: null,
    logSeq: 0,
    logLines: [],
    mode: "viral",
    config: null,
    finished: false,
  };

  const STAGE_ORDER = ["downloading", "transcribing", "analyzing", "clipping"];

  /* ---------------- Theme ---------------- */
  function initTheme() {
    const saved = localStorage.getItem("cliptool-theme");
    const theme = saved || (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
    setTheme(theme);
    $("themeBtn").addEventListener("click", () => {
      setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    });
  }
  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("cliptool-theme", theme);
    $("themeBtn").textContent = theme === "dark" ? "🌙" : "☀️";
  }

  /* ---------------- Toasts ---------------- */
  function toast(message, kind) {
    const el = document.createElement("div");
    el.className = `toast ${kind || ""}`;
    el.textContent = message;
    $("toasts").appendChild(el);
    setTimeout(() => el.remove(), kind === "error" ? 8000 : 4000);
  }

  /* ---------------- Config + modes ---------------- */
  async function loadConfig() {
    try {
      state.config = await api("/api/config");
    } catch (err) {
      toast(`Could not load config: ${err.message}`, "error");
      return;
    }
    const cfg = state.config;
    $("maxUrls").textContent = cfg.max_urls;
    const slider = $("clipsPerVideo");
    slider.max = cfg.max_clips;

    const grid = $("modeGrid");
    grid.innerHTML = "";
    cfg.modes.forEach((mode) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `mode-card${mode.id === state.mode ? " active" : ""}`;
      btn.dataset.mode = mode.id;
      btn.innerHTML =
        `<span class="mode-emoji">${mode.emoji}</span>` +
        `<span><span class="mode-name">${escapeHtml(mode.label)}</span>` +
        `<span class="mode-desc">${escapeHtml(mode.description)}</span></span>`;
      btn.addEventListener("click", () => selectMode(mode.id));
      grid.appendChild(btn);
    });

    const select = $("whisperModel");
    select.innerHTML = "";
    cfg.whisper_models.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name + (name === cfg.whisper_model ? " (default)" : "");
      if (name === cfg.whisper_model) opt.selected = true;
      select.appendChild(opt);
    });
  }

  function selectMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".mode-card").forEach((card) => {
      card.classList.toggle("active", card.dataset.mode === mode);
    });
    $("customPrompt").classList.toggle("hidden", mode !== "custom");
    if (mode === "custom") $("customPrompt").focus();
  }

  /* ---------------- Dependencies ---------------- */
  async function checkDependencies(refresh) {
    const dot = $("depDot");
    dot.className = "dot dot-pending";
    let report;
    try {
      report = await api(`/api/dependencies${refresh ? "?refresh=true" : ""}`);
    } catch (err) {
      dot.className = "dot dot-err";
      showBanner(`Cannot reach the backend: ${err.message}`, true);
      return null;
    }
    dot.className = report.ok
      ? (report.optional_missing.length ? "dot dot-warn" : "dot dot-ok")
      : "dot dot-err";
    renderDependencies(report);

    const banner = $("depBanner");
    if (!report.ok) {
      showBanner(
        `<strong>Missing required dependencies:</strong> ${report.required_missing.join(", ")}. ` +
        `Open <strong>Setup</strong> for copy-paste install commands.`, true);
    } else if (report.optional_missing.length) {
      showBanner(
        `<strong>Optional:</strong> ${report.optional_missing.join(", ")} unavailable. ` +
        `Clip detection will use the built-in heuristic scorer — still fully functional, ` +
        `just less nuanced titles.`, false);
    } else {
      banner.classList.add("hidden");
    }
    $("startBtn").disabled = !report.ok;
    return report;
  }

  function showBanner(html, isError) {
    const banner = $("depBanner");
    banner.innerHTML = html;
    banner.className = `banner${isError ? " error" : ""}`;
    banner.classList.remove("hidden");
  }

  function renderDependencies(report) {
    const body = $("setupBody");
    body.innerHTML = "";
    report.checks.forEach((check) => {
      const row = document.createElement("div");
      row.className = "dep-row";
      const icon = check.ok ? "✅" : (check.required ? "❌" : "⚠️");
      row.innerHTML =
        `<div class="dep-icon">${icon}</div><div style="flex:1">` +
        `<div class="dep-name">${escapeHtml(check.name)}` +
        (check.required ? "" : ` <span class="dep-optional">optional</span>`) +
        `</div><div class="dep-detail">${escapeHtml(check.detail)}</div>` +
        (!check.ok && check.hint ? `<div class="dep-hint">${escapeHtml(check.hint)}</div>` : "") +
        `</div>`;
      body.appendChild(row);
    });
    $("setupMeta").textContent = `${report.platform} · Python ${report.python}`;
  }

  /* ---------------- Job submission ---------------- */
  function parseUrls() {
    return $("urls").value.split(/[\n,\s]+/).map((s) => s.trim()).filter(Boolean);
  }

  function updateUrlCount() {
    const n = parseUrls().length;
    const max = state.config ? state.config.max_urls : 10;
    const el = $("urlCount");
    el.textContent = `${n} URL${n === 1 ? "" : "s"}${n > max ? ` — max ${max}!` : ""}`;
    el.style.color = n > max ? "var(--err)" : "";
  }

  async function startJob() {
    const urls = parseUrls();
    const err = $("formError");
    err.classList.add("hidden");

    if (!urls.length) { return formError("Paste at least one YouTube URL."); }
    if (state.config && urls.length > state.config.max_urls) {
      return formError(`Too many URLs (${urls.length}). Maximum is ${state.config.max_urls}.`);
    }
    if (state.mode === "custom" && !$("customPrompt").value.trim()) {
      return formError("Custom mode needs a prompt describing what you want clipped.");
    }

    const payload = {
      urls,
      clips_per_video: parseInt($("clipsPerVideo").value, 10),
      mode: state.mode,
      custom_prompt: $("customPrompt").value.trim(),
      burn_subtitles: $("burnSubtitles").checked,
      orientation: $("orientation").value,
      reencode: $("reencode").checked,
      use_llm: $("useLlm").checked,
      whisper_model: $("whisperModel").value,
    };

    $("startBtn").disabled = true;
    $("startBtn").textContent = "Starting...";
    try {
      const job = await api("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.jobId = job.id;
      state.logSeq = 0;
      state.logLines = [];
      state.finished = false;
      $("logBody").innerHTML = "";
      $("emptyState").classList.add("hidden");
      $("overall").classList.remove("hidden");
      $("cancelBtn").classList.remove("hidden");
      render(job);
      startPolling();
      toast(`Job started — ${urls.length} video(s) queued.`, "ok");
    } catch (e) {
      formError(e.message);
      toast(e.message, "error");
    } finally {
      $("startBtn").textContent = "Generate clips";
      $("startBtn").disabled = false;
    }
  }

  function formError(message) {
    const err = $("formError");
    err.textContent = message;
    err.classList.remove("hidden");
  }

  async function cancelJob() {
    if (!state.jobId) return;
    try {
      await api(`/api/jobs/${state.jobId}/cancel`, { method: "POST" });
      toast("Cancelling after the current step...", "ok");
    } catch (e) { toast(e.message, "error"); }
  }

  /* ---------------- Polling ---------------- */
  function startPolling() {
    stopPolling();
    poll();
    state.polling = setInterval(poll, 1200);
  }
  function stopPolling() {
    if (state.polling) { clearInterval(state.polling); state.polling = null; }
  }

  async function poll() {
    if (!state.jobId) return;
    let job;
    try {
      job = await api(`/api/jobs/${state.jobId}?log_since=${state.logSeq}`);
    } catch (e) {
      appendLogs([{ seq: state.logSeq + 1, time: now(), level: "error", message: `Polling failed: ${e.message}` }]);
      return;
    }
    render(job);
    if (["done", "error", "cancelled"].includes(job.status) && !state.finished) {
      state.finished = true;
      stopPolling();
      $("cancelBtn").classList.add("hidden");
      const msg = job.status === "done"
        ? `Finished — ${job.clip_count} clip(s) created.`
        : job.status === "cancelled" ? "Job cancelled." : `Job failed: ${job.error || "see log"}`;
      toast(msg, job.status === "done" ? "ok" : "error");
    }
  }

  /* ---------------- Rendering ---------------- */
  function render(job) {
    if (job.logs && job.logs.length) appendLogs(job.logs);
    if (typeof job.log_seq === "number") state.logSeq = Math.max(state.logSeq, job.log_seq);

    const pct = Math.round((job.progress || 0) * 100);
    $("overallBar").style.width = `${pct}%`;
    $("overallPct").textContent = `${pct}%`;
    const running = job.videos.find((v) => v.status === "running");
    $("overallLabel").textContent =
      job.status === "done" ? `Complete — ${job.clip_count} clip(s)` :
      job.status === "cancelled" ? "Cancelled" :
      job.status === "error" ? "Failed" :
      running ? `${running.stage_label}: ${running.message}` : "Working...";

    const activeStage = running ? running.stage : (job.status === "done" ? "done" : null);
    document.querySelectorAll(".stage").forEach((el) => {
      const idx = STAGE_ORDER.indexOf(el.dataset.stage);
      const activeIdx = STAGE_ORDER.indexOf(activeStage);
      el.classList.toggle("active", el.dataset.stage === activeStage);
      el.classList.toggle("done", job.status === "done" || (activeIdx > -1 && idx < activeIdx));
    });

    $("zipAllBtn").classList.toggle("hidden", !job.clip_count);
    $("zipAllBtn").onclick = () => { window.location.href = `/api/download/job/${job.id}`; };

    const list = $("videoList");
    list.innerHTML = "";
    job.videos.forEach((video) => list.appendChild(videoCard(video)));
  }

  function videoCard(video) {
    const card = document.createElement("div");
    card.className = "video-card";

    const badgeClass = { running: "running", done: "done", error: "error", cancelled: "cancelled" }[video.status] || "";
    const head = document.createElement("div");
    head.className = "video-head";
    head.innerHTML =
      `<div class="video-num">${video.index + 1}</div>` +
      `<div class="video-info">` +
      `<p class="video-title">${escapeHtml(video.title)}</p>` +
      `<div class="video-meta">` +
      `<span class="badge ${badgeClass}">${escapeHtml(video.stage_label)}</span>` +
      `<span>${escapeHtml(video.message || "")}</span>` +
      (video.clips.length ? `<span>· ${video.clips.length} clip(s)</span>` : "") +
      `</div></div>`;
    card.appendChild(head);

    if (video.status === "running") {
      const bar = document.createElement("div");
      bar.className = "video-bar";
      bar.innerHTML = `<div class="progress"><div class="progress-fill" style="width:${Math.round(video.stage_progress * 100)}%"></div></div>`;
      card.appendChild(bar);
    }

    if (video.error) {
      const err = document.createElement("div");
      err.className = "video-error";
      err.textContent = video.error;
      card.appendChild(err);
    }

    if (video.clips.length) {
      const actions = document.createElement("div");
      actions.className = "clip-actions";
      actions.innerHTML =
        `<button class="btn btn-sm" data-zip="${escapeAttr(video.folder)}">⬇ ZIP this video</button>` +
        `<a class="btn btn-sm" href="/api/files/${encodeURIComponent(video.folder)}/metadata.json?download=true">metadata.json</a>` +
        `<a class="btn btn-sm" href="/api/files/${encodeURIComponent(video.folder)}/metadata.csv?download=true">metadata.csv</a>`;
      actions.querySelector("[data-zip]").addEventListener("click", (e) => {
        window.location.href = `/api/download/folder/${encodeURIComponent(e.target.dataset.zip)}`;
      });
      card.appendChild(actions);

      const grid = document.createElement("div");
      grid.className = "clip-grid";
      video.clips.forEach((clip) => grid.appendChild(clipCard(video.folder, clip)));
      card.appendChild(grid);
    }
    return card;
  }

  function clipCard(folder, clip) {
    const el = document.createElement("div");
    el.className = "clip-card";
    const src = `/api/files/${encodeURIComponent(folder)}/${encodeURIComponent(clip.filename)}`;
    const poster = clip.thumbnail ? `poster="/api/files/${encodeURIComponent(folder)}/${encodeURIComponent(clip.thumbnail)}"` : "";
    const sizeMb = clip.size_bytes ? ` · ${(clip.size_bytes / 1e6).toFixed(1)} MB` : "";
    el.innerHTML =
      `<video controls preload="none" ${poster} src="${src}"></video>` +
      `<div class="clip-body">` +
      `<div class="clip-index">Clip ${String(clip.clip_index || "").padStart(2, "0")}` +
      (clip.source ? ` · ${escapeHtml(clip.source)}` : "") + `</div>` +
      `<div class="clip-title">${escapeHtml(clip.title || "Untitled")}</div>` +
      (clip.caption ? `<div class="clip-caption">${escapeHtml(clip.caption)}</div>` : "") +
      `<div class="clip-time">${escapeHtml(clip.start_hms || "")} → ${escapeHtml(clip.end_hms || "")}` +
      (clip.duration ? ` (${Math.round(clip.duration)}s)` : "") + escapeHtml(sizeMb) + `</div>` +
      (clip.transcript_snippet
        ? `<details class="clip-snippet"><summary>Transcript</summary><p>${escapeHtml(clip.transcript_snippet)}</p></details>`
        : "") +
      `<div class="clip-foot">` +
      `<a class="btn btn-sm" href="${src}?download=true" download>⬇ Download</a>` +
      `<button class="btn btn-sm" data-copy="${escapeAttr((clip.title || "") + (clip.caption ? "\n\n" + clip.caption : ""))}">Copy text</button>` +
      `</div></div>`;
    const copyBtn = el.querySelector("[data-copy]");
    if (copyBtn) {
      copyBtn.addEventListener("click", () => {
        copyText(copyBtn.dataset.copy);
        toast("Title + caption copied.", "ok");
      });
    }
    return el;
  }

  /* ---------------- Log panel ---------------- */
  function appendLogs(entries) {
    const body = $("logBody");
    const atBottom = body.scrollHeight - body.scrollTop - body.clientHeight < 60;
    entries.forEach((entry) => {
      if (entry.seq <= state.logSeq && state.logLines.length) return;
      state.logSeq = Math.max(state.logSeq, entry.seq);
      state.logLines.push(`[${entry.time}] ${entry.message}`);
      const line = document.createElement("div");
      line.className = `log-line ${entry.level}`;
      line.innerHTML = `<span class="t">${escapeHtml(entry.time)}</span>  ${escapeHtml(entry.message)}`;
      body.appendChild(line);
    });
    while (body.childElementCount > 1500) body.removeChild(body.firstChild);
    $("logCount").textContent = state.logLines.length;
    if (atBottom) body.scrollTop = body.scrollHeight;
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    } else { fallbackCopy(text); }
  }
  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (_) {}
    ta.remove();
  }

  /* ---------------- Library ---------------- */
  async function openLibrary() {
    $("libraryModal").classList.remove("hidden");
    const body = $("libraryBody");
    body.textContent = "Loading...";
    try {
      const data = await api("/api/library");
      if (!data.items.length) {
        body.innerHTML = `<p class="hint">No clips yet. Generated clips appear here and stay on disk in <code>output/</code>.</p>`;
        return;
      }
      body.innerHTML = "";
      data.items.forEach((item) => {
        const el = document.createElement("div");
        el.className = "lib-item";
        el.innerHTML =
          `<div class="lib-head"><div class="lib-title">${escapeHtml(item.title)}</div>` +
          `<div style="display:flex;gap:7px">` +
          `<a class="btn btn-sm" href="/api/download/folder/${encodeURIComponent(item.folder)}">⬇ ZIP (${item.clip_count})</a>` +
          `<button class="btn btn-sm btn-danger" data-del="${escapeAttr(item.folder)}">Delete</button>` +
          `</div></div><div class="lib-clips"></div>`;
        const chips = el.querySelector(".lib-clips");
        item.clips.forEach((clip) => {
          const chip = document.createElement("button");
          chip.className = "lib-chip";
          chip.type = "button";
          chip.textContent = `▶ ${clip.title || clip.filename}`;
          chip.addEventListener("click", () => {
            window.open(`/api/files/${encodeURIComponent(item.folder)}/${encodeURIComponent(clip.filename)}`, "_blank");
          });
          chips.appendChild(chip);
        });
        el.querySelector("[data-del]").addEventListener("click", async (e) => {
          const folder = e.target.dataset.del;
          if (!confirm(`Delete all clips in "${folder}"? This removes the files from disk.`)) return;
          try {
            await api(`/api/library/${encodeURIComponent(folder)}`, { method: "DELETE" });
            toast("Deleted.", "ok");
            openLibrary();
          } catch (err) { toast(err.message, "error"); }
        });
        body.appendChild(el);
      });
    } catch (e) {
      body.innerHTML = `<p class="banner error">${escapeHtml(e.message)}</p>`;
    }
  }

  /* ---------------- Helpers ---------------- */
  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function escapeAttr(value) { return escapeHtml(value); }
  function now() { return new Date().toTimeString().slice(0, 8); }

  /* ---------------- Wire up ---------------- */
  function init() {
    initTheme();
    loadConfig().then(() => checkDependencies(false));

    $("urls").addEventListener("input", updateUrlCount);
    $("clipsPerVideo").addEventListener("input", (e) => { $("clipsValue").textContent = e.target.value; });
    $("startBtn").addEventListener("click", startJob);
    $("cancelBtn").addEventListener("click", cancelJob);

    $("setupBtn").addEventListener("click", () => $("setupModal").classList.remove("hidden"));
    $("setupClose").addEventListener("click", () => $("setupModal").classList.add("hidden"));
    $("setupRefresh").addEventListener("click", async () => {
      $("setupBody").textContent = "Re-checking...";
      await checkDependencies(true);
      toast("Dependency check refreshed.", "ok");
    });

    $("libraryBtn").addEventListener("click", openLibrary);
    $("libraryClose").addEventListener("click", () => $("libraryModal").classList.add("hidden"));

    $("logToggle").addEventListener("click", (e) => {
      if (e.target.id === "logCopy" || e.target.id === "logClear") return;
      const body = $("logBody");
      const open = body.classList.toggle("hidden");
      $("logToggle").setAttribute("aria-expanded", String(!open));
      if (!open) body.scrollTop = body.scrollHeight;
    });
    $("logCopy").addEventListener("click", (e) => {
      e.stopPropagation();
      copyText(state.logLines.join("\n"));
      toast("Log copied to clipboard.", "ok");
    });
    $("logClear").addEventListener("click", (e) => {
      e.stopPropagation();
      state.logLines = [];
      $("logBody").innerHTML = "";
      $("logCount").textContent = "0";
    });

    [$("setupModal"), $("libraryModal")].forEach((modal) => {
      modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.add("hidden"); });
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        $("setupModal").classList.add("hidden");
        $("libraryModal").classList.add("hidden");
      }
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") startJob();
    });

    updateUrlCount();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else { init(); }
})();
