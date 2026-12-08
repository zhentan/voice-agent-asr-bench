(function () {
  "use strict";

  const HF_SLUG_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/;
  const LOWER_IS_BETTER = new Set(["mer_pct", "p50_ms", "p95_ms", "peak_vram_mib"]);
  const HIGHER_IS_BETTER = new Set(["code_switch_retention_pct", "tech_term_hit_pct", "rtfx"]);
  const ENGINE_CLASS = {
    vllm: "engine-vllm",
    transformers: "engine-transformers",
    "faster-whisper": "engine-faster-whisper",
    "onnx-asr": "engine-onnx-asr",
    "docker-vllm": "engine-docker-vllm",
  };
  const ENGINE_COLOR = {
    vllm: "var(--eng-vllm)",
    transformers: "var(--eng-transformers)",
    "faster-whisper": "var(--eng-faster-whisper)",
    "onnx-asr": "var(--eng-onnx-asr)",
    "docker-vllm": "var(--eng-docker-vllm)",
  };

  function strOr(value, fallback = "—") {
    return typeof value === "string" && value.trim().length > 0 ? String(value) : fallback;
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
          node.setAttribute(k, String(v));
        }
      }
    }
    for (const child of children) {
      if (child === null || child === undefined) continue;
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else if (typeof child === "object" && typeof child.nodeType === "number") {
        node.appendChild(child);
      }
    }
    return node;
  }

  function clearNode(node) {
    node.replaceChildren();
  }

  function safeHfUrl(hfRepo) {
    if (typeof hfRepo !== "string") return null;
    const trimmed = hfRepo.trim();
    if (!trimmed || trimmed.includes("..")) return null;
    if (HF_SLUG_RE.test(trimmed)) return `https://huggingface.co/${trimmed}`;
    if (trimmed.startsWith("https://huggingface.co/")) {
      try {
        const parsed = new URL(trimmed);
        if (parsed.protocol === "https:" && parsed.hostname === "huggingface.co") {
          return parsed.href;
        }
      } catch (_) {
        return null;
      }
    }
    return null;
  }

  function fmtNum(v, decimals = 1, suffix = "") {
    if (typeof v !== "number" || !Number.isFinite(v)) return "—";
    return `${v.toFixed(decimals)}${suffix}`;
  }

  function fmtVramGib(mib, withUnit = false) {
    if (typeof mib !== "number" || !Number.isFinite(mib)) return "—";
    const gib = (mib / 1024).toFixed(2);
    return withUnit ? `${gib} GiB (${Math.round(mib)} MiB)` : gib;
  }

  function fmtDate(iso) {
    if (typeof iso !== "string" || !iso.trim()) return "—";
    const m = iso.match(/^(\d{4}-\d{2}-\d{2})/);
    return m ? m[1] : iso.slice(0, 10);
  }

  function fmtDuration(seconds) {
    if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "—";
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const mins = Math.floor(seconds / 60);
    const rem = Math.round(seconds % 60);
    return `${mins}m ${rem}s`;
  }

  function buildEngineBadge(engine) {
    const key = typeof engine === "string" ? engine : "unknown";
    const badge = el("span", { class: `engine-badge ${ENGINE_CLASS[key] || ""}` });
    const dot = el("span", { class: "engine-dot" });
    dot.style.background = ENGINE_COLOR[key] || "var(--text-subtle)";
    badge.appendChild(dot);
    badge.appendChild(document.createTextNode(key));
    return badge;
  }

  function percentile(values, p) {
    const nums = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
    if (nums.length === 0) return null;
    const rank = Math.max(0, Math.min(nums.length - 1, Math.ceil(p * nums.length) - 1));
    return nums[rank];
  }

  function resolveModelMetrics(model, category) {
    const base = model.metrics || {};
    if (category === "all") {
      return {
        mer_pct: base.mer_pct ?? null,
        code_switch_retention_pct: base.code_switch_retention_pct ?? null,
        tech_term_hit_pct: base.tech_term_hit_pct ?? null,
        p50_ms: base.p50_ms ?? null,
        p95_ms: base.p95_ms ?? null,
        rtfx: base.rtfx ?? null,
        clip_count: Array.isArray(model.clips) ? model.clips.length : null,
      };
    }

    const cat = (model.by_category && model.by_category[category]) || null;
    const catClips = (Array.isArray(model.clips) ? model.clips : []).filter((c) => c && c.category === category);

    let p95 = cat && typeof cat.p95_ms === "number" && Number.isFinite(cat.p95_ms) ? cat.p95_ms : null;
    if (p95 === null && catClips.length > 0) {
      const lats = catClips.flatMap((c) => (Array.isArray(c.latencies_ms) && c.latencies_ms.length ? c.latencies_ms : [c.p50_ms]));
      p95 = percentile(lats, 0.95);
    }

    let rtfx = cat && typeof cat.rtfx === "number" && Number.isFinite(cat.rtfx) ? cat.rtfx : null;
    if (rtfx === null && catClips.length > 0) {
      const totalDur = catClips.reduce((acc, c) => acc + (Number.isFinite(c.duration_s) ? c.duration_s : 0), 0);
      const totalLatS = catClips.reduce((acc, c) => acc + (Number.isFinite(c.p50_ms) ? c.p50_ms : 0), 0) / 1000;
      if (totalDur > 0 && totalLatS > 0) rtfx = totalDur / totalLatS;
    }

    return {
      mer_pct: cat ? (cat.mer_pct ?? null) : null,
      code_switch_retention_pct: cat ? (cat.code_switch_retention_pct ?? null) : null,
      tech_term_hit_pct: cat ? (cat.tech_term_hit_pct ?? null) : null,
      p50_ms: cat ? (cat.p50_ms ?? null) : null,
      p95_ms: p95,
      rtfx,
      clip_count: cat && typeof cat.clip_count === "number" ? cat.clip_count : catClips.length,
    };
  }

  function getSortValue(row, col) {
    const m = row.model;
    const mt = row.metrics;
    switch (col) {
      case "display_name": return strOr(m.display_name, strOr(m.model_id, "")) || null;
      case "engine": return strOr(m.engine, "") || null;
      case "precision_mode": return `${strOr(m.precision, "")} ${strOr(m.transcript_mode, "")}`.trim() || null;
      case "gpu_name": return strOr(m.gpu_name, "") || null;
      case "peak_vram_mib": return typeof m.peak_vram_mib === "number" && Number.isFinite(m.peak_vram_mib) ? m.peak_vram_mib : null;
      case "evaluated_at": return strOr(m.evaluated_at, "") || null;
      default: return typeof mt[col] === "number" && Number.isFinite(mt[col]) ? mt[col] : null;
    }
  }

  function compareRows(a, b, col, dir) {
    const va = getSortValue(a, col);
    const vb = getSortValue(b, col);
    const aNull = va === null || va === undefined || (typeof va === "number" && !Number.isFinite(va));
    const bNull = vb === null || vb === undefined || (typeof vb === "number" && !Number.isFinite(vb));
    if (aNull && bNull) return 0;
    if (aNull) return 1;
    if (bNull) return -1;

    const factor = dir === "asc" ? 1 : -1;
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * factor;
    return String(va).localeCompare(String(vb), undefined, { sensitivity: "base" }) * factor;
  }

  function computeBestByColumn(rows) {
    const best = {};
    for (const col of [...LOWER_IS_BETTER, ...HIGHER_IS_BETTER]) {
      const vals = rows.map((r) => getSortValue(r, col)).filter((v) => typeof v === "number" && Number.isFinite(v));
      if (vals.length === 0) continue;
      best[col] = LOWER_IS_BETTER.has(col) ? Math.min(...vals) : Math.max(...vals);
    }
    return best;
  }

  function renderMetricCell(value, decimals, suffix, col, bestMap, titleText) {
    const td = el("td", { class: "num", title: titleText || undefined });
    if (typeof value !== "number" || !Number.isFinite(value)) {
      td.appendChild(el("span", { class: "cell-null", title: "n/a" }, "—"));
      return td;
    }
    const text = col === "peak_vram_mib" ? fmtVramGib(value, false) : fmtNum(value, decimals, suffix);
    if (bestMap[col] !== undefined && value === bestMap[col]) {
      td.appendChild(el("span", { class: "cell-best" }, text));
    } else {
      td.textContent = text;
    }
    return td;
  }

  window.VoiceBench = {
    strOr, el, clearNode, safeHfUrl, fmtNum, fmtVramGib, fmtDate, fmtDuration,
    buildEngineBadge, percentile, resolveModelMetrics,
  };

  const state = {
    data: null,
    activeCategory: "all",
    sortCol: "mer_pct",
    sortDir: "asc",
    paretoMetric: "mer_pct",
    diffMode: "pair",
    selectedClipId: "",
    diffModelA: "",
    diffModelB: "",
    resolvedRows: [],
  };

  const els = {};

  function showBanner(message, isError = false) {
    els.statusBanner.textContent = message;
    els.statusBanner.classList.toggle("is-error", isError);
    els.statusBanner.hidden = false;
  }

  function initTheme() {
    const root = document.documentElement;
    const apply = (mode) => {
      root.setAttribute("data-theme", mode);
      els.themeLabel.textContent = mode === "dark" ? "Light mode" : "Dark mode";
      els.themeToggle.setAttribute("aria-pressed", String(mode === "dark"));
    };

    let stored = null;
    try { stored = window.localStorage.getItem("vab-theme"); } catch (_) { stored = null; }
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    apply(stored === "dark" || stored === "light" ? stored : (prefersDark ? "dark" : "light"));

    els.themeToggle.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      apply(next);
      try { window.localStorage.setItem("vab-theme", next); } catch (_) { /* ignore */ }
    });
  }

  function renderKpis() {
    const d = state.data;
    const ds = d.dataset || {};
    const hw = d.hardware || {};
    const models = Array.isArray(d.models) ? d.models : [];
    const okCount = models.filter((m) => m.status === "ok").length;
    const engines = new Set(models.map((m) => (typeof m.engine === "string" ? m.engine : "")).filter(Boolean));
    els.kpiDataset.textContent = strOr(ds.name);
    els.kpiDatasetSub.textContent = `${ds.clip_count ?? 0} clips · ${fmtDuration(ds.total_audio_s)} · ${ds.has_references ? "with references" : "blind (no refs)"}`;
    els.kpiHardware.textContent = strOr(hw.gpu_name);
    els.kpiHardwareSub.textContent = Number.isFinite(hw.gpu_vram_total_mib)
      ? `${(hw.gpu_vram_total_mib / 1024).toFixed(0)} GiB VRAM (GPU ${strOr(hw.gpu_index, "0")})`
      : "Hardware telemetry n/a";
    els.kpiModels.textContent = `${okCount} / ${models.length}`;
    els.kpiModelsSub.textContent = `${engines.size} engines (${Array.from(engines).join(", ") || "—"})`;
    els.kpiUpdated.textContent = fmtDate(d.generated_at);
    els.kpiUpdatedSub.textContent = `${strOr(d.generated_at)} · schema v${strOr(d.schema_version, "?")}`;
  }

  function getCategories() {
    const d = state.data;
    const ordered = [];
    const seen = new Set();
    const add = (cat) => {
      if (typeof cat === "string" && cat && !seen.has(cat)) { seen.add(cat); ordered.push(cat); }
    };
    const dsCats = (d.dataset && Array.isArray(d.dataset.categories)) ? d.dataset.categories : [];
    dsCats.forEach(add);
    for (const m of (d.models || [])) {
      if (m.by_category) Object.keys(m.by_category).forEach(add);
    }
    return ordered;
  }

  function clipCountForCategory(cat) {
    const models = state.data.models || [];
    if (cat === "all") return state.data.dataset ? state.data.dataset.clip_count : 0;
    for (const m of models) {
      if (m.by_category && m.by_category[cat] && typeof m.by_category[cat].clip_count === "number") {
        return m.by_category[cat].clip_count;
      }
    }
    return 0;
  }

  function renderCategoryPills() {
    clearNode(els.categoryPills);
    const categories = ["all", ...getCategories()];

    for (const cat of categories) {
      const label = cat === "all" ? "All" : cat;
      const count = clipCountForCategory(cat);
      const btn = el("button", {
        type: "button",
        role: "tab",
        class: `pill-btn${state.activeCategory === cat ? " active" : ""}`,
        "aria-selected": String(state.activeCategory === cat),
      }, label, el("span", { class: "pill-count" }, String(count)));

      btn.addEventListener("click", () => {
        state.activeCategory = cat;
        renderAll();
      });
      els.categoryPills.appendChild(btn);
    }

    const activeCount = clipCountForCategory(state.activeCategory);
    els.activeScopeNote.textContent = state.activeCategory === "all"
      ? `All categories (${activeCount} clips)`
      : `Filtered: ${state.activeCategory} (${activeCount} clips)`;
  }

  function renderTable() {
    const rows = state.resolvedRows;
    const sorted = [...rows].sort((a, b) => compareRows(a, b, state.sortCol, state.sortDir));
    const bestMap = computeBestByColumn(rows);

    for (const btn of els.sortButtons) {
      const active = btn.dataset.sort === state.sortCol;
      btn.classList.toggle("is-sorted", active);
      const th = btn.closest("th");
      if (th) th.setAttribute("aria-sort", active ? (state.sortDir === "asc" ? "ascending" : "descending") : "none");
      const ind = btn.querySelector(".sort-ind");
      if (ind) ind.textContent = active ? (state.sortDir === "asc" ? "▲" : "▼") : "⇅";
    }

    clearNode(els.tableBody);
    if (sorted.length === 0) {
      const tr = el("tr", null, el("td", { colspan: "12", class: "empty-state" }, "No model results available."));
      els.tableBody.appendChild(tr);
      return;
    }

    for (const row of sorted) {
      const m = row.model;
      const mt = row.metrics;
      const tr = el("tr");

      const modelTd = el("td", { class: "col-sticky" });
      const cellWrap = el("div", { class: "model-cell" });
      const nameRow = el("div");
      const displayName = strOr(m.display_name, strOr(m.model_id));
      const modelId = strOr(m.model_id);
      const statusText = strOr(m.status, "");
      const errText = strOr(m.error, statusText);
      const gpuText = strOr(m.gpu_name);
      const href = safeHfUrl(m.hf_repo);
      if (href) {
        nameRow.appendChild(el("a", {
          class: "model-name-link", href, target: "_blank", rel: "noopener noreferrer",
        }, displayName));
      } else {
        nameRow.appendChild(el("span", { class: "model-name" }, displayName));
      }
      if (statusText && statusText !== "ok") {
        nameRow.appendChild(el("span", { class: "status-err-pill", title: errText }, statusText));
      }
      cellWrap.appendChild(nameRow);
      cellWrap.appendChild(el("span", { class: "model-sub" }, modelId));
      modelTd.appendChild(cellWrap);
      tr.appendChild(modelTd);

      tr.appendChild(el("td", null, buildEngineBadge(m.engine)));
      tr.appendChild(el("td", null, `${strOr(m.precision)} · ${strOr(m.transcript_mode)}`));
      tr.appendChild(el("td", { class: "cell-gpu", title: strOr(m.gpu_name, "n/a") }, gpuText));

      tr.appendChild(renderMetricCell(mt.mer_pct, 2, "%", "mer_pct", bestMap));
      tr.appendChild(renderMetricCell(mt.code_switch_retention_pct, 1, "%", "code_switch_retention_pct", bestMap));
      tr.appendChild(renderMetricCell(mt.tech_term_hit_pct, 1, "%", "tech_term_hit_pct", bestMap));
      tr.appendChild(renderMetricCell(mt.p50_ms, 1, "", "p50_ms", bestMap));
      tr.appendChild(renderMetricCell(mt.p95_ms, 1, "", "p95_ms", bestMap));
      tr.appendChild(renderMetricCell(mt.rtfx, 1, "x", "rtfx", bestMap));
      tr.appendChild(renderMetricCell(
        m.peak_vram_mib,
        2,
        "",
        "peak_vram_mib",
        bestMap,
        Number.isFinite(m.peak_vram_mib) ? `${Math.round(m.peak_vram_mib)} MiB` : "n/a"
      ));
      tr.appendChild(el("td", { title: strOr(m.evaluated_at, "n/a") }, fmtDate(m.evaluated_at)));

      els.tableBody.appendChild(tr);
    }
  }

  function renderAll() {
    if (!state.data) return;
    const models = Array.isArray(state.data.models) ? state.data.models : [];
    state.resolvedRows = models.map((model) => ({
      model,
      metrics: resolveModelMetrics(model, state.activeCategory),
    }));

    renderKpis();
    renderCategoryPills();
    renderTable();
    window.VoiceBenchPareto.renderParetoChart(state, {
      chartHost: els.paretoChart,
      tooltip: els.paretoTooltip,
      legend: els.paretoLegend,
      modeNote: els.paretoModeNote,
      metricButtons: els.paretoMetricButtons,
    });
    window.VoiceBenchDiff.renderDiffViewer(state, {
      clipSelect: els.diffClipSelect,
      modelASelect: els.diffModelA,
      modelBSelect: els.diffModelB,
      modelAWrap: els.diffModelAWrap,
      modelBWrap: els.diffModelBWrap,
      refBox: els.diffRefBox,
      diffGrid: els.diffGrid,
      diffModeButtons: els.diffModeButtons,
    });
  }

  async function fetchJson(url) {
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  async function loadData() {
    let source = "./data/results.json";
    try {
      state.data = await fetchJson(source);
    } catch (_) {
      source = "../results/sample_results.json";
      try {
        state.data = await fetchJson(source);
        showBanner("Loaded fallback sample fixture from ../results/sample_results.json because ./data/results.json was unavailable.");
      } catch (err) {
        showBanner(`Could not load ./data/results.json or ../results/sample_results.json (${err.message}). Serve via HTTP or populate space/data/results.json.`, true);
        return;
      }
    }

    const models = Array.isArray(state.data.models) ? state.data.models : [];
    if (models.length === 0) {
      showBanner("Benchmark dataset loaded, but no model runs are present yet in results.json.");
    } else if (state.data.dataset && strOr(state.data.dataset.name, "").startsWith("sample-fixture") && els.statusBanner.hidden) {
      showBanner("Displaying synthetic sample fixture (sample-fixture-v0.1). Replace space/data/results.json with real benchmark runs before publishing.");
    }

    const hasRefs = Boolean(state.data.dataset && state.data.dataset.has_references);
    const anyMer = models.some((m) => m.metrics && typeof m.metrics.mer_pct === "number");
    if (!hasRefs || !anyMer) {
      state.sortCol = "p50_ms";
      state.sortDir = "asc";
      state.paretoMetric = "rtfx";
    }
    renderAll();
  }

  function bindEvents() {
    for (const btn of els.sortButtons) {
      btn.addEventListener("click", () => {
        const col = btn.dataset.sort;
        if (state.sortCol === col) {
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
        } else {
          state.sortCol = col;
          state.sortDir = HIGHER_IS_BETTER.has(col) || col === "evaluated_at" ? "desc" : "asc";
        }
        renderTable();
      });
    }

    for (const btn of els.paretoMetricButtons) {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.paretoMetric = btn.dataset.y;
        renderAll();
      });
    }

    for (const btn of els.diffModeButtons) {
      btn.addEventListener("click", () => {
        state.diffMode = btn.dataset.mode;
        renderAll();
      });
    }

    els.diffClipSelect.addEventListener("change", () => {
      state.selectedClipId = els.diffClipSelect.value;
      renderAll();
    });
    els.diffModelA.addEventListener("change", () => {
      state.diffModelA = els.diffModelA.value;
      renderAll();
    });
    els.diffModelB.addEventListener("change", () => {
      state.diffModelB = els.diffModelB.value;
      renderAll();
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    els.statusBanner = document.getElementById("status-banner");
    els.themeToggle = document.getElementById("theme-toggle");
    els.themeLabel = document.getElementById("theme-label");
    els.kpiDataset = document.getElementById("kpi-dataset");
    els.kpiDatasetSub = document.getElementById("kpi-dataset-sub");
    els.kpiHardware = document.getElementById("kpi-hardware");
    els.kpiHardwareSub = document.getElementById("kpi-hardware-sub");
    els.kpiModels = document.getElementById("kpi-models");
    els.kpiModelsSub = document.getElementById("kpi-models-sub");
    els.kpiUpdated = document.getElementById("kpi-updated");
    els.kpiUpdatedSub = document.getElementById("kpi-updated-sub");
    els.categoryPills = document.getElementById("category-pills");
    els.activeScopeNote = document.getElementById("active-scope-note");
    els.tableBody = document.getElementById("leaderboard-body");
    els.sortButtons = Array.from(document.querySelectorAll(".sort-btn"));
    els.paretoChart = document.getElementById("pareto-chart");
    els.paretoTooltip = document.getElementById("pareto-tooltip");
    els.paretoLegend = document.getElementById("pareto-legend");
    els.paretoModeNote = document.getElementById("pareto-mode-note");
    els.paretoMetricButtons = Array.from(document.querySelectorAll("#pareto-metric-switch .seg-btn"));
    els.diffClipSelect = document.getElementById("diff-clip-select");
    els.diffModelA = document.getElementById("diff-model-a");
    els.diffModelB = document.getElementById("diff-model-b");
    els.diffModelAWrap = document.getElementById("diff-model-a-wrap");
    els.diffModelBWrap = document.getElementById("diff-model-b-wrap");
    els.diffRefBox = document.getElementById("diff-reference");
    els.diffGrid = document.getElementById("diff-grid");
    els.diffModeButtons = Array.from(document.querySelectorAll("#diff-mode-switch .seg-btn"));

    initTheme();
    bindEvents();
    loadData();
  });
})();
