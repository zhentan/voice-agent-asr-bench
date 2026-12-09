(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ENGINE_COLORS = {
    vllm: "var(--eng-vllm)",
    transformers: "var(--eng-transformers)",
    "faster-whisper": "var(--eng-faster-whisper)",
    "onnx-asr": "var(--eng-onnx-asr)",
    "docker-vllm": "var(--eng-docker-vllm)",
  };

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function computeParetoFrontier(points, yLowerIsBetter) {
    const sorted = [...points].sort((a, b) => (a.x - b.x) || (yLowerIsBetter ? a.y - b.y : b.y - a.y));
    const frontier = [];
    let bestY = yLowerIsBetter ? Infinity : -Infinity;
    for (const pt of sorted) {
      const isBetter = yLowerIsBetter ? pt.y < bestY : pt.y > bestY;
      if (isBetter) {
        frontier.push(pt);
        bestY = pt.y;
      }
    }
    return frontier;
  }

  function niceBounds(values, floorZero) {
    const minRaw = Math.min(...values);
    const maxRaw = Math.max(...values);
    if (minRaw === maxRaw) {
      const pad = Math.max(Math.abs(maxRaw) * 0.2, 1);
      return [floorZero ? Math.max(0, minRaw - pad) : minRaw - pad, maxRaw + pad];
    }
    const span = maxRaw - minRaw;
    const min = floorZero ? Math.max(0, minRaw - span * 0.12) : minRaw - span * 0.12;
    const max = maxRaw + span * 0.15;
    return [min, max];
  }

  function radiusForVram(mib, maxMib) {
    if (mib === null || mib === undefined || !Number.isFinite(mib) || mib <= 0) return 9;
    const denom = Math.max(maxMib, 1024);
    const norm = Math.sqrt(mib / denom);
    return Math.round((8 + norm * 16) * 10) / 10;
  }

  function renderTooltip(tooltipEl, pt, yMetric) {
    const vb = window.VoiceBench;
    vb.clearNode(tooltipEl);

    const head = vb.el("div", { class: "tooltip-head" });
    head.appendChild(vb.el("span", { class: "tooltip-title" }, vb.strOr(pt.model.display_name, vb.strOr(pt.model.model_id))));
    if (pt.isPareto) {
      head.appendChild(vb.el("span", { class: "pareto-badge" }, "Pareto Optimal"));
    }
    tooltipEl.appendChild(head);
    tooltipEl.appendChild(vb.buildEngineBadge(pt.model.engine));

    const grid = vb.el("div", { class: "tooltip-grid" });
    const rows = [
      ["Precision / Mode", `${vb.strOr(pt.model.precision)} · ${vb.strOr(pt.model.transcript_mode)}`],
      ["GPU", vb.strOr(pt.model.gpu_name)],
      ["MER%", vb.fmtNum(pt.metrics.mer_pct, 2, "%")],
      ["Code-Switch%", vb.fmtNum(pt.metrics.code_switch_retention_pct, 1, "%")],
      ["Tech-Term%", vb.fmtNum(pt.metrics.tech_term_hit_pct, 1, "%")],
      ["p50 / p95", `${vb.fmtNum(pt.metrics.p50_ms, 1, " ms")} / ${vb.fmtNum(pt.metrics.p95_ms, 1, " ms")}`],
      ["RTFx", vb.fmtNum(pt.metrics.rtfx, 1, "x")],
      ["Peak VRAM", vb.fmtVramGib(pt.model.peak_vram_mib, true)],
      ["Plot Y-Axis", yMetric === "mer_pct" ? "MER% (↓ better)" : "RTFx (↑ better)"],
    ];
    for (const [k, v] of rows) {
      grid.appendChild(vb.el("span", { class: "tooltip-k" }, k));
      grid.appendChild(vb.el("span", { class: "tooltip-v" }, v));
    }
    tooltipEl.appendChild(grid);
    tooltipEl.hidden = false;
  }

  function renderLegend(legendEl, enginesPresent) {
    const vb = window.VoiceBench;
    vb.clearNode(legendEl);

    for (const engine of enginesPresent) {
      const item = vb.el("span", { class: "legend-item" });
      const dot = vb.el("span", { class: "engine-dot" });
      dot.style.background = ENGINE_COLORS[engine] || "var(--accent)";
      item.appendChild(dot);
      item.appendChild(document.createTextNode(engine));
      legendEl.appendChild(item);
    }

    const frontierItem = vb.el("span", { class: "legend-item" });
    frontierItem.appendChild(vb.el("span", { class: "legend-line" }));
    frontierItem.appendChild(document.createTextNode("Pareto frontier"));
    legendEl.appendChild(frontierItem);

    const vramItem = vb.el("span", { class: "legend-item" });
    vramItem.appendChild(document.createTextNode("Bubble radius ∝ √Peak VRAM (dashed = VRAM n/a)"));
    legendEl.appendChild(vramItem);
  }

  function rectsOverlap(a, b) {
    return a.x1 < b.x2 && a.x2 > b.x1 && a.y1 < b.y2 && a.y2 > b.y1;
  }

  function placeLabels(pointMeta, bounds) {
    const placed = [];
    const labelH = 15;
    const bubbleBoxes = pointMeta.map((m) => ({
      x1: m.cx - m.r - 3,
      y1: m.cy - m.r - 3,
      x2: m.cx + m.r + 3,
      y2: m.cy + m.r + 3,
    }));

    return pointMeta.map((m, idx) => {
      const w = Math.max(42, m.labelText.length * 6.3 + 8);
      const nearRight = m.cx > bounds.x1 + (bounds.x2 - bounds.x1) * 0.68;
      const base = nearRight
        ? [
            { x: m.cx - m.r - 7, y: m.cy + 4, anchor: "end", cost: 0 },
            { x: m.cx - m.r - 7, y: m.cy - m.r - 8, anchor: "end", cost: 1 },
            { x: m.cx - m.r - 7, y: m.cy + m.r + 15, anchor: "end", cost: 2 },
            { x: m.cx, y: m.cy - m.r - 9, anchor: "middle", cost: 3 },
            { x: m.cx, y: m.cy + m.r + 16, anchor: "middle", cost: 4 },
            { x: m.cx + m.r + 7, y: m.cy + 4, anchor: "start", cost: 5 },
          ]
        : [
            { x: m.cx + m.r + 7, y: m.cy + 4, anchor: "start", cost: 0 },
            { x: m.cx, y: m.cy - m.r - 9, anchor: "middle", cost: 1 },
            { x: m.cx, y: m.cy + m.r + 16, anchor: "middle", cost: 2 },
            { x: m.cx - m.r - 7, y: m.cy + 4, anchor: "end", cost: 3 },
            { x: m.cx + m.r + 7, y: m.cy - m.r - 8, anchor: "start", cost: 4 },
            { x: m.cx + m.r + 7, y: m.cy + m.r + 15, anchor: "start", cost: 5 },
            { x: m.cx - m.r - 7, y: m.cy - m.r - 8, anchor: "end", cost: 6 },
            { x: m.cx - m.r - 7, y: m.cy + m.r + 15, anchor: "end", cost: 7 },
          ];
      const nudged = [];
      for (const dy of [-24, 24, -42, 42, -60, 60]) {
        const anchor = nearRight ? "end" : "start";
        const lx = nearRight ? m.cx - m.r - 9 : m.cx + m.r + 9;
        nudged.push({ x: lx, y: m.cy + dy, anchor, cost: 10 + Math.abs(dy) * 0.1 });
      }

      let best = null;
      for (const cand of [...base, ...nudged]) {
        const x1 = cand.anchor === "end" ? cand.x - w : cand.anchor === "middle" ? cand.x - w / 2 : cand.x;
        const x2 = x1 + w;
        const y1 = cand.y - labelH + 3;
        const y2 = cand.y + 3;
        const box = { x1, y1, x2, y2 };
        let penalty = cand.cost;
        if (x1 < bounds.x1 || x2 > bounds.x2 || y1 < bounds.y1 || y2 > bounds.y2) penalty += 1000;
        for (const prev of placed) {
          if (rectsOverlap(box, prev)) penalty += 500;
        }
        for (let b = 0; b < bubbleBoxes.length; b += 1) {
          if (b !== idx && rectsOverlap(box, bubbleBoxes[b])) penalty += 200;
        }
        if (!best || penalty < best.penalty) {
          best = { ...cand, box, penalty };
        }
      }
      placed.push(best.box);
      return best;
    });
  }

  function renderParetoChart(state, els) {
    const vb = window.VoiceBench;
    vb.clearNode(els.chartHost);
    els.tooltip.hidden = true;

    const rows = state.resolvedRows || [];
    const hasRefs = Boolean(state.data && state.data.dataset && state.data.dataset.has_references);
    const anyMer = rows.some((r) => typeof r.metrics.mer_pct === "number" && Number.isFinite(r.metrics.mer_pct));

    let effectiveY = state.paretoMetric;
    let fallbackReason = "";
    if (!hasRefs || !anyMer) {
      effectiveY = "rtfx";
      fallbackReason = !hasRefs
        ? "Dataset has no reference transcripts (has_references = false) — automatically plotting Speed (RTFx) vs Latency (p50 ms)."
        : "No MER% values available in this slice — plotting Speed (RTFx) vs Latency (p50 ms).";
    }

    for (const btn of els.metricButtons) {
      const isMerBtn = btn.dataset.y === "mer_pct";
      btn.disabled = isMerBtn && (!hasRefs || !anyMer);
      btn.classList.toggle("active", btn.dataset.y === effectiveY);
    }

    if (fallbackReason) {
      els.modeNote.textContent = fallbackReason;
      els.modeNote.hidden = false;
    } else {
      els.modeNote.hidden = true;
    }

    const yLowerIsBetter = effectiveY === "mer_pct";
    const points = rows
      .filter((r) => Number.isFinite(r.metrics.p50_ms) && Number.isFinite(r.metrics[effectiveY]))
      .map((r) => ({
        model: r.model,
        metrics: r.metrics,
        x: r.metrics.p50_ms,
        y: r.metrics[effectiveY],
        vram: r.model.peak_vram_mib,
        isPareto: false,
      }));

    if (points.length === 0) {
      els.chartHost.appendChild(vb.el("div", { class: "empty-state" }, "Not enough numeric latency/metric points to render Pareto chart."));
      vb.clearNode(els.legend);
      return;
    }

    const frontier = computeParetoFrontier(points, yLowerIsBetter);
    const frontierIds = new Set(frontier.map((p) => p.model.model_id));
    for (const pt of points) pt.isPareto = frontierIds.has(pt.model.model_id);

    const width = 820;
    const height = 400;
    const pad = { top: 28, right: 42, bottom: 54, left: 68 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const [xMin, xMax] = niceBounds(points.map((p) => p.x), true);
    const [yMin, yMax] = niceBounds(points.map((p) => p.y), true);
    const maxVram = Math.max(...points.map((p) => (Number.isFinite(p.vram) ? p.vram : 0)), 4096);

    const sx = (v) => pad.left + ((v - xMin) / (xMax - xMin || 1)) * plotW;
    const sy = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin || 1)) * plotH;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Pareto scatter plot of p50 latency versus ${effectiveY === "mer_pct" ? "MER percent" : "RTFx"}`,
    });

    const ticks = 5;
    for (let i = 0; i <= ticks; i += 1) {
      const frac = i / ticks;
      const gx = pad.left + frac * plotW;
      const xv = xMin + frac * (xMax - xMin);
      svg.appendChild(svgEl("line", { x1: gx, y1: pad.top, x2: gx, y2: pad.top + plotH, stroke: "var(--grid-line)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: gx, y: pad.top + plotH + 20, "text-anchor": "middle", fill: "var(--text-subtle)", "font-size": 11, "font-family": "var(--font-mono)" }, Math.round(xv)));

      const gy = pad.top + plotH - frac * plotH;
      const yv = yMin + frac * (yMax - yMin);
      svg.appendChild(svgEl("line", { x1: pad.left, y1: gy, x2: pad.left + plotW, y2: gy, stroke: "var(--grid-line)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: pad.left - 10, y: gy + 4, "text-anchor": "end", fill: "var(--text-subtle)", "font-size": 11, "font-family": "var(--font-mono)" }, yv.toFixed(effectiveY === "mer_pct" ? 1 : 0)));
    }

    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + plotH, x2: pad.left + plotW, y2: pad.top + plotH, stroke: "var(--border-strong)", "stroke-width": 1.2 }));
    svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: pad.top + plotH, stroke: "var(--border-strong)", "stroke-width": 1.2 }));

    svg.appendChild(svgEl("text", { x: pad.left + plotW / 2, y: height - 10, "text-anchor": "middle", fill: "var(--text-muted)", "font-size": 12, "font-weight": 600 }, "p50 Latency (ms) — lower is better ←"));
    svg.appendChild(svgEl("text", {
      x: 18,
      y: pad.top + plotH / 2,
      transform: `rotate(-90 18 ${pad.top + plotH / 2})`,
      "text-anchor": "middle",
      fill: "var(--text-muted)",
      "font-size": 12,
      "font-weight": 600,
    }, effectiveY === "mer_pct" ? "MER (%) — lower is better ↓" : "Speed (RTFx) — higher is better ↑"));

    if (frontier.length >= 2) {
      const polyPts = frontier.map((p) => `${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polyline", {
        points: polyPts,
        fill: "none",
        stroke: "var(--frontier)",
        "stroke-width": 2.2,
        "stroke-dasharray": "6 4",
        opacity: 0.9,
      }));
    }

    const pointMeta = points.map((pt) => ({
      pt,
      cx: sx(pt.x),
      cy: sy(pt.y),
      r: radiusForVram(pt.vram, maxVram),
      color: ENGINE_COLORS[pt.model.engine] || "var(--accent)",
      vramMissing: !Number.isFinite(pt.vram),
      labelText: vb.strOr(pt.model.display_name, vb.strOr(pt.model.model_id)),
    }));

    for (const meta of pointMeta) {
      const { pt, cx, cy, r, color, vramMissing, labelText } = meta;
      const g = svgEl("g", {
        class: "pareto-point",
        tabindex: "0",
        role: "button",
        "aria-label": `${labelText}, p50 ${pt.x} ms, ${effectiveY} ${pt.y}`,
      });

      g.appendChild(svgEl("circle", {
        class: "point-halo",
        cx,
        cy,
        r: r + 6,
        fill: color,
        opacity: pt.isPareto ? 0.16 : 0,
      }));

      g.appendChild(svgEl("circle", {
        cx,
        cy,
        r,
        fill: color,
        "fill-opacity": vramMissing ? 0.35 : 0.72,
        stroke: pt.isPareto ? "var(--frontier)" : color,
        "stroke-width": pt.isPareto ? 2.4 : 1.6,
        "stroke-dasharray": vramMissing ? "3 2" : null,
      }));

      const show = () => renderTooltip(els.tooltip, pt, effectiveY);
      const hide = () => { els.tooltip.hidden = true; };
      g.addEventListener("mouseenter", show);
      g.addEventListener("focus", show);
      g.addEventListener("mouseleave", hide);
      g.addEventListener("blur", hide);
      g.addEventListener("click", show);

      svg.appendChild(g);
    }

    const placements = placeLabels(pointMeta, {
      x1: pad.left + 2,
      y1: pad.top + 2,
      x2: width - 6,
      y2: pad.top + plotH - 2,
    });
    for (let i = 0; i < pointMeta.length; i += 1) {
      const { pt, cx, cy, labelText } = pointMeta[i];
      const pl = placements[i];
      if (Math.abs(pl.y - (cy + 4)) > 14) {
        svg.appendChild(svgEl("line", {
          x1: cx,
          y1: cy,
          x2: pl.x,
          y2: pl.y - 3,
          stroke: "var(--text-subtle)",
          "stroke-width": 1,
          "stroke-dasharray": "2 2",
          opacity: 0.45,
          "pointer-events": "none",
        }));
      }
      svg.appendChild(svgEl("text", {
        x: pl.x,
        y: pl.y,
        "text-anchor": pl.anchor,
        fill: "var(--text)",
        "font-size": 11,
        "font-weight": pt.isPareto ? 700 : 500,
        "pointer-events": "none",
      }, labelText));
    }

    els.chartHost.appendChild(svg);
    const enginesPresent = Array.from(new Set(points.map((p) => (typeof p.model.engine === "string" ? p.model.engine : "")).filter(Boolean)));
    renderLegend(els.legend, enginesPresent);
  }

  window.VoiceBenchPareto = {
    computeParetoFrontier,
    renderParetoChart,
  };
})();
