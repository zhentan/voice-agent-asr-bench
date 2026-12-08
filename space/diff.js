(function () {
  "use strict";

  const MAX_DP_CELLS = 250000;
  const MAX_DIFF_CELLS = MAX_DP_CELLS;
  const MAX_RENDER_TOKENS = 4000;
  const HAN_CODEPOINT_RANGES = [
    [0x2e80, 0x2e99], [0x2e9b, 0x2ef3], [0x2f00, 0x2fd5],
    [0x3005, 0x3005], [0x3007, 0x3007], [0x3021, 0x3029], [0x3038, 0x303b],
    [0x3400, 0x4dbf], [0x4e00, 0x9fff], [0xf900, 0xfaff], [0x16fe3, 0x16fe3],
    [0x20000, 0x2a6df], [0x2a700, 0x2b73f], [0x2b740, 0x2b81f],
    [0x2b820, 0x2ceaf], [0x2ceb0, 0x2ebef], [0x2ebf0, 0x2ee5f],
    [0x2f800, 0x2fa1f], [0x30000, 0x3134f], [0x31350, 0x323af],
  ];
  const SEP_CHAR_RE = /^[\p{P}\p{S}\p{C}\p{Z}\s]$/u;
  const WORD_CHAR_RE = /^[\p{L}\p{N}\p{M}]$/u;

  function isHanCodePoint(cp) {
    if (typeof cp !== "number") return false;
    for (const [lo, hi] of HAN_CODEPOINT_RANGES) {
      if (cp < lo) return false;
      if (cp <= hi) return true;
    }
    return false;
  }

  function safeStr(value, fallback = "") {
    return typeof value === "string" && value.length > 0 ? String(value) : fallback;
  }

  function tokenizeMixed(text) {
    if (typeof text !== "string" || !text) return [];
    const normalized = text.normalize("NFKC");
    const tokens = [];
    let word = "";

    const flushWord = () => {
      if (!word) return;
      tokens.push({ raw: word, key: word.toLowerCase(), isCjk: false });
      word = "";
    };

    for (const ch of normalized) {
      const cp = ch.codePointAt(0);
      if (isHanCodePoint(cp)) {
        flushWord();
        tokens.push({ raw: ch, key: ch.toLowerCase(), isCjk: true });
      } else if (SEP_CHAR_RE.test(ch)) {
        flushWord();
      } else if (WORD_CHAR_RE.test(ch)) {
        word += ch;
      } else {
        flushWord();
      }
    }
    flushWord();
    return tokens;
  }

  function computeTokenDiff(refText, hypText) {
    const ref = tokenizeMixed(refText);
    const hyp = tokenizeMixed(hypText);
    const m = ref.length;
    const n = hyp.length;

    if (
      (m + 1) * (n + 1) > MAX_DP_CELLS ||
      Math.max(m, n) > MAX_RENDER_TOKENS ||
      m + n > MAX_RENDER_TOKENS
    ) {
      return { skipped: true, reason: "Transcript too long for token diff" };
    }

    const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
    for (let i = 0; i <= m; i += 1) dp[i][0] = i;
    for (let j = 0; j <= n; j += 1) dp[0][j] = j;

    for (let i = 1; i <= m; i += 1) {
      for (let j = 1; j <= n; j += 1) {
        const cost = ref[i - 1].key === hyp[j - 1].key ? 0 : 1;
        const delCost = dp[i - 1][j] + 1;
        const insCost = dp[i][j - 1] + 1;
        const subCost = dp[i - 1][j - 1] + cost;
        dp[i][j] = Math.min(subCost, delCost, insCost);
      }
    }

    const ops = [];
    let i = m;
    let j = n;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0) {
        const match = ref[i - 1].key === hyp[j - 1].key;
        const cost = match ? 0 : 1;
        if (dp[i][j] === dp[i - 1][j - 1] + cost) {
          ops.push(match
            ? { type: "eq", tok: hyp[j - 1] }
            : { type: "sub", ref: ref[i - 1], hyp: hyp[j - 1] });
          i -= 1;
          j -= 1;
          continue;
        }
      }
      if (i > 0 && dp[i][j] === dp[i - 1][j] + 1) {
        ops.push({ type: "del", ref: ref[i - 1] });
        i -= 1;
      } else {
        ops.push({ type: "ins", hyp: hyp[j - 1] });
        j -= 1;
      }
    }
    ops.reverse();
    return ops;
  }

  function needsSpace(prevIsCjk, nextIsCjk) {
    if (prevIsCjk === null) return false;
    return !(prevIsCjk && nextIsCjk);
  }

  function renderDiffTokens(container, refText, hypText, hasReference) {
    const vb = window.VoiceBench;
    vb.clearNode(container);

    const safeHyp = safeStr(hypText, "");
    const safeRef = safeStr(refText, "");

    if (!safeHyp) {
      container.appendChild(vb.el("span", { class: "cell-null" }, "(empty hypothesis)"));
      return;
    }

    if (!hasReference || !safeRef) {
      container.appendChild(document.createTextNode(safeHyp));
      return;
    }

    const diffResult = computeTokenDiff(safeRef, safeHyp);
    if (
      (diffResult && !Array.isArray(diffResult) && diffResult.skipped) ||
      (Array.isArray(diffResult) && diffResult.length > MAX_RENDER_TOKENS)
    ) {
      const reason =
        diffResult && !Array.isArray(diffResult)
          ? safeStr(diffResult.reason, "Transcript too long for token diff")
          : "Transcript too long for token diff";
      const notice = vb.el(
        "div",
        { class: "diff-skip-notice", role: "status" },
        vb.el("span", { class: "diff-skip-badge" }, "Plain text"),
        reason
      );
      container.appendChild(notice);
      container.appendChild(vb.el("div", { class: "diff-plain-text" }, safeHyp));
      return;
    }

    let prevIsCjk = null;
    for (const op of diffResult) {
      const displayTok = op.type === "eq" ? op.tok : (op.hyp || op.ref);
      if (needsSpace(prevIsCjk, displayTok.isCjk)) {
        container.appendChild(document.createTextNode(" "));
      }

      if (op.type === "eq") {
        container.appendChild(vb.el("span", { class: "tok-eq" }, op.tok.raw));
      } else if (op.type === "ins") {
        container.appendChild(vb.el("span", { class: "tok-ins", title: "Insertion" }, op.hyp.raw));
      } else if (op.type === "del") {
        container.appendChild(vb.el("span", { class: "tok-del", title: "Deletion" }, op.ref.raw));
      } else {
        const subWrap = vb.el("span", { class: "tok-sub", title: "Substitution" });
        subWrap.appendChild(vb.el("span", { class: "tok-sub-ref" }, op.ref.raw));
        subWrap.appendChild(vb.el("span", { class: "tok-sub-arrow", "aria-hidden": "true" }, "→"));
        subWrap.appendChild(vb.el("span", { class: "tok-sub-hyp" }, op.hyp.raw));
        container.appendChild(subWrap);
      }

      prevIsCjk = displayTok.isCjk;
    }
  }

  function collectClipsForCategory(models, category) {
    const byId = new Map();
    for (const model of models) {
      const clips = Array.isArray(model.clips) ? model.clips : [];
      for (const clip of clips) {
        const clipId = clip ? safeStr(clip.id, "") : "";
        if (!clipId) continue;
        const clipCat = safeStr(clip.category, "uncategorized");
        if (category !== "all" && clipCat !== category) continue;
        if (!byId.has(clipId)) {
          byId.set(clipId, {
            id: clipId,
            category: clipCat,
            language: safeStr(clip.language, "—"),
            duration_s: clip.duration_s,
            reference: safeStr(clip.reference, ""),
          });
        }
      }
    }
    return Array.from(byId.values());
  }

  function syncSelectOptions(selectEl, options, currentValue) {
    const vb = window.VoiceBench;
    vb.clearNode(selectEl);
    for (const opt of options) {
      selectEl.appendChild(vb.el("option", { value: opt.value }, opt.label));
    }
    const valid = options.some((o) => o.value === currentValue);
    const nextValue = valid ? currentValue : (options[0] ? options[0].value : "");
    selectEl.value = nextValue;
    return nextValue;
  }

  function buildDiffCard(model, clip, refInfo, hasReferences) {
    const vb = window.VoiceBench;
    const card = vb.el("article", { class: "diff-card" });

    const head = vb.el("div", { class: "diff-card-head" });
    const titleWrap = vb.el("div", { class: "model-cell" });
    const modelLabel = safeStr(model.display_name, safeStr(model.model_id, "—"));
    titleWrap.appendChild(vb.el("span", { class: "model-name" }, modelLabel));
    titleWrap.appendChild(vb.buildEngineBadge(model.engine));
    head.appendChild(titleWrap);

    const badges = vb.el("div", { class: "diff-card-badges" });
    if (clip) {
      badges.appendChild(vb.el("span", { class: "meta-pill" }, `MER ${vb.fmtNum(clip.mer_pct, 2, "%")}`));
      badges.appendChild(vb.el("span", { class: "meta-pill" }, `p50 ${vb.fmtNum(clip.p50_ms, 1, " ms")}`));
      if (typeof clip.term_total === "number" && clip.term_total > 0) {
        const hits = typeof clip.term_hits === "number" ? clip.term_hits : "—";
        badges.appendChild(vb.el("span", { class: "meta-pill" }, `Terms ${hits}/${clip.term_total}`));
      }
      if (clip.code_switch_retained !== null && clip.code_switch_retained !== undefined) {
        badges.appendChild(
          vb.el("span", { class: "meta-pill" }, clip.code_switch_retained ? "CS ✓" : "CS ✗")
        );
      }
    } else {
      badges.appendChild(vb.el("span", { class: "meta-pill" }, "No clip record"));
    }
    head.appendChild(badges);
    card.appendChild(head);

    const body = vb.el("div", { class: "diff-transcript" });
    if (!clip) {
      body.appendChild(vb.el("span", { class: "cell-null" }, "This model did not record this clip."));
    } else {
      const refText = safeStr(clip.reference, safeStr(refInfo.reference, ""));
      const hypText = safeStr(clip.hypothesis, "");
      renderDiffTokens(body, refText, hypText, hasReferences && Boolean(refText));
    }
    card.appendChild(body);
    return card;
  }

  function renderDiffViewer(state, els) {
    const vb = window.VoiceBench;
    const models = state.data && Array.isArray(state.data.models) ? state.data.models : [];
    const hasRefs = Boolean(state.data && state.data.dataset && state.data.dataset.has_references);
    const clips = collectClipsForCategory(models, state.activeCategory);

    const clipOpts = clips.map((c) => {
      const snippet = c.reference.slice(0, 48);
      const suffix = snippet ? ` — ${snippet}${c.reference.length > 48 ? "…" : ""}` : "";
      return { value: c.id, label: `[${c.category}] ${c.id}${suffix}` };
    });
    state.selectedClipId = syncSelectOptions(els.clipSelect, clipOpts, state.selectedClipId);

    const modelOpts = models.map((m) => {
      const id = safeStr(m.model_id, "");
      const label = safeStr(m.display_name, id || "—");
      const eng = safeStr(m.engine, "unknown");
      return { value: id, label: `${label} (${eng})` };
    });
    state.diffModelA = syncSelectOptions(els.modelASelect, modelOpts, state.diffModelA);
    const fallbackB = modelOpts[1] ? modelOpts[1].value : (modelOpts[0] ? modelOpts[0].value : "");
    state.diffModelB = syncSelectOptions(els.modelBSelect, modelOpts, state.diffModelB || fallbackB);

    const isPair = state.diffMode === "pair";
    els.modelAWrap.hidden = !isPair;
    els.modelBWrap.hidden = !isPair;
    for (const btn of els.diffModeButtons) {
      btn.classList.toggle("active", btn.dataset.mode === state.diffMode);
    }

    vb.clearNode(els.refBox);
    vb.clearNode(els.diffGrid);

    const activeClip = clips.find((c) => c.id === state.selectedClipId);
    if (!activeClip || models.length === 0) {
      els.refBox.appendChild(vb.el("div", { class: "empty-state" }, "No clips available for this category."));
      return;
    }

    const metaRow = vb.el("div", { class: "diff-ref-meta" });
    metaRow.appendChild(vb.el("span", { class: "meta-pill" }, `id: ${activeClip.id}`));
    metaRow.appendChild(vb.el("span", { class: "meta-pill" }, `category: ${activeClip.category}`));
    metaRow.appendChild(vb.el("span", { class: "meta-pill" }, `lang: ${activeClip.language}`));
    metaRow.appendChild(vb.el("span", { class: "meta-pill" }, `dur: ${vb.fmtNum(activeClip.duration_s, 2, "s")}`));
    els.refBox.appendChild(metaRow);

    const refText = hasRefs && activeClip.reference
      ? activeClip.reference
      : "Reference transcript not provided (blind mode — displaying raw hypotheses).";
    els.refBox.appendChild(vb.el("p", { class: "diff-ref-text" }, refText));

    const chosenModels = isPair
      ? [models.find((m) => m.model_id === state.diffModelA), models.find((m) => m.model_id === state.diffModelB)]
          .filter(Boolean)
          .filter((m, idx, arr) => arr.findIndex((x) => x.model_id === m.model_id) === idx)
      : models;

    for (const model of chosenModels) {
      const clipRec = (Array.isArray(model.clips) ? model.clips : []).find((c) => c && c.id === activeClip.id);
      els.diffGrid.appendChild(buildDiffCard(model, clipRec, activeClip, hasRefs));
    }
  }

  window.VoiceBenchDiff = {
    MAX_DP_CELLS,
    MAX_DIFF_CELLS,
    MAX_RENDER_TOKENS,
    HAN_CODEPOINT_RANGES,
    isHanCodePoint,
    tokenizeMixed,
    computeTokenDiff,
    renderDiffTokens,
    renderDiffViewer,
  };
})();
