(function () {
  "use strict";

  const CJK_RE = /[\u4e00-\u9fff]/;
  const TOKEN_RE = /[\u4e00-\u9fff]|[A-Za-z0-9]+(?:[._'-][A-Za-z0-9]+)*/g;

  function tokenizeMixed(text) {
    if (!text) return [];
    const normalized = String(text).normalize("NFKC");
    const raw = normalized.match(TOKEN_RE) || [];
    return raw.map((tok) => ({ raw: tok, key: tok.toLowerCase(), isCjk: CJK_RE.test(tok) }));
  }

  function computeTokenDiff(refText, hypText) {
    const ref = tokenizeMixed(refText);
    const hyp = tokenizeMixed(hypText);
    const m = ref.length;
    const n = hyp.length;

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

    if (!hypText) {
      container.appendChild(vb.el("span", { class: "cell-null" }, "(empty hypothesis)"));
      return;
    }

    if (!hasReference || !refText) {
      container.appendChild(document.createTextNode(hypText));
      return;
    }

    const ops = computeTokenDiff(refText, hypText);
    let prevIsCjk = null;

    for (const op of ops) {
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
        if (!clip || !clip.id) continue;
        if (category !== "all" && clip.category !== category) continue;
        if (!byId.has(clip.id)) {
          byId.set(clip.id, {
            id: clip.id,
            category: clip.category || "uncategorized",
            language: clip.language || "—",
            duration_s: clip.duration_s,
            reference: clip.reference || "",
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
    titleWrap.appendChild(vb.el("span", { class: "model-name" }, model.display_name || model.model_id));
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
      const refText = clip.reference || refInfo.reference || "";
      renderDiffTokens(body, refText, clip.hypothesis || "", hasReferences && Boolean(refText));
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
      const snippet = (c.reference || "").slice(0, 48);
      const suffix = snippet ? ` — ${snippet}${c.reference.length > 48 ? "…" : ""}` : "";
      return { value: c.id, label: `[${c.category}] ${c.id}${suffix}` };
    });
    state.selectedClipId = syncSelectOptions(els.clipSelect, clipOpts, state.selectedClipId);

    const modelOpts = models.map((m) => ({
      value: m.model_id,
      label: `${m.display_name || m.model_id} (${m.engine})`,
    }));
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
    tokenizeMixed,
    computeTokenDiff,
    renderDiffViewer,
  };
})();
