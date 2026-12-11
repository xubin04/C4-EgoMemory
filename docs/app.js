(function () {
  "use strict";

  const DATA = window.EGOMEMORY_DATA || { clips: [], predictions: [], metrics: [] };
  const clipMap = new Map(DATA.clips.map(c => [c.id, c]));

  const MIN_TIME = DATA.clips.length ? Math.floor(DATA.clips[0].start) : 40182;
  const MAX_TIME = DATA.clips.length ? Math.ceil(DATA.clips[DATA.clips.length - 1].end) : 44280;

  let activeTab = "memory";
  let memoryMode = "M2";
  let clarPolicy = "C2";
  let queryTime = 41720;
  let currentScenKey = "coffee";
  let activeQid = "1";

  const MODE_DESCRIPTIONS = {
    M0: "Current frame only: fastest (~2.9s), no access to historical clips.",
    M1: "Uniformly samples 64 historical frames: high latency (~19.8s) and token cost (~19.6k).",
    M2: "Default EgoRAG: coarse-to-fine Day -> Hour -> Top-3 30s clips (~5.4s, ~9.4k tokens).",
    "M2+": "Event-aware EgoRAG fusion: boosts recall (70%) on first/last/count queries."
  };

  const CLAR_SCENARIOS = {
    coffee: {
      q: "How much is that coffee bag?",
      time: "08:00",
      ambiguous: true,
      candidates: [
        { id: "coffee_red", desc: "Red coffee bag", detail: "Observed on kitchen counter at 08:00 (price tag: 15 RMB)", answer: "The red coffee bag costs 15 RMB (observed at 08:00)." },
        { id: "coffee_blue", desc: "Blue coffee bag", detail: "Observed beside the red bag at 08:00 (price tag: 22 RMB)", answer: "The blue coffee bag costs 22 RMB (observed at 08:00)." }
      ]
    },
    mug: {
      q: "Whose mug is that on the table?",
      time: "11:15",
      ambiguous: true,
      candidates: [
        { id: "mug_white", desc: "White ceramic mug on the left", detail: "Used by Alice during the morning meeting (11:12)", answer: "The white ceramic mug on the left belongs to Alice." },
        { id: "mug_black", desc: "Black travel mug near the laptop", detail: "Placed by Jake beside the laptop (11:15)", answer: "The black travel mug near the laptop belongs to Jake." }
      ]
    },
    single: {
      q: "What color is that mug on the desk?",
      time: "05:10",
      ambiguous: false,
      candidates: [
        { id: "mug_only", desc: "White ceramic mug (only mug present)", detail: "Unique mug grounded on the desk at 05:10", answer: "The mug on the desk is white." }
      ]
    }
  };

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtClock(sec) {
    const s = Math.max(0, Math.floor(sec));
    const hh = String(Math.floor(s / 3600)).padStart(2, "0");
    const mm = String(Math.floor((s % 3600) / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${hh}:${mm}:${ss}`;
  }

  function pastClips() {
    return DATA.clips.filter(c => c.end <= queryTime);
  }

  const STOPWORDS = new Set([
    "who", "what", "where", "when", "which", "why", "how",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
    "on", "in", "at", "to", "for", "of", "with", "by", "from", "about", "into",
    "that", "this", "these", "those", "it", "its", "or", "and", "but", "if",
    "used", "use", "brought", "bring", "mentioned", "worked", "get", "put"
  ]);

  function tokenize(text) {
    return (text || "").toLowerCase().match(/[a-z0-9_]+|[\u4e00-\u9fff]/g) || [];
  }

  function extractQueryTokens(query) {
    const raw = tokenize(query);
    const filtered = raw.filter(t => !STOPWORDS.has(t));
    return filtered.length ? filtered : raw;
  }

  function highlightText(text, keywords) {
    const safe = escapeHtml(text);
    if (!keywords || !keywords.length) return safe;
    const unique = [...new Set(keywords.filter(k => k.length >= 2 || /[\u4e00-\u9fff]/.test(k)))];
    if (!unique.length) return safe;
    const parts = unique.map(k => {
      const esc = k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return /^[a-z0-9_]+$/i.test(k) ? `\\b${esc}\\b` : esc;
    });
    const re = new RegExp(`(${parts.join("|")})`, "gi");
    return safe.replace(re, "<mark>$1</mark>");
  }

  function bm25Top3(query, pool) {
    const qTokens = extractQueryTokens(query);
    if (!qTokens.length || !pool.length) return [];
    const docs = pool.map(c => ({
      clip: c,
      tokens: tokenize((c.caption || "") + " " + (c.transcript || ""))
    }));
    const avgdl = docs.reduce((a, d) => a + d.tokens.length, 0) / docs.length || 1;
    const df = {};
    for (const d of docs) {
      const seen = new Set(d.tokens);
      for (const t of seen) df[t] = (df[t] || 0) + 1;
    }
    const N = docs.length;
    const k1 = 1.5;
    const b = 0.75;
    const scored = docs.map(d => {
      const tf = {};
      for (const t of d.tokens) tf[t] = (tf[t] || 0) + 1;
      let score = 0;
      for (const qt of qTokens) {
        if (!tf[qt]) continue;
        const idf = Math.log(1 + (N - (df[qt] || 0) + 0.5) / ((df[qt] || 0) + 0.5));
        score += (idf * tf[qt] * (k1 + 1)) / (tf[qt] + k1 * (1 - b + (b * d.tokens.length) / avgdl));
      }
      return { clip: d.clip, score };
    });
    scored.sort((a, b) => b.score - a.score);
    return scored.filter(s => s.score > 0).slice(0, 3);
  }

  function renderEvidence(clipsToShow, label, keywords, focusId) {
    const el = document.getElementById("evidenceList");
    if (!clipsToShow.length) {
      el.innerHTML = `<div class="ev-subtitle">${escapeHtml(label)}</div>
        <div class="tip-banner" style="margin-top:4px;">No accessible past clips match at or before <code>${fmtClock(queryTime)}</code>. Scrub the clock later to unlock future clips.</div>`;
      return;
    }
    el.innerHTML =
      `<div class="ev-subtitle">${escapeHtml(label)}</div>` +
      clipsToShow
        .map((c, idx) => {
          const snippet = (c.caption || "").slice(0, 260) + ((c.caption || "").length > 260 ? "..." : "");
          const isFocus = focusId && c.id === focusId;
          const timeLabel = c.timeLabel ? escapeHtml(c.timeLabel) : `${fmtClock(c.start)} – ${fmtClock(c.end)}`;
          return `
            <div class="ev-card${isFocus ? " ev-focus" : ""}">
              <div class="ev-head">
                <span>#${idx + 1} ${escapeHtml(c.id)}</span>
                <span class="ev-time">${timeLabel}</span>
              </div>
              <div>${highlightText(snippet, keywords)}</div>
              ${c.transcript ? `<details><summary>Expand aligned transcript</summary><pre>${highlightText(c.transcript, keywords)}</pre></details>` : ""}
            </div>`;
        })
        .join("");
  }

  function updateClockUI(refreshEvidence) {
    const avail = pastClips();
    const total = DATA.clips.length;
    const locked = Math.max(0, total - avail.length);
    const pct = Math.max(0, Math.min(100, ((queryTime - MIN_TIME) / Math.max(1, MAX_TIME - MIN_TIME)) * 100));

    document.getElementById("clockDisplay").textContent = fmtClock(queryTime);
    document.getElementById("clipCountDisplay").textContent = `${avail.length} / ${total} accessible`;
    document.getElementById("timelinePast").style.width = `${pct.toFixed(1)}%`;
    document.getElementById("timelineMarker").style.left = `${pct.toFixed(1)}%`;
    document.getElementById("legendPast").textContent = `Past accessible: ${avail.length} clips`;
    document.getElementById("legendFuture").textContent = `Future locked: ${locked} clips`;

    if (refreshEvidence && activeTab === "memory") {
      runMemoryQuery(document.getElementById("queryInput").value);
    }
  }

  function runMemoryQuery(rawQuery) {
    const q = (rawQuery || "").trim() || "screwdriver";
    const chat = document.getElementById("memoryChat");
    const avail = pastClips();
    const qTokens = extractQueryTokens(q);
    let botHtml = "";

    if (memoryMode === "M0") {
      const cur = avail[avail.length - 1];
      botHtml = `
        <div class="msg msg-bot">
          <strong>[M0 · Current Frame Only]</strong> Inspects only the current clip at <code>${fmtClock(queryTime)}</code>. Earlier events before this timestamp are unavailable.
          <div class="msg-meta">
            <span class="stat-chip">~2.87 s</span>
            <span class="stat-chip">~598 tok</span>
            <span class="stat-chip">100% no-future</span>
          </div>
        </div>`;
      renderEvidence(cur ? [cur] : [], `M0: Current clip at ${fmtClock(queryTime)}`, qTokens);
    } else if (memoryMode === "M1") {
      const step = Math.max(1, Math.floor(avail.length / 3));
      const sampled = avail.length
        ? [avail[0], avail[Math.min(step, avail.length - 1)], avail[avail.length - 1]].filter((v, i, a) => a.indexOf(v) === i)
        : [];
      botHtml = `
        <div class="msg msg-bot msg-warn">
          <strong>[M1 · 64-Frame Long Context]</strong> Uniformly samples 64 frames across <code>${avail.length}</code> accessible past clips (&le; <code>${fmtClock(queryTime)}</code>) without structured retrieval, resulting in high latency and token usage.
          <div class="msg-meta">
            <span class="stat-chip">~19.80 s</span>
            <span class="stat-chip">~19,551 tok</span>
            <span class="stat-chip">100% no-future</span>
          </div>
        </div>`;
      renderEvidence(sampled, `M1: Uniformly sampled history preview (≤ ${fmtClock(queryTime)})`, qTokens);
    } else {
      const hits = bm25Top3(q, avail);
      const clips = hits.map(h => h.clip);
      const lat = memoryMode === "M2+" ? "~10.86 s" : "~5.44 s";
      const tok = memoryMode === "M2+" ? "~9,920 tok" : "~9,427 tok";
      const modeTitle = memoryMode === "M2+" ? "M2+ · Event-Aware EgoRAG" : "M2 · Hierarchical EgoRAG";
      if (clips.length) {
        const top = clips[0];
        const preview = (top.caption || "").slice(0, 220) + ((top.caption || "").length > 220 ? "..." : "");
        botHtml = `
          <div class="msg msg-bot msg-ok">
            <strong>[${modeTitle}]</strong> Filtered to <code>${avail.length}</code> past clips (&le; <code>${fmtClock(queryTime)}</code>) and retrieved Top-${clips.length} evidence clips.<br>
            <strong>Top match (<code>${escapeHtml(top.id)}</code>, ${fmtClock(top.start)}–${fmtClock(top.end)}):</strong> ${highlightText(preview, qTokens)}
            <div class="msg-meta">
              <span class="stat-chip">${lat}</span>
              <span class="stat-chip">${tok}</span>
              <span class="stat-chip">end_time ≤ ${fmtClock(queryTime)}</span>
            </div>
          </div>`;
        renderEvidence(clips, `${memoryMode}: Top-${clips.length} retrieved clips (≤ ${fmtClock(queryTime)})`, qTokens);
      } else {
        const futureHits = bm25Top3(q, DATA.clips.filter(c => c.end > queryTime));
        const earliestFuture = futureHits.length ? Math.min(...futureHits.map(h => h.clip.start)) : 0;
        const futureHint = futureHits.length
          ? `<br><span style="color:var(--warn);">Note: ${futureHits.length} matching clip(s) exist after <code>${fmtClock(queryTime)}</code> (first at ${fmtClock(earliestFuture)}), strictly blocked by no-future filtering. Scrub the clock forward to unlock them.</span>`
          : "";
        botHtml = `
          <div class="msg msg-bot">
            <strong>[${modeTitle}]</strong> No matching evidence found in past clips (&le; <code>${fmtClock(queryTime)}</code>). Returning <em>UNKNOWN</em> rather than hallucinating.${futureHint}
            <div class="msg-meta">
              <span class="stat-chip">0 past hits</span>
              <span class="stat-chip">100% no-future</span>
            </div>
          </div>`;
        renderEvidence([], `${memoryMode}: No past evidence matched`, qTokens);
      }
    }

    chat.innerHTML = `<div class="msg msg-user">${escapeHtml(q)}</div>` + botHtml;
  }

  function renderPolicyMatrix(sc) {
    const matrix = document.getElementById("policyMatrix");
    const isAmb = sc.candidates.length >= 2;
    const rows = [
      {
        code: "C0",
        name: "Guess",
        verdict: isAmb ? "Risky (50%)" : "Direct",
        cls: isAmb ? "verdict-err" : "verdict-ok",
        desc: isAmb ? "0 asks · guesses 1 of 2" : "0 asks · answers directly"
      },
      {
        code: "C1",
        name: "Always Ask",
        verdict: isAmb ? "Asks (1)" : "Over-asks",
        cls: isAmb ? "verdict-ok" : "verdict-warn",
        desc: isAmb ? "1 ask · disambiguates" : "1 unnecessary ask"
      },
      {
        code: "C2",
        name: "Adaptive",
        verdict: isAmb ? "Asks (1)" : "Direct (0)",
        cls: "verdict-ok",
        desc: isAmb ? "≥2 candidates → asks once" : "Unique target → answers"
      }
    ];
    matrix.innerHTML = rows
      .map(
        r => `
      <div class="policy-card${clarPolicy === r.code ? " active" : ""}" data-pol="${r.code}">
        <div class="policy-card-head">
          <span>${r.code} ${r.name}</span>
          <span class="policy-verdict ${r.cls}">${r.verdict}</span>
        </div>
        <div style="color:var(--muted);">${r.desc}</div>
      </div>`
      )
      .join("");

    matrix.querySelectorAll(".policy-card").forEach(card => {
      card.addEventListener("click", () => {
        setClarPolicy(card.dataset.pol);
      });
    });
  }

  function setClarPolicy(pol) {
    clarPolicy = pol;
    document.querySelectorAll("#clarPills .pill").forEach(x => {
      x.classList.toggle("active", x.dataset.val === pol);
    });
    if (activeTab === "clarification") runClarification(currentScenKey);
  }

  function runClarification(scenKey) {
    currentScenKey = scenKey;
    const sc = CLAR_SCENARIOS[scenKey] || CLAR_SCENARIOS.coffee;
    document.querySelectorAll("#clarScenarios .chip").forEach(c => {
      c.classList.toggle("active", c.dataset.scen === scenKey);
    });
    renderPolicyMatrix(sc);

    const chat = document.getElementById("clarChat");
    const cands = sc.candidates;
    const shouldAsk = clarPolicy === "C1" || (clarPolicy === "C2" && cands.length >= 2);

    renderEvidence(
      cands.map(c => ({
        id: c.id,
        timeLabel: `Grounded @ ${sc.time}`,
        caption: `${c.desc} — ${c.detail}`,
        transcript: ""
      })),
      `Shared Candidate Grounding (${cands.length} candidate${cands.length > 1 ? "s" : ""})`
    );

    if (!shouldAsk) {
      const pick = cands[0];
      const isRisky = cands.length >= 2;
      chat.innerHTML = `
        <div class="msg msg-user">${escapeHtml(sc.q)}</div>
        <div class="msg msg-bot ${isRisky ? "msg-warn" : "msg-ok"}">
          <strong>[${clarPolicy}]</strong> ${escapeHtml(pick.answer)}
          <div class="msg-meta">
            <span class="stat-chip">ask_count = 0</span>
            <span class="stat-chip">target = ${escapeHtml(pick.id)}</span>
            <span>${isRisky ? "Best guess without asking — 50% risk of wrong object." : "Unique target — answered directly with zero unnecessary turns."}</span>
          </div>
        </div>`;
    } else {
      const askText =
        cands.length === 1
          ? `Are you referring to the ${cands[0].desc}?`
          : `Which one do you mean: ${cands.map(c => c.desc).join(" or ")}?`;
      const note =
        clarPolicy === "C1" && cands.length === 1
          ? "Unnecessary clarification triggered by C1 (Always Ask) despite a unique candidate."
          : `Ambiguity detected (${cands.length} plausible candidates) — ${clarPolicy} asks once before answering.`;

      chat.innerHTML = `
        <div class="msg msg-user">${escapeHtml(sc.q)}</div>
        <div class="msg msg-bot msg-ask">
          <strong>[${clarPolicy} Clarification]</strong> ${escapeHtml(askText)}
          <div class="msg-meta">${escapeHtml(note)} Click a user reply below:</div>
          <div class="reply-options">
            ${cands.map(c => `<button type="button" class="reply-btn" data-cid="${escapeHtml(c.id)}">${escapeHtml(c.desc)}</button>`).join("")}
          </div>
        </div>`;

      chat.querySelectorAll(".reply-btn").forEach(btn => {
        btn.addEventListener("click", () => {
          const chosen = cands.find(c => c.id === btn.dataset.cid);
          if (!chosen) return;
          chat.querySelectorAll(".reply-btn").forEach(b => {
            b.disabled = true;
            b.classList.toggle("selected", b === btn);
          });
          const followUp = document.createElement("div");
          followUp.className = "msg msg-user";
          followUp.textContent = `I mean the ${chosen.desc}.`;
          const finalMsg = document.createElement("div");
          finalMsg.className = "msg msg-bot msg-ok";
          finalMsg.innerHTML = `
            <strong>[${clarPolicy} Final Answer]</strong> ${escapeHtml(chosen.answer)}
            <div class="msg-meta">
              <span class="stat-chip">ask_count = 1</span>
              <span class="stat-chip">target = ${escapeHtml(chosen.id)}</span>
              <span>Disambiguated cleanly in 1 turn.</span>
            </div>`;
          chat.appendChild(followUp);
          chat.appendChild(finalMsg);
          chat.scrollTop = chat.scrollHeight;
        });
      });
    }
  }

  function renderQidNav() {
    const qids = [...new Set(DATA.predictions.map(p => p.qid))].sort((a, b) => Number(a) - Number(b));
    const nav = document.getElementById("qidNav");
    nav.innerHTML = qids
      .map(q => {
        const row =
          DATA.predictions.find(p => p.qid === q && p.method === memoryMode) ||
          DATA.predictions.find(p => p.qid === q && p.method === "M2");
        const passed = row && row.correct;
        return `
          <button type="button" class="qid-btn${q === activeQid ? " active" : ""}" data-qid="${escapeHtml(q)}" title="Q#${escapeHtml(q)} (${memoryMode}: ${passed ? "PASS" : "FAIL"})">
            <span>Q${escapeHtml(q)}</span>
            <span class="qid-dot ${passed ? "pass" : "fail"}"></span>
          </button>`;
      })
      .join("");

    nav.querySelectorAll(".qid-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        activeQid = btn.dataset.qid;
        renderReplay(activeQid);
      });
    });
  }

  function renderReplay(qid, focusClipId) {
    activeQid = qid;
    renderQidNav();
    const rows = DATA.predictions.filter(p => p.qid === qid);
    const box = document.getElementById("replayContainer");
    const hdr = document.getElementById("replayHeader");
    if (!rows.length) return;

    queryTime = rows[0].qtime;
    document.getElementById("timeSlider").value = Math.min(MAX_TIME, Math.max(MIN_TIME, Math.round(queryTime)));
    updateClockUI(false);

    const passCount = rows.filter(r => r.correct).length;
    hdr.innerHTML = `
      <div><strong>EgoLifeQA Question #${escapeHtml(qid)}</strong> · Gold choice: <code>${escapeHtml(rows[0].gold)}</code></div>
      <div style="display:flex;gap:6px;align-items:center;">
        <span class="stat-chip">query_time: ${fmtClock(rows[0].qtime)}</span>
        <span class="stat-chip">${passCount}/${rows.length} methods pass</span>
      </div>`;

    box.innerHTML = rows
      .map(r => {
        const isCur = r.method === memoryMode;
        const evHtml = r.ev_ids && r.ev_ids.length
          ? `<div class="msg-meta"><span>Evidence:</span> ${r.ev_ids
              .map(id => `<button type="button" class="ev-link-btn" data-cid="${escapeHtml(id)}" data-method="${escapeHtml(r.method)}">${escapeHtml(id)}</button>`)
              .join("")}</div>`
          : `<div class="msg-meta"><span>No clip-level retrieval (frame-based baseline)</span></div>`;
        return `
          <div class="replay-card${isCur ? " is-active-method" : ""}">
            <div class="replay-top">
              <div>
                <span class="${r.correct ? "tag-pass" : "tag-fail"}">${r.correct ? "PASS" : "FAIL"}</span>
                <strong style="margin-left:6px;">${escapeHtml(r.method)}</strong>
                <span style="color:var(--muted);margin-left:8px;">pred: <b>${escapeHtml(r.pred)}</b> / gold: <b>${escapeHtml(r.gold)}</b></span>
              </div>
              <div style="display:flex;gap:5px;">
                <span class="stat-chip">${r.latency_ms} ms</span>
                <span class="stat-chip">${(r.in_tok + r.out_tok).toLocaleString()} tok</span>
              </div>
            </div>
            <div style="color:var(--ink-secondary);">${escapeHtml(r.reason)}</div>
            ${evHtml}
          </div>`;
      })
      .join("");

    box.querySelectorAll(".ev-link-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const methodRow = rows.find(r => r.method === btn.dataset.method);
        const ids = methodRow && methodRow.ev_ids ? methodRow.ev_ids : [btn.dataset.cid];
        const evClips = ids.map(id => clipMap.get(id)).filter(Boolean);
        renderEvidence(evClips, `Q#${qid} (${btn.dataset.method}) Retrieved Evidence`, [], btn.dataset.cid);
      });
    });

    const preferred = rows.find(r => r.method === memoryMode && r.ev_ids && r.ev_ids.length) || rows.find(r => r.method === "M2");
    if (preferred && preferred.ev_ids && preferred.ev_ids.length) {
      const evClips = preferred.ev_ids.map(id => clipMap.get(id)).filter(Boolean);
      renderEvidence(evClips, `Q#${qid} (${preferred.method}) Retrieved Evidence`, [], focusClipId);
    } else {
      renderEvidence(pastClips().slice(-3).reverse(), `Q#${qid} accessible clips up to ${fmtClock(queryTime)}`);
    }
  }

  function renderMetrics() {
    const tbody = document.getElementById("metricsBody");
    const labelMap = {
      M0: "M0 · Current Frame",
      M1: "M1 · 64 Uniform Frames",
      M2_flat: "M2 flat ablation",
      M2: "M2 · EgoRAG",
      "M2+": "M2+ · Event-Aware"
    };

    const raw = Array.isArray(DATA.metrics) && DATA.metrics.length ? DATA.metrics : null;
    if (raw) {
      const percent = value => Math.round(value * 100) + "%";
      const panels = [
        ["Answer accuracy", "answer_accuracy", 1, percent],
        ["Evidence recall", "evidence_recall", 1, percent],
        ["End-to-end latency", "avg_end_to_end_latency_ms", 20000, value => (value / 1000).toFixed(2) + " s"],
        ["Tokens per query", "avg_query_tokens", 20000, value => Math.round(value).toLocaleString("en-US")]
      ];
      document.getElementById("metricPlots").innerHTML = panels.map(([title, key, ceiling, format]) => {
        const max = Math.max(ceiling, ...raw.map(row => Number(row[key])));
        const rows = raw.map(row => {
          const method = row.method || row["\ufeffmethod"];
          const value = Number(row[key]);
          const label = method === "M2_flat" ? "M2 flat" : method === "M2" ? "M2 EgoRAG" : method;
          return `<li class="plot-row${method === "M2" ? " plot-focus" : ""}">
            <span>${escapeHtml(label)}</span>
            <span class="plot-track" aria-hidden="true"><i style="width:${100 * value / max}%"></i></span>
            <strong>${format(value)}</strong></li>`;
        }).join("");
        return `<figure class="metric-plot"><figcaption>${title}</figcaption><ul>${rows}</ul></figure>`;
      }).join("");
      tbody.innerHTML = raw
        .map(m => {
          const code = m.method || m["\ufeffmethod"] || "";
          const isDefault = code === "M2";
          const acc = `${Math.round(parseFloat(m.answer_accuracy) * 100)}%`;
          const rec = `${Math.round(parseFloat(m.evidence_recall) * 100)}%`;
          const tv = `${Math.round(parseFloat(m.temporal_validity) * 100)}%`;
          const lat = `${(parseFloat(m.avg_end_to_end_latency_ms) / 1000).toFixed(2)} s`;
          const tok = Math.round(parseFloat(m.avg_query_tokens)).toLocaleString();
          return `
            <tr class="${isDefault ? "row-highlight" : ""}">
              <td>${escapeHtml(labelMap[code] || code)}${isDefault ? '<span class="default-badge">Default</span>' : ""}</td>
              <td>${acc}</td>
              <td>${rec}</td>
              <td>${tv}</td>
              <td>${lat}</td>
              <td>${tok}</td>
            </tr>`;
        })
        .join("");
    }
  }

  function init() {
    const slider = document.getElementById("timeSlider");
    slider.min = String(MIN_TIME);
    slider.max = String(MAX_TIME);
    slider.value = String(queryTime);
    document.getElementById("boundStart").textContent = fmtClock(MIN_TIME);
    document.getElementById("boundEnd").textContent = fmtClock(MAX_TIME);

    document.querySelectorAll(".tab-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeTab = btn.dataset.tab;
        ["memory", "clarification", "replay"].forEach(t => {
          document.getElementById(`tab-${t}`).style.display = t === activeTab ? "block" : "none";
        });
        document.getElementById("centerTitle").textContent =
          activeTab === "memory"
            ? "Ask a question"
            : activeTab === "clarification"
              ? "Clarification"
              : "Pilot replay";
        if (activeTab === "clarification") runClarification(currentScenKey);
        else if (activeTab === "replay") renderReplay(activeQid);
        else runMemoryQuery(document.getElementById("queryInput").value);
      });
    });

    document.querySelectorAll("#memoryPills .pill").forEach(p => {
      p.addEventListener("click", () => {
        document.querySelectorAll("#memoryPills .pill").forEach(x => x.classList.remove("active"));
        p.classList.add("active");
        memoryMode = p.dataset.val;
        document.getElementById("modeHint").textContent = MODE_DESCRIPTIONS[memoryMode] || "";
        if (activeTab === "memory") runMemoryQuery(document.getElementById("queryInput").value);
        if (activeTab === "replay") renderReplay(activeQid);
      });
    });

    document.querySelectorAll("#clarPills .pill").forEach(p => {
      p.addEventListener("click", () => setClarPolicy(p.dataset.val));
    });

    slider.addEventListener("input", e => {
      queryTime = Number(e.target.value);
      updateClockUI(true);
    });

    document.getElementById("askBtn").addEventListener("click", () => {
      runMemoryQuery(document.getElementById("queryInput").value);
    });

    document.getElementById("queryInput").addEventListener("keydown", e => {
      if (e.key === "Enter") {
        e.preventDefault();
        runMemoryQuery(e.target.value);
      }
    });

    document.querySelectorAll("#tab-memory .chip").forEach(c => {
      c.addEventListener("click", () => {
        const displayQ = c.dataset.display || c.textContent;
        document.getElementById("queryInput").value = displayQ;
        runMemoryQuery(c.dataset.q || displayQ);
      });
    });

    document.querySelectorAll("#clarScenarios .chip").forEach(c => {
      c.addEventListener("click", () => runClarification(c.dataset.scen));
    });

    document.getElementById("videoInput").addEventListener("change", e => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const vid = document.getElementById("videoPreview");
      vid.src = URL.createObjectURL(f);
      vid.style.display = "block";
    });

    document.getElementById("modeHint").textContent = MODE_DESCRIPTIONS[memoryMode];
    renderMetrics();
    updateClockUI(false);
    runMemoryQuery(document.getElementById("queryInput").value);
  }

  init();
})();
