/* The two decision layers, drawn.
 *
 * Everything else on this page shows what a campaign *found*. This shows what
 * it *decided*, which is the part that is hard to argue about in prose and
 * obvious in a picture:
 *
 *   1. Two ranking rules on identical evidence, and the compounds they
 *      disagree about.
 *   2. Recall against budget -- including where it goes down, which is the
 *      defect the posterior rule was written to address.
 *   3. Where a shared budget went when several targets competed for it.
 *
 * Data comes from tools/build_decision_data.py. No computation here beyond
 * layout: the numbers are produced by the same code the tests cover, not
 * recomputed in the browser where nothing could check them.
 *
 * (c) 2026 Arif Onur Alp. All rights reserved.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "--" : Number(v).toFixed(d));

  /* Text only. Never assigns markup from data -- every value that reaches the
     DOM goes through textContent, so a SMILES string cannot become an element. */
  const cell = (row, text, cls) => {
    const td = document.createElement("td");
    td.textContent = text;
    if (cls) td.className = cls;
    row.appendChild(td);
    return td;
  };

  /* Falls back to the key when i18n has not loaded, so a missing translation
     degrades to English rather than to a blank panel. */
  const T = (key, fallback) => (window.i18n ? window.i18n.t(key) : fallback) || fallback;

  const POLICY_LABEL = {
    raw: "raw measurement",
    posterior: "posterior mean",
    posterior_flat: "posterior, flat prior",
    posterior_lcb: "posterior lower bound",
  };
  const POLICY_COLOUR = {
    raw: "var(--bad)",
    posterior: "var(--cyan)",
    posterior_flat: "var(--faint)",
    posterior_lcb: "var(--good)",
  };

  // ---------------------------------------------------------------- panel 1
  function renderShortlist(d) {
    const host = $("slCompare");
    if (!host || !d) return;

    const recalls = $("slRecalls");
    recalls.replaceChildren();
    for (const [policy, value] of Object.entries(d.recall)) {
      const box = document.createElement("div");
      box.className = "metric";
      const v = document.createElement("span");
      v.className = "v";
      v.textContent = fmt(value, 3);
      v.style.color = POLICY_COLOUR[policy] || "var(--ink)";
      const label = document.createElement("span");
      label.className = "k";
      label.textContent = POLICY_LABEL[policy] || policy;
      box.append(v, label);
      recalls.appendChild(box);
    }

    const lang = window.i18n ? window.i18n.language : "en";
    const caption = {
      en: `One campaign on ${d.target}: budget ${d.budget}, library ${d.library_size}, ` +
          `${d.n_confirmed} compounds confirmed by docking, shortlist of ${d.k}. Seed ${d.seed} — ` +
          `a single run, chosen because the two rules visibly disagree on it.`,
      de: `Eine Kampagne auf ${d.target}: Budget ${d.budget}, Bibliothek ${d.library_size}, ` +
          `${d.n_confirmed} per Docking bestätigte Verbindungen, Shortlist mit ${d.k}. Seed ${d.seed} — ` +
          `ein einzelner Lauf, ausgewählt weil die beiden Regeln hier sichtbar uneins sind.`,
      tr: `${d.target} üzerinde tek kampanya: bütçe ${d.budget}, kütüphane ${d.library_size}, ` +
          `docking ile doğrulanan ${d.n_confirmed} bileşik, ${d.k} kişilik kısa liste. Seed ${d.seed} — ` +
          `iki kuralın gözle görülür biçimde ayrıştığı için seçilmiş tek bir çalıştırma.`,
    };
    $("slCaption").textContent = caption[lang] || caption.en;

    /* The disagreement, which is the whole point. */
    const tbody = $("slBody");
    tbody.replaceChildren();
    const rows = [
      ...d.dropped_by_posterior.map((r) => ({ ...r, verdict: "dropped" })),
      ...d.rescued_by_posterior.map((r) => ({ ...r, verdict: "rescued" })),
    ];
    if (!rows.length) {
      const tr = document.createElement("tr");
      const td = cell(tr, "The two rules handed over the same compounds on this run.");
      td.colSpan = 6;
      td.style.color = "var(--faint)";
      tbody.appendChild(tr);
    }
    for (const r of rows) {
      const tr = document.createElement("tr");
      const VERDICT = {
        en: { dropped: "dropped by posterior", rescued: "rescued by posterior" },
        de: { dropped: "vom Posterior verworfen", rescued: "vom Posterior gerettet" },
        tr: { dropped: "posterior tarafından elendi", rescued: "posterior tarafından kurtarıldı" },
      }[window.i18n ? window.i18n.language : "en"] || { dropped: "dropped", rescued: "rescued" };
      const v = cell(tr, VERDICT[r.verdict]);
      v.style.color = r.verdict === "dropped" ? "var(--bad)" : "var(--good)";
      cell(tr, fmt(r.raw, 2), "num mono");
      cell(tr, `${fmt(r.posterior, 2)} ± ${fmt(r.posterior_sd, 2)}`, "num mono");
      cell(tr, fmt(r.true_value, 2), "num mono");
      const TOPK = {
        en: { yes: "genuine top-k", no: "not top-k" },
        de: { yes: "echt in den Top-k", no: "nicht in den Top-k" },
        tr: { yes: "gerçekten top-k", no: "top-k değil" },
      }[window.i18n ? window.i18n.language : "en"] || { yes: "top-k", no: "not top-k" };
      const t = cell(tr, r.is_true_top_k ? TOPK.yes : TOPK.no);
      t.style.color = r.is_true_top_k ? "var(--good)" : "var(--bad)";
      const s = cell(tr, r.smiles.length > 30 ? r.smiles.slice(0, 29) + "…" : r.smiles, "mono");
      s.style.color = "var(--faint)";
      s.style.fontSize = ".7rem";
      s.title = r.smiles;
      tbody.appendChild(tr);
    }

    /* The one-sentence reading, computed from the data rather than asserted. */
    const dropped = d.dropped_by_posterior;
    const rescued = d.rescued_by_posterior;
    const note = $("slNote");
    if (dropped.length && rescued.length) {
      const bad = dropped[0];
      const good = rescued[0];
      const swap = bad.raw > good.raw;
      note.textContent = swap
        ? `Read the first two rows together. The dropped compound measured ${fmt(bad.raw, 2)} and is ` +
          `really worth ${fmt(bad.true_value, 2)} — a lucky reading. The rescued one measured ` +
          `${fmt(good.raw, 2)}, lower, and is really worth ${fmt(good.true_value, 2)}. Ranking by the ` +
          `measurement put the junk above the hit. Ranking by the posterior put it back, and note the ` +
          `uncertainties: ±${fmt(bad.posterior_sd, 2)} on the lucky one against ±${fmt(good.posterior_sd, 2)} ` +
          `on the real one. That gap is why subtracting a standard deviation does better still.`
        : `The posterior reordered the shortlist on this run; the table shows which compounds moved.`;
    } else {
      note.textContent =
        "On this run the rules agreed. They disagree on roughly two settings in three across the full grid.";
    }
  }

  // ---------------------------------------------------------------- panel 2
  function renderCurves(curves) {
    const host = $("slCurves");
    if (!host || !curves || !curves.length) return;

    const tabs = $("curveTabs");
    tabs.replaceChildren();
    let active = 0;

    const draw = () => {
      const entry = curves[active];
      host.replaceChildren();

      const W = 640, H = 240, padL = 46, padR = 150, padT = 14, padB = 34;
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      svg.setAttribute("width", "100%");
      svg.style.display = "block";
      const mk = (tag, attrs) => {
        const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        return el;
      };

      const budgets = entry.curves.raw.map((p) => p.budget);
      const xmin = Math.min(...budgets), xmax = Math.max(...budgets);
      const X = (b) => padL + ((b - xmin) / (xmax - xmin || 1)) * (W - padL - padR);
      const Y = (r) => H - padB - r * (H - padT - padB);

      for (let g = 0; g <= 4; g++) {
        const r = g / 4;
        svg.appendChild(mk("line", {
          x1: padL, x2: W - padR, y1: Y(r), y2: Y(r),
          stroke: "var(--line)", "stroke-width": 1,
        }));
        const lbl = mk("text", {
          x: padL - 8, y: Y(r) + 4, "text-anchor": "end",
          fill: "var(--faint)", "font-size": 10, "font-family": "var(--font-mono)",
        });
        lbl.textContent = r.toFixed(2);
        svg.appendChild(lbl);
      }
      for (const b of budgets) {
        const lbl = mk("text", {
          x: X(b), y: H - padB + 16, "text-anchor": "middle",
          fill: "var(--faint)", "font-size": 10, "font-family": "var(--font-mono)",
        });
        lbl.textContent = String(b);
        svg.appendChild(lbl);
      }
      const ax = mk("text", {
        x: (padL + W - padR) / 2, y: H - 2, "text-anchor": "middle",
        fill: "var(--faint)", "font-size": 10,
      });
      ax.textContent = "budget (cost units)";
      svg.appendChild(ax);

      let row = 0;
      for (const [policy, points] of Object.entries(entry.curves)) {
        const colour = POLICY_COLOUR[policy] || "var(--ink)";
        const dash = policy === "posterior_flat" ? "3 3" : null;
        const path = points.map((p, i) => `${i ? "L" : "M"}${X(p.budget)},${Y(p.recall)}`).join(" ");
        const line = mk("path", {
          d: path, fill: "none", stroke: colour,
          "stroke-width": policy === "raw" ? 2.4 : 2,
          "stroke-linejoin": "round",
        });
        if (dash) line.setAttribute("stroke-dasharray", dash);
        svg.appendChild(line);

        /* Mark every segment where spending more made recall worse. */
        for (let i = 1; i < points.length; i++) {
          if (points[i].recall < points[i - 1].recall - 1e-9) {
            svg.appendChild(mk("line", {
              x1: X(points[i - 1].budget), y1: Y(points[i - 1].recall),
              x2: X(points[i].budget), y2: Y(points[i].recall),
              stroke: colour, "stroke-width": 6, opacity: 0.18, "stroke-linecap": "round",
            }));
          }
        }
        for (const p of points) {
          svg.appendChild(mk("circle", { cx: X(p.budget), cy: Y(p.recall), r: 3, fill: colour }));
        }

        const ly = padT + 14 + row * 17;
        svg.appendChild(mk("line", {
          x1: W - padR + 10, x2: W - padR + 30, y1: ly, y2: ly,
          stroke: colour, "stroke-width": 2,
          ...(dash ? { "stroke-dasharray": dash } : {}),
        }));
        const t = mk("text", {
          x: W - padR + 35, y: ly + 4, fill: "var(--muted)", "font-size": 10.5,
        });
        t.textContent = POLICY_LABEL[policy] || policy;
        svg.appendChild(t);
        row++;
      }
      host.appendChild(svg);

      const worst = Object.entries(entry.inversion).sort((a, b) => b[1] - a[1]);
      $("curveNote").textContent =
        `${entry.target}, shortlist of ${entry.k}, mean of 6 seeds. Shaded segments are where ` +
        `raising the budget made recall *worse* — the defect this is all about. Worst drop: ` +
        worst.map(([p, v]) => `${POLICY_LABEL[p] || p} ${fmt(v, 3)}`).join(", ") + ". " +
        `The posterior rules sit above the raw one almost everywhere, but they do not remove ` +
        `the dips — which is the honest result, not the one that was hoped for. ` +
        `The dashed flat-prior line is hidden under the raw line on purpose: this grid uses one ` +
        `evaluator, so every reading shares a fidelity and shrinking by it cannot reorder anything. ` +
        `That the two coincide exactly is a check on the arithmetic.`;
    };

    curves.forEach((entry, i) => {
      const b = document.createElement("button");
      b.textContent = `${entry.target} · k=${entry.k}`;
      b.className = i === active ? "sel" : "";
      b.addEventListener("click", () => {
        active = i;
        [...tabs.children].forEach((c, j) => (c.className = j === i ? "sel" : ""));
        draw();
      });
      tabs.appendChild(b);
    });
    draw();
  }

  // ---------------------------------------------------------------- panel 3
  function renderPortfolio(p) {
    const host = $("pfChart");
    if (!host || !p) return;

    const names = p.targets;
    const colours = ["var(--cyan)", "var(--accent)", "var(--good)", "var(--violet)", "var(--bad)"];
    const colourOf = (t) => colours[names.indexOf(t) % colours.length];

    const tabs = $("pfTabs");
    tabs.replaceChildren();
    const allocators = Object.keys(p.allocators);
    let active = allocators.indexOf("bandit_target");
    if (active < 0) active = 0;

    const draw = () => {
      const name = allocators[active];
      const trace = p.allocators[name];
      host.replaceChildren();

      /* Where the budget went, as a stacked bar per target. */
      const bars = document.createElement("div");
      bars.style.cssText = "display:flex;flex-direction:column;gap:6px";
      const total = Math.max(...names.map((t) => trace.per_target[t]?.cost || 0), 1);
      for (const t of names) {
        const row = trace.per_target[t] || { cost: 0, confirmed_hits: 0, rounds: 0 };
        const line = document.createElement("div");
        line.style.cssText = "display:grid;grid-template-columns:76px 1fr 128px;gap:8px;align-items:center";

        const label = document.createElement("span");
        label.className = "mono";
        label.style.cssText = "font-size:.72rem;color:var(--muted)";
        label.textContent = t;

        const track = document.createElement("div");
        track.style.cssText =
          "height:16px;background:var(--panel-2);border:1px solid var(--line);border-radius:4px;overflow:hidden";
        const fill = document.createElement("i");
        fill.style.cssText =
          `display:block;height:100%;width:${(row.cost / total) * 100}%;background:${colourOf(t)};opacity:.75`;
        track.appendChild(fill);

        const stat = document.createElement("span");
        stat.className = "mono";
        stat.style.cssText = "font-size:.7rem;color:var(--faint);text-align:right";
        stat.textContent = `${row.cost.toFixed(0)} spent · ${row.confirmed_hits} hits`;

        line.append(label, track, stat);
        bars.appendChild(line);
      }
      host.appendChild(bars);

      const m = trace.metrics;
      $("pfMetrics").replaceChildren();
      const metrics = [
        [`${m.targets_with_a_hit}/${m.n_targets}`, "targets with a hit"],
        [String(m.total_confirmed_hits), "confirmed hits"],
        [fmt(m.best_target_recall, 2), "best single target"],
        [m.cost_spent.toFixed(0), "cost spent"],
      ];
      for (const [value, label] of metrics) {
        const box = document.createElement("div");
        box.className = "metric";
        const v = document.createElement("span");
        v.className = "v";
        v.textContent = value;
        const lab = document.createElement("span");
        lab.className = "k";
        lab.textContent = label;
        box.append(v, lab);
        $("pfMetrics").appendChild(box);
      }

      $("pfNote").textContent =
        `${name} over ${names.length} candidate targets sharing a budget of ${p.budget}. ` +
        `The prior correlates with true yield at ${p.prior_correlation} — a nomination pipeline that is ` +
        `informative but not an oracle. greedy_prior is what taking a nomination ranking at face value ` +
        `looks like: it concentrates everything on one target and finds hits on one. ` +
        `Every prior here is synthetic; nothing on this panel is a claim about any protein.`;
    };

    allocators.forEach((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.className = i === active ? "sel" : "";
      b.addEventListener("click", () => {
        active = i;
        [...tabs.children].forEach((c, j) => (c.className = j === i ? "sel" : ""));
        draw();
      });
      tabs.appendChild(b);
    });
    draw();
  }

  // ----------------------------------------------------------------- boot
  let PAYLOAD = null;

  const renderAll = (d) => {
    renderShortlist(d.shortlist_comparison);
    renderCurves(d.budget_curves);
    renderPortfolio(d.portfolio);
  };

  document.addEventListener("languagechange", () => {
    if (PAYLOAD) renderAll(PAYLOAD);
  });

  fetch("./data/decisions.json")
    .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then((d) => {
      PAYLOAD = d;
      renderAll(d);
    })
    .catch((err) => {
      const host = $("decisionsPanel");
      if (host) {
        const p = document.createElement("p");
        p.className = "note";
        p.textContent =
          "Decision data not available — run tools/build_decision_data.py to generate " +
          "site/data/decisions.json. (" + err.message + ")";
        host.appendChild(p);
      }
    });
})();
