// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// The graphs page's script. It reads the view that graphs_page.py embeds and draws
// the shell: the top bar's view tabs and theme toggle, the filter
// row, the rail of benchmarks, and one of three views, Overview (the verdict band,
// KPI tiles, and scoreboard), Board (a tile of each picked benchmark's lead chart),
// and Benchmark (the Dossier of the rail's benchmark: lead chart, side panel,
// numbers table, and support row), and the compare drawer, docked at the bottom,
// which overlays up to 3 pinned cells. Every number, shade, and chart spec
// comes from the view, and the axes and marks come from the `charts` of chart.js.
// The URL keeps the whole view.
(() => {
  const {
    sig, fmtNs, fmtLatency, fmtBps, fmtRatio, leadGroups, shadeSteps, rowView,
    atLevel, chart, axis, log2Axis, ratioAxis, mark, swatch, shape, segment,
    cdfLine, cdfSteps, openMark, numbersTable, appendRows, numbersTwin, stragglers,
    countText, countNumber, countWords, FIO_SLOW_OPS,
  } = charts;
  const $ = (id) => document.getElementById(id);
  const make = (tag, text, attrs = {}) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const view = JSON.parse($("graphs-view").textContent);
  if (!view.systems.length) {
    $("families").replaceChildren(make("p", "No runs in this report."));
    return;
  }
  const ov = view.overview;
  const names = view.systems.map((s) => s.name);
  const slotOf = Object.fromEntries(view.systems.map((s) => [s.name, s]));
  const benches = new Set(ov.rail.map((r) => r.name));
  const charted = new Set(view.benchmarks.map((b) => b.name));
  const cards = view.benchmarks.flatMap((b) => b.parts.map((p) => ({ b, p, key: `${b.name}:${p.id}` })));
  const families = [...new Set(ov.rail.map((r) => r.family))];
  // The tool classes of the drawer's per-class CDFs, which the `cls` key hides.
  const classNames = new Set(Object.values(view.series_data).flatMap((d) => d.classes.map(([c]) => c)));
  // An axis chart spec has series; a row chart spec has rows; a check matrix, checks.
  const isAxis = (c) => Array.isArray(c.series);
  // A check matrix or a controls table is a table itself, with no value axis.
  const isTable = (c) => c.type === "checks" || c.type === "controls";
  const STAT_MARKS = {
    p50: ["circle", "●"], p90: ["diamond", "◆"], p99: ["triangle", "▲"], max: ["cross", "✕"],
    "first op p50": ["diamond", "◆"],
    "slowest rank": ["triangle-down", "▼"], "10th percentile rank": ["diamond", "◆"], "fastest rank": ["triangle", "▲"],
  };
  const statLegend = (stats, each) => make("p", `${stats.map((s) => `${s} ${STAT_MARKS[s][1]}`).join(" · ")}, each ${each}`, { class: "note" });
  const ranksHref = (facts) => facts.replace(/#nodes-view$/, "#ranks-view");
  const CHECK_ICONS = Object.fromEntries(view.check_glyphs);
  // The check states whose example a check matrix opens on, worst first.
  const EXAMPLE_ORDER = ["broken", "inconclusive", "info"];
  const STATE_OF = Object.fromEntries(view.check_glyphs.map(([k, g]) => [g, k]));
  const GLYPH_ORDER = view.check_glyphs.map(([, g]) => g);
  const VIEWS = [["overview", "Overview"], ["board", "Board"], ["bench", "Benchmark"]];
  const QUICK = [["@2sys", "Only with ≥2 systems"], ["@featured", "Featured benchmarks"], ["@all", "All"], ["@none", "Clear"]];
  // A coverage strip mark: a filled dot, a ring, and a faint point are drawn by the
  // stylesheet, so they differ at 6 px; failed and skipped keep a glyph.
  const STRIP = { solid: "", hollow: "", floor: "", none: "", failed: "×", skipped: "⊘", sweep: "" };
  const STRIP_WORDS = { solid: "solid", hollow: "hollow", floor: "headline under its floor", none: "no record", failed: "failed", skipped: "skipped", sweep: "node sweep" };
  const STATE_GLYPH = { ok: "✓", warn: "!", fail: "✕", "n/a": "–" };
  const MAX_PINS = 3;
  // Past this many systems the Systems chips fold into a menu and a rail row's
  // dots move under its name, and past this many shown systems the Focus control
  // folds into a select.
  const CHIPS_MAX = 4;
  // The stylesheet of graphs_page.py stacks the page into one column below this width.
  const NARROW = "(max-width: 719px)";

  const query = new URLSearchParams(location.search);
  const places = ov.placements.map((p) => p.label);
  const pickOf = (v) => {
    if (v === null) return null;
    if (QUICK.some(([k]) => k === v)) return v;
    const list = v.split(",").filter((b) => benches.has(b));
    return list.length ? new Set(list) : "@all";
  };
  const state = {
    view: VIEWS.some(([k]) => k === query.get("view")) ? query.get("view") : ov.landing,
    hide: new Set(query.getAll("hide").filter((s) => names.includes(s))),
    place: places.includes(query.get("place")) ? query.get("place") : ov.default,
    pick: pickOf(query.get("pick")),
    kpi: [...(ov.kpis[ov.default] || []), ...ov.agent_kpis].some((k) => k.id === query.get("kpi")) ? query.get("kpi") : null,
    fill: query.get("fill") === "none" ? "none" : "rank",
    open: new Set(query.getAll("open").filter((b) => benches.has(b))),
    b: benches.has(query.get("b")) ? query.get("b") : null,
    theme: query.get("theme") === "light" ? "light" : "dark",
    filter: "",
    pin: {},
    facet: {},
    pinned: [...new Set(query.getAll("pin").filter((k) => view.pins[k]))].slice(0, MAX_PINS),
    drawer: query.get("drawer") === "open",
    pool: query.get("pool") === "1",
    tl: query.get("tl") === "p99" ? "p99" : "p50",
    cls: new Set((query.get("cls") || "").split(",").filter((c) => classNames.has(c))),
    lm: query.get("lm") === "1",
    lmm: query.get("lmm") === "rate" ? "rate" : "p50",
    focus: names.includes(query.get("focus")) ? query.get("focus") : null,
    pinNote: "",
    rail: false,
  };
  for (const { p, key } of cards) {
    state.pin[key] = {};
    state.facet[key] = {};
    const c = p.lead.spec;
    // The placement picker holds the scale, so no scale pick is kept.
    for (const h of p.held.filter((x) => x.param !== "scale")) {
      const v = query.get(`pin:${key}:${h.param}`);
      if (h.values.includes(v)) state.pin[key][h.param] = v;
    }
    if (isAxis(c) && c.facets) {
      const hidden = query.getAll(`facet:${key}:${c.facets.param}`).filter((v) => c.facets.values.includes(v));
      state.facet[key][c.facets.param] = new Set(hidden);
    }
  }
  // The rank and node counts of a placement label such as `8r·2n`.
  const scaleOf = (label) => label.replace("n", "").split("r·").map(Number);
  // Scale held values from chart_rules._held_text use counts without separators.
  const placeText = (label) => {
    const [r, n] = scaleOf(label);
    return `${r} rank${r === 1 ? "" : "s"} · ${n} node${n === 1 ? "" : "s"}`;
  };
  const cardOf = Object.fromEntries(cards.map((c) => [c.key, c]));
  // The selection of card `card` at the picked placement, the one choice that its
  // claim, answer tiles, coverage, and pins read: of the view's
  // selections that hold the reader's picks, the one with a cell of the most
  // systems, then the one that holds the most unpicked params at the value the
  // card opens on, then the fewest held values, so a param that the reader has
  // not picked takes each system's own value; else the one it opens on. Its
  // `row` is null when no cell has the picks here, and the whole selection
  // null when the card has no cell here.
  function selection(card) {
    const sels = ov.selections[card.key] || {};
    const open = sels[(ov.opens[card.key] || {})[state.place]];
    const picks = Object.fromEntries(Object.entries(state.pin[card.key] || {}).filter(([k]) => Object.values(sels).some((s) => k in s.held)));
    if (!Object.keys(picks).length) return open || null;
    const width = (s) => (s.row ? s.row.cells.filter((c) => c.pin).length : 0);
    const kept = (s) => Object.entries(s.held).filter(([k, v]) => picks[k] === undefined && open && open.held[k] === v).length;
    const hits = Object.values(sels).filter((s) => s.place === state.place
      && Object.entries(picks).every(([k, v]) => s.held[k] === v));
    hits.sort((x, y) => width(y) - width(x) || kept(y) - kept(x) || Object.keys(x.held).length - Object.keys(y.held).length);
    return hits[0] || { held: picks, row: null, panel: 0 };
  }
  // The held values of chart c of card `key`, by system. `of(s)` holds each
  // param at the reader's pick, else at the value of c's row or series that
  // draws system s's cell of the selection at the picked placement, so each
  // system shows the cell its answer tile shows even where systems ran
  // different held values, else at the card's selection's, else, for the
  // `scale` param, at the picked placement when the chart holds it, else at the
  // chart's default. `shared` holds each param at the value every shown system with a
  // cell takes, else at that fallback, for the title, chips, and pickers, and
  // `split` names the params whose value differs by system.
  const heldOf = (key, c) => {
    const sel = cardOf[key] ? selection(cardOf[key]) : null;
    const picks = state.pin[key] || {};
    const fixed = (k) => picks[k] !== undefined;
    const base = Object.fromEntries((c.held || []).map((h) => {
      const at = h.param === "scale" && h.values.includes(placeText(state.place)) ? placeText(state.place) : h.default;
      return [h.param, picks[h.param] ?? (sel && sel.held[h.param] !== undefined ? sel.held[h.param] : at)];
    }));
    const own = {};
    for (const x of sel && sel.row ? sel.row.cells : []) {
      if (!x.pin) continue;
      const row = (c.rows || []).find((r) => r.place === state.place && (r.marks?.some((m) => m.pin === x.pin) ?? r.pin === x.pin));
      const line = row || (c.series || []).find((s) => s.points.some((pt) => pt.pin === x.pin));
      if (line) own[x.system] = line.held;
    }
    const of = (s) => Object.fromEntries(Object.entries(base).map(([k, v]) => [k, !fixed(k) && own[s] && own[s][k] !== undefined ? own[s][k] : v]));
    const values = (k) => [...new Set(Object.keys(own).filter((s) => !state.hide.has(s)).map((s) => of(s)[k]))];
    const shared = Object.fromEntries(Object.keys(base).map((k) => [k, values(k).length === 1 ? values(k)[0] : base[k]]));
    return { of, shared, split: Object.keys(base).filter((k) => values(k).length > 1) };
  };
  // Whether held values `held` of a row, series, or reference line are those
  // that held values H (`heldOf`) give system s.
  const fitsHeld = (H, s, held) => Object.entries(H.of(s)).every(([k, v]) => held[k] === v);
  // The whole message behind each failed or skipped reason that `text` names
  // for system s of benchmark b, one a line, from the first such record
  // (`messages`), or "".
  const messageOf = (b, s, text) => Object.entries((view.messages[b] || {})[s] || {}).filter(([why]) => (text || "").includes(why)).map(([, m]) => m).join("\n");
  // The messages behind the reasons `whys` gives by system, each led by its
  // system, one a line, for a line that names several systems.
  const messagesOf = (b, whys) => [...new Set(Object.entries(whys).flatMap(([s, w]) => messageOf(b, s, w).split("\n").filter(Boolean).map((m) => `${s}: ${m}`)))].join("\n");
  // The attributes of an element whose text names a reason with the message
  // `msg`, which its tooltip gives.
  const titled = (attrs, msg) => (msg ? { ...attrs, title: msg } : attrs);
  const shown = () => names.filter((n) => !state.hide.has(n));
  // A comparison needs 2 or more systems, so with fewer shown the Clean
  // comparisons tile reads `n/a`, and the Board's fallback says why it shows
  // the featured benchmarks.
  const oneSystem = () => shown().length < 2;
  const board = () => ov.boards[state.place] || [];
  // The scoreboard row of benchmark `name` at the picked placement, as the
  // selection of the card that holds it reads under the reader's held values,
  // or at the level of agents per node that the shown systems read.
  const rowOf = (name) => {
    const r = board().find((x) => x.benchmark === name);
    const card = r && r.card ? cardOf[r.card] : null;
    const sel = card ? selection(card) : null;
    if (!sel || !Object.keys(sel.held).some((k) => (state.pin[card.key] || {})[k] !== undefined)) return r && atLevel(r, shown());
    const held = sel.held;
    if (sel.row) return { ...r, cells: sel.row.cells, clean: sel.row.clean, pairs: sel.row.pairs, ranks_systems: sel.row.ranks_systems, variant_words: sel.row.variant_words, stand_in: false, held };
    const words = Object.entries(held).map(([k, v]) => `${k} ${v}`).join(" · ");
    const cells = r.cells.map((c) => ({ ...c, pin: null, value: null, hollow: false, floor: false, critical: false, check: null, reason: `no cell with ${words}` }));
    return { ...r, cells, clean: [], pairs: {}, stand_in: false, held };
  };
  // The view of row r for the shown systems, by the comparison rule of chart.js.
  const viewOf = (r) => rowView(r, shown());
  // The client facts and options that differ between the shown cells of view
  // v, hollow cells included, as a clause such as `CPU model, CPU count, kernel
  // differ` or `platform differs`, then each confound that is already a phrase,
  // such as `effective_cpus unknown`, or "" when there is none.
  const factWords = (v) => {
    const keys = (v ? v.confounds : []).map((k) => view.confound_words[k] || k);
    const named = keys.filter((k) => !/ (unknown|incomplete|differs|unchanged)/.test(k));
    const said = named.length ? [`${named.join(", ")} ${named.length > 1 ? "differ" : "differs"}`] : [];
    return [...said, ...keys.filter((k) => !named.includes(k))].join(", ");
  };
  // The phrase of a pair of named values [name, {median, min, max}], medians above
  // 0, and the clause after it, as [phrase, clause]: `a 2.4× faster than b`
  // (`higher` for a rate) when one leads, else the neutral `a / b median ratio
  // 0.373 · ranges overlap`, so a tie never reads as a lead, then the clause
  // ` · <words> too` of the facts that differ between the two, "" without any,
  // so the gap never reads as the target's alone. Two cells that differ in params
  // `moved`, such as `iterations`, ran different work, so they get no ratio,
  // only the params they differ in. Each system reads its short name, as the
  // evidence page prints it.
  const pairPhrase = ([pa, a], [pb, b], lower, words, moved = []) => {
    const [na, nb] = [pa, pb].map((n) => slotOf[n].short);
    if (moved.length) return [`no ratio: ${na} and ${nb} ran different work, ${moved.join(", ")} ${moved.length > 1 ? "differ" : "differs"}`, ""];
    const also = words ? ` · ${words} too` : "";
    if (leadGroups([[na, a], [nb, b]], lower).length === 1) return [`${na} / ${nb} median ratio ${sig(a.median / b.median)} · ranges overlap`, also];
    const r = lower ? b.median / a.median : a.median / b.median;
    const [best, other, k] = r >= 1 ? [na, nb, r] : [nb, na, 1 / r];
    return [`${best} ${sig(k)}× ${lower ? "faster" : "higher"} than ${other}`, also];
  };
  const cellIn = (r, s) => r.cells.find((c) => c.system === s);
  // The shown systems with a record or missing plan job of some benchmark at the
  // picked placement, or a promise broken or inconclusive there.
  const present = () => shown().filter((n) => (ov.present[state.place] || []).includes(n));
  // The q step of each cell of row r that its view ranks.
  const shadesOf = (r, v) => (v ? shadeSteps(v.members.map((s) => [s, cellIn(r, s).agg]), r.lower) : {});
  // The phrase of row r's two system columns `pair`, none for a row with checks or a kept defect, a
  // row read by storage cost, a difference that no ratio reads, a row whose
  // headline ranks no system, or a missing or zero median.
  const rowPhrase = (r, pair) => {
    const [a, b] = pair.map((s) => cellIn(r, s).agg);
    if (!r.ranks_systems || !viewOf(r) || r.levels.length || r.cells.some((c) => c.check || c.defect) || !a || !b || a.median <= 0 || b.median <= 0) return undefined;
    return pairPhrase([pair[0], a], [pair[1], b], r.lower, factWords(viewOf(r)), viewOf(r).moved);
  };
  const railOf = (name) => ov.rail.find((r) => r.name === name);
  const OUTCOME = ["failed", "skipped", "missing"];
  function outcomesAt(r, systems) {
    const counts = Object.fromEntries(OUTCOME.map((k) => [k, new Map()]));
    const at = r.outcomes[state.place] || {};
    for (const s of systems) {
      for (const [kind, why] of at[s] || []) {
        const byWhy = counts[kind];
        byWhy.set(why, (byWhy.get(why) || 0) + 1);
      }
    }
    return OUTCOME.flatMap((k) => [...counts[k]].map(([why, n]) => [k, why, n]));
  }
  // The benchmarks with a part that 2 or more shown systems have a cell of at the
  // picked placement, as the Board's default pick reads them.
  const twoHere = (b) => (railOf(b.name) || {}).family !== "Controls" && systemsAt(tilePart(b)) >= 2;
  const twoSystems = () => new Set(view.benchmarks.filter(twoHere).map((b) => b.name));
  const picked = () => {
    if (state.pick === null) return benches;
    if (state.pick instanceof Set) return state.pick;
    if (state.pick === "@featured") return new Set(ov.featured);
    if (state.pick === "@none") return new Set();
    if (state.pick === "@2sys") return twoSystems();
    return benches;
  };
  // The Board's benchmarks: the pick when the URL or the reader set one, else
  // every benchmark when the page opens on the Board, else those whose tile part
  // 2 or more shown systems have a cell of at the picked placement, so no
  // default tile is empty, or the featured benchmarks when fewer than 4 do, with
  // the line that says why.
  const boardPick = () => {
    if (state.pick !== null || ov.landing === "board") return { keep: picked(), line: "" };
    const two = twoSystems();
    if (two.size >= 4) return { keep: two, line: "" };
    const why = oneSystem() ? "Fewer than 2 systems shown, so no tile compares systems" : "Fewer than 4 benchmarks have 2 or more systems";
    return { keep: new Set(ov.featured), line: `${why}; showing the featured benchmarks` };
  };

  // Writes each key only when it differs from the default, with `:`, `·`, `,`, and
  // `@` left unescaped so the keys stay readable.
  function save() {
    const enc = (s) => encodeURIComponent(s).replace(/%3A/g, ":").replace(/%C2%B7/g, "·").replace(/%2C/g, ",").replace(/%40/g, "@");
    const out = [];
    const add = (k, v) => out.push(`${enc(k)}=${enc(v)}`);
    if (state.view !== ov.landing) add("view", state.view);
    for (const s of names) if (state.hide.has(s)) add("hide", s);
    if (state.place !== ov.default) add("place", state.place);
    if (state.pick instanceof Set) add("pick", ov.rail.map((r) => r.name).filter((b) => state.pick.has(b)).join(","));
    else if (state.pick !== null) add("pick", state.pick);
    if (state.kpi) add("kpi", state.kpi);
    if (state.fill !== "rank") add("fill", state.fill);
    for (const r of ov.rail) if (state.open.has(r.name)) add("open", r.name);
    if (state.b) add("b", state.b);
    if (state.theme !== "dark") add("theme", state.theme);
    for (const k of state.pinned) add("pin", k);
    if (state.drawer) add("drawer", "open");
    if (state.pool) add("pool", "1");
    if (state.tl !== "p50") add("tl", state.tl);
    if (state.cls.size) add("cls", [...state.cls].join(","));
    if (state.lm) add("lm", "1");
    if (state.lmm !== "p50") add("lmm", state.lmm);
    if (state.focus) add("focus", state.focus);
    for (const card of cards) {
      const first = card.p.lead.spec;
      for (const h of card.p.held) {
        const pin = state.pin[card.key][h.param];
        if (pin !== undefined) add(`pin:${card.key}:${h.param}`, pin);
      }
      if (isAxis(first) && first.facets) {
        const hidden = state.facet[card.key][first.facets.param];
        for (const v of first.facets.values) if (hidden.has(v)) add(`facet:${card.key}:${first.facets.param}`, v);
      }
    }
    history.replaceState(null, "", `?${out.join("&")}`);
  }

  const select = (label, options, value, change) => {
    const box = make("label", label);
    const s = make("select");
    for (const [v, text] of options) s.append(make("option", text, { value: v, ...(v === value ? { selected: "" } : {}) }));
    s.onchange = () => change(s.value);
    box.append(s);
    return box;
  };
  const button = (text, pressed, click, attrs = {}) => {
    const b = make("button", text, { type: "button", "aria-pressed": pressed, ...attrs });
    b.onclick = (e) => { click(e); draw(); };
    return b;
  };
  const chipRow = (label, values, on, click, text = (v) => v, attrs = { class: "chips" }) => {
    const row = make("div", undefined, attrs);
    row.append(make("b", label));
    for (const v of values) {
      const b = button("", on(v), () => click(v));
      b.append(text(v));
      row.append(b);
    }
    return row;
  };
  const segmented = (label, values, value, click, text) =>
    chipRow(label, values, (v) => v === value, click, text, { class: "seg", role: "group", "aria-label": label });
  const flip = (set, v) => (set.has(v) ? set.delete(v) : set.add(v));

  // Pins or unpins cell `key`. A pin past the third replaces the oldest and says
  // so in the drawer's header, and a new pin opens the drawer.
  function togglePin(key) {
    const at = state.pinned.indexOf(key);
    state.pinNote = "";
    if (at >= 0) {
      state.pinned.splice(at, 1);
    } else {
      if (state.pinned.length >= MAX_PINS) {
        state.pinned.shift();
        state.pinNote = "Replaced the oldest pin; 3 at most";
      }
      state.pinned.push(key);
      state.drawer = true;
    }
    draw();
  }
  // Makes element `el` pin cell `key` on a shift-click, or on `p` when focused,
  // and keeps its plain click.
  const pinnable = (el, key) => {
    if (!key || !view.pins[key]) return el;
    el.setAttribute("data-pin", key);
    el.setAttribute("tabindex", 0);
    if (state.pinned.includes(key)) el.setAttribute("data-pinned", "");
    const plain = el.onclick;
    el.onclick = (e) => (e && e.shiftKey ? togglePin(key) : plain && plain(e));
    return el;
  };
  const named = (name) => {
    const k = make("span", undefined, { class: "sys" });
    k.append(swatch(slotOf[name].slot, slotOf[name].shape), ` ${name}`);
    return k;
  };

  function topBar() {
    $("tabs").replaceChildren(...VIEWS.map(([k, text]) => button(text, k === state.view, () => { state.view = k; }, { role: "tab", "aria-selected": k === state.view })));
    $("theme").textContent = state.theme === "dark" ? "Light theme" : "Dark theme";
    $("railbtn").setAttribute("aria-expanded", state.rail);
    document.documentElement.setAttribute("data-theme", state.theme);
  }

  function pickText() {
    if (state.pick === null) return state.view === "board" && ov.landing !== "board" ? "Only with ≥2 systems" : "All";
    if (state.pick instanceof Set) return `${state.pick.size} picked`;
    return QUICK.find(([k]) => k === state.pick)[1];
  }

  function pickMenu() {
    const box = make("details", undefined, { class: "pickmenu" });
    if (state.menu) box.setAttribute("open", "");
    box.ontoggle = () => { state.menu = box.hasAttribute("open"); placePanel(box); };
    box.append(make("summary", `Benchmarks ▾ ${pickText()}`));
    const panel = make("div", undefined, { class: "panel" });
    const find = make("input", undefined, { type: "search", placeholder: "Type to filter", "aria-label": "Filter benchmarks" });
    const list = make("div");
    const fill = () => {
      const now = picked();
      const rows = [];
      for (const f of families) {
        const inside = ov.rail.filter((r) => r.family === f && r.name.includes(find.value));
        if (!inside.length) continue;
        rows.push(make("b", f));
        for (const r of inside) {
          const label = make("label");
          const box = make("input", undefined, { type: "checkbox" });
          box.checked = now.has(r.name);
          box.onchange = () => {
            const next = new Set(picked());
            flip(next, r.name);
            state.pick = next;
            draw();
          };
          label.append(box, ` ${r.name}`);
          rows.push(label);
        }
      }
      list.replaceChildren(...rows);
    };
    find.oninput = fill;
    fill();
    const quick = make("div", undefined, { class: "chips" });
    for (const [k, text] of QUICK) quick.append(button(text, state.pick === k, () => { state.pick = k; }));
    panel.append(find, quick, list);
    box.append(panel);
    return box;
  }

  // The Systems chips, or folded, a menu whose summary shows each shown
  // system's mark.
  function systemsControl(folded) {
    const chips = chipRow("Systems", names, (x) => !state.hide.has(x), (x) => flip(state.hide, x), named);
    if (!folded) return chips;
    const box = make("details", undefined, { class: "pickmenu systems" });
    if (state.sysMenu) box.setAttribute("open", "");
    box.ontoggle = () => { state.sysMenu = box.hasAttribute("open"); placePanel(box); };
    const summary = make("summary", `Systems ▾ ${shown().length} of ${names.length} `);
    for (const n of shown()) summary.append(swatch(slotOf[n].slot, slotOf[n].shape));
    const panel = make("div", undefined, { class: "panel" });
    panel.append(chips);
    box.append(summary, panel);
    return box;
  }

  // A select of `values`, the folded form of a segmented control.
  function picker(label, values, value, click) {
    const box = make("label", undefined, { class: "seg" });
    const s = make("select", undefined, { "aria-label": label });
    for (const v of values) s.append(Object.assign(make("option", v, { value: v }), { selected: v === value }));
    s.onchange = () => { click(s.value); draw(); };
    box.append(make("b", label), s);
    return box;
  }

  // A menu's panel opens under its summary. In a filter row that scrolls, which
  // clips what leaves its box, the panel is fixed to the viewport there instead.
  function placePanel(box) {
    if (getComputedStyle($("filters")).overflowX === "visible") return;
    const r = box.getBoundingClientRect();
    Object.assign(box.querySelector(".panel").style, { left: `${r.left}px`, top: `${r.bottom + 4}px` });
  }

  // The filter row on one line. Past CHIPS_MAX systems the Systems chips fold into
  // a menu, and past CHIPS_MAX shown systems the Focus buttons into a select.
  // While the row is wider than the page, the Systems chips, then the Focus
  // buttons, then the Placement buttons fold too, and a row that still does not
  // fit scrolls inside its own box, or below 720 px wraps onto more lines, so the
  // page never scrolls sideways.
  function filterRow() {
    const row = $("filters");
    const sys = shown();
    // Past three shown systems a Board tile colors one, which never changes a value.
    const focus = state.view === "board" && sys.length > MOST_COLORS;
    const fold = { systems: names.length > CHIPS_MAX, focus: sys.length > CHIPS_MAX, place: false };
    const build = () => {
      const rows = [
        systemsControl(fold.systems),
        fold.place
          ? picker("Placement", places, state.place, (p) => { state.place = p; })
          : segmented("Placement", places, state.place, (p) => { state.place = p; }),
        pickMenu(),
      ];
      if (state.view === "overview" && present().length >= 2) rows.push(segmented("Fill", ["rank", "none"], state.fill, (x) => { state.fill = x; }));
      if (focus && fold.focus) rows.push(picker("Focus", sys, focusOf(sys), (x) => { state.focus = x; }));
      else if (focus) rows.push(segmented("Focus", sys, focusOf(sys), (x) => { state.focus = x; }, named));
      row.className = "";
      row.replaceChildren(...rows);
    };
    const over = () => row.clientWidth > 0 && row.scrollWidth > row.clientWidth;
    build();
    for (const k of ["systems", "focus", "place"]) {
      if (!over()) break;
      if (fold[k] || (k === "focus" && !focus)) continue;
      fold[k] = true;
      build();
    }
    if (over()) row.className = "scroll";
  }
  // A phone's keyboard or URL bar changes only the height. Such a resize refits
  // only the filter row, so the rail's filter box keeps its focus.
  const viewport = () => ({ width: window.innerWidth, narrow: window.matchMedia?.(NARROW)?.matches });
  let drawnAt = viewport();
  window.onresize = () => {
    const now = viewport();
    if (now.narrow !== drawnAt.narrow || (now.narrow && now.width !== drawnAt.width)) { drawnAt = now; draw(); } else filterRow();
  };

  // The rail dots of rail row r, one per system: the cells of the selection
  // that its scoreboard row reads, the same variant, held values, and
  // placement, else the headline's.
  function dots(r) {
    const box = make("span", undefined, { class: "dots" });
    const row = rowOf(r.name);
    const at = places.indexOf(state.place);
    const marks = row ? view.systems.map((s) => {
      const c = row.cells.find((x) => x.system === s.name);
      return !c ? "○" : c.control ? "·" : c.value !== null ? (c.hollow ? "◐" : "●") : c.floor ? "◌" : STRIP[c.strip[at]] || "○";
    }) : r.dots[state.place] || [];
    const reasons = r.reasons[state.place] || {};
    marks.forEach((d, i) => {
      const s = view.systems[i];
      const kind = d === "●" ? "solid" : d === "◐" ? "half" : d === "◌" ? "floor" : d === "·" ? "control" : "empty";
      const c = row ? row.cells.find((x) => x.system === s.name) : null;
      const why = d === "●" || d === "◐" ? "" : d === "·" ? "node-local control" : (c && c.reason) || reasons[s.name];
      const msg = messageOf(r.name, s.name, why);
      const status = d === STRIP.failed ? "failed" : d === STRIP.skipped ? "skipped" : null;
      // A hidden system's dot keeps its state but loses its color.
      const muted = state.hide.has(s.name) ? " muted" : "";
      box.append(make("i", status ? d : undefined, { class: `dot ${status || kind} c${s.slot}${muted}`, title: `${s.name} ${status ? "○" : d}${why ? ` ${why}` : ""}${muted ? " (hidden)" : ""}${msg ? `\n${msg}` : ""}` }));
    });
    return box;
  }

  // The check glyph of scoreboard row r: the worst of its cells' checks and
  // its variant rows', in the order check_verdict ranks them (a violation, a
  // timeout without one, an unpromised event, held, not checked), `—` when no
  // cell has semantics rows, so a headline row without checks never hides a
  // variant's.
  const rowGlyph = (r) => GLYPH_ORDER.find((g) => [r, ...r.variants].some((x) => x.cells.some((c) => c.check && c.check.glyph === g))) || "—";

  function rail() {
    const find = make("input", undefined, { type: "search", placeholder: "Filter", "aria-label": "Filter the rail", value: state.filter });
    const list = make("div");
    find.oninput = () => { state.filter = find.value; drawRail(list); };
    $("rail").replaceChildren(find, list);
    $("rail").className = [names.length > CHIPS_MAX && "many", state.rail && "open"].filter(Boolean).join(" ");
    drawRail(list);
  }

  function railRows() {
    return ov.rail.filter((r) => r.name.includes(state.filter));
  }

  function drawRail(list) {
    const groups = [];
    for (const f of families) {
      const inside = railRows().filter((r) => r.family === f);
      if (!inside.length) continue;
      const group = make("details", undefined, { class: "fam" });
      if (f !== "Controls" || state.filter || inside.some((r) => r.name === state.b)) group.setAttribute("open", "");
      group.append(make("summary", `${f} ${inside.length}`));
      for (const r of inside) {
        const row = rowOf(r.name);
        const item = make("button", undefined, { type: "button", class: "rail-row", "aria-current": r.name === state.b, "data-name": r.name });
        // The family heading names the prefix, so a row reads `dcp_save`.
        const short = r.name.slice(r.name.indexOf(".") + 1);
        item.append(make("span", short, { class: "name", title: r.name }), dots(r), make("span", row ? rowGlyph(row) : r.check, { class: "glyph" }));
        const reasons = outcomesAt(r, names).map(([, why]) => why);
        if (reasons.length) {
          if (f === "Controls") group.setAttribute("open", "");
          item.append(make("span", reasons.join(" · "), { class: "rail-reason" }));
        }
        item.onclick = () => { state.b = r.name; draw(); };
        group.append(item);
      }
      groups.push(group);
    }
    list.replaceChildren(...groups);
  }

  function verdictBand() {
    const band = ov.verdicts[state.place];
    const box = make("div", undefined, { class: "verdict-band" });
    const sentence = band.sentence ?? "";
    const verdict = make("b", band.word, { class: "word" });
    box.append(verdict, make("span", sentence, { class: "sentence" }));
    const tiers = make("span", undefined, { class: "tiers" });
    for (const [word, s] of band.tiers) tiers.append(make("span", `${word} ${STATE_GLYPH[s]} ${s}`, { class: `tier ${s}` }));
    if (band.scope) {
      verdict.append(make("small", band.scope, { class: "scope" }));
      tiers.append(make("span", band.scope, { class: "scope" }));
    }
    box.append(tiers);
    if (ov.band_hazards) box.append(make("span", ov.band_hazards, { class: "hazards" }));
    return box;
  }

  // This placement's KPI tiles, each tile that reads the shown systems marked
  // `shown`. An `n/a` tile has no rows, so clicking it keeps every scoreboard row.
  function kpis() {
    return ov.kpis[state.place].map((k) => {
      if (oneSystem() && k.id === "clean") return { ...k, value: "n/a", caption: "needs 2 systems", rows: null, notes: [], shown: true };
      return k;
    });
  }

  // A row of KPI tiles. A tile of the agent row holds a line per system in
  // place of a value, and its tooltip repeats the lines, which a narrow tile
  // cuts short, then adds the tile's notes.
  function kpiRow(tiles, cls) {
    const box = make("div", undefined, { class: cls });
    const some = state.hide.size > 0;
    for (const k of tiles) {
      const scope = some && !k.shown ? " · all systems" : "";
      const caption = (k.state ? `${k.state} · ${k.caption}` : k.caption) + scope;
      const tile = button("", state.kpi === k.id, () => { state.kpi = state.kpi === k.id ? null : k.id; }, { class: "kpi", title: [`${k.title}: ${caption}`, ...k.lines, ...k.notes].join("\n") });
      tile.append(make("small", k.title));
      if (k.value !== null) {
        const value = make("b");
        if (k.state) value.append(make("span", `${STATE_GLYPH[k.state]} `, { class: `st ${k.state}` }));
        value.append(k.value);
        tile.append(value);
      }
      for (const line of k.lines) tile.append(make("span", line, { class: "line" }));
      tile.append(make("span", caption, { class: "cap" }));
      if (k.note) tile.append(make("span", k.note, { class: "cap" }));
      box.append(tile);
    }
    return box;
  }

  // The lead map grid g: a row per metric and a column per level. Its rows
  // come step p50 first, so `lmm=rate` reverses them. A cell names its leader
  // with its mark and takes its color only when the lead stands.
  function leadGrid(g) {
    const box = make("div", undefined, { class: "leadgrid" });
    box.append(make("p", `${g.title} · ${g.held}`, { class: "caption" }));
    const table = make("table", undefined, { class: "lead" });
    const head = make("tr");
    head.append(make("th"), ...g.columns.map((c) => make("th", c)));
    table.append(head);
    for (const r of state.lmm === "rate" ? [...g.rows].reverse() : g.rows) {
      const tr = make("tr");
      tr.append(make("th", r.title));
      for (const c of r.cells) {
        const td = make("td", undefined, { title: c.tip, ...(c.fill ? { class: `fill c${slotOf[c.system].slot}` } : {}) });
        if (c.system) td.append(swatch(slotOf[c.system].slot, slotOf[c.system].shape), " ");
        td.append(c.text);
        tr.append(td);
      }
      table.append(tr);
    }
    box.append(scroll(table));
    for (const r of g.rows) box.append(make("p", r.text, { class: "note" }));
    return box;
  }

  // The Overview's lead map section under the scoreboard, closed unless `lm`.
  function leadMaps() {
    const box = make("section", undefined, { class: "leadmaps", "aria-label": "Lead map" });
    box.append(button(`${state.lm ? "▾" : "▸"} Lead map`, state.lm, () => { state.lm = !state.lm; }, { class: "disclose" }));
    if (!state.lm) return box;
    if (ov.lead_maps.some((g) => g.rows.length > 1)) {
      const pick = make("div", undefined, { class: "chips", "aria-label": "Lead map metric" });
      for (const [k, text] of [["p50", "step p50"], ["rate", "steps/s per node"]]) pick.append(button(text, state.lmm === k, () => { state.lmm = k; }));
      box.append(pick);
    }
    box.append(...ov.lead_maps.map(leadGrid));
    return box;
  }

  // A cell without a value reads `—`, or its failure, such as `failed:
  // verify_mismatch`, when it broke a promise here. A cell whose records hold a
  // kept defect that no broken check names, such as a verify mismatch that a
  // later attempt replaced, reads `kept verify mismatch` on its second line. A system with no record here
  // has no value line: two small italic lines read `no record here` and the value
  // or broken promise of its nearest placement, as `1r·1n: 41.6 ms` or `8r·2n:
  // promise broken ✕`, with the counts in the tooltip, and clicking the cell opens
  // that placement. A promise broken by the records of another variant reads
  // that variant in place of `promise broken`, as `share tree: 5 / 10M ✕` or
  // `8r·2n: share tree ✕`.
  function scoreCell(r, c, shade, ratio, pin) {
    const near = c.value === null ? c.near : null;
    // A system with no record of the benchmark at any placement reads a faint
    // dash, so a row of systems that never ran it is no wall of words.
    const never = c.reason === "no record" && !railOf(r.benchmark).recorded.includes(c.system);
    const failed = c.value === null && c.critical && c.reason;
    // The right padding keeps the value and its second line clear of the strip.
    // Only a cell whose failure stands in for its value reads red, over three
    // lines, in a column that `scoreboard` keeps at least FAILED_W wide.
    const td = make("td", undefined, { class: ["score", shade ? `q${shade}` : "", c.hollow ? "hatch" : "", c.value === null && !failed ? "empty" : "", near ? "near" : "", failed ? "crit" : "", c.control ? "ctl" : ""].filter(Boolean).join(" "), style: `padding-right:${STRIP_W + 12}px` });
    const msg = c.value === null ? messageOf(r.benchmark, c.system, c.reason) : "";
    const tip = never ? "no record at any placement" : [c.tip || c.reason || "", msg].filter(Boolean).join("\n");
    const value = make("span", c.value !== null ? c.value : failed ? c.reason : "—", { class: "v", title: tip });
    if (c.value !== null && c.scope) value.append(make("sup", "*", { class: "scope", title: c.scope }));
    td.append(value);
    const where = whereOf(r.benchmark, c.check);
    const opener = !c.critical ? "" : c.defect ? "kept" : where ? `${where}:` : `promise ${STATE_OF[c.check.glyph]}`;
    const said = c.defect || (c.critical ? c.check.text : "");
    let line = "";
    if (c.critical) line = `${opener} ${said}`;
    else if (near && near.check) line = `${near.place}: ${whereOf(r.benchmark, near.check) || `promise ${STATE_OF[near.check.glyph]}`} ${near.check.glyph}`;
    else if (near) line = `${near.place}: ${near.value}`;
    else if (never) line = "—";
    else if (c.value === null) line = c.reason;
    else if (c.line) line = c.line;
    else if (c.check) line = c.check.text;
    // With exactly two columns, the first one's second line reads the pair phrase;
    // a check-led row has none and keeps its check summary.
    const pair = ratio && !c.critical && c.value !== null ? ratio : null;
    if (pair) line = pair.join("");
    // A frontier shown in short has its full text as the tooltip.
    const check = c.critical ? (c.defect ? null : c.check) : near ? near.check : c.value !== null && !ratio && !c.line ? c.check : null;
    const from = whereOf(r.benchmark, check);
    const lines = check && check.detail ? [...(from ? [`${from}:`] : []), ...check.detail.split("\n")] : [line === c.line ? c.line_tip : line];
    const title = never ? tip : near
      ? [`no record at ${state.place}; the nearest placement with ${near.check ? "a broken promise" : "a value"} is ${near.place}`, ...(near.check ? lines : [`${near.value}${near.hollow ? ", hollow" : ""}`])].join("\n")
      : [...lines, c.critical ? "" : msg].filter(Boolean).join("\n");
    // A failed cell's broken promise and a nearest placement's fill each read on
    // two lines of their own, so a narrow column cuts no word in half. The
    // separator keeps the text one phrase for a screen reader; the style hides it
    // between the lines.
    const parts = near ? ["no record here", " · ", line] : failed ? [opener, " ", said] : null;
    // A cell under its floor, such as `p50 n/a · 1 op · max 250 ms`, wraps only
    // between its phrases, so none is cut, and a wrapped line opens on its `·`.
    const phrases = c.floor && c.value === null && !c.critical ? line.split(" · ") : null;
    const l2 = make("span", parts || pair || phrases ? undefined : line, { class: c.critical || (near && near.check) ? "l2 crit" : "l2", title });
    if (parts) l2.append(make("span", parts[0]), make("span", parts[1], { class: "sep" }), make("span", parts[2]));
    // A pair phrase is never cut, so its ratio stays whole. The clause after it
    // takes the room left on the phrase's line, none once the phrase wraps, and
    // the tooltip holds it whole.
    if (pair) {
      const keep = make("span", undefined, { class: "pair" });
      keep.append(make("span", pair[0]), make("span", pair[1], { class: "also" }));
      l2.append(keep);
    }
    if (phrases) {
      const all = make("span", undefined, { class: "phrases" });
      phrases.forEach((p, i) => all.append(...(i ? [" "] : []), make("span", i ? `· ${p}` : p)));
      l2.append(all);
    }
    td.append(l2);
    const strip = make("span", undefined, { class: "strip", title: places.map((p, i) => `${p} ${STRIP_WORDS[c.strip[i]]}`).join(", ") });
    for (const s of c.strip) strip.append(make("i", STRIP[s], { class: s }));
    td.append(strip);
    td.onclick = () => {
      state.b = r.benchmark;
      state.view = "bench";
      if (near) state.place = near.place;
      draw();
    };
    return pin ? pinnable(td, c.pin) : td;
  }

  function scoreRow(r, cols, pair, depth) {
    const v = viewOf(r);
    const tr = make("tr", undefined, { class: depth ? "variant" : "row" });
    const head = make("th", undefined, { scope: "row" });
    const line = make("div", undefined, { class: "row-label" });
    if (r.variants.length) {
      const open = state.open.has(r.benchmark);
      line.append(button(open ? "▾" : "▸", open, () => flip(state.open, r.benchmark), { class: "disclose", "aria-label": `Variants of ${r.benchmark}` }));
    }
    // A fio.job row reads one section, so its label says how many rows it is
    // one of. A variant row read by storage cost names its level of agents per
    // node.
    const label = r.benchmark === "fio.job" && r.variants.length ? `${r.label} · 1 of ${countText(r.variants.length + 1, "row")}` : r.label;
    const level = r.level !== null ? ` at ${countText(r.level, "agent")}/node` : "";
    line.append(make("span", depth ? variantText(r.benchmark, r.variant_words) + level : label, { class: "label", ...(r.why ? { title: r.why } : {}) }));
    if (v && (v.unreplicated || v.confounds.length)) {
      const marks = make("span", undefined, { class: "marks" });
      if (v.unreplicated) marks.append(make("sup", "↺", { title: `ranking needs replication: ${v.unreplicated}` }));
      if (v.confounds.length) marks.append(make("span", "≠", { title: `confounded: ${v.confounds.join(", ")}` }));
      line.append(marks);
    }
    head.append(line);
    // A row with variants names the values it reads in a chip: the reader's held
    // values, else its own variant's, which are a stand-in's when the headline
    // variant has fewer systems here.
    const held = depth ? "" : r.held ? chipsOf(r.held, r.benchmark) : r.variants.length ? variantText(r.benchmark, r.variant_words, r.label) : "";
    const why = r.held ? "the held values picked in the Dossier" : r.stand_in ? `headline variant has fewer systems at ${state.place}` : "the values the headline is read at";
    if (held) head.append(make("span", held, { class: "chip standin", title: why }));
    tr.append(head);
    const steps = state.fill === "rank" ? shadesOf(r, v) : {};
    const phrase = pair ? rowPhrase(r, pair) : undefined;
    for (const n of cols) tr.append(scoreCell(r, cellIn(r, n), steps[n], n === cols[0] ? phrase : undefined, !depth));
    const rows = [tr];
    if (!depth && state.open.has(r.benchmark)) for (const x of r.variants) rows.push(...scoreRow(atLevel(x, shown()), cols, pair, 1));
    return rows;
  }

  // The width of a scoreboard cell's strip, one 6 px mark and a 3 px gap per
  // placement, and a system column's least width: the strip and a value.
  const STRIP_W = 9 * places.length;
  const COL_MIN = Math.max(120, STRIP_W + 96);
  // The width of a column with a cell whose failure stands in for its value, so a
  // failure such as `failed: verify_mismatch` and its broken promise read whole.
  const FAILED_W = STRIP_W + 180;

  const unrun = (r) => !railOf(r.benchmark).recorded.length;

  function scoreboard() {
    const cols = present();
    const pair = cols.length === 2 ? cols : null;
    const keep = picked();
    const counted = state.kpi ? [...kpis(), ...ov.agent_kpis].find((k) => k.id === state.kpi).rows : null;
    const kpi = counted ? new Set(counted) : null;
    const all = board().filter((r) => keep.has(r.benchmark) && (!kpi || kpi.has(r.benchmark))).map((r) => rowOf(r.benchmark));
    const rows = all.filter((r) => !unrun(r));
    const idle = all.filter(unrun).map((r) => r.benchmark);
    const table = make("table", undefined, { class: "scoreboard" });
    const head = make("tr");
    const title = make("th", `Scoreboard · ${state.place}`);
    if (state.fill === "rank" && cols.length >= 2) {
      // The fill key: darker is better within a row, over clean replicated sets;
      // overlapping min-max ranges share a step.
      const key = make("span", "worse ", { class: "fillkey", title: "Rank within a row, clean replicated sets only; overlapping min-max ranges share a shade" });
      for (let q = 1; q <= 5; q++) key.append(make("i", "", { class: `q${q}` }));
      key.append(" better");
      title.append(key);
    }
    head.append(title);
    cols.forEach((n, i) => {
      const th = make("th");
      th.append(named(n));
      if (pair && i === 0) th.append(` vs ${pair[1]}`);
      head.append(th);
    });
    const thead = make("thead");
    thead.append(head);
    const failed = new Set(rows.flatMap(function cellsOf(r) { return [...r.cells, ...r.variants.flatMap(cellsOf)]; })
      .filter((c) => c.value === null && c.critical && c.reason).map((c) => c.system));
    // Columns that do not fit the page at their least width scroll inside the
    // scoreboard, which keeps its header row and row labels in view.
    const need = 420 + cols.length * COL_MIN + cols.filter((n) => failed.has(n)).length * Math.max(0, FAILED_W - COL_MIN);
    const wide = $("overview").clientWidth > 0 && need > $("overview").clientWidth;
    // The system columns share the row's width, and a column with a failure
    // takes FAILED_W only where its share is narrower, so it is never the
    // narrowest column.
    const share = ((wide ? need : $("overview").clientWidth) - 420) / cols.length;
    const cg = make("colgroup");
    cg.append(make("col", undefined, { class: "lab" }), ...cols.map((n) => make("col", undefined, failed.has(n) && share < FAILED_W ? { class: "sy", style: `width:${FAILED_W}px` } : { class: "sy" })));
    table.append(cg);
    const body = make("tbody");
    for (const f of families) {
      const inside = rows.filter((r) => r.family === f);
      if (!inside.length) continue;
      const fam = make("tr", undefined, { class: "famrow" });
      fam.append(make("th", f, { colspan: cols.length + 1 }));
      body.append(fam);
      for (const r of inside) body.append(...scoreRow(r, cols, pair, 0));
    }
    table.append(thead, body);
    if (wide) table.setAttribute("style", `min-width:${need}px`);
    const box = make("section", undefined, { class: wide ? "board wide" : "board" });
    box.append(table);
    if (idle.length) box.append(make("p", `No record on any system at any placement (${idle.length}): ${idle.join(", ")}${ov.unrun_suffix}`, { class: "note unrun" }));
    const absent = shown().filter((n) => !cols.includes(n));
    if (absent.length) box.append(make("p", `No record at ${state.place}: ${absent.join(", ")}`, { class: "note absent" }));
    box.append(make("p", ov.controls, { class: "note" }));
    return box;
  }

  // Only a record of a listed benchmark gives a placement, and ov holds the
  // band, the tiles, and the rows by placement.
  function overview() {
    const agents = ov.agent_kpis.length ? [kpiRow(ov.agent_kpis, "kpis agent")] : [];
    const leads = ov.lead_maps.length ? [leadMaps()] : [];
    const parts = places.length ? [verdictBand(), kpiRow(kpis(), "kpis"), ...agents, scoreboard(), ...leads] : [make("p", "No record of a benchmark listed on the left.", { class: "note" })];
    $("overview").replaceChildren(...parts);
  }

  const sci = (v) => v === 0 ? "0" : v.toExponential(2).replace("e+", "e");
  const shareValue = (p) => p.outcome.k ? sci(p.median) : `< ${sci(p.max)}`;
  const plotValue = (p) => p.outcome?.k === 0 ? p.max : p.median;
  const fmtOf = (unit) => (unit === "ns" ? fmtNs : unit === "B/s" ? fmtBps : unit === "×" ? (v) => `×${sig(v)}` : unit === "ratio" ? fmtRatio : unit === "index" ? sig : (v) => `${sig(v)} ${unit}`);
  const axisFmt = (unit) => (unit === "ns" ? fmtNs : unit === "B/s" ? fmtBps : unit === "share" ? (v) => v.toLocaleString("en-US", { style: "percent", maximumSignificantDigits: 3 }) : sig);
  // A numbers row's NFS metadata calls per op: its median, with its min to max
  // when they read apart, or why the cell has none, `not NFS` or `not recorded`.
  // Each value keeps 3 significant digits however small, so only no call reads
  // 0. sig() would read 0.00005 as 0, since toLocaleString keeps at most 3
  // fraction digits by default (ECMA-402).
  const callsNum = (v) => v.toLocaleString("en-US", { maximumSignificantDigits: 3 });
  const callsText = (v) => (typeof v === "string" ? v : callsNum(v.min) === callsNum(v.max) ? callsNum(v.median) : `${callsNum(v.median)} (${callsNum(v.min)}–${callsNum(v.max)})`);
  // The readout bypasses countNumber to keep 3 significant digits and the min to max range.
  const callsPerOpText = (shown) => `${countWords(shown, "NFS metadata call")} per op`;
  // The NFS metadata calls per op of each NFS cell that has them, by pin, as
  // the readouts of its axis chart and dots marks give them.
  const nfsCalls = new Map(view.benchmarks.flatMap((b) => b.parts.flatMap((p) => p.numbers.filter((n) => n.nfs_calls && typeof n.nfs_calls !== "string").map((n) => [n.pin, callsPerOpText(callsText(n.nfs_calls))]))));
  // How a param reads in a chip, select, or heading: `duration_s 30.0` reads
  // `duration 30 s`, and an absolute path, such as `job /scratch/u/f7.yaml`, its
  // last name, `job f7.yaml`, with its parent's name too where the last name
  // repeats the param's last word, `source pkgs .conda/pkgs`; a chip's tooltip
  // keeps the whole value.
  const paramWord = (k, benchmark) => view.param_words[`${benchmark}:${k}`] || view.param_words[k] || k.replace(/_(s|ms)$/, "").replace(/_/g, " ");
  const chipText = (w, benchmark) => {
    const i = String(w).indexOf(" ");
    if (i < 0) return w;
    const k = w.slice(0, i), v = w.slice(i + 1);
    if (!/^[a-z_]+$/.test(k)) return w;
    if (k === "job" || /^\/[^/\s]/.test(v)) {
      const word = paramWord(k, benchmark), parts = v.split("/").filter(Boolean);
      const keep = parts.length > 1 && parts[parts.length - 1] === word.split(" ").pop() ? 2 : 1;
      return `${word} ${parts.slice(-keep).join("/")}`;
    }
    const unit = k.endsWith("_ms") ? " ms" : k.endsWith("_s") ? " s" : "";
    return `${paramWord(k, benchmark)} ${unit && v !== "" && !isNaN(Number(v)) ? sig(Number(v)) : v}${unit}`;
  };
  // The params of `held` as chips read them, such as `iterations 7000 · depth 2`.
  const chipsOf = (held, benchmark) => Object.entries(held).map(([k, v]) => chipText(`${k} ${v}`, benchmark)).join(" · ");
  // The part's heading and chips, with a phase word that repeats the
  // benchmark's own name left out.
  const partText = (name, words) => {
    const head = words[0] === name.split(".").pop() ? [] : [words[0]];
    return [...head, ...words.slice(1).map((w) => chipText(w, name))].join(" · ");
  };
  // A variant's words as chips, omitting the benchmark's own phase word
  // and any word already in `label`, such as a fio row's section.
  const variantText = (name, words, label = "") => words.filter((w) => w !== name.split(".").pop() && !label.includes(w)).map((w) => chipText(w, name)).join(" · ");
  // The variant whose records broke the promise of check k of benchmark `name`,
  // when they are not the cell's own, as the row's chip words it, else "".
  const whereOf = (name, k) => (k && k.where.length ? variantText(name, k.where) : "");
  const flat = (text) => String(text).replace("\n", " · ");
  // A numbers-table cell, right-aligned when it reads as a number.
  const numCell = (v) => make("td", String(v), /^[\d.,–-]/.test(String(v)) ? { class: "num" } : undefined);
  // A box that scrolls what it holds sideways. A grid column is only as wide as
  // its track (`minmax(0, 1fr)`), and a table of unwrapped cells can be wider, so
  // every table sits in one and never draws over the next column.
  const scroll = (...kids) => {
    const box = make("div", undefined, { class: "scroll" });
    box.append(...kids);
    return box;
  };
  // Right-aligns the head of each column of `table` whose every cell is a number,
  // over its rows other than notes.
  const alignHeads = (table) => {
    const [head, ...rows] = [...table.children];
    const body = rows.filter((tr) => tr.getAttribute("class") !== "rownote");
    [...head.children].forEach((th, i) => {
      if (body.length && body.every((tr) => tr.children[i] && tr.children[i].getAttribute("class") === "num")) th.setAttribute("class", `${th.getAttribute("class") || ""} num`.trim());
    });
    return table;
  };

  const seriesName = (s) => s.lane ? `${s.system} · ${s.lane}` : s.system;
  const seriesEnd = (s) => [s.system, s.lane].filter(Boolean).join(" ");
  const facetLabel = (c, f) => c.facets.labels[c.facets.values.indexOf(f)];

  // The x axis of spec c: by value on a log2 domain padded by half the smallest log2
  // step on each side, with the short form of each scale tick, or, without an x
  // param, one slot per series.
  function xAxis(c, series) {
    if (!c.x.param) {
      return { min: -0.5, max: series.length - 0.5, ticks: series.map((s, i) => [i, seriesName(s)]), at: (s, i) => i };
    }
    return { ...log2Axis(c.x.values.map((v, i) => [v, c.x.ticks[i]])), short: c.x.short, at: (s, i, pt) => pt.x };
  }

  // The column of spec c for facet value f, or of every series without facets, on
  // the y axis y that every column of c shares, w by h px. With `focus`, the
  // other systems' series are gray, drawn first, and unlabeled, so only the
  // focus system's lines carry color, end labels, ideal rays, and slope notes.
  // A node-local control's series is gray and dashed, and a reference line of
  // no series is drawn once. On a chart with an open series, whose open marks
  // tell its series apart, a hollow point keeps its mark and has a dashed outline.
  function statLane(c, series, labels, width = Infinity) {
    if (!c.stats?.length && !series.some((s) => s.control)) {
      return charts.LANE;
    }
    const cap = Math.max(charts.LANE, Math.min(176, Math.floor(width / 2)));
    const texts = [...labels, ...(c.reference_lines ?? []).map(([, label]) => label)];
    return Math.min(cap, Math.max(charts.LANE, charts.labelLaneWidth(texts)));
  }

  function column(c, series, y, f, w, h, { focus, stat, laneWidth, narrow }) {
    const muted = (s) => focus !== undefined && s.system !== focus;
    const facet = series.filter((s) => f === undefined || s.facet === f);
    const shown = facet.filter((s) => !stat || s.stat === stat).sort((a, b) => muted(b) - muted(a));
    const x = xAxis(c, shown);
    const fmt = fmtOf(c.y.unit);
    const tickOf = (v) => (c.x.param ? c.x.ticks[c.x.values.indexOf(v)] : v);
    const lines = [], dots = [], refs = [], slopes = [];
    const rows = new Map();
    const seen = new Set();
    const colored = shown.filter((s) => !muted(s));
    const namedStats = new Set(shown.map((s) => s.system)).size > 1;
    const laneOnly = c.lane_labels
      && series.every((s) => s.system === series[0].system);
    const opens = c.series.some((s) => s.open);
    shown.forEach((s, i) => {
      const seriesLabel = seriesName(s);
      const name = s.stat ? `${seriesLabel} · ${s.stat}` : seriesLabel;
      const cls = muted(s) || s.control ? "muted" : String(s.slot);
      const pts = s.points.map((pt) => [x.at(s, i, pt), plotValue(pt)]);
      const laneKey = JSON.stringify([s.system, s.stat]);
      const alt = seen.has(laneKey) || s.control ? " alt" : "";
      seen.add(laneKey);
      const manyLanes = s.stat && shown.some((o) => o !== s && o.stat === s.stat);
      const who = namedStats ? seriesEnd(s) : manyLanes ? s.lane : "";
      const end = stat || !s.stat ? (laneOnly ? s.lane : seriesEnd(s))
        : [s.stat, who].filter(Boolean).join(" ");
      const label = muted(s) ? "" : end;
      const kind = s.stat && !stat ? STAT_MARKS[s.stat][0] : s.shape;
      const segments = [];
      const share = c.type === "outcome_share";
      if (share) {
        let start = 0;
        for (const [j, pt] of s.points.entries()) {
          if (pt.outcome.k !== 0) continue;
          if (j - start > 1) segments.push(pts.slice(start, j));
          start = j + 1;
        }
        if (pts.length - start > 1) segments.push(pts.slice(start));
      } else if (s.form !== "dots") segments.push(pts);
      segments.forEach((pts, j) => lines.push({ cls: `l${cls}${alt}`, pts, label: j === segments.length - 1 ? label : "" }));
      const markLabel = share && !segments.length ? label : "";
      if (!muted(s)) {
        if (s.slope && !c.stats?.length) slopes.push({ s, slope: s.slope });
        const named = colored.some((o) => o.system !== s.system);
        const same = (r) => r.system === s.system && r.lane === s.lane && r.facet === s.facet && JSON.stringify(r.held) === JSON.stringify(s.held);
        const crowded = colored.length >= 3;
        for (const r of c.refs.filter(same)) refs.push({ ...r, label: named && !crowded ? `${label} ${r.label}` : r.label });
      }
      for (const pt of s.points) {
        const at = x.at(s, i, pt);
        const ring = { slow: `slow at ${pt.x}`, failing: `fails at ${pt.x}` }[pt.ring] ?? pt.ring;
        const look = { hollow: pt.outcome?.k === 0 || s.open || (pt.hollow && !opens), dash: pt.hollow && opens };
        const where = `${countText(pt.ranks, "rank")} · ${countText(pt.nodes, "node")} · ${countText(pt.rpn, "rank")}/node` +
          (pt.agents_per_node === null ? "" : ` · ${countText(pt.agents_per_node, "agent")}/node`);
        const label = flat(c.x.param ? tickOf(pt.x) : name);
        const href = c.stats?.length ? ranksHref(view.pins[pt.pin]?.facts ?? "") : "";
        const pin = { "data-pin": pt.pin, tabindex: 0, ...(state.pinned.includes(pt.pin) ? { "data-pinned": "" } : {}) };
        dots.push({
          x: at, y: plotValue(pt), lo: pt.min, hi: pt.max, cls: `s${cls}`, kind, ...look,
          endLabel: pt === s.points.at(-1) ? markLabel : "",
          ring: pt.ring, ringLabel: ring,
          attrs: {
            "data-series": seriesLabel, "data-x": label, "data-metric": c.y.metric,
            ...(s.stat ? { "data-stat": s.stat } : {}),
            "data-median": pt.median, "data-min": pt.min, "data-max": pt.max, "data-repeats": pt.repeats, "data-cell": pt.cell,
            ...(pt.outcome ? { "data-k": pt.outcome.k, "data-n": pt.outcome.n, "data-y": plotValue(pt) } : {}),
            ...(!href ? pin : {}),
          },
          link: href ? { ...pin, href, "aria-label": `Open repeat ranks for ${name}${c.x.param ? ` at ${label}` : ""}, ${where}` } : undefined,
          click: (e) => {
            if (!e?.shiftKey) return;
            togglePin(pt.pin);
            return false;
          },
        });
        const calls = nfsCalls.has(pt.pin) ? [nfsCalls.get(pt.pin)] : [];
        const caveats = pt.caveats.filter((w) => !pt.why.includes(w));
        const words = pt.open_from_ns == null ? fmt : (v) => fmtLatency(v, pt.open_from_ns);
        const interval = pt.outcome
          ? `${countNumber(pt.outcome.k)} of ${countNumber(pt.outcome.n)} · 95% bounds ${sci(pt.min)} to ${sci(pt.max)}`
          : `${words(pt.min)} to ${words(pt.max)}`;
        const note = [interval, countText(pt.repeats, "repeat"), pt.why && `hollow: ${pt.why}`, c.scope,
          pt.note, where, ...calls, ...caveats, ring].filter(Boolean).join(", ");
        if (!rows.has(at)) rows.set(at, []);
        rows.get(at).push({
          name, c: cls, kind, ...look,
          value: pt.outcome ? shareValue(pt) : words(pt.median), note,
        });
      }
    });
    refs.push(...c.refs.filter((r) => r.system === null));
    const slots = [...rows].map(([at, r]) => ({ x: at, head: flat(c.x.param ? tickOf(at) : r[0].name), rows: r }));
    const box = make("div", undefined, { class: "facet" });
    if (f !== undefined) box.append(make("h5", facetLabel(c, f)));
    const lane = (focus !== undefined || stat !== undefined) && facet.some((s) => s.form !== "dots" && s.points.length > 1);
    // Scale ticks name every observed placement, so they are never thinned.
    laneWidth ??= statLane(c, shown, lines.map((l) => l.label).filter(Boolean), w);
    const labelHeight = narrow && shown.some((s) => s.control)
      ? charts.labelLaneHeight([
          ...lines.filter((l) => l.pts.length > 1).map((l) => l.label),
          ...refs.map((r) => r.label),
          ...c.reference_lines.map(([, label]) => label),
        ], laneWidth)
      : 0;
    box.append(chart({
      x, y, lines, dots, refs, referenceLines: c.reference_lines,
      xlabel: c.x.title, ylabel: c.y.title, w, h,
      minPlotHeight: Math.max(80, labelHeight),
      thin: c.x.kind !== "scale", slots, host: box, lane, laneWidth,
    }));
    // Each slope's system, ratio, and lever, under the plot; the ratio also ends
    // its segment.
    if (slopes.length) {
      const list = make("div", undefined, { class: "slopes" });
      for (const { s, slope } of slopes) {
        const item = make("span");
        item.append(named(s.system), ` ${s.lane} ${slope.label} · ${slope.lever}`.replace(/\s+/g, " "));
        list.append(item);
      }
      box.append(list);
    }
    return box;
  }

  function statChanges(slopes, scale, facet = "") {
    const bySystem = new Map();
    for (const entry of slopes) {
      const system = entry.s.system;
      if (!bySystem.has(system)) bySystem.set(system, []);
      bySystem.get(system).push(entry);
    }
    return [...bySystem].map(([system, entries]) => {
      const range = entries[0].slope.lever;
      const shared = entries.every(({ slope }) => slope.lever === range);
      const words = entries.map(({ s, slope }) => [s.lane, s.stat, slope.label].filter(Boolean).join(" ") + (shared ? "" : ` (${slope.lever})`));
      if (shared) words.push(range);
      if (scale) words.push("flat is ideal");
      const item = make("span");
      item.append(named(system), ` ${[facet, ...words].filter(Boolean).join(" · ")}`);
      return item;
    });
  }

  // Why system s has no point of chart c: at placement `place`, from its failed
  // or skipped records and planned jobs there, else over every placement the
  // chart draws.
  function reasonOf(c, s, place) {
    const cov = c.coverage;
    if (!cov) return "";
    return (place ? cov.places[place] || {} : cov.reasons)[s] || "";
  }

  // The coverage line under chart c of card `key`: how many shown systems it
  // draws a mark of, at the placement a row chart shows and the held values,
  // and why each other has none. With gapsOnly, give only the missing placements
  // of drawn systems, or null if there are none.
  function coverage(key, c, gapsOnly = false) {
    const of = c.coverage.of.filter((s) => !state.hide.has(s));
    const H = heldOf(key, c);
    const heldText = (s) => (c.held ? chipsOf(H.of(s), c.benchmark) : "");
    let have, at = "", missing = {}, elsewhere;
    if (isAxis(c)) {
      const series = shownSeries(key, c).filter((s) => s.points.length);
      have = new Set(series.map((s) => s.system));
      if (c.stats?.length && c.x.kind === "scale") {
        const atX = new Map();
        for (const line of series) for (const p of line.points) {
          if (!atX.has(p.x)) atX.set(p.x, new Set());
          atX.get(p.x).add(`${p.ranks}r·${p.nodes}n`);
        }
        const observed = [...new Set(c.x.values.flatMap((x) => [...atX.get(x) || []]))];
        const hidden = c.facets ? state.facet[key][c.facets.param] || new Set() : new Set();
        for (const s of have) {
          const held = Object.entries(H.of(s));
          const places = new Set(cardOf[key].p.numbers.filter((r) => r.system === s &&
            (!c.facets || !hidden.has(r.params[c.facets.param])) &&
            held.every(([k, v]) => !(k in r.params) || r.params[k] === v)).map((r) => r.place));
          const gaps = observed.filter((p) => !places.has(p));
          if (gaps.length) missing[s] = gaps.map((p) => `${reasonOf(c, s, p) || "no cell"} at ${p}`).join(", ");
        }
      }
      const atHeld = (s) => c.series.some((x) => x.system === s && fitsHeld(H, s, x.held));
      elsewhere = (s) => (atHeld(s) ? "only in a hidden column" : c.series.some((x) => x.system === s) && heldText(s) ? `no cell at ${heldText(s)}` : "");
    } else if (c.type === "controls") {
      const { rows, fell } = controlRows(c);
      at = fell || state.place;
      have = new Set(rows.map((r) => r.system));
      elsewhere = (s) => c.rows.some((r) => r.system === s) && `no cell at ${at}`;
    } else if (c.type === "cumulative" || c.type === "stragglers") {
      const items = c.lines ?? c.rows;
      const { rows, fell } = atHeldPlace(key, c, items);
      at = fell || state.place;
      have = new Set(rows.map((l) => l.system));
      elsewhere = (s) => (items.some((l) => l.system === s && l.place === at) && heldText(s) ? `no cell at ${heldText(s)}` : "");
    } else {
      const { rows, place } = shownRows(key, c);
      at = c.by_place ? "" : place || state.place;
      have = new Set(rows.flatMap((r) => r.marks.map((m) => m.system)));
      for (const r of rows) missing = { ...r.missing, ...missing };
      const has = (s, rs) => rs.some((r) => r.marks.some((m) => m.system === s));
      const here = at ? c.rows.filter((r) => r.place === at) : c.rows;
      elsewhere = (s) => (has(s, here) && heldText(s) ? `no cell at ${heldText(s)}` : has(s, c.rows) && at ? `no cell at ${at}` : "");
    }
    const gaps = of.filter((s) => c.stats?.length && have.has(s) && missing[s]).map((s) => `${s}: ${missing[s]}`);
    if (gapsOnly) return gaps.length ? make("p", gaps.join(" · "), { class: "note" }) : null;
    const whys = Object.fromEntries(of.filter((s) => !have.has(s)).map((s) => [s, missing[s] || elsewhere(s) || reasonOf(c, s, at) || "no record"]));
    const n = of.filter((s) => have.has(s)).length;
    const head = `${countNumber(n)} of ${countText(of.length, "selected system")} ${n === 1 ? "has" : "have"} this cell${at ? ` at ${at}` : ""}`;
    return make("p", [head, ...Object.entries(whys).map(([s, w]) => `${s}: ${w}`), ...gaps].join(" · "), titled({ class: "note" }, messagesOf(c.benchmark, whys)));
  }

  // The systems that chart c draws in color: every shown system with a series,
  // and, past three systems on a chart whose lines can cross, the one system in
  // focus.
  const MOST_COLORS = 3;
  const statisticPanels = (c, series) => (
    c.stats?.length && new Set(series.map((s) => s.facet)).size <= 3
    && new Set(series.map((s) => s.system)).size > 1 ? c.stats : []
  );
  // The Focus control's system: the reader's pick, else the first shown system
  // with a headline value at the placement in a benchmark the Board shows, so
  // the control never opens on a system with no data there. A chart that does
  // not draw that system focuses its first.
  const focusOf = (systems) => {
    const { keep } = boardPick();
    const rows = board().filter((r) => keep.has(r.benchmark)).map((r) => rowOf(r.benchmark));
    const sys = shown();
    const pick = sys.includes(state.focus) ? state.focus
      : sys.find((s) => rows.some((r) => r.cells.some((c) => c.system === s && c.value !== null))) || sys[0];
    return systems.includes(pick) ? pick : systems[0];
  };

  // The axis chart c of card `key`, its facet columns sharing the w px width, or
  // with `one`, only the column its card's selection reads (`heldColumn`) and a
  // note naming the others, so a Board tile's one column gets the whole width for
  // its scale tick labels. Statistic panels share the chart's axes and give
  // each statistic a plot with a line per system. Other line charts past three
  // systems draw emphasis panels, each coloring one system on the same axes.
  function axisChart(key, c, w, h, { one, stat, side, supportRow }) {
    const H = heldOf(key, c);
    const series = c.series.filter((s) => !state.hide.has(s.system) && fitsHeld(H, s.system, s.held));
    if (!series.length) return [make("p", "No system has this metric at these settings.", { class: "note" })];
    const { shown: shownValues, empty } = facetColumns(key, c);
    const values = one ? [heldColumn(key, c)].filter((v) => shownValues.includes(v)) : shownValues;
    if (!values.length) return [make("p", `No shown ${c.facets.param} column has this metric at these settings.`, { class: "note" })];
    const ys = c.y.scale === "log" ? [c.y.lo, c.y.hi] : [Math.min(0, c.y.lo), c.y.hi];
    // Only the facet columns drawn count, so a system whose series all sit in a
    // hidden column takes no panel and no focus.
    const drawn = values[0] === undefined ? series : series.filter((s) => values.includes(s.facet));
    const y = c.y.unit === "ratio"
      ? ratioAxis(drawn.flatMap((s) => s.points.flatMap((p) => [p.min, p.max])))
      : c.y.unit === "share" && c.y.scale === "linear" ? charts.SHARES : axis(ys, axisFmt(c.y.unit), c.y.scale === "log");
    const systems = names.filter((n) => drawn.some((s) => s.system === n));
    const stats = statisticPanels(c, drawn);
    const emphasis = !c.stats?.length && systems.length > MOST_COLORS
      && drawn.some((s) => s.form !== "dots");
    const panels = stat ? [stat] : stats.length ? stats : emphasis && !one ? systems : [];
    // Fit the closest tick labels beside the y margin and end labels. Columns
    // that do not fit wrap, down to one full-width column per row.
    const x = xAxis(c, drawn);
    const gap = x.log2 && x.ticks.length > 1
      ? Math.min(...x.ticks.slice(1).map(([v], i) => Math.log2(v / x.ticks[i][0])))
        / Math.log2(x.max / x.min)
      : 1;
    const wide = 6.5 * Math.max(0, ...x.ticks.flatMap(([, t]) =>
      String(t).split("\n").map((line) => line.length)));
    const endLabels = [...new Set(drawn.map(seriesEnd))];
    const laneWidth = statLane(c, drawn, endLabels);
    const need = Math.max(240,
      Math.ceil(charts.margin(y, c.y.title) + (wide + 8) / gap + laneWidth + 8));
    const stackStats = side && stats.length;
    const count = Math.max(1, panels.length);
    const across = stats.length ? (supportRow ? count : 1)
      : Math.max(1, Math.min(count,
        Math.floor((w + 16) / (values.length * (need + 8) + 8))));
    const width = Math.floor((w - 16 * (across - 1)) / across);
    const per = Math.max(1,
      Math.min(values.length, Math.floor((width + 8) / (need + 8))));
    const each = Math.floor((width - 8 * (per - 1)) / per);
    const rows = Math.ceil(count / across) * Math.ceil(values.length / per);
    const minHeight = 130;
    // Leave room between rows for column titles, slope notes, and gaps.
    const rowSpace = emphasis && !one ? 70 : 76;
    const tall = stackStats ? minHeight
      : Math.min(h, Math.max(minHeight, Math.floor(860 / rows) - rowSpace));
    const facetRows = (vals, style) => {
      const wrapped = [];
      const options = { ...style, narrow: each < need };
      for (let i = 0; i < vals.length; i += per) {
        const row = make("div", undefined, { class: "facets" });
        row.append(...vals.slice(i, i + per).map((f) =>
          column(c, drawn, y, f, each, tall, options)));
        wrapped.push(row);
      }
      return wrapped;
    };
    const rest = shownValues.filter((v) => !values.includes(v)).map((v) => facetLabel(c, v));
    const out = [];
    if (!panels.length) {
      const style = emphasis ? { focus: focusOf(systems) } : {};
      out.push(...facetRows(values, style));
      if (c.stats?.length) {
        out.push(statLegend(c.stats, c.stat_legend ?? "the median over repeats"));
      }
    } else {
      const grid = make("div", undefined, { class: stats.length ? "stat-panels" : "emph" });
      grid.style.gridTemplateColumns = `repeat(${across}, minmax(0, 1fr))`;
      const panelLane = stats.length ? statLane(c, drawn, endLabels, each) : undefined;
      for (const label of panels) {
        const panel = make("div", undefined, stats.length ? { class: "stat-panel" } : { class: "emph-panel", "data-focus": label });
        const head = stats.length ? make("p", label, { class: "stat-head" }) : make("p", undefined, { class: "emph-head" });
        if (emphasis) head.append(named(label), " · others gray");
        panel.append(head);
        const style = stats.length ? { stat: label, laneWidth: panelLane } : { focus: label };
        const panelValues = stats.length
          ? values.filter((f) => f === undefined
            || drawn.some((s) => s.facet === f && s.stat === label))
          : values;
        panel.append(...facetRows(panelValues, style));
        grid.append(panel);
      }
      out.push(grid);
      if (stats.length) {
        const note = c.stat_note ?? "Each value is the median over repeats.";
        out.push(make("p", note, { class: "note" }));
      }
    }
    if (c.stats?.length) {
      const changes = make("div", undefined, { class: "slopes" });
      for (const f of values) {
        const slopes = drawn.filter((s) => s.slope && (!stat || s.stat === stat)
          && (f === undefined || s.facet === f)).map((s) => ({ s, slope: s.slope }));
        const facet = values.length > 1 ? facetLabel(c, f) : "";
        changes.append(...statChanges(slopes, c.x.kind === "scale", facet));
      }
      if (changes.children.length) out.push(changes);
      if (stat) {
        const others = new Intl.ListFormat("en").format(
          stats.filter((s) => s !== stat));
        out.push(make("p", `${others} in the Dossier`, { class: "note" }));
      }
    }
    if (emphasis && one) out.push(make("p", `${focusOf(systems)} in color, ${countText(systems.length - 1, "other")} gray · Focus picks the system`, { class: "note" }));
    if (rest.length) out.push(make("p", `Also in the Dossier: ${rest.join(", ")}`, { class: "note" }));
    if (empty.length) {
      const at = chipsOf(H.shared, c.benchmark);
      out.push(make("p", `Not drawn: ${empty.map((v) => `${facetLabel(c, v)}, no shown cell${at ? ` at ${at}` : ""}`).join("; ")}`, { class: "note" }));
    }
    return out;
  }

  // The facet columns of axis chart c of card `key`: `shown`, those the reader
  // did not hide that hold a shown series at the held values, in facet order,
  // and `empty`, those the reader did not hide that hold none, which are named,
  // never drawn as empty frames. Without facets, one column.
  function facetColumns(key, c) {
    if (!c.facets) return { shown: [undefined], empty: [] };
    const hidden = state.facet[key][c.facets.param] || new Set();
    const H = heldOf(key, c);
    const filled = new Set(c.series.filter((s) => !state.hide.has(s.system) && fitsHeld(H, s.system, s.held)).map((s) => s.facet));
    const open = c.facets.values.filter((v) => !hidden.has(v));
    return { shown: open.filter((v) => filled.has(v)), empty: open.filter((v) => !filled.has(v)) };
  }

  // The facet column of axis chart c of card `key` that the card's selection
  // reads: the shown column at the selection's held value of the facet param,
  // else the first shown column. A Board tile draws it and its Numbers table
  // lists it, so the tile reads the cells of the scoreboard row.
  function heldColumn(key, c) {
    const { shown } = facetColumns(key, c);
    const sel = cardOf[key] ? selection(cardOf[key]) : null;
    const held = sel && c.facets ? sel.held[c.facets.param] : undefined;
    return shown.includes(held) ? held : shown[0];
  }

  // The rows of row chart c of card `key` that the view shows: those at the
  // held values the card's selection reads, each mark and missing system at its
  // own system's held values (`heldOf`), never another held value's, without
  // hidden systems; every placement's when c keeps a row per placement, else the
  // picked placement's, or, when it has none, those of the placement with the
  // most rows, the largest on a tie, so no chart is drawn empty. `place` names a
  // fallback placement, and `none` the held values when no row has them.
  function shownRows(key, c) {
    const H = heldOf(key, c);
    const fits = (r, s) => fitsHeld(H, s, r.held);
    const atHeld = c.rows
      .map((r) => ({ ...r, marks: r.marks.filter((m) => fits(r, m.system)), missing: Object.fromEntries(Object.entries(r.missing).filter(([s]) => fits(r, s))) }))
      .filter((r) => r.marks.length || Object.keys(r.missing).length);
    const none = c.rows.length && !atHeld.length ? `no row at ${chipsOf(H.shared, c.benchmark)}` : "";
    const visible = atHeld
      .map((r) => ({ ...r, marks: r.marks.filter((m) => !state.hide.has(m.system)), missing: Object.fromEntries(Object.entries(r.missing).filter(([s]) => !state.hide.has(s))) }))
      .filter((r) => r.marks.length || Object.keys(r.missing).length);
    if (c.by_place) return { rows: visible, place: null, none };
    const here = visible.filter((r) => r.place === state.place);
    if (here.length || !visible.length) return { rows: here, place: null, none };
    const place = fullest(visible);
    return { rows: visible.filter((r) => r.place === place), place, none };
  }
  // The placement of the most of `rows`, the largest on a tie.
  const fullest = (rows) => {
    const count = {};
    for (const r of rows) count[r.place] = (count[r.place] || 0) + 1;
    return Object.keys(count).sort((a, b) => count[a] - count[b] || placeSort(a) - placeSort(b)).pop();
  };
  const placeSort = (label) => {
    const [r, n] = scaleOf(label);
    return r * 1000 + n;
  };

  // Note `note` in lines of at most `px` px at about 6.5 px per character: it
  // breaks at each ` · ` or `: ` that would overrun the line, and a part still
  // too long breaks at its spaces, so a narrow tile never cuts it at the card's
  // edge.
  function wrap(note, px) {
    const fits = (t) => 6.5 * t.trimEnd().length <= px;
    const out = [];
    for (const part of note.split(/(?<= · |: )/)) {
      if (out.length && fits(out[out.length - 1] + part)) {
        out[out.length - 1] += part;
        continue;
      }
      // A word wider than a line breaks into line-long pieces.
      const room = Math.max(1, Math.floor(px / 6.5));
      const words = part.split(/(?<= )(?!· )/).flatMap((w) => (fits(w) ? [w] : w.match(new RegExp(`.{1,${room}}`, "gu"))));
      let line = "";
      for (const word of words) {
        if (line && !fits(line + word)) {
          out.push(line);
          line = word;
        } else line += word;
      }
      out.push(line);
    }
    return out.map((t) => t.replace(/ ·\s*$/, "").trimEnd()).filter(Boolean);
  }

  // Row chart c of card `key`, w px wide: a label column, the plot on c's value
  // axis, and the note column, one 24 px row per shown row under a heading per
  // panel.
  function rowChart(key, c, w, h0 = 0) {
    const { rows, place: fell } = shownRows(key, c);
    if (!rows.length) return null;
    const fmt = fmtOf(c.x.unit);
    // A pair or parts row joins its open and filled marks.
    const paired = c.type === "pair" || c.type === "parts";
    const H = heldOf(key, c);
    // A system's line sits at that system's held values, a shared line at those
    // of some drawn mark.
    const refAt = (f, s) => Object.entries(f.held || {}).every(([k, v]) => H.of(s)[k] === v);
    const all = (c.refs || []).filter((f) => (f.system === null ? rows.some((r) => r.marks.some((m) => refAt(f, m.system))) : refAt(f, f.system) && rows.some((r) => r.label === f.system && r.place === f.place)));
    // A limit over 30 times the largest mark on a log axis, such as a 90 s
    // timeout over µs delays, would crush the marks into a sliver, so it leaves
    // the axis and is named at the plot's right end instead.
    const top0 = Math.max(0, ...rows.flatMap((r) => r.marks.map((m) => m.max)));
    const far = (f) => f.system === null && c.x.scale === "log" && top0 > 0 && f.value > 30 * top0;
    const offRefs = all.filter(far);
    const refs = all.filter((f) => !far(f));
    const vals = [...rows.flatMap((r) => r.marks.flatMap((m) => [m.min, m.max])), ...refs.map((f) => f.value)].filter((v) => c.x.scale !== "log" || v > 0);
    const ax = axis(c.x.scale === "log" ? vals : [0, ...vals], axisFmt(c.x.unit), c.x.scale === "log");
    // A row's note: a dots chart's values, each named by its system unless the
    // row is that system's, such as fio.job's PRISM / fio ratio of a section on
    // each system, the row's note, and each system without a mark.
    const valuesOf = (r) => (c.type === "dots" ? r.marks.map((m) => (m.system === r.label ? fmt(m.value) : `${m.system} ${fmt(m.value)}`)) : []);
    const noteOf = (r) => [...valuesOf(r), r.note, ...Object.entries(r.missing).map(([sys, why]) => `⊘ ${sys} ${why}`)].filter(Boolean).join(" · ");
    // The note column widens, up to 30% of the chart, to hold its longest note
    // at about 6.5 px per character.
    const longest = Math.max(0, ...rows.map((r) => noteOf(r).length));
    // The label column fits the longest label at about 6.6 px per character, up
    // to 40% of the chart.
    const longLabel = Math.max(0, ...rows.map((r) => `${r.label}${c.by_place ? ` · ${r.place}` : ""}`.length));
    const L = Math.min(Math.round(w * 0.4), Math.max(64, Math.ceil(longLabel * 6.6) + 12)), T = 8;
    // It also takes, up to 45% of the chart, the longest part between two
    // separators, so a part breaks at its spaces only in a narrow tile.
    const part = Math.max(0, ...rows.flatMap((r) => noteOf(r).split(/ · |: /).map((t) => t.length + 1)));
    const R = Math.max(
      Math.min(Math.round(w * 0.3), Math.max(Math.min(136, Math.round(w * 0.22)), Math.ceil(longest * 6.5) + 16)),
      Math.min(Math.round(w * 0.45), Math.ceil(part * 6.5) + 12),
    );
    // A label wider than the label column wraps onto a second line, at its first
    // space when both halves fit, such as a run name over its target, else at
    // its spaces, and a third line's words join the
    // second, cut at their start, so the end of the name, where system names
    // differ, stays in view; the tooltip holds the whole label.
    const labelLines = (label) => {
      const cut = label.indexOf(" ");
      const [run, target] = [label.slice(0, cut), label.slice(cut + 1)];
      if (6.5 * label.length > L - 8 && cut > 0 && 6.5 * Math.max(run.length, target.length) <= L - 8) return [run, target];
      const got = wrap(label, L - 8);
      if (got.length <= 2) return got;
      const room = Math.max(6, Math.floor((L - 8) / 6.6));
      const rest = got.slice(1).join(" ");
      return [got[0], rest.length > room ? `…${rest.slice(1 - room)}` : rest];
    };
    const lines = [];
    let panel = null;
    for (const r of rows) {
      if (r.panel !== panel) { lines.push({ head: r.panel }); panel = r.panel; }
      lines.push({ row: r, note: wrap(noteOf(r), R - 12), label: labelLines(`${r.label}${c.by_place ? ` · ${r.place}` : ""}`) });
    }
    const pos = (v) => {
      const t = ax.log ? (Math.log10(v) - Math.log10(ax.min)) / (Math.log10(ax.max) - Math.log10(ax.min)) : (v - ax.min) / (ax.max - ax.min || 1);
      return L + (w - L - R) * Math.min(1, Math.max(0, t));
    };
    const lineRefs = refs.filter((f) => f.system === null).sort((a, b) => a.value - b.value);
    // Each limit label, right-aligned at its line and about 6.5 px a character,
    // takes the first line of labels where it clears the last one by 6 px.
    const ends = [];
    const lane = lineRefs.map((f) => {
      const x = pos(f.value), a = x - 6.5 * f.label.length;
      let k = ends.findIndex((e) => a > e + 6);
      if (k < 0) k = ends.push(x) - 1;
      else ends[k] = x;
      return k;
    });
    const top = 14 * (ends.length + (offRefs.length ? 1 : 0));
    // A lead row chart grows its rows toward height h0, up to 64 px, or 96 px for
    // one or two rows, so it stays the card's main element. A panel heading is a
    // 22 px line.
    const heads = lines.filter((l) => l.head !== undefined).length;
    const nRows = lines.length - heads;
    const HH = heads ? 22 : 0;
    const RH = Math.max(24, Math.min(nRows <= 2 ? 96 : 64, Math.floor((h0 - T - top - 28 - heads * HH) / nRows)));
    // A row is tall enough for its note's lines, 14 px each, so no two notes
    // or note lines overlap.
    const ys = [];
    let at = T + top;
    for (const l of lines) {
      const tall = l.head !== undefined ? HH : Math.max(RH, 14 * l.note.length + 4, 14 * l.label.length + 4);
      ys.push(at + tall / 2);
      at += tall;
    }
    const h = at + 28;
    const svg = shape("svg", { viewBox: `0 0 ${w} ${h}`, width: w, height: h, role: "img", "aria-label": c.title });
    const text = (t, attrs) => { const e = shape("text", { "font-size": 11, ...attrs }); e.textContent = t; svg.append(e); return e; };
    // Every k-th tick keeps its label, for the smallest k that leaves 7 px per
    // character of the longest label between two labels.
    const step = (w - L - R) / Math.max(1, ax.ticks.length - 1);
    const every = Math.max(1, Math.ceil((7 * Math.max(...ax.ticks.map(([, t]) => t.length)) + 8) / step));
    ax.ticks.forEach(([v, t], i) => {
      svg.append(shape("line", { class: "grid", x1: pos(v), x2: pos(v), y1: T + top, y2: h - 24 }));
      if (i % every === 0) text(t, { class: "ink3", x: pos(v), y: h - 10, "text-anchor": "middle" });
    });
    // A limit is a 1 px line across the rows with its label above it, on a
    // second line when it would sit within 40 px of the previous label.
    lineRefs.forEach((f, i) => {
      svg.append(shape("line", { class: "ideal", x1: pos(f.value), x2: pos(f.value), y1: T + top - 2, y2: h - 24 }));
      text(f.label, { class: "ink3", x: pos(f.value), y: T + 6 + 14 * lane[i], "text-anchor": "end" });
    });
    if (offRefs.length) {
      const edge = w - R;
      svg.append(shape("line", { class: "reftick", x1: edge, x2: edge, y1: T + top - 4, y2: T + top + 4 }));
      text(`${offRefs.map((f) => f.label).join(" · ")}, off scale →`, { class: "ink3", x: edge, y: T + 6 + 14 * ends.length, "text-anchor": "end" });
    }
    lines.forEach((line, i) => {
      const y = ys[i];
      if (line.head !== undefined) { text(String(line.head), { class: "ink2", x: 4, y: y + 4, "font-weight": 600 }); return; }
      const r = line.row;
      const place = c.by_place ? ` · ${r.place}` : "";
      const label = `${r.label}${place}`;
      const tip = shape("title");
      tip.textContent = label;
      const [head = "", ...tail] = line.label;
      const t0 = text(head, { class: "ink2", x: L - 8, y: y + 4 - 6 * tail.length, "text-anchor": "end" });
      for (const more of tail) {
        const span = shape("tspan", { x: L - 8, dy: 12 });
        span.textContent = more;
        t0.append(span);
      }
      t0.append(tip);
      const xs = r.marks.map((m) => pos(m.value));
      if (xs.length > 1 && c.type !== "group" && c.type !== "strip") svg.append(segment(Math.min(...xs), Math.max(...xs), y, paired ? "pairseg" : "rung"));
      for (const m of r.marks) {
        // A parts chart's open marks tell its levels apart, so a hollow mark
        // there keeps its mark and has a dashed outline.
        const dash = c.type === "parts" && m.hollow;
        if (c.type !== "ladder" && c.type !== "strip" && m.min !== m.max) {
          svg.append(segment(pos(m.min), pos(m.max), y, "whisk"));
        }
        const kind = c.type === "ladder" || c.type === "classes" ? STAT_MARKS[m.stat][0] : m.shape;
        // A node-local control's row is gray, as its capacity series is.
        const slot = r.control ? "muted" : m.slot;
        const cls = (m.open || (m.hollow && !dash) ? `hollow l${slot}` : `mark s${slot}`) + (dash ? " dash" : "");
        const calls = c.type === "dots" && nfsCalls.has(m.pin) ? `, ${nfsCalls.get(m.pin)}` : "";
        const scope = c.scope ? `, ${c.scope}` : "";
        const words = m.open_from_ns == null ? fmt
          : (v) => fmtLatency(v, m.open_from_ns);
        const readout = `${m.system} ${m.stat}: ${words(m.value)}, ` +
          `${words(m.min)} to ${words(m.max)}, ${countText(m.repeats, "repeat")}`;
        const dot = mark(kind, pos(m.value), y, cls, readout + scope + calls);
        dot.setAttribute("data-stat", m.stat);
        dot.setAttribute("data-system", m.system);
        svg.append(pinnable(dot, m.pin));
      }
      for (const f of refs.filter((f) => f.system === r.label && f.place === r.place)) {
        const tick = shape("line", { class: "reftick", x1: pos(f.value), x2: pos(f.value), y1: y - 8, y2: y + 8 });
        const tip = shape("title");
        tip.textContent = `${f.label}: ${fmt(f.value)}`;
        tick.append(tip);
        svg.append(tick);
      }
      // A dots row left of every limit line, such as a paced scan rate far
      // under its asked rate, reads its note beside its mark, not in the note
      // column past the limits where another row's note sits.
      const [first = "", ...more] = line.note;
      const reach = Math.max(...r.marks.map((m) => pos(m.max))) + 8;
      const wide = 6.5 * Math.max(...line.note.map((l) => l.length));
      const nx = c.type === "dots" && r.marks.length && lineRefs.length && reach + wide < pos(lineRefs[0].value) - 6 ? reach : w - R + 8;
      const t = text(first, { class: "ink2", x: nx, y: y + 4 - 7 * more.length });
      for (const line of more) {
        const span = shape("tspan", { x: nx, dy: 14 });
        span.textContent = line;
        t.append(span);
      }
    });
    const box = make("div", undefined, { class: "rowchart" });
    if (fell) box.append(make("p", `At ${fell}: no row at ${state.place}`, { class: "note" }));
    box.append(svg);
    if (c.type === "ladder" || c.type === "classes") {
      const stats = Object.keys(STAT_MARKS).filter((k) => rows.some((r) => r.marks.some((m) => m.stat === k)));
      const each = c.type === "ladder" ? "the median over repeats" : "of the class's turns pooled over repeats";
      box.append(statLegend(stats, each));
    }
    for (const label of [...new Set(refs.filter((f) => f.system !== null).map((f) => f.label))]) box.append(make("p", `│ ${label}`, { class: "note" }));
    if (paired) box.append(make("p", `open mark ${c.levels[0]} · filled mark ${c.levels[1]}`, { class: "note" }));
    return box;
  }

  // Cumulative chart c of card `key`, w px wide: a panel per read pattern on
  // one log axis of the delay upper bound, a step line per shown cell of the
  // share of its polls that saw the new state by each bound, and under each
  // panel how many of each line's polls timed out, which no step holds.
  function cumulative(key, c, w) {
    const { rows: lines, fell } = cumulativeLines(key, c);
    const box = make("div", undefined, { class: "rowchart" });
    if (fell) box.append(make("p", `At ${fell}: no line at ${state.place}`, { class: "note" }));
    const x = axis(lines.flatMap((l) => l.points.map(([top]) => top)), fmtNs, true);
    const y = { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, `${v * 100}%`]) };
    const panels = c.panels.filter((p) => lines.some((l) => l.panel === p));
    const each = Math.floor((w - 8 * (panels.length - 1)) / panels.length);
    const steps = (l) => l.points.flatMap(([top, share], i) => [[top, i ? l.points[i - 1][1] : 0], [top, share]]);
    const row = make("div", undefined, { class: "facets" });
    for (const p of panels) {
      const mine = lines.filter((l) => l.panel === p);
      const col = make("div", undefined, { class: "facet" });
      col.append(make("h5", p));
      col.append(chart({ x, y, lines: mine.map((l) => ({ cls: `l${l.slot}`, pts: steps(l), label: l.system })), xlabel: "delay upper bound (log10)", ylabel: "", w: each, h: 150 }));
      col.append(make("p", mine.map((l) => `${l.system}: ${countNumber(l.timeouts)} of ${countText(l.polls, "poll")} timed out`).join(" · "), { class: "note" }));
      row.append(col);
    }
    box.append(row);
    return box;
  }

  // A check cell's exact counts and what follows them: the timeouts, the runs
  // that hold a violation or timeout when the cell holds two or more, the
  // superseded attempts among them, and whether a held check ran on one host.
  const checkRatio = (cell) => cell.misses || `${countNumber(cell.violations)} / ${countNumber(cell.checked)}`;
  const checkMore = (cell) => [
    ...(cell.timed_out ? [`${countNumber(cell.timed_out)} timed out`] : []),
    ...(cell.event_runs && cell.runs > 1 ? [`in ${countNumber(cell.event_runs)} of ${countText(cell.runs, "run")}`] : []),
    ...(cell.superseded_runs ? [`in ${countText(cell.superseded_runs, "superseded attempt")}`] : []),
    ...(cell.one_host ? ["on one host"] : []),
  ];
  // Only a promised check that held reads green.
  const checkClass = (cell) => `check ${cell.state}${cell.promised ? " promised" : ""}`;
  // A check row's name, with its agents-per-rank level when the matrix splits them.
  const checkName = (r) => (r.level ? `${r.property} · ${r.level}` : r.property);

  // Check matrix c: a row per property with a shown cell, a column per shown
  // system and placement, only the picked placement's when `here`.
  function checksTable(c, here = false) {
    const found = [];
    const sameColumn = (a, b) => a.system === b.system && a.place === b.place;
    for (const r of c.rows) for (const cell of r.cells) {
      const at = cell.place === state.place || (c.by_place && !here);
      if (!state.hide.has(cell.system) && at && !found.some((col) => sameColumn(col, cell))) found.push(cell);
    }
    const cols = [...found.filter((col) => col.place === state.place), ...found.filter((col) => col.place !== state.place)];
    const table = make("table", undefined, { class: "checks" });
    const head = make("tr");
    head.append(make("th", "property"));
    for (const { system, place } of cols) {
      const th = make("th");
      th.append(named(system), c.by_place ? ` ${place}` : "");
      head.append(th);
    }
    table.append(head);
    // The note opens on the example of the worst shown cell that holds one, so a
    // broken promise reads its example without a click; a click shows another.
    const example = make("p", "", { class: "note example" });
    const say = (cell, prop) => { example.textContent = `${cell.system} ${prop}${c.by_place ? ` at ${cell.place}` : ""}: ${cell.example}`; };
    let worst = null;
    for (const r of c.rows) {
      if (!r.cells.some((x) => cols.some((col) => sameColumn(col, x)))) continue;
      const tr = make("tr");
      const th = make("th", r.property, { scope: "row" });
      if (r.level) th.append(make("small", r.level));
      tr.append(th);
      for (const col of cols) {
        const cell = r.cells.find((x) => sameColumn(col, x));
        const td = make("td", undefined, { class: cell ? checkClass(cell) : "check" });
        if (cell) {
          const words = cell.state === "unchecked" ? "not checked" : cell.state === "inconclusive" ? `inconclusive · ${checkRatio(cell)}` : checkRatio(cell);
          td.append(make("b", `${CHECK_ICONS[cell.state]} `), words);
          for (const more of checkMore(cell)) td.append(" ", make("span", `· ${more}`));
          td.append(make("small", cell.promised ? "promised" : "not promised"));
          if (cell.example) {
            td.onclick = () => say(cell, checkName(r));
            const rank = EXAMPLE_ORDER.indexOf(cell.state);
            if (rank >= 0 && (!worst || rank < worst.rank)) worst = { cell, prop: checkName(r), rank };
          }
        }
        tr.append(td);
      }
      table.append(tr);
    }
    if (worst) say(worst.cell, worst.prop);
    return scroll(table, example);
  }

  // The rows of controls table c at the picked placement, else at the placement
  // with the most rows, which is then `fell`.
  const controlRows = (c) => atPlace(c.rows.filter((x) => !state.hide.has(x.system)));

  // The items at held values across placements, and the rows at the picked placement.
  const atHeldPlace = (key, c, items) => {
    const H = heldOf(key, c);
    const visible = items.filter((r) => !state.hide.has(r.system) && fitsHeld(H, r.system, r.held));
    return { ...atPlace(visible), visible };
  };
  const cumulativeLines = (key, c) => atHeldPlace(key, c, c.lines);

  // Of `visible`, items with a `place`, those at the picked placement, else
  // those at the placement with the most items, which is then `fell`.
  function atPlace(visible) {
    const rows = visible.filter((x) => x.place === state.place);
    if (rows.length || !visible.length) return { rows, fell: null };
    const fell = fullest(visible);
    return { rows: visible.filter((x) => x.place === fell), fell };
  }

  // Controls table c at the picked placement, else at the placement with the
  // most rows, as a row chart falls back: a row per shown system and varying
  // params, the asked sleep beside the measured p50 and its min to max, the
  // repeats with good timing, and the largest skew bound, with no rank or fill.
  function controlsTable(c) {
    const { rows, fell } = controlRows(c);
    const table = make("table", undefined, { class: "nums controls" });
    const head = make("tr");
    const params = rows.some((r) => Object.keys(r.params).length);
    for (const h of ["system", ...(params ? ["params"] : []), "placement", "asked sleep", "measured p50", "min to max", "good timing", "skew bound"]) head.append(make("th", h));
    table.append(head);
    for (const r of rows) {
      const tr = make("tr");
      const who = make("td");
      who.append(named(r.system));
      tr.append(who);
      if (params) tr.append(make("td", chipsOf(r.params, c.benchmark)));
      const p50 = r.p50_ns === null ? "n/a" : fmtNs(r.p50_ns);
      const span = r.p50_ns === null ? "—" : range(fmtNs(r.p50_min_ns), fmtNs(r.p50_max_ns));
      const skew = r.skew_bound_ns === null ? "—" : `≤ ${fmtNs(r.skew_bound_ns)}`;
      const asked = r.sleep_ns === null ? "not recorded" : fmtNs(r.sleep_ns);
      for (const v of [r.place, asked, p50, span, `${countNumber(r.good_timing)} of ${countText(r.repeats, "repeat")}`, skew]) tr.append(numCell(v));
      table.append(pinnable(tr, r.pin));
    }
    const box = scroll();
    if (fell) box.append(make("p", `At ${fell}: no row at ${state.place}`, { class: "note" }));
    box.append(alignHeads(table));
    return box;
  }

  // Counters table c: a row per level of each shown system's sweep, with its
  // counters.
  function countersTable(c) {
    const rows = c.rows.filter((r) => !state.hide.has(r.system));
    return scroll(numbersTable(["sweep", ...c.columns], rows.map((r) => [r.label, ...r.values])));
  }

  const fullDataLink = (href) => ({ href, text: `full data on the ${href.startsWith("run.html") ? "run" : "compare"} page` });

  function stragglerChart(key, c, w) {
    const { rows, fell, visible } = atHeldPlace(key, c, c.rows);
    const box = make("div");
    if (fell) box.append(make("p", `At ${fell}: no row at ${state.place}`, { class: "note" }));
    for (const system of shown()) {
      const r = rows.find((row) => row.system === system);
      if (!r) continue;
      const block = make("div", undefined, { class: "stragglers-block" });
      const { slot } = slotOf[system];
      const head = make("h5");
      head.append(named(system), ` · ${r.place} · repeat ${r.repeat} of ${r.repeats}`);
      const facts = view.straggler_links[r.pin]?.[1];
      const links = facts ? {
        node: { href: facts, text: "this repeat's nodes on the job page" },
        rank: { href: ranksHref(facts), text: "this repeat's ranks on the job page" },
      } : undefined;
      const context = visible.filter((row) => row.system === system && row.place !== r.place)
        .map(({ place: label, median, view: { node_profile, rank_profile } }) => ({ label, median, node_profile, rank_profile }));
      const record = make("small", r.run_id, { class: "stragglers-record" });
      const worst = r.worst === null ? null : {
        ns: r.worst[0], repeat: r.worst[1], href: view.worst_links[r.pin] ?? "",
      };
      block.append(head, record, stragglers(r.view, {
        slot, width: w, context, label: r.place, links, worst,
        idleWords: c.idle_words, idleNote: c.idle_note, median: r.median, opNoun: r.op_noun,
      }));
      box.append(block);
    }
    if (c.section_links.length) {
      const line = make("p", undefined, { class: "note section-links" });
      for (const [label, places] of c.section_links) {
        if (line.children.length) line.append(" · ");
        const section = make("span", `${label}: `);
        const sectionLinks = (places[state.place] || []).map((pin) => view.straggler_links[pin]);
        const links = shown().flatMap((system) => {
          const link = sectionLinks.find((link) => link?.[0] === system);
          return link ? [link] : [];
        });
        if (!links.length) section.append(`no cell at ${state.place}`);
        for (const [i, [system, facts]] of links.entries()) {
          if (i) section.append(", ");
          if (links.length > 1) section.append(`${system} `);
          if (facts) {
            section.append(make("a", "Nodes", { href: facts, "aria-label": `${label} ${system} Nodes` }),
              " / ", make("a", "Ranks", { href: ranksHref(facts), "aria-label": `${label} ${system} Ranks` }));
          } else section.append("no job page");
        }
        line.append(section);
      }
      box.append(line);
    }
    return box;
  }

  // The numbers table of drawn chart d: one row per mark, with the ranks, nodes,
  // and ranks per node of a scale chart, the agents per node of an agents chart,
  // and the note of its row or axis point.
  function twin(d, unit, pins, stat) {
    const fmt = fmtOf(unit);
    const rows = d.table.filter((r) => !state.hide.has(r.system) && (!pins || pins.has(r.pin)) && (!stat || r.lane.split(" · ").at(-1) === stat));
    if (d.spec.type === "outcome_share") {
      return scroll(numbersTable(["system", "x", "k", "n", "share", "95% lower", "95% upper"],
        rows.map((r) => [r.lane ? `${r.system} · ${r.lane}` : r.system, r.x, countNumber(r.outcome.k), countNumber(r.outcome.n), shareValue(r), sci(r.min), sci(r.max)])));
    }
    const scale = rows.some((r) => r.ranks !== null);
    const agents = rows.some((r) => r.agents_per_node !== null);
    const noted = rows.some((r) => r.note);
    const heads = ["system", "x", "median", "min", "max", "repeats", "caveats", ...(scale ? ["ranks", "nodes", "ranks/node"] : []),
      ...(agents ? ["agents/node"] : []), ...(noted ? ["note"] : [])];
    return scroll(numbersTable(heads, rows.map((r) => {
      const words = r.open_from_ns == null ? fmt : (v) => fmtLatency(v, r.open_from_ns);
      return [r.lane ? `${r.system} · ${r.lane}` : r.system, r.x,
        words(r.median), words(r.min), words(r.max), r.repeats, r.caveats.join(", "),
        ...(scale ? [r.ranks, r.nodes, sig(r.rpn)] : []),
        ...(agents ? [sig(r.agents_per_node)] : []), ...(noted ? [r.note] : [])];
    })));
  }

  const FIGURE_BODY = {
    checks: (key, c) => [checksTable(c, state.view === "board")],
    controls: (key, c) => [controlsTable(c)],
    counters: (key, c) => [countersTable(c)],
    leadmap: (key, c) => c.grids.map(leadGrid),
    cumulative: (key, c, w) => [cumulative(key, c, w)],
    stragglers: (key, c, w) => [stragglerChart(key, c, w)],
  };

  function sectionNotes(panel) {
    return [...panel.children].flatMap((child) => child.className === "note" ? [child]
      : child.children ? sectionNotes(child) : []);
  }

  function sharedSectionNotes(grid) {
    if (grid.children.length < 2) return [];
    const notes = [...grid.children].map(sectionNotes);
    const shared = new Map(notes[0].map((note) => [note.textContent, note]));
    for (const panel of notes.slice(1)) {
      const texts = new Set(panel.map((note) => note.textContent));
      for (const word of shared.keys()) if (!texts.has(word)) shared.delete(word);
    }
    for (const panel of notes) {
      for (const note of panel) if (shared.has(note.textContent)) note.remove();
    }
    return [...shared.values()];
  }

  // Drawn chart d of card `card`, w by h px: its title, chart, caption, coverage,
  // the selection's when d is the card's `lead`, and footnotes. A chart
  // keeps its own Numbers toggle when the Dossier numbers table omits its values.
  function figure(card, d, w, h, {
    open = false, lead = false, stat, side = false, supportRow = false,
    section = false, plotHeading = true,
  } = {}) {
    const c = d.spec;
    const box = make(section ? "div" : "figure", undefined, { class: section ? "section-plot" : "fig" });
    box.append(titleOf(c, c.held ? heldOf(card.key, c).shared : {}, section ? (plotHeading ? "h6" : null) : "h4"));
    if (c.type === "sections") {
      const cols = Math.max(1, Math.min(c.panels.length, Math.floor((w + 16) / 448)));
      const width = Math.floor((w - 16 * (cols - 1)) / cols);
      const grid = make("div", undefined, { class: "section-panels" });
      grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
      for (const [label, plots] of c.panels) {
        const panel = make("div", undefined, { class: "section-panel" });
        panel.append(make("h5", label));
        for (const plot of plots) panel.append(figure(card, plot, width, h, { section: true, plotHeading: plots.length > 1 }));
        grid.append(panel);
      }
      box.append(grid, ...sharedSectionNotes(grid));
      return box;
    }
    const bodyOf = FIGURE_BODY[c.type];
    if (bodyOf) box.append(...bodyOf(card.key, c, w));
    else if (isAxis(c)) box.append(...axisChart(card.key, c, w, h, { one: state.view === "board", stat, side, supportRow }));
    else {
      const body = rowChart(card.key, c, w, open ? h : 0);
      const { none } = shownRows(card.key, c);
      if (!body && !none) return null;
      if (!body) {
        box.append(make("p", none, { class: "note" }));
        if (state.view !== "board") box.append(coverage(card.key, c));
        return box;
      }
      box.append(body);
    }
    if (c.stats?.length) box.append(make("p", "Click a mark to open its repeat's ranks on the job page.", { class: "note" }));
    if (d.caption) box.append(make("p", d.caption, { class: "caption" }));
    if (lead && state.view !== "board") {
      const { line, msg } = selCoverage(card);
      box.append(make("p", line, titled({ class: "note" }, msg)));
      if (c.stats?.length && c.x.values.length > 1) {
        const gaps = coverage(card.key, c, true);
        if (gaps) box.append(gaps);
      }
    }
    else if (!["checks", "counters", "leadmap"].includes(c.type) && state.view !== "board") box.append(coverage(card.key, c));
    for (const f of c.footnotes) box.append(make("p", f, { class: "note" }));
    for (const [system, calls] of d.nfs_calls) {
      if (state.hide.has(system)) continue;
      const unit = "NFS metadata calls per op";
      let note = calls;
      if (Array.isArray(calls)) {
        const [lo, hi] = calls.map(callsNum);
        note = lo === hi ? callsPerOpText(lo) : `${lo} to ${hi} ${unit} over its cells`;
      } else if (calls === "not recorded") note = `${unit} ${calls}`;
      box.append(make("p", `${system}: ${note}`, { class: "note" }));
    }
    if (d.table.length && state.view !== "board"
        && (d !== panels(card).lead || c.separate_numbers)) {
      const more = make("details", undefined, { class: "twin" });
      more.append(make("summary", "Numbers"), twin(d, isAxis(c) ? c.y.unit : c.type === "cumulative" ? "%" : c.x.unit, drawnPins(card, d)));
      box.append(more);
    }
    return box;
  }

  // A chart title split at its first ` · ` after the metric into a short title
  // line and a subtitle with the statistic, population, unit, and scale. The
  // title names a byte count the chart holds, such as `Read throughput at 64
  // MiB`, unless it already does.
  function titleOf(c, held = {}, heading = "h4") {
    const box = make("div", undefined, { class: "ftitle" });
    const words = String(c.title).split(" · ");
    const sizes = view.size_params.filter((k) => held[k] !== undefined && !words[0].includes(` at ${held[k]}`)).map((k) => held[k]);
    if (heading) box.append(make(heading, sizes.length ? `${words[0]} at ${sizes.join(", ")}` : words[0]));
    if (words.length > 1) box.append(make("p", words.slice(1).join(" · "), { class: "sub" }));
    return box;
  }

  // The series of axis chart c of card `key` that show now: of shown systems, at
  // the held values, in shown facet columns.
  function shownSeries(key, c, one = false) {
    const H = heldOf(key, c);
    const hidden = c.facets ? state.facet[key][c.facets.param] || new Set() : new Set();
    const held = one && c.facets ? heldColumn(key, c) : undefined;
    return c.series.filter((s) => !state.hide.has(s.system) && !hidden.has(s.facet) && (held === undefined || s.facet === held) && fitsHeld(H, s.system, s.held));
  }

  // The pin keys of the cells that drawn chart d of card `card` shows now: the
  // points of the shown series at the held values, or the marks of the shown
  // rows, or null for a check matrix.
  function drawnPins(card, d) {
    const c = d.spec;
    if (isTable(c) || c.type === "stragglers") return null;
    if (isAxis(c)) return new Set(shownSeries(card.key, c).flatMap((s) => s.points.map((pt) => pt.pin)));
    if (c.type === "cumulative") return new Set(cumulativeLines(card.key, c).rows.map((l) => l.pin));
    return new Set(shownRows(card.key, c).rows.flatMap((r) => r.marks.map((m) => m.pin)));
  }

  // The claim of card `card` at the picked placement, from the CLAIMS templates
  // and its selection: a broken promise, else an inconclusive one, a lead or tie
  // on the metric of the chart that draws the selection when the comparison
  // rule ranks the row, else how many shown systems have the selected cell.
  function claim(card) {
    const fill = (t, vals) => view.claims[t].replace(/\{(\w+)\}/g, (_, k) => vals[k]);
    const sel = selection(card);
    const cols = shown();
    const r = sel && sel.row;
    if (!r) return fill("cover", { k: 0, n: cols.length, place: state.place });
    const cells = r.cells.filter((c) => !state.hide.has(c.system));
    const critical = cells.find((c) => c.check && STATE_OF[c.check.glyph] === "broken") || cells.find((c) => c.critical);
    if (critical && critical.defect) return fill("kept", { defect: critical.defect, system: critical.system });
    if (critical) {
      const where = whereOf(card.b.name, critical.check);
      const property = critical.check.property || (card.b.broken[state.place] || {})[critical.system] || "a promised property";
      return fill(STATE_OF[critical.check.glyph], { property, system: critical.system, where: where && ` in ${where}` });
    }
    const v = viewOf(r);
    const scored = r.label.split(" · ")[1].replace(/ [↑↓]$/, "");
    const { valueOf } = leadValue(card.p, panels(card).lead);
    const byPin = Object.fromEntries(card.p.numbers.map((n) => [n.pin, n]));
    const own = (c) => (c.pin && byPin[c.pin] && byPin[c.pin].median !== null ? valueOf(byPin[c.pin]) : null);
    const drawn = cells.map(own).find((x) => x && x.stat);
    // A chart that draws another metric than the scoreboard row, such as a paced
    // scan's response p99 beside its listings/s, ranks the cells by its values.
    const metric = drawn && drawn.stat !== scored ? drawn.stat : scored;
    if (v && v.members.length) {
      let groups, text;
      const ranked = cells.filter((c) => v.members.includes(c.system));
      if (metric === scored) {
        groups = leadGroups(ranked.map((c) => [c, c.agg]), r.lower);
        text = (c) => c.value;
      } else {
        groups = leadGroups(ranked.map((c) => [c, own(c)]).filter(([, x]) => x && x.median !== null), drawn.unit === "ns");
        text = (c) => {
          const { median, open_from_ns } = own(c);
          return open_from_ns == null ? fmtOf(drawn.unit)(median) : fmtLatency(median, open_from_ns);
        };
      }
      const best = groups[0] || [];
      if (best.length >= 2) {
        // The group can chain, a wide range overlapping two that do not
        // overlap each other, so the claim names the group, never a pair, in
        // the page's system order.
        const names = cells.filter((c) => best.includes(c)).map((c) => c.system);
        const systems = names.length === 2 ? names.join(" and ") : `${names.slice(0, -1).join(", ")}, and ${names[names.length - 1]}`;
        return fill("tie", { systems, metric, place: state.place });
      }
      if (groups.length >= 2) {
        const next = groups[1][0];
        return fill("lead", { best: best[0].system, metric, place: state.place, v_best: text(best[0]), v_next: text(next) });
      }
    }
    return fill("cover", { k: cells.filter((c) => c.value !== null || c.floor).length, n: cells.length, place: state.place });
  }

  // The chart of card `card` that draws its selection, the lead unless the
  // selected cells are in a support chart only, such as a Spread cell beside a
  // Pack lead, and the other charts. A lead with its own numbers gives the
  // capacity charts first place if only they draw the selection.
  function panels(card) {
    const all = [card.p.lead, ...card.p.support];
    const sel = selection(card);
    let lead = all[sel ? sel.panel : 0] || card.p.lead;
    const first = card.p.lead.spec;
    if (sel?.panel && first.separate_numbers) {
      const pins = new Set(sel.row?.cells.map((c) => c.pin));
      lead = all.find((d) => isCapacity(d) && d.table.some((t) => pins.has(t.pin)))
        || lead;
    }
    return { lead, support: all.filter((d) => d !== lead) };
  }

  // The coverage line of card `card`'s selection: how many shown systems have
  // the selected cell at the picked placement, and why each other has none.
  function selCoverage(card) {
    const sel = selection(card);
    const cols = shown();
    const cellOf = (s) => (sel && sel.row ? sel.row.cells.find((c) => c.system === s) : null);
    const have = cols.filter((s) => { const c = cellOf(s); return c && (c.value !== null || c.floor); });
    const held = sel && !sel.row ? `no cell with ${chipsOf(sel.held, card.b.name)}` : "";
    const whys = Object.fromEntries(cols.filter((s) => !have.includes(s)).map((s) => [s, held || (cellOf(s) && cellOf(s).reason) || reasonOf(card.p.lead.spec, s, state.place) || "no record"]));
    const line = [`${countNumber(have.length)} of ${countText(cols.length, "selected system")} ${have.length === 1 ? "has" : "have"} this cell at ${state.place}`, ...Object.entries(whys).map(([s, w]) => `${s}: ${w}`)].join(" · ");
    return { line, msg: messagesOf(card.b.name, whys) };
  }

  // The checks drawn chart of part p, the lead or a support chart.
  const checksOf = (p) => [p.lead, ...p.support].find((d) => d.spec.type === "checks");
  const hasCell = (p) => p.numbers.filter((n) => n.place === state.place && !state.hide.has(n.system));
  const systemsAt = (p) => new Set(hasCell(p).map((n) => n.system)).size;
  // The part a Board tile draws: the first that 2 or more shown systems have a
  // cell of at the picked placement, else the first.
  const tilePart = (b) => b.parts.find((p) => systemsAt(p) >= 2) || b.parts[0];

  // A strip of one icon per property and shown system at the picked placement.
  function checkStrip(d) {
    const box = make("div", undefined, { class: "checkstrip" });
    for (const r of d.spec.rows) {
      for (const cell of r.cells.filter((x) => x.place === state.place && !state.hide.has(x.system))) {
        box.append(make("span", `${CHECK_ICONS[cell.state]} ${checkName(r)} · ${cell.system}`, { class: checkClass(cell), title: [checkRatio(cell), ...checkMore(cell)].join(" · ") }));
      }
    }
    return box;
  }

  // The footer of a tile: one coverage line, and each shown system's value with
  // the pair ratio inside a collapsed `Numbers` block, so a tile stays a plot
  // and two lines.
  function footer(card, lead, stat) {
    const box = make("div", undefined, { class: "foot" });
    const c = lead.spec;
    const { line, msg } = selCoverage(card);
    box.append(make("p", line, { class: "note oneline", title: [line, msg].filter(Boolean).join("\n") }));
    // Numbers is the table twin of the marks the tile draws: an axis lead's held
    // facet column, as axisChart draws it with `one`.
    const more = make("details", undefined, { class: "twin" });
    let pins = drawnPins(card, lead);
    if (pins && isAxis(c) && c.facets) {
      const column = heldColumn(card.key, c);
      pins = new Set(c.series.filter((s) => s.facet === column).flatMap((s) => s.points.map((pt) => pt.pin)).filter((k) => pins.has(k)));
    }
    more.append(make("summary", "Numbers"), isTable(c) ? answers(card, 3) : twin(lead, isAxis(c) ? c.y.unit : c.x.unit, pins, stat));
    box.append(more);
    return box;
  }

  // The width of the content area less room for a vertical scrollbar that the
  // drawn page may add, or `fallback` where the page has no layout.
  const widthOf = (fallback) => ($("families").clientWidth ? $("families").clientWidth - 16 : fallback);

  function boardView() {
    const { keep, line } = boardPick();
    const W = widthOf(0);
    const cols = W ? Math.max(1, Math.floor((W + 16) / 396)) : 4;
    const tileW = W ? Math.floor((W - 16 * (cols - 1)) / cols) : 384;
    const tiles = [];
    const drawn = new Set();
    const inRail = ov.rail.filter((r) => r.recorded.length);
    for (const r of inRail) {
      const b = keep.has(r.name) && view.benchmarks.find((x) => x.name === r.name);
      if (!b) continue;
      const p = tilePart(b);
      const card = cards.find((c) => c.b === b && c.p === p);
      const tile = make("article", undefined, { class: "tile" });
      tile.append(make("p", `${b.family} · ${p.meaning}`, { class: "eyebrow", title: p.meaning }), make("h3", b.name));
      if (p !== b.parts[0]) tile.append(make("span", partText(b.name, p.words), { class: "chip standin", title: `first part has fewer systems at ${state.place}` }));
      tile.append(make("p", claim(card), { class: "claim" }));
      const lead = panels(card).lead;
      const c = lead.spec;
      const stat = c.stats?.length && statisticPanels(c, shownSeries(card.key, c, true)).length ? leadValue(p, lead).stat : undefined;
      const fig = figure(card, lead, tileW - 24, 236, { lead: true, stat });
      if (!fig) continue;
      tile.append(fig);
      for (const c of p.captions) tile.append(make("p", c, { class: "caption" }));
      const checks = checksOf(p);
      if (checks && lead.spec.type !== "checks") tile.append(checkStrip(checks));
      tile.append(footer(card, lead, stat));
      tiles.push(tile);
      drawn.add(b.name);
    }
    // Tiles keep one width; one compact strip under the grid lists the
    // benchmarks this pick leaves out and why.
    const left = inRail.filter((r) => !drawn.has(r.name));
    const grid = make("div", undefined, { class: "tiles" });
    grid.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    grid.append(...tiles);
    const out = [];
    if (line) out.push(make("p", line, { class: "note pickline" }));
    out.push(tiles.length ? grid : make("p", "No charts for this pick.", { class: "note" }));
    if (left.length) out.push(leftOut(left));
    return out;
  }

  // The strip under the Board: each benchmark of `left` with how many shown
  // systems have a cell of the part its tile would draw at the picked placement
  // and their worst outcome there, a button that opens its Dossier.
  function leftOut(left) {
    const tile = make("div", undefined, { class: "leftstrip" });
    tile.append(make("b", `Not on this Board · ${left.length}`));
    const cols = shown();
    for (const r of left) {
      const b = view.benchmarks.find((x) => x.name === r.name);
      const k = b ? systemsAt(tilePart(b)) : 0;
      const coverage = r.family === "Controls" ? "control, not ranked" : `${countNumber(k)} of ${countText(cols.length, "system")} at ${state.place}`;
      const reasons = outcomesAt(r, cols);
      const why = [coverage, ...reasons.filter(([kind]) => kind === reasons[0][0]).map(([, w, n]) => `${countText(n, "system")}: ${w}`)].join(" · ");
      const item = make("button", undefined, { type: "button", class: "leftitem" });
      item.append(make("span", r.name, { class: "mono" }), make("span", why, { class: "note" }));
      item.onclick = () => { state.view = "bench"; state.b = r.name; draw(); };
      tile.append(item);
    }
    return tile;
  }

  // The statistic and value of numbers row n as drawn chart d of part p draws it: d's own
  // metric and statistic where it draws one value per cell, such as `p99 36 ms`
  // under a p99 lead, else the headline. A ladder or stat-lines chart uses the
  // scoreboard row's statistic, else p99 or the last statistic. A cell without
  // that mark reads as `p99 n/a · 50 ops` when the percentile is under its floor.
  function leadValue(p, d) {
    const c = d.spec;
    const ax = isTable(c) ? null : isAxis(c) ? c.y : c.x;
    const ladder = c.type === "ladder";
    const statLines = c.stats?.length && !c.separate_numbers;
    const single = ax && !statLines && !c.separate_numbers
      && !["ladder", "strip", "checks"].includes(c.type);
    const twins = {};
    if (single) for (const t of d.table) twins[t.pin] = twins[t.pin] || t;
    let stat = !single ? "" : ax.stat || (ax.stat_label || "").replace("median of repeat ", "");
    const b = view.benchmarks.find((x) => x.parts.includes(p));
    const mine = (r) => r.cells.some((x) => p.numbers.some((n) => n.pin === x.pin));
    const row = Object.values(ov.boards).flat().find((r) => b && r.benchmark === b.name && mine(r));
    const want = row && (row.label.match(/\b(p50|p90|p99|max)\b/) || [])[1];
    // A strip lead draws each rank, and a check matrix draws no value, so their
    // tiles and numbers name the statistic of the scoreboard row that reads
    // their part, such as workflow.conda's max or coord.claim's p99. A controls
    // table has no scoreboard row, and its value is the p50 it measures.
    const rowStat = ["strip", "checks", "controls"].includes(c.type);
    if (rowStat) stat = c.type === "controls" ? "p50" : want || "";
    if (ladder || statLines) {
      const rungs = statLines ? c.stats : (ax.stat_label || "").replace("median of repeat ", "").split(", ");
      stat = rungs.includes(want) ? want
        : rungs.includes("p99") ? "p99" : rungs[rungs.length - 1];
    }
    if (ladder) {
      for (const t of d.table) if (t.x.endsWith(` · ${stat}`)) twins[t.pin] = twins[t.pin] || t;
    }
    if (statLines) for (const s of c.series) if (s.stat === stat) for (const pt of s.points) twins[pt.pin] = pt;
    const floors = {};
    if (ladder) for (const r of c.rows) for (const m of r.marks) floors[m.pin] = floors[m.pin] || r.floor;
    const valueOf = (n) => {
      const t = twins[n.pin];
      if (t) return { unit: ax.unit, median: t.median, min: t.min, max: t.max, repeats: t.repeats, stat, open_from_ns: t.open_from_ns };
      if (ladder || statLines) {
        const floor = statLines ? `${stat} n/a · ${countText(n.ops, "op")}` : floors[n.pin];
        return { unit: ax.unit, median: null, min: null, max: null, repeats: n.repeats, stat, note: floor || `${stat} n/a` };
      }
      return { unit: p.unit, median: n.median, min: n.min, max: n.max, repeats: n.repeats, stat: rowStat ? stat : "" };
    };
    return { stat, valueOf };
  }

  // The numbers row of each shown system's cell in card `card`'s selection, or
  // null for a system without one.
  function answerCells(card) {
    const sel = selection(card);
    const byPin = Object.fromEntries(card.p.numbers.map((n) => [n.pin, n]));
    return Object.fromEntries(shown().map((s) => {
      const c = sel && sel.row ? sel.row.cells.find((x) => x.system === s) : null;
      return [s, c && c.pin ? byPin[c.pin] || null : null];
    }));
  }

  // Why shown system s has no answer cell for card `card` at the picked placement,
  // as its answer tile words it.
  function noCellWhy(card, s) {
    const sel = selection(card);
    if (sel && !sel.row) return `no cell with ${chipsOf(sel.held, card.b.name)}`;
    const c = sel ? sel.row.cells.find((x) => x.system === s) : null;
    return (c && c.reason) || reasonOf(card.p.lead.spec, s, state.place) || "no record";
  }

  // The client facts that differ between the systems the selection of card
  // `card` compares, whether or not the row ranks, or "" for a clean row.
  function confoundWords(card) {
    const sel = selection(card);
    return factWords(sel && sel.row ? viewOf(sel.row) : null);
  }

  // The client context of answer cell n gives a link to the job page's node
  // facts of the repeat the drawer draws, when that job has a page, after the
  // confounds chip when the compared clients differ.
  function context(n, words) {
    const box = make("span", undefined, { class: "context" });
    const { facts } = view.pins[n.pin];
    if (words) box.append(make("span", `≠ ${words}`, { class: "chip confounds" }));
    if (facts) box.append(words ? " " : "",
      make("a", "client and node facts", { href: facts, class: "facts" }));
    return box;
  }

  // The answer tiles of the Dossier's side panel, one per shown system: the
  // cell of the card's selection, or why the system has none, never a cell of
  // another placement or held value, with a pair ratio when exactly two
  // systems show.
  function answers(card, most = Infinity) {
    const p = card.p;
    const sel = selection(card);
    const { valueOf } = leadValue(p, panels(card).lead);
    const cols = shown();
    const cellOf = (s) => (sel && sel.row ? sel.row.cells.find((c) => c.system === s) : null);
    const pick = answerCells(card);
    const box = make("div", undefined, { class: "answers" });
    const words = confoundWords(card);
    for (const s of cols.filter((x) => pick[x] || most === Infinity).slice(0, most)) {
      const n = pick[s];
      const tile = make("div", undefined, { class: most === Infinity ? "answer" : "footrow" });
      tile.append(named(s));
      if (n && n.median === null) {
        tile.append(make("b", n.floor), make("span", n.place, { class: "note" }));
      } else if (n && valueOf(n).median === null) {
        tile.append(make("b", valueOf(n).note), make("span", n.place, { class: "note" }));
      } else if (n) {
        const v = valueOf(n);
        const fmt = v.open_from_ns == null ? fmtOf(v.unit)
          : (value) => fmtLatency(value, v.open_from_ns);
        tile.setAttribute("data-median", v.median);
        // The held values of the selection name the cell too, as `agents_per_rank
        // 1` beside a lead along the agents.
        const pinned = Object.entries(sel.held).filter(([k]) => n.params[k] === undefined).map(([k, w]) => chipText(`${k} ${w}`, card.b.name));
        const where = [n.place, ...Object.entries(n.params).map(([k, w]) => `${k} ${w}`), ...pinned].join(" · ");
        tile.append(make("b", `${v.stat ? `${v.stat} ` : ""}${fmt(v.median)}`), make("span", `${range(fmt(v.min), fmt(v.max))} · ${countText(v.repeats, "repeat")} · ${where}`, { class: "note" }));
      } else {
        const why = noCellWhy(card, s);
        tile.append(make("span", `${state.place}: ${why}`, titled({ class: "note" }, messageOf(card.b.name, s, why))));
      }
      if (n && most === Infinity) tile.append(context(n, words));
      box.append(pinnable(tile, n && n.pin));
    }
    const [a, z] = cols.map((s) => (pick[s] && pick[s].median !== null && valueOf(pick[s]).median !== null ? valueOf(pick[s]) : null));
    // A card gets no pair phrase when its headline ranks no system, as for a
    // control or coord.append's client-timed append, when a shown cell is
    // critical, since such a cell cannot win, or when its lead is a ratio, such
    // as fio.job's PRISM / fio agreement, which judges each system against itself.
    // A median in fio's open top latency bin gives none either, since it is only a bound.
    const broken = cols.some((s) => (cellOf(s) || {}).critical);
    const ratios = a && a.unit === "×";
    const bound = [a, z].some((v) => v?.open_from_ns != null && v.median >= v.open_from_ns);
    if (cols.length === 2 && card.b.ranks_systems && !broken && !ratios && !bound && a && z && a.median > 0 && z.median > 0) {
      const v = sel && sel.row ? viewOf(sel.row) : null;
      // A cell whose unpromised check broke still ranks, so the phrase names it.
      const loose = cols.map((s) => [s, (cellOf(s) || {}).check]).filter(([, k]) => k && k.glyph === "ⓘ" && k.property);
      const tail = loose.map(([s, k]) => ` · ⓘ ${k.property} violated on ${s}, not promised`).join("");
      box.append(make("p", pairPhrase([cols[0], a], [cols[1], z], a.unit === "ns", words, v ? v.moved : []).join("") + tail, { class: "note ratio" }));
    }
    return box;
  }

  // The mount options in force of part p: a row per option and a column per
  // shown NFS system whose records hold them, with the part's other shown
  // systems named once under it, or nothing when no shown system is NFS.
  function mountTable(p) {
    const nfs = shown().filter((s) => p.mounts.some(([sys]) => sys === s));
    if (!nfs.length) return [];
    const cols = nfs.filter((s) => p.mounts.some(([sys, , v]) => sys === s && v !== "not recorded"));
    const unrecorded = nfs.filter((s) => !cols.includes(s));
    const others = shown().filter((s) => !nfs.includes(s) && p.numbers.some((n) => n.system === s));
    const fig = make("figure", undefined, { class: "fig" });
    fig.append(make("h4", "Mount options in force"));
    if (cols.length) {
      const table = make("table", undefined, { class: "nums mounts" });
      const head = make("tr");
      for (const h of ["mount option", ...cols]) head.append(make("th", h));
      table.append(head);
      for (const k of new Set(p.mounts.map(([, key]) => key))) {
        const tr = make("tr");
        tr.append(make("td", k, { class: "mono" }));
        for (const s of cols) tr.append(make("td", p.mounts.find(([sys, key]) => sys === s && key === k)[2], { class: "mono" }));
        table.append(tr);
      }
      fig.append(scroll(table));
    }
    if (unrecorded.length) fig.append(make("p", `${unrecorded.join(", ")}: not recorded`, { class: "note" }));
    if (others.length) fig.append(make("p", `${others.join(", ")}: not NFS`, { class: "note" }));
    return [fig];
  }

  // The caveats of the cells that answer card `card`, each once by name.
  const answerCaveats = (card) => [...new Set(Object.values(answerCells(card)).flatMap((n) => (n ? n.caveats : [])))];

  function caveats(card) {
    if (!Object.values(answerCells(card)).some(Boolean)) return [];
    const names = answerCaveats(card);
    const box = make("div", undefined, { class: "chiprow" });
    for (const n of names) box.append(make("span", n, { class: "chip warn" }));
    if (!names.length) box.append(make("span", "no caveats on the answer cells", { class: "note" }));
    return [box];
  }

  // The numbers rows of part p's lead as drawn now: a row per cell the lead
  // shows, whatever the placement picker says, or, under a check matrix, the
  // cells of the placements it shows; in system, placement, then param order,
  // sizes by value.
  function leadRows(card) {
    const p = card.p;
    const lead = panels(card).lead;
    const pins = drawnPins(card, lead);
    const rows = pins ? p.numbers.filter((n) => pins.has(n.pin)) : lead.spec.by_place ? p.numbers.filter((n) => !state.hide.has(n.system)) : hasCell(p);
    const key = (n) => [names.indexOf(n.system), placeSort(n.place), ...Object.keys(n.params).sort().map((k) => sizeOf(n.params[k]))];
    const cmp = (a, b) => {
      const x = key(a), y = key(b);
      for (let i = 0; i < Math.max(x.length, y.length); i++) {
        if (x[i] === y[i]) continue;
        return typeof x[i] === "number" && typeof y[i] === "number" ? x[i] - y[i] : String(x[i]).localeCompare(String(y[i]));
      }
      return 0;
    };
    return rows.slice().sort(cmp);
  }
  // A param value as a number where it reads as one, `64 KiB` as 65536, else text.
  const sizeOf = (t) => {
    const m = /^([\d.]+)\s*(B|KiB|MiB|GiB|TiB)?$/.exec(String(t));
    if (!m) return String(t);
    return Number(m[1]) * 1024 ** ["B", "KiB", "MiB", "GiB", "TiB"].indexOf(m[2] || "B");
  };

  // A min-max range that prints a unit both ends share once, at its end.
  const range = (lo, hi) => {
    const unit = (t) => /^\d[\d.,]*\s*(.*)$/.exec(t)?.[1];
    return unit(lo) && unit(lo) === unit(hi) ? `${lo.slice(0, lo.length - unit(lo).length).trim()}–${hi}` : `${lo}–${hi}`;
  };

  // The numbers table under the lead: a row per cell the lead draws. A ladder
  // or stat-lines lead gives a column to each statistic. Any other lead gives
  // p50 and p99, with the median of repeat max on workflow cards. The table
  // adds p90 between p50 and p99 when a row has one. A lead of a
  // whole-job rate adds a per node column, the value over the cell's node count,
  // or `—` for a role of a neighbor job. The
  // value column takes the place of the latency column its statistic names.
  // Under a scan response or delay lead the cell's own latency columns, time
  // from scan start or poll time, are left to the scan time or poll time
  // ladder's table, so no row mixes the two. A percentile under its floor
  // reads as `n/a` in its latency or value cell.
  function numbers(b, card) {
    const p = card.p;
    const lead = panels(card).lead.spec;
    const axis = isTable(lead) ? null : isAxis(lead) ? lead.y : lead.x;
    const perNode = ["throughput_bps", "ops_per_s"].includes(axis?.metric);
    const { valueOf } = leadValue(p, panels(card).lead);
    const rows = leadRows(card);
    const params = [...new Set(rows.flatMap((n) => Object.keys(n.params)))];
    const agents = rows.some((n) => n.agents !== null);
    const wall = ["checkpoint.", "data.", "workflow."].some((f) => b.name.startsWith(f));
    const own = !(lead.type === "ladder" && ["scans.response", "delay"].includes(lead.x.metric));
    const hasRepeatMax = b.name.startsWith("workflow.") &&
      rows.some((n) => n.peak !== null);
    const stat = rows.length ? valueOf(rows[0]).stat : "";
    const listedStats = !own ? []
      : lead.stats?.length ? lead.stats
      : lead.type === "ladder"
        ? lead.x.stat_label.replace("median of repeat ", "").split(", ")
        : ["p50", "p99", ...(hasRepeatMax ? ["max"] : [])];
    const lat = (
      listedStats.includes("p50") && listedStats.includes("p99") &&
      !listedStats.includes("p90") && rows.some((n) => n.p90 !== null)
        ? listedStats.flatMap((k) => k === "p99" ? ["p90", k] : [k])
        : listedStats
    ).filter((k) => k !== stat);
    const notes = {};
    if (lead.type === "ladder") for (const r of lead.rows) for (const m of r.marks) notes[m.pin] = notes[m.pin] || r.note.slice(r.floor.length).replace(/^ · /, "");
    const pointNotes = new Map();
    if (lead.stats?.length) for (const s of lead.series) {
      for (const pt of s.points) if (pt.note) pointNotes.set(pt.pin, pt.note);
    }
    const nfs = rows.some((n) => n.nfs_calls && n.nfs_calls !== "not NFS");
    const table = make("table", undefined, { class: "nums" });
    const head = make("tr");
    const latHead = lat.map((k) =>
      k === "max" && hasRepeatMax ? "median of repeat max" : k
    );
    // The calls head may wrap, since on one line it can make the table wider
    // than the lead column.
    const callsHead = "NFS metadata calls per op";
    const heads = ["system", ...params, ...(agents ? ["agents/rank", "agents"] : []),
      "scale", stat ? `value (${stat})` : "value", "min–max",
      ...(perNode ? ["per node"] : []), ...latHead,
      ...(nfs ? [callsHead] : []), "repeats", ...(wall ? ["wall"] : []), "caveats"];
    for (const h of heads) {
      head.append(make("th", h, h === callsHead ? { class: "wrap" } : {}));
    }
    table.append(head);
    const pct = (v, n) => v === null ? `n/a · ${countText(n.ops, "op")}`
      : fmtLatency(v, n.latency_open_from_ns);
    const trs = rows.map((n) => {
      const tr = make("tr");
      const ranks = Number(n.place.split("r·")[0]);
      const v = valueOf(n);
      const fmt = fmtOf(v.unit);
      const words = v.open_from_ns == null ? fmt : (value) => fmtLatency(value, v.open_from_ns);
      const cells = [n.system, ...params.map((k) => n.params[k] ?? ""), ...(agents ? [n.agents === null ? "" : sig(n.agents / ranks), n.agents ?? ""] : []), n.place, v.median === null ? v.note || "—" : words(v.median), v.median === null ? "—" : range(words(v.min), words(v.max)),
        ...(perNode ? [v.median === null || p.role ? "—" : fmt(v.median / scaleOf(n.place)[1])] : []),
        ...lat.map((k) => (k !== "max" ? pct(n[k], n) : n.peak === null ? "—" : fmtNs(n.peak))), ...(nfs ? [callsText(n.nfs_calls)] : []), n.repeats];
      if (wall) cells.push(n.wall === null ? "—" : fmtNs(n.wall));
      for (const v of cells) tr.append(numCell(v));
      tr.append(make("td", n.caveats.join(", "), { class: "wrap" }));
      return pinnable(tr, n.pin);
    });
    const rowNotes = rows.map((n) => [
      pointNotes.get(n.pin),
      ...Object.keys(n.outcomes).sort().map((kind) => `${kind}: ${n.outcomes[kind]}`),
      ...n.attempt_notes,
    ].filter(Boolean));
    appendRows(table, trs, rows.map((n) => notes[n.pin]), heads.length, rowNotes);
    if (lead.type !== "strip") return scroll(alignHeads(table));
    // A strip draws each rank of every repeat, a population apart from the
    // table's medians over repeats, so the table says which it holds.
    const medians = ["value", ...lat];
    const listed = medians.length > 2 ? `${medians.slice(0, -1).join(", ")}, and ${medians[medians.length - 1]}` : medians.join(" and ");
    return scroll(alignHeads(table), make("p", `Each row is one cell: its ${listed} are medians over repeats; the strip above draws each rank of every repeat.`, { class: "note" }));
  }

  // The pickers of the card: a select per param that any of its charts holds
  // (`p.held`), showing the value of the first chart that holds it, or "each
  // system's own" while the shown systems take different values of it, the
  // `scale` one moving the picked placement, and a chip per facet column of the
  // chart that draws its selection.
  function cardPickers(card) {
    const box = make("div", undefined, { class: "pick" });
    const charts = [card.p.lead, ...card.p.support].flatMap(({ spec: c }) =>
      c.type === "sections" ? c.panels.flatMap(([, plots]) => plots.map((p) => p.spec)) : [c]);
    const label = (w) => places.find((x) => placeText(x) === w);
    for (const h of card.p.held) {
      const c = charts.find((x) => (x.held || []).some((y) => y.param === h.param));
      const H = heldOf(card.key, c);
      const own = H.split.includes(h.param) ? [["", "each system's own"]] : [];
      box.append(select(paramWord(h.param, card.b.name), [...own, ...h.values.map((v) => [v, v])], own.length ? "" : H.shared[h.param], (w) => {
        if (w === "") delete state.pin[card.key][h.param];
        else if (h.param !== "scale") state.pin[card.key][h.param] = w;
        else if (label(w)) state.place = label(w);
        draw();
      }));
    }
    const f = panels(card).lead.spec;
    if (isAxis(f) && f.facets) {
      const { param, values, labels } = f.facets;
      const hidden = state.facet[card.key][param] || (state.facet[card.key][param] = new Set());
      box.append(chipRow("Columns", values, (v) => !hidden.has(v), (v) => flip(hidden, v), (v) => labels[values.indexOf(v)]));
    }
    return box;
  }

  // Each result of the plan's criteria on a benchmark, under the question of
  // its Dossier's first card, with the evidence page's verdict badge.
  function criteriaList(name) {
    const lines = view.criteria[name] || [];
    if (!lines.length) return [];
    const list = make("ul", undefined, { class: "criteria" });
    for (const [verdict, badge, line] of lines) {
      const item = make("li");
      item.append(make("span", badge, { class: `badge ${verdict}` }), make("span", line));
      list.append(item);
    }
    return [list];
  }

  // Whether drawn chart d is a capacity chart, along a sweep's agents per node.
  const isCapacity = (d) => isAxis(d.spec) && d.spec.x.param === "agents_per_node";

  // The header of capacity card `card`: a line per sweep that its capacity
  // charts `grid` draw at the card's picks, so of a shown system, with its
  // system, `node-local control` for a control, its held line, whose full
  // text opens under it, its level strip, each level focusable and read by its
  // words, its frontier, the tests that failed at its first slow level, and its
  // hazard line.
  function capacityHead(card, grid) {
    const box = make("div", undefined, { class: "capacity" });
    const drawn = new Set(grid.flatMap((d) => [...drawnPins(card, d)]));
    for (const line of card.p.capacity.filter((l) => l.pins.some((pin) => drawn.has(pin)))) {
      const row = make("div", undefined, { class: "chiprow" });
      row.append(named(line.system));
      if (line.control) row.append(make("span", "node-local control", { class: "note" }));
      if (line.held_text) {
        const held = make("details", undefined, { class: "held" });
        held.append(make("summary", line.held), make("p", line.held_text, { class: "note" }));
        row.append(held);
      } else row.append(make("span", line.held, { class: "chip warn" }));
      const strip = make("span", undefined, { class: "levels mono" });
      for (const [label, st, words] of line.strip) {
        strip.append(make("span", label, { class: `lvl ${st.replace(" ", "-")}`, tabindex: 0, "aria-label": words, title: words }));
      }
      row.append(strip, make("span", line.frontier));
      for (const text of [line.binding, line.hazards]) if (text) row.append(make("span", text, { class: "note" }));
      box.append(row);
    }
    return box;
  }

  function dossier(b) {
    const W = widthOf(0);
    const narrow = window.matchMedia?.(NARROW)?.matches;
    const spanW = (n) => (narrow ? W : Math.floor(((W - 16 * 11) / 12) * n + 16 * (n - 1)));
    const leadW = W ? spanW(8) : 360;
    const sideW = W ? spanW(4) : 360;
    const out = [];
    for (const p of b.parts) {
      const card = cards.find((c) => c.b === b && c.p === p);
      const sec = make("section", undefined, { class: "dossier" });
      const head = make("header", undefined, { class: "dhead" });
      const title = make("div", undefined, { class: "dtitle" });
      const sub = b.parts.length > 1 ? partText(b.name, p.words) : "";
      title.append(make("span", `${b.family} / ${p.meaning}`, { class: "eyebrow", title: p.meaning }), make("h1", sub ? `${b.name} · ${sub}` : b.name), make("span", p.question, { class: "question" }));
      head.append(title, ...(p === b.parts[0] ? criteriaList(b.name) : []));
      const chips = make("div", undefined, { class: "chiprow" });
      for (const c of p.held_chips) {
        const label = chipText(c, b.name);
        chips.append(make("span", label, { class: "chip", ...(label !== c ? { title: c } : {}) }));
      }
      const cells = Object.values(answerCells(card)).filter(Boolean);
      const repeats = [...new Set(cells.map((n) => n.repeats))].sort((a, b) => a - b);
      if (repeats.length) {
        const count = repeats.length === 1 ? repeats[0] : range(String(repeats[0]), String(repeats[repeats.length - 1]));
        chips.append(make("span", `repeats ${count}`, { class: "chip" }));
      }
      const rail = railOf(b.name);
      if (rail && rail.check !== "—") chips.append(make("span", `checks ${rail.check}`, { class: "chip" }));
      if (cells.length) {
        chips.append(make("span", countText(answerCaveats(card).length, "caveat"), { class: "chip" }));
      } else {
        const systems = shown();
        if (systems.length && systems.every((s) => noCellWhy(card, s) === "no record")) {
          chips.append(make("span", `no record at ${state.place}`, { class: "chip" }));
        }
      }
      const words = confoundWords(card);
      if (words) {
        const chip = make("span", `≠ ${words}`, { class: "chip confounds" });
        const pick = answerCells(card);
        shown().filter((s) => pick[s] && view.pins[pick[s].pin].facts)
          .forEach((s, i) => chip.append(i ? ", " : " · ",
            make("a", `${s} node facts`, { href: view.pins[pick[s].pin].facts })));
        chips.append(chip);
      }
      const how = make("details", undefined, { class: "how" });
      const pop = make("div", undefined, { class: "pop" });
      const shares = p.support.some((d) => d.spec.type === "outcome_share");
      pop.append(make("p", `${shares ? HOW_OUTCOMES : HOW_MEDIANS} ${HOW}`, { class: "note" }), make("p", `Left out: ${p.left_out}`, { class: "note" }));
      how.append(make("summary", "ⓘ How to read"), pop);
      // The popover opens under its summary, which the chips may wrap to either
      // end of their row, and moves left until it ends inside the row.
      how.ontoggle = () => {
        pop.style.left = "0";
        pop.style.left = `${-Math.max(0, pop.getBoundingClientRect().right - chips.getBoundingClientRect().right)}px`;
      };
      chips.append(how, cardPickers(card));
      head.append(chips);
      for (const f of p.footnotes) head.append(make("p", f, { class: "note" }));
      for (const line of p.tools) head.append(make("p", line, { class: "note" }));
      sec.append(head);
      const top = make("div", undefined, { class: "grid12" });
      const { lead: first } = panels(card);
      const lead = make("div", undefined, { class: "span8" });
      // A capacity card draws its capacity charts two by two under the header
      // of its sweeps, each half the width, so its ticks of agents per node keep
      // apart, and its numbers table under them. The lead keeps the selection's
      // coverage line. A lead that is not a capacity chart, such as the turn
      // latency by tool class, comes first and the capacity charts after it,
      // unless the selection is in a capacity chart.
      const grid = [p.lead, ...p.support].filter(isCapacity);
      const capacity = [];
      if (grid.length) {
        const row = make("div", undefined, { class: "grid12" });
        const w = W ? spanW(6) : 360;
        for (const d of grid) {
          const cell = make("div", undefined, { class: "span6" });
          cell.append(figure(card, d, w - 24, 236, { lead: d === p.lead }));
          row.append(cell);
        }
        capacity.push(capacityHead(card, grid), row);
      }
      const leadChart = isCapacity(p.lead) || grid.includes(first) ? null : first;
      if (!leadChart) sec.append(...capacity);
      else lead.append(figure(card, leadChart, leadW, 360, { open: true, lead: true }) || make("p", "Every system with this chart is hidden.", { class: "note" }));
      lead.append(numbers(b, card));
      const side = make("aside", undefined, { class: "span4 side" });
      side.append(make("p", claim(card), { class: "claim" }));
      for (const c of p.captions) side.append(make("p", c, { class: "caption" }));
      side.append(answers(card));
      const checks = checksOf(p);
      const mounts = mountTable(p);
      if (checks && checks !== first) side.append(checksTable(checks.spec));
      side.append(...caveats(card));
      side.append(...mounts);
      const drawable = [p.lead, ...p.support].filter((d) => d !== leadChart && !grid.includes(d)).filter((d) => {
        if (d === checks) return false;
        if (isAxis(d.spec) || d.spec.type === "sections") return true;
        if (d.spec.type === "counters") return d.spec.rows.some((r) => !state.hide.has(r.system));
        if (d.spec.type === "leadmap") return true;
        if (d.spec.type === "cumulative") return cumulativeLines(card.key, d.spec).rows.length;
        if (d.spec.type === "stragglers") return d.spec.section_links.length || atHeldPlace(card.key, d.spec, d.spec.rows).rows.length;
        const { rows, none } = shownRows(card.key, d.spec);
        return rows.length || none;
      });
      const inSide = drawable.find((d) => !isAxis(d.spec) && !["stragglers", "sections"].includes(d.spec.type))
        ?? drawable.find(({ spec: c }) => isAxis(c) && shownSeries(card.key, c).length);
      if (inSide) side.append(figure(card, inSide, sideW, 236, { side: true }));
      top.append(lead, side);
      sec.append(top);
      if (leadChart) sec.append(...capacity);
      const support = drawable.filter((d) => d !== inSide);
      // Under a short row-chart lead, support charts are no taller than about
      // the lead, so the lead stays the largest element.
      const leadRows = isAxis(first.spec) || isTable(first.spec) ? 0 : shownRows(card.key, first.spec).rows.length;
      const supportH = leadRows ? Math.max(150, Math.min(236, 36 + leadRows * (leadRows <= 2 ? 96 : 64))) : 236;
      if (support.length) {
        // The two stragglers plots need a full row for their reference labels.
        const want = support.map((d) => {
          const c = d.spec;
          if (["checks", "stragglers", "sections"].includes(c.type)) return 0;
          if (c.stats?.length) {
            const stats = statisticPanels(c, shownSeries(card.key, c));
            if (stats.length) return stats.length;
          }
          return isAxis(c) && c.facets ? 2 : 1;
        });
        const columns = want.reduce((a, b) => a + b, 0);
        const unit = Math.max(3, Math.min(6, Math.floor(12 / (columns || 1))));
        const row = make("div", undefined, { class: "grid12 support" });
        // A chart that would overflow its row of 12 starts the next one, and the
        // last chart of every row widens to fill it, so no row has a hole.
        const spans = want.map((k) => k ? Math.min(12, unit * k) : 12);
        let used = 0;
        spans.forEach((sp, i) => {
          if (used + sp > 12) { spans[i - 1] += 12 - used; used = 0; }
          used += sp;
        });
        spans[spans.length - 1] += 12 - used;
        for (const [i, d] of support.entries()) {
          const span = spans[i];
          const w = W ? spanW(span) : 360;
          const cell = make("div", undefined, { class: `span${span}` });
          cell.append(figure(card, d, w - 24, supportH, { supportRow: true }));
          row.append(cell);
        }
        sec.append(row);
      }
      out.push(sec);
    }
    return out;
  }

  // The Dossier of a benchmark without charts: its header, why each system
  // has no cell, from its scoreboard row, else from its rail row, which every
  // benchmark has, so a failed or skipped record never reads as no record, with
  // the placement of that record, and the check matrix of its records at every
  // placement, so a run that failed on a broken promise shows that promise.
  function uncharted(name) {
    if (!name) return [make("p", "No charts in this report.", { class: "note" })];
    const r = railOf(name);
    const sec = make("section", undefined, { class: "dossier" });
    const head = make("header", undefined, { class: "dhead" });
    const title = make("div", undefined, { class: "dtitle" });
    title.append(make("span", r ? r.family : "", { class: "eyebrow" }), make("h1", name), make("span", view.questions[name] || "", { class: "question" }));
    head.append(title, ...criteriaList(name));
    const row = rowOf(name);
    const why = {};
    for (const s of shown()) {
      const c = row ? row.cells.find((x) => x.system === s) : null;
      const here = (c && c.reason) || ((r && r.reasons[state.place]) || {})[s] || "no record";
      const elsewhere = Object.entries(r ? r.reasons : {}).filter(([p, w]) => p !== state.place && w[s] && w[s] !== "no record").map(([p, w]) => `${w[s]} at ${p}`);
      const reason = here !== "no record" ? `${here} at ${state.place}` : elsewhere.length ? elsewhere.join(", ") : here;
      (why[reason] = why[reason] || []).push(s);
    }
    const panel = make("div", undefined, { class: "coverage-panel" });
    panel.append(make("h4", "No chart: no system has a cell of this benchmark"));
    for (const [reason, systems] of Object.entries(why)) {
      const msg = messagesOf(name, Object.fromEntries(systems.map((s) => [s, reason])));
      panel.append(make("p", `${reason} on ${systems.join(", ")}`, titled({ class: "note" }, msg)));
    }
    sec.append(head, panel);
    const checks = view.uncharted[name];
    if (checks) {
      const box = make("figure", undefined, { class: "fig" });
      box.append(make("h4", checks.title), checksTable(checks), make("p", "Each cell sums the checks of every record of its system and placement, failed and superseded ones included. The POSIX promises held gate counts the promised checks of an ok record that judged an event, and of any other record only those that broke or timed out.", { class: "note" }));
      sec.append(box);
    }
    return [sec];
  }

  // The style of each pin, in pin order: its system's color slot and shape, and
  // for a second pin of one system a hollow mark and dashed line, with `#1` and
  // `#2` naming the pins of a system that has two.
  function pinStyles() {
    const count = {};
    const out = state.pinned.map((key) => {
      const t = view.pins[key];
      const s = slotOf[t.system];
      count[t.system] = (count[t.system] || 0) + 1;
      return { key, t, d: view.series_data[key], c: s.slot, kind: s.shape, nth: count[t.system] };
    });
    return out.map((p) => ({ ...p, hollow: p.nth > 1, tag: count[p.t.system] > 1 ? `#${p.nth}` : "" }));
  }
  const lineCls = (p) => `l${p.c}${p.hollow ? " hollow" : ""}`;
  const unique = (xs) => [...new Set(xs.filter(Boolean))].join(" / ");
  // One x title for time specs whose bucket widths differ, such as
  // `seconds since phase start (800 ms, 600 ms buckets)`.
  const timeTitle = (specs) => {
    const titles = [...new Set(specs.map((s) => s.x.title))];
    if (titles.length === 1) return titles[0];
    return `${titles[0].slice(0, titles[0].indexOf(" ("))} (${titles.map(bucketOf).join(", ")} buckets)`;
  };
  // The bucket width that a time spec's x title names, such as `100 ms`.
  const bucketOf = (title) => title.slice(title.indexOf("(") + 1, title.lastIndexOf(" buckets)"));
  // How the drawer names pin p in a panel label and a numbers table: its system,
  // then its tag when the system has two pins, such as `a #2`.
  const pinName = (p) => `${p.t.system}${p.tag ? ` ${p.tag}` : ""}`;
  // The runs of a time chart's points split at each null value, so a gap is drawn.
  const runsOf = (pts) => {
    const out = [[]];
    for (const [x, y] of pts) {
      if (y === null) out.push([]);
      else out[out.length - 1].push([x, y]);
    }
    return out.filter((r) => r.length);
  };

  // A drawer figure: its title, charts, caption, notes, and, when it draws data,
  // the Numbers twin built from the points it draws.
  function drawerFig(title, body, notes, caption, twin) {
    const box = make("figure", undefined, { class: "fig" });
    box.append(make("h4", title), ...body);
    if (caption) box.append(make("p", caption, { class: "caption" }));
    for (const n of notes.filter(Boolean)) box.append(make("p", n, { class: "note" }));
    if (twin) box.append(twin);
    return box;
  }

  // The latency CDF of each pin with a histogram, and its 99 to 100% tail.
  function cdfFig(ps, w) {
    const specOf = (p) => (state.pool ? p.d.pooled : p.d.cdf);
    const have = ps.filter((p) => specOf(p));
    const title = have.length ? unique(have.map((p) => specOf(p).title)) : "Latency CDF";
    const notes = ps.map((p) => p.d.cdf_note);
    if (!have.length) return drawerFig(title, [], notes);
    // A shared agent cell's node-local partner draws as a gray dashed line.
    const partners = [];
    for (const p of have) {
      const d = view.series_data[p.t.partner];
      const spec = d && specOf({ d });
      if (!spec) continue;
      const partner = view.pins[p.t.partner];
      const place = partner.label.split(" · ").at(-1);
      const where = place === p.t.label.split(" · ").at(-1) ? "" : ` ${place}`;
      partners.push({ label: `${partner.system} (node-local${where})`, spec });
    }
    const steps = (spec) => cdfLine(spec.points, spec.open_floor_ns);
    const paths = [
      ...have.map((p) => ({ cls: lineCls(p), pts: steps(specOf(p)), label: p.tag })),
      ...partners.map((q) => ({
        cls: "lmuted alt", pts: steps(q.spec), label: q.label,
      })),
    ];
    const x = axis(paths.flatMap(({ pts }) => pts.map(([top]) => top)), fmtNs, true);
    const lines = paths.filter(({ pts }) => pts.length > 1);
    const dots = have.map((p) => {
      const { points, open_floor_ns } = specOf(p);
      return openMark(points, open_floor_ns, `s${p.c}`, p.kind, pinName(p));
    }).filter(Boolean);
    const pct = (lo, step) => {
      const ticks = [];
      for (let v = lo; v <= 1.00001; v += step) ticks.push([v, `${sig(v * 100)}%`]);
      return { min: lo, max: 1, ticks };
    };
    const main = chart({
      x, y: pct(0, 0.25), lines, dots, xlabel: "latency (log10)", ylabel: "", w, h: 150,
    });
    const tail = chart({
      x, y: pct(0.99, 0.005), lines, dots: dots.filter((d) => d.y >= 0.99),
      xlabel: "tail inset, 99 to 100% of ops", ylabel: "", w, h: 96,
    });
    const rows = have.flatMap((p) => {
      const { points, title, open_floor_ns } = specOf(p);
      const cohort = title.replace("Latency CDF · ", "");
      return cdfSteps(pinName(p), points, open_floor_ns)
        .map(([pin, ...values]) => [pin, cohort, ...values]);
    });
    const twin = numbersTwin(["pin", "cohort", "latency", "cumulative ops", "cumulative %"], rows);
    return drawerFig(`${title} · cumulative % of ops`, [main, tail], notes, undefined, twin);
  }

  // Rate or latency over time of each pin, one recorded repeat each. Pins whose
  // unit differs from the first drawn pin's (B/s next to creates/s) get a note,
  // not a line on an axis of the wrong unit. A pin's time_note says why it lacks
  // a chart, so only the charts it lacks carry it.
  function timeFig(ps, w, which) {
    const all = ps.filter((p) => p.d[which]);
    const first = all.length ? all[0].d[which] : null;
    const title = first ? first.title : which === "rate" ? "Rate over time" : `Latency ${state.tl} over time`;
    const notes = [...new Set(ps.filter((p) => !p.d[which]).map((p) => p.d.time_note))];
    if (!first) return drawerFig(title, [], notes);
    const have = all.filter((p) => p.d[which].unit === first.unit);
    for (const p of all.filter((q) => q.d[which].unit !== first.unit)) {
      notes.push(`${p.t.label}${p.tag ? ` ${p.tag}` : ""}: rate in ${p.d[which].unit}, not drawn on a ${first.unit} axis`);
    }
    const lines = have.flatMap((p) => runsOf(p.d[which].points).map((pts, i) => ({ cls: lineCls(p), pts, label: i ? "" : p.tag })));
    const xs = lines.flatMap((l) => l.pts.map(([v]) => v));
    const ys = lines.flatMap((l) => l.pts.map(([, v]) => v));
    const x = axis(xs, sig);
    const y = axis(ys, axisFmt(first.unit));
    const body = chart({ x, y, lines, xlabel: timeTitle(have.map((p) => p.d[which])), ylabel: "", w, h: 240 });
    const unit = first.unit === "ns" ? "" : ` · ${first.unit}`;
    const fmt = fmtOf(first.unit);
    const rows = have.flatMap((p) => p.d[which].points.map(([t, v]) => [pinName(p), sig(t), v === null ? "n/a" : fmt(v), bucketOf(p.d[which].x.title)]));
    const twin = numbersTwin(["pin", "t (s)", which === "rate" ? "rate" : `latency ${state.tl}`, "bucket"], rows);
    return drawerFig(`${title}${unit}`, [body], notes, unique(have.map((p) => p.d[which].caption)), twin);
  }

  // The recorded slow ops of each pin, by start offset and latency.
  function slowFig(ps, w) {
    const kept = ps.filter((p) => p.d.slow !== null);
    const notes = ps.map((p) => p.d.slow === null ? `${p.d.system}: ${FIO_SLOW_OPS}` : p.d.slow_note);
    if (!kept.length) return drawerFig("Recorded slow operations", [], notes);
    const spec = kept[0].d.slow;
    const pts = kept.flatMap((p) => p.d.slow.points.map(([x, y]) => ({ x, y, cls: `s${p.c}`, hollow: p.hollow, kind: p.kind, title: `${p.t.label}: ${fmtNs(y)} at ${sig(x)} s` })));
    if (!pts.length) {
      if (!kept.some((p) => p.d.slow_note)) notes.unshift("No slow ops in these records.");
      return drawerFig(spec.title, [], notes, spec.caption);
    }
    const x = axis(pts.map((d) => d.x), sig);
    const y = axis(pts.map((d) => d.y), fmtNs, true);
    const rows = kept.flatMap((p) => p.d.slow.points.map(([at, lat]) => [pinName(p), sig(at), fmtNs(lat)]));
    const twin = numbersTwin(["pin", "start (s)", "latency"], rows);
    return drawerFig(spec.title, [chart({ x, y, dots: pts, xlabel: spec.x.title, ylabel: "", w, h: 240 })], notes, spec.caption, twin);
  }

  // The pins with series data grouped by latency population, in pin order: pins
  // that time the same op share charts, and any other pin gets its own panel.
  function populations(ps) {
    const groups = new Map();
    for (const p of ps.filter((q) => q.d)) {
      const key = JSON.stringify(p.d.population_key);
      if (!groups.has(key)) groups.set(key, { population: p.d.population, ps: [] });
      groups.get(key).ps.push(p);
    }
    return [...groups.values()];
  }

  // The drawer: a 32 px header bar, and when open the pins, the Pool and p50/p99
  // toggles, and per latency population a labelled panel of the four charts of
  // its pins, in one row from 1600 px. A pin without series data links to its
  // full data, on the run page when one run holds its benchmark, else on the
  // compare page.
  function drawer() {
    const box = $("drawer");
    const ps = pinStyles();
    const groups = populations(ps);
    const slim = state.pinned.length > 0 && !groups.length;
    box.className = state.drawer ? (slim || !state.pinned.length ? "open slim" : groups.length > 1 ? "open tall" : "open") : "";
    const bar = make("div", undefined, { class: "dbar" });
    const head = `Compare drawer (${state.pinned.length} pinned) · shift-click any cell or mark to pin up to 3 ${state.drawer ? "▾" : "▴"}`;
    bar.append(button(head, state.drawer, () => { state.drawer = !state.drawer; }, { "aria-expanded": state.drawer }));
    if (state.pinNote) bar.append(make("span", state.pinNote, { class: "note pinnote" }));
    if (!state.drawer) return box.replaceChildren(bar);
    bar.append(
      button("Pool repeats", state.pool, () => { state.pool = !state.pool; }),
      segmented("Latency over time", ["p50", "p99"], state.tl, (v) => { state.tl = v; }),
    );
    const list = make("div", undefined, { class: "dpins" });
    for (const p of ps) {
      const item = make("span", undefined, { class: "dpin" });
      const key = shape("svg", { width: 14, height: 14, viewBox: "0 0 14 14" });
      key.append(mark(p.kind, 7, 7, p.hollow ? `hollow l${p.c}` : `mark s${p.c}`));
      item.append(key, `${p.t.label}${p.d && p.d.op_size ? ` · ${p.d.op_size}` : ""}${p.tag ? ` ${p.tag}` : ""}`);
      if (!p.d) {
        const { href, text } = fullDataLink(p.t.link);
        item.append(" · ", make("a", text, { href }));
      }
      if (p.t.job) item.append(" · ", make("a", "job page", { href: p.t.job }));
      item.append(button("×", false, () => togglePin(p.key), { "aria-label": `Unpin ${p.t.label}` }));
      list.append(item);
    }
    const out = [bar, list];
    if (groups.length) {
      // The column count follows the stylesheet's min-width:1600px query, which
      // reads the viewport with its scrollbar, as window.innerWidth does.
      const W = $("drawer").clientWidth;
      const cols = window.innerWidth >= 1600 ? 4 : 2;
      const w = W ? Math.floor((W - 32 - 16 * (cols - 1)) / cols) : 360;
      for (const g of groups) {
        const panel = make("div", undefined, { class: "dpanel", "data-population": g.population });
        const grid = make("div", undefined, { class: "dcharts" });
        grid.append(cdfFig(g.ps, w), timeFig(g.ps, w, "rate"), timeFig(g.ps, w, `latency_${state.tl}`), slowFig(g.ps, w));
        panel.append(make("h3", `${g.population} · ${g.ps.map(pinName).join(", ")}`, { class: "dpop" }), grid);
        out.push(panel);
        // A turn of one tool class is a population of its own, so each class
        // the pins hold gets a CDF panel, and two classes never share an axis.
        const classes = [...new Set(g.ps.flatMap((p) => p.d.classes.map(([c]) => c)))];
        if (classes.length) out.push(chipRow("Classes", classes, (c) => !state.cls.has(c), (c) => flip(state.cls, c)));
        for (const cls of classes.filter((c) => !state.cls.has(c))) {
          const population = `${g.population} · per turn of class ${cls}`;
          const ps = g.ps.flatMap((p) => p.d.classes.filter(([c]) => c === cls).map(([, spec]) => ({ ...p, t: { ...p.t, partner: null }, d: { cdf: spec, pooled: spec, cdf_note: "" } })));
          const box = make("div", undefined, { class: "dpanel", "data-population": population });
          box.append(make("h3", `${population} · ${ps.map(pinName).join(", ")}`, { class: "dpop" }), cdfFig(ps, w));
          out.push(box);
        }
      }
    } else {
      out.push(make("p", ps.length ? "This page holds drawer data for headline cells only. Follow a pin's link above for its full data." : "Nothing pinned yet.", { class: "note" }));
    }
    box.replaceChildren(...out);
  }

  const HOW_MEDIANS = "Each mark is the median over repeats, and its whiskers run from the min to the max. A hollow mark";
  const HOW_OUTCOMES = "For n trials, a zero outcome count uses the one-sided 95% upper bound 1 − 0.05^(1/n), and a nonzero count uses two-sided 95% Clopper-Pearson bounds. The bounds assume independent trials. Trials that share a node, reader, or client cache can be dependent. An open outcome mark shows the upper bound for a zero count. Lines join consecutive observed shares. Other whiskers show the range over repeats around their median. A hollow median mark";
  const HOW = "has fewer than 3 repeats, degraded timing, work exhausted, raw side files incomplete, an agent at iteration cap, agent think not recorded, a kept defect, such as a verify mismatch of a replaced attempt, or an unsettled record. An agent.session or agent.tools mark is also hollow when its sweep does not count its level or it has no sweep judgment, and so is a metadata.stat mark where only some ranks stat files another node created. A hollow mark's readout says why it is hollow. When a chart of several statistics draws one system, the legend shows each statistic's marker shape. With two or more systems drawn, each statistic has its own panel and uses the systems' colors and marker shapes. An axis places each size or scale by its value on a log2 axis, and most y axes are log when their values span more than 10 times, else linear from 0. Rank spread shows how fast the slowest, 10th percentile, and fastest working ranks are beside the median rank in each repeat. Stragglers shows the node and rank rate profiles for every placement, with the picked placement in color. The tables show the slowest nodes, ranks, and recorded ops at the picked placement. Synchronized ops and node-credited bytes omit the rank rate profile and table. A ladder shows p50 ●, p90 ◆, p99 ▲, and max ✕ on one log time axis, and a percentile under its floor of ops is left out and named at the row's end. A pair joins a system's two levels, open then filled. A check matrix counts violations over checked events per property, promised or not.";

  function draw() {
    topBar();
    rail();
    $("overview").hidden = state.view !== "overview";
    $("families").hidden = state.view === "overview";
    if (state.view === "overview") {
      overview();
      $("families").replaceChildren();
    } else if (state.view === "board") {
      $("families").replaceChildren(...boardView());
      $("overview").replaceChildren();
    } else {
      const first = ov.rail.find((r) => charted.has(r.name));
      const one = state.b || (first && first.name);
      const b = view.benchmarks.find((x) => x.name === one);
      $("families").replaceChildren(...(b ? dossier(b) : uncharted(one)));
      $("overview").replaceChildren();
    }
    drawer();
    // Last, so the fit of the filter row counts the scrollbar the view may add.
    filterRow();
    save();
  }

  document.onkeydown = (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    const pin = e.target?.getAttribute?.("data-pin");
    if (e.key === "p" && pin) return togglePin(pin);
    if (e.key === "Enter" && pin && e.target.getAttribute("href")) return;
    const rows = railRows().map((r) => r.name);
    const at = rows.indexOf(state.b);
    if (e.key === "j" || e.key === "k") {
      state.b = rows[Math.max(0, Math.min(rows.length - 1, at + (e.key === "j" ? 1 : -1)))];
    } else if (e.key === "Enter" && state.b) {
      state.view = "bench";
    } else {
      return;
    }
    draw();
  };
  $("railbtn").onclick = () => { state.rail = !state.rail; draw(); };
  $("theme").onclick = () => { state.theme = state.theme === "dark" ? "light" : "dark"; draw(); };
  $("copy").onclick = () => {
    const done = (text) => { $("copy").textContent = text; };
    const copied = navigator.clipboard ? navigator.clipboard.writeText(location.href) : Promise.reject();
    copied.then(() => done("Link copied"), () => { window.prompt("Copy this link:", location.href); });
  };
  draw();
})();
