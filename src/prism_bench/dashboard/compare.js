// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// The compare page's script. It reads the view that compare_page.py embeds, keeps the
// runs, the benchmark, part, metric, x axis, pinned values, CDF x value, and side=all
// in the URL, and draws the summary's side-by-side rows of the chosen runs, one line
// per target of each chosen run with a latency CDF per line at one x value, a table
// of their numbers at each x value, and the targets' details. Every number and word of
// the side-by-side, Numbers, and details tables comes from the view. The script
// draws its charts and reads CDF quantiles with the `charts` of chart.js, as the
// run page does.
(() => {
  const {
    sig, fmtNs, fmtBps, quantile, cdfLine, openMark, placeTick, log2Axis,
    SHAPES, SPARE_SHAPES, mark, swatch, SOLID_REPEATS, SHARES, cdfSteps, quantileTable,
    countText, countNumber,
  } = charts;
  const $ = (id) => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const make = (tag, text, attrs = {}, ns) => {
    const e = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const view = JSON.parse($("compare-view").textContent);
  const query = new URLSearchParams(location.search);
  const chosen = (query.get("runs") || "").split(",")
    .map((id) => (view.runs || []).find((r) => r.id === id)).filter(Boolean);
  const runs = chosen.filter((r, i) => chosen.indexOf(r) === i);
  if (runs.length < 2) {
    $("overlay").replaceChildren(make("h2", "Pick two or more runs"),
      make("p", "Open this page from the run index, with two or more runs ticked."));
    const back = make("p");
    back.append(make("a", "Go to the run index", { href: "index.html" }));
    $("overlay").append(back);
    for (const id of ["side", "numbers", "details"]) $(id).hidden = true;
    return;
  }
  const ids = new Set(runs.map((r) => r.id));
  const runIds = runs.map((r) => r.id).join(",");
  $("name").textContent = `PRISM compare: ${runs.map((r) => r.name).join(", ")}`;

  // Color is the run, in three categorical colors and then gray. Lines take SHAPES in
  // turn. A drawn line whose color and shape an earlier drawn line has takes the next
  // shape, cycling through SHAPES and then SPARE_SHAPES, that its color has free.
  const COLORS = ["1", "2", "3", "k"];
  const color = (pt) => COLORS[Math.min(runs.findIndex((r) => r.id === pt.run), COLORS.length - 1)];

  // `all` shows the side-by-side rows of every benchmark, not only the Overlay's.
  const state = { pin: {}, all: query.get("side") === "all" };
  const find = (list, id) => list.find((x) => x.id === id || x.name === id);
  const mine = (p) => p.points.filter((pt) => ids.has(pt.run));
  const seriesKey = (pt) => [pt.run, ...pt.series_key];
  const benches = view.benchmarks.filter((b) => b.parts.some((p) => mine(p).length));
  const parts = (b) => b.parts.filter((p) => mine(p).length);
  const part = () => find(find(benches, state.b).parts, state.p);
  // The dims whose values differ among the chosen runs' points, with those values only.
  const dims = (p) => p.dims.map((d) => ({ ...d, values: d.values.filter((v) => mine(p).some((pt) => pt.at[d.key] === v)) }))
    .filter((d) => d.values.length > 1);
  // On a ranks or nodes x axis, the other scale coordinates move with it along a line,
  // as on the run page's Sweep. When two chosen points of one line would then share an
  // x value, a line along ranks holds nodes and a line along nodes holds ranks per
  // node, and when they still would, none moves.
  const SCALE = ["nodes", "ranks", "ranks_per_node"];
  const moving = (p) => {
    if (!["ranks", "nodes"].includes(state.x)) return [];
    const scale = SCALE.filter((k) => k !== state.x);
    const held = state.x === "ranks" ? "nodes" : "ranks_per_node";
    return [scale, scale.filter((k) => k !== held)].find((drop) => {
      const keys = mine(p).map((pt) => JSON.stringify([seriesKey(pt), Object.entries(pt.at).filter(([k]) => !drop.includes(k))]));
      return new Set(keys).size === keys.length;
    }) || [];
  };
  // Every dim but the x axis and the scale coordinates that move with it is pinned.
  const pinned = (p) => {
    const free = moving(p);
    return dims(p).filter((d) => d.key !== state.x && !free.includes(d.key));
  };
  // A point's `at` holds the dims of its part, and each coordinate of `p.shared` has its
  // one value at every point.
  const coords = (p) => [...p.dims, ...p.shared];
  const valueAt = (p, pt, k) => {
    const one = p.shared.find((d) => d.key === k);
    return one ? one.values[0] : pt.at[k];
  };
  const matches = (p, pt, pins) => Object.entries(pins).every(([k, v]) => valueAt(p, pt, k) === v);

  // Returns the pins of the pinned dims and the pins of `fixed` on coordinates of
  // `p.shared`. `fixed` stays as given, and each other pin comes from the combination of
  // values that the most chosen runs have, then the most points, among the chosen points
  // that match `fixed`. With no such point, only `fixed` is pinned.
  function pick(p, fixed) {
    const keys = pinned(p).map((d) => d.key);
    const found = new Map();
    for (const pt of mine(p).filter((q) => matches(p, q, fixed))) {
      const key = JSON.stringify(keys.map((k) => pt.at[k]));
      if (!found.has(key)) found.set(key, { at: pt.at, runs: new Set(), n: 0 });
      found.get(key).runs.add(pt.run);
      found.get(key).n += 1;
    }
    let best = null;
    for (const c of found.values()) {
      if (!best || c.runs.size > best.runs.size || (c.runs.size === best.runs.size && c.n > best.n)) best = c;
    }
    const held = Object.entries(fixed).filter(([k]) => p.shared.some((d) => d.key === k));
    return best ? Object.fromEntries([...keys.map((k) => [k, best.at[k]]), ...held]) : { ...fixed };
  }

  const paired = (p) => new Set(mine(p).map((pt) => pt.run)).size > 1;

  // Picks every value the URL names that is valid. Without a valid benchmark, it opens
  // the first benchmark, and its first part, where two or more chosen runs have points,
  // else the first benchmark. A pin of a pinned dim stays as given, and so does a pin of
  // a coordinate whose chosen points all hold one value, so that a pin no point has
  // leads to the chart's no-match note rather than to other points.
  function load(q) {
    const named = find(benches, q.get("b"));
    const b = named || benches.find((x) => parts(x).some(paired)) || benches[0];
    state.b = b ? b.name : null;
    if (!b) return;
    const p = find(parts(b), q.get("p")) || (!named && parts(b).find(paired)) || parts(b)[0];
    state.p = p.id;
    state.m = find(p.metrics, q.get("m")) ? q.get("m") : p.default;
    const keys = dims(p).map((d) => d.key);
    const numeric = dims(p).find((d) => d.numeric);
    state.x = keys.includes(q.get("x")) ? q.get("x") : keys.includes(p.x) ? p.x
      : keys.includes("ranks") ? "ranks" : numeric ? numeric.key : keys[0] || "";
    const pins = pinned(p).map((d) => d.key);
    const fixed = {};
    for (const { key } of coords(p)) {
      const v = q.get(`pin.${key}`);
      if (v !== null && (pins.includes(key) || !keys.includes(key))) fixed[key] = v;
    }
    state.pin = pick(p, fixed);
    state.cdf = q.get("cdf");
  }

  function url(all) {
    const q = new URLSearchParams({ runs: runIds });
    if (state.b) {
      q.set("b", state.b);
      q.set("p", state.p);
      q.set("m", state.m);
      if (state.x) q.set("x", state.x);
      for (const [k, v] of Object.entries(state.pin)) q.set(`pin.${k}`, v);
      if (state.cdf) q.set("cdf", state.cdf);
    }
    if (all) q.set("side", "all");
    return `?${q}`;
  }

  function select(text, options, value, onchange) {
    const box = make("label", text);
    const s = make("select", undefined, { "aria-label": text });
    for (const [group, items] of options) {
      const into = group ? make("optgroup", undefined, { label: group }) : s;
      for (const [v, t] of items) into.append(make("option", t, { value: v }));
      if (group) s.append(into);
    }
    s.value = value;
    s.onchange = () => onchange(s.value);
    box.append(s);
    return box;
  }

  function pickers() {
    const p = part();
    const families = [];
    for (const b of benches) {
      const last = families[families.length - 1];
      if (last && last[0] === b.family) last[1].push([b.name, b.name]);
      else families.push([b.family, [[b.name, b.name]]]);
    }
    const out = [select("Benchmark", families, state.b, (v) => go({ b: v }))];
    const ps = parts(find(benches, state.b));
    if (ps.length > 1) out.push(select("Phase", [[null, ps.map((x) => [x.id, x.label])]], state.p, (v) => go({ b: state.b, p: v })));
    out.push(select("Metric", [[null, p.metrics.map((m) => [m.id, m.label])]], state.m, (v) => { state.m = v; draw(); }));
    const ds = dims(p);
    if (ds.length) out.push(select("X axis", [[null, ds.map((d) => [d.key, d.label])]], state.x, (v) => go({ b: state.b, p: state.p, x: v })));
    $("pickers").replaceChildren(...out);
    $("pins").replaceChildren(...pinned(p).map((d) => {
      const row = make("div", undefined, { class: "chips" });
      row.append(make("b", d.label));
      for (const v of d.values) {
        const chip = make("button", v, { type: "button", "aria-pressed": state.pin[d.key] === v });
        chip.onclick = () => {
          const next = { ...state.pin, [d.key]: v };
          state.pin = pick(p, mine(p).some((pt) => matches(p, pt, next)) ? next : { [d.key]: v });
          draw();
        };
        row.append(chip);
      }
      return row;
    }));
    const label = (k) => coords(p).find((d) => d.key === k).label;
    const free = ds.filter((d) => moving(p).includes(d.key)).map((d) => d.label);
    const words = [p.meaning];
    if (Object.keys(state.pin).length) words.push(`Pinned: ${Object.entries(state.pin).map(([k, v]) => `${label(k)} ${v}`).join(", ")}.`);
    if (free.length) words.push(`Left free to move with the x axis: ${free.join(", ")}.`);
    $("meaning").textContent = words.join(" ");
  }

  // The chosen runs' points at the pinned values, the x values they hold, and their lines.
  function shown() {
    const p = part();
    const d = dims(p).find((x) => x.key === state.x);
    const all = mine(p);
    const pts = all.filter((pt) => matches(p, pt, state.pin));
    const picked = new Set(pts);
    const byKey = new Map();
    for (const r of runs) {
      for (const pt of all.filter((pt) => pt.run === r.id)) {
        const key = JSON.stringify(seriesKey(pt));
        if (!byKey.has(key)) byKey.set(key, { run: pt.run, label: pt.series, index: byKey.size, points: [] });
        if (picked.has(pt)) byKey.get(key).points.push(pt);
      }
    }
    const lines = [...byKey.values()].filter((line) => line.points.length);
    const xs = d ? d.values.filter((v) => pts.some((pt) => pt.at[d.key] === v)) : ["all"];
    const xOf = (pt) => (d ? pt.at[d.key] : "all");
    return { p, d, pts, xs, xOf, lines };
  }

  const tick = (rate) => (rate === "throughput" ? fmtBps : rate === null ? fmtNs : sig);

  // Each line with a shape left for its color gets that color and a marker shape.
  // `left` holds the labels of the lines with no shape left.
  function styles(lines) {
    const shapes = [...SHAPES, ...SPARE_SHAPES];
    const taken = new Set();
    const style = new Map();
    const left = [];
    for (const s of lines) {
      const c = color(s);
      const own = s.index % SHAPES.length;
      const kind = [...shapes.slice(own), ...shapes.slice(0, own)].find((k) => !taken.has(`${c} ${k}`));
      if (!kind) {
        left.push(s.label);
        continue;
      }
      taken.add(`${c} ${kind}`);
      style.set(s, { c, kind });
    }
    return { style, left };
  }

  function chart() {
    const { p, d, pts, xs, xOf, lines } = shown();
    const m = state.m;
    const num = d && d.numeric;
    $("title").textContent = find(p.metrics, m).label + (d ? ` by ${d.label}` : "") + (num ? ", log2 scale" : "");
    const drawn = pts.filter((pt) => pt.numbers[m]);
    if (!drawn.length) {
      const keys = new Set([...pinned(p).map((k) => k.key), ...Object.keys(state.pin)]);
      const ds = coords(p).filter((k) => keys.has(k.key));
      const combos = [...new Set(mine(p).map((pt) => ds.map((k) => `${k.label} ${valueAt(p, pt, k.key)}`).join(", ")))];
      $("chart").replaceChildren(make("p", pts.length
        ? "No point of the chosen runs has this metric at these pinned values. The table below says why."
        : `No point of the chosen runs has these pinned values. Their points have: ${combos.join("; ")}.`, { class: "note" }));
      return;
    }
    const W = 720, R = 16, T = 12, PLOT = 260;
    const svg = make("svg", undefined, { width: W, role: "img", "aria-label": $("title").textContent }, SVG);
    const legend = make("div", undefined, { class: "legend", id: "legend" });
    $("chart").replaceChildren(svg, legend);
    // The margins fit each tick label's box as drawn, so no text leaves the chart.
    const boxes = (labels) => labels.map((s) => {
      const t = svg.appendChild(make("text", s, {}, SVG));
      const box = t.getBBox();
      t.remove();
      return box;
    });
    // A metric that is 0 at every point draws on ticks up to 1.
    const rate = find(p.metrics, m).rate;
    const yTicks = charts.axis(drawn.map((pt) => pt.numbers[m].max), tick(rate)).ticks;
    const ys = yTicks.map(([v]) => v), texts = yTicks.map(([, t]) => t);
    const L = 12 + Math.ceil(Math.max(...boxes(texts).map((b) => b.width)));
    // run_page.py sets `numeric` only on a coordinate of X_PARAMS whose values are
    // all positive numbers, the only x that a line runs along. Any other x, such as
    // a categorical or a held param, gives each value a slot of its own.
    const log = num && log2Axis(xs.map((v) => [num[v], v]));
    const x = log ? (v) => L + ((W - L - R) * Math.log2(num[v] / log.min)) / Math.log2(log.max / log.min)
      : (v) => L + ((W - L - R) * (xs.indexOf(v) + 0.5)) / xs.length;
    // The room of an x value: the closest step between two of them.
    const step = xs.length > 1 ? Math.min(...xs.slice(1).map((v, i) => x(v) - x(xs[i]))) : W - L - R;
    // An x label is the run page's tick of its value over the points drawn, one tspan
    // a line. When a label is wider than its slot, the labels stand on end, and when
    // a slot is narrower than a label's lines are tall, only every k-th x value has
    // its label.
    const labels = xs.map((v) => (d ? placeTick(d, v, drawn) : v).split("\n"));
    const deep = Math.max(...labels.map((l) => l.length));
    const sizes = boxes(labels.flat());
    const wide = Math.ceil(Math.max(...sizes.map((b) => b.width)));
    const tall = Math.max(...sizes.map((b) => b.height));
    const upright = wide + 6 > step;
    const every = upright ? Math.ceil((tall * deep + 6) / step) : 1;
    const H = T + PLOT + (upright ? wide + 12 : 28 + tall * (deep - 1));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("height", H);
    const y = (v) => T + PLOT * (1 - v / ys[ys.length - 1]);
    ys.forEach((v, i) => {
      svg.append(make("line", undefined, { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }, SVG));
      svg.append(make("text", texts[i], { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, SVG));
    });
    const top = T + PLOT + 6;
    xs.forEach((v, i) => {
      if (i % every) return;
      // On end, the lines stack rightward from the rotation and are centred on x(v).
      const t = make("text", undefined, upright
        ? { x: x(v), y: top, "text-anchor": "end", "dominant-baseline": "central", transform: `rotate(-90 ${x(v)} ${top})` }
        : { x: x(v), y: T + PLOT + 16, "text-anchor": "middle" }, SVG);
      const first = upright ? -tall * (labels[i].length - 1) / 2 : 0;
      labels[i].forEach((line, k) => t.append(make("tspan", line, { x: x(v), dy: k ? tall : first }, SVG)));
      svg.append(t);
    });
    const nudge = (s) => (lines.indexOf(s) - (lines.length - 1) / 2) * Math.min(10, step / (2 * lines.length));
    const { style, left } = styles(lines.filter((s) => s.points.some((pt) => pt.numbers[m])));
    // A segment across a step of a line with a `no_call` reason on its run page would
    // draw a change that the run page's scaling table declines to call, so those marks
    // stay unjoined, and the legend names each such line with its reason.
    const unjoined = new Map();
    for (const [s, { c, kind }] of style) {
      const line = s.points.filter((pt) => pt.numbers[m]).sort((a, b) => xs.indexOf(xOf(a)) - xs.indexOf(xOf(b)));
      const at = (pt) => x(xOf(pt)) + nudge(s);
      const g = make("g", undefined, { "data-series": s.label }, SVG);
      if (num && line.length > 1) {
        const [reason] = line.map((pt) => pt.no_call[state.x]).find((no) => no && (!no[1] || rate !== null)) ?? [];
        if (reason) unjoined.set(reason, [...(unjoined.get(reason) || []), s.label]);
        else g.append(make("polyline", undefined, { points: line.map((pt) => `${at(pt)},${y(pt.numbers[m].median)}`).join(" "), class: `line l${c}` }, SVG));
      }
      for (const pt of line) {
        const n = pt.numbers[m];
        g.append(make("line", undefined, { x1: at(pt), x2: at(pt), y1: y(n.min), y2: y(n.max), class: `l${c}`, "stroke-width": 1.5 }, SVG));
        const solid = pt.solid && pt.metric_repeats[m] >= SOLID_REPEATS;
        const dot = mark(kind, at(pt), y(n.median), solid ? `mark s${c}` : `hollow l${c}`);
        const [median, note] = pt.values[m];
        dot.append(make("title", `${s.label}, ${xOf(pt)}: ${median}${note ? ` (${note})` : ""}, ${countText(pt.repeats, "repeat")}${pt.caveats ? `, ${pt.caveats}` : ""}`, {}, SVG));
        g.append(dot);
      }
      svg.append(g);
      const key = make("span");
      key.append(swatch(c, kind), ` ${s.label}`);
      legend.append(key);
    }
    if (left.length) legend.append(make("span", `Not drawn, because the line's color has no marker shape left: ${left.join(", ")}. The Numbers table gives every line.`));
    for (const [reason, series] of unjoined) legend.append(make("span", `${series.join(", ")}: marks unjoined, because ${reason}.`));
    // A run without a point at these pins names the failures and skips of its
    // records that hold each pin and each other value those points share, the x
    // axis, the swept nodes, and each unpinned scale coordinate left free, with
    // their placements when those differ, or `no record` when it has neither a
    // point of the part nor a record of the benchmark. A node sweep job writes
    // one record for all its node groups, so its failure is named at each one.
    // On a part of a neighbor job's role it names no failure or skip.
    // The tooltip gives each message after the run's name.
    const free = [state.x, "sweep_nodes", ...SCALE.filter((k) => !(k in state.pin))];
    const held = coords(p).filter(({ key }) => !free.includes(key)).map(({ key }) => [key, valueAt(p, pts[0], key)]);
    const why = (r) => {
      if (pts.some((pt) => pt.run === r.id)) return null;
      const entries = p.lost.filter((entry) => entry.run === r.id && held.every(([k, v]) => entry.at[k].includes(v)));
      if (!entries.length) return !mine(p).some((pt) => pt.run === r.id) && (view.missing[state.b] || []).includes(r.id) ? ["no record", ""] : null;
      const reasons = new Map();
      for (const { why: reason, place } of entries) reasons.set(reason, (reasons.get(reason) || new Set()).add(place));
      const groups = [...reasons].map(([reason, places]) => [reason, [...places].join(", ")]);
      const placed = new Set(groups.map(([, places]) => places)).size > 1;
      const words = groups.map(([reason, places]) => (placed ? `${reason} at ${places}` : reason));
      const messages = new Set(entries.map((entry) => entry.message).filter(Boolean));
      return [words.join(", "), [...messages].join("\n")];
    };
    const absent = runs.filter((r) => !drawn.some((pt) => pt.run === r.id));
    const tip = absent.flatMap((r) => (why(r) ? why(r)[1].split("\n").filter(Boolean).map((m) => `${r.name}: ${m}`) : [])).join("\n");
    if (absent.length) legend.append(make("span", `No point with this metric at these settings: ${absent.map((r) => (why(r) ? `${r.name} (${why(r)[0]})` : r.name)).join(", ")}.`, tip ? { title: tip } : {}));
  }

  // One CDF per line of the chart at the x value state.cdf, in the line's color and
  // marker shape, with the run page's quantile table.
  function cdf() {
    const { p, xs, xOf, lines: visible } = shown();
    if (!xs.includes(state.cdf)) state.cdf = xs[0];
    $("cdf-pick").replaceChildren(...(xs.length > 1
      ? [select("CDF at", [[null, xs.map((v) => [v, v])]], state.cdf, (v) => { state.cdf = v; draw(); })] : []));
    const { style } = styles(visible.filter((s) => s.points.some((pt) => pt.numbers[state.m])));
    const at = [...style].flatMap(([s, look]) => {
      const pt = s.points.find((pt) => xOf(pt) === state.cdf);
      return pt ? [{ pt, look, label: s.label }] : [];
    });
    const have = at.filter(({ pt }) => pt.cdf && pt.cdf.length);
    const missing = at.length - have.length;
    $("cdf-note").textContent = missing
      ? `Not recorded for ${countNumber(missing)} of ${countText(at.length, "line")}: ${missing === 1 ? "its" : "their"} records come from an older PRISM that kept no latency histogram.` : "";
    if (!have.length) {
      $("cdf-chart").replaceChildren();
      $("cdf-table").replaceChildren();
      return;
    }
    const lines = have.map(({ pt, look }) => ({
      cls: `l${look.c}`, pts: cdfLine(pt.cdf, pt.open_floor_ns),
    }));
    const tops = lines.flatMap(({ pts }) => pts.map(([top]) => top));
    const dots = have.flatMap(({ pt, look: { c, kind }, label }) => {
      const open = openMark(pt.cdf, pt.open_floor_ns, `s${c}`, kind, label);
      const marks = open ? [open] : [];
      const p50 = quantile(pt.cdf, 1, 2);
      if (p50 === null) return marks;
      if (open && p50 >= pt.open_floor_ns) {
        open.title += `, p50 at least ${fmtNs(pt.open_floor_ns)}`;
        return marks;
      }
      const share = pt.cdf.find(([top]) => top === p50)[1] / pt.cdf[pt.cdf.length - 1][1];
      marks.push({
        x: Math.max(p50, 1), y: share, cls: `s${c}`, kind,
        title: `${label}: p50 at most ${fmtNs(p50)}`,
      });
      return marks;
    });
    const steps = have.flatMap(({ pt, label }) =>
      cdfSteps(label, pt.cdf, pt.open_floor_ns));
    const heads = have.some(({ pt }) => pt.open_floor_ns != null)
      ? ["line", "latency", "ops", "cumulative share"]
      : ["line", "latency at most", "ops", "share at or below"];
    $("cdf-chart").replaceChildren(charts.chart({
      x: charts.axis(tops, fmtNs, true), y: SHARES,
      lines: lines.filter((l) => l.pts.length > 1), dots,
      xlabel: `${p.latency}, log scale`, ylabel: "Share at or below",
    }), charts.numbersTwin(heads, steps));
    const quantiles = have.map(({ pt, look, label }) => [
      look.c, look.kind, label, pt.cdf, pt.open_floor_ns,
    ]);
    $("cdf-table").replaceChildren(quantileTable("Line", quantiles));
  }

  const nameOf = (id) => view.runs.find((r) => r.id === id).name;
  const listed = (words) => (words.length > 1 ? `${words.slice(0, -1).join(", ")} and ${words[words.length - 1]}` : words[0]);

  // One block per side-by-side pair of the view whose two runs are both chosen, with
  // its rows of the Overlay's benchmark, or of every benchmark under side=all. The
  // note counts, per unchosen baseline run, the shown workloads that two or more
  // chosen runs hold but the summary compares only with that run, so no block shows
  // them, then names each chosen pair with no row of the Overlay's benchmark. With
  // no chosen pair and no such workload, it says the summary pairs no workload
  // between the chosen runs. When a chosen pair has rows of another benchmark, the
  // note ends with a link to the other scope.
  function side() {
    const inScope = (x) => state.all || !state.b || x.benchmark === state.b;
    const both = view.side_by_side.filter((s) => ids.has(s.baseline_run) && ids.has(s.target_run));
    const others = state.b && both.some((s) => s.rows.some((r) => r.benchmark !== state.b));
    const scoped = both.map((s) => ({ ...s, rows: s.rows.filter(inScope) }));
    const pairs = scoped.filter((s) => s.rows.length);
    $("side-rows").hidden = $("side-ratio").hidden = !pairs.length;
    const left = new Map();
    for (const w of view.side_workloads.filter(inScope)) {
      const held = w.runs.filter((id) => ids.has(id));
      if (ids.has(w.runs[0]) || held.length < 2) continue;
      const key = [w.runs[0], ...held].join(",");
      left.set(key, [...(left.get(key) || []), w.workload]);
    }
    const notes = [...left].map(([key, workloads]) => {
      const [base, ...held] = key.split(",");
      const one = workloads.length === 1;
      return `The summary compares ${countText(workloads.length, "workload")} that ${listed(held.map(nameOf))} hold only with ${nameOf(base)}, the first run that has ${one ? "it" : "them"}: ${workloads.join("; ")}.`;
    });
    for (const s of scoped) if (!s.rows.length) notes.push(`${s.baseline} and ${s.target} have no ${state.b} row.`);
    if (!pairs.length && !notes.length) {
      notes.push(`The summary pairs no workload between ${listed(runs.map((r) => r.name))}, so there are no side-by-side rows.`);
    }
    $("side-note").textContent = notes.join(" ");
    if (others) {
      const text = state.all ? `Show only the rows of ${state.b}, the Overlay's benchmark.` : `Show the rows of every benchmark, not only ${state.b}.`;
      if (notes.length) $("side-note").append(" ");
      $("side-note").append(make("a", text, { href: url(!state.all) }));
    }
    $("side-rows").replaceChildren(...pairs.map((s) => {
      const body = make("tbody");
      const caption = make("tr");
      caption.append(make("th", s.caption, { colspan: 10 }));
      const head = make("tr");
      for (const h of s.columns) head.append(make("th", h));
      body.append(caption, head);
      for (const row of s.rows) {
        const tr = make("tr");
        const workload = make("td");
        workload.append(row.link ? make("a", row.workload, { href: `?runs=${runIds}&${row.link}` }) : row.workload);
        tr.append(workload, ...row.cells.map((c, i) => make("td", c, i === 6 && row.fill ? { class: `fill-${row.fill}` } : {})));
        body.append(tr);
      }
      return body;
    }));
  }

  function table() {
    const { d, pts, xs, xOf, lines } = shown();
    const top = make("tr");
    const sub = make("tr");
    top.append(make("th", d ? d.label : "Point", { rowspan: 2 }));
    for (const s of lines) {
      top.append(make("th", s.label, { colspan: 3 }));
      for (const h of ["Median (min to max)", "Repeats", "Caveats"]) sub.append(make("th", h));
    }
    const body = xs.map((xv) => {
      const tr = make("tr");
      tr.append(make("td", xv));
      for (const s of lines) {
        const pt = s.points.find((q) => xOf(q) === xv);
        if (!pt) {
          tr.append(make("td", "no point", { colspan: 3 }));
          continue;
        }
        const [median, note] = pt.values[state.m];
        const cell = make("td", median, { class: "num" });
        if (note) cell.append(make("small", note));
        tr.append(cell, make("td", String(pt.repeats), { class: "num" }), make("td", pt.caveats || "-"));
      }
      return tr;
    });
    $("rows").replaceChildren(make("thead"), make("tbody"));
    $("rows").tHead.append(top, sub);
    $("rows").tBodies[0].append(...body);
    $("rows").hidden = !pts.length;
  }

  function details() {
    const targets = runs.flatMap((r) => r.targets);
    const head = make("tr");
    head.append(make("th", ""));
    for (const t of targets) head.append(make("th", t.label));
    const rows = targets[0].details.map(([fact], i) => {
      const tr = make("tr");
      tr.append(make("th", fact));
      for (const t of targets) tr.append(make("td", t.details[i][1]));
      return tr;
    });
    $("facts").replaceChildren(make("thead"), make("tbody"));
    $("facts").tHead.append(head);
    $("facts").tBodies[0].append(...rows);
  }

  function draw() {
    if (!state.b) {
      $("overlay").replaceChildren(make("h2", "Overlay"), make("p", "The chosen runs have no measured cells."));
      $("numbers").hidden = true;
    } else {
      pickers();
      chart();
      cdf();
      table();
    }
    side();
    history.replaceState(null, "", url(state.all) + location.hash);
  }

  function go(q) {
    const next = new URLSearchParams(q);
    if (state.m) next.set("m", state.m);
    load(next);
    draw();
  }

  $("copy").onclick = () => {
    const done = (text) => { $("copy").textContent = text; };
    const copied = navigator.clipboard ? navigator.clipboard.writeText(location.href) : Promise.reject();
    copied.then(() => done("Link copied"), () => { window.prompt("Copy this link:", location.href); });
  };
  details();
  load(query);
  draw();
})();
