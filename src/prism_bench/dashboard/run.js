// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// The run page's script. It reads the views that run_page.py embeds, keeps the
// chosen run, benchmark, part, metric, x axis, filters, focused point, and
// hidden read patterns in the URL, and draws the run's targets,
// the answer list, pickers, chips, charts, scaling tables, the agents and delays
// panels, and the cell table, with each caveat linked to the glossary. The Sweep
// draws up to eight series, each in its own color and shape pair, as lines along
// a numeric x and as marks with no line along any other x or on a scale line with
// a `no_call` reason. The CDF draws up to eight points, each in its Sweep series'
// color and its own shape.
// Every number of the cell and scaling tables and every sort order comes from the
// views. The script formats chart ticks, reads quantiles off histograms, and
// links each point's jobs. It draws its charts with the `charts` of chart.js.
(() => {
  const {
    sig, fmtNs, fmtBps, quantile, cdfLine, openMark, placeTick, chart, axis, log2Axis,
    SHAPES, SPARE_SHAPES, MAX_LINES, lineStyle, swatch, SOLID_REPEATS, numbersTwin,
    SHARES, cdfSteps, quantileTable, countText, countNumber
  } = charts;
  const $ = (id) => document.getElementById(id);
  const make = (tag, text, attrs = {}) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    return e;
  };
  const { runs, terms } = JSON.parse($("run-views").textContent);
  // The glossary id of a term, as glossary.slug builds it.
  const slug = (t) => t.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "");
  const query = new URLSearchParams(location.search);
  const run = runs.find((r) => r.id === query.get("run")) ||
    (runs.length === 1 && !query.has("run") ? runs[0] : null);
  if (!run) {
    $("view").replaceChildren(make("h2", "No such run"),
      make("p", "Open a run from the run index:"));
    const list = make("ul");
    for (const r of runs) {
      const li = make("li");
      li.append(make("a", r.name, { href: `run.html?run=${encodeURIComponent(r.id)}` }));
      list.append(li);
    }
    $("view").append(list);
    for (const id of ["health", "answers", "checks", "charts"]) $(id).hidden = true;
    return;
  }
  $("name").textContent = run.name;
  $("targets").replaceChildren(...run.targets.map((t) => make("span", t)));
  document.title = `PRISM run ${run.name}`;
  for (const [state, text] of run.strip) $("strip").append(make("li", text, { class: state }));
  for (const b of run.benchmarks) {
    for (const line of b.answers) {
      const li = make("li");
      const link = make("a", line, { href: `?run=${encodeURIComponent(run.id)}&b=${encodeURIComponent(b.name)}` });
      link.onclick = (e) => { e.preventDefault(); go({ b: b.name }); $("view").scrollIntoView(); };
      li.append(link);
      $("answer-list").append(li);
    }
  }
  for (const line of run.hazard_lines) $("answer-list").append(make("li", line));
  $("answers").hidden = !run.benchmarks.length;

  const tickOf = (rate) => rate === "throughput" ? fmtBps : rate === null ? fmtNs : sig;

  const state = {};
  const find = (list, id) => list.find((x) => x.id === id || x.name === id);
  const part = () => find(find(run.benchmarks, state.b).parts, state.p);

  // Picks every value the URL names that is valid, else the default: the run's
  // lead benchmark, its own main benchmark and not a control such as a canary's
  // selftest.sleep, and the part's `x`, the scale axis its answer reads. A
  // benchmark without parts, whose records all failed or skipped, sets no part,
  // metric, axis, or filter.
  function load(q) {
    let b = find(run.benchmarks, q.get("b")) || find(run.benchmarks, run.lead) ||
      run.benchmarks[0];
    if (!b) {
      state.b = null;
      return;
    }
    // The job page's run link names its record, `rid`, and the index of its
    // phase there, `ph`. A neighbor phase may be under another benchmark.
    const rid = q.get("rid");
    const ph = Number(q.get("ph"));
    const hits = rid ? [b, ...run.benchmarks.filter((other) => other !== b)]
      .flatMap((bench) => bench.parts.flatMap((x) => x.points.flatMap((pt, i) =>
        pt.jobs.some((job) => job.run_id === rid && job.phase_index === ph)
          ? [{ bench, x, i }] : []
      ))) : [];
    const hit = hits.find((h) => h.bench === b && h.x.id === q.get("p")) || hits[0];
    if (hit) b = hit.bench;
    state.b = b.name;
    const p = hit ? hit.x : find(b.parts, q.get("p")) || b.parts[0];
    if (!p) {
      Object.assign(state, { p: null, m: null, x: "", f: {} });
      return;
    }
    state.p = p.id;
    state.m = find(p.metrics, q.get("m")) ? q.get("m") : p.default;
    const keys = p.dims.map((d) => d.key);
    const numeric = p.dims.find((d) => d.numeric);
    state.x = keys.includes(q.get("x")) ? q.get("x")
      : p.x || (keys.includes("ranks") ? "ranks" : numeric ? numeric.key : keys[0] || "");
    state.f = {};
    for (const d of p.dims) {
      const chosen = q.getAll(`f.${d.key}`).filter((v) => d.values.includes(v));
      state.f[d.key] = new Set(chosen.length ? chosen : d.values);
    }
    state.pt = hit ? hit.i : q.has("pt") ? Number(q.get("pt")) : p.focus;
    const patterns = p.delays.map((r) => r.pattern);
    state.rp = new Set((q.get("rp") || "").split(",").filter((v) => patterns.includes(v)));
  }

  function save() {
    const q = new URLSearchParams({ run: run.id });
    if (state.b) q.set("b", state.b);
    if (state.p) {
      q.set("p", state.p);
      q.set("m", state.m);
      if (state.x) q.set("x", state.x);
      for (const d of part().dims) {
        const on = state.f[d.key];
        if (on.size < d.values.length) for (const v of d.values) if (on.has(v)) q.append(`f.${d.key}`, v);
      }
      q.set("pt", state.pt);
      if (state.rp.size) q.set("rp", [...state.rp].join(","));
    }
    history.replaceState(null, "", `?${q}${location.hash}`);
  }

  function select(label, options, value, onchange) {
    const box = make("label", label);
    const s = make("select", undefined, { "aria-label": label });
    for (const [group, items] of options) {
      const into = group ? make("optgroup", undefined, { label: group }) : s;
      for (const [v, text] of items) into.append(make("option", text, { value: v }));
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
    for (const b of run.benchmarks) {
      const last = families[families.length - 1];
      if (last && last[0] === b.family) last[1].push([b.name, b.name]);
      else families.push([b.family, [[b.name, b.name]]]);
    }
    const out = [select("Benchmark", families, state.b, (v) => go({ b: v }))];
    if (!p) {
      $("pickers").replaceChildren(...out);
      return;
    }
    if (find(run.benchmarks, state.b).parts.length > 1) {
      const parts = find(run.benchmarks, state.b).parts.map((x) => [x.id, x.label]);
      out.push(select("Phase", [[null, parts]], state.p, (v) => go({ b: state.b, p: v })));
    }
    out.push(select("Metric", [[null, p.metrics.map((m) => [m.id, m.label])]], state.m,
      (v) => { state.m = v; draw(); }));
    if (p.dims.length) {
      out.push(select("X axis", [[null, p.dims.map((d) => [d.key, d.label])]], state.x,
        (v) => { state.x = v; draw(); }));
    }
    $("pickers").replaceChildren(...out);
  }

  function chips() {
    const rows = part().dims.map((d) => {
      const on = state.f[d.key];
      const row = make("div", undefined, { class: "chips" });
      row.append(make("b", d.label));
      const all = make("button", "all", { type: "button", "aria-pressed": on.size === d.values.length });
      all.onclick = () => { state.f[d.key] = new Set(d.values); draw(); };
      row.append(all);
      for (const v of d.values) {
        const chip = make("button", v, { type: "button", "aria-pressed": on.has(v) });
        chip.onclick = () => {
          if (!on.has(v)) on.add(v);
          else if (on.size > 1) on.delete(v);
          draw();
        };
        row.append(chip);
      }
      return row;
    });
    $("chips").replaceChildren(...rows);
  }

  // The filtered points, as [index, point], sorted by the series coordinates, then
  // by the x axis, and the keys of their series in that order, which pick each
  // series' color and shape in the Sweep and the CDF. A series coordinate is one
  // the filters keep at two or more values, other than the x axis and the scale
  // coordinates that move with it.
  function rows() {
    const p = part();
    const sweep = p.sweeps.find((s) => s.x === state.x);
    const drop = new Set(sweep ? sweep.drop : []);
    const series = p.dims.filter((d) => d.key !== state.x && !drop.has(d.key) && state.f[d.key].size > 1);
    const x = p.dims.filter((d) => d.key === state.x);
    const rank = (d, pt) => d.values.indexOf(pt.at[d.key]);
    const kept = p.points.map((pt, i) => [i, pt])
      .filter(([, pt]) => p.dims.every((d) => state.f[d.key].has(pt.at[d.key])))
      .sort(([, a], [, b]) => {
        for (const d of [...series, ...x]) {
          const diff = rank(d, a) - rank(d, b);
          if (diff) return diff;
        }
        return 0;
      });
    const keys = [...new Set(kept.map(([, pt]) => seriesKey(series, pt)))];
    return { kept, series, x, sweep, keys };
  }

  const seriesKey = (series, pt) => JSON.stringify(series.map((d) => pt.at[d.key]));
  const seriesName = (series, pt) => series.map((d) => `${d.label} ${pt.at[d.key]}`).join(", ");

  function sweep({ kept, series, x, sweep: sw, keys }) {
    const p = part();
    const metric = find(p.metrics, state.m);
    const dim = x[0];
    const box = $("sweep-chart");
    const drawn = kept.filter(([, pt]) => pt.numbers[state.m]);
    const lines = sw ? sw.lines.filter((l) => l.points.some((i) => kept.some(([k]) => k === i))) : [];
    const held = new Set(lines.map((l) => l.held));
    const pinned = p.dims.filter((d) => d.key !== state.x && state.f[d.key].size === 1)
      .map((d) => `${d.label} ${[...state.f[d.key]][0]}`);
    $("sweep-title").textContent = `${metric.label} by ${dim ? dim.label : "point"}` +
      (pinned.length ? `, ${pinned.join(", ")}` : "") + (held.size === 1 ? `. ${[...held][0]}.` : ".");
    // `_value` words a missing count per op on a filesystem without its counters
    // `not recorded on <fs_type>, <fs_type>`, and no other missing value so.
    const on = "not recorded on ";
    const unrecorded = [...new Set(kept.filter(([, pt]) => !pt.numbers[state.m]).map(([, pt]) => pt.values[state.m][1])
      .filter((n) => n.startsWith(on)).flatMap((n) => n.slice(on.length).split(", ")))];
    const without = unrecorded.length ? `${metric.label}: not recorded on ${unrecorded.join(", ")}` : "";
    if (!dim || !drawn.length) {
      box.replaceChildren(note(!dim ? "This part has one point, so it has no sweep."
        : without ? `${without}.` : "No point of this metric matches the filters."));
    } else {
      const groups = new Map();
      for (const [i, pt] of drawn) {
        const key = seriesKey(series, pt);
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push([i, pt]);
      }
      const shown = [...groups].slice(0, MAX_LINES);
      const marks = shown.flatMap(([, group]) => group);
      const xs = dim.values.filter((v) => marks.some(([, pt]) => pt.at[dim.key] === v));
      // run_page.py sets `numeric` only on a coordinate of X_PARAMS whose values are
      // all positive numbers, the only x that a line runs along. Any other x, such
      // as a categorical or a held param, gives each value a slot of its own.
      const at = (pt) => (dim.numeric ? dim.numeric[pt.at[dim.key]] : xs.indexOf(pt.at[dim.key]));
      const ys = marks.map(([, pt]) => pt.numbers[state.m].max);
      // A segment across a step of a scale line with a `no_call` reason would draw a
      // change that its scaling table declines to call, so those marks stay unjoined.
      const unjoined = new Set(lines.filter((l) => l.no_call && (!l.rate_only || metric.rate !== null)).flatMap((l) => l.points));
      const dots = [], drawnLines = [];
      for (const [key, group] of shown) {
        const { c, kind } = lineStyle(keys.indexOf(key));
        for (const [i, pt] of group) {
          const n = pt.numbers[state.m];
          const [median, note] = pt.values[state.m];
          dots.push({ x: at(pt), y: n.median, lo: n.min, hi: n.max, cls: `s${c}`, kind,
            hollow: !pt.solid || pt.metric_repeats[state.m] < SOLID_REPEATS,
            title: `${dim.label} ${pt.at[dim.key]}: ${median}${note ? ` (${note})` : ""}, ${countText(pt.repeats, "repeat")}` +
              (pt.caveats ? `, ${pt.caveats}` : ""), click: () => focus(i) });
        }
        if (dim.numeric && !group.some(([i]) => unjoined.has(i))) {
          drawnLines.push({ cls: `l${c}`, pts: group.map(([, pt]) => [at(pt), pt.numbers[state.m].median]) });
        }
      }
      // A tick of a coordinate with placements names each placement drawn at its
      // value. Where those ticks crowd, the chart draws their headers alone, as
      // `short`, staggered in rows if even those crowd, so none is left out. The
      // chart deepens by 13 px for each line of the deepest tick under the first,
      // so the plot keeps its height.
      const placed = Object.keys(dim.ticks).length > 0;
      const tick = (v) => placeTick(dim, v, marks.map(([, pt]) => pt));
      const xAxis = {
        ...(dim.numeric ? log2Axis(xs.map((v) => [dim.numeric[v], tick(v)]))
          : { min: -0.5, max: xs.length - 0.5, ticks: xs.map((v, i) => [i, tick(v)]) }),
        short: placed ? xs.map((v) => dim.ticks[v][0]) : [],
      };
      const deep = Math.max(...xAxis.ticks.map(([, t]) => String(t).split("\n").length));
      const svg = chart({ x: xAxis, y: axis(ys, tickOf(metric.rate)), lines: drawnLines, dots, thin: !!dim.numeric && !placed,
        xlabel: dim.numeric ? `${dim.label}, log2 scale` : dim.label, ylabel: metric.label, h: 220 + 13 * (deep - 1) });
      const legend = note();
      for (const [id, group] of shown) {
        const name = seriesName(series, group[0][1]);
        if (!name) continue;
        const { c, kind } = lineStyle(keys.indexOf(id));
        const key = make("span", undefined, { class: "key" });
        key.append(swatch(c, kind), document.createTextNode(` ${name}`));
        legend.append(key);
      }
      box.replaceChildren(svg, legend);
      if (groups.size > shown.length) {
        box.append(note(`Showing ${countNumber(shown.length)} of ${countText(groups.size, "series", "series")}. Pick values with the chips to see the others.`));
      }
      if (without) box.append(note(`${without}, so those points are left out.`));
    }
    const tables = lines.map((l) => {
      const t = make("table", undefined, { class: "scaling" });
      const name = seriesName(series, p.points[l.points[0]]);
      t.append(make("caption", [name, l.held, l.peak, l.knee, l.past].filter(Boolean).map((s) => `${s}.`).join(" ")));
      const head = make("tr");
      for (const h of [sw.x === "ranks" ? "Ranks" : "Nodes", `${find(p.metrics, l.rate).label}, median`,
        "Per node, median", "Efficiency vs the first point",
        sw.x === "ranks" ? "Gain per added rank" : "Gain per added node",
        `${p.latency} p99, median (vs the first point)`,
        "Counts toward peak and knee"]) {
        head.append(make("th", h));
      }
      t.append(head);
      for (const r of l.rows) {
        const tr = make("tr", undefined, r.counts === "yes" ? {} : { class: "hollow-row" });
        tr.append(make("td", r.x, { class: "num" }), make("td", r.rate, { class: "num" }),
          make("td", r.per_node, { class: "num" }),
          make("td", r.efficiency, { class: "num" }),
          make("td", r.gain, { class: "num" }), make("td", r.p99, { class: "num" }),
          make("td", r.counts));
        t.append(tr);
      }
      return t;
    });
    $("scaling").replaceChildren(...tables);
    $("scaling-note").hidden = !tables.length;
  }

  // The Agents panel of the chosen part: each agents sweep's held line, level
  // strip, and frontier, then the four capacity charts with one line per sweep,
  // a node-local control gray and dashed, and their legend, then each sweep's
  // agents scaling table, which gives every number the charts draw.
  function agents() {
    const p = part();
    const sweeps = p.agents;
    $("agents").hidden = !sweeps.length;
    if (!sweeps.length) return;
    // A sweep's name is its system and held line, which tell apart two sweeps of
    // one system, and its style the next line style, or gray circles for a control.
    const name = (head) => `${head.system}${head.control ? " (node-local control)" : ""}, ${head.held}`;
    let shared = 0;
    const styles = sweeps.map(({ head }) => (head.control ? { c: "k", kind: "circle" } : lineStyle(shared++)));
    const out = [];
    for (const { head } of sweeps) {
      const line = make("p", `${name(head)}. `, { title: head.held_text });
      for (const [text, , words] of head.strip) {
        line.append(make("span", text, { class: "level", title: words, "aria-label": words, tabindex: "0" }), " ");
      }
      line.append(document.createTextNode(`${head.frontier}.`));
      if (head.binding) line.append(document.createTextNode(` ${head.binding}.`));
      if (head.hazards) line.append(document.createTextNode(` ${head.hazards}`));
      out.push(line);
    }
    const levels = [...new Set(sweeps.flatMap((s) => s.levels.map((l) => l.level)))].sort((a, b) => a - b);
    const ticks = levels.map((v) => [v, sweeps.flatMap((s) => s.levels).find((l) => l.level === v).tick]);
    const four = make("div", undefined, { class: "grid4" });
    for (const [metric, label, fmt] of [["ops_per_s_per_node", "Steps/s per node", sig],
      ["efficiency", "Efficiency", sig], ["latency_p50_ns", `${p.latency} p50`, fmtNs], ["latency_p99_ns", `${p.latency} p99`, fmtNs]]) {
      const lines = [], dots = [];
      sweeps.forEach(({ head, levels: rows }, i) => {
        const { c, kind } = styles[i];
        const pts = rows.filter((l) => l.numbers[metric]);
        lines.push({ cls: `l${c}${head.control ? " alt" : ""}`, pts: pts.map((l) => [l.level, l.numbers[metric].median]) });
        for (const l of pts) {
          const n = l.numbers[metric];
          dots.push({ x: l.level, y: n.median, lo: n.min, hi: n.max, cls: `s${c}`, kind, hollow: l.hollow, ring: l.ring,
            ringLabel: { slow: "first slow level", failing: "first failing level" }[l.ring] ?? "mixed level",
            title: `${head.system} at ${l.tick.replace("\n", " · ")}: ${fmt(n.median)}` });
        }
      });
      if (!dots.length) continue;
      const y = axis(dots.map((d) => d.hi), fmt);
      four.append(chart({ x: log2Axis(ticks), y, lines, dots,
        xlabel: "Agents per node, log2 (Nr·Mn: N ranks on M nodes)", ylabel: label, w: 480 }));
    }
    const legend = note();
    sweeps.forEach(({ head }, i) => {
      const key = make("span", undefined, { class: "key" });
      key.append(swatch(styles[i].c, styles[i].kind), document.createTextNode(` ${name(head)}`));
      legend.append(key);
    });
    out.push(four, legend);
    for (const { head, levels: rows } of sweeps) {
      out.push(make("h3", `Agents scaling table: ${name(head)}`),
        grid(["agents/node", "ranks", "nodes", "ranks/node", "steps/s", "E", "p50", "p99", "p99 ratio", "slowest/median",
          "verdict", "failed tests", "difference p50", "caveats"], rows.map((l) => l.cells.map((v) => [v, /^[-+\d]/.test(v) ? "num" : ""]))));
    }
    $("agents-view").replaceChildren(...out);
  }

  // The Delays panel of the chosen part: a chip per read pattern that hides its
  // rows, the delay ladder of each shown row's p50, p99, and max, the rows' table,
  // and the share of polls that saw the new state by each delay upper bound.
  function delays() {
    const rows = part().delays;
    $("delays").hidden = !rows.length;
    if (!rows.length) return;
    const patterns = [...new Set(rows.map((r) => r.pattern))];
    const chipRow = make("div", undefined, { class: "chips", "aria-label": "Read patterns" });
    chipRow.append(make("b", "Read patterns"));
    for (const v of patterns) {
      const chip = make("button", v, { type: "button", "aria-pressed": !state.rp.has(v) });
      chip.onclick = () => {
        if (state.rp.has(v)) state.rp.delete(v);
        else state.rp.add(v);
        draw();
      };
      chipRow.append(chip);
    }
    $("patterns").replaceChildren(chipRow);
    const shown = rows.filter((r) => !state.rp.has(r.pattern));
    if (!shown.length) {
      $("delays-view").replaceChildren(note("Every read pattern is hidden."));
      return;
    }
    const out = [];
    const stats = ["p50", "p99", "max"];
    const dots = [];
    shown.forEach((r, i) => stats.forEach((st, k) => {
      const n = r.numbers[st];
      if (!n) return;
      // Line styles 0, 4, and 8 give each statistic its own color and shape.
      const { c, kind } = lineStyle(4 * k);
      dots.push({ x: i, y: n.median, lo: n.min, hi: n.max, cls: `s${c}`, kind, title: `${r.pattern}, ${r.where}: ${st} ${r.values[st][0]}` });
    }));
    if (dots.length) {
      const ticks = shown.map((r, i) => [i, `${r.pattern}\n${r.where}`]);
      const y = axis(dots.flatMap((d) => [d.lo, d.hi]), fmtNs, true);
      out.push(chart({ x: { min: -0.5, max: shown.length - 0.5, ticks }, y, dots, xlabel: "Read pattern",
        ylabel: "Observation delay upper bound", w: Math.max(480, 160 * shown.length) }));
      const legend = note();
      stats.forEach((st, k) => {
        const { c, kind } = lineStyle(4 * k);
        const key = make("span", undefined, { class: "key" });
        key.append(swatch(c, kind), document.createTextNode(` ${st} over repeats`));
        legend.append(key);
      });
      out.push(legend);
    }
    out.push(grid(["Read pattern", "Where", "Delay p50", "Delay p99", "Delay max", "First try stale", "Timed out"],
      shown.map((r) => [[r.pattern], [r.where], ...stats.map((st) => [delayText(r.values[st]), "num"]), [r.stale, "num"], num(r.timed_out)])));
    const seen = shown.filter((r) => r.seen.length);
    if (seen.length) {
      // Each line marks its steps with its line style's shape, so two lines of one
      // color stay apart.
      const dots = [];
      const lines = seen.map((r, i) => {
        const { c, kind } = lineStyle(i);
        const label = `${r.where} · ${r.pattern}`;
        const pts = [];
        let prev = 0;
        for (const [top, share] of r.seen) {
          pts.push([top, prev], [top, share]);
          dots.push({ x: top, y: share, cls: `s${c}`, kind, title: `${label}: ${(share * 100).toFixed(1)}% by ${fmtNs(top)}` });
          prev = share;
        }
        return { cls: `l${c}`, pts, label };
      });
      const x = axis(seen.flatMap((r) => r.seen.map(([top]) => top)), fmtNs, true);
      out.push(chart({ x, y: axis([1], (v) => `${Math.round(v * 100)}%`), lines, dots, xlabel: "Observation delay upper bound, log",
        ylabel: "Share of polls that saw the new state", w: 720 }));
      out.push(numbersTwin(["Read pattern", "Where", "Delay upper bound", "Share of polls"],
        seen.flatMap((r) => r.seen.map(([top, share]) => [r.pattern, r.where, fmtNs(top), `${(share * 100).toFixed(1)}%`]))));
    }
    $("delays-view").replaceChildren(...out);
  }

  // A delay's median and its min to max, or why it has none.
  const delayText = ([v, why]) => (v === "-" ? why : [v, why].filter(Boolean).join(", "));

  function cdf({ kept, series, x, keys }) {
    const p = part();
    const name = (pt) => [...x, ...series].map((d) => `${d.label} ${pt.at[d.key]}`).join(", ") || "all";
    const have = kept.filter(([, pt]) => pt.cdf && pt.cdf.length);
    const missing = kept.length - have.length;
    const shown = have.slice(0, MAX_LINES);
    const notes = [];
    if (missing) notes.push(`Not recorded for ${countNumber(missing)} of ${countText(kept.length, "point")}: ${missing === 1 ? "its" : "their"} records come from an older PRISM that kept no latency histogram.`);
    if (have.length > shown.length) notes.push(`Showing the first ${countNumber(shown.length)} of ${countText(have.length, "point")}; filter to see the others.`);
    $("cdf-note").textContent = notes.join(" ");
    if (!shown.length) {
      $("cdf-chart").replaceChildren();
      $("cdf-table").replaceChildren();
      return;
    }
    // The Sweep never draws a spare shape, so a series' other points take the spare
    // shapes before a shape that another Sweep series may have.
    const taken = new Set();
    const styles = shown.map(([, pt]) => {
      const { c, kind } = lineStyle(keys.indexOf(seriesKey(series, pt)));
      const free = [kind, ...SPARE_SHAPES, ...SHAPES].find((k) => !taken.has(`${c} ${k}`));
      taken.add(`${c} ${free}`);
      return { c, kind: free };
    });
    // A line's label names its point by its x value when the lines hold two or more,
    // else by its series.
    const dim = x[0];
    const byX = dim && new Set(shown.map(([, pt]) => pt.at[dim.key])).size > 1;
    const tag = (pt) => (byX ? `${dim.label} ${pt.at[dim.key]}` : seriesName(series, pt));
    const lines = [], dots = [];
    shown.forEach(([, pt], g) => {
      const { c, kind } = styles[g];
      const pts = cdfLine(pt.cdf, pt.open_floor_ns);
      lines.push({ cls: `l${c}`, pts, label: tag(pt) });
      const open = openMark(pt.cdf, pt.open_floor_ns, `s${c}`, kind, name(pt));
      const p50 = quantile(pt.cdf, 1, 2);
      if (open) {
        dots.push(open);
        if (p50 !== null && p50 >= pt.open_floor_ns) {
          open.title += `, p50 at least ${fmtNs(pt.open_floor_ns)}`;
          return;
        }
        if (p50 === null) return;
      }
      const [at, share] = p50 === null ? pts[1] : [Math.max(p50, 1), 0.5];
      dots.push({ x: at, y: share, cls: `s${c}`, kind, hollow: false });
    });
    const tops = lines.flatMap(({ pts }) => pts.map(([top]) => top));
    const steps = shown.flatMap(([, pt]) =>
      cdfSteps(name(pt), pt.cdf, pt.open_floor_ns));
    const heads = shown.some(([, pt]) => pt.open_floor_ns != null)
      ? ["point", "latency", "ops", "cumulative share"]
      : ["point", "latency at most", "ops", "share at or below"];
    $("cdf-chart").replaceChildren(chart({
      x: axis(tops, fmtNs, true), y: SHARES,
      lines: lines.filter((l) => l.pts.length > 1),
      dots, above: true, xlabel: `${p.latency}, log scale`, ylabel: "Share at or below",
    }), numbersTwin(heads, steps));
    $("cdf-table").replaceChildren(quantileTable("Point", shown.map(([, pt], g) => [
      styles[g].c, styles[g].kind, name(pt), pt.cdf, pt.open_floor_ns,
    ])));
  }

  const pointLabel = () => {
    const pt = part().points[state.pt];
    return part().dims.map((d) => `${d.label} ${pt.at[d.key]}`).join(", ") || "the only point";
  };
  const mixedBuilds = (kept) => new Set(kept.flatMap(([, pt]) => pt.builds ?? [])).size > 1;

  function focused({ kept }) {
    if (!kept.some(([i]) => i === state.pt)) state.pt = kept.length ? kept[0][0] : 0;
    const focus = $("focus");
    const list = $("job-list");
    focus.replaceChildren();
    list.replaceChildren();
    if (!kept.length) return;
    const pt = part().points[state.pt];
    const built = mixedBuilds(kept) ? `, built by ${(pt.builds ?? []).join(", ")}` : "";
    focus.append(make("span", `Focused point: ${pointLabel()}${built}. ` +
      "Click a mark or a row of the cell table to focus another."));
    pt.jobs.forEach((job, i) => {
      const text = `repeat ${i + 1}, ${job.run_id}`;
      const li = make("li");
      li.append(job.href ? make("a", text, { href: job.href })
        : `${text} (no job page: run id not in the new_run_id form)`);
      list.append(li);
    });
  }

  // A table of one header row and rows of [text, class] cells.
  const grid = (heads, rows) => {
    const t = make("table");
    const head = make("tr");
    for (const h of heads) head.append(make("th", h));
    t.append(head);
    for (const cells of rows) {
      const tr = make("tr");
      for (const [text, cls] of cells) tr.append(make("td", text, cls ? { class: cls } : {}));
      t.append(tr);
    }
    return t;
  };
  const num = (v) => [typeof v === "number" ? v.toLocaleString("en-US") : v, "num"];
  const note = (text) => make("p", text, { class: "note" });
  function table({ kept, series, x }) {
    const p = part();
    const held = p.dims.filter((d) => d.key !== state.x && state.f[d.key].size === 1);
    const cols = [...series, ...x];
    const head = make("tr");
    for (const d of cols) head.append(make("th", d.label));
    for (const m of p.metrics) head.append(make("th", `${m.label}, median`, m.id === state.m ? { class: "chosen" } : {}));
    const versioned = kept.some(([, pt]) => pt.version);
    const built = mixedBuilds(kept);
    for (const h of ["Repeats", "Jobs", "Caveats", ...(versioned ? ["Recorded at"] : []), ...(built ? ["Build"] : [])])
      head.append(make("th", h));
    const body = kept.map(([i, pt]) => {
      const tr = make("tr", undefined, i === state.pt ? { class: "focused" } : {});
      tr.onclick = () => focus(i);
      for (const d of cols) tr.append(make("td", pt.at[d.key]));
      for (const m of p.metrics) {
        const [median, note] = pt.values[m.id];
        const td = make("td", median, { class: m.id === state.m ? "num chosen" : "num" });
        if (note) td.append(make("small", note));
        tr.append(td);
      }
      const caveats = make("td", pt.caveats ? undefined : "-");
      if (pt.caveats) {
        pt.caveats.split(", ").forEach((w, k) => {
          if (k) caveats.append(", ");
          caveats.append(terms.includes(slug(w)) ? make("a", w, { href: `glossary.html#${slug(w)}` }) : w);
        });
      }
      const jobs = make("td");
      pt.jobs.forEach((job, i) => {
        if (i) jobs.append(" ");
        const text = `r${i + 1}`;
        if (job.href) {
          const link = make("a", text, { href: job.href, title: job.run_id });
          link.onclick = (e) => e.stopPropagation();
          jobs.append(link);
        } else {
          jobs.append(text);
        }
      });
      tr.append(make("td", String(pt.repeats), { class: "num" }), jobs, caveats);
      if (versioned) tr.append(make("td", pt.version || "this PRISM's version"));
      if (built) tr.append(make("td", (pt.builds ?? []).join(", ")));
      return tr;
    });
    $("points").replaceChildren(make("thead"), make("tbody"));
    $("points").tHead.append(head);
    $("points").tBodies[0].append(...body);
    $("points").hidden = !kept.length;
    $("empty").hidden = kept.length > 0;
    const b = find(run.benchmarks, state.b);
    const named = `${b.name}${b.parts.length > 1 ? ` ${p.label}` : ""}: `;
    $("answer").textContent = p.answers
      .map(([target, clause]) => `${named}${target === null ? "" : `target ${target}: `}${clause}`)
      .join("\n");
    const words = [p.meaning];
    if (p.why) words.push(p.why);
    if (held.length) words.push(`Held: ${held.map((d) => `${d.label} ${[...state.f[d.key]][0]}`).join(", ")}.`);
    $("meaning").textContent = words.join(" ");
  }

  // The POSIX checks of the chosen benchmark, one row per property, target,
  // placement, and cell, failed and superseded records included, with each
  // syscall's misses and calls where the checks count them. A run of two or more
  // targets names each row's target.
  function checks() {
    const lines = find(run.benchmarks, state.b).checks;
    $("checks-note").hidden = !lines.length;
    if (!lines.length) {
      $("checks-view").replaceChildren(note("This benchmark records no POSIX checks."));
      return;
    }
    const named = lines.some((c) => c.target !== null);
    const t = grid(["Property", ...(named ? ["Target"] : []), "Placement", "Cell", "Promised", "Outcome", "Checked", "Violations", "Timed out", "Misses by call", "Records"],
      lines.map((c) => [[c.property], ...(named ? [[c.target]] : []), [c.place], [c.cell], [c.promised ? "yes" : "no"], [`${c.glyph} ${c.outcome}`, `check ${c.state}`],
        num(c.checked), num(c.violations), num(c.timed_out), [c.misses], [c.records]]));
    const examples = lines.filter((c) => c.example && c.state !== "held" && c.state !== "unchecked")
      .map((c) => note(`${c.property}${named ? ` on ${c.target}` : ""} at ${c.place}${c.cell === "-" ? "" : `, ${c.cell}`}: ${c.example}`));
    $("checks-view").replaceChildren(t, ...examples);
  }

  function focus(i) {
    state.pt = i;
    draw();
  }

  function draw() {
    if (!state.b) {
      $("view").replaceChildren(make("h2", "Benchmark"), make("p", "This run has no measured cells."));
      $("charts").hidden = true;
      return;
    }
    pickers();
    checks();
    if (!state.p) {
      $("chips").replaceChildren();
      $("answer").textContent = find(run.benchmarks, state.b).answers.join("\n");
      $("meaning").textContent = "";
      $("charts").hidden = true;
      save();
      return;
    }
    $("charts").hidden = false;
    chips();
    const r = rows();
    sweep(r);
    agents();
    delays();
    cdf(r);
    focused(r);
    table(r);
    save();
  }

  function go(q) {
    const next = new URLSearchParams(q);
    for (const k of ["m", "x"]) if (state[k]) next.set(k, state[k]);
    load(next);
    draw();
  }

  $("copy").onclick = () => {
    const done = (text) => { $("copy").textContent = text; };
    const copied = navigator.clipboard ? navigator.clipboard.writeText(location.href) : Promise.reject();
    copied.then(() => done("Link copied"),
      () => { window.prompt("Copy this link:", location.href); });
  };
  load(query);
  draw();
})();
