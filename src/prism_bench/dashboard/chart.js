// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// The chart code that run.js, job.js, compare.js, and graphs.js share. run_page.py,
// job_page.py, compare_page.py, and graphs_page.py inline this file ahead of each
// page's script, in the same script element.
const charts = (() => {
  const SVG = "http://www.w3.org/2000/svg";
  const shape = (tag, attrs = {}, title) => {
    const e = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (title) e.append(Object.assign(document.createElementNS(SVG, "title"), { textContent: title }));
    return e;
  };
  const sig = (v) => Number(v.toPrecision(3)).toLocaleString("en-US");
  // A count with en-US thousands separators and up to 2 decimals, the precision common._num uses for per-node ratios.
  const countNumber = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
  // A formatted count with its noun, preserving the caller's number format.
  const countWords = (shown, noun, plural = noun + "s") => `${shown} ${shown === "1" ? noun : plural}`;
  // A count with its noun, singular when the number shows as 1, as `0 ops`, `1 op`, and `1,200 ops`.
  const countText = (n, noun, plural) => countWords(countNumber(n), noun, plural);
  const fmtNs = (v, showZeros = false) => {
    if (v < 0) return `-${fmtNs(-v, showZeros)}`;
    const number = showZeros === true ? (n) => n.toPrecision(3) : sig;
    for (const [scale, unit] of [[1e9, "s"], [1e6, "ms"], [1e3, "µs"]]) {
      if (v >= scale) return `${number(v / scale)} ${unit}`;
    }
    return `${number(v)} ns`;
  };
  const fmtLatency = (v, edge) => {
    if (v == null) return "-";
    return edge != null && v >= edge ? `at least ${fmtNs(edge, true)}` : fmtNs(v);
  };
  const fmtBytes = (v, units) => {
    for (let i = units.length - 1; i > 0; i--) if (v >= 1000 ** i) return `${sig(v / 1000 ** i)} ${units[i]}`;
    return `${sig(v)} ${units[0]}`;
  };
  const fmtBps = (v) => fmtBytes(v, ["B/s", "kB/s", "MB/s", "GB/s", "TB/s"]);
  const fmtRatio = (v) => `${v.toLocaleString("en-US", { maximumSignificantDigits: 3 })}×`;

  const PCTS = [["p50", 1, 2], ["p90", 9, 10], ["p99", 99, 100], ["p99.9", 999, 1000]];
  // The one rule of a lead, which the graphs page's shades, claims, and pair
  // phrases follow: values whose min-max ranges overlap, directly or through
  // others, tie in one group, and the leading group comes first. `pairs` are [key,
  // {median, min, max}]; `lower` when the lowest value leads.
  const leadGroups = (pairs, lower) => {
    const groups = [];
    let top = -Infinity;
    for (const [k, x] of pairs.slice().sort((a, b) => a[1].min - b[1].min || a[1].max - b[1].max)) {
      if (groups.length && x.min <= top) groups[groups.length - 1].push(k);
      else groups.push([k]);
      top = Math.max(top, x.max);
    }
    return lower ? groups : groups.reverse();
  };
  // The comparison rule: the view of row r, a ScoreRow of overview.py, for
  // the systems `shown`, null when none of them has a cell. A node-local
  // control's cell of a row read by storage cost takes no part. The row ranks
  // its shown clean cells other than critical ones when:
  // - every shown cell that takes part has a value and is solid or critical
  // - at least two shown cells are in its clean set
  // - the row has no cap and its `ranks_systems` is true
  // - each shown clean cell replicates
  // Otherwise it ranks none. When only replication keeps it from ranking,
  // `unreplicated` names the first clean cell's reason. Otherwise it is null.
  // The confounds and moved params are those of every pair of shown cells
  // with a value, sorted. The page's shading, lead and tie claims, pair
  // phrases, row marks, and confounds chips read this rule.
  const rowView = (r, shown) => {
    const cells = r.cells.filter((c) => shown.includes(c.system) && !c.control);
    const have = cells.filter((c) => c.value !== null).map((c) => c.system);
    if (!have.length) return null;
    const confounds = new Set(), moved = new Set();
    have.forEach((a, i) => have.slice(i + 1).forEach((b) => {
      const p = r.pairs[a][b];
      p.confounds.forEach((k) => confounds.add(k));
      p.moved.forEach((k) => moved.add(k));
    }));
    const clean = cells.filter((c) => r.clean.includes(c.system));
    // A critical cell, a broken promise or a kept defect, never ranks, and it
    // does not keep the others from ranking.
    const solid = cells.every((c) => c.value !== null && (c.critical || !c.hollow));
    const eligible = r.ranks_systems && !r.capped && solid && clean.length >= 2;
    const unreplicated = eligible ? clean.find((c) => c.unreplicated)?.unreplicated ?? null : null;
    const members = eligible && unreplicated === null ? clean.filter((c) => !c.critical).map((c) => c.system) : [];
    return { members, unreplicated, confounds: [...confounds].sort(), moved: [...moved].sort() };
  };
  // Row r as the systems `shown` read it: for a row read by storage cost, whose
  // `levels` hold the row of none and the row of each agents per node, lowest
  // first, r with the label, level, cells, clean set, and pairs of the highest
  // level at which every shown system with a shared cell at some level has a
  // solid cost, else of the highest at which one has a shared cell, else of the
  // row of none. overview.py picks the row of every system by the same rule,
  // `_at_level`. Any other row is r.
  const atLevel = (r, shown) => {
    if (!r.levels.length) return r;
    const cell = (x, s) => x.cells.find((c) => c.system === s);
    const has = (x, s) => cell(x, s).pin !== null && !cell(x, s).control;
    const solid = (x, s) => has(x, s) && cell(x, s).value !== null && !cell(x, s).hollow;
    const shared = shown.filter((s) => r.levels.some((x) => has(x, s)));
    const every = r.levels.filter((x) => shared.every((s) => solid(x, s)));
    const some = r.levels.filter((x) => shared.some((s) => has(x, s)));
    const x = shared.length ? (every.length ? every : some).pop() : r.levels[0];
    return { ...r, label: x.label, level: x.level, cells: x.cells, clean: x.clean, pairs: x.pairs };
  };
  // The q step, 1 to 5, of each key of `pairs`, darkest for the first lead group,
  // and 3 when there is one group.
  const shadeSteps = (pairs, lower) => {
    const groups = leadGroups(pairs, lower);
    const k = groups.length;
    return Object.fromEntries(groups.flatMap((g, i) => g.map((key) => [key, k === 1 ? 3 : Math.floor(5 - (4 * i) / (k - 1) + 0.5)])));
  };
  // The nearest-rank quantile num/den of a CDF of [top, count up to it] pairs, null
  // under the sample floor, as stats.histogram_quantile rules.
  const quantile = (cdf, num, den) => {
    const n = cdf.length ? cdf[cdf.length - 1][1] : 0;
    if (!n || n * (den - num) < den) return null;
    const k = Math.ceil((num * n) / den);
    return cdf.find(([, seen]) => seen >= k)[0];
  };
  const quantileText = (cdf, num, den, openFloor = null) => {
    const q = quantile(cdf, num, den);
    if (q === null) return "-";
    return openFloor !== null && q >= openFloor
      ? `at least ${fmtNs(openFloor)}` : fmtNs(q);
  };
  // The step points of a CDF of [top, count up to it] pairs, as shares of its last
  // count, each top at least 1 for a log axis. An open step ends at its floor.
  const cdfLine = (cdf, openFloor = null) => {
    const n = cdf[cdf.length - 1][1];
    const pts = [];
    let prev = 0;
    const closed = openFloor === null ? cdf : cdf.slice(0, -1);
    for (const [top, seen] of closed) {
      pts.push([Math.max(top, 1), prev / n], [Math.max(top, 1), seen / n]);
      prev = seen;
    }
    if (openFloor !== null) pts.push([openFloor, prev / n]);
    return pts;
  };
  const openMark = (cdf, openFloor, cls, kind, name) => {
    if (openFloor == null) return null;
    const total = cdf.at(-1)[1];
    const closed = cdf.at(-2)?.[1] ?? 0;
    const pct = sig(((total - closed) / total) * 100);
    return {
      x: openFloor, y: closed / total, cls, kind, hollow: true,
      title: `${name}: ${pct}% above ${fmtNs(openFloor)}`,
    };
  };

  // The boxes of `texts` drawn at font size `size`, a space included, as `wrap`
  // measures the spaces between words.
  function measure(texts, size) {
    // getBBox gives an empty box for text that the page does not render (measured in
    // Chromium), so the texts sit in a probe SVG on the page while they are measured.
    // A lone space measures 0 px unless white space is kept (measured in Chromium).
    const probe = document.body.appendChild(shape("svg"));
    const boxes = texts.map((text) => {
      const t = probe.appendChild(shape("text", { "font-size": size, style: "white-space:pre" }));
      t.textContent = text;
      return t.getBBox();
    });
    probe.remove();
    return boxes;
  }

  // The sweep tick of value v of the run page's coordinate d among points pts: its
  // header over the placement line of each point at v, in the order of d.ticks, or v
  // itself when d has no ticks. So a tick names only the placements drawn.
  function placeTick(d, v, pts) {
    if (!d.ticks[v]) return v;
    const [head, ...lines] = d.ticks[v];
    const drawn = new Set(pts.filter((pt) => pt.at[d.key] === v).map((pt) => pt.placement[d.key]));
    return [head, ...lines.filter((line) => drawn.has(line))].join("\n");
  }

  // The left margin of a chart with y axis `y` and y title `ylabel`.
  function margin(y, ylabel) {
    const labels = measure(y.ticks.map(([, text]) => text), 11);
    const title = ylabel ? 12 + measure([ylabel], 12)[0].height + 4 : 6;
    return Math.ceil(title + Math.max(...labels.map((b) => b.width)) + 6);
  }

  // One chart `w` wide and `h` high: x and y are {min, max, ticks: [[value, text]],
  // log, log2}, where each newline of a tick text draws one more line and deepens
  // the bottom margin from 40 px to 54 px, and by 13 px a line after that. x may
  // add `short`, a shorter text per tick, such as `8r·2n`, which every tick takes
  // when the axis is not `thin` and its own texts would come within 6 px of each
  // other, as `spacing` measures. Where even the short texts would come that
  // close, they stagger over k rows, the k of `thin` below. Label i takes row
  // i mod k, and each row is as deep as the deepest label. An axis without
  // `short` keeps one row. The x title wraps to the chart's width, 14 px more
  // bottom margin a line, and each line stays inside the svg. The SVG deepens
  // when the margins would leave less than `minPlotHeight` for the plot.
  // lines are {cls, pts: [[x, y]], label}, drawn as a dot for one point. refs are
  // {x0, y0, x1, y1, label}, each a ray straight in data units, drawn through a
  // point per pixel column so it bends on a log x axis over a linear y axis,
  // from its first point, clamped into the plot, to where it first crosses the
  // plot's top edge, where its label ends in ↑ and takes no leader.
  // Each [value, label] in referenceLines draws a horizontal line at that y.
  // A line's or ray's label sits in a LANE px lane right of the
  // plot, wrapped to its width, level with the line's last point or the ray's end
  // and joined to it by a leader, the labels spread apart in y by `apart`, so no
  // lane label lies over the data. A ray that runs right and ends, unclipped,
  // before the last x tick has its label at its end instead, inside the plot,
  // with no leader, where it fits. dots are {x, y, lo, hi, cls, hollow, dash, title,
  // click, kind, attrs, link, ring, ringLabel, endLabel}, drawn as the `mark` of shape `kind`,
  // else as a circle of radius `r`, with `attrs` set on the mark, a dashed
  // outline with `dash`, and circled by a ring, dashed for `mixed`, titled
  // `ringLabel`, when `ring` is set. `endLabel` uses the same lane as a line label,
  // with a leader from the mark's drawn position. `link` gives the attributes of an SVG anchor
  // around the mark and puts the click handler on the anchor. Charts that share one
  // x axis pass the widest of their margins as `left`, so their plots line up. With `thin`, only every
  // k-th x tick has its label, for the smallest k that leaves 6 px between the
  // widest label and the next.
  //
  // `slots`, {x, head, rows: [{name, c, kind, hollow, dash, value, note}]} per x value,
  // add the hover readout: a focusable band over the plot's full height per slot,
  // labelled `<head>: <value> <name> (<note>); ...`, that shows a crosshair and a
  // tooltip listing every row. The bands lie under the marks, so a click reaches
  // the mark, and the svg shows the readout of the band or mark under the pointer.
  // The tooltip goes into `host`, an element with `position: relative` that holds
  // the chart. With `lane`, the label lane right of the plot is kept even when
  // no line here ends in a label. With `above`, the line labels that `aboveLabels`
  // keeps sit above the plot instead, each over its line's last point, as a CDF's
  // top.
  function chart({
    x, y, lines = [], dots = [], bars = [], refs = [], referenceLines = [],
    xlabel, ylabel, w = 720, h: height = 220, minPlotHeight = 0, thin = false,
    left = margin(y, ylabel), slots = [], host, lane: keep = false,
    laneWidth = LANE, above = false,
  }) {
    const lane = keep || referenceLines.some(([, label]) => label)
      || refs.some((r) => r.label) || (!above && (
        lines.some((l) => l.label && l.pts.length > 1)
        || dots.some((d) => d.endLabel)));
    // The svg clips what crosses its edge, so without a lane the right margin
    // holds half the last x tick label, which is centred on the plot's right end.
    const last = x.ticks.length ? String(x.ticks[x.ticks.length - 1][1]).split("\n") : [];
    const half = last.length ? Math.max(...measure(last, 11).map((b) => b.width)) / 2 : 0;
    const W = w, L = left, R = lane ? laneWidth + 8 : Math.max(16, Math.ceil(half) + 2);
    const pos = (a, v, lo, hi, clamp = true) => {
      const t = a.log2 ? (Math.log2(v) - Math.log2(a.min)) / (Math.log2(a.max) - Math.log2(a.min))
        : a.log ? (Math.log10(v) - Math.log10(a.min)) / (Math.log10(a.max) - Math.log10(a.min))
        : (v - a.min) / (a.max - a.min || 1);
      return lo + (hi - lo) * (clamp ? Math.min(1, Math.max(0, t)) : t);
    };
    const px = (v) => pos(x, v, L, W - R);
    const ticks = !thin && x.short && x.short.length && spacing(x.ticks, px) > 1 ? x.ticks.map(([v], i) => [v, x.short[i]]) : x.ticks;
    const k = spacing(ticks, px);
    const [every, rows] = thin ? [k, 1] : x.short && x.short.length ? [1, k] : [1, 1];
    const deep = Math.max(1, ...ticks.map(([, text]) => String(text).split("\n").length));
    const titled = wrap(xlabel || "", W, Infinity, 12);
    const B = (rows * deep > 1 ? 41 + 13 * (rows * deep - 1) : 40) + 14 * Math.max(0, titled.length - 1);
    const atop = above ? aboveLabels(lines, px, L, W - R) : [];
    const T = atop.length ? 12 + LINE + 2 : 12;
    const plotFloor = minPlotHeight && ylabel
      ? Math.max(minPlotHeight, Math.ceil(measure([ylabel], 12)[0].width) + 2)
      : minPlotHeight;
    const h = Math.max(height, T + B + plotFloor);
    const svg = shape("svg", {
      viewBox: `0 0 ${W} ${h}`, width: W, height: h,
      role: slots.length ? "group" : "img",
      "aria-label": ylabel ? `${ylabel} by ${xlabel}` : xlabel,
    });
    const py = (v) => pos(y, v, h - B, T);
    const everyY = y.ticks.length > 1
      ? Math.ceil(labelStep(y.ticks.map(([, text]) => text))
        * (y.ticks.length - 1) / Math.max(1, h - B - T)) : 1;
    const middleY = Math.floor((y.ticks.length - 1) / 2);
    for (const [i, [v, text]] of y.ticks.entries()) {
      svg.append(shape("line", { class: "grid", x1: L, x2: W - R, y1: py(v), y2: py(v) }));
      if ((i - middleY) % everyY && everyY > 1) continue;
      const t = shape("text", { class: "ink3", x: L - 6, y: py(v) + 4, "text-anchor": "end", "font-size": 11 });
      t.textContent = text;
      svg.append(t);
    }
    // In Chrome an 11 px label's box runs from 10 px over its baseline to 3 px
    // under it, so a y tick label at the plot's bottom edge reaches 7 px below
    // it. The x tick baselines sit 18 px below the plot, so the two boxes keep
    // 1 px apart in the corner.
    for (const [i, [v, text]] of ticks.entries()) {
      if (i % every) continue;
      const t = shape("text", { class: "ink3", x: px(v), y: h - B + 18 + 13 * deep * (i % rows), "text-anchor": "middle", "font-size": 11 });
      const [first, ...more] = String(text).split("\n");
      t.textContent = first;
      for (const line of more) {
        const span = shape("tspan", { x: px(v), dy: 13 });
        span.textContent = line;
        t.append(span);
      }
      svg.append(t);
    }
    const label = (text, attrs) => {
      const t = shape("text", { class: "ink2", "font-size": 12, ...attrs });
      t.textContent = text;
      svg.append(t);
    };
    // Each line of the x title is centred under the plot, or nearer the middle of
    // the svg where that keeps it whole.
    const tw = measure(titled, 12).map((b) => b.width);
    titled.forEach((text, i) => label(text, {
      x: Math.min(Math.max((L + W - R) / 2, tw[i] / 2 + 2), W - tw[i] / 2 - 2), y: h - 6 - 14 * (titled.length - 1 - i), "text-anchor": "middle",
    }));
    if (ylabel) label(ylabel, { x: 12, y: T + 2, "dominant-baseline": "hanging", transform: `rotate(-90 12 ${T + 2})`, "text-anchor": "end" });
    const ends = [];
    for (const [value, label] of referenceLines) {
      const at = py(value);
      svg.append(shape("line", { class: "ref", x1: L, x2: W - R, y1: at, y2: at }));
      if (label) ends.push({ cls: "ink3", y: at + 4, text: label, from: null });
    }
    const rayLabelBoxes = [];
    // A ref is straight in data units, so it takes a point per pixel column
    // through the axes and bends on a log x axis over a linear y axis. The y axis
    // spans the data only and can end just under the largest value, so a ray's
    // first point is clamped into the plot, and the ray stops where it first
    // crosses the plot's top edge. Its label then ends in ↑ and takes no leader,
    // which would run along the top edge and across marks to the lane. A ray
    // that runs right and ends, unclipped, before the last x tick has its label at
    // its end, inside the plot, and no leader, which would run on across the later
    // marks in the ray's own stroke, as if the ideal went on flat. The label is
    // clamped inside the plot's left and top edges, so a label wider than the plot,
    // or one that would overlap such a label drawn before it, goes to the lane
    // instead, still with no leader, where `apart` spaces it and `wrap` wraps it.
    for (const r of refs) {
      if (r.curve?.length) {
        const points = r.curve.map(([a, b]) => [px(a), py(b)]);
        const [x1, y1] = points.at(-1);
        const attrs = { class: "ideal", "data-ref": r.label, "data-y0": r.y0, "data-y1": r.y1 };
        svg.append(points.length === 1
          ? shape("circle", { ...attrs, cx: x1, cy: y1, r: 3 })
          : shape("polyline", { ...attrs, points: points.map(([a, b]) => `${a},${b}`).join(" ") }));
        ends.push({ cls: "ink3", y: y1 + 4, text: r.label, from: [x1, y1] });
        continue;
      }
      const n = Math.max(1, Math.ceil(Math.abs(px(r.x1) - px(r.x0))));
      const dx = r.x1 - r.x0;
      const logX = (x.log2 || x.log) && dx !== 0;
      const points = [[px(r.x0), py(r.y0)]];
      let clipped = false;
      for (let i = 1; i <= n; i++) {
        const v = logX ? r.x0 * (r.x1 / r.x0) ** (i / n) : r.x0 + dx * i / n;
        const t = dx === 0 ? i / n : (v - r.x0) / dx;
        const sx = px(v), sy = pos(y, r.y0 + (r.y1 - r.y0) * t, h - B, T, false);
        if (sy < T) {
          const [prevX, prevY] = points[points.length - 1];
          points.push([prevX + ((prevY - T) / (prevY - sy)) * (sx - prevX), T]);
          clipped = true;
          break;
        }
        points.push([sx, sy]);
      }
      const [x1, y1] = points[points.length - 1];
      svg.append(shape("polyline", { class: "ideal", points: points.map(([a, b]) => `${a},${b}`).join(" ") }));
      if (!r.label) continue;
      const short = !clipped && r.x1 > r.x0 && x.ticks.length && r.x1 < x.ticks.at(-1)[0];
      if (short) {
        const width = measure([r.label], 11)[0].width;
        const labelX = Math.max(L + width, x1 - 4), labelY = Math.max(T + 10, y1 - 6);
        const box = { left: labelX - width, right: labelX, top: labelY - 10, bottom: labelY + 3 };
        if (box.right <= W - R && !rayLabelBoxes.some((b) => box.left < b.right && box.right > b.left
          && box.top < b.bottom && box.bottom > b.top)) {
          const t = shape("text", {
            class: "ink3 end", "text-anchor": "end", "font-size": 11,
            x: labelX, y: labelY,
          });
          t.textContent = r.label;
          svg.append(t);
          rayLabelBoxes.push(box);
          continue;
        }
      }
      ends.push({ cls: "ink3", y: y1 + 4, text: clipped ? `${r.label} ↑` : r.label, from: clipped || short ? null : [x1, y1] });
    }
    for (const b of bars) {
      svg.append(shape("rect", { class: b.cls, x: px(b.x0), width: Math.max(1, px(b.x1) - px(b.x0)), y: py(b.y), height: py(y.min) - py(b.y) }, b.title));
    }
    for (const l of lines) {
      if (l.pts.length > 1) {
        svg.append(shape("polyline", { class: `line ${l.cls}`, points: l.pts.map(([a, b]) => `${px(a)},${py(b)}`).join(" ") }));
        if (l.label && !above) {
          const [a, b] = l.pts[l.pts.length - 1];
          ends.push({ cls: "ink2", y: py(b) + 4, text: l.label, from: [px(a), py(b)] });
        }
      } else if (l.pts.length === 1) {
        svg.append(shape("circle", { class: `mark ${l.cls.replace("l", "s")}`, cx: px(l.pts[0][0]), cy: py(l.pts[0][1]), r: 4 }));
      }
    }
    for (const e of atop) {
      const t = shape("text", { class: "ink2", x: e.mid, y: T - 7, "text-anchor": "middle", "font-size": 11 });
      t.textContent = e.text;
      svg.append(t);
    }
    // Marks at one x whose centers lie within 9 px, such as two systems at 34
    // and 41 ms, step 11 px apart sideways in drawing order, so none hides another.
    const shift = dots.map(() => 0);
    const atX = new Map();
    dots.forEach((d, i) => atX.set(px(d.x), [...(atX.get(px(d.x)) || []), i]));
    for (const group of atX.values()) {
      let run = [];
      const flush = () => {
        run.sort((a, b) => a - b).forEach((i, j) => { shift[i] = (j - (run.length - 1) / 2) * 11; });
        run = [];
      };
      for (const i of group.slice().sort((a, b) => py(dots[a].y) - py(dots[b].y))) {
        if (run.length && py(dots[i].y) - Math.max(...run.map((k) => py(dots[k].y))) > 9) flush();
        run.push(i);
      }
      flush();
    }
    for (const [i, d] of dots.entries()) {
      if (!d.endLabel || above) continue;
      const cy = py(d.y);
      ends.push({ cls: "ink2", y: cy + 4, text: d.endLabel, from: [px(d.x) + shift[i], cy] });
    }
    const at = W - R + 8;
    // Labels that overflow the lane's height keep fewer of their last lines, which
    // hold what tells two lanes or two paths apart.
    let placed = [];
    for (const most of [MOST, 2, 1]) {
      placed = apart(
        ends.map((e) => ({ ...e, lines: wrap(e.text, laneWidth, most) })),
        T + END_TOP, h - B - END_BOTTOM,
      );
      if (!placed.length || placed[0].y >= T + END_TOP) break;
    }
    for (const e of placed) {
      if (e.from) svg.append(shape("line", { class: "leader", x1: e.from[0] + 6, y1: e.from[1], x2: at - 3, y2: e.y - 4 }));
      const t = shape("text", { class: `${e.cls} end`, x: at, y: e.y, "text-anchor": "start", "font-size": 11 });
      // A label cut to its last lines names the whole text as the tooltip of a group.
      const into = e.lines[0].startsWith("…") ? svg.appendChild(shape("g", {}, e.text)) : svg;
      const [first, ...more] = e.lines;
      t.textContent = first;
      for (const line of more) {
        const span = shape("tspan", { x: at, dy: LINE });
        span.textContent = line;
        t.append(span);
      }
      into.append(t);
    }
    const hot = slots.length ? hover(svg, slots, px, T, h - B, W - R - L, host) : null;
    // A repeat range may span another point's mark, so every range is drawn before
    // the first mark, and each mark stays the top element at its center.
    const drawn = dots.map((d, i) => {
      const cx = px(d.x) + shift[i];
      const decor = [];
      if (d.lo !== undefined && d.lo !== d.hi) {
        decor.push(shape("line", { class: "whisk", x1: cx, x2: cx, y1: py(d.lo), y2: py(d.hi) }));
        for (const v of [d.lo, d.hi]) decor.push(shape("line", { class: "whisk", x1: cx - 4, x2: cx + 4, y1: py(v), y2: py(v) }));
      }
      if (d.ring) decor.push(shape("circle", { cx, cy: py(d.y), r: 9, class: `ring ${d.ring}` }, d.ringLabel));
      const cls = (d.hollow ? `hollow ${d.cls.replace("s", "l")}` : `mark ${d.cls}`) + (d.dash ? " dash" : "");
      const dot = d.kind && d.kind !== "circle" ? mark(d.kind, cx, py(d.y), cls, d.title)
        : shape("circle", { cx, cy: py(d.y), r: d.r || 5, class: cls }, d.title);
      for (const [k, v] of Object.entries(d.attrs || {})) dot.setAttribute(k, v);
      if (hot) for (const el of [...decor, dot]) hot(el, d.x);
      const target = d.link ? shape("a", d.link) : dot;
      if (d.link) target.append(dot);
      if (d.click) { target.style.cursor = "pointer"; target.onclick = d.click; }
      return [decor, target];
    });
    for (const [decor] of drawn) svg.append(...decor);
    for (const [, target] of drawn) svg.append(target);
    return svg;
  }

  // The width of the label lane right of a plot, the line step of a wrapped label,
  // and the most lines one label takes where the lane's height holds them.
  const LANE = 80, LINE = 12, MOST = 4;
  const END_TOP = 8, END_BOTTOM = 4;
  const WRAP_PAD = 8;

  function wordWidths(text, size) {
    // A count per unit, such as `4/rank`, stays whole.
    const words = String(text).match(/\d+\/\S+|[^\s\-/:]+[-/:]*|\s+/g) || [""];
    return measure(words, size).map((box, i) => [words[i], box.width]);
  }

  // The lane width that keeps each label on one line at 11 px.
  function labelLaneWidth(texts) {
    const widths = texts.map((text) => wordWidths(text, 11).reduce((sum, [, width]) => sum + width, 0));
    return Math.ceil(Math.max(0, ...widths)) + WRAP_PAD;
  }

  const labelStep = (texts) => Math.max(LINE, ...measure(texts, 11).map((b) => Math.ceil(b.height) + 2));

  function labelLaneHeight(texts, width) {
    const labels = texts.filter(Boolean).map((text) => wrap(text, width, MOST));
    if (!labels.length) return 0;
    const extraLines = labels.reduce((sum, lines) => sum + lines.length - 1, 0);
    const gap = labelStep(labels.map(([first]) => first));
    return END_TOP + extraLines * LINE + (labels.length - 1) * gap + END_BOTTOM;
  }

  // The lines of `text` at font size `size`, each at most `width` px: broken after
  // spaces, hyphens, slashes, and colons, and inside a word wider than `width` less
  // 8 px, the room a trailing hyphen, slash, or colon may take. Past `most` lines
  // it keeps the last `most`, the end of a long path, the first led by `…` and cut
  // at its start to fit.
  function wrap(text, width, most, size = 11) {
    const fit = width - WRAP_PAD;
    const pieces = [];
    for (const [word, wordWidth] of wordWidths(text, size)) {
      if (wordWidth <= fit) {
        pieces.push([word, wordWidth]);
        continue;
      }
      const chars = [...word];
      let piece = "", wide = 0;
      measure(chars, size).forEach((b, j) => {
        if (piece && wide + b.width > fit) {
          pieces.push([piece, wide]);
          piece = "";
          wide = 0;
        }
        piece += chars[j];
        wide += b.width;
      });
      pieces.push([piece, wide]);
    }
    const lines = [];
    let line = "", wide = 0;
    for (const [word, size] of pieces) {
      if (line.trim() && wide + size > fit && /[^\s\-/:]/.test(word)) {
        lines.push(line.trim());
        line = "";
        wide = 0;
      }
      if (line || word.trim()) {
        line += word;
        wide += size;
      }
    }
    lines.push(line.trim());
    if (lines.length <= most) return lines;
    const kept = lines.slice(-most);
    let first = `…${kept[0]}`;
    while (measure([first], size)[0].width > width) first = `…${first.slice(2)}`;
    kept[0] = first;
    return kept;
  }

  // The line labels that `chart` draws above the plot with `above`, as {text, mid}:
  // each centred over its line's last point at px, kept between `left` and `right`.
  // A label is left out when it would come within 6 px of the label of a line that
  // reads differently, so it names no other line's end, or of an earlier line that
  // reads the same, which then stands for both.
  function aboveLabels(lines, px, left, right) {
    const labeled = lines.filter((l) => l.label && l.pts.length);
    const wide = measure(labeled.map((l) => l.label), 11).map((b) => b.width);
    const boxes = labeled.map((l, i) => {
      const mid = Math.min(Math.max(px(l.pts[l.pts.length - 1][0]), left + wide[i] / 2), right - wide[i] / 2);
      return { text: l.label, mid, lo: mid - wide[i] / 2, hi: mid + wide[i] / 2 };
    });
    return boxes.filter((e, i) => boxes.every((o, j) => j === i || o.hi + 6 <= e.lo || e.hi + 6 <= o.lo || (o.text === e.text && j > i)));
  }

  // Lane labels {y, lines}, each `lines` a list of texts drawn LINE px apart from
  // baseline y, with baselines moved apart so that each label's first baseline sits
  // one measured text height plus 2 px below the last line of the label above it,
  // and kept between baselines `top` and `bottom` while they fit.
  function apart(ends, top, bottom) {
    const tall = labelStep(ends.map((e) => e.lines[0]));
    const items = ends.map((e) => ({ ...e, deep: (e.lines.length - 1) * LINE })).sort((a, b) => a.y - b.y);
    items.forEach((e, i) => {
      e.y = Math.max(e.y, top);
      if (i) e.y = Math.max(e.y, items[i - 1].y + items[i - 1].deep + tall);
    });
    for (let i = items.length - 1; i >= 0; i--) {
      const e = items[i];
      e.y = Math.min(e.y, bottom - e.deep);
      if (i < items.length - 1) e.y = Math.min(e.y, items[i + 1].y - e.deep - tall);
    }
    return items;
  }

  // A row's text, value first, as the band's label and the tooltip both read it.
  const rowText = (r) => `${r.value} ${r.name}${r.note ? ` (${r.note})` : ""}`;

  // The bands, crosshair, and tooltip of `chart`'s `slots`, over the plot from y
  // `top` to `bottom`, `plot` wide, appended to `svg` before its marks. It returns
  // `bind(el, x)`, which makes the svg's pointer handler show the readout of the
  // slot at x while the pointer is over the mark element `el`.
  function hover(svg, slots, px, top, bottom, plot, host) {
    const xs = slots.map((s) => px(s.x));
    const gaps = xs.slice(1).map((v, i) => Math.abs(v - xs[i]));
    const wide = Math.max(24, gaps.length ? Math.min(...gaps) : plot);
    const cross = shape("line", { class: "cross", y1: top, y2: bottom, visibility: "hidden" });
    const tip = document.createElement("div");
    tip.setAttribute("class", "tip");
    tip.setAttribute("role", "tooltip");
    tip.hidden = true;
    const span = (cls, text) => Object.assign(document.createElement("span"), { className: cls, textContent: text });
    const show = (s, band) => {
      cross.setAttribute("x1", px(s.x));
      cross.setAttribute("x2", px(s.x));
      cross.setAttribute("visibility", "visible");
      const rows = s.rows.map((r) => {
        const row = document.createElement("div");
        const key = shape("svg", { width: 24, height: 12, viewBox: "0 0 24 12" });
        key.append(shape("line", { class: `line l${r.c}`, x1: 0, x2: 24, y1: 6, y2: 6 }));
        key.append(mark(r.kind, 12, 6, (r.hollow ? `hollow l${r.c}` : `mark s${r.c}`) + (r.dash ? " dash" : "")));
        row.append(key, span("v", r.value), " ", span("n", r.name));
        if (r.note) row.append(span("c", ` (${r.note})`));
        return row;
      });
      tip.replaceChildren(span("h", s.head), ...rows);
      tip.hidden = false;
      // The tip sits right of the crosshair, or left of it when it would leave host.
      // When it fits in host on neither side, it takes the side that stays on the
      // screen, over the next chart, so it leaves the marks at its x in view.
      const box = host.getBoundingClientRect(), at = band.getBoundingClientRect();
      const mid = (at.left + at.right) / 2 - box.left, tipW = tip.offsetWidth;
      const right = mid + 12, left = mid - 12 - tipW;
      const screen = document.documentElement.clientWidth - box.left;
      const x = right + tipW <= box.width ? right : left >= 0 ? left : right + tipW <= screen ? right : left;
      tip.style.left = `${x}px`;
      tip.style.top = `${at.top - box.top}px`;
    };
    const hide = () => {
      cross.setAttribute("visibility", "hidden");
      tip.hidden = true;
    };
    svg.append(cross);
    const slotOf = new Map(), bandOf = new Map(), atX = new Map(slots.map((s) => [s.x, s]));
    for (const s of slots) {
      const band = shape("rect", {
        class: "hit", x: px(s.x) - wide / 2, y: top, width: wide, height: bottom - top, fill: "transparent",
        tabindex: 0, "aria-label": `${s.head}: ${s.rows.map(rowText).join("; ")}`,
      });
      band.onfocus = () => show(s, band);
      band.onblur = hide;
      slotOf.set(band, s);
      bandOf.set(s, band);
      svg.append(band);
    }
    // One handler on the svg reads the band or mark under the pointer, so the marks
    // above the bands keep their own clicks and still show their slot's readout.
    svg.onpointerover = (e) => {
      const s = slotOf.get(e.target);
      if (s) show(s, bandOf.get(s));
      else hide();
    };
    svg.onpointerleave = hide;
    host.append(tip);
    return (el, x) => {
      if (atX.has(x)) slotOf.set(el, atX.get(x));
    };
  }

  // The k of `thin`: the widest line of any tick label, plus 6 px, over the
  // smallest step between two adjacent ticks, the room each label has.
  function spacing(ticks, px) {
    if (ticks.length < 2) return 1;
    const wide = Math.max(...measure(ticks.flatMap(([, text]) => String(text).split("\n")), 11).map((b) => b.width));
    const step = Math.min(...ticks.slice(1).map(([v], i) => Math.abs(px(v) - px(ticks[i][0]))));
    return Math.max(1, Math.ceil((wide + 6) / step));
  }

  // A log2 axis with `ticks`, [value, text] pairs in ascending order, padded on each
  // side by half the smallest log2 step between two ticks, or by half a doubling
  // for one tick.
  function log2Axis(ticks) {
    const lv = ticks.map(([v]) => Math.log2(v));
    const steps = lv.slice(1).map((v, i) => v - lv[i]);
    const half = (steps.length ? Math.min(...steps) : 1) / 2;
    return { min: 2 ** (lv[0] - half), max: 2 ** (lv[lv.length - 1] + half), log2: true, ticks };
  }

  // A ratio axis with the same number of doublings on each side of 1.
  // A zero rate needs a linear axis because log2(0) is undefined.
  function ratioAxis(values) {
    if (values.includes(0)) return axis([1, ...values], fmtRatio);
    const k = Math.ceil(values.reduce((top, v) => Math.max(top, Math.abs(Math.log2(v))), 1));
    const ticks = Array.from({ length: 2 * k + 1 }, (_, i) => {
      const v = 2 ** (i - k);
      return [v, fmtRatio(v)];
    });
    return { min: 2 ** -k, max: 2 ** k, log2: true, ticks };
  }

  // Linear ticks from 0, or from below it to take a negative value, or powers of ten
  // on a log axis. With `whole`, linear ticks step by whole numbers, as counts do. A
  // zero tick reads `0`, since a `0 ns` or `0 B/s` tick beside `2 s` or `1 GB/s` ticks
  // names the wrong unit.
  function axis(values, fmt, log = false, whole = false) {
    const pos = values.filter((v) => v > 0);
    if (log && pos.length) {
      const min = 10 ** Math.floor(Math.log10(Math.min(...pos)));
      const max = 10 ** Math.ceil(Math.log10(Math.max(...pos)));
      const ticks = [];
      for (let v = min; v <= max * 1.0001; v *= 10) ticks.push([v, fmt(v)]);
      return { min, max: max > min ? max : min * 10, ticks, log };
    }
    const low = Math.min(...values, 0);
    const top = Math.max(...values, 0) || (low < 0 ? 0 : 1);
    const step = Math.max(whole ? 1 : 0, 10 ** Math.floor(Math.log10((top - low) / 4)));
    const nice = [1, 2, 5, 10].map((m) => m * step).find((s) => (top - low) / s <= 5);
    const ticks = [];
    for (let i = Math.floor(low / nice); i * nice <= top + nice * 0.999; i++) ticks.push([i * nice, i === 0 ? "0" : fmt(i * nice)]);
    return { min: ticks[0][0], max: ticks[ticks.length - 1][0], ticks };
  }

  const SHAPES = ["circle", "square", "triangle", "diamond"];
  const SPARE_SHAPES = ["triangle-down", "plus", "cross", "triangle-right"];

  // The corners of each shape drawn as a polygon, in px from the mark's center.
  const POLYGONS = {
    triangle: [[0, -6], [6, 5], [-6, 5]],
    diamond: [[0, -6], [6, 0], [0, 6], [-6, 0]],
    "triangle-down": [[0, 6], [6, -5], [-6, -5]],
    plus: [[-2, -6], [2, -6], [2, -2], [6, -2], [6, 2], [2, 2], [2, 6], [-2, 6], [-2, 2], [-6, 2], [-6, -2], [-2, -2]],
    cross: [[0, -3], [3, -6], [6, -3], [3, 0], [6, 3], [3, 6], [0, 3], [-3, 6], [-6, 3], [-3, 0], [-6, -3], [-3, -6]],
    "triangle-right": [[6, 0], [-5, 6], [-5, -6]],
  };

  function mark(kind, x, y, cls, title) {
    const r = 5;
    if (kind === "circle") return shape("circle", { cx: x, cy: y, r, class: cls }, title);
    if (kind === "square") return shape("rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, class: cls }, title);
    return shape("polygon", { points: POLYGONS[kind].map(([a, b]) => `${x + a},${y + b}`).join(" "), class: cls }, title);
  }

  // A chart draws at most MAX_LINES lines, and a note under it counts the others.
  // Lines take the three colors in turn and move to the next shape after each three,
  // so no two of the first twelve lines share a color and a shape.
  const MAX_LINES = 8;
  const lineStyle = (g) => ({ c: ["1", "2", "3"][g % 3], kind: SHAPES[Math.floor(g / 3) % SHAPES.length] });
  const swatch = (c, kind) => {
    const svg = shape("svg", { width: 14, height: 14, viewBox: "0 0 14 14" });
    svg.append(mark(kind, 7, 7, `mark s${c}`));
    return svg;
  };
  // The thin bar of a ladder row and the segment of a pair's dumbbell.
  const segment = (x0, x1, y, cls) => shape("line", { class: cls, x1: x0, x2: x1, y1: y, y2: y });
  // A mark is solid only when this many repeats hold its metric, as
  // summary.SOLID_REPEATS rules for a point.
  const SOLID_REPEATS = 3;

  const el = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = String(text);
    if (cls) e.setAttribute("class", cls);
    return e;
  };
  // The numbers table of a figure: `heads`, then one row per drawn point, each
  // cell right-aligned when it reads as a number, and a head right-aligned when
  // every cell under it is. The caller builds `rows` from the arrays its figure
  // draws, so the table and the figure show the same values.
  function numbersTable(heads, rows) {
    const isNum = (v) => /^[\d.,–-]/.test(String(v));
    const table = el("table", undefined, "nums");
    // A `note` column holds a sentence, so it takes rows of its own (`appendRows`).
    const note = heads.indexOf("note");
    const head = el("tr");
    heads.forEach((h, i) => i !== note && head.append(el("th", h, rows.length && rows.every((r) => isNum(r[i])) ? "num" : undefined)));
    table.append(head);
    const trs = rows.map((r) => {
      const tr = el("tr");
      r.forEach((v, i) => i !== note && tr.append(el("td", v, isNum(v) ? "num" : undefined)));
      return tr;
    });
    appendRows(table, trs, rows.map((r) => r[note]), heads.length - 1);
    return table;
  }

  const RANK_OMISSION = {
    synchronized: "Ranks finish each op together.",
    node_credited: "File bytes count once per node.",
    lockstep: "Node and rank rates are unavailable, since working ranks share the lockstep round rate.",
  };

  const FIO_SLOW_OPS = "fio timed this phase, so its record holds no slow ops";

  // The rate profiles, slowest entries, and counts of one measured repeat.
  // Other placements add gray profiles with the same axes as the picked repeat.
  function stragglers(view, { slot, width, context = [], label = "", links = {}, idleWords = "did no op", idleNote = "", median = "median rate", opNoun = "ops", worst = null }) {
    const box = el("div");
    const plots = el("div", undefined, "stragglers-plots");
    const w = Math.min(400, Math.max(210, Math.floor((width - 12) / 2)));
    const x = { min: 0, max: 1, ticks: [[0, "0%"], [0.5, "50%"], [1, "100%"]] };
    const picked = { label, node_profile: view.node_profile, rank_profile: view.rank_profile };
    const profiles = [...context, picked];
    const overlaid = context.some((p) => p.node_profile.length || p.rank_profile.length);
    const plot = (name, empty, referenceLines) => {
      const panel = el("div");
      const title = name === "node" ? "Nodes" : (view.idle_ranks ? "Working ranks" : "Ranks");
      panel.append(el("h6", title, "stragglers-heading"));
      const field = `${name}_profile`;
      const drawn = profiles.filter((p) => p[field].length);
      if (drawn.length) {
        const lines = drawn.map((p) => ({
          cls: p === picked ? `l${slot}` : "lmuted", label: overlaid ? p.label : "",
          pts: p[field].map((v, i, values) => [i / (values.length - 1), v]),
        }));
        const labels = [...referenceLines.map(([, text]) => text), ...lines.map((l) => l.label).filter(Boolean)];
        const laneWidth = labelLaneWidth(labels);
        // The lane's first baseline sits at 20 px and its last 44 px above the bottom.
        const h = Math.max(204, 64 + (labels.length - 1) * labelStep(labels));
        const svg = chart({
          x, y: ratioAxis(drawn.flatMap((p) => p[field])), w, h, laneWidth, referenceLines, lines,
          xlabel: `${name}s, slowest to fastest`, ylabel: `${name} rate ÷ median ${name}`,
        });
        svg.setAttribute("class", "stragglers-plot");
        panel.append(svg);
      }
      if (!picked[field].length) panel.append(el("p", empty, "note"));
      const link = links[name];
      if (link) {
        const a = el("a", link.text);
        a.setAttribute("href", link.href);
        panel.append(a);
      }
      return panel;
    };
    const credited = view.ranks_omitted === "node_credited";
    const lockstep = view.ranks_omitted === "lockstep";
    if (!lockstep) {
      const node = plot("node",
        view.nodes === 1 ? "One node." : view.slowest_nodes.length < 2
          ? "Fewer than 2 nodes with working ranks." : "The median node rate is unavailable.",
        [[1, "median node"], [view.slow_node_ratio, "slow-node test"]]);
      node.append(el("p", credited
        ? "Each node's rate is its credited file bytes over its longest working rank's time under this job's load. A node sweep tests node health."
        : "Each node's rate is per working rank under this job's load. A node sweep tests node health.", "note"));
      plots.append(node);
    }
    if (view.ranks_omitted !== null) plots.append(el("p", RANK_OMISSION[view.ranks_omitted], "note"));
    else plots.append(plot("rank",
      view.ranks - view.idle_ranks < 2 ? "Fewer than 2 working ranks." : "The median working rank rate is zero.",
      [[1, "median rank"]]));
    box.append(plots);
    if (label && overlaid) {
      const same = context.every((r) => r.median === median);
      const repeats = same
        ? `Each line is the repeat that supplied its cell's ${median}.`
        : `Each line uses the median named for its placement (${[{ label, median }, ...context].map((r) => `${r.label} ${r.median}`).join(", ")}).`;
      box.append(el("p", `${label} in color, each other placement gray. ${repeats}`, "note"));
    }

    const rate = view.unit === "B/s" ? fmtBps : (v) => `${sig(v)} ${view.unit}`;
    const ratio = (v) => v === null ? "—" : fmtRatio(v);
    const tables = el("div", undefined, "stragglers-tables");
    const panel = (title, ...body) => {
      const div = el("div", undefined, "scroll");
      div.append(el("h6", title, "stragglers-heading"), ...body);
      tables.append(div);
    };
    const table = (title, heads, rows, ...after) =>
      panel(title, numbersTable(heads, rows), ...after);
    if (!lockstep) table("Slowest nodes", ["node", credited ? "node rate" : "rate per working rank", "× median node"],
      view.slowest_nodes.map(([label, value, vsMedian]) => [label, rate(value), ratio(vsMedian)]));
    if (view.ranks_omitted === null) {
      table(view.idle_ranks ? "Slowest working ranks" : "Slowest ranks",
        ["rank", "node", "rate", "× median rank", opNoun, "time"],
        view.slowest_ranks.map(([rank, label, value, vsMedian, ops, ns]) => [countNumber(rank), label, rate(value), ratio(vsMedian), countNumber(ops), fmtNs(ns)]));
      if (!idleNote && view.first_idle_ranks.length) {
        const rows = view.first_idle_ranks.map(([rank, label, ns]) => [countNumber(rank), label, fmtNs(ns)]);
        const more = view.idle_ranks - rows.length;
        const after = more > 0 ? [el("p", `${countNumber(more)} more; csv/ranks.csv lists every rank`, "note")] : [];
        table(`Ranks that ${idleWords}`, ["rank", "node", "time"], rows, ...after);
      }
    }
    if (view.slowest_ops === null) {
      panel("Slowest recorded ops", el("p", `${FIO_SLOW_OPS}.`, "note"));
    } else {
      const after = view.left_out ? [el("p", `${view.left_out}.`, "note")] : [];
      if (worst) {
        const line = el("p", `worst observed across repeats: ${fmtNs(worst.ns)} in `, "note");
        const repeat = `repeat ${worst.repeat}`;
        if (worst.href) {
          const a = el("a", repeat);
          a.setAttribute("href", worst.href);
          line.append(a);
        } else line.append(repeat);
        after.push(line);
      }
      if (!view.slowest_ops.length && after.length) {
        panel("Slowest recorded ops", ...after);
      } else {
        table("Slowest recorded ops", ["rank", "node", "latency", "errno"],
          view.slowest_ops.map(([rank, label, ns, errno]) => [countNumber(rank), label ?? "", fmtNs(ns), errno ?? ""]), ...after);
      }
    }
    box.append(tables);

    const counts = [countText(view.nodes, "node"), countText(view.ranks, "rank")];
    if (!lockstep) counts.push(`${countText(view.slow_nodes, "node")} under ${fmtRatio(view.slow_node_ratio)} the median node`);
    const idleSuffix = idleNote ? ` (${idleNote})` : "";
    if (view.idle_ranks) counts.push(`${countText(view.idle_ranks, "rank")} ${idleWords}${idleSuffix}`);
    if (view.idle_nodes) counts.push(`${countText(view.idle_nodes, "node")} ${idleWords}${idleSuffix}`);
    counts.push(`ranks started within ${fmtNs(view.start_spread_ns)}`);
    if (view.exhausted_ranks !== null) counts.push(`${countText(view.exhausted_ranks, "rank")} ran out of work before the stonewall`);
    counts.push(`straggler_ratio ${sig(view.straggler_ratio)} (${view.straggler_ratio_basis} ratio)`);
    box.append(el("p", counts.join(" · "), "note"));
    return box;
  }
  // Appends rows `trs` to `table`, row k with note `notes[k]`. Each run of rows
  // that share a note shows it once, under its last row, in a row whose one cell
  // spans the table's `span` columns and wraps. Each row can also have its own
  // `rowNotes`, which stay under that row. A note of {text, href} is a link.
  function appendRows(table, trs, notes, span, rowNotes = []) {
    trs.forEach((tr, k) => {
      table.append(tr);
      const shared = notes[k] && notes[k] !== notes[k + 1] ? [notes[k]] : [];
      for (const note of [...shared, ...(rowNotes[k] || [])]) {
        const row = document.createElement("tr");
        row.setAttribute("class", "rownote");
        const td = document.createElement("td");
        td.setAttribute("class", "wrap");
        td.setAttribute("colspan", span);
        if (typeof note === "string") {
          td.textContent = note;
        } else {
          const link = el("a", note.text);
          link.setAttribute("href", note.href);
          td.append(link);
        }
        row.append(td);
        table.append(row);
      }
    });
  }
  // The Numbers disclosure under a figure that draws data, closed until clicked,
  // its toggle reading `title`.
  function numbersTwin(heads, rows, title = "Numbers") {
    const box = document.createElement("details");
    box.setAttribute("class", "twin");
    const summary = document.createElement("summary");
    summary.textContent = title;
    box.append(summary, numbersTable(heads, rows));
    return box;
  }

  // The y axis of a latency CDF: the share of ops at or below each latency.
  const SHARES = { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1].map((v) => [v, `${v * 100}%`]) };
  // The Numbers rows of the CDF `cdf` of line `name`, one per step.
  const cdfSteps = (name, cdf, openFloor = null) => {
    const n = cdf[cdf.length - 1][1];
    return cdf.map(([top, seen], i) => [
      name,
      openFloor !== null && i === cdf.length - 1
        ? `above ${fmtNs(openFloor)}` : fmtNs(top),
      seen.toLocaleString("en-US"), `${sig((seen / n) * 100)}%`,
    ]);
  };
  // The quantile table under a CDF chart, one row per line with its open floor:
  // its legend key, its name under the head `head`, its ops, and each PCTS quantile.
  function quantileTable(head, lines) {
    const t = el("table");
    const tr = el("tr");
    const bound = lines.some(([, , , , floor]) => floor != null) ? "" : " at most";
    for (const h of ["", head, "Ops", ...PCTS.map(([k]) => k + bound)]) {
      tr.append(el("th", h));
    }
    t.append(tr);
    for (const [c, kind, name, cdf, openFloor] of lines) {
      const row = el("tr");
      const key = el("td");
      key.append(swatch(c, kind));
      row.append(key, el("td", name), el("td", cdf[cdf.length - 1][1].toLocaleString("en-US"), "num"));
      for (const [, num, den] of PCTS) {
        row.append(el("td", quantileText(cdf, num, den, openFloor), "num"));
      }
      t.append(row);
    }
    return t;
  }

  return {
    sig, fmtNs, fmtLatency, fmtBytes, fmtBps, fmtRatio, leadGroups, shadeSteps, rowView,
    atLevel, PCTS, quantile, quantileText, cdfLine, openMark,
    labelLaneWidth, labelLaneHeight, placeTick,
    margin, chart, axis, log2Axis, ratioAxis, SHAPES, SPARE_SHAPES, mark,
    MAX_LINES, lineStyle, swatch, SOLID_REPEATS, shape, segment, LANE, numbersTable, appendRows, numbersTwin,
    SHARES, cdfSteps, quantileTable, stragglers, FIO_SLOW_OPS, countText, countNumber, countWords,
  };
})();
