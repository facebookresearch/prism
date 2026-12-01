// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Map style ("Where things are"): an annotated system map, one animated SVG per
// benchmark.
//
//   node docs/benchmarks/figures/map/build.mjs <name>...
//
// Reads spec/<name>.json and writes <name>.svg and <name>.labels.json next to this
// script. A spec holds the who block, the node cards and the callers on them, the
// mount, the storage tree, and an ordered list of steps; each step has a phase,
// whether the code's op span is running, a caption, and labeled syscall packets from
// a caller to tree rows. A text may carry its sources in `cite` (see ../lib.mjs).
// The build fails on a source that does not resolve and lists every label, with its
// sources, in <name>.labels.json.
//
// Output: plain SVG, CSS @keyframes only, no script, no external resource. The base
// (non-animated) style of every element is the last step, so prefers-reduced-motion
// shows the final annotated frame.

import { caller, callerBlock, esc, finish, makeChecker, parseArgs, readSpec, readWho, SANS, textWidth, whoStrip } from "../lib.mjs";

const W = 1120;
// Main map top and bottom. They move down by CAP_LINE when a step's heading needs a
// second line, and stay here otherwise.
const Y0_BASE = 176;
const Y1_BASE = 772;
const CAP_LINE = 22;
const COL = { node: [16, 256], mount: [256, 456], store: [456, 800], steps: [812, 1104] };
const C = {
  card: "#fbfaf7", border: "#c8ccd2", ink: "#1f2328", grey: "#3d444d", faint: "#8c959f",
  blue: "#1f6feb", green: "#1a7f37", red: "#cf222e", hi: "#ffe27a", hiFaint: "#e2e8f2",
  mount: "#eef4fb", follow: "#fff4c2", followEdge: "#b58500",
};
const MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'Liberation Mono',monospace";
const EPS = 0.12; // seconds of fade at each visibility edge

function wrap(text, max) {
  const out = [];
  let line = "";
  for (const word of String(text).split(/\s+/)) {
    if (line && (line + " " + word).length > max) {
      out.push(line);
      line = word;
    } else line = line ? line + " " + word : word;
  }
  if (line) out.push(line);
  return out;
}

export function build(spec, checker, whoInfo) {
  const steps = spec.steps;
  const phaseOf = Object.fromEntries(spec.phases.map((p) => [p.id, p]));
  // Step headings: "Step k of n, <phase>[, part]: <list>", with the timed status
  // right-aligned on the same line. A heading that would run into the status wraps
  // to a second line, and then every caption moves down one line.
  const statusOf = (s) => (s.timed ? "TIMED (op span running)" : s.window ? "untimed (between op spans, phase window open)" : "untimed");
  const headOf = (s, k) => `Step ${k} of ${steps.length}, ${phaseOf[s.phase].short ?? phaseOf[s.phase].label}${s.part ? `, ${s.part}` : ""}: ${s.list}`;
  const boldW = (str, size) => textWidth(str, size) * 1.08;
  const headLines = steps.map((s, i) => {
    const head = headOf(s, i + 1);
    const room = W - 64 - boldW(statusOf(s), 17) - 16;
    if (boldW(head, 19) <= room) return [head];
    const words = head.split(" ");
    let first = "";
    while (words.length && boldW(first ? `${first} ${words[0]}` : words[0], 19) <= room) first = first ? `${first} ${words.shift()}` : words.shift();
    const rest = words.join(" ");
    if (boldW(rest, 19) > W - 64) checker.problems.push(`step ${i + 1}: heading "${head.slice(0, 50)}..." needs more than 2 lines; shorten its list or part`);
    return [first, rest];
  });
  const capExtra = headLines.some((l) => l.length > 1) ? CAP_LINE : 0;
  const Y0 = Y0_BASE + capExtra;
  const Y1 = Y1_BASE + capExtra;
  let H = Y1 + 80 + 48 + spec.metrics.reduce((n, m) => n + wrap(m.text, 124).length, 0) * 20 + 6;
  const labels = [];
  const css = [];
  let kf = 0;
  // Absolute times of each step.
  let t = 0;
  for (const s of steps) {
    s.t0 = t;
    t += s.dur;
    s.t1 = t;
  }
  const T = t;
  if (T < 20 || T > 40) throw new Error(`${spec.name}: loop ${T}s is outside 20-40 s`);
  const final = steps[steps.length - 1];
  const tf = (final.t0 + final.t1) / 2;
  const pct = (x) => `${((100 * Math.min(Math.max(x, 0), T)) / T).toFixed(3)}%`;

  const label = (text, cite, where) => labels.push({ text, where, sources: checker.check(cite, `${where} "${String(text).slice(0, 40)}"`) });

  // Visibility animation over [a, b) intervals; returns class + base style.
  function vis(intervals, extra = "") {
    const iv = intervals.filter(([a, b]) => b > a).sort((p, q) => p[0] - q[0]);
    const base = iv.some(([a, b]) => tf >= a && tf < b) ? 1 : 0;
    const pts = [];
    const on = (x) => iv.some(([a, b]) => x >= a && x < b);
    pts.push([0, on(0) ? 1 : 0]);
    for (const [a, b] of iv) {
      if (a > 0) pts.push([a, 0], [Math.min(a + EPS, b), 1]);
      if (b < T) pts.push([Math.max(b - EPS, a), 1], [b, 0]);
    }
    pts.push([T, on(T - 1e-6) ? 1 : 0]);
    const name = `k${++kf}`;
    css.push(`@keyframes ${name}{${pts.map(([x, v]) => `${pct(x)}{opacity:${v}}`).join("")}}`);
    css.push(`.${name}{animation-name:${name}}`);
    return `class="a ${name}${extra ? " " + extra : ""}" style="opacity:${base}"`;
  }
  const stepIv = (pred) => steps.filter(pred).map((s) => [s.t0, s.t1]);

  const out = [];
  const text = (x, y, str, { size = 16, weight = 400, fill = C.ink, font = SANS, anchor = "start", italic = false, attrs = "" } = {}) =>
    `<text x="${x}" y="${y}" font-family="${font}" font-size="${size}" font-weight="${weight}" fill="${fill}"${anchor !== "start" ? ` text-anchor="${anchor}"` : ""}${italic ? ' font-style="italic"' : ""} ${attrs}>${esc(str)}</text>`;

  // Card and title.
  out.push(`<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="14" fill="${C.card}" stroke="${C.border}" stroke-width="2"/>`);
  out.push(text(24, 38, spec.title.text, { size: 23, weight: 700 }));
  label(spec.title.text, spec.title.cite, "title");
  out.push(text(W - 24, 38, `animation ${T} s · defaults`, { size: 16, fill: C.grey, anchor: "end" }));
  label(`animation ${T} s · defaults`, null, "title");

  // Who calls: the strip under the title. Everything below it moves down by its height.
  const strip = whoStrip(whoInfo, { x: 16, y: 52, w: W - 32, size: 16, ink: C.ink, soft: C.grey, label });
  out.push(strip.svg);
  const SHIFT = strip.h + 8;
  out.push(`<g transform="translate(0,${SHIFT})">`);

  // Caption box: phase, step, timed status, explanation.
  out.push(`<rect x="16" y="54" width="${W - 32}" height="${110 + capExtra}" rx="10" fill="#ffffff" stroke="${C.border}"/>`);
  for (const s of steps) {
    // Number captions like the Steps list, so the figure has one numbering.
    const k = steps.indexOf(s) + 1;
    const status = statusOf(s);
    const head = headOf(s, k);
    const g = [];
    headLines[k - 1].forEach((ln, i) => g.push(text(32, 84 + i * CAP_LINE, ln, { size: 19, weight: 700 })));
    g.push(text(W - 32, 84, status, { size: 17, weight: 700, fill: s.timed ? C.red : C.grey, anchor: "end" }));
    wrap(s.caption, 124).slice(0, 3).forEach((ln, i) => g.push(text(32, 110 + capExtra + i * 22, ln, { size: 16 })));
    if (wrap(s.caption, 124).length > 3) throw new Error(`${spec.name}: caption too long: ${s.caption}`);
    out.push(`<g ${vis([[s.t0, s.t1]])}>${g.join("")}</g>`);
    label(head, s.cite, `caption step ${steps.indexOf(s) + 1}`);
    label(status, s.cite, `caption step ${steps.indexOf(s) + 1}`);
    label(s.caption, s.cite, `caption step ${steps.indexOf(s) + 1}`);
  }

  // Nodes column: one card per node, each caller on it with its kind glyph, name,
  // kind, and node, and the stopwatch under the caller whose span the figure times.
  const anchors = {};
  let y = Y0;
  let watch = null;
  for (const node of spec.nodes) {
    const top = y;
    const parts = [];
    y += 28;
    parts.push(text(28, top + 21, `node ${node.node}`, { size: 16, weight: 700 }));
    label(`node ${node.node}`, spec.who.job_src, "node");
    if (node.note) {
      parts.push(text(244, top + 21, node.note.text, { size: 16, fill: C.grey, anchor: "end" }));
      label(node.note.text, node.note.src, "node note");
    }
    for (const a of node.callers) {
      const c = caller(whoInfo, a.caller, checker, `node ${node.node}`);
      if (c.node !== node.node) checker.problems.push(`node ${node.node}: caller ${a.caller} is on node ${c.node}`);
      const extra = a.note ? [a.note.text] : [];
      const blk = callerBlock(c, { x: 38, y: y + 10, w: 198, size: 16, ink: C.ink, soft: C.grey, extra });
      const h = blk.h + 14;
      const fill = a.stopwatch ? C.follow : "#f3f4f6";
      const edge = a.stopwatch ? C.followEdge : C.border;
      parts.push(`<g opacity="${a.stopwatch ? 1 : 0.72}"><rect x="28" y="${y}" width="216" height="${h}" rx="8" fill="${fill}" stroke="${edge}" stroke-width="${a.stopwatch ? 2.5 : 1.2}"/>${blk.svg}</g>`);
      label(c.full, c.src, "caller");
      if (a.note) label(a.note.text, a.note.src, "caller note");
      if (a.stopwatch) {
        // Red frame while the op span runs.
        parts.push(`<rect x="24" y="${y - 4}" width="224" height="${h + 8}" rx="10" fill="none" stroke="${C.red}" stroke-width="3" ${vis(stepIv((s) => s.timed))}/>`);
      }
      anchors[a.caller] = { x: 256, y: y + h / 2, followed: !!a.stopwatch };
      parts.push(`<line x1="244" y1="${y + h / 2}" x2="256" y2="${y + h / 2}" stroke="${C.border}" stroke-width="2"/>`);
      y += h + 8;
      if (a.stopwatch) {
        watch = { top: y };
        y += 176;
      }
    }
    y += 6;
    out.push(`<rect x="16" y="${top}" width="240" height="${y - top}" rx="10" fill="#ffffff" stroke="${C.border}"/>`);
    out.push(parts.join(""));
    y += 14;
  }
  if (spec.nodesNote) {
    for (const [i, ln] of wrap(spec.nodesNote.text, 27).entries()) out.push(text(24, y + 16 + i * 20, ln, { size: 16, fill: C.grey }));
    label(spec.nodesNote.text, spec.nodesNote.cite, "node column note");
    y += wrap(spec.nodesNote.text, 27).length * 20 + 16;
  }
  if (y > Y1 + 8) checker.problems.push(`node column overflows the map (${y} > ${Y1 + 8}); shorten the notes or draw fewer callers`);
  if (!watch) checker.problems.push("no caller has stopwatch: true");

  // Stopwatch: hand turns only while an op span runs.
  {
    const cx = 64;
    const cy = (watch?.top ?? Y0) + 36;
    const pts = [[0, 0]];
    let ang = 0;
    for (const s of steps) {
      pts.push([s.t0, ang]);
      if (s.timed) ang += 120 * s.dur;
      pts.push([s.t1, ang]);
    }
    const name = `k${++kf}`;
    css.push(`@keyframes ${name}{${pts.map(([x, v]) => `${pct(x)}{transform:rotate(${v.toFixed(1)}deg)}`).join("")}}`);
    css.push(`.${name}{animation-name:${name}}`);
    out.push(`<circle cx="${cx}" cy="${cy}" r="28" fill="#ffffff" stroke="${C.ink}" stroke-width="2.5"/>`);
    out.push(`<rect x="${cx - 5}" y="${cy - 37}" width="10" height="7" fill="${C.ink}"/>`);
    for (let i = 0; i < 12; i++) {
      const r1 = i % 3 === 0 ? 20 : 23;
      const th = (i * Math.PI) / 6;
      out.push(`<line x1="${(cx + r1 * Math.sin(th)).toFixed(1)}" y1="${(cy - r1 * Math.cos(th)).toFixed(1)}" x2="${(cx + 26 * Math.sin(th)).toFixed(1)}" y2="${(cy - 26 * Math.cos(th)).toFixed(1)}" stroke="${C.grey}" stroke-width="1.5"/>`);
    }
    out.push(`<g class="a ${name}" style="transform-origin:${cx}px ${cy}px;transform:rotate(${pts.find(([x]) => x >= tf)?.[1] ?? 0}deg)"><line x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy - 22}" stroke="${C.red}" stroke-width="3" stroke-linecap="round"/></g>`);
    out.push(`<circle cx="${cx}" cy="${cy}" r="3.5" fill="${C.red}"/>`);
    out.push(text(102, cy - 6, "stopwatch", { size: 16, fill: C.grey }));
    label("stopwatch", null, "stopwatch");
    for (const s of steps) {
      const g = [];
      g.push(text(102, cy + 16, s.timed ? "TIMED" : "untimed", { size: 18, weight: 700, fill: s.timed ? C.red : C.grey }));
      wrap(s.timer, 24).slice(0, 2).forEach((ln, i) => g.push(text(28, cy + 54 + i * 20, ln, { size: 16 })));
      if (wrap(s.timer, 24).length > 2) throw new Error(`${spec.name}: timer text too long: ${s.timer}`);
      out.push(`<g ${vis([[s.t0, s.t1]])}>${g.join("")}</g>`);
      label(s.timer, s.cite, `stopwatch step ${steps.indexOf(s) + 1}`);
    }
    // Phase window badge.
    const by = (watch?.top ?? Y0) + 140;
    out.push(`<g ${vis(stepIv((s) => s.timed || s.window))}><rect x="28" y="${by}" width="216" height="30" rx="6" fill="#fdecea" stroke="${C.red}"/>${text(38, by + 21, spec.windowText.text, { size: 16, fill: C.red })}</g>`);
    out.push(`<g ${vis(stepIv((s) => !(s.timed || s.window)))}><rect x="28" y="${by}" width="216" height="30" rx="6" fill="#f3f4f6" stroke="${C.border}"/>${text(38, by + 21, "phase window closed", { size: 16, fill: C.grey })}</g>`);
    label(spec.windowText.text, spec.windowText.cite, "stopwatch");
    label("phase window closed", spec.windowText.cite, "stopwatch");
  }

  // Mount column.
  out.push(`<rect x="${COL.mount[0] + 4}" y="${Y0}" width="${COL.mount[1] - COL.mount[0] - 8}" height="${Y1 - Y0}" rx="10" fill="${C.mount}" stroke="#c6d6ea"/>`);
  const mountTop = Y1 - 92 - spec.mount.lines.length * 20;
  const mountBox = [`<rect x="266" y="${mountTop}" width="180" height="${spec.mount.lines.length * 20 + 12}" rx="6" fill="#dfeaf7" stroke="#9fb9da"/>`];
  spec.mount.lines.forEach((ln, i) => mountBox.push(text(356, mountTop + 20 + i * 20, ln, { size: 16, weight: i === 0 ? 700 : 400, anchor: "middle", fill: i === 0 ? C.ink : C.grey })));
  label(spec.mount.lines.join(" / "), spec.mount.cite, "mount");
  const legY = Y1 - 50;
  out.push(`<line x1="274" y1="${legY}" x2="314" y2="${legY}" stroke="${C.blue}" stroke-width="2.5" marker-end="url(#mb)"/>${text(322, legY + 5, "syscall", { size: 16 })}`);
  out.push(`<line x1="314" y1="${legY + 24}" x2="274" y2="${legY + 24}" stroke="${C.green}" stroke-width="2.5" marker-end="url(#mg)"/>${text(322, legY + 29, "data to caller", { size: 16 })}`);
  label("syscall", null, "mount legend");
  label("data to caller", null, "mount legend");

  // Storage box and tree.
  out.push(`<rect x="${COL.store[0]}" y="${Y0}" width="${COL.store[1] - COL.store[0]}" height="${Y1 - Y0}" rx="10" fill="#ffffff" stroke="${C.border}" stroke-width="1.5"/>`);
  out.push(text(470, Y0 + 22, spec.storage.title, { size: 16, weight: 700 }));
  label(spec.storage.title, spec.storage.cite, "storage");
  spec.storage.root.forEach((ln, i) => out.push(text(470, Y0 + 44 + i * 20, ln, { size: 16, font: MONO })));
  label(spec.storage.root.join(""), spec.storage.cite, "storage root");
  const rowTop = Y0 + 50 + spec.storage.root.length * 20;
  const rh = Math.min(26, Math.floor((Y1 - 10 - rowTop) / spec.storage.rows.length));
  if (rh < 21) throw new Error(`${spec.name}: ${spec.storage.rows.length} rows do not fit`);
  const rowY = {};
  const lit = {};
  const litFaint = {};
  spec.storage.rows.forEach((r, i) => {
    rowY[r.id] = rowTop + (i + 1) * rh - 6;
    lit[r.id] = [];
    litFaint[r.id] = [];
  });
  for (const s of steps) {
    for (const id of s.light ?? []) lit[id].push([s.t0, s.t1]);
    for (const p of s.packets ?? []) {
      for (const id of p.to) {
        if (!(id in rowY)) throw new Error(`${spec.name}: unknown row ${id}`);
        const a = s.t0 + (p.at?.[0] ?? 0) * s.dur;
        (p.faint ? litFaint : lit)[id].push([a, s.t1]);
      }
    }
  }
  for (const r of spec.storage.rows) {
    const yy = rowY[r.id];
    if (litFaint[r.id].length) out.push(`<rect x="462" y="${yy - rh + 7}" width="332" height="${rh - 2}" rx="4" fill="${C.hiFaint}" ${vis(litFaint[r.id])}/>`);
    if (lit[r.id].length) out.push(`<rect x="462" y="${yy - rh + 7}" width="332" height="${rh - 2}" rx="4" fill="${C.hi}" ${vis(lit[r.id])}/>`);
    const x = 470 + r.depth * 18;
    const temp = r.kind === "temp";
    out.push(text(x, yy, r.text, { size: 16, font: MONO, fill: temp ? C.grey : C.ink, italic: temp, weight: r.kind === "dir" ? 700 : 400 }));
    if (r.note) out.push(text(x + r.text.length * 9.7 + 10, yy, r.note, { size: 16, fill: C.grey }));
    if (x + r.text.length * 9.7 + (r.note ? r.note.length * 8 + 10 : 0) > 796) throw new Error(`${spec.name}: row too wide: ${r.text} ${r.note ?? ""}`);
    label(r.note ? `${r.text}  ${r.note}` : r.text, r.cite, "storage tree");
  }

  // Packets: arrows, moving dots, labels in the mount column.
  const arrows = [];
  const dots = [];
  const tags = [];
  for (const s of steps) {
    const placed = [];
    for (const p of s.packets ?? []) {
      const a = s.t0 + (p.at?.[0] ?? 0) * s.dur;
      const b = s.t0 + (p.at?.[1] ?? 1) * s.dur;
      const src = anchors[p.from];
      if (!src) throw new Error(`${spec.name}: unknown caller ${p.from}`);
      const color = p.dir === "in" ? C.green : C.blue;
      const marker = p.dir === "in" ? "mg" : "mb";
      const group = [];
      for (const id of p.to) {
        const ry = rowY[id] - 5;
        const [x1, y1, x2, y2] = p.dir === "in" ? [456, ry, 258, src.y] : [256, src.y, 454, ry];
        group.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${p.faint ? 1.5 : 2.5}" marker-end="url(#${marker})"/>`);
        // Dot traversals across the first 80% of the packet's time.
        const reps = p.reps ?? 1;
        const span = (b - a) * 0.8;
        const pts = [[0, x1, y1, 0]];
        for (let k = 0; k < reps; k++) {
          const u0 = a + (k * span) / reps;
          const u1 = a + ((k + 1) * span) / reps;
          pts.push([u0, x1, y1, 0], [u0 + 0.02, x1, y1, 1], [u1 - 0.02, x2, y2, 1], [u1, x2, y2, 0]);
        }
        pts.push([T, x1, y1, 0]);
        const name = `k${++kf}`;
        css.push(`@keyframes ${name}{${pts.map(([x, px, py, o]) => `${pct(x)}{transform:translate(${px.toFixed(1)}px,${py.toFixed(1)}px);opacity:${o}}`).join("")}}`);
        css.push(`.${name}{animation-name:${name}}`);
        dots.push(`<circle r="${p.faint ? 4 : 6}" fill="${color}" class="a ${name}" style="opacity:0;transform:translate(${x1}px,${y1}px)"${p.faint ? ' fill-opacity="0.5"' : ""}/>`);
      }
      arrows.push(`<g ${vis([[a, s.t1]])}><g opacity="${p.faint ? 0.35 : 1}">${group.join("")}</g></g>`);
      if (p.label) {
        const lines = p.label;
        for (const [k, ln] of lines.entries()) if (ln.length > (k === 0 ? 19 : 21)) throw new Error(`${spec.name}: packet label too long: ${ln}`);
        const hgt = 10 + 20 * lines.length;
        const ys = p.to.map((id) => rowY[id] - 5);
        let ly = Math.round((src.y + ys.reduce((m, v) => m + v, 0) / ys.length) / 2 - hgt / 2);
        ly = Math.max(Y0 + 12, Math.min(ly, mountTop - 6 - hgt));
        for (const [p0, p1] of placed.sort((m, n) => m[0] - n[0])) if (ly < p1 + 4 && ly + hgt > p0 - 4) ly = p1 + 6;
        if (ly + hgt > mountTop) throw new Error(`${spec.name}: packet labels overflow in step ${s.list}`);
        placed.push([ly, ly + hgt]);
        const tg = [`<rect x="260" y="${ly}" width="192" height="${hgt}" rx="6" fill="#ffffff" stroke="${color}" stroke-width="2"/>`];
        lines.forEach((ln, i) => tg.push(text(356, ly + 21 + i * 20, ln, { size: 16, anchor: "middle", weight: i === 0 ? 700 : 400, fill: i === 0 ? C.ink : C.grey })));
        tags.push(`<g ${vis([[a, s.t1]])}>${tg.join("")}</g>`);
        label(lines.join(" | "), p.cite, `packet in step ${steps.indexOf(s) + 1}`);
      } else if (!p.faint) throw new Error(`${spec.name}: packet without label`);
    }
  }
  out.push(arrows.join(""), dots.join(""), mountBox.join(""), tags.join(""));

  // Step list.
  {
    let sy = Y0;
    out.push(text(COL.steps[0] + 4, sy + 18, "Steps", { size: 17, weight: 700 }));
    sy += 26;
    let i = 0;
    while (i < steps.length) {
      const ph = steps[i].phase;
      const groupTop = sy;
      const rows = [];
      let anyTimed = false;
      while (i < steps.length && steps[i].phase === ph) {
        const s = steps[i];
        anyTimed ||= s.timed;
        const lines = wrap(`${i + 1}. ${s.list}`, s.timed ? 21 : 24);
        const h = lines.length * 20 + 8;
        rows.push(`<rect x="886" y="${sy}" width="${COL.steps[1] - 886}" height="${h}" rx="5" fill="${C.hi}" ${vis([[s.t0, s.t1]])}/>`);
        lines.forEach((ln, k) => rows.push(text(892, sy + 19 + k * 20, ln, { size: 16, fill: s.timed ? C.ink : "#3d444d", weight: s.timed ? 600 : 400 })));
        label(`${i + 1}. ${s.list}`, s.cite, "step list");
        sy += h + 2;
        i += 1;
      }
      const gh = Math.max(sy - groupTop, 42);
      sy = groupTop + gh;
      const phase = phaseOf[ph];
      out.push(`<line x1="880" y1="${groupTop + 2}" x2="880" y2="${sy - 4}" stroke="${anyTimed ? C.red : C.faint}" stroke-width="${anyTimed ? 4 : 2}"/>`);
      out.push(text(874, groupTop + 19, phase.short ?? phase.label, { size: 16, weight: 700, anchor: "end" }));
      out.push(text(874, groupTop + 37, anyTimed ? "timed" : "untimed", { size: 16, anchor: "end", fill: anyTimed ? C.red : C.grey }));
      out.push(rows.join(""));
      sy += 6;
    }
    if (sy > Y1 + 8) throw new Error(`${spec.name}: step list overflows (${sy})`);
  }

  // Phase timeline.
  {
    const ty = Y1 + 14;
    const n = spec.phases.length;
    const gap = 8;
    const bw = (W - 32 - gap * (n - 1)) / n;
    spec.phases.forEach((p, k) => {
      const x = 16 + k * (bw + gap);
      out.push(`<rect x="${x}" y="${ty}" width="${bw}" height="52" rx="8" fill="#ffffff" stroke="${p.timed ? C.red : C.border}" stroke-width="${p.timed ? 2.5 : 1.2}"${p.off ? ' stroke-dasharray="6 4"' : ""}/>`);
      out.push(`<rect x="${x + 3}" y="${ty + 3}" width="${bw - 6}" height="46" rx="6" fill="${C.hi}" ${vis(stepIv((s) => s.phase === p.id))}/>`);
      out.push(text(x + bw / 2, ty + 22, p.label, { size: 16, weight: 700, anchor: "middle", fill: p.off ? C.grey : C.ink }));
      out.push(text(x + bw / 2, ty + 43, p.note, { size: 16, anchor: "middle", fill: p.timed ? C.red : C.grey }));
      if (p.label.length * 9 > bw - 8 || p.note.length * 8 > bw - 6) throw new Error(`${spec.name}: phase box text too wide: ${p.label} ${p.note}`);
      label(`${p.label}: ${p.note}`, p.cite, "phase timeline");
    });
  }

  // What the numbers mean.
  {
    const fy = Y1 + 80;
    out.push(`<rect x="16" y="${fy}" width="${W - 32}" height="${H - fy - 14}" rx="10" fill="#ffffff" stroke="${C.border}"/>`);
    out.push(text(32, fy + 25, "What the reported numbers mean", { size: 17, weight: 700 }));
    let ly = fy + 48;
    for (const m of spec.metrics) {
      for (const ln of wrap(m.text, 124)) {
        out.push(text(32, ly, ln, { size: 16 }));
        ly += 20;
      }
      label(m.text, m.cite, "metrics");
    }
    if (ly - 20 > H - 20) throw new Error(`${spec.name}: metrics overflow (${ly})`);
  }

  const style = [
    `.a{animation-duration:${T}s;animation-timing-function:linear;animation-iteration-count:infinite}`,
    ...css,
    "@media (prefers-reduced-motion:reduce){.a{animation:none!important}}",
  ].join("\n");
  const defs = `<defs><marker id="mb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="${C.blue}"/></marker><marker id="mg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="${C.green}"/></marker></defs>`;
  out.push("</g>");
  H += SHIFT;
  out[0] = `<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="14" fill="${C.card}" stroke="${C.border}" stroke-width="2"/>`;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(spec.alt)}"><title>${esc(spec.alt)}</title><style>\n${style}\n</style>${defs}\n${out.join("\n")}\n</svg>\n`;
  const checkpoints = steps.map((s) => +((s.t0 + s.t1) / 2).toFixed(1));
  const timeline = steps.map((s, i) => ({ t0: +s.t0.toFixed(2), t1: +s.t1.toFixed(2), phase: s.phase, step: `${i + 1}/${steps.length}` }));
  return { svg, labels, T, H, checkpoints, timeline };
}

const args = parseArgs(process.argv.slice(2), "usage: node docs/benchmarks/figures/map/build.mjs <name>...");
let bad = 0;
for (const name of args.names) {
  const spec = readSpec("map", name);
  const checker = makeChecker(name);
  const whoInfo = readWho(spec.who, checker);
  let built;
  try {
    built = build(spec, checker, whoInfo);
  } catch (error) {
    console.error(`map/${name}: ${error.message}`);
    bad++;
    continue;
  }
  const { svg, labels, T, H: height, checkpoints, timeline } = built;
  if (!finish({ style: "map", name, svg, labels, width: W, height, loop: T, checkpoints, timeline, checker, who: spec.who, whoInfo })) bad++;
}
process.exit(bad ? 1 : 0);
