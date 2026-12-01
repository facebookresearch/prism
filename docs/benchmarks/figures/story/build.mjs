// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Storyboard style ("Phase by phase"): one numbered panel per phase. For each name,
// read spec/<name>.json and write <name>.svg (a standalone animated SVG, CSS
// keyframes only) and <name>.labels.json next to this script. A text in a spec is a
// string, or {t, c}: the text and its sources (see ../lib.mjs). The build fails when a
// source does not resolve, when a panel's timed flag differs from the explain.json
// phase it draws, or when a text overflows its box.
//
//   node docs/benchmarks/figures/story/build.mjs <name>...

import { caller, callerBlock, esc, finish, makeChecker, parseArgs, readSpec, readWho, whoStrip } from "../lib.mjs";

const args = parseArgs(process.argv.slice(2), "usage: node docs/benchmarks/figures/story/build.mjs <name>...");

// ---------- geometry and style ----------
const W = 880;
const PX = 16; // panel x
const PW = W - 2 * PX; // panel width
const CALLER_W = 170;
const STORE_W = 330;
const LANE_H = 44;
const ROW_H = 16;
const SANS = `system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif`;
const MONO = `ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace`;
const C = {
  ink: "#1f2328", soft: "#3d444d", line: "#9aa3ad", card: "#fbfbfa", border: "#c9ccd1",
  timed: "#15803d", timedFill: "#e8f6ed", untimed: "#6b7280", untimedFill: "#f1f2f4",
  active: "#2563eb", store: "#9a6700", storeFill: "#fff8e6", storeHead: "#fde9b8",
  caption: "#eef4ff",
};
const CALLER_COLORS = [
  { stroke: "#2563eb", fill: "#eaf1ff", hl: "#cfe0ff" },
  { stroke: "#7c3aed", fill: "#f3edff", hl: "#e2d4ff" },
];

// Conservative width estimate, so wrapped lines never overrun.
function textWidth(s, size, mono) {
  if (mono) return s.length * size * 0.62;
  let w = 0;
  // Calibrated on DejaVu Sans, the widest common fallback for system-ui.
  for (const ch of s) w += /[MWmw]/.test(ch) ? 0.9 : /[A-Z0-9]/.test(ch) ? 0.7 : /[iljtf.,:;'| ()]/.test(ch) ? 0.36 : 0.6;
  return w * size;
}
function wrap(s, maxW, size, mono = false) {
  const out = [];
  let cur = "";
  for (const word of s.split(/\s+/)) {
    const next = cur ? `${cur} ${word}` : word;
    if (textWidth(next, size, mono) > maxW && cur) {
      out.push(cur);
      cur = word;
    } else cur = next;
  }
  if (cur) out.push(cur);
  return out;
}

// A text is a string or {t, c}.
function T(x) {
  return typeof x === "string" ? x : x.t;
}

// ---------- animation ----------
class Anim {
  constructor(period) {
    this.period = period;
    this.rules = [];
    this.n = 0;
  }
  pct(t) {
    return Math.max(0, Math.min(100, (t / this.period) * 100));
  }
  frames(points) {
    // points: [time, css]; sorted, 0% and 100% added by holding the ends.
    const pts = points.map(([t, css]) => [this.pct(t), css]).sort((a, b) => a[0] - b[0]);
    if (pts[0][0] > 0) pts.unshift([0, pts[0][1]]);
    if (pts[pts.length - 1][0] < 100) pts.push([100, pts[pts.length - 1][1]]);
    return pts.map(([p, css]) => `${p.toFixed(3)}%{${css}}`).join("");
  }
  add(points) {
    const name = `k${this.n++}`;
    this.rules.push(`@keyframes ${name}{${this.frames(points)}}`);
    this.rules.push(`.${name}{animation:${name} ${this.period}s linear infinite}`);
    return name;
  }
  // Opacity `on` inside each window, `off` outside, with a short ramp.
  opacity(windows, on = 1, off = 0) {
    const e = 0.12;
    const pts = [[0, `opacity:${off}`]];
    for (const [a, b] of merge(windows)) {
      pts.push([Math.max(0, a - e), `opacity:${off}`], [a, `opacity:${on}`], [b, `opacity:${on}`], [Math.min(this.period, b + e), `opacity:${off}`]);
    }
    return this.add(dedupe(pts));
  }
  // Opacity `on` only inside each window, switched within 10 ms at its edges, so a
  // window that ends where the next begins never shows both (captions).
  hard(windows) {
    const e = 0.01;
    const pts = [[0, "opacity:0"]];
    for (const [a, b] of windows) {
      pts.push([Math.max(0, a - e), "opacity:0"], [a, "opacity:1"], [Math.max(a, b - e), "opacity:1"], [b, "opacity:0"]);
    }
    return this.add(dedupe(pts));
  }
  // Translate a dot by dx across each window, hidden outside.
  move(windows, dx) {
    const pts = [[0, "opacity:0;transform:translateX(0px)"]];
    for (const [a, b] of merge(windows)) {
      pts.push([a, "opacity:0;transform:translateX(0px)"], [a + 0.01, "opacity:1;transform:translateX(0px)"],
        [b - 0.01, `opacity:1;transform:translateX(${dx}px)`], [b, `opacity:0;transform:translateX(${dx}px)`]);
    }
    return this.add(dedupe(pts));
  }
  spin(window, cx, cy, turns) {
    const [a, b] = window;
    const name = this.add([[0, "transform:rotate(0deg)"], [a, "transform:rotate(0deg)"], [b, `transform:rotate(${360 * turns}deg)`]]);
    this.rules.push(`.${name}{transform-origin:${cx}px ${cy}px}`);
    return name;
  }
}
function merge(ws) {
  const s = ws.map((w) => [...w]).sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const w of s) {
    if (out.length && w[0] <= out[out.length - 1][1] + 0.05) out[out.length - 1][1] = Math.max(out[out.length - 1][1], w[1]);
    else out.push(w);
  }
  return out;
}
function dedupe(pts) {
  const m = new Map();
  for (const [t, css] of pts) m.set(t.toFixed(3), [t, css]);
  return [...m.values()];
}

// ---------- drawing ----------
function text(x, y, s, { size = 13, mono = false, weight = 400, fill = C.ink, anchor = "start", cls = "" } = {}) {
  return `<text x="${x}" y="${y}" font-size="${size}" font-family="${mono ? "M" : "S"}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}"${cls ? ` class="${cls}"` : ""}>${esc(s)}</text>`;
}

function stopwatch(cx, cy, color, spinCls) {
  return `<g><circle cx="${cx}" cy="${cy}" r="8" fill="#fff" stroke="${color}" stroke-width="2"/>` +
    `<rect x="${cx - 2}" y="${cy - 12}" width="4" height="3" fill="${color}"/>` +
    `<line x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy - 6}" stroke="${color}" stroke-width="2" stroke-linecap="round"${spinCls ? ` class="${spinCls}"` : ""}/></g>`;
}

function build(name) {
  const spec = readSpec("story", name);
  const checker = makeChecker(name);
  const facts = checker.facts ?? { phases: [] };
  const citer = { errors: checker.problems };
  const whoInfo = readWho(spec.who, checker);
  const labels = [];
  const label = (text, src, where) => labels.push({ text, where, sources: checker.check(src, `${where} "${String(text).slice(0, 40)}"`) });
  // Record a label with its sources and return its text.
  function L(x, where) {
    label(T(x), x.c, where);
    return T(x);
  }

  const A = new Anim(spec.period);
  const beats = new Map(spec.beats.map((b) => [b.id, b]));
  const win = (id, from = 0, to = 1) => {
    const b = beats.get(id);
    if (!b) throw new Error(`${name}: unknown beat ${id}`);
    return [b.t0 + (b.t1 - b.t0) * from, b.t0 + (b.t1 - b.t0) * to];
  };
  const panelWin = (p) => {
    const ws = p.beats.map((id) => win(id));
    return [Math.min(...ws.map((w) => w[0])), Math.max(...ws.map((w) => w[1]))];
  };

  // Every panel's timed flag must match the facts phase it draws.
  for (const p of spec.panels) {
    if (p.phase === undefined) continue;
    const ph = facts.phases[p.phase];
    if (!ph) citer.errors.push(`panel ${p.num}: facts.phases[${p.phase}] missing`);
    else if (ph.timed !== p.timed) citer.errors.push(`panel ${p.num}: timed=${p.timed} but facts.phases[${p.phase}].timed=${ph.timed}`);
  }

  const out = [];
  let y = 14;

  // Header.
  out.push(text(PX, y + 18, L(spec.title, "title"), { size: 19, weight: 700 }));
  y += 26;
  for (const line of wrap(L(spec.subtitle, "subtitle"), PW, 13)) {
    out.push(text(PX, y + 14, line, { size: 13, fill: C.soft }));
    y += 17;
  }
  // Who calls.
  y += 8;
  const strip = whoStrip(whoInfo, { x: PX, y, w: PW, size: 12, ink: C.ink, soft: C.soft, label });
  out.push(strip.svg);
  y += strip.h;
  // Legend.
  y += 8;
  let lx = PX;
  const legend = (draw, label) => {
    out.push(draw(lx, y));
    out.push(text(lx + 22, y + 12, L(label, "legend"), { size: 12, fill: C.soft }));
    lx += 22 + textWidth(label, 12, false) + 16;
  };
  legend((x, yy) => `<rect x="${x}" y="${yy + 1}" width="16" height="13" rx="3" fill="${CALLER_COLORS[0].fill}" stroke="${CALLER_COLORS[0].stroke}"/>`, "caller box");
  legend((x, yy) => `<rect x="${x}" y="${yy + 1}" width="16" height="13" rx="2" fill="${C.storeFill}" stroke="${C.store}"/>`, "storage under test (--target)");
  legend((x, yy) => `<line x1="${x}" y1="${yy + 8}" x2="${x + 14}" y2="${yy + 8}" stroke="${C.ink}" stroke-width="1.6" marker-end="url(#ah)"/>`, "call or write");
  legend((x, yy) => `<line x1="${x + 14}" y1="${yy + 8}" x2="${x}" y2="${yy + 8}" stroke="${C.ink}" stroke-width="1.6" marker-end="url(#ah)"/>`, "read: data back");
  legend((x, yy) => stopwatch(x + 8, yy + 9, C.timed), "timed span");
  legend((x, yy) => `<rect x="${x}" y="${yy + 1}" width="16" height="13" rx="3" fill="${C.untimedFill}" stroke="${C.untimed}" stroke-dasharray="3 2"/>`, "untimed");
  y += 24;

  // Caption bar: one caption per beat, plus the static one for reduced motion. It is
  // drawn above the panels and again below them, so a reader who scrolled sees one.
  const capH = 48;
  const capText = new Map(spec.beats.map((b) => [b.id, L(b.caption, `caption ${b.id}`)]));
  const capCls = new Map(spec.beats.map((b) => [b.id, A.hard([[b.t0, b.t1]])]));
  const staticCap = L(spec.staticCaption, "caption (reduced motion)");
  function captionBar(capY) {
    out.push(`<rect x="${PX}" y="${capY}" width="${PW}" height="${capH}" rx="6" fill="${C.caption}" stroke="${C.active}" stroke-width="1.2"/>`);
    const capLines = (s, cls) => {
      const lines = wrap(s, PW - 24, 14 * 1.08);
      if (lines.length > 2) citer.errors.push(`caption too long: ${s}`);
      const y0 = lines.length === 1 ? capY + 29 : capY + 20;
      return `<g class="${cls}">${lines.map((l, i) => text(PX + 12, y0 + i * 18, l, { size: 14, weight: i === 0 ? 600 : 500 })).join("")}</g>`;
    };
    out.push(capLines(staticCap, "static-cap"));
    for (const b of spec.beats) out.push(capLines(capText.get(b.id), `cap ${capCls.get(b.id)}`));
  }
  captionBar(y);
  y += capH + 10;

  // Panels.
  for (const p of spec.panels) {
    const h = p.kind === "meaning" ? drawMeaning(p, y) : drawPanel(p, y);
    y += h + 10;
  }
  captionBar(y);
  y += capH + 8;
  // Footer.
  for (const line of wrap(L(spec.footer, "footer"), PW, 12)) {
    out.push(text(PX, y + 12, line, { size: 12, fill: C.soft }));
    y += 16;
  }
  const H = y + 12;

  function panelFrame(p, y0, h, w0 = PW) {
    const [a, b] = panelWin(p);
    const dim = A.opacity([[a, b]], 1, 0.5);
    const ring = A.opacity([[a, b]], 1, 0);
    const timed = p.timed;
    const head = [];
    head.push(`<rect x="${PX}" y="${y0}" width="${w0}" height="${h}" rx="8" fill="#fff" stroke="${C.border}" stroke-width="1.2"/>`);
    head.push(`<circle cx="${PX + 20}" cy="${y0 + 19}" r="11" fill="${timed ? C.timed : timed === false ? C.untimed : C.active}"/>`);
    head.push(text(PX + 20, y0 + 24, String(p.num), { size: 13, weight: 700, fill: "#fff", anchor: "middle" }));
    head.push(text(PX + 38, y0 + 24, L(p.title, `panel ${p.num} title`), { size: 15, weight: 700 }));
    if (timed !== undefined) {
      const tag = L(p.tag, `panel ${p.num} tag`);
      const tw = textWidth(tag, 12, false) * 1.1 + (timed ? 34 : 18);
      const tx = PX + w0 - 12 - tw;
      head.push(`<rect x="${tx}" y="${y0 + 8}" width="${tw}" height="22" rx="11" fill="${timed ? C.timedFill : C.untimedFill}" stroke="${timed ? C.timed : C.untimed}"${timed ? "" : ` stroke-dasharray="3 2"`}/>`);
      if (timed) head.push(stopwatch(tx + 14, y0 + 20, C.timed, A.spin([a, b], tx + 14, y0 + 20, Math.max(1, Math.round((b - a) / 2)))));
      head.push(text(tx + (timed ? 26 : 9), y0 + 23, tag, { size: 12, weight: 700, fill: timed ? C.timed : C.untimed }));
    }
    return { open: `<g class="${dim}">${head.join("")}`, close: `</g><rect x="${PX - 1}" y="${y0 - 1}" width="${w0 + 2}" height="${h + 2}" rx="9" fill="none" stroke="${C.active}" stroke-width="3" class="ring ${ring}"/>` };
  }

  function drawPanel(p, y0) {
    const body = [];
    const top = y0 + 40;
    const lanes = p.callers.flatMap((c, ci) => c.lanes.map((l) => ({ ...l, ci })));
    const lanesTop = top + 22;
    const lanesH = lanes.length * LANE_H;
    if (p.store === "@rows") p.store = spec.rows;
    const rows = p.store.rows;
    // Rows may sit in two columns (`col: 1`), each column counted from the top.
    const colIdx = [0, 0];
    const place = rows.map((r) => ({ col: r.col || 0, i: colIdx[r.col || 0]++ }));
    const colW = rows.some((r) => r.col) ? STORE_W / 2 : STORE_W;
    const storeH = 40 + Math.max(...colIdx) * ROW_H + 8;
    const bodyH = Math.max(lanesH + 26, storeH);
    const cx0 = PX + 12;
    const cx1 = cx0 + CALLER_W;
    const sx0 = PX + PW - 12 - STORE_W;
    const ax0 = cx1 + 4;
    const ax1 = sx0 - 4;

    // Store box with its rows.
    const rowY = new Map();
    const rowX = new Map();
    body.push(`<rect x="${sx0}" y="${top}" width="${STORE_W}" height="${bodyH}" rx="5" fill="${C.storeFill}" stroke="${C.store}" stroke-width="1.3"/>`);
    body.push(`<path d="M${sx0} ${top + 5}a5 5 0 0 1 5 -5h${STORE_W - 10}a5 5 0 0 1 5 5v15h-${STORE_W}z" fill="${C.storeHead}" stroke="${C.store}" stroke-width="1.3"/>`);
    const mt = L(spec.mount, `panel ${p.num} mount`);
    if (textWidth(mt, 12, false) * 1.08 > STORE_W - 14) citer.errors.push(`mount label too wide`);
    body.push(text(sx0 + 8, top + 15, mt, { size: 12, weight: 700, fill: C.store }));
    body.push(text(sx0 + 8, top + 35, L(p.store.root, `panel ${p.num} root`), { size: 12, mono: true }));
    const hlLayer = [];
    const rowText = [];
    rows.forEach((r, i) => {
      const ry = top + 40 + place[i].i * ROW_H + 12;
      const rx = sx0 + place[i].col * colW;
      rowY.set(r.id, ry);
      const rt = T(r.text);
      rowX.set(r.id, rx);
      if (textWidth(rt, 12, true) + 14 + (r.indent || 0) * 12 > colW - 6) citer.errors.push(`panel ${p.num} row ${r.id} too wide`);
      rowText.push(text(rx + 14 + (r.indent || 0) * 12, ry, L(r.text, `panel ${p.num} row ${r.id}`), { size: 12, mono: true, fill: r.dim ? C.soft : C.ink }));
    });

    // Callers.
    let li = 0;
    p.callers.forEach((c, ci) => {
      const col = CALLER_COLORS[c.color || 0];
      const cy0 = lanesTop + li * LANE_H;
      const ch = c.lanes.length * LANE_H - 6;
      if (c.herd) {
        for (const d of [8, 4]) body.push(`<rect x="${cx0 + d}" y="${cy0 - d}" width="${CALLER_W}" height="${ch}" rx="6" fill="${col.fill}" stroke="${col.stroke}" stroke-width="1" opacity="0.6"/>`);
      }
      body.push(`<rect x="${cx0}" y="${cy0}" width="${CALLER_W}" height="${ch}" rx="6" fill="${col.fill}" stroke="${col.stroke}" stroke-width="1.4"/>`);
      // The caller's glyph, name, kind, and node, then the spec's extra lines.
      const who = caller(whoInfo, c.caller, checker, `panel ${p.num} caller ${ci}`);
      label(who.full, who.src, `panel ${p.num} caller ${ci}`);
      const extra = (c.lines ?? []).map((t, k) => L(t, `panel ${p.num} caller ${ci} line ${k}`));
      const blk = callerBlock(who, { x: cx0 + 6, y: cy0 + 5, w: CALLER_W - 12, size: 12, ink: C.ink, soft: C.ink, extra, boldScale: 1.1 });
      if (blk.h > ch - 4) citer.errors.push(`panel ${p.num} caller ${c.caller}: its text needs ${Math.ceil(blk.h + 4)} px but its ${c.lanes.length} lane(s) give ${ch}; shorten its lines or give it more lanes`);
      body.push(blk.svg);
      li += c.lanes.length;
    });

    // Span box around the lanes: green for timed, grey dashed for untimed.
    const bx0 = ax0 + 2;
    const bw = ax1 - ax0 - 4;
    const by0 = lanesTop - 12;
    const bh = lanesH + 8;
    body.push(`<rect x="${bx0}" y="${by0}" width="${bw}" height="${bh}" rx="6" fill="${p.timed ? C.timedFill : C.untimedFill}" fill-opacity="0.55" stroke="${p.timed ? C.timed : C.untimed}" stroke-dasharray="${p.timed ? "none" : "4 3"}" stroke-width="1.2"/>`);
    const sl = L(p.spanLabel, `panel ${p.num} span label`);
    const slw = textWidth(sl, 12, false) * 1.1 + 12;
    const spanTag = `<rect x="${bx0 + bw - slw - 8}" y="${by0 - 18}" width="${slw}" height="16" rx="3" fill="#fff" stroke="${p.timed ? C.timed : C.untimed}"/>` +
      text(bx0 + bw - 14, by0 - 6, sl, { size: 12, weight: 700, fill: p.timed ? C.timed : C.untimed, anchor: "end" });

    // Lanes: label (syscalls), sub label, arrow; a highlight and a moving dot per act.
    lanes.forEach((l, i) => {
      const col = CALLER_COLORS[p.callers[l.ci].color || 0];
      const ly = lanesTop + i * LANE_H;
      const arrowY = ly + 28;
      const windows = l.acts.map((a) => win(a.beat, a.from ?? 0, a.to ?? 1));
      const hl = A.opacity(windows, 1, 0);
      const op = L(l.op, `panel ${p.num} lane ${i} syscalls`);
      const sub = L(l.sub, `panel ${p.num} lane ${i} target`);
      const opW = textWidth(op, 12.5, true);
      const subW = textWidth(sub, 12, false);
      const badge = l.badge !== undefined;
      const ox = badge ? 20 : 0;
      const room = ax1 - ax0 - 24 - ox;
      if (opW > room) citer.errors.push(`panel ${p.num} lane ${i}: "${op}" too wide (${opW.toFixed(0)} > ${room})`);
      if (subW > room) citer.errors.push(`panel ${p.num} lane ${i}: "${sub}" too wide (${subW.toFixed(0)} > ${room})`);
      body.push(`<rect x="${ax0 + 6}" y="${ly - 12}" width="${ax1 - ax0 - 8}" height="${LANE_H - 2}" rx="4" fill="${col.hl}" class="${hl}" opacity="0"/>`);
      if (badge) {
        body.push(`<circle cx="${ax0 + 21}" cy="${ly}" r="${String(l.badge).length > 1 ? 10 : 8}" fill="${p.timed ? C.timed : C.untimed}"/>`);
        body.push(text(ax0 + 21, ly + 4, String(l.badge), { size: 12, weight: 700, fill: "#fff", anchor: "middle" }));
      }
      body.push(text(ax0 + 14 + ox, ly + 4, op, { size: 12.5, mono: true, weight: 600 }));
      // A read's arrow points back to the caller, where its bytes go; a call or a
      // write points at the mount.
      const [xa, xb] = l.dir === "read" ? [ax1 - 6, ax0 + 10] : [ax0 + 10, ax1 - 6];
      body.push(`<line x1="${xa}" y1="${arrowY}" x2="${xb}" y2="${arrowY}" stroke="${C.line}" stroke-width="1.6" marker-end="url(#ah)"/>`);
      body.push(`<line x1="${xa}" y1="${arrowY}" x2="${xb}" y2="${arrowY}" stroke="${col.stroke}" stroke-width="2.6" marker-end="url(#ah-hl)" class="${hl}" opacity="0"/>`);
      body.push(text(ax0 + 14 + ox, ly + 19, sub, { size: 12, fill: C.soft }));
      // Dot: direction is where the bytes go.
      const fromStore = l.dir === "read";
      const dx = ax1 - ax0 - 26;
      const startX = fromStore ? ax1 - 10 : ax0 + 14;
      body.push(`<circle cx="${startX}" cy="${arrowY}" r="4.5" fill="${col.stroke}" class="${A.move(windows, fromStore ? -dx : dx)}" opacity="0"/>`);
      // Row highlights, per act.
      for (const a of l.acts) {
        for (const rid of [].concat(a.rows || [])) {
          if (!rowY.has(rid)) throw new Error(`${name}: panel ${p.num} unknown row ${rid}`);
          const rcls = A.opacity([win(a.beat, a.from ?? 0, a.to ?? 1)], 1, 0);
          hlLayer.push(`<rect x="${rowX.get(rid) + 6}" y="${rowY.get(rid) - 12}" width="${colW - 12}" height="${ROW_H}" rx="3" fill="${col.hl}" stroke="${col.stroke}" stroke-width="1" class="${rcls}" opacity="0"/>`);
        }
      }
    });

    body.push(spanTag);
    let yy = top + bodyH + 8;
    // Strip: the timeline of spans in the rank window.
    if (p.strip) {
      for (const [ri, row] of p.strip.rows.entries()) {
        const sy = yy + 2;
        const col = CALLER_COLORS[row.color || 0];
        body.push(text(PX + 12, sy + 15, L(row.lead, `panel ${p.num} strip ${ri} lead`), { size: 12, weight: 700, fill: col.stroke }));
        let x = PX + 12 + (p.strip.leadW || 90);
        for (const [si, s] of row.segs.entries()) {
          const label = L(s.t !== undefined ? s : s.label, `panel ${p.num} strip ${ri} seg ${si}`);
          if (s.kind === "edge") {
            body.push(`<line x1="${x}" y1="${sy}" x2="${x}" y2="${sy + 22}" stroke="${C.ink}" stroke-width="2"/>`);
            body.push(text(x + 5, sy + 15, label, { size: 12, weight: 700 }));
            x += textWidth(label, 12, false) + 14;
          } else if (s.kind === "span") {
            const w = s.w || textWidth(label, 12, s.mono) + 16;
            body.push(`<rect x="${x}" y="${sy + 2}" width="${w}" height="18" rx="4" fill="${C.timedFill}" stroke="${C.timed}" stroke-width="1.2"/>`);
            if (s.beats) {
              const sc = A.opacity(s.beats.map((b) => win(b)), 1, 0);
              body.push(`<rect x="${x - 1}" y="${sy + 1}" width="${w + 2}" height="20" rx="4" fill="${col.hl}" stroke="${col.stroke}" stroke-width="2.2" class="${sc}" opacity="0"/>`);
            }
            body.push(text(x + w / 2, sy + 15, label, { size: 12, mono: !!s.mono, anchor: "middle", fill: C.ink }));
            x += w + 4;
          } else {
            body.push(text(x + 2, sy + 15, label, { size: 12, fill: C.soft }));
            x += textWidth(label, 12, false) + 8;
          }
          if (x > PX + PW - 8) citer.errors.push(`panel ${p.num} strip ${ri}: overflows at seg ${si}`);
        }
        yy += 26;
      }
      yy += 2;
    }
    for (const line of wrap(L(p.note, `panel ${p.num} note`), PW - 24, 13)) {
      body.push(text(PX + 12, yy + 13, line, { size: 13 }));
      yy += 17;
    }
    const h = yy - y0 + 8;
    const f = panelFrame(p, y0, h);
    out.push(f.open, body.join(""), hlLayer.join(""), rowText.join(""), f.close);
    return h;
  }

  function drawMeaning(p, y0) {
    const body = [];
    let yy = y0 + 42;
    for (const [i, row] of p.rows.entries()) {
      const lead = L(row.lead, `meaning ${i} lead`);
      const txt = L(row.text, `meaning ${i} text`);
      const leadW = 176;
      body.push(text(PX + 14, yy + 13, lead, { size: 13, weight: 700, mono: false, fill: C.ink }));
      for (const line of wrap(txt, PW - leadW - 28, 13)) {
        body.push(text(PX + 14 + leadW, yy + 13, line, { size: 13 }));
        yy += 17;
      }
      yy += 4;
    }
    const h = yy - y0 + 4;
    const f = panelFrame(p, y0, h);
    out.push(f.open, body.join(""), f.close);
    return h;
  }

  const css = [
    `text{font-family:${SANS}}`,
    `text[font-family="M"]{font-family:${MONO}}`,
    `text[font-family="S"]{font-family:${SANS}}`,
    `.cap{opacity:0}`,
    `.static-cap{animation:hide ${spec.period}s linear infinite}`,
    `@keyframes hide{from,to{opacity:0}}`,
    ...A.rules,
    `@media (prefers-reduced-motion: reduce){*{animation:none!important}.static-cap{opacity:1}.cap{opacity:0}.ring{opacity:0}}`,
  ].join("\n");

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-labelledby="t d">
<title id="t">${esc(T(spec.title))}</title>
<desc id="d">${esc(T(spec.md))}</desc>
<defs>
<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.line}"/></marker>
<marker id="ah-hl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="${C.active}"/></marker>
</defs>
<style>
${css}
</style>
<rect x="2" y="2" width="${W - 4}" height="${H - 4}" rx="12" fill="${C.card}" stroke="${C.border}" stroke-width="1.5"/>
${out.join("\n")}
</svg>
`;

  // Spec beats must tile the period in order, with no gaps.
  let t = 0;
  for (const b of spec.beats) {
    if (Math.abs(b.t0 - t) > 1e-9) citer.errors.push(`beat ${b.id} starts at ${b.t0}, expected ${t}`);
    t = b.t1;
  }
  if (Math.abs(t - spec.period) > 1e-9) citer.errors.push(`beats end at ${t}, period is ${spec.period}`);
  const checkpoints = spec.beats.map((b) => +((b.t0 + b.t1) / 2).toFixed(1));
  const timeline = spec.beats.map((b) => ({ t0: b.t0, t1: b.t1, beat: b.id }));
  return finish({ style: "story", name, svg, labels, width: W, height: H, loop: spec.period, checkpoints, timeline, checker, who: spec.who, whoInfo });
}

let bad = 0;
for (const n of args.names) if (!build(n)) bad++;
process.exit(bad ? 1 : 0);
