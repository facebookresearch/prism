// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Sequence style ("Every call in order"): one animated sequence diagram per benchmark.
//
//   node docs/benchmarks/figures/seq/build.mjs <name>...
//
// Reads spec/<name>.json: the who block, lanes (one per caller, or a node's page
// cache), node boxes, the server box with its tree, and phases of rows, one row per
// syscall group. A text's sources sit in a sibling field (see ../lib.mjs), and the
// build fails on a source that does not resolve. Writes <name>.svg and
// <name>.labels.json next to this script. The SVG is standalone: CSS keyframes only,
// no script, no external URL, system font stacks, an opaque light card. Without
// motion (prefers-reduced-motion) it shows the final annotated frame: every row
// drawn, the summary caption.

import { caller, callerBlock, esc, finish, makeChecker, parseArgs, readSpec, readWho, whoStrip } from "../lib.mjs";

// Geometry and type. W is the viewBox width; GitHub shows images at about 880 px, so
// a font of f units renders at f * 880 / W px. 13.5 units -> 12.4 px.
const W = 960;
const F = { title: 19, cap: 16, body: 14, small: 13.5, mono: 13.5 };
const MONO_EM = 0.6; // advance of a monospace glyph in em
const SANS_EM = 0.56; // rough mean advance of system-ui glyphs
const C = {
  ink: "#1f2328", soft: "#3d444d", line: "#d0d7de", card: "#ffffff",
  timed: "#9a3412", timedBg: "#fff1e6", untimedBg: "#f6f8fa",
  read: "#0550ae", cread: "#0550ae", write: "#bc4c00", meta: "#424a53", now: "#fff3b0",
  node: "#f3f6fa", server: "#eef6ee", serverEdge: "#4b8b4b",
};
const LEFT = 120; // right edge of the stopwatch column
const CACHE_X = 66; // a page-cache read's data arrow starts this far right of its caller

const textW = (s, size, mono) => s.length * size * (mono ? MONO_EM : SANS_EM);

function wrap(text, width, size, mono = false) {
  const max = Math.max(8, Math.floor(width / (size * (mono ? MONO_EM : SANS_EM))));
  const lines = [];
  let cur = "";
  for (const word of String(text).split(" ")) {
    if (cur && (cur + " " + word).length > max) {
      lines.push(cur);
      cur = word;
    } else cur = cur ? cur + " " + word : word;
  }
  if (cur) lines.push(cur);
  return lines;
}

// ---- animation helpers -----------------------------------------------------

const pct = (t, T) => `${((100 * t) / T).toFixed(3)}%`;

// Opacity keyframes visible during each [a, b] window (seconds), fading over `f`.
function showKF(id, windows, T, f = 0.25) {
  const stops = [`0%{opacity:0}`];
  for (const [a, b] of windows) {
    stops.push(`${pct(a, T)}{opacity:0}`, `${pct(Math.min(a + f, b), T)}{opacity:1}`);
    stops.push(`${pct(Math.max(b - f, a + f), T)}{opacity:1}`, `${pct(b, T)}{opacity:0}`);
  }
  stops.push(`100%{opacity:0}`);
  return `@keyframes ${id}{${stops.join("")}}`;
}

function drawKF(id, len, a, d, T) {
  return `@keyframes ${id}{0%{stroke-dashoffset:${len}}${pct(a, T)}{stroke-dashoffset:${len}}` +
    `${pct(a + d, T)}{stroke-dashoffset:0}100%{stroke-dashoffset:0}}`;
}

// ---- build -----------------------------------------------------------------

function build(spec, checker, whoInfo) {
  const labels = [];
  const css = [];
  const anim = [];
  const svg = [];
  let uid = 0;
  const nid = (p) => `${p}${uid++}`;

  function label(text, src, where) {
    labels.push({ text, where, sources: checker.check(src, `${where} "${text.slice(0, 40)}"`) });
  }
  function t(x, y, s, { size = F.body, mono = false, bold = false, fill = C.ink, anchor = "start", cls = "" } = {}) {
    const fam = mono ? "m" : "s";
    return `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" class="${fam}${bold ? " b" : ""}${cls ? " " + cls : ""}"` +
      ` font-size="${size}" fill="${fill}"${anchor !== "start" ? ` text-anchor="${anchor}"` : ""}>${esc(s)}</text>`;
  }

  const lanes = Object.fromEntries(spec.lanes.map((l) => [l.id, l]));
  const sx = spec.server.x;
  const noteX = sx + 12;
  const noteW = W - 16 - noteX;

  // ---- timeline: assign times to phase headers and rows
  const rowDur = spec.timing?.row ?? 1.8;
  const headDur = spec.timing?.head ?? 1.2;
  const hold = spec.timing?.hold ?? 3.5;
  let clock = 0.6;
  const steps = [];
  spec.phases.forEach((ph, pi) => {
    ph._t0 = clock;
    steps.push({ kind: "head", ph, pi, a: clock, b: clock + headDur });
    clock += headDur;
    ph.rows.forEach((row, ri) => {
      const d = row.dur ?? rowDur;
      row._a = clock;
      row._b = clock + d;
      steps.push({ kind: "row", ph, pi, row, ri, a: clock, b: clock + d });
      clock += d;
    });
    ph._t1 = clock;
  });
  const T = +(clock + hold).toFixed(2);
  const endHold = [clock, T - 0.3];

  // ---- header: title, subtitle, caption bar, legend
  let y = 34;
  svg.push(t(16, y, spec.title, { size: F.title, bold: true }));
  label(spec.title, spec.titleSrc, "title");
  y += 8;
  y += 6;
  const strip = whoStrip(whoInfo, { x: 10, y, w: W - 20, size: F.small, ink: C.ink, soft: C.soft, label });
  svg.push(strip.svg);
  y += strip.h;
  if (spec.example) {
    for (const line of wrap(spec.example, W - 32, F.small)) {
      y += 19;
      svg.push(t(16, y, line, { size: F.small, fill: C.soft }));
    }
    label(spec.example, spec.exampleSrc, "subtitle");
  }

  // Caption bar: one text group per step, visible during its window; the summary
  // caption is the static (reduced-motion) state and shows during the end hold.
  y += 12;
  const capY = y;
  const nPh = spec.phases.length;
  const stepCaption = (st) => {
    const ph = st.ph;
    const tag = `Stage ${st.pi + 1} of ${nPh}, ${ph.name} (${ph.timed ? "timed" : "untimed"})`;
    return st.kind === "head" ? `${tag}: ${ph.intro}` : `${tag}, step ${st.ri + 1} of ${ph.rows.length}: ${st.row.caption}`;
  };
  // The bar is as tall as the longest caption, 2 lines at least and 4 at most.
  const CAP_MAX = 4;
  const capLines = (s) => {
    const ls = wrap(s, W - 44, F.cap);
    if (ls.length > CAP_MAX) checker.problems.push(`caption runs past ${CAP_MAX} lines and is cut off: "${String(s).slice(0, 60)}..."`);
    return ls.slice(0, CAP_MAX);
  };
  const capN = Math.max(2, ...[...steps.map(stepCaption), spec.finalCaption].map((s) => Math.min(CAP_MAX, wrap(s, W - 44, F.cap).length)));
  const capH = 10 + 20 * capN;
  svg.push(`<rect x="10" y="${capY}" width="${W - 20}" height="${capH}" rx="6" fill="#fffbe6" stroke="#d4a72c"/>`);
  function caption(text, windows, isFinal = false) {
    const id = nid("c");
    const ls = capLines(text);
    const y0 = capY + (capH - 20 * ls.length) / 2 + 16;
    const body = ls.map((l, i) => t(22, y0 + i * 20, l, { size: F.cap })).join("");
    svg.push(`<g class="${id}"${isFinal ? "" : ' opacity="0"'}>${body}</g>`);
    if (isFinal) {
      css.push(`.${id}{opacity:1}`);
      anim.push(showKF(`k${id}`, [endHold], T), `.${id}{animation:k${id} ${T}s linear infinite}`);
    } else {
      anim.push(showKF(`k${id}`, windows, T), `.${id}{animation:k${id} ${T}s linear infinite}`);
    }
  }
  for (const st of steps) {
    caption(stepCaption(st), [[st.a, st.b]]);
    if (st.kind !== "head") label(st.row.caption, st.row.captionSrc ?? st.row.src, `caption ${st.ph.name} step ${st.ri + 1}`);
  }
  caption(spec.finalCaption, [], true);
  label(spec.finalCaption, spec.finalCaptionSrc, "caption final");
  y = capY + capH + 22;

  // Legend
  const lg = [];
  let lx = 16;
  // An entry that would cross the right edge starts a new legend line.
  const fit = (w) => {
    if (lx > 16 && lx + w > W - 16) {
      y += 22;
      lx = 16;
    }
  };
  const leg = (kind, text) => {
    const col = C[kind];
    fit(44 + textW(text, F.small));
    if (kind === "read") {
      lg.push(`<line x1="${lx + 34}" y1="${y - 5}" x2="${lx + 4}" y2="${y - 5}" stroke="${col}" stroke-width="2" stroke-dasharray="5 3"/>`);
      lg.push(`<path d="M${lx} ${y - 5} l8 -4 v8 z" fill="${col}"/>`);
    } else if (kind === "cread") {
      lg.push(`<line x1="${lx + 26}" y1="${y - 5}" x2="${lx + 4}" y2="${y - 5}" stroke="${col}" stroke-width="2" stroke-dasharray="5 3"/>`);
      lg.push(`<path d="M${lx} ${y - 5} l8 -4 v8 z" fill="${col}"/>`);
      lg.push(`<rect x="${lx + 26}" y="${y - 11}" width="12" height="12" rx="2" fill="#dbeafe" stroke="${col}"/>`);
    } else {
      lg.push(`<line x1="${lx}" y1="${y - 5}" x2="${lx + 30}" y2="${y - 5}" stroke="${col}" stroke-width="${kind === "write" ? 3 : 1.6}"/>`);
      lg.push(`<path d="M${lx + 38} ${y - 5} l-8 -4 v8 z" fill="${col}"/>`);
    }
    lg.push(t(lx + 44, y, text, { size: F.small, fill: col }));
    lx += 44 + textW(text, F.small) + 22;
  };
  for (const [k, s] of spec.legend) leg(k, s);
  fit(28 + textW("now", F.small));
  lg.push(`<rect x="${lx}" y="${y - 13}" width="22" height="14" fill="${C.now}" stroke="#d4a72c"/>`);
  lg.push(t(lx + 28, y, "now", { size: F.small }));
  label("now", null, "legend");
  svg.push(...lg);
  for (const [, s] of spec.legend) label(s, spec.legendSrc, "legend");
  y += 14;

  // ---- lane header: node boxes and the server box with its tree
  const headTop = y;
  const treeLH = 18;
  const tree = spec.server.tree;
  const serverH = 46 + tree.length * treeLH + 8;
  // Each node box holds the label of every lane on that node: a caller's glyph, name,
  // kind, and node, or a page-cache lane's text, then the node's note.
  const laneW = (l) => l.w ?? 150;
  const nodeParts = spec.nodes.map((n) => {
    const parts = [];
    let inner = 0;
    for (const l of spec.lanes.filter((x) => x.node === n.node || (x.caller && whoInfo.callers.get(x.caller)?.node === n.node))) {
      if (l.cache) {
        const ls = wrap(l.label, laneW(l), F.small);
        ls.forEach((s, i) => parts.push(t(l.x, headTop + 44 + i * 18, s, { size: F.small, anchor: "middle", fill: C.read })));
        label(l.label, l.src, `lane ${l.id}`);
        inner = Math.max(inner, ls.length * 18 + 6);
      } else {
        const c = caller(whoInfo, l.caller, checker, `lane ${l.id}`);
        const b = callerBlock(c, { x: l.x, y: headTop + 30, w: laneW(l), size: F.small, ink: C.ink, soft: C.soft, anchor: "middle" });
        parts.push(b.svg);
        label(c.full, c.src, `lane ${l.id} caller`);
        inner = Math.max(inner, b.h);
      }
    }
    const noteLines = n.note ? wrap(n.note.text, n.x1 - n.x0 - 16, F.small) : [];
    if (n.note) label(n.note.text, n.note.src, `node ${n.node} note`);
    return { n, parts, inner, noteLines };
  });
  const nodeH = Math.max(...nodeParts.map((p) => 30 + p.inner + p.noteLines.length * 18 + 10));
  const headH = Math.max(serverH, nodeH);
  for (const { n, parts, inner, noteLines } of nodeParts) {
    svg.push(`<rect x="${n.x0}" y="${headTop}" width="${n.x1 - n.x0}" height="${nodeH}" rx="8" fill="${C.node}" stroke="#8c959f"/>`);
    svg.push(t((n.x0 + n.x1) / 2, headTop + 20, `node ${n.node}`, { size: F.body, bold: true, anchor: "middle" }));
    label(`node ${n.node}`, spec.who.job_src, "node box");
    svg.push(...parts);
    noteLines.forEach((s, i) => svg.push(t((n.x0 + n.x1) / 2, headTop + 34 + inner + 14 + i * 18, s, { size: F.small, anchor: "middle", fill: C.soft })));
  }
  const sv = spec.server;
  svg.push(`<rect x="${sv.x0}" y="${headTop}" width="${W - 10 - sv.x0}" height="${headH}" rx="8" fill="${C.server}" stroke="${C.serverEdge}" stroke-width="1.5"/>`);
  svg.push(t(sv.x0 + 12, headTop + 20, sv.title, { size: F.body, bold: true }));
  svg.push(t(sv.x0 + 12, headTop + 38, sv.sub, { size: F.small, fill: C.soft }));
  label(sv.title, sv.src, "server box");
  label(sv.sub, sv.src, "server box");
  const treeY = {};
  tree.forEach((ln, i) => {
    const yy = headTop + 46 + (i + 1) * treeLH - 4;
    treeY[ln.id ?? `t${i}`] = yy;
    ln._y = yy;
    ln._windows = [];
  });
  y = headTop + headH;
  const lifeTop = y;

  // ---- rows
  y += 10;
  const rowsSvg = [];
  const brackets = [];
  const arrowCss = [];
  function arrowSvg(x1, x2, yy, kind, a, id, dashed = false) {
    const col = C[kind];
    const len = Math.abs(x2 - x1) - 8;
    const dir = Math.sign(x2 - x1);
    const xe = x2 - dir * 8;
    const width = kind === "write" ? 3 : kind === "read" || kind === "cread" ? 2 : 1.6;
    const dash = dashed ? ` stroke-dasharray="6 4"` : ` stroke-dasharray="${len.toFixed(1)}"`;
    const lid = `${id}l`;
    const hid = `${id}h`;
    let out = `<line class="${lid}" x1="${x1}" y1="${yy}" x2="${xe}" y2="${yy}" stroke="${col}" stroke-width="${width}"${dash}/>`;
    out += `<path class="${hid}" d="M${x2} ${yy} l${-dir * 10} -5 v10 z" fill="${col}"/>`;
    if (!dashed) {
      arrowCss.push(drawKF(`k${lid}`, len.toFixed(1), a, 0.6, T), `.${lid}{animation:k${lid} ${T}s linear infinite}`);
    } else {
      arrowCss.push(showKF(`k${lid}`, [[a, T - 0.3]], T, 0.15), `.${lid}{animation:k${lid} ${T}s linear infinite}`);
    }
    arrowCss.push(showKF(`k${hid}`, [[a + (dashed ? 0.1 : 0.55), T - 0.3]], T, 0.1), `.${hid}{animation:k${hid} ${T}s linear infinite}`);
    return out;
  }

  // A read whose bytes the caller's node page cache can serve: the call goes to the
  // server (metadata), and the data arrow comes back from a cache box beside the caller.
  function cacheRead(x1, x2, yy, a, id) {
    const cx = x1 + Math.sign(x2 - x1) * CACHE_X;
    let out = arrowSvg(x1, x2, yy, "meta", a, id + "q");
    out += arrowSvg(cx, x1, yy + 9, "cread", a + 0.45, id + "d", true);
    out += `<rect class="${id}c" x="${cx - 1}" y="${yy + 3}" width="13" height="12" rx="2" fill="#dbeafe" stroke="${C.read}"/>`;
    arrowCss.push(showKF(`k${id}c`, [[a + 0.4, T - 0.3]], T, 0.15), `.${id}c{animation:k${id}c ${T}s linear infinite}`);
    return out;
  }

  spec.phases.forEach((ph, pi) => {
    // Phase band
    const bandY = y;
    const bandH = 26;
    const gid = nid("p");
    let band = `<rect x="${LEFT + 4}" y="${bandY}" width="${W - 14 - LEFT - 4}" height="${bandH}" rx="4" fill="${ph.timed ? C.timedBg : C.untimedBg}" stroke="${ph.timed ? "#e8a87c" : C.line}"/>`;
    band += t(LEFT + 14, bandY + 18, ph.band, { size: F.body, bold: true, fill: ph.timed ? C.timed : C.ink });
    label(ph.band, ph.src, `phase band ${ph.name}`);
    label(ph.intro, ph.src, `caption ${ph.name} intro`);
    rowsSvg.push(`<g class="${gid}">${band}</g>`);
    anim.push(showKF(`k${gid}`, [[ph._t0, T - 0.3]], T, 0.2), `.${gid}{animation:k${gid} ${T}s linear infinite}`);
    y += bandH + 6;
    const rowsTop = y;
    let timedTop = null;
    let timedBot = null;

    ph.rows.forEach((row, ri) => {
      const id = nid("r");
      const from = lanes[row.from];
      const to = row.to ? (row.to === "server" ? { x: sx } : lanes[row.to]) : { x: sx };
      const kind = row.kind ?? "meta";
      const parts = [];
      const noteLines = row.note ? wrap(row.note, noteW, F.small) : [];
      if (row.note) label(row.note, row.noteSrc ?? row.src, `row note ${ph.name} ${ri + 1}`);
      let h;
      if (row.type === "local") {
        const x0 = from.x - 8;
        const x1 = sx - 10;
        const ls = wrap(row.label, x1 - x0 - 20, F.small);
        h = Math.max(10 + ls.length * 18, 8 + noteLines.length * 17) + 6;
        parts.push(`<rect x="${x0}" y="${y + 3}" width="${x1 - x0}" height="${h - 8}" rx="6" fill="#ffffff" stroke="#8c959f" stroke-dasharray="4 3"/>`);
        ls.forEach((l, i) => parts.push(t(x0 + 10, y + 21 + i * 18, l, { size: F.small })));
        label(row.label, row.src, `row ${ph.name} ${ri + 1}`);
      } else {
        const ly = y + 15;
        const ay = y + 24;
        parts.push(t(from.x + 8, ly, row.label, { mono: true, size: F.mono, fill: C[kind], cls: "halo" }));
        label(row.label, row.src, `row ${ph.name} ${ri + 1}`);
        if (kind === "read") {
          parts.push(arrowSvg(from.x, to.x, ay, "meta", row._a, id + "q"));
          parts.push(arrowSvg(to.x, from.x, ay + 9, "read", row._a + 0.45, id + "d", true));
          if (row.via) {
            const vx = lanes[row.via].x;
            parts.push(`<rect class="${id}v" x="${vx - 7}" y="${ay + 3}" width="14" height="12" rx="2" fill="#dbeafe" stroke="${C.read}"/>`);
            arrowCss.push(showKF(`k${id}v`, [[row._a + 0.6, T - 0.3]], T, 0.15), `.${id}v{animation:k${id}v ${T}s linear infinite}`);
          }
          h = 40;
        } else if (kind === "cread") {
          parts.push(cacheRead(from.x, to.x, ay, row._a, id));
          h = 40;
        } else {
          parts.push(arrowSvg(from.x, to.x, ay, kind, row._a, id + "q"));
          h = 32;
        }
        if (row.also) {
          const af = lanes[row.also.from];
          const at = row.also.to ? lanes[row.also.to] ?? { x: sx } : { x: sx };
          const yy = y + h + 12;
          parts.push(t(af.x + 8, yy, row.also.label, { mono: true, size: F.mono, fill: C[row.also.kind ?? kind], cls: "halo" }));
          label(row.also.label, row.also.src ?? row.src, `row ${ph.name} ${ri + 1} (concurrent)`);
          if ((row.also.kind ?? kind) === "cread") {
            parts.push(cacheRead(af.x, at.x, yy + 8, row._a + 0.3, id + "a"));
            h += 33;
          } else if ((row.also.kind ?? kind) === "read") {
            parts.push(arrowSvg(af.x, at.x, yy + 8, "meta", row._a + 0.3, id + "a"));
            parts.push(arrowSvg(at.x, af.x, yy + 17, "read", row._a + 0.75, id + "b", true));
            h += 33;
          } else {
            parts.push(arrowSvg(af.x, at.x, yy + 8, row.also.kind ?? kind, row._a + 0.3, id + "a"));
            h += 24;
          }
        }
        h = Math.max(h, 8 + noteLines.length * 17);
      }
      noteLines.forEach((l, i) => parts.push(t(noteX, y + 15 + i * 17, l, { size: F.small, fill: C.soft })));
      // highlight band behind the row while it is "now"
      const hl = `<rect class="${id}n" x="${LEFT + 4}" y="${y}" width="${W - 14 - LEFT - 4}" height="${h}" rx="3" fill="${C.now}" opacity="0"/>`;
      anim.push(showKF(`k${id}n`, [[row._a, row._b]], T, 0.15), `.${id}n{animation:k${id}n ${T}s linear infinite}`);
      rowsSvg.push(hl);
      rowsSvg.push(`<g class="${id}">${parts.join("")}</g>`);
      anim.push(showKF(`k${id}`, [[row._a, T - 0.3]], T, 0.2), `.${id}{animation:k${id} ${T}s linear infinite}`);
      for (const tid of row.tree ?? []) {
        const ln = tree.find((x) => x.id === tid);
        if (!ln) throw new Error(`row ${row.label}: unknown tree id ${tid}`);
        ln._windows.push([row._a, row._b]);
      }
      if (row.timed) {
        timedTop ??= y;
        timedBot = y + h;
      }
      row._y = y;
      y += h + 6;
    });
    brackets.push({ ph, top: rowsTop, bot: y - 6, timedTop, timedBot, pi });
    y += 4;
  });
  const lifeBot = y;

  // ---- lifelines (under rows)
  const life = [];
  for (const l of spec.lanes) {
    life.push(`<line x1="${l.x}" y1="${headTop + nodeH}" x2="${l.x}" y2="${lifeBot}" stroke="${l.cache ? "#6e9bd1" : "#8c959f"}" stroke-width="${l.cache ? 1.5 : 1.2}" stroke-dasharray="${l.cache ? "2 3" : "5 4"}"/>`);
  }
  life.push(`<line x1="${sx}" y1="${lifeTop}" x2="${sx}" y2="${lifeBot}" stroke="${C.serverEdge}" stroke-width="3"/>`);

  // ---- tree lines with highlight while touched
  const treeSvg = [];
  for (const ln of tree) {
    if (ln._windows.length) {
      const hid = nid("th");
      treeSvg.push(`<rect class="${hid}" x="${sv.x0 + 6}" y="${ln._y - 13}" width="${W - 22 - sv.x0}" height="17" rx="3" fill="${C.now}" opacity="0"/>`);
      anim.push(showKF(`k${hid}`, ln._windows, T, 0.15), `.${hid}{animation:k${hid} ${T}s linear infinite}`);
    }
    treeSvg.push(t(sv.x0 + 12, ln._y, ln.path, { mono: true, size: F.mono }));
    label(ln.path, ln.src, "server tree");
    if (ln.note) {
      treeSvg.push(t(ln.noteX ?? sv.x0 + 12 + textW(ln.path, F.mono, true) + 12, ln._y, ln.note, { size: F.small, fill: C.soft }));
      label(ln.note, ln.src, "server tree");
    }
  }

  // ---- stopwatch column: one bracket per phase
  const brSvg = [];
  for (const b of brackets) {
    const { ph } = b;
    const gid = nid("b");
    const parts = [];
    if (ph.timed && b.timedTop != null) {
      const top = b.timedTop + 2;
      const bot = b.timedBot - 2;
      parts.push(`<path d="M${LEFT - 2} ${top} h-8 V${bot} h8" fill="none" stroke="${C.timed}" stroke-width="3"/>`);
      const cx = 28;
      const cy = top + 18;
      parts.push(`<circle cx="${cx}" cy="${cy}" r="13" fill="#fff" stroke="${C.timed}" stroke-width="2.5"/>`);
      parts.push(`<rect x="${cx - 3}" y="${cy - 19}" width="6" height="4" fill="${C.timed}"/>`);
      const hand = nid("hd");
      parts.push(`<line class="${hand}" x1="${cx}" y1="${cy}" x2="${cx}" y2="${cy - 10}" stroke="${C.timed}" stroke-width="2.5" stroke-linecap="round"/>`);
      anim.push(`.${hand}{transform-origin:${cx}px ${cy}px;animation:spin 2s linear infinite, k${hand} ${T}s linear infinite}`);
      anim.push(`@keyframes k${hand}{0%{opacity:.35}${pct(ph._t0, T)}{opacity:.35}${pct(ph._t0 + 0.1, T)}{opacity:1}${pct(ph._t1, T)}{opacity:1}${pct(ph._t1 + 0.1, T)}{opacity:.35}100%{opacity:.35}}`);
      parts.push(t(cx + 18, cy + 5, "TIMED", { size: F.small, bold: true, fill: C.timed }));
      label("TIMED", ph.src, `stopwatch ${ph.name}`);
      const ls = ph.timer ?? [];
      ls.forEach((l, i) => parts.push(t(14, cy + 30 + i * 17, l, { size: F.small, fill: C.timed })));
      if (ls.length) label(ls.join(" "), ph.timerSrc ?? ph.src, `stopwatch ${ph.name}`);
    } else {
      parts.push(`<path d="M${LEFT - 2} ${b.top + 2} h-8 V${b.bot - 2} h8" fill="none" stroke="#8c959f" stroke-width="1.5" stroke-dasharray="3 3"/>`);
      parts.push(t(14, b.top + 17, "untimed", { size: F.small, fill: C.soft }));
      label("untimed", ph.src, `bracket ${ph.name}`);
    }
    brSvg.push(`<g class="${gid}">${parts.join("")}</g>`);
    anim.push(showKF(`k${gid}`, [[ph._t0, T - 0.3]], T, 0.2), `.${gid}{animation:k${gid} ${T}s linear infinite}`);
  }

  // ---- what the numbers mean
  y = lifeBot + 8;
  const numTop = y;
  const numParts = [];
  numParts.push(t(20, y + 20, spec.numbersTitle, { size: F.body, bold: true }));
  label(spec.numbersTitle, spec.numbersSrc, "numbers box");
  let ny = y + 42;
  for (const n of spec.numbers) {
    const nameW = textW(n.name, F.mono, true);
    numParts.push(t(20, ny, n.name, { mono: true, size: F.mono, bold: true }));
    const ls = wrap(n.text, W - 60 - nameW, F.small);
    ls.forEach((l, i) => numParts.push(t(20 + nameW + 12, ny + i * 18, l, { size: F.small })));
    label(n.name, n.src, "numbers box");
    label(n.text, n.src, "numbers box");
    ny += Math.max(1, ls.length) * 18 + 6;
  }
  if (spec.footer) {
    for (const l of wrap(spec.footer, W - 40, F.small)) {
      numParts.push(t(20, ny + 4, l, { size: F.small, fill: C.soft }));
      ny += 18;
    }
    label(spec.footer, spec.footerSrc, "footer");
  }
  const numH = ny - numTop + 4;
  const H = Math.ceil(numTop + numH + 12);

  const style = [
    `.s{font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif}`,
    `.m{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono","DejaVu Sans Mono",monospace}`,
    `.b{font-weight:700}`,
    `.halo{paint-order:stroke;stroke:#ffffff;stroke-width:4px;stroke-linejoin:round}`,
    ...css,
    `@keyframes spin{to{transform:rotate(360deg)}}`,
    `@media (prefers-reduced-motion:no-preference){${anim.join("")}${arrowCss.join("")}}`,
  ].join("\n");

  const out = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-labelledby="ttl dsc">
<title id="ttl">${esc(spec.title)}</title>
<desc id="dsc">${esc(spec.desc)}</desc>
<style>
${style}
</style>
<rect x="1" y="1" width="${W - 2}" height="${H - 2}" rx="10" fill="${C.card}" stroke="${C.line}" stroke-width="2"/>
${svg.join("\n")}
${life.join("\n")}
${treeSvg.join("\n")}
${rowsSvg.join("\n")}
${brSvg.join("\n")}
<rect x="10" y="${numTop}" width="${W - 20}" height="${numH}" rx="6" fill="#f6f8fa" stroke="${C.line}"/>
${numParts.join("\n")}
</svg>
`;
  const timeline = steps.map((s) => ({
    t0: +s.a.toFixed(2), t1: +s.b.toFixed(2), phase: s.ph.name,
    step: s.kind === "head" ? "intro" : `${s.ri + 1}/${s.ph.rows.length}`,
  }));
  // One still per phase, at the middle of its last row, and one of the end hold.
  const checkpoints = spec.phases.map((ph) => {
    const last = ph.rows[ph.rows.length - 1];
    return +(last ? (last._a + last._b) / 2 : ph._t0 + 0.6).toFixed(1);
  });
  checkpoints.push(+((endHold[0] + endHold[1]) / 2).toFixed(1));
  return { svg: out, labels, T, H, timeline, checkpoints };
}

function main() {
  const args = parseArgs(process.argv.slice(2), "usage: node docs/benchmarks/figures/seq/build.mjs <name>...");
  let bad = 0;
  for (const name of args.names) {
    const spec = readSpec("seq", name);
    const checker = makeChecker(name);
    const whoInfo = readWho(spec.who, checker);
    const { svg, labels, T, H, timeline, checkpoints } = build(spec, checker, whoInfo);
    if (!finish({ style: "seq", name, svg, labels, width: W, height: H, loop: T, checkpoints, timeline, checker, who: spec.who, whoInfo })) bad++;
  }
  process.exit(bad ? 1 : 0);
}

main();
