// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// What the three figure styles share: the command line, the source checker, the
// `who` block that says who makes the calls, the kind glyphs and their legend, the
// text checks every figure must pass, and the writer of <name>.svg and
// <name>.labels.json.
//
// A style's build.mjs reads figures/<style>/spec/<name>.json, draws the SVG, and calls
// `finish`. Every text it draws goes through `label(text, sources, where)`, so
// <name>.labels.json lists each text, with its sources when the spec gives any.
//
// Sources. A text may cite any of:
//   facts:<claim path>  a claim of figure/<name>/explain.json, such as phases[2].span
//   computed:<how>      a value worked out from the code's defaults, with the exact
//                       computation, such as random.Random(0).shuffle(list(range(16)))

import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const FIGURES = dirname(fileURLToPath(import.meta.url));
export const BENCH = resolve(FIGURES, "..");
export const REPO = resolve(FIGURES, "../../..");
export const STYLES = ["map", "story", "seq"];
/** GitHub shows an image in a Markdown column at about this many CSS pixels. */
export const PAGE_PX = 880;
/** The smallest text any figure may render at PAGE_PX, in CSS pixels. */
export const MIN_PX = 12;

export const SANS = "system-ui,-apple-system,'Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif";
export const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/** Viewbox units of the smallest allowed font in a figure `width` units wide. */
export const minFont = (width) => Math.ceil(((MIN_PX * width) / PAGE_PX) * 10) / 10;

// Conservative width of sans text, calibrated on DejaVu Sans, the widest common
// fallback of system-ui, so wrapped lines do not overrun.
export function textWidth(s, size, mono = false) {
  if (mono) return String(s).length * size * 0.62;
  let w = 0;
  for (const ch of String(s)) w += /[MW]/.test(ch) ? 0.92 : /[mw]/.test(ch) ? 0.86 : /[A-Z0-9]/.test(ch) ? 0.7 : /[iljtf.,:;'| ()]/.test(ch) ? 0.36 : 0.6;
  return w * size;
}
export function wrapText(s, maxW, size, mono = false) {
  const out = [];
  let cur = "";
  for (const word of String(s).split(/\s+/)) {
    const next = cur ? `${cur} ${word}` : word;
    if (cur && textWidth(next, size, mono) > maxW) {
      out.push(cur);
      cur = word;
    } else cur = next;
  }
  if (cur) out.push(cur);
  return out;
}

// ---- command line -----------------------------------------------------------

/** `<name>...`: the names to build. Exits 2 with `usage` when there is none. */
export function parseArgs(argv, usage) {
  if (!argv.length) {
    console.error(usage);
    process.exit(2);
  }
  return { names: argv };
}

export const specPath = (style, name) => join(FIGURES, style, "spec", `${name}.json`);
export const readSpec = (style, name) => JSON.parse(readFileSync(specPath(style, name), "utf8"));

// ---- sources ----------------------------------------------------------------

function getPath(obj, path) {
  let cur = obj;
  for (const part of path.match(/[^.[\]]+/g) ?? []) {
    if (cur == null) return undefined;
    cur = cur[/^\d+$/.test(part) ? Number(part) : part];
  }
  return cur;
}

/**
 * A source checker for one benchmark. `check(src, where)` returns the source records
 * of the label, none when `src` is absent, and adds a problem for a facts path that
 * figure/<name>/explain.json lacks, a computed source without its computation, or
 * any other source, such as a file and line.
 */
export function makeChecker(name) {
  const explainFile = join(BENCH, "figure", name, "explain.json");
  const facts = existsSync(explainFile) ? JSON.parse(readFileSync(explainFile, "utf8")) : null;
  const problems = [];
  function check(src, where) {
    return [].concat(src ?? []).map((s) => {
      if (typeof s === "string" && s.startsWith("facts:")) {
        const p = s.slice(6);
        if (!facts) problems.push(`${where}: ${s} but figure/${name}/explain.json does not exist`);
        else if (getPath(facts, p) === undefined) problems.push(`${where}: facts path ${p} is not in figure/${name}/explain.json`);
        return { src: `explain.json:${p}` };
      }
      if (typeof s === "string" && s.startsWith("computed:")) {
        if (s.length < 16) problems.push(`${where}: ${s} needs its computation`);
        return { src: s };
      }
      problems.push(`${where}: bad source ${JSON.stringify(s)}, which is neither facts:<claim path> nor computed:<how>`);
      return { src: String(s) };
    });
  }
  return { check, problems, facts };
}

// ---- who makes the calls ----------------------------------------------------

/**
 * The kinds of caller. `tag` is the glyph's text, so a kind never rests on colour
 * alone, and `legend` is its legend entry. A kind says what the code runs, never a
 * guess: `gpu` only when the drawn defaults put the rank's tensors on a CUDA device.
 */
export const KINDS = {
  cpu: { tag: "CPU", name: "CPU process", legend: "CPU process: one PRISM rank making system calls", fill: "#0b5cad", radius: 2 },
  gpu: { tag: "GPU", name: "GPU process", legend: "GPU process: a rank whose tensors sit on a CUDA device", fill: "#9a3412", radius: 2 },
  agent: { tag: "AI", name: "AI coding agent", legend: "AI coding agent: replays a coding agent's file calls, no model runs", fill: "#6f42c1", radius: 99 },
  child: { tag: "CHILD", name: "child process", legend: "child process that a rank starts and waits for", fill: "#2f6f3e", radius: 2 },
};
/** How a caller runs relative to its rank's process. */
export const RUNS_AS = ["rank process", "forked process", "thread", "child process"];

// The one sentence every figure prints about what a rank is.
const RANK_IS = "One rank is one PRISM process: the launcher starts the same number of them on each node, and the code numbers ranks node by node from 0.";

/**
 * Check the `who` block and return its derived texts:
 *   { total, lines: [{text, src, bold}], callers: Map(id -> caller with line1, line2,
 *     full, tag, kind) , kinds: [kind keys in first-use order] }
 * A spec's `who`, where each `src` and `*_src` is optional and holds sources:
 *   nodes, ranks_per_node   the job the figure draws
 *   job_src                 sources of that job choice or its constraints
 *   agents_per_rank         when agents appear, the value the figure draws
 *   follows, follows_src    which ranks the figure follows, one sentence
 *   notes: [{text, src}]    device rules, threads, forks, children per rank
 *   callers: [{id, kind, rank | parent, follow?, name?, agent?, device?, runs_as?, src}]
 * Every style must draw each caller with follow: true; it may draw the others.
 */
export function readWho(who, checker, where = "who") {
  const problems = checker.problems;
  const bad = (msg) => problems.push(`${where}: ${msg}`);
  if (!who || typeof who !== "object") {
    bad("missing who block");
    return { total: 0, lines: [], callers: new Map(), kinds: [] };
  }
  const { nodes, ranks_per_node: rpn } = who;
  if (!Number.isInteger(nodes) || nodes < 1) bad("nodes must be a positive integer");
  if (!Number.isInteger(rpn) || rpn < 1) bad("ranks_per_node must be a positive integer");
  const total = nodes * rpn;
  const callers = new Map();
  const kinds = [];
  for (const c of who.callers ?? []) {
    const at = `${where} caller ${c.id}`;
    if (!c.id || callers.has(c.id)) bad(`caller id ${c.id} missing or repeated`);
    const kind = KINDS[c.kind];
    if (!kind) {
      bad(`caller ${c.id}: kind ${c.kind} is not one of ${Object.keys(KINDS).join(", ")}`);
      continue;
    }
    checker.check(c.src, at);
    let rank = c.rank;
    let node;
    const runsAs = c.runs_as ?? (c.kind === "child" ? "child process" : c.parent ? "thread" : "rank process");
    if (!RUNS_AS.includes(runsAs)) bad(`caller ${c.id}: runs_as ${runsAs} is not one of ${RUNS_AS.join(", ")}`);
    if (c.parent) {
      const parent = callers.get(c.parent);
      if (!parent) bad(`caller ${c.id}: parent ${c.parent} must be listed before it`);
      else {
        rank = parent.rank;
        node = parent.node;
      }
      if (c.rank !== undefined && c.rank !== rank) bad(`caller ${c.id}: rank ${c.rank} differs from its parent's rank ${rank}`);
    } else {
      if (c.kind === "child") bad(`caller ${c.id}: a child process needs a parent`);
      if (!Number.isInteger(rank) || rank < 0 || rank >= total) bad(`caller ${c.id}: rank ${rank} is not in 0..${total - 1}`);
      node = Math.floor(rank / rpn);
    }
    if (c.node !== undefined && c.node !== node) bad(`caller ${c.id}: node ${c.node}, but ranks fill nodes in blocks of ${rpn}, so rank ${rank} is on node ${node}`);
    if (c.kind === "gpu" && !c.device) bad(`caller ${c.id}: a GPU process needs device, such as "cuda:0"`);
    if (c.kind === "agent") {
      const per = who.agents_per_rank;
      if (!Number.isInteger(per) || per < 1) bad("agents need who.agents_per_rank");
      else if (!Number.isInteger(c.agent) || Math.floor(c.agent / per) !== rank) bad(`caller ${c.id}: agent ${c.agent} is not one of rank ${rank}'s agents at ${per} per rank`);
    }
    let line1;
    if (c.kind === "agent") line1 = `agent ${c.agent} (${runsAs === "rank process" ? "" : runsAs === "forked process" ? "forked by " : "thread of "}rank ${rank})`;
    else if (c.kind === "child") line1 = `${c.name} (child of rank ${rank})`;
    else if (runsAs === "thread") line1 = `${c.name ?? "thread"} (thread of rank ${rank})`;
    else line1 = `rank ${rank}`;
    if (c.name && c.kind !== "child" && runsAs !== "thread") bad(`caller ${c.id}: only child processes and threads take a name`);
    // A thread is not a process: "CPU thread", or "AI coding agent, a thread".
    const kindName = runsAs !== "thread" ? kind.name : c.kind === "agent" ? `${kind.name}, a thread` : kind.name.replace(" process", " thread");
    const line2 = `${kindName}${c.device ? ` (${c.device})` : ""} · node ${node}`;
    callers.set(c.id, { ...c, rank, node, runsAs, line1, line2, full: `${line1} · ${line2}`, tag: kind.tag, kindInfo: kind });
    if (!kinds.includes(c.kind)) kinds.push(c.kind);
  }
  if (!callers.size) bad("needs at least one caller");
  if (![...callers.values()].some((c) => c.follow)) bad("mark the callers the figure follows with follow: true");
  if (!who.follows) bad("needs follows, the ranks the figure follows");
  const lines = [
    { text: `Who calls: ${total} rank${total === 1 ? "" : "s"} = ${nodes} node${nodes === 1 ? "" : "s"} × ${rpn} rank${rpn === 1 ? "" : "s"} per node, the job this figure draws.`, src: who.job_src, bold: true },
    { text: RANK_IS },
    { text: who.follows, src: who.follows_src },
    ...(who.notes ?? []).map((n) => ({ text: n.text, src: n.src })),
  ];
  return { total, lines, callers, kinds, used: new Set() };
}

/** The caller `id` of `whoInfo`, or a problem when the spec names an unknown one. */
export function caller(whoInfo, id, checker, where) {
  const c = whoInfo.callers.get(id);
  whoInfo.used?.add(id);
  if (!c) checker.problems.push(`${where}: unknown caller ${id}; list it in who.callers`);
  return c ?? { line1: `? ${id}`, line2: "?", full: `? ${id}`, tag: "?", kindInfo: { fill: "#000", radius: 2, tag: "?" }, kind: "cpu", node: 0, rank: 0 };
}

/** The kind glyph: a filled badge with the kind's tag. Returns { svg, w, h }. */
export function glyph(kind, x, y, size, { thread = false } = {}) {
  const k = KINDS[kind] ?? { tag: "?", fill: "#000", radius: 2 };
  const h = Math.round(size * 1.3);
  const w = Math.round(textWidth(k.tag, size) * 1.05 + size * 0.8);
  const r = Math.min(k.radius, h / 2);
  const dash = thread ? ` stroke="#ffffff" stroke-width="1.5" stroke-dasharray="3 2"` : "";
  return {
    svg: `<g><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${k.fill}"${dash}/>` +
      `<text x="${x + w / 2}" y="${(y + h * 0.74).toFixed(1)}" font-family="${SANS}" font-size="${size}" font-weight="700" fill="#ffffff" text-anchor="middle">${esc(k.tag)}</text></g>`,
    w,
    h,
  };
}

/**
 * The "who calls" strip: the who lines, then one legend entry per kind that the figure
 * draws. Returns { svg, h }. `label` registers each text with its sources.
 */
export function whoStrip(whoInfo, { x, y, w, size, ink = "#1f2328", soft = "#3d444d", label, where = "who strip" }) {
  const parts = [];
  const lh = Math.round(size * 1.38);
  let yy = y + 8;
  parts.push(`<rect x="${x}" y="${y}" width="${w}" height="__H__" rx="6" fill="#f6f8fa" stroke="#d0d7de"/>`);
  for (const ln of whoInfo.lines) {
    label(ln.text, ln.src, where);
    for (const piece of wrapText(ln.text, w - 24, size)) {
      yy += lh;
      parts.push(`<text x="${x + 12}" y="${yy}" font-family="${SANS}" font-size="${size}" font-weight="${ln.bold ? 700 : 400}" fill="${ln.bold ? ink : soft}">${esc(piece)}</text>`);
    }
  }
  yy += Math.round(size * 0.6);
  let lx = x + 12;
  for (const kind of whoInfo.kinds) {
    const k = KINDS[kind];
    const g = glyph(kind, 0, 0, size);
    const entryW = g.w + 8 + textWidth(k.legend, size);
    if (lx + entryW > x + w - 12 && lx > x + 12) {
      lx = x + 12;
      yy += g.h + 6;
    }
    parts.push(glyph(kind, lx, yy, size).svg);
    parts.push(`<text x="${lx + g.w + 8}" y="${(yy + g.h * 0.74).toFixed(1)}" font-family="${SANS}" font-size="${size}" fill="${ink}">${esc(k.legend)}</text>`);
    label(k.legend, null, `${where} legend`);
    lx += entryW + 24;
  }
  yy += glyph("cpu", 0, 0, size).h + 10;
  const h = yy - y;
  parts[0] = parts[0].replace("__H__", String(h));
  return { svg: parts.join(""), h };
}

/** The caller's glyph and label lines, left-aligned at x. Returns { svg, h }. */
export function callerBlock(c, { x, y, w, size, bold = true, ink = "#1f2328", soft = "#3d444d", anchor = "start", extra = [], boldScale = 1 }) {
  const g = glyph(c.kind, 0, 0, size, { thread: c.runsAs === "thread" });
  const lh = Math.round(size * 1.3);
  const parts = [];
  // `boldScale` widens the measure of the bold name, for a box whose right edge it
  // must not cross; a centered label (seq) can spread a little past it.
  const lines1 = wrapText(c.line1, (w - g.w - 6) / boldScale, size);
  // The kind and the node go on one line when it fits, else one line each.
  const second = textWidth(c.line2, size) <= w ? [c.line2] : c.line2.split(" · ");
  const lines2 = [...second, ...extra].flatMap((s) => wrapText(s, w, size));
  let yy = y;
  if (anchor === "middle") {
    const width1 = g.w + 6 + Math.max(...lines1.map((l) => textWidth(l, size)));
    const x0 = x - width1 / 2;
    parts.push(glyph(c.kind, x0, yy, size, { thread: c.runsAs === "thread" }).svg);
    lines1.forEach((l, i) => parts.push(`<text x="${x0 + g.w + 6}" y="${(yy + g.h * 0.74 + i * lh).toFixed(1)}" font-family="${SANS}" font-size="${size}" font-weight="${bold ? 700 : 400}" fill="${ink}">${esc(l)}</text>`));
    yy += Math.max(g.h, lines1.length * lh) + 2;
    for (const l of lines2) {
      yy += lh;
      parts.push(`<text x="${x}" y="${yy - 4}" font-family="${SANS}" font-size="${size}" fill="${soft}" text-anchor="middle">${esc(l)}</text>`);
    }
  } else {
    parts.push(glyph(c.kind, x, yy, size, { thread: c.runsAs === "thread" }).svg);
    lines1.forEach((l, i) => parts.push(`<text x="${x + g.w + 6}" y="${(yy + g.h * 0.74 + i * lh).toFixed(1)}" font-family="${SANS}" font-size="${size}" font-weight="${bold ? 700 : 400}" fill="${ink}">${esc(l)}</text>`));
    yy += Math.max(g.h, lines1.length * lh) + 2;
    for (const l of lines2) {
      yy += lh;
      parts.push(`<text x="${x}" y="${yy - 4}" font-family="${SANS}" font-size="${size}" fill="${soft}">${esc(l)}</text>`);
    }
  }
  return { svg: parts.join(""), h: yy - y };
}

// ---- checks every figure passes --------------------------------------------

// Words that belong to how the docs were made, not to the benchmark.
const PROCESS_WORDS = /\b(review(?:s|ed|er|ers|ing)?|audit(?:s|ed|ing)?|audit rounds?|codex)\b/i;

/**
 * Problems that make `svg` not well-formed XML, which a browser shows as a broken
 * image: an unbalanced or misnested tag, an attribute that is not name="value" (an
 * unescaped quote ends a value early), or a bare `&` or `<` in text.
 */
export function xmlProblems(svg) {
  const problems = [];
  const stack = [];
  const body = svg.replace(/^\s*<\?xml[^>]*\?>/, "");
  const tag = /<(\/?)([A-Za-z][\w:.-]*)((?:\s+[A-Za-z_:][\w:.-]*="[^"<]*")*)\s*(\/?)>/y;
  let i = 0;
  while (i < body.length && problems.length < 5) {
    const lt = body.indexOf("<", i);
    const textPart = body.slice(i, lt < 0 ? body.length : lt);
    const amp = textPart.match(/&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[\da-fA-F]+);)/);
    if (amp) problems.push(`SVG is not well-formed XML: bare & near "${textPart.slice(Math.max(0, amp.index - 20), amp.index + 20)}"`);
    if (lt < 0) break;
    if (body.startsWith("<!--", lt)) {
      const end = body.indexOf("-->", lt);
      i = end < 0 ? body.length : end + 3;
      continue;
    }
    tag.lastIndex = lt;
    const m = tag.exec(body);
    if (!m) {
      problems.push(`SVG is not well-formed XML: bad tag or attribute near "${body.slice(lt, lt + 60)}"`);
      break;
    }
    for (const v of m[3].matchAll(/="([^"]*)"/g)) if (/&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[\da-fA-F]+);)/.test(v[1])) problems.push(`SVG is not well-formed XML: bare & in attribute of <${m[2]}>`);
    if (m[1]) {
      const open = stack.pop();
      if (open !== m[2]) problems.push(`SVG is not well-formed XML: </${m[2]}> closes <${open ?? "nothing"}>`);
    } else if (!m[4]) stack.push(m[2]);
    i = tag.lastIndex;
  }
  if (!problems.length && stack.length) problems.push(`SVG is not well-formed XML: <${stack[stack.length - 1]}> is never closed`);
  return problems;
}

/** Problems of the finished SVG and its labels; an empty list means it may ship. */
export function lintFigure(svg, labels, width) {
  const problems = [...xmlProblems(svg)];
  if (/<script/i.test(svg)) problems.push("SVG holds a script");
  if (/\son[a-z]+\s*=/i.test(svg)) problems.push("SVG holds an event handler attribute");
  if (/(?:href|src)\s*=\s*"(?!#)/i.test(svg)) problems.push("SVG links an external resource");
  if (/url\((?!#)/i.test(svg)) problems.push("SVG names an external url()");
  if (/@import/i.test(svg)) problems.push("SVG imports a style sheet");
  if (!/prefers-reduced-motion/.test(svg)) problems.push("SVG has no prefers-reduced-motion rule");
  const min = minFont(width);
  const sizes = new Set();
  for (const m of svg.matchAll(/font-size(?:="|:)\s*([\d.]+)/g)) if (Number(m[1]) + 1e-9 < min) sizes.add(m[1]);
  if (sizes.size) problems.push(`font sizes ${[...sizes].join(", ")} render below ${MIN_PX} px at ${PAGE_PX} px wide (minimum ${min} units)`);
  for (const l of labels) {
    const m = String(l.text).match(PROCESS_WORDS);
    if (m) problems.push(`${l.where}: "${m[0]}" names how the docs were made, not the benchmark`);
    if (/[—]/.test(l.text)) problems.push(`${l.where}: em dash in "${l.text.slice(0, 40)}"`);
  }
  return problems;
}

/** Problems when another style's spec of `name` has a different who block. */
export function whoSiblings(style, name, who) {
  const problems = [];
  const mine = JSON.stringify(who);
  for (const other of STYLES) {
    if (other === style || !existsSync(specPath(other, name))) continue;
    const theirs = readSpec(other, name).who;
    if (theirs !== undefined && JSON.stringify(theirs) !== mine) problems.push(`who differs from figures/${other}/spec/${name}.json; the three specs must hold the same who block`);
  }
  return problems;
}

/**
 * The sha256 of what a figure is drawn from: lib.mjs, the style's build.mjs, the spec,
 * and explain.json. It leaves out the code the figure describes, so a code change
 * does not restamp the figure.
 */
function inputsDigest(style, name) {
  const hash = createHash("sha256");
  for (const file of [join(FIGURES, "lib.mjs"), join(FIGURES, style, "build.mjs"), specPath(style, name), join(BENCH, "figure", name, "explain.json")]) {
    if (existsSync(file)) hash.update(`${relative(BENCH, file)}\0`).update(readFileSync(file)).update("\0");
  }
  return hash.digest("hex");
}

/**
 * Check and write one figure: <name>.svg and <name>.labels.json in figures/<style>/.
 * `checkpoints` are loop times worth a still frame. Returns true when it wrote.
 */
export function finish({ style, name, svg, labels, width, height, loop, checkpoints, timeline, checker, who, whoInfo }) {
  const missing = [...whoInfo.callers.values()].filter((c) => c.follow && !whoInfo.used.has(c.id)).map((c) => `caller ${c.id} has follow: true but the figure does not draw it`);
  const problems = [...checker.problems, ...missing, ...lintFigure(svg, labels, width), ...whoSiblings(style, name, who)];
  if (problems.length) {
    console.error(`${style}/${name}: ${problems.length} problem(s)`);
    for (const p of problems) console.error(`  ${p}`);
    return false;
  }
  const dir = join(FIGURES, style);
  writeFileSync(join(dir, `${name}.svg`), svg);
  const listed = labels.map(({ sources, ...rest }) => (sources.length ? { ...rest, sources } : rest));
  const doc = { name, style, inputs_sha256: inputsDigest(style, name), loop_s: loop, checkpoints, ...(timeline ? { timeline } : {}), labels: listed };
  writeFileSync(join(dir, `${name}.labels.json`), `${JSON.stringify(doc, null, 1)}\n`);
  console.log(`${style}/${name}: ${width}x${height}, loop ${loop} s, ${labels.length} labels, ${(svg.length / 1024).toFixed(1)} KiB`);
  return true;
}
