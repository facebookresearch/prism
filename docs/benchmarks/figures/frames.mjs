// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Capture still frames of a figure at chosen loop times, so a person can look at it.
//
//   node docs/benchmarks/figures/frames.mjs <style> <name> [t,t,...] [--width 880]
//
// Without times it uses the `checkpoints` of <style>/<name>.labels.json, which the
// build writes, and it always adds the reduced-motion frame. It writes
// <style>/frames/<name>-tNN.png (NN = tenths of a second) and <name>-reduced.png,
// which git ignores. The browser is CHROME_PATH, else PRISM_CHROME, else the first of
// chromium, chromium-browser, google-chrome, and google-chrome-stable on PATH.
//
// The SVG is inlined into a throwaway page whose script pauses every CSS animation at
// t, because a headless screenshot of an <img> cannot be seeked. The page scales the
// SVG to --width CSS px, the width GitHub gives an image in a Markdown column.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { FIGURES, PAGE_PX, STYLES } from "./lib.mjs";

function findChrome() {
  for (const env of ["CHROME_PATH", "PRISM_CHROME"]) if (process.env[env]) return process.env[env];
  for (const bin of ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"]) {
    for (const dir of (process.env.PATH ?? "").split(delimiter)) if (dir && existsSync(join(dir, bin))) return join(dir, bin);
  }
  return null;
}

const args = process.argv.slice(2);
const wi = args.indexOf("--width");
const width = wi >= 0 ? Number(args.splice(wi, 2)[1]) : PAGE_PX;
const [style, name, times] = args;
const chrome = findChrome();
if (!STYLES.includes(style) || !name || !chrome) {
  console.error(`usage: node frames.mjs <${STYLES.join("|")}> <name> [t,t,...] [--width N]  (set CHROME_PATH when no browser is on PATH)`);
  process.exit(2);
}
const dir = join(FIGURES, style);
let svg = readFileSync(join(dir, `${name}.svg`), "utf8");
const doc = JSON.parse(readFileSync(join(dir, `${name}.labels.json`), "utf8"));
const list = times ? times.split(",").map(Number) : doc.checkpoints ?? [];
const [, vw, vh] = svg.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/).map(Number);
const height = Math.ceil((vh * width) / vw);
svg = svg.replace(/width="[\d.]+" height="[\d.]+"/, `width="${width}" height="${height}"`);
mkdirSync(join(dir, "frames"), { recursive: true });
const tmp = mkdtempSync(join(tmpdir(), "prism-frames-"));

function shoot(page, out) {
  const file = join(tmp, "page.html");
  writeFileSync(file, page);
  execFileSync(chrome, ["--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", `--window-size=${width},${height}`,
    "--virtual-time-budget=500", `--screenshot=${out}`, `file://${file}`], { stdio: ["ignore", "ignore", "ignore"], timeout: 60000 });
  console.log(out);
}
for (const t of list) {
  const page = `<!doctype html><html><body style="margin:0;background:#ffffff">${svg}
<script>for (const a of document.getAnimations()) { a.pause(); a.currentTime = ${t * 1000}; }</script></body></html>`;
  shoot(page, join(dir, "frames", `${name}-t${String(Math.round(t * 10)).padStart(3, "0")}.png`));
}
// Reduced motion: the same SVG with its motion rules switched the way a reader who
// asks for reduced motion gets them.
const reduced = svg
  .replace(/@media \(prefers-reduced-motion:\s*no-preference\)/g, "@media (max-width:1px)")
  .replace(/@media \(prefers-reduced-motion:\s*reduce\)/g, "@media all");
shoot(`<!doctype html><html><body style="margin:0;background:#ffffff">${reduced}</body></html>`, join(dir, "frames", `${name}-reduced.png`));
rmSync(tmp, { recursive: true });
