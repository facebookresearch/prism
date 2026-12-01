// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Check that every built explainer file is what the builders make from its inputs.
//
//   node docs/benchmarks/_shared/check.mjs [--repo DIR]
//
// Copies docs/benchmarks to a temp dir without its built files (the pages, index.md,
// and each figure's SVG and labels), rebuilds every figure and page there, and lists
// each built file that differs from the committed one or exists on one side only.
// Exits 1 when it lists one. It writes nothing under docs/benchmarks and needs no
// browser. DIR is the repo whose code holds the names the pages give, by default this
// one.

import { spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BENCH, REPO, STYLES } from "../figures/lib.mjs";

/** The built files under `root`, relative to it. */
function built(root) {
  const pages = readdirSync(root).filter((f) => f.endsWith(".md") && f !== "README.md");
  const figures = STYLES.flatMap((style) =>
    readdirSync(join(root, "figures", style))
      .filter((f) => f.endsWith(".svg") || f.endsWith(".labels.json"))
      .map((f) => join("figures", style, f)),
  );
  return [...pages, ...figures];
}

const argv = process.argv.slice(2);
const ri = argv.indexOf("--repo");
const repo = ri >= 0 ? argv[ri + 1] : REPO;
const tmp = mkdtempSync(join(tmpdir(), "prism-explainers-"));
const copy = join(tmp, "docs", "benchmarks");
cpSync(BENCH, copy, { recursive: true });
for (const f of built(copy)) rmSync(join(copy, f));
for (const style of STYLES) rmSync(join(copy, "figures", style, "frames"), { recursive: true, force: true });

const names = [...new Set(STYLES.flatMap((style) => readdirSync(join(copy, "figures", style, "spec")).map((f) => f.replace(/\.json$/, ""))))].sort();
const run = (args) => spawnSync(process.execPath, args, { stdio: ["ignore", "ignore", "inherit"] }).status === 0;
let ok = run([join(copy, "figures", "render.mjs"), ...names]);
ok = run([join(copy, "_shared", "build.mjs"), "--all", "--repo", repo]) && ok;

const differ = [...new Set([...built(BENCH), ...built(copy)])].sort().filter((f) => {
  const [a, b] = [join(BENCH, f), join(copy, f)];
  return !existsSync(a) || !existsSync(b) || !readFileSync(a).equals(readFileSync(b));
});
rmSync(tmp, { recursive: true });
for (const f of differ) console.error(`stale: docs/benchmarks/${f}`);
if (differ.length) console.error("Rebuild them: node docs/benchmarks/figures/render.mjs <name>..., then node docs/benchmarks/_shared/build.mjs --all");
process.exit(ok && !differ.length ? 0 : 1);
