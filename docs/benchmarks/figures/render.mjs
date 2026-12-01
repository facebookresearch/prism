// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Build the three figures of each benchmark, and with --frames capture their stills.
//
//   node docs/benchmarks/figures/render.mjs <name>... [--frames]
//
// Runs map, story, and seq build.mjs for each name whose spec exists, in that order,
// then with --frames runs frames.mjs for each figure that built. Exits 1 when any
// build or capture fails, after trying them all.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import { FIGURES, STYLES, specPath } from "./lib.mjs";

const argv = process.argv.slice(2);
const frames = argv.includes("--frames");
const names = argv.filter((a) => a !== "--frames");
if (!names.length) {
  console.error("usage: node docs/benchmarks/figures/render.mjs <name>... [--frames]");
  process.exit(2);
}
const run = (args) => spawnSync(process.execPath, args, { stdio: "inherit" }).status === 0;
let bad = 0;
for (const name of names) {
  for (const style of STYLES) {
    if (!existsSync(specPath(style, name))) {
      console.error(`${style}/${name}: no spec at figures/${style}/spec/${name}.json`);
      bad++;
      continue;
    }
    if (!run([join(FIGURES, style, "build.mjs"), name])) {
      bad++;
      continue;
    }
    if (frames && !run([join(FIGURES, "frames.mjs"), style, name])) bad++;
  }
}
process.exit(bad ? 1 : 0);
