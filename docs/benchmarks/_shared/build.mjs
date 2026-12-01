// Copyright (c) Meta Platforms, Inc. and affiliates.
// SPDX-License-Identifier: MIT
// Build benchmark explainers: for each name, check figure/<name>/explain.json against
// explain.schema.json and the names its text gives against the code, and write
// <name>.md. With --all, also write index.md, one row per registered benchmark.
//
//   node docs/benchmarks/_shared/build.mjs <name>... | --all  [--from DIR] [--repo REPO]
//
// DIR defaults to docs/benchmarks, and REPO, the repo whose code must hold those names,
// to this one. After the summary, a page links its benchmark page and gives What it
// measures, then shows each figure of FIGURE_SECTIONS whose figures/<style>/<name>.svg
// exists, map, story, then seq, each under its heading and caption, then gives the
// other sections of SECTIONS.

import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const SCHEMA = JSON.parse(readFileSync(join(HERE, "explain.schema.json"), "utf8"));

// The section headings, in page order.
const SECTIONS = [
  ["measures", "What it measures"],
  ["runs-on", "Runs on"],
  ["phases", "Phases and what is timed"],
  ["metrics", "What the numbers mean"],
  ["workloads", "Workloads it characterizes"],
  ["at-32", "At 32 nodes (inferred)"],
];

// The three figure sections, in page order: style, heading, and how to read it. Each
// shows figures/<style>/<name>.svg when it exists (docs/benchmarks/figures/BUILDER.md).
const FIGURE_SECTIONS = [
  ["map", "Where things are", "Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch."],
  ["story", "Phase by phase", "One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed."],
  ["seq", "Every call in order", "Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names."],
];

// Shown first in "At 32 nodes" when the page has figures, so their job and this one do not read as two answers.
const FIGURE_SCALE = "The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.";

const RUNS_ON = { cpu: "CPU", gpu: "GPU", either: "CPU or GPU" };

// A small validator for the JSON Schema keywords explain.schema.json uses, so the schema
// file is the one source of the rules. Pushes one "path: problem" string per problem.
function validate(value, schema, path, problems) {
  if (schema.$ref) {
    const target = schema.$ref.replace("#/$defs/", "");
    const { $ref, ...rest } = schema;
    validate(value, SCHEMA.$defs[target], path, problems);
    if (Object.keys(rest).length) validate(value, rest, path, problems);
    return;
  }
  if ("const" in schema && value !== schema.const) problems.push(`${path}: must be ${JSON.stringify(schema.const)}`);
  if (schema.enum && !schema.enum.includes(value)) problems.push(`${path}: must be one of ${schema.enum.join(", ")}`);
  const type = Array.isArray(value) ? "array" : value === null ? "null" : typeof value;
  if (schema.type && schema.type !== type) {
    problems.push(`${path}: must be ${schema.type}, not ${type}`);
    return;
  }
  if (type === "string") {
    if (schema.minLength && value.length < schema.minLength) problems.push(`${path}: must not be empty`);
    if (schema.pattern && !new RegExp(schema.pattern).test(value)) problems.push(`${path}: ${JSON.stringify(value)} does not match ${schema.pattern}`);
  }
  if (type === "array") {
    if (schema.minItems && value.length < schema.minItems) problems.push(`${path}: needs at least ${schema.minItems} item(s)`);
    if (schema.items) value.forEach((item, index) => validate(item, schema.items, `${path}[${index}]`, problems));
  }
  if (type === "object") {
    for (const key of schema.required ?? []) if (!(key in value)) problems.push(`${path}: missing ${key}`);
    for (const [key, item] of Object.entries(value)) {
      if (schema.properties?.[key]) validate(item, schema.properties[key], `${path}.${key}`, problems);
      else if (schema.additionalProperties === false) problems.push(`${path}: unknown field ${key}`);
    }
  }
}

/** Throw an Error listing every way `explain` breaks explain.schema.json. */
function checkExplain(explain) {
  const problems = [];
  validate(explain, SCHEMA, "explain", problems);
  if (problems.length) throw new Error(`explain facts break explain.schema.json:\n  ${problems.join("\n  ")}`);
  return explain;
}

// A backticked snake_case or _private Python name, which a text may give as name().
const NAME = /`(_?[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]*)+|_[A-Za-z][A-Za-z0-9]*)(?:\(\))?`/g;
let codeWords = null;

/**
 * Push one problem per name a text of `node` gives that no file of src/, tools/,
 * tests/, or docs/ outside the explainers holds in `repo`. A name of another program,
 * such as torch's, is written qualified, as `Planner.create_global_plan`.
 */
function nameProblems(node, path, repo, problems) {
  if (Array.isArray(node)) {
    node.forEach((item, i) => nameProblems(item, `${path}[${i}]`, repo, problems));
  } else if (node !== null && typeof node === "object") {
    for (const [key, value] of Object.entries(node)) nameProblems(value, `${path}.${key}`, repo, problems);
  } else if (typeof node === "string") {
    for (const [, word] of node.matchAll(NAME)) {
      codeWords ??= new Set(execFileSync("git", ["-C", repo, "grep", "-hoE", "[A-Za-z_][A-Za-z0-9_]*", "--", "src", "tools", "tests", "docs", ":!docs/benchmarks"], { encoding: "utf8", maxBuffer: 1 << 30 }).split("\n"));
      if (!codeWords.has(word)) problems.push(`${path}: \`${word}\` is in no file of src, tools, tests, or docs`);
    }
  }
}

// Markdown: table cells escape pipes and drop newlines; prose keeps its backticks.
const cell = (text) => String(text ?? "").replace(/\|/g, "\\|").replace(/\n+/g, " ");
const claimMd = (text) => `- ${text}`;
const tableMd = (head, rows) => [`| ${head.join(" | ")} |`, `| ${head.map(() => "---").join(" | ")} |`, ...rows.map((r) => `| ${r.map(cell).join(" | ")} |`)].join("\n");

/** Return the Markdown page for one benchmark, with the figures of `figures`, styles of FIGURE_SECTIONS. */
function explainerMarkdown(explain, figures) {
  const e = checkExplain(explain);
  const a = e.at_32_nodes;
  const parts = {
    measures: [e.measures.summary, `**One op:** ${e.measures.op}`, ...(e.measures.details?.length ? [e.measures.details.map(claimMd).join("\n")] : [])],
    "runs-on": [`**${RUNS_ON[e.runs_on.kind]}.** ${e.runs_on.summary}`, e.runs_on.requirements.map(claimMd).join("\n")],
    phases: [
      tableMd(
        ["#", "Phase", "Timed", "Inside the timed span", "Outside the span"],
        e.phases.map((p, i) => [i + 1, `\`${p.name}\`${p.op ? ` (op: ${p.op})` : ""}`, p.timed ? "timed" : "untimed", p.span, p.outside ?? ""]),
      ),
    ],
    metrics: [
      tableMd(["Metric", "Formula", "Unit", "How to read it"], e.metrics.map((m) => [`\`${m.name}\``, m.formula, m.unit, m.read])),
      ...(e.caveats?.length ? ["**Caveats**", e.caveats.map(claimMd).join("\n")] : []),
    ],
    workloads: [e.workloads.map((w) => `- **${w.name}.** ${w.why}`).join("\n")],
    "at-32": [
      "_Inferred from the code's defaults and arithmetic. These are not measurements._",
      "**Assumptions**",
      a.assumptions.map(claimMd).join("\n"),
      tableMd(["Quantity", "Arithmetic", "Value"], a.rows.map((r) => [r.quantity, r.expression, `**${r.value}**`])),
      a.reading,
    ],
  };
  const drawn = FIGURE_SECTIONS.filter(([style]) => figures.includes(style));
  const figure = drawn.flatMap(([style, heading, caption]) => [`## ${heading}`, caption, `![${heading}: ${e.title}](figures/${style}/${e.name}.svg)`]);
  if (drawn.length) parts["at-32"].unshift(FIGURE_SCALE);
  const benchmarkPage = `The [benchmark page](../../src/prism_bench/scenarios/docs/${e.name}.md) is the reference for running this benchmark.`;
  const lines = [`# ${e.name}: ${e.title}`, e.one_liner, benchmarkPage];
  for (const [id, heading] of SECTIONS) {
    lines.push(`## ${heading}`, ...parts[id]);
    if (id === "measures") lines.push(...figure);
  }
  return `${lines.join("\n\n")}\n`;
}

/** Return index.md: one row per benchmark of _shared/benchmarks.json, which tools/gen_docs.py writes, in its order. */
function indexMarkdown(root) {
  const rows = JSON.parse(readFileSync(join(root, "_shared", "benchmarks.json"), "utf8")).map(({ name, family: fam }) => {
    const path = join(root, "figure", name, "explain.json");
    const e = existsSync(path) ? checkExplain(JSON.parse(readFileSync(path, "utf8"))) : null;
    if (!e) return `| \`${name}\` | | ${fam} | | No explainer yet | |`;
    const thumb = existsSync(join(root, "figures", "map", `${name}.svg`)) ? `<a href="${name}.md"><img src="figures/map/${name}.svg" width="160" alt="System map of ${name}"></a>` : "";
    const workloads = e.workloads.map((w) => w.name).filter((w) => !/^Not\b/.test(w));
    return `| [\`${name}\`](${name}.md) | ${thumb} | ${fam} | ${RUNS_ON[e.runs_on.kind]} | ${cell(e.title)} | ${cell(workloads.join("; "))} |`;
  });
  const howToRead = [
    "Each explainer is written from the scenario code.",
    "Each page draws one run at the default params three ways: **Where things are** (callers, the storage under test, and the file tree, step by step), **Phase by phase** (one panel per phase), and **Every call in order** (one arrow per system call). Each figure opens with a **Who calls** strip that gives the example job as nodes x ranks per node, says that one rank is one PRISM process, and names the ranks it follows. Each caller has a badge for its kind: `CPU` is a rank process that makes its own system calls, `GPU` is a rank process whose tensors sit on a CUDA device, `AI` is a simulated AI coding agent, and `CHILD` is a process a rank starts and waits for, such as `git` or `tar`.",
    "**Runs on** says whether a benchmark needs a GPU. Most benchmarks are CPU-only Python and POSIX calls. The DCP checkpoint benchmarks run on CPU tensors or on CUDA devices with `device`.",
    "**Phases and what is timed** is the part to read first when you doubt a number: only the work inside a timed span counts in latency, and only the phase window counts in a rate.",
    "**What the numbers mean** gives each record field, then, under **Caveats**, what can make a number read as more than it is on some targets or params.",
    "**At 32 nodes (inferred)** works out the default params at 32 nodes with 8 ranks per node, by arithmetic only. It is not a measurement and holds no performance number.",
    "Each explainer links its benchmark page, `src/prism_bench/scenarios/docs/<name>.md`, which is still the reference for running a benchmark.",
  ];
  const lines = [
    "# Benchmark explainers",
    "One code-grounded explainer per benchmark: what it measures, CPU or GPU, what each timed span holds, what each number means, which workloads it characterizes, and a worked example at 32 nodes.",
    "## How to read these",
    howToRead.map((t) => `- ${t}`).join("\n"),
    "## Benchmarks",
    ["| Benchmark | Map | Family | Runs on | What it measures | Workloads it characterizes |", "| --- | --- | --- | --- | --- | --- |", ...rows].join("\n"),
  ];
  return `${lines.join("\n\n")}\n`;
}

const argv = process.argv.slice(2);
const at = argv.indexOf("--from");
const root = resolve(at >= 0 ? argv.splice(at, 2)[1] : join(HERE, ".."));
const ri = argv.indexOf("--repo");
const repo = resolve(ri >= 0 ? argv.splice(ri, 2)[1] : join(HERE, "../../.."));
const all = argv.includes("--all");
const names = all ? (existsSync(join(root, "figure")) ? readdirSync(join(root, "figure")) : []).filter((n) => existsSync(join(root, "figure", n, "explain.json"))).sort() : argv;
if (!names.length) {
  console.error("usage: node docs/benchmarks/_shared/build.mjs <name>... | --all [--from DIR]");
  process.exit(2);
}

let failed = 0;
for (const name of names) {
  try {
    const explain = JSON.parse(readFileSync(join(root, "figure", name, "explain.json"), "utf8"));
    if (explain.name !== name) throw new Error(`explain.json names ${explain.name}, not ${name}`);
    const problems = [];
    nameProblems(checkExplain(explain), "explain", repo, problems);
    if (problems.length) throw new Error(`names the code lacks:\n  ${problems.join("\n  ")}`);
    const figures = FIGURE_SECTIONS.map(([style]) => style).filter((style) => existsSync(join(root, "figures", style, `${name}.svg`)));
    writeFileSync(join(root, `${name}.md`), explainerMarkdown(explain, figures));
    console.log(`wrote ${name}.md`);
  } catch (error) {
    failed++;
    console.error(`${name}: ${error.message}`);
  }
}
if (all && !failed) {
  writeFileSync(join(root, "index.md"), indexMarkdown(root));
  console.log("wrote index.md");
}
process.exit(failed ? 1 : 0);
