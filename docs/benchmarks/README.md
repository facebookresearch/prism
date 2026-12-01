# Benchmark explainers

This directory holds code-grounded explainers of the registered benchmarks. [index.md](index.md) lists every benchmark, with or without an explainer. Each explainer says what the benchmark measures, whether it runs on CPU or GPU, its phases and what each timed span holds, what each number means, which workloads it characterizes, and a worked example at 32 nodes. Where a number can read as more than it is, such as a listing the client cache can serve, "What the numbers mean" ends with caveats. An explainer names no line of code. When the scenario code changes, read the claims that describe it and fix each one that the change made false.

The benchmark page `src/prism_bench/scenarios/docs/<name>.md` is still the reference for running a benchmark. An explainer is for reading and checking the code behind it.

## Files

| Path | What it is |
| --- | --- |
| `<name>.md` | The explainer. After the summary it links the benchmark page, then gives What it measures, the three figures of `figures/`, and the other sections below. |
| `figures/{map,story,seq}/<name>.svg` | The three labeled figures: "Where things are" (system map), "Phase by phase" (storyboard), and "Every call in order" (sequence diagram). Each is built from `figures/<style>/spec/<name>.json`, and `<name>.labels.json` beside it lists every text with the claim of `explain.json` or the computation it comes from, when the spec names one. [figures/BUILDER.md](figures/BUILDER.md) says how to draw them. |
| `figure/<name>/explain.json` | The facts of the explainer. They follow `_shared/explain.schema.json`, and the page is built from them. |
| `_shared/explain.schema.json` | The JSON Schema of `explain.json`. |
| `_shared/build.mjs` | Builds `<name>.md` from `explain.json`, and with `--all` also `index.md`. |
| `_shared/benchmarks.json` | Every registered benchmark with its family, in index order. `python tools/gen_docs.py` writes it, and `index.md` is built from it. |
| `_shared/check.mjs` | Rebuilds every page, figure, and labels file in a temp dir and lists each committed one that differs. CI runs it. |

## Sections

Each page has these sections, in this order:

1. What it measures
2. The three figures of `figures/`: Where things are, Phase by phase, and Every call in order
3. Runs on
4. Phases and what is timed
5. What the numbers mean
6. Workloads it characterizes
7. At 32 nodes (inferred). The numbers come only from the code's defaults and arithmetic. They are not measurements.

## Rebuild a page

You need Node.js 20.10 or later, and a Chrome or Chromium binary to capture still frames of the figures. Set `NODE` to the Node binary and `CHROME_PATH` to the browser when they are not on `PATH`. Run these commands from the repository root.

1. Draw the three figures of one benchmark, as [figures/BUILDER.md](figures/BUILDER.md) says:

   ```bash
   $NODE docs/benchmarks/figures/render.mjs metadata.create --frames
   ```

2. Build the explainer of one benchmark, several, or all of them. With `--all` the script also rebuilds `index.md`:

   ```bash
   $NODE docs/benchmarks/_shared/build.mjs metadata.create
   $NODE docs/benchmarks/_shared/build.mjs --all
   ```

   The build stops with a list of problems when `explain.json` does not follow the schema.

3. Open the still frames and the page and look at them.
4. Check that every built file is fresh. The check needs no browser, writes nothing under `docs/benchmarks`, and exits 1 naming each stale file:

   ```bash
   $NODE docs/benchmarks/_shared/check.mjs
   ```

## Write an explainer

1. Read the scenario class, its benchmark page in `src/prism_bench/scenarios/docs/`, and the code it calls. Write `figure/<name>/explain.json` from the code. In a claim, call that page the benchmark page, which the explainer links under its summary. Name a plan by its file, such as `examples/plans/git-clone.yaml`, and call `sites/slurm.yaml` the shipped Slurm site profile. Call the interview of `prism remote site` the site interview. Write the ranks per node that a site profile sets as `launch.ranks_per_node` and its page cache drop as the site's `cache_drop` hook, after the fields that [docs/site-profiles.md](../site-profiles.md) names. `tests/unit/test_benchmark_docs.py` fails when a file that git tracks, other than this README, calls that page the scenario page or another name in a form that `SCENARIO_PAGE` there matches, such as a plural. `tests/unit/test_explainer_check.py` fails when a page lacks that link, or when a claim says just the doc or the page, or its doc or page. It fails on each other name that `OTHER_NAMES` there lists, such as recipe, site file, the template, Slurm interview, a `ranks_per_node` with no `.` or `{` before it, and a drop hook or a site's hook. It fails on the `name` of a shipped plan alone or in a shorter path to its file, such as `plans/git-clone.yaml`. It fails when a claim names a plan file that does not run the benchmark. It fails when a claim says that no plan runs the benchmark, in a form that `NO_PLAN` there matches, such as no shipped plan runs, while a shipped plan does. It also fails when a claim speaks of the shipped plans, in a form that `SHIPPED_PLANS` there matches, and leaves out the file of one that runs the benchmark. It checks no other claim about a plan, such as the params or ranks that a plan sets, so read each one against its plan.
2. Write the three specs and draw the figures as [figures/BUILDER.md](figures/BUILDER.md) says.
3. Build the page as above.
