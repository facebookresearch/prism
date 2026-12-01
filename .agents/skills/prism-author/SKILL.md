---
name: prism-author
description: Turn a workload description into a new PRISM scenario that passes its contract. Use when the user says "add a scenario", "write a benchmark for", "new prism scenario", "benchmark this workload", or "turn this workload into a benchmark", or describes a filesystem access pattern that no registered scenario runs.
---

# Author a PRISM scenario

A scenario is the code that times one workload's ops. [How to add a scenario](../../../AGENTS.md#how-to-add-a-scenario) in AGENTS.md gives every step from the scaffold, `python tools/new_scenario.py <family.leaf> --json`, through the gates. Follow those steps in order. B1 to B10 of [Part 6 of REVIEW.md](../../../REVIEW.md#part-6-benchmarks) set the bar for a new scenario, including B8's records and cross-check. This skill explains how to turn the user's workload into ops, when to ask the user, and how to fix each check that `python tools/check_scenario.py <family.leaf> --json` fails.

Run every command below from the directory that holds PRISM's `AGENTS.md`, with the dev tools on `PATH` and after `export PYTHONPATH=$PWD/src`, so that `prism`, the tools, and `pytest` import the scenario you write. In a clone, `make` installs the tools into `.venv`, and `. .venv/bin/activate` puts them on `PATH`.

## When to use

The user describes a workload, and no registered scenario expresses its op.

## When not to use

- The user wants to qualify a mount, or a registered scenario covers the workload. Follow `.agents/skills/prism-qualify/SKILL.md`.
- The checker cannot see the op's IO because a library or an external tool does it, as with torch's own file objects, SQLite, or a tool timed with `rec.external`. Such a scenario needs an `exempt` row in `tests/fixtures/scenario_contract.json`, which `test_exempt_set` pins. Stop and tell the user that a human must write it. When the op is one child process, the checker supports timing it with `run_child`, as the `child` row of [Fix a failing check](#fix-a-failing-check) says.

## Turn the workload into ops

1. Restate the workload as ops, one line per phase, such as "one op is open, write `file_size` bytes, fsync, close". Ask the questions in [Ask the user](#ask-the-user) that the description leaves open.

2. Look for a registered scenario that already does it:

   ```bash
   prism list --json
   prism describe <candidate> --json
   ```

   If one scenario's params express every line of item 1, stop and follow `.agents/skills/prism-qualify/SKILL.md` to write a plan.

3. Otherwise follow "How to add a scenario". Write the op line as `op_unit`. Use the answers to questions 2 and 3 to mark each count or size param in `param_scale` as `per_rank` when each rank does the work whole, or `total` when the ranks split it.

4. Change the literal `PhaseShape` in the test the scaffold wrote, `tests/unit/test_<family>_<leaf>.py`, to the op from item 1. Its `calls_per_op` must match the line for that phase.

## Ask the user

Ask only the questions the user's description leaves open, in this order. Write every answer into the module docstring.

1. What is one op, the unit each latency sample describes? For example "open, read the whole file, close".
2. How many files per rank, of what sizes, in what directory shape?
3. Does each rank use its own files, or do ranks share them?
4. Should the cache be cold, warm, or as is before the measured phase?
5. Which durability ends a write op, `fsync`, `close`, or `none`?
6. Fixed work, or a time bound through `duration_s`?
7. The name, `<family>.<leaf>`.

Rank counts, targets, and repeats are plan questions. Leave them to `prism-qualify`.

- Ask the user for a scratch directory `$T` on tmpfs or on the storage they care about, never a path inside this repo. Every command below writes its output under `$T`.
- B8 of REVIEW.md asks for records from two filesystems and a comparison with an independent tool. Ask the user for a scratch directory on a second filesystem, or tell them the change still owes those records.
- Ask the user before you add a row to `tests/fixtures/scale_exempt.json`. B15 of REVIEW.md says what the row holds.

## Fix a failing check

Each check prints one detail line with the observed and the wanted values. Change what the row says, then run `python tools/check_scenario.py <family.leaf> --json` again.

| check | change |
| --- | --- |
| `params` | Make `Params` a `ParamsBase` subclass, and give each field the detail names a docstring. |
| `version` | Declare `version: ClassVar[int] = 1` on the scenario class. |
| `docs` | Run `python tools/gen_docs.py`. When it exits 1 naming a page, write that page, as step 10 of How to add a scenario says. |
| `lifecycle` | The run failed. Fix the error kind and message the detail quotes. Every check after it is `n/a` until it passes. |
| `clean` | Make `teardown` remove each path the detail lists, and `release` close each fd still open, or pass it to `ctx.defer_close`. Write only under `ctx.workdir`. |
| `reads` | Make `verify` read the path the detail names, or leave it out of `ctx.read_set("verify", ...)` in `setup`. |
| `window` | Something other than storage calls and `ctx.sleep` moved the phase's clock. Remove every use of `ctx.clock`, `time.*`, and `rec.external` from the scenario. |
| `gap` | Move each call between op spans into the op's span, or out of `run_phase` into `setup` or `verify`. |
| `bytes` | Call `op.set_bytes` with what the calls returned, and do the IO inside the span, not in `setup`. |
| `ops` | Make each `rec.op` span hold the op's own storage call. |
| `durability` | Call `apply_durability` inside the span. For `none`, close nothing in the span and pass the fd to `ctx.defer_close`. |
| `child` | In each phase of `child_phases`, run one child per op with `run_child` of `child.py`, timed by the op's `rec.op` span, count it in one `ChildTally`, and after the op loop keep the tally with `ctx.defer_call(lambda: ctx.keep_child(phase.name, tally.finish(ctx.proc_io[phase.name])))`, as `workflow.git_clone` does. A phase outside `child_phases` passes no span to `run_child`. |
| `stonewall` | Loop over `op_range(phase.iterations, phase, ctx)`, not `range`, and set each measured `PhaseSpec`'s stonewall from `duration_s`. An op that follows another op of one index, such as a co-phase op, checks the stonewall first, since `op_range` cuts only between indices. `n/a` without `duration_s` is fine for fixed work, and so is `n/a` for params that refuse `duration_s` when every phase sets its own stonewall. |
| `verify` | When it fails, make `verify` read the path the detail names and judge what it read with the `read` of `ctx.check`, which records a wrong result as wrong data, as the template's `verify` does. Judge a tally's counts, such as a counter's updates, with one `read_events` call, never a loop of `read` calls. A read that fails gives a `Fault`, which a check of no property counts as a storage error and never as wrong data, so judge a file that the perturbation removed by a listing of its directory. When it is `n/a`, the checker found no measured state to perturb, so set the `PERTURBED` row to None, as step 2 of How to add a scenario says. |

## Guardrails

- Never edit `measure.py`, `stats.py`, `clock.py`, `record.py`, `scenarios/base.py`, `dist/`, `storage/`, `tests/support/`, `tools/check_scenario.py`, or another scenario's module. Edit `runner.py` only to add the name to `PER_RANK_SCENARIOS`, as step 9 of How to add a scenario says.
- Never add or change an `exempt` row of `tests/fixtures/scenario_contract.json`. `test_exempt_set` pins it.
- Never declare done before `check_scenario.py` prints `"ok": true`, every gate of How to add a scenario passes, the commands of [How to test](../../../AGENTS.md#how-to-test) pass, and B1 to B10 of REVIEW.md Part 6 hold.
- Never run a command that writes into a tree the user did not ask to change. Records go under `$T`.

## Report

Run the scenario on 1 rank and on 4 ranks in `$T`:

```bash
prism run <family.leaf> --target "$T" --out "$T/out1" --json
prism launch --ranks 4 -- prism run <family.leaf> --target "$T" --out "$T/out4"
jq -c '{status, phases: [.phases[] | {name, timing_quality, concurrency_ratio}]}' "$T"/out1/*.json "$T"/out4/*.json
```

Both records need `status` `ok`. Keep each phase's `timing_quality` and `concurrency_ratio` for the report. A phase of a few milliseconds is often `degraded`, because its skew bound is over 1 percent of its wall, as `timing_quality` in `docs/metrics.md` says. Then run the 4-rank job again with larger params or a `duration_s`, such as `--set duration_s=1`, and report both runs.

Write the report from these commands:

```bash
python tools/check_scenario.py <family.leaf>
prism report "$T/out1" "$T/out4"
```

Tell the user:

- The op line of each phase from item 1 of [Turn the workload into ops](#turn-the-workload-into-ops), as one sentence.
- The files you changed: the scaffold's `written` list and every file you edited after it.
- The checker verdict, one line per check, with any `n/a` and its reason.
- Both record paths under `$T/out1` and `$T/out4`, with each measured phase's throughput in GB/s and GiB/s, or its op rate when it moves no bytes, and its p99 from the `prism report` table, and its `timing_quality` and `concurrency_ratio` from the runs above.
