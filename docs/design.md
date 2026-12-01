# How PRISM is built

This page explains what PRISM is for, what it promises, and how its parts fit together. It is for a storage engineer who wants to know where a number comes from, and for a coding agent that is about to change the code. Field-level detail lives in the pages this one links to. Module paths are relative to `src/prism_bench/`.

## What PRISM is for

PRISM is a vendor-neutral benchmark for POSIX filesystems under AI research workloads. It runs the file access of training data reads, checkpoints, research workflows, and coding agents on one or many ranks, and writes one JSON record per run. The [benchmark index](README.md#benchmarks) lists every benchmark with its page. The registered scenarios fall into these families, as `FAMILIES` in `tools/gen_docs.py` groups them:

| Family | Scenarios | What it times |
| --- | --- | --- |
| Metadata | `metadata.*` (7) | Single namespace calls that create, stat, list, rename, and delete files and create directories, timed in-process |
| Data | `data.write`, `data.read`, `fio.job` | Whole-file writes and reads, and the sections of a fio job file, which fio times itself |
| Research workflow | `workflow.*` (6) | tar, untar, copy, git checkout, python import, and conda over a seeded source tree |
| Checkpoint | `checkpoint.*` (5) | Saves and loads of a seeded state dict with `torch.save` and `torch.load`, or sharded over the ranks with `torch.distributed.checkpoint` |
| POSIX guarantees | `coord.*` (6) | Concurrency checks across ranks, such as a rename race or a locked read-modify-write |
| Agent | `agent.session`, `agent.tools` | Coding agents that share one filesystem, each starting a workspace, running seeded search, edit, and note steps, and cleaning up, or running each turn's tool calls as real programs, such as sed, grep, git, and python3, on its own clone of a seeded repository |
| Agent swarm | `swarm.*` (6) | Message boards, keyed state stores, SQLite transactions, published trees, git worktrees, and single-writer record logs that many ranks write and read at once |
| Calibration | `selftest.sleep` | Sleeps, which test the runner and its timing without storage |

Besides timing, PRISM checks POSIX semantics. The `coord.*` scenarios, `agent.session`, and the `swarm.*` scenarios record whether properties such as `close_to_open`, `atomic_replace`, and `fcntl_exclusion` held, as [posix-semantics.md](posix-semantics.md) defines. `prism selfcheck` cross-checks the data path against fio and dd on one target before you trust PRISM's numbers there.

PRISM leaves these out on purpose:

- It does not tune itself to a vendor or a site. Scenario params come from `--set`, `--params`, or a job file that a plan expands into. A site profile supplies only its scheduler, target paths, launch settings, environment, a cache-drop command, install, access, and limits (`SiteProfile` in `sites/profile.py`).
- It ships no storage thresholds. A pass or fail bound is a `Criterion` in the plan you write, and `evaluate` in `plan/evaluate.py` reads its `value` from there.
- It does not benchmark the network or GPUs. No scenario times the network itself. The network numbers in a record are the calibration round trip, which the `calibrate` docstring says only describes the network, and the NFS client's RPC counters for the storage traffic. GPUs appear only as the device that holds a checkpoint's tensors (`device` in `CheckpointParams`).

## Design principles

Each principle below names the code that enforces it.

| Principle | Rule | Enforced by |
| --- | --- | --- |
| Honest timing | A timed window holds the measured ops and PRISM's loop work for each op ([`ops_per_s`](metrics.md#ops_per_s)), and can hold the five kinds of work between ops that [Judging reads between ops](timing-protocol.md#judging-reads-between-ops) names, which lower rates but not latency. Setup, verify, teardown, and cache preparation run outside it. | `_timed_phase` in `runner.py` reads `t0`, builds the `Recorder`, runs the scenario's `run_phase`, and reads `t1`. The runner runs every other step before `t0` or after `t1`. `Recorder.op` in `measure.py` raises `NestedSpanError` on a nested span. `tests/unit/test_timing_leaks.py::test_measured_wall_equals_measured_op_primes` charges a distinct prime cost to setup, cache stats, ops, verify reads, and teardown, and checks that the measured wall holds only the op primes. |
| Every promise checked | With its default params, every benchmark but `fio.job` and `workflow.python_import` checks that its work happened, and a run checks that the filesystem kept its promises. | The `Scenario` protocol's `verify` reads back what the phases left and records each judgment with `ctx.check`. Its `Check` in `scenarios/base.py` keeps each judgment in the rank's store where it is made: `read` judges what one read returned, `skip` counts a read that was never made, and `planned` counts as skipped each planned read that a raise kept unmade (`test_a_check_records_each_judgment_where_it_is_made` in `tests/unit/test_custody.py` and `test_a_planned_read_that_a_raise_kept_from_its_block_counts_as_skipped` in `tests/unit/test_check_reads.py`). A scenario raises no error for a finding, and `tools/scenario_boundary.py` counts each `VerifyMismatch` that a benchmark module builds or raises (`tests/unit/test_scenario_boundary.py::test_no_count_rises_above_the_census`). `verdict.outcome` fails the run on wrong data and on a promised property's violation. The runner computes `ctx.promises` once, before setup, as the properties that `promised` in `scenarios/coord.py` gives every rank's mount (`common_promises` in `runner.py`), less what the scenario's optional `unpromised` returns, and [Findings](timing-protocol.md#findings) says when a check's property is promised (`test_a_check_is_promised_as_every_ranks_mount_promises` and `test_a_workload_takes_a_promise_before_setup` in `tests/unit/test_promises.py`). `tools/check_scenario.py` runs a scenario on one or two thread ranks over a temporary directory, times each storage call it makes through `os` or a binary file object on a fake clock, and compares its record with the calls its op spans made. `tests/unit/test_scenario_contract.py` requires a contract row for every registered scenario and runs the full check on the `checked` scenarios in `tests/fixtures/scenario_contract.json`. Each `exempt` one gets only the params and docs checks, and its row names the first check it fails and why, such as IO that torch, SQLite, or fio does where the checker sees no `os` call. Separately, `prism selfcheck` (`selfcheck.py`) compares data rates with fio and dd. |
| Ranks agree on failure | A failure on any rank ends the step on every rank, and the record holds one error kind and one rank. | `_Outcome.capture` keeps a rank's exception instead of raising it, and `_agree` in `runner.py` gathers every rank's failure and whole store of findings, which `RunContext.check` and its `Check` in `scenarios/base.py` record as each judgment is made, to rank 0. Rank 0 keeps every rank's findings by `verdict.merge` and broadcasts the one outcome that `verdict.outcome` gives by the rule of [timing-protocol.md](timing-protocol.md#findings), in which wrong data leads, as `verify_mismatch` under the rank whose finding it is. Its message adds the first three other failures that differ from it and how many more failed otherwise. In setup and the phases, a rank decides between the failures of its forked workers by `verdict.outcome` too, with worker indices in place of ranks (`_raise` in `scenarios/workers.py`). A scenario's `verify`, `exchange`, and `judge` never read `ctx.comm` or call `ctx.step`, so the runner owns every collective of the verify step (`_verify_step` in `runner.py`, and invariant 10 of [AGENTS.md](../AGENTS.md#invariants)). It gathers every rank's share from the optional `exchange` into `ctx.shared` before `verify`, and rank 0 calls the optional `judge` with every rank's `verify` doc only when no rank failed, and what the judge raises is rank 0's failure in that agreement (`_judged`). `RunContext.step` runs a scenario's own work under the same capture and agrees on it through `_agree`, so every rank raises the agreed failure. `check_requirements` fails every rank when one lacks a requirement. Pinned by `test_missing_requirement_on_one_rank_fails_all`, `test_secondary_failures_follow_the_agreed_one`, and `test_lost_rank_ends_survivors_with_one_record` in `tests/unit/test_runner.py`, the known answers of `tests/unit/test_verdict.py`, the steps of `tests/unit/test_step.py`, `test_a_finding_outlives_a_later_failure`, `test_every_rank_verifies_with_every_share`, and `test_the_judge_runs_only_on_every_ranks_doc` in `tests/unit/test_custody.py`, and `test_phase_failures_lead_by_worker_index` in `tests/unit/test_workers.py`. |
| Records are the source of truth | Reports derive from records, never the reverse. | Rank 0 publishes the record with `write_record` (`record.py`), which renames a fsynced temp file into place. `prism report` loads records, `build_summary` (`summary.py`) copies their numbers, plus a few derived ratios, into tables with no IO, and `export.py` and `dashboard/page.py` render only that `Summary`. `dashboard/explorer.py` copies the `Summary` and the record fields it does not carry, such as latency histograms, into the run explorer. No report path writes a record. |
| No tuning to one site | Site facts stay in the site profile. Product defaults are the same everywhere. | `expand` in `plan/expand.py` takes a target's path and the `cache_drop` command from the site, and neither changes the job id. No module under `scenarios/`, and none of `runner.py`, `measure.py`, or `stats.py`, imports `prism_bench.sites`. |
| Reproducible inputs | Scenarios that write file data derive it from a `seed` param, so the same params write the same bytes. | `RunContext.record_data` records `data_pattern` as `seeded:<seed>`, then `; distinct<=<n>` where the scenario bounds how much of its data repeats, as docs/metrics.md describes under `bytes`. `AlignedBuffer.fill_seeded` (`storage/buffers.py`) derives each chunk from `random.Random((seed << 32) \| i)`, `build_tree` (`scenarios/workflow.py`) builds the source tree from a seed, and `synthetic_model.build` builds the checkpoint state dict from one. |

## Architecture

Each box is a layer. An arrow points from a caller, or a producer of a document, to what it calls or feeds.

```mermaid
flowchart TD
    CLI["CLI<br/>cli.py"]
    PLAN["Plan and site profile<br/>plan/model.py, sites/profile.py"]
    EXPAND["Expansion into jobs<br/>plan/expand.py, sites/render.py"]
    REMOTE["Remote layer<br/>deploy, submit, fetch<br/>remote/"]
    LAUNCH["Launcher and ranks<br/>dist/launch.py, dist/context.py, dist/comm.py"]
    RUNNER["Runner and phases<br/>runner.py"]
    SCEN["Scenarios<br/>scenarios/"]
    STORAGE["Storage layer<br/>storage/"]
    MEASURE["Measurement and stats<br/>measure.py, stats.py, dist/calibrate.py"]
    RECORD["Record<br/>record.py"]
    SUMMARY["Summary and verdict<br/>summary.py, plan/evaluate.py"]
    REPORT["Report and dashboard<br/>report.py, export.py, disclosure.py, dashboard/"]

    CLI --> PLAN
    PLAN --> EXPAND
    EXPAND -->|"job.json, launch.sh"| REMOTE
    EXPAND -->|"job.json"| LAUNCH
    REMOTE -->|"launch.sh on the cluster"| LAUNCH
    CLI -->|"prism run, prism launch"| LAUNCH
    LAUNCH --> RUNNER
    RUNNER --> SCEN
    SCEN --> STORAGE
    RUNNER --> STORAGE
    SCEN --> MEASURE
    RUNNER --> MEASURE
    RUNNER --> RECORD
    REMOTE -->|"fetched records"| RECORD
    RECORD --> SUMMARY
    PLAN -->|"criteria"| SUMMARY
    SUMMARY --> REPORT
```

| Box | Modules | What it owns | Doc page |
| --- | --- | --- | --- |
| CLI | `cli.py`, `__main__.py` | `build_parser` and `main`, which map every failure to one exit code and, with `--json`, one JSON error document | [cli.md](cli.md) |
| Plan and site profile | `plan/model.py`, `sites/profile.py` | `QualificationPlan`, `PlanJob`, `Criterion`, `JobSpec`, `NeighborSpec`, and `SiteProfile` with `load_site` | [qualification.md](qualification.md), [site-profiles.md](site-profiles.md) |
| Expansion into jobs | `plan/expand.py`, `sites/render.py` | `load_plan`, `validate_plan`, and `expand`, which turn a plan into `PlannedJob`s keyed by `job_id_of`, and `render_job`, `render_manifest`, and `write_expansion`, which write `launch.sh` and `manifest.json` | [qualification.md](qualification.md), [site-profiles.md](site-profiles.md) |
| Remote layer | `remote/` | `facts.probe`, `interview.interview`, `bundle.deploy`, the campaign commands `submit`, `status`, `cancel`, and `list_campaigns` over `reconcile` and `next_action`, `fetch.fetch` with `extract_stream`, and `exec.run_step`, the only place PRISM starts a process through a site's access argv | [remote.md](remote.md) |
| Launcher and ranks | `dist/launch.py`, `dist/context.py`, `dist/comm.py`, `dist/nodelist.py` | `launch`, which starts and supervises N ranks on one host, `RankContext.resolve`, which reads any launcher's environment, and `connect`, which returns `LocalComm` or a `TcpHubComm` joined to rank 0 | [launch-your-own.md](launch-your-own.md) |
| Runner and phases | `runner.py` | `run_job` and the lifecycle under it, `check_requirements`, `rank_layout`, `neighbor_effect`, and `phase_skew` | [timing-protocol.md](timing-protocol.md) |
| Scenarios | `scenarios/` | The `Scenario` protocol, `ParamsBase`, `PhaseSpec`, `RunContext`, and `op_range` in `base.py`, `REGISTRY` and `load_scenario` in `__init__.py`, and one module per family | [scenarios.md](scenarios.md), the [benchmark index](README.md#benchmarks), [posix-semantics.md](posix-semantics.md) |
| Storage layer | `storage/` | Buffered and O_DIRECT IO and `target_info` in `storage/posix.py`, `prepare`, `revalidate`, and `run_drop_hook` in `storage/cache.py`, `AlignedBuffer` in `storage/buffers.py`, and the NFS client counters in `storage/clientstats.py` | [timing-protocol.md](timing-protocol.md#cache-preparation) |
| Measurement and stats | `measure.py`, `stats.py`, `dist/calibrate.py`, `clock.py` | `Recorder`, which times one rank's ops into a `RankPhase`, `reduce_phase`, which turns every rank's `RankPhase` into a `PhaseResult`, and `calibrate`, which measures the skew bound | [metrics.md](metrics.md), [timing-protocol.md](timing-protocol.md#calibration) |
| Record | `record.py` | `RunRecord` and its blocks, `new_run_id`, `tool_info`, and the atomic `write_record` | [record.md](record.md), [metrics.md](metrics.md) |
| Summary and verdict | `summary.py`, `plan/evaluate.py` | `build_summary`, which flattens records into tables, and `evaluate`, which judges records against a plan's criteria | [summary.md](summary.md), [qualification.md](qualification.md) |
| Report and dashboard | `report.py`, `export.py`, `disclosure.py`, `dashboard/` | `render_text` and `render_json`, `export`, which writes `summary.json`, the CSV tables, `evidence.html`, the `index.html` entry page, `disclosure.json`, and the run explorer under `explorer/`, `build_disclosure`, `render_evidence`, and the explorer's `build_explorer`, `render_index`, `render_run`, and `render_compare` | [summary.md](summary.md), [dashboards.md](dashboards.md) |

`prism selfcheck` (`selfcheck.py`) sits beside these layers. It runs `data.write` and `data.read` through `run_job` and runs fio and dd on the same target.

On a cluster, the remote layer carries the same jobs. `prism remote deploy` installs a bundle named by its digest under the site workdir. `prism remote submit` stages the plan and submits canary jobs first, then the plan jobs. Each job's `launch.sh` runs the site profile's `launch.command`, whose `{prism}` key becomes the per-rank command `<install.bin> run <scenario> --job <job_file> --out <out_dir>/records`, the directory fetch reads. `prism remote fetch` pulls the records back through an allowlist, and `prism report` reads them as it reads local records. [remote.md](remote.md#campaigns) defines the campaign states.

## Life of one run

`prism run SCENARIO --target PATH` calls `run_job` on every rank. On one host, `prism launch --ranks N -- prism run ...` starts the N ranks. At a site, the `launch.command` in its `launch.sh` starts them instead. The diagram follows two ranks under `prism launch`. Every function it names is in `runner.py` unless the note says otherwise.

```mermaid
sequenceDiagram
    autonumber
    participant L as prism launch
    participant R0 as rank 0
    participant RK as rank k
    participant FS as target
    participant OUT as out dir

    L->>R0: start with rank_env, which sets PRISM_RANK and PRISM_RDZV
    L->>RK: start with rank_env
    Note over R0,RK: cli._run calls run_job. _job_layout runs load_scenario,<br/>validate_model on the params, check_job, RankContext.resolve,<br/>and expand_target, before any rank connects
    RK->>R0: connect joins the TcpHubComm on rank 0 (rendezvous)
    Note over R0,RK: _run calls calibrate (start), gathers host names,<br/>runs _idle_window on each node's watched mount,<br/>and broadcasts the run id
    R0->>FS: _passes runs target_info and _make_workdir
    Note over R0,RK: _agree ends the step on every rank<br/>with the one outcome that verdict.outcome gives
    Note over R0,RK: _set_up runs check_requirements and Scenario.setup, untimed
    loop each PhaseSpec, in _run_phases
        Note over R0,RK: _measure_phase calls _prepare_node_cache, which runs<br/>the drop hook, then prepare, then measures residency,<br/>a barrier apart
        Note over R0,RK: comm.barrier, the first read_mountstats, then _agree
        R0->>FS: _timed_phase reads t0, runs Scenario.run_phase<br/>with each op in rec.op, then reads t1
        RK->>FS: the same on rank k
        Note over R0,RK: drain_deferred closes deferred fds after t1, then<br/>comm.barrier, the second read_mountstats, comm.barrier,<br/>the defer_next calls, and _agree
        RK->>R0: _gather_phase sends the RankPhase,<br/>latencies, counters, and cache state
    end
    Note over R0,RK: calibrate (end), then Scenario.verify through _verify_step
    Note over R0,RK: _tear_down runs Scenario.release, then Scenario.teardown,<br/>in the finally block, then _close agrees and removes the workdir
    RK->>R0: Comm.finish sends rank k's stage times and the findings it holds
    R0->>R0: _record reduces each phase<br/>with reduce_phase and phase_skew
    R0->>OUT: _save calls write_record for run_id.json
    R0->>RK: Comm.finish sends done with the record's error
    R0-->>L: exit code of the agreed failure, or 0
    RK-->>L: the same exit code
```

A run on one rank takes the same path. `connect` returns `LocalComm`, which opens no socket, and `calibrate` reports 0 for its spread, round trip, and skew bound. `launch` returns `group_exit` of the rank codes, so the rank that failed first sets the group's code. [timing-protocol.md](timing-protocol.md) states the seven timing steps of each phase and why the true wall is at most `wall_ns + skew_bound_ns` and, outside fio phases, at least `wall_ns`.

Once the ranks share a run id, rank 0 writes the record even when the run fails, unless a signal stops rank 0 before it writes one, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) says, or the write fails. If all record writes fail in an otherwise passing run, `prism run` exits 4 with kind `io_error` and leaves no record file. Before any rank connects, a bad scenario name, params, job file, target, or rank environment exits 2 and writes no record. A rank lost before the run id broadcast exits 4 with kind `rank_lost`, also with no record. After the broadcast, `_Outcome.capture` holds each rank's exception until the next `_agree`, so every rank reaches the same collectives. Rank 0 then tries to write a record whose `status` is `skipped` for an exit 3 kind and `failed` for any other kind. Its `error` is the agreed `{kind, message, rank}`. A rank lost after the ranks agreed on a failure, such as while rank 0 gathers the raw docs of the phase that failed or at the meeting after teardown, never replaces that failure: its message gains `; rank <r> also failed, rank_lost: lost rank <r>` (the `agreed-then-lost` case of `test_rank0_keeps_wrong_bytes_it_read_when_a_peer_is_lost` in `tests/unit/test_runner.py`). A rank lost before the ranks agreed leaves each survivor to decide from what it holds by `verdict.outcome`, which on rank 0 is every finding that the agreements before the loss carried from any rank, the store and the failure of each frame that it read in the gather of an agreement that the loss ended, and its own, each `verify_mismatch` its own steps raised included, and its own failure in the step the loss interrupted, which then lead the loss the same way (`test_a_survivors_own_failure_leads_the_loss_that_interrupts_its_step` and `test_a_frame_that_reached_rank_0_outlives_a_loss_in_its_gather` in `tests/unit/test_custody.py` and `test_checked_mismatch_survives_a_rank_lost_in_cleanup` in `tests/unit/test_agent_tools.py`). At the end of the run, on every path but SIGTERM and an exception the runner does not catch, `Comm.finish` carries each other rank's stage times and the findings it holds to rank 0, with each frame of an agreement that reached rank 0 only after the loss, wherever rank 0 met the loss (`test_a_frame_that_reached_rank_0_after_a_loss_in_its_gather_is_kept` and `test_a_frame_that_reached_rank_0_after_a_loss_its_probe_met_is_kept` in `tests/unit/test_custody.py`, and `test_a_late_frame_after_a_loss_in_a_raw_docs_gather_is_kept` in `tests/unit/test_step.py`), and rank 0 decides the run again, tries to write the record again, and answers each rank with the record's error, whose exit code that rank returns ([timing-protocol.md](timing-protocol.md#findings)). Once setup has started, the teardown stage runs after any failure: the scenario's `release`, then its `teardown`. A raise in that stage after the ranks agreed on a failure fails the record's `teardown` and follows the agreed failure as a note, so the agreed failure stays the lead of the record's `error` (`test_a_teardown_failure_never_leads_a_failed_run` in `tests/unit/test_custody.py`). A rank that leaves the run before every rank agreed how it ended runs only `release` and keeps the workdir it created, except rank 0 on SIGTERM, as [timing-protocol.md](timing-protocol.md#the-runner) says.

## Data model

These documents flow through PRISM. `prism schema` prints the JSON Schema of each document in `schemas/`. `schemas/` stores only the current version of each, in a file named for its id, such as `schemas/summary.v5.json` for `prism.summary/v5`. A schema bump replaces that file, and [CHANGELOG.md](../CHANGELOG.md) names what changed.

```mermaid
flowchart LR
    PLANDOC["QualificationPlan<br/>prism.plan/v1"] -->|"expand"| JOB["JobSpec<br/>job.json"]
    SITE["SiteProfile<br/>prism.site/v1"] -->|"expand"| JOB
    JOB -->|"prism run --job"| REC["RunRecord<br/>prism.record/v2"]
    REC -->|"build_summary"| SUM["Summary<br/>prism.summary/v5"]
    REC -->|"evaluate"| VERDICT["PlanVerdict"]
    PLANDOC -->|"criteria"| VERDICT
    VERDICT --> SUM
    REC -->|"render_json"| REPORT["ReportDocument<br/>prism.report/v1"]
    VERDICT --> REPORT
```

A `RunRecord` (`record.py`) holds one run:

- Identity and outcome. `run_id`, `job_id`, `scenario`, `params`, `status` of `ok`, `failed`, or `skipped`, and `error`, an `ErrorInfo` of `kind`, `message`, `rank`, and `capability`, the filesystem feature whose absence refused the job, such as `reflink`, or null.
- Where it ran. `ranks` (`RanksInfo`), `target` and, for a target list, `targets` (`TargetInfo`, with `fs_type` and `mount_options`), `tool` (`ToolInfo`), and `neighbor`.
- Timing info. `timing` (`TimingInfo`) holds the start calibration's `barrier_spread_ns`, `rtt_p99_ns`, and `skew_bound_ns`, `drift_err_ns`, the largest change of a rank's clock offset between the start and end calibrations, and `node_clock_ns`, the range of each node's wall clock minus the record's clock.
- Phases. Each `PhaseRecord` is one reduced phase: `wall_ns`, `bytes`, `ops`, rates, `latency`, `timing_quality`, `cache`, `client` counters, and `per_rank`, one `PerRankRecord` per rank with its own `duration_ns`, `bytes`, `ops`, and node. A neighbor job adds `role`, `pass`, and `neighbor_effect`.
- Semantics. `semantics` holds one `SemanticsCheck` per POSIX property, with `promised`, `checked`, `violations`, and `example`.

`build_summary` (`summary.py`) turns records into flat tables: `runs`, `phases`, `cells`, `nodes`, `ranks`, `seconds`, `semantics`, `criteria`, and `comparisons`. A cell is the set of repeats of one configuration, and `cells` aggregates each metric over them as a median, min, and max. `comparisons` pairs cells that differ only in target, or the two sides of a `baseline_target` criterion.

A `QualificationPlan` (`plan/model.py`) names targets, jobs with an optional `matrix` and `repeat`, and `criteria`. `expand` turns it into `JobSpec`s. `evaluate` returns a `PlanVerdict` that holds one `CriterionResult` per criterion and matrix cell, the results of the checks that every cell gets, such as a `fail` result for a promised POSIX violation, and an overall verdict of `pass`, `fail`, or `inconclusive`, as [The verdict](qualification.md#the-verdict) says.

For every field, see [record.md](record.md) and [metrics.md](metrics.md) for the record, [summary.md](summary.md) for the summary tables, and [qualification.md](qualification.md) for plans, criteria, and verdicts.

## Error model

Every failure has an `ErrorKind` in `errors.py`, and the kind fixes the process exit code. `PrismError` carries the kind to the CLI and to the record's `error` block. A failure reaches the caller in one of four ways:

- With `--json` anywhere in argv, a failure that reaches `main` prints one `{"error": {"kind", "message", "rank", "details"}}` document on stdout, or on stderr when stdout is closed. Without `--json`, it prints one `prism: error: <message>` line on stderr. This covers every command except the three cases below, and it covers a `prism run` failure before the ranks share a run id.
- After the run id broadcast, `run_job` returns the agreed kind's exit code without raising. Every rank prints `prism: error: <message>` on stderr. Its message names at most three other failures, the first three that the rank's error names, and counts the rest by kind, as `; and 1,996 more failed (scenario_error)`. The record's `error.message` is not cut (`test_every_rank_names_three_failures_and_counts_the_rest` in `tests/unit/test_printed_errors.py`). With `--json`, rank 0 prints the record, whose `status` and `error` hold the outcome, or the unsaved record if the write failed. Without `--json`, rank 0 prints the record's path only when it wrote the record. It then prints one row per completed phase even if the write failed. No `{"error": ...}` document is printed. Rank 0 writes to stdout only after teardown and workdir removal. Without `--json`, when rank 0 writes the record before teardown, it prints `prism: rank 0 wrote the record <path>` on stderr. With stdout closed, a run that passed exits 141 and a run that failed or skipped keeps its own code. A run that SIGTERM stops prints no JSON document, as the "Four exits have no kind" paragraph below says.
- `prism report --plan` prints its report, as JSON with `--json`, and returns 5 for a `fail` or `inconclusive` verdict with no error line. The report's `verdict` names the outcome.
- `prism launch` returns the exit code of its ranks, as `group_exit` in `dist/launch.py` picks it, and prints no `{"error": ...}` document for a rank's failure. Each rank's stdout and stderr pass through unchanged, so the rank's own command, and its own `--json`, decide what reaches stdout.

| Exit | Kind | When it occurs |
| --- | --- | --- |
| 0 | | Success, or `prism report` without `--plan` |
| 2 | `usage` | A bad flag or missing subcommand, `prism run` with neither `--target` nor `--job`, a file that cannot be read, or that `prism plan expand` or the interview cannot write, a target that is not a directory, or a `prism report --out` that names an existing file |
| 2 | `validation` | Params, a job file, a plan, a site profile, or interview answers that fail their model, YAML that does not parse, a fio job file that sets an option PRISM owns, or a target `${VAR}` the rank's environment lacks |
| 2 | `unknown_scenario` | `load_scenario` gets a name that is not in `REGISTRY` |
| 2 | `context_conflict` | An incomplete or inconsistent launcher environment (`RankContext.resolve`), or a bad `PRISM_RDZV_TIMEOUT_S`, a hard `RLIMIT_NOFILE` on rank 0 below the world size plus 16, or a port rank 0 cannot bind for a reason other than ENOBUFS or ENOMEM (`connect`). A multi-rank `checkpoint.dcp_*` job needs a hard `RLIMIT_NOFILE` of at least three times the world size plus 32 on rank 0 and the world size plus 18 on every other rank, on every device (`_rendezvous`). A rank of the group that a `checkpoint.dcp_load_full` job saves through, when that group is smaller than the world (`save_ranks`, or one node's ranks by default), needs that group's rank count more. Each rank budgets one descriptor per rank of each process group it joins, and rank 0 also one per rank for the hub and for torch's store. A job file whose `ranks` differ from the world size, or whose neighbor ranks do not fit its placement (`_check_placement`). A scenario that cannot run on the job's rank layout, such as a `coord.*` pair scenario on an odd world size, `cross_node` on one node, or too few ranks for its roles, a `dataset_dir` on another mount than the target, or a dataset whose `prism-dataset.json` holds other params than the run's. Under `prism remote`, conflicts such as a campaign another command holds, a changed plan, a canary that left no ok record, or a download that differs from its PyPI sha256 |
| 3 | `missing_dependency` | `check_requirements` finds a rank without a requirement the scenario lists, such as torch or fio, or one that cannot tell whether it has it, as when `nvidia-smi -L` gives no answer for `gpu`, which the message calls `unknown`. A scenario's setup probe finds the target or host lacks a feature it needs, such as reflink or copy offload, or torch sees no GPU for `device=cuda`. `prism launch` cannot find its command or gets `--ranks gpu` with no visible GPU, or `prism remote` cannot reach the login node |
| 3 | `direct_io_unsupported` | The target rejects an O_DIRECT op. `storage/posix.py` never falls back to buffered IO |
| 3 | `cache_not_cold` | The cache preparation (`prepare` or `revalidate` in storage/cache.py) cannot make a phase's files cold, as on tmpfs, or the site's drop hook fails |
| 3 | `cache_not_warm` | The cache preparation (`prepare` or `revalidate` in storage/cache.py) cannot make a phase's files warm |
| 4 | `io_error` | A write, fsync, or close in a scenario op fails, such as ENOSPC, EFBIG, or EIO (`write_full`, `apply_durability` in `storage/posix.py`), or a scenario's own IO check finds a short copy or append. A target's mount lookup, statvfs, or direct IO probe, workdir creation or removal, or deferred close fails, or a `prism remote` step or a `prism report --out` write fails. In `fio.job`, a section ends here when fio's output reports a storage errno, such as EIO, for one of its fio jobs, whether fio exits 0 or not, as the [fio.job page](../src/prism_bench/scenarios/docs/fio.job.md) says (`test_fio_clone_error_fails_the_section` in `tests/unit/test_fio_parse.py`). For an `OSError` that reaches `main` outside a run, PRISM gives the path, when it has one, the strerror, and the errno name in the message, as in `/p: Input/output error (EIO)`, gives the errno name and path in `details`, and prints the traceback only under `--log-level debug`. Rank 0 cannot write the record of a passing run. If only the write after teardown fails, the record from before teardown stays (`test_record_write_after_teardown_fails_with_io_error` in `tests/unit/test_runner.py`) |
| 4 | `verify_mismatch` | A check on any rank recorded wrong data or a promised POSIX property's violation, in any stage, also when every verify passed, a judge's tally counts violations of a promised POSIX property, or a rank raised wrong data as `verify_mismatch`. A storage error met beside it, such as a failed close of the file it read or a failed deferred close, keeps this kind and follows its words, since wrong data outranks a storage error (`verdict.outcome`, and `test_a_finding_outlives_a_later_failure` in `tests/unit/test_custody.py`) |
| 4 | `rank_lost` | A peer cannot reach rank 0, rank 0 misses a peer at the rendezvous, a link to a rank closes during the run, or a worker process that a rank forked dies, or the rank did not read the worker's whole ready frame by the setup deadline (`Workers` in `scenarios/workers.py`) |
| 4 | `scenario_error` | A scenario raises an exception that is not a `PrismError`, a child process exits nonzero, such as fio in `fio.job` when its output reports no fio job's error, or git in a `workflow.*` scenario, or dd fails in `prism selfcheck`. A rank that runs out of file descriptors, EMFILE or ENFILE, raised or behind an `io_error`, or met by a reader's check, ends here too, and its message holds the words of `errors.fd_exhaustion`, such as `EMFILE: the client ran out of file descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE or fs.file-max`, since it is no storage error (`test_fd_exhaustion_is_never_a_read_fault` in `tests/unit/test_none_fd_limits.py`). So does a promised POSIX check whose events only timed out, with no violation (`test_a_timed_out_check_takes_its_words_from_the_wait_whose_rank_it_names` in `tests/unit/test_verdict.py`). Each scenario that leaves files open until the phase ends under `durability=none` reserves them in setup, or fails there with `validation`. An `OSError` that a scenario raises in a run prints its traceback only under `--log-level debug` (`test_a_scenario_os_error_prints_its_traceback_only_under_debug` in `tests/unit/test_printed_errors.py`) |
| 5 | `verdict_fail` | `prism report --plan` judges any result `fail` |
| 5 | `verdict_inconclusive` | `prism report --plan` judges no result `fail` and any result `inconclusive` |
| 5 | `selfcheck_out_of_band` | The interval of a `prism selfcheck` check's ratios to fio lies wholly outside the band from `1 - SELFCHECK_TOLERANCE` to `1 + SELFCHECK_TOLERANCE` |
| 5 | `selfcheck_inconclusive` | That interval overlaps the band, but the median ratio is outside it |
| 70 | `internal` | An exception that reaches `main` and is neither a `PrismError` nor an `OSError`, `NestedSpanError` in a run, ranks that call collectives in different orders (`CollectiveMismatch` in `dist/comm.py`), which ends every rank and leaves rank 0's failed record naming the frame it expected and the one it got, or two raw outputs of a run that share one side file path, which leaves rank 0's failed record naming both and listing no raw side file (`test_duplicate_raw_path_keeps_record` in `tests/unit/test_runner.py`). Always a bug. Such an exception, or `NestedSpanError` in a run, prints its traceback on stderr. A `PrismError` of kind `internal` prints no traceback, so a collective mismatch and a shared side file path give only their messages, which name both frames or both raw outputs. Wrong data that rank 0 holds leads a collective mismatch, which then follows its words, so the record keeps the wrong data |

If a `--params` or `--job` file is not UTF-8 or not valid JSON, including a key named twice or nesting too deep, `prism run` exits 2 with `validation` and names the file (`test_run_refuses_a_json_file_that_does_not_parse`). A record, `--noise` file, or `--xcheck` file that is not UTF-8 or not valid JSON, including a key named twice or nesting too deep, makes `prism report` exit 2 with `validation` and name the file (`test_report_refuses_a_record_that_does_not_parse`, `test_report_refuses_a_noise_file_that_does_not_parse`, and `test_report_refuses_a_cross_check_file_that_does_not_parse`). If a `workflow.conda` spec is not UTF-8, the run exits 2 and its record's `validation` error names the spec (`test_conda_refuses_a_spec_that_is_not_utf8`).

Four exits have no kind. `KeyboardInterrupt` returns 130 and prints `prism: interrupted`. During a PRISM run, a rank that it stops removes no more files, not even the workdir it created ([timing-protocol.md](timing-protocol.md#the-runner)). When a write to closed stdout fails with EPIPE, PRISM prints `prism: stdout closed` on stderr and exits 141, the shell status for SIGPIPE. The command prints no JSON document on stdout. A command that has already decided a nonzero exit code keeps it. This includes errors, failed or skipped `prism run` jobs, a `prism report --plan` verdict of `fail` or `inconclusive`, a failed selfcheck, and the 130 or 143 of a signal. With `--json`, an error document goes to stderr when stdout is closed. SIGTERM during a PRISM run, under `prism run` or `prism selfcheck`, returns 143 and prints `prism: terminated`: `run_job` stops the rank as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) says and raises `Terminated`, which `main` catches. `prism launch` returns `128 + signal` when the launcher itself gets SIGINT, SIGTERM, or SIGHUP. [remote.md](remote.md#exit-codes) gives each `prism remote` command's codes, and [qualification.md](qualification.md#exit-codes) gives the report's.

## Extending PRISM

Follow [How to add a scenario](../AGENTS.md#how-to-add-a-scenario) in AGENTS.md. The scenario contract fits in five lines:

1. A `ParamsBase` subclass and a class that satisfies `Scenario` in `scenarios/base.py`, named in `REGISTRY`, with `name`, `version`, `workload`, `Params`, `requires`, `phases`, `setup`, `run_phase`, `verify`, and `teardown`, and an optional `release`.
2. `run_phase` loops over `op_range` and wraps each op, with its durability action, in one `rec.op` span, or passes an external tool's totals to `rec.external`.
3. `setup`, `verify`, `release`, and `teardown` hold all untimed work, and a scenario that moves file data calls `ctx.record_data` with its seed, or with None when no seed param sets its bytes.
4. `verify` reads back what the phases left, records each judgment with `ctx.check` where it makes it, raises no error for a finding, and returns what rank 0's optional `judge` needs from its rank, or None.
5. torch is imported only inside methods, static requirements are listed in `requires`, the page `scenarios/docs/<name>.md` exists, and `python tools/check_scenario.py <name> --json` prints `"ok": true`.

A new scheduler follows [Scheduler adapters](remote.md#scheduler-adapters) instead.
