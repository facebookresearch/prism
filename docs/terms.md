# PRISM terms

This page defines the terms that PRISM's commands, records, and pages use. Each definition links the page that owns the term, which gives the full rules. Read this page before the others.

The word "run" has three uses. In the report and on its pages, a run is the records of one system and configuration. The command `prism run` executes one job, and a record's `run_id` names that one record.

## How the terms nest

A plan runs as a campaign on a site, the campaign runs jobs, and each job writes a record. A report reads records and groups them into runs, benchmarks, phases, and cells.

```text
plan               what to run, and the criteria that judge it
  campaign         the plan run on one site
    job            one repeat of one cell of a plan job
      record       <run_id>.json, which the job's rank 0 writes

report             what prism report makes of a set of records
  run              the records of one system and configuration
    benchmark      a scenario that the run's records ran
      phase        one timed part of the benchmark
        cell       one setup, whose repeats make one point
```

## Benchmark

A benchmark is one registered scenario, such as `metadata.create` or `checkpoint.dcp_save`. The docs and the pages call it a benchmark, and the code and `prism describe` call it a scenario. `REGISTRY` in `src/prism_bench/scenarios/__init__.py` lists every one, and the [benchmark index](README.md#benchmarks) links each one's page, which says what it tests and how to read its results. A benchmark takes params, and each param has a default unless no job can start without it. `--set K=V`, `--params FILE`, or a job file sets them. `prism describe <name> --json` prints its `params_schema`, the `defaults`, the `phases` that the defaults give, and the `workload`, whose `op_unit` names one op. [scenarios.md](scenarios.md) shows the same facts for every benchmark.

## Phase

A phase is one timed part of a benchmark, such as the `create` phase of `metadata.create`, or the `install`, `clone`, and `import` phases of `workflow.conda`. A benchmark declares its phases as `PhaseSpec` values in `src/prism_bench/scenarios/base.py`, each with a name, a kind, a cache policy, and an op count. A `warmup` phase runs the same code as a `measured` one, and the summary leaves it out. Every rank runs the [seven steps](timing-protocol.md#the-seven-steps) of the timing protocol for each phase, and PRISM times only the ops between the phase's `t0` and `t1`. When `duration_s` is set, each rank stops starting ops in a measured phase at the stonewall, `duration_s` after the phase starts, as [Scenario phases and the stonewall](timing-protocol.md#scenario-phases-and-the-stonewall) describes. `data.write` and `data.read` name each phase after its file size, such as `write-4096`.

## Op

An op is one unit of a benchmark's work, such as one file create in `metadata.create` or one whole-file read in `data.read`. A phase counts its ops in `ops`, `ops_per_s` is their rate, and the latency percentiles are over them. PRISM times each op in its own span, which holds the op and its durability action, such as an `fsync`, and nothing else. `fio.job` is the exception, because fio times its own IO requests. The op table in [What PRISM measures](../AGENTS.md#what-prism-measures) names the op of every benchmark. A phase whose op differs, such as the `list` phase of `data.read`, names its own op in `workload.phase_op_unit`.

## Op vocabulary

Reports of filesystem load count different things, and two counts compare only when they count the same thing. PRISM uses these names. A **PRISM op** is the op of [Op](#op), timed in one span. A **client op** is one call that a process makes into the filesystem client, such as an open, a lookup, or a directory read, which an NFS client counts per mount in `phases[].mount_state[].events`. A **wire op** is one RPC that completed between the client and a server, which an NFS client counts in `phases[].client[].calls` and `phases[].mount_state[].state_calls`. The client's caches serve some client ops with no wire op, and a read larger than the mount's `rsize` sends more than one `READ`, so the two counts differ. `phases[].wire_per_op` gives the wire ops of `phases[].client[].calls` per PRISM op of a phase, leaving out those of `state_calls`, which the client sends on its own ([`wire_per_op`](metrics.md#wire_per_op)). A **slow op** is an op whose latency passed a threshold, so a count of slow ops means nothing without its threshold and its sampling: `phases[].slow_ops` keeps the 16 slowest ops of each rank and the 32 slowest of the phase, with no threshold, and the `slow op` issue of [summary.md](summary.md#findings) uses 100 times the phase p50. A **latency share** is one class's summed latency over the summed latency of every op in a window. It rises when the server is slow for any reason, so it shows exposure to a slow server, not a cause. PRISM records no latency share.

## Target and target label

A target is the directory that a job measures, on the filesystem under test. `prism run` takes it as [`--target PATH`](../AGENTS.md#run-a-scenario), and a job file as `target`. Each rank expands any `$VAR` in PATH, and the record keeps both `target.path_template` and rank 0's `target.path`. A job file can name a [target list](timing-protocol.md#neighbor-passes-target-lists-and-node-sweeps) instead, several directories that the job's nodes split among them. In a plan, a target is a [name](qualification.md#plan-fields), such as `scratch`, that the plan or a site profile maps to a path. Job ids hash the name, so one plan gives the same job ids at every site.

A target label is the name that the report gives a target. With `--plan` it is the plan target name. Without a plan it is `<fs_type>:<path template>`, such as `nfs4:/mnt/data`, followed by the export in parentheses when two exports share one path. `prism report --label TARGET=NAME` sets a name of your own. [Target names](dashboards.md#target-names) and `target_label` under [Keys](summary.md#keys) give the rules.

## Rank and node

A rank is one worker process of a job, and a node is one host that runs ranks of a job. Every rank of a job runs the same command, and rank 0 gathers each phase from the other ranks and writes the record. `prism launch --ranks N` starts N ranks on this host, the job's `launch.sh` starts them at a site, and [launch-your-own.md](launch-your-own.md) shows how to start them yourself. A record's `ranks.world_size` counts the job's ranks, and `ranks.num_nodes` counts its nodes, as [Other record fields](metrics.md#other-record-fields) says.

## Job and record

A job is one execution of one benchmark with its params, on its target, by its ranks. `prism run <scenario> --target PATH` runs one job on every rank. `prism run <scenario> --job FILE` runs the job that a job file describes, a JSON object with `job_id`, `scenario`, `params`, `target`, `ranks`, and `repeat_index`, as [Run a scenario](../AGENTS.md#run-a-scenario) says. `prism plan expand` writes one job file for each repeat of each cell of a plan. The `job_id` hashes the job's scenario, params, target name, ranks, and repeat index, and its neighbor, or which run of the plan's [anchor](qualification.md#anchors) it is, when it has one, as [A plan expands into jobs](scheduling.md#a-plan-expands-into-jobs) says.

A record is the JSON file that one job writes. Rank 0 writes it to `<out>/<run_id>.json`. After the ranks agree on a failure, rank 0 tries to write a record with `status` `failed` or `skipped`, as [Error model](design.md#error-model) describes. A signal can stop the run before rank 0 writes a record, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) describes. The record's `run_id`, `<scenario>-<UTC yyyymmddThhmmssZ>-<8 hex>`, names that one record, and its `job_id` is the job file's, or null without `--job`. A job that runs twice, such as on a retry, can write two records with one `job_id` and two `run_id`s. The report counts the latest `ok` one, as `selected` in [`runs`](summary.md#runs) says. Under a plan, a record counts only when it also ran its job's work, as [Which records count](qualification.md#which-records-count) describes. In a campaign each submit of a job is one attempt, numbered from 1, and a retry is a new attempt of the same job ([`attempts`](summary.md#attempts)). [record.md](record.md) lists every field. The code calls a record a `RunRecord`, and some pages say "run record".

## Repeat

A repeat is one more job of the same benchmark with the same settings. A plan's `repeat` runs each cell that many times, and each repeat is its own job, with its own `repeat_index` and `job_id`. A plan runs every cell once before any cell runs twice, so slow drift on the storage spreads over every cell, as [A plan expands into jobs](scheduling.md#a-plan-expands-into-jobs) says. The summary numbers the repeats of a cell from 0 in `repeat`, by the plan's `repeat_index`, or without a plan by start order, as [Keys](summary.md#keys) says.

## Cell and point

A cell is one setup of a benchmark. Its records share the scenario, params, targets, rank count, node count, and neighbor, and the summary's `cell` id, 12 hex digits, hashes them, as [Keys](summary.md#keys) lists in full. So the repeats of one setup share a cell, and the same benchmark at 4 ranks and at 8 ranks makes two cells. In a plan, each combination of a plan job's `matrix` is one cell, as [Plan fields](qualification.md#plan-fields) says.

A point is one cell on the run page's charts and tables, aggregated over its repeats. Its mark is the median of the repeats, and its whiskers run from the min to the max. A point is solid when it has 3 or more repeats and none of the caveats `degraded timing`, `work exhausted`, `raw side files incomplete`, `agent at iteration cap`, or `agent think not recorded`, and its cell holds no [`defects`](summary.md#cells), a `verify mismatch` or a broken promised property that a later attempt that passed does not undo. Otherwise it is hollow. A solid point's mark is also hollow when fewer than 3 of its repeats hold the chosen metric, such as a p99 that only 2 of 3 repeats have. The caveat `busy client` never makes a point hollow. A point that is a level of an `agent.session` or `agent.tools` sweep takes the summary's judgment of the level in place of the repeat and caveat rules, hollow when its cell holds `defects` or the level is hollow or confounded. Only the solid points below a line's first hollow point make a scaling call, a peak, or a knee, as [The run page](dashboards.md#the-run-page) describes.

## Part

A part is the set of cells of one benchmark that share a phase, role, pass, and direction, as `Part` in `src/prism_bench/dashboard/run_page.py` defines. When a benchmark has two or more parts, the run page's Phase selector picks one. Most benchmarks have one part per phase. A neighbor job gives the victim's benchmark one part per pass, such as `create victim contended`, and the neighbor's benchmark a part with role neighbor, such as `write neighbor contended`. A fio phase with `directions` adds a part for its reads and one for its writes. An answer line gives one clause per part, after the part's display name when the benchmark has two or more parts, as [The run page](dashboards.md#the-run-page) describes.

## Plan

A plan is a `prism.plan/v1` YAML file that says what to run and how to judge it. It names its `targets`, its plan jobs under `jobs`, and its `criteria`. Each plan job is a named benchmark with a target, params, ranks, an optional `matrix`, and a `repeat` count. It expands into one job for each repeat of each cell. Each criterion bounds one metric of one phase of one plan job. `prism plan validate` checks a plan, and `prism plan expand` writes its job files. `prism report --plan` judges the records against the criteria and gives one verdict, `pass`, `fail`, or `inconclusive`. [qualification.md](qualification.md) defines every field and how the verdict comes out.

## Site

A site is the set of machines that run the jobs: this host, or a Slurm cluster. A site profile, a `prism.site/v1` YAML file, describes one. It names the `scheduler`, `local` or `slurm`, and maps each plan target name to a path in `mounts`. It also says how ranks start in `launch`, how PRISM reaches the login node in `access`, and the limits a campaign must stay under in `limits`. `prism site init` writes a profile from a read-only probe and your answers, and PRISM ships `sites/local.yaml` and `sites/slurm.yaml`. [site-profiles.md](site-profiles.md) defines every field.

## Campaign

A campaign is one plan run on one site. `prism remote submit` starts it in a local campaign dir, and `prism remote follow` drives it to the report and stops at each decision you must make. The first submit sends only [canary jobs](scheduling.md#canary-jobs-run-first), short `selftest.sleep` jobs on each target, and the plan's jobs go out only after every canary has succeeded and been fetched. Submit refuses the plan, before it writes anything, when its [node-hour bound](remote.md#budget) is above `--max-node-hours`, or when that limit is above the site's `limits.max_node_hours`. The jobs of one campaign [run one at a time](scheduling.md#jobs-of-one-campaign-run-one-at-a-time), so no two of them load the storage at once. `campaign.json` on your machine is a cache. `prism remote status` derives each job's state again from the markers on the cluster and the scheduler's queue, so a campaign [resumes](remote.md#cancel-and-resume) after a restart or from another machine. [`prism remote fetch`](remote.md#fetch) copies the records back to the campaign dir through an allowlist, and `prism report` reads them there. [scheduling.md](scheduling.md) explains how a campaign orders, tracks, and retries its jobs, [Campaigns](remote.md#campaigns) is the reference, and [Campaigns on this host](remote.md#campaigns-on-this-host) runs one with no cluster.

## Run

In the report and on its pages, a run is the records of one `--run` of `prism report`, or all the records without `--run`. A run describes one system and configuration, such as one export mounted with one set of options. The run index lists the runs, each run has a run page, and the compare page overlays two or more runs, as [Run explorer](dashboards.md#run-explorer) describes. To compare two configurations, report the records of each as its own run, as `prism report --run before=PATH --run after=PATH --out DIR` does. The `runs` table of `summary.json` has one row per record, not per run, as [`runs`](summary.md#runs) says.

## Report

A report is what `prism report` makes of a set of records. It prints the text report: the answer lines of each run, a side-by-side table of each compared pair of targets, the phase table, and with `--plan` the criteria and the verdict. [The verdict](qualification.md#the-verdict) lists its tables in order. `--json` prints one JSON document instead. `--out DIR` also writes the run summary, `summary.json` with one CSV file per table under `csv/`, which [summary.md](summary.md) defines. It also writes these pages, which [dashboards.md](dashboards.md) explains:

- `index.html` opens the graphs page, with the rates of every benchmark. Its "All runs" link opens the run index, which lists the runs with their health.
- The run page shows one run: its health, its answer lines, and the charts and tables of each benchmark and part.
- The compare page overlays the two or more runs that its URL names, such as the runs you choose on the run index.
- The evidence page, `evidence.html`, holds the verdict, the acceptance gates, the plan criteria, the POSIX semantics, the issues, and the records.

## Disclosure

A disclosure is the `prism.disclosure/v1` document that `prism report` builds from its records: what they held fixed, such as their builds, mount options, and client facts, and what a reader needs to put them beside another site's. `--out` writes it as `disclosure.json`. [run-rules.md](run-rules.md) gives the rules for publishing a result, and [Disclosure](summary.md#disclosure) the fields.

## Neighbor job

A neighbor job measures one benchmark, the victim, while a load generator, the neighbor, runs beside it in the same job. The job's `neighbor` block gives the neighbor's scenario, its params, and `neighbor.ranks`, the number of the job's ranks that it runs on. The victim runs on the rest. The neighbor is load, not a benchmark that the job measures, although it runs a registered scenario, such as an unpaced `data.write`. The victim runs three passes, `quiet_pre`, `contended`, and `quiet_post`, and the neighbor runs only during `contended`. Every criterion of the job reads the victim's `contended` phase. Rank 0 adds `neighbor_effect` to that phase, with fields such as `slowdown_p99`, the victim's `contended` p99 over its `quiet_pre` p99. The record keeps the neighbor's phase too, with role `neighbor`, to show the load it made. [Neighbor jobs](qualification.md#neighbor-jobs) gives the plan fields, and [Neighbor passes, target lists, and node sweeps](timing-protocol.md#neighbor-passes-target-lists-and-node-sweeps) gives the timing.

## Example: one plan from campaign to report

You want to know how fast a shared mount creates files at 2 and at 4 ranks, and how far the rate moves between repeats.

1. You write a plan with one target name, `shared`, and one plan job, `create`. It runs the benchmark `metadata.create` with `matrix: {ranks: [2, 4]}` and `repeat: 3`. The matrix gives two cells, 2 ranks and 4 ranks, and 3 repeats of each give 6 jobs.
2. You write a site profile that maps `shared` to `/mnt/shared` on your cluster, and you submit the plan as a campaign on that site. The campaign runs a canary job first, then the 6 jobs one at a time. Each job runs `prism run metadata.create --job <job file>` on its ranks, and its rank 0 writes one record. `prism remote fetch` brings the 6 records back to the campaign dir's `records/`.
3. You run `prism report <campaign dir>/records --plan plan.yaml --out report`. Without `--run`, the 6 records make one run, which the report names by its target label, `shared`. The run has one benchmark, `metadata.create`, with one phase, `create`, and two cells, so its run page draws two points, at 2 ranks and at 4 ranks. Each point marks the median of its 3 repeats, with whiskers from the min to the max, and it is solid unless a caveat makes it hollow. So `prism run` executed each of the 6 jobs, 6 `run_id`s name their 6 records, and the report holds one run.
4. You change one mount option, run the plan again as a second campaign, and report both record sets with `prism report --run before=<first campaign dir>/records --run after=<second campaign dir>/records --out compare`. The report now holds two runs, `before` and `after`, one system in two configurations. On the run index, tick both runs and press Compare to overlay them.
