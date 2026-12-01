# How PRISM schedules a plan

This page explains how `prism remote` turns a plan into scheduler jobs, in what order it submits them, how it tracks each one, and what happens when one fails. It lets you predict what a campaign will submit before you approve its node-hours. [slurm.md](slurm.md) covers one job's path on the cluster, and [remote.md](remote.md) is the reference for every command, field, and exit code named here. The state machine lives in `src/prism_bench/remote/campaign.py`.

A campaign is one plan run on one site. `prism remote submit` creates it in a local campaign dir and on the cluster under `W/campaigns/<name>`, where `W` is the site's `access.workdir` and `<name>` is the last part of the campaign dir.

## A plan expands into jobs

A job is one repeat of one cell of one plan job. A cell is one combination of a plan job's `matrix`, such as `ranks: [1, 2]`. `expand` in `src/prism_bench/plan/expand.py` lists the jobs in run order:

1. The repeat index is outermost across the whole plan. Every cell runs once before any cell runs twice, so slow drift on the storage spreads over every cell.
2. Within one repeat, plan jobs keep their plan order, and each job's cells keep matrix order.
3. A cell whose job has a `baseline_target` criterion runs on the baseline target right after its own target.
4. A plan with an `anchor` runs it first and last, once each, so `prism report --campaign` can compare the two runs and mark a campaign whose system moved while it ran ([Anchors](qualification.md#anchors)).

A campaign orders only its own jobs. To compare configurations that need a campaign each, run the campaigns in the order A, B, A, B, as [Compare configurations across campaigns](qualification.md#compare-configurations-across-campaigns) explains.

Each job's id is the first 12 hex digits of the sha256 of its scenario, params, target name, ranks, and repeat index, and its neighbor, or which run of the anchor it is, when it has one. Target names are hashed, not paths, so one plan gives the same ids on every site, and records, manifests, and campaigns all key on them. When two plan jobs name one baseline cell, the cell has one id and runs once. A neighbor load runs inside its victim's job, under one allocation, never as a second scheduler job.

The dry run at the end of this page uses the plan [`tests/fixtures/plans/dryrun.yaml`](../tests/fixtures/plans/dryrun.yaml), which has two jobs and `defaults: {repeat: 2}`. `create` runs `metadata.create` at `ranks: [1, 2]` with `files_per_rank: 1000` and `duration_s: 2`, and `sleep` runs `selftest.sleep` at 2 ranks with `ops: 100` and `tolerance_ns: 1000000000`. `prism plan expand tests/fixtures/plans/dryrun.yaml --site sites/local.yaml --out DIR` expands it into six jobs in this order, which `tests/unit/test_plan_expand.py::test_dryrun_fixture_job_ids` pins:

| Order | Job id | Plan job | Ranks | Repeat |
| --- | --- | --- | --- | --- |
| 1 | `3d39b2a827cd` | `create` | 1 | 0 |
| 2 | `ce2f0f45a533` | `create` | 2 | 0 |
| 3 | `8202efbb4843` | `sleep` | 2 | 0 |
| 4 | `221add90ad06` | `create` | 1 | 1 |
| 5 | `e7405b787dec` | `create` | 2 | 1 |
| 6 | `16abb1e7ecd4` | `sleep` | 2 | 1 |

## A quick profile shortens timed phases

`--profile quick` gives a smoke test or a CI run short phases without an edit to the plan. `prism plan validate`, `prism plan expand`, `prism remote submit`, and `prism report` take it, and `apply_profile` in `src/prism_bench/plan/expand.py` applies it before expansion:

- Each job whose scenario's `duration_s` defaults to a number gets `duration_s: 30`.
- A job whose scenario's `duration_s` defaults to null keeps it, so its phases run fixed work. For example, each rank of `metadata.stat` stats `files_per_rank` files. Under a 30 s stonewall, each rank that finishes that work in less time would count in [`exhausted_ranks`](metrics.md#exhausted_ranks). When some ranks but not all did, the phase would get the `work exhausted` caveat, which makes a criterion on it inconclusive.
- Each job whose scenario has the `events` param gets `events: 1`.
- A job keeps its own value when the plan's `defaults.params`, the job's `params`, or its `matrix` names the param.
- A neighbor's params stay as the plan gives them, and so do the canary jobs, which run `selftest.sleep` for 10 ops.

`prism run --profile quick` does the same for one run, unless `--set` or `--params` names the param. A job file already holds its params, so `prism run --job` with `--profile` exits 2 with kind `usage`.

`fio.job` has neither param and runs its job file as written. So under the profile, its default job, `fast`, still runs each section for 300 s after a 30 s `ramp_time`, as `src/prism_bench/fio_jobs/fast.fio` sets. A smoke run passes `job=tiny` instead, which the [fio.job](../src/prism_bench/scenarios/docs/fio.job.md) page describes.

The values become part of each job's params. So a job that the profile changes has another job id than the same cell without the profile, its record's `params` show the values, and `prism report` never puts its record and a default record in one cell, because `_cell` in `src/prism_bench/summary.py` keys on the params. A job that the profile leaves as it is keeps the job id of its default cell. `prism remote submit --profile quick` stores the plan with the values as the campaign's `plan.yaml`, and the next submit, `prism remote status`, and the report at the end of `prism remote follow` read them from that copy. A later submit of the original plan without `--profile quick` exits 2 with kind `context_conflict` at `plan`.

`prism report --plan plan.yaml --profile quick` applies the profile before it matches records by job id, so it judges the records of the jobs that `prism plan expand plan.yaml --profile quick` wrote. Without `--profile quick`, the report looks for the default job ids, so each criterion on a job that the profile changes is inconclusive with reason `missing record`. `prism report --profile quick` without `--plan` exits 2 with kind `usage`. `tests/unit/test_plan_evaluate.py::test_report_quick_profile` pins these rules.

## Canary jobs run first

Before any plan job, a campaign runs short canary jobs that prove the bundle, the rendezvous, the markers, and the records on each target. `canary_plan` builds them:

- One `selftest.sleep` job of 10 ops with a 1 s `tolerance_ns` for each distinct target of the plan's jobs and their neighbors, at the smallest rank count of any job. A campaign that an earlier PRISM started keeps the canaries it counted, which take the default tolerance.
- One more at `2 * ranks_per_node` ranks, on the target of the first job that spans nodes, when some job spans nodes and no canary does. It fails fast when `PRISM_PORT` is blocked between nodes.
- Each canary requires what the plan's scenarios and neighbors require, such as `torch` or `fio`, plus `gpu` when a job or its neighbor runs `device: cuda` and `fsspec` when a job or its neighbor runs `api: fsspec`.

The first submit sends only the canary jobs. Before the first one, it runs `sbatch --test-only` on each canary's `launch.sh`, so a wrong partition, account, or QOS fails before any job is queued. Plan jobs go out on a later submit, and only after three checks:

1. Every canary job succeeded and its record and log tail were fetched.
2. Every canary's newest attempt left an `ok` record that carries its own job id and whose `run_id` that attempt's log tail names. A record of an earlier attempt does not count. A canary whose newest attempt exited 0 without one, such as one whose record fetch quarantined, makes submit exit 2 with kind `context_conflict` at `canary`.
3. For each target path a canary rank saw, the login node runs `findmnt`. A login node that sees another shared filesystem type there, such as NFS where the rank wrote into a container's root filesystem, makes submit exit 2 with kind `context_conflict` at `mounts.<name>`. A path the login node cannot see, or sees as another local type, adds a warning, and so does each path on a login node without `findmnt`, which submit then does not compare.

## Each job moves through eight states

`campaign.json` on the laptop is a cache. On every poll, `reconcile` derives each job's state again from the markers of its newest attempt under `W` and from the scheduler's queue, so a lost laptop loses nothing. [States](remote.md#states) gives the rule table, where the first matching row wins.

An unrecorded attempt is an attempt dir newer than the attempt `campaign.json` names. It appears when `prism remote status --site S --campaign DIR` rebuilds a campaign from a `campaign.json` that an earlier PRISM uploaded without attempts, so every job comes back at attempt 0. It also appears after a submit that queued jobs but never wrote `campaign.json` on the laptop. Status treats the unrecorded attempt as just submitted and then applies the rule table, so a `planned` or `failed` job can move straight to any state its markers and queue entry show. A rebuild from a current copy starts each job at the attempt the copy names, `submitted` when that attempt is above 0, and the first poll applies the rule table. In step 14 of the [dry run](#a-dry-run-on-the-local-scheduler), a rebuild turned all 7 jobs `succeeded` in one status call. A job whose attempt dirs vanish from the cluster reads as `planned` again at the same attempt, so the bound still counts that run (row 12 of [States](remote.md#states)), unless the queue still lists a live run of it, and when they come back it goes on from the markers of its recorded attempt. A job at attempt 0, such as one rebuilt from an earlier PRISM's copy, with a live run tagged with its id reads as `ambiguous` instead, because a resubmit would run it twice. A job whose newest attempt dir vanishes while older ones stay keeps that attempt and its cost, and reads as `ambiguous` unless the queue lists its run (row 13), so the result of an older attempt never stands in for it.

```mermaid
stateDiagram-v2
    [*] --> planned: submit creates the campaign
    planned --> submitted: submit, sbatch printed a handle, or status, an unrecorded attempt is pending
    planned --> ambiguous: submit, sbatch failed, or status, an unrecorded attempt has no handle or started marker
    planned --> running: status, an unrecorded attempt is active
    planned --> succeeded: status, an unrecorded attempt has exit_code 0
    planned --> failed: status, an unrecorded attempt has an exit_code that is not 0
    planned --> cancelled: status, an unrecorded attempt has a confirmed cancel
    submitted --> running: status, the queue shows it active
    submitted --> succeeded: status, exit_code is 0
    submitted --> failed: status, exit_code is not 0
    running --> succeeded: status, exit_code is 0
    running --> submitted: status, the queue lists it as pending again
    running --> failed: status, exit_code is not 0
    failed --> succeeded: fetch or status, the fetched log tail names an ok record of the attempt
    submitted --> lost: status, out of the queue for 60 s with no exit_code
    running --> lost: status, out of the queue for 60 s with no exit_code
    lost --> submitted: status, the queue lists it as pending again
    lost --> running: status, the queue lists it as active again
    lost --> succeeded: status, a late exit_code of 0
    lost --> failed: status, a late exit_code that is not 0
    ambiguous --> submitted: status finds a queued job tagged with its id, or submit retries ambiguous
    ambiguous --> running: status finds a started marker or a running tagged job
    ambiguous --> succeeded: status, a late exit_code of 0
    ambiguous --> failed: status, a late exit_code that is not 0
    submitted --> ambiguous: status, a queue state PRISM does not know
    running --> ambiguous: status, a queue state PRISM does not know
    lost --> ambiguous: status, a queue state PRISM does not know, or submit retries it and sbatch fails
    ambiguous --> lost: status, a known handle out of the queue for 60 s with no exit_code
    failed --> submitted: submit retries failed, or status, an unrecorded attempt is pending
    failed --> running: status, an unrecorded attempt is active
    failed --> succeeded: status, an unrecorded attempt has exit_code 0
    failed --> ambiguous: status, an unrecorded attempt has no handle or started marker, or submit retries it and sbatch fails
    planned --> lost: status, the attempt dirs came back and the known handle stayed out of the queue for 60 s
    failed --> cancelled: status, an unrecorded attempt has a confirmed cancel
    lost --> submitted: submit retries lost
    submitted --> cancelled: cancel
    running --> cancelled: cancel
    lost --> cancelled: cancel
    ambiguous --> cancelled: cancel
    cancelled --> submitted: status, scancel did not stop it and the queue lists it as pending
    cancelled --> running: status, scancel did not stop it and the queue lists it as active
    cancelled --> ambiguous: status, scancel did not stop it and the queue state is one PRISM does not know
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]: once an exit_code or the queue confirms it
```

| State | Meaning | What moves it |
| --- | --- | --- |
| `planned` | No attempt dir is visible, or `campaign.json` names no attempt for the job. Usually no attempt dir exists yet | `prism remote submit` claims the job's next attempt, `attempts/1` for a job without one, and runs `sbatch`. After a rebuild from an earlier PRISM's copy, or a submit that never wrote `campaign.json`, `prism remote status` reads the unrecorded attempt and moves the job to the state its markers and queue entry show |
| `submitted` | The queue lists the job as `PENDING`, or submit just queued it | `prism remote status`, once the queue or a marker changes |
| `running` | The queue lists the job as active, such as `RUNNING` or `COMPLETING`, or the preamble wrote `started` and no handle is known | `prism remote status`, once `exit_code` appears or the queue changes |
| `succeeded` | The newest attempt's `exit_code` is 0, or it is not 0 and fetch brought an `ok` record of the job that the attempt's log tail names, as when the time limit kills a job in teardown | `prism remote fetch` brings its record and log tail, which counts it as fetched. The state stays |
| `failed` | The newest attempt's `exit_code` is not 0, such as 143 after a time limit, and no `ok` record of that attempt was fetched | `prism remote submit --retry failed` starts the next attempt once its `other_runs` lists no run. When that submit never wrote `campaign.json`, `prism remote status` reads the unrecorded attempt and moves the job to the state it shows |
| `lost` | A known handle left the queue, or shows a final state such as `NODE_FAIL` or `CANCELLED`, with no `exit_code` for 60 s on the cluster clock | `prism remote submit --retry lost` once its `other_runs` lists no run. At `prism remote status`, a late `exit_code` turns it `succeeded` or `failed`, and a queue that lists it again turns it `submitted` or `running` |
| `cancelled` | A `cancel` marker, confirmed by an `exit_code` or by the job leaving the queue | Before it is confirmed, `prism remote status` turns it back to `submitted`, `running`, or `ambiguous` by the queue entry when `scancel` did not stop the job. Once confirmed, nothing in this campaign moves it, and `--retry` does not accept it |
| `ambiguous` | No handle and no marker that explains the job, such as after a failed `sbatch`, which may still have queued it, two live queued jobs tagged with its id, a live tagged job of a job at attempt 0, a vanished newest attempt dir, or a queue state PRISM does not know | `prism remote status` adopts the one live queued job tagged with its job id and this campaign's nonce or reads a late `exit_code`, or `prism remote submit --retry ambiguous` once its `other_runs` lists no run. A known handle out of the queue for 60 s turns it `lost` |

The 60 s wait before `lost` outlasts `squeue` lag and NFS attribute caching between the batch host and the login node (`LOST_AFTER_S`). A job that reaches the time limit or `scancel` gets SIGTERM first, which the preamble turns into exit 143.

A pending job that someone cancels outside this campaign, with their own `scancel` or as an admin, never runs the preamble, so it turns `lost` too, not `cancelled` (the `cancelled-outside-prism` case of `test_reconcile`). `cancelled` records a decision made through `prism remote cancel`, and `--retry` does not take it. A cancel from outside the campaign is not that decision, so `--retry lost` can resubmit the job, and `next` asks you first. `squeue` shows only the state `CANCELLED`, not who cancelled. Where the cluster keeps job accounting, `sacct -X -j <handle> -o JobID,State%30` shows `CANCELLED by <uid>` (inferred from sacct output, PRISM does not run sacct).

`prism remote cancel` first reads the markers and the queue as status does, so it acts on each job's newest attempt, even one that a cut submit never recorded in `campaign.json`. It marks a job `cancelled` in `campaign.json` at once when it sent the job's handle to `scancel`, and the next status confirms it from the markers and the queue. A job with no handle and no one live run tagged with its id keeps its state and gets a warning. A job that `scancel` did not stop reads as `running` again at the next status, and a second cancel reaches the scheduler again.

## Jobs of one campaign run one at a time

Submit sends jobs in `campaign.json` order: the canary jobs, then the plan jobs in expansion order. Every job of a campaign runs under the Slurm job name `prism-<name>` with `--dependency=singleton`, which lets a job start only after every earlier job of that name and user has ended (sbatch(1)). So the jobs of one campaign never overlap, and no two of them load the storage at once. `--exclusive`, which the shipped and drafted sites carry, keeps other tenants off a job's nodes, not off its storage, so other users' jobs can still share the filesystem under test.

Without campaigns, `plan expand --site` writes a manifest whose Slurm `submit` line is `sbatch --wait <launch.sh>`, which returns when its job ends. Running the lines in order, as `jq -r '.jobs[].submit' manifest.json | sh` does, gives the same one-at-a-time order ([site-profiles.md](site-profiles.md#what-plan-expand---site-writes)).

## Run one benchmark at a time on a storage system

Start a benchmark on a storage system only when no other benchmark runs on it, so that the load each run measures is its own. Do not run two campaigns on one storage system at once, such as a campaign under `--profile quick` beside a full one. Do not run PRISM beside another benchmark on it either, such as fio, IOR, or mdtest. Count the targets that reach one storage backend as one system, such as two exports of one filer, or the mounts of one storage cluster on two compute clusters. Runs on different storage systems may overlap.

PRISM keeps runs apart in two cases only:

- On Slurm, the jobs of one campaign, as [Jobs of one campaign run one at a time](#jobs-of-one-campaign-run-one-at-a-time) describes. `--dependency=singleton` makes a job wait only for earlier jobs of its own job name and user (sbatch(1)). So the jobs of two campaigns with different names can run at the same time.
- With the `local` scheduler, the jobs of every campaign of one user on one host, one at a time in submit order (`test_local_fifo_across_campaigns`).

Nothing in PRISM keeps these off a storage system while a run uses it: another user's jobs, a campaign on another host or cluster, the jobs you start yourself with `prism run` or a manifest's `submit` lines, and another tool's benchmark. PRISM takes no lock on a storage system, so keep your runs apart yourself. The [disclosure](summary.md#disclosure) of `prism report` lists every pair of its runs on one mount source whose windows overlap, so a breach of this rule shows after the fact.

A [neighbor job](qualification.md#neighbor-jobs) is the one exception. It measures one benchmark, the job's scenario, while a load generator, the neighbor, runs beside it inside the same job.

## Before a dense campaign on shared storage

A campaign is dense when a job runs 64 or more agents or ranks per node, or spans 4 or more nodes, on a storage system that other people use. This page draws the line there as a judgment call, not a measured limit of any storage system. PRISM takes no lock on a storage system and stops no job for the load it puts there, so these steps are yours.

1. Ask the storage owner first. Name the export, the time window, the plan, its stages, and the projected peak client load of step 2. Keep their answer with the campaign.
2. State the projected peak client load beside the node-hour bound. Project it from a calibration run on one node with fewer than 64 agents or ranks. That run is not dense, so it needs no consent of its own. Multiply its ops per second per agent or rank by the client operations per op, then by the agents or ranks per node, then by the nodes. The rate per agent falls once a node saturates, so the projection likely overstates the op rate (inferred). The client operations per op measured on one node may differ at the target density, so the projection is an estimate, not a bound. On NFS, a phase's client operations per op are the sum of its `phases[].client[].rpc_ops` over every entry, each node and op class, divided by its `phases[].ops`. For example, 30 steps/s per agent at 50 RPCs per step is 96,000 RPCs/s per node at 64 agents per node, and 384,000 RPCs/s on 4 nodes. Off NFS, `rpc_ops` is null, so state the op rate. On Lustre, also state the `phases[].client[].llite` counters where they are readable, and say that the share of them that reaches the server is unknown.
3. Run on a test export before a production export when one exists.
4. Stage the plan, starting with the cells with the fewest agents or nodes. `prism plan expand --json` prints each job's id. Submit with one `--only ID` for each job of the stage. Give `--max-node-hours` the bound through that stage, which also counts every run that earlier stages sent ([Budget](remote.md#budget)). The first submit sends only the canary jobs. Once they are fetched, run the same submit again to send the stage. While a job of a later stage is still planned, `next` names the submit of every planned job. That submit needs a larger limit, so `prism remote follow` stops at it at once. Drive the stage with `prism remote status --campaign DIR --wait-s 540` and `prism remote fetch --campaign DIR` until its jobs have finished and been fetched. Read its records with `prism report DIR/records`. Send each later stage the same way. For the last stage, run the submit that `next` names, then `prism remote follow --campaign DIR`.
5. Run in the window the owner agreed to, with no other benchmark on the system ([Run one benchmark at a time on a storage system](#run-one-benchmark-at-a-time-on-a-storage-system)).
6. When the owner asks you to stop, run `prism remote cancel --campaign DIR`. It cancels only this campaign's jobs.
7. Run every campaign of a study from one PRISM build, which each record names by `tool.source_digest`. The summary never pools records of a scenario at two versions, so an upgrade that raises a scenario's version splits the results.

## Submit sends jobs in steps that fit the timeout

Submit runs `submit.sh` on the login node in as many steps as the jobs need, and `access.timeout_s` bounds each step. The first step checks the PRISM there, uploads the campaign files, and runs `plan expand`. Submit then sends the step one job at a time, each once the step has answered the job before ([Campaigns](remote.md#campaigns)). After the first job, it sends a job only while the step is younger than half of `access.timeout_s` on this host's clock, under every access, and it leaves the other jobs to the next step. That half counts the access connect, and the other half covers the one job that may start just before it ends. Before the next step starts, submit writes `campaign.json` with every job the finished step took.

At 2.5 s per `sbatch`, 1 s per PRISM call on the login node, and the default `timeout_s` of 60, the first step spends 3 s on the PRISM check and the two `plan expand` runs and submits 11 jobs, and each later step submits 12 jobs in 30 s, under every access (`test_submit_fits_step_timeout`, under `via: local` and `via: command`, on a fake clock). So 200 jobs go out in 17 steps. Give your shell tool a timeout that covers the whole submit. When the tool kills a submit anyway, run it again. `campaign.json` holds every job that submit sent a step, and the rerun adopts the jobs that went out and submits the rest, as below. If the tool killed the submit by SIGTERM, SIGHUP, or SIGKILL after its first step uploaded its copy of `campaign.json`, the rerun's bound counts one extra run for each job that the killed submit never sent a step ([Budget](remote.md#budget)).

A step can still run past `access.timeout_s`, such as when one `sbatch` hangs. Submit then records each job it sent the step, with the answers that arrived before PRISM killed it, and exits 4 with `io_error` at `remote.submit`. A second detail says how many of the selected jobs `campaign.json` records and that no step took the rest. Run the same submit again. It never submits an attempt twice, because the killed step claimed `attempts/<n>` for each job it was sent and reached, and the rerun reads those claims in its status poll before it selects jobs. The poll reads the job's `handle` marker, or adopts the queued job tagged `prism:<job_id>:<nonce>` (row 8 of [States](remote.md#states)). `test_submit_timeout_then_adopt` runs this path. When the submit's last write succeeds, the rerun sends each job that no step took at its next attempt and counts that run once in the bound ([Budget](remote.md#budget)). Before a step claims attempt `n` of a job, it claims attempt `n - 1` when no dir holds it, and submits nothing for it. So a step that was sent that attempt, hung before its claim, and wakes up after the rerun finds the attempt claimed, and sends nothing (`test_rerun_fences_the_attempt_a_hung_step_left_unclaimed`). A job with an older attempt dir, such as a retried one, reads as `ambiguous` at the attempt the upload named, since no dir holds that attempt (row 13 of [States](remote.md#states)), and `--retry ambiguous` sends it past that attempt in the same way (`test_retry_fences_the_attempt_a_hung_retry_left_unclaimed`). When `--retry ambiguous` sends the next attempt of a job whose `sbatch` hung after its claim, and that `sbatch` then queues its run, `other_runs` lists the run, which keeps the job in flight until the run ends or `prism remote cancel` cancels it ([States](remote.md#states)). Once the run ends, and while that run's attempt holds evidence on the cluster that the campaign dir lacks, `next` names a fetch before the report or any retry advice for the job, as [Next action](remote.md#next-action) says (`test_report_waits_for_an_older_run_that_ends_after_its_retry_passed`, `test_status_fetches_an_older_canary_run_that_ended_after_the_last_fetch`, and `test_status_names_a_fetch_for_older_attempt_evidence_the_dir_lacks`). Under ssh, PRISM kills only the local ssh process, so a step stuck on the login node, such as in a hung `sbatch`, keeps running there. It can still finish that `sbatch`, or claim and submit the job it was sent when it hung before that job's claim. It takes no other job, because it gets no further line on stdin (`test_a_step_that_outlives_its_submit_makes_the_scheduler_call_it_claimed` and `test_a_step_whose_lines_stop_arriving_claims_no_job_the_laptop_did_not_send`, under `via: command`). Such a job keeps its attempt claimed, and when that attempt's dir and answer never show, its cell stays inconclusive, as [Campaigns](remote.md#campaigns) says.

## The budget bounds every attempt

Submit refuses a plan before it writes anything, on the laptop or on the cluster, when its node-hour bound is above `--max-node-hours`, or when `--max-node-hours` is above the site's `limits.max_node_hours`. Both exit 2 with kind `validation` at `--max-node-hours`. `node_hour_bound` computes the bound and rounds it up to 0.01, the number submit compares and prints:

```text
bound = (max_job_minutes * 60 + kill_grace_s) / 3600 * sum over jobs of nodes * (attempts so far + 1 if this submit selects the job)
```

The selected jobs are every `planned` job, canary or plan, and every job in a `--retry` state, except a job whose `other_runs` lists a run, and with `--only` only the listed plan jobs among them. So the first submit, which sends only the canaries, still needs a limit that covers every planned plan job. `limits.max_job_minutes` is also each job's `--time`, so a run ends at the wall limit, or `limits.kill_grace_s` later by SIGKILL when it ignores SIGTERM. A process that SIGKILL cannot end ([What SIGKILL cannot end](launch-your-own.md#what-sigkill-cannot-end)) holds its node longer, and the bound does not count that time ([Budget](remote.md#budget)). That grace is 30 s for `local`, and for Slurm it is `KillWait`, 30 s by default, plus 60 times `OverTimeLimit` in minutes (slurm.conf(5)), which the site states in `kill_grace_s`. Submit computes the bound again from the attempts that one status poll reads on the cluster ([Budget](remote.md#budget)). That poll does not see the jobs that a submit from another copy of the campaign dir sends after it. So two copies driven at once can pass the cap ([Campaigns](remote.md#campaigns)).

In the dry run, `sites/local.yaml` gives every job one node, 60 minutes, and the 30 s kill grace, 3630 node-seconds per run. The first submit counts one canary and six plan jobs, 7 * 3630 / 3600 node-hours, rounded up to 7.06, and `--max-node-hours 7` exits 2 with `bound is 7.06 node-hours, limit given is 7`, writing nothing. After the canary's one attempt, `next` asks for the same 7 runs to submit the plan jobs. The `next` argv carries the bound plus `NODE_HOUR_BUFFER_PERCENT`, 5%, rounded up to 0.01, or the limit you approved when it covers the bound and is smaller, and never more than the site's `limits.max_node_hours`, here 7.06, and the agent confirms it with you before it runs it ([Budget](remote.md#budget)).

Every part of a run counts against `limits.max_job_minutes`, not only the measured phases. Setup, cache preparation, verify, teardown, and the workdir removal grow with the file count, and on a network filesystem each file can wait on a reply from the server (inferred). `cold` preparation runs one `syncfs` per filesystem, then advises every file, and each retry advises every file again ([Cache preparation](timing-protocol.md#cache-preparation)), so it still grows with the file count. On btrfs it took 15.0 and 18.6 s for 100,000 files of 32 KiB (measured). Before you plan a job with many files, run it once at its full file count, or time setup and teardown on a smaller one and scale, and set `max_job_minutes` above that total. A job killed after it wrote its record still counts as measured, as the failure table below says, but a job killed earlier measures nothing.

A resume checks the site against what the campaign counted and what its canary checked. A site that gives a job other nodes, through another `launch.ranks_per_node`, another `limits.max_job_minutes` or `limits.kill_grace_s`, another path for a plan target in `mounts`, or another `cache_drop`, exits 2 with kind `context_conflict` at that field. To change any of them, start a new campaign.

## You decide every retry

PRISM never retries a job on its own. `--no-requeue` stops Slurm from rerunning a job, and a failed, lost, or ambiguous job waits for you. `next` then asks the user, with `why` naming each failed job's log tail and the flag to retry with, such as `--retry failed,lost`.

`prism remote submit --retry failed,lost,ambiguous` starts the next attempt of each job in those states whose `other_runs` lists no run. The new attempt writes into a fresh `attempts/<n+1>/`, or past a greater attempt that the uploaded `campaign.json` names ([Budget](remote.md#budget)), the older attempt dirs stay, and the budget counts every attempt. Until every canary has succeeded and been fetched, submit sends only canary jobs, so `--retry` applies to them. `--only <job_id>` sends just the listed plan jobs. A `cancelled` job cannot be resubmitted in its campaign.

## Status names the next command

`prism remote status` runs `status.sh`, which reads the queue with `squeue -t all`, then every marker under the campaign. The queue read comes first, so a failed `squeue` exits 4 at `remote.status` and changes nothing, rather than reading as an empty queue that starts the 60 s clock. With `--wait-s N`, at most 540, status polls again after 2, 4, 8, and 16 s, then every 30 s, while a job is in flight, and returns on the first changed state.

`submit`, `status`, and `cancel` print `next`, and `fetch` does not. An agent runs `next.argv`, and runs status after a fetch. `next` is the first match of this order, applied to the canary jobs first and then to every job ([Next action](remote.md#next-action)):

1. The pinned bundle is missing on the cluster: `prism remote deploy`.
2. A planned job: `prism remote submit` with its cap, which you confirm, or a question when the bound is above the site's `limits.max_node_hours`.
3. A job in flight: `prism remote status --wait-s <n>`.
4. A finished job not fetched, or a job fetched incomplete: `prism remote fetch`.
5. A failed, lost, cancelled, or ambiguous job: ask the user.
6. Side files that the cluster holds and the last fetch left for a later one: `prism remote fetch`.
7. Every job succeeded and fetched: `prism report --campaign <campaign dir>`.

`prism remote cancel` writes a `cancel` marker in the newest attempt of each submitted, running, lost, or ambiguous job, then runs `scancel` on the handles it recorded for the attempts it marked, in `campaign.json` or in the attempt's `handle` or `started` marker, when the queue still lists them with this campaign's tag, never by name or user. An attempt that already wrote its `exit_code` gets no marker and no `scancel`. `prism remote status --site S --campaign DIR` rebuilds a lost campaign dir from the `campaign.json` and plan that submit uploaded, and the next fetch brings the records back.

## The local scheduler runs the same machine on one host

A site with `scheduler: local` and `access: {via: local}` runs every campaign command on the host where you run `prism`. The canary, the budget, the states, `next`, fetch, cancel, and resume all work as on Slurm. The scheduler fragment `remote/scripts/local.sh` replaces `slurm.sh`.

| | Slurm | `local` |
| --- | --- | --- |
| Who runs a job | Slurm, on the nodes it allocates | One detached supervisor per job on this host |
| Handle | The Slurm job id, `id` or `id;cluster` | `<pid>-<start tick>-<boot id>` of the supervisor |
| Header line | `#SBATCH` lines | `#PRISM_LOCAL --time=<max_job_minutes>` |
| Preflight | `sbatch --test-only` | `bash -n` and a check for the time line |
| Ranks start through | `srun` | `prism launch`, with `PRISM_RDZV=127.0.0.1:<port>` |
| One at a time | Per campaign, through `--dependency=singleton` | Across every campaign of the user on this host, in submit order |
| Wall limit | Slurm's `--time`, SIGTERM then SIGKILL | A watchdog sends SIGTERM at `max_job_minutes` and SIGKILL 30 s later |
| Queue states | Every Slurm state, final ones kept for `MinJobAge` | `PENDING` and `RUNNING`. A run leaves the queue as it ends |
| Cancel | `scancel` of the recorded handles | SIGTERM to the process group of each supervisor whose handle matches |
| Nodes | `launch.ranks_per_node` | One. `ranks_per_node: null` puts every rank on this host |
| Other tenants | `--exclusive` keeps them off the nodes | Only this user's PRISM jobs are kept apart |

The local queue lives in `PRISM_LOCAL_SPOOL`, by default `/tmp/prism-local-<uid>`, and needs Linux. A spool that another user could control ends every submit, status, and cancel step with exit 4, as [Campaigns on this host](remote.md#campaigns-on-this-host) says. A run keeps the queue until no process of its job's process group is left, and until no process of a workflow child's recorded group is left that it proves is its own or that is on its way out, unless a `kill -9` of the run came before PRISM recorded the child's group. [Campaigns on this host](remote.md#campaigns-on-this-host) gives the shipped site and its limits.

## A dry run on the local scheduler

This run used the six-job plan above on a copy of `sites/local.yaml` whose `mounts.scratch` and `access.workdir` point into a temp dir. Each command after the first followed the `next` of the one before, from the first submit to the report, with a status after each fetch. Then step 14 moved the campaign dir away and rebuilt it from the copy on the cluster. Paths are cut to the campaign dir name. The canary's job id comes from its params, which a later PRISM can change, so a current build may print another id for this plan.

| Step | Command | Result |
| --- | --- | --- |
| 1 | `prism remote submit --site site.yaml --plan plan.yaml --campaign campaigns/dryrun --max-node-hours 7.06 --json` | Canary `e4ffe6018c13` submitted. `next` is status, `canary in flight` |
| 2 | `prism remote status --campaign dryrun --wait-s 540 --json` | `1 of 7 jobs done, 6 planned.` `next` is fetch, `canary finished and not fetched` |
| 3 | `prism remote fetch --campaign dryrun --json` | `{"fetched": 1, "skipped": 0, "rejected": 0, "quarantined": [], "missing": [], "missing_count": 0, "deferred_side_files": 0}` |
| 4 | `prism remote status --campaign dryrun --json` | `next` is submit with `--max-node-hours 7.06`, `6 jobs planned; the bound is 7.06 node-hours, so confirm the limit of 7.06 with the user before you submit` |
| 5 | `prism remote submit --site dryrun/site.yaml --plan dryrun/plan.yaml --campaign dryrun --max-node-hours 7.06 --json` | Six plan jobs submitted in the order of the expansion table |
| 6 to 10 | `prism remote status --campaign dryrun --wait-s 540 --json` | `2 of 7 jobs done, 5 pending.`, then `2 of 7 jobs done, 1 running, 4 pending.`, then `4 of 7 jobs done, 1 running, 2 pending.`, then `6 of 7 jobs done, 1 running.`, then `7 of 7 jobs done.` with `next` fetch, `6 jobs finished and not fetched`. No poll saw two jobs running |
| 11 | `prism remote fetch --campaign dryrun --json` | `{"fetched": 6, "skipped": 1, "rejected": 0, "quarantined": [], "missing": [], "missing_count": 0, "deferred_side_files": 0}` |
| 12 | `prism remote status --campaign dryrun --json` | `next` is the report, `every job succeeded and is fetched` |
| 13 | `prism report dryrun/records --plan dryrun/plan.yaml --json` | `verdict` `pass`, `missing_jobs` empty |
| 14 | `mv campaigns/dryrun campaigns/dryrun.bak`, then `prism remote status --site site.yaml --campaign campaigns/dryrun --json` | The uploaded `campaign.json` has no `state` fields. Status prints `7 of 7 jobs done.`, with `changed` true, because all 7 jobs turned `succeeded` in one call. `next` is fetch, `canary finished and not fetched` |

The `launch.sh` the local scheduler wrote for job `ce2f0f45a533`, the 2-rank `create` cell, with the temp dir cut to `<tmp>`:

```bash
#!/usr/bin/env bash
#PRISM_LOCAL --time=60
set -euo pipefail
M=<tmp>/w/campaigns/dryrun/jobs/ce2f0f45a533
A="$M/attempts/${PRISM_ATTEMPT:-0}"
mkdir -p "$A"
echo "${PRISM_HANDLE:-unset}" > "$A/started.tmp" && mv "$A/started.tmp" "$A/started"
trap 'echo $? > "$A/exit_code.tmp" && mv "$A/exit_code.tmp" "$A/exit_code"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"
prism launch --ranks 2 -- prism run metadata.create --job <tmp>/w/campaigns/dryrun/jobs/ce2f0f45a533/job.json --out <tmp>/w/campaigns/dryrun/records
```

## Failure handling

Each row names what PRISM does, the exit code and kind you see, and the command that moves the campaign on. The job exit code is the attempt's `exit_code` marker. A command exit code is what a `prism remote` command or a rank returns.

| Event | What happens | Exit code and kind | Job state | Next command |
| --- | --- | --- | --- | --- |
| A rank dies, or its host stops answering, after the join | Every other rank raises `RankLost`, and rank 0 writes a record whose error names the lost rank after anything else that failed, by the rule of [Findings](timing-protocol.md#findings). If rank 0 is the one lost, no record is written. A loss before every rank agreed how the run ended leaves on the target what [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists | Ranks exit nonzero, rank 0 with the code of its record's error kind, such as 4 for `rank_lost`, or 3 when a skip leads. `srun` then exits nonzero, so the job's `exit_code` is not 0 (inferred) | `failed` | Read the log tail and remove what the run left on the target by hand, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists, then `submit --retry failed` |
| A rank never joins within `PRISM_RDZV_TIMEOUT_S` | Every rank stops before the run id exists, so no record is written | Ranks exit 4, `rank_lost` | `failed` | Check `PRISM_PORT` between nodes, then `submit --retry failed` |
| The job reaches `limits.max_job_minutes` before every rank agreed how the run ended, such as in setup, cold preparation, or verify | Slurm sends SIGTERM, and the preamble's TERM trap exits 143. Each rank that gets SIGTERM runs only its scenario's release step once setup has started and exits 143 without writing a record. Rank 0 removes the workdir it created (`test_sigterm_releases_and_removes_the_workdir`), and every other rank that created one, as under a target list, leaves it. What the scenario keeps outside the workdir stays too, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists. SIGKILL `kill_grace_s` later, or a lost node, also leaves rank 0's workdir | Job `exit_code` 143 | `failed` | Remove what the run left on the target by hand, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists. A longer limit needs a new campaign, because a resume refuses another `max_job_minutes` |
| The job reaches `limits.max_job_minutes` after every rank agreed how the run ended, in the wait for the failed record, teardown, or the workdir removal | Rank 0 writes the record with `teardown` `pending` before teardown, and a kill after that write leaves it. Each rank that gets SIGTERM in the wait for the failed record or in its teardown stage stops there, removes the workdir it created, and exits 143 (`test_sigterm_after_every_rank_agreed_how_the_run_ended_removes_the_workdir`). What its teardown had not reached stays, such as a directory that the scenario keeps outside the workdir, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists. SIGKILL `kill_grace_s` later, or a lost node, also leaves the workdir | Job `exit_code` 143 | `failed` until fetch brings an `ok` record, then `succeeded`, and `summary` counts it as exited nonzero after writing its record | Remove what the run left on the target by hand, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists, and the workdir too if SIGKILL or a lost node ended the job. After a `failed` record, read the log tail, then `submit --retry failed` |
| Someone else runs `scancel`, or preemption sends SIGTERM (inferred, by the site's `PreemptMode`) | The TERM trap exits 143. `--no-requeue` keeps Slurm from requeuing it. Each rank that gets SIGTERM stops as in the two `limits.max_job_minutes` rows above | Job `exit_code` 143 | `failed` | Remove what the run left on the target by hand, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists, then `submit --retry failed` |
| Preemption or a node failure ends the batch script with SIGKILL | No `exit_code` is written, and the job leaves the queue or shows a final state such as `NODE_FAIL` | No job exit code | `lost` after 60 s, or `succeeded` once fetch brings an `ok` record that rank 0 wrote before the kill | `submit --retry lost` when it stays `lost`. Remove by hand every workdir and every directory outside the workdir that the run left on the target, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists |
| You run `prism remote cancel` | A `cancel` marker, then `scancel` of the recorded handles. Each rank that gets SIGTERM stops as in the two `limits.max_job_minutes` rows above | Job `exit_code` 143 once the trap runs | `cancelled` | Remove what the run left on the target by hand, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) lists. Nothing more in this campaign. Start a new one to rerun |
| A canary job fails | Plan jobs never go out. `why` names the canary's log tail | The canary's `exit_code` | `failed` | Fix the cause, then `submit --retry failed` |
| A canary is lost without a `started` marker, and fetch brought no log tail of it | `why` adds that compute nodes may not see the workdir | No job exit code | `lost` | Fix the workdir, then `submit --retry lost` |
| A canary exits 0 without an `ok` record | The next submit refuses the plan jobs | Submit exits 2, `context_conflict` at `canary` | `succeeded` | Read the log tail and `quarantine/`, then start a new campaign |
| `sbatch --test-only` rejects a canary, such as for a wrong partition, account, or QOS | Nothing is queued | Submit exits 2, `validation` at `launch`, with the scheduler's message | `planned` | Fix the site, then submit again |
| A submit step runs past `access.timeout_s`, such as when one `sbatch` hangs | `campaign.json` records every job of the finished steps and each job that submit sent the killed step | Submit exits 4, `io_error` at `remote.submit`, with a detail that counts the recorded jobs | `submitted` or `ambiguous` for recorded jobs. The rest keep their state | Run the same submit again, which adopts each job that went out and submits the rest |
| Someone cancels a pending job outside the campaign, with `scancel` or as an admin | The batch script never runs, so no `exit_code` is written. `squeue -t all` lists the job as `CANCELLED` until `MinJobAge` has passed, then drops it (slurm.conf(5) `MinJobAge`, squeue(1) `--states`) | No job exit code | `lost` after 60 s | `submit --retry lost`, or leave the job |
| Submit cannot create an attempt dir, such as on a full or read-only workdir | Nothing is submitted for that job or after it in the step | Submit exits 4, `io_error` at `remote.submit`, with `cannot claim <attempt dir>: <mkdir error>` | unchanged | Free space or fix the workdir, then submit again |
| `sbatch` rejects a real submit, such as for a limit reached after preflight | `attempts/<n>/submit.err` keeps the message, and submit warns `submitting job <id> failed` | Submit exits 0 with `warnings` | `ambiguous` | Read the warning, then `submit --retry ambiguous` |
| The node-hour bound is above the limit | Nothing is written | Submit exits 2, `validation` at `--max-node-hours` | unchanged | Approve a larger limit, or `--only` fewer jobs |
| A job needs more nodes than `limits.max_nodes` | The login node's `plan expand` refuses the plan before any claim, and the message names `needs <n> nodes, site limit is <m>` | Submit exits 4, `io_error` at `remote.submit` | `planned` | Lower the job's ranks or raise the limit |
| A plan job exits 0, but its record is missing or invalid | Fetch puts an invalid record in `quarantine/`. `prism report` lists the job in `missing_jobs`. A criterion that names the job is `inconclusive`, with reason `missing record` | Report exits 5 with a `records` result, reason `missing record`, for the job's cell, whether or not a criterion names the job | `succeeded` | Read `missing_jobs`, then the log tail and `quarantine/` |
| `squeue` fails during status | Nothing changes | Status exits 4, `io_error` at `remote.status` | unchanged | Run status again |
| The login node cannot be reached | Nothing changes | Exit 3, `missing_dependency` at `access` | unchanged | Reopen the ssh master or fix the route, as [Access](remote.md#access) says |
