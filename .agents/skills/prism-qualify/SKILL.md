---
name: prism-qualify
description: Turn a storage question into a PRISM plan, run it, and read the verdict. Use when the user says "qualify storage", "qualify this mount", "write an prism plan", "benchmark this filesystem", "run prism on this mount", or "qualify this host", or asks whether a mount can handle a training, checkpoint, dataset, or agent workload.
---

# Qualify a filesystem with PRISM

A qualification answers one question about a mount with a verdict: `pass`, `fail`, or `inconclusive`. You write the question as a `prism.plan/v1` plan, PRISM turns it into job files, the jobs run, and `prism report --plan` judges the records. `docs/qualification.md` defines every plan field and how each criterion is judged. `examples/plans/` holds a reference plan per intent, and `examples/plans/local-smoke.yaml` is the smallest complete one.

Run every command below from the directory that holds this repo's `README.md`, and add `--json` to every command but `prism launch`, so you read one JSON document. `prism launch` passes each rank's stdout through unchanged.

## 1. Find the mounts

List the candidate mounts, then describe each directory the user might test:

```bash
findmnt -J
prism env --target /mnt/scratch --json
```

Read `.target.fs_type`, `.target.free_bytes`, `.target.direct_io_supported`, `.target.capabilities`, and `.requirements` before you write `targets`. [Check a target](../../../docs/guides.md#check-a-target) says what each holds. A target with less free space than the jobs write needs smaller params or another path. Drop or move each job that needs a feature the target lacks, such as a job with `io_mode: direct` on a target whose `direct_io_supported` is false. Do the same for each job whose scenario `requires` something that `.requirements` gives as false or null. Tell the user which jobs you dropped or moved.

## 2. Cross-check a new mount

On any mount that has no PRISM record yet, run the selfcheck. Write the plan's `targets` only after it has finished:

```bash
prism selfcheck --target /mnt/scratch --json
```

On a cluster site, run it on a compute node as "Selfcheck the cluster mount" in the `prism-cluster` skill describes, never on the login node or this machine. If you skip the selfcheck, every number from that target is provisional. Label it as the exit 5 bullet below says, with the reason you skipped it in place of the cause. A selfcheck pass on an NFS or Lustre mount does not qualify it, because no NFS or Lustre configuration is qualified yet, as the [known issues](../../../docs/known-issues.md) say. Tell the user so with the verdict.

[Cross-check a target against fio and dd](../../../docs/guides.md#cross-check-a-target-against-fio-and-dd) says what the selfcheck compares, when a check passes, and which exit 5 and exit 3 kinds it gives. Act on the exit:

- Exit 0 lets the plan go ahead.
- Exit 5 with kind `selfcheck_out_of_band`: stop, show the user the `checks` rows from `.error.details`, and do not trust PRISM numbers there until the user knows why. Ask the user for the cause, or name one that step 1 suggests, such as a FUSE `fs_type`, where the numbers include the daemon's path, or a compressing option such as `compress-force` in `.target.mount_options`. If the user accepts the cause and asks to run anyway, go on with that target. In the final answer, label every number from it as provisional, next to the verdict, with the cause and the `rel_diff_fio` of each failing row, and its `rel_diff_dd` as a diagnostic. Never drop the target silently.
- Exit 5 with kind `selfcheck_inconclusive`: rerun the selfcheck once. If it is inconclusive again, show the user the reason in `.error.message` and the `interval` of each row in `.error.details`, and ask whether to go on. If the user asks to run anyway, go on with that target. In the final answer, label every number from it as provisional, next to the verdict, with that reason, as for out of band. Never drop the target silently.
- Exit 3 with kind `missing_dependency` naming `fio` or `dd`: install the tool it names, or skip this step and tell the user that you skipped it. For any other exit, apply the next action of its kind from "Error kinds" below.

## 3. Write the plan

1. Name the targets after what they are, such as `scratch`, and give each the directory path from step 1.
2. Pick the scenarios. `prism list --json` lists them, `prism describe <scenario> --json` gives the params, defaults, and phase names, and `prism describe <scenario> --doc` explains what it measures. Use the reference plan of the closest intent in `examples/plans/` as a start. For agent, board, and coordination questions, start from the closest plan that `docs/plans.md` lists, and keep its first comment line, which names the site shape it needs.
3. Set `ranks`, or a `matrix` of `ranks` to sweep, and `repeat: 3` in `defaults` so each criterion has three runs to aggregate.
4. Write a criterion only when the user gave a bar, such as "at least 10 GB/s". A sweep the user only wants to see has no criteria. Use the phase names from `prism describe`. For a throughput figure from a vendor, bound `throughput_steady_bps`, so a burst at the start cannot pass.
5. If the user asks for a figure you cannot map to a metric, ask before you guess.

When no registered scenario does the intent's op, stop and follow `.agents/skills/prism-author/SKILL.md`.

### Compare two mounts

When the user asks to compare two mounts, two protocols, or two mount configurations, write a `baseline_target` criterion: put the job on one target, name the other in `baseline_target`, and bound the ratio with `unit: ratio`, such as `value: 1.0` for "at least as fast". Before you fill `vary`, ask the user which option the comparison means to change, such as `vers`, and list exactly those keys. `examples/plans/protocol-ab.yaml` compares NFS v4.2 with v3, and "Compare two filesystems" in `docs/qualification.md` explains `vary`, `"*"`, and the `nosharecache` mount option.

When the user asks to compare two values of one param on one target, such as `api=posix` against `api=fsspec`, put a `matrix` on that param, because a `baseline_target` criterion compares targets. `examples/plans/fsspec-ab.yaml` compares the two access paths for a listing.

### Agent capacity

When the user asks how many agents a node or a filesystem can run, start from `examples/plans/agents-per-node.yaml`. It sweeps `agents_per_rank` of `agent.session` in a `matrix` with `ranks: [1]` on a site with 1 rank per node that owns every CPU, so agents per node equals `agents_per_rank`. Set every param of the step the user names, and hold the sweep to the rules of [Agent capacity sweeps](../../../docs/plans.md#agent-capacity-sweeps): the params every level sets, the twin job on node-local disk, and the most agents per node a job may run. `prism report` judges each sweep by the slowdown rule of `agent_scaling` in `docs/summary.md`, and without `--plan` it shows each level of the two targets side by side. [Run a plan safely](../../../docs/plans.md#run-a-plan-safely) says when the report states a frontier, so on a cluster give the site the `cpu_policy` collector it names and pass `--site` to `prism report`.

### POSIX checks

For locking, rename, append, name visibility, or close-to-open questions, read `docs/posix-semantics.md` and use the `coord.*` scenarios, `swarm.state` with `style: link`, and `swarm.board` with `publish: append`, as `examples/plans/posix-semantics.yaml` does. That plan runs `coord.visibility`, `coord.append`, `swarm.state`, and `swarm.board` across 2 nodes and again on 1 node as the control. These jobs need no criteria. A promised property that breaks fails its run with exit 4 and fails the verdict, and an unpromised one appears in the report's semantics table, in each record's `semantics` in `prism report --json`, and on the evidence page. Report both to the user.

### Board and name consistency

When the user asks how soon readers on other nodes see a board's posts or a new file name, start from `examples/plans/board-consistency.yaml`. Its `swarm.board` jobs read the board three ways: `check: digest` (reopen), `size` (stat poll), and `held` (a descriptor kept open). Its `coord.visibility` job looks for new names with `poll: open` and `scandir`. Run it on a site with 4 ranks per node, so that 8 ranks put the 4 judged readers on the node the writer is not on, and keep the same-node control at 4 ranks. The plan's `timeout_s` of 120 for boards and 90 for names lets a slow mount be measured instead of timed out. `examples/plans/consistency-matrix.yaml` adds a one-node control of the names, and its `held-*` jobs add boards whose writer appends through one descriptor it never closes, as a log's writer does. Its `board-forum` jobs publish by `replace`, `rewrite`, and `copyfile`, a copy over the live board, with each `change` of `grow`, `same_size`, and `shrink`. Its `board-cadence` jobs publish by `copyfile` with writer pauses of 0, 3, and 30 s and reader pauses of 0 and 3 s, the NFS attribute cache timers. Its `state-key-dirs` jobs spread `swarm.state` keys over 1, 4, or 16 directories. These plans have no criteria, so give the user the answer lines of `prism report`.

### Loop answers

When the user asks whether a mount can host a loop whose storage uses differ, such as agent workspaces, shared logs, boards, forks, and published results, start from `examples/plans/research-loop.yaml`. Write one job of one cell per requirement, give it that requirement's criteria, and give each criterion the `plane` of the storage use it bounds. The verdict passes only when every requirement holds, and no time is summed across planes. Each job runs alone on the storage system, so tell the user that contention between planes was not measured. For a count that must stay at 0, such as `hazards.append.lost`, write `timing: any`, because start skew cannot change a count. On a job of fewer than 100 ops per repeat, bound `latency.max_ns` instead of `latency.p99_ns`, which needs 100 samples. Give the user the `loop answer` section of the text report, which lists every result by plane.

## 4. Validate and expand

```bash
prism plan validate plan.yaml --json
prism plan expand plan.yaml --out out --json > expand.json
```

`plan validate` exits 2 with kind `validation`, and each entry of `.error.details` has a `loc`, such as `jobs[0].matrix.file_size`, and a `msg`. Fix each entry at its `loc` and validate again. A valid plan's document can hold `warnings`, entries with the same `loc` and `msg`, for a cell or a criterion that `prism report` cannot judge as planned, as [Warnings](../../../docs/qualification.md#warnings) lists. Fix each at its `loc`, or tell the user why you keep it, and validate again. `plan expand` writes one `job.json` per cell and repeat, and the `.jobs` list of `expand.json` gives each `job_id`, `job`, and `path` in run order.

When the user names a site profile, a `prism.site/v1` file such as `sites/slurm.yaml`, expand with it instead:

```bash
prism plan expand plan.yaml --site site.yaml --out out --json > expand.json
```

Each `.jobs` entry then also has `launch`, the job's `launch.sh`, and `submit`, the command that submits it. A profile error, or a job whose ranks do not fill whole nodes, exits 2 with kind `validation`. Fix each `.error.details` entry at its `loc`. [Template keys](../../../docs/site-profiles.md#template-keys) and [Node math](../../../docs/site-profiles.md#node-math) give the two rules, and `docs/site-profiles.md` defines every profile field.

## 5. Submit

Run one benchmark at a time on a storage system, and count the targets that reach one storage backend as one system. Only the order in which you start the plan's jobs keeps them apart. Start no job while another job, campaign, or benchmark, such as fio, IOR, or mdtest, runs on the same system. When the user asks for two plans on it at once, run them one after the other and say why. A neighbor job is the one exception, because its load generator runs inside the job.

Run every job in the order `plan expand` listed them, each on the `ranks` its `job.json` holds. The loop reads one job path per line, so it keeps a space in `--out` but not a newline. On one host:

```bash
jq -r '.jobs[].path' expand.json | while IFS= read -r j; do
  prism launch --ranks "$(jq -r .ranks "$j")" -- prism run "$(jq -r .scenario "$j")" --job "$j" --out out/records
done
```

With a site profile, run each `submit` command in the same order instead: `bash <launch.sh>` for scheduler `local`, which runs the job here, and `sbatch --wait <launch.sh>` for scheduler `slurm`, which queues it and waits for it. Each command returns when its job ends, so the jobs run one after another. Under `slurm` the stream holds the shell until the last job ends, so start it in `tmux` or under `nohup`:

```bash
jq -r '.jobs[].submit' expand.json | sh
```

On a cluster without a profile, start the same `prism run <scenario> --job <job.json> --out out/records` line on every rank of a job through the site's launcher, such as `srun`, or as `docs/launch-your-own.md` shows for hosts without Slurm.

A job that exits nonzero may have written no record. A job whose params fail validation, for example, exits 2 before any rank connects and writes nothing to `out/records`. Go on with the next job either way. When the job wrote a record, read its failure in step 6. When it wrote none, keep the job's stderr, such as its `prism: error:` line, and show it to the user.

## 6. Report

```bash
prism report out/records --plan plan.yaml --json
```

Read `.verdict`. For each result in `.criteria` that is not `pass`, read its `reason` and apply its fix from "Error kinds" and "Inconclusive reasons" below. `.missing_jobs` lists each job with no `ok` record. To finish a partial plan, run only those `job_id` values and report again.

Before you give the final answer, check that it has:

1. The verdict, and the `reason` of each criterion that is not `pass`.
2. The text report that `prism report out/records --plan plan.yaml` prints, with the targets, the phase rates, the criteria, and the semantics table. Put its stdout, unedited, in one fenced code block. A summary table of your own may go above that block, never in place of it.
3. The provisional label from step 2 on every number from a target whose selfcheck was out of band, inconclusive twice, or skipped.
4. The dashboard as `<dir>/index.html`, where `<dir>` is the `--out` you passed to `prism report` in step 7, not the records or campaign dir.

## 7. Read the summary before rerunning

Before you rerun any job, write the run summary and read it in this order:

```bash
prism report out/records --plan plan.yaml --out out/dash --json
jq -c '.runs[] | select(.status != "ok") | {job_id, status, error_kind, error_message}' out/dash/summary.json
jq -c '.phases[] | select(.caveats != []) | {job_id, cell_label, phase, sweep_nodes, repeat, caveats}' out/dash/summary.json
jq -c '.nodes[] | select(.sweep and .below_ratio) | {run_id, phase, host, label: .label}' out/dash/summary.json
jq -c '.comparisons[] | {cell_label, phase, metric, baseline, target, baseline_median, baseline_min, baseline_max, baseline_repeats, target_median, target_min, target_max, target_repeats, ratio, baseline_reasons, target_reasons, confounds, interleaved}' out/dash/summary.json
```

1. A failed run has an `error_kind`. Apply its next action from "Error kinds" below.
2. A phase with the caveat `degraded timing` or `work exhausted` has numbers you cannot trust. Each is a reason in "Inconclusive reasons" below. Apply its fix and rerun only that job. The caveat `imbalanced` means that a rank fell behind, as [How a criterion is judged](../../../docs/qualification.md#how-a-criterion-is-judged) defines it, and it needs no rerun. Tell the user which ranks finished last, or in a fio phase which moved the fewest bytes, from `per_rank` in the record. When some rank of a phase worked until the stonewall, the phase never gets the caveat, so tell the user which ranks made the fewest ops, from `per_rank` in the record.
3. Report each slow node to the user with its `host`, or its `label` when `host` is null, before any rerun.
4. A comparison gives each side's median, min to max, and repeats, and `ratio`, the target's median over the baseline's. Report those numbers for both sides, not a verdict of your own. When the two sides' min-to-max ranges touch, the gap is within the run-to-run spread. A reason in `baseline_reasons` or `target_reasons` is one of the "Inconclusive reasons" below, so apply its fix. An entry `vary unchanged: <key>` in `confounds` means the declared change did not happen, so fix it as the `vary keys did not change` reason below says. Any other entry means the targets differ in more than the compared option, so fix it as the `confounded` reasons below say. `interleaved` false means the two targets ran apart and drift went unchecked, so run both from one plan in the order `plan expand` lists. Mount the two arms of a mount-option comparison with `nosharecache` or from different exports.

Give the user the path to `out/dash/index.html`, the dashboard of the same summary, which opens offline. It opens the graphs page; its "All runs" link opens the run index, whose "Verdict and evidence" link opens `evidence.html` with the verdict and the gates. `docs/dashboards.md` says how to read both.

## Qualify this host

Use this route when the user says "qualify this host", "benchmark this machine", or "test the mounts on this box". It runs the smoke plan on each mount the user picks, every job on this host through `prism launch`.

1. List the writable candidates, including FUSE mounts, and ask the user which to test:

   ```bash
   findmnt -rno TARGET,FSTYPE,SOURCE | awk '$2 ~ /^(ext4|xfs|btrfs|zfs|tmpfs|nfs4?|fuse(\..*)?)$/'
   ```

2. Describe each chosen directory `<dir>`. Read `.target.fs_type`, `.target.direct_io_supported`, `.target.free_bytes`, and `.requirements` as step 1 above says:

   ```bash
   prism env --target <dir> --json | jq -c '{target: .target | {fs_type, direct_io_supported, free_bytes}, requirements}'
   ```

3. Run `examples/plans/local-smoke.yaml` on each chosen directory. A plan of more than a few jobs, such as its 18, goes through "Run a campaign on this host" in the `prism-cluster` skill, `.agents/skills/prism-cluster/SKILL.md`, with the directory as the `scratch` mount and one campaign per directory, so the canary, the node-hour budget, and resume apply. For a plan of a few jobs, or when the user asks to skip the campaign, expand the plan with `<dir>` as its target, run each job on the ranks its `job.json` holds, and report:

   ```bash
   w=qualify/$(basename <dir>)
   mkdir -p "$w"
   sed "s#scratch: /tmp/prism-smoke#scratch: <dir>#" examples/plans/local-smoke.yaml > "$w/plan.yaml"
   prism plan expand "$w/plan.yaml" --out "$w/out" --json > "$w/expand.json"
   jq -r '.jobs[].path' "$w/expand.json" | while IFS= read -r j; do
     prism launch --ranks "$(jq -r .ranks "$j")" -- prism run "$(jq -r .scenario "$j")" --job "$j" --out "$w/out/records"
   done
   prism report "$w/out/records" --plan "$w/plan.yaml" --json | jq -c '{verdict, missing_jobs}'
   ```

   A GPU job, such as a `checkpoint.*` job with `device: cuda`, runs one rank per GPU. Give it `ranks` equal to the visible GPU count and start it with `prism launch --ranks gpu`. A count that differs from the job's `ranks` exits 2 with kind `context_conflict`.

4. Tell the user what a FUSE target (`fs_type` `fuse` or `fuse.*`) means for the numbers. Its numbers measure the path through the FUSE daemon. [What each mount class promises](../../../docs/posix-semantics.md#what-each-mount-class-promises) says which POSIX properties its mount class promises, and the FUSE paragraph of [Cache preparation](../../../docs/timing-protocol.md#cache-preparation) says when a `warm` job there exits 3 with kind `cache_not_warm`. A daemon that keeps the pages passes, so judge such an exit by its message, not by `fs_type`.

## Exit codes

[Exit codes](../../../AGENTS.md#exit-codes) gives the error kinds of each exit code and what each command prints when it fails. Read the kind from `.error.kind`, or from the record's `error` block when a failed `prism run` printed its record, and apply its next action below.

## Error kinds

| kind | next action |
| --- | --- |
| `usage` | Fix the command line or the file path that `message` names. |
| `validation` | Fix each plan or param error at its `loc` in `details`, then validate again. |
| `unknown_scenario` | Pick a name from `prism list --json`. |
| `context_conflict` | Run the job on the `ranks` its `job.json` holds, and on the layout the message asks for, such as 2 or more nodes for `pairing: cross_node`. |
| `missing_dependency` | Install the named tool, or move the job to a node that has it. |
| `direct_io_unsupported` | Pick another target, or drop the direct IO job. |
| `cache_not_cold` | Add a site `cache_drop` hook, or pick a target whose cache PRISM can drop. |
| `cache_not_warm` | Give the job files that fit in the page cache, or drop the warm-cache job. |
| `io_error` | Check the path and the user's permissions there. Ask for another path when the user may not write. |
| `verify_mismatch` | The storage returned wrong data or broke a promised property. Show the user the record's `error` and `semantics`, and do not retry it away. |
| `rank_lost` | Resubmit the same `job.json`. If the same rank is lost again, check that node. |
| `scenario_error` | Read `message`, which holds the scenario's or the child tool's last error, and fix that cause. |
| `verdict_fail` | A criterion missed its bound. Show the user the observed value and the bound. |
| `verdict_inconclusive` | Apply the fix for each `reason`, as "Inconclusive reasons" below says, and rerun only those jobs. |
| `selfcheck_out_of_band` | Stop, show the user the `checks` rows, and follow step 2 for the next step. |
| `selfcheck_inconclusive` | Rerun the selfcheck once. If it is inconclusive again, show the user the reason and each row's `interval`, and follow step 2 for the next step. |
| `internal` | Report the bug with its message, any traceback on stderr, and the command. |

## Inconclusive reasons

The table of [How a criterion is judged](../../../docs/qualification.md#how-a-criterion-is-judged) lists the reasons that leave a criterion `inconclusive`, when each applies, and its fix. [POSIX properties and the verdict](../../../docs/qualification.md#posix-properties-and-the-verdict) gives the reasons of the `semantics` and `verify` results, and [Survivorship](../../../docs/qualification.md#survivorship) gives the `lost attempt:` reason of the `survivorship` result. Apply the fix of each reason and rerun only those jobs. Leave these choices to the user:

- For `split target`, ask the user which site to judge.
- For a `confounded` reason, add keys to `vary` only once the user confirms that the comparison means to change them.
- For `promised property inconclusive`, show the user the record's `semantics` entry with `timed_out` above 0, and rerun with a larger `timeout_s` if the waits were only slow.
- For `promised property not checked`, show the user the records' `semantics` entries with `checked` 0. Ask what the scenario's params left out, such as an `agent.session` run whose agents read no shared tree file, and rerun with params that give the check events to judge.

A result with reason `promised property violated` or `verify mismatch` is a `fail`, not inconclusive. Show the user the record's `semantics` entry and `error`, and do not retry it away.
