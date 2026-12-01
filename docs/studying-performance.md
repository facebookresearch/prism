# Studying performance

PRISM measures how a filesystem serves AI research workloads, and `prism report --out` lays the records out for study. This page gives four recipes: compare two mount configurations on one system, compare one configuration on two systems, sweep a workload parameter, and study how directory scans scale. Each recipe gives the plan, the commands, and what to read in the report. [dashboards.md](dashboards.md) describes the pages, and [summary.md](summary.md) every column of the CSV files.

Every recipe follows the same rules:

- Run at least 3 repeats of each workload. With fewer repeats per side, two min-to-max ranges miss each other by chance too often for a gap to count as a difference (a guess).
- Run each record set with one PRISM build. A scenario whose version differs between two runs never pairs with itself.
- Run one campaign at a time on a system, so the runs do not load the storage together.
- Give each phase at least 100 ops. A latency percentile needs enough samples to differ from the maximum: p50 needs 2, p90 needs 10, and p99 needs 100. The run page shows `-` with the reason for a percentile whose phase has fewer, and the CSV files leave it out. `data.read` makes one op per whole file, so its phase has `files_per_rank` times the rank count ops, or that times the rank count again under `assign=all`, and the plans below set `files_per_rank: 100`.
- Know which files `data.read` reads. Its `assign` param picks them. The default, `global`, shuffles every rank's files in one order seeded by `seed`, and rank r reads positions r, r plus the rank count, and so on, as a data-parallel loader does. `assign=peer` has each rank read the files of one rank, as `data.read` did before version 3. Records of version 3 never pair with records of version 2. `assign=all` has every rank read every file, the workload of tools that read the whole dataset from each client. It is a different workload: its phases move the rank count times the ops and bytes, and ranks on one node can reread a file from the page cache, so compare its per-file latency with a `global` run, not its rate. `global` and `all` read files that other ranks wrote, so a target that gives ranks their own roots, a node-local path on more than one node or a `${VAR}` target, needs `assign=peer`. The [data.read page](../src/prism_bench/scenarios/docs/data.read.md) describes the param.
- Pass a `--max-node-hours` at or above the campaign's node-hour bound, which [remote.md](remote.md#budget) defines. Each recipe states its bound rounded up to 0.01, and the `limits.max_job_minutes`, `limits.kill_grace_s`, and `launch.ranks_per_node` that the bound assumes. Another `limits.kill_grace_s` or `launch.ranks_per_node` changes the bound. With `launch.ranks_per_node` 1, each 8-rank job of the first recipe takes 8 nodes, and its bound grows from 13.11 to 57.48 node-hours. Submit refuses a lower `--max-node-hours` before it writes anything and prints the bound, such as `--max-node-hours: bound is 57.475 node-hours, limit given is 14`. The message rounds the bound to 6 significant digits (`_check_budget` in `src/prism_bench/remote/campaign.py`), so submit still refuses `--max-node-hours 13.1083` for a bound it prints as 13.1083. Confirm the printed bound, round it up, such as to 57.48 or 58, and pass that value.
- Time the listing apart from the reads. `data.read` computes each file's path and lists no directory unless `list=true`, which adds a phase `list` before the reads. In it every rank lists the whole dataset and stats each file, the index step of a loader that lists its dataset. Read its `per_rank[].duration_ns` beside the read phases. To match tools whose every client lists and then reads the whole dataset, run `list=true` with `assign=all` and add each rank's two durations.

## Compare two mount configurations on one system

Use this recipe to ask what one mount option changes, such as `nconnect=1` against `nconnect=8`, or `actimeo=0` against the default.

1. Write one plan whose target is a name, here `scratch`:

   ```yaml
   schema: prism.plan/v1
   name: mount-compare
   intent: one workload mix, run once per mount configuration
   targets:
     scratch: /mnt/scratch
   defaults:
     repeat: 3
   jobs:
     - name: create
       scenario: metadata.create
       target: scratch
       params: {files_per_rank: 10000, file_size: 0, duration_s: null}
       matrix: {ranks: [1, 8]}
     - name: read
       scenario: data.read
       target: scratch
       params: {files_per_rank: 100, file_size: 16MiB, cache: cold}
       matrix: {ranks: [1, 8]}
   ```

   `duration_s: null` is the `metadata.create` default, and the plan sets it to make that explicit: each rank creates all 10,000 files with no stonewall. A plan that sets `duration_s` instead makes a point hollow (`work exhausted`) when some of its ranks, but not all, create all 10,000 files before the stonewall. The text report's side-by-side table then gives `work exhausted` among that side's reasons.

2. In your site profile, set `mounts: {scratch: /mnt/scratch}`. [site-profiles.md](site-profiles.md) describes the fields.
3. Mount the export at `/mnt/scratch` with `nconnect=1` and run the plan as one campaign. When `prism remote status` shows it finished, unmount, mount the export again with `nconnect=8`, and run the second campaign:

   ```console
   $ prism remote submit --site sites/cluster.yaml --plan mount-compare.yaml --campaign work/nc1 --max-node-hours 14
   $ prism remote submit --site sites/cluster.yaml --plan mount-compare.yaml --campaign work/nc8 --max-node-hours 14
   ```

   Submit counts each of the 12 jobs and the canary at the site's `limits.max_job_minutes` plus the kill grace, as [remote.md](remote.md#budget) explains. With `limits.max_job_minutes` 60, `limits.kill_grace_s` 30, and `launch.ranks_per_node` 8 or more, or null, every job and the canary run on one node. The bound is then 13.11 node-hours, so pass 14. [guides.md](guides.md#run-on-a-cluster) shows `prism remote status` and `prism remote fetch`. Mount one configuration at a time. We infer, without a source to cite, that a Linux client shares one set of connections among all its mounts of one server address and NFS version. A second mount of the same server would then keep the first mount's `nconnect`, and both campaigns would measure one configuration. Options of one mount, such as `actimeo`, can differ between two mounts side by side, but mounting one at a time is safe for every option.
4. Report both record sets as runs. The first run is the baseline. Each run has one target, so the report names that target by its run name, and the target of `nc1` pairs with the target of `nc8`:

   ```console
   $ prism report --run nc1=work/nc1/records --run nc8=work/nc8/records --out dash
   ```

Open `dash/index.html`, open the run index from "All runs", tick both runs, and open the compare page. Read Run details first. The mount options of `nc1` and `nc8` should differ in `nconnect`, and the difference confirms that the option took effect. The time windows show that the campaigns ran one after the other, so anything that changed on the system in between can also explain a gap, and the evidence page's issues register says so as `runs not interleaved`. To see how far one configuration moved between campaigns, run four campaigns in the order `nc1`, `nc8`, `nc1`, `nc8` and report each as its own run, as [Compare configurations across campaigns](qualification.md#compare-configurations-across-campaigns) shows. If the kernel or the PRISM build differs too, the gap can come from those as well. Then compare the lines of `nc1` and `nc8` on the chart. The Numbers table gives each run's median, min to max, and repeats at each x value of the chosen benchmark and metric. The text report puts the two runs side by side: each run's median, min to max, and repeats of each workload's rate, and the ratio of the medians.

## Compare one configuration on two systems

Use this recipe to ask how two systems, or two sites, serve the same workloads.

1. Write one plan with two targets, the shared filesystem `shared` and the node-local disk `local`, and leave both null so that each system's site profile gives the paths:

   ```yaml
   schema: prism.plan/v1
   name: system-compare
   intent: one workload mix on the shared filesystem and the node-local disk, run once per system
   targets:
     shared: null
     local: null
   defaults:
     repeat: 3
   jobs:
     - name: read-shared
       scenario: data.read
       target: shared
       params: {files_per_rank: 100, file_size: 16MiB, cache: cold}
       matrix: {ranks: [1, 8]}
     - name: read-local
       scenario: data.read
       target: local
       params: {files_per_rank: 100, file_size: 16MiB, cache: cold}
       matrix: {ranks: [1, 8]}
   ```

2. Map both names under `mounts` in each system's site profile, such as `mounts: {shared: /mnt/a-home, local: /tmp/a}` in `sites/a.yaml` and `mounts: {shared: /mnt/b-home, local: /tmp/b}` in `sites/b.yaml`.
3. Run the plan as one campaign on each system. Submit runs one canary per target. With `limits.max_job_minutes` 60, `limits.kill_grace_s` 30, and `launch.ranks_per_node` 8 or more, or null, in each site profile, the 12 jobs and 2 canaries each run on one node and come to 14.12 node-hours:

   ```console
   $ prism remote submit --site sites/a.yaml --plan system-compare.yaml --campaign work/a --max-node-hours 15
   $ prism remote submit --site sites/b.yaml --plan system-compare.yaml --campaign work/b --max-node-hours 15
   ```

4. Report both record sets as runs. Each run has two targets, and each system mounts its own paths, so give the same role on both systems one name with `--label`. A `--label` key is the `<fs_type>:<path>` target label that the records carry, with the path from the site profile:

   ```console
   $ prism report --run a=work/a/records --run b=work/b/records \
       --label nfs:/mnt/a-home=shared --label nfs4:/mnt/b-home=shared \
       --label xfs:/tmp/a=local --label xfs:/tmp/b=local --out dash
   ```

   Each target then shows as `<run> <name>`, such as `a shared` and `b shared`, and each pairs with the same name in the other run.

Run details on the compare page shows each target's filesystem, export, mount options, kernel, and PRISM build side by side. The two systems can differ in any of these and in their client nodes. Each difference can explain a gap, so a cross-system comparison answers "which system serves this workload faster", not "which mount option is better". Read the `local` rows as a separate baseline of each system's node-local disk. They do not say how much of the shared-filesystem gap comes from the clients. The shared rows also depend on the network, the server, and the client's network filesystem stack, which the local rows do not exercise. To attribute a gap to the clients or to the server, change one while you hold the other fixed, for example by running both systems' clients against one server.

## Sweep a workload parameter

Use this recipe to ask how rate and latency move with file size, block size, rank count, node count, or any other param.

1. Give the job a `matrix` on each param to sweep. Each combination of values becomes its own workload:

   ```yaml
   schema: prism.plan/v1
   name: read-size-sweep
   intent: how read rate and latency move with file size and rank count
   targets:
     scratch: /mnt/scratch
   defaults:
     repeat: 3
   jobs:
     - name: read
       scenario: data.read
       target: scratch
       params: {files_per_rank: 100, cache: cold}
       matrix:
         file_size: [64KiB, 1MiB, 16MiB]
         ranks: [1, 4, 8]
   ```

   Setup writes `files_per_rank` files per rank, 12.5 GiB at 16 MiB and 8 ranks, so a larger size or more ranks cost storage and setup time in proportion.

2. Run it as one campaign, and report its records. With `limits.max_job_minutes` 60, `limits.kill_grace_s` 30, and `launch.ranks_per_node` 8 or more, or null, every job and the canary run on one node, so the bound is 28.24 node-hours:

   ```console
   $ prism remote submit --site sites/cluster.yaml --plan read-size-sweep.yaml --campaign work/sweep --max-node-hours 29
   $ prism report work/sweep/records --out dash
   ```

On the run page, pick the benchmark and set the X axis picker to `file_size` or `ranks`. The sweep draws one line per value of each other coordinate that the chips keep at two or more values, here one line per rank count against `file_size`, or one per file size against `ranks`. On a `ranks` or `nodes` axis, a scaling table per line gives each point's rate, its efficiency against the first point, and its p99, and names the peak and the knee, the first point whose next point falls below its whole spread. The answer line of the benchmark says the same in words, as [The run page](dashboards.md#the-run-page) describes. Pick p99 in the Metric picker to see whether the tail grows with the param while p50 holds. To compare a sweep on two mounts or two systems, report both campaigns with `--run`, as in the recipes above, and overlay the runs on the compare page.

## Studying directory-scan scaling

Use this recipe to ask whether the cost of one directory scan grows in proportion to the entries it returns, and how a scan-heavy workload behaves on its own data, such as a coding agent that searches its user's home directory. A server or a QoS limiter may count every listing request the same, whatever it returns, so a scan of 2,000 entries can cost the server far more than a scan of 20 at the same request rate. Each benchmark of the recipe runs alone, so its numbers do not depend on the timing of another workload.

The plan [examples/plans/dir-scan-scaling.yaml](../examples/plans/dir-scan-scaling.yaml) holds two sweeps:

- Paced cold scans of [`metadata.list`](../src/prism_bench/scenarios/docs/metadata.list.md). `scan_rate` fixes the scans per second of the whole job at 2 or 10, while `entries_per_dir` takes 20, 200, and 2,000. `stat_entries: true` looks up every entry of each scan, as `ls -l` does. `fresh: true` makes every scan read its entries from the server instead of the client's cache. Each size runs under `layout: shared`, where all 16 ranks scan one set of directories, and under `layout: per_rank`, where each rank scans its own.
- [`agent.session`](../src/prism_bench/scenarios/docs/agent.session.md) with `search: scan`. Each step of each agent looks up every file of its workspace, then reads every file, as a recursive grep does. `num_files` takes 1,000, 10,000, and 100,000, with 200 files per directory and a mean file size of 4,194 bytes, `total_bytes` over `num_files`. `peer_reads: 0` keeps each agent on its own files.

Here is one job of each sweep. The plan has six list jobs, one per size and layout, and three agent jobs:

```yaml
  - name: list-2000-shared
    scenario: metadata.list
    target: scratch
    ranks: 16
    params: {entries_per_dir: 2000, layout: shared, dirs: 600, stat_entries: true, fresh: true, duration_s: 60, dataset_dir: prism-scan-2000}
    matrix: {scan_rate: [2, 10]}
  - name: scan-100k
    scenario: agent.session
    target: scratch
    ranks: 8
    params: {num_files: 100000, total_bytes: 400MiB, files_per_dir: 200, search: scan, peer_reads: 0, iterations: 100000, duration_s: 300}
```

1. Size the scan datasets. With `fresh: true` no scan may list a directory twice, so `dirs` must cover the scans. At 10 scans per second for 60 s a job runs 600 scans. So `dirs` is 600 under `shared`, and 38 under `per_rank`, where the busiest of 16 ranks runs 38 scans, 600 / 16 rounded up. A job whose scans do not fit exits 2 with `validation` at setup, before it builds anything. Work out `dirs` again when you change `scan_rate`, `duration_s`, or `ranks`. `tests/unit/test_cli_plan.py::test_scan_scaling_dirs_cover_fresh_scans` checks these numbers against the scenario's schedule.
2. Leave room for the datasets. `dataset_dir` keeps each size's directories under the target, so the first run of each size builds them, untimed, and every later run reuses them. The three datasets hold 2,681,760 empty files: 24,160 for 20 entries, 241,600 for 200, and 2,416,000 for 2,000. Teardown keeps them, so remove `prism-scan-20`, `prism-scan-200`, and `prism-scan-2000` under the target when the study ends. Each agent job builds its tree and copies it into each agent's workspace, up to 8 copies of 100,000 files, and teardown removes them.
3. Mount the export at the path that the site profile's `mounts` gives `scratch`. The NFS version is a mount choice of the site, such as `vers=3`. The per-call counters come from the NFS client's `/proc/self/mountstats`, so on a filesystem other than NFS the records hold the scan times but no `per_call`.
4. Run the plan as one campaign. With `launch.ranks_per_node` 8, each list job spans 2 nodes and each agent job fills 1. Submit adds 2 canaries, one at 8 ranks and one at 16. With `limits.max_job_minutes` 60 and `limits.kill_grace_s` 30, the bound is 84.7 node-hours, so pass 85. The bound counts every job at its time limit, though each list job measures for 60 s and each agent job for 300 s:

   ```console
   $ prism remote submit --site sites/cluster.yaml --plan dir-scan-scaling.yaml --campaign work/scan --max-node-hours 85
   $ prism remote follow --campaign work/scan --report-out dash/scan
   ```

5. Read the numbers of the list jobs on the run page, `dash/scan/explorer/run.html`. Pick `metadata.list`. Its Metric picker adds the response from due time p50, p90, and p99 and the time per entry p50. Pick one to draw it against `entries_per_dir` or `scan_rate` in the Sweep. The Cells table lists all four beside the caveat `rate missed`. Open a repeat's job page for its asked and achieved scan rates, its due and done scans, its response and per-entry percentiles, and each node's `READDIRPLUS` and `READDIR` calls, as [The job page](dashboards.md#the-job-page) describes. `prism report` prints only the latency of each scan from its start. To print every record in one table instead, save this script as `scan_table.py` and run `python3 scan_table.py | column -t` in the directory that holds `work/scan`. It reads `phases[].scans` and `phases[].client[].per_call`, which [metrics.md](metrics.md#paced-scans) defines, and prints one row per record and node, sorted by size, layout, and rate, and `-` for a percentile with too few scans:

   ```python
   import glob
   import json

   OP = "READDIRPLUS"


   def num(x, scale=1.0):
       return "-" if x is None else f"{x / scale:.2f}"


   rows = []
   for path in glob.glob("work/scan/records/*.json"):
       with open(path) as f:
           r = json.load(f)
       if r["scenario"] != "metadata.list" or r["status"] != "ok":
           continue
       p = r["params"]
       for ph in r["phases"]:
           s, resp = ph["scans"], ph["scans"]["response"]
           row = [p["entries_per_dir"], p["layout"], p["scan_rate"], num(s["scans_per_s"])]
           row += [num(resp[q], 1e6) for q in ("p50_ns", "p90_ns", "p99_ns")]
           row += [num(s["per_entry"]["p50_ns"], 1e3), num(s["md_ops_per_s"])]
           nodes = [c for c in ph["client"] or [] if c["per_call"]]
           for c in nodes or [{"node": "-", "per_call": {}}]:
               op = c["per_call"].get(OP, {})
               calls = num(op.get("calls_per_s")), num(op.get("entries_per_call"))
               rows.append([*row, c["node"], *calls, num(op.get("rtt_per_call_ns"), 1e6)])
   print(
       "entries layout rate scans/s resp_p50_ms resp_p90_ms resp_p99_ms entry_p50_us",
       f"md_ops/s node {OP}/s entries/call rtt_ms",
   )
   for row in sorted(rows, key=lambda row: row[:3]):
       print(*row)
   ```

Read the rows in this order:

- Check the rate first. `scans/s` should be near `rate`, and the run page shows `rate missed` on a phase whose `scans/s` is below 19/20 of `rate`. Such a phase ran a lighter load than the plan asked, so set its rows apart. A size that misses the rate at 10 scans per second but holds it at 2 met the lower rate and missed the higher one on this client and target. The record does not say whether the client or the server set that limit.
- Compare the rows of one layout and one rate across the three sizes. `resp_p50_ms` to `resp_p99_ms` give each scan's time from its due time to its end, so they grow with the entries. `entry_p50_us` divides each scan's time by its entries. Flat `entry_p50_us` across sizes means a scan costs the same per entry whatever the directory size.
- `entries/call` is how many entries each `READDIRPLUS` reply carried, and `rtt_ms` is the round trip of one call. A system that scales badly shows `entry_p50_us` and `rtt_ms` rising with the entries per directory at the same rate.
- `md_ops/s` counts every NFS metadata call of the nodes, `READDIRPLUS/s` only the `READDIRPLUS` calls. The gap between them is the other metadata calls, such as `READDIR`, lookups, and attribute calls.
- Compare the two rates at one size. Higher `entry_p50_us` at 10 scans per second than at 2 means the load itself makes each entry cost more.
- Compare `shared` with `per_rank` at one size and rate. Under `shared` the ranks of both nodes scan one set of directories, and under `per_rank` each rank scans its own.

For the agent jobs, read the `steady` phase. Its `latency.p50_ns` is the time of one step, which looks up and reads every file of the workspace. If each file costs the same in any tree, a tree with 10 times the files gives a step about 10 times as long. A step that grows faster means each file costs more in a larger tree. The steady file `<out>/<run_id>-agent/r<rank>-steady.json` of each rank splits the step time into parts. `step_part_ns.scan.ns` over `step_part_ns.scan.ops` is the mean time to read one file during a scan, and `lstat_pass` gives the same for the lookups. `phases[].client[].calls` holds each NFS op's calls, and its `rtt_sum_ns` over `ops` is the round trip of one call.

To check how much of a scan's cost the `READDIRPLUS` replies carry, run the plan again as a second campaign on a mount with `nordirplus`, which makes the client list directories with `READDIR` only (nfs(5)). Each `stat_entries` lookup then costs a call of its own. The second campaign reuses the scan datasets, and its bound is the same. Report both campaigns as runs, as in [Compare two mount configurations on one system](#compare-two-mount-configurations-on-one-system):

```console
$ prism remote submit --site sites/cluster.yaml --plan dir-scan-scaling.yaml --campaign work/scan-nordirplus --max-node-hours 85
$ prism remote follow --campaign work/scan-nordirplus --report-out dash/scan-nordirplus
$ prism report --run rdirplus=work/scan/records --run nordirplus=work/scan-nordirplus/records --out dash/both
```

Run details on the compare page then shows `nordirplus` among the mount options of the `nordirplus` run's target. Set `OP` to `READDIR` in `scan_table.py` to print the control's `READDIR` calls.

## Use the numbers elsewhere

`csv/metrics.csv` holds one row per record, phase, metric family, and statistic, with the params as JSON, so pandas, a notebook, or a spreadsheet can plot any slice. For example, this prints the p99 latency of each record, with its workload and target:

```python
import csv

with open("dash/csv/metrics.csv", newline="") as f:
    for row in csv.DictReader(f):
        if row["family"] == "latency" and row["statistic"] == "p99":
            print(row["cell_label"], row["phase"], row["value"], row["unit"])
```

[summary.md](summary.md#metrics) lists its columns.
