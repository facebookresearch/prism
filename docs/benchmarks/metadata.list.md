# metadata.list: How fast clients read whole directories

Each rank lists a directory to the end, one `os.scandir` per op (optionally with a stat of every entry, a walk of a tree, or paced scans of a kept dataset at a fixed job-wide rate), and PRISM reports listings per second over all ranks and the time of one listing.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.list.md) is the reference for running this benchmark.

## What it measures

The rate and per-listing time of full directory reads. By default each rank lists its own 1,000-entry directory again and again for 300 s. Before the window, each node's measuring rank lists its ranks' directories, or the shared directory, so even the first timed listing follows an untimed listing on the same client, and the entries of every timed listing can come from the client's cache; the record says so in `workload.op_unit`. `stat_entries` adds an `lstat` of every entry, as `ls -l` does; `tree_depth` walks a tree one directory per op; `layout=shared` makes every rank list one directory that holds every rank's files; `api=fsspec` lists through fsspec. With `scan_rate`, the scenario instead runs open-loop paced scans of a dataset of `dirs` directories and reports how long each scan took from its due time; with `fresh` on NFS each scan reaches the server.

**One op:** One directory scan, a full listing of one directory, which the client directory cache can serve (`workload.op_unit`). posix: `list(os.scandir(dir))`, plus one `os.stat(entry.path, follow_symlinks=False)` per entry with `stat_entries`. fsspec: `fs.ls(dir, detail=False)`, plus one `fs.info(path)` per listed path with `stat_entries`.

- The op counts one listing, not one entry, and records 0 bytes, so `bytes` and throughput fields are always 0. Entries per second are `ops_per_s` times the entries per listing.
- Inside the span, Python builds one `os.DirEntry` per entry and a list of them; the per-listing entry count is stored in `_seen` after the span closes.
- Op i lists directory `i % len(dirs)`. Without a tree `dirs` has one entry, the rank's directory. With `tree_depth` the list is breadth first (root, then each level), so one walk of the tree is `sum(fanout^k, k=0..tree_depth)` ops, and the phase's iterations are `listings` times that.
- Every leaf of a tree gets all `files_per_rank` files (same names in each leaf), so a rank holds `files_per_rank * fanout^tree_depth` files; inner directories hold `fanout` subdirectories.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients read whole directories](figures/map/metadata.list.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients read whole directories](figures/story/metadata.list.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients read whole directories](figures/seq/metadata.list.svg)

## Runs on

**CPU.** CPU only. `requires` is empty and there is no GPU code path; every op is Python `os` (or fsspec) calls on the client.

- `requires` is `frozenset()`, so the runner's requirement check before setup has nothing to check: no torch, GPU, fio, root or direct I/O.
- `api=fsspec` needs the fsspec extra. It is not in `requires`; setup calls `local_fsspec()`, which raises `missing_dependency` (exit 3) on a rank without fsspec, after the rank's directory is made.
- A POSIX directory at `--target` that every rank can reach. `layout=shared` and multi-node runs only test cross-client listing when ranks on different nodes share the target.
- `scan_rate` needs `duration_s`, `entries_per_dir` and `dirs`, rejects an explicitly set `files_per_rank` or `listings`, and needs `tree_depth=0` and `api=posix`. `entries_per_dir`, `dirs`, `fresh` and `dataset_dir` are each rejected without `scan_rate`, and `dataset_dir` must be relative to the target, must not contain `..`, and must resolve to a path on the target's mount. `tree_depth` above 0 needs `layout=per_rank`.
- A job with a target list or a neighbor exits 2 with `validation` when it sets `layout=shared`, with the message `metadata layout=shared needs one target and no neighbor`, or `scan_rate`, with `metadata.list scan_rate needs one target and no neighbor`.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Unpaced: each rank makes its layout directory (`<workdir>/rank-<r:05d>` or `<workdir>/shared`, ignoring EEXIST), then the tree directories with `os.mkdir`, then creates `files_per_rank` files in every leaf with `open(O_WRONLY\|O_CREAT\|O_EXCL, 0644)`, writes `file_size` seeded bytes, and closes each. Paced (`scan_rate`): the dataset root is `<target>/<dataset_dir>` or `<target>/prism-list-<run_id>`, outside the workdir. Each rank builds the directories `d<j:07d>` it owns (all `dirs` under per_rank; j with `j % world_size == rank` under shared) that the manifest does not count, filling in only missing `f<i:07d>` names, computes its due times and directory order, and with `fresh` makes and removes `.prism-fresh` inside every directory it will scan. | All of it, kept as `setup_ns`. Setup is an agreed step, so every rank's files exist before any rank's prepare starts. `fresh` with more scans than directories (the job's under shared, the rank's under per_rank) fails here with `validation`, exit 2; a manifest with another `entries_per_dir` or `file_size` fails with `context_conflict`, exit 2, and so does a `dataset_dir` on another mount than the target, before setup makes anything there. |
| 2 | `prepare (untimed)` | untimed | The phase's cache policy is `as-is`, so nothing is dropped. The measuring (lowest) rank of each node walks its ranks' layout trees, or `shared/` under `layout=shared`, with one `os.scandir` of each directory. It stats every regular file it finds, and measures the page-cache residency of those files with `mincore`. With `scan_rate` no tree is named for preparation. Then all ranks meet at a barrier, read counters (client counters only on an NFS or Lustre mount, node counters on the lowest rank of each node), and agree before t0. | All of it, kept as `prepare_ns`. Unpaced, the walk lists the directories that the ranks on that node will list, so the first timed listing on each client follows an untimed listing of the same directory, and the entries of every timed listing can come from the client's cache. Paced, the ranks leave the scan dataset out of preparation, so the walk does not undo `fresh`. |
| 3 | `list (unpaced)` (op: one full listing of one directory, with optional per-entry lstat) | timed | Each rank reads t0 from `time.perf_counter_ns`, then loops `op_range(listings * dirs)`. Each op is one `rec.op` span between two clock reads around `list(os.scandir(dir))` and, with `stat_entries`, one `os.stat(..., follow_symlinks=False)` per entry (fsspec: `fs.ls` then `fs.info` per path). t1 is read after the loop. With `duration_s` (default 300) the loop stops at the first index after 0 whose start is past the deadline. | Choosing `i % len(dirs)` and recording the entry count in `_seen` sit outside each op span but inside the phase window. CPU and counter snapshots are read before t0 and after t1. |
| 4 | `verify (untimed)` | untimed | Unpaced: first the rank's layout directory must hold exactly the expected names, as regular files (or the top `fanout` tree directories as directories): listed once under per_rank, one `lstat` per expected name under shared. Only when it does, every listing of each directory must have seen the expected count (`files_per_rank`, or `world_size * files_per_rank` under shared, or `fanout` for an inner tree directory), so a wrong name is reported by name before any count. Paced: each directory the rank scanned is listed once and must hold exactly its files; when all do, every scan's count must equal `entries_per_dir`. No size or payload is checked in either mode. | All of it (`verify_ns`). A mismatch fails the run with `verify_mismatch`; a storage error leaves its entries unchecked, verify goes on, and the run ends in `scenario_error`; both exit 4. After every rank's verify passes, a kept paced dataset's manifest is written by every rank (per_rank) or rank 0 (shared). |
| 5 | `teardown (untimed)` | untimed | Unpaced: each rank unlinks its files by name and removes its tree directories children first, then its per_rank directory; under shared all ranks meet at a barrier and rank 0 removes `shared/`. Paced without `dataset_dir`: each rank unlinks the files of the directories it built and removes those directories. Under per_rank each rank then removes its own `rank-<r:05d>` layout directory before the barrier. After the barrier, rank 0 removes `shared/` (under shared only) and then the root `prism-list-<run_id>`. A kept dataset is left in place. A directory that still holds a name no rank made, such as the `.nfs` file an NFS client keeps for a file still open, is left (ENOTEMPTY is ignored), and the runner's removal of the workdir takes it. | All of it (`teardown_ns`). The scenario's teardown lists no directory; the runner's removal of the workdir after a passing run does. |
| 6 | `list (paced, scan_rate)` (op: one scan, a full listing of one directory of `entries_per_dir` files) | timed | Off by default. When `scan_rate` is set, this phase runs in place of phase 3, between prepare and verify. Scan k of the job is due `k / scan_rate` after the rank's own t0; rank r owns k = r, r + world_size, and so on. For each owned scan the rank sleeps until it is due (sleep then spin), skips it and stops if it would start at or after the stonewall (except the scan due at t0), times one `os.scandir` drained to the end (plus per-entry `os.stat` with `stat_entries`) in a `rec.op` span, and keeps `end - due` and `(end - start) / entries`. After its last scan it sleeps until the stonewall, so t1 is about t0 + `duration_s`. | The sleeps are inside the phase window but outside every op span. Building the `ScanTally` is deferred until after t1. The `response` time (due to end) includes the wait behind an earlier slow scan; the op latency (start to end) does not. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed ops x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | listings/s (dashboard, answers); `MD ops/s` in the report phase table | Higher is better. Under the default 300 s stonewall every rank runs until the deadline, so this is a time-bound rate. Without `scan_rate` and `fresh` it is a rate of listings whose entries the client cache can serve, plus the Python work of each, so it is not a measure of the server's listing capacity. It counts listings, not entries; under shared each listing holds `world_size * files_per_rank` entries, so listings/s fall as ranks are added even when entries/s hold. In a tree run it mixes `fanout`-entry and `files_per_rank`-entry listings. In paced mode it equals about `scan_rate` by construction unless scans fall behind; read `scans` instead. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank quantile over every op latency pooled from all ranks (exact up to 1,000,000 samples, a log histogram with relative error 1/128 above); p99 needs at least 100 ops | ns per listing | Lower is better. The time of one full listing, including Python's per-entry `DirEntry` work and, with `stat_entries`, every lstat. Growth faster than the entry count across a sweep, or a large jump with `stat_entries`, is the bad sign the benchmark page names. |
| `phases[].scans (paced only): scans_per_s, due, done, entries` | due = sum of ranks' scheduled scans; done = scans started; entries = sum of entries listed; scans_per_s = done x 1e9 / wall_ns | scans/s; counts | Compare `scans_per_s` with `scan_rate`. Below 19/20 of it the phase gets the caveat `rate missed` (shown, never a criterion rejection). `due - done` counts scans that never started because the rank fell behind the stonewall. |
| `phases[].scans.response and per_entry (paced only)` | response = nearest-rank p50/p90/p99 of (scan end - due time) pooled over ranks; per_entry = same percentiles of (end - start) // entries, skipping empty scans | ns | `response` shows queueing behind slow scans that `latency` hides. It covers only the `done` scans, so when `done < due` it can be lower or higher than over every due scan. `per_entry` is the listing cost per entry. Both use clock reads taken outside the op span, so they also hold the recorder's own work for that scan; `per_entry` times the entries is larger than the op `latency` of the same scan, most visibly for small directories. |
| `phases[].scans.md_ops_per_s and phases[].client[].per_call (paced, NFS)` | md_ops_per_s = sum over client entries of op class `metadata` of rpc_ops x 1e9 / interval_ns; per_call divides the entries the node's ranks listed by each READDIRPLUS/READDIR call count | NFS calls/s; entries, bytes and ns per call | `md_ops_per_s` is a per-second rate of every NFS RPC of op class `metadata` on the watched mount between the two client readings (for example GETATTR, LOOKUP and ACCESS, and the READDIRPLUS/READDIR calls). It is not a per-scan count, and it includes any other metadata traffic on that mount in the interval. The interval starts after the prepare barrier and ends after the post-phase barrier, so it is a little longer than the phase window. For the cost per scan, read `client[].per_call` for READDIRPLUS/READDIR, or divide by `scans_per_s` (inferred). Null off NFS. |
| `phases[].straggler_ratio` | with duration_s: max over ranks of (lower-median op count of working ranks / rank's op count); fixed work: rank duration over lower-median duration | ratio | 1.0 means even ranks. Under the stonewall a slow rank shows as fewer listings. In paced mode the job's scans may not split evenly over ranks, so the ratio can exceed 1 from the schedule alone. |
| `phases[].exhausted_ranks, timing_quality, start_spread_ns` | exhausted_ranks = ranks with work whose ops ended before the stonewall; timing_quality = degraded when 100 x skew_bound_ns > wall_ns | ranks; good\|degraded; ns | `exhausted_ranks` between 0 and `world_size` exclusive gives the caveat `work exhausted`; at `world_size` the phase is fixed work. With the 300 s default window, timing is `good` unless `skew_bound_ns` is over 3 s. `skew_bound_ns` is the calibrated upper bound on how far apart the ranks' t0s can be, not the measured start spread. It adds the clock-calibration uncertainty, so it is always at least as large as `start_spread_ns` and can be several times larger. Short fixed-work runs, such as the 100 listings per rank of `examples/reference/posix-ml.yaml`, can be `degraded`. |

**Caveats**

- Unpaced, each node's lead rank lists the directories its ranks will read just before the window, so the client can serve the timed listings' entries from its cache, and `ops_per_s` can show that cache and PRISM's per-op cost more than the server. Only paced scans with `fresh=true` are built to read every listing's entries from the server, and only on NFS. `prism report` marks the headline of every run without `fresh` with the scope `client cache can serve the listing's entries`.

## Workloads it characterizes

- **Data-loader startup and dataset indexing.** Loaders list dataset directories before reading, and `stat_entries` matches loaders that also need sizes (from the benchmark page's rationale, inferred for any specific loader).
- **`ls -l`, `find`, cleanup scripts.** Full listings, with `stat_entries` modelling the per-entry lookup of `ls -l`; `tree_depth` models a breadth-first walk such as `find` (inferred).
- **Agents and tools that search a repository.** Repeated listings of the same directories, which the default unpaced mode (entries client-cached after the first listing) resembles (inferred).
- **Python code listing through fsspec.** `api=fsspec` uses `fs.ls`/`fs.info` to show what the access library adds over posix.
- **Per-request server cost of large directories at a fixed request rate.** Paced `fresh` scans hold the scan rate fixed while `entries_per_dir` changes, so READDIRPLUS calls per scan and response times show how the server's cost grows with directory size.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (a real plan may differ).
- Scenario defaults: files_per_rank=1000, file_size=0, layout=per_rank, duration_s=300, listings=10,000,000, stat_entries=false, tree_depth=0, fanout=4, api=posix, scan_rate=null.
- The list job of `examples/reference/posix-ml.yaml` uses files_per_rank=10000, duration_s=null, listings=100, at ranks 1, 8 and 64. The paced example of the benchmark page uses scan_rate=50, duration_s=60, entries_per_dir=2000, dirs=3000, layout=shared, fresh=true. The rows below work out both at 256 ranks.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Files created in setup (untimed) | 256 x 1000 | **256,000 empty files in 256 directories** |
| Timed window | duration_s | **300 s per rank; op count set by speed, cap 256 x 10,000,000 listings** |
| Entries per listing | per_rank: files_per_rank; shared: 256 x 1000 | **1,000 (shared: 256,000)** |
| Default-mode latency percentiles | 1,000,000 / (256 x 300 s) | **exact up to 1,000,000 pooled listings; above about 13 listings/s per rank on average, p50/p99 come from a log histogram with relative error 1/128** |
| Latency data sent to rank 0 | up to 1,000,000 pooled listings: 2 int64 arrays per rank (op latencies and op ends) = 16 bytes per listing; above that, each rank folds them into one int64 (interval, bucket, count) triple per occupied cell of the phase's at most 1,024 intervals | **at most 16,000,000 bytes in all up to 1,000,000 listings; above that, a size set by the intervals and latency buckets, not by the listing count; no listing rate is assumed** |
| Prepare walk before the window (untimed) | 32 node leads x (8 layout directory listings + 8 ranks per node x 1,000 files stat'ed for size) | **256 listings and 256,000 stats** |
| Params of `examples/reference/posix-ml.yaml` at 256 ranks (outside that plan) | 256 x 100 listings of 10,000 entries; the plan itself runs only at ranks 1, 8 and 64 | **25,600 listings; in the plan, the phase has 100, 800 and 6,400 ops at 1, 8 and 64 ranks, so p99 (100-op floor) is present at each** |
| Paced variant: scans due | ceil(50 x 60) | **3,000 scans, one per directory (fresh needs 3,000 <= dirs=3,000)** |
| Paced variant: scans per rank and spacing | 3000 = 256 x 11 + 184; each rank's due times 256 / 50 s apart | **184 ranks run 12, 72 run 11; 5.12 s between a rank's scans** |
| Paced variant: straggler_ratio from the schedule alone | lower median 12 / fewest 11 | **about 1.09 with no slow rank** |
| Paced variant: dataset size | 3000 dirs x 2000 entries | **6,000,000 files, rank r builds dirs j with j % 256 == r** |

What scales with node count: total files, the job's untimed preparation calls, and, under shared, the size of every listing. At a fixed ranks per node, each node's preparation counts stay fixed under per_rank. What contends: in default per_rank mode each rank re-lists its own directory, so after the first listing each client can answer with entries from its cache, and whether a later listing reads its entries from the server again depends on the client; under shared all 256 ranks list one 256,000-entry directory; paced `fresh` mode sends each scan to the server at a fixed job-wide rate. How to read it: an aggregate of X listings/s means about X/32 per node and X/256 per rank; multiply by entries per listing for entries/s; p50 is per listing and does not divide. No performance values are given here; these are counts from the code's defaults.
