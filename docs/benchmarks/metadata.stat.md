# metadata.stat: How fast clients look up file attributes

Each rank stats `files_per_rank` existing files (10,000 by default), one `os.stat` per op, or with `hot=true` every rank opens and closes one shared file, and PRISM reports lookups per second over all ranks and the latency of one lookup.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.stat.md) is the reference for running this benchmark.

## What it measures

The rate and per-call latency of attribute lookups on files that already exist. By default each rank stats the files its own client just created, so the client attribute cache can serve the lookups, as the mount options allow, and the rate can reflect that cache and PRISM's own cost per op more than the server; on NFS, `node_facts[].mounts[].effective_options` in the record shows the cache times. `stat_peer` makes each rank stat files another rank created, and `hot=true` has every rank open and close one file, starting at one instant, the herd case.

**One op:** stat phase: one `os.stat(path)` (stat(2)) of the next file of rank `(r + stat_peer) % world_size`. open phase (`hot=true`): one `os.open(hot, O_RDONLY)` then `os.close`.

- The path string is built before the span opens, and only the syscall is inside `rec.op(0, path)`. A unit test with a fake clock checks that naming the file adds 0 ns to op latency while the phase window still holds the naming.
- Each op records 0 bytes, even when `file_size` is above 0, so `bytes` and the throughput fields are always 0 for this benchmark.
- Each rank visits files in index order 0 to `files_per_rank - 1`, named `rank-<r:05d>/f<i:07d>` under `per_rank` or `shared/r<r:05d>-f<i:07d>` under `shared`, below the work directory `<target>/prism-<run_id>` when `stat_peer` is 0 and `revisit_s` is unset.
- A stat that raises, for example ENOENT on a missing file, ends the phase and fails the run with `scenario_error`, exit 4. A unit test removes one of rank 0's files under `stat_peer` and checks that the rank that stats it fails this way.
- Defaults: `files_per_rank=10000`, `file_size=0`, `layout=per_rank`, `duration_s=null` (no stonewall), `hot=false`, `stat_peer=0`, `names=existing`, `revisit_s=null`.
- By default each rank stats the files that it created itself in setup, on its own node, so the client attribute cache can serve every stat, even the first, as the mount options allow. The record says so in `workload.op_unit`. Nothing in the code keeps a cached entry valid: a stat whose cached entry is older than the cache time that the mount options set, such as `acregmin` and `acregmax` on NFS, asks the server.
- At the defaults, before the phase the lowest rank lists its node's ranks' directories, then stats their regular files in sorted path order, on up to 32 threads once the stats wait on the storage, outside the window. These files may already be in the client's attribute cache from setup. So each node's client may hold the attributes of the files it will stat before the first timed stat. The files are empty, so the residency measure that follows samples no file above 4,096 files per node.
- The `stat` phase is not synchronized per op (`synchronized=False`) and does not set an aligned start: the last collective before each rank reads `t0` is the agreement after the prepare barrier, so the ranks start when they leave it.
- The `open` phase of `hot=true` sets `aligned_start`: after the agreement, rank 0 picks an instant 1 ms plus twice the start calibration's barrier spread ahead on its clock, and each rank sleeps until that instant on its own clock before it reads `t0`.
- The phase's cache policy is `as-is`: nothing evicts the page cache, and nothing drops the client's dentry or attribute caches, which `posix_fadvise` does not touch.
- `names=missing` stats names that do not exist, `m<i:07d>` in place of `f<i:07d>`, in the directory of the rank `stat_peer` names. Setup creates the directories and no file. The ENOENT is the op's result, and any other error fails the run. The record's `workload.phase_op_unit` names the op `one stat of a name that does not exist`. Verify fails with `verify_mismatch` when a stat found its name, or when the directory holds one of the names after the phase. It needs `hot=false` and `file_size=0`.
- `revisit_s`, a list of seconds, replaces the `stat` phase: for each interval s, a warmup phase `warm-<s>` of three rounds and a measured phase `stat-<s>` of four, each with a stonewall of `4 * s`. File i of round r is due `r * s + i * s / files_per_rank` after `t0`, one interval later in the warmup. A rank sleeps until each stat is due and times each stat alone in its own span, starts no stat but the first at or after the stonewall, then sleeps until it. The phase keeps a `revisit` tally of due, late, and response times, and the files live under `<target>/prism-stat-<run_id>`. It needs `hot=false`, `names=existing`, and `duration_s` unset.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients look up file attributes](figures/map/metadata.stat.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients look up file attributes](figures/story/metadata.stat.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients look up file attributes](figures/seq/metadata.stat.svg)

## Runs on

**CPU.** CPU only. `requires` is empty and there is no GPU code path. Each rank is one PRISM process that makes every call itself with Python's `os` module; it starts no thread or child process.

- `requires` is `frozenset()`, so the runner's requirement check has nothing to check: no torch, GPU, fio, git, conda, root, or direct I/O.
- A POSIX directory at `--target` that every rank can reach. `stat_peer` and `hot` only differ from the default when ranks on different nodes share the target, since the ranks on one node share one client cache.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Each rank tries to make the root (`<target>/prism-stat-<run_id>` when `stat_peer` > 0 or `revisit_s` is set, else the work directory, which already exists) and its layout directory, ignoring EEXIST. Without `hot` or `names=missing`, it creates `files_per_rank` files with `open(O_WRONLY\|O_CREAT\|O_EXCL, 0644)`, writes `file_size` bytes seeded by its rank when that is above 0, and closes each. With `hot`, rank 0 creates one empty file `shared/hot`, and every rank opens and closes the shared directory once. | All of it, kept as the `setup` stage. The runner's agreement after setup means every rank's files exist before any rank's phase starts. |
| 2 | `prepare (before the phase)` | untimed | The cache policy is `as-is`, so nothing is evicted. The lowest rank of each node lists the directories of its node's ranks, or `shared/` under `layout=shared`, and stats the regular files there, then measures page-cache residency, and the ranks meet at barriers and one agreement. | All of it, kept as `prepare_ns`. In the default run the walk stats the files that each client will look up, so it may hold their attributes before the timed stats. With `stat_peer` or `revisit_s` the files live outside the work directory, and the ranks name no tree to prepare. |
| 3 | `stat (open with hot=true)` (op: stat(2) of one file, or open(2) and close(2) of the hot file) | timed | Each rank reads `t0` from `time.perf_counter_ns`, then loops over `op_range(files_per_rank)`. Each iteration builds the path and times one `os.stat`, or one open and close of `shared/hot`, between two clock reads. `t1` is read after the loop. With `duration_s` set, the loop stops at the first index after 0 whose start is past the deadline. | Path building sits outside each op span but inside the phase window. CPU and counter readings are taken before the agreement and after `t1`. Without `hot` the ranks do not start together: the agreement is the last collective before each rank reads `t0`. With `hot` every rank waits for one instant before `t0`. |
| 4 | `verify` | untimed | Each rank checks its own files, not its peer's. Under `per_rank` it lists its directory, and under `shared` it lstats each expected name. Every expected entry must be a regular file, and each is stat'ed for a size of `file_size` bytes. When `file_size` > 0 each file is read back and compared with the seeded payload. With `hot`, the hot file must exist. | All of it, kept as `verify_ns`. A mismatch fails the run with `verify_mismatch`, and a storage error leaves that file unchecked and ends in `scenario_error`; both exit 4. |
| 5 | `teardown` | untimed | Each rank unlinks its files by name, with no listing, and removes its `per_rank` directory. Under `shared`, all ranks meet at a barrier, then rank 0 unlinks `hot` in hot mode and removes `shared/`. With `stat_peer` or `revisit_s`, every rank then tries to remove the root, ignoring ENOENT, ENOTEMPTY, and EEXIST, so the last one removes it. | All of it, kept as `teardown_ns`. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed ops x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | lookups/s (`opens/s` in the open phase); `MD ops/s` in the phase table of `prism report` | Higher is better. Fixed work by default, so the slowest rank sets the denominator. Without `stat_peer` each stat can be served by the client attribute cache, as the mount options allow, so the rate can reflect that cache and PRISM's cost per op more than the server; on NFS, check `node_facts[].mounts[].effective_options`. Compare with a `stat_peer` run to see what the server adds. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank quantile over every op latency pooled from all ranks: exact up to 1,000,000 pooled samples, above that from a log histogram whose buckets are at most 1/128 wide; p99 needs at least 100 ops, p50 at least 2 | ns per op | Lower is better. p50 is the typical lookup, and a p99 of X is the nearest-rank 99th percentile: at least 99% of lookups over all ranks took X or less. Without `stat_peer` the p50 can be the cost of a cached lookup, as the mount options allow. |
| `phases[].onset_latency and herd_ratio` | onset_latency = exact summary of each rank's first-op latency; herd_ratio = onset_latency.p50_ns / latency.p50_ns | ns; ratio | Made for hot mode: a herd_ratio that grows with the rank count shows many clients slowing the first opens of one file. A fresh process pays for its first op too, so a ratio above 1 alone is no herd. A plan criterion on it is `inconclusive` (`start window wider than op`) when `skew_bound_ns + first_op_offset_max_ns` is over half the onset p50. It is None at 1 rank. It is also computed for the `stat` phase, where the ranks do not start together and it shows first-op warm-up only. |
| `phases[].straggler_ratio` | fixed work: max over ranks of (rank duration / lower-median duration of the working ranks); with duration_s and a rank that reached it: from per-rank op counts | ratio | 1.0 means every rank took as long as the typical one; above 1 means one rank ran slower, for example on a slower client. |
| `phases[].start_spread_ns, skew_bound_ns, timing_quality` | skew_bound_ns bounds how far apart the ranks' t0s can be on rank 0's clock, from the clock calibrations; timing_quality = degraded when 100 x skew_bound_ns > wall_ns | ns; good\|degraded | `degraded` means the bound is over 1 percent of `wall_ns`. Under `timing: good`, the plan default, a degraded repeat makes the criterion `inconclusive` with reason `degraded timing`. The default of 10,000 files per rank makes a phase long enough that a cached stat of a few microseconds keeps a skew bound of a few hundred microseconds `good`. |
| `phases[].exhausted_ranks` | with duration_s set: count of ranks with work whose ops ended before the stonewall | ranks | Above 0 and below world_size, the phase ran below full load at the end and a criterion on it is `inconclusive` (`work exhausted`). Raise `files_per_rank` for time-bound runs. |
| `cache.residency_before_pct` | percent of the bytes of the files the node prepared resident in each node's page cache, measured before the phase; the first node's value, with residency_min_pct and residency_max_pct over every node | percent | At the defaults every file is empty, so residency is 0.0, and above 4,096 files per node the sample is empty. It says nothing about the attribute cache, which can serve the lookups of a default run. |
| `phases[].revisit` | with `revisit_s`, on each `warm-<s>` and `stat-<s>` phase: `interval_s` and `rounds` of the schedule; `due`, the stats of all ranks due before the stonewall; `done`, the stats they started, equal to `ops`; `late`, the stats that started more than one stat gap after their due time, summed over ranks; `response` p50, p90, and p99 of each started stat's end minus its due time, pooled over ranks; `bridge_ns`, the largest time over ranks between the end of the warmup and the start of the measured phase | s; stats; ns | Read `latency.p50_ns` of each `stat-<s>` phase against s: on a client that caches attributes for a time, the p50 jumps once s passes that time. `late` above 0 means some files waited longer than s, and `done` below `due` means a rank ran out of time. The phase's `ops_per_s` is the schedule's rate, `files_per_rank / s` per rank, not a result. Every other phase holds `revisit: null`. |

**Caveats**

- Without `stat_peer`, each rank stats files that its own node created and walked just before the window, so the client attribute cache can serve every lookup and `ops_per_s` can show PRISM's per-op cost more than the server. Set `stat_peer` to the ranks per node so the first lookups come from a node that neither created nor walked the files. `prism report` marks the `stat` phase of every run without `stat_peer` with the scope `client cache can serve this rate`.

## Workloads it characterizes

- **Dataset scans and data-loader startup.** Loaders `stat` many files before reading any. `stat_peer` stands for a fresh node scanning files another node wrote.
- **Python imports and build tools.** Import resolution and build systems check attributes far more often than they read data. The code models only the stat call.
- **Job start herd on one config or index file.** `hot=true` has every rank open and close the same file `files_per_rank` times, starting at one instant, as the ranks of a job open one config at startup.
- **Repeated checks by one client (`ls -l`, status checks).** Many short attribute lookups of files the client already knows; the default cached mode is closest to this.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (a real plan may differ).
- Scenario defaults: files_per_rank=10000, file_size=0, layout=per_rank, duration_s=null, hot=false, stat_peer=0, names=existing, revisit_s=null. `examples/reference/posix-ml.yaml` uses the same values.
- Ranks fill nodes in blocks (ranks 8n to 8n+7 on node n), so `stat_peer=8` sends every rank to the next node's files. The dashboard counts the cross-node ranks from the record.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Files created in setup (untimed) | 256 x 10,000 | **2,560,000 empty files** |
| Timed stats (ops) | 256 x 10,000, no stonewall | **2,560,000 stats, 0 bytes** |
| Latency percentiles | 2,560,000 pooled samples > 1,000,000 | **p50 and p99 from a log histogram, buckets at most 1/128 wide** |
| Directories | per_rank: one per rank | **256 directories of 10,000 entries (shared: 1 of 2,560,000)** |
| Prepare-walk stats before the window (stat_peer=0) | 32 node leads x 8 ranks per node x 10,000 files per rank | **2,560,000 untimed stats (0 of these files with stat_peer>0)** |
| Verify lookups | 256 listings (per_rank) + 2,560,000 size stats | **about 2,560,000 stats; shared adds 2,560,000 lstats** |
| Hot mode opens of one file | 256 ranks x 10,000 opens, from 32 clients | **2,560,000 open and close pairs on `shared/hot`** |

What scales with node count: total files, total timed ops, and total untimed preparation calls. Under per_rank, the per-node walk stays fixed at a fixed ranks per node. What contends: in the default mode each client created its own files and the prepare walk stats those files on that node before the window, so the timed stats can be served by each client's attribute cache, as the mount options allow; a stat whose cached entry has expired goes to the server, from 32 clients at once. With `stat_peer=8` every rank's first lookup of each file is of a file another node created. With `hot=true` all 32 clients open one file, starting at one instant. How to read it: an aggregate of X lookups/s is about X/32 per node and X/256 per rank; p50 latency is per op and does not divide. These are counts from the code's defaults, not performance values.
