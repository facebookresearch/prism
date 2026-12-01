# metadata.mkdir_tree: How fast clients build nested directory trees

Each rank creates a tree of directories breadth first, `fanout` per directory to `tree_depth` levels (84 directories at the defaults), one timed `os.mkdir` per op, and PRISM reports directory creates per second over all ranks and the latency of one create.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.mkdir_tree.md) is the reference for running this benchmark.

## What it measures

The rate and per-call latency of directory creates where, from level 2 down, each new directory goes into a directory that the same rank created earlier in the phase. Level 1 (`fanout` creates per rank, 4 at the defaults) goes into the rank's top directory, which setup made before the window (under `layout=shared`, the one `shared/` directory that the first rank to reach setup made). At the defaults each rank makes 4, then 16, then 64 directories, and every directory below the top holds at most `fanout` entries.

**One op:** One `os.mkdir(path)` (mkdir(2), mode 0777 before umask) of the next path in breadth-first order.

- Setup builds the whole list of paths (`_tree`), so the phase loop only indexes the list; the path string is not built inside the window. Each path is `<dir>/<prefix>d<j>` nested per level, with prefix `r<rank:05d>-` under `layout=shared` and empty under `per_rank`.
- The op count per rank is `sum(fanout**d for d in 1..tree_depth)`, computed in `phases()` and passed as the phase's iterations: 84 at the defaults, as the phase table of docs/scenarios.md shows.
- Each op records 0 bytes, so `bytes` and the throughput fields are always 0.
- An op whose mkdir raises (EEXIST, ENOTDIR, ENAMETOOLONG, EIO) is not counted in ops or latency, and the recorder adds its errno to the phase's `errno_counts`. The exception ends the rank's phase, and the run fails with `scenario_error`, exit 4. The record's `error.message` is the `OSError` text, with the errno and the path.
- Under `layout=shared` only the top level of each rank's tree lands in the one shared directory (`fanout` entries per rank); every deeper level is inside the rank's own subtree.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients build nested directory trees](figures/map/metadata.mkdir_tree.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients build nested directory trees](figures/story/metadata.mkdir_tree.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients build nested directory trees](figures/seq/metadata.mkdir_tree.svg)

## Runs on

**CPU.** CPU only. `requires` is empty and there is no GPU code path; every op is one Python `os.mkdir` on the client.

- `requires` is `frozenset()`, so the requirement check before setup has nothing to check. `prism run` itself needs Linux.
- A writable POSIX directory at `--target` that every rank reaches. Ranks on different nodes only meet each other under `layout=shared`, in the one shared directory. Under `layout=per_rank` the target may also be a node-local directory: the first rank of each node creates the workdir when it cannot see it, and whichever rank creates a workdir removes it.
- It is in `PER_RANK_SCENARIOS`, so a job with a neighbor or a target list may run it. `node_sweep` does not apply: `MkdirTreeParams` has no `node_sweep` field and params reject unknown fields. A job with a neighbor or a target list rejects `layout=shared` with a validation error (exit 2), because shared teardown uses a barrier.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Each rank creates its layout directory (`<target>/prism-<run_id>/rank-<r:05d>` under per_rank, or `.../shared` under shared, where EEXIST is ignored, so all but the first rank get EEXIST without waiting) and builds the full breadth-first path list in memory. | All of it, timed as the `setup` stage (`setup_ns`). The runner's agreement after setup is a collective, so every rank's top directory exists before any rank's phase starts. |
| 2 | `prepare (untimed)` | untimed | The phase's cache policy is `as-is`, because fadvise drops file pages only and no metadata phase sets a policy, so nothing is dropped. The lowest rank of each node lists each of its ranks' empty top directories once, or `shared/` once under `layout=shared`, and stats each regular file, of which there are none, so the residency it measures is over no bytes. Then a barrier, the CPU and counter snapshots, and an agreement on failures come before `t0`. | The cache plan, the walk, and their own barriers and agreements are the `prepare` stage (`prepare_ns`). The barrier, the CPU and counter snapshots, and the agreement on failures that follow, up to `t0`, are in no stage and no span. |
| 3 | `mkdir_tree` (op: mkdir(2) of one directory; with fsync_dir, after the last op, one open+fsync+close of each directory that gained an entry) | timed | Each rank reads `t0`, then loops `op_range(iterations)`. Each iteration times one `os.mkdir(paths[i])` between two clock reads in `rec.op`, then sets `_done = i + 1`. With `fsync_dir`, after the last op the rank marks `ops_end_ns` (`rec.end_ops`) and fsyncs each directory that gained an entry, the deepest first, each opened `O_RDONLY\|O_DIRECTORY`, fsynced and closed: every directory above the last level and the top directory, 21 at the defaults (16 + 4 + 1). `t1` is read after that. With `duration_s` set, `op_range` reads the clock once at its first step and stops before an index after 0 once `duration_s` has passed. Index 0 always runs. | The loop step, the `_done` update and the Recorder bookkeeping sit outside each op span but inside the window, as do the optional directory fsyncs, so they count in `wall_ns` and `ops_per_s` but not in latency. A barrier follows the window on every rank. |
| 4 | `verify (untimed)` | untimed | Under per_rank the rank walks its whole tree (one scandir of the top directory, then of every directory below it, each directory listed before its children) and compares the set of relative paths with the paths its ops created: any missing, any extra, or any entry that is not a directory fails. At the defaults that is 85 listings. Under shared it `lstat`s each path its ops reached, plus the next path when the ops stopped before the end of the list (a stonewall), and lists nothing. After a full tree there is no next path, so it does 84 lstats at the defaults. | All of it (`verify_ns`). A mismatch fails the run with `verify_mismatch`. A storage error during verify leaves the affected paths unchecked, verify checks the rest, and the run ends in `scenario_error` when nothing mismatched. Both exit 4. |
| 5 | `teardown (untimed)` | untimed | Each rank rmdirs the paths its ops created in reverse breadth-first order (children before parents, ENOENT ignored), lists no directory, and, under per_rank, then removes its top directory. Under shared all ranks meet at a barrier and rank 0 removes `shared/`. After a meeting of all ranks, the rank that created the workdir (rank 0 when every node shares the target) lists it with scandir and removes it, inside the teardown stage. | All of it (`teardown_ns`). |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed mkdirs x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | dirs/s on the dashboard and answer lines; `MD ops/s` in the report phase table | Higher is better. Fixed work by default, so the slowest rank sets the denominator. It includes PRISM's per-op loop work and, with `fsync_dir`, the 21 directory syncs per rank at the defaults. On a fast target the per-op Python cost bounds it. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank quantile over every mkdir latency pooled from all ranks (exact up to 1,000,000 samples, a log histogram above); p99 needs at least 100 ops, p50 at least 2 | ns per directory create | Lower is better. At the defaults one rank makes 84 ops, so p99 is null at 1 rank and present from 2 ranks (168 ops). The directory fsyncs are not in any op's latency. |
| `phases[].straggler_ratio` | fixed work: max over ranks of (rank duration / lower-median duration of working ranks); with duration_s and a rank that ran to the stonewall: from per-rank op counts | ratio | 1.0 means every rank built its tree in the same time; above 1 means one rank was slower than the typical one. |
| `phases[].start_spread_ns, skew_bound_ns, timing_quality` | timing_quality = degraded when 100 x skew_bound_ns > wall_ns | ns; good\|degraded | `degraded` means `skew_bound_ns` is over 1% of `wall_ns`. Under `timing: good` (the default), one degraded repeat makes the whole criterion `inconclusive` with reason `degraded timing`. The repeat is not skipped while the other repeats still count. The benchmark page warns that short default runs can show `degraded` timing on many ranks. |
| `phases[].exhausted_ranks` | with duration_s set: count of ranks with work whose ops ended (at `ops_end_ns` if set, else `t1_ns`) before the stonewall | ranks | Between 0 and world_size exclusive, the phase ran below full load at the end and a criterion on it is `inconclusive` (`work exhausted`). Null without `duration_s`. |

## Workloads it characterizes

- **Unpacking archives and datasets.** Untar builds a directory tree where new directories go into directories just made, as the benchmark page says. Real untar also creates files and runs depth first, so this is an approximation (inferred).
- **Repository checkout and environment creation.** A git checkout or a conda env creates many nested directories, as the benchmark page says. The benchmark models only the directory creates, not the file writes between them (inferred).
- **Job output trees (per-run, per-epoch, per-shard directories).** Many ranks each making a small private tree under one parent matches `layout=shared` with a small fanout (inferred; the code does not name this workload).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (inferred, a real plan may differ).
- Scenario defaults: tree_depth=3, fanout=4, layout=per_rank, fsync_dir=false, duration_s=null. The 8-rank example of the benchmark page uses tree_depth=6, and one row shows it.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Directories per rank (timed ops) | 4 + 16 + 64 | **84** |
| Timed mkdirs in the job | 256 x 84, no stonewall | **21,504 mkdirs, 0 bytes** |
| Timed mkdirs with the benchmark page's tree_depth=6 | 256 x (4+16+64+256+1024+4096) | **256 x 5,460 = 1,397,760** |
| Entries in the one shared directory (layout=shared) | 256 ranks x fanout 4 | **1,024; the other 80 of each rank's 84 mkdirs go into private subdirectories** |
| Gap between a parent's mkdir and its child's (same rank) | level L child follows its parent by fanout^(L-1) to fanout^L ops | **4 to 16 ops at level 2, 16 to 64 ops at level 3** |
| Directory fsyncs with fsync_dir=true | per rank: each directory that gained an entry, 1 + 4 + 16 | **256 x 21 = 5,376 fsyncs after the ops (under shared, every rank's 21 include `shared/`)** |
| Verify listings (per_rank) | 256 x (1 + 4 + 16 + 64) | **21,760 scandirs** |
| p99 sample floor | 21,504 >= 100 | **p99 present at 256 ranks (null at 1 rank, 84 < 100)** |

What scales with node count: the number of clients creating directories at once and the total mkdirs; each rank's work is fixed at 84. What contends: under per_rank each rank works in its own subtree, so the metadata service sees 256 independent create streams; under shared only the first 4 mkdirs per rank hit the one shared directory (1,024 entries), and the rest are private. How to read it: an aggregate of X dirs/s means about X/32 per node and X/256 per rank; p50 latency is per op and does not divide. At 84 ops per rank the phase is short, so check `timing_quality` before trusting the rate. No performance values are given here; these are counts from the code's defaults.
