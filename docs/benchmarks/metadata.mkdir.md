# metadata.mkdir: How fast clients create directories

Each rank creates flat, empty directories with one `mkdir` per op, by default 100,000 in its own parent directory with no time limit, and PRISM reports directory creates per second over all ranks and the latency of one create.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.mkdir.md) is the reference for running this benchmark.

## What it measures

The rate and per-call latency of creating new, empty directories: the namespace insert plus the setup of a new directory object that the filesystem does for each `mkdir`. By default each rank creates `files_per_rank=100,000` directories in its own parent directory, with no stonewall, so the phase is fixed work and the slowest rank sets its length. `layout=shared` puts every rank's directories in one parent, so all ranks contend for it, and `fsync_dir=true` adds one directory sync per rank after its last op.

**One op:** One directory create (`op_unit`): `os.mkdir(path)`, which is one mkdir(2) call with mode 0777 (the umask applies). No data is written, so each op records 0 bytes.

- The path string is built before the span opens, and `_done = i + 1` is set after it closes. Only `os.mkdir(path)` sits inside `rec.op(0, path)`.
- The span runs from the clock read on entry to the `Recorder.op` context manager to the clock read on exit, so it holds the generator's yield into the loop body, the `mkdir`, and the generator's resume. That fixed cost is inside every span, so latency has a floor that is not storage work. The Recorder's bookkeeping of the op (three array appends and the slow-op check) runs after the second clock read.
- Directories are created in index order 0, 1, 2, ... and named `<target>/prism-<run_id>/rank-<r:05d>/d<i:07d>` under `per_rank` or `<target>/prism-<run_id>/shared/r<r:05d>-d<i:07d>` under `shared`, so names never collide between ranks. The directories are flat: none is created inside another.
- Each op is one `mkdir("<parent>/d0000000", 0777)`. `fsync_dir` adds one `openat(O_RDONLY|O_DIRECTORY)`, `fsync`, and `close` of the parent per rank.
- At the defaults (`duration_s=null`) `op_range` is `range(files_per_rank)` and reads no clock. With `duration_s` set, it reads the clock once to fix a deadline and, before every op after the first, stops once the deadline has passed.
- An op that raises (for example EEXIST, ENOSPC, EDQUOT, EMLINK, or EIO) adds nothing to ops or latency. The Recorder notes its errno, and the error propagates. The run then fails with kind `scenario_error` (exit 4), because `error_info` maps any exception that is not a PRISM error to that kind. The failed phase is not reduced, so no `errno_counts` reaches the record, and verify does not run. Teardown still removes the directories its ops created.
- The scenario has no `file_size`, `durability`, or `api` param, and the params reject unknown fields, so `--set file_size=4KiB` fails validation (exit 2).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients create directories](figures/map/metadata.mkdir.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients create directories](figures/story/metadata.mkdir.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients create directories](figures/seq/metadata.mkdir.svg)

## Runs on

**CPU.** CPU only. `requires` is empty and there is no GPU code path. Every op is one Python `os.mkdir` in the rank's own process, with no child process and no thread.

- `requires` is `frozenset()`, so the runner's requirement check before setup has nothing to check.
- A POSIX directory at `--target` where the ranks may create directories. The benchmark page runs it across nodes with a target that every node mounts. Under `per_rank` each rank touches only its own directory, and the first rank of each node creates the workdir when it cannot see it, so the code itself does not need the nodes to share the directory (inferred). `prism run` needs Linux, because it reads `/proc/self/mountinfo` to find the target's mount. Elsewhere it exits 3 with `missing_dependency` before any rank connects.
- No extra package and no file-descriptor reservation: the op holds no descriptor open, and only `fsync_dir` opens one, briefly, after the last op.
- Under `layout=per_rank` each rank's parent receives `files_per_rank` subdirectories (100,000 at the defaults), so the target must allow that many subdirectories in one directory (inferred from the defaults).

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Each rank makes its layout directory: `mkdir rank-<r:05d>` under `per_rank`, or a try at `mkdir shared/` under `shared` with EEXIST ignored, so no rank waits for another. No measured directory is created. | The setup calls are kept as `setup_ns`. The agreement after them, which makes every rank's parent exist before any rank's phase starts, is in no stage time and not in the window. |
| 2 | `prepare (untimed)` | untimed | The phase's cache policy is `as-is`, because fadvise drops file pages only, not dentries or inodes, so nothing is dropped and the site's `cache_drop` hook does not run. The lowest rank of each node lists its own ranks' layout directories, or `shared/` under `layout=shared`, to find regular files. The directories are empty, so there are none. All ranks meet at a barrier, take CPU and counter snapshots, then agree; the agreement is the last collective before each rank reads `t0`. | The cache step and walk are kept as `prepare_ns`. The barrier, snapshots and agreement after it are in no stage time and not in the window. |
| 3 | `mkdir` (op: mkdir(2), mode 0777; plus openat(2) O_DIRECTORY, fsync(2), and close(2) once per rank with fsync_dir=true) | timed | Each rank reads `t0`, builds its Recorder, then loops over `op_range(files_per_rank)`, 100,000 ops at the default. Each iteration builds the path and times one `os.mkdir(path)` between two clock reads, then sets `_done`. With `fsync_dir`, after the last op the rank marks `ops_end_ns` and fsyncs its parent (open O_DIRECTORY, fsync, close) inside the window but outside every op. `t1` is read when `run_phase` returns. | Path building, the `op_range` step, the `_done` update, and the Recorder's own per-op bookkeeping after the second clock read sit outside each op span but inside the phase window, so they count in `wall_ns` and `ops_per_s` but not in latency. Building the Recorder and the `Layout` also falls between `t0` and the first op. |
| 4 | `verify (untimed)` | untimed | Each rank checks that its entries are exactly the `_done` directories its ops created, each a directory. Under `per_rank` it lists its parent once (`scandir`) and reads each entry's type without following symlinks. Under `shared` it `lstat`s each name its ops reached plus the next name, except when the rank made all `files_per_rank` directories, where there is no next name, and it lists nothing. | All of it (`verify_ns`). A missing, extra, or wrong-type entry (a file, or a symlink to a directory) fails the run with `verify_mismatch`. A storage error during verify leaves that entry unchecked and, with no mismatch, ends in `scenario_error`. Both exit 4. |
| 5 | `teardown (untimed)` | untimed | Each rank removes its `_done` directories by name with `rmdir`, without listing, and under `per_rank` removes its parent. Under `shared`, all ranks meet at a barrier and rank 0 removes `shared/`. | All of it (`teardown_ns`). It costs one `rmdir` per created directory. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed mkdirs x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | dirs/s (dashboard and answer lines); `MD ops/s` in the report phase table | Higher is better. At the defaults every rank makes all its directories, so the slowest rank's window sets `wall_ns`. It also counts PRISM's own per-op work between spans, which is not in latency, and, with `fsync_dir`, the slowest rank's directory sync. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank quantile over every mkdir's span (op_t1 - op_t0) pooled from all ranks; exact up to HISTOGRAM_THRESHOLD = 1,000,000 pooled samples, a log histogram estimate above; p99 needs at least 100 ops | ns per directory create | Lower is better. p50 is the typical mkdir; a p99 of X is the nearest-rank 99th percentile: at least 99% of mkdirs took X or less. At the default 100,000 per rank, a job of 11 or more ranks pools over 1,000,000 samples, so its p99 is a log-histogram bucket's top, and the exact p99 is at most that. The `fsync_dir` sync is not in any op's latency. |
| `phases[].exhausted_ranks` | null without a stonewall, as at the defaults; with duration_s set: count of ranks with work whose ops ended (`ops_end_ns`, else `t1_ns`) less than `stonewall_ns` after their `t0` | ranks | Null at the defaults. With `duration_s` set: 0 means every rank ran to the stonewall. Between 0 and world_size, some ranks made all `files_per_rank` directories early, the phase ran below full load at the end, and a plan criterion on it is `inconclusive` (`work exhausted`). At world_size every rank finished, and the phase counts as fixed work. |
| `phases[].ops_steady_per_s` | lower median of per-second mkdir counts over the full seconds after dropping the first tenth of the phase; null when the phase is under 2 s, the skew bound is over 10 ms, or the median op is over 1 s | dirs/s | The create rate with start-up removed. A default phase on fast storage can end in under 2 s, and then this is null. |
| `phases[].straggler_ratio` | without a stonewall, as at the defaults: max over ranks of (rank duration / lower-median duration of the working ranks); under a stonewall that a rank reached: max over ranks of (lower-median op count of working ranks / rank op count) | ratio | 1.0 means the ranks took equal time. At the defaults 2 means the slowest rank took twice the typical rank's time; read `per_rank[].duration_ns` to find it. Under `duration_s`, while a rank ran to the stonewall, it compares op counts, so read `per_rank[].ops`. |
| `phases[].concurrency_ratio` | max(0, shortest working rank window - skew_bound_ns) / (wall_ns + skew_bound_ns) | ratio | Near 1 means every rank created directories for the whole window. On a fixed-work phase with good timing, a value below 0.9 adds the `imbalanced` caveat, which no criterion rejects on. |
| `phases[].skew_bound_ns and timing_quality` | skew_bound_ns bounds how far apart the ranks' t0s were; timing_quality = degraded when 100 x skew_bound_ns > wall_ns | ns; good\|degraded | A short default phase is easy to degrade: a 0.5 s phase is `degraded` once the skew bound passes 5 ms. Under a criterion's default `timing: good`, a degraded repeat is `inconclusive`. |
| `phases[].bytes and throughput_bps` | every op records 0 bytes, so both are 0 | bytes, bytes/s | Always 0; ignore them for this benchmark. |

## Workloads it characterizes

- **Job start-up that makes a directory per run, per rank, or per experiment.** The benchmark page names these, and says that when many ranks start at once they all create their directories in the same moment.
- **Agent and tool workspaces.** The benchmark page lists a directory per agent workspace as a source of directory creates.
- **Many workers making subdirectories under one experiment or output directory.** `layout=shared` puts every rank's directories in one parent, so all ranks contend on one directory (inferred).
- **IO500-style create phases with a stonewall.** With `duration_s=300` and a cap no rank reaches, the phase follows IO500's 300 s create-phase stonewall. mdtest-easy itself creates files, so this is a mkdir analogue, not the IO500 phase (inferred).
- **Tools that make a new directory durable before use.** `fsync_dir=true` adds one parent sync after the last op, as a tool that syncs a directory after populating it does (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (a real plan may differ).
- Scenario defaults: files_per_rank=100,000, duration_s=null, layout=per_rank, fsync_dir=false.
- The phase length depends on the storage's create rate, which is not known here; rows give counts, not results.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Directories the job creates | 256 x 100,000 | **25,600,000 empty directories** |
| Phase length at a given per-rank rate | 100,000 / per-rank rate | **1,000 s at 100 dirs/s per rank; the slowest rank sets it** |
| Parent size at the end | per_rank: one parent per rank; shared: one parent | **256 parents of 100,000 subdirectories each (shared: 1 parent of 25,600,000)** |
| Latency summary type | 25,600,000 pooled mkdirs > 1,000,000 | **log histogram estimate, not exact** |
| Latency data gathered to rank 0 | each rank keeps latency + op end, 8 B each, per op; 25,600,000 pooled > 1,000,000, so each rank folds them into (interval, bucket, count) triples before the gather | **a size set by 256 ranks, at most 1,024 intervals, and the log buckets in use, not 16 B x 25,600,000 = 409,600,000 B** |
| Verify lookups | per_rank: one listing per rank; shared: one lstat per created directory | **per_rank: 256 scandirs of 100,000 entries each. shared: 25,600,000 lstats, no listing, since every rank reaches 100,000 and has no next name.** |
| Teardown removals | one rmdir per created directory, plus each rank's parent (per_rank) or the one shared parent (shared) | **per_rank: 25,600,256 rmdirs, untimed. shared: 25,600,001 (rank 0 removes `shared/` after a barrier).** |
| Directory fsyncs with fsync_dir=true | one per rank after its last op | **256 (all 256 on one directory under shared)** |

What scales with node count: the job's directory count (25.6 million), the number of clients sending mkdirs, the untimed verify and teardown work, and the per-op samples each rank keeps, which each rank folds before rank 0 gathers them. What contends: under per_rank, 256 independent parents, so the filesystem's aggregate directory-create rate; under shared, one parent that every client inserts into. An aggregate of X dirs/s means about X/32 per node and X/256 per rank; p50 latency is per mkdir and does not divide. The phase has no time limit at the defaults, so a slow target makes a long phase rather than fewer directories.
