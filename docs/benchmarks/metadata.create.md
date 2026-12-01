# metadata.create: How fast clients create new files

Each rank creates new files with exclusive create (`open` with `O_CREAT|O_EXCL`, an optional write, then `close`, `fsync`+`close`, or nothing), one file per op, 100,000 files per rank by default with no stonewall, and PRISM reports creates per second over all ranks and the latency of one create.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.create.md) is the reference for running this benchmark.

## What it measures

The rate and per-call latency of creating new, by default empty, files: the namespace insert that a filesystem's metadata service performs for each new name. By default each rank creates in its own directory; `layout=shared` puts all ranks in one directory to show single-directory contention, and `durability=fsync` or `fsync_dir=true` adds the commit cost.

**One op:** posix (default): `os.open(path, O_WRONLY|O_CREAT|O_EXCL, 0o644)`, then `write_full` of `file_size` seeded bytes when `file_size` > 0, then the durability action: `close` (default), `fsync`+`close`, or nothing (`none`, closed after the phase). With defaults the op is two system calls, openat(2) and close(2).

- The path string and the `_done` counter are set before the span opens; only the open, the optional write, and the durability action are inside `rec.op(0, path)`. The span runs from one clock read on entry to one on exit.
- The op records 0 bytes unless `file_size` > 0, when it records the bytes `write_full` moved, so `bytes` and `throughput_bps` are 0 at the defaults.
- Files are created in index order 0, 1, 2, ... named `rank-<r:05d>/f<i:07d>` (per_rank) or `shared/r<r:05d>-f<i:07d>` (shared), under the run's workdir `<target>/prism-<run_id>`, so names never collide between ranks. At the defaults rank r makes `rank-<r:05d>/f0000000` to `f0099999`.
- The payload is the seeded stream of the rank number, built once in setup; every file of one rank holds the same bytes. At the default `file_size=0` there is no payload and no write.
- `api=fsspec` runs `fs.open(path, "xb")` on fsspec's local filesystem, then, when `file_size` > 0, one `write` and one `flush`, then `os.fsync` on `fileno()` (fsync), `close` (close and fsync), or a deferred close (none). The benchmark page says the fsspec open adds a stat of the new file, a terminal check, and three seeks.
- An op that raises (for example EEXIST, ENOSPC, EDQUOT, or EIO) aborts the phase; the run fails and teardown still unlinks the file of the failed op, because `_done` is counted before the op.
- Each rank is one PRISM process that makes these calls itself from Python's `os` module. No child process runs and no thread starts, and the scenario has no GPU code.
- The phase is fixed work at the defaults: `duration_s` is null, so `op_range` is `range(files_per_rank)` and reads no clock between ops, and every rank makes all 100,000 files. The workload declares `synchronized=False`: ranks do not wait for each other between ops.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients create new files](figures/map/metadata.create.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients create new files](figures/story/metadata.create.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients create new files](figures/seq/metadata.create.svg)

## Runs on

**CPU.** CPU only. `requires` is empty and there is no GPU code path; every op is a few Python `os` calls in the rank's own process, with no child process.

- `requires` is `frozenset()`, so the runner's requirement check in the first setup has nothing to check.
- A POSIX directory at `--target`. Under the default `layout=per_rank` the code does not need a shared mount: the first rank of each node creates any workdir it cannot see. The benchmark page runs it across nodes on a target that every node mounts, and that one shared mount is what the figures draw.
- `api=fsspec` needs the `fsspec` extra; setup checks it per rank and a missing package exits 3 with `missing_dependency`. This is not listed in `requires`.
- `durability=none` keeps every created file open until the phase ends, so setup needs a hard `RLIMIT_NOFILE` of at least `files_per_rank` + descriptors held + 64, which is 100,064 + held at the default `files_per_rank`. It raises the soft limit when needed and exits 2 with `validation` otherwise.
- `prism run` needs Linux: it reads the target's mount from `/proc/self/mountinfo`, and elsewhere exits 3 with `missing_dependency`.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Each rank makes its layout directory: `rank-<r:05d>` under per_rank, or tries `mkdir shared/` under shared with EEXIST ignored, so no rank waits for another. With `durability=none` it reserves file descriptors; with `api=fsspec` it loads fsspec. It builds the seeded payload when `file_size` > 0. No file is created. | All of it, kept as the `setup` stage. The runner's agreement step after setup means every rank's directory exists before any rank's phase starts. |
| 2 | `prepare (untimed)` | untimed | The phase's cache policy is `as-is` (fadvise cannot drop dentries or inodes), so nothing is dropped. The lowest rank of each node lists its node's ranks' layout directories, or `shared/` under `layout=shared`, and stats the regular files there to measure residency. Those directories are empty, so it finds no file and the residency is 0.0. Then all ranks meet at a barrier, take CPU and counter snapshots, and agree; each rank then reads its own clock, `t0`. | All of it, kept as the `prepare` stage. |
| 3 | `create` (op: openat(2) with O_CREAT\|O_EXCL + close(2) at defaults; + write(2) when file_size > 0; + fsync(2) with durability=fsync) | timed | Each rank loops `op_range(files_per_rank)`, 100,000 ops at the default. Each iteration builds the path, sets `_done`, and times one create between two clock reads: open with `O_WRONLY\|O_CREAT\|O_EXCL` (0644), the optional `write_full`, and `close` or `fsync`+`close` (nothing under `none`). With `duration_s` set, before every op after the first the loop reads the clock and stops once `duration_s` has passed since the rank's own loop start. With `fsync_dir`, after the last op the rank marks `ops_end_ns` and fsyncs its directory (open O_DIRECTORY, fsync, close) inside the window but outside every op. `t1` is read when `run_phase` returns. | Path building and the `_done` update (and the stonewall clock read when `duration_s` is set) sit outside each op span but inside the phase window, so they count in `wall_ns` and `ops_per_s` but not in latency. CPU and counter snapshots are taken before `t0` and after `t1`. Under `durability=none` the runner closes every deferred descriptor after `t1` and before the closing barrier, untimed. |
| 4 | `verify (untimed)` | untimed | Each rank checks that its entries are exactly the `_done` files its ops created. Under per_rank it lists its directory (one scandir); under shared it lists nothing and lstats each name its ops made, plus the next name when a `duration_s` stonewall stopped the rank before `files_per_rank`; the per-file stats below come in addition. Every expected entry must be a regular file of `file_size` bytes (one `stat` each). When `file_size` > 0 each file is read back and compared with the rank's seeded payload; at the default `file_size=0` nothing is read. | All of it (`verify` stage). A missing, extra, wrong-type, wrong-size or wrong-content entry fails the run with `verify_mismatch`; a storage error during verify leaves that file unchecked and, with no mismatch, ends in `scenario_error`; both exit 4. |
| 5 | `teardown (untimed)` | untimed | Each rank unlinks the `_done` files by name (no listing) and, under per_rank, removes its own directory with no barrier. Under shared, all ranks meet at a barrier and then rank 0 removes `shared/`. | All of it (`teardown` stage). It costs one unlink per created file, so at the defaults it can take about as long as the phase (inferred; the code gives no duration). |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed creates x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | creates/s (dashboard); `MD ops/s` in the report phase table | Higher is better. At the defaults every rank makes 100,000 files and the slowest rank's window sets `wall_ns`. It includes PRISM's per-op work outside the span and, with `fsync_dir`, the directory sync. Under `durability=none` it excludes the close of each file. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank quantile over every create's span (op_t1 - op_t0) pooled from all ranks; exact up to HISTOGRAM_THRESHOLD = 1,000,000 pooled samples, a log histogram estimate (relative error 1/128) above; p99 needs at least 100 ops | ns per create | Lower is better. p50 is the typical create; a p99 of X is the nearest-rank 99th percentile: at least 99% of creates took X or less. The directory fsync of `fsync_dir` is not in any op's latency. At the defaults the samples are exact up to 10 ranks (1,000,000 creates). Above that X is a log-histogram bucket's top, so the exact p99 is at most X. |
| `phases[].straggler_ratio` | without a stonewall (the default): max over ranks of (rank duration t1 - t0 / lower median duration of the working ranks); with `duration_s`, while a rank ran to the stonewall: max over ranks of (lower-median op count / rank op count) | ratio | 1.0 means the ranks finished together. At the defaults 2 means the slowest rank took twice the typical rank's time to make its 100,000 files. |
| `phases[].exhausted_ranks` | null without `duration_s` (the default). With `duration_s`: count of ranks with work whose ops ended (`ops_end_ns`, else `t1_ns`) less than `stonewall_ns` after their `t0` | ranks | Null at the defaults, whose phase is fixed work. With `duration_s` set: 0 means every rank ran to the stonewall; between 0 and world_size means some ranks made all `files_per_rank` files early, the phase ran below full load at the end, and a plan criterion on it is `inconclusive` (`work exhausted`); world_size means every rank finished its files and the phase counts as fixed work. |
| `phases[].concurrency_ratio` | max(0, shortest working rank window - skew_bound_ns) / (wall_ns + skew_bound_ns) | ratio | Near 1 means every rank created files for the whole window. In a fixed-work phase with good timing, below 9/10 gives the plan caveat `imbalanced`, which marks the result but never rejects a metric. |
| `phases[].ops_steady_per_s` | lower median of per-second create counts over the full seconds after dropping the first ceil(wall_ns / 10 s) seconds; None when the skew bound is over 10 ms, the phase has no per-second series (not recorded), the median op is over 1 s, or the phase is under 2 s | creates/s | The create rate with start-up removed. A fixed-work phase under 2 s, as a fast target can give, reports None. |
| `phases[].throughput_bps` | sum over ranks of bytes written inside op spans x 1e9 / wall_ns | bytes/s | 0 at the default `file_size=0`. With `file_size` > 0 it is the data rate of the small writes that came with the creates, not a bandwidth measurement. |
| `phases[].skew_bound_ns and timing_quality` | skew_bound_ns bounds how far apart the ranks' t0s were (clock calibration); timing_quality = degraded when 100 x skew_bound_ns > wall_ns | ns; good\|degraded | A short fixed-work phase can be `degraded`; then run more files. Under the default `timing: good`, a degraded repeat makes a criterion `inconclusive` (`degraded timing`). |
| `phases[].cache.residency_before_pct` | percent of the bytes of the regular files the node prepared that sit in the measuring node's page cache before `t0`, 0.0 when there are no bytes; `residency_min_pct` and `residency_max_pct` are the lowest and highest node | percent | 0.0 for this benchmark: the layout directories are empty when it is measured. The policy is `as-is`, so nothing is dropped and the client's dentry and inode caches stay as they are. |

## Workloads it characterizes

- **IO500 mdtest-easy style create phase.** `--set duration_s=300 --set files_per_rank=1000000` gives IO500's 300 s stonewall and its 1,000,000 files per process for mdtest-easy, with empty files in a private directory per rank. The default instead is fixed work of 100,000 files per rank.
- **Training jobs writing logs, shard indexes and checkpoint pieces.** The benchmark page names these as many small creates that load the directory's metadata server before the disks are busy.
- **Data pipelines writing many small output files into one directory.** `layout=shared` puts every rank's creates in one directory, as a job whose workers all write to one output directory does (inferred).
- **Agents and tools creating lock and marker files.** Exclusive create (`O_EXCL`) is the call that lock files use, and the benchmark page lists lock files. The code measures creation speed, not lock semantics (inferred).
- **Writers that commit every small file.** `durability=fsync` adds a per-file fsync and `fsync_dir=true` a directory sync, as tools that must make each new file durable do (inferred).
- **Python code built on fsspec.** `api=fsspec` runs the create through fsspec's local filesystem, to show what the library adds per create.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (a real plan may differ).
- Scenario defaults: files_per_rank=100,000, duration_s=null, file_size=0, layout=per_rank, durability=close, fsync_dir=false, api=posix. `examples/reference/posix-ml.yaml` instead uses files_per_rank=10,000, and one row shows that variant (the plan itself runs ranks 1, 8 and 64, so 256 ranks is hypothetical).
- With no stonewall the file count is fixed and the phase length depends on the storage's create rate, which is not known here; rows give counts, not results.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Files the job creates | 256 x 100,000 | **25,600,000 empty files** |
| Phase length at a synthetic 100 creates/s per rank | 100,000 / 100 creates/s | **1,000 s; set `duration_s` with a large enough `files_per_rank` for a time limit** |
| Directory size at the end | per_rank: one dir per rank; shared: one dir | **256 dirs of 100,000 entries (shared: 1 dir of 25,600,000)** |
| Latency summary type | 25,600,000 pooled creates > 1,000,000 | **log histogram estimate (relative error 1/128), not exact** |
| Timed creates with the params of `examples/reference/posix-ml.yaml` | 256 x 10,000, no stonewall | **2,560,000 creates (fixed work, histogram latency)** |
| Verify lookups | per_rank: one listing per rank + one stat per created file | **256 listings of 100,000 entries plus 25,600,000 stats; under shared no listings, 25,600,000 lstats plus 25,600,000 stats (one more lstat per rank only when a stonewall stops it early). With `file_size` > 0 also one full read per file** |
| Teardown unlinks | one per created file | **25,600,000 unlinks, untimed** |
| Open files per node under durability=none | 8 ranks x 100,000 | **800,000 open files per node at the end of the phase; each rank needs a hard RLIMIT_NOFILE of at least 100,064 + held** |
| Directory fsyncs with fsync_dir=true | one per rank after its last op | **256 (all 256 on one directory under shared)** |

What scales with node count: the job's file count (25.6 million at the default), the number of clients sending creates, and the untimed verify and teardown work. What contends: under per_rank, 256 independent directories, so the metadata service's aggregate insert rate; under shared, one directory that every client inserts into. How to read it: an aggregate of X creates/s means about X/32 per node and X/256 per rank; p50 latency is per create and does not divide. The phase is fixed work, so the slowest rank sets `wall_ns`. No performance values are given here; these are counts from the code's defaults.
