# metadata.delete: How fast clients unlink files

Each rank unlinks the files that setup made for it, one `unlink` per op, and PRISM reports deletes per second over all ranks and the latency of one delete.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.delete.md) is the reference for running this benchmark.

## What it measures

The rate and per-call latency of removing directory entries: the server work of an unlink (directory entry removal, inode release, and with `file_size` above 0 freeing data blocks), as seen from the client. Setup makes the files untimed, so only the removals are timed.

**One op:** one file delete: `os.unlink(path)` under `api=posix`, or `fsspec` `fs.rm(path)` under `api=fsspec` (a stat via `isdir`, then `os.remove`).

- Each op is timed by `rec.op(0, path)` around one `mutate(path)` call; the op is recorded with 0 bytes even when `file_size` is above 0.
- Files are deleted in index order 0..files_per_rank-1, the same order setup created them, with names `rank-<r:05d>/f<i:07d>` (per_rank) or `shared/r<r:05d>-f<i:07d>` (shared).
- fsspec 2026.9.0 `LocalFileSystem.rm` strips the protocol, calls `self.isdir(p)` (a stat) and then `os.remove(p)`, so an fsspec op is one stat plus one unlink.
- Each rank is one PRISM process that makes these calls itself from Python with `os.unlink`. The scenario has no GPU, torch, thread, or child-process code, and ranks do not wait for each other between ops (`synchronized=False`).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: How fast clients unlink files](figures/map/metadata.delete.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: How fast clients unlink files](figures/story/metadata.delete.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: How fast clients unlink files](figures/seq/metadata.delete.svg)

## Runs on

**CPU.** CPU only. The scenario has no requirements (`requires` is empty) and no GPU code path; every op is a Python `os` call on the client.

- `requires` is `frozenset()`, so the runner's requirement check has nothing to check: no torch, GPU, fio, git, conda, root or direct I/O.
- `api=fsspec` needs the `fsspec` extra; `local_fsspec()` raises `missing_dependency` (exit 3) in setup when it is absent.
- A POSIX filesystem mounted at `--target`. Under `layout=per_rank` (the default) each rank touches only its own directory, so the code needs no mount shared between nodes; a multi-node run normally uses a target every node mounts, and `layout=shared` needs one, since every rank's files sit in one `shared/` directory that rank 0 removes after a barrier. `prism run` needs Linux because it reads `/proc/self/mountinfo` to find the target's mount; elsewhere it exits 3 with `missing_dependency` before any rank connects.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Each rank makes its directory (under `shared`, every rank tries `mkdir` and ignores EEXIST), then creates `files_per_rank` files (1000 by default) with `open(O_WRONLY\|O_CREAT\|O_EXCL, 0644)`, writes `file_size` bytes of a payload seeded by the rank number (nothing at the default 0 bytes), and closes each. | All of it. The runner times it as the `setup` stage (`setup_ns`). |
| 2 | `prepare (untimed)` | untimed | The phase's cache policy is `as-is`, so nothing is evicted. The lowest rank of each node lists the layout directories of its own ranks, or `shared/` once under `layout=shared`, and stats every regular file it finds. It then measures the page-cache residency of those files (`cache.residency_before_pct`). A barrier and an agreement between all ranks follow, then each rank reads its own clock, `t0`. | All of it, kept in `prepare_ns`. |
| 3 | `delete (measured)` (op: one file delete) | timed | Window: each rank reads `t0` just before `run_phase` and `t1` just after it returns. Op span: the clock read on entry to `Recorder.op`, the return from the generator-based context manager into the loop body, the bound `mutate(path)` call (`os.unlink`, or under `api=fsspec` `fs.rm`: a stat to check the path is not a directory, then the unlink), the resumption of the generator, and the clock read on exit. The context-manager cost is a small fixed amount inside every span, so latency has a non-zero floor. Rank r unlinks its files in index order, `f0000000` to `f0000999` at the default. With `duration_s`, `op_range` stops before the next index once the stonewall passes; index 0 always runs. | Outside every op span but inside the window: building the path string, `Recorder` bookkeeping, `self._done = i + 1`, and with `fsync_dir` one `open(O_RDONLY\|O_DIRECTORY)`+`fsync`+`close` of the rank's directory after `rec.end_ops()`. These count in `wall_ns` and `ops_per_s`, not in latency. |
| 4 | `verify (untimed)` | untimed | Per rank: under `per_rank`, list the rank's directory once; under `shared`, `lstat` each of the rank's `files_per_rank` names. The entries must be exactly the files not yet deleted (indices `_done` to the end, none after a full run), all regular files. Each survivor is stat'd for size `file_size`, and when `file_size` is above 0 read back and compared with the rank's seeded payload. | All of it, kept in `verify_ns`. A mismatch fails the run with `verify_mismatch` (exit 4), with any storage errors appended to its message. A lookup, stat, open, or read error leaves its file unchecked, and a close that fails after a read leaves its file checked. Verify checks the rest. With no mismatch, any such storage error fails the run with `scenario_error` (exit 4) naming the syscall, errno, first path, and files checked. |
| 5 | `teardown (untimed)` | untimed | Unlink the survivors by path (none after a full run; no directory listing), ignore ENOENT, `rmdir` the per-rank directory; under `shared` all ranks meet at a barrier and rank 0 removes `shared/`. Then every rank meets, and the rank that created `prism-<run_id>/` (rank 0 on a shared mount) lists it and removes it with `rmdir`; this runner step also counts in `teardown_ns`. | All of it, kept in `teardown_ns`. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | sum over ranks of completed deletes x 1e9 / wall_ns, where wall_ns = max over ranks of (t1_ns - t0_ns) | deletes/s (shown as `MD ops/s` in the report phase table, `deletes/s` on the dashboard) | Higher is better. Without `duration_s` it is fixed work, so the slowest rank's window sets the denominator. It includes PRISM's per-op loop cost and any `fsync_dir` sync, so on very fast storage the client can bound it. `prism run` prints only ops, bytes, and throughput per phase; read `ops_per_s` from the JSON record or the report. |
| `phases[].latency (p50_ns, p90_ns, p99_ns, p999_ns, max_ns)` | nearest-rank percentiles of the pooled per-op spans (op_t1 - op_t0) of every rank; exact when the pooled count is at most HISTOGRAM_THRESHOLD = 1,000,000, a log histogram estimate above it, whose buckets are at most 1/128 wide | ns | Lower is better. p99_ns = X is the nearest-rank 99th percentile: at least 99% of single unlinks across all ranks returned within X ns. p99 needs at least 100 ops and p999 1000, else null. Latency excludes the directory fsync and the loop's bookkeeping, and includes a small fixed context-manager cost per op. |
| `phases[].ops and per_rank[].ops` | count of op spans that ended without raising | deletes | Without `duration_s` it must equal world_size x files_per_rank: 8 x 1000 = 8,000 in a 2-node, 4-ranks-per-node job. |
| `phases[].straggler_ratio` | fixed work: max over ranks of rank duration / lower-median duration; with `duration_s`: max of lower-median op count / rank op count | ratio (1.0 = even) | Near 1.0 means ranks finished evenly. A large value means one rank (or one node, or one directory) was slow and stretched `wall_ns`. |
| `phases[].exhausted_ranks` | with `duration_s`: ranks with work whose ops ended (ops_end_ns, else t1) before the stonewall; null without `duration_s` | ranks | 0 means every rank ran to the stonewall. Between 0 and world_size means the phase lost load partway, and a plan criterion on it is inconclusive. |
| `phases[].timing_quality` | `degraded` when 100 x skew_bound_ns > wall_ns, else `good` | label | `degraded` means the phase was too short relative to the ranks' start skew to trust the rate; raise `files_per_rank`. |
| `prepare_ns, setup_ns, verify_ns, teardown_ns` | max over ranks of each stage's duration | ns | Untimed work around the phase. Not part of any rate. |
| `phases[].cache.residency_before_pct, residency_min_pct, residency_max_pct` | percent of the walked files' bytes resident in the measuring node's page cache, measured in prepare; residency_before_pct is the first node's, min and max are over every node; with more than SAMPLE_FILES = 4,096 files it is estimated from a byte-weighted sample, and with 0 bytes in all files it is 0.0 | percent | At the default file_size 0 the files hold no bytes, so it is 0.0 on every node. It measures file pages only and says nothing about the name and attribute caches an unlink uses. |

## Workloads it characterizes

- **Scratch and job-output cleanup.** The benchmark page names jobs that clean up scratch files after themselves. A cleanup of N files is N unlinks.
- **Checkpoint rotation (inferred for small files).** The benchmark page names removing old checkpoints. With `file_size` above 0, each delete also frees data blocks, closer to rotating checkpoint shards. At the default 0 bytes it measures only the entry removal.
- **Extracted dataset or archive cleanup.** The benchmark page names extracted archives. The benchmark removes many small files from one directory (`layout=shared`) or from many directories (`per_rank`).
- **Agent workspace teardown and Python-level cleanup (inferred).** The benchmark page names agent workspaces. `api=fsspec` approximates tools that delete through fsspec, which adds a stat per delete.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks; 8 is the `launch.ranks_per_node` of the shipped Slurm site profile (inferred, a typical plan may differ).
- Scenario defaults: files_per_rank=1000, file_size=0, layout=per_rank, duration_s=null, fsync_dir=false, api=posix.
- `examples/reference/posix-ml.yaml` instead sets files_per_rank=10000 and runs ranks [1, 8, 64]. One row applies its files_per_rank to 256 ranks as a hypothetical.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Files created in setup (untimed) | 256 x 1000 | **256,000 files** |
| Bytes written in setup | 256,000 x 0 B | **0 B** |
| Timed deletes (ops) | 256 x 1000, no stonewall | **256,000 unlinks** |
| Timed deletes with the params of `examples/reference/posix-ml.yaml` | 256 x 10,000 (hypothetical: the plan itself runs ranks 1, 8, 64) | **2,560,000 unlinks; above 1,000,000 pooled ops the percentiles come from the log histogram** |
| Latency method at defaults | 256,000 pooled spans <= 1,000,000 | **exact percentiles** |
| Directories touched | per_rank: one per rank; shared: one | **256 directories of 1000 entries (shared: 1 directory of 256,000 entries)** |
| Prepare-walk stats before the window | 32 node leads x 8 ranks per node x 1000 files per rank | **256,000 stats (untimed, in prepare_ns)** |
| Verify lookups after a full delete | per_rank: 256 listings of empty dirs; shared: 256 x 1000 lstat | **256 listings, or 256,000 lstat calls returning ENOENT** |

What scales with node count: total files, total ops, and the job's preparation stats. With `per_rank` a node's preparation depends on its own ranks' files. What contends: all 256 ranks send unlinks to the same metadata service; under `layout=shared` they also contend on one directory. An aggregate `ops_per_s` of X means about X/32 deletes/s per node and X/256 per rank, and because it is fixed work the slowest rank sets `wall_ns`; check `straggler_ratio` before dividing. A short phase (wall under 100 x skew_bound_ns) is marked `degraded`. These are arithmetic from defaults, not measurements.
