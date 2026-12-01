# metadata.rename: File renames within a directory

Each rank renames its own pre-made files from `<name>` to `<name>.renamed` in the same directory, one rename(2) per timed op, and PRISM reports renames per second and the latency of each rename.

The [benchmark page](../../src/prism_bench/scenarios/docs/metadata.rename.md) is the reference for running this benchmark.

## What it measures

How fast the storage applies a same-directory rename of an existing file to a new, unused name. This is the namespace step of commit-by-rename, without the temp write or the fsync before it. With `layout=shared`, every rank renames inside one directory, so the rate also shows contention on one directory. Nothing is written or read in the timed span.

**One op:** one file rename (WorkloadInfo `op_unit`). With `api=posix`, the default, it is one `os.rename(path, path + ".renamed")`, one rename(2) syscall. With `api=fsspec` it is `fs.mv`, which calls `shutil.move`: one stat of the destination, which does not exist, and then rename(2).

- posix op: `os.rename(path, f"{path}.renamed")`, one rename(2) per op, and no other call on the file inside the op span.
- fsspec op: `self._fs.mv(path, path.renamed)` on `fsspec.filesystem("file")`. Its `mv` calls `shutil.move`, whose `os.path.isdir(dst)` adds one stat of the new name before rename(2). The stat is inside the op span.
- The destination never exists. Names are `f<i:07d>` (per_rank) or `r<rank:05d>-f<i:07d>` (shared), renamed to the same name plus `.renamed`. So the op never replaces an existing file and never crosses directories.
- Each op records 0 bytes (`rec.op(0, path)`), so `bytes`, `throughput_bps`, and `throughput_bps_lower` are always 0. `throughput_peak_1s_bps` and `throughput_steady_bps` are 0, or null when the phase is too short for them (under 1 s and under 2 s) or the clock skew bound is over 10 ms.
- Ops are not synchronized: after the agreement before the phase, each rank reads its own t0 and renames at its own pace (`synchronized=False`).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: File renames within a directory](figures/map/metadata.rename.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: File renames within a directory](figures/story/metadata.rename.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: File renames within a directory](figures/seq/metadata.rename.svg)

## Runs on

**CPU.** CPU only. The scenario declares no requirement and has no GPU, torch, or external-tool code path. Each rank is a Python process that makes namespace syscalls.

- `requires` is an empty frozenset: no GPU, torch, fio, git, conda, root, or direct_io.
- `api=fsspec` needs the optional `fsspec` package on every rank. Without it setup raises `missing_dependency` (exit 3). `api=posix`, the default, needs only the standard library.
- A target directory that every rank can reach. Under `layout=shared` it must be on a filesystem that every node mounts. Under `layout=per_rank`, the default, it can also be a node-local directory: the first rank of each node creates any workdir it cannot see.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Each rank creates its directory (`rank-<r>` or `shared/`, EEXIST ignored), then creates `files_per_rank` files with `O_WRONLY\|O_CREAT\|O_EXCL`, writes `file_size` bytes of a seeded payload into each when `file_size` is above 0, and closes each. No fsync. Under `api=fsspec` each rank then stats each of its files and keeps the file's `st_dev` and `st_ino`, and a stat that fails ends the run with `io_error` (exit 4). | All of it. The record keeps its time as `setup_ns`. |
| 2 | `prepare` | untimed | The cache policy is `as-is`: no drop and no eviction, because fadvise drops file pages only, not dentries or inodes. The lowest rank of each node uses scandir on the layout directories of its own ranks, or on `shared/` once under `layout=shared`, and stats every regular file once for its size. It then measures page-cache residency with mincore on a sample of those files: all of them, each stat'ed twice more, when the node's walk finds at most 4,096 files, and none when it finds more files that hold 0 bytes in total. At file_size=0 the files hold no bytes, so the residency is 0.0 either way. Then come a barrier, the client counter reads, and an agreement collective, after which each rank reads its own t0. | All of it. The walk's time goes to `prepare_ns`. The barrier, the client counter reads, and the agreement after it are outside `prepare_ns`. A side effect is that every node's client holds fresh lookup and attribute entries for the files it prepared before the renames start. |
| 3 | `rename` (op: one rename (posix) or one stat and one rename (fsspec)) | timed | Each op span is a clock read, the rename, and a clock read. The phase window runs from the rank's t0 to the clock read after `run_phase` returns, so it also holds the loop step, the path string, the recorder's bookkeeping, and with `fsync_dir` the directory fsync. | Outside each op span but inside the window: the stonewall clock check of `op_range`, building the path, the `self._done` update, and with `fsync_dir=true` one open(O_RDONLY\|O_DIRECTORY), fsync, and close of the rank's directory after `rec.end_ops()`. So that fsync counts in `wall_ns` and `ops_per_s` but not in latency. |
| 4 | `verify` | untimed | The first `_done` names must carry `.renamed` and the rest must not. Every file must be a regular file of `file_size` bytes, and when `file_size` is above 0 its bytes are read back and compared with the seeded payload. per_rank lists the directory once. shared lstats each of the 2 * files_per_rank names the rank could have made. A mismatch fails the run with `verify_mismatch` (exit 4). A storage error of one lookup, stat, open, or read leaves that file unchecked, and a close that fails after a read leaves its file checked. Verify checks the rest, and with no mismatch any such error fails the run with `scenario_error` (exit 4), naming the syscall, the errno, and the files checked. Under `api=fsspec`, verify then stats again each renamed file whose size it read and compares its `st_dev` and `st_ino` with setup's. A difference means `shutil.move` copied the file after rename(2) failed. Verify then fails the run with `io_error` (exit 4), naming both paths and both pairs, unless a mismatch leads. A failed second stat counts as a storage error but leaves the file checked. | Untimed. The record keeps its time as `verify_ns`. |
| 5 | `teardown` | untimed | Unlinks every path in `_left`: the renamed name for i < `_done`, else the original name, with ENOENT ignored, and lists no directory. Then it removes the rank directory under per_rank, ignoring ENOTEMPTY, which leaves any stray entry to the runner's removal of the workdir. Under shared, every rank meets at a barrier, and then rank 0 removes `shared/`. | Untimed. The record keeps its time as `teardown_ns`. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops_per_s` | the sum of ops over ranks * 1e9 / wall_ns, with wall_ns the max over ranks of (t1_ns - t0_ns), each on the rank's own clock | renames/s (MD ops/s in the report's phase table) | Higher is better. It is the job-wide rate, bounded by the slowest rank. It includes PRISM's own work between ops, which no latency sample covers, and any `fsync_dir` time, so on a very fast target PRISM bounds it rather than the storage. |
| `phases[].latency (p50_ns, p90_ns, p99_ns, p999_ns, max_ns)` | Every op span from every rank pooled, then nearest-rank percentiles. Exact up to 1,000,000 pooled samples, a log histogram with buckets at most 1/128 wide above that. | ns per rename | Lower is better. A p99 of X is the nearest-rank 99th percentile: at least 99% of renames, from any rank, took X ns or less. It leaves out `fsync_dir` and PRISM's work between ops. p99 needs at least 100 ops and p999 at least 1000, or the field is null. |
| `phases[].wall_ns` | the max over ranks of (t1_ns - t0_ns) | ns | The phase length of the slowest rank. Under a stonewall it can exceed `duration_s` even without `fsync_dir`: `op_range` checks the deadline only before it starts each op, so the last op runs to completion past the deadline. `fsync_dir` adds the directory sync on top. |
| `phases[].straggler_ratio` | Without `duration_s`, and with it when every rank ran out of files before the stonewall or the phase ended before it: the largest working rank's duration over the lower-median duration. With `duration_s` when a rank renamed until the stonewall: the lower-median op count over the fewest ops. | ratio, at least 1.0 | 1.0 means the ranks ran evenly. A value of 2 means the slowest rank took twice the typical time (fixed work), or did half the typical ops (a rank ran to the stonewall). At the defaults there is no stonewall, so it is the duration ratio. To find the slow rank, read `per_rank[].duration_ns` under fixed work and `per_rank[].ops` under a stonewall. |
| `phases[].exhausted_ranks` | With `duration_s`, the count of ranks whose ops ended (`ops_end_ns`, or t1) before the stonewall. Null without one. | ranks | Above 0 and below world_size: some ranks ran out of files early, and a plan criterion on the phase is inconclusive (`work exhausted`). Equal to world_size: the phase counts as fixed work. |
| `phases[].ops_steady_per_s` | The lower median of the per-second op counts (all ranks, each op placed in the second it ends in on its rank's own t0) over the full seconds after dropping the first ceil(wall_ns / 10 s) seconds. Null when the skew bound is over 10 ms, when the phase has no interval series (`not recorded`), when the median op is over 1 s, or when the phase is under 2 s. | renames/s | Use it to tell a sustained rate from an early burst. At the default 1000 renames per rank with `layout=per_rank`, fast storage can finish in under 2 s, and then this is null. |
| `per_rank[].ops, per_rank[].duration_ns, start_spread_ns, timing_quality, prepare_ns` | Each rank's op count and its own window. The start spread and the skew bound come from the clock calibration. `prepare_ns` is the time of the cache-prep stage. | ops, ns | Find a slow rank with `duration_ns` (fixed work) or `ops` (stonewall). `timing_quality=degraded` means the skew bound is over 1% of wall_ns. |
| `cache.residency_before_pct, residency_min_pct, residency_max_pct` | The percent of the bytes of the files that the node prepared whose pages are in the client page cache, by mincore before the phase: the first node's, then the lowest and the highest over the nodes. | percent | At the default file_size=0 the files hold no bytes, so every node reports 0.0. It says nothing about the dentry and attribute caches that a rename uses. |

## Workloads it characterizes

- **The rename step of commit-by-rename publishing (inferred).** Checkpoint savers, package managers, git, and agents that write a temp file and rename it into place make this namespace update. The benchmark times only the rename, not the temp write or the fsync, and the destination never exists.
- **Many writers publishing into one output directory (inferred).** `layout=shared` puts every rank's renames in one directory, as when many jobs or agents publish results into one shared directory. The dashboard headline cell reads this case.
- **Independent jobs renaming in private scratch directories (inferred).** `layout=per_rank`, the default, gives each rank its own directory, so it shows the rename rate without single-directory contention.
- **Not characterized: data loading, bulk IO, rename races, replace over an existing file.** The op moves no bytes. Ranks never rename the same file (that is `coord.claim`), and the destination never exists (atomic replace is `coord.replace`).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes at 8 ranks per node, the site interview's default when the partition's gres lists no single GPU count, so 256 ranks.
- Every param at its default: files_per_rank=1000, file_size=0, layout=per_rank, duration_s=null, fsync_dir=false, api=posix.
- files_per_rank scales per rank (weak scaling): the job's work grows with its ranks.
- The target is a shared mount that every node sees, as in the figures.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes * 8 ranks/node | **256** |
| files created in setup (untimed) | 256 ranks * 1000 files_per_rank | **256,000 files, 0 bytes** |
| timed rename ops | 256 * 1000 (fixed work, no stonewall) | **256,000 renames, 256,000 rename(2) calls** |
| directories touched | per_rank: one per rank; shared: one | **256 dirs of 1000 entries (per_rank) or 1 dir of 256,000 entries (shared)** |
| pooled latency samples | 256,000 <= 1,000,000 (`HISTOGRAM_THRESHOLD`) | **exact percentiles; p999 defined** |
| prepare-walk stats (untimed) | 32 node leads x 8 ranks per node x 1000 files, one size stat each. Each lead lists 8 rank directories. The 8,000 files per node exceed the 4,096 of the residency sample and hold 0 bytes, so no file is sampled and stat'ed again. | **256,000 stats and 256 directory listings before the window** |
| verify lookups (untimed) | per_rank: 256 listings + 256,000 stats; shared: 256 * 2000 lstats + 256,000 stats | **256,000 stats, plus 256 listings (per_rank) or 512,000 lstats (shared)** |
| teardown unlinks (untimed) | 256 * 1000 | **256,000 unlinks + 256 rmdirs (per_rank)** |

What grows with nodes: total ops, total files, and the total preparation calls. Under per_rank, each node's walk grows only with the files of its own ranks. What contends: per_rank spreads the renames over 256 directories, while shared sends all 256,000 renames into one directory, the case the dashboard headlines. An aggregate `ops_per_s` of R means about R/32 renames/s per node and R/256 per rank, and the slowest rank sets it because wall_ns is the max over ranks. Each rank does only 1000 renames, so a rank at under about 2 ms per rename (1000 * 2 ms = 2 s) finishes in under 2 s, and then `ops_steady_per_s` is null. For a sustained rate, set `duration_s` and raise `files_per_rank` well above what the target finishes in that time. These figures are arithmetic from the defaults, not measurements.
