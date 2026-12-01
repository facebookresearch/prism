# workflow.untar: Every rank unpacks a small-file archive

Each rank extracts its own plain tar archive of a seeded 1,000-file, 64 MiB tree into a fresh directory, `events` times, and the time of one whole extraction is the op.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.untar.md) is the reference for running this benchmark.

## What it measures

How long the storage takes to absorb a burst of file creates with small writes: one op unpacks a whole archive of `num_files` files (default 1000, 64 MiB total, lognormal sizes) into a new directory with Python's `tarfile` and the `data` filter. The bytes counted are only the file payload bytes written.

**One op:** one extraction of the whole archive

- The op span opens at `rec.op(0)`, then `extract_archive` opens the archive read-only with `open_for`, hands tarfile a file object over that fd with `CountingTar.open(fileobj=..., mode="r:")`, extracts every member into the new directory `rank<r>/extract<i>` with `extractall(..., filter="data")`, closes the fd with `close_named`, and returns the payload bytes written. The op sets its bytes to them, and only then closes the span.
- `extract_archive` opens `archive.tar` once, read-only, and reads it as plain tar through a file object over that fd, `CountingTar.open(fileobj=..., mode="r:")`, so tarfile probes no other format. The fd stays open until the op closes it with `close_named`, and a failed close fails the op.
- Per regular file, `CountingTar.makefile` opens the target with O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, reads the member from the archive in pieces of up to 1 MiB and writes each with `write_full`, and ends the file with the `durability` action: close (the default), fsync then close, or leave it open until the phase ends.
- Around `makefile`, Python's `tarfile` makes more calls, all inside the op span. Before each member the `data` filter resolves the destination and the member path with `os.path.realpath`, which lstats every path component from `/`, then the parent directory is stat-ed. Directories are made with mkdir(0777): `extract<i>` first, by `os.makedirs` of the first member's parent, then `d0000`. After each regular file come chmod(0644) and utimensat(mtime 0). After the last member, `d0000` gets one utimensat. When PRISM runs as root (euid 0), tarfile also calls chown(path, -1, -1) on each file and on `d0000`, because the `data` filter clears the owner fields. `errorlevel` 2 makes a failed chmod or utime raise, and `extract_tree` turns that into `IoError` (`io_error`, exit 4).
- Bytes come from `tar.written`, the sum of `write_full` returns for file data. Archive reads are not counted, and the plan evaluator treats the scenario as write-only for its over-report check.
- At the defaults the tree is one directory, `d0000`, of 1,000 files `f00000000` to `f00000999` (files_per_dir=1000), with seed-0 lognormal sizes from 1,993 B to 637,843 B. No file is above 1 MiB, so each file is one write. The plain archive is 67,880,960 B: one 512 B header per entry, data padded to 512 B, two end blocks, padded to a 10,240 B record.
- Under `cache=as-is` (the default) the runner does not drop or read the archive before the phase: each rank stats its archive, and each node's measuring rank records which share of the node's files is in its page cache. The archive was written and fsynced by the same rank on the same node in setup, so its pages may still be in that node's page cache, and the op's archive reads may come from there and not from the server.
- Each rank runs its `events` ops back to back with no barrier between them (`synchronized=False`), each into its own `rank<r>/extract<i>`, so no two ranks write the same directory. The last collective before t0 is the runner's agreement after cache preparation.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Every rank unpacks a small-file archive](figures/map/workflow.untar.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Every rank unpacks a small-file archive](figures/story/workflow.untar.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Every rank unpacks a small-file archive](figures/seq/workflow.untar.svg)

## Runs on

**CPU.** CPU only. There is no GPU code path. Each rank is one PRISM process that extracts with Python's `tarfile` in its own process: no `tar` child process and no threads. The scenario declares no requirements and uses only the Python standard library plus PRISM's own POSIX helpers.

- `requires` is empty: no torch, GPU, fio, git, conda, root or direct IO.
- Needs a Python whose `tarfile` has the `data` extraction filter (CPython 3.10.12, 3.11.4 or later). Each rank checks in setup after the tree barrier and stops with `missing_dependency`, exit 3, otherwise.
- IO is always buffered (`IoMode.BUFFERED`). The record keeps io_mode buffered, the chosen durability, and data_pattern `seeded:<seed>; distinct<=<total_bytes>`.
- Linux only, as every `prism run`.
- With more than one node, `--target` must be one tree that every node sees, such as an NFS or Lustre mount: rank 0 builds the source tree under the run directory, and every other rank, on any node, reads that tree to write its own archive.
- Part of the op is client-side work that is neither a create nor a write. tarfile parses headers in Python. The `data` filter resolves each member's path with two `os.path.realpath` calls, which lstat every component of the absolute path, so they are path lookups as well as CPU. The number of lookups grows with the depth of `--target`. A slow or busy client CPU can lengthen the op, and so can slow path lookups.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Rank 0 builds one seeded tree under `<target>/prism-workflow/<run_id>/src` (or `source_dir`) with its blake2b manifest `src.manifest.json`, while the other ranks wait at a barrier. Each file is written buffered and closed, fsynced first only under `cache=cold`. Every rank then makes `rank<r>/`, checks the manifest against its params and against a walk of the tree, which stops setup with the error of a directory it cannot list, and writes its own plain USTAR archive `rank<r>/archive.tar` from the shared tree (hand-built headers plus sendfile), fsyncs it and closes it. Under `cache=cold` each rank writes `events-1` extra archives `archive<i>.tar` the same way. Each rank then judges all its archives against the tree manifest. | All of it is outside the timed window. |
| 2 | `prepare (cache)` | untimed | The runner brings the archives named by `ctx.cache_files("untar", ...)` to the `cache` policy: `as-is` (the default) only stats them, and each node's measuring rank measures their page-cache residency with mincore, over every page at up to 4,096 files and from a seeded, size-aware sample of files above that. `cold` runs one node-wide drop (the site's `cache_drop` hook when set, then syncfs and fadvise) and checks residency, and `warm` reads them in. Then a barrier and a final agreement, the last collective before t0. | Entirely untimed. |
| 3 | `untar` (op: one extraction of the whole archive) | timed | Each rank reads its window start t0, then runs `events` ops back to back. One op is a clock read, the one open of archive i, read as plain tar, `extractall` into a new `rank<r>/extract<i>`, the archive close, and a clock read. `extractall` makes the extract dir and `d0000`, then per file runs the filter's lstat lookups, a stat of the parent directory, the create, the read from the archive, the write, the durability action, chmod, and utimensat, and at the end one directory utimensat. t1 is read right after the last op. | Under `durability=none`, the left-open file descriptors are closed after t1 and before the closing barrier. CPU and counter reads happen just outside the window. After an op error other than `OSError` or `IoError`, the rank judges the archive against the tree manifest outside the span. A missing or damaged archive leads the op error as `verify_mismatch` (exit 4). |
| 4 | `verify` | untimed | Each rank first judges its archives against the tree manifest. A missing or changed archive leads the record with `verify_mismatch` (exit 4). Each rank rereads every file of each of its `events` extractions with `os.read` in 1 MiB chunks, compares blake2b with the manifest, then walks each extraction for files the manifest does not list. The reads may come from the node's page cache, which the op's writes just filled. A missing, changed or extra file fails the run with `verify_mismatch`, exit 4. Read or listing errors are tallied and fail with `scenario_error`, exit 4, when no mismatch was found. |  |
| 5 | `teardown` | untimed | Unless `keep=true`, each rank removes its `rank<r>` directory (archives and extractions), and rank 0 removes the tree it built in the run directory and its manifest, never a `source_dir`. Each rank then tries to remove the run directory and `prism-workflow` once empty. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns` | nearest-rank median of every op latency pooled over all ranks (op_t1 - op_t0 per extraction) | ns | Time to unpack the whole tree once. Lower is better. This is the headline metric of the dashboard. It needs at least 2 ops in the phase, so a 1-rank run with events=1 records null. |
| `phases[].latency.p90_ns / p99_ns / p999_ns` | nearest-rank quantiles of the pooled op latencies, null below 10, 100 and 1000 ops respectively | ns | Tail extraction time across ranks. Lower is better. A p99 of X is the nearest-rank 99th percentile: at least 99% of extractions in the phase took X or less. At the default events=5, p99 needs at least 20 ranks. |
| `phases[].throughput_bps` | sum over ranks of payload bytes written / wall_ns, where wall_ns = max over ranks of (t1 - t0) | bytes/s | Aggregate payload write rate over the slowest rank's window. Higher is better. It excludes archive reads, headers and metadata calls, so for small files it understates the work done. |
| `phases[].ops_per_s` | total extractions over all ranks * 1e9 / wall_ns | extractions/s | Whole-archive extractions per second, all ranks. Higher is better. It is not files/s. |
| `phases[].straggler_ratio` | max over ranks of rank duration / lower median of working ranks' durations | ratio | 1.0 means every rank took the same time, and 2.0 means the slowest rank took twice the typical rank. |
| `phases[].timing_quality` | "degraded" when 100 * skew_bound_ns > wall_ns, else "good" | label | Degraded means the ranks' start skew bound is more than 1% of the window, so the aggregate rates are less certain. |
| `phases[].cache.residency_before_pct` | percent of the first node's archive bytes (and workdir files) resident in its page cache, measured before t0. residency_min_pct and residency_max_pct are the lowest and highest node | percent | Under the default `cache=as-is` nothing is dropped, so a high value means the op's archive reads may have come from the page cache and the op timed mostly creates and writes. |
| `data_pattern` | `seeded:<seed>; distinct<=<total_bytes>` | label | Every extraction writes the same tree bytes again, so at most `total_bytes` of the phase's bytes are distinct. On storage that deduplicates or compresses, throughput_bps can count more bytes than were stored. |

## Workloads it characterizes

- **Job start-up staging.** Jobs that unpack code, a Python environment or a small-file dataset onto shared storage before work starts. The benchmark page names this case.
- **Small-file dataset shards.** (inferred) Training pipelines that expand tar shards of many small samples into a directory tree hit the same create, write, close pattern.
- **Agent and sandbox start.** `agent.session` reuses this extraction as its `untar` start method, so the scenario covers per-agent workspace creation from an archive.
- **Developer and CI workflows.** (inferred) Unpacking source releases or build artifacts in CI is the same metadata-heavy burst. `examples/plans/tar-staging.yaml` pairs it with `workflow.tar` on a 10,000-file tree.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- Defaults: num_files=1000, total_bytes=64 MiB, files_per_dir=1000 (one directory), lognormal sizes, seed=0, events=5, cache=as-is, durability=close.
- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so 256 ranks.
- num_files, total_bytes and events scale per rank: every rank extracts the whole tree `events` times.
- Archive size computed from the USTAR layout of the seed-0 tree: 512-byte header per entry, data padded to 512, two end blocks, padded to a 10240-byte record.
- Path lookups per file, for a `--target` d components deep: the `data` filter's two `os.path.realpath` calls lstat the d+4 components of the extract directory and the d+6 components of the file's path, then tarfile stats the parent before the create.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 nodes * 8 | **256** |
| Timed ops (extractions) | 256 * 5 | **1,280** |
| Files created in the window | 1,280 * 1,000 | **1,280,000, plus 1,280,000 chmod and 1,280,000 utimensat calls** |
| Directories created in the window | 1,280 * (extract<i> + d0000) | **2,560** |
| Directory utimensat calls in the window | 1,280 * 1 (only d0000) | **1,280** |
| Payload bytes written | 1,280 * 67,108,864 B | **85,899,345,920 B (80 GiB)** |
| Archive size per rank | USTAR arithmetic over the seed-0 sizes | **67,880,960 B** |
| Archive bytes read in the window | 1,280 * 67,880,960 B | **86,887,628,800 B (about 86.9 GB), which may come mostly from each node's page cache under as-is** |
| Setup archive writes (untimed) | 256 * 67,880,960 B (cold: 5x) | **17,377,525,760 B (about 17.4 GB), under cold 86,887,628,800 B** |
| Open fds per rank under durability=none | 1,000 * 5 | **5,000** |
| Path lookups in the window | target 6 components deep: (6+4) + (6+6) lstat + 1 stat = 23 per file, 23 * 1,000 per op, * 1,280 ops | **about 23,000 per op, about 29.4 million in the window** |
| Latency percentiles available | 1,280 ops >= 1,000 | **p50, p90, p99, p999 all non-null** |

Everything here is arithmetic, not a measurement. What scales with node count: total files created, payload bytes and concurrent extractions (weak scaling). What contends: the storage's metadata service and write path, since 256 ranks each create files in their own private directory tree (rank<r>/extract<i>/d0000). No two ranks share a directory in the window. The archive read may come mostly from each node's page cache under as-is. An aggregate throughput_bps of X GB/s means about X/32 GB/s per node and X/256 per rank of payload, and ops_per_s of Y means Y/256 extractions per second per rank. p50 is the time one rank needs to unpack 1,000 files while 255 others do the same. num_files / p50 is a floor on the rate at which one rank's files were created. The op also holds archive opens and reads, header parsing, the filter's lookups, chmod and utime, so the time spent creating files is less than p50.
