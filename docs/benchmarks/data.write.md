# data.write: Many clients write whole files at once

Every rank creates and writes its own whole files of a seeded payload, ends each with fsync then close by default, and PRISM times each file write and reads every file back afterward.

The [benchmark page](../../src/prism_bench/scenarios/docs/data.write.md) is the reference for running this benchmark.

## What it measures

Aggregate write bandwidth and per-file write latency when many ranks at once create (or truncate) whole files, write them sequentially in `block_size` calls, and make each durable with fsync then close. Each `file_size` is its own measured phase `write-<bytes>`.

**One op:** one whole-file write: open, all write(2) calls of the file, then the durability action (default fsync then close)

- The op is `open_for(path, mode, io_mode)` then `_write_blocks` then `apply_durability`, all inside one `rec.op(size)` span. Under durability=none the fd goes to `ctx.defer_close` after the span.
- Mode `w` opens O_WRONLY|O_CREAT|O_TRUNC, `rewrite` (truncate=false) opens O_WRONLY|O_CREAT. Both add O_CLOEXEC, and io_mode=direct adds O_DIRECT.
- Each block is one slice of a page-aligned seeded pool. Byte k of file g is pool byte `(g*4096 + k) mod P`, P = 64 MiB by default, so bytes do not depend on `block_size` or rank count.
- The phase list is one MEASURED phase per `file_size`, cache policy `as-is` (no drop before a write phase), `files_per_rank` iterations, stonewall `duration_s`.
- Rank r writes the files of global index g = r * files_per_rank + i, for i from 0 to files_per_rank - 1, named f<g>-s<file_size>.bin. Under layout=per_rank (default) file g sits in d<g // dir_files>/, and dir_files defaults to files_per_rank, so each rank writes into its own directory d<r>/ under one dataset root that every rank shares.
- write_full calls os.write with at most WRITE_CHUNK (1 GiB) per call and loops on a short write, so with block_size=1 MiB a 64 MiB file takes 64 write calls of 1 MiB unless one returns short. The op's bytes are the sum of the write return values, set by op.set_bytes(moved).
- Setup creates the dataset root on every rank, and every rank but the first gets EEXIST, which it ignores. Each rank then creates its own d<k>/ directories the same way. No rank waits for another to create a directory: all but the first get EEXIST and go on.
- The dataset root <target>/prism-data-<run_id> is on the --target mount, the storage under test. Across nodes the benchmark page asks for a target that every node mounts, so all ranks share one root. A node-local target also runs. Each node then has its own root, and the manifest is not written.
- Each rank is one PRISM process that makes its own system calls from Python with os.open, os.write, os.fsync, and os.close. data.write starts no thread, fork, or child process and has no GPU or torch code.
- Verify opens each file the rank wrote with O_RDONLY, buffered, reads it with readv into a 1 MiB buffer until end of file, and compares its blake2b digest with the digest computed from the pool. The rank verifies only its own files, on the node that wrote them, so under io_mode=buffered the pages the writes left in that node's page cache can serve the reads.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Many clients write whole files at once](figures/map/data.write.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Many clients write whole files at once](figures/story/data.write.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Many clients write whole files at once](figures/seq/data.write.svg)

## Runs on

**CPU.** Pure CPU and POSIX syscalls from Python. `requires` is empty, so no torch, GPU, fio, git, conda or root is needed. There is no GPU code path.

- `requires` is an empty frozenset. `prism describe data.write` prints JSON with `"requires": []`.
- io_mode=direct needs `block_size` and every `file_size` to be multiples of 4096 (validation, exit 2) and a target that accepts O_DIRECT: setup runs `probe_direct`, which fails with `direct_io_unsupported` (exit 3) on tmpfs or EINVAL.
- durability=none keeps every file of a phase open, so setup raises the soft RLIMIT_NOFILE to files_per_rank + held fds + 64, or fails with `validation` (exit 2) when the hard limit is lower.
- Memory: each rank holds one aligned pool of P + `block_size` bytes (65 MiB at defaults).
- Free space on the target for files_per_rank x file_size x ranks per size. Files of every size stay until teardown.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Record io_mode/durability/seed. Reserve fds under durability=none. With `dataset_dir`, check that the root, after symlinks resolve, is on the target mount, before creating anything there, or fail with exit 2 and `context_conflict`. Create the dataset root with mkdir (EEXIST ignored). Check and set aside an existing manifest. Create this rank's `d<k>` directories with mkdir. Build the seeded pool. Probe O_DIRECT when io_mode=direct. |  |
| 2 | `prepare (untimed, per phase)` | untimed | Cache policy is `as-is`: no drop and no warm-up. data.write names no phase files, so the node's measuring rank walks the run's workdir and stats its regular files for a residency reading. The dataset root `<target>/prism-data-<run_id>` is not under the workdir, so the data files are not in that reading. On multi-rank nodes this includes a gather to rank 0. Barriers before and after. |  |
| 3 | `write-<file_size> (measured, one per size)` (op: one whole-file write) | timed | Phase window: `t0 = clock.now_ns()` just before `run_phase`, and `t1`, the `clock.now_ns()` that `_timed_phase` reads just after `run_phase` returns and passes to `rec.finish`. Each op span: open, every write(2) of the file (the pool slicing that yields each block runs inside the span, because `_write_blocks` consumes the `pool.blocks` generator inside `rec.op`), then fsync and close (durability=fsync), close only (close), or nothing (none). Between ops, inside the window but outside every op span: the `op_range` stonewall clock read, the `_file` path formatting, the `_opened` update, the context-manager entry and exit, and `ctx.defer_close` under none. | Under durability=none the fds are closed by `drain_deferred` after t1, untimed. /proc/stat and counter reads, the closing barrier and client counter deltas are outside the window. |
| 4 | `stonewall (inside the measured phase)` | timed | Before each op after the first, `op_range` stops the rank once `duration_s` (300 s) has passed since its own first clock read in the phase. A rank never rewrites a file, so it also stops after `files_per_rank` ops. |  |
| 5 | `verify (untimed, after the last phase)` | untimed | Each rank re-opens every file it wrote, buffered, reads it in 1 MiB chunks and compares the blake2b digest with the digest computed from the pool. A mismatch is `verify_mismatch` (exit 4). An open or read error leaves its file unchecked, a close that fails after a read leaves it checked, and each counts as a storage error that, without a mismatch, gives `scenario_error` (exit 4). Then, if the dataset stays and this rank wrote all `files_per_rank` files of every size, the rank leaves its marker `.<run_id>.rank<r>` (ranks >= 1), and rank 0, if it too wrote all, queues the manifest write. The queued call writes the manifest only if rank 0's root holds every other rank's marker. |  |
| 6 | `teardown (untimed)` | untimed | Unless keep=true or dataset_dir, each rank unlinks its own files by name (no listing) and rmdirs its directories and the root, each only if empty. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `throughput_bps` | sum over ranks of bytes moved / wall_ns * 1e9, wall_ns = max over ranks of (t1 - t0) | bytes/s | Aggregate write bandwidth of the whole phase, higher is better. It includes PRISM's own work between ops and, under the default stonewall with fast storage, a phase that is effectively fixed work. |
| `throughput_bps_lower` | bytes * 1e9 / (wall_ns + skew_bound_ns) | bytes/s | A safe lower bound on throughput_bps that allows for the ranks' start skew. |
| `throughput_steady_bps` | lower median of the per-second byte sums B_k over full seconds k >= ceil(wall_ns / 10 s), where B_k is the sum over ranks of each op's bytes credited pro rata to the 100 ms intervals its span (open through the durability action) overlaps, summed per second. Null when the phase is shorter than 2 s or when skew_bound_ns is above 10 ms (1 percent of a second). | bytes/s | Rate after the first tenth of the phase. Because each whole-file op's bytes are spread evenly over its span, a burst into a client write cache inside one op (fast writes, then a long fsync) is averaged away, not seen. At the defaults (4 files per rank) the per-second series is a few flat segments per rank. Null for a phase shorter than 2 s, and also null in any multi-node run whose skew_bound_ns exceeds 10 ms. |
| `throughput_peak_1s_bps` | max of the per-second byte sums over full seconds, each op's bytes prorated over its span. Null below 1 s or when skew_bound_ns > 10 ms. | bytes/s | Best full second. A steady rate far below it says the rate fell during the phase. It shares the per-op proration of throughput_steady_bps. |
| `ops_per_s` | sum of ops / wall_ns * 1e9 | files/s (shown as IOPS in the report phase table) | Files written per second, not blocks. The summary judges a data phase by ops_per_s when its mean op moves under 64 KiB, else by throughput_bps. |
| `latency.p50_ns / p99_ns / p999_ns` | nearest-rank percentile of all ranks' op spans pooled (exact up to 1,000,000 samples, log histogram above) | ns | Time to open, write and commit one file. A p99 of X is the nearest-rank 99th percentile: at least 99% of files took X or less. p90 needs 10 samples, p99 100, p999 1000, else null. |
| `straggler_ratio` | max over ranks of (rank duration t1 - t0 / lower median duration of the working ranks), unless some rank worked to the stonewall, then max over ranks of (lower median op count of working ranks / rank's op count) | ratio | 1.0 means even. At the defaults every rank writes its 4 files long before 300 s, so it is the duration ratio and shows a slow rank. While a rank ran until the stonewall it compares op counts. Read per_rank[].ops then. |
| `exhausted_ranks` | count of ranks with work whose ops ended less than stonewall_ns after their t0. data.write marks no ops end, so the rank's t1 counts | ranks | 0 < value < world_size: some ranks ran out of files and the phase ran below full load, so a plan criterion is inconclusive. = world_size: fixed work. |
| `repeat aggregation (plans)` | criterion `aggregate` of min, lower median, or max over the job's repeats | same as the metric | A plan judges one value per job across repeats, such as the median throughput_steady_bps. |
| `data_pattern` | `seeded:<seed>; distinct<=<P>`, P = pool bytes (67108864 at defaults) | text | Every file is cut from one P-byte pool, so at most P of the phase's bytes are distinct. On storage that deduplicates or compresses, throughput_bps can count far more bytes than the storage stored. |

## Workloads it characterizes

- **Dataset and shard preparation (inferred).** Many workers each writing whole preprocessed shard files into their own directories. The benchmark page names datasets and preprocessed shards.
- **File-per-rank checkpoint save, POSIX level (inferred).** Each rank writes large files sequentially and fsyncs them. It lacks a framework's serialization, so checkpoint.torch_save and checkpoint.dcp_save cover that path.
- **Log and output file writes (inferred).** Small file_size values (under 64 KiB, such as 4 KiB) with many files per rank make the op a create-write-fsync, judged by files/s.
- **Write-bandwidth qualification.** `examples/plans/direct-write-bw.yaml` judges throughput_steady_bps of a direct-IO, fixed-work data.write at 64 ranks.
- **Seeding a dataset for data.read (inferred).** With keep=true or dataset_dir the files stay with a manifest that data.read checks.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks, the `launch.ranks_per_node` of the shipped Slurm site profile.
- Defaults: file_size [64 MiB], files_per_rank 4, block_size 1 MiB, buffered, fsync, truncate true, per_rank layout, duration_s 300, pool 64 MiB.
- Every rank finishes its 4 files before 300 s, so all ranks are exhausted and the phase counts as fixed work. This holds when aggregate throughput is above the 'every rank counted as exhausted' row below.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 x 8 | **256** |
| files written (one phase) | 256 ranks x 4 | **1,024 files, global indices 0..1023** |
| bytes written | 1,024 x 64 MiB | **64 GiB (68,719,476,736 B), 2 GiB per node, 256 MiB per rank** |
| syscalls in timed spans | 1,024 x (1 open + 64 write + 1 fsync + 1 close) | **1,024 opens, 65,536 write calls (more only if a write returns short), 1,024 fsyncs, 1,024 closes** |
| directories | per_rank, dir_files = files_per_rank = 4 | **1 root shared by all 256 ranks + 256 private d<r>/ (d0..d255)** |
| distinct payload | all files cut from one P-byte pool | **at most 64 MiB distinct out of 64 GiB written** |
| client memory for pools | 8 x (64 MiB + 1 MiB) | **520 MiB per node** |
| latency samples | 1,024 ops pooled | **p50, p90, p99 and p999 all defined (p999 needs 1,000)** |
| every rank counted as exhausted when | 64 GiB / 300 s = 68,719,476,736 B / 300 s, per rank 268,435,456 B / 300 s | **aggregate above about 0.23 GB/s (about 0.9 MB/s per rank)** |
| every rank writes all 4 files when | the stonewall is checked only before ops 1 to 3, so only the first 3 files must end within 300 s: 3 x 64 MiB = 201,326,592 B / 300 s = 0.671 MB/s per rank, x 256 | **aggregate above about 0.17 GB/s (a rank whose 4th file ends after 300 s wrote every file but is not counted as exhausted)** |
| steady and peak rates defined when | wall >= 2 s (steady) and >= 1 s (peak), and skew_bound_ns <= 10 ms. Wall is about 64 GiB / aggregate, so 68,719,476,736 B / 2 s and / 1 s | **steady null above about 34 GB/s aggregate, peak null above about 69 GB/s, and both null at any rate if the 256 ranks' start skew bound exceeds 10 ms** |
| untimed verify reads | every file once, buffered | **64 GiB total, 2 GiB per node** |

What scales with nodes: files, bytes, opens, fsyncs, and directory creates all grow linearly (32x one node). Per-rank work stays at 256 MiB. What contends: the data path and the storage's write bandwidth, fsync commit handling, and, at 256 ranks, creates of 256 subdirectories in one shared root. An aggregate of X GB/s means about X/32 GB/s per node and X/256 per rank. Because the default phase is about 64 GiB of fixed work, a fast target may finish in under 2 s, leaving throughput_steady_bps null. Raise files_per_rank or file_size for a time-bound phase. Across 32 hosts the start skew bound must also stay at or below 10 ms, or both per-second rates are null however long the phase runs. Under buffered IO with fsync the timing includes the flush to storage, but verify can read from the client cache. None of these values is a measurement.
