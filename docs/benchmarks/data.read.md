# data.read: Many clients read whole files at once

Every rank opens, reads to the end, and closes whole files of a seeded dataset, by default its share of one shuffled order of all files, and the run checks the bytes against the seeded payload afterwards.

The [benchmark page](../../src/prism_bench/scenarios/docs/data.read.md) is the reference for running this benchmark.

## What it measures

Read bandwidth, files per second, and per-file read latency when many ranks read whole files concurrently, in the order a shuffling data loader would use. Each file size in `file_size` is its own measured phase `read-<bytes>`. An optional `list` phase first times a stat walk of the dataset, as a loader builds its file index.

**One op:** one whole-file read (in phase `list`: one stat of an entry of the dataset root's walk)

- One op is `os.open(path, O_RDONLY|O_CLOEXEC[|O_DIRECT])`, then `read_full` calls into one `block_size` buffer until a call returns less than a full buffer, then `os.close`. `read_full` loops `os.readv` until the buffer is full or a readv returns 0, so a file costs ceil(size / block_size) + 1 readv calls when every readv fills what it asks for. A 64 MiB file at the 1 MiB default is 1 open, 65 readv (64 full plus one that returns 0), and 1 close. A 4 MiB file is likewise 1 open, 5 readv (4 full plus one that returns 0), and 1 close.
- An op whose read moves other than its planned bytes, `<size>` for a whole-file read, raises inside the span, so the op does not count. `close_fault` keeps a failed close, and `_end_read` raises `IoError` inside the span when only the close failed. After the span, `run_phase` records that read as wrong data with the phase's check, and the rank reads no more files in that phase, so the run fails with `verify_mismatch` (exit 4) at verify. A close that failed after such a read fails the run at once, with the wrong data first and the close as an `io_error` note.
- `api=fsspec` replaces the syscalls with `fs.open(path, "rb")` and `readinto` of fsspec's local filesystem. It needs the fsspec extra and `io_mode=buffered`.
- Params that change what is measured: `file_size` (default 64 MiB, one phase per size), `files_per_rank` (4), `block_size` (1 MiB, bytes per readv buffer), `io_mode` (`buffered` or `direct`), `cache` (`cold` default, `warm`, `as-is`), `assign` (`global` default, `peer`, `all`), `read_peer` and `order` (peer only), `hot` (all ranks read file 0, needs `layout=shared`), `api` (`posix` or `fsspec`), `list` (adds the stat-walk phase), `read_fraction`, `access`, and `range_bytes` (part-file reads, below), `duration_s` (300 s stonewall, or null for fixed work).
- Params that change setup, verify, or naming but not the timed op: `pool_bytes` (the 64 MiB pool the payload is cut from), `keep`/`dataset_dir` (the dataset stays), `durability` (only whether setup syncs what it wrote), `verify` (`sample` of 1,024 files per size, or `full`). `seed` sets the payload and also the shuffle, so it picks which files each rank reads and in what order. `layout`/`dir_files` set the directory layout `d<index // dir_files>`, which is the path each timed open resolves. `node_sweep=k` runs each measured phase once for each group of k consecutive nodes while the other nodes sit it out, so each sub-phase measures only k nodes' ranks.
- Per-rank layout: rank r owns global indices `r*files_per_rank` to `(r+1)*files_per_rank - 1` of each size and writes only those in setup. Under `global`, `random.Random(seed)` shuffles all `world_size*files_per_rank` indices identically on every rank and rank r reads positions r, r+world_size, .... Under `peer` rank r reads rank `(r+read_peer) % world_size`'s files. Under `all` every rank reads every file in `random.Random(seed+r)` order. Files are shared across ranks under `global` and `all`, private under `peer` with `read_peer=0`.
- Passes: under `duration_s` a rank rereads its list in the same order until the stonewall or `max(len(reads), 1,000,000)` ops, except under `cache=cold` with `io_mode=buffered`, where it reads each file once because a second pass would come from the page cache.
- Barriers: setup is one agreed step across ranks. Before each phase the runner prepares the cache, then a barrier, then a collective agreement, then each rank reads its own clock as t0 and runs the phase with no per-op synchronization (`synchronized=False`). A barrier follows the window. With `hot=true` each read phase sets `aligned_start`, so after the agreement every rank also waits for one instant of rank 0's clock before t0.
- Promises and checks: verify rereads files untimed and compares blake2b digests with the seeded payload. A mismatch, or a timed read that moved other than its planned bytes, the file's or, in a part-file read, its ranges', fails with `verify_mismatch` (exit 4), a storage error during verify with `scenario_error` (exit 4). Other failures: manifest or mount mismatch `context_conflict` (exit 2), cache not cold `cache_not_cold` (exit 3), O_DIRECT rejected `direct_io_unsupported` (exit 3), a close that fails after a timed read of its planned bytes, `io_error` (exit 4). It judges no POSIX coherence property beyond read-after-write content of files written in setup.
- Every file is cut from one seeded pool of `pool_bytes` (64 MiB by default): byte k of file i is byte `(i * 4096 + k) % period` of the pool. So at the defaults each 64 MiB file holds the whole pool, shifted by 4 KiB per file, and the whole dataset holds at most 64 MiB of distinct bytes however many files it has. The record's `data_pattern` says so as `seeded:0; distinct<=67108864` (scenario_version 8).
- With `read_fraction` below 1 or `access=random`, an op reads part of each file. Setup cuts each file into ranges of `range_bytes` bytes (default `block_size`), the last one shorter when they do not divide the file, and plans `ceil(read_fraction * ranges)` of them: the first ones under `access=sequential`, the default, and the ones `random.Random(f"{seed}:{size}:{index}").sample` picks under `access=random`. The op opens the file, seeks to each range, reads it in calls of at most `block_size`, and closes the file. Its bytes are the planned ranges' bytes, and the record's `workload.phase_op_unit` names the op of each `read-<bytes>` phase. A read that moves other than those bytes is wrong data, `verify_mismatch` (exit 4). Verify still checks whole files. These modes need `api=posix`, and `range_bytes` needs one of them.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Many clients read whole files at once](figures/map/data.read.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Many clients read whole files at once](figures/story/data.read.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Many clients read whole files at once](figures/seq/data.read.svg)

## Runs on

**CPU.** CPU only. The scenario declares no requirements and has no GPU, torch, or accelerator code path. Ops are plain `os` syscalls (or fsspec) from Python on each rank.

- `requires` is an empty set: no torch, GPU, fio, git, conda, or root.
- `io_mode=direct` needs sizes that are multiples of 4096 (validated) and a target that accepts O_DIRECT, probed in setup by writing and reading one aligned block.
- `api=fsspec` needs the optional fsspec package, else `missing_dependency` (exit 3).
- `cache=cold` (the default) needs a filesystem whose pages `posix_fadvise(DONTNEED)` can evict to at most 1 percent residency on every node. tmpfs fails with `cache_not_cold` (exit 3). When the site's `cache_drop` hook is set, as it is in the shipped Slurm site profile with `sudo -n ... drop_caches`, one rank per node runs it before the fadvise pass. If it cannot start, exits nonzero (for example without passwordless sudo), or runs too long, the run also fails with `cache_not_cold` (exit 3).
- `global` and `all` need one dataset root visible to every rank (a shared mount). Node-local targets need `assign=peer` with `read_peer=0`.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. With `dataset_dir`, each rank first checks that the dataset root, after symlinks resolve, is on the target's mount, before it creates anything there. Each rank then creates the root and checks the manifest `prism-dataset.json`. It calls `lstat` on each of its own files that the manifest does not count and fails with `context_conflict` (exit 2) when one exists, before it writes any. It writes each missing one, buffered, to a temp name and links it to its name, or without hard links creates it with `O_EXCL`. After linking a file, the rank calls `lstat` on its name and records its device and inode numbers, then unlinks the temp name. It reads the numbers of a file it creates with `O_EXCL` from the file's descriptor, before the first write. It ends with one `syncfs` per filesystem under `durability=fsync` or `cache=cold`. It probes O_DIRECT when asked and registers each phase's read list for cache preparation. |  |
| 2 | `prepare (before each phase)` | untimed | Untimed. A node-level step. The ranks of a node pool the read lists they named with `ctx.cache_files` and split the union into contiguous shares. The node's lowest preparing rank runs the site's `cache_drop` hook first when the policy is `cold` and the site has one. For `cold` each rank runs one `syncfs` per filesystem of its share, then `posix_fadvise(DONTNEED)` on each file, re-advising with backoff while residency is above 1 percent. A rank starts no retry 30 s or more after its first fadvise pass ended. `warm` reads each file once. `as-is` only stats. The node's lowest rank then measures residency (mincore) over the union plus the regular files of its workdir. Above 1 percent on any node under `cold` fails with `cache_not_cold`. The record keeps the first node's measurement as `cache.residency_before_pct`, and the lowest and highest over every node as `residency_min_pct` and `residency_max_pct`. Barriers on both sides. |  |
| 3 | `list (only with list=true)` (op: one stat of an entry of the dataset root's walk (manifest and dot-names skipped)) | timed | Per op: one `os.stat` of the next non-directory entry of an `os.scandir` walk of the dataset root, plus the `next()` of the walk, which reads any directories reached before the following entry. The first op also holds the directory reads that find the first entry. Cache is left as is. | Inside the window but outside every op span: the `_root` call, creating the `_listed` generator (which runs no scandir until the first `next`), `ctx.defer_call(walk.close)`, op_range's clock reads under a stonewall (one to set the deadline before op 0, then one before each later op), the `if path is None: break` check, and the context-manager entry and exit of `rec.op`. Outside the window: `walk.close`, which runs as a deferred call after t1. Window t0/t1 are the rank's clock reads around `run_phase`. |
| 4 | `read-<bytes> (one per file_size)` | timed | Per op, between two `time.perf_counter_ns` reads in `rec.op`: the open (flag selection included), every readv of the file (and under part-file reads one `lseek` per range), the close by `close_fault`, which returns a failed close instead of raising, the running byte count, and `_end_read`, which raises when the bytes moved differ from what the op reads or the close failed. | Inside the window but outside every op span: under a stonewall, op_range's clock read that sets the deadline before op 0 and its clock read before each later op (with `duration_s=null` it reads no clock), the `reads[k % len(reads)]` lookup, the context-manager entry and exit of `rec.op`, and `self._done[size] = k + 1`. These count in throughput_bps and ops_per_s but not in latency. The window runs from `t0 = clock.now_ns()` just before `run_phase` to `clock.now_ns()`, read by `_timed_phase` just after `run_phase` returns and passed to `rec.finish`. Outside the window: cache preparation, the /proc/stat and counter reads, deferred calls, and the digest check, which runs in verify. |
| 5 | `verify` | untimed | Untimed. Each rank rereads, buffered in 1 MiB chunks, a `random.Random(seed).sample` of 1,024 of the distinct files it read per size (or all when fewer, or all with `verify=full`) and compares blake2b digests with the payload computed from the pool. When the dataset stays and setup changed its counts, rank 0 then writes the manifest, if its root holds every other rank's marker. |  |
| 6 | `teardown` | untimed | Untimed. When the dataset stays (`keep` or `dataset_dir`) and setup changed its manifest, each rank deletes its marker, which only ranks other than 0 made. In a dataset that stays, teardown keeps the files once every rank's verify has passed. If the run ends sooner, each rank calls `lstat` on each name its setup published in this pass. It unlinks the name if the device and inode numbers still match the file it published. Unless `keep` or `dataset_dir`, each rank unlinks by name each file its setup published, then tries to remove each directory of its own files and the root, each only if empty, without listing them, so the last rank there removes the root. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `throughput_bps` | sum of every rank's op bytes / wall_ns * 1e9, where wall_ns is the longest single rank window (t1 - t0) | bytes/s | Aggregate read bandwidth of the job. Higher is better. It includes PRISM's per-op loop work, and an op that fails adds no bytes. `throughput_bps_lower` divides by wall_ns + skew_bound_ns instead. |
| `dashboard headline` | `throughput_bps` read at file_size 64 MiB, io_mode direct, read_fraction 1.0, and access sequential, so whole-file reads, higher is better. The card's lead chart is throughput_bps by file_size, faceted by io_mode | bytes/s | The graphs page judges this benchmark by direct-IO bandwidth at 64 MiB files. It leaves out a files/s chart on purpose and makes no cold-storage claim. |
| `ops_per_s` | sum of ops / wall_ns * 1e9 | files/s (entries/s in phase list) | Whole files read per second over all ranks. The summary judges a data phase by ops_per_s when its mean op is under 64 KiB, else by throughput_bps. |
| `latency.p50_ns / p99_ns` | nearest-rank quantile of every rank's per-op latencies pooled. Exact up to 1,000,000 samples, log histogram above. p50 needs 2 samples, p99 100 | ns per whole file | Time to open, read, and close one file. A p99 of X is the nearest-rank 99th percentile: at least 99% of file reads took X or less. It scales with file_size, so compare it only at equal sizes. |
| `throughput_peak_1s_bps` | max over full one-second buckets of bytes, where each op's bytes are spread over the 100 ms intervals its span overlaps, in proportion to the overlap, then summed per second over ranks | bytes/s | Best second. A whole-file op's bytes are smoothed over its span, so bursts inside one file do not show. None when the phase is under 1 s or the skew bound is over 10 ms (1 percent of a second). |
| `throughput_steady_bps` | lower median of the same per-second buckets for full seconds k >= ceil(wall_ns / 10 s) | bytes/s | Rate with the first tenth (at least 1 s) skipped. None for a phase under 2 s or a skew bound over 10 ms. A value far below the peak can come from a tail where only slow ranks were still reading. |
| `straggler_ratio` | when every rank stopped before the stonewall, as at the defaults, or with no stonewall: max(rank duration) / lower median duration. While a rank ran until the stonewall: lower median op count / fewest op count | ratio (1.0 = even) | Higher means one rank lagged. 1.0 is even. At the defaults each rank reads its files once and stops long before the 300 s stonewall, so it compares the ranks' durations. |
| `exhausted_ranks` | count of ranks with work whose ops ended before stonewall_ns after their t0 | ranks | 0 means every rank read until the stonewall. Between 0 and world_size marks the phase `work exhausted` and a plan criterion inconclusive. Equal to world_size means the phase is treated as fixed work. |
| `cache.residency_before_pct` | on each node, the lowest preparing rank measures, after preparation, the percent of bytes resident in the page cache (mincore, exact up to 4,096 files, sampled above) over the union of the read lists its node's ranks named plus the regular files under its workdir. Every node's value is held to the policy (above 1 percent under `cold` fails with `cache_not_cold`). `cache.residency_before_pct` is the first node's value, and `residency_min_pct` and `residency_max_pct` are the lowest and highest over every node that ran the phase | percent | Must be at most 1 for `cold`. It is measured before the phase only, not during it. Read `residency_max_pct` for the worst node. |
| `onset_latency / herd_ratio` | summary of each rank's first-op latency. herd_ratio = onset p50 / pooled p50 of every op latency (the onset p50 needs 2 ranks) | ns / ratio | With hot=true, how much slower each rank's first read of the shared file was than the typical read. Under buffered IO with files_per_rank above 1 the later reads come from the page cache, so the ratio then compares a storage read with cache hits, not a herd. The benchmark page advises io_mode=direct or files_per_rank=1. |
| `repeats` | a plan criterion aggregates one metric per repeat with min, median, or max | as the metric | Each repeat is its own record. Nothing is averaged inside the scenario. |

## Workloads it characterizes

- **Training data loading (shuffled epoch reads).** `assign=global` reproduces `DistributedSampler`: one seeded permutation, rank r takes every world_size-th index, so each rank reads files written from across the dataset, mostly by other nodes.
- **Dataset index build at job start.** `list=true` times each rank stat-walking the whole dataset before reading, as a loader that lists its files does.
- **Many ranks loading one shared file (inferred).** `hot=true` makes every rank read file 0, a herd on one file, as when every rank opens the same config, vocabulary, or shard index (inferred, since the code only names it a herd).
- **Per-node local or own-shard reads.** `assign=peer` with `read_peer=0` reads a rank's own files. With `read_peer` = ranks per node it reads only another node's files, isolating the cross-client path.
- **Evaluation or preprocessing scans of a fixed file set (inferred).** Fixed work with `duration_s=null` reads every assigned file once, as one pass over a validation set does (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so 256 ranks (assumption). The shipped Slurm site profile also sets the site's `cache_drop` hook, which the cold preparation row counts.
- All defaults: file_size 64 MiB, files_per_rank 4, block_size 1 MiB, cache cold, io_mode buffered, assign global, layout per_rank, duration_s 300, verify sample, list false.
- Cold with buffered IO means one pass per rank, so the 300 s stonewall does not bind unless a rank takes over 300 s.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes x 8 | **256** |
| dataset files (one size) | 256 x 4 | **1,024 files** |
| dataset bytes | 1,024 x 64 MiB | **64 GiB (about 68.7 GB)** |
| distinct bytes in the dataset | every file is cut from the 64 MiB pool (pool_bytes default) | **at most 64 MiB, whatever the file count** |
| directories | per_rank, dir_files = files_per_rank = 4, so 1,024 / 4 | **256 (d0..d255) under one root** |
| bytes per rank / per node per phase | 4 x 64 MiB, x 8 ranks | **256 MiB per rank, 2 GiB per node** |
| timed ops per phase | 256 ranks x 4 files, one pass | **1,024 whole-file reads (enough for a p99, which needs 100)** |
| syscalls in the timed span | 1,024 x (1 open + 65 readv + 1 close) | **1,024 opens, 66,560 readv, 1,024 closes** |
| reads of files another node wrote | a node owns 32 of 1,024 files, so 1 - 32/1,024 | **about 31/32 of reads (expected value)** |
| untimed setup writes | every rank writes its 4 files, then syncfs | **64 GiB written, 256 syncfs calls** |
| untimed cold preparation per node | the site's `cache_drop` hook once per node, then 8 ranks split the 8 x 4 = 32 distinct files they read under global | **32 hook runs in the job (`drop_method` hook). 4 files per rank: 1 syncfs and 4 fadvise calls each (more while residency stays above 1 percent, but no retry starts 30 s or more after the first fadvise pass ended). Then one residency measurement per node over its 32 files plus the lead rank's workdir files. Each node must be at or below 1 percent and the record keeps node 0's value** |
| untimed verify rereads | min(1,024, 4 distinct files) per rank | **all 1,024 files, 64 GiB, buffered** |
| wall needed for peak and steady rates | peak needs wall >= 1 s, steady >= 2 s: 64 GiB / 1 s and / 2 s | **peak is null above about 68.7 GB/s aggregate, steady null above about 34.4 GB/s, both null at any rate when the skew bound is over 10 ms** |
| with list=true | each rank stats all 1,024 entries | **1,024 stats and 257 directory scans per rank, 262,144 stats over all ranks** |
| with warm, as-is, or direct (rereads) | up to 1,000,000 ops per rank x 256 | **up to 256,000,000 op latencies. Above 1,000,000 pooled samples each rank folds its latencies into log histogram buckets on the phase's intervals before it sends them, so rank 0 holds buckets, not every sample, and latency is a log histogram** |
| direct-IO read set (the dashboard headline config) | io_mode=direct, duration_s 300: each rank rereads its same 4 files, 256 x 4 x 64 MiB | **64 GiB read again and again until the stonewall or 1,000,000 ops per rank** |

An aggregate throughput_bps of X GB/s means about X/32 GB/s per node and X/256 per rank, almost all of it read from files another node wrote. Files, bytes, ops, and directories all grow linearly with ranks, while each rank's share stays 256 MiB. What contends: the storage back end's read bandwidth and its open/close metadata path for 256 concurrent readers, and each node's network link carrying 2 GiB. Nothing between ranks inside the window. At defaults exhausted_ranks equals 256, so the phase counts as fixed work and straggler_ratio compares the ranks' durations. These figures are arithmetic from the defaults, not measurements.
