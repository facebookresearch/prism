# workflow.tar: Every rank packs one shared tree into its own archives

Rank 0 builds one seeded tree of many small files. Every rank then writes `events` USTAR archives of that whole tree into its own directory, and PRISM times each archive from create to close and reads every archive back afterward.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.tar.md) is the reference for running this benchmark.

## What it measures

Time to pack a whole tree of many small files into one archive on the target, with many ranks reading the same source tree at once and each writing its own archive. It mixes per-file metadata cost (listdir, lstat, open, close of every source file) with a large sequential write of the archive. Under `compression=gz` the op is dominated by CPU compression instead.

**One op:** one archive of the whole tree: create the archive file, write a header per directory and file, copy every file's bytes into it, write the end blocks, then the durability action

- The op span is `open_for(path, "w", BUFFERED)` (O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC), `write_archive(root, fd, gz)`, then `apply_durability(fd, durability)`, all inside one `rec.op(0)`. `set_bytes(written)` sets the op's bytes.
- The op's bytes are archive bytes written (headers, data, padding, end blocks), not source bytes read. The source reads are not counted, which plan evaluation relies on by treating the scenario as write-only.
- The plain path writes each member header with `write_full` (one 512-byte write), copies file data with an `os.sendfile` loop from a source fd opened read-only, so the data never passes through a user buffer, pads to 512 bytes, then writes two zero blocks and pads to a 10240-byte record.
- Members come from a sorted recursive `os.listdir` with one `os.lstat` per entry. Each has uid and gid 0, empty user and group names, mtime 0, and mode 0755 for directories or 0644 for files, so the archive is byte-identical for the same params, which `test_tar_byte_identical_per_seed` checks.
- The gz path pipes `tarfile.TarFile.addfile` through `gzip.GzipFile` (Python default level 9, empty name, mtime 0) into a buffered writer that counts compressed bytes written. It opens each source file read-only with `open_for`, reads it through a Python file object over that fd (`os.fdopen(..., closefd=False)`), not sendfile, and closes the fd with `close_named`.
- The rank writes the archive in its own Python process. It does not run the `tar` program and starts no child process or thread for the op: the plain path builds the headers by hand and copies data with `sendfile`, because `TarFile.add` was slower.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Every rank packs one shared tree into its own archives](figures/map/workflow.tar.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Every rank packs one shared tree into its own archives](figures/story/workflow.tar.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Every rank packs one shared tree into its own archives](figures/seq/workflow.tar.svg)

## Runs on

**CPU.** CPU only. Each rank is one PRISM process that makes every system call itself. The scenario declares no requirements and has no GPU, torch, or external-tool code path: it does not run the `tar` program, and it uses only Python's os, tarfile, and gzip modules. Under `compression=gz` the op is single-threaded CPU work in zlib.

- `requires` is an empty frozenset: no torch, GPU, fio, git, conda, root, or direct_io.
- All I/O is buffered (`IoMode.BUFFERED`). There is no O_DIRECT option, and the run records io_mode buffered.
- `cache=cold` needs residency of at most 1 percent after the node's drop: the site's `cache_drop` hook when one is configured, followed in every case by syncfs and a POSIX_FADV_DONTNEED pass, retried while residency stays above 1 percent (no retry starts 30 s or more after the first pass ended). A residency above 1 percent, or one that cannot be measured, fails with exit 3 `cache_not_cold`. The drop evicts the client page cache only. A server cache can still hold the files.
- Plain archives use `os.sendfile` from a source file to the archive fd.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Rank 0 builds the shared tree at `<target>/prism-workflow/<run_id>/src` (or reuses `source_dir`) with `num_files` files cut from a seeded stream, each written buffered and closed (fsynced first under `cold`), and writes `src.manifest.json` with each blake2b. It then checks the tree against the manifest once and, under `cold`, copies the tree `events-1` times to `events/src<i>`, fsyncing each file. All ranks meet at one barrier. Then each rank makes `rank<r>/`, loads the manifest, walks the tree to check that it holds exactly the manifest's files, and names the tree files (and the copies) for cache preparation. The walk stops setup with the error of a directory it cannot list instead of skipping it. | Everything here is outside timing. The runner records only the stage duration `setup_ns`. |
| 2 | `cache prepare` | untimed | The runner brings every tree file that `ctx.cache_files("tar", ...)` names (the tree and, under `cold`, its copies) to the `cache` policy. The ranks of each node split the node's union of those files into one share each. `as-is` (the default) drops nothing: each rank stats its share, and the node's lowest rank measures residency with mincore over the node's files and the files under its workdir. `cold` runs the site's `cache_drop` hook once per node when the site has one, then every rank runs syncfs and a POSIX_FADV_DONTNEED pass over its share, and the lowest rank measures and requires at most 1 percent. `warm` reads every file. A barrier and an agreement follow, then `t0`. | Untimed, between barriers, before `t0`. |
| 3 | `tar` | timed | Per op: create `rank<r>/archive-<i>.tar[.gz]` (O_WRONLY\|O_CREAT\|O_TRUNC\|O_CLOEXEC), then walk the tree in sorted depth-first order, one member at a time: lstat the member and write its 512-byte header. For a regular file, open it read-only, sendfile (or gzip) its data into the archive, close it, and write the zero pad to 512 bytes. A directory's header comes before its listing. After the last member, write the end blocks and the record pad, then close (default), fsync then close, or nothing. Op i reads root `i % len(roots)`: the tree itself unless `cold`, where op i reads copy i and op 0 the tree. The phase window runs from `t0` before op 0 to `t1` after the last op on each rank. There is no barrier between ops and no stonewall, so every rank runs all `events` ops. | Under `durability=none` the runner closes each archive fd after `t1`, untimed. Nothing else runs between ops. |
| 4 | `verify` | untimed | Each rank opens each of its `events` archives, reads it with `tarfile.open(mode="r:")`, or `mode="r:gz"` under `compression=gz`, checks that each regular member's name is in the manifest and its blake2b matches, that no manifest file is missing, and reads to the end so gzip's CRC and length trailer are checked. It checks that each member's block padding is zero. All bytes after the members must also be zero. The stream must end at the first 10,240-byte record boundary at or after the two end blocks. A missing archive fails with `verify_mismatch`. Rank 0 also records the size of its first archive as the distinct-bytes bound of `data_pattern` only after that archive passes. | Untimed, recorded only as `verify_ns`. No cache drop happens before it, so the reads may come from the page cache of the node that wrote the archive. |
| 5 | `teardown` | untimed | Unless `keep=true`, each rank removes `rank<r>/`, and rank 0 removes `events/` and a tree it built with its manifest, never `source_dir`. Each rank then tries to remove the run directory and `prism-workflow`, which the last rank finds empty. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns` | nearest-rank median of every op latency (`op_t1 - op_t0`, perf_counter_ns) pooled over all ranks, which needs at least 2 ops, else null | ns | Time to pack the whole tree once. Lower is better. This is the headline the dashboard and answer line lead with. It includes per-file opens and the archive's durability action. |
| `phases[].latency.p90_ns / p99_ns` | nearest-rank p90 / p99 over all ranks' ops, null below 10 / 100 ops in the phase | ns | Tail pack time. A p99 of X means 99 percent of archives took at most X. At the default `events=5`, p99 needs 20 or more ranks. |
| `phases[].throughput_bps` | sum over ranks of archive bytes written * 1e9 / wall_ns, where wall_ns = max over ranks of (t1 - t0) | bytes/s | Aggregate archive write rate. Higher is better. Counts archive bytes (compressed bytes under gz), never the source bytes read. The slowest rank sets wall_ns. |
| `phases[].ops_per_s` | sum of ops over ranks * 1e9 / wall_ns | archives/s | Archives completed per second over the job. Higher is better. |
| `phases[].straggler_ratio` | max over working ranks of (t1 - t0) / lower median of those durations | ratio | 1.0 means all ranks finished together, and 2.0 means the slowest rank took twice the typical rank. |
| `phases[].cache.residency_before_pct, residency_min_pct, residency_max_pct` | Percent of the named tree files' bytes (with the files under the workdir) resident in the page cache before the phase, by mincore, as each node's lowest rank that ran the phase measured it. `residency_before_pct` is the first node's, and `residency_min_pct` and `residency_max_pct` are the lowest and highest over every node. It is exact up to 4,096 files. At the defaults under `as-is` the list is the 1,000 tree files, so it is exact. Under `cold` it is the tree plus 4 copies, 5,000 files, so it is estimated from a sample and `cache.sample_files` gives how many were measured. | percent | Under the default `as-is`, rank 0 built the tree, so its node can read near 100 while the other nodes read near 0, and the pooled latency then mixes reads from memory with reads from storage. A wide gap between min and max says so. Under `cold` every node is held to at most 1. |
| `phases[].timing_quality` | "degraded" when 100 * skew_bound_ns > wall_ns, else "good" | label | Degraded means the ranks' start skew bound is over 1 percent of the phase wall time, so rates are less exact. |

**Caveats**

- At the default `cache=as-is`, rank 0's node can hold the tree it built in its page cache while other nodes read it from storage on first touch, so the pooled latency mixes the two states. `cache.residency_min_pct` and `residency_max_pct` show the spread.
- `cache=cold` drops the cache once per node, and op i of every rank reads the same copy i, so later readers on a node can hit pages that an earlier rank read, and the per-op latencies mix cold and warm reads.

## Workloads it characterizes

- **Staging code, configs, and small-file datasets.** The benchmark page names packing code, configs, and small-file datasets into archives to stage or ship them.
- **Snapshot of a run directory.** The benchmark page names saving a snapshot of a run. The op reads every file and writes one large file.
- **Many jobs packaging the same source at launch (inferred).** Every rank reads the same shared tree at the same time and writes a private archive, like many jobs or workers bundling one shared code tree. Inferred from the shared-tree layout.
- **Building tar shards of a small-file dataset for streaming loaders (inferred).** Small lognormal files packed sequentially into one archive match a shard-building step. The code does not name this use.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, 256 ranks, as the one-node example of the benchmark page uses `--ranks 8`. PRISM sets no default ranks per node (a site profile's `launch.ranks_per_node` does).
- Defaults: num_files 1000, total_bytes 64 MiB, files_per_dir 1000 (one directory `d0000`), lognormal sizes, seed 0, events 5, durability close, cache as-is, compression none.
- One archive at the defaults is 67,880,960 bytes: 1,001 headers of 512 B (512,512 B), the 1,000 files' 67,108,864 B padded to 512 B each (67,358,720 B), 1,024 B of end blocks, and an 8,704 B pad to the next 10,240 B record. Computed from `tree_sizes` and `_write_plain`.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Source tree (shared, built once by rank 0) | 1 tree, does not scale with nodes | **1000 files, 64 MiB, 1 directory** |
| Archives written | 256 ranks x 5 events | **1,280 files in 256 private rank directories** |
| Archive bytes written (phases[].bytes) | 1,280 x 67,880,960 B | **86,887,628,800 B (about 80.9 GiB)** |
| Source bytes read (logical, uncounted) | 1,280 ops x 64 MiB | **80 GiB of reads, mostly served from client caches after a node's first read (inferred)** |
| Source metadata calls | 1,280 ops x (1000 opens + 1001 lstat + 2 listdir) | **1,280,000 opens, 1,281,280 lstats, 2,560 listdirs, all in the same directory** |
| Write syscalls per archive (plain) | 1,001 header writes + 999 pad writes (one file is a whole number of 512 B blocks) + 1 end-block write + 1 record-pad write | **2,002 small writes plus 1,000 sendfile loops per archive** |
| Extra space under cache=cold | (events - 1) x 64 MiB, copied by rank 0 alone in setup | **4 copies, 256 MiB, 4,000 files** |
| Files named for cache preparation under cache=cold | 1,000 files x (1 tree + 4 copies) | **5,000 files, over the 4,096-file exact limit, so residency is a sampled estimate** |
| Minimum cold reads from storage under cache=cold | 32 nodes x 5 trees x 64 MiB (one first reader per node per tree) | **10 GiB. The other 7 ranks of a node can hit that node's page cache (inferred)** |
| Percentiles available | 1,280 pooled ops | **p50, p90, p99, and p999 all defined** |

What scales with nodes is the number of concurrent archive writers and archive bytes. The source tree stays one 64 MiB tree that every rank reads, so the source side tests shared reads and lookups in one hot directory, not source capacity. An aggregate `throughput_bps` of X GB/s means about X/32 GB/s of archive writes per node and X/256 per rank. `latency.p50_ns` is the time for one rank to pack the whole tree while 255 others do the same. Under the default `as-is`, rank 0's node can pack from its page cache while the other 31 nodes read from storage on first touch, so one phase can mix two cache states, which `residency_min_pct` and `residency_max_pct` show. These are arithmetic, not measurements.
