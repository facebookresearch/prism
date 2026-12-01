# workflow.copy_tree: Copy a tree of many files

Each rank copies one shared seeded source tree, file by file, into fresh directories of its own, by plain copy, copy_file_range, reflink, or hard link, and PRISM times each whole-tree copy.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.copy_tree.md) is the reference for running this benchmark.

## What it measures

The time to make one full copy of a tree of many small files (default 1000 files, 64 MiB), so it measures per-file metadata cost (mkdir, create, open, close) together with data movement, and it shows whether the target supports server-side copy, block sharing (reflink) or hard links, and what they save over a copy through the client.

**One op:** one copy of the whole tree

- One op = one `copy_tree(root, rank<r>/copy<i>, method, durability, defer_close)` call: it allocates one 1 MiB buffer, then for each directory makes the copy directory with mkdir, lists the source directory with scandir, sorts the names, and handles each entry in that order. At the default files_per_dir=1000 the tree is one directory, d0000, so one op makes 2 mkdir calls (copy<i>/ and copy<i>/d0000/), 2 scandir listings (src/ and src/d0000/), and 1000 file copies.
- Per file under `copy` (the default): open(src, O_RDONLY|O_CLOEXEC), open(dst, O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC, 0666), then `read_full` fills the 1 MiB buffer with readv until it is full or a readv returns 0, `write_full` writes what was read, and this repeats until `read_full` returns 0. Then close(src) and the durability action on dst: close at durability=close (default), fsync then close at fsync, nothing at none, where the fd is closed after the phase window.
- At the defaults (size_distribution=lognormal, seed=0, 1000 files, 64 MiB) `tree_sizes` gives files from 1,993 B to 637,843 B (f00000557), median about 41 KiB (computed from `tree_sizes`). Every file fits the 1 MiB buffer, so each file takes 3 readv calls (one returns the whole file, two return 0) and 1 write.
- Under `copy_file_range`: the same two opens, then `os.copy_file_range` in a loop until st_size is copied or a call returns 0. Under `reflink`: the same opens, one `ioctl(dst, FICLONE, src)`, bytes counted as st_size. Under `hardlink`: one `link(src, dst)`, no open, no durability action, 0 bytes.
- The op's bytes are logical payload bytes: what read and write moved under copy, st_size for reflink, and for copy_file_range what its calls returned, st_size for a whole file, both even when no byte moved through the client, and 0 for hardlink.
- Each rank runs `events` ops (default 5) back to back in the one measured phase, `copy`. Op i writes `rank<r>/copy<i>` and reads root i % len(roots). At cache=as-is (default) there are no event copies, so every op of every rank reads the same tree, `<target>/prism-workflow/<run_id>/src/`.
- At cache=as-is rank 0 writes the tree buffered and closes each file without fsync, and nothing drops its pages before the phase, so they usually stay in node 0's page cache. Setup fsyncs only under cold, so that the cold drop can evict every page. Another node reads the file data as its own page cache stands: often from storage for its first copy, and then possibly from its page cache for its other ranks and later ops, since they all read the same files. Before the phase every node stats each tree file, so on every node the op finds names and attributes warm.
- Ops are not synchronized across ranks: after t0 no rank waits for another, and each rank's window ends at its own t1.
- The source tree must be one tree that every rank sees: rank 0 builds it and every rank reads it, so a run on more than one node needs a target that every node mounts.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Copy a tree of many files](figures/map/workflow.copy_tree.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Copy a tree of many files](figures/story/workflow.copy_tree.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Copy a tree of many files](figures/seq/workflow.copy_tree.svg)

## Runs on

**CPU.** CPU only. The scenario declares no requirement and has no GPU or torch code path. Each rank makes every file call itself from Python, in its own process, and starts no thread or child process.

- `requires` is the empty set: no torch, GPU, fio, git, conda, root or direct I/O. io_mode is always recorded as buffered.
- method=copy_file_range needs `os.copy_file_range` in every rank's Python (checked on rank 0 before its probe and on every rank after the setup barrier), else exit 3 missing_dependency.
- method=copy_file_range with the tree and the target on one NFS filesystem needs a 4.2 server-side COPY: rank 0 copies one 8 MiB fsynced, page-cache-dropped probe file and requires a COPY that ended without an error and at most 10 percent of the probe moved as READ, READ_PLUS or WRITE bytes, else every rank exits 3. On other filesystems there is no such check.
- method=reflink needs FICLONE on the target: each rank clones one 4096-byte file in its rank directory, or one tree file when the tree is on another filesystem. EOPNOTSUPP, EXDEV, EINVAL or ENOTTY gives exit 3 `reflink not supported on <fs_type>` or `<method> from <tree> to <dir> gave <errno>`.
- method=hardlink needs link(2) from the tree to the target: each rank links one tree file into its rank directory and removes the link in setup. EXDEV, EPERM or EOPNOTSUPP gives exit 3 missing_dependency before any op.
- durability=none keeps every copied fd open until the phase ends, so setup calls `reserve_fds` for num_files x events descriptors, which raises the soft open-file limit or fails with exit 2 validation. Under hardlink the op opens no file, so setup skips the call.
- A run on more than one node needs a target that every node mounts, because every rank reads the one tree rank 0 builds.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | Rank 0 builds the seeded tree under prism-workflow/<run_id>/src (or reuses `source_dir`), writes its blake2b manifest to src.manifest.json, and runs `prepare`: under copy_file_range the Python check and the route and offload probe, and under cache=cold one copy of the tree per event after the first to events/src<i>, method copy, fsync per file. All ranks meet at one barrier, then each makes rank<r>/, loads the manifest, names every source file for cache preparation, and under reflink or hardlink runs its own route probe. | All of it is outside any timed span. |
| 2 | `cache preparation (untimed)` | untimed | The runner brings the named source files to `cache`. At as-is (default) the ranks of each node split the tree's file names into one share each and stat every file of their share, and the node's lowest rank measures residency with mincore. Under cold the runner drops the files from the client page cache, after the site's `cache_drop` hook when there is one, and under warm it reads them in. Barriers separate the steps, then all ranks agree before t0. | Outside the phase window, before t0. |
| 3 | `copy` (op: one copy of the whole tree) | timed | Phase window from t0 (one clock read) to t1. Inside it the rank runs `events` ops back to back. Each op is one `rec.op(0)` span around one whole `copy_tree` call: the allocation of its 1 MiB buffer, every mkdir, scandir, open, read and write (or clone, or link), and the per-file durability action. Op i reads root i % len(roots): the tree itself at as-is, or under cold its event copy i. | Under durability=none the copied fds are closed after t1 by `drain_deferred`, untimed. The loop work between two ops is inside the window but in no op span. Verify runs later. |
| 4 | `verify (untimed)` | untimed | For each of the rank's copies: read every manifest file and compare its blake2b, then walk the copy for unlisted files (`verify_tree`). Each file whose blake2b matches is then checked under hardlink for samefile with the source and st_nlink >= 2, and under reflink by FIEMAP, which fails on any extent that is neither SHARED nor INLINE, and is skipped for every later file once the FIEMAP ioctl gives EOPNOTSUPP or ENOTTY (as on NFS). Any other FIEMAP or stat fault, or a failed close, counts with the read and listing errors. The rank wrote these copies itself, so the reads may come from its node's page cache. | Outside the window. A mismatch exits 4 verify_mismatch, and read or listing errors exit 4 scenario_error with a fault tally. |
| 5 | `teardown (untimed)` | untimed | Unless keep=true, each rank removes rank<r>/, rank 0 also the events/ copies and a tree built under the run directory with its manifest, then each rank tries to remove the run directory and prism-workflow/ once empty. Never removes `source_dir`. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p90_ns / p99_ns` | Nearest-rank percentile of every op latency of every rank, pooled. Op latency = op_t1 - op_t0 around one copy_tree call. p50 needs 2 samples, p90 10, p99 100. | ns | Time to copy the whole tree once. Lower is better. The dashboard headline is p50 at method=copy. At the default events=5, p90 is null at 1 rank and p99 is null below 20 ranks. Ops are not synchronized across ranks, so p99 is a tail sample over independent copies, not a job-wide completion time. |
| `phases[].throughput_bps` | sum over ranks of op bytes x 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0). | B/s | Logical payload bytes copied per second across all ranks. Higher is better. Under reflink and copy_file_range it counts bytes that may never have moved. Under hardlink it is 0, so compare ops_per_s instead. |
| `phases[].ops_per_s` | sum over ranks of ops x 1e9 / wall_ns. | tree copies/s | Whole-tree copies per second across the job. Higher is better. Multiply by num_files for files created per second (inferred). |
| `phases[].cache.residency_before_pct / residency_min_pct / residency_max_pct` | Percent of the bytes of the tree files (and the workdir files) resident in a node's page cache, estimated with mincore over a seeded sample, measured by the node's lowest rank before t0. residency_before_pct is the first node's. Min and max are the lowest and highest over every node. | percent | At as-is these show how warm the tree was: usually high on rank 0's node, which wrote it, and lower on other nodes. A wide spread means the pooled latency mixes page-cache reads and storage reads. |
| `data_pattern` | `seeded:<seed>; distinct<=<total_bytes>`, recorded in setup. | text | Every copy holds the tree's bytes again, so at most total_bytes of the phase's bytes are distinct. Storage that deduplicates or compresses can store far fewer bytes than it reports copied. |
| `phases[].copy_offload` | Only for a copy_file_range phase on NFS: rank 0 judges each node's NFS client counters around the phase. A node that copied bytes with no COPY that ended without an error, or whose WRITE calls sent more than 10 percent of its ranks' payload, is a fallback node. | object | offloaded false and the caveat `copy not offloaded` mean the phase timed client copies, at least on the fallback nodes. It never fails the run. Absent at the default method=copy. |
| `status / error.kind` | skipped (exit 3, missing_dependency) when the method or its route is unsupported. failed (exit 4) with io_error on a failed file copy, link or durability action, verify_mismatch on a content or sharing mismatch. Exit 2, validation, for bad params, a mismatched source_dir manifest, or an open-file limit that cannot fit durability=none. | enum | A skipped run says that the target does not support the method or its route, not that the run went wrong. |

**Caveats**

- At the default `cache=as-is`, rank 0's node usually holds the tree it wrote in its page cache while other nodes read it as their caches stand, so one p50 pools warm and cold copies. `cache.residency_min_pct` and `residency_max_pct` show the spread, and `cache=cold` reads alike on every node.
- Under `method=copy_file_range` on NFS, `copy_offload` is judged from each node's NFS client counters, which every process on the node shares, so another process's writes can make a node look like a fallback node. This judgement never fails the run.

## Workloads it characterizes

- **Agent and developer workspace forks.** Each agent or user takes a private copy of a repo or workspace before changing it. The hardlink and reflink methods model cheap forks used by systems that keep version trees.
- **Dataset or environment staging.** Copying a directory of many small files to a scratch area before a job (inferred: the code copies a generic many-file tree).
- **Choosing a copy tool or method.** Comparing copy against copy_file_range and reflink shows whether `cp -r` on this storage can offload or share blocks.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks (8 ranks per node is an assumption, matching the one-node example of the benchmark page). All defaults: num_files=1000, total_bytes=64 MiB, files_per_dir=1000, events=5, method=copy, durability=close, cache=as-is.
- num_files, total_bytes and events are per-rank work params: every rank copies the full tree each event.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Source trees read | 1 shared tree (plus events-1 = 4 copies under cold, built serially by rank 0 in setup) | **1 tree, 1000 files, 64 MiB (cold: +4000 files, +256 MiB)** |
| Ops (tree copies) | 256 ranks x 5 events | **1280** |
| Files created | 1280 x 1000 | **1,280,000 (plus 2 mkdirs per op: 2560)** |
| Logical bytes written | 1280 x 64 MiB | **80 GiB (85,899,345,920 B), 0 under hardlink** |
| Per rank | 5 x 1000 files, 5 x 64 MiB | **5000 files, 320 MiB** |
| Source reads under copy | between about 31 x 64 MiB (each node's page cache serves its other ranks, and rank 0's node already holds the tree from setup under as-is) and 1280 x 64 MiB (no client caching) | **about 1.9 GiB to 80 GiB from storage (inferred)** |
| Hardlink count per source file | 1 + 256 ranks x 5 events | **1281 (all ranks link the same 1000 inodes)** |
| Percentiles defined | 1280 >= 100 and >= 1000 | **p50, p90, p99, p999 all defined** |

What scales with nodes: total files created, bytes written and readers of the one source tree. What contends: all 256 ranks read the same 1000 source files and create files in private directories under one run directory, so metadata service load grows with rank count (inferred). Under hardlink all ranks update the link count of the same 1000 inodes. An aggregate throughput_bps of X GB/s means about X/32 GB/s per node and X/256 per rank, and an ops_per_s of Y means Y x 1000 files created per second job-wide. These are arithmetic from defaults, not measurements.
