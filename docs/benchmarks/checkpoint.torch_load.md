# checkpoint.torch_load: Checkpoint load with torch.load

Every rank loads a whole torch.save checkpoint file onto its own GPU (or CPU), one cold file per event, the way a data-parallel job resumes.

The [benchmark page](../../src/prism_bench/scenarios/docs/checkpoint.torch_load.md) is the reference for running this benchmark.

## What it measures

How long one rank takes to read a whole checkpoint file from cold storage, decode it with torch.load, and land the tensors on its device. Under the default writer=rank0, every rank reads the same file, so the storage sees one reader per node of one shared file; under writer=all_ranks each rank reads its own file.

**One op:** one rank's load of a whole checkpoint file

- The state dict is a flat dict of 1-D tensors named `layer0000.weight` and up, totaling `target_bytes` (default 1 GiB) of `dtype` (default bfloat16); no tensor holds more than `max_tensor_share` (default 5 percent), so there are at least 20 tensors.
- Event i reads its own file `<target>/prism-checkpoint/<run_id>/ckpt-<i>/rank<w>.pt`, where w is 0 under writer=rank0 and the rank's own number under writer=all_ranks, so no load rereads a file an earlier event read.
- The latency mixes storage reads with CPU decode work (unpickling, tensor construction) and, under device=cuda, the host-to-device copy, because all of it runs inside the op span (inferred from the span contents).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Checkpoint load with torch.load](figures/map/checkpoint.torch_load.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Checkpoint load with torch.load](figures/story/checkpoint.torch_load.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Checkpoint load with torch.load](figures/seq/checkpoint.torch_load.svg)

## Runs on

**CPU or GPU.** GPU by default (device=cuda), CPU with device=cpu. The GPU path is torch.load with map_location set to the rank's GPU, then torch.cuda.synchronize inside the op span. There is no GPUDirect path and no torch.distributed process group.

- Declared requirement: `torch` only, probed with importlib before setup on every rank; a missing torch exits 3 with missing_dependency.
- GPU: not a declared requirement. With device=cuda, setup calls torch.cuda.device_count(); zero GPUs raises RequirementMissing (missing_dependency, exit 3). The rank's GPU is cuda:<local_rank % device_count>.
- Page cache that can be dropped: under the default cache=cold the target must allow a drop (not tmpfs), or the run exits 3 (cache_not_cold).
- No fio, git, conda, root or direct_io. Reads are buffered (`IoMode.BUFFERED`).
- Free space: setup writes `events` copies of the checkpoint, about 5 GiB at defaults under writer=rank0, and that times the rank count under writer=all_ranks.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | After the runner probes the declared requirements, each rank given a `checkpoint_dir` first checks that it is on the target's mount, and raises `context_conflict`, exit 2, before anything reads it when it is not. Every rank then sets its torch intra-op and inter-op thread counts to its share of its node's CPUs, a gather and broadcast over all ranks (`_bound_threads`), and keeps the counts in its raw file. It then picks its device, builds the seeded state dict on the CPU and stores its per-tensor blake2b digests. Every rank builds it, writer or not. Each writing rank (rank 0 under writer=rank0, every rank under all_ranks) then torch.saves it once per event to `ckpt-<i>/rank<w>.pt`, fsyncs each file before close, and reads it back with `read_digest_and_close` for its blake2b digest. That read likely comes from the page cache, so the digest shows only that the bytes changed since setup read them back. A read back that fails raises `io_error`, exit 4. The saves are skipped when checkpoint_dir names a kept checkpoint. Each rank names the files it will load to the runner for cache preparation. | All of it is outside any span. Setup ends at a step that every rank agrees on, so no rank starts the phase before rank 0's files exist. |
| 2 | `cache prepare (untimed)` | untimed | The ranks of each node that run the phase pool the files they named and split the union, in rank order, into one contiguous share each. Under writer=rank0 every rank of a node names the same `events` files, so the union is `events` files per node. The node's lowest rank first runs the site's `cache_drop` hook when there is one. Under cold, each rank with a share runs one syncfs, then opens each of its files and calls posix_fadvise(POSIX_FADV_DONTNEED), and repeats the fadvise with backoff while more than 1 percent stays resident. A rank starts no retry 30 s or more after its first fadvise pass ended. After a barrier, the lowest rank of each node measures residency (mincore) over the whole union plus the regular files under the workdir `<target>/prism-<run_id>`, which this benchmark leaves empty, and the run fails with cache_not_cold (exit 3) when any node is above 1 percent (`COLD_MAX_PCT`). The record keeps node 0's measurement as `cache.residency_before_pct` and the lowest and highest node's as `residency_min_pct` and `residency_max_pct`. It drops only the client page cache, so a server or device cache may still hold the files setup wrote. | Runs before t0. A barrier and then an agreement over all ranks separate it from the phase. |
| 3 | `load` (op: one rank's load of a whole checkpoint file) | timed | Per op: open(path, O_RDONLY\|O_CLOEXEC) by `open_for`, torch.load(f, map_location=device, weights_only=True) on a buffered file object `f` over that fd (`os.fdopen(fd, "rb", closefd=False)`), torch.cuda.synchronize() under cuda, os.fstat(fd) for the size, then close(fd) by `close_named`. torch.load reads the file through the buffered file object and, under cuda, copies each tensor to the rank's GPU (inferred from map_location). The with-block exits in reverse order, so the file object lets go of the fd without closing it, `_decoding` (which re-raises a decoder error as scenario_error naming the file) finishes, and close(fd) runs after them, all before the exit clock read. Clock: time.perf_counter_ns read on op entry and exit. No collective runs inside an op, so no span waits at a barrier, and start skew between ranks does not enter any span. But under writer=rank0, every rank of a node opens the same `rank0.pt` file for an event. So the ranks share the node's page cache, and one rank's load can wait for, or reuse, pages that a node-mate's read brought in. The spans of ranks on one node are therefore coupled through the page cache. When a load raises, the rank that saved its file reads the file again after the span, compares its digest with setup's (`_judge_saved`), records a file whose bytes changed as wrong data, and re-raises the load's error. | This work runs inside the window (t0 to t1) but outside every span. Before load 1: the imports at the top of `run_phase` (`torch`, loaded already during setup) and the start of `op_range`, which reads no clock because this phase has no stonewall. Before each load the rank sets `self._loaded = {}`. From the second load on this frees the previous state dict. After each load but the last, `_judge_load` compares each tensor with setup's blake2b digests before the next iteration frees it. The rank sets `self._loads = i + 1` after each load. After the last load: `set_logical_bytes`, which multiplies the tensor bytes that setup summed by the loads. All of this counts in wall_ns, ops_per_s and throughput_bps, and none of it counts in latency. There is no barrier between loads, so only load 1 starts aligned across ranks. |
| 4 | `verify (untimed)` | untimed | Untimed. Each rank that saved files, rank 0 under writer=rank0 and every rank under all_ranks, first reads the file of each load again with `read_digest_and_close` and compares its blake2b digest with setup's (`_judge_files`), as after a failed load. A file whose bytes changed is `verify_mismatch`, `<path> changed since setup read it back (blake2b)`; a read or a close that fails is a storage fault of verify (`scenario_error`, exit 4); an open or a read that runs out of file descriptors leaves that file unjudged and raises its client limit once the other judgments are done. Each rank checks the last loaded state dict against setup's tensor digests. Verify then raises the first digest error if a judgment could not finish. When every judgment of rank 0 matches, rank 0 then stats the first load's file for the `distinct<=` bound of `data_pattern`, unless `checkpoint_dir` is set with `writer=all_ranks`; a failed stat leaves no bound. |  |
| 5 | `teardown (untimed)` | untimed | Unless keep=true, each writing rank (rank 0 alone under writer=rank0) unlinks its own files and removes their `ckpt-<i>` directories, and every rank then tries to remove the run directory and `prism-checkpoint`, which go once they are empty. A checkpoint_dir is never removed. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency (p50_ns, max_ns, p90/p99 when enough samples)` | pool of every rank's op spans (exit clock minus entry clock); nearest-rank percentiles; p50 needs 2 samples, p90 10, p99 100, p999 1000 | ns | Time for one rank to get one checkpoint from cold storage onto its device, decode included. Lower is better. max_ns is the slowest load, which gates a job restart. The graphs page headline is `latency_max_ns`, lower is better, read with the params held at writer=rank0 and device=cpu, so it does not chart default runs (device=cuda); the graphs page's lead chart pairs latency_max_ns across the two writer modes. The answer line, the run page's default chart, and the side-by-side row lead with p50. A p99 of X is the nearest-rank 99th percentile: at least 99% of loads took X or less. It does not separate storage time from decode or copy time. Exact up to 1,000,000 pooled samples; above that X is a log-histogram bucket's top, so the exact p99 is at most X. |
| `bytes` | sum over ranks of each op's file size from os.fstat; under writer=rank0 only local rank 0 of each node credits it, the other ranks credit 0 | bytes | File bytes on disk, counted once per node under writer=rank0 (about what the storage serves if the page cache dedups the node's readers, inferred) and once per rank under all_ranks. Under writer=rank0 `prism report` marks the headline with the scope `bytes credited once per node, not observed client traffic`. |
| `throughput_bps` | bytes * 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0) | bytes/s | Aggregate file bandwidth over the slowest rank's window, including the judgments and frees. Higher is better. Under writer=rank0 it is per-node delivery times nodes, so divide by the node count for a per-node rate comparable to data.read. |
| `throughput_bps_lower` | bytes * 1e9 / (wall_ns + skew_bound_ns) | bytes/s | Conservative bound that charges the clock-skew bound across ranks. |
| `ops_per_s` | sum of ops over ranks * 1e9 / wall_ns | loads/s | Whole-file loads per second across the job, including the judgments and frees. Higher is better. |
| `logical_bytes` | per rank: tensor bytes of the last load * number of loads; summed over ranks | bytes | Tensor bytes every rank landed. Under writer=rank0 it is about ranks-per-node times bytes, so bytes minus logical_bytes is NOT the format overhead there. |
| `straggler_ratio` | max over working ranks of (rank duration / lower-median rank duration) | ratio | 1.0 means every rank finished together; 2.0 means the slowest rank took twice the median rank's time. |
| `onset_latency, herd_ratio` | summary of each rank's first op span; herd_ratio = onset p50 / latency p50 | ns, ratio | The first load is the only one every rank starts together, so onset shows the thundering-herd cost; a herd_ratio well above 1 means the aligned first load was slower than the typical load. On one rank the onset has a single sample, so its p50 and herd_ratio are null; herd_ratio needs at least 2 ranks. |
| `cache.residency_before_pct` | on each node, the lowest preparing rank measures, after preparation, the percent of bytes resident in the page cache (mincore; exact up to 4,096 files, sampled above) over the union of the files its node's ranks named plus the regular files under the workdir. `residency_before_pct` is node 0's value; `residency_min_pct` and `residency_max_pct` are the lowest and highest over every node that ran the phase | percent | Under cold it must be at most 1 percent on every node, or the run fails with cache_not_cold (exit 3). It is measured before the phase only. It covers only the client page cache, not a server or device cache. |

## Workloads it characterizes

- **Data-parallel training restart / resume.** Every rank loads the same full checkpoint at job start; writer=rank0 models one shared file read by every node.
- **Per-rank checkpoint restore (writer=all_ranks).** Each rank reading its own whole file models jobs that save one file per rank (inferred).
- **Inference or evaluation fleets loading model weights.** Many hosts pulling the same weights file at once is the same access shape as writer=rank0 (inferred; the code does not name this workload).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes with 8 ranks per node (256 ranks). A site profile's `launch.ranks_per_node` defaults to null, which puts every rank on one node, so the code gives no multi-node layout. 8 ranks per node (one rank per GPU) is an assumption.
- All other params at defaults: target_bytes=1 GiB, bfloat16, events=5, cache=cold, writer=rank0, device=cuda.
- F = one file's size on disk, 1 GiB plus torch.save format overhead (the record shows it as bytes minus logical_bytes on a one-rank run).

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Files written in setup (rank0) | events | **5 files, about 5 GiB, written by rank 0 alone** |
| Files written in setup (all_ranks) | 256 ranks * 5 events | **1280 files, about 1280 GiB** |
| Loads (ops) | 256 ranks * 5 events | **1280 loads, enough for p99 and p999 (1000 needed)** |
| bytes credited (rank0) | 32 nodes * 5 * F | **about 160 GiB (about 172 GB)** |
| bytes credited (all_ranks) | 256 * 5 * F | **about 1280 GiB (about 1374 GB)** |
| logical_bytes | 256 * 5 * 1 GiB | **1280 GiB in either writer mode** |
| Concurrent readers of one file (rank0) | 32 nodes, 8 page-cache readers each | **32 storage clients on one inode per event** |
| Loaded state per rank | one loaded state dict | **about 1 GiB of loaded tensors per GPU** |
| Transient host memory in setup per node | 8 ranks each build the 1 GiB state dict on CPU | **about 8 GiB** |

Under writer=rank0, an aggregate throughput_bps of X GB/s means about X/32 GB/s delivered per node, since bytes count once per node; adding ranks per node adds page-cache readers, not storage clients, and leaves bytes unchanged. Under all_ranks, X GB/s is about X/32 per node and X/256 per rank. The slowest rank sets wall_ns, which includes its 5 loads and the judgments and frees between them. Only the first load starts aligned on all 256 ranks; later events drift, so contention on the shared file is strongest in event 0 (see onset_latency), and under rank0 a rank that reaches an event file after a node-mate may read it from the page cache. Growth of latency_max_ns with node count under rank0 points at shared-file read scaling, but the record does not separate storage, network and client decode time. None of these are measurements.
