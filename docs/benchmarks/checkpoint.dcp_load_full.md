# checkpoint.dcp_load_full: Full checkpoint load on every rank (DCP)

Every rank loads every tensor of a sharded torch.distributed.checkpoint (DCP) checkpoint into a whole copy of a seeded synthetic state dict, all ranks at once, from a checkpoint that one node's ranks saved untimed and that the runner made cold in each node's page cache.

The [benchmark page](../../src/prism_bench/scenarios/docs/checkpoint.dcp_load_full.md) is the reference for running this benchmark.

## What it measures

How long it takes every rank to read a whole sharded checkpoint at the same moment, as when many workers each load full model weights. Every rank reads every shard file with buffered reads after the runner dropped the files from each node's client page cache, and the op ends only when every rank has finished (DCP's closing all_gather). It times DCP's planning, collectives, per-chunk decoding and copies together with the file reads, not raw storage bandwidth alone.

**One op:** one rank's load of a whole checkpoint: reader construction, `dcp.load` of event i's checkpoint into a full, unsharded copy of the state dict on the rank's device, `torch.cuda.synchronize()` under cuda, and `set_bytes`.

- The class is `DcpLoadScenario` with `full = True`, plus its own `name`, `version` 9, `op_unit` and `param_scale` (`target_bytes` and `events` both `None`, so the record makes no scale claim for them). The differences are all in setup: no world-size check on a kept `checkpoint_dir`, a save by `save_ranks` ranks through `_save_whole`, the whole state dict built on the CPU, every shard file that each checkpoint's `.metadata` names, named for the cache, and bytes counted only on local rank 0.
- `save_ranks` (default null) sets the saving ranks, ranks 0 up: null means `local_world_size`, the ranks of one node, capped at the rank count. Those ranks start a group of their own with `dist.new_group` (every rank calls it) and save the seeded state dict of `target_bytes` in all, sharded along dim 0 over them as `Shard(0)` DTensors. The other ranks save nothing. So each checkpoint has one `__<r>_0.distcp` file per saving rank plus `.metadata`, whatever the node count: at 4 ranks per node, 4 shard files of about 256 MiB of tensor data each.
- At the defaults the state dict holds 57 1-D bfloat16 tensors named `layer0000.weight` and up, of 662,769 to 26,843,545 elements, 1,073,741,824 bytes in all. With 4 saving ranks each tensor is cut into 4 dim-0 chunks, 228 chunks per checkpoint, none empty.
- After the saves every rank builds the whole state dict on the CPU, takes its blake2b digests, zeroes it and moves it to the device for every load to reuse. DCP then resolves each full-shape tensor against every saved chunk, so each rank opens every shard file. A local strace of a 1-rank load (torch 2.15.0+cpu, 57 chunks) showed per op one `.metadata` open and a few reads, then one open per shard file, held while every chunk of that file is read, and one close. Each chunk took lseek calls and about a dozen reads: 4 KiB reads of the chunk's zip records, then one read of its tensor bytes. Every one of these calls came from the rank's own process, in its main thread: no thread or child process reads the files.
- Each event i loads its own checkpoint `ckpt-<i>`, so under `cold` no load reads a file that an earlier load read; a kept `checkpoint_dir` is used for every event.
- The bytes of an op are the `st_size` sum of every shard file that event i's `.metadata` names (`_named_shards`), taken in setup, on local rank 0 only; every other rank on the node counts 0. A file there that `.metadata` does not name is not counted, and neither is `.metadata`. That assumes the node's ranks share one page cache, so the storage serves each file about once per node.
- Setup first sets each rank's torch intra-op and inter-op thread counts to its share of the node's CPUs (`_bound_threads`, a collective that sets no CPU affinity). Each CPU splits evenly over the node's ranks whose affinity masks hold it, and a rank's share is the sum of its parts. The shares of the ranks whose strictest cgroup CPU quota is set in one cgroup are scaled down to fit it. The count is the share rounded down, and at least 1. Each rank keeps the counts in its raw file of phase `load`.
- The workload is `synchronized`: `dcp.load` ends in an all_gather over every rank, so every rank's op ends with the slowest rank's.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Full checkpoint load on every rank (DCP)](figures/map/checkpoint.dcp_load_full.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Full checkpoint load on every rank (DCP)](figures/story/checkpoint.dcp_load_full.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Full checkpoint load on every rank (DCP)](figures/seq/checkpoint.dcp_load_full.svg)

## Runs on

**CPU or GPU.** Default `device=cuda`: one GPU per rank, `cuda:<LOCAL_RANK % device_count>`, an NCCL group, and each rank's whole state dict loaded into GPU memory, with a `torch.cuda.synchronize()` inside each op. `device=cpu`: a gloo group, and the tensors stay in host memory. The file reads are buffered POSIX reads by the rank's process in both cases. The dashboard reads its headline at `device=cpu`.

- `requires = {numpy, torch}` (inherited from `checkpoint.dcp_load`). The torch extra installs both.
- GPU only under `device=cuda` (the default): each rank uses `cuda:<LOCAL_RANK % device_count>`; a rank whose torch sees no GPU, or that selected a GPU (by UUID) that a lower rank uses, fails every rank with `missing_dependency` (exit 3) before the group starts. A rank may see all of its node's GPUs or only its own.
- A rank holds one whole copy of the state dict on its device, about `target_bytes` at any `events`. Under cuda setup also holds the whole state dict in host memory until setup returns, and each saving rank holds its shard during the saves.
- Backend: `nccl` for cuda (fd 1 pointed at stderr so NCCL logs cannot corrupt `--json` stdout), `gloo` for cpu, rendezvous through a `TCPStore` on an ephemeral port that rank 0 broadcasts; multi-node runs need open TCP between nodes.
- A target that every node mounts for a multi-node run, whose client page cache can be dropped with `posix_fadvise(DONTNEED)` for the default `cache=cold` (not tmpfs), and `events` times the checkpoint size of free space.
- No fio, git, conda, root or direct IO: the record says `io_mode=buffered`.
- CPU threads: setup bounds torch's intra-op and inter-op threads of each rank to its share of the node's CPUs, so the ranks of a node do not each start one thread per core inside every op.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. With `checkpoint_dir`, every rank first checks that it is on the target's mount and the ranks agree, so one on another mount fails every rank with `context_conflict`, exit 2, before anything reads it. Then set the rank's torch intra-op and inter-op thread counts to its share of the node's CPUs (`_bound_threads`, which sets no CPU affinity). Without `checkpoint_dir`: every rank creates `ckpt-0` to `ckpt-<events-1>` under `<target>/prism-checkpoint/<run_id>/` (an agreed step), joins the torch.distributed group, calls `dist.new_group` for the saving ranks when they are fewer than all, and runs one probe of the save's collectives over the group the saves use (a gather to rank 0, a scatter, and a broadcast of a one-element object); the saving ranks (ranks 0 to `save_ranks - 1`, default one node's ranks) build their dim-0 shards and run `dcp.save` once per event with torch's default `FileSystemWriter`; every rank then learns that the saves ended. With `checkpoint_dir`: no save and no rank-count check. Then every rank builds the whole state dict on the CPU, takes per-tensor blake2b digests, zeroes it and moves it to the device, and reads each checkpoint's `.metadata` with DCP's `FileSystemReader.read_metadata` for every shard file it names (a `.metadata` that cannot be read raises `io_error`, and one that does not decode `scenario_error`, both exit 4). Without `checkpoint_dir`, each saving rank then reads the files it saved back with `read_digest_and_close`, its `__<rank>_*` files among the named ones and on rank 0 each `.metadata`, for their blake2b digests, which likely come from the page cache. Last, every rank records each event's byte count from the named files (local rank 0 only), and names those shard files and each `.metadata` for cache preparation. |  |
| 2 | `prepare (cache)` | untimed | Untimed, run by the runner. The ranks of each node split the union of the named files, in order, into contiguous shares. Under `cold`: the site's `cache_drop` hook when there is one (once per node, by the lowest preparing rank), then each rank prepares its share: one `syncfs` per filesystem, `posix_fadvise(POSIX_FADV_DONTNEED)` on every file, and fadvise again on a doubling wait (0.25 s up to 4 s) while residency stays above 1.0 percent. A rank starts no retry 30 s or more after its first fadvise pass ended. Then the node's measuring rank measures the residency of the node's whole list with mincore, and the run fails with `cache_not_cold` (exit 3) when it is above 1.0 percent. This drops only the client page cache: a server cache may still hold what setup wrote. `warm` reads every file once; `as-is` only measures. A barrier and an agreement follow before `t0`. |  |
| 3 | `load` (op: openat(.metadata) + read; then per shard file openat, lseek and read per chunk, close; collectives over the process group) | timed | Phase window: from `t0 = clock.now_ns()` to `t1 = clock.now_ns()` on each rank. Each op span (`rec.op`) holds: build the shard-naming `FileSystemReader` for event i's checkpoint, `dcp.load(state)` (every rank opens and reads `.metadata`, makes its local plan, and exchanges plans through the coordinator rank; then it opens every shard file and reads it chunk by chunk with lseek and read calls, decodes each chunk on the CPU and copies it into the full target tensor; then an all_gather over every rank), `torch.cuda.synchronize()` under cuda, and `set_bytes`. The phase runs `events` ops with no stonewall. Every op loads into the same copy, starting from zeros. When a load raises, each saving rank reads its files of that checkpoint again after the span and compares their digests with setup's (`_judge_saved`), as `checkpoint.dcp_load` does. | Inside the window but outside spans: the imports at the top of `run_phase` (already loaded in setup), the start of `op_range`, loop bookkeeping (`self._loads = i + 1`), and `set_logical_bytes` after the last op. The op and judgment of each load before the last run in a `ctx.step`. After judging the load the step zeroes the copy, synchronizes under cuda and agrees over the hub. All ranks then start the next load together. The last op runs outside a step. Outside the window: setup, cache preparation, verify and teardown. |
| 4 | `verify` | untimed | Untimed, per rank: each rank that saved first reads the files it saved for each load again and compares their blake2b digests with setup's, as `checkpoint.dcp_load` does (`_judge_files`); a rank that saved nothing reads no file here. Then check the last load against setup's per-tensor blake2b digests of the whole state dict. Verify then raises the first digest error from any judgment that could not finish. A mismatch is `verify_mismatch`, exit 4, and names its load. When every judgment of rank 0 matches, rank 0 then stats the shard files that setup found named in the `.metadata` of the last load's checkpoint, for the `distinct<=` bound of `data_pattern`; a failed stat leaves no bound. |  |
| 5 | `teardown` | untimed | Destroy the process group, then unless `keep=true` unlink this rank's own shard files (rank 0 also `.metadata` and `.metadata.tmp`) of the checkpoints setup wrote and rmdir empty directories bottom up. A rank that saved nothing unlinks no file. A `checkpoint_dir` is never removed. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `throughput_per_node (dashboard headline)` | phases[].throughput_bps / num_nodes, same cell (median, min, max over repeats) | bytes/s per node | Higher is better. The checkpoint file bytes each node counted per second over the phase window, including DCP planning, decoding, collectives and the steps between loads. The dashboard reads it at `device=cpu` and places a tick at `data.read` 64 MiB direct cold per node on the same system. |
| `phases[].throughput_bps` | sum over local-rank-0 ranks of (events x sum of st_size of every shard file) x 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0) | bytes/s | Node count times checkpoint file bytes per load event, per second. It is not the bytes the ranks received (that is logical_bytes) and not proven to be the bytes the storage served; `.metadata` reads are not counted. |
| `phases[].throughput_bps_lower` | bytes x 1e9 / (wall_ns + skew_bound_ns) | bytes/s | A lower bound that charges the start skew between ranks. |
| `phases[].latency.max_ns` | max over every rank's op latencies (op exit clock minus op entry clock), pooled across ranks | ns | Lower is better. The slowest single load event across the job; every rank's op ends at the same all_gather, so this is how long the job waits for one full load. Charted against scale on the dashboard. |
| `phases[].latency.p50_ns` | nearest-rank median of all ranks' op latencies pooled | ns | The typical load event. Ops are synchronized, so these are per-rank completion times of job-wide events, not independent tail samples. |
| `phases[].ops_per_s` | sum of ops over ranks x 1e9 / wall_ns | rank loads/s | Rank loads per second; one job-wide load event counts world_size ops. |
| `phases[].logical_bytes` | sum over ranks of (whole state dict tensor bytes x completed loads) | bytes | Tensor bytes delivered into memory: world_size x events x target_bytes. Larger than `bytes` by about ranks per node, since `bytes` counts file bytes once per node. The dashboard leaves it out. |
| `phases[].straggler_ratio` | max over ranks of (rank duration / lower-median rank duration) | ratio | Stays near 1 by construction because ops end together; a slow rank raises every rank's op time instead. |
| `phases[].cache.residency_before_pct` | percent of the node's named files' bytes resident per mincore, measured by the node's measuring rank after preparation; residency_min_pct and residency_max_pct over every node | percent | At most 1.0 under cold. `residency_before_pct` is the first node's; `residency_min_pct` and `residency_max_pct` give the lowest and highest node. It covers only the client page cache, not server or device caches. |

**Caveats**

- Only local rank 0 counts bytes, because the code assumes that the ranks of a node read through one page cache. On a client that does not share cached pages across processes, the storage can send up to ranks per node times the counted bytes, and `throughput_bps` is then a lower bound. `prism report` marks the headline with the scope `bytes credited once per node, not observed client traffic`.
- `cache=cold` evicts only the client page cache of checkpoints that setup wrote just before the phase, so a server or device cache can still serve the reads.

## Workloads it characterizes

- **Inference or rollout workers loading full weights from a training checkpoint.** The benchmark page names reinforcement learning jobs that load the full weights on every rank, for example to start inference workers from a training checkpoint. Every rank reads every file at the same moment.
- **Full-weight loads of a checkpoint that a job of another size saved (inferred).** A kept `checkpoint_dir` saved by any number of ranks loads, because each rank reads the whole model. This is not a resharding load, in which each rank reads only its own new slice.
- **Many clients reading the same files at once (inferred).** Every node reads every shard file of the same directory at once, so the storage must serve the same data to many clients; within a node the page cache is expected to serve the node's other ranks.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks, one rank per GPU, as in the 8-rank GPU node example of the benchmark page (assumption).
- All defaults: target_bytes 1 GiB, bfloat16, lognormal, max_tensor_share 0.05, seed 0, device cuda, events 5, cache cold, save_ranks null, no checkpoint_dir.
- `param_scale` is null for `target_bytes` and `events`: the model is the same size at any rank count and every rank loads the whole model.
- `save_ranks` null saves with one node's ranks, 8 here, so each checkpoint has 8 `__<r>_0.distcp` files whatever the node count.
- Per-chunk framing of about 1.5 KB per saved chunk: an estimate from a small local run (file bytes minus tensor bytes over chunk count), not a code constant.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| world size | 32 x 8 | **256 ranks** |
| tensors in the state dict | sizes() at defaults | **57 (662,769 to 26,843,545 elements)** |
| saved chunks per checkpoint | 57 tensors x 8 dim-0 chunks | **456 chunks, average about 2.2 MiB, all non-empty** |
| files written in setup | 5 x (8 shard files + 1 .metadata) | **40 shard files + 5 .metadata, by ranks 0 to 7 only** |
| opens per load event | 256 ranks x (1 .metadata + 8 shard files) | **2,304 opens, in two stages split by the plan exchange** |
| chunk reads per rank per load | every saved chunk | **456 chunks, each lseek and read calls** |
| ops (rank loads) | 256 x 5 | **1,280 ops in 5 job-wide load events** |
| bytes (counted) | 32 local-rank-0 ranks x 5 events x checkpoint file bytes (2^30 tensor bytes + 456 x about 1.5 KB framing) | **160 x about 1.07 GB, roughly 172 GB** |
| logical_bytes | 256 x 5 x 2^30 | **1,374,389,534,720 bytes (1,280 GiB)** |
| device memory per rank | one whole state dict | **1 GiB per GPU, plus 1 GiB host per rank during setup** |
| space needed on target | 5 x 1 GiB + framing + metadata | **a little over 5 GiB** |

A `throughput_per_node` of Y GB/s means each node counted about Y GB/s of checkpoint file bytes, averaged over 5 full loads including DCP planning, per-chunk decoding and collectives; the 8 ranks of a node together received 8Y of tensor data, through the node's page cache. `latency.max_ns` is the slowest of 5 full loads of a 1 GiB model. At fixed defaults the files and chunks stay those of one node's 8 ranks as nodes are added, so more nodes add clients that read the same 8 files, not more and smaller chunks. Contention: 32 nodes reading the same 8 files at once, each with 8 local readers sharing one page cache. These are arithmetic, not measurements.
