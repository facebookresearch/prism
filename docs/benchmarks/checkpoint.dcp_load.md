# checkpoint.dcp_load: Sharded checkpoint load (DCP)

Every rank loads only its own dim-0 shard, target_bytes (1 GiB by default) of a seeded synthetic state dict, with torch.distributed.checkpoint (DCP), all ranks at once, from checkpoints that setup wrote untimed and the runner evicted from the client page cache.

The [benchmark page](../../src/prism_bench/scenarios/docs/checkpoint.dcp_load.md) is the reference for running this benchmark.

## What it measures

How long a synchronized, sharded restart takes: every rank reads its own shard file of one DCP checkpoint at the same moment, through buffered POSIX reads from a cold client page cache, and the op ends only when every rank has finished (DCP's closing all_gather). It times DCP's planning, collectives and file reads together, not raw storage bandwidth alone.

**One op:** one rank's load of its shards of one checkpoint: reader construction, `dcp.load` of event i's checkpoint into the rank's DTensor shards, and `torch.cuda.synchronize()` under cuda.

- The state dict holds `target_bytes` times the rank count: 8 GiB for 8 ranks at the default 1 GiB. It is 57 1-D tensors at the defaults (seed 0, lognormal, max_tensor_share 0.05), named `layer0000.weight` and up. Sizes are drawn so they sum to that total over the itemsize, each capped at 5 percent of the total, so the count stays 57 at 1, 2, 4, 8 and 256 ranks.
- Each tensor is sharded along dim 0 as `Shard(0)` over a 1-D mesh of all ranks: rank r holds elements `[r*c, (r+1)*c)` with `c = ceil(n/world)`, built locally, so no rank holds the whole model. Each rank's shard is about `target_bytes`: at 8 ranks, 1,073,741,876 bytes on ranks 0 to 6 and 1,073,741,460 on rank 7 (computed).
- Each event i loads its own checkpoint `ckpt-<i>`, so under `cold` no load reads a file an earlier load read; a kept `checkpoint_dir` is reused for every event.
- Bytes credited to an op are the `st_size` of this rank's shard files that the checkpoint's `.metadata` names (`_named_shards`), taken in setup, not bytes observed read. A file there that `.metadata` does not name, which the load does not read, is not counted, and neither is `.metadata`, which every rank reads.
- Every event's shard files hold the same bytes, so rank 0 records `data_pattern` as `seeded:<seed>; distinct<=<n>`, with n the size of the shard files that one checkpoint's `.metadata` names, which rank 0 stats in verify after its saved-file and loaded-tensor digests match. Records of `scenario_version` 6 and later hold this bound. The current version is 9. Versions 5 to 7 count the same ops and bytes, and version 8 counts only the shard files that `.metadata` names, the same bytes for a run that saves its own checkpoints.
- Setup first sets each rank's torch intra-op and inter-op thread counts to its share of the node's CPUs (`_bound_threads`, a collective), so the ranks of a node do not each start one thread per host core for DCP's CPU work inside every op.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Sharded checkpoint load (DCP)](figures/map/checkpoint.dcp_load.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Sharded checkpoint load (DCP)](figures/story/checkpoint.dcp_load.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Sharded checkpoint load (DCP)](figures/seq/checkpoint.dcp_load.svg)

## Runs on

**CPU or GPU.** Default `device=cuda`: one GPU per rank, NCCL group, tensors loaded into GPU memory with the host-to-device copy and a `torch.cuda.synchronize()` inside each op. `device=cpu`: gloo group, tensors stay in host memory. Storage reads are buffered POSIX reads by the rank's own process, into host memory, in both cases: torch reads each tensor item into host memory and then copies it into the shard.

- `requires = {numpy, torch}`. The torch extra installs both.
- GPU only under `device=cuda` (the default): each rank uses `cuda:<LOCAL_RANK % device_count>`; no visible GPU, or two ranks on the same GPU UUID, fails every rank with `missing_dependency` (exit 3) before the group starts.
- Backend: `nccl` for cuda (with fd 1 pointed at stderr so NCCL logs cannot corrupt `--json` stdout), `gloo` for cpu, rendezvous through a `TCPStore` on an ephemeral port that rank 0 broadcasts; multi-node runs need open TCP between nodes.
- A filesystem whose client page cache can be dropped with `posix_fadvise(DONTNEED)` for the default `cache=cold` (not tmpfs), and `events` times the checkpoint size of free space, where one checkpoint holds `target_bytes` times the rank count.
- No fio, git, conda, root or direct IO: the record says `io_mode=buffered`.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. With `checkpoint_dir`, every rank first checks that it is on the target's mount and the ranks agree, so one on another mount fails every rank with `context_conflict`, exit 2, before anything reads it. Then `_bound_threads` sets this rank's torch thread counts (a collective). Without `checkpoint_dir`: create `ckpt-0..ckpt-<events-1>` on every rank (collective agreement), join the torch.distributed group, run one probe of the save's collectives over it (a gather to rank 0, a scatter, and a broadcast of a one-element object), build this rank's shard of the `target_bytes` times world-size state dict on its device, and run `dcp.save` once per event into `<target>/prism-checkpoint/<run_id>/ckpt-<i>` with torch's default `FileSystemWriter`: each rank writes its `__<rank>_0.distcp`, and rank 0 also writes `.metadata.tmp` and renames it to `.metadata`. With `checkpoint_dir`: each rank reads its `.metadata` with DCP's `FileSystemReader.read_metadata` and checks that the shard files it names come from exactly `world_size` ranks (else `validation`, exit 2, on every rank). A rank that cannot read it raises `io_error`, exit 4, one whose `.metadata` does not decode raises `scenario_error`, exit 4, and the other ranks stop without raising. Then take blake2b digests of the shard, zero it to serve as the rank's only load buffer, and read each checkpoint's `.metadata` for the shard files it names (one that cannot be read raises `io_error`, and one that does not decode `scenario_error`, both exit 4). Without `checkpoint_dir`, each rank then reads the files it saved back with `read_digest_and_close`, its `__<rank>_*` files among the named ones and on rank 0 each `.metadata`, for their blake2b digests, which likely come from the page cache, so a digest shows only that the bytes changed since setup read them back. A read back that fails raises `io_error`, exit 4, on that rank alone, since no collective follows in setup. Last, record each event's byte count from this rank's `__<rank>_*` files among the named ones, and name those files plus each `.metadata` for cache preparation. |  |
| 2 | `prepare (cache)` | untimed | Untimed, run by the runner. The ranks of each node split the union of the files they named (their shard files and each checkpoint's one `.metadata`) into contiguous shares in rank order, and the node's lowest rank measures the whole union. Under `cold`: the site's `cache_drop` hook once per node when there is one, then each rank runs one `syncfs` per filesystem and `posix_fadvise(POSIX_FADV_DONTNEED)` on every file of its share, retried with backoff while more than 1.0 percent stays resident (mincore). A rank starts no retry 30 s or more after its first fadvise pass ended. A node whose measured residency stays above 1.0 percent fails with `cache_not_cold`, exit 3. `warm` reads every file once; `as-is` only measures. Then a barrier and an `_agree` collective. |  |
| 3 | `load` | timed | Phase window: from `t0 = clock.now_ns()` to `t1 = clock.now_ns()` on each rank, `perf_counter_ns`. Each op span (`rec.op`) holds: build a `FileSystemReader` for event i's checkpoint, `dcp.load(state)` (every rank reads `.metadata`, which on a node with several ranks may come from the node's page cache after the first of them read it (inferred), `create_local_plan`, a reduce_scatter of plans through the coordinator, then reads its shard file item by item with `torch.load(map_location=cpu)` and copies into the target shard, then an all_gather), `torch.cuda.synchronize()` under cuda, and `set_bytes`. Op i loads `ckpt-<i>` into the same zeroed shard dict. When a load raises, each rank reads the files it saved for that checkpoint again after the span, compares their digests with setup's (`_judge_saved`), records a file whose bytes changed as wrong data, and re-raises the load's error. | These run inside the window but outside the spans. Before the first op: the imports at the top of `run_phase` (`torch` and `state_dict_loader.load`, both loaded already during setup) and the start of `op_range`, which reads no clock because this phase has no stonewall. Each op but the last runs in `ctx.step`. After the span the step judges the shards, zeroes them and synchronizes the GPU under cuda. The ranks agree at the end of the step before starting from zeros together. The final op runs outside a step. The rank sets `self._loads = i + 1` after each load. After the last op: `set_logical_bytes`, which multiplies the local shard bytes that setup summed by the loads. Outside the window: setup, cache preparation, verify and teardown. |
| 4 | `verify` | untimed | Untimed, per rank: first read each file this rank saved for each load again with `read_digest_and_close`, its `__<rank>_*` shard files and on rank 0 each `.metadata`, and compare its blake2b digest with setup's (`_judge_files`), as after a failed load. A changed file is `verify_mismatch`, a read or a close that fails a storage fault of verify, and an open or a read out of file descriptors leaves that file unjudged and raises its client limit once the other judgments are done. Then compare the last load's shards with the per-tensor blake2b digests from setup. A mismatch names its load. Verify raises the first digest error from any judgment it could not finish. When every judgment of rank 0 matches, rank 0 then stats the shard files that setup found named in the `.metadata` of the last load's checkpoint, for the `distinct<=` bound of `data_pattern`; a failed stat leaves no bound. |  |
| 5 | `teardown` | untimed | Destroy the process group, then unless `keep=true` unlink this rank's shard files (rank 0 also `.metadata` and `.metadata.tmp`) of the checkpoints setup wrote and try to rmdir each checkpoint directory, the run directory and `prism-checkpoint/` bottom up; the last rank to get there finds them empty. A `checkpoint_dir` is never removed. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.max_ns` | max over every rank's op latencies (op exit clock minus op entry clock), pooled across ranks | ns | Lower is better. It is the slowest single load event, which is how long the whole job waits for one restart, because every rank's op ends at the same all_gather. The dashboard headline is `latency_max_ns`, lower is better, read with the params held at `device=cpu` (gloo, host memory). The default is `device=cuda`, so the dashboard headline does not chart default GPU runs. |
| `phases[].latency.p50_ns` | nearest-rank median of all ranks' op latencies pooled (exact up to 1,000,000 samples) | ns | The typical load event. Because ops are synchronized, these are per-rank completion times of job-wide events, not independent tail samples; a p99 here is not a storage tail. |
| `phases[].throughput_bps` | sum over ranks of (events x st_size of the rank's shard files) x 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0) | bytes/s | Higher is better. Aggregate shard-file bytes per second over the whole phase window, including DCP framing bytes, planning and collective time and the steps between loads; `.metadata` reads are not counted. At small per-rank shards it reads planning cost, not storage bandwidth. |
| `phases[].throughput_bps_lower` | bytes x 1e9 / (wall_ns + skew_bound_ns) | bytes/s | Conservative bound that charges the start skew between ranks. |
| `phases[].ops_per_s` | sum of ops over ranks x 1e9 / wall_ns | rank loads/s | Rank loads per second; one job-wide restart counts world_size ops. |
| `phases[].logical_bytes` | sum over ranks of (local shard tensor bytes x completed loads) | bytes | Tensor bytes moved into memory: about events x target_bytes x ranks over the job. Smaller than `bytes`, which counts file bytes with DCP framing. |
| `phases[].straggler_ratio` | max over ranks of (rank duration / lower-median rank duration) | ratio | Stays near 1 by construction because ops end together; it cannot identify a slow rank, which instead raises every rank's op time. |
| `phases[].cache.residency_before_pct` | percent of the named files' bytes resident per mincore, measured on the first node by its lowest rank after preparation; residency_min_pct and residency_max_pct give the lowest and highest node | percent | Should be at most 1.0 under cold. It covers only the client page cache, not server or device caches. |

## Workloads it characterizes

- **Sharded training restart (FSDP-style resume).** Every rank loads its own shard at the same moment and the job resumes only when the slowest rank is done; the code models this with a dim-0 sharded DTensor state dict and a load that ends in an all_gather.
- **Preemption or failure recovery at the same world size (inferred).** A kept `checkpoint_dir` must have been saved by the same number of ranks, which matches a job resuming on the same layout. Resharding to a different world size is `checkpoint.dcp_load_full`'s case.
- **Metadata-heavy parallel open of many files in one directory (inferred).** Each load opens world_size distinct shard files in one shared directory at once, and every rank also reads the same `.metadata`.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks, one rank per GPU, as in the 8-rank GPU node example of the benchmark page (assumption).
- All defaults: target_bytes 1 GiB per rank, bfloat16, lognormal, max_tensor_share 0.05, seed 0, device cuda, events 5, cache cold, no checkpoint_dir.
- `target_bytes` and `events` are per rank (param_scale), so the state dict grows with the ranks: 256 GiB at 256 ranks.
- DCP's `FileSystemWriter` (in torch, at its defaults) writes one shard file per rank per checkpoint, `__<rank>_0.distcp`; the scenario takes each rank's files from the checkpoint's `.metadata`, the `__<rank>_*` files it names (`_named_shards`).

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| world size | 32 x 8 | **256 ranks** |
| tensors in the state dict | sizes() of 256 GiB at defaults | **57** |
| logical shard per rank per load | sum over 57 tensors of the rank's ceil(n/256) chunk x 2 bytes | **1,073,741,880 bytes on rank 0, 1,073,727,544 on rank 255 (about 1 GiB)** |
| logical bytes per node per load | 8 ranks x about 1 GiB | **about 8 GiB** |
| files written in setup | 5 x (256 shard files + 1 .metadata) | **1,280 shard files + 5 .metadata** |
| space needed on target | 5 x 256 GiB + DCP framing + metadata | **a little over 1,280 GiB** |
| ops (rank loads) | 256 x 5 | **1,280 ops in 5 job-wide load events** |
| logical_bytes | 5 x 256 x about 2^30 | **about 1.37e12 bytes (1,280 GiB)** |
| bytes (counted) | 5 x sum of 256 shard file sizes | **slightly above logical_bytes (DCP per-tensor framing)** |
| device memory per rank | one shard of about 1 GiB | **about 1 GiB** |
| opens per load event | 256 opens of the one .metadata (local_step, before the plan reduce_scatter), then 256 opens of distinct shard files (read_data, after the plan returns) | **512 opens in two stages, split by the plan collective** |

An aggregate `throughput_bps` of X GB/s means about X/32 GB/s per node and X/256 per rank, averaged over 5 load events including DCP planning and collectives. `latency.max_ns` is the slowest of the 5 restarts of a 256 GiB model. At fixed defaults each rank's shard stays about 1 GiB as nodes are added, so per-rank file bytes do not change, while the plan reduce_scatter and all_gather and the `.metadata` file (one chunk entry per rank per tensor) grow with ranks. What contends: in each load event, 256 reads of the same `.metadata`, then, after the plan collective, 256 concurrent opens and reads of distinct 1 GiB shard files in one shared directory. These are arithmetic, not measurements.
