# checkpoint.dcp_save: Sharded checkpoint save with PyTorch DCP

Every writer saves its dim-0 shard of one seeded state dict at the same moment through torch.distributed.checkpoint, into one shared directory per save, and the job waits for the slowest rank.

The [benchmark page](../../src/prism_bench/scenarios/docs/checkpoint.dcp_save.md) is the reference for running this benchmark.

## What it measures

How long a job-wide sharded checkpoint save takes and how many bytes per second the storage absorbs when each writer writes its own shard file into one shared directory at once, with fsync on by default. It is a burst of parallel creates and large sequential writes from the nodes with writers, plus one small metadata write and rename on rank 0, ended by collectives, so the slowest rank sets the time.

**One op:** one rank's part in the save of one checkpoint

- A writer's op is one `dcp.save` call (`state_dict_saver.save` with a `FileSystemWriter`) into its own directory `<target>/prism-checkpoint/<run_id>/ckpt-<i>`, then a stat of the files this rank wrote, with the shard names from the metadata `dcp.save` returned, then a PRISM hub agreement that no rank's count failed.
- The workload is declared `synchronized=True` because every rank ends its op at the same hub agreement, so op latency is a per-rank completion time of one job-wide save, not a sample of a tail.
- Under `writers=all`, `target_bytes` (default 1 GiB) is each rank's shard, and `events` (default 5) is saves per rank: both are `per_rank` in `param_scale`. The state dict holds `target_bytes` times the rank count, so a rank sweep at fixed `target_bytes` is weak scaling.
- The state dict is flat 1-D `bfloat16` tensors named `layer0000.weight` and up, sizes drawn lognormal (median a quarter of the cap) or uniform, each capped at `max_tensor_share` (0.05) of the state dict's bytes, values seeded per 65536-element block. Under `writers=all`, each rank builds only its `torch.chunk` slice of each tensor, `ceil(n / world)` elements.
- DCP writes from the rank's main thread. The `FileSystemWriter` is built with only `sync_files`, so it keeps torch's defaults of one IO thread, the calling thread, and one file per writer, `__<writer_index>_0.distcp`. Setup first sets each rank's torch intra-op and inter-op thread counts to its share of the node's CPUs.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Sharded checkpoint save with PyTorch DCP](figures/map/checkpoint.dcp_save.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Sharded checkpoint save with PyTorch DCP](figures/story/checkpoint.dcp_save.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Sharded checkpoint save with PyTorch DCP](figures/seq/checkpoint.dcp_save.svg)

## Runs on

**CPU or GPU.** Default `device=cuda`: each writer holds its shard on its own GPU, `cuda:<LOCAL_RANK % device_count>`, and the group uses NCCL. `device=cpu` holds shards in host memory and uses gloo. In both cases the file IO is CPU-side: under `device=cuda`, DCP copies each GPU tensor to host memory as it writes, inside the timed op.

- torch and numpy are the declared requirements. The `torch` extra installs both.
- GPU is not a declared requirement; it is checked at setup. Under `device=cuda`, a rank where torch sees no CUDA device, or that selected a GPU (by UUID) a lower rank already holds, fails every rank with `missing_dependency`, exit 3, before any rank waits on the group.
- GPU code path: `device_for` picks `cuda:<LOCAL_RANK % device_count>`; the group is `nccl` with `device_id` set, and fd 1 is pointed at stderr so NCCL logs cannot corrupt `--json` stdout. Shards are built on the CPU one tensor slice at a time and moved with `.to(device)`.
- CPU path: `device=cpu` uses gloo. When CUDA is present but unused, setup touches `torch.cuda.current_stream()` so DCP's overlapping loader does not start the CUDA context inside the first timed save.
- Multi-node runs need open TCP ports between nodes for the torch TCPStore that rank 0 serves on an ephemeral port, as well as `PRISM_PORT`, and a target that every node mounts. No fio, git, conda, root, or direct IO is used; IO is buffered.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Imports DCP; bounds the rank's torch threads (a gather and broadcast over the hub); records `io_mode=buffered`, `durability`, `seeded:<seed>`; every rank creates the `events` checkpoint directories `ckpt-0` to `ckpt-4` with `os.makedirs(exist_ok=True)` and agrees over the hub; joins the torch.distributed group (GPU check gathered to rank 0 first, TCPStore rendezvous, `nccl` for cuda); then one bounded probe of the save's collectives (`_probe`), a gather of a one-element object to rank 0, a scatter, and a broadcast, over the group of writers; each writer builds only its own dim-0 shard of every tensor, about `target_bytes` under `writers=all`, wraps them as `DTensor.from_local` with `Shard(0)` on a 1-D mesh of the writers, and hashes its local shards with blake2b. | All of it is outside any timed span. |
| 2 | `cache prep (runner)` | untimed | The runner brings the phase's files to `cache` (default `as-is`, which changes nothing and only measures residency). dcp_save names no files with `ctx.cache_files`, so only regular files under the run workdir are considered; the checkpoint directories are not under the workdir. Then a barrier and an agreement across ranks, and each rank reads its clock: t0. | Before the phase window. |
| 3 | `save` (op: one rank's part in the save of one checkpoint) | timed | Under `writers=all`, per op, between two `time.perf_counter_ns` reads: construct `FileSystemWriter(ckpt, sync_files=durability is fsync)`; `dcp.save`: local step on every rank (`create_local_plan`, CPU work over each DTensor's local shard, then `FileSystemWriter.prepare_local_plan`, which calls `mkdir(ckpt)` on the already-existing directory, getting EEXIST, and stats `ckpt/.metadata`, so the local plan does filesystem metadata calls too); gather of the local plans to rank 0, which runs the planner's `SavePlanner.create_global_plan` on its own while the other ranks wait, then scatters the plans; each rank writes one file `__<rank>_0.distcp` (open `O_WRONLY\|O_CREAT\|O_TRUNC\|O_CLOEXEC`, a short header, the tensor bytes and a trailer per tensor, under `device=cuda` copied from the GPU to host memory as it writes, then `fsync` when `sync_files`, close); gather of write results to rank 0, which writes `.metadata.tmp`, fsyncs it under `sync_files`, stats `.metadata` and removes an old one, renames `.metadata.tmp` to `.metadata`, then broadcasts; then this rank stats its own `__<rank>_*.distcp` files named by the metadata `dcp.save` returned (rank 0 adds `.metadata`); then a hub gather and broadcast agreeing no rank's count failed, where a stat error fails the count. (DCP steps as in torch 2.15 `state_dict_saver.py` and `filesystem.py`.) | In the window but outside spans: the imports at the start of `run_phase` and `set_logical_bytes` at the end. The window (`t0` to `t1`) is read by the runner around `run_phase`. |
| 4 | `verify` | untimed | On each writer, for each saved checkpoint: allocate `zeros_like` buffers of the rank's own DTensor shards, then a `dcp.load` with no collective (`_load_state_dict` with `no_dist`) through a reader that names the failing shard file, in which the rank reads the checkpoint's `.metadata` and then the bytes of its own slices, which sit in its own `__<writer_index>_0.distcp` because the buffers have the save's `Shard(0)` layout; then compare each local shard's blake2b with the setup digest. A mismatch is wrong data, `verify_mismatch` (exit 4), and verify goes on to the next checkpoint. A read that fails is a storage fault, `scenario_error`. A checkpoint that does not decode after every read returned is judged by a fresh save of the rank's local shards into a `TemporaryDirectory` of the host's temp dir, loaded back the same way (`_decoded`): when it decodes, the checkpoint is wrong data, and when it fails too, DCP's `scenario_error` stands. No rank waits for another, so a rank judges its shards even when a peer is lost. Rank 0 then stats one checkpoint's shard files and every `.metadata` for the distinct-bytes bound. (DCP load steps as in torch `state_dict_loader.py`.) | Untimed. Each writer wrote its own `__<writer_index>_0.distcp` on its own node during the save, so the read of its own shard may come from that node's page cache. Only rank 0 writes `.metadata`, on node 0, so on every other node with a writer the first rank to read a checkpoint's `.metadata`, whichever rank of that node gets there first, reads it from the server; later readers on that node may get it from its page cache, as may every reader on node 0. Verify therefore mostly checks what each client wrote, not what the storage kept. |
| 5 | `teardown` | untimed | Destroys the process group (keeping the gloo backend alive past the destroy to avoid a GIL deadlock), then each writer lists each checkpoint directory (`os.scandir`) for its own shard files and, unless `keep=true`, unlinks them (rank 0 also `.metadata` and `.metadata.tmp`) and tries `rmdir` bottom-up, ignoring ENOENT and ENOTEMPTY. A checkpoint directory that does not exist gives no files, and any other listing error raises. | Untimed. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency (p50_ns, max_ns, mean_ns)` | Pooled op spans over all ranks and events; nearest-rank quantiles, exact up to and including 1,000,000 pooled samples (a log histogram above that). p50 needs 2 ops, p90 10, p99 100. | ns | Lower is better. Because ops end at collectives, every rank's op in one event lasts about as long as the job's save; `max_ns` is the slowest (rank, event) op across all events. The dashboard's headline is `p50_ns`, and its lead chart also draws each point's median of repeat `max_ns` as a ✕. With 5 events per rank, p90 needs at least 2 ranks and p99 at least 20. |
| `phases[].throughput_bps` | sum over ranks of on-disk bytes (the i-th writer's `__<i>_*.distcp` sizes, plus `.metadata` on rank 0, from `os.stat` inside the op) * 1e9 / wall_ns, where wall_ns = max over ranks of the phase window. | B/s | Higher is better. Aggregate rate of the whole job over all events. It includes DCP planning, collectives and the in-op stats of each writer's files, whose shard names come from the metadata `dcp.save` returned, so on a fast target it can be CPU- or network-bound rather than storage-bound. |
| `phases[].throughput_bps_lower` | bytes * 1e9 / (wall_ns + skew_bound_ns) | B/s | Conservative throughput that charges the start skew between ranks. |
| `phases[].logical_bytes` | sum over ranks of (local shard bytes * saves completed) | bytes | Equals the state dict size, `target_bytes` times the rank count, times `events`. `bytes` exceeds it by DCP's per-tensor serialization overhead and rank 0's `.metadata`. |
| `phases[].ops_per_s` | sum over ranks of ops * 1e9 / wall_ns | ops/s | Ops per second, including the ops of ranks that wait for the writers; divide by the rank count for job-wide checkpoints per second. |
| `phases[].straggler_ratio` | max over ranks of window_r / lower median window | ratio | Stays near 1 by construction in this synchronized benchmark; it cannot identify a slow rank. A slow rank shows up as higher op time on every rank. |
| `phases[].start_spread_ns, timing_quality` | timing_quality = degraded when 100 * skew_bound_ns > wall_ns | ns / label | Whether ranks started together; `degraded` means start skew is over 1 percent of the window. |
| `data_pattern` | `seeded:<seed>; distinct<=<n>`, n = bytes of one checkpoint's shard files plus every event's `.metadata`, which rank 0 stats in verify | label | Every event writes the same shard bytes, so at most n of the phase's bytes are distinct; storage that deduplicates or compresses can store about `events` times fewer bytes than `bytes`. A run that fails before the end of verify records `seeded:<seed>` alone. |
| `plan criterion aggregate across repeats` | min, median (lower median) or max of a metric over the plan's repeats | as the metric | The 256-rank plan `examples/plans/ckpt-70b-256.yaml` judges the median `throughput_bps` over 3 repeats against 10 GB/s. |

## Workloads it characterizes

- **Sharded (FSDP-style) training checkpoint save.** The code builds a dim-0 sharded DTensor state dict and saves it with DCP from every rank at once under `writers=all`, which is how sharded training writes checkpoints.
- **Large-model checkpoint qualification at job scale.** `examples/plans/ckpt-70b-256.yaml` saves a 140 GB bf16 state dict (70B params) over 256 ranks, `target_bytes=546875000` per rank, and judges aggregate throughput.
- **Many-writer create burst in one directory (inferred).** Every writer, every rank by default, creates its shard file in the same directory per event, which stresses directory metadata at high rank counts (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, one GPU each, as the one-node example of the benchmark page uses (`--ranks 8`, one GPU per rank), so 256 ranks.
- All defaults: `target_bytes=1GiB` per rank, bfloat16, lognormal, `max_tensor_share=0.05`, `events=5`, `durability=fsync`, `device=cuda`.
- Tensor count 57 comes from running `synthetic_model.sizes` with the defaults (seed 0) on the state dict of 256 GiB; per-rank bytes use the `ceil(n/256)` chunk per tensor.
- DCP defaults: one shard file per rank per save (one IO thread, one file per rank), plus `.metadata` on rank 0.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes * 8 | **256** |
| state dict size (job total) | target_bytes * 256 | **256 GiB (274,877,906,944 B)** |
| tensors | sizes(256 GiB, bf16, lognormal, 0, 0.05) | **57** |
| shard bytes per rank per save | sum over 57 tensors of ceil(n/256) * 2 B | **1,073,741,880 B (about 1 GiB) on ranks 0 to 254; 1,073,727,544 B on rank 255, because `torch.chunk` gives the last rank the remainder** |
| bytes per node per save | 8 * 1 GiB | **about 8 GiB** |
| files per save | 256 shard files + 1 .metadata | **257, all in one directory** |
| files total | 5 events * 257 | **1,285 files in 5 directories** |
| ops (rank saves) | 256 ranks * 5 events | **1,280** |
| logical bytes | 256 GiB * 5 | **1.25 TiB; free space needed about 1.25 TiB plus DCP overhead** |
| in-op metadata work per save, inside timed spans | per rank: DCP's local plan runs mkdir on the directory and stats .metadata; one shard-file create; a stat of its own shard file named by the metadata dcp.save returned (rank 0 also .metadata) | **per save 256 mkdir calls, 256 .metadata stats, 256 creates and 257 stats; over 5 saves 1,280 of each per-rank item** |
| collectives per op | DCP reduce_scatter (plan) + all_reduce (write results) + PRISM hub gather/broadcast | **3 job-wide gather-then-fan-out round trips per save (DCP plan: gather then scatter; DCP write results: gather then broadcast; PRISM hub: gather then broadcast), with rank 0 doing the global plan and the .metadata write on its own between them** |
| Shard per rank per save in `examples/plans/ckpt-70b-256.yaml` | target_bytes=546,875,000 B, 57 tensors, ceil(n/256) * 2 B per tensor | **546,875,056 B (about 547 MB) on ranks 0 to 254, 546,860,720 B on rank 255; 140 GB per save; 5 saves = 700 GB total** |
| Pass bar per node in `examples/plans/ckpt-70b-256.yaml` | 10 GB/s aggregate / 32 nodes | **about 0.31 GB/s per node average over the window (a threshold, not a measurement)** |

What scales with node count: the state dict and the bytes per save, because `target_bytes` is each rank's shard; shard files per directory; the mkdir and `.metadata` stats every rank's local plan makes on that directory; concurrent creates and fsyncs in one directory; the total stats of the ranks' own shard files named by the metadata `dcp.save` returned; collective fan-in at rank 0; and the size of rank 0's `.metadata`. What does not scale: each rank's shard, about 1 GiB at the default. An aggregate `throughput_bps` of X GB/s means about X/32 GB/s per node and X/256 per rank over the whole window. An op latency is the job's save time for one event. No number here is a measurement.
