# checkpoint.torch_save: Whole-checkpoint save with torch.save, one file per writer

Each writer rank saves a seeded synthetic state dict with `torch.save` into a new file, applies fsync by default, and the benchmark times every whole save.

The [benchmark page](../../src/prism_bench/scenarios/docs/checkpoint.torch_save.md) is the reference for running this benchmark.

## What it measures

How long a whole-model checkpoint save into a single file takes, from open through serialization, the write-back and the commit (fsync then close by default). Under `writer=rank0` it is one client saving alone; under `writer=all_ranks` every rank saves its own file at the same time, so it shows how save time degrades under concurrent large-file creates and streaming writes.

**One op:** one rank's save of a whole checkpoint file

- One op: `open(path, O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC)`, `torch.save(state, f)` through a buffered Python file object over that fd (many `write(2)` calls), the file object's flush and close with the fd left open (`closefd=False`), then `fsync(fd)` + `close(fd)` for `durability=fsync`, then `stat(path)` for the byte count. All of it sits between the two clock reads of `rec.op`.
- Op i of rank r writes `<target>/prism-checkpoint/<run_id>/ckpt-<i>/rank<r>.pt`, a new file per event, so nothing is overwritten and the target needs `events` x checkpoint size of free space per writer.
- The state dict is a flat dict of 1-D tensors named `layer0000.weight` and up, whose sizes are drawn lognormal (median a quarter of the cap) or uniform, each capped at `max_tensor_share` of `target_bytes`, with seeded `torch.randn` values in 65536-element blocks.
- At the defaults the state dict holds 57 tensors of `bfloat16`, 1 GiB (1073741824 bytes) in all, the largest 53687090 bytes, the cap of 5 percent of `target_bytes` rounded down to whole elements. These counts come from running `synthetic_model.sizes(1073741824, torch.bfloat16, "lognormal", 0, 0.05)`.
- No torch.distributed process group starts; the ranks only meet at PRISM's own barriers around the phase. Each writer runs its `events` saves back to back with no barrier between events (`synchronized=False`).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Whole-checkpoint save with torch.save, one file per writer](figures/map/checkpoint.torch_save.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Whole-checkpoint save with torch.save, one file per writer](figures/story/checkpoint.torch_save.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Whole-checkpoint save with torch.save, one file per writer](figures/seq/checkpoint.torch_save.svg)

## Runs on

**CPU or GPU.** The default `device=cuda` moves the state dict to GPU `cuda:<LOCAL_RANK % device_count>` in setup, so each save starts from GPU memory and copies each tensor to the host inside the op; `device=cpu` keeps it in host memory and needs no GPU. The file calls are the same in both cases.

- `torch` is the only declared requirement (`requires = {"torch"}`); `prism describe` prints `"requires": ["torch"]`.
- GPU: needed only for `device=cuda` (the default). Setup on every rank, writer or not, calls `torch.cuda.device_count()`, raises `RequirementMissing` (exit 3, `missing_dependency`) when it is 0, and otherwise makes `cuda:<LOCAL_RANK % device_count>` the current device. The campaign planner adds a `gpu` requirement for jobs whose params parse to `device=cuda`.
- GPU code path: `t.to(device)` in setup (untimed), then `torch.save` of CUDA tensors inside the op span. `torch.save` copies each GPU tensor to host memory as it writes the file, so with `device=cuda` the device-to-host copy is part of every timed save, as the scenario's docstring and the benchmark page say.
- No fio, git, conda, root or `direct_io` requirement. IO is always buffered (`IoMode.BUFFERED`); there is no O_DIRECT option.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Every rank first sets its torch intra-op and inter-op thread counts to its share of its node's CPUs (a gather and a broadcast over all ranks), records `io_mode=buffered`, the durability and `data_pattern=seeded:<seed>`, and under `device=cuda` checks for a GPU and makes `cuda:<LOCAL_RANK % device_count>` current. Writer ranks only: create every `ckpt-<i>` directory with `makedirs`, raise the open-file limit under `durability=none`, build the state dict on the CPU, take a blake2b digest of each tensor, and move the tensors to the device. | Everything here is outside any timed span. Non-writer ranks under `writer=rank0` return after the device check, holding no tensors. |
| 2 | `prepare` | untimed | The runner brings files under the workdir and files named by `cache_files` to the phase's cache policy (default `as-is`: stat only; the first rank of each node lists the workdir `<target>/prism-<run_id>` and stats each file it finds), then all ranks meet at a barrier and agree that no rank failed before `t0`. | The checkpoint files live under `<target>/prism-checkpoint/<run_id>`, outside the workdir, and the scenario names no `cache_files`, so this step touches none of them. |
| 3 | `save` | timed | Window: `t0` read just before `run_phase`, `t1` just after it returns. Op span (one per event): open with O_TRUNC, `torch.save` (pickle and zip serialization with a CRC-32 of every record, CPU work on the one calling thread, and the device-to-host copy under `device=cuda`), buffered writes, flush, `fsync`+`close` (or `close`, or nothing), and `stat` for the byte count. | Under `durability=none` the fd close is deferred until after `t1` and before the closing barrier. `set_logical_bytes` and the loop bookkeeping run outside op spans but inside the window. Non-writer ranks return at once, so their window is empty, and under `writer=rank0` the phase sets `ops_vary`, because `events` is then rank 0's op count and not every rank's. |
| 4 | `verify` | untimed | Each writer `torch.load`s every file it saved to the CPU (`weights_only=True`) and compares every tensor's blake2b digest with the setup digests. A mismatch is wrong data, `verify_mismatch` (exit 4). The load reads through an fd that verify opens and closes itself, and a read or close that fails is a storage fault, `scenario_error`. A file that does not decode after every read returned is judged by a fresh save of the same state into a `BytesIO`, decoded the same way (`_decoded`): when it decodes, the file is wrong data, and when it fails too, the decode's `scenario_error` naming the path stands. Then rank 0 stats its first file and records its size as the distinct-bytes bound of `data_pattern`. | Untimed. The load follows the save on the same client, so it mostly reads pages this client just wrote, which may still sit in its page cache: it mostly checks what the client wrote, not what the storage kept. |
| 5 | `teardown` | untimed | Unless `keep=true`, each rank unlinks its own files, then tries `rmdir` on each `ckpt-<i>`, the run directory and `prism-checkpoint`, ignoring ENOENT and ENOTEMPTY so the last rank removes them. A rank that saved nothing only tries the run directory and `prism-checkpoint`. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency (p50_ns, p90_ns, p99_ns, p999_ns, max_ns)` | Per op: `now_ns()` at exit minus `now_ns()` at entry of `rec.op`. Pooled over all ranks' ops; nearest-rank quantiles, exact up to the histogram threshold. | ns | Lower is better. `max_ns` is the slowest whole save, including the commit. The graphs page headline is `latency_max_ns`, lower is better, read with the params held at `writer=all_ranks` and `device=cpu`. So the headline charts neither the default `writer=rank0` nor the default `device=cuda`. The graphs page's lead chart puts `latency_max_ns` for `rank0` and `all_ranks` side by side. The answer line, the run page's default chart, and the side-by-side row lead with p50. A quantile needs enough samples: p50 needs 2, p90 10, p99 100, p999 1000, so the default `writer=rank0, events=5` gives only p50 and max. |
| `throughput_bps` | `sum(bytes over ranks) * 1e9 / wall_ns`, where each op's bytes are `os.stat(path).st_size` of the saved file and `wall_ns = max(t1 - t0)` over ranks. | bytes/s | Higher is better. Aggregate over all writers for the whole phase window, so it includes the slowest rank. Under `writer=rank0` it is one client's save rate whatever the rank count. |
| `throughput_bps_lower` | `sum(bytes) * 1e9 / (wall_ns + skew_bound_ns)` | bytes/s | A conservative bound that charges the ranks' start skew to the window. |
| `ops_per_s` | `sum(ops) * 1e9 / wall_ns` | saves/s | Whole-checkpoint saves per second across all writers. Shown as `ops/s` in reports. |
| `logical_bytes` | Per rank `logical_bytes(state) * saved` (sum of tensor `nbytes`), summed over ranks. | bytes | The tensor payload. `bytes - logical_bytes` is the file format's overhead (pickle and zip records). |
| `straggler_ratio` | max over ranks of `(t1 - t0) / lower median duration of ranks with ops`; a rank with 0 ops counts 1.0. | ratio | 1.0 means every writer finished together. Meaningful under `writer=all_ranks`; under `rank0` it is 1.0 by construction. |
| `wall_ns / timing_quality / concurrency_ratio` | `wall_ns = max(t1 - t0)`; `timing_quality = degraded` when `100 * skew_bound_ns > wall_ns`; `concurrency_ratio = max(0, min(active of working ranks) - skew) / (wall + skew)`. | ns / label / ratio | `degraded` means start skew is over 1 percent of the window, so aggregate rates are less certain. Idle ranks under `rank0` are skipped by the overlap rule. |
| `data_pattern` | `seeded:<seed>; distinct<=<n>`, where `n` is `st_size` of rank 0's first saved file, read in verify after its files pass. | label | At most `n` of the phase's `bytes` are distinct (but for the GPU name in each file's header), because every save writes the same seeded state dict. A run that fails before that stat records `seeded:<seed>` alone. |
| `repeats` | A plan criterion reduces a metric over the job's repeats with `aggregate: min \| median \| max`. | as the metric | `examples/plans/torch-save-rank0.yaml` judges `latency.max_ns <= 60 s` with `aggregate: max`, so the worst repeat decides. |

## Workloads it characterizes

- **Data-parallel training checkpoint, rank 0 writes.** Every rank holds the same model and one rank saves it while the GPUs wait; `writer=rank0` is this case and the default.
- **Every rank saving its own full file at once (checkpoint burst).** `writer=all_ranks` creates one file per rank in the same `ckpt-<i>` directory at the same time, like jobs where each rank dumps its own state at the same step (inferred).
- **Single-file model export or weight snapshot.** One `torch.save` of a flat state dict into one file is also how final or periodic weight snapshots are often written (inferred).
- **Not covered.** Sharded saves through `torch.distributed.checkpoint` are `checkpoint.dcp_save`; reading a checkpoint back is `checkpoint.torch_load`.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks. 8 is the site interview's default for `launch.ranks_per_node` when the partition's GPU count is not known (one rank per GPU on an 8-GPU node).
- Defaults: `target_bytes=1 GiB`, `events=5`, `dtype=bfloat16`, `durability=fsync`, `writer=rank0`; the `all_ranks` column only changes `writer`.
- File bytes are slightly above logical bytes because of the format overhead; the table counts logical bytes only.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| writer ranks (rank0 / all_ranks) | 1 / 32 x 8 | **1 / 256** |
| files written (rank0 / all_ranks) | 1 x 5 / 256 x 5 | **5 / 1280** |
| files per ckpt-<i> directory (all_ranks) | one per rank | **256** |
| logical bytes saved (rank0 / all_ranks) | 5 x 1 GiB / 1280 x 1 GiB | **5 GiB / 1280 GiB (1.25 TiB)** |
| bytes per node (all_ranks) | 8 ranks x 5 x 1 GiB | **40 GiB** |
| free space needed until teardown (all_ranks) | all 1280 files stay until teardown | **about 1.25 TiB plus overhead** |
| latency samples (rank0 / all_ranks) | ops pooled over ranks | **5 (p50, max) / 1280 (p50 to p999)** |
| untimed peak host memory per node (all_ranks, device=cpu, events=5) | per rank: 1 GiB state dict plus up to two loaded copies in verify, so about 3 GiB; 8 ranks x 3 GiB | **about 24 GiB per node plus the Python and torch baseline; under device=cuda about 2 GiB per rank in verify, about 16 GiB per node** |

Under `writer=rank0` nothing scales with node count: 255 ranks sit idle and the result is one client's save of 5 x 1 GiB. Under `writer=all_ranks` the work scales with ranks: up to 256 concurrent streams contend for the storage's write bandwidth, for metadata in the shared `ckpt-<i>` directory, and for the network out of each node (8 streams per node). The ranks do not wait for each other between saves, so the number of writers active at once falls as fast ranks finish; read `concurrency_ratio` and `straggler_ratio` beside the latencies. An aggregate `throughput_bps` of X GB/s means about X/32 GB/s per node and X/256 per rank, and it is a fixed-work rate that includes the slowest rank. Comparing `latency.max_ns` between `rank0` and `all_ranks` shows the cost of every rank saving at once only as far as the ranks stayed in step. These are arithmetic from defaults, not measurements.
