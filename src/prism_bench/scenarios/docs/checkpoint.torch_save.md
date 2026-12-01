# checkpoint.torch_save

## What it tests

`checkpoint.torch_save` measures how long it takes to save a model checkpoint as one file per writer, the way data-parallel training saves.

## Why it matters

Training saves checkpoints so a job can resume after a failure. In data-parallel training, every rank holds the same model, and usually one rank writes it. The GPUs wait during the save, so a slow save costs training time at every checkpoint.

## What it does

One op is one rank's save of a whole checkpoint file.

- Setup first sets each rank's torch thread counts, intra-op and inter-op, to its share of the node's CPUs, untimed. Each CPU splits evenly over the node's ranks whose affinity masks hold it, and a rank's share is the sum of its parts of the CPUs of its mask. Ranks whose strictest cgroup CPU quota is set in one cgroup, as for the ranks of one `prism launch` in a container with a CPU limit, have their shares scaled down to fit its CPUs together. A looser quota above that one plays no part, so ranks in sibling cgroups can together start more threads than a parent quota holds. So 2 ranks bound to CPUs 0 and 1 get 1 thread each, and 2 ranks bound to CPUs 2 to 9 get 4 each. Each share is rounded down and is at least 1, so the ranks confined to a set of CPUs run more threads than it has CPUs only through ranks whose share is under 1. Under `writer=rank0` rank 0 saves alone and keeps its share, since `torch.save` writes mostly from one thread. Without it, torch starts one thread per host core in every rank, so the ranks of a node would contend for its CPUs inside every op, most of all under `device=cpu`. Each rank keeps the counts in its raw file `<run_id>-checkpoint/r<rank>-save.json` beside the record, which [metrics.md](../../../../docs/metrics.md#checkpoint-thread-counts) describes.
- Setup builds a synthetic model state dict on the CPU, untimed. It holds `target_bytes` of tensor data (default 1 GiB, a quick-run size well below most real checkpoints) of `dtype` (default `bfloat16`), in tensors whose sizes follow `tensor_size_distribution` (default `lognormal`). No tensor holds more than `max_tensor_share` of the total (default 0.05).
- The values are seeded, so every rank and every run with the same params holds the same bytes. Every save writes the same file bytes too, `ckpt-1/rank0.pt` the same as `ckpt-0/rank0.pt`, so storage that deduplicates data can keep one copy of all the files. Under `writer=all_ranks` and `device=cpu`, `rank1.pt` holds the same bytes as `rank0.pt`. Under `device=cuda` each file also names the GPU its tensors came from, `cuda:<n>`, in its pickled header, so the files of ranks on different GPUs differ in those few bytes.
- `device=cuda` (the default) moves the state dict to the rank's GPU first, untimed, so each save starts from GPU memory, as the save of a training job does. The rank's GPU is its local rank modulo the number of GPUs torch sees. When torch sees no GPU, the run fails with exit 3 and `missing_dependency`. `device=cpu` keeps it in host memory.
- `torch.save` copies each GPU tensor to host memory as it writes the file, so under `device=cuda` each op includes that device-to-host copy, as each op of `checkpoint.dcp_save` does. Under `device=cpu` an op holds no copy. The record names the device in `params.device`, and a `cuda` and a `cpu` result of one target differ by the copy, so compare storage only between results of one device.
- One op, one save event, runs `torch.save` into one file, runs the `durability` action (default `fsync`), and reads the file size. Under `durability=none` every saved file stays open until the phase ends, so setup raises the soft open-file limit, `RLIMIT_NOFILE`, to fit `events` of them beside the descriptors the rank holds and a margin of 64, and fails with exit 2 and `validation` before any op when the hard limit is lower or the raise is refused. Each writer runs `events` ops (default 5) back to back in one measured phase, `save`. Op i of rank r writes `<target>/prism-checkpoint/<run_id>/ckpt-<i>/rank<r>.pt`, a new file, so each save writes its own checkpoint, and the target needs `events` times the checkpoint size of free space.
- Verify judges a file that it cannot decode by a fresh save of the same state into memory, decoded the same way. When the fresh save decodes, the file read back wrong, as when the storage lost or cut the write, and the run fails with exit 4 and `verify_mismatch`, as `<path> does not decode, but a fresh save of the same state does`, with the decode's error after it. When a read of the file failed, or the fresh save fails too, as when torch cannot decode its own output, the run fails with exit 4 and `scenario_error`. Only on that failure path, the fresh save holds the saved bytes and a decoded copy in memory, and a host that runs out of memory there fails the run with `scenario_error`.
- `writer=rank0` (the default) has only rank 0 build the state dict and save. The other ranks are idle. Each does nothing in the phase and reports 0 bytes and 0 ops, and its near-empty window still counts in `wall_ns`. `writer=all_ranks` has every rank save its own file at once.
- No torch.distributed process group starts. PRISM's own barriers start and end the phase.
- Verify loads each saved file to the CPU, untimed, and compares every tensor's blake2b digest with the built state dict. A mismatch fails the run with exit 4. The load reads through the page cache right after the save, so it mostly reads the pages this client just wrote. It checks what the client wrote, not what the storage kept. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- Setup and verify each end where every rank waits for the slowest. PRISM finds a host that dies there through its network link to the hub, as `docs/timing-protocol.md` describes.
- Teardown deletes the checkpoint unless `keep=true`.

## Reading the results

- `phases[].latency.p50_ns` and `latency.max_ns` give the typical and the slowest save, including the commit. Percentiles need at least 2 saves in all, so `events=1` under `writer=rank0` gives only `max_ns`. The answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with this p50, one clause per `writer`.
- `phases[].throughput_bps` uses the file bytes on disk. `phases[].logical_bytes` is the tensor bytes, so `bytes` minus `logical_bytes` is the file format's overhead.
- `phases[].ops_per_s` is saves per second.
- `data_pattern` is `seeded:<seed>; distinct<=<n>`, where `n` is the size of rank 0's first saved file, which rank 0 reads in verify after its files pass, so a run that fails before then, or whose stat of that file fails, records `seeded:<seed>` alone. At most `n` of the phase's `bytes` are distinct, but for the GPU name in the header of each file saved from another GPU than rank 0's, so on storage that deduplicates or compresses data, `throughput_bps` can count `events` times the writers more bytes than the storage stored. `scenario_version` 6 records the bound, and its ops and bytes are those of version 5.
- Under `writer=rank0`, the record makes no scale claim for `target_bytes` and `events`, because rank 0 alone saves at any rank count. Under `writer=all_ranks`, both are per rank, because every rank saves `events` files of `target_bytes`.
- With `writer=all_ranks`, `phases[].straggler_ratio` shows how far the slowest writer lags.
- `phases[].start_spread_ns` and `timing_quality` say whether the ranks started together.
- A bad result is a save rate far below `data.write` with large files on the same target, or a large slowdown when every rank writes at once.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank on the CPU. This needs the torch extra (`pip install '.[torch]'` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run checkpoint.torch_save --target /tmp/prism-scratch --set device=cpu --set target_bytes=64MiB
```

On one GPU node with 8 ranks, every rank saving its own 4 GiB file, from the repository root:

```bash
prism launch --ranks 8 -- prism run checkpoint.torch_save --target /mnt/shared/prism --set writer=all_ranks --set target_bytes=4GiB
```

This needs torch and a GPU per rank. `/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same line on every rank through the site's Slurm launch script. Setup builds and hashes about 1 GiB of tensors per 4.4 s on one core (measured with torch 2.15.0: 2.9 s to build, 1.4 s to hash), so a 20 GiB state dict takes about 90 s before the first phase starts.

## Related

- [checkpoint.torch_load](checkpoint.torch_load.md)
- [checkpoint.dcp_save](checkpoint.dcp_save.md)
- [data.write](data.write.md)
