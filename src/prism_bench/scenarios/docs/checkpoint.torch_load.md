# checkpoint.torch_load

## What it tests

`checkpoint.torch_load` measures how long it takes every rank to load a model checkpoint onto its own device, the way data-parallel training resumes.

## Why it matters

When a data-parallel job restarts, every rank loads the same checkpoint at the same moment. On shared storage, that is many clients reading one large file at once. The job cannot train until the slowest rank has loaded, so the load time adds to every restart.

## What it does

One op is one rank's load of a whole checkpoint file.

- Setup first sets each rank's torch thread counts, intra-op and inter-op, to its share of the node's CPUs, untimed. Each CPU splits evenly over the node's ranks whose affinity masks hold it, and a rank's share is the sum of its parts of the CPUs of its mask. Ranks whose strictest cgroup CPU quota is set in one cgroup, as for the ranks of one `prism launch` in a container with a CPU limit, have their shares scaled down to fit its CPUs together. A looser quota above that one plays no part, so ranks in sibling cgroups can together start more threads than a parent quota holds. So 2 ranks bound to CPUs 0 and 1 get 1 thread each, and 2 ranks bound to CPUs 2 to 9 get 4 each. Each share is rounded down and is at least 1, so the ranks confined to a set of CPUs run more threads than it has CPUs only through ranks whose share is under 1. Without it, torch starts one thread per host core in every rank, so the ranks of a node would contend for its CPUs inside every op, most of all under `device=cpu`. Each rank keeps the counts in its raw file `<run_id>-checkpoint/r<rank>-load.json` beside the record, which [metrics.md](../../../../docs/metrics.md#checkpoint-thread-counts) describes.
- Setup builds the same seeded state dict as `checkpoint.torch_save` and saves it once per load event, untimed: `target_bytes` of tensors (default 1 GiB) of `dtype` (default `bfloat16`). The writing ranks save event i's copy to `<target>/prism-checkpoint/<run_id>/ckpt-<i>`, with the file names `checkpoint.torch_save` uses, so the target needs `events` times the checkpoint size of free space. They fsync each file before they close it, so a cold drop can evict every page. Each writing rank then reads the file back, untimed, for its blake2b digest. That read likely comes from the page cache, so a digest that differs later shows only that the bytes changed since setup read them back, not what the storage first stored. A read back that fails fails the run with exit 4 and `io_error`.
- `checkpoint_dir` points at a checkpoint that an earlier run kept, so setup skips the save, and every event loads it. It needs the params that saved it, and the run never deletes it. A `checkpoint_dir` on another mount than `--target`, directly or through a symlink, fails setup with exit 2 and `context_conflict`, naming both mounts, before it reads the checkpoint, because the record names the target's filesystem as the one the loads read. When only some ranks find it on another mount, every rank fails with the lowest such rank's error. With `cache=cold`, it needs `events=1`, because only the first load of one checkpoint reads it cold. Other values fail with exit 2 and `validation`.
- Before the phase, the runner sets the page cache to `cache` for every event's file. `cold` (the default) drops each file from the cache and fails with exit 3 and `cache_not_cold` when it cannot, as on tmpfs. No load reads another event's file, so every load reads its file cold. It drops only the client's page cache, so a file server or storage device may still cache the checkpoint that setup just wrote.
- One op, one load event, opens its event's file, runs `torch.load` with `weights_only=True` onto the rank's device, waits for the GPU copy to finish under `cuda`, and reads the file size. The measured phase, `load`, runs `events` ops (default 5) per rank.
- Before each load from the second on, the rank frees the previous state dict after judging it. The free runs outside the op but inside the phase window, because keeping every load until verify would take memory that grows with `events`. Rule I4 of `REVIEW.md` in the repository allows this kind of work between ops, so `wall_ns`, `ops_per_s`, and `throughput_bps` include the frees, and `latency` does not. A later load may reuse memory that a free gave back, so only the file is cold, not the memory. Whether it does depends on the memory allocator and the tensor sizes.
- A failed load fails the run with exit 4 and `scenario_error`. If an earlier load's judgment found wrong data, a `verify_mismatch` leads the record and the failed load's error follows it. An error of torch or DCP says nothing of the bytes the load read, so after a failed load each rank reads the files it saved for that checkpoint again, untimed, and compares their blake2b digests with the ones setup took. A file whose bytes changed, as when the storage lost or cut the write, fails the run with exit 4 and `verify_mismatch`, as `<path> changed since setup read it back (blake2b)`, with the load's error after it. A `checkpoint_dir` has no saved-file digests to check after a failed load. A close of the checkpoint file that the storage fails after the load fails the run with exit 4 and `io_error`, as `close of <path> raised EIO`.
- `writer=rank0` (the default) has every rank load the one file rank 0 saved. Local rank 0 counts its bytes once per node, which assumes that the ranks on one node read it through that node's page cache, so the storage serves it about once per node. Ranks that do not share one page cache, as on a mount that bypasses the page cache or with one client per container, can each make the storage send the whole file, up to the ranks per node times the bytes counted. `writer=all_ranks` has each rank load its own file.
- `device=cuda` (the default) loads onto the rank's GPU. The rank's GPU is its local rank modulo the number of GPUs torch sees. When torch sees no GPU, the run fails with exit 3 and `missing_dependency`. `device=cpu` loads into host memory.
- No torch.distributed process group starts.
- Verify first reads the file of each load again, untimed, on the rank that saved it, and compares its digest as after a failed load. A file whose bytes changed fails the run even when its load returned. The phase judges the decoded state of each load but the last right after its op. The judgment compares the tensors with setup's blake2b digests, copying them to the CPU under `cuda`. This [judging](../../../../docs/timing-protocol.md#judging-reads-between-ops) is outside `latency` and counts in the window's `wall_ns`, `ops_per_s` and `throughput_bps`. A rank holds one state dict between loads. Verify judges only the last load after it rereads the saved files. After judging the last load, verify raises the first digest error kept from the phase, such as a failed allocation. If a tensor differs, the run exits 4 with `verify_mismatch`. The error names the load and its file, as in `load 3 of <path> differs from the seeded state dict`. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- Setup and verify each end where every rank waits for the slowest. PRISM finds a host that dies there through its network link to the hub, as `docs/timing-protocol.md` describes.
- Teardown deletes the checkpoints that setup saved unless `keep=true`.

## Reading the results

- `phases[].latency.p50_ns` and `latency.max_ns` give the typical and the slowest load over every rank's events. The job waits for the slowest. Percentiles need at least 2 loads in all, so `events=1` on one rank gives only `max_ns`. The answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with this p50, one clause per `writer`.
- `phases[].latency` may mix loads into fresh memory with loads into memory that a free gave back, as "What it does" describes.
- `phases[].throughput_bps` uses the file bytes on disk. Under `writer=all_ranks` it sums every rank's file. Under `writer=rank0` it counts the file once per node, on local rank 0, and the other ranks report 0 bytes. When the node's ranks do not share one page cache, that is a lower bound on what the storage sent. On NFS, `phases[].client[].calls.READ.bytes_recv`, or `READ_PLUS` from an NFSv4.2 server, holds what each node received, and on Lustre `phases[].client[].llite.read_bytes.bytes` what each node read, as [metrics.md](../../../../docs/metrics.md#nfs-client-counters) describes.
- `phases[].logical_bytes` is the tensor bytes every rank loaded, so under `writer=rank0` it is about the ranks per node times `bytes`.
- Setup saves the same file bytes for every event and every writer, so `data_pattern` is `seeded:<seed>; distinct<=<n>`, where `n` is the size of the file rank 0 loads, which rank 0 reads in verify after its loads and the files it saved pass. A run that fails before then, or whose stat of that file fails, records `seeded:<seed>` alone, and the cold preparation, the load, or verify reports the fault. At most `n` of the phase's `bytes` are distinct, so storage that deduplicates data can serve every load from one copy, such as from its own cache. Under `writer=rank0`, a `checkpoint_dir` gives the same bound, since every load reads its one `rank0.pt`. Under `writer=all_ranks` with a `checkpoint_dir`, the run did not write the files, so `data_pattern` is `seeded:<seed>` alone. `scenario_version` 6 records the bound, and its ops and bytes are those of version 5.
- `phases[].ops_per_s` is loads per second.
- Under `writer=rank0`, the record makes no scale claim for `target_bytes` and `events`, because the bytes count once per node at any rank count.
- `phases[].straggler_ratio` shows how far the slowest rank lags the median.
- The `load` phase's `cache.residency_before_pct` confirms the files were cold. Under `cold` it must be at most 1 percent.
- A bad result is a load time that grows with the node count under `writer=rank0`, where each added node adds one client that reads the file. More ranks on one node add page-cache readers, not storage clients. The record does not say whether the storage, the network, or the clients set that growth. A `data.read` run of one large file at the same node counts, and a run with the file on node-local disk, show which share is the storage's.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.
- In `scenario_version` 9, the judgments between loads make `wall_ns`, `ops_per_s` and the throughput fields incomparable with version 8. A clean run keeps the same `ops`, `bytes`, `logical_bytes` and `data_pattern`.

## Run it

On a laptop, one rank on the CPU. This needs the torch extra (`pip install '.[torch]'` from the repository root) and a disk target, not tmpfs:

```bash
mkdir -p /tmp/prism-scratch
prism run checkpoint.torch_load --target /tmp/prism-scratch --set device=cpu --set target_bytes=64MiB
```

On one GPU node with 8 ranks loading one 4 GiB file, from the repository root:

```bash
prism launch --ranks 8 -- prism run checkpoint.torch_load --target /mnt/shared/prism --set target_bytes=4GiB
```

This needs torch and a GPU per rank. `/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same line on every rank through the site's Slurm launch script, with a target that every node mounts. Setup builds and hashes about 1 GiB of tensors per 4.4 s on one core (measured with torch 2.15.0: 2.9 s to build, 1.4 s to hash), so a 20 GiB state dict takes about 90 s. Setup then saves its `events` copies at the target's write rate.

## Related

- [checkpoint.torch_save](checkpoint.torch_save.md)
- [checkpoint.dcp_load](checkpoint.dcp_load.md)
- [checkpoint.dcp_load_full](checkpoint.dcp_load_full.md)
- [data.read](data.read.md)
