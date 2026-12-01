# workflow.atomic_save

## What it tests

`workflow.atomic_save` measures how long it takes to save a file the crash-safe way: write a temporary file, flush it, and rename it over the old file.

## Why it matters

Training jobs, editors, and tools save state files this way, so a crash leaves either the old file or the new one, never half of one. Each save pays for a file create, a full write, a flush to the storage, and a rename. On shared storage the flush and the rename can cost more than the write.

## What it does

One op is one save by temp file and rename.

- Each rank saves its own file. Ranks never touch each other's files.
- One op creates `<name>.tmp`, writes `file_size` bytes into it (default 1 MiB), fsyncs it, closes it, and renames it over `<name>`. Each rank runs `saves_per_rank` ops (default 100) in one measured phase, `save`.
- `duration_s` stops the phase after that many seconds instead of after `saves_per_rank` saves.
- After the phase, the run checks that each saved file holds exactly the bytes of the last save. A file that differs fails the run with exit 4.

## Reading the results

- `phases[].latency.p50_ns` and `p99_ns` are the time of one whole save. This is the main number.
- `phases[].ops_per_s` is saves per second over all ranks.
- `phases[].throughput_bps` is file bytes written per second.
- A bad result is a save that takes much longer than writing the same bytes with `data.write`, which means the flush or the rename is slow.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run workflow.atomic_save --target /tmp/prism-scratch --set saves_per_rank=20
```

On one node with 8 ranks, each saving a 64 MiB file, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.atomic_save --target /mnt/shared/prism --set file_size=64MiB --set saves_per_rank=50
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [data.write](data.write.md)
- [metadata.rename](metadata.rename.md)
- [checkpoint.torch_save](checkpoint.torch_save.md)
