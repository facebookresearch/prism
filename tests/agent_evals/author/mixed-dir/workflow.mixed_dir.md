# workflow.mixed_dir

## What it tests

`workflow.mixed_dir` measures how fast a job can fill one directory with a mix of large files and many small files, as a training job does at each checkpoint step.

## Why it matters

At each step a training job writes large checkpoint files and many small logs and metadata files into the same directory. Large files test bandwidth and small files test file creates and flushes. Timing them apart shows whether the small files slow the step down.

## What it does

One op is one large file or small log write.

- Each rank writes into its own directory.
- Phase `large` has one op per step, `steps` ops (default 10). One op writes one file of `large_size` bytes (default 64 MiB).
- Phase `small` has `small_per_large` ops per step (default 100). One op writes one log of `small_size` bytes (default 4 KiB).
- Each op creates its file, writes it, fsyncs it, and closes it.
- `duration_s` stops each phase after that many seconds instead of after its ops.
- After the phases, the run checks that every file holds the bytes written to it. A file that differs fails the run with exit 4.

## Reading the results

- The `large` phase's `throughput_bps` is large-file bytes written per second over all ranks.
- The `small` phase's `latency.p50_ns` and `p99_ns` are the time to create, write, and flush one small log, and its `ops_per_s` is logs per second.
- A bad result is a `small` phase whose total time is close to or above the `large` phase's, which means small files dominate the step.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run workflow.mixed_dir --target /tmp/prism-scratch --set steps=3 --set large_size=8MiB --set small_per_large=20
```

On one node with 8 ranks, as a 1 GiB checkpoint step with 1,000 logs, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.mixed_dir --target /mnt/shared/prism --set large_size=1GiB --set small_per_large=1000
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [data.write](data.write.md)
- [metadata.create](metadata.create.md)
- [checkpoint.torch_save](checkpoint.torch_save.md)
