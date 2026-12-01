# agent.append_log

## What it tests

`agent.append_log` measures how fast one client can add records to its own log file when every record must be on the storage before the next one is written.

## Why it matters

Agents and services keep event logs that must survive a crash. Each record is appended and flushed to the storage with fsync before the work goes on. The time of that flush sets how many events per second one client can record.

## What it does

One op is one fsynced record append.

- Setup opens one log file per rank in append mode, untimed.
- Each rank writes only its own log.
- One op appends one record of `record_size` bytes (default 512) and fsyncs the log. Each rank runs `records_per_rank` ops (default 10,000) in one measured phase, `append`.
- `duration_s` stops the phase after that many seconds instead of after `records_per_rank` records.
- After the phase, the run checks that each log holds exactly one record per op. A log that differs fails the run with exit 4.

## Reading the results

- `phases[].latency.p50_ns` and `p99_ns` are the time to append and flush one record. This is the main number.
- `phases[].ops_per_s` is records per second over all ranks.
- `phases[].throughput_bps` is record bytes written per second. With small records it is low even on fast storage.
- A bad result is a p99 far above the p50, which means some flushes stall.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run agent.append_log --target /tmp/prism-scratch --set records_per_rank=1000
```

On one node with 16 ranks, each appending for 60 s, from the repository root:

```bash
prism launch --ranks 16 -- prism run agent.append_log --target /mnt/shared/prism --set records_per_rank=1000000 --set duration_s=60
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [coord.append](coord.append.md)
- [agent.session](agent.session.md)
- [data.write](data.write.md)
