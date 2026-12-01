# selftest.sleep

## What it tests

`selftest.sleep` checks that the runner and its timing work, with no storage involved. Each operation only sleeps, so the expected results are known in advance, and the run fails when its sleeps take the wrong time.

## Why it matters

Every PRISM number depends on the runner starting the ranks together and timing each operation correctly. Before you trust results from a new cluster, launcher, or network, run this benchmark there. If it shows wrong timings, no storage result from that setup is reliable.

## What it does

One op is one sleep.

- One op sleeps `sleep_ns` nanoseconds (default 1,000,000, which is 1 ms). Each rank runs `ops` ops (default 1000), so the default phase lasts about 1 s.
- The run has one measured phase, `sleep`. `warmup_ops` above 0 (default 0) adds a `warmup` phase before it.
- No file is read or written. `bytes_per_op` (default 0) makes each op report bytes it does not move, to test the throughput math.
- `straggler_rank` and `straggler_sleep_ns` make one rank slower, to test the straggler metrics.
- `fail_rank` makes one rank fail its first measured op, to test failure handling.
- `require`, such as `fio,torch`, checks those requirements on every rank in setup.
- `duration_s` stops each rank once that many seconds have passed or after `ops` ops, whichever comes first. Raise `ops` well above what the storage finishes in `duration_s` for a time-bound run.
- After the phases, each rank compares its median op with the sleep it asked for, `sleep_ns` plus `straggler_sleep_ns` on the straggler rank. More than `tolerance_ns` apart (default 100,000, which is 100 µs) fails the run with exit 4 and kind `verify_mismatch`, naming the rank. PRISM's sleep spins on the clock for its last 200 µs, so on a healthy host the median op is a few microseconds over.
- The target directory is still required. The runner makes and removes its work directory there.

## Reading the results

- `phases[].latency.p50_ns` should be close to `sleep_ns`. The excess is the timer and scheduler overhead of the host.
- `phases[].ops_per_s` should be close to the rank count times 10**9 divided by `sleep_ns`. It counts the harness's sleeps, not storage work, so the `sleep` phase has no answer clause, scaling table, or side-by-side row.
- `phases[].start_spread_ns` is how far apart the ranks started. `skew_bound_ns` bounds the clock error. `timing_quality` is `good` when the skew bound is at most 1 percent of the phase.
- `timing.barrier_spread_ns` shows how far apart the ranks leave the barrier. `timing.rtt_p99_ns` describes the round trips to other clock domains ([Calibration](../../../../docs/timing-protocol.md#calibration)).
- With a straggler set and `duration_s` null, `phases[].straggler_ratio` should rise above 1. Under `duration_s`, when every rank ended before the stonewall, it compares durations and rises above 1 as without `duration_s`. While a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so it rises above 1 only in a run of 3 or more ranks whose straggler ran until the stonewall. Read `per_rank[].ops` to find the straggler then.
- A `verify_mismatch` exit means that rank's sleeps took the wrong time, for example because its ranks waited for a CPU. On a 184-CPU host, 16 ranks pinned to one CPU failed this way and 8 did not. A large start spread or `degraded` timing on a run of a second or more is also bad. Fix either before you run storage benchmarks on the same setup.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. The dashboard's charts show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run selftest.sleep --target /tmp/prism-scratch
```

On one node with 8 ranks, one of them slow, from the repository root:

```bash
prism launch --ranks 8 -- prism run selftest.sleep --target /tmp/prism-scratch --set straggler_rank=3 --set straggler_sleep_ns=500000
```

Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script. `prism env --calibrate --json` measures the timing of a launch without running a benchmark.

## Related

- [metadata.create](metadata.create.md)
- [fio.job](fio.job.md)
- [data.write](data.write.md)
