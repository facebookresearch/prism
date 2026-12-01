# selftest.sleep: A stopwatch check for the harness

Every rank runs ops that only sleep a known time, so the runner's launch, timing and failure handling can be checked with no storage I/O in any timed op.

The [benchmark page](../../src/prism_bench/scenarios/docs/selftest.sleep.md) is the reference for running this benchmark.

## What it measures

It measures the harness, not storage. Each op asks the host to sleep `sleep_ns` and the recorder times that sleep, so the expected latency and rate are known in advance. Any gap between asked and measured time is timer, scheduler or CPU contention overhead of the host. The run fails if any rank's median op differs from its requested sleep by more than `tolerance_ns`.

**One op:** one sleep

- The scenario opens, reads and writes no file. The runner still touches the target. Before the NFS idle check, rank 0 reads the target's mount entry (filesystem type, source, options) from /proc/self/mountinfo and its block size with statvfs, and keeps that description for the record in case the later describe fails. Before setup rank 0 describes the target: it reads the mount entry and calls statvfs again, creates one probe file `.prism-direct-probe-<host>-<pid>-<8 hex>` in `<target>`, checks with statfs that the target is not tmpfs, writes and reads back one 4096-byte block with O_DIRECT, and unlinks the probe. Rank 0 then makes the work directory `<target>/prism-<run_id>` with mkdir. After a passing run teardown removes it. After a failed run it is removed, best effort, once rank 0 has written the record. Every rank also stats and resolves `<target>` (isdir, realpath, an O_PATH open to find its mount). So `--target` is required.
- Param `sleep_ns` (default 1,000,000 = 1 ms): the sleep of each op. Changes what is measured: it is the expected p50 latency and sets the ideal rate of 10**9/sleep_ns ops/s per rank.
- Param `ops` (default 1000): ops per rank in the measured phase, a cap when `duration_s` is set. Changes the phase length (about ops x sleep_ns per rank).
- Param `warmup_ops` (default 0): when above 0, adds a `warmup` phase of that many ops per rank before `sleep`.
- Param `bytes_per_op` (default 0, accepts text such as `4KiB`): bytes each op reports without moving any. It only feeds `bytes` and `throughput_bps`, to test the throughput math.
- Params `straggler_rank` (default null) and `straggler_sleep_ns` (default 0): that one rank sleeps `sleep_ns + straggler_sleep_ns` per op, to test straggler metrics.
- Param `fail_rank` (default null): that rank raises `RuntimeError` on its first measured op (never in warmup), to test failure handling. The run ends `failed`, kind `scenario_error`, exit 4.
- Param `duration_s` (default null): a stonewall. Each rank stops its measured ops once that many seconds have passed or after `ops` ops, whichever comes first.
- Param `require` (default empty, accepts `root,fio`): requirements that `setup` probes on every rank. Param `node_sweep` (default null): nodes per measured sub-phase, read by the runner by name. Param `tolerance_ns` (default 100,000 = 100 us): how far a rank's median op may be from its sleep before `verify` fails.
- Per-rank layout: every rank runs the same loop independently with no collective inside a phase (`synchronized=False`) and touches no shared file. Ranks meet only at the runner's barriers and agreements before `t0` and after each phase window.
- On a target that every node sees, the first rank of each other node also calls mkdir on the same work directory and gets EEXIST, so only rank 0 owns and removes it. On a node-local target each node's first rank makes its own work directory. The scenario itself needs no shared mount.
- The ranks' clocks are calibrated against rank 0's before setup and again before verify: one barrier, then 32 ping-pong exchanges between rank 0 and the lowest rank of each other clock domain. These give `start_spread_ns` and `skew_bound_ns`, the main thing this benchmark checks.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: A stopwatch check for the harness](figures/map/selftest.sleep.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: A stopwatch check for the harness](figures/story/selftest.sleep.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: A stopwatch check for the harness](figures/seq/selftest.sleep.svg)

## Runs on

**CPU.** CPU only. There is no GPU or torch code path, and the scenario starts no thread or child process. For `sleep_ns` above 200,000 ns, `precise_sleep` calls `time.sleep(sleep_ns - 200 us)` and then busy-spins on `time.perf_counter_ns` until the deadline. For `sleep_ns` at or below 200,000 ns it never calls `time.sleep` and spins the whole op, a full CPU per rank. `sleep_ns` 0 returns at once.

- The sleep is `precise_sleep`, the runner's default `sleep`: it sleeps all but the last `_SPIN_NS` = 200,000 ns and spins on the counter for the rest.
- The scenario class declares no requirements (`requires = frozenset()`), so the runner's requirement check in setup probes nothing for it. It still gathers and broadcasts an empty verdict across ranks.
- Optional `require` param: each rank probes the named requirements in `setup` with `requirement_met`: torch, numpy, and fsspec by import spec, fio, git and conda on PATH, gpu by `nvidia-smi -L` (30 s bound), root by euid 0, direct_io by a probe on the target. A missing one fails the run with kind `missing_dependency`, exit 3, status `skipped`.
- Campaign canaries use `require` to carry the union of each job's and its neighbor's scenario `requires`, plus `gpu` when a job's parsed `device` is `cuda`, plus `fsspec` when its `api` is `fsspec`. This is the only way GPU enters this scenario: as a probe, never as work.
- A writable target directory for the runner's probe file and work directory. Any filesystem works, shared or node-local. tmpfs only makes the target record say direct IO is unsupported.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `start` | untimed | Runner, before setup, on every rank: one barrier, then rank 0 runs 32 ping-pong exchanges with the lowest rank of each other clock domain to measure that domain's clock offset and round trip (the start calibration). Calibration touches no file on the target. Rank 0 then reads the target's mount entry and calls statvfs for its block size, a description it keeps for the record in case the later one fails. On an NFS mount the lowest rank of each node then reads /proc/self/mountstats, waits 1 s and reads it again, to check that the mount is idle. This sends no call to the target. Then rank 0 describes the target: it reads the mount entry, calls statvfs again, creates the O_DIRECT probe file, checks for tmpfs with statfs, writes and reads back one 4096-byte block, and unlinks the probe. Rank 0 makes the work directory, and the first rank of each other node calls mkdir on it too, which gives EEXIST on a shared target. | All of it. It feeds `timing.barrier_spread_ns`, `timing.rtt_p99_ns` and each phase's skew bound. |
| 2 | `setup` | untimed | Untimed. The runner's requirement check for the class's `requires` (empty, so it probes nothing but still gathers and broadcasts), then the scenario resets this rank's list of op times and probes each name in `require` (empty at default) on this rank, in sorted order, with no collective. | All of it, recorded only as the `setup` stage time. |
| 3 | `prepare` | untimed | Cache plan for policy `as_is`: the lowest rank of each node lists the regular files under the work directory (none) and stats them, then measures the page-cache residency of no bytes, which gives 0.0. Nothing is evicted or read. Then a barrier, the CPU and counter snapshots, an agreement across ranks, and each rank reads its clock: `t0`. | All of it, recorded as the `prepare` stage time. |
| 4 | `warmup` | timed | Only when `warmup_ops > 0`. Per op: the recorder reads `perf_counter_ns`, calls `precise_sleep(sleep_ns)` (plus `straggler_sleep_ns` on the straggler rank), reads the clock again. The phase window runs from `t0` before the loop to `finish` after it. | A second pair of clock reads wraps each op span to feed `verify`. Deferred work drains after the window. Not counted in the measured phase's numbers. |
| 5 | `sleep` | timed | The measured phase. Per op: `rec.op(bytes_per_op)` reads `perf_counter_ns`, the body calls `precise_sleep(ns)`, which does `time.sleep(ns - 200us)` and then spins until `perf_counter_ns` passes the deadline, and the recorder reads the clock again. On `fail_rank` the body raises before sleeping. The window spans the `t0` clock read before `run_phase` to the `t1` read after it, which `rec.finish` takes. | Under `duration_s`, `op_range` reads the clock once when the loop starts, to set the deadline, and again before each op after the first. These reads, the scenario's outer clock pair for `verify` and the list append are outside each op span but inside the phase window, so they count in `per_rank[].duration_ns`, `wall_ns` and `ops_per_s` but not in latency. |
| 6 | `verify` | untimed | After an end clock calibration, each rank takes `median_low` of its op times over every phase it ran (warmup and sleep) and fails with `verify_mismatch`, exit 4, when it is more than `tolerance_ns` from the sleep it asked for. | All of it, recorded as the `verify` stage time. |
| 7 | `teardown` | untimed | The scenario's teardown does nothing. After every rank meets, the rank that made the work directory (rank 0 on a shared target) removes it in a passing run. After a failed run that rank removes it, best effort, once rank 0 has written the record. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p90_ns / p99_ns` | Nearest-rank percentiles of every rank's op spans pooled together, exact up to 1,000,000 samples, a log histogram above. | ns | Should sit just above `sleep_ns`. The excess is clock-read, scheduler and timer overhead of the host. A p99 well above p50 means some sleeps woke late, for example from CPU contention. It says nothing about storage. |
| `phases[].ops_per_s` | sum of ops over ranks x 10**9 / wall_ns, where wall_ns is the longest rank's window (t1 - t0). | ops/s | Ideal is ranks x 10**9/sleep_ns with no straggler. A straggler lengthens wall_ns, so the aggregate drops below the ideal even though the other ranks were on time. It is not a performance number, and the dashboard never ranks it. |
| `phases[].throughput_bps` | sum of reported bytes (ops x bytes_per_op) x 10**9 / wall_ns. | B/s | Zero at the default. With `bytes_per_op` set it checks the throughput arithmetic only. No byte moves. |
| `phases[].straggler_ratio` | Without `duration_s`: max over ranks of duration / lower-median duration. With `duration_s`, while some rank ran to the stonewall: max over ranks of lower-median op count / own op count. When every rank finished before the stonewall, the duration ratio. | ratio (1.0 = even) | Above 1 means one rank was slower. While a rank runs to the stonewall it rises above 1 only with 3 or more ranks, since the lower median of two counts is the smaller one. |
| `phases[].start_spread_ns and skew_bound_ns` | start_spread: max - min of rank t0s mapped onto rank 0's clock by the mean of start and end calibration offsets. skew_bound: width of the interval that holds every rank's start, plus the start-lag spread. | ns | How far apart the ranks started and a bound on the clock error. Smaller is better. This is the main thing the benchmark proves about a launcher and network. |
| `phases[].timing_quality` | `degraded` when 100 x skew_bound_ns > wall_ns, or when a multi-rank run has no end calibration, else `good`. | good \| degraded | `degraded` on a phase of a second or more means the clocks or launch are too loose to trust cross-rank timing. The run does not fail on it. |
| `phases[].per_rank[].duration_ns and ops` | Each rank's t1 - t0 and its own op count. | ns, ops | Find the straggler: by ops when it ran until the stonewall, by duration_ns otherwise. `exhausted_ranks` counts ranks whose ops ended before the stonewall. |
| `repeats in the dashboard` | A controls table with one row per cell, by system and placement: the value of each other param that varies over the cells, the asked `sleep_ns`, the measured p50 as the median with min and max over repeats, the repeats with good timing, and the largest skew_bound_ns. No rank or fill. | table | A control judges the harness, never a system against another. |
| `phases[].cache.residency_before_pct` | Percent of the bytes of the node's workdir files in its page cache before the phase, 0.0 for no bytes. | % | 0.0 at the default: the work directory holds no file, so nothing is measured. It says nothing about the host. |

## Workloads it characterizes

- **Harness calibration before storage runs.** Its benchmark page says to run it on a new cluster, launcher or network before trusting any storage number. Wrong timings there make every storage result from that setup unreliable.
- **Campaign canary jobs.** A campaign submits one short selftest.sleep job per target before any plan job, to prove the bundle, rendezvous, markers and records. By default the canaries run 10 ops, or the first count above 10 whose job ids do not collide with a plan job, with `tolerance_ns` = `CANARY_TOLERANCE_NS` = 10**9 (1 s), so they do not test sleep accuracy. `canary_plan` also accepts `tolerance_ns=None`, and then the scenario default of 100,000 ns applies.
- **CPU oversubscription and scheduler noise (inferred).** The spin phase of each sleep needs a CPU, and ranks that wait for a CPU wake late and fail verify. It characterizes host and launcher health, not any storage workload such as training, checkpointing or dev workflows.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- All params at defaults: sleep_ns 1,000,000, ops 1000, warmup_ops 0, bytes_per_op 0, no straggler, no stonewall.
- 8 ranks per node, an assumption. A site profile's `launch.ranks_per_node` defaults to null, which places every rank of a job on one node. There is no numeric default.
- No measured number is used. Latencies and rates below are the ideal arithmetic that the benchmark page states.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 nodes x 8 ranks/node | **256** |
| Files read or written by the scenario | none, the runner makes and removes one work directory | **0** |
| Measured ops | 256 ranks x 1000 ops | **256,000** |
| Bytes moved | 256,000 x bytes_per_op 0 | **0 (with 4KiB: 1,048,576,000 reported, still 0 moved)** |
| Ideal per-rank phase length | 1000 x 1 ms | **about 1 s** |
| Ideal aggregate ops_per_s | 256 x 10**9 / 1,000,000 | **256,000 ops/s (1,000 per rank, 8,000 per node)** |
| Straggler window, with the benchmark page's example (`straggler_rank` 3, `straggler_sleep_ns` 500,000) | 1000 ops x (1 ms + 0.5 ms) on rank 3, every other rank still about 1 s | **about 1.5 s, which becomes wall_ns** |
| Aggregate ops_per_s with that straggler | 256,000 ops x 10**9 / 1.5 s, and per node 8,000 ops / 1.5 s | **about 170,667 ops/s (about 5,333 per node), not 256,000** |
| straggler_ratio with that straggler | 1.5 s / lower-median 1 s | **about 1.5** |
| Skew bound allowed for timing_quality good | 1% of a wall of about 1 s | **about 10 ms** |
| CPU spin per node | 8 ranks x up to 200 us spin per 1 ms op | **up to about 1.6 cores busy-spinning per node** |
| What scales with nodes | ranks and total ops (`ops`, `warmup_ops` and `bytes_per_op` scale per rank), and the barriers and clock calibration span every rank | **linear in node count, and per-rank work does not change** |
| Canary size for a 32-node plan | one canary per target at the smallest rank count of any plan job, plus a 2 x `launch.ranks_per_node` canary (16 ranks on 2 nodes at 8 per node) only when some job spans nodes and the smallest job fits on one node | **256 ranks on 32 nodes for a plan whose only job is the 256-rank job, with no 16-rank canary** |

Nothing here contends for storage. Ranks contend only for CPU on their own node and for the network during barriers and clock calibration. Read an aggregate ops_per_s of X as about X/32 per node and X/256 per rank, each ideally 10**9/sleep_ns per rank. A p50 near 1 ms with timing_quality good and a small start_spread_ns means the 32-node launch is fit for storage runs. A verify_mismatch on any rank or degraded timing means fix the hosts or launcher first.
