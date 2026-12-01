# Metrics

This page defines every field of `PhaseResult` and `LatencySummary` in `prism_bench.stats`, and every other numeric field of a run record. Rank 0 builds one `PhaseResult` per phase by calling `reduce_phase(ranks, skew_bound_ns)` on the `RankPhase` that each rank recorded. Every example on this page runs as a doctest, so `python -m doctest docs/metrics.md` checks each formula against the code.

Records store integer nanoseconds, integer bytes, and float rates in bytes per second. Only text output formats units, and it shows GB/s and GiB/s side by side.

    >>> from prism_bench.units import format_rate
    >>> format_rate(1e10)
    ('10.00 GB/s', '9.31 GiB/s')

## Notation

`d_r = t1_r - t0_r` is the duration of rank `r` on its own clock. The lower median of a sorted list `v` is `v[(len(v) - 1) // 2]`.

## Examples

The four-rank example has ranks of 100, 200, 300, and 400 ms that each write 10**9 bytes in one op, with a skew bound of 4 ms.

| rank | `d_r` | `bytes` | `ops` | `logical_bytes` |
| --- | --- | --- | --- | --- |
| 0 | 100 ms | 10**9 | 1 | 10 |
| 1 | 200 ms | 10**9 | 1 | None |
| 2 | 300 ms | 10**9 | 1 | 30 |
| 3 | 400 ms | 10**9 | 1 | None |

    >>> from array import array
    >>> from prism_bench.measure import RankPhase, SpanKind
    >>> from prism_bench.stats import LogHistogram, reduce_phase
    >>> def rank(r, d_ns, logical_bytes=None):
    ...     return RankPhase(rank=r, name="write", kind=SpanKind.MEASURED,
    ...                      t0_ns=0, t1_ns=d_ns, bytes=10**9, ops=1,
    ...                      latencies_ns=array("q", [d_ns]),
    ...                      logical_bytes=logical_bytes)
    >>> ranks = [rank(0, 100_000_000, 10), rank(1, 200_000_000),
    ...          rank(2, 300_000_000, 30), rank(3, 400_000_000)]
    >>> four = reduce_phase(ranks, skew_bound_ns=4_000_000)

It reduces to these values.

| field | value | from |
| --- | --- | --- |
| `wall_ns` | 400,000,000 | the 400 ms rank |
| `bytes` | 4,000,000,000 | 4 ranks of 10**9 |
| `throughput_bps` | 1e10 | 4e18 / 4e8 |
| `throughput_bps_lower` | 9,900,990,099.0099 | 4e18 / 4.04e8 |
| `ops_per_s` | 10.0 | 4e9 / 4e8 |
| `straggler_ratio` | 2.0 | 400 / 200 |
| `logical_bytes` | 40 | 10 + 30 |
| `timing_quality` | good | 100 * 4e6 is not above 4e8 |
| `concurrency_ratio` | 0.2376 | (100 - 4) / (400 + 4) |

The burst example has four ranks that each run for 10 s and write 3 GB in the first second and 1 GB in each of the next nine. Each rank's first op takes 1 ms and its other nine ops take 100 µs. Rank 3 starts its first op 2 µs after its `t0`.

    >>> def burst_rank(r, offset_ns):
    ...     return RankPhase(rank=r, name="write", kind=SpanKind.MEASURED,
    ...                      t0_ns=0, t1_ns=10**10, bytes=12 * 10**9, ops=10,
    ...                      latencies_ns=array("q", [1_000_000] + [100_000] * 9),
    ...                      first_op_offset_ns=offset_ns, first_op_ns=1_000_000,
    ...                      bytes_per_s=[3 * 10**9] + [10**9] * 9)
    >>> burst = reduce_phase([burst_rank(0, 0), burst_rank(1, 0), burst_rank(2, 0),
    ...                       burst_rank(3, 2_000)], skew_bound_ns=0)

## PhaseResult

### `name`

The phase name the scenario gave every rank. `reduce_phase` raises `ValueError` when ranks disagree.

    >>> four.name
    'write'

### `kind`

`SpanKind.MEASURED` or `SpanKind.WARMUP`. A warmup phase runs the same code and appears in the record, but no summary or criterion reads it.

    >>> four.kind
    <SpanKind.MEASURED: 'measured'>

### `world_size`

The number of ranks reduced, `len(ranks)`. Each rank appears once.

    >>> four.world_size
    4

### `wall_ns`

`max over r of d_r`, in ns. [Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds) shows that the true wall is at most `wall_ns + skew_bound_ns`, and at least `wall_ns` except in a fio phase, where `wall_ns` can exceed the true wall by up to twice the widest start span of a job clone, as [fio phases](#fio-phases) describes.

    >>> four.wall_ns
    400000000

### `skew_bound_ns`

The bound on how far apart the ranks read `t0`, in ns, as passed to `reduce_phase`. docs/timing-protocol.md lists what it covers.

    >>> four.skew_bound_ns
    4000000

### `bytes`

`sum over r of bytes_r`, in bytes. Each rank counts the bytes its write and read calls returned, not the bytes it asked for.

The bytes count every copy of the data. When the record's `data_pattern` ends in `; distinct<=<n>`, at most `n` of the bytes that the phases count are distinct, so storage that deduplicates or compresses data can store, and serve from its own cache, far fewer bytes than `bytes`, and `throughput_bps` then overstates what its media moved. `data.write` and `data.read` cut every file from one seeded pool of `pool_bytes`, 64 MiB by default, each file starting one 4 KiB grain further on, so every 4 KiB-aligned block of every file is one of the pool's blocks and `n` is the pool's bytes. The checkpoint scenarios save or load the same seeded state dict in every event, and `checkpoint.torch_save` under `writer=all_ranks` on every rank, so the `.pt` and `.distcp` files of every event hold the same bytes as event 0's, and `n` is the bytes of one checkpoint's counted files, plus every event's own `.metadata` for `checkpoint.dcp_save`. Under `device=cuda`, each `.pt` file of `checkpoint.torch_save` also names its GPU in its header, so its bound holds but for those few bytes in each file saved from another GPU than rank 0's. `checkpoint.torch_load` with a `checkpoint_dir` under `writer=all_ranks` records no bound, since it did not write the files its ranks read. `workflow.tar` writes the same archive in every op, so `n` is the bytes of one archive. `workflow.untar`, `workflow.copy_tree`, and `workflow.git_clone` without `repo_url` write the seeded tree's file bytes in every op, and `swarm.publish` copies that tree and writes one receipt in every attempt and reads them back, so `n` is `total_bytes`, plus the receipt's bytes for `swarm.publish`, and under `payload=blob` also the bytes of every pointer a publisher writes. `data_pattern` as `seeded:<seed>` alone makes no claim that the files do not repeat. The checkpoint scenarios and `workflow.tar` learn their bound in verify, from a file that verify has passed, so a run that failed before then, or whose file failed verify, records none. `agent.session`, whose edits write one of 16 seeded payloads, and `swarm.state`, whose values hold one seeded filler, repeat data under a bound that grows with the ops, and record none. So does `metadata.create`, with a null `data_pattern`: when `file_size` is above 0, every file of a rank holds one payload, so at most `file_size` bytes per rank are distinct.

    >>> four.bytes
    4000000000

### `logical_bytes`

`sum over r of logical_bytes_r`, in bytes, over the ranks that set it. It is None when no rank sets it, which holds for every phase except checkpoints. Checkpoint phases below define `logical_bytes_r`.

    >>> four.logical_bytes
    40
    >>> print(reduce_phase([rank(0, 10**8)], skew_bound_ns=0).logical_bytes)
    None

### `ops`

`sum over r of ops_r`. In a phase that PRISM times, these are the ops that completed: spans that neither raised nor were failed or discarded by their scenario. A `fio.job` phase takes `ops_r` from fio instead ([fio phases](#fio-phases)). The scenario's `workload.op_unit`, or its `phase_op_unit` for a phase it names, says what one op is. Where that is an attempt, a span completes whether or not the work it tried took effect, as with a `fork` add of `swarm.checkout` that failed on another git process or a `coord.visibility` poll that timed out, and `latency` holds those attempts too.

    >>> four.ops
    4

### `throughput_bps`

`bytes * 10**9 / wall_ns`, in bytes per second, with an integer numerator and true division.

    >>> four.throughput_bps
    10000000000.0
    >>> format_rate(four.throughput_bps)
    ('10.00 GB/s', '9.31 GiB/s')

### `throughput_bps_lower`

`bytes * 10**9 / (wall_ns + skew_bound_ns)`, in bytes per second. The skew bound covers the true start spread, each rank's clock error included, so the true wall is at most `wall_ns + skew_bound_ns`, and the true rate is at least this value ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)).

    >>> four.throughput_bps_lower
    9900990099.009901

### `ops_per_s`

`ops * 10**9 / wall_ns`, in ops per second.

    >>> four.ops_per_s
    10.0

The window also holds PRISM's own work for each op outside the op's span: the `Recorder.op` context manager, the record of the op's latency, end, and bytes, and the step of the scenario's loop. On one dev host's tmpfs that came to about 1.5 to 2.6 µs per op (measured: 1.5 µs for an empty span, 1.6 to 2.6 µs in the metadata and 4 KiB `data.write` phases). It lowers `ops_per_s` and the throughput fields, but not latency, which times only the span. When a rank's op rate, `per_rank[].ops` over its `duration_ns`, is near `1 / (mean latency + 2 µs)`, PRISM's cost bounds the rate rather than the storage.

### `straggler_ratio`

`max over working r of d_r` divided by the lower median of the working ranks' `d_r`, unitless, or 1.0 when no rank is working. A rank is working when it completed an op and idle otherwise, as [`concurrency_ratio`](#concurrency_ratio) describes. It is 1.0 when every working rank took the same time. A phase with a `stonewall_ns` in which a rank ran until the stonewall replaces it with the ops ratio described there, and a fio phase with the rate ratio of [fio phases](#fio-phases).

    >>> four.straggler_ratio
    2.0

An idle rank's window holds no measured work, so it sets neither the longest duration nor the median, even when it outlasts every working rank.

    >>> late = RankPhase(rank=4, name="write", kind=SpanKind.MEASURED, t0_ns=0,
    ...                  t1_ns=900_000_000, bytes=0, ops=0, latencies_ns=array("q"))
    >>> reduce_phase(ranks + [late], skew_bound_ns=4_000_000).straggler_ratio
    2.0

### `timing_quality`

`"degraded"` when `100 * skew_bound_ns > wall_ns`, else `"good"`. A good phase has a skew bound of at most 1 percent of its wall. The runner also sets `"degraded"` on every phase of more than one rank in a run that ended before its end calibration, such as a run that failed in a later phase. That phase's skew bound then assumes that no clock offset moved during the run, which no calibration checked ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). It sets `"degraded"` on a victim's `contended` phase too when the neighbor did not cover it, `neighbor_effect.covered` false ([Neighbor passes](timing-protocol.md#neighbor-passes-target-lists-and-node-sweeps)). In a fio phase or a phase with worker processes, of `agent.session` or `agent.tools` with `agents_per_rank` above 1, of `coord.append` or `coord.lock` with `procs_per_rank` above 1, of `coord.visibility` with `pollers_per_rank` above 1, of `swarm.sqlite` with `sessions_per_rank` above 1 or `readers_per_rank` above 0, or of `swarm.eventlog` with `writers_per_rank` above 1, `skew_bound_ns` also holds the spread of the ranks' start lags, so such a phase can be degraded while the clocks agree to well under 1 percent of its wall.

    >>> four.timing_quality
    'good'
    >>> reduce_phase(ranks, skew_bound_ns=4_000_001).timing_quality
    'degraded'

### `latency`

The `LatencySummary` of every op latency of every rank, pooled. In a phase that PRISM times, it covers the ops that `ops` counts. A `fio.job` phase merges fio's completion latencies instead ([fio phases](#fio-phases)). It covers every second of the window, including the first 10 percent that `throughput_steady_bps` skips. When ranks run ops back to back, a fast opening, such as a burst into a write cache, adds samples at its own faster rate and can set `p50_ns`, and a slow opening can set `p99_ns`. A `fio.job` phase drops fio's `ramp_time` from its latency instead. To see whether the opening moved the summary, compare the first intervals of `intervals.latency_p50_ns` and `latency_p99_ns`, or the job page's Over time view, with the rest. Up to 1,000,000 pooled samples it is exact. Above that, or when ranks send `LogHistogram` objects, it is a log histogram, which each rank folds from its own samples before rank 0 gathers them, so it equals the log histogram of the pooled samples.

    >>> four.latency.p50_ns
    200000000

### `concurrency_ratio`

`max(0, min over working r of a_r - skew_bound_ns) / (wall_ns + skew_bound_ns)`, unitless, where `a_r` is the least time rank `r` was active. `a_r` is the rank's `active_min_ns` in a fio phase ([fio phases](#fio-phases)) and `d_r` in every other phase. Every rank started within `skew_bound_ns` of the first and stayed active for at least `min a_r`, so every working rank was active together for at least the numerator. The true wall is at most `wall_ns + skew_bound_ns` ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)), so the ratio is a lower bound on the share of the true wall in which every working rank was active. `straggler_ratio` compares durations, or rates in a fio phase, and ignores how far apart the ranks started. Below 0.9 with good timing, the phase gets the caveat `imbalanced`, which rejects no criterion, as [How a criterion is judged](qualification.md#how-a-criterion-is-judged) explains. A fio phase also gets it from its `straggler_ratio`, as [fio phases](#fio-phases) describes. The rule covers a fixed-work phase and a stonewall phase whose every rank ended before the stonewall ([`exhausted_ranks`](#exhausted_ranks)).

    >>> four.concurrency_ratio
    0.2376237623762376

A rank is idle when it completed no op, such as each non-writer of `checkpoint.torch_save` under `writer=rank0`, and every other rank is working, including a metadata rank whose ops move no bytes. The minimum skips idle ranks, since their short windows say nothing about how long the working ranks overlapped. When every rank is idle, the minimum runs over every rank, as for a phase with no idle rank. An idle rank still counts in `wall_ns` and in the skew bound, and its 0 bytes and 0 ops still count in `bytes` and `ops`, so a rank that should have worked and did not lowers the phase's rates instead of raising them, and `per_rank` shows it with `ops` 0 and `bytes` 0.

    >>> writer = rank(0, 10**9)
    >>> idle = RankPhase(rank=1, name="write", kind=SpanKind.MEASURED, t0_ns=0,
    ...                  t1_ns=10_000, bytes=0, ops=0, latencies_ns=array("q"))
    >>> reduce_phase([writer, idle], skew_bound_ns=10_000).concurrency_ratio
    0.999980000199998

### `onset_latency`

The exact `LatencySummary` of each rank's first op latency, `first_op_ns`, over the ranks that completed an op.

    >>> burst.onset_latency.p50_ns
    1000000

### `herd_ratio`

`onset_latency.p50_ns / latency.p50_ns`, unitless. It is None when either median is None or the phase median is 0. A 1-rank phase has one onset sample and no onset median, so its ratio is None. A fresh process also pays for its first op, so a ratio above 1 does not by itself show a herd. A ratio that grows with the rank count of the same job shows that ranks hitting the target at once slowed the first ops.

    >>> burst.herd_ratio
    10.0
    >>> print(reduce_phase([burst_rank(0, 0)], skew_bound_ns=0).herd_ratio)
    None

### `first_op_offset_max_ns`

`max over r of first_op_offset_ns`, in ns, the latest first-op start after its rank's `t0`. It is None when no rank completed an op. For `agent.session` a rank's first op is the first op of its latest-starting agent, so the value covers the spread of the start release inside each rank.

    >>> burst.first_op_offset_max_ns
    2000

### `bytes_per_s`

`B_k`, in bytes. Each rank splits each op's bytes over the whole seconds after its `t0` that the op span covers, in proportion to the overlap. `B_k` sums bucket `k` over ranks, so buckets align within `skew_bound_ns`. Bucket `k` is full when `k < wall_ns // 10**9`, and a full second in which no rank moved bytes holds 0.

A fio phase counts each rank's buckets from its own first IO, places them on rank 0's clock at that rank's measured start, and has its own rule for empty buckets, as [fio phases](#fio-phases) describes. In any other phase, the buckets are empty when `100 * skew_bound_ns > 10**9`, since then bucket `k` of two ranks can cover real seconds more than 1 percent apart, and their sum need not have happened in any one real second. The two rates below are then None. PRISM does not shift the buckets of such a phase by each rank's mapped start, and the skew bound gates them instead. In the misaligned example two ranks run 200 s phases that start 1.01 s apart, and each moves 1 MB in its first 10 ms, so no real second holds 2 MB.

    >>> burst_rank_200s = [RankPhase(rank=r, name="write", kind=SpanKind.MEASURED,
    ...                              t0_ns=0, t1_ns=200 * 10**9, bytes=10**6, ops=1,
    ...                              latencies_ns=array("q", [10**7]),
    ...                              bytes_per_s=[10**6]) for r in (0, 1)]
    >>> misaligned = reduce_phase(burst_rank_200s, skew_bound_ns=1_010_000_000)
    >>> misaligned.bytes_per_s, misaligned.throughput_peak_1s_bps
    ((), None)
    >>> misaligned.timing_quality
    'good'

    >>> burst.bytes_per_s[:3]
    (12000000000, 4000000000, 4000000000)

### `throughput_peak_1s_bps`

`max of B_k over full k`, in bytes per second. For the peak and steady rates, a full second has `k < W // 10**9`, where `W` is the smaller of `wall_ns` and the smallest section runtime that a rank gives. When no rank gives a runtime, `W` is `wall_ns`. The peak is None when `W` is under 1 s or the buckets are empty.

    >>> burst.throughput_peak_1s_bps
    12000000000.0
    >>> print(four.throughput_peak_1s_bps)
    None

### `throughput_steady_bps`

The lower median of `B_k` over full `k >= ceil(W / (10 * 10**9))`, in bytes per second, with `W` as defined for [`throughput_peak_1s_bps`](#throughput_peak_1s_bps). It skips the first 10 percent of that window, so a burst at the start does not move it. In the burst example the first second lifts `throughput_bps` 20 percent above the steady rate. It is None when no bucket qualifies. For a positive window the skip is at least one second. A window shorter than 2 s or with empty buckets has no qualifying bucket. When the ranks ran out of work at different times, the late seconds hold only the ranks still working, so a steady rate, or a low percentile of [`rate_per_interval`](summary.md#metrics), far below the peak can come from that tail. Before you blame a cache, compare the ranks' `per_rank[].duration_ns` and look for the [`imbalanced`](#concurrency_ratio) caveat.

    >>> burst.throughput_steady_bps
    4000000000.0
    >>> burst.throughput_bps
    4800000000.0

### `throughput_steady_gap`

Why `throughput_steady_bps` is None, or None when it is not. It is the first of these that holds: `the skew bound is over 10 ms` for a phase that PRISM timed and whose buckets are empty for that reason ([`bytes_per_s`](#bytes_per_s)), `a fio job clone has no placed start` and `a rank's start is known only to over 10 ms` for a fio phase whose buckets are empty for those reasons ([fio phases](#fio-phases)), `the section's runtime is under 2 s` when the runtime sets `W` below 2 s, `the phase is under 2 s` when only its wall sets `W` below 2 s, and `fio logged too few seconds` when the logs hold no full second after the first 10 percent of a window of 2 s or more, as when no rank moved data. `throughput_peak_1s_bps` is None when that window holds no full logged second. A record written before PRISM recorded this field holds None.

    >>> misaligned.throughput_steady_gap
    'the skew bound is over 10 ms'
    >>> four.throughput_steady_gap
    'the phase is under 2 s'
    >>> print(burst.throughput_steady_gap)
    None

### `ops_steady_per_s`

The lower median of `O_k` over full `k >= ceil(wall_ns / (10 * 10**9))`, in ops per second. `O_k` counts the ops of every rank that ended in second `k` after their rank's `t0`, by the rule of `intervals.ops`, and a full second in which no op ended holds 0. In a phase of up to 102.4 s, whose intervals are 100 ms wide, `O_k` is the sum of the ten intervals of second `k`. A longer phase has wider intervals that need not tile seconds, so `reduce_phase` counts `O_k` from the ranks' op ends. It gives a phase that moves few or no bytes, such as a metadata or coordination phase, a rate that skips the start, as `throughput_steady_bps` does for bytes. It is None when `100 * skew_bound_ns > 10**9`, because the ranks' seconds then need not line up, as for `bytes_per_s`. It is also None when no second qualifies and when `intervals` is None. The burst example's ranks recorded no op ends, so it has no intervals.

It is None when the median op takes over 1 s. The median op is `latency.p50_ns`, or `latency.max_ns` for a phase of one op, which has no p50. An op counts only in the second it ends in, so most seconds of a phase whose ops take over 1 s hold no op end, and the lower median of `O_k` would read 0 or a whole count far from the rate. `throughput_steady_bps` needs no such rule, because `bytes_per_s` spreads each op's bytes over the seconds the op spans. The summary leaves out a phase's [`ops_per_interval`](summary.md#metrics) rows by the same rule over `width_ns`. When the median op takes 1 s or less, each `O_k` is still a whole count, so a phase that ends few ops a second gets a coarse rate. One rank of 0.6 s ops in a row ends 2 ops in two of every three seconds and 1 in the third, so it reads 2 against an `ops_per_s` of 1.67.

The op burst example has one rank that runs 5 s and ends 60 ops in its first second, then 10, 10, 20, and 20 in the next four. Within each second the ops end at even steps, and the last one ends at the second's edge, `(k + 1) * 10**9`, which counts in second `k`. The first second lifts `ops_per_s` to 24, and the steady rate is 10.

    >>> counts = [60, 10, 10, 20, 20]
    >>> op_ends = tuple(k * 10**9 + (i + 1) * 10**9 // n
    ...                 for k, n in enumerate(counts) for i in range(n))
    >>> op_burst = reduce_phase([RankPhase(rank=0, name="create",
    ...                                    kind=SpanKind.MEASURED, t0_ns=0,
    ...                                    t1_ns=5 * 10**9, bytes=0, ops=120,
    ...                                    latencies_ns=array("q", [10_000] * 120),
    ...                                    op_ends_ns=op_ends)], skew_bound_ns=0)
    >>> op_burst.ops_steady_per_s, op_burst.ops_per_s
    (10.0, 24.0)
    >>> print(burst.ops_steady_per_s)
    None

The checkout example has one rank that runs five 10 s checkouts in a row. They end in seconds 9, 19, 29, 39, and 49 of its 50, so the lower median of `O_k` would read 0 against an `ops_per_s` of 0.1. The median op takes 10 s, so the steady rate is None.

    >>> checkout = reduce_phase([RankPhase(rank=0, name="checkout",
    ...                                    kind=SpanKind.MEASURED, t0_ns=0,
    ...                                    t1_ns=50 * 10**9, bytes=0, ops=5,
    ...                                    latencies_ns=array("q", [10**10] * 5),
    ...                                    op_ends_ns=tuple(range(10**10, 6 * 10**10,
    ...                                                           10**10)))],
    ...                         skew_bound_ns=0)
    >>> checkout.ops_per_s
    0.1
    >>> print(checkout.ops_steady_per_s)
    None

### `directions`

One entry per IO direction, `read` or `write`, of a phase that fio timed, each with `bytes`, `ops`, `throughput_bps`, `ops_per_s`, and `latency` for that direction alone. Each sums or merges over the ranks that moved data in the direction, with the formulas of the whole phase over the same `wall_ns`. A key is present only when some rank's fio reported completions in that direction, so a pure read section has only `read`. It is None for every phase fio did not time. The fio example below shows it.

### `intervals`

The phase over time, as an `IntervalSeries` with `width_ns` and one entry per interval in each of `ops`, `bytes`, `errors`, `latency_p50_ns`, and `latency_p99_ns`. The intervals count from each rank's `t0`, and the last one ends at `wall_ns`, so it can be partial. The population is every op the phase's ranks completed or raised, as `ops`, `bytes`, `latency`, and `errno_counts` count them, so `ops` and `bytes` sum to the phase's `ops` and `bytes`, and each errno's counts sum to its `errno_counts` entry.

- `ops[k]` counts the ops that ended after `k * width_ns` and by `(k + 1) * width_ns` after their rank's `t0`. Interval 0 also holds an op that ended at `t0`. So an op counts in the interval that took its last bytes.
- `bytes[k]` holds the bytes of the ops in flight in interval k, not the bytes of the ops that ended in it. Each rank splits each op's bytes over the 100 ms buckets its span covers, in proportion to the overlap, so a rate over intervals does not jump when a long op ends. Each bucket gets the bytes credited up to its end less those credited up to its start, each rounded down, so the ten buckets of a second sum to that second of `bytes_per_s`. A wider interval sums its 100 ms buckets.

`Recorder.op` keeps each op's end beside its latency and bytes, and `Recorder.finish` splits the bytes after the rank has read `t1`, so the series adds no work to a span or a phase window. Rank 0 builds the series from each rank's op ends, latencies, errors, and buckets, which it gathers after the phase. When the phase's ranks pool more than 1,000,000 latency samples, so that `latency.method` is `log_histogram`, each rank first folds its ops on the phase's intervals, a `LogHistogram` of latencies per interval and a count of op ends per second, and rank 0 gathers those instead of every op end and latency (`FoldedOps` in `src/prism_bench/stats.py`), so the latency data that rank 0 holds for the phase does not grow with the op count. Other per-op data still grows with the work, as [The measured envelope](#the-measured-envelope) lists. It places each rank's ops by the rank's own `t0`, so across ranks an interval's edges are uncertain by `skew_bound_ns`. Unlike `bytes_per_s`, the series is kept at any skew bound, so compare `skew_bound_ns` with `width_ns` before reading one interval against the next. A phase that times one op class, as each `op-<class>` probe phase of `agent.session` does, holds the series of that class. `intervals` is None for a phase fio timed, whose ops PRISM does not see, so a fio direction has no series, and in a record written before PRISM recorded it.

#### `width_ns`

`intervals.width_ns`, in ns, 100 ms, `INTERVAL_NS` in `src/prism_bench/stats.py`. A phase too long for 1,024 intervals, `MAX_INTERVALS`, takes the narrowest multiple of 100 ms that fits it in 1,024, so a 1 h phase has 1,000 intervals of 3.6 s. The cap bounds the record. The series of a 1 h phase of 1,000,000 ops adds 62 kB to the record, under the 96 KiB that `tests/unit/test_intervals.py::test_ops_over_an_hour_stay_capped` allows.

#### `latency_p50_ns`

`intervals.latency_p50_ns[k]`, in ns, the nearest-rank median latency of the ops that `ops[k]` counts. It is None below 2 ops in the interval, the floor of `p50_ns`. Each interval quantile follows the phase's `latency.method`: exact under `exact`, and under `log_histogram` the top of the `LogHistogram` bucket that holds the nearest-rank latency, at most 1/128 above it, the rule and `relative_error` of `latency`. The per-rank series of the ranks file follow the phase's method too, whatever each rank's own count.

#### `latency_p99_ns`

`intervals.latency_p99_ns[k]`, in ns, the nearest-rank p99 latency of the ops that `ops[k]` counts. It is None below 100 ops in the interval, the floor of `p99_ns`. It follows the phase's `latency.method` as `latency_p50_ns` does.

#### `errors`

`intervals.errors` maps each errno name that an op raised to its count per interval, placed by the time of the raise under the rule of `ops`. It is `{}` when no op raised.

In the example rank 0 reads 1,000 bytes from 0 to 50 ms and 2,000 bytes from 50 to 250 ms. Rank 1 reads 500 bytes from 10 to 30 ms and from 30 to 50 ms, then waits, then takes 40 ms from 250 ms for an op that moves no bytes. The 200 ms op puts 500 bytes in interval 0, 1,000 in interval 1, and 500 in interval 2, and ends in interval 2.

    >>> from prism_bench.clock import FakeClock
    >>> from prism_bench.measure import Recorder
    >>> def timed(r, schedule):
    ...     clock = FakeClock()
    ...     rec = Recorder(clock, rank=r, name="read", kind=SpanKind.MEASURED, t0_ns=0)
    ...     for gap_ms, op_ms, nbytes in schedule:
    ...         clock.advance(gap_ms * 10**6)
    ...         with rec.op(nbytes):
    ...             clock.advance(op_ms * 10**6)
    ...     return rec.finish(clock.now_ns())
    >>> ranks = [timed(0, [(0, 50, 1000), (0, 200, 2000)]),
    ...          timed(1, [(10, 20, 500), (0, 20, 500), (200, 40, 0)])]
    >>> series = reduce_phase(ranks, skew_bound_ns=0).intervals
    >>> series.width_ns, series.ops, series.bytes
    (100000000, (3, 0, 2), (2500, 1000, 500))
    >>> series.latency_p50_ns
    (20000000, None, 40000000)
    >>> ranks[0].bytes_per_interval, list(ranks[0].bytes_per_s)
    ((1500, 1000, 500), [3000])

A one-hour phase gets wider intervals.

    >>> hour = RankPhase(rank=0, name="read", kind=SpanKind.MEASURED, t0_ns=0,
    ...                  t1_ns=3600 * 10**9, bytes=0, ops=1,
    ...                  latencies_ns=array("q", [10]), op_ends_ns=(10,))
    >>> wide = reduce_phase([hour], skew_bound_ns=0).intervals
    >>> wide.width_ns, len(wide.ops), wide.ops[0]
    (3600000000, 1000, 1)

## How long a phase runs

A rate that a phase of a few seconds measures can come from caches, write buffers, or burst credit rather than from the storage. The IO500 rules require each write phase to run at least 300 s. A PRISM phase runs for a time when its scenario's `duration_s` is set, and does a fixed amount of work otherwise. Four rules apply to a phase with `duration_s`.

1. The phase stops at the stonewall. Each rank stops starting ops when its window of [`stonewall_ns`](#stonewall_ns) closes.
2. When every rank ended before the stonewall, the phase counts as fixed work, as a phase without `duration_s` does. It then gets no `work exhausted` caveat, as [`exhausted_ranks`](#exhausted_ranks) describes.
3. The phase gets the caveat `work exhausted` only when some ranks ran out of work while another rank ran to the stonewall. A criterion on such a phase, `straggler_ratio` included, is inconclusive with `work exhausted`.
4. A rank that had no work in the phase never counts in [`exhausted_ranks`](#exhausted_ranks), which says when a rank had work.

[`throughput_steady_bps`](#throughput_steady_bps) and [`ops_steady_per_s`](#ops_steady_per_s) skip the first 10 percent of the wall, so a burst at the start does not move them.

## The measured envelope

Measure PRISM's timing, rates, and memory against a known answer on your build before you rely on them, and name that build by `tool.source_digest`.

With the fold that [`intervals`](#intervals) describes, rank 0 holds one `(interval, bucket, count)` triple of 24 bytes per `LogHistogram` bucket that holds an op in each interval of each rank (`FoldedOps` in `src/prism_bench/stats.py`). So the folded latencies grow with the ranks, the intervals, at most 1,024, and the latency buckets, 128 per power of two, and not with the ops. The fold bounds only the latency data that the ranks send to rank 0. This data still grows with the work of a phase (inferred from the source):

- Each rank's own latencies, op ends, and op bytes, three 8-byte values per op (`Recorder` in `src/prism_bench/measure.py`), until the phase ends and the rank folds them.
- Each paced scan's response time and per-entry time on each rank. Rank 0 gathers them and sorts them all for the exact percentiles of [`scans`](#paced-scans) (`_scan_record` in `src/prism_bench/runner.py`).
- The end and errno name of each failed op, which rank 0 gathers for `errno_counts` and the interval `errors`.
- The raw document that a scenario keeps for a phase with `keep_raw`, such as fio's JSON output, which rank 0 gathers whole.

The envelope does not cover:

- Server caches. A cold client cache does not mean a cold server cache.
- A deadline for a phase or a job, apart from the limit on a `fio.job` section that sets `runtime` ([fio.job](../src/prism_bench/scenarios/docs/fio.job.md#what-it-does)). The `duration_s` stonewall stops ranks from starting ops, and lets each rank finish the op it is in, as [How long a phase runs](#how-long-a-phase-runs) says. A wait inside one call has no bound at all, such as the kernel lock wait of `coord.lock` under `fcntl` or `flock`, so bound the job from outside ([Bound a job from outside](launch-your-own.md#bound-a-job-from-outside)).

## fio phases

`fio.job` runs each section of a fio job file as one phase with `--output-format=json+`, and `parse_fio_json` reads the `jobs[]` entries of that section, one per job clone.

- `bytes_r` is the sum of `read.io_bytes + write.io_bytes` over the entries, and `ops_r` the sum of `read.clat_ns.N + write.clat_ns.N`, the IOs that completed after `ramp_time`, which `bytes_r` counts too. fio counts its own `total_ios` as it submits each IO and zeroes it when `ramp_time` ends (fio 3.41 ioengines.c `td_io_queue` and libfio.c `reset_all_stats`). So `total_ios` leaves out the IOs in flight then, up to `iodepth - 1` per job clone. In a 1-rank `job=tiny` `read-iops` phase on btrfs, `total_ios` was 8,160 below `clat_ns.N`, 255 for each of its 32 job clones (measured, fio 3.41). A record from before scenario version 8, or with no `scenario_version`, holds `total_ios` in each phase's and direction's `ops`, so PRISM loads it with `ops` set to `latency.n`, `ops_per_s` to `latency.n * 10**9 / wall_ns`, and the phase's `wire_per_op` to its stored value times its stored `ops` over `latency.n`, or None when none was stored or `latency.n` is 0. Such a phase whose `ops` differ from its `latency.n` fails validation when its `wall_ns` is not above 0. Its `per_rank[].ops` keep `total_ios`, since the record's `per_rank` entries hold no count of completed IOs (`test_old_fio_ops_count_completions` and `test_old_fio_phase_without_a_wall_is_refused` in `tests/unit/test_record.py`).
- `d_r` is the rank's IO window, from the earliest lower end of its clones' starts to the latest end that any clone can have, the upper end of its start (see `start_lag_ns`) plus its `job_runtime`, or fio's exit when that comes first. When a clone has no start, `d_r` is the longer of the longest `job_runtime` and the window of the clones that have a start, built the same way, and the lag below becomes an interval. The window spans every clone rather than the longest `job_runtime`, because the storage moved `bytes_r` over that span. It counts from the lower end of the earliest start to the upper end of the latest, so it can exceed the rank's true IO span by up to twice the widest start span, 2 ms with `job_start`, and more with a status report on fio before 3.36, whose spans were 8 to 187 ms ([timing-protocol.md](timing-protocol.md#why-the-wall-bound-holds)). So `wall_ns` can exceed the phase's true wall by that much and `throughput_bps` read low by it, while `wall_ns + skew_bound_ns` still bounds the true wall from above (inferred from the arithmetic of [Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). fio's own group `bw` divides by the longest `runtime` instead (fio 3.41 stat.c `__show_run_stats`), which reads above the rate over the span when a rank's clones start apart. fio reports `job_runtime` and stamps its logs in integer ms, so a phase shorter than 1000 ms carries more than 0.1 percent quantization error. fio derives its own `bw` from each direction's `runtime`, which can differ from `job_runtime` by 1 ms, so fio's `bw` and `throughput_bps` can differ by that much.
- `straggler_ratio` is the largest rank load, the typical rate over the rank's own, where a rank's rate is `bytes_r / d_r` and the typical rate is the lower median of the working ranks' rates counted from the fastest. A rank with no ops or no bytes is idle and has load 1.0. A `time_based` section, as every packaged section is, issues IO on each rank for its `runtime` however slow the rank is, and then each fio job waits for its queued IO to complete (fio 3.41 backend.c `do_io`), so `d_r` is the `runtime` plus that drain and a slow rank shows as fewer bytes, a longer `d_r`, or both. fio waits at most `FIO_REAP_TIMEOUT_S`, 300 s, for the drain, and PRISM then fails the section ([fio.job](../src/prism_bench/scenarios/docs/fio.job.md#what-it-does)). A section of fixed size moves the same bytes on every rank, so the load is `d_r` over the lower median `d_r`, as in any other fixed-work phase. The summary's [`load_ratio`](summary.md#ranks) of each rank uses the same rule from `per_rank`. The ranks of a `time_based` section overlap for at least their whole `runtime`, so `concurrency_ratio` can stay near 1 when a rank is slow, and a fio phase also gets the caveat `imbalanced` when its `straggler_ratio` is above 1 / 0.9, which means the slowest rank moved bytes at under 0.9 of the typical rate.
- `a_r` of `concurrency_ratio`, the rank's `active_min_ns` from `io_window`, is the least time the rank's IO can have lasted. The IO ran from the first clone's start to the last clone's end, so it lasted at least the longest `job_runtime`. Over the clones that have a start, it also lasted at least the earliest end of the clone that ends last less the latest start of the clone that starts first, with each start between the ends of that clone's lag (see `start_lag_ns`). `a_r` is the longer of the two and never above `d_r`. For two ranks that each ran one 100 ms clone with a 1 ms `job_start` span, `d_r` is 101 ms, `a_r` 100 ms, and the skew bound 1 ms, so `concurrency_ratio` is 99 / 102 = 0.9706. Clones that began at opposite ends of their spans overlap 99.000001 ms of a 100.999999 ms wall, 0.9802, so the ratio stays below the true share (`test_fio_concurrency_ratio_is_a_lower_bound` in `tests/unit/test_stats.py`).
- The latency merges the `clat_ns.bins` of both directions, every entry, and every rank, with the exact `clat_ns.min`, `clat_ns.max`, and the sum of `clat_ns.mean * clat_ns.N`, then takes the nearest rank over the merged bins. When that rank lands in fio's open top bin, the percentile holds the lower bound named by [`open_from_ns`](#open_from_ns). A direction with `clat_ns.N == 0` adds nothing. `latency.n` is the sum of `clat_ns.N` over the entries of every rank, so it equals `ops`.
- The parser never reads fio's `bw`, `iops`, or `lat_ns` summaries.
- `bytes_per_s` comes from fio's bandwidth log, written with `--log_avg_msec=1000 --log_unix_epoch=1`, one file per job clone. The buckets cover IO that fio reaps after the section's `runtime` ends as well as IO that completes before it ends. Each line holds a 1 s window's average in KiB/s, stamped on the wall clock as the window closes, after `ramp_time`, and fio writes no line for a window that moved no data (fio 3.27 stat.c `__add_samples`). fio writes a line no more than 1 ms before 1000 ms have passed since the whole second of the clone's start that the previous line of its direction fell in (stat.c `add_log_sample`). So a line can be stamped late but not early, except the last of each direction, which can close a partial window early. Every other line is a fit line. A read and a write line from one sample share a stamp, so stamps count, not lines. For a clone without a span (see `start_lag_ns`), a fit stamp agrees on the clone's grid of whole seconds at phase `p` when it is stamped at most 10 ms past it, `(s - p) % 1000 <= 10`. The 10 ms covers fio's whole-ms stamps and the 1 ms spread of the captured logs (measured, fio 3.27), with room for a loaded sampler (a guess). The grid is the phase that the most fit stamps agree on, when they are at least two and more than half of the fit stamps, and no other phase has as many. Otherwise the log cannot place the clone. A lone stamp looks on time however late it is, and when the stamps do not agree, a late line could set the grid. Two fit stamps that do not agree on the grid but are within 10 ms of each other on it agree on a second grid, so the log cannot place the clone. So one late line among on-time lines does not move the grid, except for a line stamped 990 to 999 ms late (below). The log's origin is the grid point 1000 ms or more before its first line. A fit line stamped `s` adds `value * 1024` bytes to the clone's second `(s - start) // 1000 - 1`, so a fit line up to 999 ms late keeps its second. The last line of a direction adds to second `(s - start + 100) // 1000 - 1`, or nothing when that second is not after the previous line's of its direction, since it then closed a partial window. A fit line there would be stamped early on the grid, which fio never does, so the log cannot place the clone. On a grid later than the true one, a line on time for the true grid lands a second earlier than the late lines that agree, so late lines after on-time lines leave a second without a line right after the last on-time one. So when the next line of either direction after a fit line that does not agree skips a second, the log cannot place the clone, as with stamps 1000, 2011, 3011, 4011, and a last line at 5000. Three cases are known to still give a wrong grid, each pinned in `tests/unit/test_fio_parse.py`. When every fit line is late, the grid is late by the least of them. A line stamped within 10 ms of 1000 ms late is on time for a grid that much earlier, along with every on-time line, and lands a second late on it. So fit stamps 1000 to 8000 and 9995 give a grid 5 ms early, second 8 reads 0 though the clone moved data in it, and the per-second minimum reads 0. A majority of fit lines late by one shared amount, then a second without IO, then on-time lines of which no two agree, skip no second on the late grid, because the second without IO takes up the shift. So stamps 1250, 2250, 4000, and a last line at 5001 give a grid 250 ms late, with the on-time line and the last line each a second early and no second without IO. A second without a line counts 0 when its window closed at least 100 ms before the clone ended. fio's sampler often misses the window that closes as the clone ends (measured, fio 3.27), so the bytes a clone's lines miss, its `io_bytes` less their sum, go evenly to its time after its last logged second. Each clone's seconds then go to the seconds of the rank's IO window they overlap, split in proportion, so buckets count from the rank's first IO. A clone under 1 s logs no line, and one of 2 s logged one (measured, fio 3.27, clones of 300 ms, 700 ms, and 2 s). A rank has no buckets when one of its clones has a log that cannot place it, whether or not the clone has a start. It has none either when a clone has no start, or has a start that PRISM discards because it falls before the ramp ends or too late for the clone's runtime to end by the exit. Then `bytes_per_s` is empty and `throughput_steady_gap` is `a fio job clone has no placed start`, as in the example below, which sets no buckets. Each rank's buckets count from its own first IO, which began between `start_lag_min_ns` and `start_lag_ns` after its `t0`, and its `t0` maps to an interval of rank 0's clock through the clock offsets, as `skew_bound_ns` maps it ([timing protocol](timing-protocol.md)). PRISM puts the rank's second `k` on rank 0's clock from the lower end of its mapped `t0` plus `start_lag_min_ns`, splits its bytes over the two seconds of the phase it overlaps, in proportion, and counts the phase's seconds from the earliest such start over the ranks. So `B_k` sums what every rank moved in one second of one timeline, ranks that started apart do not add seconds that came at different times, and the spread of the ranks' lags in `skew_bound_ns` does not empty the buckets. A rank's seconds are off by at most the width of its start, the width of its mapped `t0` plus `start_lag_ns` less `start_lag_min_ns`, which is 1 ms plus the offset error with `job_start` (see `start_lag_ns`). When that width is over 10 ms for any rank, `bytes_per_s` is empty and `throughput_steady_gap` is `a rank's start is known only to over 10 ms`. A clone with a span takes no vote. fio stamps its lines at the clone's start plus the whole ms since it (fio 3.27 and 3.41 stat.c `__add_log_sample`), but times each sample from the previous one (fio 3.27 stat.c `__add_samples`), so a log's lines drift tens of ms against any grid. Every clone that failed the vote in 4-rank `job=tiny` runs had fit stamps more than 10 ms apart on their grid (measured, fio 3.27 and 3.41). So the clone's grid starts at the lower end of its span plus the least lateness of a fit line, which keeps each line in its own second. A line logged 1 ms early leaves the next window counted from the second before, so the next line can come 2 ms early (measured, fio 3.41), and a line up to 10 ms before a whole second from the start counts as early on it. A clone whose lines began after 2.2 s without IO had a least lateness of 249 ms (measured, fio 3.41). Its seconds count from that grid, but no earlier than its start, and the bytes its lines miss go to its time after its last logged second up to its end. A fit line less than 999 ms after the span's lower end comes before fio logs one, so the log cannot place the clone. The raw output of each rank and phase, `<run_id>-fio/r<rank>-<phase>.json`, holds fio's json+ document with `prism_unplaced` added, one entry per clone whose seconds PRISM cannot place, with `clone`, its index in `jobs[]`, `reason`, and `bw_log`, the text of its bandwidth log or null without one. `reason` is `no_log` without a log, `few_stamps` when fewer than two fit stamps agree on any grid, `no_grid` when no grid has more than half of them or two grids tie, `second_grid` when two fit stamps off the grid agree with each other, `out_of_order` when a fit line is not after the previous line of its direction, `skipped_second` when a line skips a second after a fit line that does not agree, `before_ramp` when the clone's span ends, or its start lies, by `t0` plus `ramp_time`, `after_exit` when the clone would end after fio exited, and `before_job_start` when a fit line comes less than 999 ms after the lower end of the clone's span. The document also gains `prism_status_report`, null without a status report, else `signaled_ns`, the wall time at which PRISM sent SIGUSR1, the report's `timestamp_ms`, and `runtimes_ms`, each clone's dumped `job_runtime` in `jobs[]` order. It also gains `prism_text`, the lines of fio's output file outside its JSON documents that hold more than blanks, such as a parse warning, which fio writes to that file too, and `prism_docs`, the JSON documents that fio wrote before its last one, such as a status report, whole. When fio exits nonzero after it wrote its output file, exits before its jobs do, or PRISM cannot read that file, the raw output holds only `prism_output`, the whole text of the file, and the run fails with `scenario_error`.

The example has two ranks of one mixed section that ran for 2 s, each with 40 reads in two fio bins and 10 writes in one.

    >>> from prism_bench.stats import DirectionShare, FioHistogram
    >>> reads = FioHistogram({100_000: 30, 120_000: 10}, 99_000, 121_000, 4.2e6)
    >>> writes = FioHistogram({500_000: 10}, 490_000, 510_000, 5e6)
    >>> def fio_rank(r):
    ...     return RankPhase(rank=r, name="rw", kind=SpanKind.MEASURED,
    ...                      t0_ns=0, t1_ns=2 * 10**9, bytes=50 * 4096, ops=50,
    ...                      latencies_ns=reads.merge(writes),
    ...                      directions={"read": DirectionShare(40 * 4096, 40, reads),
    ...                                  "write": DirectionShare(10 * 4096, 10, writes)})
    >>> rw = reduce_phase([fio_rank(0), fio_rank(1)], skew_bound_ns=0)
    >>> rw.latency.n, rw.latency.p50_ns, rw.latency.p90_ns, rw.latency.mean_ns
    (100, 100000, 500000, 184000.0)
    >>> rw.directions["read"].ops_per_s, rw.directions["write"].ops_per_s
    (40.0, 10.0)
    >>> rw.directions["read"].latency.p90_ns
    120000
    >>> rw.bytes_per_s, rw.throughput_peak_1s_bps, rw.throughput_steady_gap
    ((), None, 'a fio job clone has no placed start')

Both ranks ran for the same 2 s. When rank 1 moves a quarter fewer bytes in that time, the typical rate is rank 0's and rank 1 has load 4/3.

    >>> from dataclasses import replace
    >>> slow = replace(fio_rank(1), bytes=50 * 3072)
    >>> reduce_phase([fio_rank(0), slow], skew_bound_ns=0).straggler_ratio
    1.3333333333333333

## Checkpoint phases

Every checkpoint scenario counts on-disk bytes, so save and load throughput use the bytes of the files, not of the tensors.

- A save op's bytes are the size of the file it wrote, from one `os.stat` inside the op span after the durability action. A load op's bytes are the size of the file it read, from one `os.fstat` inside the op span after `torch.cuda.synchronize()`. When every rank on a node reads the same files, as `checkpoint.torch_load` under `writer=rank0` and `checkpoint.dcp_load_full` do, only local rank 0 counts the bytes and the other ranks' ops carry 0 bytes. That assumes the node's page cache serves the other ranks. Where the node's ranks do not share one page cache, the storage can send up to the ranks per node times the bytes counted, so the count is a lower bound, and the node's `phases[].client[]` counters, `READ` or `READ_PLUS` `bytes_recv` on NFS and `llite.read_bytes` on Lustre, hold what the node read.
- `logical_bytes_r` is the tensor bytes of the state dict rank r saved or loaded times the ops it ran. A rank that writes nothing under `writer=rank0` reports 0 bytes, 0 ops, and 0 logical bytes. A `DTensor` counts only its local shard, so the sum over the ranks of a sharded model is the model size.
- Where each rank counts its own files, `bytes - logical_bytes` is the file format's overhead, the zip headers and pickled metadata `torch.save` adds, which grows with the tensor count, not the bytes: 15672 bytes for both 16 MiB and 64 MiB at the default `max_tensor_share` (measured).
- A `checkpoint.dcp_save` op's bytes are the summed sizes of the files rank r wrote, the `__<r>_*.distcp` files that the checkpoint metadata returned by `dcp.save` names and on rank 0 `.metadata`, from `os.stat` inside the op span after `dcp.save` returns, so the phase's bytes are the checkpoint's on-disk bytes. Its `logical_bytes_r` is rank r's shard bytes, about `target_bytes`, times the ops, which sums over the ranks to the state dict's bytes, `target_bytes` times the ranks, times the ops. Under `writers` other than `all`, rank r's files are `__<i>_*.distcp`, where i is its position among the writers, its shard holds about the state dict's bytes over the writer count, and a rank that writes nothing reports 0 bytes and 0 logical bytes for ops that last the writers' save, so the phase's logical bytes stay the state dict's bytes under every layout, while its bytes are each layout's files on disk, which hold DCP's serialization overhead for that layout's split of each tensor and so can differ between layouts.
- A `checkpoint.dcp_load` op's bytes are the summed size of the files of rank r that the checkpoint's `.metadata` names, `__<r>_*.distcp`, the shards it reads, and a `checkpoint.dcp_load_full` op's bytes are the summed size of every shard file that `.metadata` names, on local rank 0, so its phase's bytes are the nodes times the shard bytes. A file in the checkpoint directory that `.metadata` does not name is not counted, prepared for the cache, or counted in the `distinct<=` bound, from `scenario_version` 8 of both. From `scenario_version` 5, `checkpoint.dcp_load_full` saves its checkpoint with `save_ranks` ranks, by default one node's ranks, so the files and their chunks do not follow the loading job's node count. Neither counts `.metadata`. `logical_bytes_r` is the rank's shard bytes for `dcp_load`, about `target_bytes`, and the whole state dict's bytes for `dcp_load_full`, `target_bytes`, times the ops.
- Under `device=cuda`, a save op's span includes the copy of each tensor from the GPU to host memory that `torch.save` and DCP make as they write, and a load op's span includes the copy to the GPU and the wait for it. Under `device=cpu` neither holds a copy, so compare the storage rates of records of one `params.device` only. Every op runs with the torch thread counts of [Checkpoint thread counts](#checkpoint-thread-counts).

## LatencySummary

The examples below summarize one rank whose 1000 ops took 1 to 1000 ns, and one whose two ops each took 1000 ns, sent as a `LogHistogram`.

    >>> def latency_rank(latencies, ops):
    ...     return RankPhase(rank=0, name="read", kind=SpanKind.MEASURED,
    ...                      t0_ns=0, t1_ns=10**6, bytes=0, ops=ops,
    ...                      latencies_ns=latencies)
    >>> lat = reduce_phase([latency_rank(array("q", range(1, 1001)), 1000)], 0).latency
    >>> hist = LogHistogram()
    >>> hist.add(1000)
    >>> hist.add(1000)
    >>> hist_lat = reduce_phase([latency_rank(hist, 2)], 0).latency

### `n`

The number of pooled samples.

    >>> lat.n
    1000

### `min_ns`

The smallest sample, in ns, exact in both methods. It is None when `n` is 0.

    >>> lat.min_ns
    1

### `max_ns`

The largest sample, in ns, exact in both methods. It is None when `n` is 0.

    >>> lat.max_ns
    1000

### `mean_ns`

`sum(samples) / n`, in ns, a float exact up to float rounding in both methods. It is None when `n` is 0.

    >>> lat.mean_ns
    500.5

### `p50_ns`

The nearest-rank percentile at `p = 1/2`, in ns. With the samples sorted, `k = (p.numerator * n + p.denominator - 1) // p.denominator` is `ceil(p * n)` in integer arithmetic, and the value is `sorted(samples)[k - 1]`. A percentile is None when `n * (p.denominator - p.numerator) < p.denominator`, so p50 needs at least 2 samples.

    >>> lat.p50_ns
    500

### `p90_ns`

The nearest-rank percentile at `p = 9/10`, in ns. It needs at least 10 samples.

    >>> lat.p90_ns
    900

### `p99_ns`

The nearest-rank percentile at `p = 99/100`, in ns. It needs at least 100 samples.

    >>> lat.p99_ns
    990

### `p999_ns`

The nearest-rank percentile at `p = 999/1000`, in ns. It needs at least 1000 samples.

    >>> lat.p999_ns
    999

### `method`

`"exact"` when the pooled samples were sorted, `"log_histogram"` when they were counted in a `LogHistogram`, and `"fio_histogram"` when fio's `clat_ns` bins were merged.

    >>> lat.method, hist_lat.method, rw.latency.method
    ('exact', 'log_histogram', 'fio_histogram')

### `relative_error`

The largest relative amount by which a percentile may differ from the exact one. It applies only to percentiles below `open_from_ns` when that field has a value. It is 0.0 for `exact`. A `log_histogram` percentile reports the top of the bucket holding rank `k`, and buckets are at most 1/128 of their values wide, so it is 0.0078125. Below the top bin a `fio_histogram` percentile reports fio's value for the bin holding rank `k`, and fio splits each power of two into 64 bins, so it is 0.015625.

    >>> lat.relative_error, hist_lat.relative_error, rw.latency.relative_error
    (0.0, 0.0078125, 0.015625)
    >>> hist_lat.p50_ns
    1003

The exact percentile lies in the range that `percentile_bounds` returns for the recorded one, its bucket or bin narrowed to the exact `min_ns` and `max_ns`. A plan criterion judges both ends of that range ([How a criterion is judged](qualification.md#how-a-criterion-is-judged)). The fio example's p50 of 100,000 ns lies in fio's bin from 99,328 to 100,351 ns. Both of `hist_lat`'s samples took 1,000 ns, so its exact extremes narrow the bucket of its p50 to 1,000 ns.

    >>> from prism_bench.stats import percentile_bounds
    >>> percentile_bounds(rw.latency.p50_ns, "fio_histogram", rw.latency.min_ns, rw.latency.max_ns, None)
    (99328, 100351)
    >>> percentile_bounds(hist_lat.p50_ns, "log_histogram", hist_lat.min_ns, hist_lat.max_ns, None)
    (1000, 1000)

### `open_from_ns`

The lower edge of fio's open top bin, 17,045,651,456 ns, when that bin counts at least one latency. The field is None for every other latency summary. fio counts every latency at or above the edge in bin 1855, whose json+ key is 17,112,760,320 ns (fio 3.27 `stat.h` and `stat.c`, `plat_val_to_idx` and `plat_idx_to_val`). A percentile at or above `open_from_ns` is a lower bound, and the exact `max_ns` is its upper bound. When loading a `fio.job` record from before scenario version 9, PRISM replaces any `fio_histogram` percentile equal to the key with the edge, and sets `open_from_ns` when `max_ns` reaches the edge. That applies to the phase and each direction.

    >>> top = FioHistogram({1012: 50, 17_112_760_320: 50}, 1008, 75 * 10**9, 3e12)
    >>> open_bin = replace(fio_rank(0), ops=100, latencies_ns=top, directions=None)
    >>> bound = reduce_phase([open_bin], skew_bound_ns=0).latency
    >>> bound.p50_ns, bound.p99_ns, bound.open_from_ns, bound.max_ns
    (1012, 17045651456, 17045651456, 75000000000)

### `histogram`

The same `n` latencies counted per bucket, as a `LatencyHistogram` of scheme `log2-linear-32`. Each latency below 64 ns has its own bucket. From 64 ns up, each power of two splits into 32 equal buckets, so a bucket spans less than 1/32 of its smallest latency. `bucket_bounds(b)` returns the smallest and largest latency of bucket `b`. A `log_histogram` summary pools whole buckets into this scheme. A `fio_histogram` summary places each fio bin's count at its bin key, even when the open top bin spans more than one bucket of this scheme. Both methods preserve the count. A record written before PRISM recorded the histogram has `histogram` null.

    >>> from prism_bench.stats import bucket_bounds
    >>> four.latency.histogram
    LatencyHistogram(scheme='log2-linear-32', counts={719: 1, 751: 1, 771: 1, 783: 1})
    >>> bucket_bounds(719)
    (98566144, 100663295)

### `counts`

`histogram.counts` maps each bucket that holds a latency to its count, in bucket order, and the counts sum to `n`. Latency `v` falls in bucket `v` when `v < 64`, and otherwise in bucket `32 * s + (v >> s)` with `s = v.bit_length() - 6`. Bucket `b` from 64 up holds the latencies from `m << s` to `((m + 1) << s) - 1`, with `s = b // 32 - 1` and `m = b - 32 * s`. The bucket count grows with the range of the latencies, not with `n`, so 1,000,000 latencies from 1 µs to 1 s fill at most 638 buckets and add under 16 KiB to the record (`tests/unit/test_histogram.py::test_million_latencies_stay_small`).

Histograms pool by summing their counts, which `pool_histograms` does, so pooled ranks or repeats give the histogram of their pooled latencies. `histogram_quantile(counts, p)` returns the bounds of the bucket that holds the nearest rank of `p`, and the exact nearest-rank latency lies between them.

    >>> from fractions import Fraction
    >>> from prism_bench.stats import histogram_quantile, pool_histograms
    >>> histogram_quantile(lat.histogram.counts, Fraction(99, 100)), lat.p99_ns
    ((976, 991), 990)
    >>> pooled = pool_histograms([lat.histogram.counts, hist_lat.histogram.counts])
    >>> histogram_quantile(pooled, Fraction(1)), max(lat.max_ns, hist_lat.max_ns)
    ((992, 1007), 1000)

## Other record fields

These numeric fields of a run record sit outside `PhaseResult`. docs/record.md lists where each one appears. `ranks.world_size` counts the job's ranks, and a phase's [`world_size`](#world_size) only the ranks that the phase reduced. `timing.skew_bound_ns` is the skew bound from the job-start calibration, while each phase's `skew_bound_ns` is measured for that phase.

### `num_nodes`

`ranks.num_nodes`, the job's node count as the launcher gives it, one per `node_rank`. Nodes that share a host, as under `prism launch --nodes`, count apart, so it can exceed the length of `ranks.nodes`.

### `ranks_per_node`

`ranks.ranks_per_node`, the number of ranks on each node, the launcher's local world size. It equals `ranks.world_size // ranks.num_nodes`.

### `block_size`

`target.block_size`, the filesystem block size of the target in bytes, as `statvfs` reports it in `f_bsize`.

### `barrier_spread_ns`

`timing.barrier_spread_ns`, in ns. Every rank reads its clock on return from one barrier, rank 0 maps each reading to its own clock with the calibrated offset, and this is the max minus the min. It is 0 for one rank.

### `rtt_p99_ns`

`timing.rtt_p99_ns`, the 99th percentile round trip of the calibration pings between rank 0 and other clock domains, in ns, or the largest round trip when there are fewer than 100 pings. It describes the network only, and no bound reads it. Each rank's offset is off by at most half the smallest round trip of its domain's lowest rank, and by 0 in rank 0's domain ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). It is 0 for one rank and whenever every rank shares rank 0's clock domain, as on one host where every rank can read its key.

### `residency_before_pct`

`phases[].cache.residency_before_pct`, the percent of the target's file bytes whose pages are resident in the page cache before the phase, each file's resident bytes, with a partial last page counting only its file bytes, from `mincore` over the `sample_files` files of a seeded sample on the node that supplies the `cache` block. With more than 4,096 files the sample is the file under each of 4,096 positions spaced evenly through the files' bytes from a seeded start, so a file of at least 1/4,096 of the bytes is always measured. Each position counts the resident fraction of the file under it, so a file counts one spacing per position it holds ([Cache preparation](timing-protocol.md#cache-preparation)). In a `prism.record/v1` record each file weighed by its pages, and the sample of more than 4,096 files weighed every file alike, so a few large resident files could be left out. The `cold` policy requires at most 1 and `warm` at least 99 on a node whose files hold a byte. It is None when a sampled file is one that the process neither owns, nor may write, nor holds `CAP_FOWNER` over, because Linux then reports every page as resident, and `phases[].cache.residency_unknown` names the file. A process whose uid is the overflow uid counts as the owner of no file, even one it owns, since stat shows that uid for every owner with no mapping in its user namespace. It is also None when a storage error stops the cache preparation from listing a tree it prepares or reading a file's size or pages, as an NFS client gives ESTALE for a file another client replaced, and then `residency_unknown` names the call, the file, and the errno, as `stat of /mnt/x/prism-r/boards/b0 raised ESTALE`. Then `as-is` records None and the run goes on. Under `as-is`, for another node's unknown residency, the record omits the error and shows None for both bounds, `residency_min_pct` and `residency_max_pct` ([Cache preparation](timing-protocol.md#cache-preparation)). `cold` and `warm` fail with exit 4 and `io_error`, as a failed pass does. It is 0.0 whenever the measured files hold no bytes, as in every metadata phase, where `metadata.list` measures 1,000 empty files and `sample_files` is above 0. It is also 0.0 when `sample_files` is 0, as [`sample_files`](#sample_files) describes. Neither 0.0 means a cold cache. The other nodes' values are in [`residency_min_pct`](#residency_min_pct) and [`residency_max_pct`](#residency_max_pct).

### `residency_min_pct`

`phases[].cache.residency_min_pct`, the lowest `residency_before_pct` among the nodes with `sample_files` other than 0. When all nodes measured no file, it spans every node that ran the phase. Each node's measuring rank measures that node's residency, so on one node it equals `residency_before_pct`. Under `as-is` a node's residency is what setup and earlier phases left there, so a file tree that rank 0 alone built, as in `workflow.git_clone` and `workflow.tar`, can be near 100 on rank 0's node and near 0 on the others, and a pooled latency then mixes reads from memory with reads from storage. A wide gap between it and [`residency_max_pct`](#residency_max_pct) under `as-is` says the phase did not read the same cache state on every node. `cold` holds every node to its limit, and `warm` holds only nodes whose files hold a byte to its limit, so both values stay within the policy's limit unless a `warm` node's files hold no byte. It is None when the residency of any node it spans is None, and in a record written before PRISM recorded it.

### `residency_max_pct`

`phases[].cache.residency_max_pct`, the highest `residency_before_pct` over the nodes that [`residency_min_pct`](#residency_min_pct) spans. It is None when the residency of any of those nodes is None, and in a record written before PRISM recorded it.

### `cold_after_ns`

`phases[].cache.cold_after_ns`, how long after its first fadvise the `cold` preparation of the `cache` block's measuring rank measured the sample of its own share within the cold limit, or last measured it, in ns. Only part 1c holds the node's residency to the limit. When the first pass meets the limit, the value is `first_pass_ns` plus the time to draw the sample, check that its files are observable, and measure it once, such as 1.9 to 2.1 s for one process over 100,000 files of 32 KiB on btrfs (measured, `prepare` with a 4,096-file sample). `_retry_cold` in `src/prism_bench/storage/cache.py` waits 250 ms before it advises again, so `cold_after_ns - first_pass_ns` below 250 ms means the first pass met the limit. Repeated fadvise can reach 30 s after the first pass where the client keeps written pages a while, as [Cache preparation](timing-protocol.md#cache-preparation) describes. It is None for `warm` and `as-is`.

### `first_pass_ns`

`phases[].cache.first_pass_ns`, how long the first fadvise pass of the `cold` preparation of the `cache` block's measuring rank took over its share of the node's files, in ns. Each rank of a node advises its own share at the same time, so on a node of k ranks the value covers about 1/k of the node's files, such as 43 ms for 2,000 files of 16 KiB on btrfs (measured, `data.read` on 4 ranks). It is None for `warm` and `as-is`, and in a record written before PRISM recorded it.

### `sample_files`

`phases[].cache.sample_files`, how many files `residency_before_pct` was measured over: every file the `cache` block's measuring rank measured for its node when there are at most 4,096, else the files under 4,096 positions spaced evenly through their bytes from a seeded start. That is at most 4,096, and fewer when a file holds several positions. It is 0 when the measuring rank had no file to measure, because the phase named none and the trees it prepared held none, as for a `data.write` phase, because all its paths were missing (`test_node_with_only_a_missing_tree_counts_outside_the_residency_spread` in `tests/unit/test_runner.py`), or when more than 4,096 files hold no bytes. `residency_before_pct` is then 0.0, which measured nothing and does not mean a cold cache. It is None when the residency is None, and in a record written before PRISM recorded it.

### `missing`

`phases[].cache.missing`, the count of paths that preparation found missing before the phase, once per path for each node and role. A missing tree root adds one, regardless of what was under it. When the `cold` sync's `stat` finds a named file's directory missing, preparation counts the directory once and skips its named files. `as-is` and `warm` count each of those files (`test_missing_named_files_count_by_policy` in `tests/unit/test_runner.py`). The count includes nodes with no sampled files. It is 0 when preparation found none and None in records written before PRISM counted them (`test_missing_cache_root_leaves_other_trees_prepared`, `test_node_with_only_a_missing_tree_counts_outside_the_residency_spread`, and `test_smoke_rejects_a_run_that_named_a_missing_tree` in `tests/unit/test_runner.py`, and `test_record_without_missing_cache_counts_loads` in `tests/unit/test_record.py`).

### `missing_first`

`phases[].cache.missing_first`, the first missing-path fault in node rank order, as `listdir of <path> raised ENOENT`. Within a node the tree walk comes first, then the shares in rank order. It is None when no missing path was recorded (`test_missing_cache_paths_keep_walk_and_rank_order` and `test_smoke_rejects_a_run_that_named_a_missing_tree` in `tests/unit/test_runner.py`, and `test_record_without_missing_cache_counts_loads` in `tests/unit/test_record.py`).

### `rank`

`phases[].per_rank[].rank`, the rank a per-rank share belongs to, from 0 to `ranks.world_size - 1`. In `error.rank` it is the rank that failed, or None when no single rank failed. In `writeback_errors[].rank` it is the job rank whose `syncfs` failed ([Cache preparation](timing-protocol.md#cache-preparation)).

### `duration_ns`

`phases[].per_rank[].duration_ns`, the rank's own `d_r = t1_r - t0_r` for the phase, in ns. In `coord.claim`, when the rank tried every task of its pass, `t1_r` is the end of its last winning rename, as [Ending the window at the last win](timing-protocol.md#ending-the-window-at-the-last-win) describes. `wall_ns` is the max over ranks of this value. It is above 0, as `t1_r` follows `t0_r` on a monotonic clock, and a record with a 0 fails validation.

### `start_lag_ns`

`phases[].per_rank[].start_lag_ns`, in ns, the time from the rank's `t0` to the start of fio's measured IO, after `ramp_time`, on the rank's own clocks, so no clock is compared across hosts. `t0` maps to the wall clock that stamps fio's logs through `wall_offset` when the phase starts, which reads the wall clock between two reads of the run clock. The lower lag counts from the latest `t0` those reads allow and the upper lag from the earliest, so every step between `t0` and fio's start counts. The rank's IO began with its earliest clone. Each clone began at or after `t0` plus `ramp_time` and at or before `exit_wall` less its `job_runtime`, and within its span when it has one. A clone's span comes from its `job_start` in fio's json+ output, the wall time in ms at which its measured IO began after `ramp_time`, which fio 3.36 and later report, and runs to 1 ms more, since fio rounds it down to whole ms (fio 3.41 time.c `set_epoch_time`). Without `job_start`, the span comes from fio's status report. On fio before 3.36, for a `time_based` section with a `runtime`, PRISM sends fio SIGUSR1 at `ramp_time` plus half the `runtime` after fio's start, when that is at least 1 s, and fio writes a report that gives each clone's `job_runtime` up to one clock reading, taken after the signal and before the report's `timestamp_ms` (fio 3.27 stat.c `__show_running_run_stats`). An earlier signal could reach fio before it sets its handler, which ends fio (fio 3.27 backend.c `run_threads`). The span then runs from the signal less the dumped `job_runtime` and 1 ms to `timestamp_ms` plus 1 ms less it. Before a clone's ramp ends, its `job_runtime` counts from its launch, and before fio launches it, for example under `startdelay`, from a zeroed epoch, so the report gives a clone a span only when the clone's final `job_runtime` up to `exit_wall` puts its start at or before the signal. Such a clone whose final `job_runtime` does not exceed its dumped one fails the run with exit 4 (`scenario_error`), since fio rewrites the `job_runtime` of a clone that ended before the report. A span ends no later than 998 ms before the clone's earliest fit line of its bandwidth log (see `bytes_per_s`), since fio stamps that line from the clone's start rounded down to whole ms, plus at least 999 ms, and the span is dropped when that leaves it empty. A log gives no lower end, since fio stamps a line whenever its sampler runs after the window closes, so a clone without a span gets no bound from it. The lag lies from the earliest lower end over the clones to the earliest upper end, each less `t0`, and this field holds the upper end. A span that ends by `t0` plus `ramp_time`, or a start that would end its clone after `exit_wall`, does not count, and the clone gets only the ramp and exit bounds. `d_r` counts from the earliest clone start, the lower end of its span or, without one, the origin its bandwidth log places (see `bytes_per_s`). It ends at the latest end any clone can have: the upper end of its span, or its log's origin plus 3 ms, plus its `job_runtime`. Those 3 ms are 1 ms because fio stamps the log from the clone's start rounded down to whole ms, and 2 ms because a log's fit lines can be stamped up to 2 ms early (see `bytes_per_s`), so the grid they set can lead the start by that much. The end takes those 2 ms so that the wall bound does not rest on the lines being on time. It comes no later than `exit_wall`. When a clone has neither, `d_r` is the longest of the clones' `job_runtime` and that window over the clones that have one. The upper lag is then `exit_wall` less the longest `job_runtime`, since that clone can end as late as `exit_wall` and no other clone's span bounds its end. A fio phase's `skew_bound_ns` adds the largest upper lag minus the smallest lower lag over ranks, since `d_r` counts from fio's first IO rather than `t0`. For `agent.session` and `agent.tools` with `agents_per_rank` above 1, for `coord.append` and `coord.lock` with `procs_per_rank` above 1, for `coord.visibility` with `pollers_per_rank` above 1, for `swarm.sqlite` with `sessions_per_rank` above 1 or `readers_per_rank` above 0, and for `swarm.eventlog` with `writers_per_rank` above 1, it is the time from the rank's `t0` to the first clock read after the release of the last of its agent or worker processes. For `agent.session` under `release=deadline`, outside probe phases, each agent's lag runs instead to the clock reading at which its wait for the shared start time ended, so the rank's lag is at least the raw file's `release_margin_ns`. For `agent.tools` in phase `startup` each agent's lag runs the same way to the end of its wait for the shared start time, so the rank's lag is at least 2 ms plus 20 µs per agent of the rank. It is None for every other phase.

### `exit_lag_ns`

`phases[].per_rank[].exit_lag_ns`, in ns, the time from fio's json+ `timestamp_ms`, which fio stamps after its jobs close their files and are reaped, to fio's exit on the rank's wall clock. It shows fio's teardown and exit, which `skew_bound_ns` leaves out. It is None when fio wrote no `timestamp_ms`, and for every phase fio did not time.

### `node`

`phases[].per_rank[].node`, the `node_rank` of the node the rank ran on, `phases[].client[].node`, the `node_rank` of the node whose counters the entry holds, and `writeback_errors[].node`, the `node_rank` of the node whose mount the failed `syncfs` reported on. A node's own throughput in a phase is the sum of its ranks' `bytes` over the max of their `duration_ns`.

### `target`

`phases[].per_rank[].target` and `phases[].client[].target`, the index into `targets` of the target the rank or the entry's node used, or None for a one-target job. Node k of a job with a target list uses entry `k % len(list)` of the list, so a path the list repeats gets more nodes, and `targets` holds each distinct path once in first-seen order.

### `sweep_nodes`

`phases[].sweep_nodes`, the node indexes that ran one sub-phase of a `node_sweep` job, in order. With `node_sweep` k on N nodes, each measured phase runs `ceil(N / k)` sub-phases, and sub-phase g runs nodes `g * k` to `min((g + 1) * k, N) - 1` while the others wait, so every field of the phase covers only those nodes. It is None for a phase every node ran, which includes every warmup phase.

### `window`

`phases[].window`, the name of the lead phase whose window this co-phase shares, as [Phases that share a window](timing-protocol.md#phases-that-share-a-window) describes, and None for a phase with a window of its own. The lead's `t0` and `t1` bound the ops of every phase that names it, so their `wall_ns`, `ops_per_s`, and throughput cover one window, and each keeps its own `latency` and, under a stonewall, the `straggler_ratio` of its own ops. A co-phase's `cache`, `client`, `node_counters`, and `mount_state` are None, because the lead's hold them for the window. Its `exhausted_ranks` is the lead's, because the stonewall cuts the lead's loop, which runs the co-phase's ops, so the co-phase gets the `work exhausted` caveat exactly when its lead does.

### `start_spread_ns`

`phases[].start_spread_ns`, in ns. Rank 0 maps each rank's `t0` for the phase to its own clock through the midpoint of that rank's clock offsets from the start and end calibrations, and this is the max minus the min. The phase's `skew_bound_ns` does not start from this value. It maps each rank's `t0` to an interval of rank 0 readings, widened by that rank's own clock error at both calibrations, takes the latest end minus the earliest start of those intervals, and adds the spread of the start lags for every phase that sets `start_lag_ns` ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). It is 0 for one rank.

### `drift_err_ns`

`timing.drift_err_ns`, in ns, the largest change of any rank's clock offset between the job's start and end calibrations. It is a diagnostic, and no bound adds it, because `skew_bound_ns` already places each rank's offset anywhere between its start and end values, widened by each calibration's error. It is 0 for one rank, and None when the run failed before the end calibration.

### `node_clock_ns`

`timing.node_clock_ns`, in ns, one `[least, greatest]` pair per node, in node order: the least and the greatest that the node's wall clock minus the record's clock can have been at either calibration. The record's clock is the one of `started_at` and each phase's `started_at`, rank 0's clock plus the wall offset it read at its anchor. Each rank reads its own wall offset, `time.time_ns()` between two reads of its clock, just before each calibration's barrier and sends it to rank 0. A node's pair covers each of its ranks: the rank's clock offset widened by its `offset_err_ns`, plus its wall offset range, less the anchor's. Like `skew_bound_ns`, it assumes that each offset moves monotonically between the two calibrations (a guess for an NTP-disciplined clock). `prism report` uses it to move a CPU policy reading's times, which a collector takes on the node's wall clock, to the record's clock ([CPU policy](remote.md#cpu-policy)). The pair bounds the offset only at the two calibrations and, under that guess, between them. A first reading lands before the start calibration and a last one after the end calibration, so the bound holds there only as far as the offset moves less than the margin between a reading and the work it brackets, which a steady NTP drift does (inferred). A step of the node's wall clock, such as `settimeofday` or an NTP step, before the start calibration, between the two calibrations, or after the end calibration is not bounded, and the bracket check cannot see it. It is None when the run failed before the end calibration and in a record written before PRISM recorded it, and a reading of such a record gives `clock unbounded`. A record whose list does not hold one pair per node of `ranks.num_nodes`, or with a pair whose least is above its greatest, bounds no clock either, and each of its readings gives `clock unbounded`.

### `stonewall_ns`

`phases[].stonewall_ns`, the window after which each rank stops starting ops, `round(duration_s * 10**9)`, in ns. It is None for fixed-work phases. Under a stonewall that a rank ran until, `straggler_ratio` is the lower median over ranks of `ops_r` divided by the min, because that rank's duration is about `stonewall_ns` and a slow rank shows as fewer ops. The median and the min run over the working ranks. When at least half the working ranks are slow, the lower median is a slow rank's count, so the ratio compares slow ranks with each other. It reads 1.0 when they are equally slow, however far behind the others they fell. With 2 working ranks the lower median is the smaller count, so the ratio is always 1.0. Read `per_rank[].ops` to find the slow ranks. A rank with no ops is idle and has load 1.0. Examples are an `agent.session` rank whose first step was due after the deadline and a `coord.replace` writer, which records no ops. A [paced](#paced-scans) `metadata.list` rank whose sleep to its first scan wakes at or after the stonewall is idle too, and so is an `agent.session` rank whose agents all wake from their first pause at or after it. Neither starts an op, so each ends with 0 ops, though it was late rather than out of work. A `coord.claim` rank that won no race is idle as well. Its lost renames are not ops, so it ends with 0 ops, though it lost every race rather than running out of work. A phase with no working rank has `straggler_ratio` 1.0. A phase whose every rank ended before the stonewall did fixed work, as [`exhausted_ranks`](#exhausted_ranks) describes, so it takes the caveats of a fixed-work phase and keeps the duration ratio of [`straggler_ratio`](#straggler_ratio). Each of its ranks made all its ops, so op counts would compare the lengths of the ranks' op lists rather than their speed. A `straggler_ratio` criterion judges that duration ratio ([How a criterion is judged](qualification.md#how-a-criterion-is-judged)). `_stonewall` in `src/prism_bench/runner.py` applies the test of `fixed_work`. A record written before the runner did so holds the op-count ratio for such a phase. The run summary shows that stored value, in its own cells, since each benchmark with a `duration_s` param raised its `scenario_version` with this rule. A `straggler_ratio` criterion on such a record is inconclusive with `work exhausted`, because its stored ratio is not the duration ratio of its `per_rank` (`op_count_straggler` in `src/prism_bench/plan/evaluate.py`).

### `exhausted_ranks`

`phases[].exhausted_ranks`, the number of ranks that had work in the phase and whose ops ended before `stonewall_ns`, so their work ran out before the window closed. A rank's ops end at `t1_r`, except in a phase with `fsync_dir`, where they end at the clock reading after the rank's last op, before its directory fsync. In `coord.claim`, a rank that tried every task of its pass has `t1_r` at the end of its last win, so it counts when that win came before the stonewall. A rank that the stonewall stopped keeps `t1_r` at the end of its loop, at or after the stonewall, so it does not count. It is None for a phase without a stonewall. A rank had work when `op_range` gave it an index in the phase or it completed an op there. A rank without work never counts, whatever its window, as when its role has nothing to do in the phase and it returns without taking an index from `op_range`. A `coord.pingpong` partner follows its initiator's rounds without `op_range` and records no ops, so it never counts. Of a pair that ran all `rounds` before the stonewall, only the initiator counts. A `coord.replace` writer records no ops but takes its rounds from `op_range`, so it counts when its rounds run out before the stonewall. A rank without work differs from an idle rank, one that completed no op, as [`concurrency_ratio`](#concurrency_ratio) and [`stonewall_ns`](#stonewall_ns) use the word. Every rank without work is idle, but an idle rank can have had work, as that writer does. `_stonewall` in `src/prism_bench/runner.py` counts the ranks.

When some ranks ran out while another rank's window lasted to the stonewall, the phase ran below full load for part of its window. It then gets the caveat `work exhausted`. When every rank's ops ended before the stonewall, each rank did all its work, as in a fixed-work phase. The phase then gets no `work exhausted` caveat, the `imbalanced` rule of [`concurrency_ratio`](#concurrency_ratio) applies to it, and its `straggler_ratio` compares durations. That holds when `wall_ns`, the largest `d_r`, is below `stonewall_ns`, or when `exhausted_ranks` equals `world_size`, as when every rank's directory fsync ended after the stonewall. A rank without work never counts in `exhausted_ranks`, so when such a rank's window lasts to the stonewall while every rank with work ran out, the phase is not fixed work: it keeps the op-count `straggler_ratio` and gets `work exhausted`. `fixed_work` in `src/prism_bench/plan/evaluate.py` applies that test for `phase_caveats` and the run summary.

### `scenario_version`

`scenario_version`, the `version` of the scenario that ran, from 1. The scenario's code raises it by one with each change to what the scenario measures. The summary never puts two versions in one cell or compares them, and a criterion over records of two versions is `inconclusive` ([qualification.md](qualification.md#how-a-criterion-is-judged)). It is None in a record written before PRISM recorded it.

### `neighbor_version`

`neighbor_version`, the `version` of the neighbor's scenario in a neighbor job, which counts as `scenario_version` does. It is None without a neighbor and in a record written before PRISM recorded it.

### `checked`

`semantics[].checked`, the number of events, such as operations or records, that one POSIX property check judged. The `fcntl_exclusion` check of `swarm.sqlite` under `share=file` counts transactions, but when a read error cuts its read of the database short after a fault, it counts the values it read, the integrity result, the counter, and each row, so it claims no transaction it did not read. A failed integrity check counts in no violation: it is wrong data on every mount.

### `violations`

`semantics[].violations`, the number of judged events that broke the property. The property held when it and `timed_out` are 0 and [`checked`](#checked) is above 0. A violation fails the run only when every rank's mount promises the property, as docs/posix-semantics.md describes.

`visible_within_timeout` has two rules for a late event, and each scenario sets its own deadline from `timeout_s`. `coord.visibility`, `swarm.board`, and `swarm.publish` judge a wait by when the reader's last try began. A try that started before the deadline and saw the change is in time however late it returns, since it may have seen the change as soon as it started, and a try that started at or after the deadline is late even when it sees the change. The deadline of a `coord.visibility` or `swarm.board` poll is `timeout_s` after the reader's clock reading `b` at the end of the collective that follows the change. A `coord.visibility` partner with `pollers_per_rank` above 1 reads `b` before it tells its pollers to poll, so the handoff counts against `timeout_s`. A `swarm.board` poll whose first try started at or after the deadline, because the reader was still polling its other boards, and saw the change decides nothing and counts in neither check, since no try of it missed the change in time. Their `timeouts` of [board and new-name polls](#board-and-new-name-polls) count the same polls. A `swarm.publish` evaluator has one deadline per publisher: `timeout_s` after it read the publisher's count of published attempts, at most `timeout_s` after the stonewall, and with `duration_s=null` `timeout_s` after the phase starts. It makes no look for a publisher past that deadline. `swarm.eventlog` judges whether the consumer had read a segment's bytes by its deadline, `timeout_s` after the window, or with `duration_s=null` after the consumer's last new line. So a segment read that ends at or after the deadline counts its seal as not read within it, and the read's bytes are still judged for `close_to_open`.

### `timed_out`

`semantics[].timed_out`, the number of events whose wait passed the scenario's `timeout_s` with nothing that broke the property, such as a `coord.pingpong` round whose flag or ack came too late. It is 0 for checks that have no deadline, and in a record written before PRISM recorded it. A promised check with timeouts and no violation fails the run as inconclusive, with kind `scenario_error` and not `verify_mismatch`, as docs/posix-semantics.md describes.

### `faults`

`semantics[].faults`, the storage errors that the check's readers met and that it judged as no event, counted by syscall and errno as `{"stat ESTALE": 1}`, so `checked` leaves those events out. An errno the scenario counts only, such as ESTALE, leaves the run ok, so this is where an ok run shows it beside the check. A check judges an error it defines, such as the ENOENT of a missing board, as a violation instead, and that error is not here. A `coord.lock` check also counts under `pread RESIDUE` each op whose `pread` of the owner slot found a value that a failed clear may have left there. No rank can tell such a find from one of a holder still there, so `checked` and `violations` leave it out, and a `pread RESIDUE` above 0 says how many of the run's finds the exclusion check left unjudged. `prism report` and the evidence page show it after `checked` as `<n> unjudged lock observations`, and leave it out of the storage errors. It is `{}` for a check whose reads met none, which `prism report` and the evidence page show as `none`. A record written before PRISM recorded it lacks the field, which they show as `not recorded`.

### `misses`

`semantics[].calls` maps each syscall of the check's reads to its count, and `semantics[].misses` counts the calls among them that found no file, keyed `<syscall> ENOENT`, so `misses["stat ENOENT"]` over `calls["stat"]` is the miss rate of stat. Only the `swarm.board` check of phase `race` fills them, under `check=size` and `check=digest`, with the sums of the readers' raw [`calls` and `misses`](#board-and-new-name-polls). Each miss is one violation of the check. `checked` there counts the whole reads plus the misses plus the boards whose final generation a reader had not seen by `timeout_s`, which also count in `timed_out`, not the stats, so `violations` over `checked` is not a miss rate. The violation message, the semantics table of `prism report`, and the dashboard print each syscall's misses over its calls instead, as `stat ENOENT 3 in 1,000,000 calls (3 per 1M); open ENOENT 0 in 1,000 calls; read ENOENT 0 in 1,000 calls`, then `<n> torn or older in <m> whole reads` for the other violations, where `m` leaves out the misses and the timeouts. Both maps are `{}` for every other check. For a `swarm.board` record written before PRISM recorded them, `prism report` fills them from the race raw files when those hold `calls`.

## Findings at rank 0

### `findings_complete`

`findings_complete`, whether every rank's findings had reached rank 0 when it wrote the record. It is false in the copy written with `teardown` `pending`, and in the record written after teardown when rank 0 met a lost rank, when a rank's doc of the end of the run did not reach rank 0 within its wait, or when a forked worker of a rank died before it sent its findings, as `_collected` in `src/prism_bench/runner.py` decides (`tests/unit/test_unsettled.py`). It is true otherwise, and None in a record written before PRISM recorded it. A plan cell with such a record stays `inconclusive` beside a passing retry, unless a record of the cell read back wrong data or broke a promised property, which fails the cell, as `unsettled` in `src/prism_bench/plan/evaluate.py` decides (`test_incomplete_findings_leave_the_cell_unsettled` in `tests/unit/test_plan_evaluate.py`).

## Untimed stages

These five fields give the cost of the work around the phases, which no timed span or phase window holds ([timing-protocol.md](timing-protocol.md)). Each rank measures its own time in a stage on the run's clock, summed over every pass or phase in which it ran the stage. That time counts any wait for other ranks inside the stage, such as the barriers of cache preparation. The record keeps the largest over ranks, which is how long the job spent in the stage. Rank 0 gathers them once every rank verified the last pass, and takes each rank's again at the end of the run, from what that rank hands it through `Comm.finish`, so the copy written with `teardown` `pending` has no `teardown_ns` except in a neighbor job, whose victim tears down between passes. The record written after teardown keeps the largest of each rank's values at the end of the run, or, for a rank whose values did not reach rank 0 then, such as a lost rank, its values of the first gather, none when it was lost before that gather (`test_rank_lost_after_the_workdir_removal_fails_the_teardown` and `test_a_rank_lost_before_any_gather_keeps_the_survivors_stage_times` in `tests/unit/test_runner.py`).

### `setup_ns`

`setup_ns`, in ns, the time in the requirement check before the first pass and in the scenario's `setup`.

### `prepare_ns`

`prepare_ns`, in ns, measures each phase's cache preparation from the write-back of the files ranks named with `ctx.write_back` through the residency measurement of the node's files, including the barrier after the write-back step when a job has more than one rank and one rank per node (`test_slow_writeback_ends_before_every_drop_and_advice` in `tests/unit/test_writeback.py`). Under every policy it grows with the regular files in the trees named by ranks on the node, including the workdir of each rank that names no tree, since the measuring rank of each node lists them and stats or opens each one. The listing, the `as-is` stats, and the residency calls of the `as-is` and `warm` measurements run on up to 32 threads where their calls wait on the storage ([Cache preparation](timing-protocol.md#cache-preparation)).

### `deferred_ns`

`deferred_ns`, in ns, the time after each phase's `t1` in the work the phase deferred: closing each fd passed to `ctx.defer_close` and calling each function passed to `ctx.defer_call`, such as a scenario's raw doc writes, before the closing barrier, and calling each function passed to `ctx.defer_next`, such as the herd warmup of `agent.tools`, after the closing counter readings. A rank starts the stage only after a phase that deferred some work, so the field is None when no rank's phase deferred any.

### `verify_ns`

`verify_ns`, in ns, the time of the verify stage: the scenario's `exchange`, if it has one, and the exchange of the shares that follows it, its `verify`, and on rank 0 its `judge`, which rank 0 logs as a second part of the stage (`test_verify_time_holds_the_exchange_and_rank_0s_judge` in `tests/unit/test_runner.py`).

### `teardown_ns`

`teardown_ns`, in ns, the time of the teardown stages: between passes the time of the release step, which calls the scenario's `release` when it has one, and of the scenario's `teardown`, and after the last pass the time from the start of the release step to the end of the workdir removal, which includes the meeting of every rank between the two.

## CPU policy lead

### `cpu_policy_lead_ns`

`cpu_policy_lead_ns`, in ns, the time that the job's `launch.sh` slept after it wrote its `nodes` marker and before it started PRISM, under a site with `cpu_policy`, so that the collector's first reading of each node can end before the first measured phase starts ([CPU policy](remote.md#cpu-policy)). The wait comes before the run starts, so no timed span, phase window, or untimed stage holds it, and the record's `started_at` comes after it. Rank 0 reads it from `PRISM_CPU_POLICY_LEAD_NS`, which `launch.sh` exports after the sleep. It is 0 when the variable is unset, as on a site without `cpu_policy`, with `cpu_policy.lead_s` 0, or in a run started by hand, and also when `launch.command` does not pass the job's environment to the ranks, as `srun --export=NONE` would not, null when the variable holds no whole number, and null in a record written before PRISM recorded it. A lead tells the reader that the job gave its first reading time to land. It proves nothing by itself: the report still checks that each reading brackets the work window.

## NFS client counters

`phases[].client` holds one entry per node, mount, and op class, read by the lowest rank of each node and mount from `/proc/self/mountstats` after every rank's cache preparation and again after the phase's closing barrier, as docs/timing-protocol.md describes. The counters cover every process on the node that used the mount in that window. Each entry's `interval_ns` is the monotonic time in ns between those two readings, which holds more than the phase window, so a rate of these counters divides by it, not by the phase's `wall_ns`; it is None in a record written before PRISM recorded it. Op class `data` sums the ops on file contents, `DATA_OPS` in `src/prism_bench/storage/clientstats.py`: `READ`, `READ_PLUS`, `WRITE`, `COMMIT`, `ALLOCATE`, `DEALLOCATE`, and the server-side `COPY` and `CLONE`, which act on file contents without moving them through the client. A Linux client reads with `READ_PLUS` instead of `READ` from an NFSv4.2 server that supports it (inferred from fs/nfs/nfs4proc.c). Op class `metadata` sums every other per-op line outside `STATE_OPS`, such as `GETATTR`, `LOOKUP`, `OPEN`, `LOCK`, `SEEK`, and `LAYOUTGET`, and so also an op that this doc does not name. `STATE_OPS` holds the ops that the NFS client sends on its own to keep its lease, session, and state or to probe the server at mount, and they count in neither class, but in the `state_calls` of [Mount state](#mount-state): `NULL`, `RENEW`, `SEQUENCE`, `SETCLIENTID`, `SETCLIENTID_CONFIRM`, `EXCHANGE_ID`, `CREATE_SESSION`, `DESTROY_SESSION`, `DESTROY_CLIENTID`, `BIND_CONN_TO_SESSION`, `RECLAIM_COMPLETE`, `GET_LEASE_TIME`, `SERVER_CAPS`, `FSINFO`, `PATHCONF`, `FS_LOCATIONS`, `SECINFO_NO_NAME`, `TEST_STATEID`, `FREE_STATEID`, `FSID_PRESENT`, and `DELEGRETURN` (inferred from fs/nfs/nfs4proc.c and fs/nfs/nfs4state.c). It also holds the pNFS upkeep ops that carry no file data, `LAYOUTRETURN`, `GETDEVICEINFO`, `LAYOUTSTATS`, and `LAYOUTERROR` (RFC 8881, sections 18.44 and 18.40, and RFC 7862, sections 15.7 and 15.6). Each entry's `target` is the reading rank's target, None in a one-target job. A target without per-op stats, such as a local filesystem, has one entry per node and mount whose `op_class` and counters are None. A per-op counter falls when a field of an op is lower in the second reading or the op's line is gone from it, as after a remount, which resets every count. A node and mount whose counters fell has the same one entry with every counter None, since no difference of that pair is known (`tests/unit/test_clientstats.py::test_fallen_counters_read_unknown`). A sum of the phase's calls over its entries would leave out that node's calls, so every such sum is None while an entry counts no RPCs (`rpcs_counted` in `src/prism_bench/record.py`): [`wire_per_op`](#wire_per_op), [`md_ops_per_s`](#md_ops_per_s), and the summary's `md_calls_per_op`, `writes_per_record`, and `commits_per_record`. [`copy_offload`](#copy-offload) then never judges the phase offloaded (`tests/unit/test_clientstats.py::test_sums_over_nodes_leave_a_fallen_node_unknown`). No threshold applies to these counters, because a phase that saturates the storage causes retransmits by itself.

### `rpc_ops`

`phases[].client[].rpc_ops`, the RPCs of the op class that completed on the node during the phase.

### `rpc_retrans`

`phases[].client[].rpc_retrans`, the transmissions of the op class minus `rpc_ops`, so the RPCs the client sent again after a timeout or a dropped connection.

### `queue_mean_ns`

`phases[].client[].queue_mean_ns`, in ns, the summed `queue` milliseconds of the op class times 10**6 over `rpc_ops`, or None at 0 ops. The kernel's queue time is the wait on the client before the RPC is sent (net/sunrpc/stats.c), so a high value with a normal `rtt_mean_ns` points at the client, such as metadata RPCs queued behind data RPCs on one transport.

### `rtt_mean_ns`

`phases[].client[].rtt_mean_ns`, in ns, the summed `rtt` milliseconds times 10**6 over `rpc_ops`, or None at 0 ops: the time from sending each RPC to its reply, network and server.

### `exe_mean_ns`

`phases[].client[].exe_mean_ns`, in ns, the summed `execute` milliseconds times 10**6 over `rpc_ops`, or None at 0 ops: the time from creating each RPC to its completion, so at least the queue time plus the round trip.

### `rpc_depth_mean`

`phases[].client[].rpc_depth_mean`, in RPCs, the summed `execute_sum_ns` of the entry's `calls` over its `interval_ns`, an estimate, not a bound, of the mean count of the op class's RPCs in flight on the node and mount between the two readings (Little's law). The kernel sums each op's execute time in ns and prints the sum in whole ms (inferred, net/sunrpc/stats.c, `_print_rpc_iostats`), so the truncation moves the value by less than the count of the entry's `calls` times 10**6 over `interval_ns`, in either direction. The kernel adds an RPC's whole execute time when the RPC completes, so an RPC that started before the first reading and completes inside the interval adds time from outside it, and one that is still in flight at the second reading adds none (inferred, net/sunrpc/stats.c, `rpc_count_iostats_metrics`). 0.0 when the class had no calls, and None off NFS and in a record written before PRISM recorded it.

### `wire_per_op`

`phases[].wire_per_op`, in RPCs per op: the wire ops per PRISM op, as [Op vocabulary](terms.md#op-vocabulary) names them. It is the [`rpc_ops`](#rpc_ops) of the phase's `client` entries, summed over nodes and both op classes, over the phase's `ops`. `STATE_OPS` stay out of it, as they stay out of `rpc_ops`. The counters cover every process on each node that used the mount between the two readings, which span more than the phase window. So it also counts RPCs that other processes caused.

It is None in these cases:

- An entry of `client` has no `rpc_ops`, as on a local or Lustre target or for a node and mount whose per-op counters fell between the readings. A sum without that node's RPCs would count too few, since its ranks also did ops.
- The phase did 0 ops.
- `client` is None, as on a co-phase and on a neighbor's phase.
- The phase is a lead with co-phases. Its counters also hold the RPCs of its co-phases' ops.
- The phase is a `contended` pass. Its counters also hold the neighbor's RPCs.
- The record was written before PRISM recorded it.

### `op_counts`

`client_idle_use[].op_counts` maps each NFS op name outside `STATE_OPS` whose count rose on the node's mount during the idle window to how much it rose, such as `{"READ": 1}`, in op-name order, as docs/timing-protocol.md describes. It covers every process on the node that used the mount in the window.

### `calls`

`phases[].client[].calls` maps each op of the entry's op class whose call count rose on the node's mount during the phase to its counters, in op-name order, from the same two mountstats readings. The `ops` of an entry's calls sum to its `rpc_ops`. Its fields, read from the op's line of `/proc/self/mountstats`, are `ops`, `bytes_sent`, `bytes_recv`, `rtt_sum_ns`, `execute_sum_ns`, and `errors`. Divide a sum by `ops` for the mean of one op, such as the round trip of `READ` alone, which `rtt_mean_ns` mixes with the other data ops.

### `bytes_sent`

`phases[].client[].calls.<op>.bytes_sent`, the bytes the node sent for the op's calls during the phase, RPC headers included (inferred from net/sunrpc/stats.c).

### `bytes_recv`

`phases[].client[].calls.<op>.bytes_recv`, the bytes the node received in replies to the op's calls during the phase, RPC headers included.

### `rtt_sum_ns`

`phases[].client[].calls.<op>.rtt_sum_ns`, in ns, the summed round trips of the op's calls, the kernel's whole milliseconds times 10**6.

### `execute_sum_ns`

`phases[].client[].calls.<op>.execute_sum_ns`, in ns, the summed times from creating each of the op's calls to its completion, the kernel's whole milliseconds times 10**6.

### `errors`

`phases[].client[].calls.<op>.errors`, the op's calls that completed with an error status during the phase. A kernel before statvers 1.1 prints no error column, and the count reads 0 there.

### `samples`

`phases[].client[].llite.<counter>.samples`, on a Lustre target, the events the llite stats counter counted on the node during the phase, such as reads for `read_bytes` or opens for `open`. `bytes` is the sum of a counter in bytes, and `time_ns` the sum of a counter in usecs, times 1,000. `llite` is None where the stats are unreadable, which docs/timing-protocol.md describes, and then `llite_unreadable` says why, as `listdir of /sys/kernel/debug/lustre/llite raised EACCES (needs root)`, `2 llite directories of lfs in /proc/fs/lustre/llite` for two mounts of one filesystem, or the error of the read of `stats`. A llite counter that fell between the readings, as after a remount, is not detected: it reads as a smaller rise or drops out of `llite`, unlike the NFS counters, which then read unknown.

### `time_ns`

`phases[].client[].llite.<counter>.time_ns`, in ns, the summed time of the counter's samples during the phase, for a counter whose unit is usecs, else None.

### `lock_count`

`phases[].client[].ldlm.<namespace>.lock_count`, on a Lustre target, the DLM locks the node's client held in the lock namespace after the phase, from `/sys/fs/lustre/ldlm/namespaces/<namespace>/lock_count`, which any user can read. `ldlm` maps each namespace whose name starts with the mount's filesystem name, such as `lfs-MDT0000-mdc-<id>` for a metadata target and `lfs-OST0000-osc-<id>` for an object target, so two mounts of one filesystem share its entries. It is a reading after the phase, not a rise. `ldlm` is None where the directory is unreadable, and `lock_count` where its file is.

### `lru_size`

`phases[].client[].ldlm.<namespace>.lru_size`, the most unused locks the client keeps in the namespace's LRU after the phase, 0 when the client sizes the LRU itself (lustre/ldlm/ldlm_resource.c). A count of held locks near a fixed `lru_size` means the client cancels locks to stay under it, which costs a lock request on the next access.

### `lock_unused_count`

`phases[].client[].ldlm.<namespace>.lock_unused_count`, the unused locks in the namespace's LRU after the phase, from its `lock_unused_count` file. A `lock_count` near `lru_size` with `lock_unused_count` at 0 means every lock the client holds is in use, so its LRU has none to cancel. None where the file is unreadable and in a record written before PRISM recorded it.

### `lru_max_age_ns`

`phases[].client[].ldlm.<namespace>.lru_max_age_ns`, in ns, the age after which the client cancels an unused lock of the namespace, a setting read after the phase from its `lru_max_age` file, which Lustre 2.15 prints in ms (inferred, lustre/ldlm/ldlm_resource.c, lru_max_age_show). None where the file is unreadable and in a record written before PRISM recorded it.

### `mdc_max_rpcs_in_flight`

`phases[].client[].mdc_max_rpcs_in_flight.<mdc>`, the most metadata RPCs the node's client keeps in flight to one metadata target, from `/sys/fs/lustre/mdc/<mdc>/max_rpcs_in_flight` after the phase, for each metadata client of the mount's filesystem. A metadata phase whose ranks per node exceed it queues its RPCs on the client. None where the directory or the file is unreadable.

## Mount state

`phases[].mount_state` holds one entry per node and mount, from the same two readings as the [NFS client counters](#nfs-client-counters), so it covers the whole phase step and every process on the node that used the mount. Each entry's `node` and `target` are those of the `client` entries. `statfs_before` and `statfs_after` hold the statvfs(3) of the reading rank's target, taken just before the first counter reading and just after the second, because a statvfs of an NFS mount sends an `FSSTAT` (NFSv3) or `STATFS` (NFSv4) RPC that the counters would otherwise count (inferred, fs/nfs/super.c, nfs_statfs). They are read on every filesystem, and their fields have their own headings. On NFS, `state_calls` maps each op of `STATE_OPS` whose calls rose to the same counters as [`calls`](#calls), the RPCs the client sent on its own that the `client` entries leave out, such as `SEQUENCE` and `TEST_STATEID`. `events`, `transports`, and `osc` are described below. A target without an NFS block, such as a local or Lustre target, has one entry per node and mount whose `state_calls`, `events`, and `transports` are None, and `osc` is None off Lustre. `unread` maps `state_calls`, `events`, or `transports` to why it is None on NFS: `counter fell between readings`, as after a remount, for `state_calls` when a per-op counter of any op fell, `transport count changed from 2 to 1`, or `transport 3 changed from tcp to rdma`, `osc` to why it is None on Lustre, such as `listdir of /sys/fs/lustre/osc raised EACCES (needs root)`, and `statfs` to why a statfs reading is None, such as `statvfs of /mnt/nfs raised ESTALE`. `mount_state` is None on a neighbor's phase and in a record written before PRISM recorded it.

### `events`

`phases[].mount_state[].events` maps each counter of the `events:` line of the mount's block to its rise between the two readings, zeros included, in the kernel's order (include/linux/nfs_iostat.h): `inode_revalidate`, `dentry_revalidate`, `data_invalidate`, `attr_invalidate`, `vfs_open`, `vfs_lookup`, `vfs_access`, `vfs_update_page`, `vfs_read_page`, `vfs_read_pages`, `vfs_write_page`, `vfs_write_pages`, `vfs_getdents`, `vfs_setattr`, `vfs_flush`, `vfs_fsync`, `vfs_lock`, `vfs_release`, `congestion_wait`, `setattr_trunc`, `extend_write`, `silly_rename`, `short_read`, `short_write`, `delay`, `pnfs_read`, and `pnfs_write`. The `vfs_*` counters count the calls that processes made into the NFS client, which the client's caches can serve without an RPC (inferred, fs/nfs/dir.c, fs/nfs/file.c, and fs/nfs/inode.c, the `nfs_inc_stats` calls). `silly_rename` counts the files that the client renamed to a `.nfs` name because a process on the node still held them open when they were removed (inferred, fs/nfs/unlink.c).

### `transports`

`phases[].mount_state[].transports[]` holds one entry per `xprt:` line of the mount's block, in print order, matched between the two readings by position. `proto` is the line's protocol, such as `tcp`. A mount with `nconnect=16` opens 16 connections (nfs(5)), each with its own line (inferred, net/sunrpc/stats.c, rpc_clnt_show_stats). The per-op counters belong to the mount, but a transport belongs to the client of the server, which other mounts of the same server and options can share, so a transport's counts can hold their RPCs too (inferred, fs/nfs/client.c). Every count and mean of an entry is None for a protocol whose line PRISM does not read, such as `rdma`.

### `connects`

`phases[].mount_state[].transports[].connects`, the times the transport connected during the phase step, as it does after a dropped connection. None for `udp`, which prints no connect count.

### `sends`

`phases[].mount_state[].transports[].sends`, the requests the transport sent during the phase step.

### `recvs`

`phases[].mount_state[].transports[].recvs`, the replies the transport received during the phase step.

### `bad_xids`

`phases[].mount_state[].transports[].bad_xids`, the replies whose transaction id matched no request the transport was waiting on.

### `slots_mean`

`phases[].mount_state[].transports[].slots_mean`, in requests, the mean count of requests sent and not yet answered at each send of the phase step, the one being sent included: the rise of the line's `req_u` over the rise of `sends` (inferred, net/sunrpc/xprt.c, xprt_request_transmit). None at 0 sends.

### `backlog_mean`

`phases[].mount_state[].transports[].backlog_mean`, in requests, the mean length of the transport's backlog queue, the requests waiting for a slot, at each send of the phase step: the rise of `bklog_u` over the rise of `sends`, the average backlog queue length that `mountstats(8)` prints. A value above 0 on one transport while the others read 0 shows requests queued behind that one connection. None at 0 sends.

### `sending_mean`

`phases[].mount_state[].transports[].sending_mean`, in requests, the mean length of the queue of requests waiting to be sent at each send, the rise of `sending_u` over the rise of `sends`. None at 0 sends and on a line before statvers 1.1, which lacks `sending_u`.

### `pending_mean`

`phases[].mount_state[].transports[].pending_mean`, in requests, the mean length of the queue of requests waiting for a reply at each send, the rise of `pending_u` over the rise of `sends`. None at 0 sends and on a line before statvers 1.1.

### `max_slots`

`phases[].mount_state[].transports[].max_slots`, the most slots the transport ever had in use, read after the phase. It is a high-water mark since the transport was made, not a value of the phase.

### `osc`

`phases[].mount_state[].osc` maps each object storage client of the mount's filesystem, one per object storage target, named `<fsname>-OST<index>-osc-<id>`, to its grant and free space at the two readings. The names come from `/sys/fs/lustre/osc`, and each value from the client's file in `/sys/fs/lustre/osc/<name>` or else in `/proc/fs/lustre/osc/<name>`, which any user can read on Lustre 2.15. Two mounts of one filesystem share these entries. A client that appeared between the readings has None before the phase. The client caches the target's free space for about 1 s (inferred, lustre/obdclass/lprocfs_status.c, kbytesavail_show), so a value can lag its reading by that much, and a dip that recovers before the closing barrier does not show.

### `grant_bytes_before`

`phases[].mount_state[].osc.<name>.grant_bytes_before`, in bytes, the client's `cur_grant_bytes` at the first reading: the space its object storage target granted it for writes it caches before sending. A client whose grant is 0 cannot cache writes and sends each one to the server at once (inferred, lustre/osc/osc_cache.c). None where the file is unreadable.

### `grant_bytes_after`

`phases[].mount_state[].osc.<name>.grant_bytes_after`, in bytes, `cur_grant_bytes` at the second reading. None where the file is unreadable.

### `avail_bytes_before`

`phases[].mount_state[].osc.<name>.avail_bytes_before`, in bytes, the client's `kbytesavail` times 1024 at the first reading, the free space of its object storage target as the client last saw it. A write to a file whose objects sit on a full target fails with `ENOSPC` even when other targets have room. None where the file is unreadable.

### `avail_bytes_after`

`phases[].mount_state[].osc.<name>.avail_bytes_after`, in bytes, `kbytesavail` times 1024 at the second reading. None where the file is unreadable.

### `inodes_total`

`phases[].mount_state[].statfs_before.inodes_total` and `statfs_after.inodes_total`, statvfs `f_files`, the inodes the target's filesystem has. A filesystem that does not count inodes, such as btrfs, gives 0 here and in `inodes_free` (statfs(2)).

### `inodes_free`

`phases[].mount_state[].statfs_before.inodes_free` and `statfs_after.inodes_free`, statvfs `f_ffree`, the inodes still free. On a target that no other process uses, a phase that creates N files lowers it by N. On a shared filesystem other clients move it too, and on xfs, which sizes its inode count from its free space, a write can move it as well (inferred, fs/xfs/xfs_super.c, xfs_fs_statfs). xfs since Linux 5.15 frees an unlinked inode in a background worker, which statfs starts but does not wait for, and no call an unprivileged process can make waits for it, `syncfs` included. So on xfs a phase can count the frees of inodes unlinked just before it, such as the file that the O_DIRECT probe of `prism run` creates and deletes in the target before the first phase, and a phase that creates N files can lower `inodes_free` by less than N (measured with the tracepoints `xfs_inode_set_need_inactive`, `xfs_inode_inactivating`, and `xfs_inodegc_flush` on Linux 6.16).

### `avail_bytes`

`phases[].mount_state[].statfs_before.avail_bytes` and `statfs_after.avail_bytes`, in bytes, statvfs `f_bavail` times `f_frsize`, the space an unprivileged process may still write, which leaves out the blocks a filesystem such as ext4 reserves for root. The two readings bound neither the lowest nor the highest value inside the phase: space that a phase took and gave back before the closing barrier does not show.

### `total_bytes`

`phases[].mount_state[].statfs_before.total_bytes` and `statfs_after.total_bytes`, in bytes, statvfs `f_blocks` times `f_frsize`, the size of the target's filesystem.

## Failed phase

`failed_phase` holds the `client`, `node_counters`, and `mount_state` of the phase that failed, which has no `phases` entry, read at the same two points as those of a phase that completed, so a record that failed with `ENOSPC` keeps the free space and inodes around the phase that ran out. Their fields are those of `phases[]` above, and `name` is the phase's name, or the name of its window's lead when it shares a window. When a rank was lost after the phase started and before rank 0 had gathered it, `failed_phase` holds only rank 0's own readings, none when rank 0 sat the phase out or met the loss before its closing counter readings. `failed_phase` is None when no phase failed, when the failure came before the phase started, as in cache preparation, and in a record written before PRISM recorded it.

## Paced scans

`phases[].scans` holds the paced directory scans of a `metadata.list` phase run with `scan_rate`, and is None on every other phase. Rank 0 reduces it from every rank that ran the phase, and each percentile is the nearest rank over the scans of all of those ranks pooled, None under the sample floors of `nearest_rank`, as in [`latency`](#latency). Each scan is one op of the phase, and scan k of the job is due `k / scan_rate` seconds after the phase start, for each k whose due time comes before the stonewall. `response` holds `p50_ns`, `p90_ns`, and `p99_ns` of each scan's end minus its due time, so a scan that started late because the one before it ran long counts its wait. `per_entry` holds the same percentiles of each scan's time from its start to its end over the entries it listed. `response` and `per_entry` cover the `done` scans only. A due scan that a rank never started is left out. Each rank's due times are `world_size / scan_rate` seconds apart. When every scan of a rank takes longer than that, each scan's response is longer than the one before it. The scans that the rank never started would then have had longer responses than the ones it ran. After a stall that the rank recovered from, they can have shorter responses than the scans that the stall delayed. So when `done` is below `due`, `response` can be lower or higher than it would be over every due scan (inferred, arithmetic). The phase's `latency` times each scan from its start, as every op is timed, so it hides the wait that `response` shows. The `metadata.list` page gives the scenario's schedule.

### `scan_rate`

`phases[].scans.scan_rate`, in scans per second, the `scan_rate` param of the run, the rate the schedule asks of the whole job.

### `due`

`phases[].scans.due`, the scans of the job due before the stonewall, `ceil(scan_rate * stonewall_ns / 10**9)`.

### `done`

`phases[].scans.done`, the scans that the ranks started before the stonewall, which equals the phase's `ops`. A scan that raised fails the run. `response` and `per_entry` cover these scans only. When `done` is below `due`, `response` can be lower or higher than it would be over every due scan, as [Paced scans](#paced-scans) explains.

### `entries`

`phases[].scans.entries`, the entries that the scans listed, summed over every scan of every rank.

### `scans_per_s`

`phases[].scans.scans_per_s`, in scans per second, `done` over the phase's `wall_ns`, so a last scan that ends after the stonewall lowers it. Below 19/20 of `scan_rate`, `RATE_MISSED_BELOW` in `src/prism_bench/plan/evaluate.py`, the phase gets the caveat `rate missed`, which rejects no criterion, as [How a criterion is judged](qualification.md#how-a-criterion-is-judged) explains.

### `md_ops_per_s`

`phases[].scans.md_ops_per_s`, in calls per second, the sum over every `metadata` entry of the phase's [NFS client counters](#nfs-client-counters) of its `rpc_ops` over its `interval_ns`, the time between the two client readings that counted them, not over the phase's `wall_ns`, since those readings come before the phase's agreement and after its closing barrier. It counts the metadata RPCs that the scans and anything else on the nodes sent. It is None when no entry counts NFS ops, as on a local filesystem, and when an entry has no `rpc_ops`, as for a node whose per-op counters fell between the readings, since the sum would leave out that node's calls.

### `calls_per_s`

`phases[].client[].per_call.<op>.calls_per_s`, in calls per second, the op's `ops` over its entry's `interval_ns`, the time between the two client readings that counted them, not over the phase's `wall_ns`. The job page shows a record written before PRISM recorded `interval_ns` over its node's `node_counters[].interval_ns` when it has one, else as the record holds it, over the phase's `wall_ns`. `per_call` maps `READDIRPLUS` and `READDIR`, each when its calls rose, to these five values, on a phase with `scans`, and is None on every other phase.

### `entries_per_call`

`phases[].client[].per_call.<op>.entries_per_call`, the entries that the ranks of the entry's node and target listed over the op's `ops`. A Linux client can list one directory with both ops, as a 2,000-entry scan on an NFSv3 loop mount did (measured, 70 `READDIRPLUS` and 64 `READDIR` calls per scan, source_digest 63dbdef6eabe). Then each op's value divides all of the entries by its own calls, so the two values do not add up to the entries per call of both.

### `bytes_recv_per_call`

`phases[].client[].per_call.<op>.bytes_recv_per_call`, the op's `bytes_recv` over its `ops`, the reply bytes of one call, RPC headers included.

### `rtt_per_call_ns`

`phases[].client[].per_call.<op>.rtt_per_call_ns`, in ns, the op's `rtt_sum_ns` over its `ops`, the mean round trip of one call.

### `execute_per_call_ns`

`phases[].client[].per_call.<op>.execute_per_call_ns`, in ns, the op's `execute_sum_ns` over its `ops`, the mean time from creating one call to its completion.

## Revisit schedules

`phases[].revisit` holds the revisit schedule of a phase whose scenario stats each of a rank's files again every `interval_s` seconds, each stat at its due time, and keeps the rank's tally with `RunContext.keep_revisit`, as `metadata.stat` with `revisit_s` does on its `warm-<s>` and `stat-<s>` phases. Every other phase holds `revisit: null`. Rank 0 reduces it from every rank that ran the phase. `due` counts the stats of the job due before the stonewall and `done` the stats the ranks started before it, which equals the phase's `ops`. `response` holds `p50_ns`, `p90_ns`, and `p99_ns` of each started stat's end minus its due time, the nearest rank over the stats of all of those ranks pooled, None under the sample floors of `nearest_rank`, as in [`latency`](#latency), so a stat that started late because the one before it ran long counts its wait. The phase's `latency` times each stat from its start, as every op is timed, so it hides that wait.

### `interval_s`

`phases[].revisit.interval_s`, in seconds, the time the schedule asks between two stats of the same file.

### `rounds`

`phases[].revisit.rounds`, the stats of each file that the schedule asks of the phase.

### `late`

`phases[].revisit.late`, the stats that started more than one stat gap after their due time, summed over the ranks, where the stat gap is the time between two due times of one rank. Above 0, the files those stats looked at were revisited later than `interval_s`, so the phase measured a longer interval for them.

### `bridge_ns`

`phases[].revisit.bridge_ns`, in ns, the largest over ranks of the time from the end of the warmup phase that last visited the files to the start of this phase, the time the runner spent between the two phases, which the first interval of this phase adds to `interval_s`. It is None on a phase that no warmup phase of the same interval precedes.

## Child processes

`phases[].child` holds the child processes that the ops of a phase started, as each op of `workflow.git_clone`, `workflow.python_import`, and `workflow.conda` starts one, each tool call, each spawn, and each workspace start and removal of `agent.tools` starts one, though not a hook process of `harness=home`, which its steady raw doc counts, and the agents of `agent.session` run git, summed over the ranks that ran the phase, and is None on every other phase. The agents run git only under `start_method=git_worktree`, inside ops that also hold their own file work. Each child is reaped with wait4(2), in the cleanup that follows a workflow op or inside the agent's op span ([Cleaning up workflow children between ops](timing-protocol.md#cleaning-up-workflow-children-between-ops)), which returns its resource use with its exit status. The CPU counts cover the child and the processes it waited for, and not a process left in its group that the cleanup killed. `child.io` comes from the rank's `/proc/self/io`, as [Child CPU and IO](timing-protocol.md#child-cpu-and-io) describes, and is None, with the reason in `child.io_unknown` prefixed by the rank, when a rank could not read it, as off Linux, or when what the rank counted as its own reads and writes exceeds the rise of a counter, which means it miscounted them. `child.io` is always None for `agent.session`, because the counters hold the agents' own file IO beside their children's, and None for `agent.tools` with `agents_per_rank` above 1, because each agent process reaps its own children, whose IO the rank's counters do not hold, and None in phase `steady` of `agent.tools` with `harness=home`, because the counters hold the agent's own file IO beside the children's. When ranks are threads of one process, as in PRISM's own tests, each reads the process's counters, so `io` counts some children more than once.

### `children`

`phases[].child.children`, the children that the phase's ops started and PRISM reaped. In a phase whose op is one child, it equals `ops`.

### `groups_live`

`phases[].child.groups_live`, the children whose process group still held a live process when the wait for the group ended, 2 s after its kill. A process stuck in the kernel can outlast that wait ([Cleaning up workflow children between ops](timing-protocol.md#cleaning-up-workflow-children-between-ops)). The count leaves the run's exit code and status as they are. It is None when a child ran without that wait, as each git child of `agent.session` and each call of an `agent.tools` turn with `harness=home` does, and in a record written before PRISM recorded it.

### `exit_codes`

`phases[].child.exit_codes`, the children by exit status: `"0"`, `"1"`, or `"signal 9"` for a child that signal 9 ended. A child whose status the scenario does not expect fails the run, so a passing phase holds only expected ones.

### `user_us`

`phases[].child.user_us`, in µs, the CPU time the children spent in user mode, summed.

### `system_us`

`phases[].child.system_us`, in µs, the CPU time the children spent in the kernel, summed. A child that waits for the filesystem sleeps, and sleeping is neither user nor system time, so in a phase whose op is one child, `latency.mean_ns * ops` less the children's CPU is the time they spent off the CPU, waiting for storage, the network, or the scheduler. A child that runs threads in parallel, as git does with `checkout.workers` above 1, can spend more CPU time than its op lasts.

### `voluntary_switches`

`phases[].child.voluntary_switches`, the times the children gave up the CPU to wait, as for IO or a lock, summed.

### `involuntary_switches`

`phases[].child.involuntary_switches`, the times the scheduler took the CPU from the children, summed.

### `rchar`

`phases[].child.io.rchar`, in bytes, what the children's read calls returned, the rank's own reads and the bytes the children wrote to their stdout and stderr left out. It counts reads at the system call, whether the page cache, the network, or a device served them, and not file data mapped with mmap. It includes each child's own start, such as the dynamic loader and an interpreter's modules, so compare a phase with one of the same program that does less to see the bytes an op adds.

### `wchar`

`phases[].child.io.wchar`, in bytes, what the children's write calls passed, the bytes they wrote to their stdout and stderr and the rank wrote to their stdin left out.

### `syscr`

`phases[].child.io.syscr`, the read calls the children made, including calls that returned 0 bytes and their reads of stdin.

### `syscw`

`phases[].child.io.syscw`, the write calls the children made, including their writes to stdout and stderr.

### `read_bytes`

`phases[].child.io.read_bytes`, in bytes, what the kernel counted as read from storage for the ranks and the children they reaped over the phase. Local filesystems count block reads on a page cache miss, tmpfs counts none, and the NFS client of recent kernels counts page cache misses and O_DIRECT reads.

### `write_bytes`

`phases[].child.io.write_bytes`, in bytes, what the kernel counted as written to storage for the ranks and their reaped children, counted as page cache is dirtied.

### `cancelled_write_bytes`

`phases[].child.io.cancelled_write_bytes`, in bytes, the part of `write_bytes` that was truncated or deleted before it reached storage.

## Git status index

Each rank of `workflow.git_clone` with `mode=status` writes `<run_id>-workflow/r<rank>-status.json`, which holds two counts of the version 2 git indexes of the rank's worktrees, one worktree, or one per event under `cache=cold`, as setup left them:

- `entries`, the index entries summed over the rank's worktrees, one per tracked file.
- `matched`, the entries whose cached ctime and mtime equal the file's, whose cached size equals the file's size as git stores it in 32 bits, and whose mtime is older than the index, the entries that a status trusts without reading the file. Setup fails the run with `scenario_error` unless `matched` equals `entries` under `index=fresh` and is 0 under `index=stale`.

## Herd op times

Each rank of `workflow.python_import` with `herd=true` writes `<run_id>-workflow/r<rank>-import.json`, which holds `op_ns`, in ns, one value per op of the rank in op order: the rank's time from just before it started the op's interpreter to just after the cleanup of the interpreter's process group that follows the op. So each value is the op's latency plus that cleanup, which [Cleaning up workflow children between ops](timing-protocol.md#cleaning-up-workflow-children-between-ops) describes. Each value is read on the rank's own clock, so the largest `op_ns[i]` over the ranks is the slowest rank's time for op i, which leaves out how far apart the ranks started it.

## Board and new-name polls

Each reader of `swarm.board` writes `<run_id>-swarm/r<rank>-visibility.json` and `<run_id>-swarm/r<rank>-race.json`, and each partner of `coord.visibility` writes `<run_id>-coord/r<rank>-visibility.json`. Writers and initiators write none. With `pollers_per_rank` above 1 a partner's file merges the docs of its poller processes: each count and histogram is their sum, `faults` is summed by key, and `stale_first` and each entry of `witness` and `fault_first` are the first poller's that has one. The merged doc also holds `pollers`, the number of poller processes, which share one client cache, so the summary counts each as one reader of the partner's node. If the phase ends before every poller reports, the partner's file has only `estale`, `faults`, and `fault_first` from the frames it received. If a rank is lost before PRISM gathers the phase, PRISM can keep only rank 0's own file, and only if rank 0 is a partner. A poll is one reader's wait for one publication: a new board generation, or a change to a file under `coord.visibility`, a new name, a removed one, or a new mtime. The reader reads its own monotonic clock at four points, so no clock is compared across nodes. It reads `a` before the collective that precedes the publish, `b` after the collective that follows it, and `s` and `r` before and after the first try that saw the new state. Under `check=size` that try is the `stat` alone, and under `check=held` it is the `fstat` and the read of the new bytes. The publish completed in [a, b] and the try took effect in [s, r], so the delay lies in [max(0, s - b), r - a], as `bracket` in `src/prism_bench/scenarios/coord.py` computes it. Under `swarm.board` with `writer_fd=held` the publish is one `write` and its `flush`, with no close, so on a mount that writes data back late the delay holds the writer client's writeback. This is the delay from the publish to the first observation. It is not how long stale data stayed readable, since a faster poller observes sooner and the collective after the publish can hide a short stale spell. The op's `latency` still runs from after `b` to the end of the read that saw the new state. Each full poll doc holds these keys:

- `polls`, the polls the reader made in the phase, 0 in a race doc, which has no publications to wait for.
- `first_try_stale`, the polls whose first try missed the new state, and `stale_tries`, every try that missed it, so 10 missed tries in one poll count 1 and 10.
- `timeouts`, the polls that saw nothing new by their deadline, `timeout_s` after `b`, or whose seeing try started at or after it, the polls that `visible_within_timeout` counts as late. A timed-out poll gives no delay sample, and a try that started in time and returned after the deadline, as a try blocked on a hard NFS mount can, gives one above `timeout_s`.
- `tries`, every try the reader made: in `visibility` each poll's stale tries, the try that saw the new state, and the try that met a storage error, and in a race doc every `stat` or held read, one per op, a failed op included, so it is the denominator per try. A `visibility` poll that met a storage error adds no op to the phase, since its time holds the error, so in `visibility` the phase's `ops` counts the polls, or under `swarm.board` the rounds, that met none (`test_counted_units_match_their_counters`). `tests/unit/test_reader_faults.py::test_tries_count_every_try` counts the reader's calls against it. A race doc under `check=size` logs a read for the check only when the size changed or no board was found, so the check's `checked` counts those logged reads and `tries` counts every try.
- `faults`, the storage errors the reader met in the phase, keyed `<syscall> <errno>`, such as `stat ESTALE` or `read EIO`, where the syscall is `stat`, `open`, `read`, `fstat`, `pread`, or `listdir`. A `swarm.board` reader under `check=held` whose `open` of a board fails opens it again at its next poll try, in the same round until its deadline, or at its next race try, and counts each failed `open` here. A storage error ends only the try that met it, which adds no stale try and no read for a check. The poll goes on, after the reader's polls of its other boards, so a poll that later sees the new state, or times out, still adds its delay sample or its timeout and is judged, a board that keeps failing never delays the others, and a race reader tries the board again after `poll_interval_ms`. A poll whose try at or past the deadline met one ends with nothing judged. `tests/unit/test_fault_continuation.py` checks that each reader judges as many reads after a storage error as without one. `estale` is the ESTALE count of `faults`, under every `check`. `fault_first`, present when `faults` is not empty, maps each key of `faults` to its first witness, in the order the keys were first met, as `{"stat ESTALE": "reader r1 board b0 round 1: stat of /mnt/x/prism-r/boards/b0 raised ESTALE"}`, where a race read is numbered as the read it would have been. A fault from the untimed quiet polls before round k is named `quiet before round k`. A `swarm.board` race doc also holds `missing_first` when a try found no board, naming the syscall and path that raised ENOENT, as `reader r1 board b0 read 1: stat of /mnt/x/prism-r/boards/b0 raised ENOENT`. That try counts as one `missing` read for the check and not in `faults`.
- `calls`, in a `swarm.board` doc only, the calls that the reader's tries made on its boards in the phase, keyed by syscall: `stat`, `open`, `read`, `fstat`, and `pread`. A call counts in the unit that `faults` names it. So `read` counts whole reads, each the `os.read` calls of one board until end of file, and is not the number of read(2) calls, which is one per MiB read plus the one that returns end of file. `close` and `fcntl` are not counted. A helper whose call raised makes none of its later calls, so each count is at least that syscall's `misses` plus its `faults` outside the quiet polls, and a key the reader never called is absent. Under `check=size` a race try is one `stat`, so `calls.stat` equals `tries` there. `calls`, `quiet_calls`, and `misses` live only in the per-rank raw files `<run_id>-swarm/r<rank>-visibility.json` and `<run_id>-swarm/r<rank>-race.json`, not in the record. `tests/unit/test_reader_faults.py::test_board_counts_calls_and_misses_by_syscall` pins each count of `visibility` and `tests/unit/test_reader_faults.py::test_board_race_counts_calls_and_misses` each count of `race`.
- `quiet_calls`, in a `swarm.board` `visibility` doc only, the calls of the untimed quiet polls that `quiet_ms` runs before each round, keyed and counted as `calls` are, and empty when `quiet_ms` is 0. They count in neither `calls` nor `misses`, so `misses` over `calls` is the miss rate of the tries in the window. A quiet poll's storage error, ENOENT included, counts in `faults` and not in `misses` (`tests/unit/test_reader_faults.py::test_board_quiet_polls_count_apart`).
- `timed_out`, in a `swarm.board` race doc only, the paths of the boards whose final generation the reader had not seen when `timeout_s` passed, under either `writer_fd`. Verify counts each in the race check's `timed_out`. It is empty for a reader that saw every final board.
- `misses`, in a `swarm.board` doc only, the tries that found no board, keyed `<syscall> ENOENT`, such as `stat ENOENT` or `open ENOENT`, each one `missing` read of its check, where `missing_first` names only the first. It is empty under `check=held`, whose ENOENT counts in `faults`.

- `delay_upper`, `delay_lower`, `width`, and `try`, histograms in the format of [`histogram`](#histogram) of r - a, max(0, s - b), their difference, and r - s, in ns. Each holds one sample per poll that did not time out, so its counts sum to `polls - timeouts`.
- `publish_window`, a histogram in the same format of b - a in ns, one sample per round, or per round and poller in a merged doc, the window in which the writer's publish completed. It holds the collectives around the publish and the publish itself, so a wide window widens every `delay_upper` of its round.
- `cadence_wait`, in a `coord.visibility` doc only, a histogram in the same format of the time from b to the start of the poll's first try, in ns, one sample per poll that a read decided, so its counts sum to `polls`. Under `poll_interval_ms` above 0 it holds the random wait before the first try, uniform over the interval, the share of the poll time that the poll's cadence adds. At 0 it holds only the time the poll takes to start its first try. With `pollers_per_rank` above 1 it also holds the handoff from the end of the collective that follows the change until the poller reads the partner's word to poll, which the poll time leaves out.
- `missed_by`, in a `coord.visibility` doc only, a histogram in the same format of s less the start of the poll's first try, in ns, one sample per poll in which a try saw the change, even a try that returned after `timeout_s`. It is 0 when the first try saw the change, and under `poll_interval_ms` above 0 about a whole number of intervals, the storage's share of the delay at that cadence.
- `gate_opens`, `lost_wakeups`, and `mtime_equal_timeouts`, in a `coord.visibility` doc only, 0 unless `poll=dir_mtime`. `gate_opens` counts the tries that found the pair directory's mtime other than the one the partner saw last and looked as `poll=scandir` does, and `lost_wakeups` those of them whose look did not show the change. A try keeps the new mtime only after its look returns, so a lost wake-up leaves the partner waiting for the next mtime change, and a look that met a storage error leaves the next try to look again. `mtime_equal_timeouts` counts the timed-out polls of `event=create` or `event=delete` in which no try looked, after which one more read found the directory's mtime still equal to the one read before the change and one more look showed the change. The poll looks only when that mtime is unchanged, and under `event=touch` or `event=nested_create`, which never change the pair directory's entries, it counts 0. Both calls run inside the poll's op, after its last try, and a storage error of either counts in `faults` and takes the poll's op away, as a try's does.
- `gone_by_estale` and `unprimed`, in a `coord.visibility` doc only, 0 unless `event=delete`. `gone_by_estale` counts the tries whose `open` or `stat` of the removed file met ESTALE, which see the file gone, as `os.path.exists` does, and count in neither `estale` nor `faults`, which keep holding only the errors that decided nothing. `unprimed` counts the rounds the partner skipped, with no poll and no op, because its listing never showed the file within `timeout_s` before the removal.
- `stale_first`, present when a poll's first try missed the new state, describes the reader's first such poll, as `reader r1 board b0 round 2: 3 stale tries, seen at most 3.01 s after the publish`, where the time is r - a, or as `partner r1 pair0/n2: 40 stale tries, not seen by the deadline` for a timed-out poll.
- `witness`, which maps each check the reader violated to its first violation as `{"kind", "text"}`. `kind` is `missing` for an absent board or name, `torn` for a digest, frame, or record count mismatch, and `older` for a whole generation older than one the reader saw before or, in `visibility`, other than the one published, or for a poll that saw only the older state until its deadline. `text` is the check's example string for that violation.

## SQLite readers

With `readers_per_rank` above 0, each rank's `<run_id>-swarm/r<rank>-txn.json` of `swarm.sqlite` also sums the docs of its reader processes, beside `retries`. A read is one read transaction of the node's database, from its `BEGIN` to its `COMMIT`, which reads the counter and the newest row. Reads are not ops, so they count in neither `ops` nor `latency`, which hold the commits. A reader stops once every session of its rank is done, at most one read attempt and 5 ms later, so that tail is the only time outside ops that the readers add to the phase's `wall_ns`. The doc also holds these keys:

- `readers`, the rank's reader processes.
- `reads`, their completed read transactions.
- `reader_busy_retries`, the read transactions that SQLite answered with `database is locked`, normally after waiting `busy_timeout_ms`, and that started over. They count in no other key.
- `read_ns`, a histogram in the format of [`histogram`](#histogram) of the reads' latencies in ns, whose counts sum to `reads`.
- `read_max_ns`, the longest read in ns.

Under `share=host` the lowest rank of each node also writes `<run_id>-swarm/r<rank>-verify.json`, with `wal_bytes`, the size in bytes of the node database's write-ahead log, read in verify once every session is done. SQLite writes the log again from its start after a checkpoint without shrinking it, and removes it only when the last connection to the database closes (SQLite's "Write-Ahead Logging" page). Sessions and readers keep their connections open until this read or end without closing them, so this is the largest the log grew in the phase. Only a failed commit or a lock wait given up closes a session's connection, and either fails the run. Like every verify raw doc, it is written only when every rank's verify passes. An EMFILE or ENFILE of the log's `stat` makes verify raise `scenario_error` (exit 4) at the stat, before its other checks, whatever the sessions did. A `stat` of the log that fails with any other error, such as EIO on a soft NFS mount or ESTALE, fails the run with exit 4 and kind `scenario_error`, after verify's other checks, naming the stat and its errno.

## Reader fault docs

Readers of other scenarios that check what other ranks wrote keep every storage error they met in a raw doc of the phase too, with `estale`, `faults`, and `fault_first` as above. A read that a storage error ended counts in no check unless the check defines that errno as its own outcome, and then the check's example names the syscall, path, and errno. A read op that a storage error ended is a failed op. It counts once in the phase's [`errno_counts`](#errno_counts) under its errno and adds nothing to `ops` or `latency` (`tests/unit/test_reader_faults.py::test_failed_op_counts_as_an_error_not_an_op`). A close that fails after a read is a storage error of the same op, counted as `close <errno>`: it fails that op, and it never counts as a missing name or an unread file, so the bytes the read returned are still judged. A close fault is never an errno a scenario expects of a lookup or read, so it fails the run in every scenario, ESTALE included, except that `agent.session` counts a close's ESTALE as a `no_estale` violation (`tests/unit/test_reader_faults.py::test_close_fault_fails_its_op_and_is_no_missing_name`). The close fault is kept also when the read before it failed, beside the read's fault. The raw docs below still count it, so in a `coord.replace` run with one reader, one failed read leaves its `reads` at the phase's `ops` plus one (`tests/unit/test_reader_faults.py::test_counted_units_match_their_counters`). This holds where PRISM closes the descriptor itself. Python's `os.scandir` and `os.listdir` drop the error of the `closedir` that ends a listing, so a listing's close counts nowhere, and a file that torch, DCP, SQLite, or a git, conda, or fio child opens itself closes where PRISM cannot name the close. The raw docs are:

- `coord.replace`, each reader's `<run_id>-coord/r<rank>-replace.json`, with `reads`, every read op it made, a failed op included. The ESTALE of its `open` or read counts also in `no_estale` and the ENOENT as a missing file in `atomic_replace`, as `reader 1 /mnt/x/prism-r/f0: open of /mnt/x/prism-r/f0 raised ESTALE on read 3`. Under `unit=tree` the [`coord.replace` page](../src/prism_bench/scenarios/docs/coord.replace.md) says which ENOENTs of a version file's `open` are retries under `keep_versions`, and when a file read before an error makes the read a mixed one instead. Under `unit=file` it also holds `kinds`, its ops that violated a check or were wrong data, each judged as if no read had returned bytes before a storage error, counted as `missing`, `estale`, `torn`, and `older`, the reread left out, and `witnesses`, the first op of each kind met as `{"text", "version_before", "version_after", "ino_before", "ino_after"}`: the check's example for it, so judged, the versions of the reader's last read of that file before it and first read after it, and the inodes of its last lookup of that file before it and first lookup after it under `lookup` stat or open, each null when there is none. Each writer keeps `<run_id>-coord/r<rank>-replace.json` too, with `rounds`, `loop_ns`, how long its loop of rounds ran in ns, `owned`, the files or trees it owns, and `hold_faults`, the storage faults that the hold's open or close returned under `holder=writer_node`, by syscall and errno. An `EMFILE` during the hold's open fails the run before the rename and does not count in `hold_faults`. Each doc's `role` is `reader` or `writer`.
- `coord.pingpong`, each rank's `<run_id>-coord/r<rank>-pingpong.json`. A storage error from an `open`, `read`, or `pread` of `data`, `flag`, `ack`, or `ready` ends only that try. A close that fails after such a read counts the same way, and the bytes the read returned still decide the try. A wait tries again, and a partner whose read of `data` met one acks that round unjudged, so the pair runs and judges every later round. A wait whose try at or past `timeout_s` met one ends the exchange as a stop mark does.
- `coord.lock`, each rank's `<run_id>-coord/r<rank>-lock.json`, with `attempts`, its ops, a failed op included, and `increments`, the ops that completed. A lock call, a `pread` of the owner slot or the counter, a `pwrite` of the slot mark or the counter, or under `lock_kind=excl_file` an `open` of the counter, that meets a storage error ends its op without writing the counter, and so does an exclusive create of the lock file that raises `ESTALE`, so verify expects only the completed increments and the counter stays judged, and any errno fails the run. An `fsync` or an `excl_file` `close` that fails after the counter write leaves the update out of `increments` and lets verify accept the counter with or without it, and a failed `pwrite` that clears the slot, or a failed unlock, leaves the update in `increments`. Each such error also closes the held descriptor, and a close of it that fails counts beside the error (`tests/unit/test_reader_faults.py::test_lock_keeps_the_close_of_a_dropped_fd`). The next op on that counter opens it again, so the ops after the error complete as the ops before it do, and an `open` there that fails counts the same way. The keys of `faults` then also name `pwrite`, `fsync`, `close`, `flock`, or `fcntl`. The raw docs never hold `pread RESIDUE`, which only the exclusion check's [`faults`](#faults) counts. The file also holds the rank's waits and holds of [`lock_wait`](#unpromised-hazards) from the ops that met no storage error: `acquisitions`, `window_ns`, from the phase start to the end of the last of those ops, `wait_sum_ns`, `hold_sum_ns`, `wait_max_ns`, `hold_max_ns`, `waits_over_1s`, `waits_over_10s`, `wait_max_at_ns` and `wait_max_on`, the start of the longest wait and its counter, null with no such op, and the `wait` and `hold` histograms as `{scheme, counts}`. With `procs_per_rank` above 1 the file holds only `contenders`, one such doc for each process of the rank, in process order. The rank then writes no file when a contender gives no report of the phase.
- `swarm.state`, each rank's `<run_id>-swarm/r<rank>-update.json`, with `reads`, its read attempts, each version read and each `listdir` of a key that failed before its read, and `retries`, the `link` tries it made again because another rank had taken the version's name, 0 under `lock_replace`. The ESTALE of an `open` or read also counts in `no_estale`, and under `lock_replace` an ENOENT of the key as a missing file in `atomic_replace`, while a close's ESTALE fails the run like any other close fault, as `rank 0 key 0 op 2: open of /mnt/x/prism-r/state/k00000 raised ENOENT`. A storage error of a lock or unlock call on a held side file, of the `close` that drops its descriptor after one, or of the `open` that replaces a side file descriptor the rank dropped, counts in no raw doc and in neither check. The rank's next update of that key opens the side file again.
- `swarm.sqlite`, each rank's `<run_id>-swarm/r<rank>-txn.json`, with `retries`, the times a transaction of the rank, or of its sessions under `sessions_per_rank` above 1, rolled back and started over because SQLite said `database is locked`, over every op of the phase, the one that gave up on a held lock included. It names no storage error: a commit that SQLite fails with an IO, open, or lock error counts in `errno_counts` under `OperationalError`. With `sessions_per_rank` above 1 or `readers_per_rank` above 0, the rank writes no file when a session or reader gives no report of the phase.
- `swarm.publish`, each evaluator's `r<rank>-publish.json` and `r<rank>-evaluate.json`, and its `browse` and `reap` docs, whose `walks` counts the browse walks that `missed` and `listed_twice` judge. Under `reap_holder=same_node` each publisher's `r<rank>-reap.json` holds `estale`, `faults`, and `fault_first` too, beside `enotempty`, the deletes that failed, `held_reads`, its held reads that `no_estale` checks, `silly_renamed`, the `.nfs*` names it found in an attempt directory that its delete could not remove, which an NFS client leaves when a file it holds open is deleted (nfs(5)), and `leftovers`, up to 10 entries left after the deletes, each `{path, silly_rename}` with its path relative to the run's directory.
- `swarm.checkout`, each reader's `r<rank>-read.json`, with `reads`, the experiments it read. An ENOENT of a committed file's `open` is a missing file that `close_to_open` counts, as `read 0 of <tip>: open of /mnt/x/prism-r/exp/r0-0/agents/l0 raised ENOENT`, and an ENOENT of a read after the open is a storage error of that read. A storage error of an experimenter's lock or unlock call on `hub.lock`, of the `close` that drops its descriptor after one, or of the `open` that replaces a descriptor it dropped, counts in no raw doc and in neither check.
- `swarm.eventlog`, each consumer's `r<rank>-append.json`, with `streams`, the writers whose streams it read, `torn_tails`, the manifest looks that no storage error cut short whose new bytes ended in part of a line, `bad_lines`, the looks that stopped at a whole line that is no seal line, as [`bad_lines`](#bad_lines) counts them, `dangling_lines`, the seals whose segment open raised ENOENT at least once, `duplicated_lines`, the manifest lines naming a seal it had already read, and `dangling_unresolved`, `short_reads`, `zero_filled_reads`, and `mismatched_reads`, as [`segments`](#unpromised-hazards) counts them for the consumer. When a segment read differed, it also holds `misread_first`, the words of the first such read. With `consume=tail` it also holds `tail_zero_filled_reads` and `tail_mismatched_reads`, counted the same way, and `tail_missed`, the tail reads whose open raised ENOENT, as when the writer sealed the segment after the pass's look or sealed its last record. A tail read whose open raised ENOENT adds no op to phase `tail` and counts in `tail_missed` and not in `faults`. A look that met a storage error adds no op to phase `poll`, a segment read that met one, ENOENT included, adds no op to phase `query`, and a tail read that met another adds no op to phase `tail`. Each counts in that phase's `errno_counts` under the errno instead. The consumer tries either again at its next pass. An ENOENT of a segment's open counts in `dangling_lines` and not in `faults`. Each writer rank's doc of the same name holds `writers`, one entry per writer of the rank in writer order, each with `appended`, its records, `seals`, its sealed segments, and `rename_replays`, the seal renames that raised ENOENT after they took effect.

A fault met in `verify`, after the raw docs are written, such as rank 0's read of the `swarm.state` store, the shared files of `agent.session`, the counters of `coord.lock`, the queue listing of `coord.claim`, or the log of `coord.append`, leaves its key, file, or counter out of the check and goes into the run's error message instead, as `verify: read of /mnt/x/prism-r/log raised EIO`. A whole read that a storage error ends after some bytes, such as a read of the log of `coord.append`, a shared append file of `agent.session`, or a segment or `done` file of `swarm.eventlog`, still judges the bytes it got for what they already show, such as a chunk that fails its digest or a byte that differs, and treats the rest of the file as unread, never as short or missing. `coord.append` then records `append_atomic` only when those bytes hold a violation, with `checked` the whole chunks they hold. A read of the manifest of `swarm.eventlog` that a storage error ends after some bytes judges its whole lines in order until one breaks a line check. If none does, it judges its last part as a line only when no seal or compaction line of the stream could start with it by format and stream number (`tests/unit/test_swarm_eventlog.py::test_check_stream_judges_a_cut_part_that_no_line_of_the_stream_starts_with`). It treats the rest of the manifest as unread. A `swarm.state` version under `style=link` that two ranks won stays in the check as a violation, since two wins break the property whatever its file names or holds. A close that fails after a verify read goes into the message the same way, and the bytes the read returned are still checked, so a file whose close raised ENOENT is never a missing file (`tests/unit/test_reader_faults.py::test_verify_close_fault_is_no_missing_file`). `coord.lock` reads each counter through a new descriptor, names the counter, as `verify counter-0: pread of /mnt/x/prism-r/counter-0 raised ESTALE`, leaves the increments of a counter it cannot read out of `checked`, and still counts every overlap its ops saw. `swarm.publish` counts a fault of an evaluator's verify reread of an attempt in the `faults` of `close_to_open` and `visible_within_timeout`, as it counts those of the phases' reads. `agent.session` keeps an agent's faults on the shared tree in the steady phase's counts: an errno other than ESTALE or ENOENT on a `lstat` or read, and any errno on a `listdir` of a shared directory under `search=scan`, counts in neither `atomic_replace` nor `no_estale`.

## Unpromised hazards

`phases[].hazards` holds the outcomes of a phase that its mount does not promise to prevent, such as appended records that another client's write overwrote, long lock waits, and polls that saw an old state. The scenario's judge records hazards after the phase window. If a rank fails verify, the judge does not run and the phase has no hazards. The record keeps hazards that the judge recorded before a later failure. An unpromised outcome never fails a run, and no field says whether a count is acceptable, but a plan criterion can bound it ([qualification.md](qualification.md#unpromised-hazards)). `hazards` is null for a phase whose scenario counts none and in a record written before PRISM counted them. Each of its blocks, `append`, `lock_wait`, `stale_read`, `leftovers`, `segments`, and `sqlite`, is null in a phase that cannot show it. `coord.append` counts them in its `append` block, `coord.lock` in its `lock_wait` block, `swarm.state` under `style=lock_replace` in the `lock_wait` block of its `update` phase, `swarm.checkout` in the `lock_wait` blocks of its `fork` and `remove` phases and the `leftovers` block of `remove`, `swarm.publish` with `reap` in the `leftovers` block of its `reap` phase, `swarm.board` and `coord.visibility` in their `stale_read` blocks, `swarm.eventlog` in the `segments` block of its `append` phase, and `swarm.sqlite` under `share=host` or with `sessions_per_rank` above 1 in the `lock_wait` and `sqlite` blocks of its `txn` phase, so every other phase holds `hazards: null`.

`append` holds what rank 0 found when it read back a log that every writer appended whole records to, in chunks of one record each. A writer is one process that appends. `by_node` gives counts for the writers of each node, in node order, where `node` is the node's `node_rank`. Per-node counts omit `foreign`. `witness` maps each nonzero count among `lost`, `torn`, `duplicated`, `out_of_order`, and `foreign` to its first example. A record that a storage error of its write, or of a later close of its fd, leaves unsure may or may not be in the log, so `appended` and `lost` leave it out. A chunk that holds a record whose open failed, which was never written, is `foreign`. `lost`, `torn`, `duplicated`, and `foreign` sum to the violations of the phase's `append_atomic` check in `semantics[]`.

### `writers`

`phases[].hazards.append.writers`, the processes that appended to the log, and in `by_node[]` those of one node. `phases[].hazards.sqlite.writers`, the writer sessions of `swarm.sqlite`, `sessions_per_rank` per rank.

### `appended`

`phases[].hazards.append.appended`, the records whose write returned the whole record, apart from those left unsure.

### `lost`

`phases[].hazards.append.lost`, the appended records that no intact chunk of the log holds. A record that another write overwrote, wholly or in part, is lost.

### `torn`

`phases[].hazards.append.torn`, the chunks shorter than one record or whose digest does not match. `by_node[].torn` counts the torn chunks whose stamp still names a writer of that node, so the nodes' counts can sum to less than `torn`.

### `duplicated`

`phases[].hazards.append.duplicated`, the intact chunks that repeat a record an earlier chunk holds.

### `out_of_order`

`phases[].hazards.append.out_of_order`, the records that follow, in the log, a later record of the same writer.

### `foreign`

`phases[].hazards.append.foreign`, the intact chunks that hold a record no writer appended.

### `lost_share`

`phases[].hazards.append.lost_share`, `lost / appended`, and in `by_node[]` the node's, null when `appended` is 0.

`lock_wait` holds the waits for one lock, or one kind of lock, pooled over every contender. A contender is one process that takes the lock, and an acquisition is one op that took it. An op's wait runs from the start of its span to the return of the call that took the lock, and its hold from there to the end of the span, the release included, so the wait and the hold sum to the op's latency. An op that met a storage error counts in no field. `lock` names the lock by the counter it guards, such as `fcntl lock of counter-0`, also under `excl_file`, whose lock is the file `lock-0.held`. With more than one counter it names the kind and the count, such as `fcntl locks of 2 counters`. `swarm.state` names the side file locks of its keys the same way, such as `flock locks of 64 keys` or `flock lock of key 0`, and `swarm.checkout` names `flock lock of hub.lock`. `swarm.sqlite` names the write lock of its databases, `SQLite write lock of n000.sqlite` under `share=host` on one node, `SQLite write locks of 2 node databases` on more, and `SQLite write locks of 64 session databases` under `share=private`. A contender is one session, and its commit's call that takes the lock is `BEGIN IMMEDIATE`, so the wait holds SQLite's own sleeps of up to `busy_timeout_ms` and every restart after `database is locked`, and the hold holds the update, the insert, and the commit with its journal or write-ahead-log write and any checkpoint. A commit that failed or a lock wait given up counts in no field. In phase `remove` of `swarm.checkout` the hold also counts the removal of a tree that git left, which runs after the release. `witness` describes the longest wait, null with no acquisition.

### `contenders`

`phases[].hazards.lock_wait.contenders`, the contenders that took the lock at least once.

### `acquisitions`

`phases[].hazards.lock_wait.acquisitions`, the ops that took the lock and met no storage error.

### `wait_p50_ns`

`phases[].hazards.lock_wait.wait_p50_ns`, in ns, the median wait of every contender pooled, as the largest latency of the [`histogram`](#histogram) bucket that holds the nearest rank, so it reads high by less than 1/32. It is null under the sample floors of `nearest_rank`, as in [`latency`](#latency).

### `wait_p99_ns`

`phases[].hazards.lock_wait.wait_p99_ns`, in ns, the 99th percentile wait, as `wait_p50_ns` is computed, null below 100 waits.

### `wait_p999_ns`

`phases[].hazards.lock_wait.wait_p999_ns`, in ns, the 99.9th percentile wait, as `wait_p50_ns` is computed, null below 1,000 waits.

### `wait_max_ns`

`phases[].hazards.lock_wait.wait_max_ns`, in ns, the longest wait, exact, and 0 with no acquisition.

### `waits_over_1s`

`phases[].hazards.lock_wait.waits_over_1s`, the waits longer than 1 s, exact.

### `waits_over_10s`

`phases[].hazards.lock_wait.waits_over_10s`, the waits longer than 10 s, exact.

### `hold_p50_ns`

`phases[].hazards.lock_wait.hold_p50_ns`, in ns, the median hold, as `wait_p50_ns` is computed.

### `hold_p99_ns`

`phases[].hazards.lock_wait.hold_p99_ns`, in ns, the 99th percentile hold, null below 100 holds.

### `hold_max_ns`

`phases[].hazards.lock_wait.hold_max_ns`, in ns, the longest hold, exact.

### `wait_share`

`phases[].hazards.lock_wait.wait_share`, the waits' sum over the sum of the waits and the holds, null when both sums are 0.

### `jain_fairness`

`phases[].hazards.lock_wait.jain_fairness`, `(Σx)² / (n · Σx²)` over each of the `n` contenders' acquisitions per second of its own window, from the phase start to the end of its last op. It is 1 when every contender took the lock at the same rate, near `1/n` when one took it almost every time, and null with fewer than 2 contenders.

### `starved`

`phases[].hazards.lock_wait.starved`, the contenders whose longest single wait was at least half their window.

`stale_read` holds the polls of a phase whose readers wait to see a state that another rank published, summed over the readers' raw docs of [Board and new-name polls](#board-and-new-name-polls). Rank 0 records it for phases `visibility` and `race` of `swarm.board` and phase `visibility` of `coord.visibility`. `method` names how a reader looks: `stat`, `reopen`, or `held fd` under `check` `size`, `digest`, or `held` of `swarm.board`, and `open`, `listing`, `name stat`, or `dir mtime` under `poll` `open`, `scandir`, `stat`, or `dir_mtime` of `coord.visibility`. `witness` is the `stale_first` of the first reader that has one, by rank and then by poller, null when no poll's first try was stale.

### `polls`

`phases[].hazards.stale_read.polls`, the readers' polls, 0 in a phase that waits for no publication.

### `first_try_stale`

`phases[].hazards.stale_read.first_try_stale`, the polls whose first try missed the new state.

### `first_try_stale_share`

`phases[].hazards.stale_read.first_try_stale_share`, `first_try_stale / polls`, null when `polls` is 0. A poll counts once however many of its tries missed, so the share does not grow with the poll rate.

### `timeouts`

`phases[].hazards.stale_read.timeouts`, the sum of the readers' [`timeouts`](#board-and-new-name-polls), the polls that saw nothing new by their deadline or saw it only on a try that started at or after it, which `visible_within_timeout` counts as late.

### `delay_p50_ns`

`phases[].hazards.stale_read.delay_p50_ns`, in ns, the median of the delay upper bound r - a over every poll, ranked with the timed-out polls last and read as `wait_p50_ns` is. When the rank falls among the timed-out polls it is null and `delay_censored` holds `p50`. With `first_try_stale` at 0 the bound measures the method's own round trip, not a stale read.

### `delay_p99_ns`

`phases[].hazards.stale_read.delay_p99_ns`, in ns, the 99th percentile of the same bound, null below 100 polls or when censored, which `delay_censored` then names as `p99`.

### `delay_max_ns`

`phases[].hazards.stale_read.delay_max_ns`, in ns, the largest bound, read as `wait_p50_ns` is, null when a poll timed out, which `delay_censored` then names as `max`.

### `pollers`

`phases[].hazards.stale_read.pollers`, the readers that made at least one try. Each poller process of a `coord.visibility` partner counts as one reader.

### `poller_spread`

`phases[].hazards.stale_read.poller_spread`, the most tries any of the `pollers` made over the lower median of their tries, null with fewer than 2 pollers. Readers that a client holds back make fewer tries, so a high spread means some were held back.

### `missed_by_p99_ns`

`phases[].hazards.stale_read.missed_by_p99_ns`, in ns, the 99th percentile of the readers' pooled `missed_by` over the polls that saw the change, the largest ns of the bucket that holds its rank. Null below 100 such polls, and in a `swarm.board` phase, whose docs hold no `missed_by`.

### `lost_wakeups`

`phases[].hazards.stale_read.lost_wakeups`, the readers' summed `lost_wakeups`, 0 unless `poll=dir_mtime`, and null in a `swarm.board` phase.

`leftovers` holds what the removals of a phase could not remove at once. In phase `remove` of `swarm.checkout`, a tree is one experiment's worktree, and `witness` names the first sampled leftover by rank, null when no rank sampled one. In phase `reap` of `swarm.publish`, `witness` names the first removal that met ENOTEMPTY or EBUSY by rank, with the first entry that publisher found left under `reap_holder=same_node`, null when no removal met one, and `fallbacks` and `retries` are 0.

### `fallbacks`

`phases[].hazards.leftovers.fallbacks`, the trees that the first removal left and a second removal took away.

### `retries`

`phases[].hazards.leftovers.retries`, the further removals those trees needed.

### `silly_renamed`

`phases[].hazards.leftovers.silly_renamed`, the leftover names of the form `.nfs...`, which an NFS client leaves when a file that it holds open is deleted (nfs(5)). `swarm.checkout` counts them among the leftovers it samples, at most 10 per rank, and `swarm.publish` counts every one its publishers found under `reap_holder=same_node`.

### `enotempty`

`phases[].hazards.leftovers.enotempty`, the removals that met ENOTEMPTY or EBUSY, 0 in `swarm.checkout`.

`segments` holds what the writers and consumers of a `swarm.eventlog` window met, which rank 0 records for phase `append` from every rank's report in `verify`. A consumer first reads a seal's manifest line in its window, in a look that ended after the stonewall or in the drain after a stonewalled window, or never. A line that names a seal number its writer never sealed, which only a damaged manifest gives, bounds no delay and counts in no population. A seal's delay bound runs from the writer's clock reading just before its `os.open` of the manifest to the consumer's reading after the look that first read the line, the first mapped onto rank 0's clock at the earliest and the second at the latest by the run's start and end calibrations, as [Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds) maps a rank's `t0`. So each bound is at least the true delay from the start of the line's write to the end of that look, under the assumptions of [Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds). `delay_p50_ns`, `delay_p99_ns`, and `delay_max_ns` rank the bounds of the seals first read in the window, with the seals first read after it and those never read ranked last, and are read as `wait_p50_ns` is. Each is null under the sample floors of `nearest_rank`, when its rank falls among the seals ranked last, which `delay_censored` then names as `p50`, `p99`, or `max`, or when `unbounded` is above 0. With `consumers` 0 every consumer count is 0 and every delay null.

### `seals`

`phases[].hazards.segments.seals`, the segments the writers sealed, the last one of each stream included, which a stonewalled writer seals after the window.

### `rename_replays`

`phases[].hazards.segments.rename_replays`, the seal renames that raised ENOENT after they took effect, as a retried NFS RENAME does (RFC 1813, section 4.5), which the seal counts as done.

### `writer_defects`

`phases[].hazards.segments.writer_defects`, the streams in which their writer's own check in `verify` found a defect, which fails the run with `verify_mismatch`. The consumers' reads of such a stream count in no `close_to_open` read.

### `seen_in_window`

`phases[].hazards.segments.seen_in_window`, the seals whose manifest line a consumer first read in a look that ended in its window, each of which gives one delay bound, which `unbounded` counts when it came out below 0.

### `censored`

`phases[].hazards.segments.censored`, the seals whose manifest line a consumer first read in a look that ended after its stonewall, or in the drain after its window.

### `unseen`

`phases[].hazards.segments.unseen`, the seals whose manifest line no consumer read. With consumers, `seen_in_window`, `censored`, and `unseen` sum to `seals`.

### `unbounded`

`phases[].hazards.segments.unbounded`, the seals of `seen_in_window` whose delay bound came out below 0. The look ended after the line's write began, so such a bound shows that the ranks' clocks broke the assumption about their offsets that every bound rests on, as the per-rank fake clocks of `tools/check_scenario.py` do, and as two hosts' clocks would whose offset reversed its drift between the calibrations. Above 0, every delay quantile is null and `delay_censored` is empty, since no bound of the window can be trusted. Null in records of builds that did not count such seals, which ranked their bounds with the others.

### `clock_err_max_ns`

`phases[].hazards.segments.clock_err_max_ns`, in ns, the most that mapping the two readings onto rank 0's clock widened any delay bound, 0 with no bound.

### `torn_tails`

`phases[].hazards.segments.torn_tails`, the manifest looks that no storage error cut short whose new bytes ended in part of a line, which the consumer reads again at its next look.

### `bad_lines`

`phases[].hazards.segments.bad_lines`, the manifest looks that stopped at a whole line that is no seal line of the stream. A look that a storage error cut short counts the whole line where it stopped before the error, and a later look that stops at the same line counts it again only once a look that no storage error cut short has read it.

### `duplicated_lines`

`phases[].hazards.segments.duplicated_lines`, the manifest lines naming a seal whose line the consumer had already read.

### `dangling_lines`

`phases[].hazards.segments.dangling_lines`, the seals whose segment open raised ENOENT at the consumer's first try or a later one, as when a writer appends the line before the rename shows the segment.

### `dangling_unresolved`

`phases[].hazards.segments.dangling_unresolved`, the `dangling_lines` seals whose segment the consumer never read, which also count against `visible_within_timeout`.

### `short_reads`

`phases[].hazards.segments.short_reads`, the consumers' reads of a sealed segment that ended before the bytes its line names.

### `zero_filled_reads`

`phases[].hazards.segments.zero_filled_reads`, the consumers' reads of a sealed segment that held zero bytes where a record belongs.

### `mismatched_reads`

`phases[].hazards.segments.mismatched_reads`, the consumers' other reads of a sealed segment whose bytes differ from its records. `short_reads`, `zero_filled_reads`, and `mismatched_reads` count the reads of every stream. A read that a storage error cut short counts by the bytes it got before the error, never as short, and each consumer counts a segment once, by the first of its reads whose bytes differ. With `compact` 0 the counts of streams without `writer_defects` sum to the violations of `close_to_open`.

### `estale`

`phases[].hazards.segments.estale`, the ESTALE that consumers met in their window and the drain, the `estale` of their raw docs summed.

### `tail_zero_filled_reads`

`phases[].hazards.segments.tail_zero_filled_reads`, with `consume=tail`, the consumers' reads of a stream's open segment, phase `tail`, that held zero bytes where a record belongs, within the bytes read, which for a read that a storage error cut short are the bytes it got before the error. A read whose bytes match the records but end inside one is not counted. Null without `consume=tail`.

### `tail_mismatched_reads`

`phases[].hazards.segments.tail_mismatched_reads`, with `consume=tail`, the consumers' other reads of an open segment whose bytes are not a prefix of the records it should start with. Null without `consume=tail`. No mount promises what a read of a file still being written returns, so neither tail count is a check, and both count the reads of every stream, one whose writer found a defect included.

`sqlite` holds what the sessions and readers of a `swarm.sqlite` phase met on their databases, which rank 0 records for phase `txn` under `share=host` or with `sessions_per_rank` above 1, from every rank's sessions and readers, before any check of `verify`.

### `busy_retries`

`phases[].hazards.sqlite.busy_retries`, the times a session's transaction rolled back and started over inside its op because SQLite said `database is locked`, normally after waiting `busy_timeout_ms`, over every op, the one that gave up on a held lock included.

### `readers`

`phases[].hazards.sqlite.readers`, the reader processes, `readers_per_rank` per rank.

### `reads`

`phases[].hazards.sqlite.reads`, the readers' completed read transactions, each from its `BEGIN` to its `COMMIT`. Reads are not ops, so they count in neither `ops` nor `latency`.

### `reader_busy_retries`

`phases[].hazards.sqlite.reader_busy_retries`, the read transactions that SQLite answered with `database is locked` and that started over. They count in no other field.

### `read_p50_ns`

`phases[].hazards.sqlite.read_p50_ns`, in ns, the median read of every reader pooled, as `wait_p50_ns` is computed, null below 2 reads.

### `read_p99_ns`

`phases[].hazards.sqlite.read_p99_ns`, in ns, the 99th percentile read, as `wait_p50_ns` is computed, null below 100 reads.

### `read_max_ns`

`phases[].hazards.sqlite.read_max_ns`, in ns, the longest read, exact, 0 when the readers completed no read, and null without readers.

### `wal_bytes_max`

`phases[].hazards.sqlite.wal_bytes_max`, in bytes, the largest write-ahead log of the node databases under `share=host`, each read by the node's lowest rank after the phase, so the largest the log grew in the phase, as `wal_bytes` of [SQLite readers](#sqlite-readers) explains. A node whose lowest rank could not read the size of its log counts in no maximum, such as one on a soft NFS mount that returned EIO, or one whose log SQLite removed because a failed commit or a lock wait given up closed the last connection to its database. Either fails the run. Null when no node could, and under `share=private`, whose sessions' logs are not read.

## Checkpoint thread counts

Each rank of a `checkpoint.*` scenario keeps the torch thread counts that its setup set in its raw file of the phase, `<run_id>-checkpoint/r<rank>-save.json` for a save and `<run_id>-checkpoint/r<rank>-load.json` for a load, so a reader can see what CPU share each rank's ops ran with.

- `node_cpus`, the CPUs that the ranks of the rank's node may run on together: the size of the union of their affinity masks, lowered to the sum of one count per group of its ranks that share a cgroup quota, the size of the union of the group's masks lowered to the quota's CPUs. Ranks under no quota form one group. Ranks share a quota when the strictest quota of each is set in the same cgroup, as for the ranks of one `prism launch` in a container with a CPU limit.
- `usable_cpus`, the CPUs that the rank may use itself, its own affinity mask lowered to the whole CPUs of its cgroup quota, as `prism launch --ranks cpu` counts them.
- `quota_cpus`, the whole CPUs of the rank's strictest cgroup quota, or None when no quota was read.
- `intra_op_threads`, `torch.get_num_threads()` after setup set it to `max(1, floor(share))`. Each CPU splits evenly over the node's ranks whose affinity masks hold it, and a rank's `share` is the sum of its parts of the CPUs of its mask. When the shares of the node's ranks under one quota sum to more than its CPUs, each is scaled by the quota's CPUs over that sum. For example, 2 ranks bound to CPUs 0 and 1 beside 2 ranks bound to CPUs 2 to 9 get 1, 1, 4, and 4 threads. So the ranks confined to any set of CPUs, their masks inside it, or sharing one strictest quota, start no more threads than its CPUs, apart from ranks whose share is under 1 and that still start 1. Only each rank's strictest quota counts, and a looser quota above it plays no part. So 3 ranks on 184 CPUs in sibling cgroups with quotas of 8 CPUs under a parent quota of 16 start 8 threads each, 24 in all, and `node_cpus` reads 24 (`sibling-quotas-under-a-shared-parent` of `test_thread_shares_table` in `tests/unit/test_checkpoint.py`). A CPU or quota that some ranks leave unused goes to no other rank: 7 ranks under a quota of 8 CPUs beside 1 rank under a quota of 56, all on 184 CPUs, start 1 thread each and 23. Under `writer=rank0` of `checkpoint.torch_save`, rank 0 saves alone with its share.
- `interop_threads`, `torch.get_num_interop_threads()` after setup set it to the same value. torch sizes the inter-op pool once per process, so a process that ran a job before keeps its pool, and this field shows the size in force.

The save file of `checkpoint.dcp_save` also holds the rank's place in the save's writer layout:

- `writers`, the count of ranks that write each checkpoint under the `writers` param, the rank count under `writers=all`.
- `writer_index`, the rank's position among the writers in rank order, which DCP names its shard files by, `__<writer_index>_*.distcp`, or None on a rank that writes nothing.

## Node counters and facts

`phases[].node_counters` holds one entry per node whose local rank 0 ran the phase, read by that rank at the same two points as the [NFS client counters](#nfs-client-counters). The entries cover the whole node, every process on it, and not only PRISM. `node_facts` holds one entry per node, read once per run before the idle window, except the capability facts of its mounts, which the node probes after every rank's idle window, as docs/timing-protocol.md describes. A field is None when its file is unreadable. `node` in each entry is the node's `node_rank`. `unread` maps `dentry_state` or `memory_cgroup` to why that field is None, such as `memory controller on a cgroup v1 hierarchy`.

### `cpu_busy_pct`

`phases[].node_counters[].cpu_busy_pct`, in percent, the busy share of all of the node's CPUs between the two readings, from the `cpu` line of `/proc/stat`: user, nice, system, irq, softirq, and steal ticks over those plus idle and iowait. iowait counts as idle, and guest ticks are already inside user and nice (proc(5)). None when no tick passed.

### `cpu_some_us`

`phases[].node_counters[].cpu_some_us`, in microseconds, the rise between the two readings of the `total` of the `some` line of `/proc/pressure/cpu`, the time in which at least one runnable task on the node waited for a CPU (Documentation/accounting/psi.rst). Divide it by `interval_ns`, not by the phase's `wall_ns`, for the share of the interval with CPU pressure, so 6,000,000 us over a 60 s interval is 10 percent. None on a kernel without pressure stall information, where the file is missing or its read fails with `EOPNOTSUPP`.

### `interval_ns`

`phases[].node_counters[].interval_ns`, in ns, the monotonic time from the first node reading to the second, the interval that `cpu_busy_pct` and `cpu_some_us` cover. It holds the phase window and the steps around it from the end of step 1 to step 6 of docs/timing-protocol.md, so it covers more than the phase window. None only in a record written before PRISM recorded it.

### `delegreturns`

`phases[].node_counters[].delegreturns`, the rise between the two readings of the `DELEGRETURN` op count in `/proc/self/mountstats`, summed over the distinct NFS mounts that hold the job's targets on the node. The count is mount-wide, so a return by any process on the node counts. A count above 0 shows that the NFS server granted delegations on the mount. A count of 0 does not show that none were granted, because a client can hold a delegation through the phase. A return is not proof of a recall, since a client also returns a delegation it no longer needs (inferred, fs/nfs/delegation.c). `DELEGRETURN` stays in `STATE_OPS`, so it never ends the idle window. None when no target is on an NFS mount, as on a Lustre or local target, and when no such mount counts `DELEGRETURN`, as an NFSv3 mount does not.

### `rx_bytes`

`phases[].node_counters[].net.<interface>.rx_bytes`, the bytes the interface received between the two readings, from `/proc/net/dev`. `net` lists only interfaces whose counts moved, loopback included, since an NFS mount of the same host travels over it.

### `tx_bytes`

`phases[].node_counters[].net.<interface>.tx_bytes`, the bytes the interface sent between the two readings.

`/proc/net/dev` lists the interfaces of the reading process's network namespace only (network_namespaces(7)). `netns` names that namespace, the target of `/proc/self/ns/net` such as `net:[4026531992]`, and `netns_host` is True when it is the namespace of the host's init, False when it is not, and None when the reading rank cannot tell. The rank compares its link with PID 1's only when PID 2 is a kernel thread, because kernel threads are visible only in the initial PID namespace; in a container with its own PID namespace, PID 1 is the container's init, which shares the container's network namespace (pid_namespaces(7)). So `netns_host` is None in such a container, and also when the rank may not read PID 1's link, as a non-root user may not. A rank in a container's own network namespace counts the container's interfaces, which may carry none of the storage traffic, so `net` with `netns_host` False or None does not bound the node's storage traffic. The job page marks the network rate of such a node, `*` for False and `?` for None.

### `mem_used_bytes`

`phases[].node_counters[].mem_used_bytes`, `MemTotal` minus `MemAvailable` of `/proc/meminfo` at the second reading, so page cache that the kernel can reclaim does not count as used.

### `dentries`

`phases[].node_counters[].dentries_before.dentries` and `dentries_after.dentries`, the dentries the node's kernel held, the first field of `/proc/sys/fs/dentry-state`, at the two readings. A dentry caches one name of a directory, so a phase that looks up or creates many names grows the count until the kernel reclaims them. Every process and filesystem on the node moves it.

### `dentries_unused`

`phases[].node_counters[].dentries_*.dentries_unused`, the second field of `/proc/sys/fs/dentry-state`, the dentries that no process holds, which the kernel may reclaim.

### `dentries_negative`

`phases[].node_counters[].dentries_*.dentries_negative`, the fifth field of `/proc/sys/fs/dentry-state`, the dentries that cache a name that does not exist, as a lookup of a missing file leaves. A kernel before 5.0 prints 0 in that field (inferred, fs/dcache.c).

### `memory_max_bytes`

`phases[].node_counters[].memory_cgroup.memory_max_bytes`, in bytes, the `memory.max` of the node reader's cgroup v2 directory after the phase, None for `max`, no limit set in that directory. `memory_cgroup.cgroup` is the reader's `0::` line of `/proc/self/cgroup`. When `cgroup_ns_root` is true, the cgroup mount shows the top of a cgroup namespace, as in a container, so a limit above it is not visible, and None does not prove that no limit applies. Other local ranks may sit in sibling cgroups under a launcher that makes one per task, and the entry covers the reader's cgroup only. `memory_cgroup` is None when PRISM reads no cgroup v2 memory controller for the reader, and `unread` names why: the host has no cgroups, the memory controller sits on a cgroup v1 hierarchy, which PRISM does not read, `/proc/self/cgroup` has no `0::` line, no cgroup2 mount shows the reader's cgroup, the reader is in the host's root cgroup, which has no limit, its cgroup lacks the memory controller, or a file cannot be read.

### `memory_current_before_bytes`

`phases[].node_counters[].memory_cgroup.memory_current_before_bytes`, in bytes, `memory.current` of the cgroup at the first reading, the memory its processes use, page cache included (Documentation/admin-guide/cgroup-v2.rst).

### `memory_current_after_bytes`

`phases[].node_counters[].memory_cgroup.memory_current_after_bytes`, in bytes, `memory.current` at the second reading.

### `memory_peak_bytes`

`phases[].node_counters[].memory_cgroup.memory_peak_bytes`, in bytes, `memory.peak` at the second reading, the most memory the cgroup used since it was made, not a value of the phase. None on a kernel before 5.19, which has no `memory.peak`.

### `memory_events`

`phases[].node_counters[].memory_cgroup.memory_events` maps each key of the cgroup's `memory.events`, such as `high`, `max`, `oom`, and `oom_kill`, to its rise between the two readings. A rise of `max` counts the times the cgroup's use was about to pass its limit, which makes the kernel reclaim its memory, page cache included, so a read phase may have lost the cache it prepared. A rise of `oom_kill` shows that the kernel killed a process of the cgroup (Documentation/admin-guide/cgroup-v2.rst). When the reader's `0::` line differs between the two readings, because the reader moved to another cgroup, `memory_cgroup` is None and `unread` says `cgroup changed from 0::<path> to 0::<path>`. When a count fell, as it does when the cgroup is removed and made again, `memory_cgroup` is None and `unread` says `counter fell between readings`.

### `cpus`

`node_facts[].cpus`, the node's online CPUs, the `cpu<N>` lines of `/proc/stat`, or `os.cpu_count()` on a node without `/proc/stat`, such as macOS. A rank's CPU affinity is not the node's CPU count, so it is not a source here. It is in each `agent.session` raw `cpu` doc as `allowed_cpus`.

### `sources`

`node_facts[].sources` maps each of `kernel`, `cpus`, and `cpu_model` that the node knows to where it read it, the first of these that gives a value:

- `kernel`: `/proc/sys/kernel/osrelease`, then `platform.release`, the kernel release of `uname`, such as `23.6.0` on macOS.
- `cpus`: `/proc/stat`, then `os.cpu_count`.
- `cpu_model`: `/proc/cpuinfo`, then `sysctl`, then `platform.processor`, then `platform.machine`. `/proc/cpuinfo` gives the first `model name`, else the ARM `CPU implementer`, `CPU part`, `CPU variant`, and `CPU revision`, else the first `cpu` (ppc64), `uarch` (RISC-V), or `machine` (s390x) line. `sysctl` is the output of `sysctl -n machdep.cpu.brand_string` on macOS or `sysctl -n hw.model` on FreeBSD. Only a record that another tool writes in this format holds it, since `prism run` needs Linux, as the end of this section says. `platform.processor` and `platform.machine` name only the architecture class, such as `arm` or `riscv64`, so two nodes whose `cpu_model` came from them may have different CPUs. The record keeps such a value for display, but a comparison reads it as unknown: the record's node facts are `node_facts not readable`, and an A/B on it gets the confound `node_facts incomplete`, as with a null `cpu_model`.

A fact that no source gives stays null and has no key. `sources` is null in records written before it existed.

`prism run` itself needs Linux: the runner reads `/proc/self/mountinfo` to find each target's mount, so on macOS or FreeBSD it exits 3 with kind `missing_dependency` before any rank connects, as [Where each command runs](compatibility.md#where-each-command-runs) says. The macOS and FreeBSD values on this page come from records that other tools write in this format.

### `mem_total_bytes`

`node_facts[].mem_total_bytes`, `MemTotal` of `/proc/meminfo`.

### `nic_speeds_mbps`

`node_facts[].nic_speeds_mbps` maps each interface of `/sys/class/net` to its link speed in Mbit/s, or None when the interface reports none, as loopback and a down link do.

### `effective_options`

`node_facts[].mounts[].effective_options` maps each option of the `opts:` line of the target mount's block in `/proc/self/mountstats` to its value, with a valueless option such as `hard` mapped to `""`. The kernel prints this line with the attribute cache times `acregmin`, `acregmax`, `acdirmin`, and `acdirmax` even at their defaults, which the mountinfo `options` leave out. It prints `lookupcache` only when it is not the default (fs/nfs/super.c, nfs_show_mount_options), so PRISM sets `lookupcache` to `all` when the line has none (nfs(5)). Values stay as the kernel prints them, such as `lookupcache=pos`. None for a mount that is not NFS and when `/proc/self/mountstats` is unreadable.

### `lustre_version`

`node_facts[].mounts[].lustre_version`, the node's Lustre client version, such as `2.15.5`, for a `lustre` mount. The node reads the first line of `/sys/fs/lustre/version`, else of `/proc/fs/lustre/version` on an older client, less a `lustre:` prefix. That is the value that `lctl get_param -n version` prints, as its first line on an older client. Any user can read both files, so no root is needed (inferred, not tested on every client release). When neither file gives a line, PRISM records None and does not guess. It is None off Lustre, when neither file is readable, and in a record written before PRISM recorded it. It lets a reader match a violation on Lustre to the client release that showed it.

### `capabilities`

`node_facts[].mounts[].capabilities.facts` maps each of 15 filesystem features to whether the mount offered it to this node, `{supported, errno, note}`, and `prism env --target` prints the same document as `target.capabilities`. The node's local rank 0 probes each distinct mount once, in the first target on it, inside a new directory `.prism-cap-<host>-<pid>-<8 hex>` that it removes after, so the facts describe that target directory and this node's client, kernel, and mount options. Each feature is probed by the calls in the table. `supported` is true when the calls worked and left what the table says, false when a call failed with an errno that says the filesystem or client lacks the feature or the calls left something else, and null when a call failed with any other errno, which `errno` names, such as `EIO`. The errno names are those of Python's `errno.errorcode`, so errno 95 reads `ENOTSUP`, the same number as `EOPNOTSUPP` on Linux.

| Capability | Call | False when |
| --- | --- | --- |
| `rename_noreplace` | `renameat2` with `RENAME_NOREPLACE` to a new name, then to that name, then a read of the name | `EINVAL`, `ENOSYS`, or `EOPNOTSUPP`, or the second call worked, or it failed with `EEXIST` but the name no longer holds the first file's bytes, noted `replaced an existing name` |
| `rename_exchange` | `renameat2` with `RENAME_EXCHANGE` of two files, then a read of both | `EINVAL`, `ENOSYS`, or `EOPNOTSUPP`, or the two files do not each hold the other's bytes, so a lost name reads false, noted `names did not swap` |
| `tmpfile_link` | an `O_TMPFILE` open, a write of 4 bytes, and `linkat` of its `/proc/self/fd` link with `AT_SYMLINK_FOLLOW` (open(2)), then a read of the new name | `EOPNOTSUPP`, `EISDIR`, or `EINVAL`, or the name does not hold the 4 bytes, noted `name lacks the written bytes` |
| `copy_file_range` | one `copy_file_range` of a 4096-byte file, then a read of the copy | `EXDEV`, `EOPNOTSUPP`, `ENOSYS`, or `EINVAL`, or the copy does not hold the 4096 bytes, noted `did not copy the 4096 bytes`, or this Python lacks `os.copy_file_range`, noted `not in this Python build` |
| `copy_offload` | on NFSv4.2, the 8 MiB server-side copy check that `workflow.copy_tree` runs for `method=copy_file_range` | the server did not copy it, noted `server-side copy not offloaded`, or the mount is NFS without `vers=4.2`, noted `COPY needs NFSv4.2 (RFC 7862)` with no copy. Null off NFS, noted `judged only on NFS`, and with no copy when `/proc/self/mountstats` has no block for the mount, noted `no mountstats block for the mount` |
| `reflink` | one `FICLONE` ioctl | `EOPNOTSUPP`, `EXDEV`, `EINVAL`, or `ENOTTY` |
| `ofd_lock` | a whole-file `F_OFD_SETLK` write lock, then its unlock | `EINVAL`, `ENOLCK`, `EOPNOTSUPP`, or `ENOSYS`, or this Python's `fcntl` lacks `F_OFD_SETLK`, noted `F_OFD_SETLK not in this Python build` |
| `posix_lock` | `lockf` with `LOCK_EX` and `LOCK_NB`, then `LOCK_UN` | the same errnos |
| `flock` | `flock` with `LOCK_EX` and `LOCK_NB`, then `LOCK_UN` | the same errnos |
| `user_xattr` | `setxattr`, `getxattr`, and `removexattr` of `user.prism.probe` | `EOPNOTSUPP`, or `getxattr` did not return the value set, noted `value did not read back` |
| `fallocate` | the C library's `fallocate` of 4096 bytes in an empty file, not `posix_fallocate`, which glibc emulates by writing, then a read of the file | `EOPNOTSUPP` or `ENOSYS`, or the file does not read as 4096 zero bytes, noted `file did not read back as expected` |
| `punch_hole` | `fallocate` with `FALLOC_FL_PUNCH_HOLE` and `FALLOC_FL_KEEP_SIZE` of the first 4096 bytes of an 8192-byte file of `0xA5`, then a read of the file | `EOPNOTSUPP` or `ENOSYS`, or the file does not read as 4096 zero bytes then the other 4096, noted `file did not read back as expected` |
| `seek_hole` | `lseek` with `SEEK_HOLE` from 0 in a file whose only data is 4096 bytes at 1 MiB | the first hole is not at 0, noted `reports one data extent`, as on a filesystem that reports the whole file as data (lseek(2)), or `EINVAL` or `ENXIO` |
| `statx_btime` | `statx` asking for `STATX_BTIME` | the returned mask lacks `STATX_BTIME` |
| `direct_io` | the O_DIRECT probe of `direct_io_supported` | an O_DIRECT open, write, or read gave `EINVAL`, or the target is tmpfs, noted `tmpfs serves O_DIRECT from the page cache`. Null with the message as `note` when the probe could not create or delete its file |

A C library that lacks `renameat2`, `linkat`, `fallocate`, or `statx`, as glibc before 2.28 lacks `renameat2` and `statx`, reads as `ENOSYS`. A lock fact that is true carries a note when the mount option makes the lock local to this client, so it need not exclude another client's lock, as the promise table of [posix-semantics.md](posix-semantics.md) reads the option: on NFS `local to this client: nolock` or `local to this client: local_lock=<value>`, and on Lustre `local to this client: localflock`, or `local to this client: no flock option` when the mount has neither `flock` nor `localflock`. A probe directory that cannot be made makes every fact null, with its errno and the note `mkdir of the probe directory raised <errno>`. `capabilities.left` names the probe directory when its removal failed, which also prints `prism: warning: capability probe left <path>; remove it by hand` on stderr, and is null otherwise. `capabilities` is null for a mount the node could not resolve and in a record written before PRISM recorded it.

### `mtime_granularity_ns`

`node_facts[].mounts[].capabilities.mtime_granularity_ns`, in ns, the resolution at which the target stored a modification time that the probe set to 1,700,000,001.123456789 s with `utime`: the step of 1, 10, 100, and so on up to 1,000,000,000, then 2,000,000,000, to which the set time rounds down to give the stored time. The set time has a nonzero digit at every place from 1 ns to 1 s, so at most one step matches. 1 means it kept every digit, 1,000,000,000 whole seconds, and 2,000,000,000 whole even seconds. It is the resolution of an explicit timestamp, not the tick of the clock that the kernel reads when a write updates the time itself (inferred, fs/inode.c, current_time). Null when the stored time matched no step or the probe failed.

### `probe_ns`

`node_facts[].mounts[].capabilities.probe_ns`, in ns, the monotonic time the node's local rank 0 spent probing the mount's capabilities, once per run, after the idle window and before setup, outside every phase. On NFSv4.2 it includes the 8 MiB copy of `copy_offload`.

### `modules`

`node_facts[].modules` maps each of the client modules `nfs`, `nfsv3`, `nfsv4`, `sunrpc`, `rpcrdma`, `lnet`, `ptlrpc`, and `lustre` that `/sys/module` shows, loaded or built in, to its `version` and `srcversion`, the text of those files of `/sys/module/<name>`. A module that declares no version has no `version` file, as most in-tree modules do not, and a built-in module has no `srcversion` (inferred, kernel/module/sysfs.c), so either may be None, and `kernel` then names an in-tree client. A module left out was neither loaded nor built in with a `/sys/module` entry. Two builds that patch a module without changing either file read the same. The NFS client's modules are `nfs`, `nfsv3`, `nfsv4`, `sunrpc`, and `rpcrdma`, which count for an `nfs` or `nfs4` target, and the Lustre client's are `lnet`, `ptlrpc`, and `lustre`, which count for a `lustre` target, as `CLIENT_MODULES` in `src/prism_bench/evidence.py` lists them. A target on any other filesystem, such as ext4, uses none of them. The summary's `client drift` finding names a value of a module that the target's client uses, that every node of the target shows, and that differs between the hosts of one target. An A/B compares each module, as `node_facts.modules.<module>` such as `node_facts.modules.nfs`, only when every record of both sides measured a target of its client and every node of both sides shows it, so NFS against Lustre compares no modules, and an `nfsv3` or `rpcrdma` module that an unrelated mount loads on some nodes is no difference. A module that a node shows without a `version` or `srcversion` file compares that value as None. None in a record written before PRISM recorded it.

### `server_observed_bytes`

`phases[].server_observed_bytes`, the bytes the storage backend counted during the phase window, from `started_at` for `wall_ns + skew_bound_ns` plus the anchor's read gap that docs/timing-protocol.md names. PRISM never writes it. An operator fills it from the backend's own counters with the recipe in docs/timing-protocol.md. A phase `bytes` well above it shows that the phase counted bytes the backend did not see in its window. Ranks that did not overlap as the phase assumes are one cause, which the record does not test. Ranks that start apart each count their bytes over a short window of their own, so the summed rate can pass the rate the backend served (inferred).

The over-report check applies only to a phase whose backend sees every byte the phase counts inside the window. `over_report` in `src/prism_bench/plan/evaluate.py` decides it from the record's `io_mode` and `durability` and the phase's `cache`:

- Under `io_mode` `direct`, every read and write goes to the backend inside its op, whatever the cache policy. `fio.job` records `direct` when every section of its job sets fio's `direct=1` or `buffered=0`, as the packaged `full`, `fast`, and `tiny` jobs do.
- Under `buffered`, only a scenario whose phases count the bytes of one direction is checked (`_ONE_WAY` in `src/prism_bench/plan/evaluate.py`). `data.write`, `checkpoint.torch_save`, `checkpoint.dcp_save`, `workflow.tar`, and `workflow.untar` count only the bytes they write. `workflow.tar` and `workflow.untar` also read their sources, but they do not count those bytes. A write reaches the backend inside the op only under `durability` `fsync`, because only fsync waits for the data on every filesystem (fsync(2)). `data.read`, `checkpoint.torch_load`, `checkpoint.dcp_load`, and `checkpoint.dcp_load_full` count only the bytes they read. A read reaches the backend only after a `cold` cache in a run without `hot` or `assign` `all`, and only when the phase's ops read each file once. The runner drops the cache once per phase, before any op. A checkpoint load of version 3 or later is checked at any `events`, because each event reads its own checkpoint, which no earlier event read. A version 2 load reread one checkpoint in every op, so it is checked only at `iterations` 1.

On any other phase a byte deficit cannot diagnose timing, so `over_report` returns None, no criterion becomes `inconclusive` with reason `backend over-report`, and the evidence page shows the ratio with no check. On a `warm` or `as-is` phase, in a `hot` run where every rank rereads one file, in an `assign` `all` run where every rank reads every file, or on a version 2 checkpoint load above `iterations` 1, the client's page cache can serve reads that the backend never sees. A buffered write that ends with `close` or `none` can reach the backend after the window. A buffered phase of any other scenario is never checked, because it may count both directions and reread files from the page cache, as `agent.session` probes under `probe_root=memory` do. Neither is a buffered `fio.job` phase, whose record holds no `durability`, nor `workflow.copy_tree`, which under `copy_file_range` or `reflink` need not move its bytes through the client at all (copy_file_range(2)). Neither is a phase of a record whose `io_mode` is null, nor a neighbor's phase, because the record's `io_mode` and `durability` are the victim's. Read the backend's protocol or network byte counter, such as the bytes it served over NFS, and not its disk counter, because the backend's own cache serves repeated reads without a disk read and it writes data to disk after the window (inferred).

## Copy offload

`phases[].copy_offload` judges whether the NFS server did the `copy_file_range` copies of a phase itself: the `copy` phase of `workflow.copy_tree` and each startup phase of `agent.session` whose agents copy the tree into workspaces on the target. Rank 0 fills it from the phase's [`client`](#nfs-client-counters) entries of op class `data` and its `per_rank` bytes, the payload each rank copied. It is None on every other phase, under `agent.session` with `workspace_target` set, since the job reads no counters of that mount, and when no `data` entry holds `calls`: off NFS, where mountstats has no block for the mount, and where every node's per-op counters fell between the readings, as after a remount. It is also None in a record written before PRISM recorded it. A node that copied bytes without a `data` entry that holds `calls`, as when its counters fell while another node's did not, shows nothing of its copies, so [`offloaded`](#offloaded) is false and [`client_share`](#client_share) is None. A phase that was not offloaded gets the caveat `copy not offloaded`. The caveat alone does not fail the run or reject a criterion. The counters cover every process on the node that used the mount, so another process's writes count too.

### `copy_calls`

`phases[].copy_offload.copy_calls`, the `COPY` calls of the phase that ended without an error, summed over the nodes and targets whose `data` entry holds `calls`.

### `copy_errors`

`phases[].copy_offload.copy_errors`, the `COPY` calls that ended in an error, summed over the nodes and targets whose `data` entry holds `calls`. A server without server-side copy answers the first `COPY` with `NFS4ERR_NOTSUPP`, and the client then copies through itself (inferred from fs/nfs/nfs42proc.c).

### `write_bytes`

`phases[].copy_offload.write_bytes`, the bytes that the phase's `WRITE` calls sent, summed over the nodes and targets whose `data` entry holds `calls`. `READ` bytes do not count, because a copy from a cached source reads nothing and an op may read the files it copied.

### `client_share`

`phases[].copy_offload.client_share`, `write_bytes` over the phase's `bytes`, None when the phase copied 0 bytes and when a node that copied bytes has no `data` entry that holds `calls`, since `write_bytes` then leaves out that node's writes. It is near 0 when the server copied, and about 1 when the client copied the bytes itself.

### `fallback_nodes`

`phases[].copy_offload.fallback_nodes`, in order, each node that copied bytes with no `COPY` call that ended without an error, or whose `WRITE` calls on one target sent more than 1/10 of the bytes its ranks copied to that target, `OFFLOAD_CLIENT_SHARE` in `src/prism_bench/storage/clientstats.py` (a guess, as in the setup probe).

### `offloaded`

`phases[].copy_offload.offloaded`, true when `fallback_nodes` is empty, every node that copied bytes has a `data` entry that holds `calls`, and `copy_calls` is above 0. A node whose per-op counters fell between the readings has no such entry, and a fall proves nothing, as in the setup probe, which it fails.

## Slow ops

`phases[].slow_ops` lists the slowest ops of the phase over the ranks that ran it, slowest first, then by `rank` and `op_index`. Each rank keeps its 16 slowest ops, `SLOW_OPS_PER_RANK` in `src/prism_bench/measure.py`, and rank 0 keeps the 32 slowest of those, `SLOW_OPS_PER_PHASE` in `src/prism_bench/runner.py`. So a phase holds at most 32 entries, whatever its op count, and each entry is one `path` of at most `PATH_MAX` (4,096 bytes, linux/limits.h) plus five short fields. The 32 entries of a 4-rank `metadata.stat` run with `hot=true` took about 5.8 kB of JSON (measured on ext4 and xfs; the size varies with the path length). The population is every op span of those ranks in the phase, including an op that raised an `OSError` or that its scenario failed with `OpHandle.fail`, which adds nothing to `ops`, `latency`, or any other metric of the phase, and leaving out a span its scenario discarded with `OpHandle.discard`, such as a `coord.pingpong` round whose ack never came. `Recorder.op` builds each entry after the span closes, from the span's clock reads, the op's index, the path the scenario passed, and the exception, so a span holds no added work. `slow_ops` is null for a `fio.job` phase, which fio times, and in a record written before PRISM recorded it, and empty for a phase with no op. The [NFS client counters](#nfs-client-counters) of the phase average over every RPC of the phase, so an `rtt_mean_ns` far below a slow op's `latency_ns` does not rule out one slow RPC.

Each entry also holds `started_at`, the earliest wall time the op can have started, mapped to rank 0's clock and to the run's wall-clock anchor as `phases[].started_at` is, and `path`, the file or directory the op touched. `path` is relative to the rank's target when it lies below it, and null when the scenario names no path. The `metadata.*` scenarios name it for every op. The `list` phase of `data.read` names the file each op stats, and the dataset root for its first op, which also reads the directories that lead to the first file. The other scenarios name none. `errno` is null for an op that completed, else the errno name of the `OSError` it raised, such as `EIO`, or `OSError` for one without an errno.

### `op_index`

`phases[].slow_ops[].op_index`, the count of op spans the process that timed the op opened in the phase before it, from 0, raised and discarded spans included. Under `agent.session` with more than one agent per rank, each agent counts its own spans, so `path` tells two agents' ops apart.

### `latency_ns`

`phases[].slow_ops[].latency_ns`, in ns, the op's span from the clock read before the op to the one after it, as `latency` counts it. For a raised op it ends at a clock read right after the raise, and for a failed op at the span's end.

### `errno_counts`

`phases[].errno_counts` maps each errno name to the count of op spans on the phase's ranks that raised an `OSError` with that errno, summed over ranks, such as `{"ESTALE": 3}`, and is `{}` when no op raised. It counts an error that a scenario catches outside the span and goes on from, such as the ENOENT of a rename that lost its race in `coord.claim`. A phase whose window `Recorder.end_at_last_op` ends before trailing spans that raised one errno, as `coord.claim` does for the ENOENT of renames after a rank's last win, leaves those spans out of `errno_counts`, `slow_ops`, and `errors`. Those spans never take the place of an op of the window in `slow_ops`, which keeps the slowest ops as if the spans had not run (`tests/unit/test_measure.py::test_cut_spans_leave_the_slow_ops_of_the_window`). A span that raised another errno keeps the window open to its end and still counts. It also counts each op span that met a storage error which a helper returned or the scenario caught inside the span, such as an ESTALE read in `swarm.state`: the scenario fails the op with `OpHandle.fail` and the errno name, so the op counts here as one that raised and adds nothing to `ops` or `latency`. A `swarm.sqlite` op that SQLite failed counts under `OperationalError`. A `coord.lock` op whose `pwrite` returned 0 bytes, with bytes left to write and no error, counts under `SHORT_WRITE`, which `src/prism_bench/storage/faults.py` uses in place of an errno. It is null when `slow_ops` is. `EXPECTED_ERRNOS` in `src/prism_bench/summary.py` names the errnos that a phase's op raises by design, by scenario and phase, and the `ops finished without errors` gate, the `op errors` and `slow op` issues of [summary.md](summary.md#findings), the job page's timeline, and the graphs page's stragglers chart and compare drawer leave them out.

## Neighbor jobs

A job with a `neighbor` block runs the job's scenario, the victim, in three passes, `quiet_pre`, `contended`, and `quiet_post`, and the neighbor only in `contended`, as docs/timing-protocol.md describes. Each pass's phases carry `role` `victim` and their `pass`, and the neighbor's phase follows the victim's `contended` phase with `role` `neighbor`. Rank 0 sets `neighbor_effect` on the victim's `contended` measured phase once all three passes ran. The NFS client counters of the `contended` step cover both loads, so they sit on the victim's phase and the neighbor's phase has `client` None. `neighbor` in the record holds the job's block.

### `ranks`

`neighbor.ranks`, the job ranks the neighbor runs on, at least 1 and below the job's `ranks`. The victim runs on the rest, so `ranks.world_size` stays the job's rank count.

### `lead_s`

`neighbor.lead_s`, in s, above 0, 1.0 by default (a guess). In `contended` each victim rank sleeps this long on its own clock before its `t0`, so the neighbor's load is running when the victim starts.

### `tail_s`

`neighbor.tail_s`, in s, at least 0, 1.0 by default (a guess). The neighbor's `duration_s` is `lead_s` plus the victim's `duration_s` plus `tail_s`, so the neighbor runs past the victim's end.

### `qos_cap_bps`

`neighbor.qos_cap_bps`, in bytes/s, the QoS cap of the neighbor's target, or None. It only sets `qos_cap_ratio`.

### `slowdown_p99`

`phases[].neighbor_effect.slowdown_p99`, the victim's `contended` `latency.p99_ns` over its `quiet_pre` `latency.p99_ns`. Above 1 means the neighbor slowed the victim's slow ops. It is None when either p99 is None or the `quiet_pre` p99 is 0.

### `throughput_retained`

`phases[].neighbor_effect.throughput_retained`, the victim's `contended` `ops_per_s` over its `quiet_pre` `ops_per_s`, which equals the bytes ratio for fixed-size data ops. Below 1 means the neighbor took a share of the victim's rate.

### `neighbor_bps`

`phases[].neighbor_effect.neighbor_bps`, in bytes/s, the neighbor phase's `throughput_bps`, the load the neighbor achieved. The neighbor runs unpaced, so this is all the load its ranks could drive.

### `baseline_drift`

`phases[].neighbor_effect.baseline_drift`, `abs(quiet_post ops_per_s - quiet_pre ops_per_s) / quiet_pre ops_per_s` for the victim. A large value means the victim's quiet rate changed between the quiet passes, so part of the `contended` change may not come from the neighbor. The record does not say whether the storage or the client changed.

### `qos_cap_ratio`

`phases[].neighbor_effect.qos_cap_ratio`, `neighbor_bps / qos_cap_bps` when the neighbor block sets `qos_cap_bps` and the neighbor has one target, else None. Between 0.9 and 1.05 the neighbor reached the cap and stayed under it. Below 0.9 the neighbor offered less than the cap, so the run did not test it, and `neighbor.ranks` should grow (a guess).

## Criteria

A plan criterion bounds one metric of one phase, such as `ops_per_s >= 1000 ops/s`. The metric is a phase field of the record, and `latency.`, `onset_latency.`, `neighbor_effect.`, or `hazards.<block>.` steps into that block. A `semantics.<property>.<field>` metric reads the record's `semantics[]` checks of one POSIX property instead of a phase field ([qualification.md](qualification.md#semantics-criteria)). `prism plan validate` rejects a metric not listed here, a unit of another dimension, a `hazards.` metric on a scenario that does not record its block ([qualification.md](qualification.md#unpromised-hazards)), and a `semantics.` metric on a scenario that does not check its property. A unit's scale is how many of the record's base units, bytes/s, ops/s, ns, a plain ratio, or a count of events, one of it holds.

<!-- gen:criteria -->
| Metric | Dimension | Units |
| --- | --- | --- |
| `wall_ns` | time | `ns`, `us`, `ms`, `s` |
| `throughput_bps` | rate | `B/s`, `MB/s`, `GB/s`, `MiB/s`, `GiB/s` |
| `throughput_bps_lower` | rate | `B/s`, `MB/s`, `GB/s`, `MiB/s`, `GiB/s` |
| `throughput_steady_bps` | rate | `B/s`, `MB/s`, `GB/s`, `MiB/s`, `GiB/s` |
| `ops_per_s` | op_rate | `ops/s` |
| `straggler_ratio` | ratio | `ratio` |
| `herd_ratio` | ratio | `ratio` |
| `latency.p50_ns` | time | `ns`, `us`, `ms`, `s` |
| `latency.p90_ns` | time | `ns`, `us`, `ms`, `s` |
| `latency.p99_ns` | time | `ns`, `us`, `ms`, `s` |
| `latency.p999_ns` | time | `ns`, `us`, `ms`, `s` |
| `latency.mean_ns` | time | `ns`, `us`, `ms`, `s` |
| `latency.max_ns` | time | `ns`, `us`, `ms`, `s` |
| `onset_latency.p50_ns` | time | `ns`, `us`, `ms`, `s` |
| `onset_latency.p99_ns` | time | `ns`, `us`, `ms`, `s` |
| `onset_latency.max_ns` | time | `ns`, `us`, `ms`, `s` |
| `neighbor_effect.slowdown_p99` | ratio | `ratio` |
| `neighbor_effect.throughput_retained` | ratio | `ratio` |
| `neighbor_effect.neighbor_bps` | rate | `B/s`, `MB/s`, `GB/s`, `MiB/s`, `GiB/s` |
| `hazards.append.lost` | count | `count` |
| `hazards.append.torn` | count | `count` |
| `hazards.append.duplicated` | count | `count` |
| `hazards.append.out_of_order` | count | `count` |
| `hazards.append.foreign` | count | `count` |
| `hazards.append.lost_share` | ratio | `ratio` |
| `hazards.stale_read.first_try_stale` | count | `count` |
| `hazards.stale_read.first_try_stale_share` | ratio | `ratio` |
| `hazards.stale_read.poller_spread` | ratio | `ratio` |
| `hazards.sqlite.busy_retries` | count | `count` |
| `hazards.sqlite.reader_busy_retries` | count | `count` |
| `hazards.sqlite.read_p99_ns` | time | `ns`, `us`, `ms`, `s` |
| `hazards.sqlite.read_max_ns` | time | `ns`, `us`, `ms`, `s` |
| `semantics.<property>.violations` | count | `count` |
| `semantics.<property>.checked` | count | `count` |
| `semantics.<property>.timed_out` | count | `count` |
| `semantics.<property>.faults` | count | `count` |
| `semantics.<property>.violation_share` | ratio | `ratio` |

| Unit | Dimension | Scale |
| --- | --- | --- |
| `B/s` | rate | 1 |
| `MB/s` | rate | 1,000,000 |
| `GB/s` | rate | 1,000,000,000 |
| `MiB/s` | rate | 1,048,576 |
| `GiB/s` | rate | 1,073,741,824 |
| `ops/s` | op_rate | 1 |
| `ns` | time | 1 |
| `us` | time | 1,000 |
| `ms` | time | 1,000,000 |
| `s` | time | 1,000,000,000 |
| `ratio` | ratio | 1 |
| `count` | count | 1 |
<!-- /gen:criteria -->

## Agent side files

Each rank of `agent.session` can write one raw file per phase at `<out>/<run_id>-agent/r<rank>-<phase>.json` and writes `r<rank>-verify.json` when verify passes. If an agent raises or dies, the rank can keep a file with only the applicable count fields: `lost_edits` and `walk_unlisted` for steady, or `cleanup_faults` and `cleanup_left` for cleanup. The rank also keeps only counts if a steady phase lacks a report with an agent's planned pauses. It writes a counts-only file only if the phase has count fields and the rank received counts from every agent, through a phase frame or an END report for each forked agent. Each rank of `agent.tools` writes one raw file per phase in the same directory, whose keys the end of this section lists. These keys are in the raw files only, not in the record. The [agent.session](../src/prism_bench/scenarios/docs/agent.session.md) and [agent.tools](../src/prism_bench/scenarios/docs/agent.tools.md) pages say how to read them.

Each full `agent.session` phase file has:

- `agent_ops`, the ops of each of the rank's agents. In steady each step the agent ran counts, a step that failed its op for a storage error included, since verify replays every step run.
- `release_ns`, the `n`, `p50`, `p99`, and `max` of the time from the phase start to each agent's first clock read after it, under `release=deadline` outside probe phases the read just before its wait.
- `lag_ns`, the same summary of the agents' steady step lags.
- `release_margin_ns` and `release_go_miss_ns`, under `release=deadline` outside probe phases. `release_margin_ns` is the time from the phase start to the shared start time, and `release_go_miss_ns` the same summary as `release_ns` of how late each agent started after that time.
- `coordinator`, above 1 agent per rank, the rank's own costs in ns: `release_send_ns`, the time its writes of the start time to every agent took, and `gather_tail_ns`, the time from the end of the last agent op until the rank merged the last agent's report, 0 when no agent ran an op. The phase's `wall_ns` holds both.
- `cpu`, the rank's CPU and cgroup readings, which [Agent CPU diagnostics](#agent-cpu-diagnostics) lists.

Each rank's startup files also have:

- `mounts`, which maps `workspace`, `memory`, and `scratch` to the `path`, `fs_type`, and `mount_options` of that role's directory, the field names of the record's `target` block, so you can confirm where the files went. `scratch` is null when `scratch_target` is not set.
- `startup_moved_bytes`, one entry per agent of the rank in agent order: the file bytes the agent's start op read and wrote itself, its read-back of the tree included, which counts the bytes its reads returned. When each read returns the file's size, it is three times the tree's bytes for `copy` and `untar`, which read the source, write the workspace, and read it back. It is then the tree's bytes once, the read-back alone, for `hardlink`, `copy_file_range`, and `reflink`, and under `tree` and `file`.
- `startup_offloaded_bytes`, in the same order, the bytes that `copy_file_range` and `reflink` asked the kernel or the server to copy, and 0 for the other methods. Both entries are null under `git_worktree`, whose IO is git's. The tar headers that `untar` reads count in neither.
- `harness`, in the first startup file only, `startup-0` when `episodes` is above 1, what planning and starting the rank's agents cost in setup, with the keys below.

`harness.preflight` holds what the node check of setup read and what it found the job needs, `pids_need`, `nproc_need`, `nofile_need`, `node_files_need`, `memory_need_bytes`, and `memory_budget_bytes`. Its `nproc_used` is null when `RLIMIT_NPROC` does not bind, and each cgroup or `MemAvailable` fact is null when it could not be read, in which case the check skips that limit. The check counts each need as follows, in this order:

- Processes: one per agent, two under `git_worktree`, whose git runs beside the agent, plus 16, against the least `pids.max` minus `pids.current` of the rank's cgroup and the cgroups above it.
- Threads of the user: those processes beside the threads the rank's user runs now, against the hard `RLIMIT_NPROC`, unless the soft limit is unlimited or the rank runs as root.
- Open files of one process: the larger of the rank's need and an agent's need, against the hard `RLIMIT_NOFILE`. The rank needs its descriptors, one socket per agent, and 64 more. A forked agent needs the 4 descriptors it keeps and 64 more, and an agent that is the rank needs the rank's descriptors and 64 more. The files that `durability=none` keeps open until a phase ends are left to the open-file limit that setup raises before it forks any agent.
- Open files of the node: every rank and agent of the node, each agent with the files that `durability=none` keeps open, against `fs.file-max` less the files open.
- Memory: each agent's plan, op samples, and a 1 MiB buffer, plus the rank's 64 MiB and, when steps edit files, its payloads, the largest file's size plus 15 times the smaller of that size and 1 MiB. With `share=tree` or `share=file`, the need also counts the reads each agent keeps, the most one step reads, plus 1 MiB. Above 1 agent per rank each agent adds 8 MiB, and the rank every agent's op samples. The need is checked against the least of the node's physical memory, `MemAvailable`, and the room under the cgroup v2 `memory.max`, each over the ranks per node. That room counts the cgroup's page cache, `file` less `shmem` in `memory.stat`, as free, since the kernel reclaims it before the cgroup runs out of memory.

The other keys of `harness`:

- `agent_plan_ns`, the `n`, `p50`, `p99`, and `max` of the time each agent took to plan its steps, and `agent_plan_bytes`, the bytes each agent's plans hold.
- `agent_pss_kib`, each agent's proportional set size in KiB once it was ready, from `/proc/self/smaps_rollup`, which splits each shared page among the processes that map it, so the values of a rank's agents and of the rank add up. A set size is null where `/proc/self/smaps_rollup` cannot be read, as on Linux before 4.14.
- `coordinator`, the rank's `plan_ns`, its time to make the payloads, paths, and probe plans before its agents start, `start_ns`, its time from its first fork until every agent was ready, which holds the agents' planning, and `pss_kib`, its own set size then. With 1 agent per rank the agent runs in the rank, so `start_ns` is 0 and the agent's set size is the rank's.

An agent plans every step of every episode in setup, `episodes` times `iterations` steps, with 1 agent per rank in the rank and above 1 in each agent after the fork, so the agents of a rank plan at the same time and the rank keeps no plans. It draws each step's pause too when a pause can be above 0, which is when `think_ms` is above 0 or `think_dist=profile`. A planned step takes 2 bytes per pick, or 4 above 65,536 files, for its `search_files` plus `edit_files` picks. It also takes 1 byte per edit, `note_size` bytes for its note, and 8 bytes for its pause when setup draws one. So at the defaults a planned step takes 302 B and one agent's plans take 8.6 MiB. At `note_size=64KiB` a step takes 65,582 B and one agent's plans take about 1.8 GiB (computed). `episodes`, `iterations`, and `note_size` set the setup time and memory, and `duration_s` does not. At the defaults, setup took 0.9 s for 1 agent, 0.9 s for 8 agents, and 1.1 s for 64 agents. For 1 agent it took 2.3 s at 4 episodes and 7.8 s at `note_size=64KiB` (measured 2026-11-09, one run each on a tmpfs `--target` with `cleanup=true` and `duration_s` 1, on a 184-CPU dev host that other work shared). At the defaults, 64 agents planned in 0.54 s each at the median, `start_ns` was 0.68 s, and each agent's set size was about 11 MiB (measured with those setup times). Under `tree` and `file` setup also replays the planned edits of every agent of the share group, so 8 agents under `tree` took 4.5 s (measured the same way, but with `cleanup=false`, which `tree` needs).

Each rank's full steady file also has:

- `agent_cpu`, one entry per agent of the rank in agent order. `user_us` and `system_us` are the agent process's user and system CPU time over its steady steps in µs, and `voluntary_switches` and `involuntary_switches` count its context switches, all from `getrusage(RUSAGE_SELF)` read just before the agent's first step and after its last, outside every op span. `child_user_us` and `child_system_us` are the user and system CPU time of the child processes the agent waited for over the same steps, such as git under `git_status` and `commit`, from `getrusage(RUSAGE_CHILDREN)` read beside them, and are 0 when no step starts one. The summary's agent CPU columns add them. With `agents_per_rank=1` the agent runs in the rank's process, so its entry also counts the rank's other threads, which idle during steady (inferred from the code, not measured).
- `agent_think_ns`, one entry per agent of the rank in agent order: the ns the agent spent in the pauses that `think_ms` sets. It counts the planned pause before each step that falls due before the stonewall, also when that pause wakes at or after the stonewall. When a step falls due at or after the stonewall, it counts the wait up to the stonewall instead. A late wakeup is not a pause and is not counted. At `think_ms` 0 every entry is 0. `prism report` judges a sweep with think time on the phase wall less these pauses.
- `think_ns`, the `n`, `p50`, `p99`, and `max` of the planned pauses before the steps its agents ran, in ns. A pause the agent overslept shows in `lag_ns`, not here. At `think_ms` 0 or `think_scale` 0, `p50`, `p99`, and `max` are 0 and `n` still counts the steps that ran.
- `step_part_ns`, which splits the step time into its parts: `walk`, `lstat_pass`, `git_status`, `search`, `scan`, `edit`, `note`, `memory_scan`, `peer`, and `commit`. Under `tree` and `file` it also has `read_check`, the time spent after each step hashing and judging the step's search or scan reads of tree files, which lies outside the step time and inside the phase time, and its `ops` counts the reads judged. Each part that ran has `n`, the steps, `ops`, the file ops, and `ns`, the total time. `ops` counts the listings plus the lstats for `walk`, `num_files` for `lstat_pass`, `search_files` for `search`, the files read for `scan` and `memory_scan`, `edit_files` for `edit`, 1 for `note`, the peers read for `peer`, and the git commands for `git_status` and `commit`. A part with no file op does not run and has no entry. A part's `ns / ops` is its mean time per file op. `PART_CLASS` in `agent.py` names each part's op class, none for `read_check`, and whether it touches the workspace or the memory directory. [Step parts in agent.session](timing-protocol.md#step-parts-in-agentsession) gives how the parts are timed.
- `lost_edits`, under `share=tree` and `share=file`, the edits of the rank's agents whose rename failed as busy in the phase.
- `walk_unlisted`, under `walk=readdir`, the files of the rank's agents that a listing of the phase did not return, which the step then did not look up. Under `private` no other process changes an agent's directory, so a listing must return each of its files once (readdir(3)), and a higher count, or a file a listing returned twice, fails the run. Under `dir`, `tree`, and `file` peers create, rename, and remove files in the listed directory meanwhile, and whether a listing stays whole then is a property of concurrent access that not every mount keeps, and under `tree` and `file` POSIX leaves unspecified whether a name a peer renames over shows (readdir(3)). So there the count does not fail the run.

Each `op-<class>` probe file has `go_miss_ns` in place of `lag_ns`, how late the ops started after their shared start time, and `burst_ns`, for each burst, how long it took until the slowest agent of the rank finished. `burst_ns` is there only when `probe_gap_ms` is above 0 or `probe_ops` is 1.

Under `cleanup_errors=count` each rank's cleanup file has `cleanup_faults`, the storage errors of its agents' removals by syscall and errno in `faults`, the first of each in `fault_first`, and the stale file handle errors in `estale`, and `cleanup_left`, the `files` and `dirs` left in its agents' workspaces after the phase. Each workspace that is still there counts as a directory, a listing that fails counts the entries it returned before the error, an entry whose type cannot be read counts in `files`, and `first` is the least left file path, else the least left directory path under a workspace, else the least left workspace path, else null. The cleanup phase's `phases[].mount_state[]` holds the target's free inodes before and after it in `statfs_before.inodes_free` and `statfs_after.inodes_free`, whose rise equals the entries removed only on a filesystem the run has to itself that counts inodes exactly, such as ext4 or tmpfs.

`r<rank>-verify.json` holds what verifying the rank's agents cost, and a failed verify writes no such file. `window` is the most agents of the rank that verified at once, the rank's agents or its allowed CPUs, whichever are fewer. `agent_verify_ns` lists the time each agent took to replay its steps, and `agent_pss_kib` each agent's proportional set size in KiB after it, read as for `harness`. `coordinator` holds the rank's `verify_ns`, its time from asking its first agent until every agent had answered, and `pss_kib`, its own set size then. With 1 agent per rank the rank replays the agent's steps itself, so `window` is 1 and the agent's set size is the rank's. Verify grows with the steps that ran. In two runs, 64 agents with `duration_s` 5 ran 159,974 and 189,999 steps and spent 6.7 s and 6.3 s in verify, with `window` 64, `coordinator.verify_ns` 6.6 s and 6.2 s, and each agent 5.7 to 6.6 s (measured 2026-11-09, one rank on a tmpfs `--target` on the same shared host).

Each rank of `agent.tools` writes these raw files:

- The steady file has `agent_ops`, the turns each agent ran, and `class_calls`, the calls the rank's agents ran of each class, the mix as it ran, which a stonewall cuts at any point of the plan.
- The steady file has `mix_planned`, each class's percent of the calls of one block of 100 calls of the mix, and `class_cpu`, for each class the count of its calls' children with their user and system CPU time in µs and their voluntary context switches, as wait4(2) returns them at each child's reap. It also has `class_latency`, the `log2-linear-32` histogram of each class's turn latencies, and `class_span_ns`, their sum in ns. Neither enters `phases[].latency`, which holds the turns of the mix.
- The steady file has `agent_think_ns`, the ns each agent spent in think gaps, in agent order, and `think_ns`, the `n`, `p50`, `p99`, and `max` of the planned think gaps before the turns that ran. `agent_think_ns` counts the planned think gap before each turn that falls due before the stonewall, also when that gap wakes at or after the stonewall, and the wait up to the stonewall for a turn that falls due at or after it, but not a late wakeup. At `think_scale` 0 every entry is 0.
- The steady file has `cpu`, with the fields of the steady `cpu` of `agent.session`, which [Agent CPU diagnostics](#agent-cpu-diagnostics) defines. Its `run_delay_ns` counts the agents' children only, as [`run_delay_ns`](#run_delay_ns) says. The read of each child's wait follows the turn's span, beside the child's cleanup, so `wall_ns` holds it and `latency` does not.
- With `harness=home` the steady file also has `turn_part_ns`, which splits the turn time of the rank's agents into parts, each with its `ops` and `ns`: `tools`, the calls with their reaps, `transcript`, the session file's opens, writes, and closes, its ops the records, `hooks`, the hook processes with their reaps, `db`, the commits, and `state`, the state file's reads and rewrites. It also has `hooks`, the hook processes of the rank's agents counted as `phases[].child` counts the calls, with `io` null, and `mounts.home`, the path, filesystem type, and mount options of the harness homes' root. `phases[].child` leaves the hooks out, so its CPU stays the calls'.
- The files of phase `startup`, of each phase `op-<class>`, and of phase `spawn` have `go_miss_ns`, the `n`, `p50`, `p99`, and `max` in ns of how late each agent's wait for a start time ended, `burst_ns`, for each call that had a start time the latest end of its span over the rank's agents minus that start time, and `op_ns`, each agent's call latencies in ns in the order it ran them.
- The cleanup file, `<out>/<run_id>-agent/r<rank>-cleanup.json`, has `cleanup_left`, the `files` and `dirs` left in the rank's agents' workspaces after the phase, and `first`, counted as the `agent.session` cleanup file counts them. Its `cleanup_witness` is the first line of stderr of the first of the rank's removals that exited 1, else null.

## Agent CPU diagnostics

Each rank of `agent.session` keeps a `cpu` doc in every full raw phase file of [Agent side files](#agent-side-files), and the summary's steady cells read the steady one ([summary.md](summary.md#cells)). Each rank of `agent.tools` keeps one with the same fields in its raw steady file only. The CPU allocation that `evidence.known_allocation` reads comes from the doc's quotas alone, so these diagnostics never change it. Every phase's `cpu` doc also holds `limit_writes`, `share_writes`, `procs_writes`, `procs_listed`, and `run_delay_ns`, which the headings below define. The runner reads `/proc/stat` before the phase's start and just after its end, so the two reads stay out of `wall_ns`. The first read comes before the ranks' last exchange ahead of the start, so a read that takes longer on one rank does not spread the ranks' starts. The doc's other keys:

- `busy_pct`, the busy share of the rank's allowed CPUs over the phase, null where `/proc/stat` cannot be read or no tick passed. It also counts the wait for that last exchange, and in a run with a neighbor the victim's lead before its start. Every rank of a node reads the same counters, so the busy share counts the agents, the kernel's NFS client threads, and anything else on those CPUs.
- `cpus`, `os.cpu_count()`, and `allowed_cpus`, the size of the rank's CPU affinity.
- `cgroup_layout`, how the rank's host mounts cgroups, from the filesystem types of the cgroup mounts in `/proc/self/mountinfo`: `v2` for `cgroup2` only, `v1` for `cgroup` only, `hybrid` for both, as on a host with cgroup v2 at `/sys/fs/cgroup/unified` and the v1 controllers beside it, and `none` off Linux and on a Linux kernel without cgroups, which has no `/proc/self/cgroup`. A v1 mount that names no controller, such as `name=systemd`, does not count. It is null on Linux when mountinfo cannot be read or shows no cgroup mount, as in a container without `/sys/fs/cgroup`.
- `quota_cgroup`, the version of the hierarchy whose files gave `cpu_max`, `v1` or `v2`, null when `cpu_max` is null. It is where the quota came from, while `cgroup_layout` is the layout: a `hybrid` host with a stray v1 mount such as `net_cls` still reads its quota from `v2`.
- `cpu_max`, the quota of the rank's cgroup in the hierarchy that holds the cpu controller, which setup reads. On a `v1` or `hybrid` host where a line of `/proc/self/cgroup` lists `cpu` among its controllers, that is the v1 hierarchy, and `cpu_max` comes from `cpu.cfs_quota_us` and `cpu.cfs_period_us` of the rank's directory under the v1 mount of `cpu` whose root holds the path of that line. Otherwise it is the cgroup v2 `cpu.max` of the directory that the `0::` line names under the `cgroup2` mount whose root holds that path. In both, when the host mounts the hierarchy more than once, PRISM reads the mount with the shortest such root, which shows the most ancestors, the first listed on a tie, and null when no mount holds the path. `prism launch --ranks cpu` reads the same quotas.
- `cpu_max.quota_us`, the CPU time in µs that the cgroup may use per period, null when `cpu.max` says `max` or `cpu.cfs_quota_us` says -1, and `cpu_max.period_us`, the period in µs. A cgroup v2 cgroup whose `cgroup.controllers` lacks `cpu` has no `cpu.max` and no quota of its own, so both are null and the nearest ancestor with the controller sets its limit.
- `cpu_max` is null when the rank cannot read its quota, so with `cgroup_layout` other than `none`, null means not read, never no limit. With `cgroup_layout` `none` it is null because there is no quota, and the allowed CPUs alone bound the rank. A rank in the host's cgroup v2 root cgroup, whose `0::` line reads `/`, where the mount point has no `cgroup.type` and no `cpu.max`, has no quota: both fields of `cpu_max` are null and `cpu_max_ancestors` is empty, so the allowed CPUs bound it. A cgroup v1 host can print a `0::` line too, so where `cgroup_layout` is `v1` or `hybrid` and a v1 line lists `cpu`, PRISM reads the v1 hierarchy and not the `0::` line.
- `cpu_max_ancestors`, the `cpu_max` of each ancestor cgroup, parent first, up to and without the root cgroup of the hierarchy, each null when its file cannot be read, because a parent's quota caps its children. Inside a cgroup namespace, as in many containers, the mount point is the container's own cgroup: the list then ends with its `cpu_max` and a null, because the cgroups above it cannot be seen. On cgroup v1 the same holds for a mount point without the `release_agent` file, which only the root cgroup of a hierarchy has (Documentation/admin-guide/cgroup-v1/cgroups.rst), as when a container mounts only its own cgroup. It is absent when the rank found no cgroup directory.
- `cgroup`, the line of `/proc/self/cgroup` that named the rank's cgroup as setup read it: the v1 line that lists `cpu` where the quota came from cgroup v1, else the `0::` line, which inside a cgroup namespace starts at the namespace root, null when the rank has none.
- `cgroup_ns_root`, true when the mount point above the rank's cgroup is a cgroup below the root of its hierarchy, so the cgroups above it are hidden: on cgroup v2 when it holds a `cgroup.type` or `cpu.max` file, which the host's root cgroup lacks, and on cgroup v1 when it lacks `release_agent`. It is false when the mount point is the root cgroup, and null without a cgroup directory.
- `cgroup_root_inode`, the inode number of the cgroup2 mount point when `cgroup_ns_root` is true there, which a site's CPU policy collector matches to the namespace root it reads on the node host. It is absent otherwise and when the mount point cannot be read.
- `cgroup_inode`, the inode number of the rank's cgroup v2 directory, which a collector whose levels go on to the rank's own cgroup matches to the last one. It is absent on cgroup v1, without a cgroup directory, and when the directory cannot be read.
- `limits_held`, true when the rank's reads of its limits beside the runner's two reads of `/proc/stat` around the phase, its cgroup, `cpu_max`, `cpu_max_ancestors`, and CPU affinity, both equal the ones setup read, and false when either differs, so the doc's values did not hold for the whole phase. A false `limits_held` makes the repeat's allocation unknown, with the caveat `cgroup limits changed`. A true one shows agreement at those two instants only, not that no limit changed and reverted in between, which `limit_writes` watches for.
- `throttled_us`, on steady only, the rise of `throttled_usec` in the cgroup's `cpu.stat`, or of `throttled_time` over 1000 on cgroup v1, between reads that the runner takes beside its two reads of `/proc/stat`, null when either read fails, the file has no such line, or the counter fell. The reads stay out of `wall_ns`, and like `busy_pct` the rise also counts the wait for the ranks' last exchange ahead of the start. Each `cpu.stat` or `cpu.stat.local` read takes tens of microseconds (measured). Cgroup v1 has no `cpu.stat.local`, so `throttled_local_us` is null there. A cgroup without the cpu controller had an empty `cpu.stat.local` on one 6.16 kernel (measured 2026-11-06).

Records of older builds lack `cgroup`, `cgroup_ns_root`, `cgroup_layout`, `quota_cgroup`, `cgroup_root_inode`, `cgroup_inode`, `limits_held`, `limit_writes`, `share_writes`, `procs_writes`, `procs_listed`, and `run_delay_ns`, and their `cpu_max_ancestors`, since they read only the rank's own cgroup.

### `throttled_local_us`

`cpu.throttled_local_us` is the throttled time, in µs, that the rank's cgroup gained during the steady phase, summed over the host's CPUs, so it can exceed the phase's wall time. Zero does not prove that no smaller hidden quota exists. It is the rise of `throttled_usec` in the `cpu.stat.local` of the rank's own cgroup between two reads that the runner takes beside its reads of `/proc/stat`, one before its last agreement ahead of the phase's start and one just after the phase's end, both outside the phase window, so the rise also counts the wait for that agreement ([timing-protocol.md](timing-protocol.md), steps 1 and 5). None when either read fails, the file has no `throttled_usec` line, or the counter fell. Older kernels have no `cpu.stat.local` file, so there the value is None and the sweep's level line reads `throttled_local_us not read`. On Linux 6.16 it counts throttling by an ancestor's quota. A rank with no quota of its own, in its own cgroup namespace below a parent cgroup whose `cpu.max` was `50000 100000`, ran a 5.00 s steady phase with `agents_per_rank=4`. Its `throttled_local_us` was 17,518,161, while `throttled_us`, the rise in its own `cpu.stat`, stayed 0 (measured, one run). Other kernel versions are unverified. A workload that uses less CPU than a hidden quota allows gains no throttled time under that quota (inferred), so 0 leaves a hidden allocation unknown.

### `limit_writes`

`cpu.limit_writes` is a count of inotify events, not of writes: the events that the rank's watch of `cpu.max`, `cpu.max.burst`, `cpuset.cpus`, `cpuset.cpus.exclusive`, `cpuset.cpus.partition`, and `cgroup.subtree_control` of its cgroup and of each cgroup above it up to its cgroup2 mount point queued from setup, where the rank arms it before it reads its limits, to the runner's read just after the phase's end. Every phase's raw `cpu` doc holds it, and each count includes the phases before. 0 means the watch saw no write. A count above 0 means at least one write, and says no more about how many: inotify(7) merges an event into the last unread one when the two are the same, so repeated writes to one file between two reads of the queue, with no other event between them, give one event. Three writes of the same value to one `cpu.weight` within one read gave one event on Linux 6.16 (measured). It never changes the allocation. A sweep frontier over ranks whose collector readings stop at their namespace root needs it 0 in every phase of the record, since it covers the cgroups between that root and the rank's own ([remote.md](remote.md#cpu-policy)). On Linux 6.16, in delegated systemd user scopes, the kernel gave an event for each write with or without `O_TRUNC`, of a new value or of the same value, made by a shell, by `systemctl set-property`, by the host while the watch was armed inside a cgroup namespace, and through another cgroup2 mount, and none for `cpuset.cpus.effective` when a parent's `cpuset.cpus` write changed it, for a `cpu.max` that disabling the controller in the parent removed, or for a removed cgroup (measured). Other kernel versions are unverified. It is null off Linux, on cgroup v1, when the rank's cgroup cannot be read, and when inotify cannot watch every such file, as when the user's inotify instances (`fs.inotify.max_user_instances`) or watches (`fs.inotify.max_user_watches`) are used up. It is also null from the first read of the queue that fails, and from the first read whose queue holds any event other than a write to a watched file: a queue overflow (`IN_Q_OVERFLOW`), when more events wait than `fs.inotify.max_queued_events`, after which the kernel drops events, a watch the kernel removed (`IN_IGNORED`), as when a watched file goes, an unmounted file system (`IN_UNMOUNT`), or a descriptor that no watch holds. Writes may then have gone unseen, so the count is not recorded, never 0 and never a share write alone. A file that a level lacks gets no watch, so no such event can count as a write to it.

### `run_delay_ns`

`cpu.run_delay_ns` lists, for each agent of the rank in agent order, the ns that the agent's threads spent runnable and waiting on a run queue during the phase: the rise of the second field of `/proc/<pid>/task/<tid>/schedstat`, summed over the agent's threads (Documentation/scheduler/sched-stats.rst), between two reads that the runner takes beside its reads of `/proc/stat`, one before its last agreement ahead of the phase's start and one just after the phase's end, both outside the phase window ([timing-protocol.md](timing-protocol.md), steps 1 and 5). With `agents_per_rank=1` the agent runs in the rank's process, so the entry also counts the rank's other threads. Every phase's `cpu` doc holds it. Each read keeps the set of thread ids it found and gives nothing when a thread id of the read before it is missing. So an entry is null when a thread that the read before the phase found is gone at the read after it: a thread that ends takes its wait out of the sum, which would then undercount the wait. A thread that ends between two phases makes the next phase's entry null too. An entry is also null when a read failed, as on a kernel without CONFIG_SCHED_INFO, which has no schedstat file, off Linux, or after the agent ended, when the sum fell, and for every agent under `start_method=git_worktree`, whose agents run git commands in child processes that no read of the agent's threads covers. A thread id that the kernel gives to a new thread within one phase, which needs the ids to wrap around, is not seen. Nor is a thread that starts after the read before the phase and ends before the read after it: it is in neither read, so its wait is not counted. `agent.session` starts no thread during a phase, but a library that an agent calls may, and with `agents_per_rank=1` such a thread can be any thread of the rank's process. It is absent in records of older builds. It counts the wait behind other tasks on the agent's CPUs, as a busy loop on each of them showed (measured). It also counts the time a CFS quota throttled the agent: a busy loop for 3 s in a systemd user scope with `CPUQuota=20%`, `cpu.max` `20000 100000`, used 0.600 s of CPU and its wait rose 2.394 s on Linux 6.16 (measured). Other kernel versions are unverified, and `throttled_us` and `throttled_local_us` report throttling. Kernel threads that serve the agents, such as NFS or Lustre client threads, run outside the agents' processes and are not counted. It is a diagnostic, and it never changes an allocation, a confound, or a frontier ([summary.md](summary.md#agent_scaling)).

In `agent.tools` each entry is instead the sum, over the agent's steady tool calls, of each child's own wait: the second field of `/proc/<pid>/schedstat`, read after the child exits and before `run_child` reaps it, while the exited child still holds it. The agent process itself and the threads and processes that a child starts are not counted. The child is `/bin/sh -c` with the call's command, so the entry holds the tool's own wait only where the shell runs the tool in its own process with exec, as bash does for a simple command or the last command of an `&&` list. For a pipeline, or under a `/bin/sh` that forks the tool, the entry holds only the shell's wait. The entry is null with `harness=home`, where each child is reaped inside the turn's span, and when a read fails.

### `share_writes`

`cpu.share_writes` is the count, in the same way as `limit_writes` and from the same watch, of events on `cpu.weight`, `cpu.weight.nice`, and `cpu.idle` of the same cgroups. These files set a cgroup's share of CPU time under contention, not a limit, so a count above 0 only adds the warning `cpu.weight or cpu.idle written during the run` to the phase and leaves the allocation and the frontier as they are. It is null where `limit_writes` is.

### `procs_writes`

`cpu.procs_writes` is the count, in the same way as `limit_writes` and from the same watch, of events on `cgroup.procs` and `cgroup.threads` of the rank's own cgroup. A process or a thread moves into a cgroup through a write to that cgroup's file, so a move of the rank or an agent out and back in gives an event at the move back, and a move out alone gives none (Linux 6.16, measured). Each phase's doc also holds `procs_listed`, true when the rank's own `cgroup.procs` listed the rank's pid and each agent's pid at both of the runner's reads around the phase, false when one was missing, and null where `limit_writes` is. A `procs_writes` above 0 or a `procs_listed` false in any phase of a record gives the confound `allocation unproved: rank moved between cgroups during the run`, since a process in another cgroup ran under limits that no reading and no read of the rank's own chain covers ([remote.md](remote.md#cpu-policy)). It is null where `limit_writes` is.
