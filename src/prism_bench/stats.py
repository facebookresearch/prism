# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Phase statistics: exact nearest-rank percentiles, a mergeable log histogram for
phases too large to pool exactly, fio's latency histogram, the `LatencyHistogram`
that every latency summary keeps with its pooling, quantile, and CDF helpers, and
`reduce_phase`, which turns every rank's `RankPhase` into one `PhaseResult` with the
formulas of docs/metrics.md, its `IntervalSeries` over time included,
`rank_details`, each rank's share of a phase before pooling, `stonewall_loads`,
the rank loads of a stonewall phase, `fio_loads`, those of a fio phase, and
`below` and `above`, which compare a measured ratio with the exact bound of a rule
within `RATIO_SLACK`."""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import reduce
from itertools import accumulate, zip_longest
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from prism_bench.measure import RankPhase, SpanKind

Direction = Literal["read", "write"]
HISTOGRAM_THRESHOLD = 1_000_000
_PERCENTILES = (Fraction(1, 2), Fraction(9, 10), Fraction(99, 100), Fraction(999, 1000))
_SECOND_NS = 10**9
INTERVAL_NS = 100_000_000
"""The width of a phase's intervals, 100 ms, unless the phase is too long for
`MAX_INTERVALS` of them."""
MAX_INTERVALS = 1024
"""The most intervals an `IntervalSeries` holds. A longer phase widens its
intervals to the next multiple of `INTERVAL_NS` that fits."""
CDF_BUCKETS = 64
"""The most steps of a `budget_cdf`."""
RATIO_SLACK = Fraction(1, 10**9)
"""How far, relative to its bound, `below` and `above` read a value as at the
bound."""


def below(value: float | Fraction, bound: Fraction | float) -> bool:
    """Whether `value` lies below `bound` by more than `RATIO_SLACK` of the size of
    `bound`. A rate or ratio in a record is a float rounded from integer counts and
    ns, so a value that those counts put exactly at a bound can land a few ulps past
    it, and this rule reads that value as at the bound. The slack scales with
    `abs(bound)`, so a negative bound, as a criterion on a difference has, keeps
    its side. An infinite value compares as a float does, and NaN lies below and
    above every bound, so no rule reads it as within one. Raises nothing."""
    if math.isnan(value):
        return True
    if math.isinf(value):
        return value < 0
    exact = Fraction(bound)
    return Fraction(value) < exact - abs(exact) * RATIO_SLACK


def above(value: float | Fraction, bound: Fraction | float) -> bool:
    """Whether `value` lies above `bound` by more than `RATIO_SLACK` of the size of
    `bound`, the rule of `below` from the other side. Raises nothing."""
    if math.isnan(value):
        return True
    if math.isinf(value):
        return value > 0
    exact = Fraction(bound)
    return Fraction(value) > exact + abs(exact) * RATIO_SLACK


def choose_method(pooled_n: int) -> Literal["exact", "log_histogram"]:
    """Return `"exact"` for at most `HISTOGRAM_THRESHOLD` pooled samples, else
    `"log_histogram"`."""
    return "exact" if pooled_n <= HISTOGRAM_THRESHOLD else "log_histogram"


def _rank(n: int, p: Fraction) -> int | None:
    """Return the 1-based nearest rank `ceil(p * n)` in integer arithmetic, or None
    when `n` is 0 or too few samples to tell quantile `p < 1` from the maximum."""
    if not 0 < p <= 1:
        raise ValueError(f"percentile must be in (0, 1], got {p}")
    if n == 0 or (p < 1 and n * (p.denominator - p.numerator) < p.denominator):
        return None
    return (p.numerator * n + p.denominator - 1) // p.denominator


def nearest_rank(sorted_ns: Sequence[int], p: Fraction) -> int | None:
    """Return the nearest-rank quantile `p` of `sorted_ns`, which must be sorted.

    Returns None when there are too few samples, so p50 needs 2, p90 10, p99 100,
    p999 1000, and p = 1, the maximum, needs 1. Raises `ValueError` when `p <= 0`
    or `p > 1`.
    """
    k = _rank(len(sorted_ns), p)
    return None if k is None else sorted_ns[k - 1]


def lag_summary(values: Sequence[int]) -> dict[str, int]:
    """Return `n`, the nearest-rank `p50` and `p99`, and `max` of `values`, all ints.
    A percentile with too few values to define it is the max, as in `calibrate`, and
    an empty `values` gives zeros."""
    ordered = sorted(values)
    top = ordered[-1] if ordered else 0
    p50, p99 = (nearest_rank(ordered, Fraction(p, 100)) for p in (50, 99))
    return {
        "n": len(ordered),
        "p50": top if p50 is None else p50,
        "p99": top if p99 is None else p99,
        "max": top,
    }


HistogramScheme = Literal["log2-linear-32"]
"""The bucket scheme of a `LatencyHistogram`, as `bucket_bounds` defines it."""
_LOG_BITS = 7
SCHEME_BITS = 5


def bucket_of(v: int, bits: int) -> int:
    """Return the bucket index of `v` under `bits` mantissa bits, which equals `v`
    below `2 << bits` and orders buckets by value. Raises nothing."""
    # Bucket (e, m), with e = v.bit_length() - 1 and m = v >> (e - bits), keeps the
    # leading bit and the `bits` bits below it, so it is exact below 2 << bits. The
    # index ((e - bits) << bits) + m orders buckets by value and equals v below
    # 2 << bits.
    if v < 2 << bits:
        return v
    shift = v.bit_length() - bits - 1
    return (shift << bits) + (v >> shift)


def _bounds(bucket: int, bits: int) -> tuple[int, int]:
    if bucket < 2 << bits:
        return bucket, bucket
    shift = (bucket >> bits) - 1
    m = bucket - (shift << bits)
    return m << shift, ((m + 1) << shift) - 1


def _kth(counts: Mapping[int, int], k: int) -> int:
    """Return the key of `counts` whose cumulative count, in key order, first reaches
    `k`, which must be from 1 to the total count."""
    keys = sorted(counts)
    seen = list(accumulate(counts[key] for key in keys))
    return keys[bisect_left(seen, k)]


class LogHistogram:
    """Counts of non-negative integers in buckets at most 1/128 wide relative to
    their values, exact below 128, with exact `count`, `min`, `max`, and `sum`.

    `min` and `max` are None while `count` is 0.
    """

    def __init__(self) -> None:
        self.count = 0
        self.sum = 0
        self.min: int | None = None
        self.max: int | None = None
        self._buckets: dict[int, int] = {}

    def add(self, v: int) -> None:
        """Count one value. Raises `ValueError` when `v` is negative."""
        if v < 0:
            raise ValueError(f"histogram values must be non-negative, got {v}")
        b = bucket_of(v, _LOG_BITS)
        self._buckets[b] = self._buckets.get(b, 0) + 1
        self.count += 1
        self.sum += v
        self.min = v if self.min is None else min(self.min, v)
        self.max = v if self.max is None else max(self.max, v)

    def merge(self, other: LogHistogram) -> LogHistogram:
        """Return a new histogram holding both inputs' values. Neither input changes."""
        merged = LogHistogram()
        merged._buckets = dict(self._buckets)
        for b, c in other._buckets.items():
            merged._buckets[b] = merged._buckets.get(b, 0) + c
        merged.count = self.count + other.count
        merged.sum = self.sum + other.sum
        merged.min = min(
            (v for v in (self.min, other.min) if v is not None), default=None
        )
        merged.max = max(
            (v for v in (self.max, other.max) if v is not None), default=None
        )
        return merged

    def percentile(self, p: Fraction) -> int | None:
        """Return the largest integer in the bucket holding the nearest rank of `p`.

        The result is at least the exact `nearest_rank` value and at most 1/128 above
        it. Returns None and raises `ValueError` under the same rules as
        `nearest_rank`.
        """
        return _log_quantile(self._buckets, p)


def _log_quantile(buckets: Mapping[int, int], p: Fraction) -> int | None:
    """Return `LogHistogram.percentile` of the latencies that `buckets` counts per
    `LogHistogram` bucket."""
    k = _rank(sum(buckets.values()), p)
    return None if k is None else _bounds(_kth(buckets, k), _LOG_BITS)[1]


@dataclass(frozen=True)
class FoldedOps:
    """One rank's op latencies and ends in a phase of more than
    `HISTOGRAM_THRESHOLD` pooled samples, folded on the phase's intervals of
    `width_ns`, so their size is set by the intervals and buckets, not the ops.
    `cells` holds, flat, one `(interval, bucket, count)` triple per `LogHistogram`
    bucket that holds the latency of an op that ended in that interval, and
    `seconds[k]` counts the ops that ended in second k, each op placed as
    `IntervalSeries` places it. `sum_ns`, `min_ns`, and `max_ns` are those of every
    latency, the extremes None without ops."""

    width_ns: int
    cells: array[int]
    seconds: tuple[int, ...]
    sum_ns: int
    min_ns: int | None
    max_ns: int | None

    def histogram(self) -> LogHistogram:
        """Return the `LogHistogram` of every latency."""
        h = LogHistogram()
        c = self.cells
        for i in range(0, len(c), 3):
            h._buckets[c[i + 1]] = h._buckets.get(c[i + 1], 0) + c[i + 2]
        h.count = sum(h._buckets.values())
        h.sum, h.min, h.max = self.sum_ns, self.min_ns, self.max_ns
        return h


def fold_ops(latencies: Sequence[int], ends: Sequence[int], wall_ns: int) -> FoldedOps:
    """Fold the op `latencies` and `ends` of one rank, in the same order, on the
    intervals of a phase of `wall_ns`. Raises `ValueError` when a latency is
    negative."""
    if latencies and min(latencies) < 0:
        raise ValueError(f"histogram values must be non-negative, got {min(latencies)}")
    width = _interval_grid(wall_ns)[0]
    cells: Counter[tuple[int, int]] = Counter()
    seconds: Counter[int] = Counter()
    for end, v in zip(ends, latencies):
        at = max(end - 1, 0)
        cells[at // width, bucket_of(v, _LOG_BITS)] += 1
        seconds[at // _SECOND_NS] += 1
    return FoldedOps(
        width_ns=width,
        cells=array("q", (x for (i, b), n in sorted(cells.items()) for x in (i, b, n))),
        seconds=tuple(seconds[k] for k in range(max(seconds, default=-1) + 1)),
        sum_ns=sum(latencies),
        min_ns=min(latencies, default=None),
        max_ns=max(latencies, default=None),
    )


# fio 3.27 stat.h has 29 groups of 64 bins (FIO_IO_U_PLAT_GROUP_NR and
# FIO_IO_U_PLAT_BITS). stat.c counts every latency at or above the edge in index
# 1855 and reports the key, the midpoint of its nominal width.
FIO_TOP_BIN_KEY_NS = 17_112_760_320
FIO_TOP_BIN_EDGE_NS = 17_045_651_456


@dataclass(frozen=True)
class FioHistogram:
    """fio's completion latency histogram of one direction of one job, or a merge of
    several, in ns.

    `bins` maps each fio bin value to its count. `min_ns` and `max_ns` are the exact
    extremes and `total_ns` is the sum of every latency, from fio's `mean * N`. Each
    power of two splits into 64 bins, so below the open top bin a bin value is
    within 1/64 of the latencies it counts. The top bin counts every latency at
    or above `FIO_TOP_BIN_EDGE_NS`. Its key is the nominal midpoint.
    """

    bins: dict[int, int]
    min_ns: int
    max_ns: int
    total_ns: float

    @property
    def count(self) -> int:
        return sum(self.bins.values())

    def merge(self, other: FioHistogram) -> FioHistogram:
        """Return a new histogram holding both inputs' latencies. Neither changes."""
        bins = dict(self.bins)
        for v, c in other.bins.items():
            bins[v] = bins.get(v, 0) + c
        return FioHistogram(
            bins,
            min(self.min_ns, other.min_ns),
            max(self.max_ns, other.max_ns),
            self.total_ns + other.total_ns,
        )

    def percentile(self, p: Fraction) -> int | None:
        """Return the smallest bin value whose cumulative count reaches the nearest
        rank of `p`. Returns None and raises `ValueError` under the same rules as
        `nearest_rank`."""
        k = _rank(self.count, p)
        return None if k is None else _kth(self.bins, k)


def bucket_bounds(bucket: int) -> tuple[int, int]:
    """Return the smallest and largest latency, in ns, that bucket `bucket` of the
    `log2-linear-32` scheme holds. Each latency below 64 ns is its own bucket. From
    64 ns up, each power of two splits into 32 equal buckets, so a bucket spans less
    than 1/32 of its smallest latency. Raises nothing for a bucket index that a
    `LatencyHistogram` holds."""
    return _bounds(bucket, SCHEME_BITS)


def open_floor(open_from_ns: int | None) -> int | None:
    """Return the floor of the histogram bucket containing `open_from_ns`, or
    None when no bucket is open. Raises nothing."""
    if open_from_ns is None:
        return None
    return bucket_bounds(bucket_of(open_from_ns, SCHEME_BITS))[0]


def percentile_bounds(
    value: int,
    method: Literal["exact", "log_histogram", "fio_histogram"],
    min_ns: int,
    max_ns: int,
    open_from_ns: int | None,
) -> tuple[int, int]:
    """Return the smallest and largest latency, in ns, that the exact percentile
    can be when a latency summary of `method` records it as `value`, with exact
    extremes `min_ns` and `max_ns` and fio's open top bin edge `open_from_ns`.
    Raises nothing."""
    if method == "exact":
        return value, value
    if method == "log_histogram":
        lo, hi = _bounds(bucket_of(value, _LOG_BITS), _LOG_BITS)
    elif open_from_ns is not None and value >= open_from_ns:
        lo, hi = value, max_ns
    elif value < 128:
        lo = hi = value
    else:
        # fio 3.27 stat.c plat_val_to_idx keeps up to 7 leading bits (stat.h).
        # plat_idx_to_val reports the bin midpoint as the json+ key.
        e = value.bit_length() - 7
        lo = (value >> e) << e
        hi = lo + (1 << e) - 1
    if lo < min_ns <= hi:
        lo = min_ns
    if lo <= max_ns < hi:
        hi = max_ns
    return lo, hi


@dataclass(frozen=True)
class LatencyHistogram:
    """Op latencies counted per bucket of `scheme`. `counts` maps each bucket index
    that holds a latency to its count, in bucket order, and `bucket_bounds` gives the
    latencies each bucket holds. Histograms of one scheme pool by summing counts, as
    `pool_histograms` does."""

    scheme: HistogramScheme
    counts: dict[int, int]


def pool_histograms(counts: Iterable[Mapping[int, int]]) -> dict[int, int]:
    """Return the `log2-linear-32` bucket counts of every histogram in `counts`
    pooled, in bucket order, which equal the counts of the pooled latencies. Raises
    nothing."""
    pooled: dict[int, int] = {}
    for c in counts:
        for b, n in c.items():
            pooled[b] = pooled.get(b, 0) + n
    return dict(sorted(pooled.items()))


def histogram_quantile(
    counts: Mapping[int, int], p: Fraction
) -> tuple[int, int] | None:
    """Return `bucket_bounds` of the bucket that holds the nearest rank of `p` among
    the latencies that `counts` counts per `log2-linear-32` bucket. The exact
    nearest-rank latency lies within the two bounds, which differ by less than 1/32
    of the lower one. Returns None and raises `ValueError` under the same rules as
    `nearest_rank`."""
    k = _rank(sum(counts.values()), p)
    return None if k is None else bucket_bounds(_kth(counts, k))


def censored_quantiles(
    counts: Mapping[int, int], total: int, ranks: Mapping[str, Fraction]
) -> tuple[dict[str, int | None], list[str]]:
    """Return the value of each named quantile of `ranks` among `total` samples,
    of which `counts` counts the seen ones per `log2-linear-32` bucket and the
    rest saw nothing and rank after them, and the names whose rank falls among
    those unseen samples. Each value is the largest ns of the bucket that holds
    its nearest rank, and None when the rank is censored or too few samples give
    it, which `nearest_rank` decides. Raises nothing."""
    seen = sum(counts.values())
    values: dict[str, int | None] = {}
    censored: list[str] = []
    for name, p in ranks.items():
        k = _rank(total, p)
        values[name] = None
        if k is not None and k > seen:
            censored.append(name)
        elif k is not None:
            values[name] = bucket_bounds(_kth(counts, k))[1]
    return values, censored


def budget_cdf(
    counts: Mapping[int, int],
    buckets: int = CDF_BUCKETS,
    *,
    open_floor: int | None = None,
) -> list[tuple[int, int]]:
    """Return the CDF of `log2-linear-32` histogram `counts`, `[top, count up to
    it]` pairs, in at most `buckets` steps, empty for no ops. A step ends at the
    first bucket whose count up to it reaches each line of a grid of fractions F
    of the ops: three quarters of the lines split 0 to 99% evenly, the other
    quarter t sits at 1 - F = 1/round(100 * 10^(2j/t)) for j = 1 to t - 1, even
    in log10(1 - F) with 99.9% on it, and the last line is 100%, so the 99 to
    100% tail inset keeps its shape. Every step sits at a bucket's exact top, a
    quantile on the grid reads the bucket that holds its nearest rank, and the
    last step is the last bucket's top and the total. When the last bucket
    starts at `open_floor`, it gets its own step after the last closed bucket.
    The grid uses only the closed ops in that case.
    Raises nothing."""
    items = sorted((b, n) for b, n in counts.items() if n)
    total = sum(n for _, n in items)
    open_step = None
    if (
        open_floor is not None
        and items
        and bucket_bounds(items[-1][0])[0] == open_floor
    ):
        bucket, n = items.pop()
        open_step = (bucket_bounds(bucket)[1], total)
        total -= n
        buckets -= 1
    tail = buckets // 4
    body = buckets - tail
    grid = [Fraction(99 * k, 100 * body) for k in range(1, body + 1)]
    grid += [1 - Fraction(1, round(100 * 10 ** (2 * j / tail))) for j in range(1, tail)]
    ranks = [-(-q.numerator * total // q.denominator) for q in [*grid, Fraction(1)]]
    out: list[tuple[int, int]] = []
    seen = 0
    i = 0
    for bucket, n in items:
        seen += n
        if seen >= ranks[i]:
            out.append((bucket_bounds(bucket)[1], seen))
            while i < len(ranks) - 1 and ranks[i] <= seen:
                i += 1
    if open_step is not None:
        out.append(open_step)
    return out


def latency_histogram(sorted_ns: Sequence[int]) -> LatencyHistogram:
    """Return the `log2-linear-32` histogram of `sorted_ns`, which must be sorted,
    counted in one bisect per bucket. Raises nothing."""
    counts: dict[int, int] = {}
    i = 0
    while i < len(sorted_ns):
        b = bucket_of(sorted_ns[i], SCHEME_BITS)
        j = bisect_right(sorted_ns, bucket_bounds(b)[1], i)
        counts[b] = j - i
        i = j
    return LatencyHistogram("log2-linear-32", counts)


def _rebucketed(values: Mapping[int, int]) -> LatencyHistogram:
    """Return the histogram of `values`, which maps each latency to its count."""
    return LatencyHistogram(
        "log2-linear-32",
        pool_histograms({bucket_of(v, SCHEME_BITS): n} for v, n in values.items()),
    )


@dataclass(frozen=True)
class DirectionShare:
    """One rank's bytes, ops, and latencies in one IO direction of a phase that fio
    timed."""

    bytes: int
    ops: int
    latencies: FioHistogram


@dataclass(frozen=True)
class LatencySummary:
    """Pooled op latencies of one phase, in ns.

    `min_ns`, `max_ns`, and `mean_ns` are exact in every method and None when `n` is
    0. A percentile is None when `n` is too small to define it, as in `nearest_rank`.
    Each percentile is within `relative_error` of the exact one when
    `open_from_ns` is None or the percentile is below it. `open_from_ns` is fio's
    top bin edge when it counted a sample there and None otherwise. Percentiles
    in that bin report the edge as a lower bound.
    `histogram` counts the same `n` latencies per `log2-linear-32` bucket, with fio
    samples placed by their bin keys.
    """

    n: int
    min_ns: int | None
    max_ns: int | None
    mean_ns: float | None
    p50_ns: int | None
    p90_ns: int | None
    p99_ns: int | None
    p999_ns: int | None
    method: Literal["exact", "log_histogram", "fio_histogram"]
    relative_error: float
    histogram: LatencyHistogram
    open_from_ns: int | None = None


@dataclass(frozen=True)
class DirectionResult:
    """One IO direction of a phase that fio timed, reduced over every rank like the
    whole phase, over the phase's `wall_ns`. docs/metrics.md defines each field."""

    bytes: int
    ops: int
    throughput_bps: float
    ops_per_s: float
    latency: LatencySummary


@dataclass(frozen=True)
class IntervalSeries:
    """One phase over time, in intervals of `width_ns` counted from each rank's
    `t0_ns`, the last one ending at `wall_ns`. `ops[k]` counts the ops that ended
    after `k * width_ns` and by `(k + 1) * width_ns`, and interval 0 also holds an
    op that ended at `t0_ns`, so an op counts where its last bytes do.
    `latency_p50_ns[k]` and `latency_p99_ns[k]` are the nearest-rank latencies of
    those ops, None under the sample floors of `nearest_rank`, or by the rule of
    `LogHistogram.percentile` when the phase's latency summary is a log histogram
    of its ranks' `FoldedOps`. `errors[name][k]`
    counts the ops whose `OSError` of errno `name` was raised in interval k, by the
    same rule. `bytes[k]` holds the bytes of the ops in flight in interval k, each
    op's bytes split over its span in proportion to the overlap. docs/metrics.md
    defines each field."""

    width_ns: int
    ops: tuple[int, ...]
    bytes: tuple[int, ...]
    errors: dict[str, tuple[int, ...]]
    latency_p50_ns: tuple[int | None, ...]
    latency_p99_ns: tuple[int | None, ...]


@dataclass(frozen=True)
class PhaseResult:
    """One phase reduced over every rank. docs/metrics.md defines each field."""

    name: str
    kind: SpanKind
    world_size: int
    wall_ns: int
    skew_bound_ns: int
    bytes: int
    logical_bytes: int | None
    ops: int
    throughput_bps: float
    throughput_bps_lower: float
    ops_per_s: float
    straggler_ratio: float
    timing_quality: Literal["good", "degraded"]
    latency: LatencySummary
    concurrency_ratio: float
    onset_latency: LatencySummary
    herd_ratio: float | None
    first_op_offset_max_ns: int | None
    bytes_per_s: tuple[int, ...]
    throughput_peak_1s_bps: float | None
    throughput_steady_bps: float | None
    ops_steady_per_s: float | None
    directions: dict[Direction, DirectionResult] | None
    intervals: IntervalSeries | None
    throughput_steady_gap: SteadyBytesGap | None = None


def _exact_summary(samples: list[int]) -> LatencySummary:
    """Summarize `samples`, which this sorts in place."""
    samples.sort()
    n = len(samples)
    p50, p90, p99, p999 = (nearest_rank(samples, p) for p in _PERCENTILES)
    return LatencySummary(
        n=n,
        min_ns=samples[0] if n else None,
        max_ns=samples[-1] if n else None,
        mean_ns=sum(samples) / n if n else None,
        p50_ns=p50,
        p90_ns=p90,
        p99_ns=p99,
        p999_ns=p999,
        method="exact",
        relative_error=0.0,
        histogram=latency_histogram(samples),
    )


def _histogram_summary(h: LogHistogram) -> LatencySummary:
    p50, p90, p99, p999 = (h.percentile(p) for p in _PERCENTILES)
    return LatencySummary(
        n=h.count,
        min_ns=h.min,
        max_ns=h.max,
        mean_ns=h.sum / h.count if h.count else None,
        p50_ns=p50,
        p90_ns=p90,
        p99_ns=p99,
        p999_ns=p999,
        method="log_histogram",
        relative_error=1 / 128,
        # A `LogHistogram` bucket splits a power of two 128 ways, so it lies inside
        # one of the 32 buckets that `log2-linear-32` splits it into.
        histogram=_rebucketed(
            {_bounds(b, _LOG_BITS)[0]: n for b, n in h._buckets.items()}
        ),
    )


def _fio_summary(h: FioHistogram) -> LatencySummary:
    """Return fio percentiles, reporting the top bin's edge as a lower bound."""
    p50, p90, p99, p999 = (
        FIO_TOP_BIN_EDGE_NS if key == FIO_TOP_BIN_KEY_NS else key
        for key in map(h.percentile, _PERCENTILES)
    )
    return LatencySummary(
        n=h.count,
        min_ns=h.min_ns,
        max_ns=h.max_ns,
        mean_ns=h.total_ns / h.count,
        p50_ns=p50,
        p90_ns=p90,
        p99_ns=p99,
        p999_ns=p999,
        method="fio_histogram",
        relative_error=1 / 64,
        histogram=_rebucketed(h.bins),
        open_from_ns=FIO_TOP_BIN_EDGE_NS if h.bins.get(FIO_TOP_BIN_KEY_NS) else None,
    )


def _pooled_latency(
    latencies: list[array[int] | LogHistogram | FioHistogram],
) -> LatencySummary:
    """Pool every rank's latencies, all of one type."""
    fio = [h for h in latencies if isinstance(h, FioHistogram)]
    if fio:
        return _fio_summary(reduce(FioHistogram.merge, fio))
    hists = [h for h in latencies if isinstance(h, LogHistogram)]
    if hists:
        return _histogram_summary(reduce(LogHistogram.merge, hists))
    pooled = array("q")
    for a in latencies:
        if isinstance(a, array):
            pooled.extend(a)
    if choose_method(len(pooled)) == "exact":
        return _exact_summary(pooled.tolist())
    folded = LogHistogram()
    for v in pooled:
        folded.add(v)
    return _histogram_summary(folded)


def sorted_lower_median(sorted_values: Sequence[int]) -> int:
    """Return the lower median of `sorted_values`, which must be sorted and not
    empty. Raises `IndexError` when it is empty."""
    return sorted_values[(len(sorted_values) - 1) // 2]


def stonewall_loads(ops: Sequence[int]) -> list[float]:
    """Return each rank's load in a stonewall phase whose ranks made `ops` ops, in
    order, higher meaning slower: the lower median count of the working ranks over
    the rank's own. A rank with no ops is idle and gets 1.0. A paced `metadata.list`
    rank whose sleep to its first scan wakes at or after the stonewall, and an
    `agent.session` rank whose agents all wake from their first pause at or after
    it, end with 0 ops and get 1.0 too, though each was late rather than out of
    work. So does a `coord.claim` rank that won no race, whose lost renames are not
    ops, though it lost every race rather than running out of work. The largest is
    the phase's `straggler_ratio` when a rank worked to the stonewall
    (docs/metrics.md, `stonewall_ns`). Raises nothing for a non-empty `ops`."""
    typical = sorted_lower_median(sorted(n for n in ops if n) or [1])
    return [typical / n if n else 1.0 for n in ops]


def fio_loads(ranks: Sequence[tuple[int, int, int]]) -> list[float]:
    """Return each rank's load in a fio phase from its `(duration_ns, bytes, ops)`
    in `ranks`, in order, higher meaning slower: the typical rate over the rank's
    own, each rate being bytes over duration. The typical rate is the lower median
    of the working ranks' rates taken from the fastest, so with equal bytes on
    every rank, as in a section of fixed size, the load equals the rank's duration
    over the lower median duration, as `fixed_work_loads` gives it. A
    `time_based` section runs each rank for its runtime however slow it is, and
    then for the drain of its queued IO, so there the bytes and the drain both
    set the load. A rank with no ops or no bytes is idle and
    gets 1.0. The largest is the phase's `straggler_ratio` (docs/metrics.md, fio
    phases). Raises nothing for durations above 0."""
    rates = sorted((Fraction(b, d) for d, b, n in ranks if n and b), reverse=True) or [
        Fraction(1)
    ]
    typical = rates[(len(rates) - 1) // 2]
    return [float(typical / Fraction(b, d)) if n and b else 1.0 for d, b, n in ranks]


def fixed_work_loads(ranks: Sequence[tuple[int, int]]) -> list[float]:
    """Return each rank's load in a fixed-work phase from its `(duration_ns, ops)`
    in `ranks`, in order, higher meaning slower: its duration over the lower median
    duration of the working ranks. A rank with no ops is idle and gets 1.0, as each
    non-writer of `checkpoint.torch_save` under `writer=rank0` does, since its
    window holds no measured work. In a phase without a stonewall, and in a
    stonewall phase whose every rank ran out of work before the stonewall, the
    largest is the phase's `straggler_ratio` (docs/metrics.md). Raises nothing."""
    typical = sorted_lower_median(sorted(d for d, n in ranks if n) or [1])
    return [d / typical if n else 1.0 for d, n in ranks]


def _directions(
    shares: list[Mapping[Direction, DirectionShare] | None], wall_ns: int
) -> dict[Direction, DirectionResult] | None:
    """Sum each direction over the ranks that moved data in it, or None when no rank
    split its phase by direction."""
    if all(s is None for s in shares):
        return None
    reduced: dict[Direction, DirectionResult] = {}
    for d in get_args(Direction):
        mine = [s[d] for s in shares if s is not None and d in s]
        if not mine:
            continue
        nbytes = sum(m.bytes for m in mine)
        ops = sum(m.ops for m in mine)
        merged = reduce(FioHistogram.merge, (m.latencies for m in mine))
        reduced[d] = DirectionResult(
            bytes=nbytes,
            ops=ops,
            throughput_bps=nbytes * 10**9 / wall_ns,
            ops_per_s=ops * 10**9 / wall_ns,
            latency=_fio_summary(merged),
        )
    return reduced


def _require_one_phase(ranks: Sequence[RankPhase]) -> None:
    """Raise `ValueError` unless `ranks` is one phase's ranks, as `reduce_phase` says."""
    if not ranks:
        raise ValueError("reduce_phase needs at least one rank")
    first = ranks[0]
    if any(r.name != first.name or r.kind != first.kind for r in ranks):
        raise ValueError(f"phase {first.name!r} mixes ranks of different phases")
    if len({r.rank for r in ranks}) != len(ranks):
        raise ValueError(f"phase {first.name!r} has a duplicate rank")
    if len({type(r.latencies_ns) for r in ranks}) > 1:
        raise ValueError(f"phase {first.name!r} mixes sample arrays and histograms")
    if empty := [r.rank for r in ranks if r.t1_ns <= r.t0_ns]:
        raise ValueError(f"phase {first.name!r} ranks {empty} have t1_ns <= t0_ns")


SteadyBytesGap = Literal[
    "the skew bound is over 10 ms",
    "a fio job clone has no placed start",
    "a rank's start is known only to over 10 ms",
    "the section's runtime is under 2 s",
    "the phase is under 2 s",
    "fio logged too few seconds",
]
"""Each reason a phase has no `throughput_steady_bps`, in the order `reduce_phase`
tests them. The first holds for a phase that PRISM timed, and for a fio phase
reduced without its ranks' t0s on rank 0's clock, the second and third for a fio
phase."""


def _bytes_per_s(
    ranks: Sequence[RankPhase],
    skew_bound_ns: int,
    wall_ns: int,
    t0s_ns: Sequence[tuple[int, int]] | None,
) -> tuple[list[int], SteadyBytesGap | None]:
    """Sum every rank's bytes moved in each second of the phase, or return no
    seconds and the reason when they cannot be summed."""
    sums = [sum(s) for s in zip_longest(*(r.bytes_per_s for r in ranks), fillvalue=0)]
    fio = isinstance(ranks[0].latencies_ns, FioHistogram)
    # A fio phase knows only the seconds fio logged, so its buckets stop where the
    # log does, and a rank that moved bytes with no seconds leaves every second
    # unknown.
    if fio and any(r.bytes and not r.bytes_per_s for r in ranks):
        return [], "a fio job clone has no placed start"
    if not fio or t0s_ns is None:
        # Bucket k of every rank counts from that rank's t0, or from its first IO
        # in a fio phase, and those line up to within the skew bound.
        if 100 * skew_bound_ns > _SECOND_NS:
            return [], "the skew bound is over 10 ms"
        if fio:
            return sums, None
        # A second without an op moved nothing.
        return sums + [0] * (wall_ns // _SECOND_NS - len(sums)), None
    # Each fio rank counts its seconds from its own first IO, which began between
    # start_lag_min_ns and start_lag_ns after its t0, which rank 0's clock read
    # between the ends of t0s_ns. So its seconds go on rank 0's clock from the
    # lower end of that interval, which is off by at most the interval's width. A
    # rank without seconds moved nothing and has none to place.
    logged = [(r, t0) for r, t0 in zip(ranks, t0s_ns) if r.bytes_per_s]
    starts: list[tuple[int, int]] = []
    for r, (lo, hi) in logged:
        lag_hi = r.start_lag_ns or 0
        lag_lo = lag_hi if r.start_lag_min_ns is None else r.start_lag_min_ns
        starts.append((lo + lag_lo, hi + lag_hi))
    if any(100 * (hi - lo) > _SECOND_NS for lo, hi in starts):
        return [], "a rank's start is known only to over 10 ms"
    first = min((lo for lo, _ in starts), default=0)
    shifts = [divmod(lo - first, _SECOND_NS) for lo, _ in starts]
    placed = [0] * max(
        (
            whole + len(r.bytes_per_s) + (part > 0)
            for (r, _), (whole, part) in zip(logged, shifts)
        ),
        default=0,
    )
    for (r, _), (whole, part) in zip(logged, shifts):
        # Second k of the rank covers part of two seconds of the phase, and each
        # gets its share of the bytes in proportion to the overlap.
        for k, nbytes in enumerate(r.bytes_per_s, whole):
            later = nbytes * part // _SECOND_NS
            placed[k] += nbytes - later
            if later:
                placed[k + 1] += later
    return placed, None


def _second_rates(
    buckets: list[int], window_ns: int
) -> tuple[float | None, float | None]:
    """Return the peak over full seconds and the steady rate after the first tenth
    of `window_ns`, as docs/metrics.md defines them."""
    full = buckets[: window_ns // _SECOND_NS]
    # Skip the first tenth of the window, ceil(window_ns / 10 s) seconds, so an early
    # burst never sets the steady rate (docs/metrics.md).
    steady = sorted(full[-(-window_ns // (10 * _SECOND_NS)) :])
    return (
        float(max(full)) if full else None,
        float(sorted_lower_median(steady)) if steady else None,
    )


def median_op_ns(p50_ns: int | None, max_ns: int | None) -> int | None:
    """Return the median op of a phase whose op latencies have p50 `p50_ns` and max
    `max_ns`. That is the p50, or the max below 2 ops, where the p50 is None and the
    max is the one op. None for a phase without ops. Raises nothing."""
    return max_ns if p50_ns is None else p50_ns


SteadyGap = Literal[
    "the skew bound is over 10 ms",
    "not recorded",
    "the median op takes over 1 s",
    "the phase is under 2 s",
]
"""Each reason a phase has no `ops_steady_per_s`, in the order `steady_gap` tests
them."""


def steady_gap(
    skew_bound_ns: int,
    has_series: bool,
    p50_ns: int | None,
    max_ns: int | None,
    wall_ns: int,
) -> SteadyGap | None:
    """Return why a phase of skew bound `skew_bound_ns`, op latency p50 `p50_ns` and
    max `max_ns`, and wall `wall_ns` has no steady op rate, or None when it has one.
    `has_series` says whether it has an `IntervalSeries`. The ranks' seconds need
    not line up under a skew bound over 1 percent of a second. An op counts only in
    the second it ends in, so most seconds of a phase whose median op, by
    `median_op_ns`, takes over a second hold none. A phase under 2 s has no full
    second after its first tenth. Raises nothing."""
    median = median_op_ns(p50_ns, max_ns)
    if 100 * skew_bound_ns > _SECOND_NS:
        return "the skew bound is over 10 ms"
    if not has_series:
        return "not recorded"
    if median is not None and median > _SECOND_NS:
        return "the median op takes over 1 s"
    if wall_ns < 2 * _SECOND_NS:
        return "the phase is under 2 s"
    return None


def _ops_steady(ranks: Sequence[RankPhase], wall_ns: int) -> float | None:
    """Return the steady rate of every rank's ops per full second. An op counts in
    a second by the rule that places it in an `IntervalSeries` interval, so second
    k holds the ops of 100 ms intervals 10k to 10k + 9 at any series width."""
    seconds: Counter[int] = Counter()
    for r in ranks:
        if r.folded is not None:
            seconds.update(dict(enumerate(r.folded.seconds)))
        else:
            seconds.update(max(end - 1, 0) // _SECOND_NS for end in r.op_ends_ns or ())
    return _second_rates([seconds[k] for k in range(wall_ns // _SECOND_NS)], wall_ns)[1]


def _interval_grid(wall_ns: int) -> tuple[int, int]:
    """Return the interval width of a phase of `wall_ns` and its interval count."""
    fine = -(-wall_ns // INTERVAL_NS)
    width = INTERVAL_NS * -(-fine // MAX_INTERVALS)
    return width, -(-wall_ns // width)


def _intervals(ranks: Sequence[RankPhase], width: int, n: int) -> IntervalSeries | None:
    """Return the `IntervalSeries` of `ranks` in `n` intervals of `width`, or None
    when a rank has no op ends, as when an external tool timed its phase. Ranks that
    sent `FoldedOps` give each interval the quantiles of its `LogHistogram`
    buckets. Raises `ValueError` when one folded its ops on intervals of another
    width."""
    step = width // INTERVAL_NS
    latencies = [array("q") for _ in range(n)]
    cells: list[dict[int, int]] = [{} for _ in range(n)]
    nbytes = [0] * n
    errors: dict[str, list[int]] = {}
    for r in ranks:
        if r.folded is not None:
            if r.folded.width_ns != width:
                raise ValueError(
                    f"rank {r.rank} folded its ops on intervals of "
                    f"{r.folded.width_ns} ns, not {width} ns"
                )
            c = r.folded.cells
            for i in range(0, len(c), 3):
                cell = cells[c[i]]
                cell[c[i + 1]] = cell.get(c[i + 1], 0) + c[i + 2]
        elif r.op_ends_ns is None or not isinstance(r.latencies_ns, array):
            return None
        else:
            for end, latency in zip(r.op_ends_ns, r.latencies_ns):
                latencies[max(end - 1, 0) // width].append(latency)
        for i, b in enumerate(r.bytes_per_interval):
            # An empty span that ends at wall_ns credits the bucket just past it.
            nbytes[min(i // step, n - 1)] += b
        for end, name in r.errors:
            errors.setdefault(name, [0] * n)[max(end - 1, 0) // width] += 1
    if ranks[0].folded is not None:
        ops = tuple(sum(c.values()) for c in cells)
        p50 = tuple(_log_quantile(c, Fraction(1, 2)) for c in cells)
        p99 = tuple(_log_quantile(c, Fraction(99, 100)) for c in cells)
    else:
        ranked = [sorted(lat) for lat in latencies]
        ops = tuple(map(len, latencies))
        p50 = tuple(nearest_rank(s, Fraction(1, 2)) for s in ranked)
        p99 = tuple(nearest_rank(s, Fraction(99, 100)) for s in ranked)
    return IntervalSeries(
        width_ns=width,
        ops=ops,
        bytes=tuple(nbytes),
        errors={name: tuple(c) for name, c in sorted(errors.items())},
        latency_p50_ns=p50,
        latency_p99_ns=p99,
    )


def _folded(ranks: Sequence[RankPhase], wall_ns: int) -> Sequence[RankPhase]:
    """Return `ranks`, with each rank's samples and op ends as `FoldedOps` on the
    intervals of a phase of `wall_ns` when they pool to more than
    `HISTOGRAM_THRESHOLD` samples, as the runner folds them on each rank before rank
    0 gathers them."""
    timed = [
        (r, r.latencies_ns, r.op_ends_ns)
        for r in ranks
        if isinstance(r.latencies_ns, array) and r.op_ends_ns is not None
    ]
    pooled = sum(len(latencies) for _, latencies, _ in timed)
    if len(timed) < len(ranks) or choose_method(pooled) == "exact":
        return ranks
    folded = []
    for r, latencies, ends in timed:
        f = fold_ops(latencies, ends, wall_ns)
        folded.append(replace(r, latencies_ns=f.histogram(), op_ends_ns=None, folded=f))
    return folded


def rank_details(
    ranks: Sequence[RankPhase],
) -> list[tuple[LatencyHistogram, IntervalSeries | None]]:
    """Return each rank's share of one phase before pooling, in the order of
    `ranks`: the histogram of its latencies and its `IntervalSeries`, on the
    intervals of the phase that `reduce_phase` builds from the same `ranks`. So the
    histograms pool, by `pool_histograms`, to the phase's histogram, and the series'
    `ops`, `bytes`, and `errors` sum to the phase's, and both follow the phase's
    latency method, exact or log histogram, whatever the rank's own count. A rank's
    series is None when it has no op ends, as an external tool's phase has none.
    Raises `ValueError` as `reduce_phase` does."""
    _require_one_phase(ranks)
    wall_ns = max(r.t1_ns - r.t0_ns for r in ranks)
    ranks = _folded(ranks, wall_ns)
    width, n = _interval_grid(wall_ns)
    return [
        (_pooled_latency([r.latencies_ns]).histogram, _intervals([r], width, n))
        for r in ranks
    ]


def reduce_phase(
    ranks: Sequence[RankPhase],
    skew_bound_ns: int,
    t0s_ns: Sequence[tuple[int, int]] | None = None,
) -> PhaseResult:
    """Reduce one phase's `RankPhase` from every rank into a `PhaseResult`.

    `skew_bound_ns` bounds how far apart the ranks started, as in
    docs/timing-protocol.md, and `t0s_ns[i]`, when given, holds the earliest and
    latest readings of rank 0's clock at the instant `ranks[i]` read its `t0_ns`,
    as `on_rank0` gives them. The latency summary is exact up to
    `HISTOGRAM_THRESHOLD` pooled samples, a log histogram above it or when the ranks
    sent `LogHistogram`s, and a fio histogram when they sent `FioHistogram`s. Above
    it, ranks that sent samples and op ends are folded as `fold_ops` folds them, so
    the result equals that of the same ranks sent as `FoldedOps`, and the
    `IntervalSeries` quantiles follow the log histogram's rule. A fio
    phase takes its per-second buckets only from the ranks' `bytes_per_s`, so they
    are empty, and the per-second rates None, when a rank that moved bytes has no
    second, since its bytes would then count as 0 in every second. Each fio rank
    counts its seconds from its own first IO, so with `t0s_ns` its seconds go on
    rank 0's clock from the earliest instant that IO can have begun, split in
    proportion over the phase's seconds they overlap, and the phase's seconds count
    from the earliest such instant over the ranks. They are empty and None when a
    rank's start is known only to over 1 percent of a second, its `t0s_ns` width
    plus its start lag's. Any other phase, and a fio phase without `t0s_ns`, counts
    bucket k of each rank from its own start, so its buckets are empty and its
    rates None when `skew_bound_ns` is above 1 percent of a second, since the
    ranks' seconds then need not line up. Peak and steady throughput use full
    seconds within the shorter of `wall_ns` and the smallest runtime any rank
    gives, or `wall_ns` alone when no rank gives one. Steady throughput skips
    the first tenth of that window, rounded up to whole seconds. `bytes_per_s`
    keeps every bucket. `throughput_steady_gap` names why
    `throughput_steady_bps` is None, and is None when it is not. A fio phase's
    `straggler_ratio` is the largest of its `fio_loads`, and any other phase's the
    largest of its `fixed_work_loads`. The overlap behind `concurrency_ratio` takes each
    rank's `active_min_ns` when it has one, and its `t1_ns - t0_ns` otherwise. The
    `IntervalSeries` places each rank's ops by its own `t0_ns`, whatever
    `skew_bound_ns`, and is None when a rank has no op ends. `ops_steady_per_s` applies
    the rule of `throughput_steady_bps` to the ops that end in each second, placed as
    the `IntervalSeries` places them. It is None when `steady_gap` gives a reason.
    Raises `ValueError` on no ranks, mixed `name` or `kind`, a duplicate `rank`, a
    mix of latency types, a rank with `t1_ns <= t0_ns`, or `FoldedOps` on intervals
    of another width than the phase's.
    """
    _require_one_phase(ranks)
    wall_ns = max(r.t1_ns - r.t0_ns for r in ranks)
    ranks = _folded(ranks, wall_ns)
    active = [
        r.t1_ns - r.t0_ns if r.active_min_ns is None else r.active_min_ns for r in ranks
    ]
    # A rank that completed no op, such as a non-writer under writer=rank0, did no
    # measured work, so the overlap rule skips it unless every rank is idle.
    working = [a for a, r in zip(active, ranks) if r.ops]
    overlap_ns = max(0, min(working or active) - skew_bound_ns)
    nbytes = sum(r.bytes for r in ranks)
    ops = sum(r.ops for r in ranks)
    logical = [r.logical_bytes for r in ranks if r.logical_bytes is not None]
    latency = _pooled_latency([r.latencies_ns for r in ranks])
    onset = _exact_summary([r.first_op_ns for r in ranks if r.first_op_ns is not None])
    offsets = [r.first_op_offset_ns for r in ranks if r.first_op_offset_ns is not None]
    buckets, gap = _bytes_per_s(ranks, skew_bound_ns, wall_ns, t0s_ns)
    runtime_ns = min(
        (r.runtime_ns for r in ranks if r.runtime_ns is not None), default=None
    )
    rate_window_ns = wall_ns if runtime_ns is None else min(wall_ns, runtime_ns)
    peak, steady = _second_rates(buckets, rate_window_ns)
    if gap is None and steady is None:
        if rate_window_ns >= 2 * _SECOND_NS:
            gap = "fio logged too few seconds"
        elif rate_window_ns == runtime_ns:
            gap = "the section's runtime is under 2 s"
        else:
            gap = "the phase is under 2 s"
    if isinstance(ranks[0].latencies_ns, FioHistogram):
        loads = fio_loads([(r.t1_ns - r.t0_ns, r.bytes, r.ops) for r in ranks])
    else:
        loads = fixed_work_loads([(r.t1_ns - r.t0_ns, r.ops) for r in ranks])
    straggler = max(loads)
    series = _intervals(ranks, *_interval_grid(wall_ns))
    return PhaseResult(
        name=ranks[0].name,
        kind=ranks[0].kind,
        world_size=len(ranks),
        wall_ns=wall_ns,
        skew_bound_ns=skew_bound_ns,
        bytes=nbytes,
        logical_bytes=sum(logical) if logical else None,
        ops=ops,
        throughput_bps=nbytes * 10**9 / wall_ns,
        throughput_bps_lower=nbytes * 10**9 / (wall_ns + skew_bound_ns),
        ops_per_s=ops * 10**9 / wall_ns,
        straggler_ratio=straggler,
        timing_quality="degraded" if 100 * skew_bound_ns > wall_ns else "good",
        latency=latency,
        concurrency_ratio=overlap_ns / (wall_ns + skew_bound_ns),
        onset_latency=onset,
        herd_ratio=(
            onset.p50_ns / latency.p50_ns
            if onset.p50_ns is not None and latency.p50_ns
            else None
        ),
        first_op_offset_max_ns=max(offsets, default=None),
        bytes_per_s=tuple(buckets),
        throughput_peak_1s_bps=peak,
        throughput_steady_bps=steady,
        ops_steady_per_s=(
            None
            if steady_gap(
                skew_bound_ns,
                series is not None,
                latency.p50_ns,
                latency.max_ns,
                wall_ns,
            )
            else _ops_steady(ranks, wall_ns)
        ),
        directions=_directions([r.directions for r in ranks], wall_ns),
        intervals=series,
        throughput_steady_gap=gap,
    )
