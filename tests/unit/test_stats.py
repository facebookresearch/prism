# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Known answers for nearest-rank percentiles, the log histogram, and
`reduce_phase`, including the rules that keep its overlap and per-second numbers
within the skew bound, for fio windows too."""

from array import array
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Literal

import pytest
from support.records import T0, make_phase

from prism_bench import stats
from prism_bench.dist.calibrate import Calibration
from prism_bench.measure import RankPhase, SpanKind
from prism_bench.plan.evaluate import phase_caveats
from prism_bench.record import PerRankRecord, PhaseRecord
from prism_bench.runner import phase_skew
from prism_bench.scenarios.fio import Unplaced, io_window
from prism_bench.stats import (
    FioHistogram,
    LogHistogram,
    censored_quantiles,
    choose_method,
    nearest_rank,
    reduce_phase,
)
from prism_bench.summary import load_ratios, straggler_ratio_basis


@pytest.mark.parametrize(
    ("edge", "expected"),
    [(stats.FIO_TOP_BIN_EDGE_NS, 16_911_433_728), (None, None)],
    ids=["fio", "closed"],
)
def test_open_floor(edge: int | None, expected: int | None) -> None:
    assert stats.open_floor(edge) == expected


@pytest.mark.parametrize(
    ("method", "value", "expected", "extremes"),
    [
        pytest.param("fio_histogram", 1012, (1008, 1015), {}, id="fio-1012"),
        pytest.param("fio_histogram", 99840, (99328, 100351), {}, id="fio-99840"),
        pytest.param("fio_histogram", 199680, (198656, 200703), {}, id="fio-199680"),
        pytest.param(
            "fio_histogram", 2998272, (2981888, 3014655), {}, id="fio-2998272"
        ),
        pytest.param(
            "fio_histogram", 10027008, (9961472, 10092543), {}, id="fio-10027008"
        ),
        pytest.param("fio_histogram", 100, (100, 100), {}, id="fio-singleton"),
        pytest.param(
            "fio_histogram",
            1012,
            (1015, 1015),
            {"min_ns": 1015, "max_ns": 1015},
            id="fio-exact-extremes",
        ),
        pytest.param(
            "fio_histogram",
            17045651456,
            (17045651456, 75000000000),
            {"max_ns": 75000000000, "open_from_ns": 17045651456},
            id="fio-open-bin",
        ),
        pytest.param(
            "log_histogram", 1011711, (1007616, 1011711), {}, id="log-1011711"
        ),
        pytest.param("log_histogram", 1003, (1000, 1003), {}, id="log-1003"),
        pytest.param(
            "log_histogram",
            1003,
            (1000, 1000),
            {"min_ns": 1000, "max_ns": 1000},
            id="log-exact-extremes",
        ),
        pytest.param("exact", 500, (500, 500), {"min_ns": 1000}, id="exact"),
    ],
)
def test_percentile_bounds(
    method: Literal["exact", "log_histogram", "fio_histogram"],
    value: int,
    expected: tuple[int, int],
    extremes: dict[str, int],
) -> None:
    """Known bin edges and exact extremes bound the recorded percentile."""
    assert (
        stats.percentile_bounds(
            value,
            method,
            extremes.get("min_ns", 0),
            extremes.get("max_ns", 10**12),
            extremes.get("open_from_ns"),
        )
        == expected
    )


@pytest.mark.parametrize(
    ("floor", "expected"),
    [
        (16_911_433_728, [(20, 98), (17_179_869_183, 100)]),
        (None, [(10, 90), (17_179_869_183, 100)]),
    ],
    ids=["open", "closed"],
)
def test_budget_cdf_keeps_open_step_separate(
    floor: int | None, expected: list[tuple[int, int]]
) -> None:
    assert stats.budget_cdf({10: 90, 20: 8, 959: 2}, 2, open_floor=floor) == expected


@pytest.mark.parametrize(
    ("values", "p", "expected"),
    [
        # A float ceil(0.07 * 100) is 8.
        pytest.param(range(1, 101), Fraction(7, 100), 7, id="float_trap"),
        pytest.param([7], Fraction(1, 2), None, id="p50_n1"),
        pytest.param([5, 9], Fraction(1, 2), 5, id="p50_n2"),
        pytest.param(range(1, 10), Fraction(9, 10), None, id="p90_n9"),
        pytest.param(range(1, 11), Fraction(9, 10), 9, id="p90_n10"),
        pytest.param(range(1, 100), Fraction(99, 100), None, id="p99_n99"),
        pytest.param(range(1, 101), Fraction(99, 100), 99, id="p99_n100"),
        pytest.param([5] * 100, Fraction(99, 100), 5, id="p99_ties"),
        pytest.param(range(1, 1000), Fraction(999, 1000), None, id="p999_n999"),
        pytest.param(range(1, 1001), Fraction(999, 1000), 999, id="p999_n1000"),
        pytest.param([4, 9], Fraction(1), 9, id="p100_max"),
        pytest.param([], Fraction(1, 2), None, id="empty"),
        # numpy inverted_cdf at q=99.9 returns 1999 here.
        pytest.param(range(1, 2001), Fraction(999, 1000), 1998, id="numpy_gap"),
    ],
)
def test_nearest_rank_known_answers(
    values: Sequence[int], p: Fraction, expected: int | None
) -> None:
    assert nearest_rank(list(values), p) == expected


@pytest.mark.parametrize("p", [Fraction(0), Fraction(101, 100)])
def test_nearest_rank_rejects_bad_p(p: Fraction) -> None:
    with pytest.raises(ValueError):
        nearest_rank([1, 2, 3], p)


@pytest.mark.parametrize(("value", "expected"), [(1000, 1003), (127, 127)])
def test_histogram_upper_edge(value: int, expected: int) -> None:
    h = LogHistogram()
    h.add(value)
    h.add(value)
    assert h.percentile(Fraction(1, 2)) == expected


@pytest.mark.parametrize(
    ("counts", "total", "expected"),
    [
        # Values below 64 ns are their own buckets. Of 100 samples 10 are unseen,
        # so rank 99 and the max fall among them, and rank 50 is the 50th seen.
        pytest.param(
            {10: 40, 20: 50},
            100,
            ({"p50": 20, "p99": None, "max": None}, ["p99", "max"]),
            id="censored",
        ),
        pytest.param(
            {10: 3, 20: 1}, 4, ({"p50": 10, "p99": None, "max": 20}, []), id="floor"
        ),
        pytest.param({}, 0, ({"p50": None, "p99": None, "max": None}, []), id="none"),
        # Bucket 876 holds 2.99 s, and its largest ns is 3_019_898_879.
        pytest.param(
            {876: 1},
            2,
            ({"p50": 3_019_898_879, "p99": None, "max": None}, ["max"]),
            id="bucket_top",
        ),
    ],
)
def test_censored_quantiles(
    counts: dict[int, int],
    total: int,
    expected: tuple[dict[str, int | None], list[str]],
) -> None:
    ranks = {"p50": Fraction(1, 2), "p99": Fraction(99, 100), "max": Fraction(1)}
    assert censored_quantiles(counts, total, ranks) == expected


def test_histogram_rejects_negative() -> None:
    h = LogHistogram()
    with pytest.raises(ValueError):
        h.add(-1)
    assert (h.count, h.sum, h.min, h.max) == (0, 0, None, None)


def make_rank(rank: int, duration_ns: int, latencies: Sequence[int]) -> RankPhase:
    return RankPhase(
        rank=rank,
        name="write",
        kind=SpanKind.MEASURED,
        t0_ns=1_000,
        t1_ns=1_000 + duration_ns,
        bytes=10**9,
        ops=len(latencies),
        latencies_ns=array("q", latencies),
    )


def test_reduce_phase_four_rank_known_answer() -> None:
    ranks = [
        replace(make_rank(r, ms * 1_000_000, [ms * 1_000_000]), logical_bytes=lb)
        for r, ms, lb in [(0, 100, 10), (1, 200, None), (2, 300, 30), (3, 400, None)]
    ]
    result = reduce_phase(ranks, skew_bound_ns=4_000_000)
    assert result.wall_ns == 400_000_000
    assert result.bytes == 4_000_000_000
    assert result.throughput_bps == 1e10
    assert result.throughput_bps_lower == pytest.approx(9_900_990_099.0099, rel=1e-12)
    assert result.ops_per_s == 10.0
    assert result.straggler_ratio == 2.0
    assert result.logical_bytes == 40
    assert result.timing_quality == "good"
    # (100 - 4) / (400 + 4): every rank was active for at least 96 ms of a true
    # wall of at most 404 ms.
    assert result.concurrency_ratio == 96 / 404

    unset = [replace(r, logical_bytes=None) for r in ranks]
    result = reduce_phase(unset, skew_bound_ns=4_000_001)
    assert result.logical_bytes is None
    assert result.timing_quality == "degraded"


def test_herd_and_buckets_known_answer() -> None:
    ranks = [
        replace(
            make_rank(r, 10**10, [1_000_000] + [100_000] * 9),
            bytes=12_000_000_000,
            first_op_offset_ns=offset,
            first_op_ns=1_000_000,
            bytes_per_s=[3_000_000_000] + [1_000_000_000] * 9,
        )
        for r, offset in enumerate([0, 0, 0, 2_000])
    ]
    result = reduce_phase(ranks, skew_bound_ns=0)
    assert result.onset_latency.p50_ns == 1_000_000
    assert result.latency.p50_ns == 100_000
    assert result.herd_ratio == 10.0
    assert result.first_op_offset_max_ns == 2_000
    assert result.throughput_peak_1s_bps == 12e9
    assert result.throughput_steady_bps == 4e9
    # A burst in the first second lifts the average 20 percent above the steady rate.
    assert result.throughput_bps == 4.8e9


def test_bucket_window_known_answer() -> None:
    # A 15.5 s phase has 15 full seconds, so bucket 15 never counts, and the steady
    # rate skips the first ceil(15.5 / 10) = 2 of them.
    ranks = [
        replace(
            make_rank(0, 15_500_000_000, [1]), bytes_per_s=[0, 0, *range(2, 15), 100]
        ),
        replace(make_rank(1, 15_000_000_000, [1]), bytes_per_s=[1, 1, 1]),
    ]
    result = reduce_phase(ranks, skew_bound_ns=0)
    assert result.bytes_per_s == (1, 1, 3, *range(3, 15), 100)
    assert result.throughput_peak_1s_bps == 14.0
    assert result.throughput_steady_bps == 8.0


@pytest.mark.parametrize(
    ("windows_ms", "skew_ms", "ratio"),
    [
        # Ranks on [0, 910] and [10, 1010] ms overlap 900 of a true 1010 ms wall.
        pytest.param([(0, 910), (10, 1010)], 10, 900 / 1010, id="offset_windows"),
        # Two 1 s windows 0.5 s apart overlap 0.5 of a true 1.5 s wall.
        pytest.param([(0, 1000), (500, 1500)], 500, 1 / 3, id="half_apart"),
    ],
)
def test_concurrency_ratio_is_a_lower_bound(
    windows_ms: list[tuple[int, int]], skew_ms: int, ratio: float
) -> None:
    ranks = [
        replace(
            make_rank(r, (t1 - t0) * 10**6, [1]), t0_ns=t0 * 10**6, t1_ns=t1 * 10**6
        )
        for r, (t0, t1) in enumerate(windows_ms)
    ]
    assert reduce_phase(ranks, skew_bound_ns=skew_ms * 10**6).concurrency_ratio == ratio


@pytest.mark.parametrize(
    ("spans_ms", "runtime_ms", "ratio", "worst"),
    [
        # Each rank's one 100 ms clone began within its 1 ms job_start span. Starts
        # at its opposite ends, 10 and 10.999999 ms, overlap 99.000001 ms of a true
        # 100.999999 ms wall.
        pytest.param(
            [(10, 11)],
            100,
            99 / 102,
            Fraction(99_000_001, 100_999_999),
            id="job_start",
        ),
        # Spans 1 and 902 ms wide. Rank 0's clones began at 1 and 100 ms and rank
        # 1's at 0 and 1,002 ms, so the ranks overlap 2,199 ms of a true 3,102 ms
        # wall.
        pytest.param(
            [(0, 1), (100, 1002)],
            2100,
            2198 / 3103,
            Fraction(2199, 3102),
            id="mixed_widths",
        ),
        # Every clone began within a 188 ms span, as with a status report. Rank 0's
        # clones began at 0 ms and rank 1's at 188 ms, so the ranks overlap 1,912 ms
        # of a true 2,288 ms wall.
        pytest.param(
            [(0, 188), (0, 188)],
            2100,
            1912 / 2476,
            Fraction(1912, 2288),
            id="equal_widths",
        ),
    ],
)
def test_fio_concurrency_ratio_is_a_lower_bound(
    spans_ms: list[tuple[int, int]], runtime_ms: int, ratio: float, worst: Fraction
) -> None:
    n = len(spans_ms)
    window = io_window(
        [Unplaced.NO_GRID] * n, [runtime_ms] * n, [1] * n, spans_ms, 0, 0, 10**12
    )
    lo_ns, hi_ns = window.start_lag_ns
    ranks = [
        replace(
            make_rank(r, window.duration_ns, [1]),
            start_lag_min_ns=lo_ns,
            start_lag_ns=hi_ns,
            active_min_ns=window.active_min_ns,
        )
        for r in range(2)
    ]
    calibration = Calibration(0, 0, 0, (0, 0), (0, 0))
    _, bound = phase_skew([0, 0], calibration, calibration, [window.start_lag_ns] * 2)
    got = reduce_phase(ranks, bound).concurrency_ratio
    assert got == ratio
    assert got <= worst


def test_idle_ranks_leave_the_overlap_rule() -> None:
    # checkpoint.torch_save with writer=rank0: rank 0 writes 1 GB in 1 s and rank 1
    # returns after 10 us with no op. Only the writer's window counts, so the phase
    # is not "imbalanced".
    phase = make_phase([(0, 10**9, 10**9, 1), (0, 10_000, 0, 0)], skew_bound_ns=10_000)
    assert (phase.concurrency_ratio, phase.throughput_bps, phase_caveats(phase)) == (
        (10**9 - 10_000) / (10**9 + 10_000),
        1e9,
        (),
    )


@pytest.mark.parametrize(
    "ranks",
    [
        # With no rank at work, every rank counts.
        pytest.param([(0, 10**6, 0, 0), (0, 2 * 10**6, 0, 0)], id="all_idle"),
        # Metadata ops move no bytes and still count as work, and the idle 1 us
        # rank does not.
        pytest.param(
            [(0, 10**6, 0, 10), (0, 1_000, 0, 0), (0, 2 * 10**6, 0, 10)],
            id="ops_without_bytes",
        ),
    ],
)
def test_idle_rank_rule(ranks: list[tuple[int, int, int, int]]) -> None:
    assert make_phase(ranks, skew_bound_ns=0).concurrency_ratio == 0.5


def test_idle_rank_adds_no_onset_sample() -> None:
    """Only the writer of a writer=rank0 phase completes an op, so the onset has its
    one sample of 3,000 ns and no median, and `herd_ratio` is None, as in a 1-rank
    phase."""
    writer = replace(
        make_rank(0, 10**9, [3_000, 1_000]), first_op_offset_ns=0, first_op_ns=3_000
    )
    idle = replace(make_rank(1, 10_000, []), bytes=0)
    result = reduce_phase([writer, idle], skew_bound_ns=0)
    onset = result.onset_latency
    assert (onset.n, onset.min_ns, onset.p50_ns, result.herd_ratio) == (
        1,
        3_000,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("skew_bound_ns", "buckets", "peak"),
    [
        # Buckets that align within 10 ms add up.
        pytest.param(10_000_000, (2_000_000,) + (0,) * 199, 2e6, id="aligned"),
        # Two 200 s phases start 1.01 s apart and each moves 1 MB in its first
        # 10 ms. No real second held 2 MB, so no peak is published.
        pytest.param(1_010_000_000, (), None, id="misaligned"),
        pytest.param(10_000_001, (), None, id="just_over"),
    ],
)
def test_per_second_rates_need_aligned_buckets(
    skew_bound_ns: int, buckets: tuple[int, ...], peak: float | None
) -> None:
    ranks = [
        replace(make_rank(r, 200 * 10**9, [1]), bytes=10**6, bytes_per_s=[10**6])
        for r in range(2)
    ]
    result = reduce_phase(ranks, skew_bound_ns)
    assert (result.bytes_per_s, result.throughput_peak_1s_bps) == (buckets, peak)
    assert (result.throughput_steady_bps, result.timing_quality) == (
        None if peak is None else 0.0,
        "good",
    )


@pytest.mark.parametrize(
    ("second_rank", "buckets", "peak"),
    [
        # Two 5 s fio ranks each moved 500 bytes. Rank 1's log placed none of its
        # seconds, so the phase cannot say what any second moved.
        pytest.param((500, ()), (), None, id="rank-without-seconds"),
        # A rank that moved nothing has no seconds to miss.
        pytest.param((0, ()), (100,) * 5, 100.0, id="idle-rank"),
    ],
)
def test_fio_seconds_need_every_moving_rank(
    second_rank: tuple[int, tuple[int, ...]],
    buckets: tuple[int, ...],
    peak: float | None,
) -> None:
    hist = FioHistogram({1000: 1}, 1000, 1000, 1000.0)
    ranks = [
        replace(
            make_rank(r, 5 * 10**9, []),
            bytes=nbytes,
            latencies_ns=hist,
            bytes_per_s=seconds,
        )
        for r, (nbytes, seconds) in enumerate([(500, (100,) * 5), second_rank])
    ]
    result = reduce_phase(ranks, skew_bound_ns=0)
    assert result.bytes_per_s == buckets
    assert (result.throughput_peak_1s_bps, result.throughput_steady_bps) == (peak, peak)


def test_seconds_without_ops_count_as_zero() -> None:
    # The ops of a 3.5 s phase ended in second 0, so full seconds 1 and 2 moved
    # nothing, and the steady rate over them is 0.
    rank = replace(make_rank(0, 3_500_000_000, [1]), bytes_per_s=[5])
    result = reduce_phase([rank], skew_bound_ns=0)
    assert result.bytes_per_s == (5, 0, 0)
    assert result.throughput_steady_bps == 0.0


def test_threshold_is_one_million_samples() -> None:
    assert (choose_method(1_000_000), choose_method(1_000_001)) == (
        "exact",
        "log_histogram",
    )


@pytest.mark.parametrize(
    ("extra", "method", "relative_error", "mean_ns"),
    [
        (0, "exact", 0.0, 63.0),
        (1, "log_histogram", 0.0078125, 63_126 / 1_001),
    ],
)
def test_method_switch_at_threshold(
    extra: int,
    method: str,
    relative_error: float,
    mean_ns: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # At the real threshold the histogram case folds 1,000,001 samples one by one.
    # The switch counts samples pooled over all eight ranks.
    monkeypatch.setattr(stats, "HISTOGRAM_THRESHOLD", 1_000)
    ranks = [make_rank(r, 10**9, range(1, 126)) for r in range(8)]
    ranks[0] = make_rank(0, 10**9, range(1, 126 + extra))
    latency = reduce_phase(ranks, skew_bound_ns=0).latency
    assert (latency.n, latency.method) == (1_000 + extra, method)
    assert latency.relative_error == relative_error
    assert (latency.min_ns, latency.max_ns) == (1, 125 + extra)
    assert latency.mean_ns == mean_ns


def histogram_rank(rank: int, values: Sequence[int]) -> RankPhase:
    h = LogHistogram()
    for v in values:
        h.add(v)
    return replace(make_rank(rank, 10**9, []), latencies_ns=h)


@pytest.mark.parametrize(
    "split",
    [
        pytest.param([[*range(1, 101), *[1000] * 100]], id="one_rank"),
        pytest.param([range(1, 101), [1000] * 100], id="two_ranks"),
        pytest.param(
            [[*range(1, 51), *[1000] * 50], range(51, 101), [1000] * 50], id="three"
        ),
    ],
)
def test_histogram_inputs_merge(split: list[Sequence[int]]) -> None:
    ranks = [histogram_rank(r, values) for r, values in enumerate(split)]
    latency = reduce_phase(ranks, skew_bound_ns=0).latency
    assert latency.method == "log_histogram"
    assert (latency.n, latency.min_ns, latency.max_ns) == (200, 1, 1000)
    # (5050 + 100 * 1000) / 200, exact although the percentiles are bucketed.
    assert latency.mean_ns == 525.25
    # Rank 100 is exact below 256. Ranks 180 and 198 land in the bucket of 1000,
    # whose upper edge is 1003. p999 needs 1000 samples.
    assert (latency.p50_ns, latency.p90_ns, latency.p99_ns, latency.p999_ns) == (
        100,
        1003,
        1003,
        None,
    )


@pytest.mark.parametrize(
    ("ranks", "match"),
    [
        pytest.param([], "at least one rank", id="empty"),
        pytest.param(
            [make_rank(0, 10, [5]), make_rank(0, 10, [5])],
            "duplicate rank",
            id="dup_rank",
        ),
        pytest.param(
            [make_rank(0, 10, [5]), replace(make_rank(1, 10, [5]), name="read")],
            "different phases",
            id="mixed_name",
        ),
        pytest.param(
            [make_rank(0, 10, [5]), histogram_rank(1, [5])],
            "mixes sample arrays and histograms",
            id="mixed_latencies",
        ),
        pytest.param([make_rank(0, 0, [])], "t1_ns <= t0_ns", id="t1_equals_t0"),
    ],
)
def test_reduce_phase_rejects(ranks: list[RankPhase], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        reduce_phase(ranks, skew_bound_ns=0)


_FIO_HIST = FioHistogram({1000: 1}, 1000, 1000, 1000.0)
_MS = 10**6


def fio_rank(rank: int, duration_ns: int, nbytes: int) -> RankPhase:
    """Return a fio rank whose IO window lasts `duration_ns` and moved `nbytes`."""
    return RankPhase(
        rank=rank,
        name="write",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=duration_ns,
        bytes=nbytes,
        ops=nbytes // 100,
        latencies_ns=_FIO_HIST,
    )


@pytest.mark.parametrize(
    ("ranks", "straggler"),
    [
        # A time_based section runs each rank for its runtime however slow it is,
        # so with equal drains both windows last 3 s, and rank 1 moved 3 bytes
        # for rank 0's 4.
        pytest.param([(3 * 10**9, 4000), (3 * 10**9, 3000)], 4 / 3, id="time-based"),
        # A fixed-size section moves the same bytes on each rank, so the slow rank
        # takes longer, and the rate ratio is the duration ratio.
        pytest.param([(10**9, 4000), (2 * 10**9, 4000)], 2.0, id="fixed-size"),
        # A rank that moved nothing is idle.
        pytest.param([(3 * 10**9, 4000), (3 * 10**9, 0)], 1.0, id="idle-rank"),
    ],
)
def test_fio_rank_load_reads_its_rate(
    ranks: list[tuple[int, int]], straggler: float
) -> None:
    phase = reduce_phase([fio_rank(r, d, b) for r, (d, b) in enumerate(ranks)], 0)
    assert phase.straggler_ratio == straggler


@pytest.mark.parametrize("top_bin", [True, False], ids=["open", "closed"])
def test_fio_top_bin_percentiles(top_bin: bool) -> None:
    hist = FioHistogram(
        {1012: 250, 17_112_760_320: 250} if top_bin else {1012: 500},
        1008,
        75_000_000_000 if top_bin else 1015,
        15_000_000_000_000 if top_bin else 506_000,
    )
    ranks = [
        replace(
            fio_rank(rank, 10**9, 500),
            ops=500,
            latencies_ns=hist,
            directions={"read": stats.DirectionShare(500, 500, hist)},
        )
        for rank in range(2)
    ]
    result = reduce_phase(ranks, 0)
    assert result.directions is not None
    for latency in (result.latency, result.directions["read"].latency):
        tail = 17_045_651_456 if top_bin else 1012
        assert (latency.p50_ns, latency.p90_ns, latency.p99_ns, latency.p999_ns) == (
            1012,
            tail,
            tail,
            tail,
        )
        assert latency.open_from_ns == (17_045_651_456 if top_bin else None)
        assert latency.max_ns == (75_000_000_000 if top_bin else 1015)


@pytest.mark.parametrize(
    ("runtime", "wall", "peak", "steady", "gap"),
    [
        (4_000_000_000, 12_000_000_000, 13e9, 12e9, None),
        (3_000_000_000, 6_000_000_000, 12e9, 11e9, None),
        (None, 6_000_000_000, 40e9, 12e9, None),
        (
            1_500_000_000,
            6_000_000_000,
            10e9,
            None,
            "the section's runtime is under 2 s",
        ),
        (4_000_000_000, 2_500_000_000, 12e9, 12e9, None),
    ],
    ids=["runtime", "steady-before-tail", "no-runtime", "short-runtime", "short-wall"],
)
def test_fio_second_rates_stop_at_runtime(
    runtime: int | None,
    wall: int,
    peak: float,
    steady: float | None,
    gap: str | None,
) -> None:
    seconds = (10, 12, 11, 13, 40, 5)
    ranks = [
        replace(
            fio_rank(i, wall, 45_500_000_000),
            bytes_per_s=tuple(n * 500_000_000 for n in seconds),
        )
        for i in range(2)
    ]
    if runtime is not None:
        ranks[0] = replace(ranks[0], runtime_ns=6_000_000_000)
        ranks[1] = replace(ranks[1], runtime_ns=runtime)
    result = reduce_phase(ranks, 0)
    assert result.throughput_peak_1s_bps == peak
    assert result.throughput_steady_bps == steady
    assert result.throughput_steady_gap == gap
    assert result.bytes_per_s == (
        10_000_000_000,
        12_000_000_000,
        11_000_000_000,
        13_000_000_000,
        40_000_000_000,
        5_000_000_000,
    )


def test_slow_time_based_fio_rank_is_imbalanced() -> None:
    # Both ranks ran for the whole 3 s runtime, so their windows overlap fully, but
    # rank 1 moved a quarter less. The summary's load ratios and the caveat read
    # the same rate rule as the phase's straggler_ratio.
    ranks = [fio_rank(0, 3 * 10**9, 4000), fio_rank(1, 3 * 10**9, 3000)]
    per_rank = [
        PerRankRecord(
            rank=r.rank, duration_ns=r.t1_ns - r.t0_ns, bytes=r.bytes, ops=r.ops, node=0
        )
        for r in ranks
    ]
    phase = PhaseRecord.from_result(
        reduce_phase(ranks, 0), per_rank, started_at=T0, start_spread_ns=0
    )
    assert phase.concurrency_ratio == 1.0
    assert load_ratios(phase) == [1.0, 4 / 3]
    assert phase_caveats(phase) == ("imbalanced",)


@pytest.mark.parametrize(
    ("fio", "stonewall_ns", "expected"),
    [
        pytest.param(False, None, "duration", id="no-stonewall"),
        pytest.param(False, 2_000_000, "duration", id="all-ranks-ran-out"),
        pytest.param(False, 1_000_000, "ops", id="ran-to-stonewall"),
        pytest.param(True, None, "rate", id="fio"),
    ],
)
def test_straggler_ratio_basis(
    fio: bool, stonewall_ns: int | None, expected: str
) -> None:
    phase = make_phase([(0, 1_000_000, 4000, 40)], stonewall_ns=stonewall_ns)
    if fio:
        phase = PhaseRecord.from_result(
            reduce_phase([fio_rank(0, 1_000_000, 4000)], 0),
            phase.per_rank,
            started_at=T0,
            start_spread_ns=0,
        )
    assert (
        straggler_ratio_basis(phase, fio=phase.latency.method == "fio_histogram")
        == expected
    )


_BURST = (1000, 100, 100, 100, 100)
_SHIFTED = (1400, 740, 200, 200, 200, 60)


@pytest.mark.parametrize(
    ("lags", "t0s", "buckets", "gap"),
    [
        # Rank 1's fio began its IO 600 ms after rank 0's, each start known to
        # 1 ms. Each rank moved 1000 bytes in its first second and 100 in each
        # later one, so rank 1's seconds put 40 percent of their bytes in the
        # phase second they start in and 60 percent in the next. No phase second
        # holds both first-second bursts.
        pytest.param(
            [(0, _MS), (600 * _MS, 601 * _MS)],
            [(0, 0), (0, 0)],
            _SHIFTED,
            None,
            id="apart",
        ),
        # The same 600 ms, from rank 1's t0 on rank 0's clock instead of its lag.
        pytest.param(
            [(0, _MS), (0, _MS)],
            [(0, 0), (600 * _MS, 601 * _MS)],
            _SHIFTED,
            None,
            id="mapped-t0",
        ),
        # Ranks that started together sum second by second.
        pytest.param(
            [(0, _MS), (0, _MS)],
            [(0, 0), (0, _MS)],
            (2000, 200, 200, 200, 200),
            None,
            id="together",
        ),
        # A rank whose start lag is known only to 20 ms cannot place its seconds to
        # 1 percent of a second.
        pytest.param(
            [(0, _MS), (20 * _MS, 40 * _MS)],
            [(0, 0), (0, 0)],
            (),
            "a rank's start is known only to over 10 ms",
            id="wide-lag",
        ),
        # Nor can one whose t0 maps to rank 0's clock only to 15 ms.
        pytest.param(
            [(0, _MS), (0, _MS)],
            [(0, 0), (0, 15 * _MS)],
            (),
            "a rank's start is known only to over 10 ms",
            id="wide-t0",
        ),
        # Without the t0s on one clock, bucket k of each rank lines up only within
        # the skew bound, here 601 ms.
        pytest.param(
            [(0, _MS), (600 * _MS, 601 * _MS)],
            None,
            (),
            "the skew bound is over 10 ms",
            id="no-t0s",
        ),
    ],
)
def test_fio_seconds_align_on_each_rank_start(
    lags: list[tuple[int, int]],
    t0s: list[tuple[int, int]] | None,
    buckets: tuple[int, ...],
    gap: str | None,
) -> None:
    ranks = [
        replace(
            fio_rank(r, 5 * 10**9, sum(_BURST)),
            start_lag_min_ns=lo,
            start_lag_ns=hi,
            bytes_per_s=_BURST,
        )
        for r, (lo, hi) in enumerate(lags)
    ]
    skew_bound_ns = max(hi for _, hi in lags) - min(lo for lo, _ in lags)
    result = reduce_phase(ranks, skew_bound_ns, t0s)
    assert result.bytes_per_s == buckets
    assert result.throughput_peak_1s_bps == (float(buckets[0]) if buckets else None)
    assert result.throughput_steady_bps == (200.0 if buckets else None)
    assert result.throughput_steady_gap == gap


@pytest.mark.parametrize(
    ("ranks", "skew_bound_ns", "gap"),
    [
        pytest.param([make_rank(0, 3 * 10**9, [1])], 0, None, id="steady"),
        pytest.param(
            [make_rank(0, 3 * 10**9, [1])],
            11 * _MS,
            "the skew bound is over 10 ms",
            id="skew",
        ),
        pytest.param(
            [
                replace(fio_rank(0, 3 * 10**9, 500), bytes_per_s=(100,) * 3),
                fio_rank(1, 3 * 10**9, 500),
            ],
            0,
            "a fio job clone has no placed start",
            id="clone-without-start",
        ),
        pytest.param(
            [make_rank(0, 1_500 * _MS, [1])], 0, "the phase is under 2 s", id="short"
        ),
        pytest.param(
            [fio_rank(0, 3 * 10**9, 0)], 0, "fio logged too few seconds", id="no-log"
        ),
    ],
)
def test_missing_steady_rate_names_its_cause(
    ranks: list[RankPhase], skew_bound_ns: int, gap: str | None
) -> None:
    result = reduce_phase(ranks, skew_bound_ns)
    assert result.throughput_steady_gap == gap
    assert (result.throughput_steady_bps is None) == (gap is not None)
