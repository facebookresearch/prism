# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The interval series every op-timed phase records: its known answer from a 2-rank
run, its summary rows and rate percentiles, the width rule and its 1,024 cap at
1,000,000 ops over 1 h, the interval that counts an event at an interval's end,
the steady op rate over its seconds, and old records without it."""

import errno
import gzip
import json
from array import array
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from typing import Any, ClassVar

import pytest
from support.fakes import as_is
from support.ranks import run_thread_ranks

import prism_bench.runner
from prism_bench import stats
from prism_bench.clock import FakeClock
from prism_bench.measure import RankPhase, Recorder, SpanKind
from prism_bench.record import IntervalRecord, RunRecord, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, Requirement, RunContext
from prism_bench.stats import (
    HISTOGRAM_THRESHOLD,
    LogHistogram,
    PhaseResult,
    nearest_rank,
    rank_details,
    reduce_phase,
    steady_gap,
)
from prism_bench.storage.cache import CachePolicy
from prism_bench.summary import build_summary

TESTS = Path(__file__).resolve().parents[1]
MS = 10**6
US = 10**3


class IntervalScenario:
    """One measured phase. Rank 0 reads 1,000 bytes from 0 to 50 ms and 2,000 from
    50 to 250 ms, raises EIO from 250 to 260 ms, then from 300 ms times 100 ops of
    1 to 100 us. Rank 1 reads 500 bytes from 10 to 30 ms and from 30 to 50 ms,
    raises ENOENT from 275 to 280 ms, and ends at 325 ms."""

    name: ClassVar[str] = "test.intervals"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one read or one raise", synchronized=False, param_scale={}
    )
    Params = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("ops", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 0:
            self._read(ctx, rec, [(0, 50, 1000), (0, 200, 2000)])
            self._raise(ctx, rec, 0, 10, errno.EIO)
            ctx.sleep(40 * MS)
            for us in range(1, 101):
                with rec.op(0):
                    ctx.sleep(us * US)
        else:
            self._read(ctx, rec, [(10, 20, 500), (0, 20, 500)])
            self._raise(ctx, rec, 225, 5, errno.ENOENT)
            ctx.sleep(45 * MS)

    def _read(
        self, ctx: RunContext, rec: Recorder, ops: list[tuple[int, int, int]]
    ) -> None:
        for gap_ms, op_ms, nbytes in ops:
            ctx.sleep(gap_ms * MS)
            with rec.op(nbytes):
                ctx.sleep(op_ms * MS)

    def _raise(
        self, ctx: RunContext, rec: Recorder, gap_ms: int, op_ms: int, code: int
    ) -> None:
        ctx.sleep(gap_ms * MS)
        with pytest.raises(OSError), rec.op(0):
            ctx.sleep(op_ms * MS)
            raise OSError(code, "planted")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def run_two_ranks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Run `IntervalScenario` on two thread ranks with their own fake clocks, so the
    phase travels to rank 0 through the gathers, and return the record."""
    monkeypatch.setitem(REGISTRY, IntervalScenario.name, f"{__name__}:IntervalScenario")
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        clock = FakeClock()
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_LOCAL_RANK": str(rank),
            "PRISM_LOCAL_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            IntervalScenario.name,
            str(tmp_path),
            {},
            out,
            environ=environ,
            clock=clock,
            sleep=clock.advance,
            prepare_cache=as_is,
        )

    assert run_thread_ranks(2, rank_main) == {0: 0, 1: 0}
    [path] = out.glob("*.json")
    doc: dict[str, Any] = json.loads(path.read_text())
    return doc


def test_run_records_intervals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 1's 325 ms set the wall, so 4 intervals of 100 ms. The 200 ms read puts
    500 bytes in interval 0, 1,000 in interval 1, and 500 in interval 2, where it
    ends. The 100 ops of 1 to 100 us give p50 50 us and p99 99 us."""
    record = run_two_ranks(tmp_path, monkeypatch)
    [phase] = record["phases"]
    assert (phase["ops"], phase["bytes"], phase["errno_counts"]) == (
        104,
        4000,
        {"EIO": 1, "ENOENT": 1},
    )
    assert phase["intervals"] == {
        "width_ns": 100 * MS,
        "ops": [3, 0, 1, 100],
        "bytes": [2500, 1000, 500, 0],
        "errors": {"EIO": [0, 0, 1, 0], "ENOENT": [0, 0, 1, 0]},
        "latency_p50_ns": [20 * MS, None, None, 50 * US],
        "latency_p99_ns": [None, None, None, 99 * US],
    }

    summary = build_summary([RunRecord.model_validate(record)])
    assert [
        (i.interval, i.width_ns, i.ops, i.bytes, i.errors, i.latency_p50_ns)
        for i in summary.intervals
    ] == [
        (0, 100 * MS, 3, 2500, 0, 20 * MS),
        (1, 100 * MS, 0, 1000, 0, None),
        (2, 100 * MS, 1, 500, 2, None),
    ]
    # The test scenario is judged by ops, so its full intervals give 30, 0, and
    # 10 ops/s.
    assert [
        (m.statistic, m.value, m.unit, m.n)
        for m in summary.metrics
        if m.family == "ops_per_interval"
    ] == [
        ("min", 0.0, "ops/s", 3),
        ("p50", 10.0, "ops/s", 3),
        ("max", 30.0, "ops/s", 3),
        ("mean", pytest.approx(40 / 3), "ops/s", 3),
    ]


def run_at_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threshold: int
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    """Return the phase and the ranks file's per-rank details of `run_two_ranks`
    under a `HISTOGRAM_THRESHOLD` of `threshold`, and the count of ranks that
    folded their ops before the gather."""
    folds = []
    real = stats.fold_ops

    def fold_ops(*args: Any) -> stats.FoldedOps:
        folds.append(args)
        return real(*args)

    monkeypatch.setattr(prism_bench.runner, "fold_ops", fold_ops)
    monkeypatch.setattr(stats, "HISTOGRAM_THRESHOLD", threshold)
    tmp_path.mkdir()
    record = run_two_ranks(tmp_path, monkeypatch)
    [path] = (tmp_path / "out").glob("*.ranks.json.gz")
    [ranks] = json.loads(gzip.decompress(path.read_bytes()))["phases"]
    [phase] = record["phases"]
    # The host's counters, the mount's free space, and the wall clock differ from
    # run to run.
    del phase["node_counters"], phase["mount_state"], phase["started_at"]
    for op in phase["slow_ops"]:
        del op["started_at"]
    return phase, ranks["ranks"], len(folds)


def test_ops_fold_above_the_exact_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's 104 latency samples are exact at a limit of 104, the default
    record. At 103 each rank folds its ops before rank 0 gathers them, and every
    number but the quantiles stays: the latency's p50, p90, and p99 and each
    interval's p50 and p99 become the top of the `LogHistogram` bucket that holds
    the exact one, 52,000, 94,000, and 50,000,000 ns in the phase, and 20,000,000,
    50,000, and 99,000 ns in the intervals, and `herd_ratio` follows the p50."""
    exact, exact_ranks, folds = run_at_threshold(tmp_path / "a", monkeypatch, 104)
    assert exact == run_at_threshold(tmp_path / "b", monkeypatch, 1_000_000)[0]
    assert (exact["latency"]["method"], folds) == ("exact", 0)
    folded, folded_ranks, folds = run_at_threshold(tmp_path / "c", monkeypatch, 103)
    assert folds == 2
    assert folded == {
        **exact,
        "latency": {
            **exact["latency"],
            "p50_ns": 52_223,
            "p90_ns": 94_207,
            "p99_ns": 50_069_503,
            "method": "log_histogram",
            "relative_error": 1 / 128,
        },
        # The onset p50, rank 1's first op of 20 ms, over the latency p50.
        "herd_ratio": 20 * MS / 52_223,
        "intervals": {
            **exact["intervals"],
            "latency_p50_ns": [20_054_015, None, None, 50_175],
            "latency_p99_ns": [None, None, None, 99_327],
        },
    }
    assert [r["intervals"]["latency_p50_ns"] for r in exact_ranks] == [
        [None, None, None, 50 * US],
        [20 * MS, None, None, None],
    ]
    assert folded_ranks == [
        {
            **exact_ranks[0],
            "intervals": {
                **exact_ranks[0]["intervals"],
                "latency_p50_ns": [None, None, None, 50_175],
                "latency_p99_ns": [None, None, None, 99_327],
            },
        },
        {
            **exact_ranks[1],
            "intervals": {
                **exact_ranks[1]["intervals"],
                "latency_p50_ns": [20_054_015, None, None, None],
            },
        },
    ]


def timed_rank(rank: int, n: int) -> RankPhase:
    """Return a rank of `n` ops of 1 to 1,001 us ending over 10 s, in no order."""
    return RankPhase(
        rank=rank,
        name="ops",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=10**10,
        bytes=0,
        ops=n,
        latencies_ns=array("q", (US + i * 7_919 % (1_000 * US) for i in range(n))),
        op_ends_ns=array("q", (1 + (i + rank) * 99_991 % 10**10 for i in range(n))),
    )


@pytest.mark.integration
def test_folded_ops_at_the_real_limit() -> None:
    """At `HISTOGRAM_THRESHOLD + 1` samples over two ranks, rank 0 reduces the ops
    that each rank folded and sent as the wire delivers them to the same phase and
    rank details as their samples. Each interval counts its ops exactly, and its
    p50 and p99 are the top of the `LogHistogram` bucket of the exact nearest-rank
    latency, the rule of the phase's latency. Takes about 4 s."""
    ranks = [
        timed_rank(0, HISTOGRAM_THRESHOLD // 2),
        timed_rank(1, 1 + HISTOGRAM_THRESHOLD // 2),
    ]
    sent = []
    for r in ranks:
        head, cells, ends = prism_bench.runner._phase_head(
            r, None, None, None, None, 10**10
        )
        # A rank sends one (interval, bucket, count) triple per cell, at most 100
        # intervals of the 1,275 buckets its latencies span, whatever its ops.
        assert (len(cells) <= 3 * 100 * 1_275, ends) == (True, None)
        sent.append(
            prism_bench.runner._rank_phase(json.loads(json.dumps(head)), cells, ends)
        )
    phase = reduce_phase(ranks, 0)
    assert reduce_phase(sent, 0) == phase
    assert rank_details(sent) == rank_details(ranks)
    pooled = LogHistogram()
    by_interval: list[list[int]] = [[] for _ in range(100)]
    for r in ranks:
        assert r.op_ends_ns is not None and isinstance(r.latencies_ns, array)
        for end, latency in zip(r.op_ends_ns, r.latencies_ns):
            pooled.add(latency)
            by_interval[(end - 1) // (100 * MS)].append(latency)
    assert phase.latency.method == "log_histogram"
    assert (phase.latency.n, phase.latency.p50_ns, phase.latency.p99_ns) == (
        HISTOGRAM_THRESHOLD + 1,
        pooled.percentile(Fraction(1, 2)),
        pooled.percentile(Fraction(99, 100)),
    )

    def top(v: int | None) -> int | None:
        h = LogHistogram()
        if v is not None:
            h.add(v)
        return h.percentile(Fraction(1))

    series = phase.intervals
    assert series is not None
    assert series.ops == tuple(map(len, by_interval))
    ranked = [sorted(lat) for lat in by_interval]
    assert series.latency_p50_ns == tuple(
        top(nearest_rank(s, Fraction(1, 2))) for s in ranked
    )
    assert series.latency_p99_ns == tuple(
        top(nearest_rank(s, Fraction(99, 100))) for s in ranked
    )


@pytest.mark.parametrize(
    ("scenario", "p50_ns", "families"),
    [
        pytest.param(
            "data.read",
            50 * US,
            ["rate_per_interval", "ops_per_interval"],
            id="data_both_rates",
        ),
        pytest.param("data.read", 100 * MS + 1, [], id="median_op_over_width"),
        pytest.param("metadata.create", 50 * US, ["ops_per_interval"], id="ops_only"),
    ],
)
def test_interval_rate_rules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    p50_ns: int,
    families: list[str],
) -> None:
    """A data phase gets both interval rates, an op-judged one only ops, and a
    phase whose median op takes over `width_ns` neither, since its intervals would
    hold one op's bytes spread evenly. A data phase's byte rates are 25, 10, and 5
    kB/s, and the phase row holds the same p50s as its `metrics` rows, 10 kB/s and
    10 ops/s."""
    record = RunRecord.model_validate(run_two_ranks(tmp_path, monkeypatch))
    [phase] = record.phases
    phase = phase.model_copy(
        update={"latency": phase.latency.model_copy(update={"p50_ns": p50_ns})}
    )
    record = record.model_copy(update={"scenario": scenario, "phases": [phase]})
    summary = build_summary([record])
    rows = summary.metrics
    found = [m.family for m in rows if m.family.endswith("_interval")]
    assert list(dict.fromkeys(found)) == families
    assert [
        m.value
        for m in rows
        if m.family == "rate_per_interval" and m.statistic != "mean"
    ] == ([5000.0, 10000.0, 25000.0] if "rate_per_interval" in families else [])
    [row] = summary.phases
    assert (row.rate_per_interval_p50, row.ops_per_interval_p50) == (
        10000.0 if "rate_per_interval" in families else None,
        10.0 if "ops_per_interval" in families else None,
    )


@pytest.mark.parametrize(
    ("wall_ns", "width_ns", "intervals"),
    [
        pytest.param(1, 100 * MS, 1, id="one_ns"),
        pytest.param(102_400 * MS, 100 * MS, 1024, id="cap"),
        pytest.param(102_400 * MS + 1, 200 * MS, 513, id="cap_plus_1ns"),
        pytest.param(3_600 * 10**9, 3_600 * MS, 1000, id="one_hour"),
    ],
)
def test_width_widens_past_the_cap(wall_ns: int, width_ns: int, intervals: int) -> None:
    """The width is the narrowest multiple of 100 ms that splits the wall into at most
    1,024 intervals, and an op that ends at the wall counts in the last one."""
    rank = RankPhase(
        rank=0,
        name="ops",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=wall_ns,
        bytes=0,
        ops=1,
        latencies_ns=array("q", [1]),
        op_ends_ns=(wall_ns,),
    )
    series = reduce_phase([rank], 0).intervals
    assert series is not None
    assert (series.width_ns, len(series.ops), series.ops[-1]) == (
        width_ns,
        intervals,
        1,
    )


def test_events_at_an_interval_end_count_in_that_interval() -> None:
    """An EIO raised at exactly 100 ms counts in interval 0, by the rule of `ops`. A
    0 ns op of 100 bytes at the 300 ms wall credits the bucket just past the last
    interval, and its bytes count in interval 2 with the op."""
    clock = FakeClock()
    rec = Recorder(clock, rank=0, name="ops", kind=SpanKind.MEASURED, t0_ns=0)
    with pytest.raises(OSError), rec.op(0):
        clock.advance(100 * MS)
        raise OSError(errno.EIO, "planted")
    clock.advance(200 * MS)
    with rec.op(100):
        pass
    series = reduce_phase([rec.finish(clock.now_ns())], 0).intervals
    assert series is not None
    assert (series.ops, series.bytes, series.errors) == (
        (0, 0, 1),
        (0, 0, 100),
        {"EIO": (1, 0, 0)},
    )


@pytest.mark.parametrize(
    "ops",
    [
        100_000,
        # 3.65 s on CI, so the full population runs with the integration tests.
        pytest.param(1_000_000, marks=pytest.mark.integration),
    ],
)
def test_ops_over_an_hour_stay_capped(ops: int) -> None:
    """`ops` ops of 1 us, spread evenly over 1 h, with 1 byte in each 100 ms bucket,
    give 1,000 intervals of 3.6 s with `ops` / 1,000 ops and 36 bytes each, and the
    series adds under 96 KiB to the record. At 1,000,000 ops, one every 3.6 ms, the
    run holds the most op ends a phase of an hour keeps."""
    step = 3_600 * 10**9 // ops
    ends = tuple(range(step, 3_600 * 10**9 + 1, step))
    rank = RankPhase(
        rank=0,
        name="ops",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=3_600 * 10**9,
        bytes=36_000,
        ops=len(ends),
        latencies_ns=array("q", [US]) * len(ends),
        op_ends_ns=ends,
        bytes_per_interval=(1,) * 36_000,
    )
    series = reduce_phase([rank], 0).intervals
    assert series is not None
    assert (series.width_ns, len(ends)) == (3_600 * MS, ops)
    assert set(zip(series.ops, series.bytes, series.latency_p99_ns)) == {
        (ops // 1000, 36, US)
    }
    golden = RunRecord.model_validate_json(
        (TESTS / "golden" / "record_v1_ok.json").read_text()
    )
    base = golden.phases[1]
    doc = golden.model_copy(update={"phases": [base]})
    phase = base.model_copy(
        update={"intervals": IntervalRecord.model_validate(asdict(series))}
    )
    with_series = golden.model_copy(update={"phases": [phase]})
    grown = len(with_series.model_dump_json(indent=2)) - len(
        doc.model_dump_json(indent=2)
    )
    assert grown < 96 * 1024


BURST_ENDS = tuple(
    start + (i + 1) * span // (n + 1)
    for start, n, span in [
        *((k * 10**9, n, 10**9) for k, n in enumerate([30, 5, 5, 10, 10])),
        (5 * 10**9, 40, 500 * MS),
    ]
    for i in range(n)
)
"""The op ends of a 5.5 s rank: 30 in second 0, then 5, 5, 10, and 10 in seconds 1
to 4, and 40 in the last half second, none at a second's edge."""
STALL_ENDS = tuple(
    k * 10**9 + (i + 1) * 10**9 // (n + 1)
    for k, n in enumerate([30, 20, 20, 0, 0, 10])
    for i in range(n)
)
"""The op ends of a 6 s rank: 30 in second 0, 20 in each of seconds 1 and 2, none in
seconds 3 and 4, and 10 in second 5, none at a second's edge."""


def ops_rank(rank: int, wall_ns: int, ends: tuple[int, ...]) -> RankPhase:
    """Return a rank of `wall_ns` that ends one 1 us op at each of `ends`."""
    return RankPhase(
        rank=rank,
        name="ops",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=wall_ns,
        bytes=0,
        ops=len(ends),
        latencies_ns=array("q", [US]) * len(ends),
        op_ends_ns=ends,
    )


def serial_rank(*op_ns: int) -> RankPhase:
    """Return rank 0 running ops of `op_ns` back to back from 0, its phase ending
    with the last."""
    ends = tuple(accumulate(op_ns))
    return replace(ops_rank(0, ends[-1], ends), latencies_ns=array("q", op_ns))


BURST = [
    ops_rank(0, 5_500 * MS, (*BURST_ENDS, 3 * 10**9)),
    ops_rank(1, 5_500 * MS, BURST_ENDS),
]


@pytest.mark.parametrize(
    ("ranks", "skew_bound_ns", "steady"),
    [
        pytest.param(BURST, 0, 11.0, id="burst"),
        pytest.param(BURST, 10 * MS, 11.0, id="skew_of_10_ms"),
        pytest.param([ops_rank(0, 6 * 10**9, STALL_ENDS)], 0, 10.0, id="empty_seconds"),
        pytest.param(
            [serial_rank(*[10**9] * 8, 2 * 10**9)], 0, 1.0, id="one_second_ops"
        ),
        pytest.param([serial_rank(*[100 * MS] * 2100)], 0, 10.0, id="wide_intervals"),
        pytest.param([ops_rank(0, 5 * 10**9, ())], 0, 0.0, id="no_ops"),
    ],
)
def test_steady_op_rate_known_answer(
    ranks: list[RankPhase], skew_bound_ns: int, steady: float
) -> None:
    """In `burst`, two ranks of `BURST_ENDS`, rank 0 with one more op that ends at
    exactly 3 s, so it counts in second 2. Second 0 is the first tenth of the wall
    and the last half second is not full, so the rate is the lower median of 10,
    11, 20, and 20. A skew bound of exactly 10 ms keeps that rate. In
    `empty_seconds`, one rank of `STALL_ENDS`, whose seconds 3 and 4 end no op and
    count 0, so the rate is the lower median of 20, 20, 0, 0, and 10. In `one_second_ops`, one rank runs eight 1 s ops and then a 2 s op, so
    its median op takes exactly 1 s. Its seconds 1 to 9 end 1, 1, 1, 1, 1, 1, 1, 0,
    and 1 ops, so the rate is 1. In `wide_intervals`, one rank runs 100 ms ops in a
    row for 210 s. Its intervals are 300 ms wide and do not tile seconds, but each
    second ends 10 ops. In `no_ops`, a 5 s rank ends no op, so it has no median op
    to rule the rate out, and each of its seconds counts 0. `steady_gap` gives no
    reason for any of them."""
    phase = reduce_phase(ranks, skew_bound_ns)
    assert (phase.ops_steady_per_s, gap(phase)) == (steady, None)


@pytest.mark.parametrize(
    ("ranks", "skew_bound_ns", "reason"),
    [
        pytest.param(
            [replace(ops_rank(0, 5_500 * MS, BURST_ENDS), op_ends_ns=None)],
            0,
            "not recorded",
            id="no_intervals",
        ),
        pytest.param(
            [ops_rank(0, 1_999_999_999, (10**9, 1_500 * MS))],
            0,
            "the phase is under 2 s",
            id="no_second_past_tenth",
        ),
        pytest.param(
            [ops_rank(r, 5_500 * MS, BURST_ENDS) for r in range(2)],
            10_000_001,
            "the skew bound is over 10 ms",
            id="misaligned",
        ),
        pytest.param(
            [replace(ops_rank(0, 5_500 * MS, BURST_ENDS), op_ends_ns=None)],
            10_000_001,
            "the skew bound is over 10 ms",
            id="misaligned_without_intervals",
        ),
        pytest.param(
            [serial_rank(*[10 * 10**9] * 5)],
            0,
            "the median op takes over 1 s",
            id="ops_over_a_second",
        ),
        pytest.param(
            [serial_rank(10 * 10**9)],
            0,
            "the median op takes over 1 s",
            id="one_op_over_a_second",
        ),
    ],
)
def test_steady_op_rate_none(
    ranks: list[RankPhase], skew_bound_ns: int, reason: str
) -> None:
    """A phase without intervals, one under 2 s, whose only full second is its first
    tenth, and one whose ranks' seconds may sit over 10 ms apart have no steady op
    rate. Nor do phases whose median op, or one op, takes over 1 s, such as five
    10 s ops in a row, which end in 5 of 50 seconds, and one 10 s op. `steady_gap`
    names each one's reason, the skew bound first."""
    phase = reduce_phase(ranks, skew_bound_ns)
    assert (phase.ops_steady_per_s, gap(phase)) == (None, reason)


def gap(p: PhaseResult) -> str | None:
    """Return the `steady_gap` of phase `p`."""
    return steady_gap(
        p.skew_bound_ns,
        p.intervals is not None,
        p.latency.p50_ns,
        p.latency.max_ns,
        p.wall_ns,
    )


def test_old_records_have_no_intervals() -> None:
    """Records written before PRISM recorded intervals load with none, and their
    summary has no interval rows or rates."""
    paths = sorted((TESTS / "fixtures" / "gate-records").glob("*/*.json"))
    records = [RunRecord.model_validate_json(p.read_text()) for p in paths]
    summary = build_summary(records)
    assert {p.intervals is None for r in records for p in r.phases} == {True}
    assert summary.intervals == []
    assert not [m for m in summary.metrics if m.family.endswith("_interval")]
    assert len(records) == 11
