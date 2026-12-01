# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `log2-linear-32` latency histogram that every latency summary keeps: its
bucket bounds, its counts from a run and from each summary method, pooling, the
quantile bounds, its size at 1,000,000 latencies, and old records without it."""

from __future__ import annotations

import json
from array import array
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import ClassVar

import pytest
from support.fakes import as_is

from prism_bench.clock import FakeClock
from prism_bench.measure import RankPhase, Recorder, SpanKind
from prism_bench.record import LatencyRecord, RunRecord, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, Requirement, RunContext
from prism_bench.stats import (
    FioHistogram,
    LogHistogram,
    bucket_bounds,
    histogram_quantile,
    pool_histograms,
    reduce_phase,
)
from prism_bench.storage.cache import CachePolicy

TESTS = Path(__file__).resolve().parents[1]
SCHEDULE_NS = (5, 64, 65, 66, 1000, 1007, 1008, 10**9)


class ScheduleScenario:
    """One measured phase whose op k sleeps `SCHEDULE_NS[k]` on the run's clock."""

    name: ClassVar[str] = "test.schedule"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one sleep", synchronized=False, param_scale={}
    )
    Params = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("sleep", SpanKind.MEASURED, CachePolicy.AS_IS, len(SCHEDULE_NS))
        ]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for ns in SCHEDULE_NS:
            with rec.op(0):
                ctx.sleep(ns)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def latency_rank(
    rank: int, latencies: array[int] | LogHistogram | FioHistogram
) -> RankPhase:
    return RankPhase(
        rank=rank,
        name="read",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=10**9,
        bytes=0,
        ops=0,
        latencies_ns=latencies,
    )


def log_histogram(values: Sequence[int]) -> LogHistogram:
    h = LogHistogram()
    for v in values:
        h.add(v)
    return h


@pytest.mark.parametrize(
    ("latency_ns", "bucket", "bounds"),
    [
        (0, 0, (0, 0)),
        (63, 63, (63, 63)),
        (64, 64, (64, 65)),
        (127, 95, (126, 127)),
        (128, 96, (128, 131)),
        (1000, 190, (992, 1007)),
        (10**9, 827, (989_855_744, 1_006_632_959)),
        # One hour.
        (3_600 * 10**9, 1204, (3_573_412_790_272, 3_642_132_267_007)),
    ],
)
def test_bucket_scheme(latency_ns: int, bucket: int, bounds: tuple[int, int]) -> None:
    latency = reduce_phase([latency_rank(0, array("q", [latency_ns]))], 0).latency
    assert latency.histogram.counts == {bucket: 1}
    assert bucket_bounds(bucket) == bounds


def test_run_records_histogram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(REGISTRY, ScheduleScenario.name, f"{__name__}:ScheduleScenario")
    clock = FakeClock()
    code = run_job(
        ScheduleScenario.name,
        str(tmp_path),
        {},
        tmp_path / "out",
        environ={},
        clock=clock,
        sleep=clock.advance,
        prepare_cache=as_is,
    )
    [path] = (tmp_path / "out").glob("*.json")
    [phase] = json.loads(path.read_text())["phases"]
    assert code == 0
    assert phase["latency"]["histogram"] == {
        "scheme": "log2-linear-32",
        "counts": {"5": 1, "64": 2, "65": 1, "190": 2, "191": 1, "827": 1},
    }


@pytest.mark.parametrize(
    ("latencies", "counts"),
    [
        pytest.param(
            array("q", [64, 65, 66, 1000, 1004]),
            {64: 2, 65: 1, 190: 2},
            id="exact",
        ),
        # 1000 and 1004 sit in two buckets of the log histogram and one of the scheme.
        pytest.param(
            log_histogram([64, 65, 66, 1000, 1004]),
            {64: 2, 65: 1, 190: 2},
            id="log_histogram",
        ),
        # fio keys bin k of [1024, 2048) by 1032 + 16 k, so bins 0 and 1 share bucket
        # 192, [1024, 1055], and bin 2 is in bucket 193. Values below 128 are exact.
        pytest.param(
            FioHistogram({100: 3, 1032: 1, 1048: 2, 1064: 4}, 100, 1070, 9_000.0),
            {82: 3, 192: 3, 193: 4},
            id="fio_histogram",
        ),
    ],
)
def test_every_method_keeps_its_counts(
    latencies: array[int] | LogHistogram | FioHistogram, counts: dict[int, int]
) -> None:
    latency = reduce_phase([latency_rank(0, latencies)], 0).latency
    assert latency.histogram.counts == counts


def test_pooling_equals_pooled_latencies() -> None:
    a = [5, 64, 1000, 10**6]
    b = [65, 1004, 10**6 + 1, 10**9]
    alone_a = reduce_phase([latency_rank(0, array("q", a))], 0).latency.histogram
    alone_b = reduce_phase([latency_rank(1, log_histogram(b))], 0).latency.histogram
    both = reduce_phase(
        [latency_rank(0, array("q", a)), latency_rank(1, array("q", b))], 0
    ).latency.histogram
    expected = {5: 1, 64: 2, 190: 2, 509: 2, 827: 1}
    assert pool_histograms([alone_a.counts, alone_b.counts]) == both.counts == expected


# The exact nearest-rank latencies of 1 to n are 500, 990, and 1000.
@pytest.mark.parametrize(
    ("n", "p", "bounds"),
    [
        pytest.param(1000, Fraction(1, 2), (496, 503), id="p50"),
        pytest.param(1000, Fraction(99, 100), (976, 991), id="p99"),
        pytest.param(1000, Fraction(1), (992, 1007), id="max"),
        pytest.param(99, Fraction(99, 100), None, id="p99_n99"),
    ],
)
def test_quantile_bounds(n: int, p: Fraction, bounds: tuple[int, int] | None) -> None:
    latency = reduce_phase([latency_rank(0, array("q", range(1, n + 1)))], 0).latency
    assert histogram_quantile(latency.histogram.counts, p) == bounds


def test_million_latencies_stay_small() -> None:
    """The worst case from 1 us to 1 s holds a latency in every bucket."""
    lows = [bucket_bounds(b)[0] for b in range(190, 828)]
    latencies = (array("q", lows) * (10**6 // len(lows) + 1))[: 10**6]
    latency = reduce_phase([latency_rank(0, latencies)], 0).latency
    assert (latency.n, len(latency.histogram.counts)) == (10**6, 638)
    golden = RunRecord.model_validate_json(
        (TESTS / "golden" / "record_v1_ok.json").read_text()
    )
    with_histogram = LatencyRecord.model_validate(asdict(latency))
    without = with_histogram.model_copy(update={"histogram": None})

    def size(record: LatencyRecord) -> int:
        phase = golden.phases[1].model_copy(update={"latency": record})
        doc = golden.model_copy(update={"phases": [phase]})
        return len(doc.model_dump_json(indent=2))

    assert size(with_histogram) - size(without) < 16 * 1024


def test_old_records_load_without_histograms() -> None:
    records = sorted((TESTS / "fixtures" / "gate-records").glob("*/*.json"))
    found = set()
    for path in records:
        for phase in RunRecord.model_validate_json(path.read_text()).phases:
            directions = (phase.directions or {}).values()
            for latency in (
                phase.latency,
                phase.onset_latency,
                *(d.latency for d in directions),
            ):
                found.add(latency.histogram)
    assert (len(records), found) == (11, {None})
