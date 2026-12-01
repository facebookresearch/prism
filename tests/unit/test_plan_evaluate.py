# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`evaluate`: aggregation over repeats, the inconclusive reasons, the phase a
neighbor job's criterion reads, record selection by `job_id`, the `records`
result of a repeat without an `ok` record, the semantics `fail` result, the A/B
ratio with its confound checks over the repeats' mix, the A/B difference of the
two sides' aggregates, the QoS cap judged against the plan's or the site's cap or
else the one the job ran under, the overall verdict with its exit code, a `hazards.` criterion on `ok` and failed runs, the fields
of a `semantics.` criterion and its inconclusive reasons, and the `--json`
criteria entries of a matrix job, one per cell."""

import copy
import json
import re
from array import array
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import timedelta
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pytest
import yaml
from support import report_oracle as oracle
from support.records import (
    AS_IS,
    COLD,
    GIT_2_39,
    GIT_2_43,
    WARM,
    fio_top_bin_doc,
    make_phase,
    make_record,
    ran_job,
    with_facts,
    with_tools,
)

from prism_bench.cli import main
from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind
from prism_bench.evidence import (
    ALLOCATION_HINT,
    CLIENT_MODULES,
    EFFECTIVE_CPUS_UNKNOWN,
)
from prism_bench.measure import RankPhase, SpanKind
from prism_bench.plan import JobSpec, QualificationPlan, evaluate, expand
from prism_bench.plan.evaluate import (
    Confounds,
    client_keys,
    confounds,
    differing_keys,
    op_count_straggler,
    over_report,
    phase_caveats,
    planned_records,
)
from prism_bench.plan.expand import apply_profile, load_plan
from prism_bench.record import (
    AppendOutcome,
    CacheInfo,
    CopyOffload,
    ErrorInfo,
    LatencyRecord,
    ModuleIdentity,
    NeighborEffect,
    NodeFacts,
    NodeMount,
    PhaseHazards,
    PhaseRecord,
    RunRecord,
    SemanticsCheck,
    ToolIdentity,
)
from prism_bench.report import render_text
from prism_bench.sites.profile import MountSpec, SiteProfile, load_site
from prism_bench.stats import FioHistogram, LogHistogram, reduce_phase
from prism_bench.summary import build_summary, criterion_cells, missing_jobs
from prism_bench.toolchain import tools_digest

RECORDS = Path(__file__).resolve().parents[1] / "fixtures" / "records"
LOCAL_SITE = load_site(Path(__file__).resolve().parents[2] / "sites" / "local.yaml")
BASE = with_facts(
    RunRecord.model_validate_json((RECORDS / "rate-10gbps.json").read_text())
)
GBPS_9 = {"metric": "throughput_bps", "op": ">=", "value": 9, "unit": "GB/s"}
P99_20MS = {"metric": "latency.p99_ns", "op": "<=", "value": 20, "unit": "ms"}
HERD_500 = {"metric": "herd_ratio", "op": "<=", "value": 500, "unit": "ratio"}


def plan_doc(*criteria: dict[str, Any], repeat: int = 3) -> dict[str, Any]:
    """A plan with one data.write job `w` whose phase and params match the BASE
    record."""
    return {
        "schema": "prism.plan/v1",
        "name": "eval",
        "intent": "judge one data.write job",
        "targets": {"a": "/mnt/fixture"},
        "jobs": [
            {
                "name": "w",
                "scenario": "data.write",
                "target": "a",
                "ranks": 1,
                "repeat": repeat,
                "params": {"file_size": 10_000_000, "files_per_rank": 1000},
            }
        ],
        "criteria": [
            {"job": "w", "phase": "write-10000000", "aggregate": "median", **c}
            for c in criteria
        ],
    }


def make_plan(*criteria: dict[str, Any], repeat: int = 3) -> QualificationPlan:
    return QualificationPlan.model_validate(plan_doc(*criteria, repeat=repeat))


def only_spec(plan: QualificationPlan) -> JobSpec:
    [planned] = expand(plan)
    return planned.spec


def job_ids(plan: QualificationPlan) -> list[str]:
    return [spec.job_id for _, _, spec in expand(plan)]


def record(
    job_id: str,
    minute: int = 0,
    status: str = "ok",
    params: dict[str, Any] | None = None,
    client_idle: bool | None = None,
    **phase: Any,
) -> RunRecord:
    """BASE as the record of `job_id`, with run_id `<job_id>-<minute>`, finished
    `minute` minutes later, with `status`, `params`, `client_idle`, and the phase
    fields in `phase`; a `latency` or `onset_latency` dict updates that block."""
    p = BASE.phases[0]
    for block in ("latency", "onset_latency"):
        if block in phase:
            phase[block] = getattr(p, block).model_copy(update=phase[block])
    return BASE.model_copy(
        update={
            "run_id": f"{job_id}-{minute}",
            "job_id": job_id,
            "status": status,
            "params": BASE.params if params is None else params,
            "client_idle": client_idle,
            "finished_at": BASE.finished_at + timedelta(minutes=minute),
            "phases": [p.model_copy(update=phase)],
        }
    )


@pytest.mark.parametrize(
    ("aggregate", "rates", "observed", "verdict"),
    [
        ("median", [9.5e9, 8.8e9, 10.1e9], 9.5e9, "pass"),
        ("min", [9.5e9, 8.8e9, 10.1e9], 8.8e9, "fail"),
        ("max", [9.5e9, 8.8e9, 10.1e9], 10.1e9, "pass"),
        ("median", [9.5e9, 8.8e9, 10.1e9, 9.0e9], 9.0e9, "pass"),
    ],
)
def test_aggregate(
    aggregate: str, rates: list[float], observed: float, verdict: str
) -> None:
    plan = make_plan({**GBPS_9, "aggregate": aggregate}, repeat=len(rates))
    records = [record(i, throughput_bps=b) for i, b in zip(job_ids(plan), rates)]
    result = evaluate(plan, records).results[0]
    assert (result.observed, result.verdict, result.reason) == (observed, verdict, None)


def test_upper_bound_holds_at_equality() -> None:
    plan = make_plan({**P99_20MS, "value": 12.5}, repeat=1)
    records = [record(i, latency={"p99_ns": 12_500_000}) for i in job_ids(plan)]
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == (
        12_500_000.0,
        "pass",
        None,
    )


WIDE_START = {
    "wall_ns": 10_000_000_000,
    "skew_bound_ns": 2_000_000,
    "first_op_offset_max_ns": 0,
    "onset_latency": {"p50_ns": 1_000_000},
    "latency": {"p50_ns": 100_000},
}
WIDE = ("inconclusive", "start window wider than op")
PASS = ("pass", None)
EFFECT = NeighborEffect(
    covered=True,
    slowdown_p99=1.5,
    throughput_retained=0.8,
    neighbor_bps=1e9,
    baseline_drift=0.05,
    qos_cap_ratio=None,
)
CONTENDED = {"role": "victim", "pass_": "contended"}
_RANK0 = BASE.phases[0].per_rank[0]
# BASE's phase as two ranks under a 1 s stonewall, where rank 1 ran out of work at
# 0.5 s.
ONE_OF_TWO_OUT = {
    "stonewall_ns": 1_000_000_000,
    "exhausted_ranks": 1,
    "world_size": 2,
    "per_rank": [
        _RANK0,
        _RANK0.model_copy(update={"rank": 1, "duration_ns": 500_000_000}),
    ],
}
# BASE writes with O_DIRECT, so the backend sees every byte its phase counts.
BACKEND_10GB = {"server_observed_bytes": 10_000_000_000}


@pytest.mark.parametrize(
    ("criterion", "update", "good", "any_"),
    [
        pytest.param(
            GBPS_9, None, *[("inconclusive", "missing record")] * 2, id="missing"
        ),
        pytest.param(
            GBPS_9,
            {"status": "failed"},
            *[("inconclusive", "run failed")] * 2,
            id="failed",
        ),
        pytest.param(
            GBPS_9,
            {"status": "skipped"},
            *[("inconclusive", "run skipped")] * 2,
            id="skipped",
        ),
        pytest.param(
            GBPS_9,
            {"timing_quality": "degraded"},
            ("inconclusive", "degraded timing"),
            PASS,
            id="degraded",
        ),
        pytest.param(
            P99_20MS,
            {"latency": {"p99_ns": None}},
            *[("inconclusive", "null metric")] * 2,
            id="null",
        ),
        pytest.param(
            GBPS_9,
            ONE_OF_TWO_OUT,
            *[("inconclusive", "work exhausted")] * 2,
            id="exhausted",
        ),
        pytest.param(
            GBPS_9,
            {**ONE_OF_TWO_OUT, "timing_quality": "degraded"},
            ("inconclusive", "degraded timing"),
            ("inconclusive", "work exhausted"),
            id="degraded-and-exhausted",
        ),
        pytest.param(HERD_500, WIDE_START, WIDE, PASS, id="herd-wide"),
        pytest.param(
            HERD_500,
            {**WIDE_START, "skew_bound_ns": 0, "first_op_offset_max_ns": 2_000_000},
            WIDE,
            PASS,
            id="herd-late-first-op",
        ),
        pytest.param(P99_20MS, WIDE_START, PASS, PASS, id="latency-exempt"),
        pytest.param(
            {"metric": "onset_latency.p99_ns", "op": "<=", "value": 1000, "unit": "ms"},
            WIDE_START,
            WIDE,
            PASS,
            id="onset-wide",
        ),
        pytest.param(
            HERD_500,
            {**WIDE_START, "onset_latency": {"p50_ns": 20_000_000}},
            PASS,
            PASS,
            id="herd-onset-20ms",
        ),
        pytest.param(
            HERD_500,
            {**WIDE_START, "onset_latency": {"p50_ns": 4_000_000}},
            PASS,
            PASS,
            id="herd-window-equal",
        ),
        pytest.param(
            HERD_500,
            {**WIDE_START, "onset_latency": {"p50_ns": 3_000_000}},
            WIDE,
            PASS,
            id="herd-window-3ms",
        ),
        pytest.param(
            GBPS_9, {**WIDE_START, "params": {"hot": True}}, WIDE, PASS, id="hot-rate"
        ),
        pytest.param(
            P99_20MS,
            {**WIDE_START, "params": {"hot": True}},
            PASS,
            PASS,
            id="hot-latency-exempt",
        ),
        pytest.param(
            GBPS_9,
            {
                **WIDE_START,
                "onset_latency": {"p50_ns": 20_000_000},
                "params": {"hot": True},
            },
            WIDE,
            PASS,
            id="hot-long-onset",
        ),
        pytest.param(
            GBPS_9,
            {**WIDE_START, "first_op_offset_max_ns": None, "params": {"hot": True}},
            WIDE,
            PASS,
            id="hot-null-offset",
        ),
        pytest.param(GBPS_9, WIDE_START, PASS, PASS, id="cold-rate"),
        pytest.param(
            HERD_500,
            {"onset_latency": {"p50_ns": None}},
            WIDE,
            PASS,
            id="herd-null-onset",
        ),
        pytest.param(
            GBPS_9,
            {"kind": SpanKind.WARMUP},
            *[("inconclusive", "null metric")] * 2,
            id="warmup-phase",
        ),
        pytest.param(
            GBPS_9,
            {"name": "write-1"},
            *[("inconclusive", "null metric")] * 2,
            id="no-phase",
        ),
        pytest.param(
            GBPS_9,
            {"sweep_nodes": [0]},
            *[("inconclusive", "null metric")] * 2,
            id="sweep-phase",
        ),
        pytest.param(
            GBPS_9,
            {
                **CONTENDED,
                "neighbor_effect": EFFECT.model_copy(update={"baseline_drift": 0.2}),
            },
            ("inconclusive", "baseline drift"),
            PASS,
            id="baseline-drift",
        ),
        pytest.param(
            GBPS_9,
            {"client_idle": False},
            ("inconclusive", "client not idle"),
            PASS,
            id="client-not-idle",
        ),
        pytest.param(
            GBPS_9, {**CONTENDED, "neighbor_effect": EFFECT}, PASS, PASS, id="no-cap"
        ),
        pytest.param(
            GBPS_9,
            {**BACKEND_10GB, "bytes": 10_500_000_001},
            ("inconclusive", "backend over-report"),
            PASS,
            id="over-report",
        ),
        pytest.param(
            GBPS_9,
            {**BACKEND_10GB, "bytes": 10_500_000_000},
            PASS,
            PASS,
            id="backend-at-limit",
        ),
        pytest.param(
            GBPS_9,
            {**BACKEND_10GB, "server_observed_bytes": 0},
            ("inconclusive", "backend over-report"),
            PASS,
            id="backend-saw-nothing",
        ),
        pytest.param(
            P99_20MS,
            {**BACKEND_10GB, "bytes": 20_000_000_000},
            PASS,
            PASS,
            id="over-report-latency-exempt",
        ),
    ],
)
def test_inconclusive_reasons(
    criterion: dict[str, Any],
    update: dict[str, Any] | None,
    good: tuple[str, str | None],
    any_: tuple[str, str | None],
) -> None:
    # `params` in `update` go to the plan's job, so every repeat ran them. `hot`
    # is a data.read param that needs `layout=shared`, so such a job reads.
    extra = None if update is None else update.get("params")
    renamed: dict[str, Any] = {} if extra is None else {"name": "read-10000000"}
    for timing, expected in [("good", good), ("any", any_)]:
        doc = plan_doc({**criterion, "timing": timing})
        if extra is not None:
            job = doc["jobs"][0]
            params = {**job["params"], "layout": "shared", **extra}
            job |= {"scenario": "data.read", "params": params}
            doc["criteria"][0]["phase"] = "read-10000000"
        plan = QualificationPlan.model_validate(doc)
        specs = [p.spec for p in expand(plan)]
        records = [ran_job(record(s.job_id, **renamed), s) for s in specs[:2]]
        if update is not None:
            fields = {k: v for k, v in update.items() if k != "params"}
            third = record(specs[2].job_id, **fields, **renamed)
            records.append(ran_job(third, specs[2]))
        result = evaluate(plan, records).results[0]
        assert (result.verdict, result.reason) == expected, timing


HOT, ALL, GLOBAL = {"hot": True}, {"assign": "all"}, {"assign": "global"}
ONCE, TWICE = {"iterations": 1}, {"iterations": 2}


@pytest.mark.parametrize(
    ("scenario", "io_mode", "durability", "cache", "params", "expected"),
    [
        pytest.param("fio.job", "direct", None, AS_IS, {}, True, id="direct-fio"),
        pytest.param("fio.job", None, None, AS_IS, {}, None, id="fio-mixed"),
        pytest.param("data.read", "direct", "fsync", WARM, HOT, True, id="direct-hot"),
        pytest.param("data.read", "buffered", "none", COLD, {}, True, id="cold-read"),
        pytest.param("data.read", "buffered", "fsync", WARM, {}, None, id="warm-read"),
        pytest.param("data.read", "buffered", "fsync", COLD, HOT, None, id="hot-read"),
        pytest.param("data.read", "buffered", "none", COLD, ALL, None, id="all-read"),
        pytest.param(
            "data.read", "buffered", "none", COLD, GLOBAL, True, id="global-read"
        ),
        pytest.param("data.read", "buffered", "fsync", None, {}, None, id="no-cache"),
        pytest.param(
            "checkpoint.torch_load", "buffered", "none", COLD, ONCE, True, id="load"
        ),
        pytest.param(
            "checkpoint.dcp_load", "buffered", "none", COLD, TWICE, None, id="reload"
        ),
        pytest.param(
            "checkpoint.torch_save", "buffered", "none", COLD, {}, None, id="no-sync"
        ),
        pytest.param(
            "checkpoint.torch_save", "buffered", "fsync", COLD, TWICE, True, id="synced"
        ),
        pytest.param(
            "checkpoint.torch_save", "buffered", "fsync", AS_IS, {}, True, id="save"
        ),
        pytest.param("data.write", "buffered", "fsync", AS_IS, {}, True, id="write"),
        pytest.param("data.write", "buffered", "close", AS_IS, {}, None, id="close"),
        pytest.param(
            "workflow.untar", "buffered", "fsync", AS_IS, {}, True, id="untar-synced"
        ),
        pytest.param(
            "workflow.tar", "buffered", "fsync", COLD, {}, True, id="tar-synced"
        ),
        pytest.param(
            "agent.session", "buffered", "fsync", COLD, {}, None, id="two-way"
        ),
        pytest.param("metadata.create", None, None, COLD, {}, None, id="no-data"),
    ],
)
def test_over_report_populations(
    scenario: str,
    io_mode: Literal["buffered", "direct"] | None,
    durability: Literal["fsync", "close", "none"] | None,
    cache: CacheInfo | None,
    params: dict[str, Any],
    expected: bool | None,
) -> None:
    """A phase whose backend saw 0 of its bytes over-reports only where the backend
    sees every byte it counts: under direct IO, or buffered on a scenario that
    counts one direction, its writes ended by fsync or its reads after a cold cache
    in a run without `hot` or `assign=all` whose ops read each file once."""
    phase = make_phase([(0, 10**9, 10**9, 10)], cache=cache, server_observed_bytes=0)
    record = make_record(
        phase,
        scenario=scenario,
        params=params,
        io_mode=io_mode,
        durability=durability,
    )
    assert over_report(record, phase) is expected


# Rank tuples are (rank, duration_ns, bytes, ops); both ranks start together and
# write 10 GB in all over a 1 s wall, 10 GB/s.
SPREAD = [(0, 700_000_000, 5 * 10**9, 70), (0, 10**9, 5 * 10**9, 100)]
EQUAL = [(0, 10**9, 5 * 10**9, 100), (0, 10**9, 5 * 10**9, 100)]


@pytest.mark.parametrize(
    ("ranks", "skew_bound_ns", "caveats", "judged"),
    [
        pytest.param(
            SPREAD, 100_000, ("imbalanced",), ("pass", 1e10, None), id="spread"
        ),
        pytest.param(
            EQUAL,
            100_000_000,
            ("degraded timing",),
            ("inconclusive", None, "degraded timing"),
            id="degraded",
        ),
    ],
)
def test_finish_imbalance_alone_is_judged(
    ranks: list[tuple[int, int, int, int]],
    skew_bound_ns: int,
    caveats: tuple[str, ...],
    judged: tuple[str, float | None, str | None],
) -> None:
    # spread: the ranks finish 30 percent of the wall apart under good timing, so
    # concurrency_ratio is about 0.7 and the rate is still judged. degraded: equal
    # durations, but a 10 percent skew bound alone puts concurrency_ratio near
    # 0.82, and only `degraded timing` shows.
    phase = make_phase(ranks, name="write-10000000", skew_bound_ns=skew_bound_ns)
    assert phase.concurrency_ratio < 0.9
    plan = make_plan(GBPS_9, repeat=1)
    result = evaluate(plan, [ran_job(make_record(phase), only_spec(plan))]).results[0]
    assert phase_caveats(phase) == caveats
    assert (result.verdict, result.observed, result.reason) == judged


def test_copy_not_offloaded_alone_is_judged() -> None:
    phase = make_phase([(0, 10**9, 10**10, 1000)], name="write-10000000")
    plan = make_plan(GBPS_9, repeat=1)
    spec = only_spec(plan)
    for offloaded, caveats in ((False, ("copy not offloaded",)), (True, ())):
        offload = CopyOffload(
            copy_calls=1 if offloaded else 0,
            copy_errors=0,
            write_bytes=0 if offloaded else phase.bytes,
            client_share=0.0 if offloaded else 1.0,
            fallback_nodes=[] if offloaded else [0],
            offloaded=offloaded,
        )
        measured = phase.model_copy(update={"copy_offload": offload})
        [result] = evaluate(plan, [ran_job(make_record(measured), spec)]).results
        assert phase_caveats(measured) == caveats
        assert (result.verdict, result.observed, result.reason) == ("pass", 1e10, None)

    metrics = Path(__file__).resolve().parents[2] / "docs/metrics.md"
    assert "The caveat alone does not fail the run or reject a criterion." in (
        metrics.read_text()
    )


STRAGGLER_1_2 = {"metric": "straggler_ratio", "op": "<=", "value": 1.2, "unit": "ratio"}
EXHAUSTED = ("inconclusive", None, "work exhausted")


@pytest.mark.parametrize(
    ("ranks", "stonewall_ns", "caveats", "judged"),
    [
        pytest.param(
            [(0, 500_000_000, 5 * 10**9, 50)] * 2,
            10**9,
            (),
            [("pass", 2e10, None), ("pass", 1.0, None)],
            id="every-rank-even",
        ),
        pytest.param(
            [(0, 350_000_000, 5 * 10**9, 35), (0, 500_000_000, 5 * 10**9, 50)],
            10**9,
            ("imbalanced",),
            [("pass", 2e10, None), ("fail", 500 / 350, None)],
            id="every-rank-spread",
        ),
        pytest.param(
            [(0, 500_000_000, 5 * 10**9, 50), (0, 10**9, 5 * 10**9, 100)],
            10**9,
            ("work exhausted",),
            [EXHAUSTED, EXHAUSTED],
            id="one-rank",
        ),
        pytest.param(
            [(0, 10**9, 5 * 10**9, 100), (0, 1_250_000_000, 5 * 10**9, 5)],
            10**9,
            (),
            [("fail", 8e9, None), ("pass", 1.0, None)],
            id="no-rank",
        ),
        pytest.param(
            [(0, 500_000_000, 5 * 10**9, 50), (0, 625_000_000, 5 * 10**9, 50)],
            None,
            ("imbalanced",),
            [("pass", 1.6e10, None), ("fail", 1.25, None)],
            id="no-stonewall",
        ),
    ],
)
def test_phase_whose_every_rank_ran_out_is_fixed_work(
    ranks: list[tuple[int, int, int, int]],
    stonewall_ns: int | None,
    caveats: tuple[str, ...],
    judged: list[tuple[str, float | None, str | None]],
) -> None:
    """Two ranks run, and under a 1 s stonewall a rank that took under 1 s ran
    out of work. When both ran out, the phase takes the fixed-work caveats, and
    its 20 GB/s is judged. Even finishes give no caveat, and a concurrency_ratio
    of 0.7 gives `imbalanced`. When one ran out, the phase is `work exhausted`.
    When the stonewall stopped both, the concurrency_ratio of 0.8 that one long
    last op leaves gives no caveat. When both ran out, the straggler_ratio
    criterion is judged on durations as for fixed work, so ranks that took 0.35 s
    and 0.5 s fail it at 1.43, where their op counts would read 1.0. Only the
    phase where one rank ran out leaves it inconclusive. Without a stonewall,
    ranks that took 0.5 s and 0.625 s fail it at 1.25. Their 16 GB/s passes, and
    their concurrency_ratio of 0.8 gives `imbalanced`."""
    phase = make_phase(ranks, name="write-10000000", stonewall_ns=stonewall_ns)
    plan = make_plan(GBPS_9, STRAGGLER_1_2, repeat=1)
    results = evaluate(plan, [ran_job(make_record(phase), only_spec(plan))]).results
    assert phase_caveats(phase) == caveats
    assert [(r.verdict, r.observed, r.reason) for r in results] == judged


def test_older_record_of_ranks_that_ran_out_stays_inconclusive() -> None:
    """Ranks of 0.35 s and 0.5 s under a 1 s stonewall both ran out. A record
    written now stores their duration ratio, 1.43, which fails STRAGGLER 1.2. A
    record written before the runner stored that ratio holds the op-count ratio
    1.0 there, which says nothing about speed, so the criterion is inconclusive
    with `work exhausted` rather than passing at 1.0. The summary phase row of
    each shows the number its record holds."""
    ranks = [(0, 350_000_000, 5 * 10**9, 35), (0, 500_000_000, 5 * 10**9, 50)]
    phase = make_phase(ranks, name="write-10000000", stonewall_ns=10**9)
    older = phase.model_copy(update={"straggler_ratio": 1.0})
    plan = make_plan(STRAGGLER_1_2, repeat=1)
    seen = []
    for p in (phase, older):
        record = ran_job(make_record(p), only_spec(plan))
        [result] = evaluate(plan, [record]).results
        [row] = build_summary([record]).phases
        seen.append(
            (result.verdict, result.observed, result.reason, row.straggler_ratio)
        )
    assert seen == [
        ("fail", 500 / 350, None, 500 / 350),
        ("inconclusive", None, "work exhausted", 1.0),
    ]


def test_op_count_straggler_without_duration_loads() -> None:
    phase = make_phase([(0, 500_000_000, 4096, 1)], stonewall_ns=10**9)
    assert op_count_straggler(phase.model_copy(update={"per_rank": []})) is False


@pytest.mark.parametrize(
    ("durations", "exhausted", "caveats", "judged"),
    [
        pytest.param(
            (10**9, 10**9),
            0,
            (),
            [("pass", 1e10, None), ("pass", 1.0, None)],
            id="none-out",
        ),
        pytest.param(
            (10**9, 500_000_000),
            1,
            ("work exhausted",),
            [EXHAUSTED, EXHAUSTED],
            id="one-out",
        ),
        pytest.param(
            (350_000_000, 500_000_000),
            2,
            ("imbalanced",),
            [("pass", 2e10, None), ("fail", 500 / 350, None)],
            id="both-out",
        ),
    ],
)
def test_rank_without_work_never_counts(
    durations: tuple[int, int],
    exhausted: int,
    caveats: tuple[str, ...],
    judged: list[tuple[str, float | None, str | None]],
) -> None:
    """Three ranks run under a 1 s stonewall, and rank 2 had no work, so it ends
    after 1 us with no op and never counts in `exhausted_ranks`. When ranks 0 and
    1 run to the stonewall, no rank ran out and both criteria are judged. When
    rank 1 runs out at 0.5 s, the phase is `work exhausted`. When both run out, at
    0.35 s and 0.5 s, every rank ended before the stonewall, so the phase takes
    the fixed-work caveats, `imbalanced` for a concurrency_ratio of 0.7, its
    20 GB/s is judged, and its straggler_ratio of 0.5 s over 0.35 s fails. The
    report oracle gives the same caveats."""
    ranks = [(0, d, 5 * 10**9, d // 10**7) for d in durations] + [(0, 1_000, 0, 0)]
    phase = make_phase(
        ranks, name="write-10000000", stonewall_ns=10**9, without_work={2}
    )
    plan = make_plan(GBPS_9, STRAGGLER_1_2, repeat=1)
    results = evaluate(plan, [ran_job(make_record(phase), only_spec(plan))]).results
    doc = phase.model_dump(mode="json")
    assert (phase.exhausted_ranks, phase_caveats(phase), oracle._caveats(doc)) == (
        exhausted,
        caveats,
        list(caveats),
    )
    assert [(r.verdict, r.observed, r.reason) for r in results] == judged


@pytest.mark.parametrize(
    ("world_size", "caveats"),
    [
        pytest.param(1, (), id="every-rank-out"),
        pytest.param(2, ("work exhausted",), id="one-of-two-out"),
    ],
)
def test_ranks_whose_ops_ended_before_the_stonewall_are_fixed_work(
    world_size: int, caveats: tuple[str, ...]
) -> None:
    """Every rank ends at 1.1 s under a 1 s stonewall, past it because of the
    `fsync_dir` sync after its ops, and one rank's ops ended before it. When that
    is the only rank, the phase did fixed work and gets no caveat. When a second
    rank ran to the stonewall, the phase is `work exhausted`."""
    ranks = [(0, 1_100_000_000, 5 * 10**9, 100)] * world_size
    phase = make_phase(ranks, name="create", stonewall_ns=10**9).model_copy(
        update={"exhausted_ranks": 1}
    )
    assert phase_caveats(phase) == caveats


def test_neighbor_job_reads_victim_contended() -> None:
    doc = plan_doc(GBPS_9, {**GBPS_9, "metric": "neighbor_effect.neighbor_bps"})
    job = doc["jobs"][0]
    job["params"]["duration_s"] = 1
    job |= {"ranks": 2, "neighbor": {"ranks": 1, "scenario": "data.write"}}
    plan = QualificationPlan.model_validate(doc)
    p = BASE.phases[0]
    passes = [
        p.model_copy(update={"role": role, "pass_": pass_, "throughput_bps": bps})
        for role, pass_, bps in [
            ("victim", "quiet_pre", 5e9),
            ("neighbor", "contended", 1e9),
            ("victim", "contended", 9.5e9),
            ("victim", "quiet_post", 5e9),
        ]
    ]
    passes[2] = passes[2].model_copy(update={"neighbor_effect": EFFECT})
    records = [ran_job(BASE, p.spec, phases=passes) for p in expand(plan)]
    results = evaluate(plan, records).results
    assert [(r.observed, r.verdict) for r in results] == [
        (9.5e9, "pass"),
        (1e9, "fail"),
    ]


BELOW_CAP = ("inconclusive", "neighbor below cap")
BELOW = ["neighbor below cap"]


def neighbor_doc(*criteria: dict[str, Any], cap: float | None = None) -> dict[str, Any]:
    """`plan_doc` with job `w` beside a one-rank data.write neighbor capped at
    `cap`."""
    doc = plan_doc(*criteria)
    job = doc["jobs"][0]
    job["params"]["duration_s"] = 1
    neighbor: dict[str, Any] = {"ranks": 1, "scenario": "data.write"}
    if cap is not None:
        neighbor["qos_cap_bps"] = cap
    job |= {"ranks": 2, "neighbor": neighbor}
    return doc


def neighbor_record(spec: JobSpec, neighbor_bps: float, ran_under: float) -> RunRecord:
    """The record of `spec` on its target whose neighbor ran at `neighbor_bps`
    under a QoS cap of `ran_under`, which its `qos_cap_ratio` caches."""
    effect = EFFECT.model_copy(
        update={"neighbor_bps": neighbor_bps, "qos_cap_ratio": neighbor_bps / ran_under}
    )
    contended: dict[str, Any] = {**CONTENDED, "neighbor_effect": effect}
    r = record(spec.job_id, **contended)
    assert isinstance(spec.target, str)
    path = {"path_template": spec.target, "path": spec.target}
    return ran_job(r, spec, target=r.target.model_copy(update=path))


def capped_site(**caps: float) -> SiteProfile:
    """LOCAL_SITE with a mount per plan target name in `caps`, at that QoS cap."""
    mounts = {
        name: MountSpec(path=f"/mnt/{name}", qos_cap_bps=cap)
        for name, cap in caps.items()
    }
    return LOCAL_SITE.model_copy(update={"mounts": mounts})


@pytest.mark.parametrize(
    ("plan_cap", "site_cap", "neighbor_bps", "expected"),
    [
        pytest.param(1e9, None, 0.8e9, BELOW_CAP, id="raised"),
        pytest.param(1e9, None, 0.9e9, ("pass", None), id="raised-reached"),
        pytest.param(None, 1e9, 0.5e9, BELOW_CAP, id="site"),
    ],
)
def test_qos_cap_ratio(
    plan_cap: float | None,
    site_cap: float | None,
    neighbor_bps: float,
    expected: tuple[str, str | None],
) -> None:
    """The neighbor is judged against the cap the plan declares now, so a record
    that ran under an old 0.8 GB/s cap does not reach a raised 1 GB/s one. Judged
    without its site, a plan without a cap keeps the cap the job ran under, here
    the site mount's."""
    plan = QualificationPlan.model_validate(neighbor_doc(GBPS_9, cap=plan_cap))
    site = None if site_cap is None else capped_site(a=site_cap)
    ran_under = site_cap or 0.8e9
    records = [
        neighbor_record(s, neighbor_bps, ran_under) for *_, s in expand(plan, site)
    ]
    result = evaluate(plan, records).results[0]
    assert (result.verdict, result.reason) == expected


@pytest.mark.parametrize(
    ("neighbor_bps", "site_cap", "with_site", "without_site"),
    [
        pytest.param(0.76e9, 1e9, BELOW_CAP, PASS, id="raised"),
        pytest.param(0.6e9, 0.6e9, PASS, BELOW_CAP, id="lowered"),
    ],
)
def test_report_site_cap(
    neighbor_bps: float,
    site_cap: float,
    with_site: tuple[str, str | None],
    without_site: tuple[str, str | None],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With `--site`, `prism report --plan` judges the neighbor of a plan with no
    cap against the site's cap now. Without it, the record's `qos_cap_ratio` to
    the 0.8 GB/s cap it ran under decides: 0.95 for `raised`, 0.75 for `lowered`."""
    doc = neighbor_doc(GBPS_9)
    plan_file, site_file = tmp_path / "plan.yaml", tmp_path / "site.yaml"
    plan_file.write_text(yaml.safe_dump(doc))
    site = capped_site(a=site_cap)
    site_file.write_text(yaml.safe_dump(site.model_dump(mode="json", by_alias=True)))
    out = tmp_path / "records"
    out.mkdir()
    for *_, spec in expand(QualificationPlan.model_validate(doc), site):
        r = neighbor_record(spec, neighbor_bps, 0.8e9)
        (out / f"{spec.job_id}.json").write_text(r.model_dump_json())
    for argv, expected in (
        (["--site", str(site_file)], with_site),
        ([], without_site),
    ):
        main(["report", str(out), "--plan", str(plan_file), *argv, "--json"])
        [c] = json.loads(capsys.readouterr().out)["criteria"]
        assert (c["verdict"], c["reason"]) == expected


@pytest.mark.parametrize("source", ["site", "plan"])
@pytest.mark.parametrize(
    ("cap", "code"),
    [
        pytest.param(1e9, 0, id="valid"),
        pytest.param(0.0, 2, id="zero"),
        pytest.param(-1e9, 2, id="negative"),
        pytest.param(float("nan"), 2, id="nan"),
        pytest.param(float("inf"), 2, id="inf"),
    ],
)
def test_report_rejects_a_cap_that_no_rate_divides(
    source: str,
    cap: float,
    code: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A QoS cap that is not finite and above 0, on a site mount or on a plan's
    neighbor, fails `prism report --plan --site` with kind `validation` before any
    record is judged. A healthy neighbor at 1 GB/s under a valid 1 GB/s cap
    passes."""
    site = capped_site(a=1e9)
    site_doc = site.model_dump(mode="json", by_alias=True)
    plan_doc = neighbor_doc(GBPS_9)
    records = tmp_path / "records"
    records.mkdir()
    for *_, spec in expand(QualificationPlan.model_validate(plan_doc), site):
        r = neighbor_record(spec, 1e9, 1e9)
        (records / f"{spec.job_id}.json").write_text(r.model_dump_json())
    if source == "site":
        site_doc["mounts"]["a"]["qos_cap_bps"] = cap
    else:
        plan_doc["jobs"][0]["neighbor"]["qos_cap_bps"] = cap
    plan_file, site_file = tmp_path / "plan.yaml", tmp_path / "site.yaml"
    plan_file.write_text(yaml.safe_dump(plan_doc))
    site_file.write_text(yaml.safe_dump(site_doc))
    argv = ["report", str(records), "--plan", str(plan_file), "--site", str(site_file)]
    assert main([*argv, "--json"]) == code
    doc = json.loads(capsys.readouterr().out)
    if code == 0:
        assert doc["verdict"] == "pass"
    else:
        assert doc["error"]["kind"] == "validation"
        where = "mounts.a.MountSpec" if source == "site" else "jobs[0].neighbor"
        locs = [d["loc"] for d in doc["error"]["details"]]
        assert f"{where}.qos_cap_bps" in locs


def test_report_site_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An invalid site lists its errors on stderr before the error line, with
    or without `--plan`, since `--site` also checks CPU policy readings."""
    site = tmp_path / "site.yaml"
    site.write_text("schema: prism.site/v1\nname: x\nscheduler: local\n")
    rate = str(RECORDS / "rate-10gbps.json")
    assert main(["report", rate, "--site", str(site), "--json"]) == 2
    doc = json.loads(capsys.readouterr().out)
    assert (doc["error"]["kind"], doc["error"]["message"]) == (
        "validation",
        "site profile has 2 errors",
    )
    plan = Path(__file__).resolve().parents[2] / "examples/plans/local-smoke.yaml"
    assert main(["report", rate, "--plan", str(plan), "--site", str(site)]) == 2
    assert capsys.readouterr().err == (
        "mounts: Field required\nlaunch: Field required\n"
        "prism: error: site profile has 2 errors\n"
    )
    # A plan valid alone but invalid on the site lists its error before the line.
    two = tmp_path / "two.yaml"
    two.write_text(
        "schema: prism.plan/v1\nname: two\nintent: list target\n"
        "targets: {a: null, b: null}\n"
        "jobs: [{name: w, scenario: data.write, target: [a, b], ranks: 2,"
        " params: {file_size: 1MiB, duration_s: 1}}]\ncriteria: []\n"
    )
    same = tmp_path / "same.yaml"
    same.write_text(
        "schema: prism.site/v1\nname: same\nscheduler: local\n"
        "mounts: {a: /mnt/x, b: /mnt/x}\n"
        "launch: {command: '{bin} launch --ranks {ranks} -- {prism}',"
        " ranks_per_node: null}\ncache_drop: null\n"
        "access: {via: local, workdir: ~/prism-work}\n"
        "limits: {max_nodes: 1, max_job_minutes: 60, max_node_hours: 24}\n"
    )
    assert main(["report", rate, "--plan", str(two), "--site", str(same)]) == 2
    assert capsys.readouterr().err == (
        "jobs[0].target: a target list needs two distinct paths\n"
        "prism: error: plan has 1 error\n"
    )


def test_report_quick_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report --plan --profile quick` judges the record of the job that
    `plan expand --profile quick` wrote, whose `duration_s: 30` gives it another
    job id. Without `--profile`, the plan's job keeps its default id, which no
    record has. `--profile` without `--plan` is a usage error raised before any
    record loads, so a record path that does not exist gets it, not a read error."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump(plan_doc(GBPS_9, repeat=1)))
    expand_argv = ["plan", "expand", str(plan), "--out", str(tmp_path), "--json"]
    assert main([*expand_argv, "--profile", "quick"]) == 0
    [job] = json.loads(capsys.readouterr().out)["jobs"]
    spec = JobSpec.model_validate_json(Path(job["path"]).read_text())
    quick = tmp_path / "quick.json"
    quick.write_text(record(spec.job_id, params=spec.params).model_dump_json())
    argv = ["report", str(quick), "--plan", str(plan), "--json"]
    assert main([*argv, "--profile", "quick"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(c["observed"], c["verdict"]) for c in doc["criteria"]] == [(1e10, "pass")]
    assert doc["missing_jobs"] == []
    assert main(argv) == 5
    doc = json.loads(capsys.readouterr().out)
    assert [(c["metric"], c["verdict"], c["reason"]) for c in doc["criteria"]] == [
        ("throughput_bps", "inconclusive", "missing record"),
        ("records", "inconclusive", "missing record"),
    ]
    assert doc["missing_jobs"] == [
        {
            "job_id": "7913ee923262",
            "job": "w",
            "repeat_index": 0,
            "scenario": "data.write",
            "target": "a",
            "ranks": 1,
            "params": {"file_size": [10000000], "files_per_rank": 1000},
        }
    ]
    missing = str(tmp_path / "missing.json")
    assert main(["report", missing, "--profile", "quick", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "usage",
            "message": "--profile needs --plan",
            "rank": None,
            "details": [],
        }
    }


def test_site_cap_per_side() -> None:
    """Each side of an A/B neighbor job is judged against the cap of its own
    target's mount: 0.6 GB/s reaches target `a`'s 0.5 GB/s cap, but not baseline
    `b`'s 1 GB/s cap."""
    doc = neighbor_doc(AB_1_1)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    site = capped_site(a=0.5e9, b=1e9)
    records = []
    for p in expand(plan, site):
        r = neighbor_record(p.spec, 0.6e9, 0.6e9)
        bps = 12e9 if p.target == "a" else 10e9
        phase = r.phases[0].model_copy(update={"throughput_bps": bps})
        records.append(r.model_copy(update={"phases": [phase]}))
    assert evaluate(plan, records).verdict == "pass"
    [result] = evaluate(plan, records, site).results
    assert (result.verdict, result.reason) == BELOW_CAP


@pytest.mark.parametrize(
    ("plan_cap", "site_cap", "expected"),
    [
        pytest.param(None, None, (None, []), id="ran-under"),
        pytest.param(1e9, None, ("neighbor below cap", BELOW), id="raised"),
        pytest.param(None, 1e9, ("neighbor below cap", BELOW), id="site"),
    ],
)
def test_comparison_cap(
    plan_cap: float | None,
    site_cap: float | None,
    expected: tuple[str | None, list[str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`prism report --out` judges a comparison's neighbors against the cap the
    criterion uses, the plan's, else the `--site` mount's, so neighbors that
    reached their old 0.8 GB/s cap fall below a raised 1 GB/s one on both sides,
    and the reasons agree with the criterion."""
    doc = neighbor_doc(AB_1_1, cap=plan_cap)
    doc["targets"]["b"] = "/mnt/b"
    plan_file, records = tmp_path / "plan.yaml", tmp_path / "records"
    plan_file.write_text(yaml.safe_dump(doc))
    records.mkdir()
    site_args = []
    if site_cap is not None:
        site = capped_site(a=site_cap, b=site_cap)
        dumped = site.model_dump(mode="json", by_alias=True)
        (tmp_path / "site.yaml").write_text(yaml.safe_dump(dumped))
        site_args = ["--site", str(tmp_path / "site.yaml")]
    for p in expand(QualificationPlan.model_validate(doc)):
        r = neighbor_record(p.spec, 0.8e9, 0.8e9)
        path = f"/mnt/{p.target}"
        phase = r.phases[0].model_copy(
            update={"throughput_bps": 12e9 if p.target == "a" else 10e9}
        )
        target = r.target.model_copy(update={"path_template": path, "path": path})
        r = r.model_copy(update={"phases": [phase], "target": target})
        (records / f"{p.spec.job_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(records), "--plan", str(plan_file), *site_args]
    main([*argv, "--out", str(out), "--json"])
    [criterion] = json.loads(capsys.readouterr().out)["criteria"]
    summary = json.loads((out / "summary.json").read_text())
    [row] = [r for r in summary["comparisons"] if r["metric"] == "throughput_bps"]
    found = (row["baseline_reasons"], row["target_reasons"])
    reason, reasons = expected
    assert (criterion["reason"], *found) == (reason, reasons, reasons)


FCNTL_VIOLATED = SemanticsCheck(
    property="fcntl_exclusion", promised=True, checked=100, violations=1, example=None
)
FCNTL_TIMED_OUT = FCNTL_VIOLATED.model_copy(update={"violations": 0, "timed_out": 1})


@pytest.mark.parametrize(
    ("first", "second", "results"),
    [
        pytest.param(
            ("ok", 9.5e9),
            ("failed", 8.8e9),
            [("pass", None, 9.5e9)],
            id="ok-then-failed",
        ),
        pytest.param(
            ("ok", 9.5e9), ("ok", 8.8e9), [("fail", None, 8.8e9)], id="ok-twice"
        ),
        pytest.param(
            ("failed", 9.5e9),
            ("failed", 9.5e9),
            [("inconclusive", "run failed", None)] * 2,
            id="failed-only",
        ),
        pytest.param(
            ("violated", 9.5e9),
            ("ok", 9.5e9),
            [("pass", None, 9.5e9), ("fail", "promised property violated", None)],
            id="violated-then-ok",
        ),
        pytest.param(
            ("timed_out", 9.5e9),
            ("ok", 9.5e9),
            [
                ("pass", None, 9.5e9),
                ("inconclusive", "promised property inconclusive", None),
            ],
            id="timed-out-then-ok",
        ),
        pytest.param(
            ("violated_and_timed_out", 9.5e9),
            ("ok", 9.5e9),
            [("pass", None, 9.5e9), ("fail", "promised property violated", None)],
            id="violated-and-timed-out-then-ok",
        ),
        pytest.param(
            ("unchecked", 9.5e9),
            ("held", 9.5e9),
            [("pass", None, 9.5e9)],
            id="unchecked-then-held",
        ),
        pytest.param(
            ("unpromised", 9.5e9),
            ("ok", 9.5e9),
            [("pass", None, 9.5e9)],
            id="unpromised-then-ok",
        ),
        pytest.param(
            ("mismatch", 9.5e9),
            ("ok", 9.5e9),
            [("pass", None, 9.5e9), ("fail", "verify mismatch", None)],
            id="mismatch-then-ok",
        ),
        pytest.param(
            ("ok", 9.5e9),
            ("mismatch", 9.5e9),
            [("pass", None, 9.5e9), ("fail", "verify mismatch", None)],
            id="ok-then-mismatch",
        ),
        pytest.param(
            ("mismatch", 9.5e9),
            ("mismatch", 9.5e9),
            [
                ("inconclusive", "run failed", None),
                ("inconclusive", "run failed", None),
                ("fail", "verify mismatch", None),
            ],
            id="mismatch-only",
        ),
        pytest.param(
            ("rank_lost", 9.5e9),
            ("ok", 9.5e9),
            [("pass", None, 9.5e9)],
            id="rank-lost-then-ok",
        ),
    ],
)
def test_record_selection(
    first: tuple[str, float],
    second: tuple[str, float],
    results: list[tuple[str, str | None, float | None]],
) -> None:
    plan = make_plan(GBPS_9, repeat=1)
    [job_id] = job_ids(plan)
    records = []
    for minute, (status, bps) in enumerate([first, second]):
        r = record(job_id, minute, status, throughput_bps=bps)
        if status == "violated":
            r = r.model_copy(update={"status": "failed", "semantics": [FCNTL_VIOLATED]})
        if status in ("timed_out", "violated_and_timed_out"):
            checks = [FCNTL_TIMED_OUT]
            if status == "violated_and_timed_out":
                checks.append(FCNTL_VIOLATED)
            r = r.model_copy(update={"status": "failed", "semantics": checks})
        if status == "unchecked":
            unchecked = FCNTL_VIOLATED.model_copy(
                update={"checked": 0, "violations": 0}
            )
            r = r.model_copy(update={"status": "failed", "semantics": [unchecked]})
        if status == "held":
            held = FCNTL_VIOLATED.model_copy(update={"violations": 0})
            r = r.model_copy(update={"status": "ok", "semantics": [held]})
        if status == "unpromised":
            unpromised = FCNTL_VIOLATED.model_copy(update={"promised": False})
            r = r.model_copy(update={"status": "ok", "semantics": [unpromised]})
        if status in ("mismatch", "rank_lost"):
            mismatch = status == "mismatch"
            kind = ErrorKind.VERIFY_MISMATCH if mismatch else ErrorKind.RANK_LOST
            error = ErrorInfo(kind=kind, message="rank 0 failed", rank=0)
            r = r.model_copy(update={"status": "failed", "error": error})
        records.append(r)
    verdict = evaluate(plan, records)
    assert [(r.verdict, r.reason, r.observed) for r in verdict.results] == results
    assert verdict.verdict == results[-1][0]
    if first == ("ok", 9.5e9):
        assert evaluate(plan, records[:1]).verdict == "pass"


LOST_EIO = ErrorInfo(
    kind=ErrorKind.IO_ERROR,
    message="write EIO; rank 2 also failed, rank_lost: lost rank 2",
    rank=1,
)
"""An earlier EIO whose words a later loss changed, which keeps the kind."""
PASSED = ("pass", None, 9.5e9)
"""The criterion's result on the passing retry."""


def attempt(job_id: str, minute: int, how: str) -> RunRecord:
    """The record of one attempt of `job_id`, finished `minute` minutes in, at
    9.5 GB/s: `ok` with every finding at rank 0, or one whose findings did not
    all reach rank 0 (`findings_complete` false) as `how` names it."""
    r = record(job_id, minute, throughput_bps=9.5e9)
    r = r.model_copy(update={"findings_complete": True})
    failed: dict[str, Any] = {"status": "failed", "findings_complete": False}
    mismatch = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="bad bytes", rank=1)
    skip = ErrorInfo(kind=ErrorKind.MISSING_DEPENDENCY, message="no fio", rank=0)
    conflict = ErrorInfo(kind=ErrorKind.CONTEXT_CONFLICT, message="one node", rank=0)
    warm = ErrorInfo(kind=ErrorKind.CACHE_NOT_COLD, message="still cached", rank=1)
    updates: dict[str, dict[str, Any]] = {
        "ok": {},
        "lost-eio": {**failed, "error": LOST_EIO},
        "pending": {"findings_complete": False, "teardown": "pending"},
        "mismatch": {**failed, "error": mismatch},
        "violated": {**failed, "error": LOST_EIO, "semantics": [FCNTL_VIOLATED]},
        "skip-before": {
            **failed,
            "status": "skipped",
            "error": skip,
            "phases": [],
        },
        "refused-before": {**failed, "error": conflict, "phases": []},
        "skip-in-preparation": {
            **failed,
            "status": "skipped",
            "error": warm,
            "phases": [],
        },
        "skip-before-complete": {"status": "skipped", "error": skip, "phases": []},
        "refused-before-complete": {
            "status": "failed",
            "error": conflict,
            "phases": [],
        },
        "skip-after": {**failed, "status": "skipped", "error": skip},
        "unknown": {"status": "failed", "error": LOST_EIO, "findings_complete": None},
        "complete": {"status": "failed", "error": LOST_EIO},
    }
    return r.model_copy(update=updates[how])


@pytest.mark.parametrize(
    ("hows", "results"),
    [
        pytest.param(
            ["lost-eio", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    (
                        "unsettled: job {job}: io_error: write EIO; rank 2 also failed, "
                        "rank_lost: lost rank 2"
                    ),
                    None,
                ),
            ],
            id="eio-a-loss-reworded-then-ok",
        ),
        pytest.param(
            ["pending"],
            [
                PASSED,
                ("inconclusive", "unsettled: job {job}: ok, teardown pending", None),
            ],
            id="ok-pending",
        ),
        pytest.param(
            ["lost-eio", "lost-eio", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    (
                        "unsettled: job {job}: io_error: write EIO; rank 2 also failed, "
                        "rank_lost: lost rank 2; 1 more"
                    ),
                    None,
                ),
            ],
            id="two-then-ok",
        ),
        pytest.param(
            ["mismatch", "ok"],
            [PASSED, ("fail", "verify mismatch", None)],
            id="mismatch-and-a-loss-then-ok",
        ),
        pytest.param(
            ["violated", "lost-eio", "ok"],
            [PASSED, ("fail", "promised property violated", None)],
            id="violation-and-a-loss-beside-another-loss",
        ),
        pytest.param(
            ["skip-before", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    "unsettled: job {job}: missing_dependency: no fio",
                    None,
                ),
            ],
            id="skip-before-any-phase-then-ok",
        ),
        pytest.param(
            ["refused-before", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    "unsettled: job {job}: context_conflict: one node",
                    None,
                ),
            ],
            id="refused-before-any-phase-then-ok",
        ),
        pytest.param(
            ["skip-in-preparation", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    "unsettled: job {job}: cache_not_cold: still cached",
                    None,
                ),
            ],
            id="skip-in-cache-preparation-then-ok",
        ),
        pytest.param(
            ["skip-before-complete", "ok"],
            [PASSED],
            id="skip-before-any-phase-with-every-finding-then-ok",
        ),
        pytest.param(
            ["refused-before-complete", "ok"],
            [PASSED],
            id="refused-before-any-phase-with-every-finding-then-ok",
        ),
        pytest.param(
            ["skip-after", "ok"],
            [
                PASSED,
                (
                    "inconclusive",
                    "unsettled: job {job}: missing_dependency: no fio",
                    None,
                ),
            ],
            id="skip-after-a-phase-then-ok",
        ),
        pytest.param(["unknown", "ok"], [PASSED], id="no-field-then-ok"),
        pytest.param(["complete", "ok"], [PASSED], id="complete-loss-then-ok"),
    ],
)
def test_incomplete_findings_leave_the_cell_unsettled(
    hows: list[str], results: list[tuple[str, str | None, float | None]]
) -> None:
    """A record that says not every rank's findings reached rank 0 leaves its cell
    `inconclusive` with an `unsettled` `verify` result beside a passing retry,
    whatever its kind and words, a usage error or a skip before any phase or in
    cache preparation included, and also as the copy written with `teardown`
    `pending`. A known defect fails the cell instead, and a record without the
    field, or whose findings all came, a refusal before any phase included,
    gives no such result, so the retry settles it."""
    plan = make_plan(GBPS_9, repeat=1)
    [job_id] = job_ids(plan)
    records = [attempt(job_id, minute, how) for minute, how in enumerate(hows)]
    verdict = evaluate(plan, records)
    expected = [
        (v, None if why is None else why.format(job=job_id), observed)
        for v, why, observed in results
    ]
    assert [(r.verdict, r.reason, r.observed) for r in verdict.results] == expected


SITE_MOUNTS = {
    "A": ("/s1/a", "tmpfs", 12e9),
    "B": ("/s2/a", "btrfs", 1e9),
    "A-path-btrfs": ("/s1/a", "btrfs", 1e9),
    "A-violated": ("/s1/a", "tmpfs", 12e9),
}
"""Each mount of plan target `a`: its path, its `fs_type`, and the rate its
records hold, 12 GB/s passing the 11 GB/s criterion and 1 GB/s failing it.
`A-violated` records also hold a promised violation."""
SPLIT = [
    ("throughput_bps", "inconclusive", "split target"),
    ("records", "inconclusive", "split target"),
]
ON_A = [
    ("throughput_bps", "inconclusive", "missing record"),
    (
        "records",
        "inconclusive",
        "job e66046d560d3: record ran target 1 at /s1/a, job runs /s2/a",
    ),
]
"""The results on site B when only site A's records cover repeats 1 and 2."""
PASS_11 = [("throughput_bps", "pass", None)]


@pytest.mark.parametrize(
    ("runs", "site", "results", "missing"),
    [
        pytest.param({"A": 3, "B": 1}, "/s2/a", ON_A, [1, 2], id="on-b"),
        pytest.param({"A": 3, "B": 1}, "/s1/a", PASS_11, [], id="on-a"),
        pytest.param({"A": 3, "B": 1}, None, SPLIT, [], id="no-site"),
        pytest.param(
            {"B": 3}, "/s2/a", [("throughput_bps", "fail", None)], [], id="b-alone"
        ),
        pytest.param(
            {"A-violated": 3, "B": 3},
            "/s2/a",
            [("throughput_bps", "fail", None)],
            [],
            id="violation-on-a",
        ),
        pytest.param({"A": 3, "A-path-btrfs": 1}, "/s1/a", SPLIT, [], id="one-path"),
    ],
)
def test_records_of_another_site_never_count(
    runs: dict[str, int],
    site: str | None,
    results: list[tuple[str, str, str | None]],
    missing: list[int],
) -> None:
    """Plan target `a` mounted by two sites: `runs` gives the repeats each mount
    ran. With a `--site` mount, only that mount's records count for the verdict,
    its semantics, and `missing_jobs`, so site B's one repeat beside site A's
    three leaves two missing, with a reason that names site A's path, and site
    A's violation never fails site B. Without a mount, or when two filesystems share the site's path,
    records of two `target_key`s make every result on `a` `split target`."""
    plan = make_plan(
        {"metric": "throughput_bps", "op": ">=", "value": 11, "unit": "GB/s"}
    )
    profile = None
    if site is not None:
        profile = LOCAL_SITE.model_copy(update={"mounts": {"a": site}})
    planned = expand(plan, profile, require_paths=False)
    records = []
    for name, count in runs.items():
        path, fs_type, bps = SITE_MOUNTS[name]
        mount = {"path_template": path, "path": path, "fs_type": fs_type}
        checks = [FCNTL_VIOLATED] if name == "A-violated" else []
        records += [
            ab_record(p.spec.job_id, bps, mount, "host-a").model_copy(
                update={"semantics": checks}
            )
            for p in planned[:count]
        ]
    found = evaluate(plan, records, profile).results
    assert [(r.metric, r.verdict, r.reason) for r in found] == results
    by_job = planned_records(profile, planned, records)
    assert [m["repeat_index"] for m in missing_jobs(planned, by_job)] == missing


def _params(**update: Any) -> Callable[[RunRecord], RunRecord]:
    return lambda r: r.model_copy(update={"params": {**r.params, **update}})


def _ranks(n: int) -> Callable[[RunRecord], RunRecord]:
    return lambda r: r.model_copy(
        update={"ranks": r.ranks.model_copy(update={"world_size": n})}
    )


def _neighbor(**update: Any) -> Callable[[RunRecord], RunRecord]:
    def edit(r: RunRecord) -> RunRecord:
        assert r.neighbor is not None
        return r.model_copy(update={"neighbor": r.neighbor.model_copy(update=update)})

    return edit


def _as_is(r: RunRecord) -> RunRecord:
    return r


def _failed(r: RunRecord) -> RunRecord:
    return r.model_copy(update={"status": "failed"})


NEIGHBOR_PLAN = neighbor_doc(GBPS_9, cap=None)
NEIGHBOR_PLAN["jobs"][0]["repeat"] = 1
NEIGHBOR_PLAN["criteria"][0]["timing"] = "any"
QUICK_PLAN = apply_profile(make_plan(GBPS_9, repeat=1), "quick").model_dump(
    mode="json", by_alias=True
)
SCRATCH = LOCAL_SITE.model_copy(update={"mounts": {"a": MountSpec(path="$SCRATCH/a")}})
NO_RECORD = ("throughput_bps", "inconclusive", "missing record")
HELD: list[tuple[str, str, str | None]] = [("throughput_bps", "pass", None)]


@pytest.mark.parametrize(
    ("doc", "site", "edits", "reason"),
    [
        pytest.param(plan_doc(GBPS_9, repeat=1), None, [_as_is], None, id="unchanged"),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_ranks(2)],
            "record ran 2 ranks, plan expands 1",
            id="ranks",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_params(files_per_rank=500)],
            "record ran params files_per_rank=500, plan expands files_per_rank=1000",
            id="params",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [lambda r: r.model_copy(update={"scenario": "data.read"})],
            "record ran scenario data.read, plan expands data.write",
            id="scenario",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [lambda r: r.model_copy(update={"target_list": ["/mnt/fixture", "/b"]})],
            "record ran 2 targets, plan expands 1",
            id="target-list",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_params(block_size="2MiB")],
            "record ran params block_size=2097152, plan expands block_size=1048576",
            id="default-changed",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_params(file_size="10MB", block_size="1MiB")],
            None,
            id="bytes-as-text-and-default-written",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_params(**BASE.params, durability="fsync", seed=0)],
            None,
            id="every-default-written",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_failed, _as_is],
            None,
            id="retry",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_as_is, _ranks(2)],
            None,
            id="later-wrong-work-never-replaces",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            None,
            [_ranks(2), _params(files_per_rank=500)],
            "record ran params files_per_rank=500, plan expands files_per_rank=1000",
            id="latest-wrong-work-named",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            SCRATCH,
            [_as_is],
            None,
            id="site-path-with-var",
        ),
        pytest.param(
            plan_doc(GBPS_9, repeat=1),
            SCRATCH,
            [_ranks(4)],
            "record ran 4 ranks, plan expands 1",
            id="site-path-wrong-ranks",
        ),
        pytest.param(QUICK_PLAN, None, [_as_is], None, id="run-profile"),
        pytest.param(
            QUICK_PLAN,
            None,
            [_params(duration_s=300)],
            "record ran params duration_s=300.0, plan expands duration_s=30.0",
            id="run-profile-left-out",
        ),
        pytest.param(NEIGHBOR_PLAN, None, [_as_is], None, id="neighbor-unchanged"),
        pytest.param(
            NEIGHBOR_PLAN,
            None,
            [lambda r: r.model_copy(update={"neighbor": None})],
            "record ran no neighbor, plan expands neighbor data.write",
            id="neighbor-dropped",
        ),
        pytest.param(
            NEIGHBOR_PLAN,
            None,
            [_neighbor(ranks=2, placement="same_nodes")],
            'record ran neighbor ranks=2, placement="same_nodes", plan expands '
            'ranks=1, placement="separate_nodes"',
            id="neighbor-fields",
        ),
        pytest.param(
            NEIGHBOR_PLAN,
            None,
            [_neighbor(params={"file_size": "1MiB"})],
            "record ran neighbor params file_size=[1048576], plan expands "
            "file_size=[67108864]",
            id="neighbor-params",
        ),
        pytest.param(
            NEIGHBOR_PLAN,
            None,
            [_neighbor(target=["/x", "/y"])],
            "record ran neighbor on 2 targets, plan expands the victim's target",
            id="neighbor-targets",
        ),
        pytest.param(
            NEIGHBOR_PLAN,
            None,
            [_neighbor(qos_cap_bps=1e9, target=None)],
            None,
            id="neighbor-cap-is-no-work",
        ),
    ],
)
def test_record_must_run_the_planned_work(
    doc: dict[str, Any],
    site: SiteProfile | None,
    edits: list[Callable[[RunRecord], RunRecord]],
    reason: str | None,
) -> None:
    """A record counts for its job only when it ran the job's work: the scenario,
    rank count, params as the scenario's model reads them, number of targets, and
    neighbor. Each of `edits` turns a record of the one job into one more record,
    a minute after the last. A record that ran other work never counts, even when
    it is the latest, so the job stays missing and the cell's `records` result
    names the first field that differs in the latest such record. Paths, `$VAR`
    in a site's mount, the QoS cap, byte sizes written as text, and defaults left
    out or written are no part of the work."""
    plan = QualificationPlan.model_validate(doc)
    [planned] = expand(plan, site, require_paths=False)
    spec = planned.spec
    path = {"path_template": spec.target, "path": spec.target}
    victim: dict[str, Any] = CONTENDED if spec.neighbor else {}
    good = ran_job(record(spec.job_id, **victim), spec)
    good = good.model_copy(update={"target": good.target.model_copy(update=path)})
    records = [
        edit(good).model_copy(
            update={
                "run_id": f"r{i}",
                "finished_at": good.finished_at + timedelta(minutes=i),
            }
        )
        for i, edit in enumerate(edits)
    ]
    found = evaluate(plan, records, site).results
    expected: list[tuple[str, str, str | None]] = HELD
    if reason is not None:
        expected = [
            NO_RECORD,
            ("records", "inconclusive", f"job {spec.job_id}: {reason}"),
        ]
    assert [(r.metric, r.verdict, r.reason) for r in found] == expected
    missing = missing_jobs([planned], planned_records(site, [planned], records))
    assert [m["job_id"] for m in missing] == ([] if reason is None else [spec.job_id])


def mounted(**paths: str) -> SiteProfile:
    """LOCAL_SITE with a mount at each of `paths` by plan target name."""
    return LOCAL_SITE.model_copy(update={"mounts": paths})


TWO_TARGETS = plan_doc(GBPS_9, repeat=1)
TWO_TARGETS["targets"] = {"a": None, "b": "/plan/b"}
TWO_TARGETS["jobs"][0] |= {"target": ["a", "b"], "ranks": 2}
NEIGHBOR_ON_C = copy.deepcopy(NEIGHBOR_PLAN)
NEIGHBOR_ON_C["targets"] = {"a": None, "c": None}
NEIGHBOR_ON_C["jobs"][0]["neighbor"]["target"] = "c"
AB = mounted(a="/m/a", b="/m/b")
ENV = mounted(a="$SCRATCH/a", b="$SCRATCH/b")
AC = mounted(a="/m/a", c="/m/c")


def _reordered(r: RunRecord) -> RunRecord:
    assert r.target_list is not None
    return r.model_copy(update={"target_list": r.target_list[::-1]})


@pytest.mark.parametrize(
    ("doc", "ran_on", "edit", "site", "reason"),
    [
        pytest.param(TWO_TARGETS, AB, _as_is, AB, None, id="healthy"),
        pytest.param(
            TWO_TARGETS,
            AB,
            _as_is,
            mounted(a="/m/a", b="/m/c"),
            "record ran target 2 at /m/b, job runs /m/c",
            id="second-differs",
        ),
        pytest.param(
            TWO_TARGETS,
            AB,
            _as_is,
            mounted(a="/m/d", b="/m/b"),
            "record ran target 1 at /m/a, job runs /m/d",
            id="first-differs",
        ),
        pytest.param(
            TWO_TARGETS,
            AB,
            _reordered,
            AB,
            "record ran target 1 at /m/b, job runs /m/a",
            id="reordered",
        ),
        pytest.param(TWO_TARGETS, AB, _as_is, None, None, id="no-site"),
        pytest.param(
            TWO_TARGETS,
            mounted(a="/m/a"),
            _as_is,
            mounted(a="/m/a"),
            None,
            id="plan-path",
        ),
        pytest.param(
            TWO_TARGETS,
            AB,
            _as_is,
            mounted(a="/m/a"),
            "record ran target 2 at /m/b, job runs /plan/b",
            id="plan-path-differs",
        ),
        pytest.param(TWO_TARGETS, ENV, _as_is, ENV, None, id="env"),
        pytest.param(
            TWO_TARGETS,
            ENV,
            _as_is,
            mounted(a="$SCRATCH/a", b="$WORK/b"),
            "record ran target 2 at $SCRATCH/b, job runs $WORK/b",
            id="env-differs",
        ),
        pytest.param(
            TWO_TARGETS,
            AB,
            lambda r: r.model_copy(update={"target_list": ["/m/a"]}),
            mounted(a="/m/a", b="/m/c"),
            "record ran 1 target, plan expands 2",
            id="count-differs",
        ),
        pytest.param(NEIGHBOR_ON_C, AC, _as_is, AC, None, id="neighbor"),
        pytest.param(
            NEIGHBOR_ON_C,
            AC,
            _as_is,
            mounted(a="/m/a", c="/m/e"),
            "record ran neighbor target 1 at /m/c, job runs /m/e",
            id="neighbor-differs",
        ),
    ],
)
def test_record_must_run_the_sites_targets(
    doc: dict[str, Any],
    ran_on: SiteProfile,
    edit: Callable[[RunRecord], RunRecord],
    site: SiteProfile | None,
    reason: str | None,
) -> None:
    """A record of the one job as it ran on site `ran_on`, then `edit`, counts on
    `site` only when its target list, and its neighbor's, hold the paths the job
    runs on `site`, in order and as templates, a site's mount else the plan's own
    path. Without `site` it counts on any path. A record on other targets never
    counts, so the job stays missing and the cell's `records` result names the
    first entry that differs, or the target count, as `work_mismatch` gives it."""
    plan = QualificationPlan.model_validate(doc)
    [ran] = expand(plan, ran_on)
    [planned] = expand(plan, site, require_paths=False)
    assert ran.spec.job_id == planned.spec.job_id
    victim: dict[str, Any] = CONTENDED if ran.spec.neighbor else {}
    records = [edit(ran_job(record(ran.spec.job_id, **victim), ran.spec))]
    found = evaluate(plan, records, site).results
    expected: list[tuple[str, str, str | None]] = HELD
    if reason is not None:
        why = f"job {planned.spec.job_id}: {reason}"
        expected = [NO_RECORD, ("records", "inconclusive", why)]
    assert [(r.metric, r.verdict, r.reason) for r in found] == expected
    missing = missing_jobs([planned], planned_records(site, [planned], records))
    assert len(missing) == (reason is not None)


def test_report_binds_every_target_to_the_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report --plan --site` counts a record of target list `/m/a,/m/b`
    on the site that mounts plan targets `a` and `b` there, and on a site that
    mounts either elsewhere reports the job missing, naming the target. Its
    summary.json then holds the record unselected with that reason in
    `wrong_work`, so no table counts its numbers."""
    plan = QualificationPlan.model_validate(TWO_TARGETS)
    [ran] = expand(plan, AB)
    targets = [
        BASE.target.model_copy(update={"path_template": p}) for p in ("/m/a", "/m/b")
    ]
    r = ran_job(record(ran.spec.job_id), ran.spec, target=targets[0], targets=targets)
    (tmp_path / "r.json").write_text(r.model_dump_json())
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(TWO_TARGETS))
    got = []
    for name, (a, b) in {
        "ab": ("/m/a", "/m/b"),
        "ac": ("/m/a", "/m/c"),
        "db": ("/m/d", "/m/b"),
    }.items():
        site = mounted(a=a, b=b).model_copy(update={"name": name})
        site_file = tmp_path / f"{name}.yaml"
        site_file.write_text(
            yaml.safe_dump(site.model_dump(mode="json", by_alias=True))
        )
        argv = [
            "report",
            str(tmp_path / "r.json"),
            "--plan",
            str(tmp_path / "plan.yaml"),
        ]
        out = tmp_path / f"out-{name}"
        code = main([*argv, "--site", str(site_file), "--out", str(out), "--json"])
        doc = json.loads(capsys.readouterr().out)
        reasons = [c["reason"] for c in doc["criteria"] if c["metric"] == "records"]
        [run] = json.loads((out / "summary.json").read_text())["runs"]
        got.append(
            (name, code, doc["verdict"], reasons, len(doc["missing_jobs"]))
            + (run["selected"], run["wrong_work"])
        )
    why = f"job {ran.spec.job_id}: record ran target"
    ac, db = f"{why} 2 at /m/b, job runs /m/c", f"{why} 1 at /m/a, job runs /m/d"
    assert got == [
        ("ab", 0, "pass", [], 0, True, None),
        ("ac", 5, "inconclusive", [ac], 1, False, ac),
        ("db", 5, "inconclusive", [db], 1, False, db),
    ]


AB_1_1 = {
    "metric": "throughput_bps",
    "op": ">=",
    "value": 1.1,
    "unit": "ratio",
    "baseline_target": "b",
}
NFS = {"rw": "", "vers": "4.2", "addr": "10.0.0.1"}
NCONNECT = {**NFS, "nconnect": "8"}
S3FS = {"ro": "", "allow_other": ""}


def ab_record(job_id: str, bps: float, target: dict[str, Any], nodes: str) -> RunRecord:
    """The BASE record of `job_id` at `bps` on the mount `target`, run on host
    `nodes`."""
    r = record(job_id, throughput_bps=bps)
    ranks = r.ranks.model_copy(update={"nodes": [nodes], "node_hosts": [nodes]})
    return r.model_copy(
        update={"target": r.target.model_copy(update=target), "ranks": ranks}
    )


@pytest.mark.parametrize(
    ("fs_type", "options", "nodes", "vary", "expected"),
    [
        pytest.param("nfs4", NFS, "host-a", [], (1.2, "pass", None), id="pass"),
        pytest.param(
            "nfs4",
            NCONNECT,
            "host-a",
            [],
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="confounded",
        ),
        pytest.param(
            "nfs4", NCONNECT, "host-a", ["nconnect"], (1.2, "pass", None), id="varied"
        ),
        pytest.param("fuse.s3fs", S3FS, "host-a", ["*"], (1.2, "pass", None), id="any"),
        pytest.param(
            "fuse.s3fs",
            S3FS,
            "host-a",
            ["fs_type", "rw"],
            (None, "inconclusive", "confounded mount options: allow_other, ro, vers"),
            id="confounded-keys-sorted",
        ),
        pytest.param(
            "nfs4",
            NFS,
            "host-a",
            ["nconnect", "actimeo"],
            (None, "inconclusive", "vary keys did not change: actimeo, nconnect"),
            id="vary-unchanged",
        ),
        pytest.param(
            "nfs4",
            NCONNECT,
            "host-a",
            ["actimeo"],
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="mount-before-unchanged",
        ),
        pytest.param(
            "nfs4",
            NFS,
            "host-b",
            [],
            (None, "inconclusive", "confounded clients: ranks.nodes"),
            id="clients",
        ),
        pytest.param(
            "nfs4", NFS, "host-b", ["clients"], (1.2, "pass", None), id="clients-varied"
        ),
        pytest.param(
            "nfs4",
            NFS,
            "host-a",
            ["*", "clients"],
            (1.2, "pass", None),
            id="same-nodes",
        ),
        pytest.param(
            "nfs4",
            NFS,
            "host-a",
            ["actimeo", "clients"],
            (None, "inconclusive", "vary keys did not change: actimeo"),
            id="same-nodes-mount-unchanged",
        ),
    ],
)
def test_baseline_target(
    fs_type: str,
    options: dict[str, str],
    nodes: str,
    vary: list[str],
    expected: tuple[float | None, str, str | None],
) -> None:
    doc = plan_doc({**AB_1_1, "vary": vary})
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    own = {"fs_type": fs_type, "mount_options": options}
    baseline = {"fs_type": "nfs4", "mount_options": {**NFS, "addr": "10.0.0.2"}}

    def records(base_bps: float) -> list[RunRecord]:
        return [
            ab_record(p.spec.job_id, 12e9, own, nodes)
            if p.target == "a"
            else ab_record(p.spec.job_id, base_bps, baseline, "host-a")
            for p in expand(plan)
        ]

    [result] = evaluate(plan, records(10e9)).results
    assert (result.observed, result.verdict, result.reason) == expected
    assert (result.target, result.baseline_target, result.repeats) == ("a", "b", 3)
    missing = evaluate(plan, records(10e9)[:-1]).results
    assert [(r.metric, r.reason) for r in missing] == [
        ("throughput_bps", "missing record"),
        ("records", "missing record"),
    ]
    if expected[1] == "pass":
        assert evaluate(plan, records(0.0)).results[0].reason == "null metric"


def test_fio_top_bin_plan_bounds_and_comparisons() -> None:
    limits = [
        {
            "metric": "latency.p99_ns",
            "op": "<=",
            "unit": "s",
            "value": value,
            "phase": "read-and-write-80",
        }
        for value in (10, 60, 120)
    ]
    comparison = {**limits[0], "baseline_target": "b", "unit": "ratio", "value": 1}
    doc = plan_doc(*limits, comparison, repeat=1)
    doc["targets"]["b"] = "/mnt/b"
    doc["jobs"][0].update(scenario="fio.job", params={"job": "tiny"})
    plan = QualificationPlan.model_validate(doc)
    records = [
        ran_job(
            RunRecord.model_validate(fio_top_bin_doc(top_bin=p.target == "a")),
            p.spec,
            run_id=p.spec.job_id,
        )
        for p in expand(plan)
    ]
    verdict = evaluate(plan, records)
    reason = "in fio's open top latency bin"
    assert [(r.verdict, r.observed, r.reason) for r in verdict.results] == [
        ("fail", 17_045_651_456, None),
        ("inconclusive", None, reason),
        ("pass", 17_045_651_456, None),
        ("inconclusive", None, reason),
    ]
    summary = build_summary(records, plan=plan, verdict=verdict)
    [row] = [r for r in summary.comparisons if r.metric == "latency_p99_ns"]
    assert row.target_reasons == [reason]
    assert row.ratio is None
    assert "at least 17.0 s <= 120 s pass" in " ".join(
        render_text(records, verdict).split()
    )
    page = render_evidence(summary)
    assert "<td>at least 17.0 s</td>" in page
    reversed_bounds = [
        ran_job(
            RunRecord.model_validate(fio_top_bin_doc(top_bin=p.target == "b")),
            p.spec,
            run_id=p.spec.job_id,
        )
        for p in expand(plan)
    ]
    baseline_result = evaluate(plan, reversed_bounds).results[-1]
    assert (baseline_result.verdict, baseline_result.reason) == ("inconclusive", reason)


P50_OVER_B = {
    "metric": "latency.p50_ns",
    "op": "<=",
    "unit": "ms",
    "baseline_target": "b",
    "compare": "difference",
    "vary": ["*"],
}
KNOWN_OWN = [18_900_000, 19_800_000, 21_700_000]
KNOWN_BASE = [1_460_000, 1_520_000, 1_580_000]


def p50_records(
    plan: QualificationPlan, own: list[int], base: list[int], base_nodes: str
) -> list[RunRecord]:
    """One record per planned repeat, with p50 `own[i]` on target a on nfs4 and
    `base[i]` on target b on xfs, the baseline run on host `base_nodes`."""
    found = []
    for p in expand(plan):
        i = p.spec.repeat_index
        on_a = p.target == "a"
        r = record(p.spec.job_id, latency={"p50_ns": own[i] if on_a else base[i]})
        mount = (
            {"fs_type": "nfs4", "mount_options": NFS} if on_a else {"fs_type": "xfs"}
        )
        ranks = r.ranks.model_copy(update={"nodes": ["host-a" if on_a else base_nodes]})
        target = r.target.model_copy(update=mount)
        found.append(r.model_copy(update={"target": target, "ranks": ranks}))
    return found


@pytest.mark.parametrize(
    ("own", "base", "criterion", "base_nodes", "expected"),
    [
        pytest.param(
            KNOWN_OWN,
            KNOWN_BASE,
            {"value": 25},
            "host-a",
            (18_280_000.0, "pass", None),
            id="pass",
        ),
        pytest.param(
            KNOWN_OWN,
            KNOWN_BASE,
            {"value": 15},
            "host-a",
            (18_280_000.0, "fail", None),
            id="fail",
        ),
        pytest.param(
            [10**6] * 3,
            [2 * 10**6] * 3,
            {"value": 0},
            "host-a",
            (-1_000_000.0, "pass", None),
            id="negative",
        ),
        pytest.param(
            [10 * 10**6, 30 * 10**6, 20 * 10**6],
            [3 * 10**6, 10**6, 2 * 10**6],
            {"value": 30, "aggregate": "max"},
            "host-a",
            (27_000_000.0, "pass", None),
            id="max-of-each-side",
        ),
        pytest.param(
            [5 * 10**6] * 3,
            [0] * 3,
            {"value": 25},
            "host-a",
            (5_000_000.0, "pass", None),
            id="zero-baseline",
        ),
        pytest.param(
            KNOWN_OWN,
            KNOWN_BASE,
            {"value": 25},
            "host-b",
            (None, "inconclusive", "confounded clients: ranks.nodes"),
            id="confounded",
        ),
    ],
)
def test_baseline_difference(
    own: list[int],
    base: list[int],
    criterion: dict[str, Any],
    base_nodes: str,
    expected: tuple[float | None, str, str | None],
) -> None:
    """A difference criterion bounds the job's aggregate minus the baseline's, so
    `max` takes 30 - 3 ms, not the largest repeat difference of 29 ms. It may be
    negative, a zero baseline gives a number, and a confound gives none."""
    doc = plan_doc({**P50_OVER_B, **criterion})
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    [result] = evaluate(plan, p50_records(plan, own, base, base_nodes)).results
    assert (result.observed, result.verdict, result.reason) == expected
    assert (result.compare, result.baseline_target) == ("difference", "b")


def latency_block(source: "array[int] | LogHistogram | FioHistogram") -> LatencyRecord:
    ops = len(source) if isinstance(source, array) else source.count
    rank = RankPhase(
        rank=0,
        name="write-10000000",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=10**10,
        bytes=ops * 10_000_000,
        ops=ops,
        latencies_ns=source,
    )
    return LatencyRecord.model_validate(
        asdict(reduce_phase([rank], skew_bound_ns=0).latency)
    )


def log_latency_block(*groups: tuple[int, int]) -> LatencyRecord:
    hist = LogHistogram()
    for ns, count in groups:
        for _ in range(count):
            hist.add(ns)
    return latency_block(hist)


def percentile_record(job_id: str, latency: LatencyRecord) -> RunRecord:
    r = record(job_id)
    phase = r.phases[0].model_copy(update={"latency": latency})
    return r.model_copy(update={"phases": [phase]})


LOG_P99_1011711 = log_latency_block((500_000, 970), (1_010_000, 20), (3_000_000, 10))
FIO_3010US = latency_block(FioHistogram({2998272: 1000}, 3_010_000, 3_010_000, 3.01e9))
FIO_2000US = latency_block(FioHistogram({2007040: 1000}, 2_000_000, 2_000_000, 2e9))
FIO_MIXED = latency_block(
    FioHistogram({49920: 980, 99840: 20}, 50_000, 100_200, 51_004_000.0)
)
EXACT_1516US = latency_block(array("q", [800_000] * 970 + [1_516_000] * 30))


@pytest.mark.parametrize(
    ("latency", "criterion", "expected"),
    [
        pytest.param(
            latency_block(FioHistogram({1012: 100}, 1015, 1015, 101_500.0)),
            {"op": "<=", "value": 1013, "unit": "ns"},
            ("fail", 1015.0, None),
            id="fio-above-1013-ns",
        ),
        pytest.param(
            latency_block(FioHistogram({99840: 1000}, 100_200, 100_200, 100.2e6)),
            {"op": "<=", "value": 100, "unit": "us"},
            ("fail", 100200.0, None),
            id="fio-above-100-us",
        ),
        pytest.param(
            latency_block(FioHistogram({199680: 1000}, 200_500, 200_500, 200.5e6)),
            {"op": "<=", "value": 200, "unit": "us"},
            ("fail", 200500.0, None),
            id="fio-above-200-us",
        ),
        pytest.param(
            FIO_3010US,
            {"op": "<=", "value": 3, "unit": "ms"},
            ("fail", 3010000.0, None),
            id="fio-above-3-ms",
        ),
        pytest.param(
            FIO_MIXED,
            {"op": "<=", "value": 100, "unit": "us"},
            ("inconclusive", None, "latency bin undecided"),
            id="fio-bin-straddles-limit",
        ),
        pytest.param(
            latency_block(FioHistogram({99840: 1000}, 99_500, 99_500, 99.5e6)),
            {"op": "<=", "value": 100, "unit": "us"},
            ("pass", 99500.0, None),
            id="fio-max-below-midpoint",
        ),
        pytest.param(
            latency_block(FioHistogram({100864: 1000}, 101_000, 101_000, 101e6)),
            {"op": "<=", "value": 100, "unit": "us"},
            ("fail", 101000.0, None),
            id="fio-bin-above-limit",
        ),
        pytest.param(
            FIO_MIXED,
            {"op": "<=", "value": 101, "unit": "us"},
            ("pass", 99840.0, None),
            id="fio-midpoint-in-range",
        ),
        pytest.param(
            LOG_P99_1011711,
            {"op": ">=", "value": 1.011, "unit": "ms"},
            ("inconclusive", None, "latency bin undecided"),
            id="log-bucket-straddles-limit",
        ),
        pytest.param(
            log_latency_block((1_010_000, 1000)),
            {"op": ">=", "value": 1.011, "unit": "ms"},
            ("fail", 1010000.0, None),
            id="log-max-below-limit",
        ),
        pytest.param(
            LOG_P99_1011711,
            {"op": "<=", "value": 2, "unit": "ms"},
            ("pass", 1011711.0, None),
            id="log-bucket-top-in-range",
        ),
        pytest.param(
            LOG_P99_1011711.model_copy(update={"min_ns": None}),
            {"op": ">=", "value": 1.011, "unit": "ms"},
            ("inconclusive", None, "null metric"),
            id="log-missing-minimum",
        ),
    ],
)
def test_binned_percentile_criterion_judges_its_range(
    latency: LatencyRecord,
    criterion: dict[str, Any],
    expected: tuple[str, float | None, str | None],
) -> None:
    """Absolute criteria judge both ends and report a value inside the range."""
    plan = make_plan({"metric": "latency.p99_ns", **criterion})
    records = [percentile_record(p.spec.job_id, latency) for p in expand(plan)]
    [result] = evaluate(plan, records).results
    assert (result.verdict, result.observed, result.reason) == expected


@pytest.mark.parametrize(
    ("own", "baseline", "criterion", "expected"),
    [
        pytest.param(
            EXACT_1516US,
            LOG_P99_1011711,
            {"value": 1.5, "unit": "ratio"},
            ("inconclusive", None, "latency bin undecided"),
            id="ratio-baseline-bucket-straddles-limit",
        ),
        pytest.param(
            latency_block(array("q", [800_000] * 970 + [1_400_000] * 30)),
            LOG_P99_1011711,
            {"value": 1.5, "unit": "ratio"},
            ("pass", 1.3837943839693352, None),
            id="ratio-below-limit",
        ),
        pytest.param(
            latency_block(array("q", [800_000] * 970 + [1_560_000] * 30)),
            LOG_P99_1011711,
            {"value": 1.5, "unit": "ratio"},
            ("fail", 1.5419423135658306, None),
            id="ratio-above-limit",
        ),
        pytest.param(
            log_latency_block((800_000, 970), (1_515_400, 20), (4_000_000, 10)),
            LOG_P99_1011711,
            {"value": 1.5, "unit": "ratio"},
            ("inconclusive", None, "latency bin undecided"),
            id="ratio-two-buckets-straddle-limit",
        ),
        pytest.param(
            log_latency_block((800_000, 970), (1_400_000, 20), (4_000_000, 10)),
            LOG_P99_1011711,
            {"value": 1.5, "unit": "ratio"},
            ("pass", 1.384615764778677, None),
            id="ratio-two-buckets-below-limit",
        ),
        pytest.param(
            FIO_MIXED,
            log_latency_block((500_000, 970), (1_010_000, 30)),
            {"value": 0.1, "unit": "ratio"},
            ("pass", 0.09885148514851486, None),
            id="ratio-fio-key-inside-its-bin-over-narrowed-bucket",
        ),
        pytest.param(
            FIO_3010US,
            FIO_2000US,
            {"value": 1.5, "unit": "ratio"},
            ("fail", 1.505, None),
            id="fio-ratio-outside-limit-after-narrowing",
        ),
        pytest.param(
            FIO_3010US,
            FIO_2000US,
            {"compare": "difference", "value": 1, "unit": "ms"},
            ("fail", 1010000.0, None),
            id="fio-difference-outside-limit-after-narrowing",
        ),
        pytest.param(
            EXACT_1516US,
            LOG_P99_1011711,
            {"compare": "difference", "value": 505, "unit": "us"},
            ("inconclusive", None, "latency bin undecided"),
            id="difference-baseline-bucket-straddles-limit",
        ),
    ],
)
def test_binned_percentile_baseline_judges_its_range(
    own: LatencyRecord,
    baseline: LatencyRecord,
    criterion: dict[str, Any],
    expected: tuple[str, float | None, str | None],
) -> None:
    """A baseline percentile criterion judges opposite ends of the two ranges."""
    doc = plan_doc(
        {
            "metric": "latency.p99_ns",
            "op": "<=",
            "baseline_target": "b",
            "vary": ["*"],
            **criterion,
        }
    )
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    records = []
    for p in expand(plan):
        on_a = p.target == "a"
        r = percentile_record(p.spec.job_id, own if on_a else baseline)
        mount = (
            {"fs_type": "nfs4", "mount_options": NFS} if on_a else {"fs_type": "xfs"}
        )
        target = r.target.model_copy(update=mount)
        ranks = r.ranks.model_copy(update={"nodes": ["host-a"]})
        records.append(r.model_copy(update={"target": target, "ranks": ranks}))
    [result] = evaluate(plan, records).results
    assert (result.verdict, result.observed, result.reason) == expected


def test_plane_passes_through() -> None:
    """A result repeats its criterion's `compare`, `baseline_target`, and `plane`,
    and a `records` result has none of them."""
    plan = make_plan({**P99_20MS, "plane": "record"})
    records = [record(i, latency={"p99_ns": 10_000_000}) for i in job_ids(plan)]
    judged, unrun = evaluate(plan, records[:-1]).results
    [passed] = evaluate(plan, records).results
    assert (passed.verdict, passed.compare, passed.baseline_target, passed.plane) == (
        "pass",
        "ratio",
        None,
        "record",
    )
    assert (judged.plane, unrun.metric) == ("record", "records")
    assert (unrun.compare, unrun.baseline_target, unrun.plane) == (None, None, None)


ESTALE_NONE = SemanticsCheck(
    property="no_estale", promised=True, checked=0, violations=0, example=None
)
ESTALE_FIVE = ESTALE_NONE.model_copy(update={"checked": 5})
ESTALE_BROKE = ESTALE_NONE.model_copy(update={"checked": 5, "violations": 1})
ESTALE_UNPROMISED = ESTALE_NONE.model_copy(update={"promised": False})
REPLACE_FIVE = ESTALE_FIVE.model_copy(update={"property": "atomic_replace"})
NOT_CHECKED = [("semantics", "inconclusive", "promised property not checked")]


@pytest.mark.parametrize(
    ("checks", "semantics", "code"),
    [
        pytest.param([ESTALE_NONE] * 4, NOT_CHECKED, 5, id="observed-nothing"),
        pytest.param([ESTALE_FIVE] * 4, [], 0, id="held"),
        pytest.param(
            [ESTALE_NONE, ESTALE_FIVE, ESTALE_FIVE, ESTALE_FIVE],
            NOT_CHECKED,
            5,
            id="one-repeat",
        ),
        pytest.param(
            [ESTALE_NONE, ESTALE_NONE, ESTALE_FIVE, ESTALE_FIVE],
            NOT_CHECKED,
            5,
            id="one-target",
        ),
        pytest.param(
            [ESTALE_BROKE, ESTALE_FIVE, ESTALE_NONE, ESTALE_NONE],
            [("semantics", "fail", "promised property violated")],
            5,
            id="violated",
        ),
        pytest.param([ESTALE_UNPROMISED] * 4, [], 0, id="unpromised"),
    ],
)
def test_promised_check_observed_nothing(
    checks: list[SemanticsCheck],
    semantics: list[tuple[str, str, str]],
    code: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A promised property whose checks judged no event in one planned repeat tested
    nothing there, so the cell is inconclusive and `prism report` exits 5, as for a
    missing record, even when a sibling repeat or another promised property of the
    same record judged events. `checks` holds one `no_estale` check per record, of
    target `a` repeats 0 and 1, then target `b` repeats 0 and 1, each beside an
    `atomic_replace` check that judged 5 events, and a violation outranks a check
    that observed nothing."""
    doc = plan_doc(AB_1_1, repeat=2)
    doc["targets"]["b"] = "/mnt/b"
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    out.mkdir()
    planned = sorted(
        expand(QualificationPlan.model_validate(doc)),
        key=lambda p: (p.target, p.spec.repeat_index),
    )
    for p, check in zip(planned, checks, strict=True):
        bps = 12e9 if p.target == "a" else 10e9
        path = doc["targets"][p.target]
        mount = {"fs_type": "nfs4", "mount_options": NFS, "path_template": path}
        r = ab_record(p.spec.job_id, bps, mount, "host-a")
        r = r.model_copy(update={"semantics": [REPLACE_FIVE, check]})
        (out / f"{p.spec.job_id}.json").write_text(r.model_dump_json())
    argv = ["report", str(out), "--plan", str(tmp_path / "plan.yaml"), "--json"]
    assert main(argv) == code
    report = json.loads(capsys.readouterr().out)
    found = [(c["metric"], c["verdict"], c["reason"]) for c in report["criteria"]]
    assert found == [("throughput_bps", "pass", None), *semantics]


@pytest.mark.parametrize("field", ["violations", "timed_out", "checked"])
def test_report_rejects_negative_count(
    field: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record whose check holds a count of -1 fails to load, so `prism report
    --plan` exits 2 with kind `validation`. Loaded, a -1 violation would cancel the
    +1 of the check beside it, read the property held, and pass the plan."""
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan_doc(GBPS_9)))
    out = tmp_path / "records"
    out.mkdir()
    for k, job_id in enumerate(job_ids(make_plan(GBPS_9))):
        checks = [ESTALE_BROKE, ESTALE_FIVE] if k == 0 else [ESTALE_FIVE]
        r = record(job_id, throughput_bps=9.5e9).model_copy(
            update={"semantics": checks}
        )
        data = r.model_dump(mode="json")
        if k == 0:
            data["semantics"][1][field] = -1
        (out / f"{job_id}.json").write_text(json.dumps(data))
    argv = ["report", str(out), "--plan", str(tmp_path / "plan.yaml"), "--json"]
    assert main(argv) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["details"]) == (
        "validation",
        [
            {
                "loc": f"semantics.1.{field}",
                "msg": "Input should be greater than or equal to 0",
            }
        ],
    )


@pytest.mark.parametrize(
    ("own_hosts", "expected"),
    [
        pytest.param(
            ["slow", "fast", "fast"],
            (None, "inconclusive", "confounded clients: ranks.nodes"),
            id="other-mix",
        ),
        pytest.param(["fast", "slow", "slow"], (1.0, "fail", None), id="same-mix"),
    ],
)
def test_baseline_target_client_mix(
    own_hosts: list[str], expected: tuple[float | None, str, str | None]
) -> None:
    """Both sides ran on the same two hosts, the baseline on slow, slow, fast, so
    only the target's mix of them can move its median."""
    doc = plan_doc(AB_1_1)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    hosts = {"a": own_hosts, "b": ["slow", "slow", "fast"]}
    bps = {"slow": 5e9, "fast": 10e9}
    records = []
    for p in expand(plan):
        host = hosts[str(p.target)][p.spec.repeat_index]
        records.append(ab_record(p.spec.job_id, bps[host], {}, host))
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


NFS_N = {"fs_type": "nfs4", "mount_options": {"rw": "", "vers": "4.2", "actimeo": "0"}}
ACTIMEO_60 = {"mount_options": {"rw": "", "actimeo": "60"}}
TWO_GBPS = (2.0, "pass", None)


@pytest.mark.parametrize(
    ("victims", "mounts", "ranks", "vary", "expected"),
    [
        pytest.param(
            ["x", "n"],
            {"n": NFS_N},
            [(0, 1), (1, 1)],
            [],
            (None, "inconclusive", "confounded mount options: actimeo, fs_type, vers"),
            id="second-target-differs",
        ),
        pytest.param(
            ["x", "n"], {"n": {}}, [(0, 1), (1, 1)], [], TWO_GBPS, id="same-mounts"
        ),
        pytest.param(
            ["x", "y"],
            {"y": {}, "n": NFS_N},
            [(0, 1), (1, 1)],
            [],
            TWO_GBPS,
            id="neighbor-target-left-out",
        ),
        pytest.param(
            ["x", "n"], {"n": NFS_N}, [(0, 1)], [], TWO_GBPS, id="unused-entry"
        ),
        pytest.param(
            ["x", "n"], {"n": NFS_N}, [(0, 1), (1, 0)], [], TWO_GBPS, id="idle-rank"
        ),
        pytest.param(
            ["x", "n"],
            {"n": NFS_N},
            [(0, 0), (1, 0)],
            [],
            (None, "inconclusive", "confounded mount options: actimeo, fs_type, vers"),
            id="no-rank-ran-an-op",
        ),
        pytest.param(
            ["x", "n"],
            {"n": ACTIMEO_60},
            [(0, 1)],
            ["actimeo"],
            (None, "inconclusive", "vary keys did not change: actimeo"),
            id="unused-entry-is-no-change",
        ),
    ],
)
def test_baseline_target_list(
    victims: list[str],
    mounts: dict[str, dict[str, Any]],
    ranks: list[tuple[int, int]],
    vary: list[str],
    expected: tuple[float | None, str, str | None],
) -> None:
    """A job on a target list against baseline `x` compares the target of each rank
    of the judged phase, given as `(target index, ops)`, that ran an op, or of
    every rank when none did. So a second target of another type is a confound
    though each record's first target is the baseline's xfs, and a target that
    only a neighbor's list holds, that no rank used, or whose rank did no op, is
    not."""
    doc = plan_doc({**AB_1_1, "baseline_target": "x", "vary": vary})
    doc["targets"] = {name: f"/mnt/{name}" for name in ["x", *victims]}
    doc["jobs"][0] |= {"target": victims, "ranks": 2}
    plan = QualificationPlan.model_validate(doc)
    xfs = {"fs_type": "xfs", "mount_options": {"rw": ""}}
    first = BASE.target.model_copy(update={"path_template": "/mnt/x", **xfs})
    others = [
        first.model_copy(update={"path_template": f"/mnt/{name}", **mount})
        for name, mount in mounts.items()
    ]
    rank = BASE.phases[0].per_rank[0]
    per_rank = [
        rank.model_copy(update={"rank": i, "target": target, "ops": ops})
        for i, (target, ops) in enumerate(ranks)
    ]
    records = []
    for p in expand(plan):
        if p.target == "x":
            r = ran_job(record(p.spec.job_id, throughput_bps=1e9), p.spec)
            records.append(r.model_copy(update={"target": first}))
            continue
        r = record(p.spec.job_id, throughput_bps=2e9, per_rank=per_rank)
        r = ran_job(r, p.spec)
        listed = [f"/mnt/{name}" for name in victims]
        update = {"target": first, "targets": [first, *others], "target_list": listed}
        records.append(r.model_copy(update=update))
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


@pytest.mark.parametrize(
    ("own", "vary", "expected"),
    [
        pytest.param(
            [("0", "1", "host-a", "k1"), ("60", "8", "host-b", "k2")],
            [],
            (None, "inconclusive", "confounded mount options: actimeo, nconnect"),
            id="crossed-mounts",
        ),
        pytest.param(
            [("60", "1", "host-b", "k2"), ("0", "8", "host-a", "k1")],
            [],
            (1.2, "pass", None),
            id="same-pairs",
        ),
        pytest.param(
            [("0", "4", "host-a", "k1"), ("60", "16", "host-b", "k2")],
            ["nconnect"],
            (1.2, "pass", None),
            id="crossed-key-varied",
        ),
        pytest.param(
            [("60", "8", "host-a", "k1"), ("0", "1", "host-b", "k2")],
            ["actimeo"],
            (None, "inconclusive", "vary keys did not change: actimeo"),
            id="crossed-vary-key-unchanged",
        ),
        pytest.param(
            [("0", "1", "host-a", "k1"), ("60", "8", "host-b", "k2")],
            ["actimeo"],
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="mounts-crossed-with-clients",
        ),
        pytest.param(
            [("60", "1", "host-a", "k1"), ("0", "8", "host-b", "k2")],
            ["*"],
            (1.2, "pass", None),
            id="mounts-crossed-with-clients-any-mount",
        ),
        pytest.param(
            [("60", "1", "host-a", "k1"), ("0", "8", "host-b", "k2")],
            ["clients"],
            (1.2, "pass", None),
            id="mounts-crossed-with-clients-varied",
        ),
        pytest.param(
            [("0", "8", "host-a", "k2"), ("60", "1", "host-b", "k1")],
            [],
            (None, "inconclusive", "confounded clients: ranks.nodes, tool.platform"),
            id="crossed-clients",
        ),
    ],
)
def test_baseline_target_pairs_values(
    own: list[tuple[str, str, str, str]],
    vary: list[str],
    expected: tuple[float | None, str, str | None],
) -> None:
    """The baseline's two repeats ran `actimeo=0,nconnect=8` on host-a with kernel
    k1 and `actimeo=60,nconnect=1` on host-b with k2. Each target repeat is
    `(actimeo, nconnect, host, kernel)`. Each case but `crossed-key-varied` has
    the baseline's share of each value of each key, so only the pairing of values
    tells a crossed side from one that repeats the baseline's configurations. A
    key that `vary` lists takes no part in the pairing, and it changed only if its
    own shares did. The pairing joins mount options with hosts and kernels, so
    nconnect 1 on host-a against the baseline's nconnect 8 on host-a is a
    confound though the mounts alone and the clients alone pair alike, unless
    `vary` allows any mount or the clients."""
    doc = plan_doc({**AB_1_1, "vary": vary}, repeat=2)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    sides = {
        "a": (own, 12e9),
        "b": ([("0", "8", "host-a", "k1"), ("60", "1", "host-b", "k2")], 10e9),
    }
    records = []
    for p in expand(plan):
        repeats, bps = sides[str(p.target)]
        actimeo, nconnect, host, kernel = repeats[p.spec.repeat_index]
        options = {**NFS, "actimeo": actimeo, "nconnect": nconnect}
        r = ab_record(p.spec.job_id, bps, {"mount_options": options}, host)
        tool = r.tool.model_copy(update={"platform": kernel})
        records.append(r.model_copy(update={"tool": tool}))
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


@pytest.mark.parametrize(
    ("nconnect", "idle", "expected", "verdict"),
    [
        pytest.param(
            {"a": ["1", "8"], "b": ["8", "1"]},
            False,
            Confounds(
                mount={"nconnect"},
                clients={"ranks.nodes"},
                cpus=set(),
                toolchain=set(),
                unchanged=set(),
                stop=set(),
            ),
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="crossed",
        ),
        pytest.param(
            {"a": ["8", "8"], "b": ["8", "8"]},
            True,
            Confounds(
                mount=set(),
                clients=set(),
                cpus=set(),
                toolchain=set(),
                unchanged=set(),
                stop=set(),
            ),
            (1.2, "pass", None),
            id="idle-rank",
        ),
    ],
)
def test_confounds_cross_mounts_with_clients(
    nconnect: dict[str, list[str]],
    idle: bool,
    expected: Confounds,
    verdict: tuple[float | None, str, str | None],
) -> None:
    """Both sides ran repeat 0 on host-a and repeat 1 on host-b, two ranks each,
    with the nconnect of `nconnect`. Crossed, each side has the same share of
    each mount and of each host, so only the mounts joined with their clients
    show the crossing, and it names keys of both kinds. With `idle`, rank 1 of
    the target's repeat 1 ran no op, which leaves each record's hosts and mount
    as they were, so the A/B holds."""
    doc = plan_doc({**AB_1_1, "vary": []}, repeat=2)
    doc["targets"]["b"] = "/mnt/b"
    doc["jobs"][0]["ranks"] = 2
    plan = QualificationPlan.model_validate(doc)
    records: list[RunRecord] = []
    sides: dict[str, list[RunRecord]] = {"a": [], "b": []}
    for p in expand(plan):
        side, i = str(p.target), p.spec.repeat_index
        mount = {"mount_options": {**NFS, "nconnect": nconnect[side][i]}}
        bps = 12e9 if side == "a" else 10e9
        r = ab_record(p.spec.job_id, bps, mount, ["host-a", "host-b"][i])
        [phase] = r.phases
        [rank] = phase.per_rank
        ops = 0 if idle and (side, i) == ("a", 1) else rank.ops
        per_rank = [rank, rank.model_copy(update={"rank": 1, "ops": ops})]
        r = r.model_copy(
            update={
                "phases": [phase.model_copy(update={"per_rank": per_rank})],
                "ranks": r.ranks.model_copy(update={"world_size": 2}),
            }
        )
        records.append(r)
        sides[side].append(r)
    assert confounds(sides["a"], sides["b"], [], "write-10000000") == expected
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == verdict


def two_nodes(
    r: RunRecord, *facts: dict[str, Any], hosts: tuple[str, str] = ("host-a", "host-b")
) -> RunRecord:
    """`r`, whose phase one rank ran, run by one rank on each of two nodes, node
    n on `hosts[n]`, with node n's facts updated by `facts[n]`."""
    [phase] = r.phases
    [rank] = phase.per_rank
    per_rank = [rank, rank.model_copy(update={"rank": 1, "node": 1})]
    [base] = r.node_facts or []
    ranks = {
        "world_size": 2,
        "num_nodes": 2,
        "nodes": sorted(set(hosts)),
        "node_hosts": list(hosts),
    }
    return r.model_copy(
        update={
            "phases": [phase.model_copy(update={"per_rank": per_rank})],
            "ranks": r.ranks.model_copy(update=ranks),
            "node_facts": [
                base.model_copy(update={"node": n, **f}) for n, f in enumerate(facts)
            ],
        }
    )


def two_node_sides(
    target: Callable[[int], dict[str, Any]],
    facts: Callable[[int, int], dict[str, Any]],
    hosts: tuple[str, str] = ("host-a", "host-b"),
) -> tuple[QualificationPlan, list[RunRecord], list[RunRecord]]:
    """Return a 2-rank `baseline_target` plan and the records of its target and
    of its baseline. Side s, 0 for the target and 1 for the baseline, ran on the
    mount `target(s)` with one rank on each of two nodes, node n on `hosts[n]`
    with its facts updated by `facts(s, n)`."""
    doc = plan_doc({**AB_1_1, "vary": []})
    doc["targets"]["b"] = "/mnt/b"
    doc["jobs"][0]["ranks"] = 2
    plan = QualificationPlan.model_validate(doc)
    sides: tuple[list[RunRecord], list[RunRecord]] = ([], [])
    for p in expand(plan):
        s = 0 if p.target == "a" else 1
        r = ab_record(p.spec.job_id, (12e9, 10e9)[s], target(s), "host-a")
        sides[s].append(two_nodes(r, facts(s, 0), facts(s, 1), hosts=hosts))
    return plan, sides[0], sides[1]


def two_node_ab(
    target: Callable[[int], dict[str, Any]],
    facts: Callable[[int, int], dict[str, Any]],
) -> tuple[float | None, str, str | None]:
    """Return the observed ratio, verdict, and reason of the criterion of
    `two_node_sides` on host-a and host-b."""
    plan, own, base = two_node_sides(target, facts)
    [result] = evaluate(plan, own + base).results
    return result.observed, result.verdict, result.reason


def nfs_mount(nconnect: str) -> NodeMount:
    return NodeMount(source="srv:/export", options={**NFS, "nconnect": nconnect})


@pytest.mark.parametrize(
    ("target", "nodes", "verdict"),
    [
        pytest.param(
            ("1", "1"),
            (("1", "8"), ("1", "1")),
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="node-mounts",
        ),
        pytest.param(("1", "1"), None, (1.2, "pass", None), id="no-node-mounts"),
        pytest.param(
            ("8", "1"),
            None,
            (None, "inconclusive", "confounded mount options: nconnect"),
            id="target-fallback",
        ),
    ],
)
def test_mount_confound_reads_each_measured_nodes_mount(
    target: tuple[str, str],
    nodes: tuple[tuple[str, str], tuple[str, str]] | None,
    verdict: tuple[float | None, str, str | None],
) -> None:
    """Each side ran one rank on each of two nodes, and its target, which rank
    0's node read, holds the nconnect of `target`. With `nodes`, each node
    recorded its own view of the mount, and node 1 of the target side mounted
    nconnect=8 though both targets read nconnect=1, so the A/B is confounded.
    Without them, as in a record written before PRISM recorded node mounts,
    each rank reads its target's options."""
    assert (
        two_node_ab(
            lambda s: {"mount_options": {**NFS, "nconnect": target[s]}},
            lambda s, n: {} if nodes is None else {"mounts": [nfs_mount(nodes[s][n])]},
        )
        == verdict
    )


def test_module_confound_keeps_its_pairing_with_the_nodes() -> None:
    """Both sides ran on one node of CPU A and one of CPU B, the target side's
    with nfs 1.0 on A and 2.0 on B and the baseline's swapped. Each CPU and each
    module version makes up half of each side's nodes, but the sides pair them
    differently, so their clients differ."""
    nfs = [{"nfs": ModuleIdentity(version=v, srcversion=None)} for v in ("1.0", "2.0")]
    assert two_node_ab(
        lambda s: {"fs_type": "nfs4", "mount_options": NFS},
        lambda s, n: {"cpu_model": "AB"[n], "modules": nfs[n ^ s]},
    ) == (None, "inconclusive", "confounded clients: node_facts.modules.nfs")


def test_toolchain_confound_keeps_its_pairing_with_the_nodes() -> None:
    """Both sides ran on one node of CPU A and one of CPU B, the target side's
    with tools digest d1 on A and d2 on B and the baseline's swapped. Each
    digest and each CPU makes up half of each side's nodes, but the sides pair
    them differently, so their toolchains differ by client."""
    digests = ("d1" * 8, "d2" * 8)
    assert two_node_ab(
        lambda s: {},
        lambda s, n: {"cpu_model": "AB"[n], "tools_digest": digests[n ^ s]},
    ) == (None, "inconclusive", "confounded toolchain: tools_digest differs by client")


def test_toolchain_confound_when_a_node_could_not_identify_its_tool() -> None:
    """A side whose node lists a tool it could not identify gives the toolchain
    reason `tools_digest unknown`, on either side, where equal known digests give
    none."""
    known = with_tools(BASE, [GIT_2_43])
    [node] = known.node_facts or []
    git = GIT_2_43.model_copy(
        update={"version": None, "error": "version: no exit in 10 s"}
    )
    node = node.model_copy(update={"tools": [git], "tools_digest": None})
    unknown = known.model_copy(update={"node_facts": [node]})
    phase = known.phases[0].name
    assert confounds([known], [known], [], phase).toolchain == set()
    assert confounds([unknown], [known], [], phase).toolchain == {
        "tools_digest unknown"
    }
    assert confounds([known], [unknown], [], phase).toolchain == {
        "tools_digest unknown"
    }


NFS_1_0, NFS_2_0 = (ModuleIdentity(version=v, srcversion=None) for v in ("1.0", "2.0"))
CROSSED = (None, "inconclusive", "confounded mount options: nconnect")


@pytest.mark.parametrize(
    ("hosts", "facts", "swap", "clients", "verdict"),
    [
        pytest.param(
            ("host-a", "host-a"),
            ({"cpu_model": "A"}, {"cpu_model": "B"}),
            True,
            {"node_facts.cpu_model"},
            CROSSED,
            id="cpu",
        ),
        pytest.param(
            ("host-a", "host-a"),
            ({"cpus": 64}, {"cpus": 112}),
            True,
            {"node_facts.cpus"},
            CROSSED,
            id="cpus",
        ),
        pytest.param(
            ("host-a", "host-a"),
            ({"kernel": "6.8.0-1"}, {"kernel": "6.9.0-1"}),
            True,
            {"node_facts.kernel"},
            CROSSED,
            id="kernel",
        ),
        pytest.param(
            ("host-a", "host-a"),
            ({"modules": {"nfs": NFS_1_0}}, {"modules": {"nfs": NFS_2_0}}),
            True,
            {"node_facts.modules.nfs"},
            CROSSED,
            id="module",
        ),
        pytest.param(
            ("host-a", "host-b"), ({}, {}), True, {"ranks.nodes"}, CROSSED, id="host"
        ),
        pytest.param(
            ("host-a", "host-b"),
            ({"cpu_model": "A"}, {"cpu_model": "B"}),
            False,
            set(),
            (1.2, "pass", None),
            id="same-pairing",
        ),
    ],
)
def test_mount_confound_keeps_its_pairing_with_the_nodes(
    hosts: tuple[str, str],
    facts: tuple[dict[str, Any], dict[str, Any]],
    swap: bool,
    clients: set[str],
    verdict: tuple[float | None, str, str | None],
) -> None:
    """Both sides ran one rank on each of two nodes, node n on `hosts[n]` with
    `facts[n]`, and the target side's node 0 mounted nconnect=1 and node 1
    nconnect=8, the baseline's the reverse with `swap`. Each nconnect, host,
    and fact makes up the same share of both sides, so only each rank's mount
    joined with its own node's host and facts tells the swapped sides apart,
    and the crossing names the keys of both kinds. Two nodes on one host pair
    their facts alone with the mounts."""
    plan, own, base = two_node_sides(
        lambda s: {"fs_type": "nfs4", "mount_options": NFS},
        lambda s, n: {**facts[n], "mounts": [nfs_mount("18"[n ^ s if swap else n])]},
        hosts,
    )
    expected = Confounds(
        mount={"nconnect"} if clients else set(),
        clients=clients,
        cpus=set(),
        toolchain=set(),
        unchanged=set(),
        stop=set(),
    )
    assert confounds(own, base, [], "write-10000000") == expected
    [result] = evaluate(plan, own + base).results
    assert (result.observed, result.verdict, result.reason) == verdict


@pytest.mark.parametrize(
    ("hosts", "nconnect", "recorded"),
    [
        pytest.param(
            (("a", "b"), ("c", "d"), ("e", "f")),
            {"a": ("88", "11", "88"), "b": ("11", "88", "88")},
            {"a": True, "b": False},
            id="baseline-without-node-hosts",
        ),
        pytest.param(
            (("a", "b"), ("c", "d"), ("e", "f")),
            {"a": ("88", "11", "88"), "b": ("11", "88", "88")},
            {"a": True, "b": True},
            id="node-hosts",
        ),
        pytest.param(
            (("a", "b"), ("c", "d"), ("e", "f")),
            {"a": ("88", "11", "88"), "b": ("11", "88", "88")},
            {"a": False, "b": False},
            id="no-node-hosts",
        ),
        pytest.param(
            (("a", "b"), ("a", "c")),
            {"a": ("88", "11"), "b": ("18", "81")},
            {"a": True, "b": True},
            id="mixed-records",
        ),
    ],
)
def test_mount_confound_keeps_its_pairing_with_each_records_hosts(
    hosts: tuple[tuple[str, str], ...],
    nconnect: dict[str, tuple[str, ...]],
    recorded: dict[str, bool],
) -> None:
    """Repeat i of each side ran one rank on each of the two hosts `hosts[i]`,
    node n mounting the nconnect of the n-th character of `nconnect[side][i]`.
    Each nconnect makes up the same share of both sides' ranks, and each host
    pair the same share of their records, but the two sides pair host pairs
    with mounts differently. Without `recorded`, a side's
    records hold no `ranks.node_hosts`, as a record written before PRISM
    recorded them, so its ranks know only their record's hosts. In
    `mixed-records`, the target's records mount one nconnect on both nodes and
    the baseline's mix them, so even each node's host and mount pair alike on
    both sides, while the records' host pairs and mounts do not."""
    doc = plan_doc({**AB_1_1, "vary": []}, repeat=len(hosts))
    doc["targets"]["b"] = "/mnt/b"
    doc["jobs"][0]["ranks"] = 2
    plan = QualificationPlan.model_validate(doc)
    records = []
    for p in expand(plan):
        side, i = str(p.target), p.spec.repeat_index
        r = ab_record(p.spec.job_id, 12e9 if side == "a" else 10e9, {}, "host-a")
        facts = ({"mounts": [nfs_mount(k)]} for k in nconnect[side][i])
        r = two_nodes(r, *facts, hosts=hosts[i])
        if not recorded[side]:
            r = r.model_copy(
                update={"ranks": r.ranks.model_copy(update={"node_hosts": []})}
            )
        records.append(r)
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == CROSSED


CENSUS: dict[str, tuple[Any, Any]] = {
    "host": ("host-a", "host-b"),
    "cpu_model": ("A", "B"),
    "kernel": ("6.8.0-1", "6.9.0-1"),
    "module": (NFS_1_0, NFS_2_0),
    "nconnect": ("1", "8"),
    "digest": (GIT_2_43, GIT_2_39),
}
"""Two values of each field of a measured node's configuration."""


def census_record(
    job_id: str, bps: float, nodes: list[dict[str, Any]], measured: int | None
) -> RunRecord:
    """The BASE record of `job_id` at `bps` on nfs4 with one rank on each node of
    `nodes`, node n holding the `CENSUS` values `nodes[n]` and the first value
    of each field it does not name, every rank running ops, or with `measured`
    only the rank of that node."""
    r = ab_record(job_id, bps, {"fs_type": "nfs4", "mount_options": NFS}, "host-a")
    [phase] = r.phases
    [rank] = phase.per_rank
    [base] = r.node_facts or []
    values = [{f: v[0] for f, v in CENSUS.items()} | node for node in nodes]
    per_rank = [
        rank.model_copy(
            update={
                "rank": n,
                "node": n,
                "ops": rank.ops if measured in (None, n) else 0,
            }
        )
        for n in range(len(nodes))
    ]
    hosts = [v["host"] for v in values]
    ranks = {"world_size": len(nodes), "num_nodes": len(nodes)}
    facts = [
        base.model_copy(
            update={
                "node": n,
                "cpu_model": v["cpu_model"],
                "kernel": v["kernel"],
                "modules": {"nfs": v["module"]},
                "mounts": [nfs_mount(v["nconnect"])],
                "tools": [v["digest"]],
                "libc": "glibc 2.34",
                "tools_digest": tools_digest([v["digest"]], "glibc 2.34"),
            }
        )
        for n, v in enumerate(values)
    ]
    return r.model_copy(
        update={
            "phases": [phase.model_copy(update={"per_rank": per_rank})],
            "ranks": r.ranks.model_copy(
                update={**ranks, "nodes": sorted(set(hosts)), "node_hosts": hosts}
            ),
            "node_facts": facts,
        }
    )


@pytest.mark.parametrize("swap", [True, False], ids=["swapped", "same-pairs"])
@pytest.mark.parametrize(
    ("field", "other", "layout"),
    [
        *(
            (f, g, layout)
            for f, g in combinations(CENSUS, 2)
            for layout in ("nodes", "repeats")
        ),
        *(("role", g, "nodes") for g in CENSUS),
    ],
)
def test_confounds_compare_each_measured_nodes_whole_configuration(
    field: str, other: str, layout: str, swap: bool
) -> None:
    """The baseline's measured nodes hold value i of `field` and of `other` on
    node i of one record, or on the one node of repeat i, with every other field
    of their configuration the same. With `swap`, the target pairs the values of
    `field` with those of `other` the other way round, so each value of each
    field makes up the same share of both sides and only their pairing differs.
    For `role`, the baseline's rank on node 1 and the target's on node 0 ran
    ops, so only which node is measured differs. Either swap is a confound of
    the toolchain when it moves the tools digest, else of the mount when it
    moves nconnect, else of the clients. Without `swap`, the target holds the
    baseline's configurations on the other node or in the other repeat order,
    which compares clean."""
    repeats = 2 if layout == "repeats" else 1
    doc = plan_doc({**AB_1_1, "vary": []}, repeat=repeats)
    doc["targets"]["b"] = "/mnt/b"
    doc["jobs"][0]["ranks"] = 3 - repeats
    plan = QualificationPlan.model_validate(doc)
    records = []
    for p in expand(plan):
        shift = int(p.target == "a")
        moved = 0 if swap else shift
        nodes = [
            {other: CENSUS[other][i ^ moved]}
            | ({} if field == "role" else {field: CENSUS[field][i ^ shift]})
            for i in ((p.spec.repeat_index,) if layout == "repeats" else (0, 1))
        ]
        measured = 1 ^ shift if field == "role" else None
        bps = 12e9 if shift else 10e9
        records.append(census_record(p.spec.job_id, bps, nodes, measured))
    [result] = evaluate(plan, records).results
    kind = (
        "toolchain"
        if "digest" in (field, other)
        else "mount options"
        if "nconnect" in (field, other)
        else "clients"
    )
    label = (result.reason or "").split(":")[0]
    expected = (
        (None, "inconclusive", f"confounded {kind}") if swap else (1.2, "pass", "")
    )
    assert (result.observed, result.verdict, label) == expected


def ops_ab(
    scenario: str,
    phase: str,
    ranks: int,
    repeat: int,
    vary: Sequence[str] = (),
    target: str | list[str] = "a",
) -> QualificationPlan:
    """A plan of one `scenario` job of `ranks` ranks run `repeat` times on
    `target`, target `a` or a target list, each of whose targets `t` is at
    `/mnt/<t>`, whose criterion bounds the ops_per_s of `phase` by 1.1 times
    target `b`'s with the `vary` of `vary`."""
    listed = [target] if isinstance(target, str) else target
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "ops-ab",
            "intent": f"Compare {scenario} on two targets.",
            "targets": {**{t: f"/mnt/{t}" for t in listed}, "b": "/mnt/b"},
            "jobs": [
                {
                    "name": "j",
                    "scenario": scenario,
                    "target": target,
                    "ranks": ranks,
                    "repeat": repeat,
                }
            ],
            "criteria": [
                {
                    "job": "j",
                    "phase": phase,
                    "metric": "ops_per_s",
                    "op": ">=",
                    "value": 1.1,
                    "unit": "ratio",
                    "aggregate": "median",
                    "baseline_target": "b",
                    "vary": list(vary),
                }
            ],
        }
    )


def ops_record(
    spec: JobSpec, side: str, minute: int, phase: PhaseRecord, nconnect: str
) -> RunRecord:
    """The record of `spec` on target `side` of `ops_ab`, started `minute` minutes
    after BASE, that ran `phase` at ops_per_s 12 on target `a` and 10 on `b`,
    every node mounting nfs4 with `nconnect`."""
    options = {**NFS, "nconnect": nconnect}
    phase = phase.model_copy(update={"ops_per_s": 12.0 if side == "a" else 10.0})
    r = make_record(
        phase,
        scenario=spec.scenario,
        path=f"/mnt/{side}",
        fs_type="nfs4",
        run_id=f"run-{minute}",
        started_at=BASE.started_at + timedelta(minutes=minute),
    )
    r = ran_job(r, spec)
    mount = NodeMount(source="srv:/export", options=options)
    return r.model_copy(
        update={
            "node_facts": [
                f.model_copy(update={"mounts": [mount]}) for f in r.node_facts or []
            ],
            "target": r.target.model_copy(update={"mount_options": options}),
        }
    )


WRITER_ON_A = ("host-a", "host-b")
"""Node 0, which runs the writer, on host-a, and node 1 on host-b."""
WRITER_ON_B = ("host-b", "host-a")
CPU_BY_HOST: dict[str, dict[str, Any]] = {
    "host-a": {"cpu_model": "A"},
    "host-b": {"cpu_model": "B"},
}
"""The node facts of each host: host-a with CPU A and host-b with CPU B."""
TOOLS_BY_HOST: dict[str, dict[str, Any]] = {
    host: {**facts, "tools_digest": "d1" * 8} for host, facts in CPU_BY_HOST.items()
}
"""The node facts of `CPU_BY_HOST`, each node with the same tools digest."""
NCONNECT_BY_HOST: dict[str, dict[str, Any]] = {
    host: {"mounts": [nfs_mount(n)]}
    for host, n in (("host-a", "1"), ("host-b", "8"), ("host-c", "1"))
}
"""The node facts of each host: one CPU model, and nconnect=1 on host-a and
host-c and nconnect=8 on host-b."""
SPLIT_READERS = ((0, 0), (0, 9), (1, 9), (1, 9))
"""The writer and one reader on node 0, and two readers on node 1."""
MOVED = (None, "inconclusive", "confounded clients: node_facts.cpu_model, ranks.nodes")
MOUNTS_MOVED = (None, "inconclusive", "confounded mount options: nconnect")


Ranks = tuple[tuple[int, int], ...]
"""The node and the op count of each rank of a record, rank 0 first."""


@pytest.mark.parametrize(
    ("clients", "vary", "target", "base", "expected", "found"),
    [
        pytest.param(
            CPU_BY_HOST,
            [],
            [(WRITER_ON_A, ((0, 0), (1, 9)), "1")],
            [(WRITER_ON_B, ((0, 0), (1, 9)), "1")],
            MOVED,
            ["node_facts.cpu_model", "ranks.nodes"],
            id="reader-moved",
        ),
        pytest.param(
            CPU_BY_HOST,
            ["*"],
            [(WRITER_ON_A, ((0, 0), (1, 9)), "1")],
            [(WRITER_ON_B, ((0, 0), (1, 9)), "1")],
            MOVED,
            ["node_facts.cpu_model", "ranks.nodes"],
            id="reader-moved-any-mount",
        ),
        pytest.param(
            TOOLS_BY_HOST,
            [],
            [(WRITER_ON_A, ((0, 0), (1, 9)), "1")],
            [(WRITER_ON_B, ((0, 0), (1, 9)), "1")],
            MOVED,
            ["node_facts.cpu_model", "ranks.nodes"],
            id="reader-moved-same-tools",
        ),
        pytest.param(
            CPU_BY_HOST,
            [],
            [(WRITER_ON_B, ((0, 0), (1, 9)), "1")],
            [(WRITER_ON_B, ((0, 0), (1, 9)), "1")],
            (1.2, "pass", None),
            [],
            id="reader-stays",
        ),
        pytest.param(
            CPU_BY_HOST,
            [],
            [(WRITER_ON_A, SPLIT_READERS, "1")],
            [(WRITER_ON_B, SPLIT_READERS, "1")],
            MOVED,
            ["node_facts.cpu_model", "ranks.nodes"],
            id="readers-moved",
        ),
        pytest.param(
            NCONNECT_BY_HOST,
            [],
            [(WRITER_ON_A, SPLIT_READERS, "1")],
            [(WRITER_ON_B, SPLIT_READERS, "1")],
            MOUNTS_MOVED,
            ["nconnect", "ranks.nodes"],
            id="readers-moved-to-other-mounts",
        ),
        pytest.param(
            NCONNECT_BY_HOST,
            ["clients"],
            [(WRITER_ON_A, SPLIT_READERS, "1")],
            [(("host-b", "host-c"), SPLIT_READERS, "1")],
            MOUNTS_MOVED,
            ["nconnect"],
            id="readers-moved-to-other-mounts-clients-varied",
        ),
        pytest.param(
            NCONNECT_BY_HOST,
            ["clients"],
            [(WRITER_ON_A, SPLIT_READERS, "1")],
            [(("host-c", "host-b"), SPLIT_READERS, "1")],
            (1.2, "pass", None),
            [],
            id="readers-on-the-same-mounts-clients-varied",
        ),
        pytest.param(
            CPU_BY_HOST,
            [],
            [
                (WRITER_ON_B, ((0, 0), (1, 9), (1, 9)), "1"),
                (WRITER_ON_B, ((0, 0), (1, 9), (1, 0)), "8"),
            ],
            [
                (WRITER_ON_B, ((0, 0), (1, 9), (1, 9)), "1"),
                (WRITER_ON_B, ((0, 0), (1, 9), (1, 9)), "8"),
            ],
            (1.2, "pass", None),
            [],
            id="idle-reader",
        ),
        pytest.param(
            CPU_BY_HOST,
            [],
            [(WRITER_ON_B, ((0, 0), (0, 9), (0, 9), (1, 9), (1, 0)), "1")],
            [(WRITER_ON_B, ((0, 0), (0, 9), (0, 9), (1, 9), (1, 9)), "1")],
            MOVED,
            ["node_facts.cpu_model", "ranks.nodes"],
            id="idle-reader-beside-two-nodes",
        ),
        pytest.param(
            CPU_BY_HOST,
            [],
            [(WRITER_ON_B, ((0, 0), (0, 9), (0, 9), (1, 9), (1, 9), (1, 0)), "1")],
            [(WRITER_ON_B, ((0, 0), (0, 0), (0, 9), (1, 9), (1, 0), (1, 0)), "1")],
            (1.2, "pass", None),
            [],
            id="idle-readers-in-proportion",
        ),
    ],
)
def test_confounds_compare_the_clients_that_ran_ops(
    clients: dict[str, dict[str, Any]],
    vary: list[str],
    target: list[tuple[tuple[str, ...], Ranks, str]],
    base: list[tuple[tuple[str, ...], Ranks, str]],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran coord.replace as `(hosts, ranks, nconnect)` of
    `target[i]` or `base[i]`: node n on host `hosts[n]` with the node facts
    `clients[hosts[n]]`, mounting `nconnect` unless those facts give its mount,
    its writer, which runs no op, as rank 0 on node 0, and its readers on node
    1 or on both nodes. Without `clients` in `vary`, both sides hold the same
    hosts, CPUs, and mounts, so only the clients that ran ops tell a target
    whose readers moved, or of whose readers a larger share ran on one host,
    from one whose readers stayed. Each reader that ran an op is an equal share
    of its record, and each record counts once, so a reader that ran no op
    changes nothing when the record's other readers share its node, or when it
    leaves each node the same share of the readers that ran ops. With `clients`
    in `vary`, only the mounts of the readers count. `*` in `vary` waives the
    mount options alone, so a moved reader stays a client confound, and one
    tools digest on every node adds no toolchain confound to it. The plan's
    criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", len(base[0][1]), len(base), vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        hosts, ranks, nconnect = {"a": target, "b": base}[side][p.spec.repeat_index]
        phase = make_phase([(n, 10**9, 4096 * o, o) for n, o in ranks], name="replace")
        r = ops_record(p.spec, side, minute, phase, nconnect)
        facts = [
            f.model_copy(update=clients[hosts[f.node]]) for f in r.node_facts or []
        ]
        named = {"nodes": sorted(hosts), "node_hosts": list(hosts)}
        ranks_info = r.ranks.model_copy(update=named)
        records.append(r.model_copy(update={"ranks": ranks_info, "node_facts": facts}))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


def replace_record(
    spec: JobSpec,
    side: str,
    minute: int,
    nconnect: str,
    ranks: Ranks,
    stonewall_ns: int | None = None,
    wall_ns: int = 10**9,
    hosts: str = "abc",
) -> RunRecord:
    """The coord.replace record of `spec` on target `side` of `ops_ab`, started
    `minute` minutes after BASE, whose `replace` phase ran `ranks`, each rank for
    `wall_ns` under the stonewall `stonewall_ns`, node n on the host named by the
    n-th character of `hosts`, such as host-a for `a`, and mounting the nconnect
    of the n-th character of `nconnect`."""
    phase = make_phase(
        [(n, wall_ns, 4096 * o, o) for n, o in ranks],
        name="replace",
        stonewall_ns=stonewall_ns,
    )
    r = ops_record(spec, side, minute, phase, nconnect[0])
    facts = [
        f.model_copy(update={"mounts": [nfs_mount(nconnect[f.node])]})
        for f in r.node_facts or []
    ]
    named = [f"host-{h}" for h in hosts[: len(facts)]]
    ranks_info = r.ranks.model_copy(
        update={"nodes": sorted(set(named)), "node_hosts": named}
    )
    return r.model_copy(update={"ranks": ranks_info, "node_facts": facts})


READER_ON_EACH = ((0, 0), (0, 9), (1, 9))
"""The writer and one reader on node 0, and one reader on node 1."""
READER_ON_NODE_1 = ((0, 0), (1, 9))
"""The writer alone on node 0, and one reader on node 1."""
UNCHANGED = (None, "inconclusive", "vary keys did not change: nconnect")


@pytest.mark.parametrize(
    ("target", "base", "expected", "found"),
    [
        pytest.param(
            [("18", READER_ON_EACH), ("18", READER_ON_EACH)],
            [("11", READER_ON_EACH), ("88", READER_ON_EACH)],
            UNCHANGED,
            ["vary unchanged: nconnect"],
            id="same-share",
        ),
        pytest.param(
            [("88", READER_ON_EACH), ("88", READER_ON_EACH)],
            [("11", READER_ON_EACH), ("88", READER_ON_EACH)],
            (1.2, "pass", None),
            [],
            id="changed",
        ),
        pytest.param(
            [("11", ((0, 0), (1, 9), (1, 0))), ("88", ((0, 0), (1, 9), (1, 9)))],
            [("11", ((0, 0), (1, 9), (1, 9))), ("88", ((0, 0), (1, 9), (1, 0)))],
            UNCHANGED,
            ["vary unchanged: nconnect"],
            id="idle-readers",
        ),
        pytest.param(
            [
                ("11", ((0, 0), (0, 9), (0, 0), (1, 9), (1, 0))),
                ("88", ((0, 0), (0, 9), (0, 9), (1, 9), (1, 9))),
            ],
            [("18", ((0, 0), (0, 9), (0, 0), (1, 9), (1, 0)))],
            (None, "inconclusive", "missing record"),
            ["vary unchanged: nconnect"],
            id="missing-baseline-record",
        ),
        pytest.param(
            [
                ("11", ((0, 0), (0, 9), (1, 9), (1, 0))),
                ("18", ((0, 0), (0, 9), (0, 9), (1, 9))),
            ],
            [
                ("11", ((0, 0), (0, 9), (0, 9), (1, 9))),
                ("18", ((0, 0), (0, 9), (1, 9), (1, 0))),
            ],
            (1.2, "pass", None),
            [],
            id="readers-per-node",
        ),
        pytest.param(
            [("81", READER_ON_NODE_1), ("81", READER_ON_NODE_1)],
            [("11", READER_ON_NODE_1), ("11", READER_ON_NODE_1)],
            (1.2, "pass", None),
            [],
            id="writer-mount-changed",
        ),
    ],
)
def test_vary_key_changes_with_its_share_of_the_measured_ranks(
    target: list[tuple[str, Ranks]],
    base: list[tuple[str, Ranks]],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran coord.replace as `(nconnect, ranks)` of
    `target[i]` or `base[i]`, with node 0 on host-a and node 1 on host-b, node
    n mounting the nconnect of the n-th character of `nconnect`, and `ranks`
    giving the node and the op count of each rank, rank 0 the writer, which
    runs no op. A baseline of one repeat lacks its second record. The criterion
    varies nconnect, which did not change when each of its values makes up the
    same share of both sides' readers that ran ops, each record weighing the
    same and each of its readers that ran ops an equal part of it. So nconnect
    did not change for a target that mounts nconnect=1 on host-a and
    nconnect=8 on host-b in both repeats, which runs half of its readers on
    each, as the baseline does over its two repeats, though the target pairs
    the two values within each record and the baseline across its records. Nor
    did it change for a target whose nconnect=1 repeat had one reader that ran
    ops and whose nconnect=8 repeat had two, against a baseline with the
    reverse, or for a target with two such readers on nconnect=1 and four on
    nconnect=8, against a baseline whose only record had one on each. It did
    change in `readers-per-node`, where nconnect=1 is 5/6 of the target's
    readers that ran ops and 3/4 of the baseline's, though 4 of each side's 5
    such readers ran on nconnect=1 and each side's nodes mounted the same
    nconnects. Each record's nodes count too, each once, so it also changed in
    `writer-mount-changed`, where only the target's writer node, whose rank ran
    no op, mounted nconnect=8. The plan's criterion and the summary's comparison
    agree, but for a missing record, which leaves the criterion inconclusive
    with `missing record`."""
    plan = ops_ab("coord.replace", "replace", len(base[0][1]), 2, ["nconnect"])
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        repeats = {"a": target, "b": base}[side]
        if p.spec.repeat_index >= len(repeats):
            continue
        nconnect, ranks = repeats[p.spec.repeat_index]
        records.append(replace_record(p.spec, side, minute, nconnect, ranks))
    results = evaluate(plan, records).results
    [result] = [r for r in results if r.metric == "ops_per_s"]
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


GitNodes = tuple[tuple[str, ToolIdentity], ...]
"""The nconnect each node of a record mounted and the git it ran, node 0 first."""
TOOLS_CROSSED = (
    None,
    "inconclusive",
    "confounded toolchain: tools_digest differs by client",
)
STOP_CROSSED = (None, "inconclusive", "confounded stop: stop differs by client")
ONE_NODE_GITS: tuple[GitNodes, ...] = ((("1", GIT_2_39),), (("8", GIT_2_43),))
"""Two repeats of one node, nconnect=1 with git 2.39 and nconnect=8 with 2.43."""
TWO_NODE_GITS: tuple[GitNodes, ...] = ((("1", GIT_2_39), ("8", GIT_2_43)),)
"""One repeat of two nodes, nconnect=1 with git 2.39 and nconnect=8 with 2.43."""


@pytest.mark.parametrize(
    ("vary", "target", "base", "expected", "found"),
    [
        pytest.param(
            [],
            ((("1", GIT_2_43),), (("8", GIT_2_39),)),
            ONE_NODE_GITS,
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="crossed",
        ),
        pytest.param(
            [],
            ((("8", GIT_2_43),), (("1", GIT_2_39),)),
            ONE_NODE_GITS,
            (1.2, "pass", None),
            [],
            id="same-pairs",
        ),
        pytest.param(
            ["*"],
            ((("1", GIT_2_43), ("8", GIT_2_39)),),
            TWO_NODE_GITS,
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="two-nodes-any-mount",
        ),
        pytest.param(
            ["*"],
            ((("8", GIT_2_39), ("1", GIT_2_43)),),
            TWO_NODE_GITS,
            (1.2, "pass", None),
            [],
            id="two-nodes-any-mount-same-gits",
        ),
        pytest.param(
            ["node_facts.tools_digest"],
            ((("1", GIT_2_43),), (("8", GIT_2_39),)),
            ONE_NODE_GITS,
            TOOLS_CROSSED,
            [
                "tools_digest differs by client",
                "vary unchanged: node_facts.tools_digest",
            ],
            id="crossed-digest-key-in-vary",
        ),
    ],
)
def test_toolchain_confound_keeps_its_pairing_with_the_mounts(
    vary: list[str],
    target: tuple[GitNodes, ...],
    base: tuple[GitNodes, ...],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran workflow.git_clone, repeat i as `target[i]` or `base[i]`,
    one rank on each node, node 0 on host-a and node 1 on host-b, each node
    mounting the nconnect and running the git of its entry, on the same client
    facts. Each nconnect and each git makes up half of each side's nodes, so
    only the pairing of each git with its mount tells the crossed target from
    one that repeats the baseline's pairs in the other order. `*` in `vary`
    waives the mount options alone, so the pairing of each git with its host
    still tells two nodes that swapped their gits from two that swapped only
    their mounts. Only `toolchain` waives the gits, so listing the digest's own
    key in `vary` waives nothing. The plan's criterion and the summary's
    comparison agree."""
    plan = ops_ab("workflow.git_clone", "clone", len(base[0]), len(base), vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        nodes = {"a": target, "b": base}[side][p.spec.repeat_index]
        phase = make_phase([(n, 10**9, 0, 10) for n in range(len(nodes))], name="clone")
        r = ops_record(p.spec, side, minute, phase, nodes[0][0])
        facts = [
            f.model_copy(update={"mounts": [nfs_mount(nodes[f.node][0])]})
            for f in r.node_facts or []
        ]
        hosts = list(WRITER_ON_A[: len(nodes)])
        ranks_info = r.ranks.model_copy(update={"nodes": hosts, "node_hosts": hosts})
        r = r.model_copy(update={"ranks": ranks_info, "node_facts": facts})
        records.append(with_tools(r, *([git] for _, git in nodes)))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


Repeat = tuple[str, str, Ranks, tuple[ToolIdentity, ...]]
"""The nconnects and hosts of a coord.replace record as `replace_record` takes
them, its ranks, and the git that each node ran, or no tools."""
READERS_OF_TWO_NODES = ((0, 0), (1, 9), (2, 9))
"""The writer alone on node 0, and one reader on each of nodes 1 and 2."""
READER_OF_TWO_NODES = ((0, 0), (1, 9), (2, 0))
"""`READERS_OF_TWO_NODES` with the reader on node 2 running no op."""
READERS_OF_FOUR_NODES = ((0, 0), (0, 9), (1, 9), (2, 9), (3, 9))
"""The writer and one reader on node 0, and one reader on each of nodes 1 to 3."""


@pytest.mark.parametrize(
    ("target", "base", "expected", "found"),
    [
        pytest.param(
            [("81", "ab", READER_ON_NODE_1, ())],
            [("11", "ab", READER_ON_NODE_1, ())],
            MOUNTS_MOVED,
            ["nconnect"],
            id="writer-mount-differs",
        ),
        pytest.param(
            [("81", "ab", READER_ON_NODE_1, ()), ("11", "ab", READER_ON_NODE_1, ())],
            [("11", "ab", READER_ON_NODE_1, ()), ("81", "ab", READER_ON_NODE_1, ())],
            (1.2, "pass", None),
            [],
            id="writer-mounts-in-another-order",
        ),
        pytest.param(
            [("81", "ab", ((0, 0), (0, 0), (1, 9)), ())],
            [("81", "ab", ((0, 0), (1, 9), (1, 0)), ())],
            (1.2, "pass", None),
            [],
            id="idle-rank-on-the-other-node",
        ),
        pytest.param(
            [("81", "ab", READER_ON_NODE_1, ())],
            [("81", "ba", READER_ON_NODE_1, ())],
            (None, "inconclusive", "confounded clients: ranks.nodes"),
            ["ranks.nodes"],
            id="hosts-swapped",
        ),
        pytest.param(
            [
                ("11", "ab", READER_ON_NODE_1, (GIT_2_43, GIT_2_43)),
                ("81", "ab", READER_ON_NODE_1, (GIT_2_39, GIT_2_43)),
            ],
            [
                ("11", "ab", READER_ON_NODE_1, (GIT_2_39, GIT_2_43)),
                ("81", "ab", READER_ON_NODE_1, (GIT_2_43, GIT_2_43)),
            ],
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="writer-gits-crossed-with-its-mounts",
        ),
        pytest.param(
            [
                ("81", "ab", READER_ON_NODE_1, (GIT_2_43, GIT_2_43)),
                ("11", "ab", READER_ON_NODE_1, (GIT_2_39, GIT_2_43)),
            ],
            [
                ("11", "ab", READER_ON_NODE_1, (GIT_2_39, GIT_2_43)),
                ("81", "ab", READER_ON_NODE_1, (GIT_2_43, GIT_2_43)),
            ],
            (1.2, "pass", None),
            [],
            id="writer-gits-in-another-order",
        ),
        pytest.param(
            [
                ("811", "abc", READER_OF_TWO_NODES, ()),
                ("111", "abc", READERS_OF_TWO_NODES, ()),
            ],
            [
                ("111", "abc", READER_OF_TWO_NODES, ()),
                ("811", "abc", READERS_OF_TWO_NODES, ()),
            ],
            MOUNTS_MOVED,
            ["nconnect", "ranks.nodes"],
            id="readers-crossed-with-the-writers-mount",
        ),
        pytest.param(
            [
                ("811", "abc", READER_OF_TWO_NODES, ()),
                ("111", "abc", READERS_OF_TWO_NODES, ()),
            ],
            [
                ("111", "abc", READERS_OF_TWO_NODES, ()),
                ("811", "abc", READER_OF_TWO_NODES, ()),
            ],
            (1.2, "pass", None),
            [],
            id="readers-and-writer-mounts-in-another-order",
        ),
        pytest.param(
            [("18", "ab", ((0, 0), (0, 9), (1, 9), (1, 0)), ())],
            [("81", "ba", ((0, 0), (0, 9), (1, 9), (1, 0)), ())],
            (1.2, "pass", None),
            [],
            id="writer-moved-beside-an-idle-reader",
        ),
    ],
)
def test_confounds_compare_every_nodes_configuration(
    target: list[Repeat],
    base: list[Repeat],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran coord.replace as `(nconnect, hosts, ranks,
    gits)` of `target[i]` or `base[i]`, as `replace_record` builds it, node n
    running the git `gits[n]`: its writer, which runs no op, on node 0, and its
    readers on the other nodes. The configuration of every node of a rank on
    the measured target counts once, whether its ranks ran ops or not, so a
    target whose writer's node mounted nconnect=8 differs from a baseline whose
    writer's node mounted nconnect=1, though every reader mounted nconnect=1,
    and so does a target whose writer's node ran git 2.43 on nconnect=1 and git
    2.39 on nconnect=8 against a baseline with the swap, though each git makes
    up the same share of both sides' nodes. A record's nodes and its readers
    that ran ops count together, so a target whose writer's node mounted
    nconnect=8 in the repeat where one of its two readers ran ops, against a
    baseline whose writer's node did so in the repeat where both did, differs
    too, though each side holds the same readers and the same nodes. Swapping
    the hosts of the writer's node and the reader's node, each node keeping its
    mount, moves the hosts alone. The same records in another repeat order do
    not differ, nor does a rank that ran no op on the other node. A
    configuration holds no rank's role, so a target whose writer shares host-a
    and nconnect=1 with a reader, beside a reader and an idle reader on host-b
    with nconnect=8, holds the same configurations as a baseline that swapped
    the two nodes' hosts and mounts, and passes, though its writer ran on the
    other mount. The plan's criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", len(base[0][2]), len(base))
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        nconnect, hosts, ranks, gits = {"a": target, "b": base}[side][
            p.spec.repeat_index
        ]
        r = replace_record(p.spec, side, minute, nconnect, ranks, hosts=hosts)
        records.append(with_tools(r, *([g] for g in gits)) if gits else r)
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


Factless = tuple[str, Ranks, tuple[ToolIdentity | None, ...], bool]
"""The nconnects of a coord.replace record as `replace_record` takes them, its
ranks, the git that each node ran, or None for a node that identified no tools,
and whether the stonewall ended its phase."""
IDLE_WRITER: Factless = ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False)
"""The writer alone on node 0 and one reader on node 1, both nodes on nconnect=1
and git 2.43, out of work before the stonewall."""
FACTLESS = [
    "node_facts incomplete",
    "node_facts.cpu_model",
    "node_facts.cpus",
    "node_facts.kernel",
]
"""The client confounds of a record that holds no facts for one of its nodes."""


@pytest.mark.parametrize(
    ("vary", "target", "base", "factless", "expected", "found"),
    [
        pytest.param(
            ["clients"],
            [IDLE_WRITER],
            [IDLE_WRITER],
            {"a": (0,)},
            (1.2, "pass", None),
            [],
            id="idle-node-clients-varied",
        ),
        pytest.param(
            [],
            [IDLE_WRITER],
            [IDLE_WRITER],
            {"a": (0,)},
            (None, "inconclusive", f"confounded clients: {', '.join(FACTLESS)}"),
            FACTLESS,
            id="idle-node",
        ),
        pytest.param(
            ["clients"],
            [IDLE_WRITER],
            [IDLE_WRITER],
            {"a": (1,)},
            (1.2, "pass", None),
            [],
            id="reader-node-clients-varied",
        ),
        pytest.param(
            ["clients"],
            [IDLE_WRITER],
            [IDLE_WRITER],
            {"a": (0, 1)},
            (1.2, "pass", None),
            [],
            id="no-node-facts-clients-varied",
        ),
        pytest.param(
            ["clients"],
            [("11", READER_ON_NODE_1, (None, GIT_2_43), False)],
            [IDLE_WRITER],
            {},
            (1.2, "pass", None),
            [],
            id="idle-node-without-tools-clients-varied",
        ),
        pytest.param(
            ["clients"],
            [("81", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False)],
            [IDLE_WRITER],
            {"a": (0,), "b": (0,)},
            MOUNTS_MOVED,
            ["nconnect"],
            id="idle-nodes-mount-moved-clients-varied",
        ),
        pytest.param(
            [],
            [("81", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False)],
            [IDLE_WRITER],
            {"a": (0,), "b": (0,)},
            MOUNTS_MOVED,
            ["nconnect", "node_facts incomplete"],
            id="idle-nodes-mount-moved",
        ),
        pytest.param(
            ["clients"],
            [("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False)],
            [("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False)],
            {"a": (0,)},
            (1.2, "pass", None),
            [],
            id="idle-nodes-mount-same-clients-varied",
        ),
        pytest.param(
            ["clients"],
            [
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), False),
                ("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False),
            ],
            [
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False),
                ("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), False),
            ],
            {"a": (0,), "b": (0,)},
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="reader-gits-crossed-with-its-mounts",
        ),
        pytest.param(
            ["clients"],
            [
                ("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), False),
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False),
            ],
            [
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False),
                ("18", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), False),
            ],
            {"a": (0,), "b": (0,)},
            (1.2, "pass", None),
            [],
            id="reader-gits-in-another-order",
        ),
        pytest.param(
            ["clients"],
            [
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), True),
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), False),
            ],
            [
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_43), False),
                ("11", READER_ON_NODE_1, (GIT_2_43, GIT_2_39), True),
            ],
            {"a": (0,), "b": (0,)},
            STOP_CROSSED,
            ["stop differs by client"],
            id="reader-stops-crossed-with-its-gits",
        ),
        pytest.param(
            ["clients"],
            [
                ("11", READER_ON_NODE_1, (None, GIT_2_39), False),
                ("18", READER_ON_NODE_1, (None, GIT_2_43), False),
            ],
            [
                ("11", READER_ON_NODE_1, (None, GIT_2_43), False),
                ("18", READER_ON_NODE_1, (None, GIT_2_39), False),
            ],
            {},
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="reader-gits-crossed-beside-a-node-without-tools",
        ),
        pytest.param(
            ["clients"],
            [("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), False)],
            [("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_39, GIT_2_43), False)],
            {"a": (0,), "b": (0,)},
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="two-readers-gits-crossed-with-their-mounts",
        ),
        pytest.param(
            ["clients"],
            [
                ("111", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_39, GIT_2_43), False),
                ("181", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_43), False),
            ],
            [
                ("111", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_43), False),
                ("181", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_39, GIT_2_43), False),
            ],
            {"a": (2,), "b": (2,)},
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="reader-gits-crossed-beside-a-readers-node-without-facts",
        ),
        pytest.param(
            ["clients"],
            [
                ("118", READERS_OF_TWO_NODES, (None, None, None), False),
                ("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), False),
            ],
            [("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), False)] * 2,
            {},
            (1.2, "pass", None),
            [],
            id="record-without-tools-beside-two-gits",
        ),
        pytest.param(
            ["clients"],
            [("148", READERS_OF_TWO_NODES, (None, GIT_2_43, GIT_2_39), False)],
            [("148", READERS_OF_TWO_NODES, (GIT_2_43, None, GIT_2_39), False)],
            {},
            (1.2, "pass", None),
            [],
            id="other-nodes-without-tools-beside-two-gits",
        ),
        pytest.param(
            ["clients"],
            [("118", READERS_OF_TWO_NODES, (GIT_2_43, None, GIT_2_43), False)],
            [("118", READERS_OF_TWO_NODES, (None, None, GIT_2_43), False)],
            {},
            (1.2, "pass", None),
            [],
            id="nodes-without-tools-beside-one-git",
        ),
        pytest.param(
            ["clients"],
            [
                ("118", READERS_OF_TWO_NODES, (None, None, None), True),
                ("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), False),
            ],
            [
                ("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), True),
                ("118", READERS_OF_TWO_NODES, (GIT_2_43, GIT_2_43, GIT_2_39), False),
            ],
            {},
            (1.2, "pass", None),
            [],
            id="record-without-tools-beside-two-gits-and-two-stops",
        ),
        pytest.param(
            ["clients"],
            [("1188", READERS_OF_FOUR_NODES, (GIT_2_43, GIT_2_39) * 2, False)],
            [("1188", READERS_OF_FOUR_NODES, (GIT_2_43,) * 2 + (GIT_2_39,) * 2, False)],
            {},
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="four-nodes-gits-crossed-with-their-mounts",
        ),
    ],
)
def test_a_node_without_facts_or_tools_hides_no_known_difference(
    vary: list[str],
    target: list[Factless],
    base: list[Factless],
    factless: dict[str, tuple[int, ...]],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran coord.replace under a 2 s stonewall as
    `(nconnect, ranks, gits, stonewalled)` of `target[i]` or `base[i]`, its
    writer, which runs no op, on node 0 and its readers on the other nodes,
    and with `READERS_OF_FOUR_NODES` one reader on node 0 too, node n on
    host-a, host-b, host-c, or host-d, mounting the n-th nconnect,
    and running the n-th git of `gits`, or no tools for None, its phase ending
    at the stonewall when `stonewalled` is set, else running out of work before
    it. The target's `mount_options` holds node 0's nconnect. The records of
    side `s` hold no facts for the nodes `factless[s]`. A node without facts
    still counts among its record's nodes, with the target's `mount_options` as
    its mount, and its missing facts count as client facts, which `clients` in
    `vary` waives. So a writer's node without facts on both sides that mounted
    nconnect=8 on the target against nconnect=1 on the baseline gives
    `nconnect`, also without `clients` in `vary`, while a target that alone
    lacks the facts of its writer's node, which mounted what the baseline's
    did, passes. A node without facts or without tools names no tools digest.
    Beside such a node, the other nodes' digests and the stops keep their
    pairing with the readers' mounts and with each other: a target whose
    reader ran git 2.39 on nconnect=1 and git 2.43 on nconnect=8, against a
    baseline with the swap, gives `tools_digest differs by client`, beside a
    writer's node without facts or without tools or a reader's node without
    facts, as do two readers that swapped their gits, and a target whose
    reader ended at the stonewall on git 2.43 and ran out of work on git 2.39,
    against a baseline with the swap, gives `stop differs by client`. Four
    nodes that ran git 2.43, 2.39, 2.43, and 2.39 on nconnect 1, 1, 8, and 8,
    against 2.43, 2.43, 2.39, and 2.39, give `tools_digest differs by client`
    too. The same pairs in another order pass, and so do a node without facts
    or without tools beside nodes that all ran git 2.43 and a record without
    facts for any node. A node without tools takes the git that its host ran
    in the records of both sides, when it ran one, so a target record without
    tools beside one that ran git 2.43 on host-a and host-b and git 2.39 on
    host-c, against a baseline of two such records, passes, also when the
    first record of each side ended at the stonewall and the second ran out of
    work, as does a target whose writer's node ran no tools against a baseline
    whose reader's node on host-b ran none. Without `clients` in `vary`, a
    target that lacks the facts of its writer's node gives `node_facts
    incomplete` and the facts that only the baseline's writer's node holds. The
    plan's criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", len(base[0][1]), len(base), vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        nconnect, ranks, gits, stonewalled = {"a": target, "b": base}[side][
            p.spec.repeat_index
        ]
        wall = 3 * 10**9 if stonewalled else 10**9
        r = replace_record(
            p.spec, side, minute, nconnect, ranks, 2 * 10**9, wall, "abcd"
        )
        r = with_tools(r, *([] if g is None else [g] for g in gits))
        facts = [f for f in r.node_facts or [] if f.node not in factless.get(side, ())]
        r = r.model_copy(update={"node_facts": facts})
        records.append(r)
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


GIT_2_40 = ToolIdentity(name="git", version="git version 2.40.1", sha256="d" * 64)
GIT_2_41 = ToolIdentity(name="git", version="git version 2.41.0", sha256="e" * 64)
Hosted = tuple[str, str, Ranks, tuple[ToolIdentity | None, ...], bool]
"""The hosts and nconnects of a coord.replace record as `replace_record` takes
them, its ranks, the git that each node ran, or None for a node that identified
no tools, and whether the stonewall ended its phase."""
TWO_GITS = (GIT_2_43, GIT_2_43, GIT_2_39)
"""git 2.43 on nodes 0 and 1 and git 2.39 on node 2."""
NO_TOOLS = (None, None, None)
"""Three nodes that identified no tools."""
IDLE_TWO = ((0, 0), (1, 0), (2, 9), (3, 9))
"""The writer alone on node 0, a reader that runs no op on node 1, and one
reader on each of nodes 2 and 3."""
VARIES = {
    "no-vary": [],
    "clients": ["clients"],
    "any-mount": ["*"],
    "any-mount-and-clients": ["*", "clients"],
}


@pytest.mark.parametrize(
    ("vary", "target", "base", "node_hosts", "expected", "found"),
    [
        *(
            pytest.param(
                vary,
                [
                    ("abc", n, READERS_OF_TWO_NODES, NO_TOOLS, False),
                    ("abc", n, READERS_OF_TWO_NODES, TWO_GITS, False),
                ],
                [("abc", n, READERS_OF_TWO_NODES, TWO_GITS, False)] * 2,
                True,
                (1.2, "pass", None),
                [],
                id=f"record-without-tools-nconnect-{n}-{name}",
            )
            for n in ("111", "118")
            for name, vary in VARIES.items()
        ),
        pytest.param(
            ["clients"],
            [
                ("def", "118", READERS_OF_TWO_NODES, NO_TOOLS, False),
                ("def", "118", READERS_OF_TWO_NODES, TWO_GITS, False),
            ],
            [("abc", "118", READERS_OF_TWO_NODES, TWO_GITS, False)] * 2,
            True,
            (1.2, "pass", None),
            [],
            id="record-without-tools-on-other-hosts",
        ),
        pytest.param(
            ["clients"],
            [
                ("abcd", "1111", IDLE_TWO, (None, GIT_2_39, GIT_2_43, GIT_2_43), False),
                (
                    "abcd",
                    "1111",
                    IDLE_TWO,
                    (GIT_2_40, GIT_2_41, GIT_2_43, GIT_2_43),
                    False,
                ),
            ],
            [
                ("efcd", "1111", IDLE_TWO, (None, GIT_2_39, GIT_2_43, GIT_2_43), False),
                (
                    "efcd",
                    "1111",
                    IDLE_TWO,
                    (GIT_2_41, GIT_2_40, GIT_2_43, GIT_2_43),
                    False,
                ),
            ],
            True,
            (1.2, "pass", None),
            [],
            id="missing-digests-on-moved-hosts",
        ),
        pytest.param(
            ["clients"],
            [
                ("abc", "118", READERS_OF_TWO_NODES, NO_TOOLS, False),
                ("abc", "111", READERS_OF_TWO_NODES, TWO_GITS, False),
            ],
            [
                ("def", "118", READERS_OF_TWO_NODES, TWO_GITS, False),
                ("def", "111", READERS_OF_TWO_NODES, TWO_GITS, False),
            ],
            True,
            (1.2, "pass", None),
            [],
            id="missing-digest-on-a-host-that-mounted-another-nconnect",
        ),
        pytest.param(
            ["clients"],
            [
                ("bca", "111", READERS_OF_TWO_NODES, NO_TOOLS, False),
                ("abc", "111", READERS_OF_TWO_NODES, TWO_GITS, False),
            ],
            [
                (
                    "def",
                    "111",
                    READERS_OF_TWO_NODES,
                    (GIT_2_43, GIT_2_39, GIT_2_43),
                    False,
                ),
                ("abc", "111", READERS_OF_TWO_NODES, TWO_GITS, False),
            ],
            True,
            (1.2, "pass", None),
            [],
            id="record-without-tools-on-hosts-in-other-roles",
        ),
        *(
            pytest.param(
                ["clients"],
                [("abc", "111", READERS_OF_TWO_NODES, TWO_GITS, False)] * 2,
                [(hosts, "111", READERS_OF_TWO_NODES, NO_TOOLS, False)] * 2,
                True,
                (1.2, "pass", None),
                [],
                id=f"baseline-without-tools-on-hosts-{hosts}",
            )
            for hosts in ("abd", "cab")
        ),
        pytest.param(
            ["clients"],
            [
                ("abc", "111", READERS_OF_TWO_NODES, NO_TOOLS, False),
                ("abc", "111", READERS_OF_TWO_NODES, (GIT_2_43,) * 3, False),
                ("def", "111", READERS_OF_TWO_NODES, (GIT_2_39,) * 3, False),
                ("def", "111", READERS_OF_TWO_NODES, NO_TOOLS, False),
            ],
            [
                *[("abc", "111", READERS_OF_TWO_NODES, (GIT_2_43,) * 3, False)] * 2,
                *[("def", "111", READERS_OF_TWO_NODES, (GIT_2_39,) * 3, False)] * 2,
            ],
            False,
            (1.2, "pass", None),
            [],
            id="records-without-tools-or-node-hosts",
        ),
    ],
)
def test_a_missing_tools_digest_takes_its_hosts_digest(
    vary: list[str],
    target: list[Hosted],
    base: list[Hosted],
    node_hosts: bool,
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran coord.replace under a 2 s stonewall as `(hosts,
    nconnect, ranks, gits, stonewalled)` of `target[i]` or `base[i]`, its
    writer, which runs no op, on node 0, node n on the host named by the n-th
    letter of `hosts`, such as host-a for `a`, mounting the n-th nconnect, and
    running the n-th git of `gits`, or no tools for None, its phase ending at
    the stonewall when `stonewalled` is set, else running out of work before it.
    Every record names its nodes' hosts in `ranks.node_hosts` when `node_hosts`
    is set, and none does otherwise. A node without tools takes the git that its
    host ran in the records of both sides, when it ran one, whatever `vary`
    lists. So a target record without tools beside one that ran git 2.43 on
    host-a and host-b and git 2.39 on host-c, against a baseline of two such
    records, passes with no `vary`, with `clients`, with `*`, and with both, on
    nconnect=1 everywhere and with nconnect=8 on host-c. With `clients`, such a
    target on host-d, host-e, and host-f, whose second record names their gits,
    passes too, and so does a target whose record without tools mounted
    nconnect=8 on host-c and whose record with the gits mounted nconnect=1
    there, against a baseline of two records with the gits on host-d, host-e,
    and host-f that mounted the same. A node takes its host's git whatever role
    and node number that host had in the records that name the git. So with
    `clients`, a target whose record without tools ran its writer on host-b and
    its readers on host-c and host-a, beside its record with the gits, whose
    writer ran on host-a, passes against a baseline whose records ran git 2.43,
    git 2.39, and git 2.43 on host-d, host-e, and host-f, the gits that the
    record without tools takes from its hosts, and the target's gits on its
    hosts. When no record names its nodes' hosts, a node's host is its record's
    `ranks.nodes`, all of its hosts. So with `clients`, a target of four
    records, one without tools and one that ran git 2.43 on every node, both on
    host-a, host-b, and host-c, then one that ran git 2.39 on every node and one
    without tools, both on host-d, host-e, and host-f, passes against a baseline
    that ran git 2.43 twice on the first hosts and git 2.39 twice on the others.
    The sides also compare as their records hold the digests, so a target and a
    baseline whose writer's node ran no tools on host-a and on host-e, each
    beside a record whose writer's node and idle reader's node ran git 2.40 and
    git 2.41 on the target and git 2.41 and git 2.40 on the baseline, pass,
    though host-a and host-e ran other gits. A baseline whose records name no
    tools never differs, also when its nodes ran on host-a, host-b, and host-d
    or on host-c, host-a, and host-b, so that the gits its hosts ran in the
    target's records would give its readers other gits than the target's readers
    ran. The plan's criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", len(base[0][2]), len(base), vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        hosts, nconnect, ranks, gits, stonewalled = {"a": target, "b": base}[side][
            p.spec.repeat_index
        ]
        wall = 3 * 10**9 if stonewalled else 10**9
        r = replace_record(
            p.spec, side, minute, nconnect, ranks, 2 * 10**9, wall, hosts
        )
        if not node_hosts:
            r = r.model_copy(
                update={"ranks": r.ranks.model_copy(update={"node_hosts": []})}
            )
        records.append(with_tools(r, *([] if g is None else [g] for g in gits)))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


class Ran(NamedTuple):
    """What a coord.replace record of `ran_record` ran besides its hosts and
    gits: every node with the kernel `kernel`, the CPU model `cpu_model`, the
    CPU count `cpus`, and every module of `client` in `CLIENT_MODULES` of
    srcversion `modules`, `platform` as its `tool.platform`, its phase ending
    at the stonewall when `stonewalled` is set, else running out of work before
    it, and its target on the filesystem of `client` in `CLIENT_MOUNTS`, which
    every node mounted with the other options there when `remounted` is set,
    else with the usual ones."""

    kernel: str = "6.8.0-1"
    cpu_model: str = "Xeon"
    cpus: int = 112
    modules: str = "v1"
    platform: str = "Linux"
    stonewalled: bool = False
    client: str = "nfs"
    remounted: bool = False


CLIENT_MOUNTS = {
    "nfs": (
        "nfs4",
        "srv:/export",
        {**NFS, "nconnect": "1"},
        {**NFS, "vers": "4.1", "nconnect": "8", "hard": ""},
    ),
    "lustre": (
        "lustre",
        "mgs@tcp:/fs",
        {"stripe_count": "1"},
        {"stripe_count": "2", "flock": ""},
    ),
}
"""For each client of `CLIENT_MODULES`, the filesystem of a target that it
serves, the target's mount source, its usual mount options, and its other
mount options."""


def ran_record(
    spec: JobSpec,
    side: str,
    minute: int,
    hosts: str,
    gits: tuple[ToolIdentity | None, ...],
    ran: Ran,
) -> RunRecord:
    """The coord.replace record of `spec` on target `side` of `ops_ab`, started
    `minute` minutes after BASE, under a 2 s stonewall, its writer, which runs
    no op, on node 0 and a reader on each of nodes 1 and 2, node n on the host
    named by the n-th letter of `hosts` and running the n-th git of `gits`, or
    no tools for None, that ran what `ran` gives."""
    wall = 3 * 10**9 if ran.stonewalled else 10**9
    r = replace_record(
        spec, side, minute, "111", READERS_OF_TWO_NODES, 2 * 10**9, wall, hosts
    )
    fs_type, source, usual, other = CLIENT_MOUNTS[ran.client]
    options = other if ran.remounted else usual
    module = ModuleIdentity(version=None, srcversion=ran.modules)
    update: dict[str, Any] = {
        "kernel": ran.kernel,
        "cpu_model": ran.cpu_model,
        "cpus": ran.cpus,
        "modules": dict.fromkeys(CLIENT_MODULES[ran.client], module),
        "mounts": [NodeMount(source=source, options=options)],
    }
    target = r.target.model_copy(
        update={"fs_type": fs_type, "mount_source": source, "mount_options": options}
    )
    r = r.model_copy(
        update={
            "target": target,
            "node_facts": [f.model_copy(update=update) for f in r.node_facts or []],
            "tool": r.tool.model_copy(update={"platform": ran.platform}),
        }
    )
    return with_tools(r, *([] if g is None else [g] for g in gits))


@pytest.mark.parametrize(
    ("vary", "target", "base"),
    [
        *(
            pytest.param(
                ["clients"],
                [("abc", NO_TOOLS, ran), ("abc", TWO_GITS, Ran(client=ran.client))],
                [("def", TWO_GITS, ran), ("abc", TWO_GITS, Ran(client=ran.client))],
                id=name,
            )
            for name, ran in (
                ("kernel", Ran(kernel="6.9.0-1")),
                ("cpu-model", Ran(cpu_model="Epyc")),
                ("cpu-count", Ran(cpus=64)),
                ("nfs-modules", Ran(modules="v2")),
                ("platform", Ran(platform="Linux-6.9.0-1")),
                ("stop", Ran(stonewalled=True)),
                *(
                    (
                        f"everything-on-{client}",
                        Ran(
                            kernel="6.9.0-1",
                            cpu_model="Epyc",
                            cpus=64,
                            modules="v2",
                            platform="Linux-6.9.0-1",
                            stonewalled=True,
                            client=client,
                            remounted=True,
                        ),
                    )
                    for client in CLIENT_MODULES
                ),
            )
        ),
        pytest.param(
            ["*", "clients"],
            [("abc", NO_TOOLS, Ran()), ("def", TWO_GITS, Ran())],
            [
                ("abc", TWO_GITS, Ran(client="lustre")),
                ("def", TWO_GITS, Ran(client="lustre")),
            ],
            id="filesystem",
        ),
    ],
)
def test_a_missing_tools_digest_takes_its_hosts_digest_whatever_else_differs(
    vary: list[str],
    target: list[tuple[str, tuple[ToolIdentity | None, ...], Ran]],
    base: list[tuple[str, tuple[ToolIdentity | None, ...], Ran]],
) -> None:
    """Repeat i of each side ran coord.replace as `ran_record` builds it from
    `(hosts, gits, ran)` of `target[i]` or `base[i]`: its writer, which runs no
    op, on node 0 and a reader on each of nodes 1 and 2, node n on the host
    named by the n-th letter of `hosts`, such as host-a for `a`, running the
    n-th git of `gits`, or no tools for None, and what `ran` gives, so every
    node shows every module of its target's client. A node without tools takes
    the git that its host ran in the records of both sides whatever else its
    record ran, the role and node number of its host included, which the case
    `record-without-tools-on-hosts-in-other-roles` of
    test_a_missing_tools_digest_takes_its_hosts_digest pins. With `clients` in
    `vary`, the target's first record names no tools on host-a, host-b, and
    host-c, and its second ran git 2.43 on host-a and host-b and git 2.39 on
    host-c. The first ran another kernel, CPU model, CPU count, srcversion of
    every module of its target's client, or platform than the second, or ended
    at the stonewall where the second ran out of work, each alone on nfs4. On
    the filesystem of each client of `CLIENT_MODULES`, nfs4 and lustre, the
    first differs from the second in all of these at once and in its mount
    options. Against a baseline that ran the same two records with those gits,
    the first on host-d, host-e, and host-f, the target passes. With `*` and
    `clients` in `vary`, an nfs4 target whose record without tools ran on
    host-a, host-b, and host-c and whose record with those gits ran on host-d,
    host-e, and host-f passes against a lustre baseline that ran those gits on
    both sets of hosts. The plan's criterion and the summary's comparison
    agree."""
    plan = ops_ab("coord.replace", "replace", 3, 2, vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        hosts, gits, ran = {"a": target, "b": base}[side][p.spec.repeat_index]
        records.append(ran_record(p.spec, side, minute, hosts, gits, ran))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        1.2,
        "pass",
        None,
        [],
    )


def test_a_missing_tools_digest_takes_its_hosts_digest_whatever_cpus_it_ran() -> None:
    """Each side ran agent.session twice with one rank on each of two nodes of
    the same CPU model, CPU count, and kernel, every node mounting nconnect=1.
    The target's first record named no tools on host-a and host-b, its ranks
    with 8 CPUs allowed by their cgroups' quota, and its second ran git 2.43 on
    host-a and git 2.39 on host-b with 4 CPUs. The baseline ran those gits with
    8 CPUs on host-c and host-d and with 4 CPUs on host-a and host-b. A node
    without tools takes the git that its host ran in the records of both sides
    whatever CPUs its rank ran, so with `clients` in `vary` the target passes.
    The plan's criterion and the summary's comparison agree."""
    none: tuple[ToolIdentity | None, ...] = (None, None)
    gits: tuple[ToolIdentity | None, ...] = (GIT_2_43, GIT_2_39)
    target = [("ab", none, 8), ("ab", gits, 4)]
    base = [("cd", gits, 8), ("ab", gits, 4)]
    plan = ops_ab("agent.session", "steady", 2, 2, ["clients"])
    records, raws = [], {}
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        hosts, ran, cpus = {"a": target, "b": base}[side][p.spec.repeat_index]
        phase = make_phase([(n, 60 * 10**9, 0, 21600) for n in (0, 1)], name="steady")
        r = ops_record(p.spec, side, minute, phase, "1")
        named = [f"host-{h}" for h in hosts]
        ranks = r.ranks.model_copy(update={"nodes": named, "node_hosts": named})
        r = r.model_copy(update={"ranks": ranks})
        records.append(with_tools(r, *([] if g is None else [g] for g in ran)))
        raws[r.run_id] = {"steady": [steady_doc(cpus)] * 2}
    [result] = evaluate(plan, records, raws=raws).results
    rows = build_summary(records, plan=plan, raws=raws).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        1.2,
        "pass",
        None,
        [],
    )


def test_a_missing_tools_digest_takes_its_hosts_digest_at_another_rank_count() -> None:
    """Level 1 of a nodes sweep of agent.session ran four records of one rank on
    one node, each rank with 8 CPUs allowed by its cgroup's quota: two named no
    tools, on host-a and on host-c, one ran git 2.43 on host-e, and one ran git
    2.39 on host-g. Level 2 ran four records of one such rank on each of two
    nodes: git 2.43 on host-a and host-b and on host-e and host-f, and git 2.39
    on host-c and host-d and on host-g and host-h. A node without tools takes
    the git that its host ran in the records of both sides whatever rank count
    its record ran, so `confounds` of level 1 against level 2 with `clients` in
    `vary`, as `summary.scaling_confounds` compares them, finds no mount,
    client, toolchain, or stop difference. Against a level 2 whose records on
    host-a and host-b and on host-c and host-d ran on host-i and host-j and on
    host-k and host-l instead, host-a and host-c name no digest, and the
    toolchain differs by client."""
    raws: dict[str, dict[str, list[Any]]] = {}

    def swept(minute: int, hosts: str, git: ToolIdentity | None) -> RunRecord:
        phase = make_phase(
            [(n, 60 * 10**9, 0, 21600) for n in range(len(hosts))], name="steady"
        )
        r = make_record(phase, scenario="agent.session", run_id=f"run-{minute}")
        named = [f"host-{h}" for h in hosts]
        ranks = r.ranks.model_copy(update={"nodes": named, "node_hosts": named})
        raws[r.run_id] = {"steady": [steady_doc(8)] * len(hosts)}
        r = r.model_copy(update={"ranks": ranks})
        return with_tools(r, *([] if git is None else [git] for _ in hosts))

    one = [
        swept(0, "a", None),
        swept(1, "c", None),
        swept(2, "e", GIT_2_43),
        swept(3, "g", GIT_2_39),
    ]
    two = [
        swept(4, "ab", GIT_2_43),
        swept(5, "cd", GIT_2_39),
        swept(6, "ef", GIT_2_43),
        swept(7, "gh", GIT_2_39),
    ]
    found = confounds(one, two, {"clients"}, "steady", raws)
    assert (found.mount, found.clients, found.toolchain, found.stop) == (
        set(),
        set(),
        set(),
        set(),
    )
    moved = [swept(8, "ij", GIT_2_43), swept(9, "kl", GIT_2_39), *two[2:]]
    found = confounds(one, moved, {"clients"}, "steady", raws)
    assert (found.mount, found.clients, found.toolchain, found.stop) == (
        set(),
        set(),
        {"tools_digest differs by client"},
        set(),
    )


SHARES_SHIFTED = (
    "tools_digest differs: 8a6d22231f153cfc vs 5e6d2d8042d22b50 (2 of 6) + "
    "8a6d22231f153cfc (4 of 6)"
)
"""The target's known digest, git 2.39 on 3 nodes, against the baseline's git
2.43 on 2 of its 6 nodes and git 2.39 on 4."""
NODE_SHIFTED = (
    "tools_digest differs: 5e6d2d8042d22b50 (2 of 4) + 8a6d22231f153cfc (2 of 4) "
    "vs 5e6d2d8042d22b50 (4 of 6) + 8a6d22231f153cfc (2 of 6)"
)
"""The target's known digests, git 2.43 and git 2.39 on 2 of its 4 nodes each,
against the baseline's git 2.43 on 4 of its 6 nodes and git 2.39 on 2."""
Limited = tuple[str, tuple[ToolIdentity | None, ...] | None, bool]
"""The hosts of a coord.replace record as `replace_record` takes them, the git
that each node ran, None for a node that identified no tools, or None for a
record without node facts, and whether the stonewall ended its phase."""


@pytest.mark.parametrize(
    ("target", "base", "expected", "found"),
    [
        pytest.param(
            [("def", NO_TOOLS, False), ("abc", TWO_GITS, False)],
            [("abc", TWO_GITS, False)] * 2,
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="record-without-tools-on-hosts-that-name-no-digest",
        ),
        pytest.param(
            [("def", None, False), ("abc", TWO_GITS, False)],
            [("abc", TWO_GITS, False)] * 2,
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="record-without-facts-on-hosts-that-name-no-digest",
        ),
        pytest.param(
            [("abc", NO_TOOLS, True), ("abc", TWO_GITS, False)],
            [("abc", (GIT_2_43, GIT_2_39, GIT_2_43), True), ("abc", TWO_GITS, False)],
            TOOLS_CROSSED,
            ["tools_digest differs by client"],
            id="hosts-that-ran-two-gits",
        ),
        pytest.param(
            [("abc", NO_TOOLS, False), ("def", (GIT_2_39,) * 3, False)],
            [("abc", TWO_GITS, False), ("def", (GIT_2_39,) * 3, False)],
            (None, "inconclusive", f"confounded toolchain: {SHARES_SHIFTED}"),
            [SHARES_SHIFTED],
            id="record-without-tools-shifts-the-digest-shares",
        ),
        pytest.param(
            [("abc", (GIT_2_43, None, GIT_2_39), False)] * 2,
            [("abc", TWO_GITS, False)] * 2,
            (None, "inconclusive", f"confounded toolchain: {NODE_SHIFTED}"),
            [NODE_SHIFTED],
            id="node-without-tools-shifts-the-digest-shares",
        ),
    ],
)
def test_a_missing_tools_digest_can_give_a_confound(
    target: list[Limited],
    base: list[Limited],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """The stated limits of a missing tools digest. Repeat i of each side ran
    coord.replace under a 2 s stonewall as `(hosts, gits, stonewalled)` of
    `target[i]` or `base[i]`, its writer, which runs no op, on node 0 and a
    reader on each of nodes 1 and 2, every node mounting nconnect=1, node n on
    the host named by the n-th letter of `hosts`, running the n-th git of
    `gits`, or no tools for None, or holding no facts when `gits` is None, its
    phase ending at the stonewall when `stonewalled` is set, else running out
    of work before it. `vary` lists `clients`. A missing digest whose host
    names no digest in the records of both sides takes none, so a target
    record without tools, or without facts, on host-d, host-e, and host-f,
    beside a record that ran git 2.43 on host-a and host-b and git 2.39 on
    host-c, against a baseline of two such records, gives `tools_digest
    differs by client`, though those gits in place of the missing ones would
    make the sides alike. A host that ran two gits gives none either, so a
    target record without tools that ended at the stonewall, against a
    baseline whose record that ended there ran git 2.39 on host-b and git 2.43
    on host-c, gives `tools_digest differs by client`. The share check counts
    only the known digests, so a target record without tools on host-a,
    host-b, and host-c beside one that ran git 2.39 on host-d, host-e, and
    host-f, against a baseline that ran git 2.43, 2.43, and 2.39 on the first
    hosts and git 2.39 on the others, gives `tools_digest differs` with the
    target's git 2.39 alone, though each host ran one git. So does a target
    whose two records each ran git 2.43 on host-a, no tools on host-b, and git
    2.39 on host-c, against a baseline of two records that ran git 2.43 on
    host-a and host-b and git 2.39 on host-c, with half of the target's known
    digests on each git, though host-b ran one git. The plan's criterion and
    the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", 3, len(base), ["clients"])
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        hosts, gits, stonewalled = {"a": target, "b": base}[side][p.spec.repeat_index]
        wall = 3 * 10**9 if stonewalled else 10**9
        r = replace_record(
            p.spec, side, minute, "111", READERS_OF_TWO_NODES, 2 * 10**9, wall, hosts
        )
        if gits is None:
            records.append(r.model_copy(update={"node_facts": None}))
        else:
            records.append(with_tools(r, *([] if g is None else [g] for g in gits)))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


@pytest.mark.parametrize(
    ("vary", "expected", "found"),
    [
        pytest.param(
            [],
            (None, "inconclusive", "confounded mount options: actimeo"),
            ["actimeo"],
            id="none",
        ),
        pytest.param(["*"], (1.2, "pass", None), [], id="any-mount"),
    ],
)
def test_any_mount_vary_waives_every_nodes_mount_options(
    vary: list[str],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran coord.replace once, its writer, which runs no op, on node 0
    and its reader on node 1, every node mounting nconnect=1, and the target's
    writer node also with actimeo=0, which no other mount holds. `*` in `vary`
    waives that option as it waives any mount option of a node whose ranks ran
    ops. The plan's criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", 2, 1, vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        r = replace_record(p.spec, side, minute, "11", READER_ON_NODE_1)
        if side == "a":
            writer, reader = r.node_facts or []
            options = {**NFS, "nconnect": "1", "actimeo": "0"}
            mount = NodeMount(source="srv:/export", options=options)
            facts = [writer.model_copy(update={"mounts": [mount]}), reader]
            r = r.model_copy(update={"node_facts": facts})
        records.append(r)
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


@pytest.mark.parametrize(
    ("own", "nconnect", "expected", "found"),
    [
        pytest.param(
            False, "8", MOUNTS_MOVED, ["nconnect"], id="neighbor-mount-differs"
        ),
        pytest.param(False, "1", (1.2, "pass", None), [], id="neighbor-mount-same"),
        pytest.param(
            True, "8", MOUNTS_MOVED, ["nconnect"], id="neighbors-own-target-differs"
        ),
        pytest.param(
            True, "1", (1.2, "pass", None), [], id="neighbors-own-target-same"
        ),
    ],
)
def test_confounds_compare_the_neighbors_nodes(
    own: bool,
    nconnect: str,
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran data.write once beside a one-rank data.write neighbor, the
    victim's rank on node 0 on host-a and the neighbor's on node 1 on host-b,
    the neighbor on the victim's target, or on plan target `n` when `own` is
    set. Every node mounted each target with nconnect=1, but node 1 of the
    target side mounted the neighbor's target with `nconnect`. The criterion
    reads the victim's contended phase, and the mount of each node of a
    neighbor's rank on the neighbor's target counts as every measured node's
    does, on the victim's target or on its own. The plan's criterion and the
    summary's comparison agree."""
    doc = plan_doc({**AB_1_1, "vary": []}, repeat=1)
    doc["targets"] |= {"b": "/mnt/b", "n": "/mnt/n"}
    job = doc["jobs"][0]
    job["params"]["duration_s"] = 1
    neighbor_job: dict[str, Any] = {"ranks": 1, "scenario": "data.write"}
    if own:
        neighbor_job["target"] = "n"
    job |= {"ranks": 2, "neighbor": neighbor_job}
    plan = QualificationPlan.model_validate(doc)
    p = BASE.phases[0]
    [rank] = p.per_rank
    victim, neighbor = (
        [rank.model_copy(update={"rank": n, "node": n, "target": n if own else None})]
        for n in (0, 1)
    )
    records = []
    for minute, planned in enumerate(expand(plan)):
        side = str(planned.target)
        passes = [
            p.model_copy(
                update={
                    "role": role,
                    "pass_": pass_,
                    "per_rank": ranks,
                    "throughput_bps": 12e9 if side == "a" else 10e9,
                }
            )
            for role, pass_, ranks in [
                ("victim", "quiet_pre", victim),
                ("neighbor", "contended", neighbor),
                ("victim", "contended", victim),
                ("victim", "quiet_post", victim),
            ]
        ]
        passes[2] = passes[2].model_copy(update={"neighbor_effect": EFFECT})
        r = ran_job(BASE, planned.spec, phases=passes)
        [facts] = r.node_facts or []
        moved = nconnect if side == "a" else "1"
        mounts = [["1", "1"], ["1", moved]] if own else [["1"], [moved]]
        hosts = ["host-a", "host-b"]
        ranks_info = {
            "world_size": 2,
            "num_nodes": 2,
            "nodes": hosts,
            "node_hosts": hosts,
        }
        options = {**NFS, "nconnect": "1"}
        mounted = r.target.model_copy(
            update={"fs_type": "nfs4", "mount_options": options}
        )
        update: dict[str, Any] = {
            "run_id": f"run-{minute}",
            "ranks": r.ranks.model_copy(update=ranks_info),
            "target": mounted,
            "node_facts": [
                facts.model_copy(
                    update={"node": n, "mounts": [nfs_mount(m) for m in mounts[n]]}
                )
                for n in range(2)
            ],
        }
        if own:
            paths = {"path": "/mnt/n", "path_template": "/mnt/n"}
            update["targets"] = [mounted, mounted.model_copy(update=paths)]
        records.append(r.model_copy(update=update))
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "throughput_bps"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


@pytest.mark.parametrize(
    ("entry", "mounts", "expected"),
    [
        pytest.param(1, {1: "8"}, MOUNTS_MOVED, id="own-target-mount-differs"),
        pytest.param(
            1, {0: "8"}, (1.2, "pass", None), id="unused-target-mount-differs"
        ),
        pytest.param(1, {}, (1.2, "pass", None), id="same-mounts"),
        pytest.param(0, {0: "8"}, MOUNTS_MOVED, id="first-entry-mount-differs"),
        pytest.param(
            0, {1: "8"}, (1.2, "pass", None), id="unused-second-entry-differs"
        ),
    ],
)
def test_node_configurations_read_the_mount_of_their_own_target(
    entry: int, mounts: dict[int, str], expected: tuple[float | None, str, str | None]
) -> None:
    """Each side ran metadata.create once with one rank on each of four nodes,
    the rank on node 3 running no op: the target on the target list of `a` and
    `c`, node k on entry k % 2 but node 3 on entry `entry`, and the baseline on
    `b`. Every node mounted each target with nconnect=1, but the target's node
    3 mounted entry i with the nconnect of `mounts[i]`. A node's configuration
    reads its mount of the entry that its ranks ran on, whatever its node
    index, so node 3's mount of that entry counts though its rank ran no op,
    and its mount of the other entry, which none of its ranks used, does
    not."""
    plan = ops_ab("metadata.create", "create", 4, 1, target=["a", "c"])
    records = []
    for minute, p in enumerate(expand(plan)):
        side = "b" if p.target == "b" else "a"
        ranks = [(n, 10**9, 0, 0 if n == 3 else 9) for n in range(4)]
        r = ops_record(p.spec, side, minute, make_phase(ranks, name="create"), "1")
        if side == "a":
            [ran] = r.phases
            per_rank = [
                x.model_copy(update={"target": entry if x.node == 3 else x.node % 2})
                for x in ran.per_rank
            ]
            facts = [
                f.model_copy(
                    update={
                        "mounts": [
                            nfs_mount(mounts.get(i, "1") if f.node == 3 else "1")
                            for i in range(2)
                        ]
                    }
                )
                for f in r.node_facts or []
            ]
            second = r.target.model_copy(update={"path_template": "/mnt/c"})
            r = r.model_copy(
                update={
                    "targets": [r.target, second.model_copy(update={"path": "/mnt/c"})],
                    "phases": [ran.model_copy(update={"per_rank": per_rank})],
                    "node_facts": facts,
                }
            )
        records.append(r)
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


Stop = tuple[str, bool, tuple[ToolIdentity, ...]]
"""The nconnect of each node of a coord.replace record as `replace_record` takes
them, whether the stonewall ended its phase, and the git each node ran, or no
tools."""


@pytest.mark.parametrize(
    ("vary", "target", "base", "expected", "found"),
    [
        pytest.param(
            [],
            (("1", True, ()), ("8", False, ())),
            (("1", False, ()), ("8", True, ())),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-mounts",
        ),
        pytest.param(
            [],
            (("1", True, ()), ("8", False, ())),
            (("8", False, ()), ("1", True, ())),
            (1.2, "pass", None),
            [],
            id="same-pairs",
        ),
        pytest.param(
            [],
            (("1", True, (GIT_2_43,)), ("1", False, (GIT_2_39,))),
            (("1", False, (GIT_2_43,)), ("1", True, (GIT_2_39,))),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-gits",
        ),
        pytest.param(
            ["toolchain"],
            (("1", True, (GIT_2_43,)), ("1", False, (GIT_2_39,))),
            (("1", False, (GIT_2_43,)), ("1", True, (GIT_2_39,))),
            (1.2, "pass", None),
            [],
            id="crossed-with-gits-tools-varied",
        ),
        pytest.param(
            ["*"],
            (("1", True, (GIT_2_43,)), ("1", False, (GIT_2_39,))),
            (("1", False, (GIT_2_43,)), ("1", True, (GIT_2_39,))),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-gits-any-mount",
        ),
        pytest.param(
            [],
            (("81", True, ()), ("11", False, ())),
            (("81", False, ()), ("11", True, ())),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-the-writers-mount",
        ),
        pytest.param(
            [],
            (("81", True, ()), ("11", False, ())),
            (("11", False, ()), ("81", True, ())),
            (1.2, "pass", None),
            [],
            id="writers-mounts-in-another-order",
        ),
        pytest.param(
            [],
            (("11", True, (GIT_2_43, GIT_2_43)), ("11", False, (GIT_2_39, GIT_2_43))),
            (("11", False, (GIT_2_43, GIT_2_43)), ("11", True, (GIT_2_39, GIT_2_43))),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-the-writers-git",
        ),
        pytest.param(
            ["phase.stop"],
            (("1", True, ()), ("1", True, ())),
            (("1", False, ()), ("1", False, ())),
            (
                None,
                "inconclusive",
                "confounded stop: stop differs: duration vs work cap",
            ),
            ["stop differs: duration vs work cap"],
            id="stop-key-in-vary",
        ),
        pytest.param(
            ["phase.stop"],
            (("1", True, ()), ("8", False, ())),
            (("1", False, ()), ("8", True, ())),
            STOP_CROSSED,
            ["stop differs by client", "vary unchanged: phase.stop"],
            id="crossed-with-mounts-stop-key-in-vary",
        ),
    ],
)
def test_stop_confound_keeps_its_pairing_with_the_configurations(
    vary: list[str],
    target: tuple[Stop, ...],
    base: tuple[Stop, ...],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran coord.replace twice under a 2 s stonewall, its writer, which
    runs no op, beside one reader on the one node of a record, or on node 0 with
    the reader on node 1, repeat i as `(nconnect, stonewalled, gits)` of
    `target[i]` or `base[i]`: node n mounting the n-th nconnect and running the
    n-th git of `gits`, and ending at the stonewall when `stonewalled` is set,
    else running out of work before it. Except in `stop-key-in-vary`, each
    stop, and the mount or git that the repeats vary, makes up half of each
    side's repeats, so only the pairing of each stop with a mount or a git
    tells a crossed target from one that repeats the baseline's pairs in the
    other order, the mount or git of the writer's node included. `toolchain` in `vary` waives the gits, so a
    stop crossed with them alone passes, and `*` waives the mount options
    alone. Listing the stop's own key in `vary` waives neither its shares nor
    its pairing, so a target whose repeats all ended at the stonewall still
    differs from a baseline whose repeats all ran out of work. The plan's
    criterion and the summary's comparison agree."""
    plan = ops_ab("coord.replace", "replace", 2, 2, vary)
    records = []
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        nconnect, stonewalled, gits = {"a": target, "b": base}[side][
            p.spec.repeat_index
        ]
        wall = 3 * 10**9 if stonewalled else 10**9
        ranks = ((0, 0), (0, 9)) if len(nconnect) == 1 else READER_ON_NODE_1
        r = replace_record(p.spec, side, minute, nconnect, ranks, 2 * 10**9, wall)
        records.append(with_tools(r, *([g] for g in gits)) if gits else r)
    [result] = evaluate(plan, records).results
    rows = build_summary(records, plan=plan).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


def steady_doc(cpus: int) -> dict[str, Any]:
    """The steady raw doc of one agent.session rank whose 8 agents ran 2700 steps
    each on 112 allowed CPUs, its cgroup's cpu.max allowing `cpus` CPUs and its
    one ancestor's no quota."""
    period = 100_000
    cpu = {
        "busy_pct": 9.4,
        "cpus": 112,
        "allowed_cpus": 112,
        "cpu_max": {"quota_us": cpus * period, "period_us": period},
        "cpu_max_ancestors": [{"quota_us": None, "period_us": period}],
        "cgroup": "0::/job/task",
    }
    cost = {"user_us": 20_000_000, "system_us": 10_000_000, "voluntary_switches": 0}
    return {
        "agent_ops": [2700] * 8,
        "agent_cpu": [cost] * 8,
        "step_part_ns": {"lstat_pass": {"n": 21600, "ns": 21600 * 2 * 10**6}},
        "cpu": cpu,
    }


ALLOCATION_CROSSED = (
    None,
    "inconclusive",
    "confounded clients: effective_cpus differs by client",
)


Allocated = tuple[str, str, int, ToolIdentity | None]
"""The host of a one-rank agent.session record, the nconnect its node mounted,
the CPUs its cgroup's quota allowed, and the git its node ran, or no tools."""


@pytest.mark.parametrize(
    ("vary", "target", "base", "expected", "found"),
    [
        pytest.param(
            [],
            (("host-a", "1", 8, None), ("host-a", "8", 4, None)),
            (("host-a", "1", 4, None), ("host-a", "8", 8, None)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-mounts",
        ),
        pytest.param(
            [],
            (("host-a", "1", 8, None), ("host-b", "1", 4, None)),
            (("host-a", "1", 4, None), ("host-b", "1", 8, None)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-hosts",
        ),
        pytest.param(
            ["*"],
            (("host-a", "1", 8, None), ("host-b", "1", 4, None)),
            (("host-a", "1", 4, None), ("host-b", "1", 8, None)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-hosts-any-mount",
        ),
        pytest.param(
            [],
            (("host-a", "8", 8, None), ("host-a", "1", 4, None)),
            (("host-a", "1", 4, None), ("host-a", "8", 8, None)),
            (1.2, "pass", None),
            [],
            id="same-pairs",
        ),
        pytest.param(
            [],
            (("host-a", "1", 8, GIT_2_43), ("host-a", "1", 4, GIT_2_39)),
            (("host-a", "1", 4, GIT_2_43), ("host-a", "1", 8, GIT_2_39)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-gits",
        ),
        pytest.param(
            ["toolchain"],
            (("host-a", "1", 8, GIT_2_43), ("host-a", "1", 4, GIT_2_39)),
            (("host-a", "1", 4, GIT_2_43), ("host-a", "1", 8, GIT_2_39)),
            (1.2, "pass", None),
            [],
            id="crossed-gits-tools-varied",
        ),
        pytest.param(
            ["rank.effective_cpus"],
            (("host-a", "1", 8, None), ("host-a", "8", 4, None)),
            (("host-a", "1", 4, None), ("host-a", "8", 8, None)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client", "vary unchanged: rank.effective_cpus"],
            id="crossed-mounts-cpus-key-in-vary",
        ),
    ],
)
def test_allocation_confound_keeps_its_pairing_with_hosts_and_mounts(
    vary: list[str],
    target: tuple[Allocated, ...],
    base: tuple[Allocated, ...],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran agent.session twice with one rank on one node of the same
    CPU model, CPU count, and kernel, repeat i as `(host, nconnect, cpus, git)`
    of `target[i]` or `base[i]`: on that host, mounting that nconnect, with
    that many CPUs allowed by its cgroup's quota, and running that git. Each
    allocation, host, mount, and git makes up the same share of both sides'
    repeats, and each allocation pairs with the same node facts, so only the
    pairing of each allocation with its mount, host, or git tells a crossed
    target from one that repeats the baseline's pairs in the other order. `*`
    in `vary` waives the mount options alone, and `toolchain` waives the gits,
    so an allocation crossed with them alone passes. Without it the crossing
    of the gits with the allocations names the allocations, since the
    comparison judges the tools digest before the CPUs. Listing the CPUs' own
    key in `vary` waives nothing. The plan's criterion and the summary's
    comparison agree."""
    plan = ops_ab("agent.session", "steady", 1, 2, vary)
    records, raws = [], {}
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        host, nconnect, cpus, git = {"a": target, "b": base}[side][p.spec.repeat_index]
        phase = make_phase([(0, 60 * 10**9, 0, 21600)], name="steady")
        r = ops_record(p.spec, side, minute, phase, nconnect)
        named = {"nodes": [host], "node_hosts": [host]}
        r = r.model_copy(update={"ranks": r.ranks.model_copy(update=named)})
        records.append(r if git is None else with_tools(r, [git]))
        raws[r.run_id] = {"steady": [steady_doc(cpus)]}
    [result] = evaluate(plan, records, raws=raws).results
    rows = build_summary(records, plan=plan, raws=raws).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


Placed = tuple[str, tuple[tuple[int, int, int], ...]]
"""The nconnect of each node of an agent.session record, node n on host-a,
host-b, and so on, and its ranks as `(node, cpus, ops)`, rank 0 first."""


@pytest.mark.parametrize(
    ("target", "base", "expected", "found"),
    [
        pytest.param(
            [("11", ((0, 8, 1), (1, 4, 1)))],
            [("11", ((0, 4, 1), (1, 8, 1)))],
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-within-a-record",
        ),
        pytest.param(
            [("11", ((0, 8, 1), (1, 4, 1)))],
            [("11", ((1, 4, 1), (0, 8, 1)))],
            (1.2, "pass", None),
            [],
            id="same-pairs-in-another-rank-order",
        ),
        pytest.param(
            [("11", ((0, 8, 1), (0, 4, 1), (1, 4, 1)))],
            [("11", ((0, 4, 1), (1, 4, 1), (0, 8, 1)))],
            (1.2, "pass", None),
            [],
            id="same-pairs-of-three-ranks",
        ),
        pytest.param(
            [("11", ((0, 4, 0), (0, 8, 1), (1, 4, 1)))],
            [("11", ((0, 4, 0), (1, 4, 1), (0, 8, 1)))],
            (1.2, "pass", None),
            [],
            id="same-pairs-beside-an-idle-rank",
        ),
        pytest.param(
            [("18", ((0, 8, 1), (1, 4, 0))), ("11", ((0, 4, 1), (1, 4, 0)))],
            [("11", ((0, 8, 1), (1, 4, 0))), ("18", ((0, 4, 1), (1, 4, 0)))],
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="crossed-with-an-idle-nodes-mount",
        ),
        pytest.param(
            [("18", ((0, 8, 1), (1, 4, 0))), ("11", ((0, 4, 1), (1, 4, 0)))],
            [("11", ((0, 4, 1), (1, 4, 0))), ("18", ((0, 8, 1), (1, 4, 0)))],
            (1.2, "pass", None),
            [],
            id="idle-nodes-mounts-in-another-order",
        ),
    ],
)
def test_allocation_confound_keeps_each_ranks_cpus_with_its_node(
    target: list[Placed],
    base: list[Placed],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Repeat i of each side ran agent.session as `(nconnect, ranks)` of
    `target[i]` or `base[i]`, node n on host-a or host-b and mounting the n-th
    nconnect, every node with the same CPU model, CPU count, and kernel, and
    each rank on its node with the CPUs its cgroup's quota allowed and its op
    count. Each rank's CPUs pair with its own node's host and mount, so a
    target that runs 8 CPUs on host-a and 4 on host-b differs from a baseline
    with the swap, while the same pairs in another rank order, among three
    ranks, or beside a rank that ran no op do not. Each rank that ran ops
    pairs its CPUs with its record's nodes too, so a target that ran 8 CPUs in
    the repeat where its idle node mounted nconnect=8, against a baseline that
    ran 4 CPUs in that repeat, differs. The plan's criterion and the summary's
    comparison agree."""
    plan = ops_ab("agent.session", "steady", len(base[0][1]), len(base))
    records, raws = [], {}
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        nconnect, ranks = {"a": target, "b": base}[side][p.spec.repeat_index]
        phase = make_phase(
            [(n, 60 * 10**9, 0, 21600 * o) for n, _, o in ranks], name="steady"
        )
        r = ops_record(p.spec, side, minute, phase, nconnect[0])
        facts = [
            f.model_copy(update={"mounts": [nfs_mount(nconnect[f.node])]})
            for f in r.node_facts or []
        ]
        hosts = list(WRITER_ON_A[: len(facts)])
        named = {"nodes": hosts, "node_hosts": hosts}
        ranks_info = r.ranks.model_copy(update=named)
        records.append(r.model_copy(update={"ranks": ranks_info, "node_facts": facts}))
        raws[r.run_id] = {"steady": [steady_doc(c) for _, c, _ in ranks]}
    [result] = evaluate(plan, records, raws=raws).results
    rows = build_summary(records, plan=plan, raws=raws).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


AgentClient = tuple[dict[str, Any], str, bool, int]
"""The node facts of the node of a one-rank agent.session record that differ
from `make_record`'s, the nconnect it mounted, whether the stonewall ended its
phase, and the CPUs its cgroup's quota allowed."""
CPU_A = {"cpu_model": "A"}
CPU_B = {"cpu_model": "B"}
NFS_V1 = {"modules": {"nfs": ModuleIdentity(version=None, srcversion="v1")}}
NFS_V2 = {"modules": {"nfs": ModuleIdentity(version=None, srcversion="v2")}}
CPU_MODELS_CROSSED: tuple[AgentClient, ...] = (
    (CPU_A, "1", True, 8),
    (CPU_B, "8", True, 8),
)
"""Two repeats, CPU A on nconnect=1 and CPU B on nconnect=8, both stonewalled."""
STOPS_CROSSED: tuple[AgentClient, ...] = ((CPU_A, "1", True, 8), (CPU_B, "1", False, 8))
"""Two repeats on nconnect=1, CPU A stonewalled and CPU B out of work."""
KERNELS_CROSSED: tuple[AgentClient, ...] = (
    ({"kernel": "6.1"}, "1", True, 8),
    ({"kernel": "6.8"}, "8", True, 8),
)
"""Two repeats, kernel 6.1 on nconnect=1 and kernel 6.8 on nconnect=8."""
CPU_COUNTS_CROSSED: tuple[AgentClient, ...] = (
    ({"cpus": 64}, "1", True, 8),
    ({"cpus": 256}, "1", False, 8),
)
"""Two repeats on nconnect=1, 64 CPUs stonewalled and 256 CPUs out of work."""
MODULES_CROSSED: tuple[AgentClient, ...] = (
    (NFS_V1, "1", True, 8),
    (NFS_V2, "1", True, 4),
)
"""Two repeats on nconnect=1, nfs module v1 on 8 allowed CPUs and v2 on 4."""


@pytest.mark.parametrize(
    ("vary", "target", "base", "expected", "found"),
    [
        pytest.param(
            ["clients"],
            CPU_MODELS_CROSSED,
            ((CPU_A, "8", True, 8), (CPU_B, "1", True, 8)),
            MOUNTS_MOVED,
            ["agent client differs: node_facts.cpu_model", "nconnect"],
            id="crossed-with-mounts",
        ),
        pytest.param(
            ["clients"],
            CPU_MODELS_CROSSED,
            CPU_MODELS_CROSSED[::-1],
            (1.2, "pass", None),
            [],
            id="mounts-same-pairs",
        ),
        pytest.param(
            ["clients"],
            STOPS_CROSSED,
            ((CPU_A, "1", False, 8), (CPU_B, "1", True, 8)),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-stops",
        ),
        pytest.param(
            ["clients"],
            STOPS_CROSSED,
            STOPS_CROSSED[::-1],
            (1.2, "pass", None),
            [],
            id="stops-same-pairs",
        ),
        pytest.param(
            [],
            CPU_MODELS_CROSSED,
            ((CPU_A, "8", True, 8), (CPU_B, "1", True, 8)),
            MOUNTS_MOVED,
            ["nconnect", "node_facts.cpu_model"],
            id="crossed-with-mounts-clients-fixed",
        ),
        pytest.param(
            [],
            STOPS_CROSSED,
            ((CPU_A, "1", False, 8), (CPU_B, "1", True, 8)),
            STOP_CROSSED,
            ["stop differs by client"],
            id="crossed-with-stops-clients-fixed",
        ),
        pytest.param(
            ["clients"],
            KERNELS_CROSSED,
            (({"kernel": "6.1"}, "8", True, 8), ({"kernel": "6.8"}, "1", True, 8)),
            MOUNTS_MOVED,
            ["agent client differs: node_facts.kernel", "nconnect"],
            id="kernels-crossed-with-mounts",
        ),
        pytest.param(
            ["clients"],
            KERNELS_CROSSED,
            KERNELS_CROSSED[::-1],
            (1.2, "pass", None),
            [],
            id="kernels-same-pairs",
        ),
        pytest.param(
            ["clients"],
            CPU_COUNTS_CROSSED,
            (({"cpus": 64}, "1", False, 8), ({"cpus": 256}, "1", True, 8)),
            STOP_CROSSED,
            ["stop differs by client"],
            id="cpu-counts-crossed-with-stops",
        ),
        pytest.param(
            ["clients"],
            MODULES_CROSSED,
            ((NFS_V1, "1", True, 4), (NFS_V2, "1", True, 8)),
            ALLOCATION_CROSSED,
            ["effective_cpus differs by client"],
            id="modules-crossed-with-allocations",
        ),
        pytest.param(
            ["clients"],
            MODULES_CROSSED,
            MODULES_CROSSED[::-1],
            (1.2, "pass", None),
            [],
            id="modules-same-pairs",
        ),
        pytest.param(
            [],
            (({}, "1", True, 8), ({}, "1", False, 4)),
            (({}, "1", False, 8), ({}, "1", True, 4)),
            STOP_CROSSED,
            ["stop differs by client"],
            id="allocations-crossed-with-stops",
        ),
    ],
)
def test_agent_client_facts_keep_their_pairing_under_clients(
    vary: list[str],
    target: tuple[AgentClient, ...],
    base: tuple[AgentClient, ...],
    expected: tuple[float | None, str, str | None],
    found: list[str],
) -> None:
    """Each side ran agent.session twice with one rank on host-a, repeat i as
    `(facts, nconnect, stonewalled, cpus)` of `target[i]` or `base[i]`: its node
    with the CPU model, kernel, CPU count, or nfs module of `facts`, mounting
    that nconnect, ending at its 60 s stonewall when `stonewalled` is set, else
    running out of work before it, and with `cpus` CPUs allowed by its cgroup's
    quota. Each node fact, and the mount, stop, or allocation that the repeats
    vary, makes up half of each side's repeats, so only their pairing tells a
    crossed target from one that repeats the baseline's pairs in the other
    order. `clients` in `vary` waives no node fact or module of an agent
    scenario, so each keeps its pairing with the mounts, the stops, and the
    allocations, and the row names a crossed fact within `agent client
    differs`. The comparison judges the CPUs before the stop, so allocations
    crossed with the stops name the stop. The plan's criterion and the
    summary's comparison agree."""
    plan = ops_ab("agent.session", "steady", 1, 2, vary)
    records, raws = [], {}
    for minute, p in enumerate(expand(plan)):
        side = str(p.target)
        update, nconnect, stonewalled, cpus = {"a": target, "b": base}[side][
            p.spec.repeat_index
        ]
        wall = (70 if stonewalled else 50) * 10**9
        phase = make_phase(
            [(0, wall, 0, 21600)], name="steady", stonewall_ns=60 * 10**9
        )
        r = ops_record(p.spec, side, minute, phase, nconnect)
        facts = [f.model_copy(update=update) for f in r.node_facts or []]
        named = {"nodes": ["host-a"], "node_hosts": ["host-a"]}
        ranks_info = r.ranks.model_copy(update=named)
        records.append(r.model_copy(update={"ranks": ranks_info, "node_facts": facts}))
        raws[r.run_id] = {"steady": [steady_doc(cpus)]}
    [result] = evaluate(plan, records, raws=raws).results
    rows = build_summary(records, plan=plan, raws=raws).comparisons
    [row] = [r for r in rows if r.metric == "ops_per_s"]
    assert (result.observed, result.verdict, result.reason, row.confounds) == (
        *expected,
        found,
    )


def node(i: int, kernel: str | None, cpu: str | None, cpus: int | None) -> NodeFacts:
    return NodeFacts(
        node=i,
        kernel=kernel,
        cpu_model=cpu,
        cpus=cpus,
        mem_total_bytes=None,
        nic_speeds_mbps={},
        mounts=[],
    )


def test_client_keys_compare_each_nodes_facts() -> None:
    """Each fact lists the runs of the nodes' values, each with its share of the
    nodes, with the nodes sorted by all three facts. So the same nodes on other
    hosts, in another order, or twice as many of them are the same client, and
    nodes that pair the CPU counts with the models differently are not. A record
    whose `node_facts` is missing or empty has None."""
    r = make_record(make_phase([(0, 10**9, 0, 1), (1, 10**9, 0, 1)]), facts=False)
    facts = [node(0, "6.9", "B", None), node(1, "6.8", None, 96)]
    swapped = r.ranks.model_copy(update={"nodes": ["y1", "y0"]})
    half = Fraction(1, 2)
    expected = {
        "ranks.nodes": ("h0", "h1"),
        "ranks.world_size": 2,
        "tool.platform": "Linux",
        "node_facts.cpu_model": (("B", half), (None, half)),
        "node_facts.cpus": ((None, half), (96, half)),
        "node_facts.kernel": (("6.9", half), ("6.8", half)),
    }
    assert client_keys(r.model_copy(update={"node_facts": facts})) == expected
    moved = r.model_copy(update={"node_facts": facts[::-1], "ranks": swapped})
    assert client_keys(moved) == {**expected, "ranks.nodes": ("y1", "y0")}
    doubled = [f.model_copy(update={"node": i}) for i, f in enumerate(facts * 2)]
    assert client_keys(r.model_copy(update={"node_facts": doubled})) == expected
    crossed = [node(0, "6.9", "B", 96), node(1, "6.8", None, None)]
    assert client_keys(r.model_copy(update={"node_facts": crossed})) == {
        **expected,
        "node_facts.cpus": ((96, half), (None, half)),
    }
    unknown = {
        **expected,
        "node_facts.cpu_model": None,
        "node_facts.cpus": None,
        "node_facts.kernel": None,
    }
    assert client_keys(r) == unknown
    assert client_keys(r.model_copy(update={"node_facts": []})) == unknown


def test_client_keys_hold_the_modules_of_the_targets_clients() -> None:
    """A record keeps one key per module of each client of its targets, None for
    a module its node does not show: nfs4 keeps the NFS modules, a target list on
    nfs4 and lustre keeps both clients', and ext4 keeps none."""
    nfs, sunrpc, lustre = (
        ModuleIdentity(version=v, srcversion=None) for v in ("1.2.0", None, "2.15.5")
    )
    modules = {"nfs": nfs, "sunrpc": sunrpc, "lustre": lustre}
    r = make_record(make_phase([(0, 10**9, 0, 1)]), fs_type="nfs4")
    r = r.model_copy(
        update={
            "node_facts": [
                f.model_copy(update={"modules": modules}) for f in r.node_facts or []
            ]
        }
    )
    nfs_keys = {
        "node_facts.modules.nfs": ((nfs, Fraction(1)),),
        "node_facts.modules.nfsv3": None,
        "node_facts.modules.nfsv4": None,
        "node_facts.modules.sunrpc": ((sunrpc, Fraction(1)),),
        "node_facts.modules.rpcrdma": None,
    }
    found = client_keys(r)
    assert {k: v for k, v in found.items() if "modules" in k} == nfs_keys
    on = [r.target, r.target.model_copy(update={"fs_type": "lustre"})]
    found = client_keys(r.model_copy(update={"targets": on}))
    assert {k: v for k, v in found.items() if "modules" in k} == {
        **nfs_keys,
        "node_facts.modules.lnet": None,
        "node_facts.modules.ptlrpc": None,
        "node_facts.modules.lustre": ((lustre, Fraction(1)),),
    }
    ext4 = r.model_copy(
        update={"target": r.target.model_copy(update={"fs_type": "ext4"})}
    )
    assert [k for k in client_keys(ext4) if "modules" in k] == []


@pytest.mark.parametrize(
    ("shown", "expected"),
    [
        pytest.param(
            [{"nfs": "1.2.1"}, {"nfs": "1.2.0"}], ("1.2.0", "1.2.1"), id="sorted"
        ),
        pytest.param([{"nfs": "1.2.1"}, {"nfs": "1.2.1"}], ("1.2.1",), id="one-run"),
        pytest.param([{"nfs": "1.2.1"}, None], None, id="node-without-modules"),
        pytest.param([{"nfs": "1.2.1"}, {}], None, id="node-without-the-module"),
        pytest.param(None, None, id="no-node-facts"),
    ],
)
def test_module_key_lists_every_nodes_module(
    shown: list[dict[str, str] | None] | None, expected: tuple[str, ...] | None
) -> None:
    """`node_facts.modules.nfs` of a 2-node nfs4 record whose nodes hold the
    same CPU and kernel gives each run of the nodes' `nfs` module, sorted, with
    its share of the nodes, and is None when a node lacks `modules` or that
    module, or the record has no node facts."""
    r = make_record(make_phase([(0, 10**9, 0, 1), (1, 10**9, 0, 1)]), fs_type="nfs4")
    facts = (
        None
        if shown is None
        else [
            f.model_copy(
                update={
                    "modules": None
                    if m is None
                    else {
                        k: ModuleIdentity(version=v, srcversion=None)
                        for k, v in m.items()
                    }
                }
            )
            for f, m in zip(r.node_facts or [], shown)
        ]
    )
    found = client_keys(r.model_copy(update={"node_facts": facts}))
    assert found["node_facts.modules.nfs"] == (
        None
        if expected is None
        else tuple(
            (ModuleIdentity(version=v, srcversion=None), Fraction(1, len(expected)))
            for v in expected
        )
    )


def with_modules(
    r: RunRecord, fs_type: str, modules: dict[str, str] | None
) -> RunRecord:
    """`r` on `fs_type` with its nodes showing each module of `modules` at its
    version, or, for None, without the modules that a record written before
    PRISM recorded them lacks."""
    shown = (
        None
        if modules is None
        else {
            name: ModuleIdentity(version=v, srcversion=None)
            for name, v in modules.items()
        }
    )
    facts = [f.model_copy(update={"modules": shown}) for f in r.node_facts or []]
    target = r.target.model_copy(update={"fs_type": fs_type})
    return r.model_copy(update={"node_facts": facts, "target": target})


def with_nfs(r: RunRecord, version: str | None) -> RunRecord:
    """`r` on nfs4 with its nodes showing the `nfs` module at `version`, or, for
    None, without modules."""
    return with_modules(r, "nfs4", None if version is None else {"nfs": version})


@pytest.mark.parametrize(
    ("own", "base", "found"),
    [
        pytest.param(["1.2.0", "1.2.0"], ["1.2.0"], set(), id="same"),
        pytest.param(
            ["1.2.0", "1.2.1"], ["1.2.0"], {"node_facts.modules.nfs"}, id="differ"
        ),
        pytest.param(["1.2.0", None], ["1.2.1"], set(), id="own-unknown"),
        pytest.param(["1.2.0"], [None], set(), id="base-unknown"),
    ],
)
def test_identity_confound_needs_both_sides(
    own: list[str | None], base: list[str | None], found: set[str]
) -> None:
    """Client modules that differ between the sides are a client confound, but
    only when every record of both sides holds them, so a side written before
    PRISM recorded them never reads as another client."""
    r = make_record(make_phase([(0, 10**9, 10**9, 1)]))
    mine, theirs = (
        [
            with_nfs(r.model_copy(update={"run_id": f"{v}-{i}"}), v)
            for i, v in enumerate(side)
        ]
        for side in (own, base)
    )
    assert confounds(mine, theirs, [], "write-1073741824").clients == found


@pytest.mark.parametrize(
    ("own", "base", "found"),
    [
        pytest.param(
            ("nfs4", {"nfs": "1.2.0"}),
            ("nfs4", {"nfs": "1.2.0", "lustre": "2.15.5"}),
            set(),
            id="unrelated-lustre",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0"}),
            ("lustre", {"lustre": "2.15.5"}),
            set(),
            id="nfs-against-lustre",
        ),
        pytest.param(
            ("ext4", {"nfs": "1.2.0"}),
            ("ext4", {"nfs": "1.2.1"}),
            set(),
            id="ext4",
        ),
        pytest.param(
            ("nfs", {"nfs": "1.2.0"}),
            ("nfs4", {"nfs": "1.2.1"}),
            {"node_facts.modules.nfs"},
            id="nfs-against-nfs4",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0", "nfsv4": "1.0"}),
            ("nfs4", {"nfs": "1.2.0", "nfsv4": "1.0", "rpcrdma": "1.0"}),
            set(),
            id="rpcrdma-on-one-side",
        ),
        pytest.param(
            ("nfs4", {"nfs": "1.2.0"}),
            ("nfs4", {"nfs": "1.2.1", "nfsv3": "1.0"}),
            {"node_facts.modules.nfs"},
            id="nfsv3-on-one-side",
        ),
    ],
)
def test_identity_confound_counts_only_the_shared_client(
    own: tuple[str, dict[str, str]],
    base: tuple[str, dict[str, str]],
    found: set[str],
) -> None:
    """Modules confound an A/B only for a client that both sides' targets use:
    a Lustre module on one NFS side, NFS against Lustre, and NFS modules under
    ext4 never do, and nfs and nfs4 share the NFS client. Within it a module
    counts only when every node shows it, so `rpcrdma` on one side's node is no
    difference, while the `nfs` module beside an `nfsv3` that one side shows
    still is."""
    r = make_record(make_phase([(0, 10**9, 10**9, 1)]))
    mine = with_modules(r.model_copy(update={"run_id": "a"}), *own)
    theirs = with_modules(r.model_copy(update={"run_id": "b"}), *base)
    assert confounds([mine], [theirs], [], "write-1073741824").clients == found


@pytest.mark.parametrize(
    ("baseline", "expected"),
    [
        pytest.param(
            {"nfs": "1.2.0"},
            (None, "inconclusive", "confounded clients: node_facts.modules.nfs"),
            id="differ",
        ),
        pytest.param(
            {"nfs": "1.2.1", "rpcrdma": "1.0"}, (1.2, "pass", None), id="rpcrdma"
        ),
    ],
)
def test_baseline_target_reads_client_modules(
    baseline: dict[str, str], expected: tuple[float | None, str, str | None]
) -> None:
    """A `baseline_target` criterion whose sides' nodes show the `nfs` module at
    other versions is inconclusive, while an `rpcrdma` module that only the
    baseline's nodes show leaves it a pass."""
    doc = plan_doc(AB_1_1)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    mount = {"fs_type": "nfs4", "mount_options": NFS}
    records = [
        with_modules(
            ab_record(p.spec.job_id, 12e9, mount, "host-a"), "nfs4", {"nfs": "1.2.1"}
        )
        if p.target == "a"
        else with_modules(
            ab_record(p.spec.job_id, 10e9, mount, "host-a"), "nfs4", baseline
        )
        for p in expand(plan)
    ]
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


def test_identity_confound_skips_unknown_modules_paired_with_mounts() -> None:
    """Each side has one record with the `nfs` module and one written before PRISM
    recorded modules, on swapped mount options. The modules stay unknown, so
    their pairing with the mounts is no confound either."""
    r = make_record(make_phase([(0, 10**9, 10**9, 1)]))

    def run(run_id: str, version: str | None, options: dict[str, str]) -> RunRecord:
        target = r.target.model_copy(update={"mount_options": options})
        return with_nfs(
            r.model_copy(update={"run_id": run_id, "target": target}), version
        )

    mine = [run("a1", "1.2.0", {"noac": ""}), run("a2", None, {})]
    theirs = [run("b1", "1.2.0", {}), run("b2", None, {"noac": ""})]
    found = confounds(mine, theirs, [], "write-1073741824")
    assert (found.mount, found.clients) == (set(), set())


@pytest.mark.parametrize(
    ("own", "base", "found"),
    [
        pytest.param(
            [GIT_2_43, GIT_2_39],
            [GIT_2_43, GIT_2_43, GIT_2_39, GIT_2_39],
            set(),
            id="same-shares",
        ),
        pytest.param(
            [GIT_2_43, GIT_2_43, GIT_2_39],
            [GIT_2_43, GIT_2_39, GIT_2_39],
            {
                (
                    "tools_digest differs: 5e6d2d8042d22b50 (2 of 3) + "
                    "8a6d22231f153cfc (1 of 3) vs 5e6d2d8042d22b50 (1 of 3) + "
                    "8a6d22231f153cfc (2 of 3)"
                )
            },
            id="other-shares",
        ),
        pytest.param([GIT_2_39], [None], set(), id="untooled-side"),
        pytest.param(
            [GIT_2_43, GIT_2_39], [None, None], set(), id="untooled-side-of-two-gits"
        ),
    ],
)
def test_toolchains_compare_by_share(
    own: list[ToolIdentity], base: list[ToolIdentity | None], found: set[str]
) -> None:
    """Two sides of clones whose nodes ran each git binary as often compare clean,
    sides that ran them at other frequencies name each side's digests with their
    counts, and a side written before PRISM identified tools never differs, also
    beside a side whose two records ran two gits."""
    phase = make_phase([(0, 10**9, 10**9, 1)], name="clone")
    mine, theirs = (
        [
            with_tools(
                make_record(phase, scenario="workflow.git_clone", run_id=f"{s}{i}"),
                [git] if git else [],
            )
            for i, git in enumerate(side)
        ]
        for s, side in (("a", own), ("b", base))
    )
    assert confounds(mine, theirs, [], "clone").toolchain == found


@pytest.mark.parametrize(
    ("target_git", "vary", "expected"),
    [
        pytest.param(
            GIT_2_39,
            [],
            (
                None,
                "inconclusive",
                (
                    "confounded toolchain: tools_digest differs: "
                    "8a6d22231f153cfc vs 5e6d2d8042d22b50"
                ),
            ),
            id="differ",
        ),
        pytest.param(GIT_2_39, ["toolchain"], (1.2, "pass", None), id="vary"),
        pytest.param(GIT_2_43, ["toolchain"], (1.2, "pass", None), id="vary-same"),
    ],
)
def test_baseline_target_reads_toolchains(
    target_git: ToolIdentity,
    vary: list[str],
    expected: tuple[float | None, str, str | None],
) -> None:
    """A `baseline_target` criterion whose target ran another git than its
    baseline is inconclusive, unless `vary` lists `toolchain`, which never
    reads as unchanged when both sides ran one git."""
    doc = plan_doc({**AB_1_1, "vary": vary})
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    mount = {"fs_type": "nfs4", "mount_options": NFS}
    records = [
        with_tools(
            ab_record(
                p.spec.job_id, 12e9 if p.target == "a" else 10e9, mount, "host-a"
            ),
            [target_git if p.target == "a" else GIT_2_43],
        )
        for p in expand(plan)
    ]
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


VERSIONS_DIFFER = (None, "inconclusive", "scenario versions differ")


@pytest.mark.parametrize(
    ("own", "base", "expected"),
    [
        pytest.param((1, None), (1, None), (1.2, "pass", None), id="same"),
        pytest.param((None, None), (None, None), (1.2, "pass", None), id="older"),
        pytest.param((2, None), (1, None), VERSIONS_DIFFER, id="scenario"),
        pytest.param((1, 2), (1, 1), VERSIONS_DIFFER, id="neighbor"),
        pytest.param((1, None), (None, None), VERSIONS_DIFFER, id="older-and-newer"),
    ],
)
def test_baseline_target_versions(
    own: tuple[int | None, int | None],
    base: tuple[int | None, int | None],
    expected: tuple[float | None, str, str | None],
) -> None:
    """A `baseline_target` criterion compares its sides only at one
    `scenario_version` and `neighbor_version`, and a record without them counts as
    one more version."""
    doc = plan_doc(AB_1_1)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    records = []
    for p in expand(plan):
        version, bps = (own, 12e9) if p.target == "a" else (base, 10e9)
        r = ab_record(p.spec.job_id, bps, {}, "host-a")
        update = {"scenario_version": version[0], "neighbor_version": version[1]}
        records.append(r.model_copy(update=update))
    [result] = evaluate(plan, records).results
    assert (result.observed, result.verdict, result.reason) == expected


def test_differing_keys_compares_shares() -> None:
    """Each record counts once, holding the configurations of each of its lists
    in their shares of that list, so one record on hosts a and b is not a record
    on a and one on b, and records that hold a in both lists and b in both are
    not records that hold a in one list and b in the other."""
    a, b = {"host": "a"}, {"host": "b"}
    assert differing_keys([[[a]], [[a]], [[b]]], [[[a]], [[b]], [[b]]]) == {"host"}
    assert differing_keys([[[a]], [[b]]], [[[b]], [[a]], [[a]], [[b]]]) == set()
    assert differing_keys([[[a]], [[a]], [[a]]], [[[a]]]) == set()
    assert differing_keys([[[a, b]]], [[[a]], [[b]]]) == {"host"}
    assert differing_keys([[[a, b]], [[a, a, b, b]]], [[[b, a]]]) == set()
    assert differing_keys([[[a]]], [[[a]], [[b]]]) == {"host"}
    assert differing_keys([[[a], [a]], [[b], [b]]], [[[a], [b]], [[b], [a]]]) == {
        "host"
    }
    assert differing_keys([[[a], [b]], [[b], [a]]], [[[b], [a]], [[a], [b]]]) == set()


def test_differing_keys_of_one_value_follow_the_empty_lists() -> None:
    """A key with one value in every configuration of both sides differs only
    when the sides' records leave their lists empty in different shares, by
    which of their lists are empty, also beside a key that differs in its
    values."""
    a, b = {"host": "a", "fs": "x"}, {"host": "b", "fs": "x"}
    assert differing_keys([[[a], []]], [[[a], [a]]]) == {"host", "fs"}
    assert differing_keys([[[a], []], [[b], [b]]], [[[b], [b]], [[a], []]]) == set()
    assert differing_keys([[[a], [a]], [[b], []]], [[[a], []], [[b], [b]]]) == {"host"}
    assert differing_keys([[[a], []], [[b], [b]]], [[[a], [a]], [[b], [b]]]) == {
        "host",
        "fs",
    }
    assert differing_keys([[[a], []]], [[[], [a]]]) == {"host", "fs"}


STEADY_1 = {"metric": "throughput_steady_bps", "op": ">=", "value": 1, "unit": "GB/s"}
GBPS_11 = {**GBPS_9, "value": 11}


@pytest.mark.parametrize(
    ("criteria", "verdicts", "verdict", "code", "line"),
    [
        (
            [GBPS_9, GBPS_11, STEADY_1],
            ["pass", "fail", "inconclusive"],
            "fail",
            5,
            (
                "verdict: fail, 1 failed, 1 inconclusive, 1 passed of 3 criterion "
                "cells; first: data.write write-10000000 throughput_bps: median of 3 "
                "repeats, 10.00 GB/s against >= 11.00 GB/s"
            ),
        ),
        (
            [GBPS_9, STEADY_1],
            ["pass", "inconclusive"],
            "inconclusive",
            5,
            (
                "verdict: inconclusive, 0 failed, 1 inconclusive, 1 passed of 2 "
                "criterion cells; first: data.write write-10000000 "
                "throughput_steady_bps: median of 3 repeats, unknown against >= 1.00 "
                "GB/s, null metric"
            ),
        ),
        (
            [GBPS_9, GBPS_9],
            ["pass", "pass"],
            "pass",
            0,
            "verdict: pass, 0 failed, 0 inconclusive, 2 passed of 2 criterion cells",
        ),
    ],
    ids=["fail", "inconclusive", "pass"],
)
def test_overall_verdict(
    criteria: list[dict[str, Any]],
    verdicts: list[str],
    verdict: str,
    code: int,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The text report ends with the verdict, the counts of the criterion cells,
    and the first failed result, else the first inconclusive one, after its
    benchmark as the issues register words it: phase and metric, aggregate over
    its repeats, observed value against the bound, and reason."""
    doc = plan_doc(*criteria)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    out.mkdir()
    for job_id in job_ids(QualificationPlan.model_validate(doc)):
        (out / f"{job_id}.json").write_text(record(job_id).model_dump_json())
    argv = ["report", str(out), "--plan", str(tmp_path / "plan.yaml")]
    assert main([*argv, "--json"]) == code
    report = json.loads(capsys.readouterr().out)
    assert [c["verdict"] for c in report["criteria"]] == verdicts
    assert (report["verdict"], report["missing_jobs"]) == (verdict, [])
    assert main(argv) == code
    assert capsys.readouterr().out.endswith(f"\n{line}\n")


@pytest.mark.parametrize(
    ("statuses", "results", "verdict", "code"),
    [
        pytest.param([], ["missing record"], "inconclusive", 5, id="no-records"),
        pytest.param(["failed"], ["missing record"], "inconclusive", 5, id="one-run"),
        pytest.param(["failed"] * 2, ["run failed"], "inconclusive", 5, id="failed"),
        pytest.param(["skipped"] * 2, ["run skipped"], "inconclusive", 5, id="skipped"),
        pytest.param(
            ["failed", "skipped"],
            ["run failed"],
            "inconclusive",
            5,
            id="failed-and-skipped",
        ),
        pytest.param(["ok"] * 2, [], "pass", 0, id="ok"),
    ],
)
def test_plan_without_criteria_needs_ok_records(
    statuses: list[str],
    results: list[str],
    verdict: str,
    code: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A plan with no criteria passes only when each of its 2 repeats has an `ok`
    record. A record of no plan job gets the report past its check for no
    records."""
    doc = plan_doc(repeat=2)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    out = tmp_path / "records"
    out.mkdir()
    (out / "other.json").write_text(record("other").model_dump_json())
    ids = job_ids(QualificationPlan.model_validate(doc))
    for job_id, status in zip(ids, statuses):
        r = record(job_id, status=status)
        (out / f"{job_id}.json").write_text(r.model_dump_json())
    argv = ["report", str(out), "--plan", str(tmp_path / "plan.yaml"), "--json"]
    assert main(argv) == code
    report = json.loads(capsys.readouterr().out)
    found = [(c["metric"], c["verdict"], c["reason"]) for c in report["criteria"]]
    expected = [("records", "inconclusive", reason) for reason in results]
    assert (found, report["verdict"]) == (expected, verdict)


@pytest.mark.parametrize(
    ("records", "findings"),
    [
        pytest.param(2, [("run skipped", "2 records skipped on a")], id="both-skipped"),
        pytest.param(
            1,
            [
                ("job missing", "1 plan job with no ok record"),
                ("run skipped", "1 record skipped on a"),
            ],
            id="one-unrun",
        ),
    ],
)
def test_unrun_repeats_are_no_criteria(
    records: int,
    findings: list[tuple[str, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Of a plan with no criteria and 2 repeats, a skipped repeat gets only a
    `run skipped` finding and a repeat with no record a `job missing` one. The gate
    `plan criteria pass`, the findings, and the verdict sentence count no `records`
    row as a criterion."""
    doc = plan_doc(repeat=2)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    dirs = tmp_path / "records"
    dirs.mkdir()
    missing = ErrorInfo(
        kind=ErrorKind.MISSING_DEPENDENCY, message="fio not found", rank=None
    )
    for job_id in job_ids(QualificationPlan.model_validate(doc))[:records]:
        r = record(job_id, status="skipped").model_copy(
            update={"error": missing, "phases": []}
        )
        (dirs / f"{job_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(dirs), "--plan", str(tmp_path / "plan.yaml")]
    assert main([*argv, "--out", str(out)]) == 5
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    [gate] = [g for g in summary["gates"] if g["gate"] == "plan criteria pass"]
    assert (gate["state"], gate["passed"], gate["total"], gate["detail"]) == (
        "n/a",
        0,
        0,
        "",
    )
    found = [(f["kind"], f["title"]) for f in summary["findings"]]
    assert found == findings
    words = "no criteria of its own, 1 cell has a repeat without an ok record"
    assert f"The plan is inconclusive: {words}" in (out / "evidence.html").read_text()
    page = (out / "explorer" / "graphs.html").read_text()
    view = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert view is not None
    bands = json.loads(view.group(1))["overview"]["verdicts"]
    band = f"Plan verdict: INCONCLUSIVE, {words}"
    assert {v["sentence"] for v in bands.values()} == {band}


def test_only_plan_criteria_tells_records_rows_apart() -> None:
    """Every count of criteria reads `plan_criteria`, so no module but its own
    compares a result's metric with `records` or counts verdicts over a
    summary's whole `criteria` list."""
    src = Path(__file__).parents[2] / "src" / "prism_bench"
    inline = re.compile(
        r'metric\s*[!=]=\s*"records"'
        r'|\.verdict\s*==\s*"\w+"\s+for\s+\w+\s+in\s+\w+\.criteria\b'
    )
    found = sorted(
        str(path.relative_to(src))
        for path in src.rglob("*.py")
        if inline.search(path.read_text())
    )
    assert found == ["plan/evaluate.py"]


@pytest.mark.parametrize(
    ("kind", "plan", "job", "code", "verdict", "criteria"),
    [
        pytest.param(
            ErrorKind.VERIFY_MISMATCH,
            True,
            True,
            5,
            "fail",
            ("fail", 1, 2, "1 built-in check failed or inconclusive"),
            id="mismatch-plan",
        ),
        pytest.param(
            ErrorKind.VERIFY_MISMATCH,
            False,
            True,
            0,
            None,
            None,
            id="mismatch-no-plan",
        ),
        pytest.param(
            ErrorKind.VERIFY_MISMATCH,
            True,
            False,
            0,
            "pass",
            ("ok", 1, 1, ""),
            id="mismatch-no-job",
        ),
        pytest.param(
            ErrorKind.RANK_LOST,
            True,
            True,
            0,
            "pass",
            ("ok", 1, 1, ""),
            id="rank-lost-plan",
        ),
    ],
)
def test_retry_never_hides_a_verify_mismatch(
    kind: ErrorKind,
    plan: bool,
    job: bool,
    code: int,
    verdict: str | None,
    criteria: tuple[str, int, int, str] | None,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A repeat whose first attempt failed with `verify_mismatch` and whose retry
    passed fails the plan with a `verify` result and gets a critical `verify
    mismatch` finding that names the failed attempt, with or without a plan, as
    a promised violation in a superseded attempt does. The consequence ends with
    `The plan fails.` only when the plan fails this way. A failed attempt with
    no `job_id` gets the finding too, but no plan job counts it, so the plan
    passes and the consequence says nothing of the plan. A `rank_lost` attempt
    before a passing retry still passes, its record only superseded."""
    doc = plan_doc(GBPS_9)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    dirs = tmp_path / "records"
    dirs.mkdir()
    ids = job_ids(QualificationPlan.model_validate(doc))
    error = ErrorInfo(kind=kind, message="rank 0 read 4096 bytes that differ", rank=0)
    first = record(ids[0], minute=0, status="failed").model_copy(
        update={"error": error, "job_id": ids[0] if job else None}
    )
    for r in [first, *(record(i, minute=10, throughput_bps=9.5e9) for i in ids)]:
        (dirs / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(dirs), "--out", str(out)]
    if plan:
        argv += ["--plan", str(tmp_path / "plan.yaml")]
    assert main(argv) == code
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdict"] == verdict
    gates = {g["gate"]: g for g in summary["gates"]}
    gate = gates.get("plan criteria pass")
    if criteria is not None:
        assert gate is not None
        assert (gate["state"], gate["passed"], gate["total"], gate["detail"]) == (
            criteria
        )
        verify = [
            (c["metric"], c["verdict"], c["reason"])
            for c in summary["criteria"]
            if c["metric"] == "verify"
        ]
        expected = [("verify", "fail", "verify mismatch")]
        assert verify == (expected if verdict == "fail" else [])
    found = [
        (f["kind"], f["severity"], f["title"], f["detail"], f["consequence"])
        for f in summary["findings"]
        if f["severity"] == "critical"
    ]
    name = f"data.write ranks=1 {ids[0]}-0"
    if kind == ErrorKind.VERIFY_MISMATCH:
        on = "a" if plan and job else "ext4:/mnt/fixture"
        title = f"1 record failed verify on {on}"
        later = f"; job {ids[0]} counts a later record" if job else ""
        detail = f"{name}: verify_mismatch on rank 0, {error.message}{later}"
        consequence = (
            "Verify read back data that differs from what the run wrote, or found "
            "a promised property broken. The message names the file or property. "
            "A later attempt of the job that passes does not undo it."
        )
        if verdict == "fail":
            consequence += " The plan fails."
        assert ("verify mismatch", "critical", title, detail, consequence) in found
    else:
        assert found == []


def test_an_unsettled_cell_never_says_the_plan_fails_for_a_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan job whose earlier attempt lacks findings of its run, beside a
    `verify_mismatch` attempt with no `job_id`, leaves the plan `inconclusive`
    with the cell's `unsettled` `verify` result and no `verify mismatch` result.
    The `verify mismatch` finding then names the attempt without `The plan
    fails.`, which only a `verify mismatch` result adds."""
    doc = plan_doc(GBPS_9)
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc))
    dirs = tmp_path / "records"
    dirs.mkdir()
    ids = job_ids(QualificationPlan.model_validate(doc))
    unsettled = record(ids[0], minute=0, status="failed").model_copy(
        update={"error": LOST_EIO, "findings_complete": False}
    )
    wrong = ErrorInfo(
        kind=ErrorKind.VERIFY_MISMATCH,
        message="rank 0 read 4096 bytes that differ",
        rank=0,
    )
    stray = record(ids[0], minute=1, status="failed").model_copy(
        update={"error": wrong, "job_id": None}
    )
    passed = [record(i, minute=10, throughput_bps=9.5e9) for i in ids]
    for r in [unsettled, stray, *passed]:
        (dirs / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(dirs), "--plan", str(tmp_path / "plan.yaml")]
    assert main([*argv, "--out", str(out)]) == 5
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    verify = [
        (c["metric"], c["verdict"], c["reason"])
        for c in summary["criteria"]
        if c["metric"] == "verify"
    ]
    why = f"unsettled: job {ids[0]}: io_error: {LOST_EIO.message}"
    assert (summary["verdict"], verify) == (
        "inconclusive",
        [("verify", "inconclusive", why)],
    )
    [consequence] = [
        f["consequence"] for f in summary["findings"] if f["kind"] == "verify mismatch"
    ]
    assert consequence == (
        "Verify read back data that differs from what the run wrote, or found a "
        "promised property broken. The message names the file or property. A "
        "later attempt of the job that passes does not undo it."
    )


LOST = "exit 143 (SIGTERM), no record: srun: error: node-b: tasks 4-7: Exited"


@pytest.mark.parametrize(
    ("repeat", "lost", "reason"),
    [
        (0, [LOST], f"lost attempt: job {{id}} attempt 1: {LOST}"),
        (
            0,
            [LOST, "no exit code, no record"],
            f"lost attempt: job {{id}} attempt 1: {LOST}; 1 more",
        ),
        (2, [LOST], f"lost attempt: job {{id}} attempt 1: {LOST}"),
    ],
)
def test_lost_attempt_makes_cell_inconclusive(
    repeat: int, lost: list[str], reason: str
) -> None:
    """A cell where one repeat lost an attempt before its retry passed is
    `inconclusive` by a `survivorship` result, while its criterion still passes
    on the records, and an empty `lost` changes nothing."""
    plan = make_plan(GBPS_9)
    ids = job_ids(plan)
    records = [record(i, throughput_bps=9.5e9) for i in ids]
    i = ids[repeat]
    gone = {i: [f"job {i} attempt {n}: {t}" for n, t in enumerate(lost, 1)]}
    verdict = evaluate(plan, records, lost=gone)
    assert verdict.verdict == "inconclusive"
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("throughput_bps", "pass", None),
        ("survivorship", "inconclusive", reason.format(id=i)),
    ]
    plain = evaluate(plan, records)
    assert evaluate(plan, records, lost={}) == plain
    assert plain.verdict == "pass"


def test_lost_attempt_reason_is_the_docs_example() -> None:
    """One lost attempt of the first repeat of the plan of `GBPS_9` gives the
    `survivorship` reason that docs/qualification.md quotes."""
    plan = make_plan(GBPS_9)
    ids = job_ids(plan)
    records = [record(i, throughput_bps=9.5e9) for i in ids]
    verdict = evaluate(
        plan,
        records,
        lost={ids[0]: [f"job {ids[0]} attempt 1: {LOST} with exit code 4"]},
    )
    (reason,) = [r.reason for r in verdict.results if r.metric == "survivorship"]
    assert reason == (
        "lost attempt: job 7913ee923262 attempt 1: exit 143 (SIGTERM), no record: "
        "srun: error: node-b: tasks 4-7: Exited with exit code 4"
    )
    doc = (Path(__file__).parents[2] / "docs" / "qualification.md").read_text()
    assert f"`{reason}`" in doc


def result(
    cell: dict[str, int],
    criterion: dict[str, Any],
    observed: float | None,
    verdict: str,
    reason: str | None,
) -> dict[str, Any]:
    """The `prism report --json` criteria entry of `criterion` on job `w`."""
    return {
        "job": "w",
        "cell": cell,
        "target": "a",
        "baseline_target": None,
        "repeats": 2,
        "phase": "write-10000000",
        "aggregate": "median",
        **criterion,
        "observed": observed,
        "verdict": verdict,
        "reason": reason,
        "compare": "ratio",
        "plane": None,
        "open_from_ns": None,
    }


def test_criteria_per_matrix_cell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = plan_doc(GBPS_9, P99_20MS, repeat=2)
    doc["jobs"][0]["matrix"] = {"ranks": [1, 4], "files_per_rank": [500, 1000]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    specs = {
        (s.ranks, s.params["files_per_rank"], s.repeat_index): s
        for _, _, s in expand(QualificationPlan.model_validate(doc))
    }
    bps = {
        (1, 500, 0): 9.5e9,
        (1, 500, 1): 9.6e9,
        (1, 1000, 0): 8.8e9,
        (1, 1000, 1): 9.5e9,
        (4, 500, 0): 10.1e9,
        (4, 1000, 0): 10.1e9,
        (4, 1000, 1): 10.1e9,
    }
    records = [
        ran_job(
            record(s.job_id, 1, throughput_bps=bps[key])
            if key in bps
            else record(s.job_id, 1, "failed"),
            s,
        )
        for key, s in specs.items()
    ]
    violated = record(specs[4, 1000, 0].job_id, 0, "failed")
    records.append(ran_job(violated, specs[4, 1000, 0], semantics=[FCNTL_VIOLATED]))
    for i, r in enumerate(records):
        (tmp_path / f"{i}.json").write_text(r.model_dump_json())
    argv = ["report", str(tmp_path), "--plan", str(tmp_path / "plan.yaml"), "--json"]
    assert main(argv) == 5
    cells = [{"ranks": r, "files_per_rank": f} for r in (1, 4) for f in (500, 1000)]
    failed = ("inconclusive", "run failed")
    assert json.loads(capsys.readouterr().out)["criteria"] == [
        result(cells[0], GBPS_9, 9.5e9, "pass", None),
        result(cells[0], P99_20MS, 12_500_000, "pass", None),
        result(cells[1], GBPS_9, 8.8e9, "fail", None),
        result(cells[1], P99_20MS, 12_500_000, "pass", None),
        result(cells[2], GBPS_9, None, *failed),
        result(cells[2], P99_20MS, None, *failed),
        {
            "job": "w",
            "cell": cells[2],
            "target": "a",
            "baseline_target": None,
            "repeats": 2,
            "phase": None,
            "metric": "records",
            "aggregate": None,
            "observed": None,
            "op": None,
            "value": None,
            "unit": None,
            "verdict": "inconclusive",
            "reason": "run failed",
            "compare": None,
            "plane": None,
            "open_from_ns": None,
        },
        result(cells[3], GBPS_9, 10.1e9, "pass", None),
        result(cells[3], P99_20MS, 12_500_000, "pass", None),
        {
            "job": "w",
            "cell": {"ranks": 4, "files_per_rank": 1000},
            "target": "a",
            "baseline_target": None,
            "repeats": 2,
            "phase": None,
            "metric": "semantics",
            "aggregate": None,
            "observed": None,
            "op": None,
            "value": None,
            "unit": None,
            "verdict": "fail",
            "reason": "promised property violated",
            "compare": None,
            "plane": None,
            "open_from_ns": None,
        },
    ]


def append_hazards(lost: int) -> PhaseHazards:
    """The hazards of a `coord.append` phase of 4 writers that lost `lost` of their
    4000 records."""
    outcome = AppendOutcome(
        writers=4,
        appended=4000,
        lost=lost,
        torn=0,
        duplicated=0,
        out_of_order=0,
        foreign=0,
        lost_share=lost / 4000,
        by_node=[],
        witness={"lost": "record 0 of rank 0 is missing"} if lost else {},
    )
    return PhaseHazards(append=outcome)


VERIFY_FAILED = ErrorInfo(
    kind=ErrorKind.VERIFY_MISMATCH, message="append_atomic violated", rank=0
)


@pytest.mark.parametrize(
    ("runs", "results", "verdict"),
    [
        pytest.param(
            [("ok", 0), ("ok", 20), ("ok", 50)],
            [("hazards.append.lost", "50 count", "fail", None)],
            "fail",
            id="counted",
        ),
        pytest.param(
            [("ok", 0)] * 3,
            [("hazards.append.lost", "0 count", "pass", None)],
            "pass",
            id="clean",
        ),
        pytest.param(
            [("ok", None)] * 3,
            [("hazards.append.lost", "-", "inconclusive", "null metric")],
            "inconclusive",
            id="not-counted",
        ),
        pytest.param(
            [("failed", 3000), ("ok", 0), ("ok", 0)],
            [
                ("hazards.append.lost", "-", "inconclusive", "run failed"),
                ("records", "-", "inconclusive", "run failed"),
                ("verify", "-", "fail", "verify mismatch"),
            ],
            "fail",
            id="failed-run",
        ),
    ],
)
def test_hazard_criterion(
    runs: list[tuple[str, int | None]],
    results: list[tuple[str, str, str, str | None]],
    verdict: str,
) -> None:
    """A failing `hazards.` criterion on `ok` records fails the plan, a phase
    without hazards gives `null metric`, and a run that a promised violation
    failed gives `run failed`, with the plan failed by its `verify` result. The
    report prints the observed count as a whole number of events."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "hazards",
            "intent": "bound lost appends",
            "targets": {"a": "/mnt/fixture"},
            "jobs": [
                {"name": "log", "scenario": "coord.append", "target": "a", "ranks": 4}
            ],
            "defaults": {"repeat": 3},
            "criteria": [
                {
                    "job": "log",
                    "phase": "append",
                    "metric": "hazards.append.lost",
                    "op": "<=",
                    "value": 0,
                    "unit": "count",
                    "aggregate": "max",
                    "timing": "any",
                }
            ],
        }
    )
    records = []
    specs = [p.spec for p in expand(plan)]
    for spec, (status, lost) in zip(specs, runs, strict=True):
        hazards = None if lost is None else append_hazards(lost)
        r = record(spec.job_id, status=status, name="append", hazards=hazards)
        if status == "failed":
            r = r.model_copy(update={"error": VERIFY_FAILED})
        records.append(ran_job(r, spec))
    judged = evaluate(plan, records)
    found = [
        (r.metric, criterion_cells(r, None, False)[5], r.verdict, r.reason)
        for r in judged.results
    ]
    assert (found, judged.verdict) == (results, verdict)


def semantics_plan(repeat: int, **criterion: Any) -> QualificationPlan:
    """A plan of one coord.append job `log` run `repeat` times, whose criterion
    `semantics.append_atomic.violations >= 1 count` on the min over repeats, with
    `timing: any`, takes the fields in `criterion`."""
    bound = {
        "job": "log",
        "phase": "append",
        "metric": "semantics.append_atomic.violations",
        "op": ">=",
        "value": 1,
        "unit": "count",
        "aggregate": "min",
        "timing": "any",
    }
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "semantics",
            "intent": "show lost appends",
            "targets": {"a": "/mnt/fixture"},
            "jobs": [
                {"name": "log", "scenario": "coord.append", "target": "a", "ranks": 8}
            ],
            "defaults": {"repeat": repeat},
            "criteria": [bound | criterion],
        }
    )


def semantics_check(
    checked: int,
    violations: int,
    timed_out: int = 0,
    faults: dict[str, int] | None = None,
    prop: str = "append_atomic",
    promised: bool = False,
) -> SemanticsCheck:
    """A check with these counts, of `append_atomic` and unpromised by default."""
    return SemanticsCheck.model_validate(
        {
            "property": prop,
            "promised": promised,
            "checked": checked,
            "violations": violations,
            "example": None,
            "timed_out": timed_out,
            "faults": faults or {},
        }
    )


@pytest.mark.parametrize(
    ("field", "unit", "observed"),
    [
        ("violations", "count", 3.0),
        ("checked", "count", 400.0),
        ("timed_out", "count", 1.0),
        ("faults", "count", 4.0),
        ("violation_share", "ratio", 0.0075),
    ],
)
def test_semantics_fields(field: str, unit: str, observed: float) -> None:
    """A `semantics.` field sums the record's checks of its property and leaves
    out the checks of other properties, `faults` sums every errno, and
    `violation_share` divides the summed violations by the summed checked. The
    one timeout decides neither bound, so each reads its low end."""
    plan = semantics_plan(1, metric=f"semantics.append_atomic.{field}", unit=unit)
    checks = [
        semantics_check(100, 1, faults={"write EIO": 2}),
        semantics_check(300, 2, timed_out=1, faults={"read ESTALE": 1, "stat EIO": 1}),
        semantics_check(
            500, 7, timed_out=5, faults={"read ESTALE": 9}, prop="no_estale"
        ),
    ]
    spec = only_spec(plan)
    r = record(spec.job_id, name="append").model_copy(update={"semantics": checks})
    (result,) = evaluate(plan, [ran_job(r, spec)]).results
    assert result.observed == observed


HALF_LOST = [semantics_check(80_000, 40_000)]
VIOLATIONS = "semantics.append_atomic.violations"
SHARE = "semantics.append_atomic.violation_share"
HALF_CLEAN = [semantics_check(40_000, 0)]
FAULTS = "semantics.append_atomic.faults"
CLEAN_BOUND = {"op": "<=", "value": 0, "aggregate": "max"}


@pytest.mark.parametrize(
    ("criterion", "runs", "results", "verdict"),
    [
        pytest.param(
            {},
            [("ok", HALF_LOST), ("ok", HALF_LOST)],
            [(VIOLATIONS, "40,000 count", "pass", None)],
            "pass",
            id="counted",
        ),
        pytest.param(
            {},
            [("ok", [semantics_check(80_000, 0)]), ("ok", HALF_LOST)],
            [(VIOLATIONS, "0 count", "fail", None)],
            "fail",
            id="one-clean",
        ),
        pytest.param(
            {},
            [("ok", []), ("ok", HALF_LOST)],
            [(VIOLATIONS, "-", "inconclusive", "null metric")],
            "inconclusive",
            id="not-checked",
        ),
        pytest.param(
            {"metric": SHARE, "unit": "ratio"},
            [("ok", [semantics_check(0, 0)]), ("ok", HALF_LOST)],
            [(SHARE, "-", "inconclusive", "null metric")],
            "inconclusive",
            id="share-of-nothing",
        ),
        pytest.param(
            CLEAN_BOUND,
            [("ok", [semantics_check(0, 0)]), ("ok", [semantics_check(80_000, 0)])],
            [(VIOLATIONS, "-", "inconclusive", "null metric")],
            "inconclusive",
            id="clean-of-nothing",
        ),
        pytest.param(
            CLEAN_BOUND,
            [("ok", [semantics_check(1000, 0, timed_out=1)]), ("ok", HALF_CLEAN)],
            [(VIOLATIONS, "-", "inconclusive", "timeouts undecided")],
            "inconclusive",
            id="timeout-undecided",
        ),
        pytest.param(
            CLEAN_BOUND,
            [("ok", [semantics_check(1000, 5, timed_out=1)]), ("ok", HALF_CLEAN)],
            [(VIOLATIONS, "5 count", "fail", None)],
            "fail",
            id="timeout-decided-fail",
        ),
        pytest.param(
            {},
            [("ok", [semantics_check(1000, 5, timed_out=1)]), ("ok", HALF_LOST)],
            [(VIOLATIONS, "5 count", "pass", None)],
            "pass",
            id="timeout-decided-pass",
        ),
        pytest.param(
            CLEAN_BOUND | {"metric": FAULTS},
            [
                ("ok", [semantics_check(0, 0, faults={"read EIO": 7})]),
                ("ok", HALF_CLEAN),
            ],
            [(FAULTS, "7 count", "fail", None)],
            "fail",
            id="every-read-faulted",
        ),
        pytest.param(
            CLEAN_BOUND | {"metric": FAULTS},
            [("ok", [semantics_check(0, 0)]), ("ok", HALF_CLEAN)],
            [(FAULTS, "-", "inconclusive", "null metric")],
            "inconclusive",
            id="faults-of-nothing",
        ),
        pytest.param(
            CLEAN_BOUND | {"metric": "semantics.append_atomic.timed_out"},
            [("ok", [semantics_check(0, 0, timed_out=2)] * 2)] * 2,
            [("semantics.append_atomic.timed_out", "4 count", "fail", None)],
            "fail",
            id="timeouts-counted",
        ),
        pytest.param(
            {"timing": "good"},
            [("ok", HALF_LOST), ("ok", HALF_LOST)],
            [(VIOLATIONS, "-", "inconclusive", "client not idle")],
            "inconclusive",
            id="timing-good",
        ),
        pytest.param(
            {},
            [
                ("failed", [semantics_check(80_000, 40_000, promised=True)]),
                ("ok", HALF_LOST),
            ],
            [
                (VIOLATIONS, "-", "inconclusive", "run failed"),
                ("records", "-", "inconclusive", "run failed"),
                ("semantics", "-", "fail", "promised property violated"),
                ("verify", "-", "fail", "verify mismatch"),
            ],
            "fail",
            id="failed-run",
        ),
    ],
)
def test_semantics_criterion(
    criterion: dict[str, Any],
    runs: list[tuple[str, list[SemanticsCheck]]],
    results: list[tuple[str, str, str, str | None]],
    verdict: str,
) -> None:
    """A `semantics.` criterion reads unpromised checks, so lost appends that each
    keep `status: ok` pass a bound that requires them. A record without a check of
    the property gives `null metric`, and so do violations whose checks judged no
    event and faults whose checks tried nothing, so a clean bound never passes on
    checks that tested nothing, while faults that every read met still count. A
    timed-out event may be a violation, so a bound that the low and the high end
    of the violations judge apart gives `timeouts undecided`, one they judge alike
    reads the low end, and `timed_out` itself still counts;
    `timing: good` still judges the client, here never idle; and a run that a
    promised violation failed gives `run failed`, with the plan failed by its
    `semantics` and `verify` results. The report prints a count with thousands separators."""
    plan = semantics_plan(len(runs), **criterion)
    records = []
    specs = [p.spec for p in expand(plan)]
    for spec, (status, checks) in zip(specs, runs, strict=True):
        r = record(spec.job_id, status=status, client_idle=False, name="append")
        r = r.model_copy(update={"semantics": checks})
        if status == "failed":
            r = r.model_copy(update={"error": VERIFY_FAILED})
        records.append(ran_job(r, spec))
    judged = evaluate(plan, records)
    found = [
        (r.metric, criterion_cells(r, None, False)[5], r.verdict, r.reason)
        for r in judged.results
    ]
    assert (found, judged.verdict) == (results, verdict)


@pytest.mark.parametrize(
    ("own", "base", "expected"),
    [
        pytest.param(
            semantics_check(1000, 3),
            semantics_check(1000, 1),
            (2.0, "fail", None),
            id="no-timeout",
        ),
        pytest.param(
            semantics_check(1000, 3, timed_out=1),
            semantics_check(1000, 1),
            (None, "inconclusive", "timeouts undecided"),
            id="own-timeout",
        ),
        pytest.param(
            semantics_check(1000, 3),
            semantics_check(1000, 1, timed_out=1),
            (None, "inconclusive", "timeouts undecided"),
            id="baseline-timeout",
        ),
    ],
)
def test_semantics_baseline_timeout(
    own: SemanticsCheck,
    base: SemanticsCheck,
    expected: tuple[float | None, str, str | None],
) -> None:
    """A `baseline_target` difference of violations reads the low ends when no
    check timed out, 3 - 1, and gives `timeouts undecided` when a check of either
    side met a timeout, which this rule judges at neither end."""
    plan = semantics_plan(
        1,
        op="<=",
        value=0,
        aggregate="max",
        baseline_target="b",
        compare="difference",
        vary=["*", "clients"],
    )
    doc = plan.model_dump(mode="json", by_alias=True, exclude_none=True)
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    records = []
    for p in expand(plan):
        check = own if p.target == "a" else base
        r = record(p.spec.job_id, name="append").model_copy(
            update={"semantics": [check]}
        )
        records.append(ran_job(r, p.spec))
    [result] = [r for r in evaluate(plan, records).results if r.metric == VIOLATIONS]
    assert (result.observed, result.verdict, result.reason) == expected


LOOP = Path(__file__).resolve().parents[2] / "examples" / "plans" / "research-loop.yaml"
HIDDEN_CPU = f"confounded clients: {EFFECTIVE_CPUS_UNKNOWN}; {ALLOCATION_HINT}"
KNOWN_CPU = {
    "cpus": 8,
    "allowed_cpus": 8,
    "cpu_max": {"quota_us": None, "period_us": 100_000},
    "cpu_max_ancestors": [],
    "cgroup": "0::/job",
}
"""A raw `cpu` doc of a rank that read every limit above it: 8 allowed CPUs and
no quota, so its allocation is known."""
HOST_B = {"nodes": ["host-b"], "node_hosts": ["host-b"]}


@pytest.mark.parametrize(
    ("lost", "agent", "drop", "results", "verdict"),
    [
        pytest.param(
            1,
            False,
            None,
            [
                ("workspace", "latency.p99_ns", "pass", None),
                ("environment", "latency.p99_ns", "pass", None),
                ("record", "latency.p99_ns", "pass", None),
                ("record", "hazards.append.lost", "fail", None),
                ("transcript", "latency.p99_ns", "pass", None),
                ("coordination", "latency.p99_ns", "pass", None),
                ("fork", "latency.max_ns", "pass", None),
                ("publication", "latency.max_ns", "pass", None),
            ],
            "fail",
            id="lost-append",
        ),
        pytest.param(
            0,
            False,
            ("fork", 2),
            [
                ("workspace", "latency.p99_ns", "pass", None),
                ("environment", "latency.p99_ns", "pass", None),
                ("record", "latency.p99_ns", "pass", None),
                ("record", "hazards.append.lost", "pass", None),
                ("transcript", "latency.p99_ns", "pass", None),
                ("coordination", "latency.p99_ns", "pass", None),
                ("fork", "latency.max_ns", "inconclusive", "missing record"),
                ("fork", "records", "inconclusive", "missing record"),
                ("publication", "latency.max_ns", "pass", None),
            ],
            "inconclusive",
            id="missing-fork",
        ),
        pytest.param(
            0,
            True,
            None,
            [
                ("workspace", "latency.p99_ns", "inconclusive", HIDDEN_CPU),
                ("environment", "latency.p99_ns", "pass", None),
                ("record", "latency.p99_ns", "pass", None),
                ("record", "hazards.append.lost", "pass", None),
                ("transcript", "latency.p99_ns", "pass", None),
                ("coordination", "latency.p99_ns", "pass", None),
                ("fork", "latency.max_ns", "pass", None),
                ("publication", "latency.max_ns", "pass", None),
            ],
            "inconclusive",
            id="hidden-cpu",
        ),
    ],
)
def test_research_loop_verdict(
    lost: int,
    agent: bool,
    drop: tuple[str, int] | None,
    results: list[tuple[str, str, str, str | None]],
    verdict: str,
) -> None:
    """research-loop.yaml passes only when every plane meets its bar: one lost
    append fails it while every other plane passes, a missing repeat of one job
    leaves it inconclusive, and so do `agent.session` workspace records whose CPU
    allocation is unknown. Each record is BASE run as its job, with `lost`
    appends lost in the `record` job, the workspace records' raw docs reading a
    known allocation unless `agent`, and the record of job and repeat `drop`
    left out. The workspace baseline on
    `local` runs on another host, as a scheduler may place it."""
    plan = load_plan(LOOP)
    phases = {c.job: c.phase for c in plan.criteria}
    records = []
    raws: dict[str, dict[str, list[Any]]] = {}
    for p in expand(plan, require_paths=False):
        if (p.job, p.spec.repeat_index) == drop:
            continue
        hazards = append_hazards(lost) if p.job == "record" else None
        latency = {"p99_ns": 10**6, "max_ns": 10**9}
        r = record(p.spec.job_id, name=phases[p.job], latency=latency, hazards=hazards)
        r = ran_job(r, p.spec)
        if p.target == "local":
            r = r.model_copy(update={"ranks": r.ranks.model_copy(update=HOST_B)})
        if not agent and p.job == "workspace":
            raws[r.run_id] = {phases[p.job]: [{"cpu": KNOWN_CPU}] * p.spec.ranks}
        records.append(r)
    judged = evaluate(plan, records, None, raws)
    found = [(r.job, r.metric, r.verdict, r.reason) for r in judged.results]
    assert (found, judged.verdict) == (results, verdict)


PATHOLOGIES = LOOP.with_name("known-pathologies.yaml")
NFS_COUNTS = {
    "append-cross": [2_000] * 5,
    "append-one-client": [0] * 5,
    "append-local": [0] * 3,
    "replace-cross": [1, 3, 0, 1, 1],
    "replace-one-client": [0] * 5,
}
# The phase and the property of each count job's scenario.
COUNTED = {
    "coord.append": ("append", "append_atomic"),
    "coord.replace": ("replace", "no_estale"),
}


@pytest.mark.parametrize(
    ("counts", "wal_ratio", "git_ratio", "results", "verdict"),
    [
        pytest.param(
            NFS_COUNTS,
            3,
            6,
            [
                ("append-cross", "2,000 count", "pass"),
                ("append-cross", "2,000 count", "pass"),
                ("append-one-client", "0 count", "pass"),
                ("append-local", "0 count", "pass"),
                ("replace-cross", "1 count", "pass"),
                ("replace-one-client", "0 count", "pass"),
                ("wal-private", "3.00x", "pass"),
                ("git-stale", "6.00x", "pass"),
            ],
            "pass",
            id="reproduced",
        ),
        pytest.param(
            NFS_COUNTS | {"append-cross": [0] * 5, "replace-cross": [0] * 5},
            3,
            6,
            [
                ("append-cross", "0 count", "fail"),
                ("append-cross", "0 count", "fail"),
                ("append-one-client", "0 count", "pass"),
                ("append-local", "0 count", "pass"),
                ("replace-cross", "0 count", "fail"),
                ("replace-one-client", "0 count", "pass"),
                ("wal-private", "3.00x", "pass"),
                ("git-stale", "6.00x", "pass"),
            ],
            "fail",
            id="not-reproduced",
        ),
        pytest.param(
            NFS_COUNTS
            | {
                "append-cross": [2_000] * 4 + [0],
                "append-one-client": [0, 0, 12, 0, 0],
            },
            1.5,
            4.5,
            [
                ("append-cross", "0 count", "fail"),
                ("append-cross", "0 count", "fail"),
                ("append-one-client", "12 count", "fail"),
                ("append-local", "0 count", "pass"),
                ("replace-cross", "1 count", "pass"),
                ("replace-one-client", "0 count", "pass"),
                ("wal-private", "1.50x", "fail"),
                ("git-stale", "4.50x", "fail"),
            ],
            "fail",
            id="one-repeat-each",
        ),
    ],
)
def test_known_pathologies_verdict(
    counts: dict[str, list[int]],
    wal_ratio: float,
    git_ratio: float,
    results: list[tuple[str, str, str]],
    verdict: str,
) -> None:
    """known-pathologies.yaml passes when every pathology shows and every control
    stays clean. Where no pathology shows, its criteria fail, which reads not
    reproduced. A lost append must show in every repeat, a control fails on one
    leaking repeat, WAL commits under 2 times node-local fail, and a stale-index
    git status under 5 times node-local fails. Each repeat of a count job records
    `counts[job][repeat]` unpromised violations of its scenario's property, and a
    `coord.append` job as many lost records of 4,000. The p50 on `fs` of the WAL
    job is `wal_ratio` times that on `local`, and of `git-stale` `git_ratio`
    times. git-fresh has no criterion, so it adds no result."""
    plan = load_plan(PATHOLOGIES)
    ratios = {
        "wal-private": ("txn", wal_ratio),
        "git-stale": ("status", git_ratio),
        "git-fresh": ("status", 1),
    }
    records = []
    for p in expand(plan, require_paths=False):
        if p.job in ratios:
            phase, ratio = ratios[p.job]
            p50 = 10**6 * (ratio if p.target == "fs" else 1)
            r = record(p.spec.job_id, name=phase, latency={"p50_ns": p50})
            records.append(ran_job(r, p.spec))
        else:
            phase, prop = COUNTED[p.spec.scenario]
            n = counts[p.job][p.spec.repeat_index]
            hazards = append_hazards(n) if phase == "append" else None
            r = record(p.spec.job_id, name=phase, hazards=hazards)
            check = semantics_check(4_000, n, prop=prop)
            records.append(ran_job(r, p.spec, semantics=[check]))
    judged = evaluate(plan, records)
    found = [
        (r.job, criterion_cells(r, None, False)[5], r.verdict) for r in judged.results
    ]
    assert (found, judged.verdict) == (results, verdict)
