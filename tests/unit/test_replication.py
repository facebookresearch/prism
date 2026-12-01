# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Replication of two or more campaigns of one plan: the rows of each cell and
metric, their states, the A/A band of the noise document, its validity, and the
gate and finding that a row beyond its band gives. A campaign is the summary
of `selftest.sleep` records whose cells differ in their `ops` param, so a
repeat of `n` ops in 1 s has an op rate of `n`, unless a test names another
scenario or writes campaign dirs."""

import hashlib
import json
import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from support.policy import proved
from support.records import (
    GIT_2_39,
    GIT_2_43,
    T0,
    fio_top_bin_doc,
    make_phase,
    make_record,
    ran_job,
    with_tools,
)
from test_agent_cost import CPU_64, NFS, STABLE_64, Runs
from test_cli_report_campaign import (
    A1,
    ANCHOR,
    J1,
    PLAN,
    SRUN,
    campaign_dir,
    noise_file,
    record,
    recorded,
    report,
)
from test_plan_evaluate import AB_1_1, BASE, EFFECT, nfs_mount, plan_doc
from test_plan_evaluate import NFS as NFS_OPTIONS

from prism_bench.errors import ErrorKind
from prism_bench.evidence import ALLOCATION_HINT
from prism_bench.plan import QualificationPlan, expand
from prism_bench.record import (
    DirectionRecord,
    ErrorInfo,
    NodeMount,
    RunRecord,
    SemanticsCheck,
)
from prism_bench.remote.campaign import load_campaign
from prism_bench.replication import (
    CampaignSummary,
    NoiseBand,
    NoiseDoc,
    noise_doc,
    replication_rows,
)
from prism_bench.report import render_campaigns
from prism_bench.scenarios import load_scenario
from prism_bench.sites.profile import load_site
from prism_bench.summary import (
    CampaignRow,
    ReplicationMetric,
    ReplicationRow,
    build_summary,
)

SECOND = 10**9
ROW: dict[str, Any] = {
    "nonce": None,
    "records": 3,
    "attempts": 3,
    "lost": 0,
    "not_started": 0,
    "max_job_minutes": 30,
    "verdict": "pass",
    "anchor_drift": None,
    "anchor_state": "none",
    "outside_window": 0,
}
LABEL = "selftest.sleep ops={} ranks=1 ext4:/mnt/fixture"
BUILD = "3f2a9c1d0e4b"


def sleep_record(
    cell: int,
    ops: int,
    k: int,
    start: datetime = T0,
    seconds: int = 1,
    skew_bound_ns: int = 0,
) -> RunRecord:
    """The `k`th record of a campaign that started at `start`: a repeat of the
    cell whose `ops` param is `cell`, of `ops` ops in `seconds` s."""
    return make_record(
        make_phase(
            [(0, seconds * SECOND, 0, ops)], name="sleep", skew_bound_ns=skew_bound_ns
        ),
        scenario="selftest.sleep",
        params={"ops": cell},
        run_id=f"selftest.sleep-{k:04d}-00000000",
        started_at=start + timedelta(minutes=k),
    )


def campaign(
    name: str,
    ops: dict[int, Sequence[int]],
    start: datetime = T0,
    seconds: int = 1,
) -> CampaignSummary:
    """The campaign `name` that started at `start`, with one repeat of each cell
    per entry of `ops[cell]`, of that many ops in `seconds` s."""
    pairs = [(cell, n) for cell, ns in ops.items() for n in ns]
    records = [sleep_record(c, n, k, start, seconds) for k, (c, n) in enumerate(pairs)]
    tool = records[0].tool.model_copy(update={"source_digest": BUILD})
    return of_records(name, [r.model_copy(update={"tool": tool}) for r in records])


def of_records(name: str, records: Sequence[RunRecord]) -> CampaignSummary:
    return CampaignSummary(name, None, records, build_summary(records), {}, {}, ())


def test_replication_leaves_out_fio_metrics_with_lower_bound_medians() -> None:
    closed = RunRecord.model_validate(fio_top_bin_doc(top_bin=False))
    bounded = RunRecord.model_validate(fio_top_bin_doc())
    rows = replication_rows(
        [of_records("first", [closed]), of_records("second", [bounded])], None
    )
    assert [row.metric for row in rows] == ["throughput_bps"]


def band_doc(
    band: float, metric: ReplicationMetric = "ops_per_s", export: str = "/dev/loop0"
) -> NoiseDoc:
    """A valid noise document of one band of `metric` on ext4 `export`."""
    return NoiseDoc(
        plan="aa",
        source_digest=None,
        campaigns=[],
        days_apart=3,
        valid=True,
        why=None,
        bands=[
            NoiseBand(
                target_label="fs",
                fs_type="ext4",
                export=export,
                metric=metric,
                band=band,
                factor=2.0,
                cells=6,
                worst="stat sleep",
            )
        ],
        excluded=[],
    )


def rates(rows: Sequence[ReplicationRow]) -> list[tuple[object, ...]]:
    """The medians, log ratio to 6 decimals, state, and reason of each rate row."""
    return [
        (
            r.medians,
            None if r.log_ratio is None else round(r.log_ratio, 6),
            r.state,
            r.reason,
        )
        for r in rows
        if r.metric == "ops_per_s"
    ]


def test_band_literal() -> None:
    """Three cells of rates (100, 120), (50, 45), and (10, 13) give a band of
    ln 1.3 for each metric, set by the third cell. Without `--noise`, the
    campaigns' own band judges no row."""
    q1 = campaign("q1", {1: [1000] * 3, 2: [500] * 3, 3: [100] * 3}, seconds=10)
    q2 = campaign(
        "q2",
        {1: [1200] * 3, 2: [450] * 3, 3: [130] * 3},
        T0 + timedelta(days=3),
        seconds=10,
    )
    rows = replication_rows([q1, q2], None)
    doc = noise_doc("aa", [q1, q2], rows)
    assert [(b.metric, round(b.band, 6), b.cells, b.worst) for b in doc.bands] == [
        (m, 0.262364, 3, f"{LABEL.format(3)} sleep")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    ]
    assert round(doc.bands[0].factor, 6) == 1.3
    assert (doc.valid, doc.why, doc.days_apart, doc.excluded) == (True, None, 3, [])
    assert rates(rows) == [
        (
            [100.0, 120.0],
            0.182322,
            "no band",
            "no A/A band for ext4 /dev/loop0 ops_per_s",
        ),
        (
            [50.0, 45.0],
            0.105361,
            "no band",
            "no A/A band for ext4 /dev/loop0 ops_per_s",
        ),
        (
            [10.0, 13.0],
            0.262364,
            "no band",
            "no A/A band for ext4 /dev/loop0 ops_per_s",
        ),
    ]


def test_replicated_differs_boundary() -> None:
    """Against a band of ln 1.3, rates 200 and 230 replicate, 200 and 270
    differ, and 200 and 260, a ratio of exactly the band, replicate. The latency
    rows have no band. The gate counts the three judged rows and the finding
    names the one that differs."""
    q1 = campaign("q1", {1: [200] * 3, 2: [200] * 3, 3: [200] * 3})
    q2 = campaign("q2", {1: [230] * 3, 2: [270] * 3, 3: [260] * 3})
    rows = replication_rows([q1, q2], ("aa.json", band_doc(math.log(13 / 10))))
    assert rates(rows) == [
        ([200.0, 230.0], 0.139762, "replicated", None),
        ([200.0, 270.0], 0.300105, "differs", None),
        ([200.0, 260.0], 0.262364, "replicated", None),
    ]
    assert {(r.metric, r.state, r.reason) for r in rows if r.band is None} == {
        (m, "no band", f"no A/A band for ext4 /dev/loop0 {m}")
        for m in ("latency_p50_ns", "latency_p99_ns")
    }
    summary = build_summary(q1.records, replication=rows)
    [gate] = [g for g in summary.gates if g.gate.startswith("campaigns agree")]
    assert (gate.tier, gate.state, gate.passed, gate.total, gate.detail) == (
        "qualification",
        "warn",
        2,
        3,
        "1 differ",
    )
    [finding] = [f for f in summary.findings if f.kind == "not replicated"]
    assert (finding.severity, finding.title, finding.detail) == (
        "warning",
        (
            "1 cell metric differed between campaigns beyond the A/A band on "
            "ext4:/mnt/fixture"
        ),
        (
            f"{LABEL.format(2)} sleep ops_per_s: 1.35x between campaigns, beyond "
            "the 1.30x band"
        ),
    )


def test_a_tie_in_counts_with_the_band_replicates() -> None:
    """Two A/A campaigns run 100 and 110 ops in 3 s, a band of ln 1.1, and two
    later campaigns run 110 and 121 ops in 3 s, the same ratio in counts, whose
    float rates put the log ratio 2e-16 above the band. Two A/A campaigns write
    10,000,000 and 10,000,001 bytes in 3 s, a band near 1e-7, and two later ones
    write 30,000,000 and 30,000,003 bytes, which the floats put 2.2e-16 above
    the band, twice a billionth of the band itself. Each later row
    replicates."""

    def data(name: str, nbytes: int, day: int) -> CampaignSummary:
        records = [
            make_record(
                make_phase([(0, 3 * SECOND, nbytes, 100)], name="write"),
                scenario="data.write",
                run_id=f"data.write-{k:04d}-00000000",
                started_at=T0 + timedelta(days=day, minutes=k),
            )
            for k in range(3)
        ]
        tool = records[0].tool.model_copy(update={"source_digest": BUILD})
        return of_records(name, [r.model_copy(update={"tool": tool}) for r in records])

    def later(
        aa: Sequence[CampaignSummary], runs: Sequence[CampaignSummary]
    ) -> list[tuple[object, ...]]:
        doc = noise_doc("aa", aa, replication_rows(aa, None))
        return [
            (r.metric, r.medians, r.log_ratio, r.band, r.state)
            for r in replication_rows(runs, ("aa.json", doc))
            if r.metric in ("ops_per_s", "throughput_bps")
        ]

    def ops(name: str, n: int, day: int) -> CampaignSummary:
        return campaign(name, {1: [n] * 3}, T0 + timedelta(days=day), seconds=3)

    assert later(
        [ops("q1", 100, 0), ops("q2", 110, 3)], [ops("r1", 110, 6), ops("r2", 121, 9)]
    ) == [
        (
            "ops_per_s",
            [36.666666666666664, 40.333333333333336],
            0.09531017980432493,
            0.09531017980432474,
            "replicated",
        )
    ]
    assert later(
        [data("q1", 10_000_000, 0), data("q2", 10_000_001, 3)],
        [data("r1", 30_000_000, 6), data("r2", 30_000_003, 9)],
    ) == [
        (
            "throughput_bps",
            [10_000_000.0, 10_000_001.0],
            9.999999505838704e-08,
            9.999999483634247e-08,
            "replicated",
        )
    ]


def test_finding_names_the_row_furthest_beyond_its_band() -> None:
    """Rates 200 and 250 differ by 1.25x in rate and in p50. Against a rate band
    of 1.2x and a p50 band of 1.1x, the finding counts both and its detail names
    the p50 row, which passes its band by more."""
    q1 = campaign("q1", {1: [200] * 3})
    q2 = campaign("q2", {1: [250] * 3})
    doc = band_doc(math.log(1.2))
    p50 = doc.bands[0].model_copy(
        update={"metric": "latency_p50_ns", "band": math.log(1.1)}
    )
    doc = doc.model_copy(update={"bands": [*doc.bands, p50]})
    rows = replication_rows([q1, q2], ("aa.json", doc))
    summary = build_summary(q1.records, replication=rows)
    [finding] = [f for f in summary.findings if f.kind == "not replicated"]
    assert (finding.title, finding.detail) == (
        (
            "2 cell metrics differed between campaigns beyond the A/A band on "
            "ext4:/mnt/fixture"
        ),
        (
            "selftest.sleep ranks=1 ext4:/mnt/fixture sleep latency_p50_ns: 1.25x "
            "between campaigns, beyond the 1.10x band"
        ),
    )


def test_directions_leave_no_rows() -> None:
    """A phase with a read direction gives the rows of its `all` cell only."""

    def with_read(r: RunRecord) -> RunRecord:
        p = r.phases[0]
        read = DirectionRecord(
            bytes=0,
            ops=p.ops,
            throughput_bps=0.0,
            ops_per_s=p.ops_per_s,
            latency=p.latency,
        )
        phase = p.model_copy(update={"directions": {"read": read}})
        return r.model_copy(update={"phases": [phase]})

    q1, q2 = (
        of_records(c.name, [with_read(r) for r in c.records])
        for c in (campaign("q1", {1: [200] * 3}), campaign("q2", {1: [210] * 3}))
    )
    rows = replication_rows([q1, q2], None)
    assert [r.metric for r in rows] == ["ops_per_s", "latency_p50_ns", "latency_p99_ns"]


def test_no_gate_without_rows() -> None:
    """A summary without replication rows has no replication gate."""
    q1 = campaign("q1", {1: [200] * 3})
    gates = [g.gate for g in build_summary(q1.records).gates]
    assert "campaigns agree within the A/A band" not in gates


def test_pooled_median_and_three_campaigns() -> None:
    """Repeats 200, 210, 190 and 230, 220, 240 have medians 200 and 230 and a
    pooled median of 210, the lower median of all six. A third campaign at 250
    sets the ratio from the largest median over the smallest."""
    q1 = campaign("q1", {1: [200, 210, 190]})
    q2 = campaign("q2", {1: [230, 220, 240]})
    [rate, *_] = replication_rows([q1, q2], None)
    assert (rate.medians, rate.pooled_median) == ([200.0, 230.0], 210.0)
    q3 = campaign("q3", {1: [250] * 3})
    [rate, *_] = replication_rows([q1, q2, q3], None)
    assert (rate.medians, round(rate.log_ratio or 0, 6)) == (
        [200.0, 230.0, 250.0],
        0.223144,
    )


def test_hollow_cells() -> None:
    """A cell with 2 repeats in q2, a caveat in q1, or 16 ops per repeat in q1
    is hollow, and its p99, which 16 ops do not give, has no row. 100 ops per
    repeat pass the floor. A hollow cell sets no band and is listed as
    excluded."""
    q1 = [sleep_record(1, 200, k) for k in range(3)]
    q1 += [sleep_record(2, 200, 3 + k, skew_bound_ns=SECOND // 10) for k in range(3)]
    q1 += [sleep_record(3, 16, 6 + k) for k in range(3)]
    q1 += [sleep_record(4, 100, 9 + k) for k in range(3)]
    q2 = campaign("q2", {1: [200] * 2, 2: [200] * 3, 3: [16] * 3, 4: [100] * 3})
    rows = replication_rows([of_records("q1", q1), q2], ("aa.json", band_doc(1.0)))
    assert [(r.cell_label, r.metric, r.state, r.reason) for r in rows] == [
        (LABEL.format(1), m, "hollow", "q2 repeats 2, below 3")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    ] + [
        (LABEL.format(2), m, "hollow", "q1 degraded timing")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    ] + [
        (LABEL.format(3), m, "hollow", "q1 ops per repeat 16, below 100")
        for m in ("ops_per_s", "latency_p50_ns")
    ] + [
        (LABEL.format(4), "ops_per_s", "replicated", None),
        (
            LABEL.format(4),
            "latency_p50_ns",
            "no band",
            "no A/A band for ext4 /dev/loop0 latency_p50_ns",
        ),
        (
            LABEL.format(4),
            "latency_p99_ns",
            "no band",
            "no A/A band for ext4 /dev/loop0 latency_p99_ns",
        ),
    ]
    doc = noise_doc("aa", [of_records("q1", q1), q2], rows)
    assert [(e.cell_label, e.metric, e.reason) for e in doc.excluded][:2] == [
        (LABEL.format(1), "ops_per_s", "hollow: q2 repeats 2, below 3"),
        (LABEL.format(1), "latency_p50_ns", "hollow: q2 repeats 2, below 3"),
    ]
    assert len(doc.excluded) == 8
    assert [(b.worst, b.cells) for b in doc.bands] == [
        (f"{LABEL.format(4)} sleep", 1)
    ] * 3


def test_scaling_gap_is_hollow() -> None:
    """An `agent.session` steady cell whose repeats lack every raw file is
    hollow by its `scaling_gap`."""

    def steady(k: int) -> RunRecord:
        phase = make_phase([(0, SECOND, 0, 200)], name="steady")
        return make_record(
            phase,
            scenario="agent.session",
            run_id=f"agent.session-{k:04d}-00000000",
            started_at=T0 + timedelta(minutes=k),
        )

    records = [steady(k) for k in range(3)]
    [rate, *_] = replication_rows(
        [of_records("q1", records), of_records("q2", records)], None
    )
    assert (rate.state, rate.reason) == ("hollow", "q1 raw side files incomplete")


UNSETTLED = {
    "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO; rank 0 lost", rank=0),
    "findings_complete": False,
}
"""The fields of a failed attempt whose findings did not all reach rank 0."""
BROKEN = {
    "error": ErrorInfo(
        kind=ErrorKind.VERIFY_MISMATCH, message="atomic_replace broke", rank=0
    ),
    "semantics": [
        SemanticsCheck(
            property="atomic_replace",
            promised=True,
            checked=10,
            violations=1,
            example=None,
        )
    ],
}
"""The fields of a failed attempt that broke a promised property."""
TIMED_OUT = {
    "error": ErrorInfo(
        kind=ErrorKind.SCENARIO_ERROR,
        message="atomic_replace inconclusive, 1 of 10 timed out",
        rank=0,
    ),
    "semantics": [
        SemanticsCheck(
            property="atomic_replace",
            promised=True,
            checked=10,
            violations=0,
            timed_out=1,
            example=None,
        )
    ],
}
"""The fields of a failed attempt whose promised check timed out."""
NOT_CHECKED = {
    "semantics": [
        SemanticsCheck(
            property="atomic_replace",
            promised=True,
            checked=0,
            violations=0,
            example=None,
        )
    ]
}
"""The fields of a passing record whose promised check judged no event."""
RETRIED = {
    "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
    "findings_complete": True,
}
"""The fields of a failed attempt that kept no defect and whose findings all
reached rank 0."""
TWO_CELLS = {**PLAN, "jobs": [{**PLAN["jobs"][0], "matrix": {"ranks": [1, 2]}}]}
"""PLAN with a second matrix cell of its job, of 2 ranks."""
TWO_JOBS = {
    **PLAN,
    "jobs": [*PLAN["jobs"], {**PLAN["jobs"][0], "name": "t", "params": {"ops": 20}}],
}
"""PLAN with a second job, of other params and the matrix values of the first."""
TWO_TARGETS = {
    **PLAN,
    "targets": {**PLAN["targets"], "b": "/mnt/b"},
    "criteria": [
        {**PLAN["criteria"][0], "baseline_target": "b", "value": 0.5, "unit": "ratio"}
    ],
}
"""PLAN whose criterion compares its target with the `baseline_target` `b`, so
each matrix cell holds the jobs of both targets."""
SHARED_PATH = {
    **PLAN,
    "targets": {**PLAN["targets"], "fs2": PLAN["targets"]["fs"]},
    "jobs": [*PLAN["jobs"], {**PLAN["jobs"][0], "name": "t", "target": "fs2"}],
}
"""PLAN with a second job `t`, of J1's params on a second target `fs2` that
names the path of `fs`, so one cell of the summary pools the repeats of two
matrix cells of the plan."""
WRITTEN_DEFAULT = {
    **PLAN,
    "jobs": [
        *PLAN["jobs"],
        {**PLAN["jobs"][0], "name": "t", "params": {"ops": 10, "warmup_ops": 0}},
    ],
}
"""PLAN with a second job `t` that writes the default of `warmup_ops`, which
J1's job leaves out, so the records of both jobs hold the same params and one
cell of the summary pools the repeats of two matrix cells of the plan."""
CRITERION_205 = {**PLAN, "criteria": [{**PLAN["criteria"][0], "value": 205}]}
"""PLAN with its criterion at 205 ops/s, which 200 ops/s fail and 210 pass."""
SHARED_PATH_CRITERION = {
    **SHARED_PATH,
    "criteria": [*PLAN["criteria"], {**PLAN["criteria"][0], "job": "t", "value": 205}],
}
"""SHARED_PATH with a criterion of at least 205 ops/s on job `t`."""
OTHER_PATH = {**SHARED_PATH, "targets": {**PLAN["targets"], "fs2": "/mnt/other"}}
"""SHARED_PATH with the second target `fs2` at a path of its own."""
TARGET_AND_BASELINE = {
    **TWO_TARGETS,
    "criteria": [*TWO_TARGETS["criteria"], CRITERION_205["criteria"][0]],
}
"""TWO_TARGETS with a second criterion of J1's, of at least 205 ops/s on its own
target."""
TWO_BASELINES = {
    **PLAN,
    "targets": {**PLAN["targets"], "b": "/mnt/b", "c": "/mnt/c"},
    "criteria": [
        {**TWO_TARGETS["criteria"][0], "value": 1.25},
        {**TWO_TARGETS["criteria"][0], "baseline_target": "c"},
    ],
}
"""PLAN with two criteria that compare J1's target with the `baseline_target`s
`b`, at least 1.25x, which equal rates fail, and `c`, at least 0.5x."""
SHARED_BASELINE = {
    **PLAN,
    "targets": {**PLAN["targets"], "t": "/mnt/other", "b": PLAN["targets"]["fs"]},
    "jobs": [*PLAN["jobs"], {**PLAN["jobs"][0], "name": "t", "target": "t"}],
    "criteria": [
        {**TWO_TARGETS["criteria"][0], "job": job, "value": 0.9} for job in ("s", "t")
    ],
}
"""PLAN with a second job `t` on a target of its own, and a criterion of each
job against the `baseline_target` `b`, which names the path of J1's target, so
the two jobs share b's JobSpecs and the summary keys their records on J1's
cell."""
UNRUN_SECOND: dict[int, dict[str, Any] | None] = {i: None for i in (1, 3, 5)}
"""The `selected` of a campaign dir where the second of a plan's two jobs or
matrix cells, 3 repeats each, never ran, at the odd indexes of its expand
list."""
UNRUN_BASELINE: dict[int, dict[str, Any] | None] = {i: None for i in range(1, 12, 2)}
"""The `selected` of a campaign dir of SHARED_BASELINE, 3 repeats each, where
the jobs of `b` never ran."""


@pytest.mark.parametrize(
    ("shapes", "reasons"),
    [
        pytest.param({}, [None], id="healthy"),
        pytest.param({"q1": {"earlier": RETRIED}}, [None], id="retried"),
        pytest.param(
            {"q2": {"earlier": UNSETTLED}},
            [f"q2 unsettled: job {J1}: io_error: EIO; rank 0 lost"],
            id="unsettled",
        ),
        pytest.param(
            {"q1": {"earlier": BROKEN}},
            ["q1 promised property violated, verify mismatch"],
            id="defect",
        ),
        pytest.param(
            {"q1": {"earlier": {**BROKEN, "scenario_version": 7}}},
            ["q1 promised property violated, verify mismatch"],
            id="defect-of-another-version",
        ),
        pytest.param(
            {"q1": {"earlier": TIMED_OUT}},
            ["q1 promised property inconclusive"],
            id="timed-out",
        ),
        pytest.param(
            {"q1": {"lost": True}},
            [
                (
                    f"q1 lost attempt: job {J1} attempt 1: exit 143 (SIGTERM), "
                    f"no record: {SRUN}"
                )
            ],
            id="lost",
        ),
        pytest.param(
            {"q1": {"selected": {1: NOT_CHECKED}}},
            ["q1 promised property not checked"],
            id="not-checked",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: {"status": "failed", **BROKEN}}, "repeat": 4},
                "q2": {"repeat": 4},
            },
            ["q1 promised property violated, verify mismatch"],
            id="defect-without-retry",
        ),
        pytest.param(
            {
                "q1": {"selected": {0: {"status": "failed", **BROKEN}}, "repeat": 4},
                "q2": {"repeat": 4},
            },
            ["q1 promised property violated, verify mismatch"],
            id="first-job-defect-without-retry",
        ),
        pytest.param(
            {
                "q1": {"selected": {3: {"status": "failed", **BROKEN}}, "repeat": 4},
                "q2": {"repeat": 4},
            },
            ["q1 promised property violated, verify mismatch"],
            id="last-job-defect-without-retry",
        ),
        pytest.param(
            {"q1": {"earlier": BROKEN, "repeat": 2}, "q2": {"repeat": 2}},
            ["q1 promised property violated, verify mismatch"],
            id="defect-and-2-repeats",
        ),
        pytest.param(
            {"q1": {"earlier": BROKEN, "plan": TWO_CELLS}, "q2": {"plan": TWO_CELLS}},
            ["q1 promised property violated, verify mismatch", None],
            id="defect-beside-another-matrix-cell",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: NOT_CHECKED}, "plan": TWO_CELLS},
                "q2": {"plan": TWO_CELLS},
            },
            [None, "q1 promised property not checked"],
            id="defect-in-the-second-matrix-cell",
        ),
        pytest.param(
            {"q1": {"earlier": BROKEN, "plan": TWO_JOBS}, "q2": {"plan": TWO_JOBS}},
            ["q1 promised property violated, verify mismatch", None],
            id="defect-beside-another-job",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: NOT_CHECKED}, "plan": TWO_JOBS},
                "q2": {"plan": TWO_JOBS},
            },
            [None, "q1 promised property not checked"],
            id="defect-in-the-second-job",
        ),
        pytest.param(
            {
                "q1": {"earlier": BROKEN, "plan": TWO_TARGETS},
                "q2": {"plan": TWO_TARGETS},
            },
            ["q1 promised property violated, verify mismatch"] * 2,
            id="defect-beside-a-baseline-target",
        ),
        pytest.param(
            {
                "q1": {"selected": {0: NOT_CHECKED}, "plan": SHARED_PATH},
                "q2": {"plan": SHARED_PATH},
            },
            ["q1 promised property not checked"],
            id="defect-of-the-first-job-at-a-shared-path",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: NOT_CHECKED}, "plan": SHARED_PATH},
                "q2": {"plan": SHARED_PATH},
            },
            ["q1 promised property not checked"],
            id="defect-of-the-second-job-at-a-shared-path",
        ),
        pytest.param(
            {
                "q1": {"selected": {0: NOT_CHECKED}, "plan": WRITTEN_DEFAULT},
                "q2": {"plan": WRITTEN_DEFAULT},
            },
            ["q1 promised property not checked"],
            id="defect-of-the-job-that-leaves-a-default-out",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: NOT_CHECKED}, "plan": WRITTEN_DEFAULT},
                "q2": {"plan": WRITTEN_DEFAULT},
            },
            ["q1 promised property not checked"],
            id="defect-of-the-job-that-writes-the-default",
        ),
        pytest.param(
            {"q1": {"plan": CRITERION_205}, "q2": {"plan": CRITERION_205}},
            ["q1 criterion sleep ops_per_s failed"],
            id="criterion-failed",
        ),
        pytest.param(
            {
                "q1": {"selected": {1: {"status": "failed", **RETRIED}}, "repeat": 4},
                "q2": {"repeat": 4},
            },
            ["q1 no ok record: job 07dacfe0c46a"],
            id="a-repeat-failed-beside-three-that-counted",
        ),
        pytest.param(
            {
                "q1": {"plan": SHARED_PATH},
                "q2": {
                    "plan": SHARED_PATH,
                    "selected": {i: {"status": "failed", **BROKEN} for i in (1, 3, 5)},
                },
            },
            ["q2 promised property violated, verify mismatch"],
            id="every-repeat-of-the-second-job-at-a-shared-path-broke",
        ),
        pytest.param(
            {
                "q1": {"plan": WRITTEN_DEFAULT},
                "q2": {
                    "plan": WRITTEN_DEFAULT,
                    "selected": {i: {"status": "failed", **BROKEN} for i in (1, 3, 5)},
                },
            },
            ["q2 promised property violated, verify mismatch"],
            id="every-repeat-of-the-job-that-writes-the-default-broke",
        ),
        pytest.param(
            {
                "q1": {"plan": WRITTEN_DEFAULT},
                "q2": {
                    "plan": WRITTEN_DEFAULT,
                    "selected": {i: {"status": "failed", **RETRIED} for i in (1, 3, 5)},
                },
            },
            ["q2 no ok record: job c63708bdcfae; 2 more"],
            id="every-repeat-of-the-job-that-writes-the-default-failed",
        ),
        pytest.param(
            {
                "q1": {"plan": SHARED_PATH},
                "q2": {
                    "plan": SHARED_PATH,
                    "selected": {i: {"params": {"ops": 11}} for i in (1, 3, 5)},
                },
            },
            ["q2 no ok record: job 318defda1419; 2 more"],
            id="every-repeat-of-the-second-job-at-a-shared-path-ran-other-work",
        ),
        pytest.param(
            {
                "q1": {"plan": SHARED_PATH_CRITERION, "selected": UNRUN_SECOND},
                "q2": {"plan": SHARED_PATH_CRITERION, "selected": UNRUN_SECOND},
            },
            ["q1 no ok record: job 318defda1419; 2 more"],
            id="the-second-job-at-a-shared-path-never-ran",
        ),
        pytest.param(
            {
                "q1": {"plan": WRITTEN_DEFAULT, "selected": UNRUN_SECOND},
                "q2": {"plan": WRITTEN_DEFAULT, "selected": UNRUN_SECOND},
            },
            ["q1 no ok record: job c63708bdcfae; 2 more"],
            id="the-job-that-writes-the-default-never-ran",
        ),
        pytest.param(
            {
                "q1": {"plan": SHARED_BASELINE, "selected": UNRUN_BASELINE},
                "q2": {"plan": SHARED_BASELINE, "selected": UNRUN_BASELINE},
            },
            ["q1 no ok record: job 94dd26606f18; 2 more", None],
            id="a-shared-baseline-at-a-shared-path-never-ran",
        ),
        pytest.param(
            {"q1": {"plan": TARGET_AND_BASELINE}, "q2": {"plan": TARGET_AND_BASELINE}},
            [None, "q1 criterion sleep ops_per_s failed"],
            id="a-criterion-failed-beside-one-against-a-baseline",
        ),
        pytest.param(
            {"q1": {"plan": TWO_BASELINES}, "q2": {"plan": TWO_BASELINES}},
            [
                "q1 criterion sleep ops_per_s failed",
                None,
                "q1 criterion sleep ops_per_s failed",
            ],
            id="a-criterion-against-one-baseline-failed-beside-another",
        ),
        pytest.param(
            {
                "q1": {"plan": SHARED_PATH_CRITERION},
                "q2": {"plan": SHARED_PATH_CRITERION},
            },
            ["q1 criterion sleep ops_per_s failed"],
            id="the-criterion-of-the-second-job-at-a-shared-path-failed",
        ),
    ],
)
def test_a_cell_that_the_plan_cannot_pass_stays_out_of_the_band(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    shapes: dict[str, dict[str, Any]],
    reasons: list[str | None],
) -> None:
    """`prism report` of two campaign dirs of one cell, 3 repeats each at 200
    and 210 ops/s, judged against a band of 1.2x: the rate row reads
    `replicated`, the gate `campaigns agree within the A/A band` passes 1 of 1,
    and `noise.json` holds a band of each metric over the cell, also when J1's
    first attempt in q1 failed on an EIO, kept no defect, and sent rank 0 all
    its findings, since the plan passes the cell. When one campaign's plan
    verdict gives the cell a `semantics`, `verify`, or
    `survivorship` result that did not pass, every row of the cell reads
    `hollow` with that campaign's name and the results' reasons, its medians
    kept, so neither the gate nor a band of `noise.json` counts its rows, and
    `noise.json` lists each of them as excluded with the reason. The rows read
    `hollow` the same way when J1's criterion of 205 ops/s failed in q1, and
    with `no ok record` and the job id when one of 4 repeats in q1 failed on an
    EIO beside 3 that counted. When the plan
    has a second matrix cell, of another matrix value of J1's job or of another
    job with J1's matrix values, only the rows of the cell that holds the
    result read `hollow`, whether that is J1's cell or the second. The rows of
    J1's job on its criterion's `baseline_target` read `hollow` with the same
    reasons, as that target's jobs are of J1's matrix cell too. When the
    summary pools the repeats of J1's job and of a second job into one cell,
    because the second runs J1's params on a second plan target that names the
    path of J1's, or writes the default of a param that J1's job leaves out,
    the cell's rows read `hollow` when the matrix cell of either job holds the
    result. Its rows also read `hollow` when q2's cell holds J1's 3 repeats
    alone, because every repeat of the second job broke a promise there, and
    when the second job's criterion of 205 ops/s failed in q1. They read
    `hollow` with `no ok record` and the first job id of the second job when
    every repeat of that job failed on an EIO in q2 or ran other params there,
    and when it never ran in either campaign, whether it runs at the shared
    path, which leaves its criterion of 205 ops/s inconclusive, not failed, or
    writes the default of a param that J1's job leaves out. When the jobs of a
    `baseline_target` that two jobs share never ran, at the path of J1's
    target, J1's rows read `hollow` with the first of the target's 3 job ids
    and `2 more`. A failed criterion holds only the
    cells of its own targets: J1's criterion of 205 ops/s leaves the rows of
    the `baseline_target` of its other criterion `replicated`, and its
    criterion against `b` that failed leaves the rows of the `baseline_target`
    `c` of its other criterion `replicated`. Each campaign dir holds an attempt
    dir for exactly the plan jobs of its `campaign.json`. The ids name the
    shapes. The gate names each item a `cell metric` even when it counts none."""
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            ops=ops,
            **{"lost": False, "repeat": 3, **shapes.get(name, {})},
        )
        for name, nonce, ops in [
            ("q1", "0123456789abcdef", 200),
            ("q2", "fedcba9876543210", 210),
        ]
    )
    for directory in (q1, q2):
        jobs = [j.job_id for j in load_campaign(directory).jobs if j.role == "plan"]
        assert sorted(d.name for d in (directory / "jobs").iterdir()) == sorted(jobs)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"], g["unit"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    metrics = ["ops_per_s", "latency_p50_ns", "latency_p99_ns"]
    assert [(r["metric"], r["medians"]) for r in doc["replication"][:3]] == [
        ("ops_per_s", [200.0, 210.0]),
        ("latency_p50_ns", [5_000_000.0, 4_761_904.0]),
        ("latency_p99_ns", [5_000_000.0, 4_761_904.0]),
    ]
    clean = [("replicated", None)] + [
        ("no band", f"no A/A band for ext4 /dev/loop0 {m}") for m in metrics[1:]
    ]
    assert [(r["state"], r["reason"]) for r in doc["replication"]] == [
        row
        for why in reasons
        for row in (clean if why is None else [("hollow", why)] * 3)
    ]
    judged = reasons.count(None)
    hollow = [why for why in reasons if why is not None]
    bands = [(b["metric"], b["cells"]) for b in noise["bands"]]
    excluded = [(e["metric"], e["reason"]) for e in noise["excluded"]]
    assert (code, gate, bands, excluded) == (
        5 if hollow else 0,
        ("ok", judged, judged, "cell metric")
        if judged
        else ("n/a", 0, 0, "cell metric"),
        [(m, judged) for m in metrics] if judged else [],
        [(m, f"hollow: {why}") for why in hollow for m in metrics],
    )


def dated(directory: Path, days: int) -> None:
    """Move each record of the campaign dir `directory` `days` days later, and
    name the build BUILD in it."""
    for path in (directory / "records").glob("*.json"):
        r = RunRecord.model_validate_json(path.read_text())
        later = timedelta(days=days)
        update = {
            "started_at": r.started_at + later,
            "finished_at": r.finished_at + later,
            "tool": r.tool.model_copy(update={"source_digest": BUILD}),
        }
        path.write_text(r.model_copy(update=update).model_dump_json())


@pytest.mark.parametrize(
    "plan",
    [
        pytest.param(SHARED_PATH, id="two-jobs-at-a-shared-path"),
        pytest.param(WRITTEN_DEFAULT, id="a-default-written-and-left-out"),
    ],
)
def test_a_cell_of_two_healthy_jobs_replicates_over_both(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], plan: dict[str, Any]
) -> None:
    """Two campaign dirs of `plan`, whose second job the summary pools with J1's
    into one cell, 3 repeats of each job, in q1 J1's at 200 ops/s and the
    second's at 190, and in q2, one day later and of the same build, at 210 and
    220. q1's cell holds 6 repeats. The rate row reads `replicated` with the
    lower median of each campaign's 6 repeats, 190 and 210, the gate
    `campaigns agree within the A/A band` passes 1 of 1, and the valid
    `noise.json` bands each metric over the cell, the rate at 210 / 190."""
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            ops=ops,
            repeat=3,
            plan=plan,
            selected={
                i: {"phases": [make_phase([(0, SECOND, 0, other)], name="sleep")]}
                for i in (1, 3, 5)
            },
        )
        for name, nonce, ops, other in [
            ("q1", "0123456789abcdef", 200, 190),
            ("q2", "fedcba9876543210", 210, 220),
        ]
    )
    dated(q1, 0)
    dated(q2, 1)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    assert [(c["cell_label"], c["repeats"]) for c in summary["cells"]] == [
        ("selftest.sleep ranks=1 fs", 6)
    ]
    assert [(r["metric"], r["medians"], r["state"]) for r in doc["replication"]] == [
        ("ops_per_s", [190.0, 210.0], "replicated"),
        ("latency_p50_ns", [5_000_000.0, 4_545_454.0], "no band"),
        ("latency_p99_ns", [5_000_000.0, 4_545_454.0], "no band"),
    ]
    bands = [(b["metric"], b["cells"], round(b["factor"], 6)) for b in noise["bands"]]
    assert (code, gate, noise["valid"], bands) == (
        0,
        ("ok", 1, 1),
        True,
        [
            ("ops_per_s", 1, 1.105263),
            ("latency_p50_ns", 1, 1.1),
            ("latency_p99_ns", 1, 1.1),
        ],
    )


@pytest.mark.parametrize(
    "plan",
    [
        pytest.param(TWO_JOBS, id="of-other-params"),
        pytest.param(OTHER_PATH, id="on-another-path"),
        pytest.param(TWO_CELLS, id="of-another-rank-count"),
    ],
)
def test_a_job_that_never_ran_counts_only_in_the_cell_of_its_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], plan: dict[str, Any]
) -> None:
    """Two campaign dirs of `plan`, 3 repeats of J1's job at 200 and 210 ops/s,
    where a second job, of other params or on a path of its own, or J1's job
    at 2 ranks never ran, which leaves each plan `inconclusive`. J1's rate row still reads `replicated`,
    the gate `campaigns agree within the A/A band` passes 1 of 1, and
    `noise.json` bands each metric over J1's cell, because a job that left no
    record counts only in a cell whose jobs run its work."""
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            ops=ops,
            repeat=3,
            plan=plan,
            selected=UNRUN_SECOND,
        )
        for name, nonce, ops in [
            ("q1", "0123456789abcdef", 200),
            ("q2", "fedcba9876543210", 210),
        ]
    )
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    rates = [
        (r["target_label"], r["medians"], r["state"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    ]
    assert (code, [c["verdict"] for c in doc["campaigns"]], rates, gate) == (
        5,
        ["inconclusive", "inconclusive"],
        [("fs", [200.0, 210.0], "replicated")],
        ("ok", 1, 1),
    )
    assert [(b["metric"], b["cells"]) for b in noise["bands"]] == [
        ("ops_per_s", 1),
        ("latency_p50_ns", 1),
        ("latency_p99_ns", 1),
    ]


def test_a_job_that_never_ran_in_one_campaign_holds_the_cell_of_its_repeats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaign dirs of SHARED_PATH, 3 repeats of each job at 200 and 210
    ops/s, where J1's job never ran in q1. q1 holds no record, attempt dir, or
    `campaign.json` entry of J1's 3 jobs, though `lost` gives J1's first
    attempt a death by SIGTERM when it runs, so its attempt dirs are the
    second job's 3 alone. The pooled cell's rows read `hollow` with J1's first
    job id and `2 more` in q1, because J1's repeats ran in that cell in q2."""
    q1 = campaign_dir(
        tmp_path,
        "q1",
        "0123456789abcdef",
        ops=200,
        repeat=3,
        plan=SHARED_PATH,
        selected={i: None for i in (0, 2, 4)},
    )
    q2 = campaign_dir(
        tmp_path,
        "q2",
        "fedcba9876543210",
        lost=False,
        ops=210,
        repeat=3,
        plan=SHARED_PATH,
    )
    assert sorted(d.name for d in (q1 / "jobs").iterdir()) == [
        "318defda1419",
        "aaef9a882c36",
        "eb9ab345bff7",
    ]
    code, doc = report(capsys, "--campaign", str(q1), "--campaign", str(q2))
    rows = [(r["metric"], r["state"], r["reason"]) for r in doc["replication"]]
    assert (code, rows) == (
        5,
        [
            (m, "hollow", "q1 no ok record: job e4f0adf9fca0; 2 more")
            for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
        ],
    )


TMPFS = {
    "target": record(J1, 0).target.model_copy(
        update={"fs_type": "tmpfs", "mount_source": "tmpfs"}
    )
}
"""The fields of a record at the path of PLAN's target on a tmpfs."""
LEFT_OUT = {"params": {"ops": 10}}
"""The fields of a record that holds J1's params as its job writes them."""
WRITTEN = {"params": {"ops": 10, "warmup_ops": 0}}
"""The fields of a record that holds the params of WRITTEN_DEFAULT's second job
as it writes them."""
TWO_OPS = {
    **PLAN,
    "jobs": [{**PLAN["jobs"][0], "matrix": {"ranks": [1], "ops": [10, 20]}}],
}
"""PLAN with a second matrix cell of its job, of 20 ops."""


@pytest.mark.parametrize(
    ("plan", "repeat", "selected", "rates"),
    [
        pytest.param(
            SHARED_PATH,
            4,
            ({i: TMPFS for i in (1, 3, 5, 7)}, {1: TMPFS, 3: TMPFS, 5: TMPFS, 7: None}),
            [
                ("selftest.sleep ranks=1 fs", "replicated", None),
                (
                    "selftest.sleep ranks=1 fs2",
                    "hollow",
                    "q2 no ok record: job e3a952323cd1",
                ),
            ],
            id="a-repeat-whose-other-repeats-ran-on-another-mount",
        ),
        pytest.param(
            SHARED_PATH,
            4,
            ({1: TMPFS, 3: TMPFS, 5: TMPFS, 7: None},) * 2,
            [
                ("selftest.sleep ranks=1 fs", "replicated", None),
                (
                    "selftest.sleep ranks=1 fs2",
                    "hollow",
                    "q1 no ok record: job e3a952323cd1",
                ),
            ],
            id="a-repeat-that-never-ran-whose-other-repeats-ran-on-another-mount",
        ),
        pytest.param(
            SHARED_PATH,
            3,
            ({i: TMPFS for i in (1, 3, 5)}, UNRUN_SECOND),
            [
                ("selftest.sleep ranks=1 fs", "replicated", None),
                ("selftest.sleep ranks=1 fs2", "missing", "only in q1"),
            ],
            id="a-job-that-ran-on-another-mount-in-q1",
        ),
        pytest.param(
            WRITTEN_DEFAULT,
            3,
            (
                {i: WRITTEN if i % 2 else LEFT_OUT for i in range(6)},
                {i: None if i % 2 else LEFT_OUT for i in range(6)},
            ),
            [
                ("selftest.sleep ranks=1 fs", "replicated", None),
                ("selftest.sleep warmup_ops=0 ranks=1 fs", "missing", "only in q1"),
            ],
            id="a-job-whose-records-in-q1-keep-its-written-default",
        ),
        pytest.param(
            TWO_TARGETS,
            3,
            ({}, {4: None}),
            [
                ("selftest.sleep ranks=1 b", "replicated", None),
                (
                    "selftest.sleep ranks=1 fs",
                    "hollow",
                    "q2 no ok record: job c681019b35bc",
                ),
            ],
            id="a-repeat-of-a-job-with-a-baseline-target",
        ),
        pytest.param(
            TWO_CELLS,
            3,
            ({}, {5: None}),
            [
                ("selftest.sleep ranks=1 fs", "replicated", None),
                (
                    "selftest.sleep ranks=2 fs",
                    "hollow",
                    "q2 no ok record: job edc47a4cfbac",
                ),
            ],
            id="a-repeat-of-a-matrix-cell-of-2-ranks",
        ),
        pytest.param(
            TWO_OPS,
            3,
            ({}, {5: None}),
            [
                ("selftest.sleep ops=10 ranks=1 fs", "replicated", None),
                (
                    "selftest.sleep ops=20 ranks=1 fs",
                    "hollow",
                    "q2 no ok record: job d9d09716958b",
                ),
            ],
            id="a-repeat-of-a-matrix-cell-of-20-ops",
        ),
    ],
)
def test_a_job_without_a_record_counts_in_the_cells_its_repeats_key_on(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plan: dict[str, Any],
    repeat: int,
    selected: tuple[dict[int, dict[str, Any] | None], ...],
    rates: list[tuple[str, str, str | None]],
) -> None:
    """Two campaign dirs of `plan`, `repeat` repeats of each job at 200 and 210
    ops/s on ext4, where the last repeat of one matrix cell or job left no
    record in q2 or in both campaigns, or a job never ran in q2. The summary
    keys the records of SHARED_PATH's second job on a cell of their own when
    they ran on a tmpfs at the path of J1's target, and those of
    WRITTEN_DEFAULT's second job when they hold the params as the job wrote
    them, with the default of `warmup_ops` that J1's job leaves out, and no
    `scenario_version`. A job without a record counts only in the cells that
    the records of its repeats key on, in either campaign, its repeats being
    the jobs of its plan job and plan target with its params and rank count.
    So the cell of the missing repeat reads `hollow` with its job id, the
    other cell `replicated`, or `missing` when its job never ran in q2, the
    gate `campaigns agree within the A/A band` passes 1 of 1, and `noise.json`
    bands each metric over the replicated cell alone."""
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            ops=ops,
            repeat=repeat,
            plan=plan,
            selected=chosen,
        )
        for (name, nonce, ops), chosen in zip(
            [("q1", "0123456789abcdef", 200), ("q2", "fedcba9876543210", 210)],
            selected,
        )
    )
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    found = [
        (r["cell_label"], r["state"], r["reason"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    ]
    bands = [(b["fs_type"], b["metric"], b["cells"]) for b in noise["bands"]]
    assert (code, found, gate, bands) == (
        5,
        rates,
        ("ok", 1, 1),
        [
            ("ext4", "ops_per_s", 1),
            ("ext4", "latency_p50_ns", 1),
            ("ext4", "latency_p99_ns", 1),
        ],
    )


def neighbor_campaign_of(
    name: str, plan: QualificationPlan, jobs: Sequence[str], version: int
) -> CampaignSummary:
    """The campaign `name` of `plan`, where each repeat of the jobs named in
    `jobs` ran a one-rank data.write victim on node 0 beside a one-rank
    metadata.create neighbor of version `version` on node 1."""
    every = expand(plan)
    records = []
    for minute, p in enumerate(every):
        if p.job not in jobs:
            continue
        r = make_record(
            make_phase([(0, SECOND, 10**8, 200)], name="write", role="victim"),
            make_phase(
                [(1, SECOND, 0, 500)], first_rank=1, name="create", role="neighbor"
            ),
            params=recorded(p.spec),
            job_id=p.spec.job_id,
            run_id=f"data.write-{name}-{minute:04d}-00000000",
            started_at=T0 + timedelta(minutes=minute),
        )
        update = {
            "neighbor": p.spec.neighbor,
            "scenario_version": load_scenario("data.write").version,
            "neighbor_version": version,
            "target_list": ["/mnt/fixture"],
        }
        records.append(r.model_copy(update=update))
    summary = build_summary(records, plan)
    return CampaignSummary(name, None, records, summary, {}, {}, every)


CURRENT = load_scenario("metadata.create").version
"""The version of metadata.create, at which a neighbor's cell drops every
default of its params."""
NO_BAND = [
    ("neighbor", "no band", "no A/A band for ext4 /dev/loop0 ops_per_s"),
    ("victim", "no band", "no A/A band for ext4 /dev/loop0 throughput_bps"),
]
"""The rate rows of a judged neighbor job's cell without a band."""


@pytest.mark.parametrize(
    ("other", "version", "ran", "rates"),
    [
        pytest.param({"tail_s": 2}, CURRENT, ("s",), NO_BAND, id="of-another-tail"),
        pytest.param(
            {"params": {"files_per_rank": 100_000}},
            1,
            ("s",),
            NO_BAND,
            id="writing-a-default-that-version-1-keeps",
        ),
        pytest.param(
            {"params": {"files_per_rank": 100_000}},
            CURRENT,
            ("s",),
            [
                (role, "hollow", "q1 no ok record: job f054d63825ec; 2 more")
                for role in ("neighbor", "victim")
            ],
            id="writing-a-default-that-its-version-drops",
        ),
        pytest.param(
            {"params": {"files_per_rank": 100_000}},
            1,
            ("s", "t"),
            [
                ("neighbor", "missing", "only in q1"),
                ("victim", "missing", "only in q1"),
                *NO_BAND,
            ],
            id="writing-a-default-that-version-1-keeps-and-run-in-q1",
        ),
    ],
)
def test_a_job_without_a_record_joins_a_neighbor_cell_as_its_neighbor_keys(
    other: dict[str, Any],
    version: int,
    ran: tuple[str, ...],
    rates: list[tuple[str, str, str]],
) -> None:
    """Two campaigns of a plan of two data.write jobs at one path, `s` beside a
    metadata.create neighbor and `t` beside one with `other` over it, 3
    repeats each, whose neighbors ran at `version`. The jobs of `ran` ran in
    q1, and `s` alone in q2. A record holds its neighbor's params as its job
    writes them, and its cell keys on them without the defaults of `version`:
    every default at the current version, and at version 1 only those of the
    params added after it, so a written `files_per_rank` of 100000, its
    default, keys apart there. The rate rows of `s`'s cell read `hollow` with
    `t`'s first job id and `2 more` when `t`'s records would key on that cell,
    and `no band` when they would key on another, whose rows read `missing`
    when `t` ran in q1."""
    doc = {
        **PLAN,
        "jobs": [
            {
                "name": name,
                "scenario": "data.write",
                "params": {"duration_s": 1},
                "target": "fs",
                "ranks": 2,
                "repeat": 3,
                "neighbor": {"scenario": "metadata.create", "ranks": 1, **extra},
            }
            for name, extra in [("s", {}), ("t", other)]
        ],
        "criteria": [],
    }
    plan = QualificationPlan.model_validate(doc)
    first = neighbor_campaign_of("q1", plan, ran, version)
    second = neighbor_campaign_of("q2", plan, ("s",), version)
    rows = replication_rows([first, second], None)
    assert [
        (r.role, r.state, r.reason)
        for r in rows
        if r.metric in ("ops_per_s", "throughput_bps")
    ] == rates


def test_a_job_without_a_record_joins_only_the_cell_its_params_key_on() -> None:
    """Two campaigns of a plan whose jobs `s` and `t` run `coord.lock` at one
    path with `hold_ms` 0.0 and -0.0, 3 repeats each, where only `s` ran, at
    200 and 210 ops/s. The summary would key the records of `t` on a cell of
    their own, as JSON tells -0.0 from 0.0, so the rows of `s`'s cell read `no
    band`, not `hollow`, because a job that never ran joins only a cell whose
    jobs' params have the JSON of its own."""
    plan = QualificationPlan.model_validate(
        {
            **PLAN,
            "targets": SHARED_PATH["targets"],
            "jobs": [
                {
                    "name": name,
                    "scenario": "coord.lock",
                    "params": {"hold_ms": hold},
                    "target": target,
                    "ranks": 1,
                    "repeat": 3,
                }
                for name, hold, target in [("s", 0.0, "fs"), ("t", -0.0, "fs2")]
            ],
            "criteria": [],
        }
    )
    every = expand(plan)

    def ran(name: str, jobs: Sequence[str], ops: int) -> CampaignSummary:
        records = [
            make_record(
                make_phase([(0, SECOND, 0, ops)], name="lock"),
                scenario="coord.lock",
                params=recorded(p.spec),
                job_id=p.spec.job_id,
                run_id=f"coord.lock-{name}-{k:04d}-00000000",
                started_at=T0 + timedelta(minutes=k),
            )
            for k, p in enumerate(p for p in every if p.job in jobs)
        ]
        summary = build_summary(records, plan)
        return CampaignSummary(name, None, records, summary, {}, {}, every)

    rows = replication_rows([ran("q1", ("s",), 200), ran("q2", ("s",), 210)], None)
    no_band = "no A/A band for ext4 /dev/loop0"
    assert [(r.cell_label, r.metric, r.state, r.reason) for r in rows] == [
        ("coord.lock ranks=1 fs", m, "no band", f"{no_band} {m}")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    ]


@pytest.mark.parametrize(
    ("version", "s_params", "t_params", "state", "reason", "agreement", "bands"),
    [
        pytest.param(
            2,
            {"files_per_rank": 100_000, "duration_s": None},
            {},
            "replicated",
            None,
            ("ok", 1, 1),
            [
                ("ops_per_s", 1, 1.0),
                ("latency_p50_ns", 1, 1.0),
                ("latency_p99_ns", 1, 1.0),
            ],
            id="archived-version",
        ),
        pytest.param(
            CURRENT,
            {"files_per_rank": 100_000, "duration_s": None},
            {},
            "hollow",
            "q1 no ok record: job 4e6119433f10; 2 more",
            ("n/a", 0, 0),
            [],
            id="current-version",
        ),
        pytest.param(
            1,
            {"files_per_rank": 100_000, "duration_s": None, "api": "posix"},
            {"files_per_rank": 100_000, "duration_s": None},
            "hollow",
            "q1 no ok record: job 8c2fc343a152; 2 more",
            ("n/a", 0, 0),
            [],
            id="archived-written-default",
        ),
        pytest.param(
            1,
            {"files_per_rank": 100_000, "duration_s": None, "api": "posix"},
            {"files_per_rank": 100_000, "duration_s": None, "api": "fsspec"},
            "replicated",
            None,
            ("ok", 1, 1),
            [
                ("ops_per_s", 1, 1.0),
                ("latency_p50_ns", 1, 1.0),
                ("latency_p99_ns", 1, 1.0),
            ],
            id="archived-non-default",
        ),
    ],
)
def test_a_job_without_a_record_uses_the_cell_victim_version(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    version: int,
    s_params: dict[str, object],
    t_params: dict[str, object],
    state: str,
    reason: str | None,
    agreement: tuple[str, int, int],
    bands: list[tuple[str, int, float]],
) -> None:
    """Two campaigns record three repeats of `s`, each of 100,000 creates with
    no stonewall, at 100,000 ops/s. Job `t` never runs. When `t` omits both work
    params, the v2 defaults of 1,000,000 files and a 300 s stonewall
    keep it separate from the cell. At the current version, `t` would run the
    same work. At v1, both jobs set the work params, and `s` writes `api=posix`.
    An omitted `api` matches it at v1, while `api=fsspec` keeps the jobs separate.
    When the jobs match, `t` holds the cell hollow. The gate
    `campaigns agree within the A/A band` and the noise bands leave it out."""
    s = {
        **PLAN["jobs"][0],
        "scenario": "metadata.create",
        "params": s_params,
    }
    plan = {
        **PLAN,
        "jobs": [s, {**s, "name": "t", "params": t_params}],
        "criteria": [{**PLAN["criteria"][0], "phase": "create"}],
    }
    fields = {
        "scenario": "metadata.create",
        "scenario_version": version,
        "phases": [make_phase([(0, SECOND, 0, 100_000)], name="create")],
    }
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            repeat=3,
            plan=plan,
            selected={**UNRUN_SECOND, **dict.fromkeys((0, 2, 4), fields)},
        )
        for name, nonce in [("q1", "0123456789abcdef"), ("q2", "fedcba9876543210")]
    )
    dated(q1, 0)
    dated(q2, 1)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    assert code == 5
    assert [
        (r["target_label"], r["medians"], r["state"], r["reason"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    ] == [("fs", [100_000.0, 100_000.0], state, reason)]
    assert [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ] == [agreement]
    assert noise["valid"] is True
    assert [(b["metric"], b["cells"], b["factor"]) for b in noise["bands"]] == bands


@pytest.mark.parametrize(
    ("short_first", "omitted", "baseline_reason"),
    [
        pytest.param(
            True,
            {3},
            "q1 no ok record: job cdc885900c5b",
            id="missing-short-first",
        ),
        pytest.param(
            False,
            {3},
            "q1 no ok record: job cdc885900c5b",
            id="missing-long-first",
        ),
        pytest.param(
            True,
            {0, 1, 2},
            "q1 no ok record: job 94dd26606f18; 2 more",
            id="missing-shared-repeats",
        ),
        pytest.param(True, set(), None, id="complete-short-first"),
    ],
)
def test_a_shared_baseline_keeps_its_repeats_in_either_plan_job_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    short_first: bool,
    omitted: set[int],
    baseline_reason: str | None,
) -> None:
    """Both campaigns run the shared baseline on tmpfs at the path of s on ext4.
    Its first three executions are repeats of both jobs. Only t asks for a
    fourth, since s has three repeats and t has four. Without the fourth
    execution, the baseline's first three put the missing repeat in the tmpfs
    cell alone, in either plan job order. When only the fourth runs, the
    tmpfs cell counts each missing execution once even though both jobs ask
    for it. In both cases the two ext4 cells still replicate and give bands.
    With all four executions, all three cells replicate and give bands.
    `campaign_dir` sets one repeat count, so it writes the selected executions
    from a four-repeat expansion and the report reads the actual plan."""
    s, t = SHARED_BASELINE["jobs"]
    ordered = [s, t] if short_first else [t, s]
    plan = {
        **SHARED_BASELINE,
        "jobs": [{**job, "repeat": 3 if job["name"] == "s" else 4} for job in ordered],
        "criteria": [{**c, "vary": ["fs_type"]} for c in SHARED_BASELINE["criteria"]],
    }
    text = yaml.safe_dump(plan)
    four = {**plan, "jobs": [{**job, "repeat": 4} for job in ordered]}
    selected: dict[int, dict[str, Any] | None] = {}
    baseline_jobs: set[str] = set()
    for i, p in enumerate(expand(QualificationPlan.model_validate(four))):
        last = p.spec.repeat_index == 3
        if p.job == "s" and last:
            selected[i] = None
        elif p.target == "b":
            unrun = p.spec.job_id in baseline_jobs or p.spec.repeat_index in omitted
            selected[i] = None if unrun else TMPFS
            baseline_jobs.add(p.spec.job_id)
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            ops=ops,
            repeat=4,
            plan=plan,
            selected=selected,
            sha=hashlib.sha256(text.encode()).hexdigest(),
        )
        for name, nonce, ops in [
            ("q1", "0123456789abcdef", 200),
            ("q2", "fedcba9876543210", 210),
        ]
    )
    for day, directory in enumerate((q1, q2)):
        (directory / "plan.yaml").write_text(text)
        dated(directory, day)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    spec = NoiseDoc.model_validate_json(given.read_text())
    [ext4] = spec.bands
    tmpfs = ext4.model_copy(
        update={"target_label": "b", "fs_type": "tmpfs", "export": "tmpfs"}
    )
    given.write_text(spec.model_copy(update={"bands": [ext4, tmpfs]}).model_dump_json())
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    rates = sorted(
        (r["target_label"], r["fs_type"], r["state"], r["reason"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    )
    assert rates == [
        ("b", "tmpfs", "hollow", baseline_reason)
        if omitted
        else ("b", "tmpfs", "replicated", None),
        ("fs", "ext4", "replicated", None),
        ("t", "ext4", "replicated", None),
    ]
    assert (code, gate, noise["valid"]) == (
        (5, ("ok", 2, 2), True) if omitted else (0, ("ok", 3, 3), True)
    )
    mounts = [("fs", "ext4"), ("t", "ext4")]
    if not omitted:
        mounts.insert(0, ("b", "tmpfs"))
    assert sorted(
        (
            b["target_label"],
            b["fs_type"],
            b["metric"],
            b["cells"],
            round(b["factor"], 6),
        )
        for b in noise["bands"]
    ) == [
        (label, fs_type, metric, 1, 1.05)
        for label, fs_type in mounts
        for metric in ("latency_p50_ns", "latency_p99_ns", "ops_per_s")
    ]


def test_an_anchor_run_is_no_job_of_the_cell_of_its_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns of PLAN with ANCHOR, 3 repeats each at 200 and 210 ops/s.
    q1's start run of the anchor recorded J1's params as the runner does, so it
    keys on J1's cell, and failed on an EIO without an `ok` record, which leaves
    q1's plan `inconclusive`. The cell's rate row still reads `replicated`, and
    `noise.json` holds a band of each metric over it, because no anchor run is
    a job of the cell."""
    q1, q2 = (
        campaign_dir(
            tmp_path, name, nonce, lost=False, ops=ops, repeat=3, anchor=(ops, ops)
        )
        for name, nonce, ops in [
            ("q1", "0123456789abcdef", 200),
            ("q2", "fedcba9876543210", 210),
        ]
    )
    plan = QualificationPlan.model_validate({**PLAN, "anchor": ANCHOR})
    [start] = [p.spec for p in expand(plan) if p.spec.anchor == "start"]
    ran = record(A1, 0, 200, suffix="0000000a", params=recorded(start))
    failed = ran.model_copy(update={"status": "failed", **RETRIED})
    (q1 / "records" / f"{ran.run_id}.json").write_text(failed.model_dump_json())
    (q1 / "jobs" / A1 / "attempts" / "1" / "exit_code").write_text("4\n")
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    noise = json.loads((out / "noise.json").read_text())
    assert (code, [c["verdict"] for c in doc["campaigns"]]) == (
        5,
        ["inconclusive", "pass"],
    )
    assert [(r["metric"], r["state"]) for r in doc["replication"]] == [
        ("ops_per_s", "replicated"),
        ("latency_p50_ns", "no band"),
        ("latency_p99_ns", "no band"),
    ]
    assert [(b["metric"], b["cells"]) for b in noise["bands"]] == [
        ("ops_per_s", 1),
        ("latency_p50_ns", 1),
        ("latency_p99_ns", 1),
    ]


FS_CELL_BANDS = [
    ("ops_per_s", 1, 1.05),
    ("latency_p50_ns", 1, 1.05),
    ("latency_p99_ns", 1, 1.05),
]
"""The noise band of each metric of the `fs` cell, whose campaign medians
differ by a factor of 1.05."""


@pytest.mark.parametrize(
    (
        "remapped",
        "unrun",
        "expected_code",
        "expected_rates",
        "expected_gate",
        "expected_bands",
    ),
    [
        pytest.param(
            ("q2",),
            True,
            5,
            [("fs", "replicated", None)],
            ("ok", 1, 1),
            FS_CELL_BANDS,
            id="unrun-job-moves-away-from-shared-path",
        ),
        pytest.param(
            ("q1",),
            True,
            5,
            [
                ("fs", "hollow", "q2 no ok record: job 318defda1419; 2 more"),
                ("fs2", "missing", "only in q1"),
            ],
            ("n/a", 0, 0),
            [],
            id="unrun-job-moves-to-shared-path",
        ),
        pytest.param(
            ("q1", "q2"),
            True,
            5,
            [("fs", "replicated", None), ("fs2", "missing", "only in q1")],
            ("ok", 1, 1),
            FS_CELL_BANDS,
            id="unrun-job-stays-at-separate-path",
        ),
        pytest.param(
            ("q1",),
            False,
            0,
            [("fs", "replicated", None), ("fs2", "missing", "only in q1")],
            ("ok", 1, 1),
            FS_CELL_BANDS,
            id="job-runs-at-shared-path",
        ),
    ],
)
def test_missing_repeats_follow_the_campaign_site(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    remapped: tuple[str, ...],
    unrun: bool,
    expected_code: int,
    expected_rates: list[tuple[str, str, str | None]],
    expected_gate: tuple[str, int, int],
    expected_bands: list[tuple[str, int, float]],
) -> None:
    """Two campaigns of SHARED_PATH measure 200 and 210 ops/s, respectively.
    Remapping `fs2` moves its three repeats to `/mnt/other` without changing
    their job ids. If those repeats never ran in q2, they hold the `fs` rate
    row hollow only when q2's expanded `fs2` path still matches `fs`. The gate
    `campaigns agree within the A/A band` and the valid noise bands count the
    `fs` cell when it replicates.
    """
    plan = {**SHARED_PATH, "jobs": [{**j, "repeat": 3} for j in SHARED_PATH["jobs"]]}
    q1, q2 = (
        campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            ops=ops,
            repeat=3,
            plan=OTHER_PATH if name in remapped else SHARED_PATH,
            selected=UNRUN_SECOND if unrun and name == "q2" else None,
        )
        for name, nonce, ops in [
            ("q1", "0123456789abcdef", 200),
            ("q2", "fedcba9876543210", 210),
        ]
    )
    for day, directory in enumerate((q1, q2)):
        (directory / "plan.yaml").write_text(json.dumps(plan))
        dated(directory, day)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)]
    code, doc = report(capsys, *argv, "--out", str(out))
    summary = json.loads((out / "summary.json").read_text())
    noise = json.loads((out / "noise.json").read_text())
    [gate] = [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ]
    rates = sorted(
        (r["target_label"], r["state"], r["reason"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    )
    bands = [(b["metric"], b["cells"], round(b["factor"], 6)) for b in noise["bands"]]
    assert (code, rates, gate, noise["valid"], bands) == (
        expected_code,
        expected_rates,
        expected_gate,
        True,
        expected_bands,
    )


@pytest.mark.parametrize(
    ("remap_unrun", "expected_code"),
    [
        pytest.param(True, 5, id="unrun-neighbor-moves-away"),
        pytest.param(False, 0, id="both-jobs-run-at-shared-neighbor-path"),
    ],
)
def test_missing_repeats_follow_the_campaign_neighbor_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    remap_unrun: bool,
    expected_code: int,
) -> None:
    """Jobs `s` and `t` use the same victim and neighbor paths in q1. When q2
    remaps `t`'s neighbor and `t` never runs, q1's repeats cannot make q2's
    shared cell hollow. Both rates still replicate at 200 ops/s. The gate
    `campaigns agree within the A/A band` passes both rates, and each metric's
    noise band covers two rows at a ratio of 1.
    """
    plan = {
        **PLAN,
        "targets": {"fs": "/mnt/fixture", "nb": "/mnt/fixture", "nb2": "/mnt/fixture"},
        "jobs": [
            {
                "name": name,
                "scenario": "selftest.sleep",
                "params": {"duration_s": 1, "ops": 200},
                "target": "fs",
                "ranks": 2,
                "repeat": 3,
                "neighbor": {
                    "scenario": "selftest.sleep",
                    "params": {"ops": 200},
                    "ranks": 1,
                    "target": target,
                    "placement": "same_nodes",
                },
            }
            for name, target in [("s", "nb"), ("t", "nb2")]
        ],
        "criteria": [],
    }
    common = QualificationPlan.model_validate(plan)
    phases = [
        make_phase(
            [(0, SECOND, 0, 200)], name="sleep", role="victim", pass_="contended"
        ),
        make_phase(
            [(0, SECOND, 0, 200)],
            first_rank=1,
            name="sleep",
            role="neighbor",
            pass_="contended",
        ),
    ]
    dirs = []
    for day, (name, nonce) in enumerate(
        [("q1", "0123456789abcdef"), ("q2", "fedcba9876543210")]
    ):
        moved = name == "q2" and remap_unrun
        path = "/mnt/other" if moved else "/mnt/fixture"
        on_site = {**plan, "targets": {**plan["targets"], "nb2": path}}
        directory = campaign_dir(
            tmp_path,
            name,
            nonce,
            lost=False,
            repeat=3,
            plan=on_site,
            selected={
                i: None
                if moved and p.job == "t"
                else {
                    "neighbor": p.spec.neighbor,
                    "target_list": ["/mnt/fixture"],
                    "phases": phases,
                }
                for i, p in enumerate(expand(common))
            },
        )
        (directory / "plan.yaml").write_text(json.dumps(plan))
        dated(directory, day)
        expanded = expand(common, load_site(directory / "site.yaml"))
        assert [
            p.spec.neighbor.target if p.spec.neighbor is not None else None
            for p in expanded
        ] == ["/mnt/fixture", path] * 3
        dirs.append(directory)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    out = tmp_path / "out"
    argv = [a for d in dirs for a in ("--campaign", str(d))]
    code, doc = report(capsys, *argv, "--noise", str(given), "--out", str(out))
    assert code == expected_code
    assert sorted(
        (r["role"], r["medians"], r["state"], r["reason"])
        for r in doc["replication"]
        if r["metric"] == "ops_per_s"
    ) == [
        ("neighbor", [200.0, 200.0], "replicated", None),
        ("victim", [200.0, 200.0], "replicated", None),
    ]
    summary = json.loads((out / "summary.json").read_text())
    assert [
        (g["state"], g["passed"], g["total"])
        for g in summary["gates"]
        if g["gate"] == "campaigns agree within the A/A band"
    ] == [("ok", 2, 2)]
    noise = json.loads((out / "noise.json").read_text())
    assert noise["valid"] is True
    assert sorted((b["metric"], b["cells"], b["factor"]) for b in noise["bands"]) == [
        ("latency_p50_ns", 2, 1.0),
        ("latency_p99_ns", 2, 1.0),
        ("ops_per_s", 2, 1.0),
    ]


def test_missing_cell() -> None:
    """A cell only q1 holds is missing, with no ratio."""
    q1 = campaign("q1", {1: [200] * 3, 2: [200] * 3})
    q2 = campaign("q2", {1: [200] * 3})
    rows = replication_rows([q1, q2], None)
    assert rates(rows)[1] == ([200.0, None], None, "missing", "only in q1")
    assert (rows[3].cell_label, rows[3].pooled_median) == (LABEL.format(2), 200.0)


def test_noise_validity() -> None:
    """A noise document is invalid for campaigns that started on one UTC day,
    that ran two builds, that hold a record that names no build, or of which
    fewer than two have a record, and an
    invalid document judges no row. Campaigns of one build on two days give a
    valid document that names the build."""
    q1 = campaign("q1", {1: [200] * 3}, T0.replace(hour=8))
    same_day = campaign("q2", {1: [200] * 3}, T0.replace(hour=23))
    doc = noise_doc("aa", [q1, same_day], replication_rows([q1, same_day], None))
    assert (doc.valid, doc.why, doc.days_apart) == (
        False,
        "the campaigns started on one UTC day",
        0,
    )

    def built(c: CampaignSummary, digest: str | None) -> CampaignSummary:
        tool = c.records[0].tool.model_copy(update={"source_digest": digest})
        return of_records(
            c.name, [r.model_copy(update={"tool": tool}) for r in c.records]
        )

    q2 = campaign("q2", {1: [200] * 3}, T0 + timedelta(days=1))
    old, new = built(q1, "3f2a9c1d0e4b"), built(q2, "9a8b7c6d5e4f")
    doc = noise_doc("aa", [old, new], replication_rows([old, new], None))
    assert (doc.valid, doc.why, doc.days_apart, doc.source_digest) == (
        False,
        "the campaigns ran 2 builds",
        1,
        None,
    )
    new = built(q2, "3f2a9c1d0e4b")
    doc = noise_doc("aa", [old, new], replication_rows([old, new], None))
    assert (doc.valid, doc.why, doc.source_digest) == (True, None, "3f2a9c1d0e4b")
    for pair in ([built(q1, None), built(q2, None)], [old, built(q2, None)]):
        doc = noise_doc("aa", pair, replication_rows(pair, None))
        assert (doc.valid, doc.why, doc.source_digest) == (
            False,
            "a record names no build",
            None,
        )
    empty = of_records("q2", [])
    doc = noise_doc("aa", [q1, empty], replication_rows([q1, empty], None))
    assert (doc.valid, doc.why, doc.days_apart) == (
        False,
        "fewer than two campaigns have records",
        None,
    )
    assert [(c.name, c.records, c.first_start) for c in doc.campaigns] == [
        ("q1", 3, T0.replace(hour=8)),
        ("q2", 0, None),
    ]
    invalid = band_doc(1.0).model_copy(update={"valid": False, "why": doc.why})
    rows = replication_rows([q1, q1._replace(name="q2")], ("aa.json", invalid))
    assert {(r.state, r.reason) for r in rows} == {
        ("no band", "aa.json: fewer than two campaigns have records")
    }


def test_noise_lookup_by_export() -> None:
    """A band of the export /dev/loop0 measured on target `fs` judges a cell of
    another target label on that export, the greatest of two such bands, and a
    band of another export does not."""
    q1 = campaign("q1", {1: [200] * 3})
    q2 = campaign("q2", {1: [210] * 3})
    doc = band_doc(0.1)
    other = doc.bands[0].model_copy(update={"target_label": "fs2", "band": 0.04})
    doc = doc.model_copy(update={"bands": [other, *doc.bands]})
    [rate, *_] = replication_rows([q1, q2], ("aa.json", doc))
    assert (rate.target_label, rate.export, rate.band, rate.state) == (
        "ext4:/mnt/fixture",
        "/dev/loop0",
        0.1,
        "replicated",
    )
    [rate, *_] = replication_rows([q1, q2], ("aa.json", band_doc(0.1, export="/x")))
    assert (rate.state, rate.reason) == (
        "no band",
        "no A/A band for ext4 /dev/loop0 ops_per_s",
    )


def test_toolchain_not_comparable() -> None:
    """Campaigns whose records name different git binaries are not comparable,
    and the cell sets no band. A campaign without tool digests, or one with the
    same binary, is judged."""
    q1 = campaign("q1", {1: [200] * 3})
    q2 = campaign("q2", {1: [202] * 3})
    new = of_records("q1", [with_tools(r, [GIT_2_43]) for r in q1.records])
    old = of_records("q2", [with_tools(r, [GIT_2_39]) for r in q2.records])
    rows = replication_rows([new, old], ("aa.json", band_doc(0.1)))
    reason = (
        "q1 and q2: confounded toolchain: tools_digest differs: "
        "5e6d2d8042d22b50 vs 8a6d22231f153cfc"
    )
    assert {(r.state, r.reason) for r in rows} == {("not comparable", reason)}
    doc = noise_doc("aa", [new, old], rows)
    assert (doc.bands, len(doc.excluded)) == ([], 3)
    same = of_records("q2", [with_tools(r, [GIT_2_43]) for r in q2.records])
    for other in (q2, same):
        [rate, *_] = replication_rows([new, other], ("aa.json", band_doc(0.1)))
        assert rate.state == "replicated"


def with_node_facts(c: CampaignSummary, **update: Any) -> CampaignSummary:
    """Return campaign `c` whose records' nodes hold the facts of `update`."""
    records = [
        r.model_copy(
            update={
                "node_facts": [f.model_copy(update=update) for f in r.node_facts or []]
            }
        )
        for r in c.records
    ]
    return of_records(c.name, records)


def commit(seconds: str) -> list[NodeMount]:
    """The node mounts of a record's ext4 target with `commit` at `seconds`."""
    return [NodeMount(source="/dev/loop0", options={"rw": "", "commit": seconds})]


@pytest.mark.parametrize(
    ("q1", "q2", "expected"),
    [
        pytest.param({}, {}, ("replicated", None), id="same"),
        pytest.param(
            {"mounts": commit("5")},
            {"mounts": commit("30")},
            ("not comparable", "q1 and q2: confounded mount options: commit"),
            id="other-node-mount",
        ),
        pytest.param(
            {}, {"cpu_model": "Epyc"}, ("replicated", None), id="other-cpu-model"
        ),
    ],
)
def test_campaigns_compare_as_an_ab_with_clients_in_vary(
    q1: dict[str, Any], q2: dict[str, Any], expected: tuple[str, str | None]
) -> None:
    """Two campaigns of one cell, each of 3 repeats at 200 and 202 ops/s, whose
    nodes hold the facts `q1` or `q2`, compare as the two sides of a
    `baseline_target` criterion with `clients` in `vary`, because a scheduler
    picks each campaign's nodes. So nodes that mounted the target with
    `commit=5` in one campaign and `commit=30` in the other are not
    comparable, while another CPU model, a client difference, leaves the cell
    judged."""
    first = with_node_facts(campaign("q1", {1: [200] * 3}), **q1)
    second = with_node_facts(campaign("q2", {1: [202] * 3}), **q2)
    [rate, *_] = replication_rows([first, second], ("aa.json", band_doc(0.1)))
    assert (rate.state, rate.reason) == expected


def agent_campaign(
    name: str,
    runs: Runs,
    cpu: dict[str, Any] = STABLE_64,
    raws: bool = True,
    **facts: Any,
) -> CampaignSummary:
    """The campaign `name` of 3 repeats of one 1-rank agent.session steady cell
    on nfs4, each rank's raw `cpu` doc `cpu`, by default 64 CPUs that its
    readings prove held, and its nodes holding the facts of `facts`. The
    campaign carries its records' raw docs only when `raws` is set."""
    found = [
        runs.steady(NFS, 1, 1_000_000, 2_000_000, 6000, 7000, cpu=cpu) for _ in range(3)
    ]
    records = [
        r.model_copy(
            update={
                "node_facts": [f.model_copy(update=facts) for f in r.node_facts or []]
            }
        )
        for r, _ in found
    ]
    docs = {r.run_id: d for r, d in found}
    summary = build_summary(records, raws=docs)
    return CampaignSummary(name, None, records, summary, docs if raws else {}, {}, ())


CPU_8 = proved({**CPU_64, "cpus": 8, "allowed_cpus": 8})
"""The raw `cpu` doc of a rank with 8 CPUs that its readings prove held."""


@pytest.mark.parametrize(
    ("q2", "raws", "expected"),
    [
        pytest.param(
            {},
            True,
            ("no band", "no A/A band for nfs4 /dev/loop0 ops_per_s"),
            id="same-allocation",
        ),
        pytest.param(
            {"cpu": CPU_8},
            True,
            (
                "not comparable",
                "q1 and q2: confounded clients: effective_cpus differs: 64 vs 8",
            ),
            id="other-allocation",
        ),
        pytest.param(
            {"cpu_model": "Epyc"},
            True,
            (
                "not comparable",
                "q1 and q2: confounded clients: "
                + "agent client differs: node_facts.cpu_model",
            ),
            id="other-cpu-model",
        ),
        pytest.param(
            {},
            False,
            (
                "not comparable",
                "q1 and q2: confounded clients: effective_cpus unknown; "
                + ALLOCATION_HINT,
            ),
            id="no-raw-docs",
        ),
    ],
)
def test_agent_campaigns_compare_their_allocations_and_clients(
    q2: dict[str, Any], raws: bool, expected: tuple[str, str]
) -> None:
    """Two campaigns of one agent.session cell compare as the two sides of a
    `baseline_target` criterion with `clients` in `vary` do, each record's CPU
    allocation read from the raw docs that its campaign carries. So campaigns
    on 64 CPUs each are judged, while a second campaign on 8 CPUs or on
    another CPU model, whose rate measures the client's CPUs as much as the
    filesystem, is not comparable, and so are campaigns without raw docs,
    whose allocations are unknown."""
    runs = Runs()
    first = agent_campaign("q1", runs, raws=raws)
    second = agent_campaign("q2", runs, raws=raws, **q2)
    [rate, *_] = replication_rows([first, second], None)
    assert (rate.metric, rate.state, rate.reason) == ("ops_per_s", *expected)


def neighbor_campaign(name: str, nconnect: str, phase: str) -> CampaignSummary:
    """The campaign `name` of 3 repeats of a one-rank data.write victim on node
    0, host-a, beside a one-rank data.write neighbor on node 1, host-b, on the
    victim's target, whose phase is named `phase`. Node 0 mounted the target
    with `nconnect` and node 1 with nconnect=1."""
    doc = plan_doc({**AB_1_1, "vary": []}, repeat=3)
    doc["targets"]["b"] = "/mnt/b"
    job = doc["jobs"][0]
    job["params"]["duration_s"] = 1
    job |= {"ranks": 2, "neighbor": {"ranks": 1, "scenario": "data.write"}}
    plan = QualificationPlan.model_validate(doc)
    p = BASE.phases[0]
    [rank] = p.per_rank
    victim, neighbor = (
        [rank.model_copy(update={"rank": n, "node": n, "target": None})] for n in (0, 1)
    )
    hosts = ["host-a", "host-b"]
    options = {**NFS_OPTIONS, "nconnect": nconnect}
    records = []
    for minute, planned in enumerate(expand(plan)):
        if str(planned.target) != "a":
            continue
        passes = [
            p.model_copy(
                update={
                    "role": role,
                    "pass_": pass_,
                    "per_rank": ranks,
                    "name": phase if role == "neighbor" else p.name,
                    "ops": 1000,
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
        mounts = [nfs_mount(nconnect), nfs_mount("1")]
        ranks_info = {
            "world_size": 2,
            "num_nodes": 2,
            "nodes": hosts,
            "node_hosts": hosts,
        }
        update: dict[str, Any] = {
            "run_id": f"{name}-run-{minute}",
            "ranks": r.ranks.model_copy(update=ranks_info),
            "target": r.target.model_copy(
                update={"fs_type": "nfs4", "mount_options": options}
            ),
            "node_facts": [
                facts.model_copy(update={"node": n, "mounts": [mounts[n]]})
                for n in range(2)
            ],
        }
        records.append(r.model_copy(update=update))
    return CampaignSummary(name, None, records, build_summary(records), {}, {}, ())


@pytest.mark.parametrize("phase", ["nbwrite", BASE.phases[0].name])
def test_neighbor_job_cells_compare_in_the_victims_phase(phase: str) -> None:
    """Two campaigns of a neighbor job whose victim's node mounted the target
    with nconnect=1 in one and nconnect=8 in the other read not comparable in
    every cell, the neighbor's included, also when the neighbor's phase has a
    name of its own, because each cell compares its records in the victim's
    contended phase, as a criterion reads a neighbor job."""
    first = neighbor_campaign("q1", "1", phase)
    second = neighbor_campaign("q2", "8", phase)
    rows = replication_rows([first, second], None)
    assert sorted(
        {(r.role, r.pass_, r.state, r.reason) for r in rows}, key=str
    ) == sorted(
        {
            (
                role,
                pass_,
                "not comparable",
                "q1 and q2: confounded mount options: nconnect",
            )
            for role, pass_ in [
                ("victim", "quiet_pre"),
                ("neighbor", "contended"),
                ("victim", "contended"),
                ("victim", "quiet_post"),
            ]
        },
        key=str,
    )


TEXT = """\
replication
cell                                      phase            metric          q1           q2          ratio  band   pooled       state
data.write ranks=1 ext4:/mnt/fixture      write-100000000  throughput_bps  10.00 GB/s   12.00 GB/s  1.20x  1.30x  10.00 GB/s   replicated
data.write ranks=1 ext4:/mnt/fixture      write-100000000  latency_p50_ns  10.0 ms      10.0 ms     1.00x  -      10.0 ms      no band: no A/A band for ext4 /dev/loop0 latency_p50_ns
data.write ranks=1 ext4:/mnt/fixture      write-100000000  latency_p99_ns  10.0 ms      10.0 ms     1.00x  -      10.0 ms      no band: no A/A band for ext4 /dev/loop0 latency_p99_ns
selftest.sleep ranks=1 ext4:/mnt/fixture  sleep            ops_per_s       200.0 ops/s  -           -      -      200.0 ops/s  missing: only in q1
selftest.sleep ranks=1 ext4:/mnt/fixture  sleep            latency_p50_ns  5.00 ms      -           -      -      5.00 ms      missing: only in q1
selftest.sleep ranks=1 ext4:/mnt/fixture  sleep            latency_p99_ns  5.00 ms      -           -      -      5.00 ms      missing: only in q1
"""


def test_text_table() -> None:
    """The text report's replication table gives each median in its unit, a
    byte rate in GB/s, `-` for a campaign without the cell, and the band as a
    factor."""

    def write(k: int, nbytes: int, start: datetime) -> RunRecord:
        phase = make_phase([(0, SECOND, nbytes, 100)], name="write-100000000")
        return make_record(
            phase,
            run_id=f"data.write-{k:04d}-00000000",
            started_at=start + timedelta(minutes=k),
        )

    later = T0 + timedelta(days=1)
    q1 = [write(k, 10**10, T0) for k in range(3)] + [sleep_record(1, 200, 3)]
    q2 = [write(k, 12 * 10**9, later) for k in range(3)]
    campaigns = [of_records("q1", q1), of_records("q2", q2)]
    noise = ("aa.json", band_doc(math.log(1.3), "throughput_bps"))
    rows = [CampaignRow(**ROW, name=c.name) for c in campaigns]
    summary = build_summary(
        q1, campaigns=rows, replication=replication_rows(campaigns, noise)
    )
    assert render_campaigns(summary).split("\n\n")[1] + "\n" == TEXT
