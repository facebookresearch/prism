# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What `build_summary` derives from the other tables: the acceptance gates, the
classification, the issues register, the numbers of each side of a comparison,
how runs pair, and the percentiles of the long-form metrics table."""

import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
from support.records import (
    GIT_2_39,
    GIT_2_43,
    T0,
    fio_top_bin_doc,
    make_phase,
    make_record,
    with_tools,
)

from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan.evaluate import CriterionResult, PlanVerdict, Verdict, evaluate
from prism_bench.plan.expand import expand
from prism_bench.plan.model import NeighborSpec, QualificationPlan
from prism_bench.record import (
    DirectionRecord,
    ErrorInfo,
    LatencyRecord,
    ModuleIdentity,
    NeighborEffect,
    RunRecord,
    SemanticsCheck,
    SlowOpRecord,
)
from prism_bench.stats import FIO_TOP_BIN_EDGE_NS as EDGE
from prism_bench.summary import CampaignRow, build_summary

SECOND = 10**9


def run(
    minute: int,
    *,
    path: str = "/mnt/a",
    fs_type: str = "ext4",
    scenario: str = "data.write",
    nbytes: int = SECOND,
    durations: Sequence[int] = (SECOND,),
    skew_bound_ns: int = 0,
    error: ErrorInfo | None = None,
    errno_counts: dict[str, int] | None = None,
    semantics: Sequence[SemanticsCheck] = (),
) -> RunRecord:
    """A `scenario` record on `path` with `semantics`, one rank per entry of
    `durations`, each writing `nbytes` in 1,000 ops, started `minute` minutes
    after T0."""
    phase = make_phase(
        [(0, d, nbytes, 1000) for d in durations], skew_bound_ns=skew_bound_ns
    )
    if errno_counts:
        phase = phase.model_copy(update={"errno_counts": errno_counts})
    return make_record(
        phase,
        scenario=scenario,
        path=path,
        fs_type=fs_type,
        started_at=T0 + timedelta(minutes=minute),
        status="ok" if error is None else "failed",
        error=error,
        semantics=semantics,
    )


DISK_FULL = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=3)
NO_FIO = ErrorInfo(
    kind=ErrorKind.MISSING_DEPENDENCY, message="fio not found", rank=None
)


TIMED_OUT = SemanticsCheck(
    property="close_to_open",
    promised=True,
    checked=4,
    violations=0,
    example=None,
    timed_out=1,
)


def checked_runs() -> list[RunRecord]:
    """Two runs on /mnt/a. The first ran under `direct` IO, whose backend saw half
    its bytes, and holds a promised check that timed out. The second saw another
    process on the client, had ops that raised, and has a node sweep sub-phase,
    whose rank rows the rank gate skips."""
    first = make_record(
        make_phase([(0, SECOND, SECOND, 1000)], server_observed_bytes=SECOND // 2),
        path="/mnt/a",
        io_mode="direct",
        semantics=[TIMED_OUT],
    )
    second = run(1, errno_counts={"EIO": 2})
    sweep = make_phase([(0, SECOND, SECOND, 1000)], sweep_nodes=[0])
    return [
        first.model_copy(update={"client_idle": True}),
        second.model_copy(
            update={"client_idle": False, "phases": [*second.phases, sweep]}
        ),
    ]


def swept(minute: int) -> RunRecord:
    """A node sweep of three nodes, one rank each, started `minute` minutes after
    T0: one sub-phase per node and no phase of every rank."""
    start = T0 + timedelta(minutes=minute)
    return make_record(
        make_phase([(0, SECOND, SECOND, 1000)], sweep_nodes=[0]),
        make_phase([(1, SECOND, SECOND, 1000)], first_rank=1, sweep_nodes=[1]),
        make_phase([(2, SECOND, SECOND, 1000)], first_rank=2, sweep_nodes=[2]),
        params={"node_sweep": 1},
        started_at=start,
    )


CRITERION = CriterionResult(
    job="write",
    cell={},
    target="xfs",
    baseline_target=None,
    repeats=1,
    phase="write-1073741824",
    metric="throughput_bps",
    aggregate="median",
    observed=1.0,
    op=">=",
    value=2.0,
    unit="B/s",
    verdict="fail",
    reason=None,
)
MIXED = PlanVerdict(
    verdict="fail",
    results=[
        CRITERION,
        CRITERION.model_copy(
            update={"observed": None, "verdict": "inconclusive", "reason": "no record"}
        ),
    ],
)
"""One failed and one inconclusive criterion."""


Gate = tuple[str, str, str, int, int, str]

RUN_GATES: list[Gate] = [
    (
        "execution",
        "records finished ok",
        "fail",
        3,
        4,
        "1 failed or skipped",
    ),
    ("execution", "records in cells with final findings", "ok", 4, 4, ""),
    ("execution", "records hold no kept defect", "ok", 4, 4, ""),
    ("execution", "plan jobs have an ok record", "n/a", 0, 0, ""),
    ("execution", "ops finished without errors", "ok", 3, 3, ""),
    ("execution", "POSIX checks finished in time", "n/a", 0, 0, ""),
    ("measurement", "timing good", "warn", 2, 3, "1 degraded"),
    ("measurement", "ranks kept pace", "warn", 1, 2, "1 imbalanced"),
    ("measurement", "ranks kept working to the stonewall", "n/a", 0, 0, ""),
    ("measurement", "client idle before each job", "n/a", 0, 0, ""),
    ("measurement", "backend saw every byte", "n/a", 0, 0, ""),
    ("qualification", "at least 3 repeats", "warn", 0, 2, "2 with fewer repeats"),
    ("qualification", "POSIX promises held", "n/a", 0, 0, ""),
    ("qualification", "comparisons differ only in target", "n/a", 0, 0, ""),
    ("qualification", "plan criteria pass", "n/a", 0, 0, ""),
]
CHECK_GATES: list[Gate] = [
    ("execution", "records finished ok", "ok", 2, 2, ""),
    ("execution", "records in cells with final findings", "ok", 2, 2, ""),
    ("execution", "records hold no kept defect", "ok", 2, 2, ""),
    ("execution", "plan jobs have an ok record", "n/a", 0, 0, ""),
    (
        "execution",
        "ops finished without errors",
        "warn",
        2,
        3,
        "1 with ops that raised",
    ),
    ("execution", "POSIX checks finished in time", "warn", 0, 1, "1 timed out"),
    ("measurement", "timing good", "ok", 3, 3, ""),
    ("measurement", "ranks kept pace", "ok", 3, 3, ""),
    ("measurement", "ranks kept working to the stonewall", "n/a", 0, 0, ""),
    (
        "measurement",
        "client idle before each job",
        "warn",
        1,
        2,
        "1 saw another process",
    ),
    ("measurement", "backend saw every byte", "fail", 0, 1, "1 over-reported"),
    ("qualification", "at least 3 repeats", "warn", 0, 1, "1 with fewer repeats"),
    ("qualification", "POSIX promises held", "fail", 0, 1, "1 violated or timed out"),
    ("qualification", "comparisons differ only in target", "n/a", 0, 0, ""),
    ("qualification", "plan criteria pass", "fail", 0, 2, "2 failed or inconclusive"),
]

RANK_GATES: list[Gate] = [
    ("execution", "records finished ok", "ok", 2, 2, ""),
    ("execution", "records in cells with final findings", "ok", 2, 2, ""),
    ("execution", "records hold no kept defect", "ok", 2, 2, ""),
    ("execution", "plan jobs have an ok record", "n/a", 0, 0, ""),
    ("execution", "ops finished without errors", "ok", 2, 2, ""),
    ("execution", "POSIX checks finished in time", "n/a", 0, 0, ""),
    ("measurement", "timing good", "ok", 2, 2, ""),
    ("measurement", "ranks kept pace", "ok", 1, 1, ""),
    (
        "measurement",
        "ranks kept working to the stonewall",
        "warn",
        0,
        1,
        "1 ran out of work",
    ),
    ("measurement", "client idle before each job", "n/a", 0, 0, ""),
    ("measurement", "backend saw every byte", "n/a", 0, 0, ""),
    ("qualification", "at least 3 repeats", "warn", 0, 2, "2 with fewer repeats"),
    ("qualification", "POSIX promises held", "n/a", 0, 0, ""),
    (
        "qualification",
        "comparisons differ only in target",
        "warn",
        0,
        1,
        "1 confounded",
    ),
    ("qualification", "plan criteria pass", "n/a", 0, 0, ""),
]


OUT_GATES: list[Gate] = [
    ("execution", "records finished ok", "ok", 2, 2, ""),
    ("execution", "records in cells with final findings", "ok", 2, 2, ""),
    ("execution", "records hold no kept defect", "ok", 2, 2, ""),
    ("execution", "plan jobs have an ok record", "n/a", 0, 0, ""),
    ("execution", "ops finished without errors", "ok", 2, 2, ""),
    ("execution", "POSIX checks finished in time", "n/a", 0, 0, ""),
    ("measurement", "timing good", "ok", 2, 2, ""),
    ("measurement", "ranks kept pace", "warn", 0, 1, "1 imbalanced"),
    (
        "measurement",
        "ranks kept working to the stonewall",
        "warn",
        0,
        1,
        "1 ran out of work",
    ),
    ("measurement", "client idle before each job", "n/a", 0, 0, ""),
    ("measurement", "backend saw every byte", "n/a", 0, 0, ""),
    ("qualification", "at least 3 repeats", "warn", 0, 2, "2 with fewer repeats"),
    ("qualification", "POSIX promises held", "n/a", 0, 0, ""),
    ("qualification", "comparisons differ only in target", "n/a", 0, 0, ""),
    ("qualification", "plan criteria pass", "n/a", 0, 0, ""),
]


def exhausted() -> RunRecord:
    """A 2-rank run on /mnt/a whose ranks take 1 s and 2 s against a 1.5 s
    stonewall, so 1 of 2 ranks ran out of work."""
    phase = make_phase(
        [(0, SECOND, SECOND, 1000), (0, 2 * SECOND, SECOND, 1000)],
        stonewall_ns=3 * SECOND // 2,
    )
    return make_record(phase, path="/mnt/a")


def balanced() -> RunRecord:
    """A 2-rank run on /mnt/b whose ranks both take 1 s."""
    return make_record(
        make_phase([(0, SECOND, SECOND, 1000)] * 2),
        path="/mnt/b",
        started_at=T0 + timedelta(minutes=1),
    )


def all_out() -> RunRecord:
    """A 3-rank run on /mnt/b whose ranks all ran out of work, after 0.5 s, 1 s,
    and 0.5 s of a 2 s stonewall, with 1,000 ops each."""
    phase = make_phase(
        [(0, d, SECOND, 1000) for d in (SECOND // 2, SECOND, SECOND // 2)],
        stonewall_ns=2 * SECOND,
    )
    return make_record(phase, path="/mnt/b", started_at=T0 + timedelta(minutes=1))


@pytest.mark.parametrize(
    ("records", "verdict", "gates", "classification"),
    [
        pytest.param(
            [
                run(0),
                run(1, skew_bound_ns=20_000_000),
                run(2, error=DISK_FULL).model_copy(update={"client_idle": False}),
                run(3, path="/mnt/b", durations=(SECOND, 2 * SECOND)),
            ],
            None,
            RUN_GATES,
            "incomplete",
            id="runs",
        ),
        pytest.param(
            checked_runs(), MIXED, CHECK_GATES, "qualification fail", id="checks"
        ),
        pytest.param(
            [exhausted(), balanced()], None, RANK_GATES, "first pass", id="ranks"
        ),
        pytest.param(
            [exhausted(), all_out()],
            None,
            OUT_GATES,
            "first pass",
            id="every-rank-out",
        ),
    ],
)
def test_gates(
    records: list[RunRecord],
    verdict: PlanVerdict | None,
    gates: list[Gate],
    classification: str,
) -> None:
    """`runs`: a good repeat, a degraded repeat, and a failed repeat on /mnt/a,
    whose busy client the idle gate skips, as it counts `ok` runs only, and an
    imbalanced 2-rank run on /mnt/b, whose ranks take 1 s and 2 s. The pace gate
    counts only phases with good timing that did fixed work, which the
    `imbalanced` rule tests, so it leaves out the degraded repeat.
    `checks`: `checked_runs` judged with one failed and one
    inconclusive criterion. `ranks`: `exhausted` and `balanced`, which pair
    with the same mounts on one host, but the stonewall ended one and fixed work
    the other, so their one rate comparison is confounded by its stop, and the
    pace gate counts only `balanced`.
    `every-rank-out`: `exhausted` and `all_out`, whose rank counts differ, so
    nothing pairs. `all_out` did fixed work, so its uneven finishes count as
    imbalanced and the stonewall gate leaves it out."""
    summary = build_summary(records, verdict=verdict)
    assert [
        (g.tier, g.gate, g.state, g.passed, g.total, g.detail) for g in summary.gates
    ] == gates
    assert summary.classification == classification


def test_gate_detail_example_is_a_detail_a_gate_prints() -> None:
    """The timing gate of the runs set reads `1 degraded`, which docs/summary.md
    gives as its example of a gate's detail."""
    records = [
        run(0),
        run(1, skew_bound_ns=20_000_000),
        run(2, error=DISK_FULL).model_copy(update={"client_idle": False}),
        run(3, path="/mnt/b", durations=(SECOND, 2 * SECOND)),
    ]
    summary = build_summary(records)
    (gate,) = [g for g in summary.gates if g.gate == "timing good"]
    assert gate.detail == "1 degraded"
    doc = (Path(__file__).parents[2] / "docs" / "summary.md").read_text()
    assert "such as `1 degraded`" in doc


def test_inconclusive_criteria_warn() -> None:
    """Criteria that are only inconclusive leave the criteria gate at `warn`,
    where a failed one makes it `fail`, as `CHECK_GATES` pins."""
    verdict = PlanVerdict(verdict="inconclusive", results=[MIXED.results[1]])
    (gate,) = [
        g
        for g in build_summary([run(0)], verdict=verdict).gates
        if g.gate == "plan criteria pass"
    ]
    assert (gate.state, gate.passed, gate.total, gate.detail) == (
        "warn",
        0,
        1,
        "1 failed or inconclusive",
    )


@pytest.mark.parametrize(
    ("verdict", "campaigns", "expected", "sentence"),
    [
        pytest.param(
            None,
            (("pass", 1), ("fail", 1)),
            ("fail", 1, 2, "campaign", "1 failed or inconclusive on its own plan"),
            "No combined plan verdict: 2 campaigns judged on their own plans, "
            "1 failed, 0 inconclusive, 1 passed",
            id="fail",
        ),
        pytest.param(
            None,
            (("inconclusive", 1), ("pass", 1)),
            ("warn", 1, 2, "campaign", "1 failed or inconclusive on its own plan"),
            "No combined plan verdict: 2 campaigns judged on their own plans, "
            "0 failed, 1 inconclusive, 1 passed",
            id="inconclusive",
        ),
        pytest.param(
            None,
            (("pass", 1), ("pass", 1)),
            ("ok", 2, 2, "campaign", ""),
            "No combined plan verdict: 2 campaigns judged on their own plans, "
            "0 failed, 0 inconclusive, 2 passed",
            id="pass",
        ),
        pytest.param(
            None,
            (("pass", 1), ("fail", 1), ("inconclusive", 0)),
            ("fail", 1, 3, "campaign", "2 failed or inconclusive on its own plan"),
            "No combined plan verdict: 3 campaigns judged on their own plans, "
            "1 failed, 1 inconclusive, 1 passed",
            id="fail-beside-inconclusive",
        ),
        pytest.param(
            MIXED,
            (("pass", 1), ("fail", 1)),
            ("fail", 0, 2, "criterion cell", "2 failed or inconclusive"),
            "The plan fails: 1 failed, 1 inconclusive, 0 passed of 2 criterion cells",
            id="plan-verdict",
        ),
    ],
)
def test_campaign_verdicts_judge_the_criteria_gate_and_sentence_without_a_plan_verdict(
    verdict: PlanVerdict | None,
    campaigns: tuple[tuple[Verdict, int], ...],
    expected: tuple[str, int, int, str, str],
    sentence: str,
) -> None:
    """Without a verdict the criteria gate and the verdict sentence count every campaign
    row, one without a record included, by the verdict of each on its own plan, and a
    failed campaign fails the gate beside an inconclusive one. With a verdict both count
    the criterion cells whatever the campaign rows hold."""
    summary = build_summary(
        [run(0)],
        verdict=verdict,
        campaigns=[
            CampaignRow(
                name=f"q{i}",
                nonce=None,
                records=records,
                attempts=1,
                lost=0,
                not_started=0,
                max_job_minutes=30,
                verdict=outcome,
                anchor_drift=None,
                anchor_state="none",
                outside_window=0,
            )
            for i, (outcome, records) in enumerate(campaigns, 1)
        ],
    )
    (gate,) = [g for g in summary.gates if g.gate == "plan criteria pass"]
    assert (gate.state, gate.passed, gate.total, gate.unit, gate.detail) == expected
    [head] = re.findall(r"<h1>([^<]*)</h1>", render_evidence(summary))
    assert head == sentence


@pytest.mark.parametrize(
    ("records", "verdict", "classification"),
    [
        ([run(0), run(1), run(2)], None, "repeatable"),
        ([run(0), run(1)], None, "first pass"),
        ([run(0), run(1), run(2), run(3, path="/mnt/b")], None, "first pass"),
        ([run(0), run(1), run(2, errno_counts={"EIO": 1})], None, "repeatable"),
        ([run(0), run(1), run(2), run(3, error=DISK_FULL)], None, "incomplete"),
        ([], None, "incomplete"),
        ([run(0)], "fail", "qualification fail"),
        ([swept(0)], None, "first pass"),
        ([swept(0), swept(1), swept(2)], None, "repeatable"),
        ([run(0), run(1), run(2), swept(3)], None, "repeatable"),
    ],
)
def test_classification(
    records: list[RunRecord],
    verdict: Literal["pass", "fail", "inconclusive"] | None,
    classification: str,
) -> None:
    """Three repeats; two; three on /mnt/a and one on /mnt/b, so not every cell
    has three; three with ops that raised, a warning gate; a failed run; no
    records; a plan verdict; one and three node sweeps, which no cell holds,
    judged by the repeats of each sweep sub-phase; and three repeats beside one
    node sweep, judged by the cell alone."""
    judged = None if verdict is None else PlanVerdict(verdict=verdict, results=[])
    assert build_summary(records, verdict=judged).classification == classification


def test_findings() -> None:
    """One record on /mnt/a whose p99.9 is 200 times its p50, whose slower of two
    slow ops raised ESTALE after 250 ms, 250 times the p50 but under 100 times the
    p99, and whose promised check timed out, and one failed record on /mnt/b."""
    stalled = run(0)
    (phase,) = stalled.phases
    latency = LatencyRecord(
        n=1000,
        min_ns=500_000,
        max_ns=250_000_000,
        mean_ns=8e6,
        p50_ns=1_000_000,
        p90_ns=1_200_000,
        p99_ns=3_000_000,
        p999_ns=200_000_000,
        method="exact",
        relative_error=0.0,
    )
    slow = SlowOpRecord(
        rank=0,
        op_index=7,
        latency_ns=250_000_000,
        started_at=T0,
        path="f0003",
        errno="ESTALE",
    )
    faster = slow.model_copy(
        update={
            "op_index": 3,
            "latency_ns": 120_000_000,
            "path": "f0001",
            "errno": None,
        }
    )
    phase = phase.model_copy(
        update={
            "latency": latency,
            "slow_ops": [faster, slow],
            "errno_counts": {"ESTALE": 1},
        }
    )
    records = [
        stalled.model_copy(update={"phases": [phase], "semantics": [TIMED_OUT]}),
        run(1, path="/mnt/b", error=DISK_FULL),
    ]
    found = build_summary(records).findings
    workload = "data.write ranks=1 write-1073741824"
    assert [(f.severity, f.kind, f.title, f.detail, f.scopes) for f in found] == [
        (
            "critical",
            "run failed",
            "1 record failed on ext4:/mnt/b",
            (
                "data.write ranks=1 data.write-20261001T120100Z-00000000: io_error "
                "on rank 3, disk full"
            ),
            ["data.write ranks=1 data.write-20261001T120100Z-00000000"],
        ),
        (
            "critical",
            "promise inconclusive",
            "1 promised property timed out with no violation on ext4:/mnt/a",
            (
                "data.write close_to_open at 1r·1n: 1 of 4 checks timed out; the "
                "property was not observed to break"
            ),
            ["data.write close_to_open"],
        ),
        (
            "warning",
            "op errors",
            "1 phase had ops that raised on ext4:/mnt/a",
            f"{workload} repeat 0: ESTALE 1",
            [f"{workload} repeat 0"],
        ),
        (
            "warning",
            "tail stall",
            "1 workload had p99.9 at least 100x p50 on ext4:/mnt/a",
            f"{workload}: p99.9 200 ms against p50 1.00 ms, 200x",
            [workload],
        ),
        (
            "warning",
            "slow op",
            "1 phase had an op at least 100x p50 on ext4:/mnt/a",
            (
                f"{workload} repeat 0: 250 ms on rank 0 on f0003, raised ESTALE, "
                "250x the p50 of 1.00 ms"
            ),
            [f"{workload} repeat 0"],
        ),
        (
            "info",
            "few repeats",
            "1 workload ran fewer than 3 times on ext4:/mnt/a",
            f"{workload}: 1 repeat",
            [workload],
        ),
    ]

    doc = fio_top_bin_doc(version=9)
    phase_doc = doc["phases"][0]
    for latency_doc in (
        phase_doc["latency"],
        phase_doc["directions"]["read"]["latency"],
    ):
        latency_doc.update(
            p50_ns=1_024_000,
            p90_ns=2_048_000,
            p99_ns=8_192_000,
            p999_ns=EDGE,
            open_from_ns=EDGE,
        )
    found = build_summary([RunRecord.model_validate(doc)]).findings
    [stall] = [f for f in found if f.kind == "tail stall"]
    assert stall.detail == (
        "fio.job ranks=1 read-and-write-80: p99.9 at least 17.0 s against p50 "
        "1.02 ms, at least 16,646x"
    )


def test_comparison_gives_each_side_and_no_verdict() -> None:
    """Three repeats of the baseline /mnt/a at 1, 1.1, and 1.2 GB/s against two of
    /mnt/b at 2 and 2.5 GB/s, every op taking 1 ms. Each row gives each side's
    lower median, min, max, and repeats, and the ratio of the medians, and
    `summary.json` holds no verdict field."""
    sides = [("/mnt/a", 1.0), ("/mnt/a", 1.1), ("/mnt/a", 1.2)]
    sides += [("/mnt/b", 2.0), ("/mnt/b", 2.5)]
    records = [
        run(minute, path=path, nbytes=round(gbps * SECOND))
        for minute, (path, gbps) in enumerate(sides)
    ]
    summary = build_summary(records)
    sided = [
        (
            r.metric,
            (r.baseline_median, r.baseline_min, r.baseline_max, r.baseline_repeats),
            (r.target_median, r.target_min, r.target_max, r.target_repeats),
            r.ratio,
        )
        for r in summary.comparisons
    ]
    ms = (1e6, 1e6, 1e6)
    assert sided == [
        ("throughput_bps", (1.1e9, 1e9, 1.2e9, 3), (2e9, 2e9, 2.5e9, 2), 2 / 1.1),
        ("latency_p50_ns", (*ms, 3), (*ms, 2), 1.0),
        ("latency_p90_ns", (*ms, 3), (*ms, 2), 1.0),
        ("latency_p99_ns", (*ms, 3), (*ms, 2), 1.0),
    ]
    doc = summary.model_dump(mode="json", by_alias=True)
    assert (doc["schema"], sorted(doc["comparisons"][0])) == (
        "prism.summary/v5",
        [
            "baseline",
            "baseline_cell",
            "baseline_max",
            "baseline_median",
            "baseline_min",
            "baseline_reasons",
            "baseline_repeats",
            "cell_label",
            "confounds",
            "interleaved",
            "metric",
            "phase",
            "rate_metric",
            "ratio",
            "target",
            "target_cell",
            "target_max",
            "target_median",
            "target_min",
            "target_reasons",
            "target_repeats",
        ],
    )


def test_one_name_per_target_within_a_run() -> None:
    """Two systems' targets, /mnt/a in run `a` and /mnt/b in run `b`, may share the
    name `shared`, which pairs them across the runs. Without runs, one name for two
    targets is an error."""
    a, b = run(0), run(1, path="/mnt/b", nbytes=2 * SECOND)
    labels = {"ext4:/mnt/a": "shared", "ext4:/mnt/b": "shared"}
    summary = build_summary([a, b], labels=labels, runs={a.run_id: "a", b.run_id: "b"})
    assert next((r.baseline, r.target, r.ratio) for r in summary.comparisons) == (
        "a",
        "b",
        2.0,
    )
    with pytest.raises(UsageError, match="more than one target the name shared"):
        build_summary([a, b], labels=labels)


@pytest.mark.parametrize(
    ("scenario", "op_bytes", "metric"),
    [
        ("fio.job", 4096, "ops_per_s"),
        ("fio.job", 65535, "ops_per_s"),
        ("fio.job", 65536, "throughput_bps"),
        ("data.read", 4096, "ops_per_s"),
        ("data.write", 2**20, "throughput_bps"),
        ("checkpoint.torch_save", 4096, "throughput_bps"),
        ("metadata.create", 2**20, "ops_per_s"),
    ],
)
def test_rate_that_judges_a_cell(scenario: str, op_bytes: int, metric: str) -> None:
    """A data or fio phase whose mean op moves under 64 KiB is judged by its op
    rate, as a 4 KiB fio IOPS section is, and comparisons lead with that rate. A
    checkpoint is always judged by bytes and a metadata phase by ops."""
    records = [
        make_record(
            make_phase([(0, SECOND, op_bytes * 1000 * gbps, 1000 * gbps)]),
            scenario=scenario,
            path=path,
            started_at=T0 + timedelta(minutes=gbps),
        )
        for gbps, path in [(1, "/mnt/a"), (2, "/mnt/b")]
    ]
    summary = build_summary(records)
    assert [c.rate_metric for c in summary.cells] == [metric, metric]
    assert summary.comparisons[0].metric == metric


def test_runs_pair_one_target_across_runs() -> None:
    """Run `new` ran first, on /mnt/a alone, at twice the rate and with nconnect=8.
    Run `base` ran /mnt/a and /mnt/b. Each label gains its run, `base` stays the
    baseline as the first run given, /mnt/a pairs across the runs with nconnect
    among its confounds, and /mnt/b, in one run only, pairs with nothing."""
    new = run(0, nbytes=2 * SECOND)
    mount = new.target.model_copy(update={"mount_options": {"rw": "", "nconnect": "8"}})
    new = new.model_copy(update={"target": mount})
    a, b = run(1), run(2, path="/mnt/b")
    summary = build_summary(
        [new, a, b], runs={a.run_id: "base", b.run_id: "base", new.run_id: "new"}
    )
    assert summary.run_names == ["base", "new"]
    assert [(r.run_name, r.target_label) for r in summary.runs] == [
        ("new", "new ext4:/mnt/a"),
        ("base", "base ext4:/mnt/a"),
        ("base", "base ext4:/mnt/b"),
    ]
    rows = summary.comparisons
    assert {(r.baseline, r.target) for r in rows} == {
        ("base ext4:/mnt/a", "new ext4:/mnt/a")
    }
    assert (rows[0].metric, rows[0].ratio, rows[0].confounds) == (
        "throughput_bps",
        2.0,
        ["nconnect"],
    )


def test_runs_select_within_each_run() -> None:
    """One plan job on one mount point in run `a`, then in run `b` at twice the
    rate: each run keeps its own record, and the two pair."""
    a = run(0).model_copy(update={"job_id": "j1"})
    b = run(1, nbytes=2 * SECOND).model_copy(update={"job_id": "j1"})
    summary = build_summary([a, b], runs={a.run_id: "a", b.run_id: "b"})
    assert [r.selected for r in summary.runs] == [True, True]
    assert [
        (r.baseline, r.target, r.ratio)
        for r in summary.comparisons
        if r.metric == "throughput_bps"
    ] == [("a", "b", 2.0)]


def test_timing_rejected() -> None:
    """Degraded timing on both repeats of /mnt/b, a 20 ms skew bound on a 1 s
    phase, gives every metric's row that reason on the target side alone."""
    records = [run(0), run(1)]
    records += [run(m, path="/mnt/b", skew_bound_ns=20_000_000) for m in (2, 3)]
    rows = build_summary(records).comparisons
    assert [(r.metric, r.baseline_reasons, r.target_reasons) for r in rows] == [
        ("throughput_bps", [], ["degraded timing"]),
        ("latency_p50_ns", [], ["degraded timing"]),
        ("latency_p90_ns", [], ["degraded timing"]),
        ("latency_p99_ns", [], ["degraded timing"]),
    ]


def test_worst_item_first() -> None:
    """Two imbalanced 2-rank runs on /mnt/a, whose slow rank takes 1.5 s and then
    3 s, and two records of job `j`, the earlier one superseded. A finding's
    scopes list its worst item first, and its detail is that item."""
    records = [
        run(0, durations=(SECOND, 3 * SECOND // 2)),
        run(1, durations=(SECOND, 3 * SECOND)),
        run(2).model_copy(update={"job_id": "j"}),
        run(3).model_copy(update={"job_id": "j"}),
    ]
    found = build_summary(records).findings
    two, one = (
        "data.write ranks=2 write-1073741824",
        "data.write ranks=1 write-1073741824",
    )
    superseded = "data.write-20261001T120200Z-00000000"
    assert [(f.title, f.detail, f.scopes) for f in found] == [
        (
            "2 phases ran imbalanced on ext4:/mnt/a",
            (
                f"{two} repeat 1: the slowest rank took 3.00x the median rank, "
                "concurrency_ratio 0.33"
            ),
            [f"{two} repeat 1", f"{two} repeat 0"],
        ),
        (
            "2 workloads ran fewer than 3 times on ext4:/mnt/a",
            f"{one}: 1 repeat",
            [one, two],
        ),
        (
            "1 record replaced by a later record of the same job on ext4:/mnt/a",
            f"{superseded}: job j counts a later record",
            [f"data.write ranks=1 {superseded}"],
        ),
    ]


def test_imbalance_reads_durations_when_every_rank_ran_out() -> None:
    """On /mnt/b, `all_out` and a fixed-work repeat whose ranks take 1 s, 1 s, and
    1.5 s. Every rank of `all_out` ran out of work, so as fixed work its ranks
    load by duration and its `straggler_ratio` is their largest load, 2.0, where
    its equal op counts read 1.0. The `imbalanced` finding names it worst, at its
    slow rank's 2x."""
    fixed = run(2, path="/mnt/b", durations=(SECOND, SECOND, 3 * SECOND // 2))
    summary = build_summary([all_out(), fixed])
    (found,) = [f for f in summary.findings if f.kind == "imbalanced"]
    three = "data.write ranks=3 write-1073741824"
    assert (
        [p.straggler_ratio for p in summary.phases],
        [r.load_ratio for r in summary.ranks],
        found.detail,
        found.scopes,
    ) == (
        [2.0, 1.5],
        [1.0, 2.0, 1.0, 1.0, 1.0, 1.5],
        (
            f"{three} repeat 0: the slowest rank took 2.00x the median rank, "
            "concurrency_ratio 0.50"
        ),
        [f"{three} repeat 0", f"{three} repeat 1"],
    )


def test_imbalanced_finding_leads_with_a_rank_that_did_no_op() -> None:
    """One record holds phase A, whose rank 0 did 2 ops in 7.5 ms and rank 1 0 ops
    over 1.49 s, and phase B, whose ranks took 1.0 s and 1.42 s. A's idle rank keeps load 1.0,
    below B's 1.42, but A's ranks overlapped for 0.5 percent of its wall, so the
    finding names A first and says a rank did no op."""
    a = make_phase([(0, 7_500_000, 8192, 2), (0, 1_490_000_000, 0, 0)], name="a")
    b = make_phase([(0, SECOND, SECOND, 1000), (0, 1_420_000_000, SECOND, 1000)])
    summary = build_summary([make_record(a, b)])
    (found,) = [f for f in summary.findings if f.kind == "imbalanced"]
    assert (found.detail, found.scopes) == (
        "data.write ranks=2 a repeat 0: 1 of 2 ranks did no op, concurrency_ratio 0.01",
        [
            "data.write ranks=2 a repeat 0",
            "data.write ranks=2 write-1073741824 repeat 0",
        ],
    )


def test_imbalanced_finding_reads_durations_of_a_phase_that_ran_out() -> None:
    """On /mnt/b, `out` is a 3-rank stonewall phase whose ranks all ran out before
    the 2 s stonewall, after 1.0, 1.0, and 0.8 s with 1,000, 1,000, and 400 ops.
    As fixed work, its `straggler_ratio` is the duration ratio 1.0, where the ops
    ratio would read 2.5, and its `concurrency_ratio` is 0.80. A fixed-work phase
    of 1 s and 2 s ranks has 0.50 for both, so its ranks finished further apart
    and it comes first."""
    out = make_phase(
        [
            (0, SECOND, SECOND, 1000),
            (0, SECOND, SECOND, 1000),
            (0, 800_000_000, SECOND, 400),
        ],
        stonewall_ns=2 * SECOND,
    )
    records = [
        make_record(out, path="/mnt/b"),
        run(1, path="/mnt/b", durations=(SECOND, 2 * SECOND)),
    ]
    summary = build_summary(records)
    (found,) = [f for f in summary.findings if f.kind == "imbalanced"]
    assert [(p.straggler_ratio, p.concurrency_ratio) for p in summary.phases] == [
        (1.0, 0.8),
        (2.0, 0.5),
    ]
    assert found.scopes == [
        "data.write ranks=2 write-1073741824 repeat 0",
        "data.write ranks=3 write-1073741824 repeat 0",
    ]


def test_worst_first_and_tail_bounds() -> None:
    """On /mnt/a, repeats with a 20 ms and a 30 ms skew bound, then with 1 and 5
    ops that raised. On /mnt/b, two direct-IO phases whose backend saw a half and
    a quarter of their bytes. Each finding lists its worst item first. On /mnt/c,
    a p99.9 and a slowest op of exactly 100 times the 1 ms p50 meet the `at least
    100x` bound of `tail stall` and `slow op`."""
    a = [
        run(0, skew_bound_ns=20_000_000),
        run(1, skew_bound_ns=30_000_000),
        run(2, errno_counts={"EIO": 1}),
        run(3, errno_counts={"EIO": 5}),
    ]
    b = [
        make_record(
            make_phase([(0, SECOND, SECOND, 1000)], server_observed_bytes=seen),
            path="/mnt/b",
            io_mode="direct",
            started_at=T0 + timedelta(minutes=minute),
        )
        for minute, seen in [(4, SECOND // 2), (5, SECOND // 4)]
    ]
    c = run(6, path="/mnt/c")
    (phase,) = c.phases
    latency = phase.latency.model_copy(update={"p50_ns": 10**6, "p999_ns": 10**8})
    slow = SlowOpRecord(
        rank=0, op_index=1, latency_ns=10**8, started_at=T0, path=None, errno=None
    )
    phase = phase.model_copy(update={"latency": latency, "slow_ops": [slow]})
    c = c.model_copy(update={"phases": [phase]})
    kinds = {"degraded timing", "op errors", "backend over-report", "tail stall"}
    kinds.add("slow op")
    found = build_summary([*a, *b, c]).findings
    assert [
        (f.kind, f.target, f.detail, f.scopes) for f in found if f.kind in kinds
    ] == [
        (
            "backend over-report",
            "ext4:/mnt/b",
            (
                f"{WRITE} repeat 1: 1,000,000,000 bytes counted, 250,000,000 seen by "
                "the backend"
            ),
            [f"{WRITE} repeat 1", f"{WRITE} repeat 0"],
        ),
        (
            "degraded timing",
            "ext4:/mnt/a",
            f"{WRITE} repeat 1: skew bound 3.00% of the wall",
            [f"{WRITE} repeat 1", f"{WRITE} repeat 0"],
        ),
        (
            "op errors",
            "ext4:/mnt/a",
            f"{WRITE} repeat 3: EIO 5",
            [f"{WRITE} repeat 3", f"{WRITE} repeat 2"],
        ),
        (
            "tail stall",
            "ext4:/mnt/c",
            f"{WRITE}: p99.9 100 ms against p50 1.00 ms, 100x",
            [WRITE],
        ),
        (
            "slow op",
            "ext4:/mnt/c",
            f"{WRITE} repeat 0: 100 ms on rank 0, 100x the p50 of 1.00 ms",
            [f"{WRITE} repeat 0"],
        ),
    ]


@pytest.mark.parametrize(
    ("scenario", "metric"),
    [
        ("data.write", "throughput_bps"),
        ("fio.job", "throughput_bps"),
        ("checkpoint.torch_save", "throughput_bps"),
        ("metadata.create", "ops_per_s"),
        ("coord.lock", "ops_per_s"),
    ],
)
def test_rate_metric(scenario: str, metric: str) -> None:
    """A comparison leads with the rate of its scenario, though every scenario
    here writes 1 GB in its phase."""
    records = [run(0, scenario=scenario), run(1, path="/mnt/b", scenario=scenario)]
    assert build_summary(records).comparisons[0].metric == metric


def fs_plan(vary: list[str], *more: tuple[str, list[str]]) -> QualificationPlan:
    """An ext4 on /mnt/a against xfs on /mnt/b plan of one data.write job with
    one `baseline_target` criterion on `throughput_bps` under `vary`, and one more
    per metric and `vary` of `more`."""
    criteria = [("throughput_bps", vary), *more]
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "ext4-vs-xfs",
            "intent": "Is xfs faster than ext4?",
            "targets": {"ext4": "/mnt/a", "xfs": "/mnt/b"},
            "defaults": {"repeat": 1, "ranks": 1},
            "jobs": [
                {
                    "name": "write",
                    "scenario": "data.write",
                    "target": "xfs",
                    "params": {"files_per_rank": 1, "file_size": "1GiB"},
                }
            ],
            "criteria": [
                {
                    "job": "write",
                    "phase": "write-1073741824",
                    "metric": metric,
                    "op": "<=" if metric.startswith("latency") else ">=",
                    "value": 1,
                    "unit": "ratio",
                    "aggregate": "median",
                    "baseline_target": "ext4",
                    "vary": keys,
                }
                for metric, keys in criteria
            ],
        }
    )


def planned(records: list[RunRecord], plan: QualificationPlan) -> list[RunRecord]:
    """`records` with the job_id and params of the JobSpec of `plan` on their path."""
    specs = {p.spec.target: p.spec for p in expand(plan, require_paths=False)}
    return [
        r.model_copy(
            update={
                "job_id": specs[r.target.path].job_id,
                "params": specs[r.target.path].params,
            }
        )
        for r in records
    ]


@pytest.mark.parametrize(
    ("more", "metrics"),
    [
        ((), ["throughput_bps", "latency_p50_ns", "latency_p90_ns", "latency_p99_ns"]),
        (
            (("latency.max_ns", ["fs_type"]),),
            [
                "throughput_bps",
                "latency_p50_ns",
                "latency_p90_ns",
                "latency_p99_ns",
                "latency_max_ns",
            ],
        ),
    ],
    ids=["no-max-criterion", "max-criterion"],
)
def test_criterion_on_max_adds_a_comparison_row(
    more: tuple[tuple[str, list[str]], ...], metrics: list[str]
) -> None:
    """`cells` holds `latency_max_ns`, so a plan criterion on `latency.max_ns`
    compares it in a row of its own, and a plan without one does not."""
    plan = fs_plan(["fs_type"], *more)
    records = planned([run(0), run(1, path="/mnt/b", fs_type="xfs")], plan)
    summary = build_summary(records, plan=plan)
    assert [r.metric for r in summary.comparisons] == metrics


@pytest.mark.parametrize(
    ("records", "plan", "rows", "classification", "kinds"),
    [
        pytest.param(
            planned([run(1, path="/mnt/b", fs_type="xfs")], fs_plan(["fs_type"])),
            fs_plan(["fs_type"]),
            {"plan jobs have an ok record": ("fail", 1, 2, "1 with no ok record")},
            "incomplete",
            ["job missing", "few repeats"],
            id="missing-job",
        ),
        pytest.param(
            [run(0), run(1), run(2)],
            None,
            {"at least 3 repeats": ("ok", 1, 1, "")},
            "repeatable",
            [],
            id="three-repeats",
        ),
        pytest.param(
            [
                make_record(
                    make_phase([(0, SECOND, SECOND, 1000)]),
                    semantics=[TIMED_OUT.model_copy(update={"promised": False})],
                )
            ],
            None,
            {
                "POSIX checks finished in time": ("warn", 0, 1, "1 timed out"),
                "POSIX promises held": ("n/a", 0, 0, ""),
            },
            "first pass",
            ["few repeats"],
            id="unpromised-timeout",
        ),
    ],
)
def test_gate_edges(
    records: list[RunRecord],
    plan: QualificationPlan | None,
    rows: dict[str, tuple[str, int, int, str]],
    classification: str,
    kinds: list[str],
) -> None:
    """The plan's ext4 baseline job has no record, so 1 of 2 plan jobs has one,
    which fails an execution gate. Three repeats meet the 3-repeat bound of the
    gate and of `few repeats`. An unpromised check that timed out counts for the
    timeout gate but not for the promises gate, and is no finding."""
    summary = build_summary(records, plan=plan)
    assert {
        g.gate: (g.state, g.passed, g.total, g.detail)
        for g in summary.gates
        if g.gate in rows
    } == rows
    assert summary.classification == classification
    assert [f.kind for f in summary.findings] == kinds


HELD = SemanticsCheck(
    property="atomic_replace", promised=True, checked=10, violations=0, example=None
)
VIOLATED = HELD.model_copy(update={"violations": 2})
REPLACE = "coord.replace"


@pytest.mark.parametrize(
    ("records", "gate"),
    [
        pytest.param(
            [
                run(0, scenario=REPLACE, semantics=[HELD]),
                run(1, scenario=REPLACE, error=DISK_FULL, semantics=[HELD]),
                run(2, scenario=REPLACE, error=DISK_FULL, semantics=[VIOLATED]),
                run(3, scenario=REPLACE, error=NO_FIO, semantics=[HELD]).model_copy(
                    update={"status": "skipped"}
                ),
            ],
            ("fail", 1, 2, "1 violated or timed out"),
            id="mixed",
        ),
        pytest.param(
            [run(0, scenario=REPLACE, semantics=[HELD])], ("ok", 1, 1, ""), id="ok"
        ),
        pytest.param(
            [run(0, scenario=REPLACE, error=DISK_FULL, semantics=[HELD])],
            ("n/a", 0, 0, ""),
            id="failed",
        ),
        pytest.param(
            [run(0, scenario=REPLACE, error=DISK_FULL, semantics=[TIMED_OUT])],
            ("fail", 0, 1, "1 violated or timed out"),
            id="failed-timeout",
        ),
        pytest.param(
            [
                run(
                    0,
                    scenario=REPLACE,
                    semantics=[HELD.model_copy(update={"checked": 0})],
                )
            ],
            ("n/a", 0, 0, ""),
            id="not-checked",
        ),
    ],
)
def test_failed_record_checks_never_count_as_held(
    records: list[RunRecord], gate: tuple[str, int, int, str]
) -> None:
    """The `POSIX promises held` gate counts the held checks of `ok` records only,
    and a violated or timed-out check of any record. `mixed` holds a held check
    of an `ok`, a failed, and a skipped run, and a violated check of a failed
    run, so 1 of 2 counted checks held."""
    (row,) = [
        g for g in build_summary(records).gates if g.gate == "POSIX promises held"
    ]
    assert (row.state, row.passed, row.total, row.detail) == gate


@pytest.mark.parametrize(
    ("vary", "client", "options", "confounds", "state", "details"),
    [
        (None, {}, {}, ["fs_type"], "ok", []),
        (None, {}, {"noatime": ""}, ["fs_type", "noatime"], "ok", []),
        (None, {"nodes": ["h9"]}, {}, ["fs_type", "ranks.nodes"], "ok", []),
        (
            None,
            {"platform": "Linux-6.1-x86_64"},
            {},
            ["fs_type", "tool.platform"],
            "warn",
            ["data.write ranks=1 write-1073741824: differ in tool.platform"],
        ),
        (
            ["noatime"],
            {},
            {},
            ["fs_type", "vary unchanged: noatime"],
            "warn",
            ["data.write ranks=1 write-1073741824: differ in vary unchanged: noatime"],
        ),
        (["fs_type"], {}, {"noatime": ""}, ["noatime"], "ok", []),
    ],
)
def test_comparison_across_fs_types(
    vary: list[str] | None,
    client: dict[str, object],
    options: dict[str, str],
    confounds: list[str],
    state: str,
    details: list[str],
) -> None:
    """ext4 against xfs, with the `client` hosts or platform and the extra mount
    `options`, under a plan criterion with `vary` when given. With or without a
    plan, `fs_type`, the mount options, and another host at the same node count
    are part of the target, while another platform or a `vary` key that did not
    change still count, though the criterion's row lists what its `vary` does
    not cover. The gate counts the one rate comparison, not the two latency
    rows."""
    base, other = run(0), run(1, path="/mnt/b", fs_type="xfs")
    hosts = client.get("nodes", other.ranks.nodes)
    ranks = other.ranks.model_copy(update={"nodes": hosts, "node_hosts": hosts})
    tool = other.tool.model_copy(
        update={"platform": client.get("platform", other.tool.platform)}
    )
    target = other.target.model_copy(
        update={"mount_options": {**other.target.mount_options, **options}}
    )
    update = {"ranks": ranks, "tool": tool, "target": target}
    records = [base, other.model_copy(update=update)]
    plan = None if vary is None else fs_plan(vary)
    if plan is not None:
        records = planned(records, plan)
    summary = build_summary(records, plan=plan)
    (gate,) = [
        g for g in summary.gates if g.gate == "comparisons differ only in target"
    ]
    assert (gate.state, gate.passed, gate.total) == (state, int(state == "ok"), 1)
    assert summary.comparisons[0].confounds == confounds
    found = [f.detail for f in summary.findings if f.kind == "confounded comparison"]
    assert found == details


@pytest.mark.parametrize(
    ("fs_types", "confounds", "details"),
    [
        (("ext4", "xfs"), ["fs_type"], []),
        (
            ("nfs", "nfs4"),
            ["fs_type", "node_facts.modules.nfs"],
            ["data.write ranks=1 write-1073741824: differ in node_facts.modules.nfs"],
        ),
    ],
    ids=["unrelated", "nfs-client"],
)
def test_comparison_across_fs_types_reads_the_shared_clients_modules(
    fs_types: tuple[str, str], confounds: list[str], details: list[str]
) -> None:
    """Two targets on `fs_types` on nodes that show other versions of the `nfs`
    module: ext4 against xfs uses no NFS module, so `fs_type` stays the one
    confound, while nfs against nfs4 share the NFS client, so its modules stay a
    confound beside `fs_type`, as other client keys do."""
    records = []
    for r, version in (
        (run(0, fs_type=fs_types[0]), "1.2.0"),
        (run(1, path="/mnt/b", fs_type=fs_types[1]), "1.2.1"),
    ):
        nfs = {"nfs": ModuleIdentity(version=version, srcversion=None)}
        facts = [f.model_copy(update={"modules": nfs}) for f in r.node_facts or []]
        records.append(r.model_copy(update={"node_facts": facts}))
    summary = build_summary(records)
    assert summary.comparisons[0].confounds == confounds
    found = [f.detail for f in summary.findings if f.kind == "confounded comparison"]
    assert found == details


def test_comparison_across_fs_types_keeps_the_toolchain() -> None:
    """ext4 against xfs on nodes that ran two git binaries: the mount options
    are accepted with `fs_type`, but the toolchain stays a confound, as client
    keys do."""
    records = [
        with_tools(run(0), [GIT_2_43]),
        with_tools(run(1, path="/mnt/b", fs_type="xfs"), [GIT_2_39]),
    ]
    summary = build_summary(records)
    differs = "tools_digest differs: 8a6d22231f153cfc vs 5e6d2d8042d22b50"
    assert summary.comparisons[0].confounds == ["fs_type", differs]
    found = [f.detail for f in summary.findings if f.kind == "confounded comparison"]
    assert found == [f"data.write ranks=1 write-1073741824: differ in {differs}"]


@pytest.mark.parametrize(
    ("vary", "more", "rows", "gate", "found"),
    [
        (
            ["clients"],
            ("latency.p99_ns", []),
            [[], ["tool.platform"], ["tool.platform"], ["tool.platform"]],
            ("ok", 1, 1),
            [],
        ),
        (
            [],
            ("throughput_bps_lower", []),
            [["tool.platform"]] * 5,
            ("warn", 0, 1),
            [
                (
                    1,
                    "1 comparison confounded on xfs against ext4",
                    ["data.write ranks=1 write-1073741824"],
                )
            ],
        ),
    ],
    ids=["latency-rows-only", "two-rate-rows"],
)
def test_confounded_register_counts_rate_rows(
    vary: list[str],
    more: tuple[str, list[str]],
    rows: list[list[str]],
    gate: tuple[str, int, int],
    found: list[tuple[int, str, list[str]]],
) -> None:
    """The plan targets `ext4` and `xfs`, both ext4 here, the second on another
    platform, under a `throughput_bps` criterion with `vary` and the criterion
    `more`. The gate and the register count only the row of the cell's
    `rate_metric`, so confounded latency rows add nothing, and the row of a
    criterion on another rate adds no count and no item."""
    plan = fs_plan(vary, more)
    other = run(1, path="/mnt/b")
    tool = other.tool.model_copy(update={"platform": "Linux-6.1-x86_64"})
    records = planned([run(0), other.model_copy(update={"tool": tool})], plan)
    summary = build_summary(records, plan=plan)
    assert [r.confounds for r in summary.comparisons] == rows
    (row,) = [g for g in summary.gates if g.gate == "comparisons differ only in target"]
    assert (row.state, row.passed, row.total) == gate
    assert [
        (f.count, f.title, f.scopes)
        for f in summary.findings
        if f.kind == "confounded comparison"
    ] == found


CONFOUNDED = (
    "The compared cells also differ in these client facts or run conditions, so "
    "the result includes their effect. Mount options, and other hosts at the same "
    "node count, are part of the target."
)


@pytest.mark.parametrize(
    ("vary", "consequence"),
    [
        (None, CONFOUNDED),
        (
            ["noatime"],
            f"{CONFOUNDED} Vary unchanged names a planned change that did not happen.",
        ),
    ],
    ids=["no-plan", "plan"],
)
def test_confounded_consequence_names_vary_only_with_a_plan(
    vary: list[str] | None, consequence: str
) -> None:
    """ext4 against xfs on another platform confounds the pair with or without a
    plan. Only a plan's `vary` gives a `vary unchanged` confound, so the finding's
    consequence says what one means only when `prism report --plan` gives the
    summary a plan verdict."""
    other = run(1, path="/mnt/b", fs_type="xfs")
    tool = other.tool.model_copy(update={"platform": "Linux-6.1-x86_64"})
    records = [run(0), other.model_copy(update={"tool": tool})]
    if vary is None:
        summary = build_summary(records)
    else:
        plan = fs_plan(vary)
        records = planned(records, plan)
        summary = build_summary(records, plan, evaluate(plan, records))
    assert [
        f.consequence for f in summary.findings if f.kind == "confounded comparison"
    ] == [consequence]


NO_FIO = ErrorInfo(
    kind=ErrorKind.MISSING_DEPENDENCY, message="fio not found", rank=None
)
WRITE = "data.write ranks=1 write-1073741824"
TWO = "data.write ranks=2 write-1073741824"
VICTIM = f"{TWO} victim contended"
UNCOVERED = NeighborEffect(
    covered=False,
    slowdown_p99=1.0,
    throughput_retained=1.0,
    neighbor_bps=1e9,
    baseline_drift=0.0,
    qos_cap_ratio=None,
)
"""A neighbor that did not cover the victim's window."""
Finding = tuple[str, str, str, str, list[str]]


@pytest.mark.parametrize(
    ("records", "plan", "verdict", "found"),
    [
        pytest.param(
            [run(0, error=NO_FIO).model_copy(update={"status": "skipped"})],
            None,
            None,
            [
                (
                    "warning",
                    "run skipped",
                    "1 record skipped on ext4:/mnt/a",
                    (
                        "data.write ranks=1 data.write-20261001T120000Z-00000000: "
                        "missing_dependency, fio not found"
                    ),
                    ["data.write ranks=1 data.write-20261001T120000Z-00000000"],
                )
            ],
            id="skipped",
        ),
        pytest.param(
            planned([run(1, path="/mnt/b", fs_type="xfs")], fs_plan(["fs_type"])),
            fs_plan(["fs_type"]),
            None,
            [
                (
                    "critical",
                    "job missing",
                    "1 plan job with no ok record",
                    "job write repeat 0, job_id 13818b9c9a9c",
                    ["13818b9c9a9c"],
                )
            ],
            id="missing-job",
        ),
        pytest.param(
            planned(
                [run(1, path="/mnt/b", fs_type="xfs"), run(2)], fs_plan(["fs_type"])
            ),
            fs_plan(["fs_type"]),
            MIXED,
            [
                (
                    "critical",
                    "criterion failed",
                    "1 plan criterion failed",
                    (
                        "data.write write-1073741824 throughput_bps: median of 1 "
                        "repeat, 1.00 B/s against >= 2.00 B/s"
                    ),
                    ["data.write write write-1073741824 throughput_bps"],
                ),
                (
                    "warning",
                    "criterion inconclusive",
                    "1 plan criterion inconclusive",
                    (
                        "data.write write-1073741824 throughput_bps: median of 1 "
                        "repeat, unknown against >= 2.00 B/s, no record"
                    ),
                    ["data.write write write-1073741824 throughput_bps"],
                ),
            ],
            id="criteria",
        ),
        pytest.param(
            [],
            fs_plan(["fs_type"]),
            PlanVerdict(verdict="inconclusive", results=MIXED.results[1:]),
            [
                (
                    "warning",
                    "criterion inconclusive",
                    "1 plan criterion inconclusive",
                    (
                        "data.write write-1073741824 throughput_bps: median of 1 "
                        "repeat, unknown against >= 2.00 B/s, no record"
                    ),
                    ["data.write write write-1073741824 throughput_bps"],
                ),
            ],
            id="criteria-unrun",
        ),
        pytest.param(
            checked_runs(),
            None,
            None,
            [
                (
                    "critical",
                    "backend over-report",
                    "1 phase counted more bytes than the backend saw on ext4:/mnt/a",
                    (
                        f"{WRITE} repeat 0: 1,000,000,000 bytes counted, "
                        "500,000,000 seen by the backend"
                    ),
                    [f"{WRITE} repeat 0"],
                ),
                (
                    "warning",
                    "client not idle",
                    "1 job saw another process on the target on ext4:/mnt/a",
                    (
                        "data.write ranks=1 data.write-20261001T120100Z-00000000: "
                        "client_idle false"
                    ),
                    ["data.write ranks=1 data.write-20261001T120100Z-00000000"],
                ),
            ],
            id="over-report-and-busy-client",
        ),
        pytest.param(
            [
                run(0, path="/mnt/b", skew_bound_ns=30_000_000),
                run(1, skew_bound_ns=20_000_000),
            ],
            None,
            None,
            [
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/a",
                    f"{WRITE} repeat 0: skew bound 2.00% of the wall",
                    [f"{WRITE} repeat 0"],
                ),
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/b",
                    f"{WRITE} repeat 0: skew bound 3.00% of the wall",
                    [f"{WRITE} repeat 0"],
                ),
            ],
            id="degraded",
        ),
        pytest.param(
            [
                make_record(
                    make_phase(
                        [(0, SECOND, SECOND, 1000)] * 2,
                        skew_bound_ns=1_000_000,
                        role="victim",
                        pass_="contended",
                        neighbor_effect=UNCOVERED,
                    ).model_copy(update={"timing_quality": "degraded"}),
                    path="/mnt/a",
                ),
                make_record(
                    make_phase(
                        [(0, SECOND, SECOND, 1000)] * 2, skew_bound_ns=1_000_000
                    ).model_copy(update={"timing_quality": "degraded"}),
                    path="/mnt/b",
                    run_id="data.write-20261001T120000Z-00000001",
                ),
            ],
            None,
            None,
            [
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/a",
                    (
                        f"{VICTIM} repeat 0: the neighbor did not cover the victim "
                        "window"
                    ),
                    [f"{VICTIM} repeat 0"],
                ),
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/b",
                    f"{TWO} repeat 0: the run had no end calibration",
                    [f"{TWO} repeat 0"],
                ),
            ],
            id="degraded-causes",
        ),
        pytest.param(
            [
                make_record(
                    make_phase(
                        [(0, SECOND, SECOND, 1000)] * 2,
                        skew_bound_ns=20_000_000,
                        role="victim",
                        pass_="contended",
                        neighbor_effect=UNCOVERED,
                    ).model_copy(update={"timing_quality": "degraded"}),
                    path="/mnt/a",
                ),
                make_record(
                    make_phase(
                        [(0, SECOND, SECOND, 1000)] * 2, skew_bound_ns=10_000_000
                    ).model_copy(update={"timing_quality": "degraded"}),
                    path="/mnt/b",
                    run_id="data.write-20261001T120000Z-00000001",
                ),
            ],
            None,
            None,
            [
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/a",
                    f"{VICTIM} repeat 0: skew bound 2.00% of the wall",
                    [f"{VICTIM} repeat 0"],
                ),
                (
                    "warning",
                    "degraded timing",
                    "1 phase had degraded timing on ext4:/mnt/b",
                    f"{TWO} repeat 0: the run had no end calibration",
                    [f"{TWO} repeat 0"],
                ),
            ],
            id="degraded-cause-order",
        ),
        pytest.param(
            [exhausted()],
            None,
            None,
            [
                (
                    "warning",
                    "work exhausted",
                    "1 phase ran out of work on ext4:/mnt/a",
                    (
                        "data.write ranks=2 write-1073741824 repeat 0: 1 of 2 ranks "
                        "ran out of work"
                    ),
                    ["data.write ranks=2 write-1073741824 repeat 0"],
                )
            ],
            id="work-exhausted",
        ),
        pytest.param(
            [
                make_record(
                    make_phase([(0, SECOND, SECOND, 1000)]),
                    path="/mnt/a",
                    semantics=[
                        SemanticsCheck(
                            property="rename_exclusive",
                            promised=False,
                            checked=10,
                            violations=3,
                            example="f1 renamed twice",
                            timed_out=0,
                        ),
                        TIMED_OUT.model_copy(update={"promised": False}),
                    ],
                )
            ],
            None,
            None,
            [
                (
                    "info",
                    "unpromised violation",
                    "1 unpromised property broke on ext4:/mnt/a",
                    ("data.write rename_exclusive: 3 of 10, first: f1 renamed twice"),
                    ["data.write rename_exclusive"],
                )
            ],
            id="unpromised",
        ),
    ],
)
def test_finding_kinds(
    records: list[RunRecord],
    plan: QualificationPlan | None,
    verdict: PlanVerdict | None,
    found: list[Finding],
) -> None:
    """The findings of the kinds in `found`, one case per kind group: a run
    skipped on a missing fio; the ext4 baseline job of `fs_plan` with no record;
    `MIXED` on the records of both JobSpecs of `fs_plan`, each criterion led by
    the scenario of its job's records, or with no record by that of its missing
    JobSpecs; the direct-IO run of `checked_runs`, whose backend saw half of its
    1 GB, and its run on a busy client; a 30 ms and a 20 ms skew bound on 1 s
    phases, the /mnt/b one run first, listed by target; two degraded 2-rank
    phases whose 1 ms skew bound holds, an uncovered victim and a run with no end
    calibration; an uncovered victim whose 2% skew bound names the skew, and a
    run at exactly 1%, which is not over the bound, so its cause is the missing
    end calibration; `exhausted`; and 3 of 10
    checks of an unpromised property that broke, beside an unpromised one that
    only timed out, which is no violation."""
    kinds = {f[1] for f in found}
    summary = build_summary(records, plan=plan, verdict=verdict)
    assert [
        (f.severity, f.kind, f.title, f.detail, f.scopes)
        for f in summary.findings
        if f.kind in kinds
    ] == found


def test_promise_broken_gives_misses_by_call() -> None:
    """Two records of a target whose checks count their calls sum them, so the
    finding gives the stat misses over the stat calls of both, 4,800 of
    48,000,000, and the opens and reads that never missed, not the 4,800
    violations over the judged reads."""
    checks = [
        SemanticsCheck(
            property="atomic_replace",
            promised=True,
            checked=reads + missed,
            violations=missed,
            example=f"stat raised ENOENT on read {missed}",
            calls={"stat": stats, "open": reads, "read": reads},
            misses={"stat ENOENT": missed, "open ENOENT": 0, "read ENOENT": 0},
        )
        for missed, stats, reads in (
            (4_750, 47_500_000, 7_000_000),
            (50, 500_000, 400_000),
        )
    ]
    records = [
        make_record(
            make_phase([(0, SECOND, SECOND, 1000)], started_at=T0 + timedelta(hours=i)),
            path="/mnt/a",
            started_at=T0 + timedelta(hours=i),
            semantics=[c],
        )
        for i, c in enumerate(checks)
    ]
    found = [
        (f.severity, f.title, f.detail)
        for f in build_summary(records).findings
        if f.kind == "promise broken"
    ]
    assert found == [
        (
            "critical",
            "1 promised property broke on ext4:/mnt/a",
            (
                "data.write atomic_replace at 1r·1n: stat ENOENT 4,800 in 48,000,000 "
                "calls (100 per 1M); open ENOENT 0 in 7,400,000 calls; read ENOENT 0 "
                "in 7,400,000 calls, first: stat raised ENOENT on read 4750"
            ),
        )
    ]


def test_work_exhausted_consequence() -> None:
    """The finding of `exhausted`, where one of 2 ranks ran out of work before the
    stonewall, says that some ranks ran out while others still worked. Its remedy
    names no param but duration_s, because each scenario caps its ranks' ops with a
    param of its own."""
    findings = build_summary([exhausted()]).findings
    assert [f.consequence for f in findings if f.kind == "work exhausted"] == [
        (
            "Some ranks ran out of work while others still worked, so the phase ran "
            "below full load for part of its window. To make every rank work until "
            "the stonewall, raise the param that caps each rank's ops, which the "
            "benchmark page names, or lower duration_s."
        )
    ]


def test_metric_rows() -> None:
    """Three busy ranks of 10 ops each, 10 ops in 10 s, 5 s, and 12 s, and an idle
    rank, over 12 full seconds of 10 to 120 MB. Latency copies the record. The
    rates are nearest-rank, and a percentile with too few samples is left out. A
    data workload gets its ranks' op rates as well as their byte rates."""
    ranks = [
        (0, 10 * SECOND, 10**9, 10),
        (0, 5 * SECOND, 10**9, 10),
        (1, 12 * SECOND, 6 * 10**8, 10),
        (1, 12 * SECOND, 0, 0),
    ]
    seconds = [k * 10**7 for k in range(1, 13)]
    phase = make_phase(ranks, bytes_per_s=seconds)
    rows = build_summary([make_record(phase)]).metrics
    assert [(m.family, m.statistic, m.value, m.unit, m.n) for m in rows] == [
        ("latency", "min", 5 * 10**8, "ns", 30),
        ("latency", "p50", 10**9, "ns", 30),
        ("latency", "p90", 12 * 10**8, "ns", 30),
        ("latency", "max", 12 * 10**8, "ns", 30),
        ("latency", "mean", 9 * 10**8, "ns", 30),
        ("rate_per_second", "min", 10**7, "B/s", 12),
        ("rate_per_second", "p10", 2 * 10**7, "B/s", 12),
        ("rate_per_second", "p50", 6 * 10**7, "B/s", 12),
        ("rate_per_second", "p90", 11 * 10**7, "B/s", 12),
        ("rate_per_second", "max", 12 * 10**7, "B/s", 12),
        ("rate_per_second", "mean", 6.5 * 10**7, "B/s", 12),
        ("rate_per_rank", "min", 5 * 10**7, "B/s", 3),
        ("rate_per_rank", "p50", 10**8, "B/s", 3),
        ("rate_per_rank", "max", 2 * 10**8, "B/s", 3),
        ("rate_per_rank", "mean", pytest.approx(3.5 * 10**8 / 3), "B/s", 3),
        ("ops_per_rank", "min", pytest.approx(10 / 12), "ops/s", 3),
        ("ops_per_rank", "p50", 1.0, "ops/s", 3),
        ("ops_per_rank", "max", 2.0, "ops/s", 3),
        ("ops_per_rank", "mean", pytest.approx((10 / 12 + 3) / 3), "ops/s", 3),
    ]
    assert {(m.scenario, m.target_label, m.direction, m.repeat) for m in rows} == {
        ("data.write", "ext4:/mnt/fixture", "all", 0)
    }


def one_op(ns: int) -> LatencyRecord:
    """The latency of one fio op of `ns`, which has no percentiles."""
    return LatencyRecord(
        n=1,
        min_ns=ns,
        max_ns=ns,
        mean_ns=ns,
        p50_ns=None,
        p90_ns=None,
        p99_ns=None,
        p999_ns=None,
        method="fio_histogram",
        relative_error=0.0,
    )


def fio_record() -> RunRecord:
    """A fio phase of 2 ops of 0.5 s that moved 200 MB in 1 s, whose read and
    write directions record one op each, of 0.6 s and 0.4 s."""
    phase = make_phase([(0, SECOND, 2 * 10**8, 2)])
    directions = {
        d: DirectionRecord(
            bytes=10**8,
            ops=1,
            throughput_bps=1e8,
            ops_per_s=1.0,
            latency=one_op(ns),
        )
        for d, ns in (("write", 4 * 10**8), ("read", 6 * 10**8))
    }
    phase = phase.model_copy(update={"directions": directions})
    return make_record(phase, scenario="fio.job")


MetricCase = tuple[str, str, str, float, str, int]


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param(
            make_record(make_phase([(0, 5 * SECOND, 5 * SECOND, 1)])),
            [
                ("all", "latency", "min", 5 * SECOND, "ns", 1),
                ("all", "latency", "max", 5 * SECOND, "ns", 1),
                ("all", "latency", "mean", 5 * SECOND, "ns", 1),
                ("all", "rate_per_rank", "min", 10**9, "B/s", 1),
                ("all", "rate_per_rank", "max", 10**9, "B/s", 1),
                ("all", "rate_per_rank", "mean", 10**9, "B/s", 1),
                ("all", "ops_per_rank", "min", 0.2, "ops/s", 1),
                ("all", "ops_per_rank", "max", 0.2, "ops/s", 1),
                ("all", "ops_per_rank", "mean", 0.2, "ops/s", 1),
            ],
            id="one op over 1 s",
        ),
        pytest.param(
            make_record(make_phase([(0, 5 * SECOND, 5 * SECOND, 1)] * 2)),
            [
                ("all", "latency", "min", 5 * SECOND, "ns", 2),
                ("all", "latency", "p50", 5 * SECOND, "ns", 2),
                ("all", "latency", "max", 5 * SECOND, "ns", 2),
                ("all", "latency", "mean", 5 * SECOND, "ns", 2),
                ("all", "rate_per_rank", "min", 10**9, "B/s", 2),
                ("all", "rate_per_rank", "p50", 10**9, "B/s", 2),
                ("all", "rate_per_rank", "max", 10**9, "B/s", 2),
                ("all", "rate_per_rank", "mean", 10**9, "B/s", 2),
                ("all", "ops_per_rank", "min", 0.2, "ops/s", 2),
                ("all", "ops_per_rank", "p50", 0.2, "ops/s", 2),
                ("all", "ops_per_rank", "max", 0.2, "ops/s", 2),
                ("all", "ops_per_rank", "mean", 0.2, "ops/s", 2),
            ],
            id="median op over 1 s",
        ),
        pytest.param(
            make_record(
                make_phase(
                    [(0, 5 * SECOND // 2, 3 * 10**8, 10)],
                    bytes_per_s=[10**8, 15 * 10**7, 5 * 10**7],
                )
            ),
            [
                ("all", "latency", "min", 25 * 10**7, "ns", 10),
                ("all", "latency", "p50", 25 * 10**7, "ns", 10),
                ("all", "latency", "p90", 25 * 10**7, "ns", 10),
                ("all", "latency", "max", 25 * 10**7, "ns", 10),
                ("all", "latency", "mean", 25 * 10**7, "ns", 10),
                ("all", "rate_per_second", "min", 10**8, "B/s", 2),
                ("all", "rate_per_second", "p50", 10**8, "B/s", 2),
                ("all", "rate_per_second", "max", 15 * 10**7, "B/s", 2),
                ("all", "rate_per_second", "mean", 125 * 10**6, "B/s", 2),
                ("all", "rate_per_rank", "min", 12 * 10**7, "B/s", 1),
                ("all", "rate_per_rank", "max", 12 * 10**7, "B/s", 1),
                ("all", "rate_per_rank", "mean", 12 * 10**7, "B/s", 1),
                ("all", "ops_per_rank", "min", 4.0, "ops/s", 1),
                ("all", "ops_per_rank", "max", 4.0, "ops/s", 1),
                ("all", "ops_per_rank", "mean", 4.0, "ops/s", 1),
            ],
            id="partial last second",
        ),
        pytest.param(
            make_record(
                make_phase(
                    [(0, SECOND, 0, 100), (0, 2 * SECOND, 0, 100), (0, SECOND, 0, 0)],
                    name="create",
                ),
                scenario="metadata.create",
            ),
            [
                ("all", "latency", "min", 10**7, "ns", 200),
                ("all", "latency", "p50", 10**7, "ns", 200),
                ("all", "latency", "p90", 2 * 10**7, "ns", 200),
                ("all", "latency", "p99", 2 * 10**7, "ns", 200),
                ("all", "latency", "max", 2 * 10**7, "ns", 200),
                ("all", "latency", "mean", 15 * 10**6, "ns", 200),
                ("all", "ops_per_rank", "min", 50, "ops/s", 2),
                ("all", "ops_per_rank", "p50", 50, "ops/s", 2),
                ("all", "ops_per_rank", "max", 100, "ops/s", 2),
                ("all", "ops_per_rank", "mean", 75, "ops/s", 2),
            ],
            id="metadata ops with an idle rank",
        ),
        pytest.param(
            fio_record(),
            [
                ("all", "latency", "min", 5 * 10**8, "ns", 2),
                ("all", "latency", "p50", 5 * 10**8, "ns", 2),
                ("all", "latency", "max", 5 * 10**8, "ns", 2),
                ("all", "latency", "mean", 5 * 10**8, "ns", 2),
                ("read", "latency", "min", 6 * 10**8, "ns", 1),
                ("read", "latency", "max", 6 * 10**8, "ns", 1),
                ("read", "latency", "mean", 6 * 10**8, "ns", 1),
                ("write", "latency", "min", 4 * 10**8, "ns", 1),
                ("write", "latency", "max", 4 * 10**8, "ns", 1),
                ("write", "latency", "mean", 4 * 10**8, "ns", 1),
                ("all", "rate_per_second", "min", 2 * 10**8, "B/s", 1),
                ("all", "rate_per_second", "max", 2 * 10**8, "B/s", 1),
                ("all", "rate_per_second", "mean", 2 * 10**8, "B/s", 1),
                ("all", "rate_per_rank", "min", 2 * 10**8, "B/s", 1),
                ("all", "rate_per_rank", "max", 2 * 10**8, "B/s", 1),
                ("all", "rate_per_rank", "mean", 2 * 10**8, "B/s", 1),
                ("all", "ops_per_rank", "min", 2.0, "ops/s", 1),
                ("all", "ops_per_rank", "max", 2.0, "ops/s", 1),
                ("all", "ops_per_rank", "mean", 2.0, "ops/s", 1),
            ],
            id="fio directions",
        ),
    ],
)
def test_metric_row_rules(record: RunRecord, expected: list[MetricCase]) -> None:
    """A phase whose median op, or one op, takes over 1 s has no per-second rate,
    whose seconds would be one op's bytes spread evenly. A partial last second is
    left out. A metadata scenario's per-rank rate is in ops/s over the ranks that
    did ops. A fio phase also gives each direction's latency. p50 needs 2
    samples."""
    rows = build_summary([record]).metrics
    assert [
        (m.direction, m.family, m.statistic, m.value, m.unit, m.n) for m in rows
    ] == expected


def test_second_rule_reads_the_median_op() -> None:
    """Nine ops of 0.1 s and one of 20 s over 20 full seconds: the mean op takes
    over 1 s, but the median does not, so the phase keeps its per-second rate."""
    phase = make_phase([(0, 20 * SECOND, 20 * 10**8, 10)], bytes_per_s=[10**8] * 20)
    latency = phase.latency.model_copy(
        update={"p50_ns": SECOND // 10, "mean_ns": 2.09e9, "max_ns": 20 * SECOND}
    )
    phase = phase.model_copy(update={"latency": latency})
    rows = build_summary([make_record(phase)]).metrics
    assert [
        (m.statistic, m.value, m.n) for m in rows if m.family == "rate_per_second"
    ] == [
        ("min", 10**8, 20),
        ("p10", 10**8, 20),
        ("p50", 10**8, 20),
        ("p90", 10**8, 20),
        ("max", 10**8, 20),
        ("mean", 10**8, 20),
    ]


def test_metric_rows_take_neighbor_params() -> None:
    """A neighbor phase takes the neighbor's scenario, params, and rate metric."""
    victim = make_phase(
        [(0, SECOND, 0, 1)], name="create", role="victim", pass_="contended"
    )
    neighbor = make_phase(
        [(1, 2 * SECOND, SECOND, 1)],
        first_rank=1,
        name="write",
        role="neighbor",
        pass_="contended",
    )
    spec = NeighborSpec(ranks=1, scenario="data.write", params={"file_size": "1GiB"})
    record = make_record(
        victim, neighbor, scenario="metadata.create", params={"files_per_rank": 1}
    )
    rows = build_summary([record.model_copy(update={"neighbor": spec})]).metrics
    assert [
        (m.role, m.scenario, m.params, m.value, m.unit)
        for m in rows
        if m.statistic == "mean" and m.family in ("rate_per_rank", "ops_per_rank")
    ] == [
        ("victim", "metadata.create", {"files_per_rank": 1}, 1, "ops/s"),
        ("neighbor", "data.write", {"file_size": "1GiB"}, 5 * 10**8, "B/s"),
        ("neighbor", "data.write", {"file_size": "1GiB"}, 0.5, "ops/s"),
    ]


def test_plan_job_pools_mounts() -> None:
    """With a plan, ext4 repeats of 1 GB/s against xfs repeats at nconnect=1, 1
    GB/s, and nconnect=8, 4 GB/s. As the job id and `evaluate` pool a job's
    repeats, the xfs repeats stay one cell of two, and the comparison names
    nconnect among its confounds, so neither configuration drops out."""
    plan = fs_plan(["fs_type"])
    plan = plan.model_copy(
        update={"defaults": plan.defaults.model_copy(update={"repeat": 2})}
    )
    specs = [p.spec for p in expand(plan, require_paths=False)]
    records = []
    for i, (spec, gb, options) in enumerate(
        zip(
            sorted(specs, key=lambda s: (s.target, s.repeat_index)),
            [1, 1, 1, 4],
            [{}, {}, {"nconnect": "1"}, {"nconnect": "8"}],
        )
    ):
        fs_type = "ext4" if spec.target == "/mnt/a" else "xfs"
        r = run(i, path=str(spec.target), fs_type=fs_type, nbytes=gb * SECOND)
        target = r.target.model_copy(update={"mount_options": options})
        records.append(
            r.model_copy(
                update={"job_id": spec.job_id, "params": spec.params, "target": target}
            )
        )
    summary = build_summary(records, plan)
    assert [(c.target_label, c.repeats) for c in summary.cells] == [
        ("ext4", 2),
        ("xfs", 2),
    ]
    rate = next(c for c in summary.comparisons if c.metric == "throughput_bps")
    sides = (rate.baseline, rate.target, rate.baseline_repeats, rate.target_repeats)
    assert (*sides, rate.confounds) == ("ext4", "xfs", 2, 2, ["nconnect"])
