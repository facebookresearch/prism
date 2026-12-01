# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Rules that compare a measured rate or ratio with an exact bound, one rule per
case here, read a value that its integer counts put exactly at the bound as at
the bound, though the float that holds it lands a few ulps past it, and param
limits hold for params that sit exactly at them in the decimals a user types."""

from collections.abc import Callable
from datetime import timedelta
from fractions import Fraction
from functools import partial

import pytest
from pydantic import ValidationError
from support.records import T0, make_phase, make_record, ran_job
from test_agent_cost import NFS, Runs, summary
from test_anchors import anchor
from test_capacity_surface import with_cpu
from test_lead_map import LUSTRE, LUSTRE_P50, NFS_P50, leads, level
from test_plan_evaluate import EFFECT, GBPS_9, ab_record, plan_doc, record
from test_plan_evaluate import NFS as NFS_OPTIONS
from test_stats import fio_rank

from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.plan.evaluate import phase_caveats
from prism_bench.record import (
    NeighborEffect,
    PerRankRecord,
    PhaseRecord,
    RunRecord,
    ScanLatency,
    ScanRecord,
)
from prism_bench.scenarios import load_scenario
from prism_bench.stats import above, below, reduce_phase
from prism_bench.summary import (
    ScalingRepeat,
    anchor_drift,
    build_summary,
    judge_scaling,
)

SECOND = 10**9
MS = 10**6


def repeats(*rates: float) -> list[ScalingRepeat]:
    return [ScalingRepeat(rate, 1000, 1.0, True, agents=1) for rate in rates]


def efficiency() -> object:
    """Level 1 runs 100 steps and level 2 runs 160 per 1,000 s, 0.8 of linear,
    which the rates 0.1 and 0.16 put at 0.7999999999999999."""
    result = judge_scaling(
        {1: repeats(0.1, 0.1, 0.1), 2: repeats(0.16, 0.16, 0.16)}, "agents/node"
    )
    return result.levels[1].verdict, result.text


def spread() -> object:
    """Level 1 rates of 0.94 and 1.175 are 1.25 apart, which their float
    quotient puts at 1.2500000000000002."""
    result = judge_scaling(
        {1: repeats(0.94, 1.175, 1.0), 2: repeats(2.0, 2.0, 2.0)}, "agents/node"
    )
    return result.frontier_kind, result.text


def anchor_rates() -> object:
    """The anchor ran 0.94 op/s at the start and 1.175 at the end, 1.25 apart."""
    return anchor_drift([anchor("start", 0.94, 1.0), anchor("end", 1.175, 1.0)])[1]


def rate_missed() -> object:
    """A scan phase asked for 0.1 scans/s did 19 of its 20 due scans in 200 s,
    0.095 scans/s, 19/20 of the asked rate."""
    phase = make_phase([(0, 200 * SECOND, 0, 19)], name="list")
    latency = ScanLatency(p50_ns=MS, p90_ns=MS, p99_ns=None)
    scans = ScanRecord(
        scan_rate=0.1,
        due=20,
        done=19,
        entries=190,
        scans_per_s=19 * 10**9 / (200 * SECOND),
        response=latency,
        per_entry=latency,
        md_ops_per_s=None,
    )
    return phase_caveats(phase.model_copy(update={"scans": scans}))


def fio_straggler() -> object:
    """Two fio ranks ran their 3 s runtime, and rank 1 moved 900 bytes for rank
    0's 1,000, 0.9 of the typical rate, which a straggler_ratio of
    1.1111111111111112 puts a little below it."""
    ranks = [fio_rank(0, 3 * SECOND, 1000), fio_rank(1, 3 * SECOND, 900)]
    per_rank = [
        PerRankRecord(
            rank=r.rank, duration_ns=3 * SECOND, bytes=r.bytes, ops=r.ops, node=0
        )
        for r in ranks
    ]
    phase = PhaseRecord.from_result(
        reduce_phase(ranks, 0), per_rank, started_at=T0, start_spread_ns=0
    )
    return phase.straggler_ratio, phase_caveats(phase)


def neighbor_reason(effect: NeighborEffect) -> str | None:
    """Return the reason of a `timing: good` throughput criterion over three
    contended repeats whose neighbor did `effect`."""
    plan = QualificationPlan.model_validate(plan_doc({**GBPS_9, "timing": "good"}))
    records = [
        ran_job(
            record(
                p.spec.job_id, role="victim", pass_="contended", neighbor_effect=effect
            ),
            p.spec,
        )
        for p in expand(plan)
    ]
    return evaluate(plan, records).results[0].reason


def neighbor_drift() -> object:
    """The victim ran 1.0 op/s before the neighbor and 1.1 after, a drift of
    0.1, which `abs(1.1 - 1.0) / 1.0` puts at 0.10000000000000009."""
    return neighbor_reason(
        EFFECT.model_copy(update={"baseline_drift": 0.10000000000000009})
    )


def neighbor_cap() -> object:
    """The neighbor reached 0.9 of its cap, held one ulp under, as
    `0.3 * 3` gives it."""
    return neighbor_reason(EFFECT.model_copy(update={"qos_cap_ratio": 0.3 * 3}))


def slow_node() -> object:
    """Three nodes created 20, 25, and 25 files in 1,000 s, so node 0 ran at
    exactly 0.8 of the median node."""
    phase = make_phase(
        [(n, 1000 * SECOND, 0, ops) for n, ops in enumerate((20, 25, 25))],
        name="create",
    )
    nodes = build_summary([make_record(phase, scenario="metadata.create")]).nodes
    return [(n.node, n.rate, n.below_ratio) for n in nodes]


def signals() -> object:
    """The lstat pass took 84 us per step at 1 agent and 105 us at 128, 1.25
    times as long, which 0.105 and 0.084 put a hair short of 1.25."""
    runs = Runs()
    found = []
    for n, lstat in ((1, 0.084), (128, 0.105)):
        parts = {"lstat_pass": lstat, "search": 10.0, "edit": 6.0, "note": 1.4}
        level_ = [
            runs.steady(NFS, n, 20 * MS, 40 * MS, 6000 * n, 60000, parts=parts)
            for _ in range(3)
        ]
        found += with_cpu(level_, 5.0, 0.0)
    (row,) = summary(found).capacity_surface
    return row.signals


def lead() -> object:
    """NFS ran 5,000 steps and LUSTRE 4,000 in each 60 s repeat, a lead of 1.25,
    which their rates 83.33 and 66.67 put at 1.2499999999999998."""
    runs = Runs()
    nfs = level(runs, NFS, 1, NFS_P50[1], ops=(5000,) * 3)
    lustre = level(runs, LUSTRE, 1, LUSTRE_P50[1], ops=(4000,) * 3)
    _, rate = leads(("NFS", nfs), ("LUSTRE", lustre))
    return [(lvl.margin, lvl.leader) for lvl in rate.levels]


def criterion(
    compare: str, op: str, value: float, target: float, baseline: float
) -> object:
    """Return the observed value, verdict, and reason of an A/B criterion on
    `throughput_bps` whose target ran `target` B/s in each repeat and whose
    baseline ran `baseline` B/s."""
    unit = "ratio" if compare == "ratio" else "B/s"
    doc = plan_doc(
        {
            "metric": "throughput_bps",
            "op": op,
            "value": value,
            "unit": unit,
            "baseline_target": "b",
            "compare": compare,
            "vary": [],
        }
    )
    doc["targets"]["b"] = "/mnt/b"
    plan = QualificationPlan.model_validate(doc)
    mount = {"fs_type": "nfs4", "mount_options": NFS_OPTIONS}
    records = [
        ab_record(
            p.spec.job_id, target if p.target == "a" else baseline, mount, "host-a"
        )
        for p in expand(plan)
    ]
    [result] = evaluate(plan, records).results
    return result.observed, result.verdict, result.reason


def scale_call(wall_s: int, *points: tuple[int, list[int]]) -> object:
    """Return the run page's answers for a data.write line whose repeats at each
    rank count write the given files, one op each, in a `wall_s` s phase, split
    over the ranks."""
    records: list[RunRecord] = []
    for ranks, counts in points:
        for ops in counts:
            q, r = divmod(ops, ranks)
            start = T0 + timedelta(hours=len(records))
            phase = make_phase(
                [(0, wall_s * SECOND, 0, n) for n in [q + 1] * r + [q] * (ranks - r)],
                name="write-4096",
                started_at=start,
            )
            records.append(
                make_record(
                    phase,
                    scenario="data.write",
                    run_id=f"r{len(records)}",
                    started_at=start,
                )
            )
    (run,) = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    (bench,) = run_view(run).benchmarks
    return bench.parts[0].answers


def stays_near() -> object:
    """Over 200 s, the median repeat writes 188 files on 1 rank and 235 on 2, 0.94
    and 1.175 per second, the higher exactly 1.25 times the lower, and each median
    lies within the other point's min to max."""
    return scale_call(200, (1, [160, 188, 260]), (2, [180, 235, 280]))


def falls_one_percent() -> object:
    """Over 3 s, 1 rank writes 500 files and 2 ranks write 495, so the rate falls
    exactly 1%, though 165.0 over 166.66666666666666 puts the fall at
    0.009999999999999898."""
    return scale_call(3, (1, [500] * 3), (2, [495] * 3))


def falls_six_and_a_half_percent() -> object:
    """Over 3 s, 1 rank writes 1000 files and 2 ranks write 935, so the rate falls
    exactly 6.5%, though the exact ratio of the float rates puts the fall 1.1e-14
    under the half percent, which rounds away from zero."""
    return scale_call(3, (1, [1000] * 3), (2, [935] * 3))


def rule() -> object:
    """A value within a billionth of its bound is at it, and one further off is
    past it, on either side of a negative bound too. An infinite value compares
    as a float does, and NaN is past every bound."""
    return [
        below(0.49999999999999994, Fraction(1, 2)),
        below(0.4999999, Fraction(1, 2)),
        above(1.2500000000000002, Fraction(5, 4)),
        above(1.2500001, Fraction(5, 4)),
        below(0.8, 0.8),
        below(-0.9999999995, -1),
        below(-1.0000000005, -1),
        below(-1.0000001, -1),
        above(-1.0000000005, -1),
        above(-0.9999999995, -1),
        above(-0.9999999, -1),
        below(float("inf"), 1),
        above(float("inf"), 1),
        below(float("-inf"), 1),
        below(float("nan"), 1),
        above(float("nan"), 1),
    ]


@pytest.mark.parametrize(
    ("observe", "expected"),
    [
        pytest.param(
            efficiency,
            ("pass", "at least 2 agents/node (highest level tested; 4 not run)"),
            id="efficiency_at_exactly_its_bound_passes",
        ),
        pytest.param(
            spread,
            ("at least", "at least 2 agents/node (highest level tested; 4 not run)"),
            id="reference_spread",
        ),
        pytest.param(anchor_rates, "ok", id="anchor_drift"),
        pytest.param(rate_missed, (), id="rate_missed"),
        pytest.param(fio_straggler, (1.1111111111111112, ()), id="imbalanced_fio"),
        pytest.param(neighbor_drift, None, id="baseline_drift"),
        pytest.param(neighbor_cap, None, id="neighbor_below_cap"),
        pytest.param(
            slow_node,
            [(0, 0.02, False), (1, 0.025, False), (2, 0.025, False)],
            id="slow_node",
        ),
        pytest.param(
            signals,
            "observed from 1 to 128 agents/node (not causes): lstat_pass 84.0 µs"
            " → 105 µs per step",
            id="signals",
        ),
        pytest.param(lead, [("stands", "NFS")], id="lead_margin"),
        # The target ran 84 B and the baseline 105 B in each 100 s repeat, exactly
        # 0.8 of it and 0.21 B/s under it in counts.
        pytest.param(
            partial(criterion, "ratio", ">=", 0.8, 0.84, 1.05),
            (0.7999999999999999, "pass", None),
            id="criterion_ratio",
        ),
        pytest.param(
            partial(criterion, "difference", ">=", -0.21, 0.84, 1.05),
            (-0.21000000000000008, "pass", None),
            id="criterion_difference",
        ),
        # The target ran 54 B and the baseline 60 B in each 100 s repeat, exactly
        # 0.9 of it and 0.06 B/s under it in counts, whose floats land above both.
        pytest.param(
            partial(criterion, "ratio", "<=", 0.9, 0.54, 0.6),
            (0.9000000000000001, "pass", None),
            id="criterion_ratio_at_most",
        ),
        pytest.param(
            partial(criterion, "difference", "<=", -0.06, 0.54, 0.6),
            (-0.05999999999999994, "pass", None),
            id="criterion_difference_at_most",
        ),
        pytest.param(
            stays_near,
            [(None, "stays near 0.94 IOPS at every scale from 1 to 2 ranks")],
            id="stays_near",
        ),
        pytest.param(
            falls_one_percent,
            [(None, "peaks at 167 IOPS at 1 rank, then falls 1% at 2 ranks")],
            id="fall_of_one_percent",
        ),
        pytest.param(
            falls_six_and_a_half_percent,
            [(None, "peaks at 333 IOPS at 1 rank, then falls 7% at 2 ranks")],
            id="fall_of_a_half_percent",
        ),
        pytest.param(
            rule,
            [False, True, False, True, False]
            + [False, False, True, False, False, True]
            + [False, True, True, True, True],
            id="rule",
        ),
    ],
)
def test_a_ratio_at_its_bound_reads_inside(
    observe: Callable[[], object], expected: object
) -> None:
    assert observe() == expected


@pytest.mark.parametrize(
    ("scenario", "params", "over"),
    [
        pytest.param(
            "coord.visibility",
            {"timeout_s": 2.01, "poll_interval_ms": 1005},
            {"poll_interval_ms": 1005.000001},
            id="visibility_two_polls",
        ),
        pytest.param(
            "coord.replace",
            {"timeout_s": 2.01, "replaces": 10, "replace_interval_ms": 201},
            {"replace_interval_ms": 201.000001},
            id="replace_versions",
        ),
        pytest.param(
            "swarm.board",
            {
                "timeout_s": 2.01,
                "flushes": 1,
                "flush_interval_ms": 2000,
                "poll_interval_ms": 5,
            },
            {"poll_interval_ms": 5.000001},
            id="board_writer",
        ),
        pytest.param(
            "metadata.stat",
            {
                "revisit_s": [0.0003],
                "files_per_rank": 30,
                "hot": False,
                "duration_s": None,
            },
            {"files_per_rank": 31},
            id="stat_revisit_rate",
        ),
    ],
)
def test_a_param_limit_holds_at_its_exact_value(
    scenario: str, params: dict[str, object], over: dict[str, object]
) -> None:
    """Each set of params sits exactly at its scenario's limit in the decimal ms
    and s a user types, such as two polls of 1005 ms in a timeout of 2.01 s, whose
    float product 2.01 * 1000 is 2009.9999999999998. The params validate, and the
    same params 1 ns or one file over the limit do not."""
    model = load_scenario(scenario).Params
    found = model.model_validate(params)
    assert {k: getattr(found, k) for k in params} == params
    with pytest.raises(ValidationError):
        model.model_validate({**params, **over})
