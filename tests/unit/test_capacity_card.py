# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The capacity card of the graphs page: an `agent.session` steady card with an
agents-per-node sweep of 3 or more levels leads with steps/s per node,
efficiency, step p50, and step p99 along agents per node, with the slowdown
rule's reference lines, rings at its first slow and mixed levels, a gray dashed
node-local control, and a header line per sweep with its held line, level
strip, frontier, and failing tests."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import pytest
from support import fake_dom
from support.node import needs_node
from support.records import make_phase
from test_agent_cost import NFS, XFS, Runs, Sweep
from test_graphs_page import text, walk

from prism_bench.dashboard.chart_rules import ChartSpec, Held, Ref
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import (
    GraphPart,
    SweepHead,
    graphs_view,
    render_graphs,
)
from prism_bench.record import SemanticsCheck
from prism_bench.summary import Summary, build_summary

MS = 10**6
LUSTRE = "lustre:/mnt/lustre"
LEVELS = (1, 2, 4, 8, 16, 32, 64)
A_RATES = (45, 90, 180, 360, 720, 1300, 2016)
A_P50 = (21.0, 21.0, 21.0, 21.2, 21.5, 22.0, 24.0)
A_P99 = (30, 31, 33, 35, 40, 50, 55)
HELD = (
    "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · private · "
    "peer reads 0 · 1 rank/node · effective CPUs 64"
)
HELD_TEXT = (
    "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · 1 directory "
    "· private · copy start · search pick 20 · edit 2 · note 256 B · peer reads 0 · "
    "60 s · 1 rank/node · effective CPUs 64 · mount nfs4 rw · client Xeon, 112 CPUs, "
    "kernel 6.8.0-1 · agent.session, prism 0.1.0"
)
BINDING = (
    "slow at 64: efficiency failed in 3 of 3 counted repeats; marginal: p99 (median "
    "1.83 within 10% of 2)"
)
TICKS = [f"{n}/node\n1r·1n" for n in (1, 2, 4, 8, 16, 32, 64)]


def level(
    runs: Runs,
    target: str,
    n: int,
    rates: Sequence[int],
    p50_ms: float = 21.0,
    p99_ms: float = 30.0,
    **kw: Any,
) -> Sweep:
    """One repeat per rate of `rates` of a steady phase of `n` agents on 1 rank
    and 1 node, `rate * 60` steps over 60 s, with step p50 `p50_ms` and p99
    `p99_ms`."""
    return [
        runs.steady(
            target, n, round(p50_ms * MS), round(p99_ms * MS), r * 60, 10**6, **kw
        )
        for r in rates
    ]


def fixture_a(runs: Runs, levels: Sequence[int] = LEVELS) -> Sweep:
    """The NFS sweep of the known answer, 3 repeats a level from 1 to 64 agents
    per node, which fails the efficiency test at 64 alone, beside an xfs
    control at 500 steps/s per agent, which fails it at 64 too, at the levels of
    `levels`."""
    found = []
    for n, rate, p50, p99 in zip(LEVELS, A_RATES, A_P50, A_P99, strict=True):
        if n not in levels:
            continue
        found += level(runs, NFS, n, [rate] * 3, p50, p99)
        found += level(runs, XFS, n, [16000 if n == 64 else 500 * n] * 3, 2.0, 3.0)
    return found


def summary(found: Sweep) -> Summary:
    return build_summary([r for r, _ in found], raws={r.run_id: d for r, d in found})


def steady(found: Sweep) -> GraphPart:
    """The steady card of `agent.session` on the graphs page of `found`."""
    s = summary(found)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs, s, "t").benchmarks if b.name == "agent.session"
    ]
    (part,) = [p for p in b.parts if p.id == "steady"]
    return part


GRID = ("ops_per_s_per_node", "efficiency", "latency_p50_ns", "latency_p99_ns")


def charts(part: GraphPart, metrics: Sequence[str] = GRID) -> dict[str, ChartSpec]:
    """The capacity charts of `part` of `metrics`, the grid of four by default,
    by metric, in the card's order."""
    return {
        d.spec.y.metric: d.spec
        for d in (part.lead, *part.support)
        if isinstance(d.spec, ChartSpec)
        and d.spec.x.param == "agents_per_node"
        and d.spec.y.metric in metrics
    }


def rings(chart: ChartSpec) -> list[tuple[float | None, str | None]]:
    return [(p.x, p.ring) for s in chart.series for p in s.points if p.ring]


@pytest.fixture(scope="module")
def card_a() -> GraphPart:
    return steady(fixture_a(Runs()))


def test_capacity_grid_known_answers(card_a: GraphPart) -> None:
    """The four charts share one x axis of the sweep's levels. Steps/s per node
    has the linear ray from the 1-agent 45 steps/s to 45 × 64, efficiency the
    rule's 0.8 across the chart, and step p99 a line at twice the 1-agent
    30 ms, which also sets the top of its axis. Each chart rings the first slow
    level, 64, and no other point."""
    found = charts(card_a)
    assert list(found) == [
        "ops_per_s_per_node",
        "efficiency",
        "latency_p50_ns",
        "latency_p99_ns",
    ]
    assert [c.title for c in found.values()] == [
        "Steps/s per node · median of repeats · steps/s · log",
        "Efficiency · steps/s ÷ (agents × 1-agent steps/s) · linear from 0",
        "Steady p50 · median of repeat p50 · per op · log",
        "Steady p99 · median of repeat p99 · per op · log",
    ]
    for c in found.values():
        assert (c.x.values, c.x.ticks) == ([float(n) for n in LEVELS], TICKS)
        assert c.x.title == "Agents per node, log2 (Nr·Mn: N ranks on M nodes)"
        assert rings(c) == [(64, "slow")]
        assert c.footnotes == []
    assert [
        (c.y.unit, c.y.direction, c.y.derived, c.y.formula) for c in found.values()
    ] == [
        ("steps/s", "higher", True, "ops_per_s / num_nodes, same cell"),
        (
            "×",
            "higher",
            True,
            "ops_per_s / (agents per node × R1), R1 = lower median of the counted "
            + "level-1 repeats",
        ),
        ("ns", "lower", False, None),
        ("ns", "lower", False, None),
    ]
    rate, eff, p50, p99 = found.values()
    assert [(p.x, p.median) for p in rate.series[0].points] == list(
        zip(LEVELS, A_RATES, strict=True)
    )
    assert rate.refs == [
        Ref(
            kind="ideal",
            system=NFS,
            facet=None,
            held={},
            x0=1,
            y0=45,
            x1=64,
            y1=2880,
            label="linear",
        )
    ]
    assert [round(p.median, 3) for p in eff.series[0].points] == [
        1,
        1,
        1,
        1,
        1,
        0.903,
        0.7,
    ]
    assert eff.y.scale == "linear"
    assert eff.refs == [
        Ref(
            kind="bound",
            system=None,
            facet=None,
            held={},
            x0=1,
            y0=0.8,
            x1=64,
            y1=0.8,
            label="rule 0.8",
        )
    ]
    assert [p.median for p in p50.series[0].points] == [v * MS for v in A_P50]
    assert p50.refs == []
    assert [p.median for p in p99.series[0].points] == [v * MS for v in A_P99]
    assert p99.refs == [
        Ref(
            kind="bound",
            system=NFS,
            facet=None,
            held={},
            x0=1,
            y0=60 * MS,
            x1=64,
            y1=60 * MS,
            label="2x 1-agent",
        )
    ]
    assert (p99.y.lo, p99.y.hi) == (3 * MS, 60 * MS)


def test_capacity_grid_control_series(card_a: GraphPart) -> None:
    """The xfs control is a gray dashed line of its own system's shape in
    every chart, with no reference line and no ring, though it fails at 64
    too, and its header line says it is the control."""
    for c in charts(card_a).values():
        shared, local = c.series
        assert (shared.system, shared.lane, shared.control) == (NFS, "", False)
        assert (local.system, local.lane, local.control) == (
            XFS,
            "node-local control",
            True,
        )
        assert (local.slot, local.shape) == (2, "square")
        assert [p.x for p in local.points] == [float(n) for n in LEVELS]
        assert not [p for p in local.points if p.ring]
        assert {(r.system, r.lane) for r in c.refs} <= {(None, ""), (NFS, "")}
    assert [(line.system, line.control) for line in card_a.capacity] == [
        (NFS, False),
        (XFS, True),
    ]
    assert card_a.capacity[1].frontier == (
        "between 32 and 64 agents/node at 64 CPUs per rank"
    )


def test_capacity_header_lines(card_a: GraphPart) -> None:
    """The header gives the sweep's held line, short and in full, each level of
    its strip with its words, its frontier, the test that failed at 64, and the
    pins of its 7 level cells, those of its points in the capacity charts."""
    nfs = [
        pt.pin
        for s in charts(card_a)["latency_p50_ns"].series
        if s.system == NFS
        for pt in s.points
    ]
    assert len(nfs) == 7
    assert card_a.capacity[0] == SweepHead(
        system=NFS,
        control=False,
        held=HELD,
        held_text=HELD_TEXT,
        strip=[
            ("1●", "pass", "1 agent/node: pass"),
            ("2●", "pass", "2 agents/node: pass"),
            ("4●", "pass", "4 agents/node: pass"),
            ("8●", "pass", "8 agents/node: pass"),
            ("16●", "pass", "16 agents/node: pass"),
            ("32●", "pass", "32 agents/node: pass"),
            ("64✕", "fail", "64 agents/node: fail (efficiency 3)"),
        ],
        frontier="between 32 and 64 agents/node at 64 CPUs per rank",
        binding=BINDING,
        hazards=None,
        pins=nfs,
    )


BROKE = SemanticsCheck(
    property="close_to_open", promised=True, checked=1, violations=1, example=None
)


def fixture_defect(runs: Runs, capped: bool = False) -> Sweep:
    """The NFS sweep of the known answer from 1 to 32 agents per node, and at 64
    a linear 2,880 steps/s at 40 ms p99 that passes every test of the slowdown
    rule, none near its bound, with a broken promised check in each repeat.
    With `capped`, the first repeat at 64 broke no check and an agent of it ran
    out of iterations, so that repeat does not count."""
    found = []
    for n, rate, p50, p99 in zip(LEVELS[:-1], A_RATES, A_P50, A_P99, strict=False):
        found += level(runs, NFS, n, [rate] * 3, p50, p99)
    top = level(runs, NFS, 64, [2880], 24.0, 40, capped=capped)
    top += level(runs, NFS, 64, [2880] * 2, 24.0, 40)
    return found + [
        (r if capped and i == 0 else r.model_copy(update={"semantics": [BROKE]}), d)
        for i, (r, d) in enumerate(top)
    ]


@pytest.mark.parametrize(
    ("capped", "caveats"),
    [
        pytest.param(False, ["close_to_open broken"], id="defect"),
        pytest.param(
            True,
            ["close_to_open broken", "agent at iteration cap", "2 of 3 repeats count"],
            id="defect-and-hollow-level",
        ),
    ],
)
def test_capacity_marks_name_a_kept_defect(capped: bool, caveats: list[str]) -> None:
    """64 agents per node broke a promised check in every repeat, so its mark
    on each capacity chart is hollow and its caveats name the broken property,
    as the run page names why its point is hollow, while each level below it
    is solid with no caveat. With `capped`, only the 2 repeats there that
    broke the check count, so the level is hollow too, and the caveats name
    the defect first, then the cap, then why the level is hollow."""
    part = steady(fixture_defect(Runs(), capped))
    solid: list[tuple[float, bool, list[str]]] = [(n, False, []) for n in LEVELS[:-1]]
    for c in charts(part).values():
        assert [(p.x, p.hollow, p.caveats) for s in c.series for p in s.points] == [
            *solid,
            (64, True, caveats),
        ]


def test_capacity_grid_rings_a_level_that_fails_only_on_a_defect() -> None:
    """64 agents per node failed only on its broken promises, so its solid ring
    marks the first failing level, not a slow one, and the header's frontier
    and binding say it fails there."""
    part = steady(fixture_defect(Runs()))
    for c in charts(part).values():
        assert rings(c) == [(64, "failing")]
    (line,) = part.capacity
    assert (line.frontier, line.binding) == (
        (
            "last good 32 agents/node at 64 CPUs per rank; fails at 64: promised"
            " check, kept defect"
        ),
        (
            "fails at 64: promised check failed in 3 of 3 counted repeats, kept"
            " defect failed in 3 of 3 counted repeats"
        ),
    )


def test_capacity_grid_mixed_ring() -> None:
    """At 64 agents per node the second of three repeats fails the efficiency
    test, so 64 is mixed and takes a dashed ring, and 128, where every repeat
    fails it, takes the solid ring of the first slow level."""
    runs = Runs()
    found = []
    for n, rate, p50, p99 in zip(LEVELS[:-1], A_RATES, A_P50, A_P99, strict=False):
        found += level(runs, NFS, n, [rate] * 3, p50, p99)
    found += level(runs, NFS, 64, [2880, 2016, 2880], 24.0, 55)
    found += level(runs, NFS, 128, [3000] * 3, 26.0, 58)
    part = steady(found)
    for c in charts(part).values():
        assert rings(c) == [(64, "mixed"), (128, "slow")]
    (line,) = part.capacity
    assert " ".join(label for label, _, _ in line.strip) == (
        "1● 2● 4● 8● 16● 32● 64◑ 128✕"
    )
    assert line.strip[6] == ("64◑", "mixed", "64 agents/node: mixed (efficiency 1)")


def test_control_levels_take_no_ring() -> None:
    """The xfs control is mixed at 4 agents per node and slow at 8, as the
    NFS sweep is, yet only the NFS line has rings."""
    runs = Runs()
    found = [
        r
        for target in (NFS, XFS)
        for n, rates in (
            (1, [45] * 3),
            (2, [90] * 3),
            (4, [180, 120, 180]),
            (8, [100] * 3),
        )
        for r in level(runs, target, n, rates)
    ]
    part = steady(found)
    assert [(line.system, line.control) for line in part.capacity] == [
        (NFS, False),
        (XFS, True),
    ]
    assert [label for label, _, _ in part.capacity[1].strip] == ["1●", "2●", "4◑", "8✕"]
    for c in charts(part).values():
        shared, local = c.series
        assert [(p.x, p.ring) for p in shared.points if p.ring] == [
            (4, "mixed"),
            (8, "slow"),
        ]
        assert [p.ring for p in local.points] == [None] * 4


def test_think_sweep_charts_name_busy_time() -> None:
    """A sweep with 100 ms think time is judged on busy time: its agents pause
    for half the 60 s wall, and for a quarter of it at 8 agents, so its
    efficiency at 8 is 400 / (8 × 90) = 0.556 in busy steps/s, which the
    chart's title and formula name, while steps/s per node, linear from 0 since
    its 45 to 300 span is under 10 times, reads 300 / (8 × 45) = 0.83 of the
    ray. The rule pools each level's steps for its p99, so the p99 chart draws
    no bound and says why."""
    runs = Runs()
    found = []
    for n, steps in zip((1, 2, 4, 8), (45, 90, 180, 300), strict=True):
        for r, raws in level(runs, NFS, n, [steps] * 3, params={"think_ms": 100}):
            raws["steady"][0]["agent_think_ns"] = [
                60 * 10**9 // (4 if n == 8 else 2)
            ] * n
            found.append((r, raws))
    rate, eff, _, p99 = charts(steady(found)).values()
    assert (
        rate.title == "Steps/s per node · median of repeats · steps/s · linear from 0"
    )
    assert [(r.y0, r.y1) for r in rate.refs] == [(45, 360)]
    assert eff.title == (
        "Efficiency · busy steps/s ÷ (agents × 1-agent busy steps/s) · linear from 0"
    )
    assert eff.y.formula == (
        "steps / (wall − planned pauses) / (agents per node × R1), R1 = lower "
        "median of the counted level-1 repeats"
    )
    assert [round(p.median, 3) for p in eff.series[0].points] == [1, 1, 1, 0.556]
    assert (p99.refs, p99.footnotes) == (
        [],
        [
            f"{NFS}: no 2x 1-agent line, since the slowdown rule judges this "
            + "sweep's p99 pooled over each level's steps"
        ],
    )
    assert rings(p99) == [(8, "slow")]


def test_marks_and_coverage_follow_the_drawn_points() -> None:
    """At 2 agents per node each repeat ran 60 steps, under the 100 a p99
    needs, and at 4 none, so each chart's line is a slope or dots by the
    points it keeps. The lustre sweep has two levels, so no chart draws it and
    each names that as the reason lustre has no point."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, NFS, 2, [1] * 3),
        *level(runs, NFS, 4, [0] * 3),
        *level(runs, LUSTRE, 1, [45] * 3),
        *level(runs, LUSTRE, 2, [90] * 3),
    ]
    found_charts = charts(steady(found)).values()
    assert [(c.type, [s.form for s in c.series]) for c in found_charts] == [
        ("slope", ["slope"]),
        ("slope", ["slope"]),
        ("slope", ["slope"]),
        ("dots", ["dots"]),
    ]
    assert [
        (c.coverage.have, c.coverage.of, c.coverage.reasons) for c in found_charts
    ] == [
        (
            [NFS],
            [LUSTRE, NFS],
            {LUSTRE: "no agents-per-node sweep of 3 or more levels"},
        )
    ] * 4


def test_noisy_reference_draws_no_ring() -> None:
    """Level 1's rates of 40, 45, and 52 steps/s spread past the rule's 1.25,
    so the sweep states no frontier and no chart rings a level, though the
    linear ray still starts at level 1's median."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [40, 45, 52]),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 4, [180] * 3, 21.0, 70),
    ]
    part = steady(found)
    assert part.capacity[0].frontier == "noisy reference"
    found_charts = charts(part)
    assert [rings(c) for c in found_charts.values()] == [[]] * 4
    assert [(r.y0, r.y1) for r in found_charts["ops_per_s_per_node"].refs] == [
        (45, 180)
    ]


def test_sweep_whose_level_one_failed() -> None:
    """Every record of level 1 failed, so the sweep of 1, 2, and 8 agents per
    node has no held line and no reference: its header says so, its strip reads
    every tested level hollow and the untested 4 as not run, no chart draws a
    reference line of it, and the efficiency chart, which has no mark of it,
    says why."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3, status="failed"),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 8, [360] * 3),
    ]
    part = steady(found)
    (line,) = part.capacity
    assert (line.held, line.held_text) == ("held line not recorded", "")
    assert line.strip == [
        ("1◐", "hollow", "1 agent/node: hollow (0 of 3 repeats count)"),
        ("2◐", "hollow", "2 agents/node: hollow (no reference)"),
        ("4○", "not run", "4 agents/node: not run"),
        ("8◐", "hollow", "8 agents/node: hollow (no reference)"),
    ]
    rule = Ref(
        kind="bound",
        system=None,
        facet=None,
        held={},
        x0=1,
        y0=0.8,
        x1=8,
        y1=0.8,
        label="rule 0.8",
    )
    found_charts = charts(part).values()
    assert [c.refs for c in found_charts] == [[], [rule], [], []]
    assert [c.coverage.reasons for c in found_charts] == [
        {},
        {NFS: "no level of its sweep has a mark"},
        {},
        {},
    ]


def test_strip_words_name_failures_hollows_and_confounds() -> None:
    """Each tested level's words give the tests its counted repeats failed,
    with their counts, why it is hollow, or what it is confounded by: 2 fails
    one repeat's efficiency, 8 ran on another kernel than level 1, and 16 has
    two repeats."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, NFS, 2, [90, 60, 90]),
        *level(runs, NFS, 4, [180] * 3),
        *level(runs, NFS, 8, [360] * 3, kernel="6.9.0-1"),
        *level(runs, NFS, 16, [720] * 2),
    ]
    (line,) = steady(found).capacity
    assert [words for _, _, words in line.strip] == [
        "1 agent/node: pass",
        "2 agents/node: mixed (efficiency 1)",
        "4 agents/node: pass",
        "8 agents/node: pass (confounded: agent client differs: node_facts.kernel)",
        "16 agents/node: hollow (2 of 2 repeats count)",
    ]


def test_reference_lines_name_the_repeats_the_rule_counted() -> None:
    """Level 1 has four repeats, one of whose agents hit the iteration cap, so
    the rule counts three while the linear ray and the p99 bound take the
    median of all four, and those two charts say so."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        runs.steady(NFS, 1, 21 * MS, 30 * MS, 2700, 10**6, capped=True),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 4, [180] * 3),
    ]
    note = (
        f"{NFS}: reference lines from all 4 ok level-1 repeats; 3 of them count "
        "for the slowdown rule"
    )
    assert [c.footnotes for c in charts(steady(found)).values()] == [
        [note],
        [],
        [],
        [note],
    ]


def test_floored_and_zero_points_are_left_out() -> None:
    """A level whose repeats ran fewer than 100 steps has no p99 mark, and a
    level that ran none has no mark on the log axis of steps/s per node, each
    with its footnote. Efficiency, linear from 0, has no mark at 8 either: a
    repeat of no steps has no p99, so it does not count for the slowdown rule,
    which leaves the level hollow and without an efficiency."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 4, [1] * 3),
        *level(runs, NFS, 8, [0] * 3),
        *level(runs, NFS, 16, [20] * 3),
    ]
    rate, eff, _, p99 = charts(steady(found)).values()
    assert [p.x for p in rate.series[0].points] == [1, 2, 4, 16]
    assert rate.footnotes == ["A zero value has no mark on the log axis."]
    assert eff.y.scale == "linear"
    assert [p.x for p in eff.series[0].points] == [1, 2, 4, 16]
    assert [p.x for p in p99.series[0].points] == [1, 2, 16]
    assert p99.footnotes == ["p99 omitted: needs 100 ops per repeat; repeats have 0"]


def test_floored_level_one_draws_no_p99_bound() -> None:
    """Level 1's repeats ran 60, 60, and 90 steps, under the 100 a p99 needs,
    so the p99 chart draws no line at twice a 1-agent p99 that it leaves out,
    and its footnote names the fewest, while the linear ray still starts at
    the median 1 step/s."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [n] * 3)]
    found[2] = runs.steady(NFS, 1, 21 * MS, 30 * MS, 90, 10**6)
    rate, _, _, p99 = charts(steady(found)).values()
    assert [(r.label, r.y0, r.y1) for r in rate.refs] == [("linear", 1, 4)]
    assert [p.x for p in p99.series[0].points] == [2, 4]
    assert (p99.refs, p99.footnotes) == (
        [],
        ["p99 omitted: needs 100 ops per repeat; repeats have 60"],
    )


def test_nodes_sweep_cells_keep_the_step_latency_along_the_agents() -> None:
    """Beside an agents sweep of 1, 2, and 4 agents, a nodes sweep runs 4
    agents a rank on 1, 2, and 4 nodes. The capacity charts draw the agents
    sweep at 1 rank on 1 node, and the step latency along the agents still draws
    every cell, the nodes sweep's at 8 and 16 agents on 2 and 4 nodes too."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=range(k))
        for k in (1, 2, 4)
        for _ in range(3)
    ]
    part = steady(found)
    assert [
        [(p.x, p.ranks, p.nodes) for s in c.series for p in s.points]
        for c in charts(part).values()
    ] == [[(1, 1, 1), (2, 1, 1), (4, 1, 1)]] * 4
    (scale,) = [
        d.spec
        for d in part.support
        if isinstance(d.spec, ChartSpec)
        and d.spec.x.param == "agents_total"
        and d.spec.y.metric == "latency"
    ]
    assert scale.title.split(" · ")[0] == "Steady latency"
    assert scale.title.endswith(
        " · median of repeat p50, p90, p99, max · per op · linear from 0"
    )
    assert [
        (s.system, s.stat, s.lane, [(p.x, p.nodes) for p in s.points])
        for s in scale.series
    ] == [
        (NFS, stat, lane, points)
        for stat in ("p50", "p90", "p99", "max")
        for lane, points in [
            ("1/rank", [(1, 1)]),
            ("2/rank", [(2, 1)]),
            ("4/rank", [(4, 1), (8, 2), (16, 4)]),
        ]
    ]


def failed_above_one() -> Sweep:
    """An NFS sweep of 1, 2, and 4 agents per node whose every record at 2 and
    4 failed, so each capacity chart has one mark."""
    runs = Runs()
    return [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, NFS, 2, [90] * 3, status="failed"),
        *level(runs, NFS, 4, [180] * 3, status="failed"),
    ]


def test_capacity_charts_of_one_mark_keep_the_lead() -> None:
    """A mount that fails as agents grow leaves each capacity chart one mark,
    at 1 agent per node, and steps/s per node still leads the card."""
    part = steady(failed_above_one())
    assert isinstance(part.lead.spec, ChartSpec)
    assert part.lead.spec.title == (
        "Steps/s per node · median of repeats · steps/s · linear from 0"
    )
    assert [
        (c.type, [(p.x, p.median) for s in c.series for p in s.points])
        for c in charts(part).values()
    ] == [
        ("dots", [(1, 45)]),
        ("dots", [(1, 1)]),
        ("dots", [(1, 21 * MS)]),
        ("dots", [(1, 30 * MS)]),
    ]


@pytest.mark.parametrize(
    ("found", "why"),
    [
        pytest.param(
            lambda runs: [r for n in (1, 2) for r in level(runs, NFS, n, [45 * n] * 3)],
            "two levels",
            id="two-levels",
        ),
        pytest.param(
            lambda runs: [
                runs.steady(NFS, 16, 21 * MS, 30 * MS, 720 * 60, 10**6, hosts=range(n))
                for n in (1, 2, 4)
                for _ in range(3)
            ],
            "nodes sweep",
            id="nodes-sweep",
        ),
    ],
)
def test_without_a_capacity_sweep_the_card_keeps_its_scale_lead(
    found: Any, why: str
) -> None:
    """A steady card without an agents sweep of 3 or more levels, such as one
    of two levels or a sweep of nodes, leads with step latency and says why it
    draws no capacity chart."""
    part = steady(found(Runs()))
    assert part.capacity == []
    assert charts(part) == {}
    assert part.lead.spec.title.split(" · ")[0] == "Steady latency"
    assert part.lead.spec.type == ("slope" if why == "two levels" else "line")
    assert part.footnotes[0] == (
        "capacity grid omitted: no agents-per-node sweep of 3 or more levels"
    )


def test_two_sweeps_of_one_system_take_the_held_select() -> None:
    """Sweeps of share private and share tree on one system are held by the
    card's share select, private by default, though every level 1 record of
    the tree sweep failed, so its first cell is at 2 agents. Its header line
    counts the checks of its selected records only: a later attempt of the job
    of its first 2-agent record replaced an attempt that broke a promise."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    tree = {"share": "tree"}
    found += level(runs, NFS, 1, [45] * 3, params=tree, status="failed")
    for n in (2, 4):
        found += level(runs, NFS, n, [45 * n] * 3, params=tree)
    check = SemanticsCheck(
        property="atomic_replace", promised=False, checked=10, violations=2, example="x"
    )
    broke = check.model_copy(update={"promised": True})
    r, raws = found[12]
    found[12] = (r.model_copy(update={"job_id": "j", "semantics": [check]}), raws)
    old, _ = runs.steady(NFS, 2, 21 * MS, 30 * MS, 90 * 60, 10**6, params=tree)
    earlier = old.model_copy(
        update={
            "job_id": "j",
            "semantics": [broke],
            "started_at": r.started_at - timedelta(hours=1),
            "finished_at": r.finished_at - timedelta(hours=1),
        }
    )
    found.insert(0, (earlier, raws))
    part = steady(found)
    for c in charts(part).values():
        assert c.held == [
            Held(param="share", values=["private", "tree"], default="private")
        ]
        assert [s.held for s in c.series] == [{"share": "private"}, {"share": "tree"}]
    assert [line.hazards for line in part.capacity] == [
        None,
        (
            f"hazards on {NFS}: 0 promised violations; unpromised: atomic_replace 2 of 10 "
            "broken in agent.session at 1r·1n"
        ),
    ]


def test_each_card_draws_its_own_sweeps() -> None:
    """Sweeps at two durations are two cards, each drawing its own sweep."""
    runs = Runs()
    found = [
        r
        for seconds in (30.0, 60.0)
        for n in (1, 2, 4)
        for r in level(runs, NFS, n, [45 * n] * 3, params={"duration_s": seconds})
    ]
    s = summary(found)
    runs_ = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs_, s, "t").benchmarks if b.name == "agent.session"
    ]
    assert {p.id: len(p.capacity) for p in b.parts} == {
        "steady · duration_s 30.0": 1,
        "steady · duration_s 60.0": 1,
    }
    assert [
        [len(s.points) for s in c.series] for p in b.parts for c in charts(p).values()
    ] == [[3]] * 8


def test_only_the_card_with_capacity_charts_has_a_header() -> None:
    """Records whose startup phase comes before their steady phase hold cells
    of both phases. The steady card draws the capacity header of their sweep,
    and the startup card draws none."""
    runs = Runs()
    found = []
    for r, raws in (r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)):
        start = make_phase([(0, 10**9, 0, 1)], name="startup", started_at=r.started_at)
        found.append((r.model_copy(update={"phases": [start, *r.phases]}), raws))
    s = summary(found)
    runs_ = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs_, s, "t").benchmarks if b.name == "agent.session"
    ]
    assert {p.id: len(p.capacity) for p in b.parts} == {"startup": 0, "steady": 1}


def test_episode_cards_keep_the_entry_charts() -> None:
    """Records of 2 episodes hold a sweep of each steady episode, whose card
    draws latency lines along agents without a capacity header."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        for r, raws in level(runs, NFS, n, [45 * n] * 3, params={"episodes": 2}):
            phases = [
                r.phases[0].model_copy(update={"name": f"steady-{k}"}) for k in (0, 1)
            ]
            raw = {f"steady-{k}": raws["steady"] for k in (0, 1)}
            found.append((r.model_copy(update={"phases": phases}), raw))
    s = summary(found)
    assert [(row.phase, len(row.levels)) for row in s.capacity_surface] == [
        ("steady-0", 3),
        ("steady-1", 3),
    ]
    runs_ = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs_, s, "t").benchmarks if b.name == "agent.session"
    ]
    assert [
        (
            p.id,
            len(p.capacity),
            p.lead.spec.type,
            p.lead.spec.title.split(" · ")[0],
            p.lead.spec.title.split(" · ")[-3:],
        )
        for p in b.parts
    ] == [
        (
            "steady-0",
            0,
            "line",
            "Steady-0 latency",
            ["median of repeat p50, p90, p99, max", "per op", "linear from 0"],
        ),
        (
            "steady-1",
            0,
            "line",
            "Steady-1 latency",
            ["median of repeat p50, p90, p99, max", "per op", "linear from 0"],
        ),
    ]


def test_capacity_captions_use_the_cards_own_phase() -> None:
    """With plain `steady` and two steady episodes, each of their Dossier
    cards shows its own phase's difference from node-local and scaling captions. The
    startup and cleanup cards show neither."""
    runs = Runs()
    found = [
        sample
        for n in (1, 2)
        for _ in range(3)
        for sample in (
            runs.steady(NFS, n, 21_000_000, 42_000_000, n * 3_000, 60_000),
            runs.steady(XFS, n, 2_000_000, 5_000_000, n * 15_000, 60_000),
            runs.episodes(
                NFS,
                n,
                [
                    (20_000_000, 40_000_000, n * 3_000),
                    (30_000_000, 60_000_000, n * 1_980),
                ],
                60_000,
            ),
            runs.episodes(
                XFS,
                n,
                [
                    (2_000_000, 5_000_000, n * 15_000),
                    (5_000_000, 10_000_000, n * 12_000),
                ],
                60_000,
            ),
        )
    ]
    s = summary(found)
    runs_ = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs_, s, "t").benchmarks if b.name == "agent.session"
    ]
    assert {
        p.id: [
            line.partition(", step ")[2].partition(";")[0]
            if line.startswith("difference of ")
            else line.partition(" on ")[0]
            for line in p.captions
            if line.startswith(("difference of ", "agents per node"))
        ]
        for p in b.parts
    } == {
        "steady": [
            "p50: +19.0 ms at 1, +19.0 ms at 2 agents/node",
            "p99: +37.0 ms at 1, +37.0 ms at 2 agents/node",
            "agents per node",
            "agents per node",
        ],
        "steady-0": [
            "p50 in steady-0: +18.0 ms at 1, +18.0 ms at 2 agents/node",
            "p99 in steady-0: +35.0 ms at 1, +35.0 ms at 2 agents/node",
            "agents per node in steady-0",
            "agents per node in steady-0",
        ],
        "steady-1": [
            "p50 in steady-1: +25.0 ms at 1, +25.0 ms at 2 agents/node",
            "p99 in steady-1: +50.0 ms at 1, +50.0 ms at 2 agents/node",
            "agents per node in steady-1",
            "agents per node in steady-1",
        ],
        "startup": [],
        "cleanup": [],
    }


def dom(
    found: Sweep, search: str = "?view=bench&b=agent.session", *events: str
) -> list[Any]:
    """The nodes of the graphs page of `found` that its script draws at
    `search` after `events` fire, as `fake_dom.js` documents them."""
    s = summary(found)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    page = render_graphs(runs, s, "t")
    return list(walk(fake_dom.dom(page, "families", search, *events)))


def classed(nodes: list[Any], name: str) -> list[Any]:
    return [n for n in nodes if n["attrs"].get("class") == name]


@needs_node
def test_capacity_card_titles_a_failing_ring() -> None:
    """The ring of a level that failed only on a defect is titled `fails at 64`,
    and the readout at 64 names the broken property and the ring."""
    nodes = dom(fixture_defect(Runs()))
    grid = classed(nodes, "span6")[:4]
    for cell in grid:
        inner = list(walk(cell))
        assert [
            (n["attrs"]["class"], text(n))
            for n in inner
            if n["tag"] == "circle" and "ring" in n["attrs"]["class"]
        ] == [("ring failing", "fails at 64")]
        bands = [
            n["attrs"]["aria-label"] for n in inner if n["attrs"].get("class") == "hit"
        ]
        assert (
            "3 repeats, hollow: close_to_open broken, "
            "1 rank · 1 node · 1 rank/node · 64 agents/node, fails at 64)"
        ) in bands[-1]


@needs_node
def test_capacity_card_draws_its_header_and_grid() -> None:
    """The Dossier draws a header line per sweep, each strip level focusable
    and read by its words, then the four capacity charts, two by two, in order,
    with the cost and slowest-agent charts after them, and below them the
    counters table, the step p99 along the agents, and the op rate. The control's
    line is gray and dashed, the rule's 0.8 is drawn once, a ring
    titled `slow at 64` circles the shared 64 point in every chart, and the
    readout at 64 names agents per node and the ring. The lead keeps the
    selection's coverage line at its placement, and each other chart has its
    own."""
    nodes = dom(fixture_a(Runs()))
    (head,) = classed(nodes, "capacity")
    rows = classed(list(walk(head)), "chiprow")
    assert [text(r).split("held: ")[0] for r in rows] == [
        f" {NFS}",
        f" {XFS}node-local control",
    ]
    frontier = "between 32 and 64 agents/node at 64 CPUs per rank"
    assert [text(n) for n in walk(rows[0]) if n["tag"] == "span"][-2:] == [
        frontier,
        BINDING,
    ]
    levels = [n for n in walk(rows[0]) if n["attrs"].get("tabindex") == "0"]
    assert [(text(n), n["attrs"]["aria-label"]) for n in levels][-2:] == [
        ("32●", "32 agents/node: pass"),
        ("64✕", "64 agents/node: fail (efficiency 3)"),
    ]
    (summary_node,) = [n for n in walk(rows[0]) if n["tag"] == "summary"]
    assert text(summary_node) == HELD
    assert [text(n) for n in classed(list(walk(rows[0])), "note")] == [
        HELD_TEXT,
        BINDING,
    ]
    grid_titles = [
        "Steps/s per node",
        "Efficiency",
        "Steady p50",
        "Steady p99",
        "Difference from node-local at the same density",
        "Slowest agent ÷ median agent",
    ]
    assert [text(h) for h in nodes if h["tag"] == "h4"] == [
        *grid_titles,
        "Counters per level",
        "Steady latency",
        "Steady stragglers",
        "Steady op rate",
    ]
    assert (
        "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n, 4 agents · 1r·1n, "
        "8 agents · 1r·1n, 16 agents · 1r·1n, 32 agents · 1r·1n, 64 agents · 1r·1n: "
        "needs 2 working ranks per repeat; repeats have 1"
    ) in [text(n) for n in nodes if n["tag"] == "p"]
    grid = classed(nodes, "span6")
    assert [next(text(h) for h in walk(cell) if h["tag"] == "h4") for cell in grid] == [
        *grid_titles,
    ]
    assert [
        text(n) for n in walk(grid[0]) if n["tag"] == "summary" and text(n) == "Numbers"
    ] == []
    grid = grid[:4]
    assert [
        [text(n) for n in walk(cell) if n["attrs"].get("class") == "note"]
        for cell in grid
    ] == [["2 of 2 selected systems have this cell at 1r·1n"]] + [
        ["2 of 2 selected systems have this cell"]
    ] * 3
    for cell in grid:
        inner = list(walk(cell))
        assert [
            n["attrs"]["class"]
            for n in inner
            if n["tag"] == "polyline" and n["attrs"].get("class") != "ideal"
        ] == ["line l1", "line lmuted alt"]
        assert [
            (n["attrs"]["class"], text(n))
            for n in inner
            if n["tag"] == "circle" and "ring" in n["attrs"]["class"]
        ] == [("ring slow", "slow at 64")]
        bands = [
            n["attrs"]["aria-label"] for n in inner if n["attrs"].get("class") == "hit"
        ]
        assert bands[-1].startswith("64/node · 1r·1n: ")
        assert (
            "1 rank · 1 node · 1 rank/node · 64 agents/node, slow at 64)" in bands[-1]
        )
    efficiency = [
        text(n) for n in walk(grid[1]) if "end" in n["attrs"].get("class", "")
    ]
    assert efficiency.count("rule 0.8") == 1


@needs_node
def test_capacity_card_of_one_mark_draws_four_charts() -> None:
    """The Dossier draws all four capacity charts of a sweep whose every
    record above 1 agent per node failed. Its one level ran 1 agent, so the
    slowest-agent chart has no mark and is left out, and the card says why."""
    grid = classed(dom(failed_above_one()), "span6")
    assert [next(text(h) for h in walk(cell) if h["tag"] == "h4") for cell in grid] == [
        "Steps/s per node",
        "Efficiency",
        "Steady p50",
        "Steady p99",
    ]
    assert (
        "slowest-agent chart omitted: no level has a slowest-agent ratio, which "
        "needs 3 or more active agents"
    ) in steady(failed_above_one()).footnotes


@needs_node
def test_capacity_header_leaves_out_hidden_systems() -> None:
    """A hidden system's sweep has no header line."""
    nodes = dom(fixture_a(Runs()), f"?view=bench&b=agent.session&hide={XFS}")
    (head,) = classed(nodes, "capacity")
    assert [
        text(r).split("held: ")[0] for r in classed(list(walk(head)), "chiprow")
    ] == [f" {NFS}"]


@needs_node
def test_capacity_header_follows_the_card_picks() -> None:
    """Two NFS sweeps that differ only in `start_method`, whose short held lines
    read alike, each have a header line on the card, but the header shows only
    the line of the sweep that the capacity charts draw at the picked start
    method: `copy` by default, then `hardlink` when the reader picks it."""
    runs = Runs()
    found = [
        r
        for method in ("hardlink", "copy")
        for n in (1, 2, 4)
        for r in level(runs, NFS, n, [45 * n] * 3, params={"start_method": method})
    ]
    assert len(steady(found).capacity) == 2

    def starts(search: str) -> list[str]:
        (head,) = classed(
            dom(found, f"?view=bench&b=agent.session{search}"), "capacity"
        )
        notes = [text(n) for n in classed(list(walk(head)), "note")]
        return [w for note in notes for w in note.split(" · ") if w.endswith(" start")]

    assert starts("") == ["copy start"]
    assert starts("&pin:agent.session:steady:start_method=hardlink") == [
        "hardlink start"
    ]


@pytest.mark.integration
@needs_node
def test_capacity_card_marks_mixed_levels_and_a_missing_held_line() -> None:
    """A mixed level's ring is dashed, and a sweep without a held line names
    that in a warning chip in place of the held line's disclosure. Building and
    drawing its graphs page takes over 2 s on CI, so it runs with the integration
    tests."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3, status="failed"),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 4, [180] * 3),
        *level(runs, LUSTRE, 1, [45] * 3),
        *level(runs, LUSTRE, 2, [90, 60, 90]),
        *level(runs, LUSTRE, 4, [180] * 3),
    ]
    check = SemanticsCheck(
        property="atomic_replace", promised=False, checked=4, violations=1, example="x"
    )
    r, raws = found[-1]
    found[-1] = (r.model_copy(update={"semantics": [check]}), raws)
    nodes = dom(found)
    (head,) = classed(nodes, "capacity")
    assert [text(n) for n in walk(head) if n["attrs"].get("class") == "chip warn"] == [
        "held line not recorded"
    ]
    assert [n["tag"] for n in walk(head) if n["tag"] == "summary"] == ["summary"]
    assert (
        f"hazards on {LUSTRE}: 0 promised violations; unpromised: atomic_replace 1 of 4 "
        "broken in agent.session at 1r·1n"
    ) in [text(n) for n in walk(head) if n["attrs"].get("class") == "note"]
    assert {
        (n["attrs"]["class"], text(n))
        for n in nodes
        if n["tag"] == "circle" and "ring" in n["attrs"]["class"]
    } == {("ring mixed", "mixed")}


@needs_node
def test_selection_outside_the_sweeps_keeps_the_grid_first() -> None:
    """A card that leads with capacity charts draws them first also when the
    selection is a cell that only a support chart draws, such as one level
    outside every sweep."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += level(runs, XFS, 8, [300] * 3, 2.0, 3.0)
    search = "?view=bench&b=agent.session&pin:agent.session:steady:agents_per_rank=8"
    nodes = dom(found, search)
    assert [text(h) for h in nodes if h["tag"] == "h4"] == [
        "Steps/s per node",
        "Efficiency",
        "Steady p50",
        "Steady p99",
        "Slowest agent ÷ median agent",
        "Counters per level",
        "Steady latency",
        "Steady stragglers",
        "Steady op rate",
    ]
    assert (
        "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n, 4 agents · 1r·1n, "
        "8 agents · 1r·1n: needs 2 working ranks per repeat; repeats have 1"
    ) in [text(n) for n in nodes if n["tag"] == "p"]


@needs_node
def test_agents_slope_note_skips_the_working_rank_rule() -> None:
    """One rank does work at both levels, so a line along ranks would have no
    change note. The agents sweep compares 1 and 4 agents on that rank, and its
    note gives the ratio of each latency statistic's medians."""
    runs = Runs()
    found = level(runs, NFS, 1, [500] * 3) + level(runs, NFS, 4, [1800] * 3)
    nodes = dom(found)
    lead = next(n for n in nodes if n["tag"] == "figure")
    assert [text(n).strip() for n in classed(list(walk(lead)), "slopes")] == [
        f"{NFS} p50 ×1 · p90 ×0.28 · p99 ×1 · max ×0.28 · 1 to 4 agents · flat is ideal"
    ]
    assert [text(n) for n in nodes if n["tag"] == "h4"] == [
        "Steady latency",
        "Steady op rate",
        "Steady stragglers",
    ]
    assert (
        "rank spread omitted at 1 agent · 1r·1n, 4 agents · 1r·1n: needs 2 working "
        "ranks per repeat; repeats have 1"
    ) in [text(n) for n in nodes if n["tag"] == "p"]
    assert [text(n) for n in classed(nodes, "note") if text(n).startswith("p50 ●")] == [
        "p50 ● · p90 ◆ · p99 ▲ · max ✕, each the median over repeats"
    ]
