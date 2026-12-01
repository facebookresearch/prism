# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The support charts of the capacity card: the difference from node-local at the same
density, CPU against the node, CPU pressure, the slowest agent, step time by
part, the counters of each level, and steps/s along a nodes sweep."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.node import needs_node
from test_agent_cost import NFS, STABLE_64, XFS, Raws, Runs, Sweep
from test_capacity_card import (
    MS,
    charts,
    dom,
    failed_above_one,
    fixture_a,
    level,
    steady,
    summary,
)
from test_capacity_surface import with_cpu
from test_graphs_page import graphs_view, text, walk

from prism_bench.cli import main
from prism_bench.dashboard.chart_rules import (
    ChartSpec,
    CounterRow,
    Ref,
)
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import GraphPart, render_graphs
from prism_bench.record import (
    ClientCounters,
    NodeCounters,
    RunRecord,
    SemanticsCheck,
    raw_file_name,
    write_record,
    write_side_file,
)

SECOND = 10**9


def support(part: GraphPart, kind: str) -> Any:
    """The one support chart of `part` of type `kind`."""
    (found,) = [d.spec for d in part.support if d.spec.type == kind]
    return found


def bound(y: float, x1: float, label: str) -> Ref:
    """A chart-wide bound at `y` from 1 agent per node to `x1`."""
    return Ref(
        kind="bound",
        system=None,
        facet=None,
        held={},
        x0=1,
        y0=y,
        x1=x1,
        y1=y,
        label=label,
    )


def with_node(
    found: Sweep, busy: dict[int, float], some_us: dict[int, int] | None
) -> Sweep:
    """Return `found` with node 0 busy `busy[agents]` percent of its CPUs and
    some task waiting `some_us[agents]` µs of the phase's 60 s for a CPU, or
    with no pressure reading when `some_us` is None."""
    out = []
    for r, raws in found:
        (phase,) = r.phases
        agents = r.params["agents_per_rank"]
        counters = NodeCounters(
            node=0,
            cpu_busy_pct=busy[agents],
            net=None,
            mem_used_bytes=None,
            cpu_some_us=None if some_us is None else some_us[agents],
            interval_ns=60 * SECOND,
        )
        phase = phase.model_copy(update={"node_counters": [counters]})
        out.append((r.model_copy(update={"phases": [phase]}), raws))
    return out


def cpu_sweep(some_us: dict[int, int] | None) -> Sweep:
    """An NFS sweep of 1, 2, and 4 agents per node at 100 steps/s per agent,
    each step 17.5 ms of agent CPU, so the agents take 1.75n cores, 1.5625n
    percent of the node's 112 CPUs, at n agents, while the node is busy 10n percent."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [100 * n] * 3)]
    return with_node(with_cpu(found, 17.5, 50), {1: 10, 2: 20, 4: 40}, some_us)


def test_cost_ladder_points() -> None:
    """Each level of the NFS sweep costs its step p50 and p99 minus the xfs
    control's at the same agents per node, 2 and 3 ms, a filled line of p50
    and an open line of p99. Every cost is above 0 within 10 times, so the
    axis is linear through 0 with the line at 0, and the first slow level, 64,
    is ringed. The control has no line of its own, and the coverage says
    why."""
    (cost,) = charts(steady(fixture_a(Runs())), ("cost",)).values()
    assert cost.title == (
        "Difference from node-local at the same density · shared minus node-local · "
        "filled: p50 · open: p99 · linear through 0"
    )
    assert [(s.system, s.lane, s.open) for s in cost.series] == [
        (NFS, "p50", False),
        (NFS, "p99", True),
    ]
    assert [[(p.x, p.median) for p in s.points] for s in cost.series] == [
        [(1, 19 * MS), (2, 19 * MS), (4, 19 * MS), (8, 19.2 * MS), (16, 19.5 * MS),
         (32, 20 * MS), (64, 22 * MS)],
        [(1, 27 * MS), (2, 28 * MS), (4, 30 * MS), (8, 32 * MS), (16, 37 * MS),
         (32, 47 * MS), (64, 52 * MS)],
    ]  # fmt: skip
    assert [[p.x for p in s.points if p.ring == "slow"] for s in cost.series] == [
        [64],
        [64],
    ]
    assert (cost.y.unit, cost.y.scale, cost.y.lo, cost.y.hi) == (
        "ns",
        "linear",
        0,
        52 * MS,
    )
    assert (cost.y.direction, cost.y.derived, cost.y.formula) == (
        "lower",
        True,
        "shared cell's median − node-local cell's median, same agents per node",
    )
    assert cost.refs == [bound(0.0, 64, "same as node-local")]
    assert cost.coverage.reasons == {XFS: "the node-local control of each cost"}


def test_cost_ladder_states() -> None:
    """The xfs control's step p50 is 30 ms at 2 agents per node, above the NFS
    21 ms, so the cost there is -9 ms and the axis runs below 0, linear though
    the costs above 0 span more than 10 times, from 1 ms at 1 agent. The NFS
    client was busy at 2, which that cost names and which leaves it solid.
    Its two repeats at 4 leave that cost hollow, and at 8 the NFS records ran
    on another kernel, which confounds the pair, so that cost is hollow too,
    each naming why. A level without a control cell has no cost, and a run
    without any has no cost chart."""
    runs = Runs()
    found = []
    for n in (1, 2, 4, 8, 16):
        kernel = "6.9.0-1" if n == 8 else None
        found += level(runs, NFS, n, [45 * n] * 3, kernel=kernel, busy=n == 2)
    for n, repeats, p50 in ((1, 3, 20.0), (2, 3, 30.0), (4, 2, 2.0), (8, 3, 2.0)):
        found += level(runs, XFS, n, [500 * n] * repeats, p50, 40.0 if n == 2 else 3.0)
    (cost,) = charts(steady(found), ("cost",)).values()
    shared, _ = cost.series
    assert [(p.x, p.median, p.hollow, p.caveats) for p in shared.points] == [
        (1, MS, False, []),
        (2, -9 * MS, False, ["shared: busy client in 3 of 3 repeats"]),
        (4, 19 * MS, True, ["node-local: 2 of 2 repeats count"]),
        (
            8,
            19 * MS,
            True,
            [
                "agent client differs: node_facts.kernel",
                "shared: agent client differs: node_facts.kernel",
            ],
        ),
    ]
    assert (cost.y.scale, cost.y.lo, cost.title.endswith("linear through 0")) == (
        "linear",
        -10 * MS,
        True,
    )
    assert cost.refs == [bound(0.0, 16, "same as node-local")]
    alone = steady([r for r in found if r[0].target.fs_type == "nfs4"])
    assert charts(alone, ("cost",)) == {}
    assert (
        "cost chart omitted: no level has a cost over a node-local cell"
        in alone.footnotes
    )


def test_cost_ladder_zero_stays_linear() -> None:
    """A cost of 0 at 1 agent per node keeps the axis linear through 0 with its
    0 line, though the costs above 0 span more than 10 times. A second shared
    system, whose share has no node-local cell, has no cost, and the coverage
    says so apart from the control's."""
    other = "nfs4:/mnt/other"
    runs = Runs()
    found = []
    for n, ms in ((1, 2.0), (2, 3.0), (4, 190.0)):
        found += level(runs, NFS, n, [45 * n] * 3, ms, ms + 110)
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
        found += level(runs, other, n, [45 * n] * 3, params={"share": "tree"})
    (cost,) = charts(steady(found), ("cost",)).values()
    (p50,) = [s for s in cost.series if (s.system, s.lane) == (NFS, "p50")]
    assert [p.median for p in p50.points] == [0, MS, 188 * MS]
    assert (cost.y.scale, cost.refs) == (
        "linear",
        [bound(0.0, 4, "same as node-local")],
    )
    assert cost.coverage.reasons == {
        XFS: "the node-local control of each cost",
        other: "no level of its sweep has a mark",
    }


def test_cost_of_two_controls() -> None:
    """With an ext4 and an xfs control at every level, a cost is over the
    first by node-local target, ext4, both on the chart and in the capacity
    surface's level."""
    ext4 = "ext4:/scratch"
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        found += level(runs, NFS, n, [45 * n] * 3)
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
        found += level(runs, ext4, n, [500 * n] * 3, 5.0, 6.0)
    part = steady(found)
    (cost,) = charts(part, ("cost",)).values()
    assert [p.median for p in cost.series[0].points] == [16 * MS] * 3
    (shared,) = [r for r in summary(found).capacity_surface if r.target_label == NFS]
    assert [s.cost_p50_ns for s in shared.levels] == [16 * MS] * 3


def test_cost_ladder_log_axis() -> None:
    """Costs of 1 ms at 1 and 2 agents per node and 189 ms at 4, all above 0
    and spanning more than 10 times, sit on a log axis, which has no 0 line.
    The NFS repeats at 4 have a step p50 of 190, 191, and 192 ms and a p99 of
    300, 301, and 302 ms, so those costs run from 188 to 190 ms and from 297
    to 299 ms."""
    runs = Runs()
    found = []
    for n, p50s in ((1, [3.0] * 3), (2, [3.0] * 3), (4, [190.0, 191.0, 192.0])):
        for p50 in p50s:
            found += level(runs, NFS, n, [45 * n], p50, p50 + 110)
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
    (cost,) = charts(steady(found), ("cost",)).values()
    assert [[(p.median, p.min, p.max) for p in s.points] for s in cost.series] == [
        [(MS, MS, MS), (MS, MS, MS), (189 * MS, 188 * MS, 190 * MS)],
        [
            (110 * MS, 110 * MS, 110 * MS),
            (110 * MS, 110 * MS, 110 * MS),
            (298 * MS, 297 * MS, 299 * MS),
        ],
    ]
    assert (cost.y.scale, cost.refs) == ("log", [])
    assert cost.title.endswith(" · log")


def test_cost_ladder_floor() -> None:
    """The p99 of a step needs 100 steps in every repeat. With 60 steps a
    repeat in the xfs control's cells, the cost chart draws the p50 cost at
    each level and no p99 cost, and says why, whether the NFS cells hold 60
    steps a repeat too or 45 a second for 60 s."""
    for nfs_rate in (lambda n: 1, lambda n: 45 * n):
        runs = Runs()
        found = []
        for n in (1, 2, 4):
            found += level(runs, NFS, n, [nfs_rate(n)] * 3)
            found += level(runs, XFS, n, [1] * 3, 2.0, 3.0)
        (cost,) = charts(steady(found), ("cost",)).values()
        assert [[(p.x, p.median) for p in s.points] for s in cost.series] == [
            [(1, 19 * MS), (2, 19 * MS), (4, 19 * MS)],
            [],
        ]
        assert cost.footnotes == [
            "p99 omitted: needs 100 ops per repeat; repeats have 60"
        ]


def test_cost_ladder_p50_floor() -> None:
    """The p50 of a step needs 2 steps in every repeat, so the NFS level of
    one step a repeat, at 4 agents per node, has neither cost, and the chart
    says why. When every NFS level has one step a repeat, no cost has a mark,
    and the card leaves the chart out and names the p50's floor."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
        if n < 4:
            found += level(runs, NFS, n, [45 * n] * 3)
    found += [runs.steady(NFS, 4, 21 * MS, 30 * MS, 1, 10**6) for _ in range(3)]
    (cost,) = charts(steady(found), ("cost",)).values()
    assert [[p.x for p in s.points] for s in cost.series] == [[1, 2], [1, 2]]
    assert cost.footnotes == [
        "p50 omitted: needs 2 ops per repeat; repeats have 1",
        "p99 omitted: needs 100 ops per repeat; repeats have 1",
    ]
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
        found += [runs.steady(NFS, n, 21 * MS, 30 * MS, 1, 10**6) for _ in range(3)]
    part = steady(found)
    assert charts(part, ("cost",)) == {}
    assert (
        "cost chart omitted: p50 needs 2 ops per repeat; repeats have 1"
        in part.footnotes
    )


def test_cpu_panel_denominators() -> None:
    """The CPU chart draws the node's busy share, filled, and the agents' own
    CPU, open, both as percent of the node's 112 CPUs, linear from 0 to at
    least 100, though they span 25.6 times, and the pressure chart the share of
    time some task waited, 12 s
    of 60 at 4 agents, still linear though it spans 20 times."""
    some = {1: 600_000, 2: 3_000_000, 4: 12_000_000}
    found = charts(steady(cpu_sweep(some)), ("cpu", "cpu_pressure_pct")).values()
    cpu, pressure = found
    assert cpu.title == (
        "CPU · % of the node's CPUs · filled: whole node · open: agents · linear from 0"
    )
    assert [
        (s.system, s.lane, s.open, [p.median for p in s.points]) for s in cpu.series
    ] == [
        (NFS, "whole node", False, [10, 20, 40]),
        (NFS, "agents", True, [1.5625, 3.125, 6.25]),
    ]
    assert (cpu.y.unit, cpu.y.scale, cpu.y.lo, cpu.y.hi) == ("%", "linear", 0, 100)
    assert (cpu.y.derived, cpu.y.formula) == (False, None)
    assert pressure.title == (
        "CPU pressure · % of time some task of the node waited for a CPU · linear "
        "from 0"
    )
    assert [p.median for p in pressure.series[0].points] == [1, 5, 20]
    assert (pressure.y.unit, pressure.y.scale, pressure.y.hi) == ("%", "linear", 100)


def test_cpu_share_has_no_better_side_and_pressure_lower_is_better() -> None:
    """The capacity card's CPU chart plots each level's share of the node's CPUs
    in percent, a diagnostic where neither side is better, and its pressure chart
    each level's share of time some task waited for a CPU, where lower is
    better."""
    some = {1: 600_000, 2: 3_000_000, 4: 12_000_000}
    found = charts(steady(cpu_sweep(some)), ("cpu", "cpu_pressure_pct")).values()
    assert [(c.y.metric, c.y.unit, c.y.direction) for c in found] == [
        ("cpu", "%", "none"),
        ("cpu_pressure_pct", "%", "lower"),
    ]


def test_cpu_pressure_omitted() -> None:
    """Records whose kernel gave no pressure stall information draw the CPU
    chart but no pressure chart, and records without any CPU reading draw
    neither, each saying why."""
    part = steady(cpu_sweep(None))
    assert list(charts(part, ("cpu", "cpu_pressure_pct"))) == ["cpu"]
    pressure = (
        "CPU pressure chart omitted: not recorded, as on a kernel without "
        "pressure stall information"
    )
    assert pressure in part.footnotes
    bare = steady(fixture_a(Runs()))
    assert charts(bare, ("cpu", "cpu_pressure_pct")) == {}
    assert {
        "CPU chart omitted: CPU not recorded by these records",
        pressure,
    } <= set(bare.footnotes)


def test_slowest_agent_panel() -> None:
    """One agent ran half the median agent's steps at 4 agents per node, the
    rule's 0.5, and a fiftieth at 8, so 8 is the first slow level. The axis is
    linear from 0 to 1 though the ratios span 25 times and none reaches 1.
    Levels of 1 and 2 agents have no mark, since the test does not apply
    there."""
    runs = Runs()
    found = [r for n in (1, 2, 4, 8) for r in level(runs, NFS, n, [45 * n] * 3)]
    for i, (r, raws) in enumerate(found[-6:], len(found) - 6):
        doc = dict(raws["steady"][0])
        cut = 2 if r.params["agents_per_rank"] == 4 else 50
        doc["agent_ops"] = [doc["agent_ops"][0] // cut, *doc["agent_ops"][1:]]
        found[i] = (r, {"steady": [doc]})
    (slowest,) = charts(steady(found), ("slowest_ratio",)).values()
    assert slowest.title == "Slowest agent ÷ median agent · steps · linear from 0"
    assert [(p.x, p.median, p.ring) for p in slowest.series[0].points] == [
        (4, 0.5, None),
        (8, 0.02, "slow"),
    ]
    assert (slowest.y.unit, slowest.y.scale, slowest.y.hi) == ("×", "linear", 1)
    assert (slowest.y.derived, slowest.y.formula) == (
        True,
        "slowest agent's steps / median agent's steps",
    )
    assert slowest.refs == [bound(0.5, 8, "rule 0.5")]
    assert slowest.footnotes == [
        (
            "A level of fewer than 3 active agents has no mark, since the "
            "slowest-agent test does not apply there."
        )
    ]


def test_slowest_agent_panel_without_few_agents() -> None:
    """Every record of 1 and 2 agents per node failed, so no level of the
    slowest-agent chart has fewer than 3 active agents and it has no
    footnote."""
    runs = Runs()
    found = [
        r
        for n in (1, 2, 4, 8)
        for r in level(runs, NFS, n, [45 * n] * 3, status="failed" if n < 4 else "ok")
    ]
    (slowest,) = charts(steady(found), ("slowest_ratio",)).values()
    assert ([p.x for p in slowest.series[0].points], slowest.footnotes) == (
        [4, 8],
        [],
    )


def parts_sweep(runs: Runs, rates: list[int], slow: dict[str, float]) -> Sweep:
    """An NFS sweep of 1, 2, 4, and 8 agents per node at `rates`, each step
    5 ms of lstat_pass and 10 ms of search, or `slow` at 8."""
    parts = {"lstat_pass": 5.0, "search": 10.0}
    return [
        r
        for n, rate in zip((1, 2, 4, 8), rates, strict=True)
        for r in level(runs, NFS, n, [rate] * 3, parts=slow if n == 8 else parts)
    ]


def test_step_parts_at_last_good_and_first_slow() -> None:
    """The sweep slows at 8 agents per node, so each part's row joins its mean
    time per step at 4, open, to its time at 8, filled, with the change."""
    found = parts_sweep(Runs(), [45, 90, 180, 100], {"lstat_pass": 8.0, "search": 15.0})
    parts = support(steady(found), "parts")
    assert (parts.type, parts.title, parts.x.unit, parts.x.scale) == (
        "parts",
        "Step time by part · mean per step · log",
        "ns",
        "log",
    )
    assert (parts.x.lo, parts.x.hi, parts.coverage.reasons) == (5 * MS, 15 * MS, {})
    assert (parts.panels, parts.levels, parts.footnotes) == (
        ["lstat_pass", "search"],
        ["last good level, else level 1", "first slow level, else the highest"],
        [],
    )
    assert [
        (r.panel, r.label, r.note, [(m.stat, m.value, m.open) for m in r.marks])
        for r in parts.rows
    ] == [
        (
            "lstat_pass",
            NFS,
            "+60%",
            [("4 agents/node", 5 * MS, True), ("8 agents/node", 8 * MS, False)],
        ),
        (
            "search",
            NFS,
            "+50%",
            [("4 agents/node", 10 * MS, True), ("8 agents/node", 15 * MS, False)],
        ),
    ]


def test_step_part_change_rounds_as_the_pair_change() -> None:
    """lstat_pass falls from 5 to 4.98 ms per step, -0.4%, and reads `0%`, never
    `-0%`, and search rises from 10 to 10.25 ms, exactly +2.5%, and reads `+3%`,
    as the pair chart rounds a change."""
    slow = {"lstat_pass": 4.98, "search": 10.25}
    parts = support(steady(parts_sweep(Runs(), [45, 90, 180, 100], slow)), "parts")
    assert [(r.panel, r.note) for r in parts.rows] == [
        ("lstat_pass", "0%"),
        ("search", "+3%"),
    ]


def test_step_parts_without_a_first_slow_level() -> None:
    """A sweep that never slows, one whose level 1 broke a promise, so it failed
    only on a defect and has no last good level, and one whose level 8 broke a
    promise at a linear rate, each mark level 1 and the highest level and say
    so, since a level that failed only on a defect slowed nothing. A part that
    took no time has no mark, and the footnote that says so is given once."""
    runs = Runs()
    calm = parts_sweep(
        runs, [45, 90, 180, 360], {"lstat_pass": 5.0, "note": 0.0, "peer": 0.0}
    )
    parts = support(steady(calm), "parts")
    assert [(r.panel, [m.stat for m in r.marks]) for r in parts.rows] == [
        ("lstat_pass", ["1 agent/node", "8 agents/node"]),
        ("search", ["1 agent/node"]),
    ]
    assert parts.footnotes == [
        f"{NFS}: no first slow level, so level 1 and the highest level",
        "A part with no time has no mark on the log axis.",
    ]
    broke = SemanticsCheck(
        property="atomic_replace", promised=True, checked=10, violations=2, example="x"
    )
    found = parts_sweep(Runs(), [45, 90, 180, 360], {"lstat_pass": 5.0})
    found[:3] = [(r.model_copy(update={"semantics": [broke]}), d) for r, d in found[:3]]
    parts = support(steady(found), "parts")
    assert [m.stat for m in parts.rows[0].marks] == ["1 agent/node", "8 agents/node"]
    assert parts.footnotes == [
        f"{NFS}: no last good or first slow level, so level 1 and the highest level"
    ]
    found = parts_sweep(Runs(), [45, 90, 180, 360], {"lstat_pass": 8.0})
    found[9:] = [(r.model_copy(update={"semantics": [broke]}), d) for r, d in found[9:]]
    parts = support(steady(found), "parts")
    assert [m.stat for m in parts.rows[0].marks] == ["1 agent/node", "8 agents/node"]
    assert parts.footnotes == [
        f"{NFS}: no first slow level, so level 1 and the highest level"
    ]


def test_step_parts_without_a_reference() -> None:
    """Level 1 has 2 repeats, so the sweep states neither a last good nor a
    first slow level, and the footnote names both."""
    runs = Runs()
    found = [
        r
        for n, rate in zip((1, 2, 4, 8), (45, 90, 180, 360), strict=True)
        for r in level(
            runs, NFS, n, [rate] * (2 if n == 1 else 3), parts={"lstat_pass": 5.0}
        )
    ]
    parts = support(steady(found), "parts")
    assert [m.stat for m in parts.rows[0].marks] == ["1 agent/node", "8 agents/node"]
    assert parts.footnotes == [
        f"{NFS}: no last good or first slow level, so level 1 and the highest level"
    ]


def test_step_parts_of_a_failed_level() -> None:
    """Every record at 8 agents per node failed, so the highest level has no
    cell and each part's row holds level 1 alone, with no change. Records
    without step parts draw no parts chart and say why."""
    runs = Runs()
    found = [
        r
        for n, rate in zip((1, 2, 4, 8), (45, 90, 180, 360), strict=True)
        for r in level(
            runs,
            NFS,
            n,
            [rate] * 3,
            parts={"lstat_pass": 5.0},
            status="failed" if n == 8 else "ok",
        )
    ]
    parts = support(steady(found), "parts")
    assert [(r.panel, [m.stat for m in r.marks], r.note) for r in parts.rows] == [
        ("lstat_pass", ["1 agent/node"], "")
    ]
    assert "step time by part omitted: no step parts recorded" in (
        steady(fixture_a(Runs())).footnotes
    )


def test_counters_table() -> None:
    """The counters table has a row per level of the sweep with its cell's
    voluntary switches and client RPCs per second, its agents' CPU per step,
    and the most throttled time of any rank over the phase, `-` for the wire
    RPCs per op, which these records do not hold, and the sweep's signals
    under it. Each column names its unit."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        cpu = {**STABLE_64, "throttled_local_us": 1500 * n}
        found += level(runs, NFS, n, [100 * n] * 3, cpu=cpu)
    found = with_cpu(found, 17.5, 50)
    for i, (r, raws) in enumerate(found):
        (phase,) = r.phases
        rpcs = ClientCounters(
            node=0, op_class="metadata", rpc_ops=600, interval_ns=60 * SECOND
        )
        phase = phase.model_copy(update={"client": [rpcs]})
        found[i] = (r.model_copy(update={"phases": [phase]}), raws)
    table = support(steady(found), "counters")
    assert table.columns == [
        "agents/node",
        "switches/step",
        "client RPCs/s",
        "wire RPCs/op",
        "agents' CPU/step",
        "throttled in phase (most of any rank)",
    ]
    assert table.rows == [
        CounterRow(
            system=NFS,
            label=NFS,
            values=[str(n), "50.0", "10.0", "-", "17.5 ms", throttled],
        )
        for n, throttled in ((1, "1.50 ms"), (2, "3.00 ms"), (4, "6.00 ms"))
    ]
    assert table.footnotes == [
        (
            f"{NFS}: observed from 1 to 4 agents/node (not causes): no per-step value "
            "moved 1.25x or more"
        )
    ]


def test_counters_without_signals() -> None:
    """Every record above 1 agent per node failed, so the sweep has one solid
    level and no signals, and its table has its one row and no footnote."""
    table = support(steady(failed_above_one()), "counters")
    assert ([r.values[0] for r in table.rows], table.footnotes) == (["1"], [])


def test_counters_name_each_sweep_by_its_held_values() -> None:
    """Sweeps of share private and share tree on one system each have a row
    per level, named by the share that tells them apart."""
    runs = Runs()
    found = [
        r
        for share in ("private", "tree")
        for n in (1, 2, 4)
        for r in level(runs, NFS, n, [45 * n] * 3, params={"share": share})
    ]
    table = support(steady(found), "counters")
    assert [(r.label, r.values[0]) for r in table.rows] == [
        (f"{NFS} · {share}", str(n)) for share in ("private", "tree") for n in (1, 2, 4)
    ]


def test_steps_across_nodes() -> None:
    """Beside an agents sweep, a nodes sweep runs 4 agents a rank on 1 and 2
    nodes at 180 steps/s a rank. Its chart draws both levels, since a nodes
    sweep needs no third, steps/s against the nodes,
    each tick naming the ranks and the agents per node, with the ray from the
    one-node rate, and its caption gives the sweep's result in agents. A card
    without a nodes sweep says so."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=range(k))
        for k in (1, 2)
        for _ in range(3)
    ]
    part = steady(found)
    (d,) = [
        d
        for d in part.support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "nodes"
    ]
    nodes = d.spec
    assert isinstance(nodes, ChartSpec)
    assert nodes.title == (
        "Steps/s across nodes · median of repeats · steps/s · linear from 0"
    )
    assert (nodes.x.values, nodes.x.ticks, nodes.x.title) == (
        [1, 2],
        ["1 node · 1 rank\n4 agents/node", "2 nodes · 2 ranks\n4 agents/node"],
        "Nodes, log2 (1 rank per node)",
    )
    assert [(p.x, p.median, p.nodes) for p in nodes.series[0].points] == [
        (1, 180, 1),
        (2, 360, 2),
    ]
    assert [(r.kind, r.x0, r.y0, r.x1, r.y1) for r in nodes.refs] == [
        ("ideal", 1, 180, 2, 360)
    ]
    assert d.caption == (
        f"{NFS}: at least 8 agents on this filesystem (2 nodes at 4 agents/node; "
        "4 nodes not run) at 64 CPUs per rank"
    )
    # An agents sweep states no result in agents, so its charts have no caption.
    assert {
        d.caption
        for d in part.support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "agents_per_node"
    } == {""}
    assert "agents across nodes chart omitted: no nodes sweep" in (
        steady(fixture_a(Runs())).footnotes
    )


def test_steps_across_nodes_without_an_agents_sweep() -> None:
    """The records have no agents sweep, so the card takes the entry's own
    charts and keeps steps/s across nodes ahead of its support charts. It
    draws 180, 360, and 720 steps/s at 1, 2, and 4 nodes with 4 agents per
    node and 3 repeats at each node count."""
    runs = Runs()
    found = [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=range(k))
        for k in (1, 2, 4)
        for _ in range(3)
    ]
    part = steady(found)
    assert [d.spec.id for d in part.support] == [
        "agent.session:steady:ops_per_s:nodes",
        "agent.session:steady:rank_spread:agents_total:spread",
        "agent.session:steady:stragglers",
        "agent.session:steady:slowest_ratio:agents_total:spread",
        "agent.session:steady:dots:ops_per_s:none",
    ]
    drawn = part.support[0]
    nodes = drawn.spec
    assert isinstance(nodes, ChartSpec)
    assert nodes.title == (
        "Steps/s across nodes · median of repeats · steps/s · linear from 0"
    )
    assert nodes.x.values == [1, 2, 4]
    assert [(p.x, p.median, p.nodes) for p in nodes.series[0].points] == [
        (1, 180, 1),
        (2, 360, 2),
        (4, 720, 4),
    ]
    assert drawn.caption == (
        "nfs4:/mnt/shared: at least 16 agents on this filesystem (4 nodes at "
        "4 agents/node; 8 nodes not run) at 64 CPUs per rank"
    )
    assert part.footnotes == [
        "capacity grid omitted: no agents-per-node sweep of 3 or more levels",
        (
            "difference from node-local along nodes omitted: "
            "no node-local cell in the records"
        ),
        "step time by part along nodes omitted: no scale panel with step parts",
        "probe group omitted: one probe level in the records",
        "checks omitted: the records hold no semantics rows",
    ]


def test_steps_across_nodes_omission_without_either_sweep() -> None:
    """With 1 and 2 agents on 1 node, the card draws the step rate dots
    and says why it omits both the capacity grid and the steps/s across nodes."""
    runs = Runs()
    found = [r for n in (1, 2) for r in level(runs, NFS, n, [45 * n] * 3)]
    part = steady(found)
    assert [d.spec.id for d in part.support] == [
        "agent.session:steady:stragglers",
        "agent.session:steady:dots:ops_per_s:none",
    ]
    assert part.footnotes == [
        "capacity grid omitted: no agents-per-node sweep of 3 or more levels",
        "agents across nodes chart omitted: no nodes sweep",
        (
            "difference from node-local along nodes omitted: "
            "no node-local cell in the records"
        ),
        (
            "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n: needs 2 "
            "working ranks per repeat; repeats have 1"
        ),
        "step time by part along nodes omitted: no scale panel with step parts",
        (
            "slowest-agent chart omitted: no level has a slowest-agent ratio, "
            "which needs 3 or more active agents"
        ),
        "probe group omitted: one probe level in the records",
        "checks omitted: the records hold no semantics rows",
    ]


def test_steps_across_nodes_omission_names_the_rank_rule() -> None:
    """Shared cells at 2 ranks per node on 1 and 2 nodes form no nodes sweep, so
    the footnote says that a nodes sweep needs 1 rank per node, though the
    node-local control beside them ran 1 rank on 1 node."""
    runs = Runs()
    found = [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=hosts)
        for hosts in ((0, 0), (0, 0, 1, 1))
        for _ in range(3)
    ] + level(runs, XFS, 4, [500] * 3, 2.0, 3.0)
    assert [note for note in steady(found).footnotes if "across nodes" in note] == [
        "agents across nodes chart omitted: no nodes sweep, which needs 1 rank per node"
    ]


def test_steps_across_nodes_beside_a_cell_of_more_ranks_per_node() -> None:
    """A nodes sweep of 4 agents a rank on 1 and 2 nodes at 1 rank per node draws
    its chart, though a cell of the same params ran 4 ranks on 1 node, so no
    footnote leaves that chart out."""
    runs = Runs()
    found = [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=hosts)
        for hosts in ((0,), (0, 1), (0, 0, 0, 0))
        for _ in range(3)
    ]
    part = steady(found)
    (nodes,) = [
        d.spec
        for d in part.support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "nodes"
    ]
    assert [(p.x, p.median, p.nodes) for p in nodes.series[0].points] == [
        (1, 180, 1),
        (2, 360, 2),
    ]
    assert [
        note
        for note in part.footnotes
        if note.startswith("agents across nodes chart omitted")
    ] == []


def test_steps_across_nodes_omission_names_the_rank_rule_of_a_control() -> None:
    """A shared cell of 4 agents on 1 rank and 1 node forms no nodes sweep, and
    the node-local control beside it ran 2 ranks on 1 node, so the footnote says
    that a nodes sweep needs 1 rank per node."""
    runs = Runs()
    found = level(runs, NFS, 4, [180] * 3) + [
        runs.steady(XFS, 4, 2 * MS, 3 * MS, 2000 * 60, 10**6, hosts=(0, 0))
        for _ in range(3)
    ]
    assert [
        note
        for note in steady(found).footnotes
        if note.startswith("agents across nodes chart omitted")
    ] == [
        "agents across nodes chart omitted: no nodes sweep, which needs 1 rank per node"
    ]


def write_steady_record(records: Path, record: RunRecord, raws: Raws) -> None:
    """Write a steady record and its raw side files as prism run does."""
    side_files = [
        write_side_file(
            records,
            f"{record.run_id}-agent/{raw_file_name(rank, 'steady')}",
            "raw",
            json.dumps(doc).encode(),
        )
        for rank, doc in enumerate(raws["steady"])
    ]
    write_record(record.model_copy(update={"side_files": side_files}), records)


@pytest.mark.parametrize(
    ("hosts", "agents_per_node", "footnote"),
    [
        pytest.param(
            [(0, 0, 0, 0, 1, 1, 1, 1)],
            ["16"],
            "agents across nodes chart omitted: no nodes sweep, "
            "which needs 1 rank per node",
            id="4-ranks-per-node-on-2-nodes",
        ),
        pytest.param(
            [(0, 1), (0, 1, 2, 3)],
            ["4", "4"],
            "agents across nodes chart omitted: no nodes sweep",
            id="1-rank-per-node-on-2-and-4-nodes",
        ),
    ],
)
def test_report_at_any_ranks_per_node(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hosts: list[tuple[int, ...]],
    agents_per_node: list[str],
    footnote: str,
) -> None:
    """At 4 ranks per node on 2 nodes, `prism report` gives the steady phase no
    caveat and its cell 16 agents per node, and the card's footnote says that a
    nodes sweep needs 1 rank per node. At 1 rank per node on 2 and 4 nodes,
    which form no nodes sweep either, the cells hold 4 agents per node and the
    footnote stays plain."""
    records = tmp_path / "records"
    out = tmp_path / "out"
    runs = Runs()
    for placement in hosts:
        record, raws = runs.steady(
            NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=placement
        )
        write_steady_record(records, record, raws)

    assert main(["report", str(records), "--out", str(out)]) == 0

    report = json.loads((out / "summary.json").read_text())
    assert [p["caveats"] for p in report["phases"] if p["phase"] == "steady"] == [
        []
    ] * len(hosts)
    with (out / "csv" / "cells.csv").open(newline="") as f:
        assert [row["agents_per_node"] for row in csv.DictReader(f)] == agents_per_node

    phase_table = next(
        section
        for section in capsys.readouterr().out.split("\n\n")
        if re.search(r"timing {2,}status$", section.partition("\n")[0])
    )
    timing = [re.split(r" {2,}", line)[-2] for line in phase_table.splitlines()[1:]]
    assert timing == ["good"] * len(hosts)

    view = graphs_view(out)
    (bench,) = [b for b in view["benchmarks"] if b["name"] == "agent.session"]
    (part,) = [p for p in bench["parts"] if p["id"] == "steady"]
    assert [
        note
        for note in part["footnotes"]
        if note.startswith("agents across nodes chart omitted")
    ] == [footnote]


def test_steps_across_nodes_without_one_node() -> None:
    """Every record of the nodes sweep of 8 agents a rank on 1 node failed, so
    its ticks take the agents per node of its other levels, and with no
    one-node rate it has no ray, and its caption says why it states no agent
    count."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += [
        runs.steady(
            NFS,
            8,
            21 * MS,
            30 * MS,
            360 * 60,
            10**6,
            hosts=range(k),
            status="failed" if k == 1 else "ok",
        )
        for k in (1, 2, 4)
        for _ in range(3)
    ]
    (d,) = [
        d
        for d in steady(found).support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "nodes"
    ]
    assert isinstance(d.spec, ChartSpec)
    assert d.spec.x.ticks == [
        f"{k} · {r}\n8 agents/node"
        for k, r in (
            ("1 node", "1 rank"),
            ("2 nodes", "2 ranks"),
            ("4 nodes", "4 ranks"),
        )
    ]
    assert [(p.x, p.median) for p in d.spec.series[0].points] == [(2, 720), (4, 1440)]
    assert d.spec.refs == []
    assert d.caption == (
        f"{NFS}: no agent count stated: no reference: fewer than 3 ok repeats at "
        "level 1"
    )


def test_steps_across_nodes_of_two_sweeps() -> None:
    """Nodes sweeps of 4 agents a rank on 1 and 2 nodes and of 8 on 1, 2, and
    4 nodes share 1 and 2 nodes, so those ticks name both agents per node, and
    the tick of 4 nodes names 8 alone. The agents per rank tell the sweeps
    apart, so the chart holds them, and the xfs control, which has no nodes
    sweep, says so in the coverage."""
    runs = Runs()
    found = [
        r
        for target, rate in ((NFS, 45), (XFS, 500))
        for n in (1, 2, 4)
        for r in level(runs, target, n, [rate * n] * 3)
    ]
    found += [
        runs.steady(
            NFS, agents, 21 * MS, 30 * MS, 45 * agents * 60, 10**6, hosts=range(k)
        )
        for agents, nodes in ((4, (1, 2)), (8, (1, 2, 4)))
        for k in nodes
        for _ in range(3)
    ]
    (nodes,) = [
        d.spec
        for d in steady(found).support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "nodes"
    ]
    assert nodes.x.ticks == [
        "1 node · 1 rank\n4, 8 agents/node",
        "2 nodes · 2 ranks\n4, 8 agents/node",
        "4 nodes · 4 ranks\n8 agents/node",
    ]
    assert [h.param for h in nodes.held] == ["agents_per_rank"]
    assert nodes.coverage.reasons == {XFS: "no nodes sweep"}


def figure(nodes: list[Any], title: str) -> list[Any]:
    """The nodes of the figure titled `title` among `nodes`."""
    (found,) = [
        list(walk(f))
        for f in nodes
        if f["tag"] == "figure"
        and text(next(h for h in walk(f) if h["tag"] == "h4")) == title
    ]
    return found


@needs_node
def test_support_charts_draw_open_marks_dashes_and_tables() -> None:
    """The Dossier draws the CPU chart's agents line with open marks, and the
    hollow level there, the 4 agents of one repeat, which has no repeat range,
    with a dashed outline on both lines' marks and their readout keys; the
    cost axis below 0; the parts rows, open at level 1 and filled with a
    dashed outline at the hollow 4; and the counters table, whose rows of a
    hidden system are left out."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        rates = [400] if n == 4 else [100 * n] * 3
        for i, rate in enumerate(rates):
            found += level(runs, NFS, n, [rate], parts={"lstat_pass": 5.0 + i})
        found += level(runs, XFS, n, [500 * n] * 3, 30.0 if n == 2 else 2.0, 40.0)
    found = with_node(with_cpu(found, 17.5, 50), {1: 10, 2: 20, 4: 40}, None)
    nodes = dom(found)
    cpu = figure(nodes, "CPU")
    marks = [
        (n["attrs"]["data-series"], n["attrs"]["class"])
        for n in cpu
        if "data-series" in n["attrs"]
    ]
    assert marks[:6] == [
        (f"{NFS} · whole node", "mark s1"),
        (f"{NFS} · whole node", "mark s1"),
        (f"{NFS} · whole node", "mark s1 dash"),
        (f"{NFS} · agents", "hollow l1"),
        (f"{NFS} · agents", "hollow l1"),
        (f"{NFS} · agents", "hollow l1 dash"),
    ]
    # No repeat range on the chart, so only the outline marks the hollow level.
    assert "whisk" not in {n["attrs"].get("class") for n in cpu}
    # The CPU chart is the sixth with hit bands; its third band is level 4.
    hover = dom(found, "?view=bench&b=agent.session", "hover=5:2")
    (tip,) = [
        n
        for n in hover
        if n["attrs"].get("class") == "tip" and "hidden" not in n["attrs"]
    ]
    assert [n["attrs"]["class"] for n in walk(tip) if n["tag"] == "circle"] == [
        "mark s1 dash",
        "hollow l1 dash",
    ]
    ticks = [
        text(n)
        for n in figure(nodes, "Difference from node-local at the same density")
        if n["tag"] == "text" and n["attrs"].get("text-anchor") == "end"
    ]
    assert "-10 ms" in ticks
    parts = figure(nodes, "Step time by part")
    assert [n["attrs"]["class"] for n in parts if n["attrs"].get("data-stat")] == [
        "hollow l1",
        "mark s1 dash",
    ]
    assert "pairseg" in [n["attrs"].get("class") for n in parts]
    assert (
        "open mark last good level, else level 1 · filled mark first slow level, "
        "else the highest"
    ) in [text(n) for n in parts]
    table = figure(nodes, "Counters per level")
    assert [text(n) for n in table if n["tag"] == "th"] == [
        "sweep",
        "agents/node",
        "switches/step",
        "client RPCs/s",
        "wire RPCs/op",
        "agents' CPU/step",
        "throttled in phase (most of any rank)",
    ]
    cells = [text(n) for n in table if n["tag"] == "td"]
    assert cells[:7] == [NFS, "1", "50.0", "-", "-", "17.5 ms", "-"]
    assert cells[::7] == [NFS] * 3 + [XFS] * 3
    hidden = dom(found, f"?view=bench&b=agent.session&hide={XFS}")
    table = figure(hidden, "Counters per level")
    assert [text(n) for n in table if n["tag"] == "td"][::7] == [NFS] * 3
    s = summary(found)
    page = render_graphs(
        build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}), s, "t"
    )
    assert ".mark.dash{stroke:var(--ink1)}.dash{stroke-dasharray:2 2}" in page


@needs_node
def test_chart_count_formats() -> None:
    assert fake_dom.charts(
        """[
            ...[0, 1, 2, 1200].map((n) => charts.countText(n, "op")),
            charts.countText(2, "series", "series"),
            charts.countNumber(2.6667),
            charts.countText(1.004, "rank"),
            charts.countText(0.999, "rank")
        ]"""
    ) == ["0 ops", "1 op", "2 ops", "1,200 ops", "2 series", "2.67", "1 rank", "1 rank"]


@needs_node
def test_axis_of_values_under_0_ends_at_0() -> None:
    """A linear axis of values all under 0, such as the costs of a target a
    few ns faster than its control, runs from below the lowest to 0."""
    assert fake_dom.charts("charts.axis([-9, -2], String)") == {
        "min": -10,
        "max": 0,
        "ticks": [[v, str(v)] for v in (-10, -8, -6, -4, -2, 0)],
    }


@needs_node
def test_counters_table_of_hidden_sweeps_is_left_out() -> None:
    """Only the NFS system has a sweep of 3 levels, so hiding it leaves the
    counters table without a row, and the Dossier does not draw it."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += [r for n in (1, 2) for r in level(runs, XFS, n, [500 * n] * 3)]
    titles = [
        text(h)
        for h in dom(found, f"?view=bench&b=agent.session&hide={NFS}")
        if h["tag"] == "h4"
    ]
    assert titles
    assert "Counters per level" not in titles
