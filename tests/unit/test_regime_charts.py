# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The working-set and think charts of the graphs page: a `metadata.stat` run with
`revisit_s` draws one `stat · revisit` card along the revisit interval with the attribute
cache times its records give, and the capacity card adds the working-set
ladder, which holds the agents per rank along the files per agent, and the
think grid, the difference from node-local at each think time of its think rows."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import timedelta
from typing import Any

import pytest
from support import fake_dom
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_agent_cost import NFS, XFS, Runs, Sweep
from test_capacity_card import steady, summary
from test_graphs_page import ideal_points, lines_of, walk
from test_mode_answers import revisit
from test_regime_map import LUSTRE

from prism_bench.dashboard.chart_rules import ChartSpec, Held, RowRef, RowSpec, parts_of
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import GraphPart, graphs_view, render_graphs
from prism_bench.record import NodeMount, RunRecord
from prism_bench.summary import build_summary

MS = 10**6
SECOND = 10**9
FIXTURE = "ext4:/mnt/fixture"
TIMERS = {"acregmin": "3", "acregmax": "60", "acdirmin": "30"}


def stat_run(
    minute: int, intervals: Sequence[float], options: dict[str, str] | None
) -> RunRecord:
    """A `metadata.stat` record of 2 ranks with `revisit_s` `intervals`, whose
    phase `stat-<s>` runs 4000 stats a rank in 4 rounds of s seconds, each stat
    s ms, on nodes whose mount shows `options` as its effective options."""
    phases = [
        make_phase(
            [(0, round(4 * s * SECOND), 0, 4000)] * 2, name=f"stat-{s:g}"
        ).model_copy(update={"revisit": revisit(s, 4, 0, None)})
        for s in intervals
    ]
    r = make_record(
        *phases,
        scenario="metadata.stat",
        params={"files_per_rank": 1000, "revisit_s": list(intervals)},
        started_at=T0 + timedelta(minutes=minute),
    )
    mount = NodeMount(source="srv:/x", options={}, effective_options=options)
    facts = [f.model_copy(update={"mounts": [mount]}) for f in r.node_facts or []]
    return r.model_copy(update={"node_facts": facts})


def cards(records: Sequence[RunRecord]) -> dict[str, GraphPart]:
    """The cards of the graphs page of `records`, by benchmark and part id."""
    s = build_summary(list(records))
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    return {
        f"{b.name} {p.id}": p
        for b in graphs_view(runs, s, "t").benchmarks
        for p in b.parts
    }


def revisit_charts(part: GraphPart) -> list[ChartSpec]:
    return [
        d.spec
        for d in (part.lead, *part.support)
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "revisit_s"
    ]


def test_stat_revisit_phases_map_to_revisit_s() -> None:
    """Phases `stat-1`, `stat-4`, and `stat-64` are one part, `stat`, at
    `revisit_s` 1, 4, and 64, whose `stat · revisit` card leads with the stat
    p50 along the revisit interval and draws the p99 below it, and its mount
    table lists no option of the ext4 fixture, which is not NFS. Each revisit cell holds its records' attribute cache times, and each
    chart draws `acregmin` 3 s and `acregmax` 60 s from the axis's least to its
    greatest value, and no `acdirmin`."""
    records = [stat_run(m, (1.0, 4.0, 64.0), TIMERS) for m in range(3)]
    s = build_summary(records)
    assert [(c.phase, c.attr_timers) for c in s.cells] == [
        ("stat-1", TIMERS),
        ("stat-4", TIMERS),
        ("stat-64", TIMERS),
    ]
    parts = parts_of(s)["metadata.stat"]
    assert [
        (k, [c.params["revisit_s"] for c in p.cells]) for k, p in parts.items()
    ] == [("stat", [1.0, 4.0, 64.0])]
    card = cards(records)["metadata.stat stat · revisit"]
    charts = revisit_charts(card)
    assert card.lead.spec == charts[0]
    assert [c.y.metric for c in charts] == ["latency_p50_ns", "latency_p99_ns"]
    assert card.mounts == []
    for c in charts:
        assert (c.x.values, c.x.ticks, c.x.title) == (
            [1, 4, 64],
            ["1", "4", "64"],
            "revisit interval in s, log2",
        )
        assert [(p.x, p.median) for p in c.series[0].points] == [
            (1, MS),
            (4, 4 * MS),
            (64, 64 * MS),
        ]
        assert [
            (r.kind, r.system, r.lane, r.x0, r.y0, r.x1, r.y1, r.label) for r in c.refs
        ] == [
            ("timer", FIXTURE, "", 3, MS, 3, 64 * MS, "acregmin 3 s"),
            ("timer", FIXTURE, "", 60, MS, 60, 64 * MS, "acregmax 60 s"),
        ]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({"rw": "", "relatime": ""}, {"rw": "", "relatime": ""}),
        (None, None),
        (TIMERS, {**TIMERS, "acregmin": "2"}),
        ({"acregmin": "0", "acregmax": "60"}, {"acregmin": "0", "acregmax": "60"}),
    ],
    ids=[
        "no-attribute-cache-options",
        "no-effective-options",
        "differ-by-cell",
        "outside-the-intervals",
    ],
)
def test_revisit_timer_lines_need_one_recorded_set(
    first: dict[str, str] | None, second: dict[str, str] | None
) -> None:
    """The revisit charts draw no timer line for mount options without an
    attribute cache time, as on ext4, for records without effective options,
    for a line whose cells hold different times, here jobs of `revisit_s` 1 and
    4 on different mounts, or for times below or above the tested intervals."""
    records = [stat_run(m, (1.0,), first) for m in range(3)]
    records += [stat_run(m + 3, (4.0,), second) for m in range(3)]
    for c in revisit_charts(cards(records)["metadata.stat stat · revisit"]):
        assert (c.x.ticks, c.refs) == (["1", "4"], [])


def test_revisit_card_apart_from_plain_stat_card() -> None:
    """A report of plain `metadata.stat` records beside revisit records draws a
    `stat` card of the plain cells, with no chart or footnote of the revisit
    interval, and a `stat · revisit` card whose charts run along it, and
    neither card holds `revisit_s` in a picker."""
    plain = [
        make_record(
            make_phase([(0, SECOND, 0, 4000)] * 2, name="stat"),
            scenario="metadata.stat",
            params={"files_per_rank": 1000},
            started_at=T0 + timedelta(minutes=m),
        )
        for m in range(3)
    ]
    found = cards([*plain, *(stat_run(m + 3, (1.0, 4.0), TIMERS) for m in range(3))])
    stat, revisits = found["metadata.stat stat"], found["metadata.stat stat · revisit"]
    assert [h.param for h in (*stat.held, *revisits.held)] == []
    assert revisit_charts(stat) == []
    assert [n for n in stat.footnotes if "revisit" in n] == []
    assert [(c.y.metric, c.x.ticks) for c in revisit_charts(revisits)] == [
        ("latency_p50_ns", ["1", "4"]),
        ("latency_p99_ns", ["1", "4"]),
    ]


def test_one_revisit_interval_leads_with_the_rate_dots() -> None:
    """A run of one revisit interval has no ladder, so its card leads with the
    stat rate dots and gives both size charts one footnote."""
    card = cards([stat_run(m, (4.0,), TIMERS) for m in range(3)])
    revisits = card["metadata.stat stat · revisit"]
    assert (revisits.lead.spec.id, revisits.footnotes) == (
        "metadata.stat:stat · revisit:dots:ops_per_s:none",
        [
            (
                "p50 size chart and p99 size chart omitted: "
                "one revisit interval in s (4.0) in the records"
            ),
        ],
    )


@needs_node
def test_revisit_timer_line_is_drawn_upright() -> None:
    """The page draws the `acregmin` line of each revisit chart from the plot's
    bottom to its top at one x, 3 s on the log axis between the ticks 1 and 4,
    and labels it right of the tick 4, in the lane right of the plot."""
    records = [stat_run(m, (1.0, 4.0), TIMERS) for m in range(3)]
    s = build_summary(records)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    page = render_graphs(runs, s, "t")
    nodes = list(walk(fake_dom.dom(page, "families", "?view=bench&b=metadata.stat")))
    texts = [n for n in nodes if n["tag"] == "text"]
    ticks = [float(n["attrs"]["x"]) for n in texts if lines_of(n) in ("1", "4")]
    lines = ideal_points(nodes)
    labels = [float(n["attrs"]["x"]) for n in texts if lines_of(n) == "acregmin 3 s"]
    charts = zip(ticks[::2], ticks[1::2], lines, labels, strict=True)
    assert [
        (
            x1 == pytest.approx(lo + (hi - lo) * math.log(3, 4)),
            x1 == x2,
            y1 > y2,
            label > hi,
        )
        for lo, hi, ((x1, y1), (x2, y2)), label in charts
    ] == [(True, True, True, True)] * 2


def working_set(runs: Runs) -> Sweep:
    """NFS and node-local XFS at 1, 2, and 4 agents on 1 rank and 250, 1,000,
    and 4,000 files of 16 KiB, a plan's iteration cap lower on a larger tree,
    the NFS step p50 21.25, 22, and 25 ms, the XFS one 2 ms."""
    found = []
    for files, cap in ((250, 120000), (1000, 60000), (4000, 20000)):
        tree = {"num_files": files, "total_bytes": files * 16384}
        for n in (1, 2, 4):
            for target, p50 in ((NFS, 21 * MS + files * 1000), (XFS, 2 * MS)):
                found += [
                    runs.steady(target, n, p50, 30 * MS, 100 * 60 * n, cap, tree)
                    for _ in range(3)
                ]
    return found


def test_working_set_ladder_holds_agents_per_rank() -> None:
    """The capacity card's step p50 along `num_files` draws a line per system and
    agents per rank, held at 1 by default, with the iteration cap free to move
    with the file count. The card has no think row, so its think grid is
    footnoted, though its working-set cells have costs."""
    part = steady(working_set(Runs()))
    (ladder,) = [
        d.spec
        for d in part.support
        if isinstance(d.spec, ChartSpec) and d.spec.x.param == "num_files"
    ]
    assert (ladder.y.metric, ladder.x.ticks) == (
        "latency_p50_ns",
        ["250", "1,000", "4,000"],
    )
    assert ladder.held == [
        Held(param="agents_per_rank", values=["1", "2", "4"], default="1"),
        Held(param="scale", values=["1 rank · 1 node"], default="1 rank · 1 node"),
    ]
    nfs = [21.25 * MS, 22 * MS, 25 * MS]
    assert [
        (s.system, s.held["agents_per_rank"], [(p.x, p.median) for p in s.points])
        for s in ladder.series
    ] == [
        (t, n, list(zip((250, 1000, 4000), nfs if t == NFS else [2 * MS] * 3)))
        for t in (NFS, XFS)
        for n in ("1", "2", "4")
    ]
    assert "think group omitted: no think row has a cost" in (part.footnotes)


TENTH = {"think_ms": 1000.0, "think_scale": 0.1}
WHOLE = {"think_ms": 1000.0, "duration_s": 120.0}
GAP = {"think_dist": "fixed", "think_ms": 3000.0}


def arm(
    runs: Runs,
    target: str,
    n: int,
    p50_ms: float,
    params: dict[str, Any] | None = None,
    think_p50: int | None = None,
    repeats: int = 3,
    rate: int = 100,
    iterations: int = 30000,
    **kw: Any,
) -> Sweep:
    """`repeats` repeats of a steady cell of `n` agents on `target` and 1 rank,
    step p50 `p50_ms`, each agent `rate` steps/s over 60 s, with `iterations`,
    the other `params`, and the record options `kw` of `Runs.steady`, whose raw
    docs give a planned pause p50 of `think_p50` ns and 10 s of pauses per agent
    when it is set."""
    out = []
    for _ in range(repeats):
        r, raws = runs.steady(
            target,
            n,
            round(p50_ms * MS),
            round(2 * p50_ms * MS),
            rate * 60 * n,
            iterations,
            params,
            **kw,
        )
        if think_p50 is not None:
            raws["steady"][0]["think_ns"] = {"p50": think_p50}
            raws["steady"][0]["agent_think_ns"] = [10 * SECOND] * n
        out.append((r, raws))
    return out


def think_grid_records(gap: bool) -> Sweep:
    """NFS and XFS sweeps of 1, 2, and 4 agents at think 0, think 1000 ms x 0.1,
    and think 1000 ms over a 120 s phase, the NFS step p50 21, 22, and 23 ms and
    the XFS one 2 ms, so the costs are 19, 20, and 21 ms. At 1 agent and think
    0 the NFS repeats take 20, 21, and 22 ms. At 2 agents, the XFS think 0
    records ran another kernel and the XFS think x 0.1 cell has 2 repeats. At 4
    agents the NFS client was busy at think x 0.1, and NFS ran at half the rate
    at think 1000 ms. With `gap`, both also pause a fixed 3 s at 1 agent, NFS
    at 1 ms a step. NFS also runs a nodes sweep at 4 agents a node, whose first
    level is the think 0 cell at 4 agents, and LUSTRE runs think 0 alone, over
    60 s and over 30 s."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        found += (
            [x for p50 in (20, 21, 22) for x in arm(runs, NFS, n, p50, repeats=1)]
            if n == 1
            else arm(runs, NFS, n, 21)
        )
        found += arm(runs, XFS, n, 2, kernel="5.15.0-1" if n == 2 else None)
        found += arm(runs, NFS, n, 22, TENTH, 69_314_718, busy=n == 4)
        found += arm(runs, XFS, n, 2, TENTH, 69_314_718, repeats=2 if n == 2 else 3)
        found += arm(runs, NFS, n, 23, WHOLE, 693_147_180, rate=50 if n == 4 else 100)
        found += arm(runs, XFS, n, 2, WHOLE, 693_147_180)
        found += arm(runs, LUSTRE, n, 13)
        found += arm(runs, LUSTRE, n, 13, {"duration_s": 30.0})
    if gap:
        found += arm(runs, NFS, 1, 1, GAP, 3 * SECOND)
        found += arm(runs, XFS, 1, 2, GAP, 3 * SECOND)
    found += [
        runs.steady(NFS, 4, 21 * MS, 42 * MS, 400 * 60, 30000, hosts=(0, 1))
        for _ in range(3)
    ]
    return found


def steady_cards(found: Sweep) -> dict[str, GraphPart]:
    """Each `agent.session` steady card of `found`, by card id."""
    s = summary(found)
    runs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [
        b for b in graphs_view(runs, s, "t").benchmarks if b.name == "agent.session"
    ]
    return {p.id: p for p in b.parts}


def think_grid(part: GraphPart) -> RowSpec | str:
    """The think grid of the card `part`, or its footnote."""
    grids = [
        d.spec
        for d in part.support
        if isinstance(d.spec, RowSpec) and d.spec.x.metric == "cost_p50_ns"
    ]
    notes = [n for n in part.footnotes if n.startswith("think group")]
    return grids[0] if grids else notes[0]


def think_grids(found: Sweep) -> dict[str, RowSpec | str]:
    """The think grid of each `agent.session` steady card of `found`, or its
    footnote, by card id."""
    return {k: think_grid(p) for k, p in steady_cards(found).items()}


@pytest.mark.integration
def test_think_grid_rows() -> None:
    """The think grid has a row per think time and agents per rank, in the order
    of the planned pause, and a mark per shared system with a cost, the NFS
    one, its low and high ends, hollow where its node-local cell has 2 repeats
    or ran another kernel, and naming the busy client. Its axis reaches below 0
    for the fixed pause, the one cost under 0. Each row's note gives the
    frontier of the agents sweep of its cell, none for the fixed pause, which
    no sweep holds, and not the nodes sweep's. The rows hold 1 agent by default.
    Both cards that hold its cells, of 60 s and of 120 s, draw the grid, and
    LUSTRE's 30 s card has none. Building the summary and the cards of its sweeps
    takes over 2 s on CI, so it runs with the integration tests."""
    grids = think_grids(think_grid_records(gap=True))
    grid, longer = grids["steady · duration_s 60.0"], grids["steady · duration_s 120.0"]
    assert isinstance(grid, RowSpec) and isinstance(longer, RowSpec)
    assert (longer.rows, longer.held) == (grid.rows, grid.held)
    assert grids["steady · duration_s 30.0"] == (
        "think group omitted: no think row has a cost"
    )
    assert grid.title == (
        "Difference from node-local p50 by think time · shared minus node-local · "
        "linear through 0"
    )
    assert (grid.type, grid.x.unit, grid.x.scale, grid.x.lo, grid.x.hi) == (
        "group",
        "ns",
        "linear",
        -MS,
        21 * MS,
    )
    assert grid.x.formula == (
        "shared cell's median − node-local cell's median, same agents per node"
    )
    assert grid.refs == [
        RowRef(system=None, place=None, value=0, label="same as node-local")
    ]
    assert grid.held == [
        Held(param="agents_per_rank", values=["1", "2", "4"], default="1")
    ]
    zero, tenth, whole, gap = (
        "think 0",
        "think 1000 ms mean x 0.1, exponential",
        "think 1000 ms mean, exponential",
        "think 3000 ms, fixed",
    )
    assert grid.levels == [zero, tenth, whole, gap]
    good = f"{NFS}: at least 4 agents/node (highest level tested; 8 not run) at 64 CPUs per rank"
    slow = f"{NFS}: between 2 and 4 agents/node at 64 CPUs per rank"
    kernel = [
        "agent client differs: node_facts.kernel",
        "node-local: agent client differs: node_facts.kernel",
    ]
    busy = ["shared: busy client in 3 of 3 repeats"]
    assert [
        (
            r.label,
            r.held["agents_per_rank"],
            [(m.value, m.min, m.max, m.hollow, m.caveats) for m in r.marks],
            r.note,
        )
        for r in grid.rows
    ] == [
        (zero, "1", [(19 * MS, 18 * MS, 20 * MS, False, [])], good),
        (tenth, "1", [(20 * MS, 20 * MS, 20 * MS, False, [])], good),
        (whole, "1", [(21 * MS, 21 * MS, 21 * MS, False, [])], slow),
        (gap, "1", [(-MS, -MS, -MS, False, [])], ""),
        (zero, "2", [(19 * MS, 19 * MS, 19 * MS, True, kernel)], good),
        (
            tenth,
            "2",
            [(20 * MS, 20 * MS, 20 * MS, True, ["node-local: 2 of 2 repeats count"])],
            good,
        ),
        (whole, "2", [(21 * MS, 21 * MS, 21 * MS, False, [])], slow),
        (zero, "4", [(19 * MS, 19 * MS, 19 * MS, False, [])], good),
        (tenth, "4", [(20 * MS, 20 * MS, 20 * MS, False, busy)], good),
        (whole, "4", [(21 * MS, 21 * MS, 21 * MS, False, [])], slow),
    ]
    first = grid.rows[0]
    (mark,) = first.marks
    assert (first.place, mark.system, mark.stat, mark.repeats, mark.ops_per_repeat) == (
        "1r·1n",
        NFS,
        "p50",
        3,
        6000,
    )
    assert grid.coverage.reasons == {
        LUSTRE: "no difference from node-local on a think row",
        XFS: "the node-local control of each cost",
    }


def test_think_grid_opens_at_the_card_default_level() -> None:
    """Without the fixed pause, each level has one mark per think time, and the
    rows hold 1 agent by default, as the steady op rate dots and so the card's
    picker do. Every cost is above 0, and the axis still starts at 0. LUSTRE's
    runs and the NFS nodes sweep, which add no mark, are left out."""
    found = [
        (r, d)
        for r, d in think_grid_records(gap=False)
        if r.target.fs_type != "lustre" and r.ranks.world_size == 1
    ]
    card = steady_cards(found)["steady · duration_s 60.0"]
    grid = think_grid(card)
    assert isinstance(grid, RowSpec)
    assert (grid.x.lo, grid.x.hi) == (0, 21 * MS)
    level = Held(param="agents_per_rank", values=["1", "2", "4"], default="1")
    assert grid.held == [level]
    assert [h for h in card.held if h.param == "agents_per_rank"] == [level]


def test_think_grid_rows_hold_the_working_set() -> None:
    """NFS and XFS sweep 1, 2, and 4 agents at think 0 and think 1000 ms x 0.1,
    on 1,000 and on 4,000 files, the NFS step p50 21 ms on 1,000 files and 24
    ms on 4,000, and the plan caps the steps lower at x 0.1 and on the larger
    tree. The rows hold `num_files` as well as the agents, but not the cap,
    which changes along a think row and takes one value at each think time of
    a working set, so each row has one NFS mark, its cost on that working set,
    and the card's `num_files` picker opens at the value the grid opens at."""
    runs = Runs()
    found: Sweep = []
    for files, nfs in ((1000, 21), (4000, 24)):
        for n in (1, 2, 4):
            for think in ({}, TENTH):
                params = {"num_files": files, **think}
                pause, cap = (69_314_718, 3000) if think else (None, 30000)
                cap //= files // 1000
                found += arm(
                    runs, NFS, n, nfs + bool(think), params, pause, iterations=cap
                )
                found += arm(runs, XFS, n, 2, params, pause, iterations=cap)
    card = steady_cards(found)["steady"]
    grid = think_grid(card)
    assert isinstance(grid, RowSpec)
    tree = Held(param="num_files", values=["1000", "4000"], default="1000")
    assert grid.held == [
        Held(param="agents_per_rank", values=["1", "2", "4"], default="1"),
        tree,
    ]
    assert [h for h in card.held if h.param == "num_files"] == [tree]
    zero, tenth = "think 0", "think 1000 ms mean x 0.1, exponential"
    assert [
        (r.label, r.held, [(m.system, m.value) for m in r.marks]) for r in grid.rows
    ] == [
        (
            label,
            {"agents_per_rank": n, "num_files": f},
            [(NFS, (cost + bool(label == tenth)) * MS)],
        )
        for n in ("1", "2", "4")
        for f, cost in (("1000", 19), ("4000", 22))
        for label in (zero, tenth)
    ]


def test_think_grid_row_holds_every_system_at_one_think_time() -> None:
    """NFS sweeps 1, 2, and 4 agents at think 0 and think 1000 ms x 0.1, and
    LUSTRE runs both at 1 agent, x 0.1 over 30 s, each beside its XFS twin,
    and their pauses at x 0.1 differ, 75 ms and 65 ms. Each think time is one
    row of the 60 s card holding both marks, LUSTRE's cost 11 ms and NFS's 19
    ms at think 0 and 12 and 20 ms at x 0.1, as each system ran each think
    time at one duration, and the fixed 70 ms pause of NFS at 2 and 4 agents
    sorts after x 0.1, whose least pause, LUSTRE's, is shorter. Only 1 agent
    holds both systems' marks, so the rows hold it by default. LUSTRE's 8
    agents at think 0 have no node-local twin, so no cost and no row."""
    runs = Runs()
    found: Sweep = []
    for n in (1, 2, 4):
        found += arm(runs, NFS, n, 21) + arm(runs, XFS, n, 2)
        found += arm(runs, NFS, n, 22, TENTH, 75 * MS)
        found += arm(runs, XFS, n, 2, TENTH, 75 * MS)
    short = {"think_dist": "fixed", "think_ms": 70.0}
    for n in (2, 4):
        found += arm(runs, NFS, n, 1, short, 70 * MS)
        found += arm(runs, XFS, n, 2, short, 70 * MS)
    tenth_30s = {**TENTH, "duration_s": 30.0}
    found += arm(runs, LUSTRE, 1, 13) + arm(runs, LUSTRE, 1, 14, tenth_30s, 65 * MS)
    found += arm(runs, XFS, 1, 2, tenth_30s, 65 * MS)
    found += arm(runs, LUSTRE, 8, 13)
    grid = think_grid(steady_cards(found)["steady · duration_s 60.0"])
    assert isinstance(grid, RowSpec)
    zero, tenth, fixed = (
        "think 0",
        "think 1000 ms mean x 0.1, exponential",
        "think 70 ms, fixed",
    )
    assert grid.levels == [zero, tenth, fixed]
    assert [
        (r.label, r.held["agents_per_rank"], [(m.system, m.value) for m in r.marks])
        for r in grid.rows
    ] == [
        (zero, "1", [(LUSTRE, 11 * MS), (NFS, 19 * MS)]),
        (tenth, "1", [(LUSTRE, 12 * MS), (NFS, 20 * MS)]),
        *[
            row
            for n in ("2", "4")
            for row in (
                (zero, n, [(NFS, 19 * MS)]),
                (tenth, n, [(NFS, 20 * MS)]),
                (fixed, n, [(NFS, -MS)]),
            )
        ],
    ]
    assert grid.held == [
        Held(param="agents_per_rank", values=["1", "2", "4"], default="1")
    ]


@pytest.mark.integration
def test_think_grid_keeps_the_card_duration_of_a_rerun() -> None:
    """NFS and XFS sweep 1, 2, and 4 agents at think 0 over 30 s, at think
    1000 ms x 0.1 over 60 s, and at think 1000 ms over 120 s, and 1, 2, 4,
    and 8 agents at think 0 over 60 s, and LUSTRE runs all three think times
    at 1 agent. NFS ran think 0 at two durations at 1, 2, and 4 agents, so
    only those groups clash: a card keeps its own cells of them, the 60 s
    card the costs of 19 ms and the 30 s card 21 ms, and the 120 s card,
    which has none, leaves each out with a footnote. Every other row keeps
    its cells from other cards, so the 60 s card keeps the 120 s think
    1000 ms row and the 120 s card LUSTRE's think 0 and NFS's at 8 agents. Building
    the summary and the cards of its sweeps took 2.00 s on CI, so it runs with the
    integration tests."""
    runs = Runs()
    found: Sweep = []
    for n in (1, 2, 4):
        for nfs, params, pause in (
            (23, {"duration_s": 30.0}, None),
            (22, TENTH, 69_314_718),
            (23, WHOLE, 693_147_180),
        ):
            found += arm(runs, NFS, n, nfs, params, pause)
            found += arm(runs, XFS, n, 2, params, pause)
    for n in (1, 2, 4, 8):
        found += arm(runs, NFS, n, 21) + arm(runs, XFS, n, 2)
    found += arm(runs, LUSTRE, 1, 13) + arm(runs, LUSTRE, 1, 14, TENTH, 69_314_718)
    found += arm(runs, LUSTRE, 1, 15, WHOLE, 693_147_180)
    grids = think_grids(found)
    zero, tenth, whole = (
        "think 0",
        "think 1000 ms mean x 0.1, exponential",
        "think 1000 ms mean, exponential",
    )
    shown = {}
    for card, grid in grids.items():
        assert isinstance(grid, RowSpec)
        shown[card] = (
            [
                (
                    r.label,
                    r.held["agents_per_rank"],
                    [(m.system, m.value) for m in r.marks],
                )
                for r in grid.rows
            ],
            grid.footnotes,
        )

    def ladder(n: str, own: list[tuple[str, float]]) -> list[Any]:
        return [
            (zero, n, own),
            (tenth, n, [(NFS, 20 * MS)]),
            (whole, n, [(NFS, 21 * MS)]),
        ]

    both = [(LUSTRE, 12 * MS), (NFS, 20 * MS)], [(LUSTRE, 13 * MS), (NFS, 21 * MS)]
    eight = (zero, "8", [(NFS, 19 * MS)])
    at_one = [(tenth, "1", both[0]), (whole, "1", both[1])]
    assert shown == {
        "steady · duration_s 60.0": (
            [
                (zero, "1", [(LUSTRE, 11 * MS), (NFS, 19 * MS)]),
                *at_one,
                *ladder("2", [(NFS, 19 * MS)]),
                *ladder("4", [(NFS, 19 * MS)]),
                eight,
            ],
            [],
        ),
        "steady · duration_s 30.0": (
            [
                *ladder("1", [(NFS, 21 * MS)]),
                *ladder("2", [(NFS, 21 * MS)]),
                *ladder("4", [(NFS, 21 * MS)]),
                eight,
            ],
            [],
        ),
        "steady · duration_s 120.0": (
            [
                (zero, "1", [(LUSTRE, 11 * MS)]),
                *at_one,
                *ladder("2", [])[1:],
                *ladder("4", [])[1:],
                eight,
            ],
            [
                f"{NFS} · think 0 · agents_per_rank {n} omitted: run at duration_s "
                "30.0 and 60.0, each on the card of its duration"
                for n in (1, 2, 4)
            ],
        ),
    }


def test_think_grid_rows_hold_a_rerun_step_cap() -> None:
    """NFS and XFS sweep 1, 2, and 4 agents at think 0 and think 1000 ms x 0.1,
    capped at 30,000 steps, and rerun x 0.1 capped at 60,000, the NFS step p50
    then 24 ms. The rows hold the cap as well as the agents, so each row has
    one NFS mark, the rerun's cost 22 ms on a row of its own."""
    runs = Runs()
    found: Sweep = []
    for n in (1, 2, 4):
        for nfs, params, pause, cap in (
            (21, None, None, 30000),
            (22, TENTH, 69_314_718, 30000),
            (24, TENTH, 69_314_718, 60000),
        ):
            found += arm(runs, NFS, n, nfs, params, pause, iterations=cap)
            found += arm(runs, XFS, n, 2, params, pause, iterations=cap)
    grid = think_grids(found)["steady"]
    assert isinstance(grid, RowSpec)
    assert grid.held == [
        Held(param="agents_per_rank", values=["1", "2", "4"], default="1"),
        Held(param="iterations", values=["30000", "60000"], default="30000"),
    ]
    zero, tenth = "think 0", "think 1000 ms mean x 0.1, exponential"
    assert [
        (r.label, r.held, [(m.system, m.value) for m in r.marks]) for r in grid.rows
    ] == [
        (label, {"agents_per_rank": n, "iterations": cap}, [(NFS, cost * MS)])
        for n in ("1", "2", "4")
        for label, cap, cost in (
            (zero, "30000", 19),
            (tenth, "30000", 20),
            (tenth, "60000", 22),
        )
    ]
