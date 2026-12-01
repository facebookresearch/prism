# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page reads `agent.tools` by a turn's difference from node-local: its
scoreboard row takes the p50 difference, its steady card leads with the turn latency
of each tool class and draws the planned and achieved mix, its Dossier names
the tools each system ran, and a pinned steady cell opens a CDF per class in
the compare drawer."""

from __future__ import annotations

import json
from typing import Any

from support import fake_dom
from support.node import needs_node
from test_agent_cost import HOSTS_4, HOSTS_8
from test_agent_tools_summary import EXT4, NFS, XFS, Found, Tools, summary
from test_graphs_page import text, walk

from prism_bench.dashboard.chart_rules import ChartSpec, Drawn, RowSpec
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import (
    GraphPart,
    GraphsView,
    graphs_view,
    render_graphs,
)
from prism_bench.record import ToolIdentity
from prism_bench.stats import latency_histogram
from prism_bench.summary import Summary

MS = 10**6
GIT = ToolIdentity(name="git", version="git version 2.43.0", sha256="a" * 64)
OLD_GIT = ToolIdentity(name="git", version="git version 2.39.3", sha256="c" * 64)
GREP = ToolIdentity(name="grep", error="not found on PATH")
QUIET_GIT = ToolIdentity(name="git", path="/usr/bin/git", sha256="b" * 64)
CLASSES = ["view", "search", "find", "list", "run", "test", "git", "edit", "other"]


def view(found: Found) -> GraphsView:
    s = summary(found)
    return graphs_view(
        build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}), s, "t"
    )


def page(found: Found) -> str:
    s = summary(found)
    return render_graphs(
        build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}), s, "t"
    )


def steady(v: GraphsView) -> GraphPart:
    (b,) = [b for b in v.benchmarks if b.name == "agent.tools"]
    (p,) = [p for p in b.parts if p.id == "steady"]
    return p


def chart(p: GraphPart, form: str) -> Drawn:
    (d,) = [d for d in (p.lead, *p.support) if f":{form}:" in d.spec.id]
    return d


def rows(d: Drawn) -> list[tuple[Any, ...]]:
    assert isinstance(d.spec, RowSpec)
    return [
        (
            r.panel,
            r.label,
            r.control,
            r.held,
            [(m.stat, m.value, m.open) for m in r.marks],
            r.note,
        )
        for r in d.spec.rows
    ]


def every_class(found: Found) -> Found:
    """`found` with each raw doc's mix and calls holding all 9 classes in
    reverse class order, each class 40 calls of 2 ms."""
    out: Found = []
    for r, docs in found:
        doc: dict[str, Any] = dict(docs["steady"][0] or {})
        names = CLASSES[::-1]
        doc["mix_planned"] = {c: 100 / 9 for c in names}
        doc["class_calls"] = {c: 40 for c in names}
        doc["class_cpu"] = {
            c: {"children": 40, "user_us": 0, "system_us": 0, "voluntary_switches": 0}
            for c in names
        }
        hist = latency_histogram([2 * MS] * 40)
        doc["class_latency"] = {
            c: {"scheme": hist.scheme, "counts": hist.counts} for c in names
        }
        doc["class_span_ns"] = {c: 80 * MS for c in names}
        out.append((r, {"steady": [doc]}))
    return out


def with_tools(found: Found, *nodes: list[ToolIdentity]) -> Found:
    """`found` with node `i` of each record identifying the tools `nodes[i]`,
    each list its own toolchain."""
    out = []
    for r, docs in found:
        assert r.node_facts is not None
        facts = [
            f.model_copy(update={"tools": tools, "tools_digest": f"{i:016x}"})
            for i, (f, tools) in enumerate(zip(r.node_facts, nodes, strict=True))
        ]
        out.append((r.model_copy(update={"node_facts": facts}), docs))
    return out


def test_class_rows() -> None:
    """The steady card leads with a panel per class, view then test, and a row
    per cell at every agents per node, each with its pooled p50 and p99. A
    shared row ends with its p50 over its node-local partner's, or why it has
    no partner, and the node-local row is a control. A class of 90 turns has no
    p99, and its row names the turns."""
    tools = Tools()
    found = tools.sweep(NFS, 1, 2, 4) + [tools.record(XFS, 1, 120, 30)] * 3
    p = steady(view(found))
    assert p.lead.spec.id == "agent.tools:steady:classes:class_latency"
    assert p.lead.spec.title == (
        "Steady turn latency by tool class · p50 and p99 of the turns pooled over "
        "repeats · per turn of the class · log"
    )
    nfs_view, nfs_test, xfs_view, xfs_test = 4063231.0, 9175039.0, 1015807.0, 2031615.0
    unpaired = "no node-local cell at this level"
    assert rows(p.lead) == [
        (
            "view",
            NFS,
            False,
            {"agents_per_rank": "1"},
            [("p50", nfs_view, False), ("p99", nfs_view, False)],
            "×4 over node-local at p50",
        ),
        *(
            (
                "view",
                NFS,
                False,
                {"agents_per_rank": n},
                [("p50", nfs_view, False), ("p99", nfs_view, False)],
                unpaired,
            )
            for n in ("2", "4")
        ),
        (
            "view",
            XFS,
            True,
            {"agents_per_rank": "1"},
            [("p50", xfs_view, False), ("p99", xfs_view, False)],
            "node-local control",
        ),
        (
            "test",
            NFS,
            False,
            {"agents_per_rank": "1"},
            [("p50", nfs_test, False), ("p99", nfs_test, False)],
            "×4.5 over node-local at p50",
        ),
        *(
            (
                "test",
                NFS,
                False,
                {"agents_per_rank": n},
                [("p50", nfs_test, False), ("p99", nfs_test, False)],
                unpaired,
            )
            for n in ("2", "4")
        ),
        (
            "test",
            XFS,
            True,
            {"agents_per_rank": "1"},
            [("p50", xfs_test, False)],
            "p99 n/a · 90 turns · node-local control",
        ),
    ]


def test_control_rows_sit_under_shared_rows() -> None:
    """A node-local system that comes first in the page's order still draws
    its control rows under the shared rows of each class, and its mix rows
    are no control."""
    tools = Tools()
    p = steady(view(tools.sweep(EXT4, 1) + tools.sweep(NFS, 1)))
    assert [(r[0], r[1], r[2]) for r in rows(p.lead)] == [
        ("view", NFS, False),
        ("view", EXT4, True),
        ("test", NFS, False),
        ("test", EXT4, True),
    ]
    # The mix compares no system with another, so it has no control.
    assert {r[2] for r in rows(chart(p, "mix"))} == {False}


def test_partner_without_the_class_has_no_ratio() -> None:
    """A shared row whose node-local partner ran no turn of its class, or has
    no such class, reads `node-local: no p50`."""
    tools = Tools()
    idle = tools.sweep(NFS, 1) + [tools.record(XFS, 1, 120, 0)] * 3
    assert [(r[0], r[1], r[5]) for r in rows(steady(view(idle)).lead)] == [
        ("view", NFS, "×4 over node-local at p50"),
        ("view", XFS, "node-local control"),
        ("test", NFS, "node-local: no p50"),
    ]
    absent = every_class(tools.sweep(NFS, 1)) + tools.sweep(XFS, 1)
    assert [(r[0], r[5]) for r in rows(steady(view(absent)).lead) if r[1] == NFS] == [
        ("view", "×2 over node-local at p50"),
        ("search", "node-local: no p50"),
        ("find", "node-local: no p50"),
        ("list", "node-local: no p50"),
        ("run", "node-local: no p50"),
        ("test", "×1 over node-local at p50"),
        ("git", "node-local: no p50"),
        ("edit", "node-local: no p50"),
        ("other", "node-local: no p50"),
    ]


def test_class_lines_show_local_ratios_and_pair_flags() -> None:
    """A shared system and its node-local partner run on one and two nodes.
    The class numbers give the shared p50 ratios at both placements, and marks
    of the two-node pair carry its kernel confound."""
    tools = Tools()
    found = [
        *tools.sweep(NFS, 1),
        *tools.sweep(XFS, 1),
        *tools.sweep(NFS, 1, hosts=(0, 1)),
        *tools.sweep(XFS, 1, hosts=(0, 1), kernel="6.0.1-test"),
    ]
    lead = steady(view(found)).lead
    assert isinstance(lead.spec, ChartSpec)
    rows = [
        (r.system, r.nodes, r.note)
        for r in lead.table
        if r.x.startswith("view · ") and r.lane.endswith("p50")
    ]
    assert rows == [
        (NFS, 1, "×4 over node-local at p50"),
        (NFS, 2, "×4 over node-local at p50 · confounded pair"),
        (XFS, 1, ""),
        (XFS, 2, ""),
    ]
    confound = "agent client differs: node_facts.kernel"
    caveats = [confound, "node-local: agent client differs: node_facts.kernel"]
    reason = "agent client differs: node_facts.kernel, " + caveats[1]
    assert [
        (s.stat, p.hollow, p.why, p.caveats)
        for s in lead.spec.series
        if s.facet == "view" and s.system == NFS
        for p in s.points
        if p.nodes == 2
    ] == [
        ("p50", True, reason, caveats),
        ("p99", True, reason, caveats),
    ]
    assert all(r.note == "" for r in lead.table if r.system == XFS)


def test_class_lines_name_the_control_placement() -> None:
    """Tool class notes name the 4r·1n control for both a p50 ratio and an
    unavailable p50, and the two-node marks name it in their caveats."""
    tools = Tools()
    found = [
        *tools.sweep(NFS, 2, hosts=HOSTS_4),
        *tools.sweep(NFS, 2, hosts=HOSTS_8),
        *(tools.record(XFS, 2, 240, 0, hosts=HOSTS_4) for _ in range(3)),
    ]
    lead = steady(view(found)).lead
    assert [
        (r.x.split(" · ")[0], r.note)
        for r in lead.table
        if r.system == NFS and r.nodes == 2 and r.lane.endswith("p50")
    ] == [
        ("view", "×4 over node-local 4r·1n at p50"),
        ("test", "node-local 4r·1n: no p50"),
    ]
    assert isinstance(lead.spec, ChartSpec)
    assert [
        p.caveats[-1]
        for s in lead.spec.series
        if s.system == NFS
        for p in s.points
        if p.nodes == 2
    ] == ["control 4r·1n"] * 4


def test_pair_flags_reach_the_shared_rows() -> None:
    """A shared row with a node-local partner is marked as every cost view
    marks the pair: a hollow pair, here a node-local cell of 1 repeat, or a
    confounded one, here a node-local client on another kernel, makes its
    marks hollow, names why in their caveats, and qualifies the row end, and
    a pair that is both, a node-local cell of 1 repeat on another kernel,
    names both. A solid pair leaves the shared row solid, and a shared row
    without a partner takes no pair flag."""
    tools = Tools()

    def shared(found: Found) -> list[tuple[Any, ...]]:
        d = steady(view(found)).lead
        assert isinstance(d.spec, RowSpec)
        return [
            (r.panel, r.note, {(m.hollow, *m.caveats) for m in r.marks})
            for r in d.spec.rows
            if not r.control
        ]

    one_repeat = tools.sweep(NFS, 1) + [tools.record(XFS, 1, 120, 80)]
    assert shared(one_repeat) == [
        (
            "view",
            "×4 over node-local at p50 · hollow pair",
            {(True, "node-local: 1 repeat")},
        ),
        (
            "test",
            "×4.5 over node-local at p50 · hollow pair",
            {(True, "node-local: 1 repeat")},
        ),
    ]
    kernel = tools.sweep(NFS, 1) + tools.sweep(XFS, 1, kernel="6.0.1-test")
    confound = "agent client differs: node_facts.kernel"
    assert shared(kernel) == [
        ("view", "×4 over node-local at p50 · confounded pair", {(True, confound)}),
        ("test", "×4.5 over node-local at p50 · confounded pair", {(True, confound)}),
    ]
    both = tools.sweep(NFS, 1) + [tools.record(XFS, 1, 120, 80, kernel="6.0.1-test")]
    flags = {(True, "node-local: 1 repeat", confound)}
    assert shared(both) == [
        ("view", "×4 over node-local at p50 · hollow and confounded pair", flags),
        ("test", "×4.5 over node-local at p50 · hollow and confounded pair", flags),
    ]
    unpaired = "no node-local cell at this level"
    assert shared(tools.sweep(NFS, 1, 2) + tools.sweep(XFS, 1)) == [
        ("view", "×4 over node-local at p50", {(False,)}),
        ("view", unpaired, {(False,)}),
        ("test", "×4.5 over node-local at p50", {(False,)}),
        ("test", unpaired, {(False,)}),
    ]


def test_class_rows_follow_mix_classes() -> None:
    """Classes take the order of the mix's classes, whatever the order of the
    raw doc, and every one of the 9 is drawn."""
    found = every_class(Tools().sweep(NFS, 1))
    d = steady(view(found)).lead
    assert isinstance(d.spec, RowSpec)
    assert d.spec.panels == CLASSES


def test_mix_rows() -> None:
    """The mix chart has a row per class and cell, its planned share open and
    the share that ran filled, with the change in percentage points."""
    found = [Tools().record(NFS, 1, 151, 99)] * 3
    d = chart(steady(view(found)), "mix")
    assert isinstance(d.spec, RowSpec)
    assert (d.spec.type, d.spec.levels, d.spec.x.unit, d.spec.x.scale) == (
        "pair",
        ["planned", "achieved"],
        "%",
        "linear",
    )
    assert rows(d) == [
        (
            "view",
            NFS,
            False,
            {},
            [("planned", 60.0, True), ("achieved", 60.4, False)],
            "+0.4 pt",
        ),
        (
            "test",
            NFS,
            False,
            {},
            [("planned", 40.0, True), ("achieved", 39.6, False)],
            "-0.4 pt",
        ),
    ]


def test_mix_change_rounds_half_a_tenth_away_from_zero() -> None:
    """The mix chart's change is rounded to one decimal as a pair change is.
    1201 view and 799 test calls against a planned 60% and 40% are exactly
    +0.05 pt and -0.05 pt in counts, and the floats 60.05 and 39.95 land each
    difference a few ulps short of its half, yet they read `+0.1 pt` and
    `-0.1 pt`. 241 and 159 calls are exactly 0.25 pt off the plan, a half that
    the floats hold exactly, and read `+0.3 pt` and `-0.3 pt`, not the `0.2`
    of half to even. 2399 and 1601 calls are 0.025 pt off the plan and read
    `0.0 pt`, never `-0.0 pt` or `+0.0 pt`."""
    tools = Tools()
    found = (
        [tools.record(NFS, 1, 1201, 799)] * 3
        + [tools.record(NFS, 2, 2399, 1601)] * 3
        + [tools.record(NFS, 4, 241, 159)] * 3
    )
    d = chart(steady(view(found)), "mix")
    assert [(r[0], r[3]["agents_per_rank"], r[5]) for r in rows(d)] == [
        ("view", "1", "+0.1 pt"),
        ("view", "2", "0.0 pt"),
        ("view", "4", "+0.3 pt"),
        ("test", "1", "-0.1 pt"),
        ("test", "2", "0.0 pt"),
        ("test", "4", "-0.3 pt"),
    ]


def test_mix_marks_are_never_hollow() -> None:
    """At one repeat the class marks are hollow, but the mix is not judged, so
    its planned mark stays open and its achieved mark filled."""
    p = steady(view([Tools().record(NFS, 1, 151, 99)]))
    hollow = {}
    for form in ("classes", "mix"):
        d = chart(p, form)
        assert isinstance(d.spec, RowSpec)
        hollow[form] = {m.hollow for r in d.spec.rows for m in r.marks}
    assert hollow == {"classes": {True}, "mix": {False}}


def test_charts_without_classes_say_why() -> None:
    """Records without raw docs have no class rows, and records whose agents
    ran no call have no turn latency and no mix."""
    tools = Tools()
    bare: Found = [(r, {}) for r, _ in tools.sweep(NFS, 1)]
    idle = [tools.record(XFS, 1, 0, 0)] * 3
    for found, lead_id in (
        (bare, "agent.tools:steady:ladder:latency:none"),
        (idle, "agent.tools:steady:latency_p50_ns:none"),
    ):
        p = steady(view(found))
        assert "per-class turn latency omitted: no class latency in these cells" in (
            p.footnotes
        )
        assert "tool mix omitted: no class calls in these cells" in p.footnotes
        assert p.lead.spec.id == lead_id


@needs_node
def test_latency_lines_lead_when_classes_are_missing_at_multiple_placements() -> None:
    tools = Tools()
    bare: Found = [
        (r, {})
        for nodes in (1, 2, 4)
        for r, _ in tools.sweep(NFS, 1, hosts=tuple(range(nodes)))
    ]
    dossier = fake_dom.dom(page(bare), "families", "?view=bench&b=agent.tools")
    lead = next(n for n in walk(dossier) if n["tag"] == "figure")
    assert [text(n) for n in walk(lead) if n["tag"] == "h4"] == ["Steady latency"]
    assert [
        (n["attrs"]["data-stat"], n["attrs"]["data-x"])
        for n in walk(lead)
        if "data-stat" in n["attrs"] and "data-x" in n["attrs"]
    ] == [
        (stat, placement)
        for stat in ("p50", "p90", "p99", "max")
        for placement in (
            "1 agent · 1r·1n · 1/rank · 1/node",
            "2 agents · 2r·2n · 1/rank · 1/node",
            "4 agents · 4r·4n · 1/rank · 1/node",
        )
    ]


def test_capacity_charts_say_why() -> None:
    """The steady card asks for the capacity charts of agent.session's steady
    card, so each one it cannot draw names its reason."""
    tools = Tools()
    p = steady(view(tools.sweep(NFS, 1, 2, 4) + tools.sweep(XFS, 1, 2, 4)))
    assert p.footnotes == [
        (
            "difference from node-local along nodes omitted: "
            "a node-local cell at 1r·1n only"
        ),
        (
            "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n, "
            "4 agents · 1r·1n: needs 2 working ranks per repeat; repeats have 1"
        ),
        (
            "slowest-agent chart omitted: no level has a slowest-agent ratio, "
            "which needs 3 or more active agents"
        ),
        "CPU chart omitted: CPU not recorded by these records",
        (
            "CPU pressure chart omitted: not recorded, as on a kernel without "
            "pressure stall information"
        ),
        "agents across nodes chart omitted: no nodes sweep",
    ]


def test_steady_charts_count_turns() -> None:
    """At one placement the classes lead. Turn latency lines along agents and
    stragglers precede the capacity charts, whose slowest-agent chart counts turns.
    The single-rank cell puts rank spread below its floor."""
    tools = Tools()
    p = steady(view(tools.sweep(NFS, 1, 2, 4) + tools.sweep(XFS, 1, 2, 4)))
    assert [d.spec.id.split(":", 2)[2] for d in (p.lead, *p.support)] == [
        "classes:class_latency",
        "latency:agents_total:pack1",
        "stragglers",
        "ops_per_s_per_node:agents_per_node",
        "efficiency:agents_per_node",
        "latency_p50_ns:agents_per_node",
        "latency_p99_ns:agents_per_node",
        "cost:agents_per_node",
        "slowest_ratio:agents_per_node",
        "mix:mix",
    ]
    assert (
        "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n, 4 agents · 1r·1n: "
        "needs 2 working ranks per repeat; repeats have 1"
    ) in p.footnotes
    (slowest,) = [d.spec for d in p.support if ":slowest_ratio:" in d.spec.id]
    assert isinstance(slowest, ChartSpec)
    assert slowest.title == "Slowest agent ÷ median agent · turns · linear from 0"
    assert slowest.y.formula == "slowest agent's turns / median agent's turns"


@needs_node
def test_class_chart_draws_the_held_level() -> None:
    """The class chart holds a row per cell, and the page draws a row per
    system at the agents per node that the card's picker holds."""
    tools = Tools()
    found = tools.sweep(NFS, 1, 2, 4) + tools.sweep(XFS, 1, 2, 4)
    spec = steady(view(found)).lead.spec
    assert isinstance(spec, RowSpec)
    pins = {(r.label, r.held["agents_per_rank"]): r.marks[0].pin for r in spec.rows}
    html = page(found)
    for level in ("1", "4"):
        search = (
            f"?view=bench&b=agent.tools&pin:agent.tools:steady:agents_per_rank={level}"
        )
        (svg,) = [
            n
            for n in walk(fake_dom.dom(html, "families", search))
            if n["tag"] == "svg"
            and n["attrs"].get("aria-label", "").startswith("Steady turn latency")
        ]
        drawn = [
            (n["attrs"]["data-system"], n["attrs"]["data-pin"])
            for n in walk(svg)
            if n["attrs"].get("data-stat") == "p50"
        ]
        # One row per system in each of the view and test panels.
        assert drawn == [(NFS, pins[NFS, level]), (XFS, pins[XFS, level])] * 2


@needs_node
def test_control_rows_are_gray() -> None:
    """The class chart draws a node-local control's marks gray and a shared
    system's in its own color."""
    tools = Tools()
    html = page(tools.sweep(NFS, 1) + tools.sweep(XFS, 1))
    (svg,) = [
        n
        for n in walk(fake_dom.dom(html, "families", "?view=bench&b=agent.tools"))
        if n["tag"] == "svg"
        and n["attrs"].get("aria-label", "").startswith("Steady turn latency")
    ]
    marks = {
        (n["attrs"]["data-system"], n["attrs"]["class"])
        for n in walk(svg)
        if "data-stat" in n["attrs"]
    }
    assert marks == {(NFS, "mark s1"), (XFS, "mark smuted")}


def test_scoreboard_reads_the_turn_cost() -> None:
    """The scoreboard reads each shared cell's p50 difference from node-local per turn
    beside its node-local control, and the card's numbers read each cell's turn p50."""
    tools = Tools()
    v = view(tools.sweep(NFS, 1, 2) + tools.sweep(XFS, 1, 2))
    (row,) = [r for r in v.overview.boards["1r·1n"] if r.benchmark == "agent.tools"]
    assert (
        row.label == "agent.tools · p50 difference from node-local at 2 agents/node ↓"
    )
    assert [(c.system, c.value) for c in row.cells] == [
        (NFS, "+3.00 ms"),
        (XFS, "control · 1.00 ms"),
    ]
    assert {(n.system, n.median) for n in steady(v).numbers} == {
        (NFS, 4 * MS),
        (XFS, 1 * MS),
    }


def test_drawer_keeps_a_cdf_per_class() -> None:
    """A scoreboard cell's drawer data holds each class's pooled CDF, in mix
    order, also from a summary read back from summary.json, whose keys sort
    test before view."""
    found = Tools().sweep(NFS, 1)
    s = summary(found)
    text = json.dumps(s.model_dump(mode="json"), indent=2, sort_keys=True)
    s = Summary.model_validate_json(text)
    v = graphs_view(
        build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}), s, "t"
    )
    (data,) = v.series_data.values()
    assert [(c, s.title, s.points) for c, s in data.classes] == [
        ("view", "Latency CDF · pooled 3 repeats", [(4063231, 360)]),
        ("test", "Latency CDF · pooled 3 repeats", [(9175039, 240)]),
    ]


def drawer(html: str, search: str) -> list[dict[str, Any]]:
    return list(walk(fake_dom.dom(html, "drawer", search)))


def panels(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [n for n in nodes if n["attrs"].get("class") == "dpanel"]


@needs_node
def test_drawer_offers_every_class() -> None:
    """A pinned cell of 9 classes lists each class in the Classes picker and
    opens a panel per class, and `cls` hides the classes it names."""
    found = every_class(Tools().sweep(NFS, 1))
    v = view(found)
    (pin,) = v.series_data
    html = page(found)
    nodes = drawer(html, f"?drawer=open&pin={pin}")
    (picker,) = [n for n in nodes if n["attrs"].get("class") == "chips"]
    assert [text(n) for n in walk(picker) if n["tag"] == "button"] == CLASSES
    pops = [p["attrs"]["data-population"] for p in panels(nodes)]
    assert pops[1:] == [f"{pops[0]} · per turn of class {c}" for c in CLASSES]
    hidden = drawer(html, f"?drawer=open&pin={pin}&cls=view,git")
    assert [p["attrs"]["data-population"] for p in panels(hidden)][1:] == [
        f"{pops[0]} · per turn of class {c}"
        for c in CLASSES
        if c not in ("view", "git")
    ]


@needs_node
def test_class_populations_never_share_an_axis() -> None:
    """Two pinned systems overlay per class, and each class panel holds one
    CDF of its own class only."""
    tools = Tools()
    found = tools.sweep(NFS, 1) + tools.sweep(XFS, 1)
    v = view(found)
    pins = "&".join(f"pin={p}" for p in sorted(v.series_data))
    nodes = drawer(page(found), f"?drawer=open&{pins}")
    by_pop = {p["attrs"]["data-population"]: p for p in panels(nodes)}
    view_panel, test_panel = [p for k, p in by_pop.items() if "per turn of class" in k]
    tops = []
    for panel in (view_panel, test_panel):
        (figure,) = [n for n in walk(panel) if n["tag"] == "figure"]
        assert len([n for n in walk(figure) if n["tag"] == "polyline"]) == 4
        cells = [text(n) for n in walk(figure) if n["tag"] == "td"]
        tops.append(sorted(set(cells[2::5])))
    # Each panel's table holds the turns of its own class only.
    assert tops == [["1.02 ms", "4.06 ms"], ["2.03 ms", "9.18 ms"]]


def test_mixed_toolchain_state() -> None:
    """The steady card names each system's tools: the scope of a mixed
    toolchain finding on its own cells, a libc drift among them, else the
    versions its nodes read, a
    tool a node could not read by its error, a tool that printed no version
    as such, else that no tool was identified. Neither a mixed toolchain of
    another benchmark's cells nor another finding of its own, such as few
    repeats, makes its tools differ, no other benchmark's card names tools,
    and a system without a cell of the card has no line."""
    tools = Tools()
    mixed = with_tools(tools.sweep(NFS, 1, hosts=(0, 1)), [GIT], [OLD_GIT])
    once = with_tools([tools.record(XFS, 1, 120, 80, hosts=(0, 1))], *[[GIT, GREP]] * 2)
    session = with_tools(
        [tools.record(XFS, 1, 100, 100, scenario="agent.session", hosts=(0, 1))] * 3,
        [GIT],
        [OLD_GIT],
    )
    found = mixed + once + session
    kinds = {(f.kind, f.target) for f in summary(found).findings}
    assert {
        ("mixed toolchain", NFS),
        ("mixed toolchain", XFS),
        ("few repeats", XFS),
    } <= kinds
    v = view(found)
    assert steady(v).tools == [
        (
            f"{NFS}: tools differ: agent.tools ranks=2 git: git version 2.39.3 "
            "(cccccccccccc) on 1 host, git version 2.43.0 (aaaaaaaaaaaa) on 1 host"
        ),
        f"{XFS}: git version 2.43.0 · grep: not found on PATH",
    ]
    (b,) = [b for b in v.benchmarks if b.name == "agent.session"]
    assert [p.tools for p in b.parts] == [[]] * len(b.parts)
    alone = (
        tools.sweep(XFS, 1)
        + [tools.record(NFS, 1, 100, 100, scenario="agent.session")] * 3
    )
    assert steady(view(alone)).tools == [f"{XFS}: tool identity not recorded"]
    quiet = with_tools(tools.sweep(XFS, 1), [QUIET_GIT])
    assert steady(view(quiet)).tools == [f"{XFS}: git: version not printed"]
    # Hosts whose libc differs under one git give a scope on libc.
    libc = [
        (
            r.model_copy(
                update={
                    "node_facts": [
                        f.model_copy(update={"libc": v})
                        for f, v in zip(
                            r.node_facts or [], ["glibc 2.35", "glibc 2.39"]
                        )
                    ]
                }
            ),
            docs,
        )
        for r, docs in with_tools(tools.sweep(NFS, 1, hosts=(0, 1)), [GIT], [GIT])
    ]
    assert steady(view(libc)).tools == [
        (
            f"{NFS}: tools differ: agent.tools ranks=2 libc: glibc 2.35 on 1 host, "
            "glibc 2.39 on 1 host"
        )
    ]


@needs_node
def test_dossier_leads_with_classes_then_tools() -> None:
    """The Dossier draws the tool lines under its header and the class chart
    before the capacity charts, with its legend of pooled turns."""
    tools = Tools()
    found = with_tools(tools.sweep(NFS, 1, 2, 4), [GIT]) + tools.sweep(XFS, 1, 2, 4)
    nodes = list(
        walk(fake_dom.dom(page(found), "families", "?view=bench&b=agent.tools"))
    )
    marks = {
        (n["tag"], n["attrs"]["data-stat"]) for n in nodes if "data-stat" in n["attrs"]
    }
    assert ("circle", "p50") in marks
    assert ("polygon", "p99") in marks
    notes = [text(n) for n in nodes if n["tag"] == "p"]
    assert f"{NFS}: git version 2.43.0" in notes
    assert "p50 ● · p99 ▲, each of the class's turns pooled over repeats" in notes
    titles = [
        n["attrs"]["aria-label"]
        for n in nodes
        if n["tag"] == "svg" and "aria-label" in n["attrs"]
    ]
    assert [t.split(" · ")[0] for t in titles[:3]] == [
        "Steady turn latency by tool class",
        "Steady tool mix",
        "Agents per node, log2 (Nr·Mn: N ranks on M nodes)",
    ]
    (side,) = [n for n in nodes if n["tag"] == "aside"]
    assert [text(n) for n in walk(side) if n["tag"] == "h4"] == ["Steady tool mix"]
    assert [text(n) for n in nodes if n["tag"] == "h4"][-2:] == [
        "Steady latency",
        "Steady stragglers",
    ]
    assert titles[-1] == (
        "Agents on 1 node, log2 (Nr·Mn: N ranks on M nodes · "
        "agents per rank · agents per node)"
    )


@needs_node
def test_selection_in_a_capacity_chart_leads_with_the_grid() -> None:
    """At 4 agents per node no cell has class latency, so the card's
    selection there is in a capacity chart, and the Dossier draws the
    capacity charts first, each once."""
    tools = Tools()
    found = [
        tools.record(fs, n, 120 * n, 80 * n, listed=1 if n == 4 else None)
        for fs in (NFS, XFS)
        for n in (1, 2, 4)
        for _ in range(3)
    ]
    search = "?view=bench&b=agent.tools&pin:agent.tools:steady:agents_per_rank=4"
    nodes = list(walk(fake_dom.dom(page(found), "families", search)))
    titles = [
        n["attrs"]["aria-label"]
        for n in nodes
        if n["tag"] == "svg" and n["attrs"].get("aria-label")
    ]
    capacity = "Agents per node, log2 (Nr·Mn: N ranks on M nodes)"
    assert titles[0] == capacity
    assert titles.count(capacity) == 5


@needs_node
def test_board_and_answers_of_the_steady_card() -> None:
    """agent.tools is one of the featured benchmarks, whose Board tile draws the class
    chart, and the Dossier's answer tiles read each cell's turn p50."""
    tools = Tools()
    html = page(tools.sweep(NFS, 1, 2) + tools.sweep(XFS, 1, 2))
    board = list(walk(fake_dom.dom(html, "families", "?view=board&pick=@featured")))
    (tile,) = [n for n in board if n["tag"] == "article" and "agent.tools" in text(n)]
    (svg, *_) = [n for n in walk(tile) if n["tag"] == "svg"]
    assert svg["attrs"]["aria-label"].startswith("Steady turn latency by tool class")
    dossier = walk(fake_dom.dom(html, "families", "?view=bench&b=agent.tools"))
    (answers, *_) = [n for n in dossier if n["attrs"].get("class") == "answers"]
    assert f"{NFS}4 ms4–4 ms · 3 repeats" in text(answers)


@needs_node
def test_drawer_class_key() -> None:
    """The `cls` key keeps the classes it hides and drops a name no pin holds,
    and a pin without classes has no Classes picker."""
    tools = Tools()
    found = tools.sweep(NFS, 1)
    html = page(found)
    (pin,) = view(found).series_data
    url = fake_dom.dom(html, ":url", f"?drawer=open&pin={pin}&cls=view,bogus")
    assert "cls=view" in url
    assert "bogus" not in url
    session = [tools.record(XFS, 1, 100, 100, scenario="agent.session")] * 3
    (other,) = view(session).series_data
    nodes = drawer(page(session), f"?drawer=open&pin={other}")
    assert panels(nodes)
    assert not [n for n in nodes if n["attrs"].get("class") == "chips"]
