# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page's agent KPI tiles, the verdict band's line of unpromised
hazards, and the lead map grids of the Overview and the `agent.session` capacity
card, which copy text from the summary's `capacity_surface`, `agent_cost`,
`hazards`, and `lead_map` rows and rank no system."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from typing import Any, NamedTuple

import pytest
from support import fake_dom
from support.hazards import (
    LABELS,
    LOCK,
    append_outcome,
    check,
    local_a,
    nfs_a,
    with_hazards,
)
from support.node import needs_node
from support.policy import proved
from support.records import GIT_2_39, GIT_2_43, T0, make_phase, make_record, with_tools
from test_agent_cost import CPU_64, XFS, Runs, Sweep, summary
from test_agent_scoreboard import lustre, three
from test_agent_tools_summary import Tools
from test_capacity_card import LEVELS, fixture_a, level
from test_graphs_page import text, walk
from test_lead_map import LUSTRE_P50, NFS, NFS_P50, systems
from test_lead_map import level as lead_level

from prism_bench.dashboard.chart_rules import LeadCell, LeadGrid, lead_grids
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import GraphsView, graphs_view, render_graphs
from prism_bench.dashboard.overview import Kpi
from prism_bench.record import PhaseHazards, RunRecord, ToolIdentity
from prism_bench.scenarios import load_scenario
from prism_bench.summary import Summary, build_summary

SHARED = "nfs4:/mnt/shared"
LUSTRE = "lustre:/mnt/lustre"
CROSSOVER = (
    "lower step p50: LUSTRE at 1, tie at 4, NFS at 8 agents/node; crossover "
    "between 1 and 8 agents/node (tie at 4; 2 not run)"
)
COST_CAPTION = "14 of 14 levels paired, 0 confounded, 0 hollow, 0 unpaired"
HELD = (
    "closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · private · "
    "peer reads 0 · 1 rank/node"
)
TOOLS_HELD = (
    "agent.tools turn · think 0 · mix bash-only@1 · repo repo-medium@1 · 1 rank/node"
)
BAND_CLAUSES = (
    "lost 50 of 100 appends in coord.append at 2r·2n, lock wait max 11.0 s in "
    "coord.lock at 3r·1n, 6 of 8 first stat polls stale (delay p50 at most 3.02 s) "
    "in swarm.board at 2r·1n"
)
BAND = f"ⓘ Unpromised on nfs_a: {BAND_CLAUSES}"


def view(s: Summary, records: list[RunRecord]) -> GraphsView:
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    return graphs_view(runs, s, "t")


def page(s: Summary, records: list[RunRecord]) -> str:
    runs = build_explorer(s, {f"{r.run_id}.json": r for r in records})
    return render_graphs(runs, s, "t")


def kpis(s: Summary, records: list[RunRecord]) -> list[Kpi]:
    return view(s, records).overview.agent_kpis


def kpi(s: Summary, records: list[RunRecord], tile_id: str) -> Kpi:
    """Return the one agent tile of `s` whose id is `tile_id`."""
    (tile,) = [k for k in kpis(s, records) if k.id == tile_id]
    return tile


@pytest.fixture(scope="module")
def agents() -> tuple[Summary, list[RunRecord]]:
    """The known answer's NFS, lustre, and xfs sweeps beside the `nfs_a`
    records whose phases count lost appends, long lock waits, and stale
    polls."""
    found = three()
    records = [r for r, _ in found] + nfs_a()
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    return s, records


def test_agent_kpi_row(agents: tuple[Summary, list[RunRecord]]) -> None:
    """The frontier tile gives each agents sweep's short frontier, the
    node-local one as a control; the cost tile each shared sweep's cost p50 at
    its first and last paired level; the hazards tile the kinds that count an
    outcome, append, lock wait, and stale read, on 1 of 4 targets."""
    s, records = agents
    found = kpis(s, records)
    assert [k.model_dump(exclude={"title", "note"}) for k in found] == [
        {
            "id": "frontier",
            "value": None,
            "caption": f"tested levels only; held: {HELD}",
            "state": None,
            "rows": ["agent.session"],
            "lines": [
                f"{LUSTRE}: 32 to 64",
                f"{SHARED}: 32 to 64",
                f"{XFS} (control): 32 to 64",
            ],
            "notes": [
                f"held on {LUSTRE}: {HELD} · effective CPUs 64",
                f"held on {SHARED}: {HELD} · effective CPUs 64",
                f"held on {XFS}: {HELD} · effective CPUs 64",
            ],
        },
        {
            "id": "cost",
            "value": None,
            "caption": COST_CAPTION,
            "state": None,
            "rows": ["agent.session"],
            "lines": [
                f"{LUSTRE}: +18.0 ms at 1 → +25.0 ms at 64 agents/node",
                f"{SHARED}: +19.0 ms at 1 → +22.0 ms at 64 agents/node",
            ],
            "notes": [],
        },
        {
            "id": "hazards",
            "value": "3 kinds on 1 of 4 targets",
            "caption": "promised violations: 0 · all placements",
            "state": None,
            "rows": ["coord.append", "coord.lock", "swarm.board"],
            "lines": [],
            "notes": [],
        },
    ]
    assert [k.title for k in found] == [
        "Agents per node (slowdown rule)",
        "Difference from node-local at the same density (p50)",
        "Unpromised hazards",
    ]


DATA_WRITE = make_record(
    make_phase([(0, 10**9, 16_384_000, 1000)], name="write"),
    fs_type="nfs4",
    path="/mnt/shared",
)
"""A `data.write` record on the shared target, whose scoreboard row a click on
an agent tile hides."""
AgentRuns = Sequence[tuple[RunRecord, Mapping[str, list[Any]]]]
"""Records of agents sweeps and their raw steady docs, as `Tools` and `Runs`
write them."""
SESSION = ["agent.session"]
TOOLS = ["agent.tools"]
BOTH = ["agent.session", "agent.tools"]


def steps(runs: Runs, target: str, *levels: int) -> Sweep:
    """Return an `agent.session` sweep of `levels` agents per node on `target`,
    3 repeats a level at 500 steps/s per agent, as `level` writes them."""
    return [x for n in levels for x in level(runs, target, n, [500 * n] * 3)]


class TileCase(NamedTuple):
    """Agents sweeps beside `DATA_WRITE` and what the Overview shows of them:
    `sweeps` writes the records and raw steady docs of the sweeps, `rows` are
    the scoreboard rows before a click, `frontier` and `cost` the scenarios of
    the rows that the frontier tile and the cost tile read, which a click on
    the tile keeps, `caption` the cost tile's caption, and `frontier_text`
    and `cost_text` the whole text of each tile, which a click names."""

    sweeps: Callable[[Tools, Runs], AgentRuns]
    rows: list[str]
    frontier: list[str]
    cost: list[str]
    caption: str
    frontier_text: str
    cost_text: str


TILE_CASES = {
    # A shared sweep beside its node-local control, of one scenario.
    "session-only": TileCase(
        lambda tools, runs: [*steps(runs, SHARED, 1, 2, 4), *steps(runs, XFS, 1, 2, 4)],
        ["data.write", *SESSION],
        SESSION,
        SESSION,
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥4"
        f"{XFS} (control): ≥4"
        f"tested levels only; held: {HELD}",
        "Difference from node-local at the same density (p50)"
        f"{SHARED}: +0 ns at 1 → +0 ns at 4 agents/node"
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
    ),
    "tools-only": TileCase(
        lambda tools, runs: [*tools.sweep(SHARED, 1, 2, 4), *tools.sweep(XFS, 1, 2, 4)],
        ["data.write", *TOOLS],
        TOOLS,
        TOOLS,
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥4"
        f"{XFS} (control): ≥4"
        f"tested levels only; held: {TOOLS_HELD}",
        "Difference from node-local at the same density (p50)"
        f"{SHARED}: +3.00 ms at 1 → +3.00 ms at 4 agents/node"
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
    ),
    # A shared sweep without a control, whose cost rows are all unpaired.
    "tools-unpaired": TileCase(
        lambda tools, runs: tools.sweep(SHARED, 1, 2, 4),
        ["data.write", *TOOLS],
        TOOLS,
        TOOLS,
        "0 of 3 levels paired, 0 confounded, 0 hollow, 3 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥4"
        f"tested levels only; held: {TOOLS_HELD}",
        "Difference from node-local at the same density (p50)"
        "0 of 3 levels paired, 0 confounded, 0 hollow, 3 unpaired",
    ),
    # The control's widest sweep is of agent.session, and the shared target's
    # of agent.tools, whose control sweep gives its cost rows.
    "session-control": TileCase(
        lambda tools, runs: [
            *tools.sweep(SHARED, 1, 2),
            *tools.sweep(XFS, 1, 2),
            *steps(runs, XFS, 1, 2, 4),
        ],
        ["data.write", *BOTH],
        BOTH,
        TOOLS,
        "2 of 2 levels paired, 0 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥2"
        f"{XFS} (control): ≥4"
        "tested levels only; held lines differ",
        "Difference from node-local at the same density (p50)"
        f"{SHARED}: +3.00 ms at 1 → +3.00 ms at 2 agents/node"
        "2 of 2 levels paired, 0 confounded, 0 hollow, 0 unpaired",
    ),
    # An agent.session sweep on each target loses to the wider agent.tools
    # sweep there, though it has cost rows.
    "tools-widest": TileCase(
        lambda tools, runs: [
            *tools.sweep(SHARED, 1, 2, 4),
            *tools.sweep(XFS, 1, 2, 4),
            *steps(runs, SHARED, 1, 2),
            *steps(runs, XFS, 1, 2),
        ],
        ["data.write", *BOTH],
        TOOLS,
        TOOLS,
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥4"
        f"{XFS} (control): ≥4"
        f"tested levels only; held: {TOOLS_HELD}",
        "Difference from node-local at the same density (p50)"
        f"{SHARED}: +3.00 ms at 1 → +3.00 ms at 4 agents/node"
        "3 of 3 levels paired, 0 confounded, 0 hollow, 0 unpaired",
    ),
    # Lustre's agent.session sweep and the shared target's agent.tools sweep
    # both have paired cost rows.
    "both-costs": TileCase(
        lambda tools, runs: [
            *tools.sweep(SHARED, 1, 2, 4),
            *tools.sweep(XFS, 1, 2, 4),
            *lustre(runs, levels=(1, 2)),
            *steps(runs, XFS, 1, 2),
        ],
        ["data.write", *BOTH],
        BOTH,
        BOTH,
        "5 of 5 levels paired, 0 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{LUSTRE}: ≥2"
        f"{SHARED}: ≥4"
        f"{XFS} (control): ≥4"
        "tested levels only; held lines differ",
        "Difference from node-local at the same density (p50)"
        f"{LUSTRE}: -1.00 ms at 1 → -1.00 ms at 2 agents/node"
        f"{SHARED}: +3.00 ms at 1 → +3.00 ms at 4 agents/node"
        "5 of 5 levels paired, 0 confounded, 0 hollow, 0 unpaired",
    ),
    # The shared agent.tools sweep has no control, so only its unpaired cost
    # rows add agent.tools to the cost tile.
    "unpaired-tools": TileCase(
        lambda tools, runs: [
            *tools.sweep(SHARED, 1, 2),
            *lustre(runs, levels=(1, 2, 4)),
            *steps(runs, XFS, 1, 2, 4),
        ],
        ["data.write", *BOTH],
        BOTH,
        BOTH,
        "3 of 5 levels paired, 0 confounded, 0 hollow, 2 unpaired",
        "Agents per node (slowdown rule)"
        f"{LUSTRE}: ≥4"
        f"{SHARED}: ≥2"
        f"{XFS} (control): ≥4"
        "tested levels only; held lines differ",
        "Difference from node-local at the same density (p50)"
        f"{LUSTRE}: -1.00 ms at 1 → -1.00 ms at 4 agents/node"
        "3 of 5 levels paired, 0 confounded, 0 hollow, 2 unpaired",
    ),
    # The node-local control ran another kernel, so every cost row of the
    # shared agent.tools sweep names the agent client as a confound.
    "all-confounded": TileCase(
        lambda tools, runs: [
            *tools.sweep(SHARED, 1, 2),
            *tools.sweep(XFS, 1, 2, kernel="6.0.1-test"),
        ],
        ["data.write", *TOOLS],
        TOOLS,
        TOOLS,
        "0 of 2 levels paired, 2 confounded, 0 hollow, 0 unpaired",
        "Agents per node (slowdown rule)"
        f"{SHARED}: ≥2"
        f"{XFS} (control): ≥2"
        f"tested levels only; held: {TOOLS_HELD}",
        "Difference from node-local at the same density (p50)"
        "0 of 2 levels paired, 2 confounded, 0 hollow, 0 unpaired",
    ),
}
"""The cases of the agent tiles' rows, by name."""


@pytest.fixture(scope="module")
def agent_cases() -> dict[str, tuple[Summary, list[RunRecord]]]:
    """The summary and records of each case of `TILE_CASES`, by name."""
    out = {}
    for name, case in TILE_CASES.items():
        found = case.sweeps(Tools(), Runs())
        records = [*(r for r, _ in found), DATA_WRITE]
        raws = {r.run_id: d for r, d in found}
        out[name] = (build_summary(records, raws=raws), records)
    return out


@pytest.mark.parametrize("case", TILE_CASES)
def test_agent_tiles_keep_the_scenarios_they_read(
    case: str, agent_cases: dict[str, tuple[Summary, list[RunRecord]]]
) -> None:
    """Without hazard rows the agent row holds the frontier and cost tiles and no
    other. The frontier tile keeps the scenarios of the sweeps it reads, the
    widest of each system, and the cost tile those of the cost rows it counts,
    paired or not, of those sweeps. A narrower sweep adds no scenario, even with
    cost rows of its own."""
    want = TILE_CASES[case]
    tiles = kpis(*agent_cases[case])
    assert [k.id for k in tiles] == ["frontier", "cost"]
    frontier, cost = tiles
    assert (frontier.rows, cost.rows, cost.caption) == (
        want.frontier,
        want.cost,
        want.caption,
    )


def scoreboard(html: str, *presses: str) -> list[str]:
    """Return the benchmark of each scoreboard row that the Overview of `html`
    shows after a press on the tile of each whole text of `presses`."""
    overview = fake_dom.dom(
        html, "overview", "?view=overview", *(f"press=:{t}" for t in presses)
    )
    (body,) = [n for n in walk(overview) if n["tag"] == "tbody"]
    return [
        text(tr["children"][0]).split(" · ")[0]
        for tr in body["children"]
        if tr["attrs"].get("class") != "famrow"
    ]


@needs_node
@pytest.mark.parametrize("case", TILE_CASES)
def test_agent_tile_clicks_keep_their_scoreboard_rows(
    case: str, agent_cases: dict[str, tuple[Summary, list[RunRecord]]]
) -> None:
    """Before a click the scoreboard shows every row. A click on the frontier
    tile keeps the rows of the scenarios of its sweeps, a click on the cost tile
    those of its cost rows, and a second click on either tile shows every row
    again."""
    want = TILE_CASES[case]
    html = page(*agent_cases[case])
    assert scoreboard(html) == want.rows
    texts = [want.frontier_text, want.cost_text]
    assert [scoreboard(html, t) for t in texts] == [want.frontier, want.cost]
    assert [scoreboard(html, t, t) for t in texts] == [want.rows, want.rows]


def test_agent_tiles_without_their_rows() -> None:
    """A tile without its input rows is left out: a node-local sweep alone
    gives the frontier and no cost, hazard rows that count no outcome give a
    hazards tile of 0 kinds and no other, and a nodes sweep alone gives no
    tile."""
    runs = Runs()
    found = [x for n in (1, 2, 4) for x in level(runs, XFS, n, [500 * n] * 3)]
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    assert [k.lines for k in kpis(s, records)] == [[f"{XFS} (control): ≥4"]]
    clean = clean_appends()
    s = build_summary(clean)
    assert [(k.id, k.value, k.rows) for k in kpis(s, clean)] == [
        ("hazards", "0 kinds on 0 of 1 target", [])
    ]
    runs = Runs()
    nodes = []
    for hosts in ((0,), (0, 1)):
        nodes += lead_level(runs, SHARED, 4, NFS_P50[1], hosts=hosts)
    records = [r for r, _ in nodes]
    s = build_summary(records, raws={r.run_id: d for r, d in nodes})
    assert [x.sweep for x in s.capacity_surface] == ["nodes"]
    assert kpis(s, records) == []


@pytest.mark.parametrize(
    ("targets", "caption"),
    [
        ({SHARED: 3}, "0 of 3 levels paired, 0 confounded, 0 hollow, 3 unpaired"),
        (
            {SHARED: 1, XFS: 1},
            "0 of 3 levels paired, 0 confounded, 3 hollow, 0 unpaired",
        ),
    ],
)
def test_cost_tile_without_a_paired_level(
    targets: dict[str, int], caption: str
) -> None:
    """A shared sweep without a node-local control has no paired level, nor
    does one whose levels each hold one repeat beside its control, so the cost
    tile counts their unpaired or hollow levels, gives no line, and keeps the
    `agent.session` row of those levels."""
    runs = Runs()
    found = [
        x
        for n in (1, 2, 4)
        for target, repeats in targets.items()
        for x in level(runs, target, n, [100 * n] * repeats)
    ]
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    cost = kpi(s, records, "cost")
    assert (cost.caption, cost.lines, cost.rows) == (caption, [], ["agent.session"])


@pytest.mark.parametrize(
    ("local", "repeats", "caption", "lines"),
    [
        pytest.param(
            GIT_2_43,
            3,
            "2 of 2 levels paired, 0 confounded, 0 hollow, 0 unpaired",
            [f"{SHARED}: +18.3 ms at 1 → +31.8 ms at 128 agents/node"],
            id="same-tools",
        ),
        pytest.param(
            GIT_2_39,
            3,
            "0 of 2 levels paired, 2 confounded, 0 hollow, 0 unpaired",
            [],
            id="other-tools",
        ),
        pytest.param(
            GIT_2_39,
            1,
            "0 of 2 levels paired, 0 confounded, 2 hollow, 0 unpaired",
            [],
            id="other-tools-one-control-repeat",
        ),
    ],
)
def test_cost_tile_leaves_out_a_confounded_pair(
    local: ToolIdentity, repeats: int, caption: str, lines: list[str]
) -> None:
    """The shared repeats ran git 2.43 at 1 and 128 agents per node, and so
    did the node-local ones, or they ran git 2.39, so each pair names the tool
    binaries as a confound. The cost tile states no confounded pair's
    difference from node-local: it counts such a level as confounded and
    gives the system no line. When the node-local control ran `repeats` 1 at
    each level, each pair is also hollow, and the tile counts it as hollow."""
    runs = Runs()
    found = [(with_tools(r, [GIT_2_43]), d) for r, d in runs.shared(1, 128)]
    found += [
        (with_tools(r, [local]), d)
        for i, (r, d) in enumerate(runs.local(1, 128))
        if i % 3 < repeats
    ]
    records = [r for r, _ in found]
    tile = kpi(summary(found), records, "cost")
    assert (tile.caption, tile.lines) == (caption, lines)


@pytest.mark.parametrize(
    ("count", "rest"), [(4, []), (5, ["+1 more"]), (6, ["+2 more"])]
)
def test_tiles_name_four_systems_then_the_rest(count: int, rest: list[str]) -> None:
    """A tile names up to 4 systems, and past 4 the first 4 and a count of the
    others."""
    runs = Runs()
    targets = [f"nfs4:/mnt/s{i}" for i in range(count)]
    found = [x for t in targets for n in (1, 2) for x in level(runs, t, n, [100 * n])]
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    lines = kpi(s, records, "frontier").lines
    assert lines == [f"{t}: no reference" for t in targets[:4]] + rest


def test_tiles_follow_the_page_system_order() -> None:
    """A tile lists the systems in the page's order, that of the run names,
    not in the summary's order by label."""
    runs = Runs()
    found = [
        x
        for target, slows in ((SHARED, True), (LUSTRE, False))
        for n in (1, 2, 8)
        for x in level(runs, target, n, [45 * (min(n, 2) if slows else n)] * 3)
    ]
    records = [r for r, _ in found]
    names = {r.run_id: "b" if r.target.path == "/mnt/shared" else "a" for r in records}
    s = build_summary(records, raws={r.run_id: d for r, d in found}, runs=names)
    assert [x.target_label for x in s.capacity_surface] == ["a", "b"]
    assert kpi(s, records, "frontier").lines == ["b: 2 to 8", "a: ≥8"]


@pytest.mark.parametrize(
    ("scale", "widths"),
    [
        pytest.param(0.25, [3, 7], id="0.25", marks=pytest.mark.integration),
        pytest.param(0.5, [7, 3], id="0.5"),
    ],
)
def test_frontier_reads_the_widest_sweep(scale: float, widths: list[int]) -> None:
    """Of a system's agents sweeps, the tiles read the one with the most
    levels, not a 3-level variant before or after it in the summary. Both cases build
    the summary of their sweeps and, for each of two tiles, the run explorer and the
    graphs view, and the `0.25` case took over 2 s on CI, so it runs with the
    integration tests."""
    runs = Runs()
    found = fixture_a(runs)
    for n in (1, 2, 4):
        variant = {"think_scale": scale}
        found += level(runs, SHARED, n, [45 * n] * 3, 26.0 + n, params=variant)
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0, params=variant)
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    rows = [x for x in s.capacity_surface if x.target_label == SHARED]
    assert [len(x.levels) for x in rows] == widths
    assert f"{SHARED}: 32 to 64" in kpi(s, records, "frontier").lines
    assert (
        f"{SHARED}: +19.0 ms at 1 → +22.0 ms at 64 agents/node"
        in kpi(s, records, "cost").lines
    )


@pytest.mark.parametrize(("slow", "frontier"), [(0.25, "2 to 4"), (0.5, "≥4")])
def test_frontier_reads_the_first_of_equally_wide_sweeps(
    slow: float, frontier: str
) -> None:
    """Of two agents sweeps of 3 levels, the tile reads the first in the
    summary, the one at think scale 0.25, whether it slows at 4 or not."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        for scale in (0.25, 0.5):
            rates = [100 * min(n, 2) if scale == slow else 100 * n] * 3
            found += level(runs, SHARED, n, rates, params={"think_scale": scale})
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    assert kpi(s, records, "frontier").lines == [f"{SHARED}: {frontier}"]


@pytest.mark.parametrize(
    ("shared", "caption", "notes"),
    [
        (False, "held line not recorded", [f"held on {LUSTRE}: not recorded"]),
        (
            True,
            "held lines differ",
            [
                f"held on {LUSTRE}: not recorded",
                f"held on {SHARED}: {HELD} · effective CPUs 64",
            ],
        ),
    ],
)
def test_frontier_caption_without_a_held_line(
    shared: bool, caption: str, notes: list[str]
) -> None:
    """A sweep whose every level 1 record failed holds no held line, which the
    caption says when no system holds one, and its note says beside a system
    that holds one."""
    runs = Runs()
    found = [
        *level(runs, LUSTRE, 1, [45] * 3, status="failed"),
        *level(runs, LUSTRE, 2, [90] * 3),
        *level(runs, LUSTRE, 8, [360] * 3),
    ]
    if shared:
        found += [x for n in (1, 2, 8) for x in level(runs, SHARED, n, [45 * n] * 3)]
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    tile = kpi(s, records, "frontier")
    assert (tile.caption, tile.lines[0], tile.notes) == (
        f"tested levels only; {caption}",
        f"{LUSTRE}: no reference",
        notes,
    )


@pytest.mark.parametrize(
    ("lustre", "caption", "held"),
    [
        (
            {"cpu": proved({**CPU_64, "cpus": 32, "allowed_cpus": 32})},
            f"held: {HELD}",
            f"{HELD} · effective CPUs 32",
        ),
        (
            {"params": {"num_files": 2000}},
            "held lines differ",
            f"{HELD.replace('1,000', '2,000')} · effective CPUs 64",
        ),
    ],
)
def test_frontier_caption_of_differing_held_lines(
    lustre: dict[str, Any], caption: str, held: str
) -> None:
    """The caption gives the held line the systems share but their effective
    CPUs, or says that their held lines differ, as a lustre sweep at 2,000
    files beside NFS and xfs at 1,000 does, and each note gives a system's
    own held line."""
    runs = Runs()
    found = fixture_a(runs)
    for n in (1, 2, 4):
        found += level(runs, LUSTRE, n, [45 * n] * 3, **lustre)
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    tile = kpi(s, records, "frontier")
    assert (tile.caption, tile.notes) == (
        f"tested levels only; {caption}",
        [
            f"held on {LUSTRE}: {held}",
            f"held on {SHARED}: {HELD} · effective CPUs 64",
            f"held on {XFS}: {HELD} · effective CPUs 64",
        ],
    )


def clean_appends() -> list[RunRecord]:
    phase = make_phase([(0, 10**8, 0, 50), (1, 10**8, 0, 50)], name="append")
    return [
        make_record(
            with_hazards(phase, PhaseHazards(append=append_outcome(0))),
            scenario="coord.append",
            path="/mnt/nfs_a",
            fs_type="nfs4",
        )
    ]


def lost_appends(path: str, minute: int, lost: int = 10) -> RunRecord:
    phase = make_phase([(0, 10**8, 0, 50), (1, 10**8, 0, 50)], name="append")
    return make_record(
        with_hazards(phase, PhaseHazards(append=append_outcome(lost))),
        scenario="coord.append",
        started_at=T0 + timedelta(minutes=minute),
        path=path,
        fs_type="nfs4",
    )


def band(records: list[RunRecord], labels: dict[str, str]) -> str | None:
    s = build_summary(records, labels=labels)
    return view(s, records).overview.band_hazards


def test_verdict_band_hazard_line() -> None:
    """The band's second line gives the unpromised clauses of the hazard line
    of the target with the most kinds that count an outcome, not the first by
    label, from that target's rows alone, and of the first by label of two
    with one kind each, whichever kind comes first. Hazard rows that count no outcome give no line."""
    assert band(nfs_a() + local_a(), LABELS) == BAND
    z = {"nfs4:/mnt/nfs_a": "z", "nfs4:/mnt/a": "a"}
    found = band([*nfs_a(), lost_appends("/mnt/a", 9, lost=90)], z)
    assert found == BAND.replace("nfs_a", "z")
    two = {"nfs4:/mnt/b": "b", "nfs4:/mnt/a": "a"}
    records = [lost_appends("/mnt/b", 0), lost_appends("/mnt/a", 1)]
    assert band(records, two) == (
        "ⓘ Unpromised on a: lost 10 of 100 appends in coord.append at 2r·2n"
    )
    lock = make_record(
        with_hazards(
            make_phase([(0, 10**9, 0, 10)], name="lock"), PhaseHazards(lock_wait=LOCK)
        ),
        scenario="coord.lock",
        started_at=T0 + timedelta(minutes=1),
        path="/mnt/a",
        fs_type="nfs4",
    )
    found = band([lost_appends("/mnt/b", 0), lock], two)
    assert found == "ⓘ Unpromised on a: lock wait max 11.0 s in coord.lock at 1r·1n"
    hazards = kpi(build_summary(records, labels=two), records, "hazards")
    assert hazards.value == "1 kind on 2 of 2 targets"
    assert band(clean_appends(), {}) is None


def test_hazards_read_only_selected_records() -> None:
    """A record that a later attempt of its job superseded adds neither its
    unpromised violation to the band nor its promised one to the tile. A
    selected record on another target adds its promised violations to the
    tile, and its unpromised ones stay out of the band's target's line."""
    phase = make_phase([(0, 10**8, 0, 50), (1, 10**8, 0, 50)], name="append")
    semantics = [
        check("atomic_replace", False, 10, 3),
        check("rename_exclusive", True, 10, 2),
    ]
    old = make_record(
        phase,
        scenario="coord.append",
        job_id="j1",
        path="/mnt/a",
        fs_type="nfs4",
        semantics=semantics,
    )
    new = lost_appends("/mnt/a", 5).model_copy(update={"job_id": "j1"})
    records = [old, new]
    s = build_summary(records, labels={"nfs4:/mnt/a": "a"})
    assert [r.selected for r in s.runs] == [False, True]
    line = "ⓘ Unpromised on a: lost 10 of 100 appends in coord.append at 2r·2n"
    assert view(s, records).overview.band_hazards == line
    assert kpi(s, records, "hazards").caption == "promised violations: 0"
    other = make_record(
        phase,
        scenario="coord.append",
        started_at=T0 + timedelta(minutes=9),
        path="/mnt/b",
        fs_type="nfs4",
        semantics=semantics,
    )
    records = [old, new, other]
    s = build_summary(records, labels={"nfs4:/mnt/a": "a", "nfs4:/mnt/b": "b"})
    assert view(s, records).overview.band_hazards == line
    assert kpi(s, records, "hazards").caption == "promised violations: 2"


def grids(*sides: tuple[str, Sweep]) -> list[LeadGrid]:
    """Return the `lead_grids` of the records of `sides`, each side a `--run`
    of its own named by its first item."""
    found = [x for _, sweep in sides for x in sweep]
    s = summary(found, {r.run_id: name for name, sweep in sides for r, _ in sweep})
    return lead_grids(s.lead_map, s.runs)


def test_lead_grid_cells() -> None:
    """A stands cell names its leader, median, and ratio and is the only one
    filled; a tie names the tied systems; each cell's tooltip words its
    margin. Without think time a rate row follows."""
    (grid,) = grids(*systems(1, 4, 8))
    assert (grid.title, grid.columns) == (
        "agent.session steady · agents per node",
        ["1/node\n1r·1n", "4/node\n1r·1n", "8/node\n1r·1n"],
    )
    assert grid.held.startswith("held: closed-loop synthetic step · think 0")
    p50, rate = grid.rows
    assert (p50.title, rate.title) == (
        "step p50 (lower leads)",
        "steps/s per node (higher leads)",
    )
    assert p50.cells == [
        LeadCell(
            text="LUSTRE 12.4 ms · stands 1.6x",
            system="LUSTRE",
            fill=True,
            tip="LUSTRE leads (stands: 1.6x, margin 1.25x)",
        ),
        LeadCell(
            text="tie: LUSTRE, NFS",
            system=None,
            fill=False,
            tip="no lead: the min-max ranges overlap",
        ),
        LeadCell(
            text="NFS 18.5 ms · stands 1.38x",
            system="NFS",
            fill=True,
            tip="NFS leads (stands: 1.38x, margin 1.25x)",
        ),
    ]
    assert p50.text == CROSSOVER
    assert [c.text for c in rate.cells] == ["tie: LUSTRE, NFS"] * 3


def test_lead_grid_margins_without_a_fill() -> None:
    """A lead under the margin, a level whose clients differ, a hollow level,
    and a level of one system are never filled and name no leader but the one
    to replicate."""
    runs = Runs()
    nfs = lead_level(runs, NFS, 8, NFS_P50[8], ops=(18000, 17400, 18600))
    lustre = lead_level(runs, LUSTRE, 8, LUSTRE_P50[8], ops=(15240, 14100, 16320))
    (grid,) = grids(("NFS", nfs), ("LUSTRE", lustre))
    assert grid.rows[1].cells == [
        LeadCell(
            text="NFS 300.0 steps/s · replicate 1.18x",
            system="NFS",
            fill=False,
            tip="NFS leads (replicate: 1.18x, under the 1.25x margin)",
        )
    ]
    (grid,) = grids(*systems(1, nfs={"kernel": "6.0.1-test"}))
    assert grid.rows[0].cells == [
        LeadCell(
            text="≠ LUSTRE 12.4 ms, NFS 19.8 ms",
            system=None,
            fill=False,
            tip="no lead: agent client differs: node_facts.kernel",
        )
    ]
    gpfs = lead_level(runs, "gpfs:/mnt/gpfs", 1, (13000000, 13100000, 13300000))
    lustre = lead_level(runs, LUSTRE, 1, LUSTRE_P50[1])
    nfs = lead_level(runs, NFS, 1, NFS_P50[1])
    (grid,) = grids(("LUSTRE", lustre), ("GPFS", gpfs), ("NFS", nfs))
    assert grid.rows[0].cells[0].text == "tie: LUSTRE, GPFS"
    lustre_side, (name, shared) = systems(1, 4)
    (grid,) = grids(lustre_side, (name, shared[:5]))
    assert grid.rows[0].cells[1] == LeadCell(
        text="◐ hollow",
        system=None,
        fill=False,
        tip="no lead: hollow (NFS: 2 of 2 repeats count)",
    )
    (grid,) = grids(lustre_side, (name, shared[:3]))
    assert grid.rows[0].cells[1] == LeadCell(
        text="—", system=None, fill=False, tip="no lead: one system"
    )


def test_nodes_sweep_grid() -> None:
    """The rows of each sweep of each profile make one grid, a nodes sweep at
    each agents per node its own, and a nodes sweep's columns name its nodes
    and ranks over its agents per node, singular at 1. The two agents sweeps
    differ in `think_scale`, which their titles name, and each nodes sweep
    has one profile and a plain title."""
    runs = Runs()
    sides = []
    for name, fs_type, p50s in (("LUSTRE", LUSTRE, LUSTRE_P50), ("NFS", NFS, NFS_P50)):
        found = []
        for agents in (1, 8):
            found += lead_level(runs, fs_type, agents, p50s[1])
            found += lead_level(runs, fs_type, agents, p50s[8], hosts=(0, 1))
            found += lead_level(
                runs, fs_type, agents, p50s[agents], params={"think_scale": 0.5}
            )
        sides.append((name, found))
    drawn = grids(*sides)
    assert [(g.title, len(g.rows)) for g in drawn] == [
        ("agent.session steady · think_scale not set · agents per node", 2),
        ("agent.session steady · think_scale 0.5 · agents per node", 2),
        ("agent.session steady · nodes at 1 agent/node", 2),
        ("agent.session steady · nodes at 8 agents/node", 2),
    ]
    assert [g.columns for g in drawn[2:]] == [
        ["1 node · 1 rank\n1 agent/node", "2 nodes · 2 ranks\n1 agent/node"],
        ["1 node · 1 rank\n8 agents/node", "2 nodes · 2 ranks\n8 agents/node"],
    ]


def episodes(runs: Runs) -> list[tuple[RunRecord, dict[str, Any]]]:
    """The known answer's sweeps at 1 and 4 agents with 2 episodes, whose
    phases are `steady-0` and `steady-1`."""
    found = []
    for _, sweep in systems(1, 4, runs=runs, params={"episodes": 2}):
        for r, raws in sweep:
            phases = [
                r.phases[0].model_copy(update={"name": f"steady-{k}"}) for k in (0, 1)
            ]
            raw = {f"steady-{k}": raws["steady"] for k in (0, 1)}
            found.append((r.model_copy(update={"phases": phases}), raw))
    return found


def test_capacity_card_draws_the_lead_map() -> None:
    """The steady card of two shared sweeps, the known answer's at 1, 2, and 4
    agents per node, draws their lead map after the agents across nodes chart,
    without the sweeps of the episodes beside them."""
    runs = Runs()
    found = [*fixture_a(runs, LEVELS[:3]), *lustre(runs, levels=LEVELS[:3])]
    found += episodes(runs)
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found})
    assert sorted({r.phase for r in s.lead_map}) == ["steady", "steady-0", "steady-1"]
    drawn = view(s, records)
    (part,) = [
        p
        for b in drawn.benchmarks
        if b.name == "agent.session"
        for p in b.parts
        if p.id == "steady"
    ]
    (spec,) = [d.spec for d in part.support if d.spec.type == "leadmap"]
    steady = [r for r in s.lead_map if r.phase == "steady"]
    assert spec.model_dump(include={"title", "grids"}) == {
        "title": "Lead map · which shared target leads each level",
        "grids": [g.model_dump() for g in lead_grids(steady, s.runs)],
    }
    assert [g.title for g in spec.grids] == ["agent.session steady · agents per node"]
    assert [g.title for g in drawn.overview.lead_maps] == [
        "agent.session steady · agents per node",
        "agent.session steady-0 · agents per node",
        "agent.session steady-1 · agents per node",
    ]


def test_capacity_card_of_one_sweep_says_why_it_has_no_lead_map() -> None:
    """A card of one shared sweep draws no lead map and says why."""
    single = fixture_a(Runs())
    records = [r for r, _ in single]
    s = build_summary(records, raws={r.run_id: d for r, d in single})
    (part,) = [
        p
        for b in view(s, records).benchmarks
        if b.name == "agent.session"
        for p in b.parts
        if p.id == "steady"
    ]
    assert "lead map omitted: no sweep that two or more shared targets ran" in (
        part.footnotes
    )


def test_split_cards_draw_their_own_lead_map() -> None:
    """A varying `duration_s` splits the steady card, and each card draws
    the grid of its own sweep, at 1, 4, and 8 agents for 60 s and at 1, 2,
    4, and 8 for 120 s, under the plain title of its one profile. The
    Overview draws both grids, each titled by its `duration_s` as its card's
    part id names it."""
    runs = Runs()
    sides = [
        *systems(1, 4, 8, runs=runs, params={"duration_s": 60.0}),
        *systems(1, 2, 4, 8, runs=runs, params={"duration_s": 120.0}),
    ]
    found = [x for _, sweep in sides for x in sweep]
    names = {r.run_id: name for name, sweep in sides for r, _ in sweep}
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found}, runs=names)
    drawn = view(s, records)
    columns = {
        p.id: [
            (g.title, g.columns)
            for d in p.support
            if d.spec.type == "leadmap"
            for g in d.spec.grids
        ]
        for b in drawn.benchmarks
        if b.name == "agent.session"
        for p in b.parts
    }
    title = "agent.session steady · agents per node"
    assert columns == {
        "steady · duration_s 60.0": [
            (title, ["1/node\n1r·1n", "4/node\n1r·1n", "8/node\n1r·1n"])
        ],
        "steady · duration_s 120.0": [
            (
                title,
                ["1/node\n1r·1n", "2/node\n1r·1n", "4/node\n1r·1n", "8/node\n1r·1n"],
            )
        ],
    }
    assert sorted(g.title for g in drawn.overview.lead_maps) == [
        "agent.session steady · duration_s 120.0 · agents per node",
        "agent.session steady · duration_s 60.0 · agents per node",
    ]


def test_grid_titles_leave_out_the_swept_params() -> None:
    """Three `duration_s` profiles, one whose agents sweep starts at 2 agents
    and so differs by `agents_per_rank` at its first level, which the sweep
    varies, and by `iterations`, which calibration sets, so only `duration_s`
    names them. A profile whose rows hold no entry is left out, so its grid
    names no param and the other two name theirs."""
    runs = Runs()
    capped = [
        (
            name,
            [
                (r.model_copy(update={"params": r.params | {"iterations": 7}}), d)
                for r, d in sweep
            ],
        )
        for name, sweep in systems(2, 4, 8, runs=runs, params={"duration_s": 120.0})
    ]
    sides = [
        *systems(1, 4, 8, runs=runs, params={"duration_s": 30.0}),
        *systems(1, 4, 8, runs=runs, params={"duration_s": 60.0}),
        *capped,
    ]
    found = [x for _, sweep in sides for x in sweep]
    s = summary(found, {r.run_id: name for name, sweep in sides for r, _ in sweep})
    assert [g.title for g in lead_grids(s.lead_map, s.runs)] == [
        "agent.session steady · duration_s 30.0 · agents per node",
        "agent.session steady · duration_s 60.0 · agents per node",
        "agent.session steady · duration_s 120.0 · agents per node",
    ]
    long = {r.cell for r in s.runs if r.params["duration_s"] == 120.0}
    rows = [
        r.model_copy(
            update={
                "levels": [lvl.model_copy(update={"entries": []}) for lvl in r.levels]
            }
        )
        if r.levels[0].entries[0].cell in long
        else r
        for r in s.lead_map
    ]
    assert [g.title for g in lead_grids(rows, s.runs)] == [
        "agent.session steady · duration_s 30.0 · agents per node",
        "agent.session steady · duration_s 60.0 · agents per node",
        "agent.session steady · agents per node",
    ]


def cells_of(node: Any) -> list[tuple[str, str]]:
    return [
        (n["attrs"].get("class", ""), text(n).strip())
        for n in walk(node)
        if n["tag"] == "td"
    ]


def lead_tables(html: str, search: str) -> list[Any]:
    overview = fake_dom.dom(html, "overview", search)
    return [n for n in walk(overview) if n["attrs"].get("class") == "lead"]


def row_heads(table: Any) -> list[str]:
    """The head of each row of a lead map grid but its header row."""
    return [text(tr["children"][0]) for tr in table["children"][1:]]


def lead_page() -> str:
    sides = systems(1, 4, 8)
    found = [x for _, sweep in sides for x in sweep]
    runs = {r.run_id: name for name, sweep in sides for r, _ in sweep}
    records = [r for r, _ in found]
    s = build_summary(records, raws={r.run_id: d for r, d in found}, runs=runs)
    return page(s, records)


@needs_node
def test_lead_map_fill_only_on_clean_stands() -> None:
    """The Overview's lead map opens with `lm`, and only a lead that stands
    takes its leader's color; `lmm=rate` puts the rate row first."""
    html = lead_page()
    assert lead_tables(html, "") == []
    (table,) = lead_tables(html, "?lm=1")
    assert cells_of(table)[:3] == [
        ("fill c1", "LUSTRE 12.4 ms · stands 1.6x"),
        ("", "tie: LUSTRE, NFS"),
        ("fill c2", "NFS 18.5 ms · stands 1.38x"),
    ]
    assert [c for c, _ in cells_of(table)[3:]] == [""] * 3
    assert [
        len([k for k in walk(td) if k["tag"] == "svg"])
        for td in walk(table)
        if td["tag"] == "td"
    ][:3] == [1, 0, 1]
    (section,) = [
        n
        for n in walk(fake_dom.dom(html, "overview", "?lm=1"))
        if n["attrs"].get("aria-label") == "Lead map"
    ]
    texts = [text(n) for n in walk(section) if n["tag"] == "p"]
    assert texts[0].startswith(
        "agent.session steady · agents per node · held: closed-loop synthetic step"
    )
    assert texts[1:] == [
        CROSSOVER,
        "higher steps/s per node: tie at 1 to 8 agents/node",
    ]
    assert row_heads(table) == [
        "step p50 (lower leads)",
        "steps/s per node (higher leads)",
    ]
    (table,) = lead_tables(html, "?lm=1&lmm=rate")
    assert row_heads(table) == [
        "steps/s per node (higher leads)",
        "step p50 (lower leads)",
    ]


@needs_node
def test_lead_map_keys_round_trip() -> None:
    """Opening the lead map writes `lm`, and picking the rate row `lmm`."""
    html = lead_page()
    assert fake_dom.dom(html, ":url", "", "press=Lead map:▸ Lead map") == "?lm=1"
    assert fake_dom.dom(html, ":url", "?lm=1", "press=Lead map:▾ Lead map") == "?"
    url = fake_dom.dom(html, ":url", "?lm=1", "press=Lead map metric:steps/s per node")
    assert url == "?lm=1&lmm=rate"


@needs_node
def test_page_draws_the_band_line_and_agent_tiles(
    agents: tuple[Summary, list[RunRecord]],
) -> None:
    """The band draws its hazard line, the agent row its tiles' lines, a
    tile's tooltip its lines and notes, and the hazards tile, picked by
    `?kpi=hazards`, keeps the benchmarks with a hazard that counts an
    outcome."""
    s, records = agents
    html = page(s, records)
    nodes = list(walk(fake_dom.dom(html, "overview", "")))
    (row,) = [n for n in nodes if n["attrs"].get("class") == "kpis agent"]
    assert [text(n) for n in walk(row) if n["tag"] == "b"] == [
        "3 kinds on 1 of 4 targets"
    ]
    assert [text(n) for n in walk(row) if n["attrs"].get("class") == "line"][:2] == [
        f"{LUSTRE}: 32 to 64",
        f"{SHARED}: 32 to 64",
    ]
    tiles = [n for n in walk(row) if n["attrs"].get("class") == "kpi"]
    assert tiles[0]["attrs"]["title"].split("\n") == [
        f"Agents per node (slowdown rule): tested levels only; held: {HELD}",
        f"{LUSTRE}: 32 to 64",
        f"{SHARED}: 32 to 64",
        f"{XFS} (control): 32 to 64",
        f"held on {LUSTRE}: {HELD} · effective CPUs 64",
        f"held on {SHARED}: {HELD} · effective CPUs 64",
        f"held on {XFS}: {HELD} · effective CPUs 64",
    ]
    assert tiles[1]["attrs"]["title"].split("\n") == [
        f"Difference from node-local at the same density (p50): {COST_CAPTION}",
        f"{LUSTRE}: +18.0 ms at 1 → +25.0 ms at 64 agents/node",
        f"{SHARED}: +19.0 ms at 1 → +22.0 ms at 64 agents/node",
    ]
    (band,) = [n for n in nodes if n["attrs"].get("class") == "hazards"]
    assert text(band) == f"ⓘ Unpromised on nfs4:/mnt/nfs_a: {BAND_CLAUSES}"
    kept = fake_dom.dom(html, "overview", "?kpi=hazards")
    (body,) = [n for n in walk(kept) if n["tag"] == "tbody"]
    labels = [
        text(tr["children"][0])
        for tr in body["children"]
        if tr["attrs"].get("class") != "famrow"
    ]
    assert {x.split(" · ")[0] for x in labels} == {
        "coord.append",
        "coord.lock",
        "swarm.board",
    }


@needs_node
def test_agent_tiles_keep_every_system_while_one_is_hidden(
    agents: tuple[Summary, list[RunRecord]],
) -> None:
    """Hiding lustre leaves each agent tile's value and lines as they are, and
    each tile's caption then ends with ` · all systems`."""
    s, records = agents
    nodes = walk(fake_dom.dom(page(s, records), "overview", f"?hide={LUSTRE}"))
    (row,) = [n for n in nodes if n["attrs"].get("class") == "kpis agent"]
    assert [
        [text(k) for k in tile["children"][1:]]
        for tile in walk(row)
        if tile["attrs"].get("class") == "kpi"
    ] == [
        [
            f"{LUSTRE}: 32 to 64",
            f"{SHARED}: 32 to 64",
            f"{XFS} (control): 32 to 64",
            f"tested levels only; held: {HELD} · all systems",
        ],
        [
            f"{LUSTRE}: +18.0 ms at 1 → +25.0 ms at 64 agents/node",
            f"{SHARED}: +19.0 ms at 1 → +22.0 ms at 64 agents/node",
            f"{COST_CAPTION} · all systems",
        ],
        [
            "3 kinds on 1 of 4 targets",
            "promised violations: 0 · all placements · all systems",
        ],
    ]


@needs_node
def test_dossier_draws_the_lead_map() -> None:
    """The steady card draws the lead map grid with the Overview's cells."""
    families = fake_dom.dom(lead_page(), "families", "?view=bench&b=agent.session")
    (table,) = [n for n in walk(families) if n["attrs"].get("class") == "lead"]
    assert cells_of(table)[0] == ("fill c1", "LUSTRE 12.4 ms · stands 1.6x")


@needs_node
def test_overview_without_agent_rows() -> None:
    """A report without agent or hazard rows draws no agent tiles,
    and one without a lead map no lead map section."""
    records = [make_record(make_phase([(0, 10**8, 0, 1)]))]
    nodes = list(walk(fake_dom.dom(page(build_summary(records), records), "overview")))
    assert [
        n["attrs"]["class"] for n in nodes if "kpis" in n["attrs"].get("class", "")
    ] == ["kpis"]
    assert not [n for n in nodes if n["attrs"].get("class") == "hazards"]
    clean = clean_appends()
    nodes = list(
        walk(
            fake_dom.dom(
                page(build_summary(clean), clean), "overview", "?view=overview"
            )
        )
    )
    assert [
        n["attrs"]["class"] for n in nodes if "kpis" in n["attrs"].get("class", "")
    ] == [
        "kpis",
        "kpis agent",
    ]
    assert not [n for n in nodes if n["attrs"].get("aria-label") == "Lead map"]


@needs_node
def test_lead_map_fills_no_replicate_and_picks_only_two_rows(
    agents: tuple[Summary, list[RunRecord]],
) -> None:
    """A lead to replicate keeps its leader's mark and takes no color, and a
    lead map of think profiles, which have no rate row, offers no metric
    pick, which one with a rate row does."""
    s, records = agents
    (table,) = lead_tables(page(s, records), "?lm=1")
    assert {c for c, _ in cells_of(table)} == {""}
    assert cells_of(table)[0][1] == f"{LUSTRE} 20.0 ms · replicate 1.05x"

    def picks(html: str) -> list[Any]:
        overview = fake_dom.dom(html, "overview", "?lm=1")
        return [
            n
            for n in walk(overview)
            if n["attrs"].get("aria-label") == "Lead map metric"
        ]

    sides = systems(1, params={"think_ms": 50.0})
    found = [x for _, sweep in sides for x in sweep]
    runs = {r.run_id: name for name, sweep in sides for r, _ in sweep}
    think = [r for r, _ in found]
    s = build_summary(think, raws={r.run_id: d for r, d in found}, runs=runs)
    assert [len(g.rows) for g in view(s, think).overview.lead_maps] == [1]
    assert (len(picks(page(s, think))), len(picks(lead_page()))) == (0, 1)


def test_grid_titles_name_differing_versions() -> None:
    """Two profiles with the same params at scenario versions 11 and 12 name
    their versions, and profiles at one version name none."""
    runs = Runs()
    every = (
        load_scenario("agent.session").Params.model_construct().model_dump(mode="json")
    )

    def at(version: int | None) -> list[tuple[str, Sweep]]:
        """Records that hold every param, as a run writes them, at `version`."""
        return [
            (
                name,
                [
                    (r.model_copy(update={"scenario_version": version}), d)
                    for r, d in sweep
                ],
            )
            for name, sweep in systems(1, 4, 8, runs=runs, params=every)
        ]

    old, new = at(11), at(12)
    # The grids of one sweep follow their profiles, the digests of `_profile`.
    assert [g.title for g in grids(*old, *new)] == [
        "agent.session steady · v12 · agents per node",
        "agent.session steady · v11 · agents per node",
    ]
    assert [g.title for g in grids(*new)] == ["agent.session steady · agents per node"]
    assert [g.title for g in grids(*at(None), *new)] == [
        "agent.session steady · unversioned · agents per node",
        "agent.session steady · v12 · agents per node",
    ]
