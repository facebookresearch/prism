# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `agent.session` scoreboard row of the graphs page reads the p50 difference
from node-local at the same density: each shared target's step p50 minus its node-local
control's, at the highest agents per node that the shown systems' differences share,
with the frontier and peak rate of its sweep as line 2, beside the node-local
targets as controls that are never ranked or shaded."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, get_args
from urllib.parse import quote

import pytest
from support import fake_dom
from support.catalog_fixtures import check, view_of
from support.node import needs_node
from support.records import GIT_2_39, GIT_2_43, make_phase, make_record, with_tools
from test_agent_cost import (
    HOSTS_4,
    HOSTS_8,
    NFS,
    XFS,
    Runs,
    Sweep,
    _control_on_h9,
    cost_lines,
    density_control,
    summary,
)
from test_capacity_card import A_P50, A_RATES, LEVELS, LUSTRE, MS, fixture_a, level
from test_graphs_page import text, walk
from test_overview import charts, shaded

from prism_bench.dashboard.chart_rules import ChartSpec
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.glossary import render_glossary
from prism_bench.dashboard.graphs_page import GraphsView, graphs_view, render_graphs
from prism_bench.dashboard.overview import ScoreRow, frontier_short
from prism_bench.dashboard.page import render_evidence
from prism_bench.record import RunRecord, ToolIdentity
from prism_bench.report import render_answers
from prism_bench.summary import FrontierKind, ReplicationRow, Summary, build_summary

LABEL = "agent.session · p50 difference from node-local at {} agents/node ↓"
DIFFERS = "tools_digest differs: 5e6d2d8042d22b50 vs 8a6d22231f153cfc"
OTHER = "nfs4:/mnt/other"
HOSTS = (
    "1 of 1 clean comparisons differ in host names, which the gate counts "
    "as part of the target at equal node counts"
)
"""The Clean comparisons note when the one clean comparison's host names differ."""


def lustre(
    runs: Runs,
    top: Sequence[float] = (26.0, 27.0, 28.0),
    levels: Sequence[int] = LEVELS,
    iterations: int = 10**6,
) -> Sweep:
    """A lustre sweep at the known answer's rates, one repeat per step p50: 20 ms
    at each level but 64 agents per node, where it is each of `top`."""
    return [
        runs.steady(LUSTRE, n, round(p50 * MS), 30 * MS, rate * 60, iterations)
        for n, rate in zip(LEVELS, A_RATES, strict=True)
        if n in levels
        for p50 in (top if n == 64 else (20.0,) * 3)
    ]


def summarize(found: Sweep, replicated: bool = True) -> Summary:
    """The summary of `found`, with a `replicated` row of the step p50 of each
    agent cell when `replicated`."""
    s = build_summary([r for r, _ in found], raws={r.run_id: d for r, d in found})
    return with_replication(s) if replicated else s


def with_replication(s: Summary) -> Summary:
    """`s` with a `replicated` row of the step p50 of each agent cell."""
    rows = [
        ReplicationRow(
            **c.model_dump(
                include={"cell", "cell_label", "scenario", "phase", "role", "pass_"}
            ),
            target_label=c.target_label,
            fs_type=c.fs_type,
            export="/dev/loop0",
            metric="latency_p50_ns",
            medians=[1.0, 1.0],
            log_ratio=0.0,
            band=0.1,
            pooled_median=1.0,
            state="replicated",
            reason=None,
        )
        for c in s.cells
    ]
    return s.model_copy(update={"replication": rows})


def view(s: Summary, found: Sweep) -> GraphsView:
    runs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    return graphs_view(runs, s, "t")


def disjoint() -> Sweep:
    """`density_control` with its node-local control moved to host h9, so
    neither pair shares a host."""
    return _control_on_h9(density_control(), ["h9"])


def mixed_hosts(control_git: ToolIdentity = GIT_2_43) -> Sweep:
    """The 4r·1n pair shares host h0, and the 8r·2n control runs on hosts h8
    and h9. The 16r·4n control runs `control_git` on hosts h12 to h15.
    With other git binaries, two of the three comparisons are clean, one of those
    two differs in host names, and so does the confounded one. With the same git
    binaries, all three are clean and two differ in host names. The NFS and xfs
    targets differ in mount options, as real mounts do."""
    runs = Runs()
    hosts_16 = tuple(n // 4 for n in range(16))
    mount_options = {NFS: {"rw": "", "vers": "4.2"}, XFS: {"rw": "", "noatime": ""}}
    found = []
    for fs, hosts, p50, git, node_hosts in (
        (NFS, HOSTS_4, 21_000_000, GIT_2_39, None),
        (XFS, HOSTS_4, 2_000_000, GIT_2_39, None),
        (NFS, HOSTS_8, 21_000_000, GIT_2_39, None),
        (XFS, HOSTS_8, 2_000_000, GIT_2_39, ["h8", "h9"]),
        (NFS, hosts_16, 21_000_000, GIT_2_39, None),
        (XFS, hosts_16, 2_000_000, control_git, ["h12", "h13", "h14", "h15"]),
    ):
        for _ in range(3):
            r, raw = runs.steady(fs, 2, p50, 3 * p50, 12000, 70000, hosts=hosts)
            target = r.target.model_copy(update={"mount_options": mount_options[fs]})
            ranks = r.ranks
            if node_hosts is not None:
                ranks = r.ranks.model_copy(
                    update={"nodes": node_hosts, "node_hosts": node_hosts}
                )
            r = r.model_copy(update={"ranks": ranks, "target": target})
            found.append((with_tools(r, *[(git,)] * r.ranks.num_nodes), raw))
    return found


CLEAN_HOST_CASES = (
    pytest.param(disjoint, [HOSTS], id="disjoint-hosts"),
    pytest.param(density_control, [], id="shared-host"),
)


def row_of(v: GraphsView) -> ScoreRow:
    """The `agent.session` scoreboard row of view `v` at 1r·1n."""
    (row,) = [r for r in v.overview.boards["1r·1n"] if r.benchmark == "agent.session"]
    return row


def board(found: Sweep, replicated: bool = True) -> tuple[ScoreRow, GraphsView]:
    """The `agent.session` scoreboard row of `found` at 1r·1n, and the view."""
    v = view(summarize(found, replicated), found)
    return row_of(v), v


def by_system(row: ScoreRow, key: str) -> dict[str, Any]:
    return {c.system: getattr(c, key) for c in row.cells}


def three(**kw: Any) -> Sweep:
    """The known answer's NFS sweep and xfs control beside a lustre sweep."""
    runs = Runs()
    return [*fixture_a(runs), *lustre(runs, **kw)]


@pytest.fixture(scope="module")
def unreplicated() -> tuple[Sweep, Summary]:
    """The sweeps of `three` and their summary without replication rows, which
    the module's fixtures of those sweeps share."""
    found = three()
    return found, summarize(found, replicated=False)


@pytest.fixture(scope="module")
def sweeps(unreplicated: tuple[Sweep, Summary]) -> tuple[Sweep, Summary]:
    found, s = unreplicated
    return found, with_replication(s)


@pytest.fixture(scope="module")
def known(sweeps: tuple[Sweep, Summary]) -> tuple[ScoreRow, GraphsView]:
    found, s = sweeps
    v = view(s, found)
    return row_of(v), v


@pytest.fixture(scope="module")
def below_64() -> tuple[Sweep, Summary]:
    """`three` with lustre swept to 32 agents per node, and its summary."""
    found = three(levels=LEVELS[:-1])
    return found, summarize(found)


def test_agent_scoreboard_row(known: tuple[ScoreRow, GraphsView]) -> None:
    """At 64 agents per node NFS costs 24 ms minus xfs's 2 ms and lustre 27 ms
    minus 2 ms, from its fastest repeat minus xfs's slowest to its slowest minus
    xfs's fastest. Line 2 is the sweep's frontier and peak steps/s per node.
    The xfs control reads its own step p50 and takes no part in the comparison.
    The two clean shared systems rank, with NFS shaded darkest."""
    row, _ = known
    assert (row.label, row.level) == (LABEL.format(64), 64)
    assert by_system(row, "value") == {
        LUSTRE: "+25.0 ms",
        NFS: "+22.0 ms",
        XFS: "control · 2.00 ms",
    }
    assert by_system(row, "tip") == {
        LUSTRE: "shared 27.0 ms, node-local 2.00 ms, +24.0 ms–+26.0 ms, 3 repeats",
        NFS: "shared 24.0 ms, node-local 2.00 ms, +22.0 ms–+22.0 ms, 3 repeats",
        XFS: "2.00 ms–2.00 ms, 3 repeats",
    }
    assert by_system(row, "control") == {LUSTRE: False, NFS: False, XFS: True}
    assert by_system(row, "line") == {
        LUSTRE: "32 to 64 · 2.02k steps/s",
        NFS: "32 to 64 · 2.02k steps/s",
        XFS: "32 to 64 · 16k steps/s",
    }
    assert [x.level for x in row.levels] == [None, *LEVELS]
    assert row.clean == [LUSTRE, NFS]
    assert shaded(row.model_dump(), f"{LUSTRE}|{NFS}|{XFS}") == {
        "confounds": [],
        "shades": {LUSTRE: 1, NFS: 5},
    }
    assert by_system(row, "strip") == {n: ["solid"] for n in (LUSTRE, NFS, XFS)}


def test_agent_scoreboard_cost_ties() -> None:
    """Lustre's cost from 21 to 30 ms overlaps NFS's 22 ms, so both take the
    one middle shade."""
    row, _ = board(three(top=(23.0, 27.0, 32.0)))
    assert shaded(row.model_dump(), f"{LUSTRE}|{NFS}")["shades"] == {
        LUSTRE: 3,
        NFS: 3,
    }


def at_level(row: ScoreRow, *shown: str) -> tuple[float | None, str]:
    """The level and label of `row` for the `shown` systems, as the page reads
    it."""
    found = charts(f"charts.atLevel({json.dumps(row.model_dump())}, {list(shown)})")
    return found["level"], found["label"]


@needs_node
def test_agent_scoreboard_level_fallback(below_64: tuple[Sweep, Summary]) -> None:
    """With lustre swept to 32 agents per node, every shared system has a cost
    up to 32, so the row reads 32, and with lustre hidden, 64. With xfs alone
    no shown system is shared, so the row of none."""
    found, s = below_64
    row = row_of(view(s, found))
    assert row.level == 32
    assert at_level(row, NFS, LUSTRE, XFS) == (32, LABEL.format(32))
    assert at_level(row, NFS, XFS) == (64, LABEL.format(64))
    assert at_level(row, XFS) == (
        None,
        "agent.session · p50 difference from node-local ↓",
    )


@needs_node
def test_a_level_one_system_holds() -> None:
    """Lustre ran only 128 agents per node, where xfs has no cell, so no level
    gives every shared system a solid cost, and the row reads the highest level
    where one has a cell: lustre's 128, unpaired, beside NFS without a cell
    there."""
    runs = Runs()
    found = [
        *fixture_a(runs),
        *[runs.steady(LUSTRE, 128, 20 * MS, 30 * MS, 5760 * 60, 10**6)] * 3,
    ]
    row, _ = board(found)
    assert (row.level, at_level(row, NFS, LUSTRE, XFS)[0]) == (128, 128)
    assert by_system(row, "reason") == {
        LUSTRE: "no node-local cell at this level",
        NFS: "no cell at 128 agents/node",
        XFS: "no cell at 128 agents/node",
    }


def test_node_local_only_agent_row() -> None:
    """With xfs alone, and an NFS record that failed, no shared system has a
    cell, so the row reads no level: xfs keeps its cell as a control and NFS
    its failure."""
    runs = Runs()
    found = [
        *level(runs, XFS, 1, [500] * 3, 2.0, 3.0),
        *level(runs, NFS, 1, [45], status="failed"),
    ]
    row, _ = board(found)
    assert (row.label, row.level) == (
        "agent.session · p50 difference from node-local ↓",
        None,
    )
    assert by_system(row, "value") == {NFS: None, XFS: None}
    assert by_system(row, "reason") == {
        NFS: "failed: io_error",
        XFS: "no shared agent cell",
    }
    assert by_system(row, "control") == {NFS: False, XFS: True}
    assert by_system(row, "pin")[XFS] is not None


def test_cells_without_a_cost_say_why() -> None:
    """An xfs control without a step p50 reads `no p50`, and the NFS cost beside
    it its row's reason. A summary built without raw files has no cost rows,
    so an NFS cell reads `no difference from node-local`."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        *[runs.steady(XFS, 1, None, 3 * MS, 500 * 60, 10**6)] * 3,
    ]
    row, _ = board(found)
    assert by_system(row, "reason") == {NFS: "node-local: no p50", XFS: "no p50"}
    found = level(Runs(), NFS, 1, [45] * 3)
    s = build_summary([r for r, _ in found])
    (row,) = [
        r
        for r in view(s, found).overview.boards["1r·1n"]
        if r.benchmark == "agent.session"
    ]
    assert by_system(row, "reason") == {NFS: "no difference from node-local"}


def test_hollow_costs_read_hollow() -> None:
    """With one repeat a level, every cost is hollow, so NFS's cell is hollow,
    and its sweep states no frontier and has no peak, so line 2 is the short
    frontier alone."""
    runs = Runs()
    found = []
    for n, rate, p50 in zip(LEVELS, A_RATES, A_P50, strict=True):
        found += level(runs, NFS, n, [rate], p50)
        found += level(runs, XFS, n, [250 * n], 2.0, 3.0)
    row, _ = board(found)
    assert (by_system(row, "hollow")[NFS], by_system(row, "line")[NFS]) == (
        True,
        "no reference",
    )


def hollow_top() -> Sweep:
    """The known answer's NFS sweep beside an xfs sweep with one repeat at 64
    agents per node, so NFS's cost there is hollow though its cell is solid."""
    runs = Runs()
    found = []
    for n, rate, p50 in zip(LEVELS, A_RATES, A_P50, strict=True):
        found += level(runs, NFS, n, [rate] * 3, p50)
        found += level(runs, XFS, n, [250 * n] * (1 if n == 64 else 3), 2.0, 3.0)
    return found


@pytest.fixture(scope="module")
def hollow() -> tuple[Sweep, Summary]:
    """The sweeps of `hollow_top` and their summary."""
    found = hollow_top()
    return found, summarize(found)


def test_a_hollow_cost_steps_the_row_down(hollow: tuple[Sweep, Summary]) -> None:
    """NFS's cost at 64 agents per node is hollow, since its xfs control ran one
    repeat there, and its tip says why, so the row reads 32, the highest level
    with a solid cost."""
    found, s = hollow
    row = row_of(view(s, found))
    assert (row.level, by_system(row, "value")[NFS]) == (32, "+20.0 ms")
    top = row.levels[-1]
    assert (top.level, by_system(top, "hollow")[NFS], by_system(top, "tip")[NFS]) == (
        64,
        True,
        (
            "shared 24.0 ms, node-local 2.00 ms, +22.0 ms–+22.0 ms, 3 repeats, "
            "node-local: 1 of 1 repeats count"
        ),
    )


@pytest.mark.parametrize(
    ("local", "level", "top"),
    [
        pytest.param(
            GIT_2_43,
            64,
            (False, "shared 24.0 ms, node-local 2.00 ms, +22.0 ms–+22.0 ms, 3 repeats"),
            id="same-tools",
        ),
        pytest.param(
            GIT_2_39,
            32,
            (
                True,
                (
                    "shared 24.0 ms, node-local 2.00 ms, +22.0 ms–+22.0 ms, 3 repeats, "
                    f"node-local: {DIFFERS}, {DIFFERS}"
                ),
            ),
            id="other-tools",
        ),
    ],
)
def test_a_confounded_cost_steps_the_row_down(
    local: ToolIdentity, level: int, top: tuple[bool, str]
) -> None:
    """Fixture A's NFS sweep and its xfs control ran git 2.43, but the control
    ran `local` at 64 agents per node. On git 2.39 the pair there names the
    tool binaries as a confound, so NFS's cost at 64 is hollow, its tip says
    why, and the row reads 32, the highest level with a solid cost."""

    def tools(r: RunRecord) -> list[ToolIdentity]:
        top = (r.target.path, r.params["agents_per_rank"]) == ("/tmp", 64)
        return [local if top else GIT_2_43]

    row, _ = board([(with_tools(r, tools(r)), d) for r, d in fixture_a(Runs())])
    assert row.level == level
    at_64 = row.levels[-1]
    assert at_64.level == 64
    assert (by_system(at_64, "hollow")[NFS], by_system(at_64, "tip")[NFS]) == top


def test_pairs_name_cost_confounds_and_moved_work() -> None:
    """A cost whose node-local side ran another kernel, and a shared pair that
    ran different iterations, each confound the pair, so neither is clean."""
    runs = Runs()
    found = []
    for n, rate, p50 in zip(LEVELS, A_RATES, A_P50, strict=True):
        found += level(runs, NFS, n, [rate] * 3, p50)
        found += level(runs, XFS, n, [500] * 3, 2.0, 3.0, kernel="6.9.0-1")
    found += lustre(runs, iterations=2 * 10**6)
    row, _ = board(found)
    (pair,) = [pair for later in row.pairs.values() for pair in later.values()]
    assert (pair.confounds, pair.moved, row.clean) == (
        ["agent client differs: node_facts.kernel", "iterations"],
        ["iterations"],
        [],
    )


def test_a_shared_pair_names_its_client_confounds() -> None:
    """Lustre's records ran another kernel than NFS's, so their pair names it,
    beside the kernel that lustre's cost row names against its xfs control."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, XFS, 1, [500] * 3, 2.0, 3.0),
        *level(runs, LUSTRE, 1, [45] * 3, kernel="6.9.0-1"),
    ]
    row, _ = board(found)
    (pair,) = [pair for later in row.pairs.values() for pair in later.values()]
    assert (pair.confounds, row.clean) == (
        ["agent client differs: node_facts.kernel", "node_facts.kernel"],
        [],
    )


@needs_node
def test_cost_pairs_keep_their_own_systems_confounds() -> None:
    """Of `A`, `A|B`, `B|C`, and `C`, only `A|B` runs a different kernel.
    The cost scoreboard names both kernel confounds for `A|B` against `C`
    and none for `A` against `B|C` or `C`."""
    runs = Runs()
    targets = {
        "nfs4:/mnt/a": "A",
        "nfs4:/mnt/ab": "A|B",
        "nfs4:/mnt/bc": "B|C",
        "nfs4:/mnt/c": "C",
    }
    found = [
        *level(runs, XFS, 1, [500] * 3, 2.0, 3.0),
        *(
            entry
            for target, name in targets.items()
            for entry in level(
                runs, target, 1, [45] * 3, kernel="6.9.0-1" if name == "A|B" else None
            )
        ),
    ]
    summary = build_summary(
        [r for r, _ in found],
        raws={r.run_id: data for r, data in found},
        labels=targets,
    )
    row = row_of(view(summary, found)).model_dump(mode="json")
    for first, second, confounds in (
        ("A", "C", []),
        ("A", "B|C", []),
        ("A|B", "C", ["agent client differs: node_facts.kernel", "node_facts.kernel"]),
    ):
        pair = view_of(row, first, second)
        assert pair is not None
        assert pair["confounds"] == confounds


def test_a_cost_tip_names_its_confounds_and_caveats() -> None:
    """A cost's tooltip names its cell's caveats, then its cost row's confounds
    and caveats: here xfs ran another kernel, and one NFS repeat a busy
    client."""
    runs = Runs()
    found = [
        runs.steady(NFS, 1, 22 * MS, 30 * MS, 45 * 60, 10**6, busy=True),
        *level(runs, NFS, 1, [45] * 2),
        *level(runs, XFS, 1, [500] * 3, 2.0, 3.0, kernel="6.9.0-1"),
    ]
    row, _ = board(found)
    assert by_system(row, "tip")[NFS] == (
        "shared 21.0 ms, node-local 2.00 ms, +19.0 ms–+20.0 ms, 3 repeats, "
        "busy client, agent client differs: node_facts.kernel, "
        "shared: busy client in 1 of 3 repeats"
    )


def test_a_cost_tip_names_the_control_placement() -> None:
    """The scoreboard cost tooltip names the 4r·1n control before the pair's
    busy-repeat caveat."""
    found = density_control()
    r, raw = found[3]
    found[3] = r.model_copy(update={"client_idle": False}), raw
    v = view(summarize(found), found)
    (row,) = [r for r in v.overview.boards["8r·2n"] if r.benchmark == "agent.session"]
    assert by_system(row, "tip")[NFS] == (
        "shared 26.0 ms, node-local 2.10 ms, +22.8 ms–+25.0 ms, 3 repeats, "
        "no sweep judgment, busy client, control 4r·1n, "
        "shared: busy client in 1 of 3 repeats"
    )


def test_a_cost_without_p50_names_the_control_placement() -> None:
    """A cost without a value has an empty tooltip at both placements and
    names the control's placement in the reason when it differs."""
    found = []
    for r, raw in density_control():
        if r.target.fs_type == "xfs":
            (phase,) = r.phases
            latency = phase.latency.model_copy(update={"p50_ns": None})
            phase = phase.model_copy(update={"latency": latency})
            r = r.model_copy(update={"phases": [phase]})
        found.append((r, raw))
    v = view(summarize(found), found)
    for place, reason in (
        ("8r·2n", "node-local 4r·1n: no p50"),
        ("4r·1n", "node-local: no p50"),
    ):
        (row,) = [r for r in v.overview.boards[place] if r.benchmark == "agent.session"]
        assert by_system(row, "reason")[NFS] == reason
        assert by_system(row, "tip")[NFS] == ""


def test_scale_cost_names_the_control_placement() -> None:
    """The steady cost chart names the 4r·1n control in its coverage and in
    the caveats of both 8r·2n marks."""
    found = density_control()
    v = view(summarize(found), found)
    (b,) = [b for b in v.benchmarks if b.name == "agent.session"]
    (part,) = [p for p in b.parts if p.id == "steady"]
    (spec,) = [
        d.spec
        for d in part.support
        if isinstance(d.spec, ChartSpec)
        and d.spec.title.startswith("Steady difference from node-local")
    ]
    assert spec.coverage.reasons[XFS] == "the node-local control of each cost, at 4r·1n"
    assert [p.caveats for s in spec.series for p in s.points if p.nodes == 2] == [
        ["control 4r·1n"],
        ["control 4r·1n"],
    ]


def test_scale_cost_omission_names_its_only_control_placement() -> None:
    """The cost chart's omission names the one paired placement, 8r·2n, and
    its control's placement, 4r·1n."""
    found = density_control()[3:]
    v = view(summarize(found), found)
    (b,) = [b for b in v.benchmarks if b.name == "agent.session"]
    (part,) = [p for p in b.parts if p.id == "steady"]
    assert (
        "difference from node-local along nodes omitted: a paired cost at 8r·2n only,"
        " against node-local 4r·1n" in part.footnotes
    )


def test_an_unreplicated_cost_ranks_no_system(
    unreplicated: tuple[Sweep, Summary],
) -> None:
    """The cost ranks only when its shared cell's step p50 replicates."""
    found, s = unreplicated
    row = row_of(view(s, found))
    assert [c.unreplicated for c in row.cells if not c.control] == [
        "1 campaign",
        "1 campaign",
    ]
    assert (view_of(row, LUSTRE, NFS) or {})["members"] == []


def test_cards_read_cells_and_the_drawer_every_level(
    known: tuple[ScoreRow, GraphsView],
) -> None:
    """The steady card's selections read its cells without ranking, so the
    scoreboard row takes no card, even where one level makes their cells the
    same, and the drawer holds the cells of every level of the row."""
    row, v = known
    sel = v.overview.selections["agent.session:steady"][
        '["1r·1n",[["agents_per_rank","8"]]]'
    ]
    assert (sel.row.ranks_systems, sel.row.levels) == (False, [])
    assert [p in v.series_data for p in by_system(row.levels[1], "pin").values()] == [
        True
    ] * 3
    runs = Runs()
    one, _ = board(
        [*level(runs, NFS, 1, [45] * 3), *level(runs, XFS, 1, [500] * 3, 2.0, 3.0)]
    )
    assert one.card == ""


def test_drawer_exports_a_partner_outside_the_scoreboard_rows() -> None:
    """The shared 2r·2n tree cell's 1r·1n tree control has a pin and series
    data even when the scoreboard at 1r·1n picks the private cell."""
    runs = Runs()
    found = [
        runs.steady(
            fs, 2, p50, p99, 12_000, 70_000, hosts=hosts, params={"share": share}
        )
        for fs, hosts, share, p50, p99 in (
            (NFS, (0, 1), "tree", 21_000_000, 30_000_000),
            (XFS, (0,), "tree", 2_000_000, 3_000_000),
            (XFS, (0,), "private", 2_000_000, 3_000_000),
        )
        for _ in range(3)
    ]
    v = view(summarize(found), found)
    (shared,) = [p for p in v.pins.values() if p.system == NFS]
    assert (
        shared.label == "nfs4:/mnt/shared · agent.session steady · share=tree · 2r·2n"
    )
    partner = shared.partner
    assert partner is not None
    assert partner in v.pins
    assert (
        v.pins[partner].label == "xfs:/tmp · agent.session steady · share=tree · 1r·1n"
    )
    assert partner in v.series_data


FRONTIERS: list[tuple[FrontierKind, int | None, int | None, list[int], str, str]] = [
    (
        "between",
        32,
        64,
        [],
        "between 32 and 64 agents/node at 64 CPUs per rank",
        "32 to 64",
    ),
    (
        "fails at",
        2,
        4,
        [],
        "last good 2 agents/node; fails at 4: kept defect",
        "2, fails 4",
    ),
    (
        "at least",
        64,
        None,
        [],
        "at least 64 agents/node (highest level tested; 128 not run)",
        "≥64",
    ),
    (
        "unknown beyond",
        2,
        None,
        [],
        "unknown beyond 2; confounded at 4: effective_cpus differs",
        "?>2",
    ),
    (
        "last good",
        32,
        128,
        [64],
        "last good 32; mixed at 64; slow at 128",
        "32, mixed 64, slow 128",
    ),
    (
        "last good",
        32,
        None,
        [64, 128],
        "last good 32; mixed at 64, 128",
        "32, mixed 64, 128",
    ),
    (
        "nonmonotonic",
        16,
        32,
        [],
        "nonmonotonic: fails at 32, passes at 64; no boundary stated",
        "nonmonotonic",
    ),
    ("noisy reference", None, None, [], "noisy reference", "noisy ref"),
    (
        "confounded at 1",
        None,
        None,
        [],
        "confounded at 1: effective_cpus unknown",
        "confounded",
    ),
    (
        "no reference",
        None,
        None,
        [],
        "no reference: fewer than 3 ok repeats at level 1",
        "no reference",
    ),
]


def test_frontiers_cover_every_kind() -> None:
    assert {f[0] for f in FRONTIERS} == set(get_args(FrontierKind))


@pytest.mark.parametrize(("kind", "good", "slow", "mixed", "text", "short"), FRONTIERS)
@pytest.mark.parametrize("reworded", [False, True])
def test_line_two_reads_the_frontier_kind_not_its_words(
    sweeps: tuple[Sweep, Summary],
    kind: FrontierKind,
    good: int | None,
    slow: int | None,
    mixed: list[int],
    text: str,
    short: str,
    reworded: bool,
) -> None:
    """Line 2 of every scoreboard cell gives the short frontier of its sweep's
    kind and levels, its scope and notes left to the tooltip, and the same
    line when the frontier's words change but its kind and levels do not."""
    found, s = sweeps
    frontier = f"other words for {kind}" if reworded else text
    s = s.model_copy(
        update={
            "capacity_surface": [
                c.model_copy(
                    update={
                        "frontier": frontier,
                        "frontier_kind": kind,
                        "last_good": good,
                        "first_slow": slow,
                    }
                )
                for c in s.capacity_surface
            ],
            "agent_scaling": [
                a.model_copy(update={"mixed": mixed}) for a in s.agent_scaling
            ],
        }
    )
    v = view(s, found)
    (row,) = [r for r in v.overview.boards["1r·1n"] if r.benchmark == "agent.session"]
    assert by_system(row, "line") == {
        LUSTRE: f"{short} · 2.02k steps/s",
        NFS: f"{short} · 2.02k steps/s",
        XFS: f"{short} · 16k steps/s",
    }


@pytest.mark.parametrize(
    ("tests", "short"),
    [
        pytest.param({"kept defect": 3}, "1, mixed 2, fails 64", id="defect"),
        pytest.param(
            {"efficiency": 3, "kept defect": 3}, "1, mixed 2, slow 64", id="also-slow"
        ),
    ],
)
def test_line_two_names_a_level_that_failed_only_on_a_defect(
    sweeps: tuple[Sweep, Summary], tests: dict[str, int], short: str
) -> None:
    """After mixed levels, a first slow level that failed only on a defect test
    reads `fails`, and one that also failed a slowdown test reads `slow`."""
    _, s = sweeps
    row = s.capacity_surface[0]
    *below, top = row.levels
    found = row.model_copy(
        update={
            "frontier_kind": "last good",
            "last_good": 1,
            "first_slow": top.level,
            "levels": [*below, top.model_copy(update={"failed_tests": tests})],
        }
    )
    assert (top.level, frontier_short(found, [2])) == (64, short)


def page(found: Sweep, s: Summary | None = None) -> str:
    """The graphs page of `found`, from its summary `s` when given."""
    s = s or summarize(found)
    return render_graphs(
        build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}), s, "t"
    )


def page_view(html: str) -> GraphsView:
    """The `GraphsView` that the graphs page `html` embeds, so a test that reads
    both the view and the page builds the view once."""
    found = re.search(r'id="graphs-view">(.*?)</script>', html)
    assert found
    return GraphsView.model_validate_json(found.group(1))


def agent_row(html: str, search: str) -> dict[str, Any]:
    (tr,) = [
        n
        for n in walk(fake_dom.dom(html, "overview", search))
        if n["tag"] == "tr" and text(n).startswith("agent.session")
    ]
    return tr


@needs_node
def test_page_draws_the_cost_row_at_the_shown_level(
    below_64: tuple[Sweep, Summary],
) -> None:
    """The page labels the row by the level of the shown systems, draws line 2,
    mutes the control's cell, and dots it `·` on the rail; hiding lustre moves
    the row to 64, and the two shared systems shown alone get no ratio, since a
    cost is a difference."""
    html = page(*below_64)
    tr = agent_row(html, "")
    cells = [n for n in tr["children"] if n["tag"] == "td"][:3]
    assert text(tr["children"][0]) == LABEL.format(32)
    assert [n["attrs"]["class"] for n in cells] == ["score q5", "score q1", "score ctl"]
    assert [text(n).replace(text(n["children"][-1]), "") for n in cells] == [
        "+18.0 ms≥32 · 1.3k steps/s",
        "+20.0 ms32 to 64 · 2.02k steps/s",
        "control · 2.00 ms32 to 64 · 16k steps/s",
    ]
    assert text(agent_row(html, f"?hide={LUSTRE}")["children"][0]) == LABEL.format(64)
    alone = agent_row(html, f"?hide={XFS}")
    assert not [n for n in walk(alone) if "than" in text(n)]
    dots = [
        n["attrs"]
        for n in walk(fake_dom.dom(html, "rail", ""))
        if n["tag"] == "i"
        and "dot" in n["attrs"].get("class", "")
        and n["attrs"]["title"].startswith(XFS)
    ]
    assert {"class": "dot control c3", "title": f"{XFS} · node-local control"} in dots


@needs_node
def test_drawer_node_local_overlay(
    known: tuple[ScoreRow, GraphsView], sweeps: tuple[Sweep, Summary]
) -> None:
    """A pinned NFS steady cell's CDF draws its xfs partner as a gray dashed
    line labelled as the node-local cell."""
    row, v = known
    pin = by_system(row, "pin")[NFS]
    assert v.pins[pin].partner == by_system(row, "pin")[XFS]
    html = page(*sweeps)
    nodes = list(walk(fake_dom.dom(html, "drawer", f"?drawer=open&pin={pin}")))
    (cdf, *_) = [n for n in nodes if n["tag"] == "figure"]
    lines = [n["attrs"]["class"] for n in walk(cdf) if n["tag"] == "polyline"]
    assert "line lmuted alt" in lines
    words = [text(n) for n in walk(cdf) if n["tag"] == "text"]
    # The end label wraps at its space onto a second line.
    assert f"{XFS}(node-local)" in words
    # The x axis reaches down to the partner's decade, below NFS's own.
    assert words[5:8] == ["10 µs", "100 µs", "1 ms"]


@needs_node
def test_hiding_a_system_reads_the_level_it_moves_to() -> None:
    """Every shared system has a solid cost at 32 agents per node, where the
    three are clean, but another lives only at 64, where lustre ran other
    iterations than NFS. Hiding the target that stops at 32 moves the row to
    64, whose clean set and pairs rank no system, confounded by iterations."""
    runs = Runs()
    found = []
    for n in (32, 64):
        found += level(runs, NFS, n, [45] * 3, 22.0)
        found += level(runs, XFS, n, [500] * 3, 2.0, 3.0)
    found += level(runs, LUSTRE, 32, [45] * 3, 25.0)
    found += [runs.steady(LUSTRE, 64, 25 * MS, 30 * MS, 45 * 60, 2 * 10**6)] * 3
    found += level(runs, OTHER, 32, [45] * 3, 30.0)
    row, _ = board(found)

    def ranked(*shown: str) -> tuple[list[str], list[str]]:
        found = charts(
            f"charts.rowView(charts.atLevel({json.dumps(row.model_dump())}, "
            f"{list(shown)}), {list(shown)})"
        )
        return found["members"], found["confounds"]

    assert ranked(LUSTRE, NFS, OTHER, XFS) == ([LUSTRE, OTHER, NFS], [])
    assert ranked(LUSTRE, NFS, XFS) == ([], ["iterations"])


@needs_node
def test_page_steps_down_past_a_hollow_cost(hollow: tuple[Sweep, Summary]) -> None:
    """The page reads the row at 32 agents per node, as overview.py does, since
    NFS's cost at 64 is hollow."""
    html = page(*hollow)
    assert text(agent_row(html, "?view=overview")["children"][0]) == LABEL.format(32)


@needs_node
def test_line_two_tooltip_is_the_full_frontier() -> None:
    """Line 2 shows the frontier in short, and its tooltip gives it whole, with
    its scope, though NFS's cell has an unpromised check that the line does not
    show."""
    flagged = check("append_atomic", False, 400, 3)
    found = [
        (
            r.model_copy(update={"semantics": [flagged]})
            if r.target.fs_type == "nfs4"
            else r,
            d,
        )
        for r, d in three()
    ]
    html = page(found)
    assert by_system(row_of(page_view(html)), "check")[NFS] is not None
    tds = [n for n in agent_row(html, "")["children"] if n["tag"] == "td"]
    l2 = [n for n in walk(tds[1]) if n["attrs"].get("class") == "l2"]
    assert [(text(n), n["attrs"]["title"]) for n in l2] == [
        (
            "32 to 64 · 2.02k steps/s",
            "between 32 and 64 agents/node at 64 CPUs per rank · 2.02k steps/s",
        )
    ]


def think_variant() -> Sweep:
    """The known answer at 1, 2, and 4 agents per node beside a `think_scale` 0.5
    variant: NFS, with step p50 26 ms plus one per agent, and xfs at 1, 2, and 4
    agents per node, lustre at 1 and 2."""
    runs = Runs()
    found = [*fixture_a(runs, LEVELS[:3]), *lustre(runs, levels=LEVELS[:3])]
    half = {"think_scale": 0.5}
    for n in (1, 2, 4):
        found += level(runs, NFS, n, [45 * n] * 3, 26.0 + n, params=half)
        found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0, params=half)
        if n < 4:
            found += level(runs, LUSTRE, n, [45 * n] * 3, 30.0, params=half)
    return found


@needs_node
def test_a_variant_row_reads_the_shown_level() -> None:
    """The variant row reads 2 agents per node, named in its label, the highest
    at which NFS and lustre both have a solid cost; hiding lustre moves it to 4,
    and with no shared system shown it names no level."""
    html = page(think_variant())

    def variant(search: str) -> list[str]:
        (tr,) = [
            n
            for n in walk(
                fake_dom.dom(html, "overview", f"?open=agent.session{search}")
            )
            if n["tag"] == "tr" and n["attrs"].get("class") == "variant"
        ]
        (th, *tds) = tr["children"]
        return [text(th), *(text(n["children"][0]) for n in tds)]

    assert variant("") == [
        "think scale 0.5 at 2 agents/node",
        "+28.0 ms",
        "+26.0 ms",
        "control · 2.00 ms",
    ]
    assert variant(f"&hide={LUSTRE}") == [
        "think scale 0.5 at 4 agents/node",
        "+28.0 ms",
        "control · 2.00 ms",
    ]
    assert variant(f"&hide={LUSTRE}&hide={NFS}") == ["think scale 0.5", "—"]


@needs_node
def test_a_nearest_placement_reads_its_picked_level() -> None:
    """An NFS run at 2r·1n gives that placement a row, where lustre and xfs,
    with no agent.session record there, read 1r·1n's row at the 64 agents per node
    picked there, at every level of the row, so the page draws the lustre fill too."""
    runs = Runs()
    found = [*fixture_a(runs), *lustre(runs)]
    found.append(runs.steady(NFS, 4, 20 * MS, 30 * MS, 180 * 60, 10**6, hosts=(0, 0)))
    stat = make_record(
        make_phase([(0, 10**9, 0, 1000)] * 2, name="stat"),
        scenario="metadata.stat",
        fs_type="lustre",
        path=LUSTRE.partition(":")[2],
    )
    found.append((stat, {}))
    html = page(found)
    v = page_view(html)
    (row,) = [r for r in v.overview.boards["2r·1n"] if r.benchmark == "agent.session"]
    fills = {
        LUSTRE: ("1r·1n", "+25.0 ms"),
        NFS: None,
        XFS: ("1r·1n", "control · 2.00 ms"),
    }
    for x in [row, *row.levels]:
        assert {c.system: c.near and (c.near.place, c.near.value) for c in x.cells} == (
            fills
        )
    tds = [n for n in agent_row(html, "?place=2r·1n")["children"] if n["tag"] == "td"]
    l2 = [text(n) for n in walk(tds[0]) if n["attrs"].get("class") == "l2"]
    assert l2 == ["no record here · 1r·1n: +25.0 ms"]


def test_strips_read_the_picked_level() -> None:
    """NFS ran 3 repeats at 4 agents per node and its xfs control one, so NFS's
    cost is hollow and so is its strip, though its own cell is solid. With xfs
    alone no level is picked, so its cell reads no value and its strip is
    hollow, beside NFS's failure."""
    runs = Runs()
    found = [*level(runs, NFS, 4, [180] * 3, 20.0), *level(runs, XFS, 4, [2000], 2.0)]
    row, _ = board(found)
    assert (by_system(row, "value")[NFS], by_system(row, "hollow")[NFS]) == (
        "+18.0 ms",
        True,
    )
    assert by_system(row, "strip") == {NFS: ["hollow"], XFS: ["hollow"]}
    runs = Runs()
    found = [
        *level(runs, XFS, 1, [500] * 3, 2.0, 3.0),
        *level(runs, NFS, 1, [45], status="failed"),
    ]
    row, _ = board(found)
    assert by_system(row, "strip") == {NFS: ["failed"], XFS: ["hollow"]}


def test_a_hollow_cost_joins_no_clean_set() -> None:
    """Lustre ran 64 agents per node once, so its cost there is hollow, and the
    clean set at 64 is empty though its pair with NFS names no confound."""
    row, _ = board(three(top=(27.0,)))
    top = row.levels[-1]
    assert (top.level, by_system(top, "hollow")[LUSTRE], top.clean) == (64, True, [])


@needs_node
def test_a_failed_target_leaves_the_level_alone() -> None:
    """A shared target whose only record failed has no cell at any level, so
    the row still reads 32 agents per node, where NFS and lustre have solid
    costs."""
    runs = Runs()
    found = [
        *fixture_a(runs),
        *lustre(runs, levels=LEVELS[:-1]),
        *level(runs, OTHER, 1, [45], status="failed"),
    ]
    row, _ = board(found)
    assert (row.level, at_level(row, LUSTRE, NFS, OTHER, XFS)[0]) == (32, 32)


@needs_node
def test_a_cell_without_a_control_reads_no_level() -> None:
    """NFS ran 64 agents per node, where xfs did not, so NFS has a cell but no
    cost there, and the row reads 32."""
    runs = Runs()
    found = []
    for n, rate, p50 in zip(LEVELS, A_RATES, A_P50, strict=True):
        found += level(runs, NFS, n, [rate] * 3, p50)
        if n < 64:
            found += level(runs, XFS, n, [500 * n] * 3, 2.0, 3.0)
    row, _ = board(found)
    assert (row.level, at_level(row, NFS, XFS)[0]) == (32, 32)


@needs_node
def test_no_solid_level_reads_the_highest_shared_cell() -> None:
    """Every NFS cost is hollow, so no level is solid, and the row reads 64,
    the highest level with an NFS cell, not xfs's 128."""
    runs = Runs()
    found = level(runs, XFS, 128, [500] * 3, 2.0, 3.0)
    for n, rate, p50 in zip(LEVELS, A_RATES, A_P50, strict=True):
        found += level(runs, NFS, n, [rate], p50)
        found += level(runs, XFS, n, [500] * 3, 2.0, 3.0)
    row, _ = board(found)
    assert (row.level, at_level(row, NFS, XFS)[0]) == (64, 64)


def test_every_view_names_the_difference_from_node_local() -> None:
    """For pairs on disjoint hosts, the graphs view model, the evidence page, the
    glossary, and the text answers name each agent cost the difference from node-local,
    and none calls it a storage cost or what the shared storage adds."""
    found = disjoint()
    s = summary(found)
    records = {f"{r.run_id}.json": r for r, _ in found}
    texts = {
        "view": view(s, found).model_dump_json(),
        "evidence": render_evidence(s),
        "glossary": render_glossary(),
        "answers": render_answers(s, records),
    }
    old_phrases = ("storage cost", r"storage adds?\b", "files sit on the shared")
    assert {
        name: tuple(
            len(re.findall(words, rendered, re.IGNORECASE)) for words in old_phrases
        )
        for name, rendered in texts.items()
    } == {
        "view": (0, 0, 0),
        "evidence": (0, 0, 0),
        "glossary": (0, 0, 0),
        "answers": (0, 0, 0),
    }
    difference = re.compile(r"difference (?:of \S+ )?from node-local", re.IGNORECASE)
    assert {
        name: bool(difference.search(rendered)) for name, rendered in texts.items()
    } == {"view": True, "evidence": True, "glossary": True, "answers": True}


def test_cost_cell_tip_opens_with_both_p50s() -> None:
    """The 8r·2n agent.session row names the p50 difference from node-local in its label
    and why and keeps its signed value, and its NFS cell's tooltip opens with the shared
    and node-local p50s. The agent.tools why names the same difference."""
    found = disjoint()
    rows = view(summary(found), found).overview.boards["8r·2n"]
    (row,) = [r for r in rows if r.benchmark == "agent.session"]
    (cell,) = [c for c in row.cells if c.system == NFS]
    assert (row.label, row.why, cell.value, cell.tip) == (
        "agent.session · p50 difference from node-local at 8 agents/node ↓",
        (
            "The scoreboard ranks the p50 difference from node-local at one "
            "agents-per-node level, the shared step p50 minus the node-local "
            "control's, which names no cause; answers read each phase's step rate."
        ),
        "+23.9 ms",
        (
            "shared 26.0 ms, node-local 2.10 ms, +22.8 ms–+25.0 ms, 3 repeats, "
            "no sweep judgment, control 4r·1n, no host shared with the node-local "
            "control (shared 2 hosts, node-local h9)"
        ),
    )
    (tools,) = [r for r in rows if r.benchmark == "agent.tools"]
    assert tools.why == (
        "Answers and side-by-side rows read the turn p50; the scoreboard ranks "
        "the p50 difference from node-local at one agents-per-node level, the "
        "shared turn p50 minus the node-local control's, which names no cause."
    )


def test_cost_cell_tip_shows_a_dash_for_a_missing_p50() -> None:
    """A second steady phase of a node-local record, under a role and a pass and
    with no p50, shares its cell id and phase with the control. The NFS tooltip
    finds no node-local p50 there and reads that side as `-` instead of failing."""
    runs = Runs()
    found = runs.shared(1) + runs.local(1)
    record, raw = found[-1]
    doc = record.model_dump(mode="json")
    steady = doc["phases"][0]
    doc["phases"].append(
        {
            **steady,
            "role": "victim",
            "pass": "contended",
            "latency": {**steady["latency"], "p50_ns": None},
        }
    )
    found[-1] = RunRecord.model_validate(doc), raw
    row, _ = board(found)
    assert by_system(row, "tip")[NFS] == (
        "shared 19.8 ms, node-local -, +17.3 ms–+20.2 ms, 3 repeats"
    )


def test_answer_line_heads_with_the_difference() -> None:
    """The answer line names the shared target and the node-local control
    before it gives the step p50 difference."""
    assert cost_lines(disjoint())[2] == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs) "
        "on 4r·1n at the same agents per node, step p50: +23.9 ms at 2 "
        "agents_per_rank on 8 ranks and 2 nodes; 91.9% of the step at 2 "
        "(closed loop, think 0); no host shared with the node-local control "
        "(shared 2 hosts, node-local h9) at 2"
    )


@pytest.mark.parametrize(("make_sweep", "notes"), CLEAN_HOST_CASES)
def test_clean_tile_names_differing_host_names_in_its_tooltip(
    make_sweep: Callable[[], Sweep], notes: list[str]
) -> None:
    """The Clean comparisons tile keeps its count and caption at both placements, and
    its notes, which only its tooltip shows, count the clean comparisons whose host
    names differ."""
    found = make_sweep()
    v = view(summary(found), found)
    assert {
        place: (tile.value, tile.caption, tile.notes)
        for place, tiles in v.overview.kpis.items()
        for tile in tiles
        if tile.id == "clean"
    } == {
        "4r·1n": ("1 / 1", "differ only in target · all placements", notes),
        "8r·2n": ("1 / 1", "differ only in target · all placements", notes),
    }


@needs_node
@pytest.mark.parametrize(("make_sweep", "notes"), CLEAN_HOST_CASES)
def test_clean_tile_title_names_differing_host_names(
    make_sweep: Callable[[], Sweep], notes: list[str]
) -> None:
    """The Clean comparisons tooltip that the page's script builds gives the tile's
    title and caption, then the note when the clean comparison's host names differ, and
    nothing more when they match. Hiding the xfs control leaves only the title and
    the "needs 2 systems" caption."""
    found = make_sweep()
    s = summary(found)
    records = {f"{r.run_id}.json": r for r, _ in found}
    html = render_graphs(build_explorer(s, records), s, "t")

    def title_lines(query: str) -> list[str]:
        (node,) = [
            n
            for n in walk(fake_dom.dom(html, "overview", query))
            if n["attrs"].get("class") == "kpi"
            and text(n).startswith("Clean comparisons")
        ]
        title: str = node["attrs"]["title"]
        return title.split("\n")

    shown = "?view=overview&place=8r·2n"
    hidden = f"{shown}&hide={quote(XFS)}"
    assert {query: title_lines(query) for query in (shown, hidden)} == {
        shown: ["Clean comparisons: differ only in target · all placements", *notes],
        hidden: ["Clean comparisons: needs 2 systems"],
    }


@pytest.mark.parametrize(
    ("control_git", "confounds_16", "value", "note"),
    [
        pytest.param(
            GIT_2_43,
            ["fs_type", "noatime", "ranks.nodes", DIFFERS, "vers"],
            "2 / 3",
            "1 of 2 clean comparisons differ in host names, which the gate counts "
            "as part of the target at equal node counts",
            id="other-tools",
        ),
        pytest.param(
            GIT_2_39,
            ["fs_type", "noatime", "ranks.nodes", "vers"],
            "3 / 3",
            "2 of 3 clean comparisons differ in host names, which the gate counts "
            "as part of the target at equal node counts",
            id="same-tools",
        ),
    ],
)
def test_clean_tile_note_counts_host_names_among_clean_comparisons(
    control_git: ToolIdentity, confounds_16: list[str], value: str, note: str
) -> None:
    """When the 16r·4n control runs other git binaries, the tile counts 2 clean
    comparisons of 3 at every placement. The confounds show that every pair
    differs in mount options, and that the 8r·2n control and the 16r·4n
    control on hosts h12 to h15 both differ in host names. Of the 2 clean
    comparisons, the note counts the 1 with different host names. Counting
    every comparison, or every clean one with a confound past `fs_type`,
    would give 2 of 2. Matching the confounds to exactly `fs_type` and
    `ranks.nodes` would give no note. When the 16r·4n control runs the same git
    binaries, all 3 comparisons are clean and the note counts both pairs with
    different host names. A count that stops at 1 would give 1 of 3."""
    found = mixed_hosts(control_git)
    s = summary(found)
    v = view(s, found)
    assert {
        r.cell_label: r.confounds for r in s.comparisons if r.metric == r.rate_metric
    } == {
        "agent.session ranks=4": ["fs_type", "noatime", "vers"],
        "agent.session ranks=8": ["fs_type", "noatime", "ranks.nodes", "vers"],
        "agent.session ranks=16": confounds_16,
    }
    assert {
        place: (tile.value, tile.notes)
        for place, tiles in v.overview.kpis.items()
        for tile in tiles
        if tile.id == "clean"
    } == {
        "4r·1n": (value, [note]),
        "8r·2n": (value, [note]),
        "16r·4n": (value, [note]),
    }
