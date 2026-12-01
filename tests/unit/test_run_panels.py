# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run page's Agents and Delays panels: each agents sweep's header, four
capacity charts, and agents scaling table on the `agent.session` steady part,
and each poll cell's delays by read pattern on a `visibility` part, with the
read patterns the reader hides kept in the URL."""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from support import fake_dom
from support.node import needs_node
from support.records import GIT_2_39, GIT_2_43, with_tools
from test_agent_cost import NFS, Runs, Sweep
from test_agent_tools_summary import Tools
from test_capacity_card import MS, fixture_a, fixture_defect, level, summary
from test_delay_views import BOARD, FAST, SLOW, board, cell, doc, report

from prism_bench.dashboard.compare_page import compare_view
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.run_page import Part, render_run, run_view
from prism_bench.record import SemanticsCheck, ToolIdentity
from prism_bench.summary import build_summary

ROW_64 = [
    "64",
    "1",
    "1",
    "1",
    "2,016 steps/s",
    "0.7",
    "24.0 ms",
    "55.0 ms",
    "1.83",
    "1",
    "fail",
    "efficiency 3",
    "+22.0 ms",
    "-",
]
HEADS = [
    "agents/node",
    "ranks",
    "nodes",
    "ranks/node",
    "steps/s",
    "E",
    "p50",
    "p99",
    "p99 ratio",
    "slowest/median",
    "verdict",
    "failed tests",
    "difference p50",
    "caveats",
]


HELD = (
    "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB · {} · "
    "peer reads 0 · 1 rank/node · effective CPUs 64"
)


def page(found: Sweep) -> str:
    s = summary(found)
    return render_run(build_explorer(s, {f"{r.run_id}.json": r for r, _ in found}))


def part(found: Sweep, phase: str = "steady", benchmark: str = "agent.session") -> Part:
    """The `benchmark` part of `phase` on the run page of `found`."""
    s = summary(found)
    (run,) = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    (b,) = [b for b in run_view(run).benchmarks if b.name == benchmark]
    (p,) = [p for p in b.parts if p.id == phase]
    return p


def test_run_agents_table_rows() -> None:
    """Fixture A's NFS sweep and its xfs control each give a header and one row
    per level. At 64 agents per node the NFS sweep's efficiency is 2,016 over
    64 × 45, 0.7, which fails the rule in all 3 repeats, its p50 24.0 ms is
    22.0 ms over xfs's 2.0 ms, and its mark is ringed as the first slow level;
    the control rings none."""
    nfs, xfs = part(fixture_a(Runs())).agents
    assert [(s.head.system, s.head.control) for s in (nfs, xfs)] == [
        ("nfs4:/mnt/shared", False),
        ("xfs:/tmp", True),
    ]
    assert [label for label, _, _ in nfs.head.strip] == [
        "1●",
        "2●",
        "4●",
        "8●",
        "16●",
        "32●",
        "64✕",
    ]
    assert nfs.head.frontier == "between 32 and 64 agents/node at 64 CPUs per rank"
    top = nfs.levels[-1]
    assert (top.level, top.tick, top.cells, top.hollow) == (
        64,
        "64/node\n1r·1n",
        ROW_64,
        False,
    )
    assert {m: v.median for m, v in top.numbers.items()} == {
        "ops_per_s_per_node": 2016.0,
        "efficiency": 0.7,
        "latency_p50_ns": 24 * MS,
        "latency_p99_ns": 55 * MS,
    }
    assert nfs.levels[0].cells[4:] == [
        "45.0 steps/s",
        "1",
        "21.0 ms",
        "30.0 ms",
        "1",
        "n/a: 1 agent",
        "pass",
        "-",
        "+19.0 ms",
        "-",
    ]
    assert [lvl.ring for lvl in nfs.levels] == [None] * 6 + ["slow"]
    assert [lvl.ring for lvl in xfs.levels] == [None] * 7
    assert xfs.levels[-1].cells[10:] == ["fail", "efficiency 3", "-", "-"]


def test_run_agents_table_names_hollow_and_confounded_levels() -> None:
    """Level 1 failed in every record, so it has no cell, no ranks or nodes,
    and no number, and is hollow, as are 2 and 8, whose sweep has no reference; a sweep at 8 agents on another
    kernel than level 1 is confounded there. Each such row names why, and its
    marks are hollow."""
    runs = Runs()
    failed = [
        *level(runs, NFS, 1, [45] * 3, status="failed"),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 8, [360] * 3),
    ]
    (sweep,) = part(failed).agents
    assert [(lvl.level, lvl.cells[1:8], lvl.cells[13]) for lvl in sweep.levels] == [
        (1, ["-"] * 7, "0 of 3 repeats count"),
        (2, ["1", "1", "1", "90.0 steps/s", "-", "21.0 ms", "30.0 ms"], "no reference"),
        (8, ["1", "1", "1", "360 steps/s", "-", "21.0 ms", "30.0 ms"], "no reference"),
    ]
    assert sweep.levels[0].numbers == {}
    assert [lvl.hollow for lvl in sweep.levels] == [True] * 3
    runs = Runs()
    kernel = [
        *level(runs, NFS, 1, [45] * 3),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 8, [360] * 3, kernel="6.9.0-1"),
    ]
    (sweep,) = part(kernel).agents
    assert [(lvl.cells[13], lvl.hollow) for lvl in sweep.levels] == [
        ("-", False),
        ("-", False),
        ("confounded: agent client differs: node_facts.kernel", True),
    ]


@pytest.mark.parametrize(
    ("capped", "caveats"),
    [
        pytest.param(False, "close_to_open broken", id="defect"),
        pytest.param(
            True,
            "close_to_open broken, 2 of 3 repeats count",
            id="defect-and-hollow-level",
        ),
    ],
)
def test_run_agents_table_marks_a_level_that_kept_a_defect_hollow(
    capped: bool, caveats: str
) -> None:
    """Every repeat at 64 agents per node broke a promised check, so that level
    fails on its defect alone and its marks are hollow, as the sweep chart draws
    its point, and its caveats name the broken property, as that point's
    reasons do, while each level below it stays solid with no caveat. With
    `capped`, only the 2 repeats there that broke the check count, so the
    level is hollow too, which its caveats name after the defect."""
    found = part(fixture_defect(Runs(), capped))
    (sweep,) = found.agents
    assert [(lvl.level, lvl.hollow, lvl.cells[13]) for lvl in sweep.levels] == [
        (1, False, "-"),
        (2, False, "-"),
        (4, False, "-"),
        (8, False, "-"),
        (16, False, "-"),
        (32, False, "-"),
        (64, True, caveats),
    ]
    assert {p.at["agents_per_rank"]: p.hollow for p in found.points}["64"] == (caveats)


@pytest.mark.parametrize(
    ("local", "pair"),
    [
        pytest.param(GIT_2_43, "", id="same-tools"),
        pytest.param(GIT_2_39, " · confounded pair", id="other-tools"),
    ],
)
def test_run_agents_table_marks_a_confounded_pair_cost(
    local: ToolIdentity, pair: str
) -> None:
    """Fixture A's NFS sweep ran git 2.43 and its xfs control git 2.43 too, or
    git 2.39, so that each pair names the tool binaries as a confound. The
    agents table states each level's same-density cost p50, and a confounded
    pair's cost reads ` · confounded pair` after it, as the graphs page's
    cost chart draws that cost hollow."""
    found = [
        (with_tools(r, [GIT_2_43 if r.target.path == "/mnt/shared" else local]), d)
        for r, d in fixture_a(Runs())
    ]
    nfs, _ = part(found).agents
    costs = ["+19.0", "+19.0", "+19.0", "+19.2", "+19.5", "+20.0", "+22.0"]
    assert [lvl.cells[12] for lvl in nfs.levels] == [f"{c} ms{pair}" for c in costs]


def test_agents_panel_holds_agents_sweeps_of_its_phase_only() -> None:
    """A nodes sweep of 4 agents a rank on 1, 2, and 4 nodes beside an agents
    sweep has the run page's nodes scaling table, so the Agents panel holds
    the agents sweep alone, and the startup part of the same records has no
    panel."""
    runs = Runs()
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    found += [
        runs.steady(NFS, 4, 21 * MS, 30 * MS, 180 * 60, 10**6, hosts=range(k))
        for k in (1, 2, 4)
        for _ in range(3)
    ]
    (sweep,) = part(found).agents
    assert [lvl.level for lvl in sweep.levels] == [1, 2, 4]
    both = [
        (
            r.model_copy(
                update={
                    "phases": [
                        *r.phases,
                        r.phases[0].model_copy(update={"name": "startup"}),
                    ]
                }
            ),
            d,
        )
        for r, d in found
    ]
    assert part(both, "startup").agents == []
    assert part(both, "startup").delays == []


def test_agents_panel_holds_its_benchmarks_sweeps_only() -> None:
    """An `agent.tools` record beside fixture A has a `steady` part too, but
    the sweeps' cells are `agent.session` cells, so its part has no Agents
    panel."""
    found = fixture_a(Runs())
    r, _ = found[0]
    found.append(
        (r.model_copy(update={"run_id": "tools-1", "scenario": "agent.tools"}), {})
    )
    assert len(part(found).agents) == 2
    assert part(found, benchmark="agent.tools").agents == []


def test_agents_panel_leaves_out_agent_tools_sweeps() -> None:
    """An `agent.tools` sweep of 1, 2, and 4 agents per node gives its part no
    Agents panel, which reads each level in steps."""
    found = cast("Sweep", Tools().sweep(NFS, 1, 2, 4))
    assert part(found, benchmark="agent.tools").agents == []


def test_agents_panel_draws_sweeps_of_3_levels() -> None:
    """A sweep of 1 and 2 agents per node gives the capacity card no chart, so
    the Agents panel leaves it out too."""
    runs = Runs()
    found = [r for n in (1, 2) for r in level(runs, NFS, n, [45 * n] * 3)]
    assert part(found).agents == []


CHECK = SemanticsCheck(
    property="atomic_replace", promised=False, checked=10, violations=2, example="x"
)
HAZARDS = (
    f"hazards on {NFS}: 0 promised violations; unpromised: atomic_replace 2 of 10 "
    "broken in agent.session at 1r·1n"
)


def shares(runs: Runs) -> Sweep:
    """Sweeps of 1, 2, and 4 agents per node on one system, one of share
    private and one of share tree."""
    found = [r for n in (1, 2, 4) for r in level(runs, NFS, n, [45 * n] * 3)]
    for n in (1, 2, 4):
        found += level(runs, NFS, n, [45 * n] * 3, params={"share": "tree"})
    return found


def test_agents_header_counts_checks_of_its_selected_records() -> None:
    """Sweeps of share private and share tree on one system each get a header.
    The tree sweep's counts the check of its 2-agent record, not the broken
    promise of the earlier attempt that record replaced, and the private
    sweep's counts no check of the tree sweep's cells."""
    runs = Runs()
    found = shares(runs)
    tree = {"share": "tree"}
    r, raws = found[12]
    found[12] = (r.model_copy(update={"job_id": "j", "semantics": [CHECK]}), raws)
    old, _ = runs.steady(NFS, 2, 21 * MS, 30 * MS, 90 * 60, 10**6, params=tree)
    earlier = old.model_copy(
        update={
            "job_id": "j",
            "semantics": [CHECK.model_copy(update={"promised": True})],
            "started_at": r.started_at - timedelta(hours=1),
            "finished_at": r.finished_at - timedelta(hours=1),
        }
    )
    found.insert(0, (earlier, raws))
    assert [s.head.hazards for s in part(found).agents] == [None, HAZARDS]


def test_compare_page_of_two_agents_runs() -> None:
    """The compare page's merged run holds each run's capacity_surface rows beside
    its agent_scaling rows, which the Agents panel reads in pairs, so two runs
    of agents sweeps compare."""
    found = shares(Runs())
    names = {r.run_id: "private" if i < 9 else "tree" for i, (r, _) in enumerate(found)}
    s = build_summary(
        [r for r, _ in found], runs=names, raws={r.run_id: d for r, d in found}
    )
    runs = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    view = compare_view(runs, s)
    assert [r.name for r in view.runs] == ["private", "tree"]
    assert [b.name for b in view.benchmarks] == ["agent.session"]


def views(out: Path) -> dict[str, Any]:
    """The run view that the run page of report `out` embeds."""
    html = (out / "explorer" / "run.html").read_text()
    data = re.search(r'id="run-views">(.*?)</script>', html, re.DOTALL)
    assert data is not None
    (run,) = json.loads(data.group(1))["runs"]
    found: dict[str, Any] = run
    return found


def delays(out: Path, benchmark: str) -> list[dict[str, Any]]:
    (b,) = [b for b in views(out)["benchmarks"] if b["name"] == benchmark]
    (p,) = [p for p in b["parts"] if p["id"] == "visibility"]
    assert p["agents"] == []
    rows: list[dict[str, Any]] = p["delays"]
    return rows


def test_run_delays_panel_rows(tmp_path: Path) -> None:
    """Each check of swarm.board is a row, in the order of its value, so reopen
    (digest), held fd (held), then stat poll (size). The stat poll's repeats
    differ, so its p99 and max name their min to max, and every first try of it
    saw stale state."""
    out = report(
        tmp_path, a=[*board("size", SLOW), *board("held", FAST), *board("digest", FAST)]
    )
    rows = delays(out, "swarm.board")
    assert [(r["pattern"], r["where"], r["stale"], r["timed_out"]) for r in rows] == [
        ("reopen", "a · 2r·2n", "0 of 300", 0),
        ("held fd", "a · 2r·2n", "0 of 300", 0),
        ("stat poll", "a · 2r·2n", "300 of 300", 0),
    ]
    assert rows[0]["values"] == {
        "p50": ["6.82 ms", ""],
        "p99": ["6.82 ms", ""],
        "max": ["6.82 ms", ""],
    }
    assert rows[2]["values"]["p99"] == ["1.41 s", "1.38 s to 1.44 s"]
    assert rows[0]["seen"] == [[6_815_743, 1.0]]
    assert rows[2]["seen"][0] == [1_375_731_711, 268 / 300]


def test_run_delays_read_a_missing_pattern_as_its_default(tmp_path: Path) -> None:
    """Records that predate `check` polled with its default, so their row reads
    stat poll."""
    out = report(tmp_path, a=cell("swarm.board", BOARD, FAST))
    assert [r["pattern"] for r in delays(out, "swarm.board")] == ["stat poll"]


def test_run_delays_group_rows_by_the_other_params(tmp_path: Path) -> None:
    """Under two quiet_ms values, each value's read patterns sit together and
    name it, though the summary orders the cells by check first."""
    out = report(
        tmp_path,
        a=[
            *board("size", FAST, quiet_ms=30000),
            *board("digest", FAST, quiet_ms=30000),
            *board("size", FAST),
            *board("digest", FAST),
        ],
    )
    assert [(r["pattern"], r["where"]) for r in delays(out, "swarm.board")] == [
        ("reopen", "a · 2r·2n · quiet_ms 0"),
        ("stat poll", "a · 2r·2n · quiet_ms 0"),
        ("reopen", "a · 2r·2n · quiet_ms 30000"),
        ("stat poll", "a · 2r·2n · quiet_ms 30000"),
    ]


@pytest.mark.parametrize(
    ("docs", "values", "timed_out"),
    [
        (
            [*SLOW, doc(100, {840: 98})],
            {
                "p50": ["1.38 s", ""],
                "p99": ["-", "p99 > 120 s in a repeat"],
                "max": ["-", "max > 120 s in a repeat"],
            },
            2,
        ),
        (
            [doc(72, {840: 72})] * 3,
            {
                "p50": ["1.38 s", ""],
                "p99": ["-", "p99 n/a · needs 100 polls a repeat"],
                "max": ["1.38 s", ""],
            },
            0,
        ),
    ],
    ids=["censored", "floored"],
)
def test_run_delays_name_missing_delays(
    tmp_path: Path, docs: list[dict[str, Any]], values: Any, timed_out: int
) -> None:
    """A delay whose rank falls among a repeat's timed-out polls reads past the
    timeout, and one with too few polls names the polls it needs, as the delay
    ladder words them."""
    out = report(tmp_path, a=board("size", docs))
    (row,) = delays(out, "swarm.board")
    assert (row["values"], row["timed_out"]) == (values, timed_out)
    polls = sum(d["polls"] for d in docs)
    assert row["seen"][-1][1] == (polls - timed_out) / polls


def test_run_delays_need_each_polls_delay(tmp_path: Path) -> None:
    """Docs written before readers kept each poll's delay give no row, nor does
    a cell whose readers never polled, nor the race phase, whose reads are not
    polls."""
    old = {k: v for k, v in FAST[0].items() if k != "delay_upper"}
    race = cell(
        "swarm.board", {**BOARD, "check": "digest"}, [doc(0, {})] * 3, phase_name="race"
    )
    out = report(
        tmp_path,
        a=[
            *board("digest", FAST),
            *board("size", [old] * 3),
            *board("held", [doc(0, {})] * 3),
            *race,
        ],
    )
    assert [r["pattern"] for r in delays(out, "swarm.board")] == ["reopen"]
    (b,) = [b for b in views(out)["benchmarks"] if b["name"] == "swarm.board"]
    assert [(p["id"], p["delays"]) for p in b["parts"] if p["id"] == "race"] == [
        ("race", [])
    ]


def test_run_delays_leave_out_control_cells(tmp_path: Path) -> None:
    """A dir_mtime poll never sees a touch or a nested_create, so those cells
    have no row, and the open rows name the event, the param that differs."""
    records = [
        r
        for e in ("touch", "nested_create")
        for p in ("dir_mtime", "open")
        for r in cell("coord.visibility", {"poll": p, "event": e}, FAST)
    ]
    rows = delays(report(tmp_path, a=records), "coord.visibility")
    assert [(r["pattern"], r["where"]) for r in rows] == [
        ("open", "a · 2r·2n · event nested_create"),
        ("open", "a · 2r·2n · event touch"),
    ]


def text(e: dict[str, Any]) -> str:
    if "tag" not in e:
        return str(e["text"])
    return str(e["text"]) + "".join(text(k) for k in e["children"])


def walk(e: dict[str, Any]) -> list[dict[str, Any]]:
    kids = [k for k in e.get("children", []) if "tag" in k]
    return [e, *(n for k in kids for n in walk(k))]


@needs_node
def test_agents_panel_titles_a_failing_ring() -> None:
    """The ring of a level that failed only on a defect is titled `first failing
    level` in each of the panel's four charts."""
    html = page(fixture_defect(Runs()))
    view = fake_dom.dom(html, "agents-view", "?b=agent.session&p=steady")
    (four,) = [n for n in view["children"] if n["attrs"].get("class") == "grid4"]
    for svg in [n for n in walk(four) if n["tag"] == "svg"]:
        rings = [k for k in svg["children"] if "ring" in k["attrs"].get("class", "")]
        assert [(r["attrs"]["class"], text(r)) for r in rings] == [
            ("ring failing", "first failing level")
        ]


@needs_node
def test_agents_panel_draws_header_charts_and_tables() -> None:
    """The panel gives each sweep's strip as focusable glyphs with their words,
    four charts along agents per node, each tick the level over its placement,
    the control gray and dashed and the first slow level ringed, and each
    sweep's agents scaling table, its numbers right-aligned. A part without
    delays draws no chips and writes no `rp`."""
    html = page(fixture_a(Runs()))
    search = "?b=agent.session&p=steady"
    assert "hidden" not in fake_dom.dom(html, "agents", search)["attrs"]
    assert "hidden" in fake_dom.dom(html, "delays", search)["attrs"]
    assert "rp=" not in fake_dom.dom(html, ":url", f"{search}&rp=reopen")
    assert fake_dom.dom(html, "patterns", search)["children"] == []
    view = fake_dom.dom(html, "agents-view", search)
    nfs = view["children"][0]
    assert nfs["text"] == f"{NFS}, {HELD.format('private')}. "
    assert text(view["children"][1]) == (
        f"xfs:/tmp (node-local control), {HELD.format('private')}. "
        "1● 2● 4● 8● 16● 32● 64✕ between 32 and 64 agents/node at 64 CPUs per "
        "rank. slow at 64: efficiency failed in 3 of 3 counted repeats."
    )
    spans = [k for k in nfs["children"] if k.get("tag") == "span"]
    assert [(s["text"], s["attrs"]["tabindex"]) for s in spans][-1] == ("64✕", "0")
    assert spans[-1]["attrs"]["title"] == "64 agents/node: fail (efficiency 3)"
    assert spans[0]["attrs"]["title"] == "1 agent/node: pass"
    (four,) = [n for n in view["children"] if n["attrs"].get("class") == "grid4"]
    svgs = [n for n in walk(four) if n["tag"] == "svg"]
    assert [s["attrs"]["aria-label"].split(" by ")[0] for s in svgs] == [
        "Steps/s per node",
        "Efficiency",
        "Op latency p50",
        "Op latency p99",
    ]
    for svg in svgs:
        ticks = [
            k for k in svg["children"] if k["attrs"].get("text-anchor") == "middle"
        ]
        assert [text(t) for t in ticks][:2] == ["1/node1r·1n", "2/node1r·1n"]
        lines = [k["attrs"]["class"] for k in svg["children"] if k["tag"] == "polyline"]
        assert lines == ["line l1", "line lk alt"]
        rings = [k for k in svg["children"] if "ring" in k["attrs"].get("class", "")]
        assert [(r["attrs"]["class"], text(r)) for r in rings] == [
            ("ring slow", "first slow level")
        ]
    tables = [n for n in view["children"] if n["tag"] == "table"]
    heads, *rows = tables[0]["children"]
    assert [text(h) for h in heads["children"]] == HEADS
    assert [text(c) for c in rows[-1]["children"]] == ROW_64
    assert [c["attrs"].get("class") for c in rows[-1]["children"]] == [
        *["num"] * 10,
        None,
        None,
        "num",
        "num",
    ]
    names = [
        f"{NFS}, {HELD.format('private')}",
        f"xfs:/tmp (node-local control), {HELD.format('private')}",
    ]
    assert legend(view) == [
        ("circle", "mark s1", names[0]),
        ("circle", "mark sk", names[1]),
    ]
    assert captions(view) == [f"Agents scaling table: {n}" for n in names]


def legend(view: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Each key of the Agents panel's legend: its mark's tag and class, and its
    sweep's name."""
    (keys,) = [n for n in view["children"] if n["attrs"].get("class") == "note"]
    out = []
    for key in keys["children"]:
        svg, name = key["children"]
        mark = svg["children"][0]
        out.append((mark["tag"], mark["attrs"]["class"], name["text"].strip()))
    return out


def captions(view: dict[str, Any]) -> list[str]:
    return [text(n) for n in view["children"] if n["tag"] == "h3"]


@needs_node
def test_agents_panel_names_two_sweeps_of_one_system() -> None:
    """Sweeps of share private and share tree on one system take the first two
    line styles, and the legend and the table captions tell them apart by
    their held lines. Neither sweep has a slow level, so its header ends with
    its frontier, and the tree sweep's then with its hazard line."""
    found = shares(Runs())
    r, raws = found[12]
    found[12] = (r.model_copy(update={"semantics": [CHECK]}), raws)
    view = fake_dom.dom(page(found), "agents-view", "?b=agent.session&p=steady")
    frontier = (
        "at least 4 agents/node (highest level tested; 8 not run) at 64 CPUs per rank"
    )
    assert text(view["children"][0]) == (
        f"{NFS}, {HELD.format('private')}. 1● 2● 4● {frontier}."
    )
    assert text(view["children"][1]) == (
        f"{NFS}, {HELD.format('tree')}. 1● 2● 4● {frontier}. {HAZARDS}"
    )
    names = [f"{NFS}, {HELD.format(share)}" for share in ("private", "tree")]
    assert legend(view) == [
        ("circle", "mark s1", names[0]),
        ("circle", "mark s2", names[1]),
    ]
    assert captions(view) == [f"Agents scaling table: {n}" for n in names]


@needs_node
def test_agents_panel_marks_hollow_levels() -> None:
    """Every record of level 1 failed, so no level has an efficiency and that
    chart is left out, and the other charts' marks of the hollow levels 2 and 8
    are hollow."""
    runs = Runs()
    found = [
        *level(runs, NFS, 1, [45] * 3, status="failed"),
        *level(runs, NFS, 2, [90] * 3),
        *level(runs, NFS, 8, [360] * 3),
    ]
    view = fake_dom.dom(page(found), "agents-view", "?b=agent.session&p=steady")
    (four,) = [n for n in view["children"] if n["attrs"].get("class") == "grid4"]
    svgs = [n for n in walk(four) if n["tag"] == "svg"]
    assert [s["attrs"]["aria-label"].split(" by ")[0] for s in svgs] == [
        "Steps/s per node",
        "Op latency p50",
        "Op latency p99",
    ]
    for svg in svgs:
        assert [
            k["attrs"]["class"] for k in svg["children"] if k["tag"] == "circle"
        ] == ["hollow l1", "hollow l1"]


@needs_node
def test_delays_panel_hides_read_patterns(tmp_path: Path) -> None:
    """The part draws no Agents panel. A read pattern's chip hides its rows and
    writes `rp`, and a second press shows them again; a hidden pattern in the
    URL stays hidden with its chip unpressed, one the part does not hold is
    dropped, the legend keys each statistic by its mark, and hiding every
    pattern says so."""
    out = report(tmp_path, a=[*board("digest", FAST), *board("size", SLOW)])
    html = (out / "explorer" / "run.html").read_text()
    search = "?b=swarm.board&p=visibility"
    assert "hidden" in fake_dom.dom(html, "agents", search)["attrs"]
    assert fake_dom.dom(html, "agents-view", search)["children"] == []
    url = fake_dom.dom(html, ":url", search, "press=Read patterns:reopen")
    assert url.endswith("&rp=reopen")
    press = "press=Read patterns:reopen"
    assert "rp=" not in fake_dom.dom(html, ":url", search, press, press)
    url = fake_dom.dom(html, ":url", f"{search}&rp=reopen,bogus")
    assert url.endswith("&rp=reopen")
    (chips,) = fake_dom.dom(html, "patterns", f"{search}&rp=reopen")["children"]
    assert [
        (k["text"], k["attrs"]["aria-pressed"])
        for k in chips["children"]
        if k["tag"] == "button"
    ] == [("reopen", "false"), ("stat poll", "true")]
    view = fake_dom.dom(html, "delays-view", f"{search}&rp=reopen")
    ladder, legend, table, seen, numbers = view["children"]
    ticks = [
        k
        for k in ladder["children"]
        if k["attrs"].get("class") == "ink3"
        and k["attrs"].get("text-anchor") == "middle"
    ]
    assert [text(t) for t in ticks] == ["stat polla · 2r·2n"]
    assert [
        (k["tag"], k["attrs"]["class"])
        for k in ladder["children"]
        if k["tag"] in ("circle", "rect", "polygon")
    ] == [("circle", "mark s1"), ("rect", "mark s2"), ("polygon", "mark s3")]
    assert text(legend) == " p50 over repeats p99 over repeats max over repeats"
    assert [
        (
            k["children"][0]["children"][0]["tag"],
            k["children"][0]["children"][0]["attrs"]["class"],
        )
        for k in legend["children"]
    ] == [("circle", "mark s1"), ("rect", "mark s2"), ("polygon", "mark s3")]
    assert [[text(c) for c in r["children"]] for r in table["children"][1:]] == [
        [
            "stat poll",
            "a · 2r·2n",
            "1.38 s",
            "1.41 s, 1.38 s to 1.44 s",
            "1.41 s, 1.38 s to 1.44 s",
            "300 of 300",
            "0",
        ]
    ]
    assert [
        k["attrs"]["class"] for k in seen["children"] if k["tag"] == "polyline"
    ] == ["line l1"]
    assert [text(c) for c in numbers["children"][1]["children"][1]["children"]] == [
        "stat poll",
        "a · 2r·2n",
        "1.38 s",
        "89.3%",
    ]
    view = fake_dom.dom(html, "delays-view", f"{search}&rp=reopen,stat poll")
    assert [text(n) for n in view["children"]] == ["Every read pattern is hidden."]


@needs_node
def test_delays_panel_labels_lines_by_row(tmp_path: Path) -> None:
    """Under two quiet_ms values each read pattern has two rows, so each line of
    the cumulative chart is labeled with where its row ran and then its read
    pattern, the end that a label cut to its last lines keeps, and the fourth
    line, which takes the first line's color, marks its step with a square."""
    out = report(
        tmp_path,
        a=[
            *board("size", FAST, quiet_ms=30000),
            *board("digest", FAST, quiet_ms=30000),
            *board("size", FAST),
            *board("digest", FAST),
        ],
    )
    view = fake_dom.dom(
        (out / "explorer" / "run.html").read_text(),
        "delays-view",
        "?b=swarm.board&p=visibility",
    )
    seen = view["children"][3]
    assert [text(k["children"][0]) for k in seen["children"] if k["tag"] == "g"] == [
        "a · 2r·2n · quiet_ms 0 · reopen",
        "a · 2r·2n · quiet_ms 0 · stat poll",
        "a · 2r·2n · quiet_ms 30000 · reopen",
        "a · 2r·2n · quiet_ms 30000 · stat poll",
    ]
    assert [
        (k["tag"], k["attrs"]["class"], text(k))
        for k in seen["children"]
        if "mark" in k["attrs"].get("class", "")
    ] == [
        ("circle", "mark s1", "a · 2r·2n · quiet_ms 0 · reopen: 100.0% by 6.82 ms"),
        ("circle", "mark s2", "a · 2r·2n · quiet_ms 0 · stat poll: 100.0% by 6.82 ms"),
        ("circle", "mark s3", "a · 2r·2n · quiet_ms 30000 · reopen: 100.0% by 6.82 ms"),
        (
            "rect",
            "mark s1",
            "a · 2r·2n · quiet_ms 30000 · stat poll: 100.0% by 6.82 ms",
        ),
    ]


@needs_node
def test_delays_panel_without_a_delay_keeps_its_table(tmp_path: Path) -> None:
    """Every poll timed out, so no delay has a value and no poll saw the new
    state: the panel draws neither chart, and its table says why each delay is
    missing and counts the timeouts."""
    out = report(tmp_path, a=board("size", [doc(100, {}, 100)] * 3))
    view = fake_dom.dom(
        (out / "explorer" / "run.html").read_text(),
        "delays-view",
        "?b=swarm.board&p=visibility",
    )
    (table,) = view["children"]
    assert [text(c) for c in table["children"][1]["children"]] == [
        "stat poll",
        "a · 2r·2n",
        "p50 > 120 s in a repeat",
        "p99 > 120 s in a repeat",
        "max > 120 s in a repeat",
        "300 of 300",
        "300",
    ]
