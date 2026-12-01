# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`capacity_surface` gathers each `agent_scaling` sweep with what a capacity
view draws of it: the level strip, each level's numbers and same-density cost,
the peak, the failing tests at the first slow level, the per-step values that
moved, and a nodes sweep's result in agents, which the answers state."""

import csv
import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import pytest
from support.records import make_phase, make_record
from test_agent_cost import (
    LOCAL_P50,
    LOCAL_P99,
    NFS,
    STABLE_64,
    XFS,
    Runs,
    Sweep,
    summary,
)
from test_summary_scaling import agent_records, policy

from prism_bench.cli import main
from prism_bench.record import ClientCounters, NodeCounters, SemanticsCheck
from prism_bench.report import render_answers
from prism_bench.summary import Aggregate, CapacitySurfaceRow, StripLevel

SECOND = 10**9
MS = 10**6


def surface(
    found: Sweep, runs: dict[str, str] | None = None
) -> list[CapacitySurfaceRow]:
    return summary(found, runs).capacity_surface


def with_cpu(found: Sweep, cpu_ms: float, switches: float) -> Sweep:
    """Return `found` with each raw doc's agents splitting `cpu_ms` of CPU and
    `switches` voluntary switches per step evenly."""
    out = []
    for r, raws in found:
        docs = []
        for doc in raws["steady"]:
            agents = len(doc["agent_ops"])
            steps = sum(doc["agent_ops"])
            each = {
                "user_us": round(cpu_ms * 1000 * steps / agents),
                "system_us": 0,
                "voluntary_switches": round(switches * steps / agents),
            }
            docs.append({**doc, "agent_cpu": [each] * agents})
        out.append((r, {"steady": docs}))
    return out


def nodes_sweep(
    runs: Runs,
    fs_type: str,
    ops: dict[int, Sequence[int]],
    partial: Collection[int] = (),
    rpcs: Mapping[int, int] = {},
) -> Sweep:
    """Return 3 repeats per node count of `ops`, 16 agents on each of that
    many ranks, one per node, the i-th repeat's ranks running `ops[n][i]` steps
    each at step p50 20 ms and p99 40 ms, with node 0 9.4% busy, the facts of
    node 0 alone at the node counts of `partial`, and `rpcs[n]` RPCs per
    second on each node where `rpcs` names it."""
    found = []
    for n, per_repeat in ops.items():
        for steps in per_repeat:
            r, raws = runs.steady(
                fs_type,
                16,
                20 * MS,
                40 * MS,
                steps,
                60000,
                kernel="6.8.0-1" if n in partial else None,
                hosts=range(n),
            )
            busy = NodeCounters(node=0, cpu_busy_pct=9.4, net=None, mem_used_bytes=None)
            client = [
                ClientCounters(
                    node=h,
                    op_class="metadata",
                    rpc_ops=rpcs[n] * 60,
                    interval_ns=60 * SECOND,
                )
                for h in range(n)
                if n in rpcs
            ]
            (phase,) = r.phases
            phase = phase.model_copy(update={"node_counters": [busy], "client": client})
            found.append((r.model_copy(update={"phases": [phase]}), raws))
    return found


def test_surface_of_a_sweep_and_its_control() -> None:
    """Each sweep gives one row: its strip names the doublings it did not
    test, each level holds its cell's numbers and, on the shared target, the
    same-density cost, the peak is the level with the most steps per second
    per node, and the first slow level names each failed test."""
    runs = Runs()
    shared, local = surface(runs.shared(1, 128) + runs.local(1, 128))
    assert [(s.target_label, s.fs_type, s.role) for s in (shared, local)] == [
        (NFS, "nfs4", "shared"),
        (XFS, "xfs", "node-local control"),
    ]
    assert shared.strip == [
        StripLevel(level=1, state="pass"),
        *(StripLevel(level=2**k, state="not run") for k in range(1, 7)),
        StripLevel(level=128, state="pass"),
    ]
    assert [lvl.state for lvl in local.strip][-1] == "fail"
    assert local.frontier == (
        "between 1 and 128 agents/node (2 to 64 not run) at 64 CPUs per rank"
    )
    assert (local.last_good, local.first_slow, local.peak) == (1, 128, 128)
    assert local.binding == (
        "slow at 128: efficiency failed in 3 of 3 counted repeats, p99 failed in"
        " 3 of 3 counted repeats"
    )
    assert (shared.binding, shared.agents_text) == (None, None)
    assert shared.held is not None and shared.held.effective_cpus == "64"
    one, top = shared.levels
    assert one.model_dump(exclude={"cell"}) == {
        "level": 1,
        "num_nodes": 1,
        "verdict": "pass",
        "failed_tests": {},
        "marginal": [],
        "confound": None,
        "agents_per_node": 1,
        "p50_ns": {"median": 19_800_000, "min": 18_900_000, "max": 21_700_000},
        "p99_ns": {"median": 81_400_000, "min": 42_200_000, "max": 138_000_000},
        "ops_per_s_per_node": {"median": 100, "min": 100, "max": 100},
        "agent_cpu_pct": None,
        "node_cpu_busy_pct": None,
        "effective_cpus": "64",
        "switches_per_step": None,
        "client_rpcs_per_s": None,
        "cost_p50_ns": 18_280_000,
        "cost_p99_ns": 78_610_000,
        "cost_share": 18_280_000 / 19_800_000,
    }
    assert (top.num_nodes, top.cost_p50_ns, top.cost_p99_ns) == (
        1,
        31_800_000,
        -121_700_000,
    )
    assert top.ops_per_s_per_node == Aggregate(median=12800, min=12800, max=12800)
    assert [(lvl.cost_p50_ns, lvl.failed_tests) for lvl in local.levels] == [
        (None, {}),
        (None, {"efficiency": 3, "p99": 3}),
    ]


def test_overlay_is_a_node_local_control() -> None:
    """The summary pairs overlay with shared cells and lists overlay as a control."""
    runs = Runs()
    shared = runs.shared(1, 128)
    overlay = [
        runs.steady("overlay:/scratch", level, p50, p99, steps, 60000)
        for level, steps in ((1, 25_600), (128, 512_000))
        for p50, p99 in zip(LOCAL_P50[level], LOCAL_P99[level], strict=True)
    ]
    result = summary(shared + overlay)
    assert [(row.shared_fs_type, row.local_fs_type) for row in result.agent_cost] == [
        ("nfs4", "overlay"),
        ("nfs4", "overlay"),
    ]
    assert [(row.fs_type, row.role) for row in result.capacity_surface] == [
        ("nfs4", "shared"),
        ("overlay", "node-local control"),
    ]


def test_level_cost_of_the_first_node_local_partner() -> None:
    """With two node-local partners of the shared cell, a level holds the cost
    against the first by target label."""
    runs = Runs()
    ext4 = [
        runs.steady("ext4:/mnt/local", n, 2 * MS, 4 * MS, 6000 * n, 60000)
        for n in (1, 128)
        for _ in range(3)
    ]
    rows = surface(runs.shared(1, 128) + runs.local(1, 128) + ext4)
    (shared,) = [r for r in rows if r.role == "shared"]
    assert [lvl.cost_p50_ns for lvl in shared.levels] == [
        19_800_000 - 2 * MS,
        37_400_000 - 2 * MS,
    ]


def test_binding_names_marginal_tests() -> None:
    """A level that fails efficiency at 0.76 of linear lies within 10% of the
    0.8 bound, so the level names it marginal and the binding says so.
    docs/summary.md gives the binding as its example, and CHANGELOG.md the
    level's efficiency."""
    runs = Runs()
    found = [
        runs.steady(NFS, n, 20 * MS, 40 * MS, steps, 60000)
        for n, steps in ((1, 6000), (16, round(6000 * 16 * 0.76)))
        for _ in range(3)
    ]
    (row,) = surface(found)
    assert [lvl.marginal for lvl in row.levels] == [[], ["efficiency"]]
    assert row.binding == (
        "slow at 16: efficiency failed in 3 of 3 counted repeats; marginal:"
        " efficiency (median 0.76 within 10% of 0.8)"
    )
    root = Path(__file__).parents[2]
    assert f"such as `{row.binding}`." in (root / "docs" / "summary.md").read_text()
    changelog = (root / "CHANGELOG.md").read_text()
    assert 'such as `["efficiency"]` at an efficiency of 0.76.' in changelog


NFS_PARTS = {1: (4.2, 12.6, 4.65, 1.15), 128: (6.7, 18.3, 5.05, 1.21)}


@pytest.mark.parametrize(
    ("parts", "cpu_ms", "switches", "expected"),
    [
        pytest.param(
            NFS_PARTS,
            (3.85, 7.8),
            (43.2, 45.6),
            "lstat_pass 4.20 ms → 6.70 ms per step; search 12.6 ms → 18.3 ms per"
            " step; agent CPU 3.85 ms → 7.80 ms per step",
            id="nfs",
        ),
        pytest.param(
            {1: (6.42, 2.84, 2.61, 0.213), 128: (7.13, 5.317, 3.94, 0.221)},
            (6.1, 6.6),
            (19.4, 1836.6),
            "search 2.84 ms → 5.32 ms per step; edit 2.61 ms → 3.94 ms per step;"
            " voluntary switches 19.4 → 1,837 per step",
            id="parts-in-step-order",
        ),
        pytest.param(
            {1: (5.0, 10.0, 6.0, 1.4), 128: (6.0, 12.0, 7.0, 1.6)},
            (5.0, 6.0),
            (0.0, 0.0),
            "no per-step value moved 1.25x or more",
            id="none",
        ),
    ],
)
def test_signals(
    parts: dict[int, tuple[float, ...]],
    cpu_ms: tuple[float, float],
    switches: tuple[float, float],
    expected: str,
) -> None:
    """Each step part, in the order a step runs them, the agents' CPU, and
    their voluntary switches per step that moved 1.25x or more between the
    lowest and highest level are named, durations as durations and counts
    with separators from 100 up. Zero switches at both levels did not
    move."""
    runs = Runs()
    found = []
    for i, n in enumerate((1, 128)):
        names = ("lstat_pass", "search", "edit", "note")
        level = [
            runs.steady(
                NFS,
                n,
                20 * MS,
                40 * MS,
                6000 * n,
                60000,
                parts=dict(zip(names, parts[n])),
            )
            for _ in range(3)
        ]
        found += with_cpu(level, cpu_ms[i], switches[i])
    (row,) = surface(found)
    assert row.signals == f"observed from 1 to 128 agents/node (not causes): {expected}"


@pytest.mark.parametrize(
    ("levels", "peak", "expected"),
    [
        pytest.param(
            (1, 4, 128),
            4,
            "observed from 1 to 4 agents/node (not causes): agent CPU 5.00 ms"
            " → 10.0 ms per step",
            id="top-hollow",
        ),
        pytest.param(
            (1, 4, 16, 128),
            16,
            "observed from 1 to 16 agents/node (not causes): agent CPU 5.00 ms"
            " → 20.0 ms per step",
            id="highest-solid",
        ),
        pytest.param((1, 128), 1, None, id="one-solid-level"),
    ],
)
def test_hollow_levels_give_no_signal_or_peak(
    levels: tuple[int, ...], peak: int, expected: str | None
) -> None:
    """A hollow level, here 128 with 2 repeats and the most steps per second
    per node, is neither the peak nor an end of the observations, which run
    from the lowest to the highest level that is not hollow, and a sweep with
    one level that is not hollow observes nothing."""
    runs = Runs()
    found = []
    for n in levels:
        repeats = 2 if n == 128 else 3
        level = [
            runs.steady(NFS, n, 20 * MS, 40 * MS, 6000 * n, 60000)
            for _ in range(repeats)
        ]
        found += with_cpu(level, {1: 5.0, 16: 20.0}.get(n, 10.0), 0.0)
    (row,) = surface(found)
    assert [lvl.verdict for lvl in row.levels][-1] == "hollow"
    assert (row.peak, row.signals) == (peak, expected)


PASS = (48000, 48000, 48000)
FAIL = (4800, 4800, 4800)
BROKE = SemanticsCheck(
    property="close_to_open", promised=True, checked=1, violations=1, example=None
)


def broke(found: Sweep) -> Sweep:
    """Return `found` with a broken promised check in each record."""
    return [(r.model_copy(update={"semantics": [BROKE]}), d) for r, d in found]


def test_surface_of_a_level_that_fails_only_on_a_defect() -> None:
    """4 agents/node passes every test of the slowdown rule but broke a promised
    check in each repeat, a kept defect of its cell, so its binding and the
    frontier say it fails there, not that it is slow, and a nodes sweep's
    agents give the same words."""
    runs = Runs()
    found = []
    for n in (1, 2, 4):
        level = [
            runs.steady(NFS, n, 20 * MS, 40 * MS, 6000 * n, 60000) for _ in range(3)
        ]
        found += broke(level) if n == 4 else level
    (row,) = surface(found)
    assert (row.frontier_kind, row.frontier, row.binding) == (
        "fails at",
        (
            "last good 2 agents/node at 64 CPUs per rank; fails at 4: promised"
            " check, kept defect"
        ),
        (
            "fails at 4: promised check failed in 3 of 3 counted repeats, kept"
            " defect failed in 3 of 3 counted repeats"
        ),
    )
    nodes = nodes_sweep(Runs(), NFS, {1: PASS, 2: PASS, 4: PASS})
    (row,) = surface(nodes[:6] + broke(nodes[6:]))
    assert row.agents_text == (
        "last good 32 agents (2 nodes at 16 agents/node) at 64 CPUs per rank;"
        " fails at 64 agents: promised check, kept defect"
    )


INCOMPLETE = (
    "agent client differs: node_facts incomplete, node_facts.cpu_model, "
    "node_facts.cpus, node_facts.kernel"
)
"""The confound of a nodes sweep level whose records lack the facts of a node
that ran ops."""


def test_confounded_levels_give_no_signal_or_peak() -> None:
    """A confounded level, here 4 nodes with the facts of one node and the
    most steps per second per node, keeps its pass and names its confound, but
    is neither the peak nor an end of the observations, so its doubled agent
    CPU is not named."""
    found = nodes_sweep(
        Runs(), NFS, {1: PASS, 2: (54000,) * 3, 4: (60000,) * 3}, partial={4}
    )
    found = with_cpu(found[:6], 5.0, 0.0) + with_cpu(found[6:], 10.0, 0.0)
    (row,) = surface(found)
    assert [
        (lvl.verdict, lvl.ops_per_s_per_node, lvl.confound) for lvl in row.levels
    ] == [
        ("pass", Aggregate(median=800, min=800, max=800), None),
        ("pass", Aggregate(median=900, min=900, max=900), None),
        ("pass", Aggregate(median=1000, min=1000, max=1000), INCOMPLETE),
    ]
    assert row.frontier == (
        f"unknown beyond 2 at 64 CPUs per rank; confounded at 4: {INCOMPLETE}"
    )
    assert row.peak == 2
    assert row.signals == (
        "observed from 1 to 2 nodes (not causes): no per-step value moved 1.25x or more"
    )


@pytest.mark.parametrize(
    ("ops", "partial", "frontier", "expected"),
    [
        pytest.param(
            {1: PASS, 2: PASS, 4: FAIL},
            (),
            "between 2 and 4 nodes at 64 CPUs per rank",
            "between 32 and 64 agents on this filesystem (2 and 4 nodes at 16"
            " agents/node) at 64 CPUs per rank",
            id="between",
        ),
        pytest.param(
            {1: PASS, 2: PASS, 8: FAIL},
            (),
            "between 2 and 8 nodes (4 not run) at 64 CPUs per rank",
            "between 32 and 128 agents on this filesystem (2 and 8 nodes at 16"
            " agents/node) at 64 CPUs per rank",
            id="between-untested",
        ),
        pytest.param(
            {1: PASS, 2: PASS, 4: PASS},
            (),
            "at least 4 nodes (highest level tested; 8 not run) at 64 CPUs per rank",
            "at least 64 agents on this filesystem (4 nodes at 16 agents/node; 8"
            " nodes not run) at 64 CPUs per rank",
            id="at-least",
        ),
        pytest.param(
            {1: PASS, 2: PASS, 4: PASS},
            {4},
            f"unknown beyond 2 at 64 CPUs per rank; confounded at 4: {INCOMPLETE}",
            "unknown beyond 32 agents (2 nodes at 16 agents/node) at 64 CPUs per"
            f" rank; confounded at 4: {INCOMPLETE}",
            id="unknown-beyond",
        ),
        pytest.param(
            {1: PASS, 2: (48000, 48000)},
            (),
            "unknown beyond 1 at 64 CPUs per rank",
            "unknown beyond 16 agents (1 node at 16 agents/node) at 64 CPUs per rank",
            id="unknown-beyond-1",
        ),
        pytest.param(
            {1: PASS, 2: PASS, 4: (48000, 48000, 4800)},
            (),
            "last good 2 at 64 CPUs per rank; mixed at 4",
            "last good 32 agents (2 nodes at 16 agents/node) at 64 CPUs per rank;"
            " mixed at 4",
            id="last-good",
        ),
        pytest.param(
            {1: (48000, 48000, 70000), 2: PASS},
            (),
            "noisy reference",
            "no agent count stated: noisy reference",
            id="no-count",
        ),
        pytest.param(
            {1: PASS, 2: FAIL, 4: PASS},
            (),
            "nonmonotonic: fails at 2, passes at 4; no boundary stated",
            "no agent count stated: nonmonotonic: fails at 2, passes at 4; no"
            " boundary stated",
            id="nonmonotonic",
        ),
    ],
)
def test_agents_text(
    ops: dict[int, Sequence[int]],
    partial: Collection[int],
    frontier: str,
    expected: str,
) -> None:
    """A nodes sweep at 16 agents per node states its frontier in agents, the
    allocation scope and any later clause copied, and a text that states no
    frontier as no agent count."""
    (row,) = surface(nodes_sweep(Runs(), NFS, ops, partial))
    assert (row.sweep, row.frontier, row.agents_text) == ("nodes", frontier, expected)
    assert frontier.startswith(row.frontier_kind)


def test_agents_across_nodes_lines() -> None:
    """Each run's answers state its nodes sweep on a shared target in agents
    after its slowdown rule line, with the client RPCs per second per node at
    each level when every level counted them, and without them when a level
    did not. A sweep on xfs gets no such line, because each node there has its
    own filesystem. The levels hold the agents' CPU and the node's busy share
    as two numbers. docs/dashboards.md gives the line of a as its example,
    with its target named fs. At one node each repeat uses 48,000 steps times
    8.75 ms of CPU over 60 s, or 7 cores, which is 6.25 percent of 112 CPUs."""
    runs = Runs()
    rpcs = {1: 20000, 2: 21000, 4: 22000}
    a = nodes_sweep(runs, NFS, {1: PASS, 2: PASS, 4: (48000, 48000, 4800)}, rpcs=rpcs)
    b = nodes_sweep(runs, XFS, {1: PASS, 2: FAIL})
    c = nodes_sweep(runs, NFS, {1: PASS, 2: PASS, 4: PASS}, rpcs={1: 1, 2: 2})
    a = with_cpu(a, 8.75, 50.0)
    names = {r.run_id: name for name, run in zip("abc", (a, b, c)) for r, _ in run}
    s = summary(a + b + c, names)
    assert [(r.run_name, r.target_label) for r in s.capacity_surface] == [
        ("a", "a"),
        ("b", "b"),
        ("c", "c"),
    ]
    levels = s.capacity_surface[0].levels
    assert [lvl.num_nodes for lvl in levels] == [1, 2, 4]
    assert (levels[0].agent_cpu_pct, levels[0].node_cpu_busy_pct) == (
        Aggregate(median=6.25, min=6.25, max=6.25),
        Aggregate(median=9.4, min=9.4, max=9.4),
    )
    assert levels[0].switches_per_step == Aggregate(median=50, min=50, max=50)
    text = render_answers(s, {f"{r.run_id}.json": r for r, _ in a + b + c})
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line.startswith("agent.session: ")]
    starts = [
        "difference of a from node-local",
        "held on a:",
        "slowdown rule: nodes on a:",
        "agents on a across nodes",
        "rises",
        "held on b:",
        "slowdown rule: nodes on b:",
        "peaks",
        "difference of c from node-local",
        "held on c:",
        "slowdown rule: nodes on c:",
        "agents on c across nodes",
        "keeps",
    ]
    heads = [line.removeprefix("agent.session: ") for line in lines]
    assert [h[: len(s)] for h, s in zip(heads, starts, strict=True)] == starts
    assert s.capacity_surface[1].agents_text is None
    assert lines[3] == (
        "agent.session: agents on a across nodes at 16 agents/node: last good 32"
        " agents (2 nodes at 16 agents/node) at 64 CPUs per rank; mixed at 4;"
        " client RPCs/s per node 20,000 at 1, 21,000 at 2, 22,000 at 4 nodes"
    )
    assert lines[11] == (
        "agent.session: agents on c across nodes at 16 agents/node: at least 64"
        " agents on this filesystem (4 nodes at 16 agents/node; 8 nodes not run)"
        " at 64 CPUs per rank"
    )
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"For example: `{lines[3].replace(' on a ', ' on fs ')}`." in doc


def test_agents_line_per_episode() -> None:
    """Each episode of a record with episodes above 1 is its own nodes sweep,
    and its line names the phase."""
    runs = Runs()
    found = []
    for n in (1, 2):
        for _ in range(3):
            start = runs.start()
            steady = [
                make_phase(
                    [(h, 60 * SECOND, 0, 48000) for h in range(n)],
                    name=f"steady-{k}",
                    started_at=start,
                )
                for k in range(2)
            ]
            r = make_record(
                *steady,
                scenario="agent.session",
                params={"episodes": 2, "agents_per_rank": 16, "iterations": 60000},
                started_at=start,
                fs_type="nfs4",
                path="/mnt/shared",
            )
            doc = {"agent_ops": [3000] * 16, "cpu": STABLE_64, "think_ns": {"p50": 0}}
            found.append((r, {f"steady-{k}": [doc] * n for k in range(2)}))
    s = summary(found)
    text = render_answers(s, {f"{r.run_id}.json": r for r, _ in found})
    assert [line.strip() for line in text.splitlines() if "across nodes" in line] == [
        f"agent.session: agents on {NFS} across nodes at 16 agents/node in"
        f" steady-{k}: at least 32 agents on this filesystem (2 nodes at 16"
        " agents/node; 4 nodes not run) at 64 CPUs per rank"
        for k in range(2)
    ]


def test_surface_without_ok_records() -> None:
    """A nodes sweep whose records all failed has no cell, so its row names
    no filesystem, role, or agents, and the answers give it no agents line."""
    runs = Runs()
    found = [
        runs.steady(
            NFS, 16, 20 * MS, 40 * MS, 48000, 60000, status="failed", hosts=range(n)
        )
        for n in (1, 2)
        for _ in range(3)
    ]
    (row,) = surface(found)
    assert (row.fs_type, row.role, row.agents_text, row.peak) == (
        None,
        None,
        None,
        None,
    )
    assert [(lvl.verdict, lvl.agents_per_node) for lvl in row.levels] == [
        ("hollow", None),
        ("hollow", None),
    ]
    text = render_answers(summary(found), {f"{r.run_id}.json": r for r, _ in found})
    assert "across nodes" not in text


def test_agents_line_without_level_1() -> None:
    """A nodes sweep whose 1 node records all failed states no agent count,
    and its line takes the agents per node from the level that has a cell."""
    runs = Runs()
    found = [
        runs.steady(
            NFS,
            16,
            20 * MS,
            40 * MS,
            48000,
            60000,
            status="ok" if n == 2 else "failed",
            hosts=range(n),
        )
        for n in (1, 2)
        for _ in range(3)
    ]
    text = render_answers(summary(found), {f"{r.run_id}.json": r for r, _ in found})
    (line,) = [line.strip() for line in text.splitlines() if "across nodes" in line]
    assert line == (
        f"agent.session: agents on {NFS} across nodes at 16 agents/node: no agent"
        " count stated: no reference: fewer than 3 ok repeats at level 1"
    )


def test_capacity_surface_in_report_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report --json` and the summary hold the rows, and `--out` writes
    them as csv/capacity_surface.csv."""
    records, out = tmp_path / "records", tmp_path / "out"
    records.mkdir()
    agent_records(records, "nodes", {1: 450, 2: 900, 4: 1800})
    argv = ["report", str(records), "--out", str(out), "--json", *policy(records)]
    assert main(argv) == 0
    (row,) = json.loads(capsys.readouterr().out)["capacity_surface"]
    expected = "at least 4 nodes (highest level tested; 8 not run) at 64 CPUs per rank"
    assert (row["sweep"], row["frontier"], row["peak"]) == ("nodes", expected, 1)
    (saved,) = json.loads((out / "summary.json").read_text())["capacity_surface"]
    assert saved == row
    with (out / "csv" / "capacity_surface.csv").open() as f:
        (exported,) = list(csv.DictReader(f))
    assert (exported["frontier"], exported["peak"]) == (expected, "1")
    assert json.loads(exported["strip"].split(";")[2]) == {"level": 4, "state": "pass"}
