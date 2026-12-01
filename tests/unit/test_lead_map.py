# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`lead_map` says which shared target has the lower `agent.session` step p50,
and the higher steps per second per node, at each level of a sweep that two or
more shared targets ran, by the one overlap rule of the graphs page, and
`lead_answer` words it for the text report."""

from collections.abc import Sequence
from datetime import timedelta
from typing import Any

from support.records import T0, make_phase, make_record
from test_agent_cost import BROKE, CPU_64, SECOND, Runs, Sweep, summary

from prism_bench.report import render_answers, render_json
from prism_bench.summary import (
    Aggregate,
    LeadMapRow,
    build_summary,
    lead_answer,
    lead_groups,
)

NFS = "nfs4:/mnt/shared"
LUSTRE = "lustre:/mnt/lustre"
GPFS = "gpfs:/mnt/gpfs"
LUSTRE_P50 = {
    1: (11_500_000, 12_400_000, 13_400_000),
    2: (13_700_000, 14_000_000, 15_200_000),
    4: (15_100_000, 16_100_000, 20_100_000),
    8: (21_900_000, 25_500_000, 27_700_000),
}
NFS_P50 = {
    1: (18_900_000, 19_800_000, 21_700_000),
    2: (19_400_000, 19_500_000, 20_800_000),
    4: (18_000_000, 19_100_000, 19_200_000),
    8: (18_200_000, 18_500_000, 19_000_000),
}


def level(
    runs: Runs,
    fs_type: str,
    agents: int,
    p50s: Sequence[int],
    ops: Sequence[int] = (60000, 60000, 60000),
    **kw: Any,
) -> Sweep:
    """Return one repeat of 1 rank per step p50 of `p50s`, with the steps per
    rank of `ops`, at `agents` agents per rank on `fs_type`."""
    return [
        runs.steady(fs_type, agents, p50, 2 * p50, n, 10**6, **kw)
        for p50, n in zip(p50s, ops, strict=True)
    ]


def leads(*sides: tuple[str, Sweep]) -> list[LeadMapRow]:
    """Return the `lead_map` of the records of `sides`, each side a `--run`
    of its own named by its first item."""
    found = [x for _, sweep in sides for x in sweep]
    runs = {r.run_id: name for name, sweep in sides for r, _ in sweep}
    return summary(found, runs).lead_map


def systems(
    *levels: int,
    runs: Runs | None = None,
    nfs: dict[str, Any] | None = None,
    **kw: Any,
) -> tuple[tuple[str, Sweep], tuple[str, Sweep]]:
    """Return the LUSTRE and NFS runs of the known answer at `levels`, each
    record built by `runs` with `kw`, and the NFS records also with `nfs`."""
    runs = runs or Runs()
    lustre = [x for n in levels for x in level(runs, LUSTRE, n, LUSTRE_P50[n], **kw)]
    nfs_kw = kw | (nfs or {})
    shared = [x for n in levels for x in level(runs, NFS, n, NFS_P50[n], **nfs_kw)]
    return ("LUSTRE", lustre), ("NFS", shared)


def margins(row: LeadMapRow) -> list[tuple[Any, ...]]:
    return [(lvl.level, lvl.margin, lvl.leader, lvl.ratio) for lvl in row.levels]


def agg(median: float, low: float, high: float) -> Aggregate:
    return Aggregate(median=median, min=low, max=high)


def test_lead_groups_docs_example() -> None:
    """A wide range overlaps both narrow ones, so all three tie, as the Fill
    example of docs/dashboards.md says."""
    values = {"a": agg(30, 29, 31), "b": agg(20, 19, 21), "c": agg(10, 1, 40)}
    assert lead_groups(values, True) == [["c", "b", "a"]]


def test_crossover_clean() -> None:
    """With equal clients and proved equal allocations, LUSTRE leads at 1 by
    1.6x, the ranges overlap at 4, and NFS leads at 8 by 1.38x, so the lead
    crosses between 1 and 8, with 2 not run. Without think time a rate row
    follows, whose levels each system ran in equal steps, so every level ties."""
    p50, rate = leads(*systems(1, 4, 8))
    assert (p50.sweep, p50.agents_per_node, p50.metric, p50.systems) == (
        "agents",
        None,
        "latency_p50_ns",
        ["LUSTRE", "NFS"],
    )
    assert margins(p50) == [
        (1, "stands", "LUSTRE", 19_800_000 / 12_400_000),
        (4, "tie", None, None),
        (8, "stands", "NFS", 25_500_000 / 18_500_000),
    ]
    assert [[e.system for e in lvl.entries] for lvl in p50.levels] == [
        ["LUSTRE", "NFS"],
        ["LUSTRE", "NFS"],
        ["NFS", "LUSTRE"],
    ]
    assert p50.text == (
        "lower step p50: LUSTRE at 1, tie at 4, NFS at 8 agents/node;"
        " crossover between 1 and 8 agents/node (tie at 4; 2 not run)"
    )
    assert (rate.metric, [lvl.margin for lvl in rate.levels]) == (
        "ops_per_s_per_node",
        ["tie", "tie", "tie"],
    )
    assert rate.text == "higher steps/s per node: tie at 1 to 8 agents/node"


def test_lead_answer_lines() -> None:
    """The text report gives a head line, the held line without effective
    CPUs, one line per level in lead order with its margin, and the text."""
    p50, _ = leads(*systems(1, 4, 8))
    assert lead_answer(p50) == [
        (
            "lead map: agent.session steady, step p50 at the same agents per node"
            " (lower leads)"
        ),
        (
            "held: closed-loop synthetic step · think 0 · 1,000 files · 16 MiB"
            " · private · peer reads 0 · 1 rank/node"
        ),
        (
            "1 agent/node: LUSTRE 12.4 ms (11.5 ms to 13.4 ms), NFS 19.8 ms (18.9 ms"
            " to 21.7 ms); LUSTRE leads (stands: 1.6x, margin 1.25x)"
        ),
        (
            "4 agents/node: LUSTRE 16.1 ms (15.1 ms to 20.1 ms), NFS 19.1 ms (18.0 ms"
            " to 19.2 ms); no lead: the min-max ranges overlap"
        ),
        (
            "8 agents/node: NFS 18.5 ms (18.2 ms to 19.0 ms), LUSTRE 25.5 ms (21.9 ms"
            " to 27.7 ms); NFS leads (stands: 1.38x, margin 1.25x)"
        ),
        p50.text,
    ]


def test_rate_lead_under_the_margin_replicates() -> None:
    """At 8 agents NFS runs 300 steps/s and LUSTRE 254, ranges apart, so NFS
    leads by 1.18x, under the 1.25x margin: a lead to replicate, not a tie."""
    runs = Runs()
    nfs = level(runs, NFS, 8, NFS_P50[8], ops=(18000, 17400, 18600))
    lustre = level(runs, LUSTRE, 8, LUSTRE_P50[8], ops=(15240, 14100, 16320))
    _, rate = leads(("NFS", nfs), ("LUSTRE", lustre))
    assert margins(rate) == [(8, "replicate", "NFS", 300 / 254)]
    assert [e.value for e in rate.levels[0].entries] == [
        agg(300, 290, 310),
        agg(254, 235, 272),
    ]
    assert lead_answer(rate)[2] == (
        "8 agents/node: NFS 300.0 steps/s (290.0 steps/s to 310.0 steps/s),"
        " LUSTRE 254.0 steps/s (235.0 steps/s to 272.0 steps/s); NFS leads"
        " (replicate: 1.18x, under the 1.25x margin)"
    )


def test_lead_ratio_takes_the_next_groups_best() -> None:
    """With three systems, LUSTRE leads alone and GPFS and NFS tie behind it,
    so the ratio takes the best median of that tie: GPFS's step p50 of 17 ms,
    not NFS's 19.8 ms, and NFS's 1,200 steps/s, not GPFS's 1,050. A ratio of
    exactly 1.25 stands."""
    runs = Runs()
    lustre = level(runs, LUSTRE, 1, LUSTRE_P50[1], ops=(84000, 90000, 96000))
    gpfs = level(runs, GPFS, 1, (16000000, 17000000, 21500000), (48000, 63000, 69000))
    nfs = level(runs, NFS, 1, NFS_P50[1], ops=(60000, 72000, 73000))
    p50, rate = leads(("LUSTRE", lustre), ("GPFS", gpfs), ("NFS", nfs))
    assert (p50.levels[0].groups, margins(p50)) == (
        [["LUSTRE"], ["GPFS", "NFS"]],
        [(1, "stands", "LUSTRE", 17000000 / 12_400_000)],
    )
    assert (rate.levels[0].groups, margins(rate)) == (
        [["LUSTRE"], ["GPFS", "NFS"]],
        [(1, "stands", "LUSTRE", 1.25)],
    )
    assert lead_answer(rate)[0] == (
        "lead map: agent.session steady, steps/s per node at the same agents per"
        " node (higher leads)"
    )


def test_lead_confounded() -> None:
    """Clients whose kernels differ name no leader and no ratio, and the text
    names on which system the medians are lower and why it is no lead."""
    p50, _ = leads(*systems(1, 2, 4, 8, nfs={"kernel": "6.0.1-test"}))
    confound = "agent client differs: node_facts.kernel"
    found = [(lvl.margin, lvl.leader, lvl.ratio, lvl.confounds) for lvl in p50.levels]
    assert found == [("confounded", None, None, [confound])] * 4
    assert p50.text == (
        "step p50 medians: lower on LUSTRE at 1 to 2, ranges overlap at 4, lower on"
        " NFS at 8 agents/node; medians cross between 2 and 8 agents/node (ranges"
        f" overlap at 4); not a lead: {confound}"
    )
    assert lead_answer(p50)[2].endswith(f"; no lead: {confound}")
    runs = Runs()
    lustre = [x for n in (1, 4) for x in level(runs, LUSTRE, n, LUSTRE_P50[n])]
    nfs = level(runs, NFS, 1, NFS_P50[1])
    nfs += [runs.steady(NFS, 1, p50, 2 * p50, 60000, 10**5) for p50 in NFS_P50[1]]
    nfs += level(runs, NFS, 4, NFS_P50[4], stonewall_ns=60 * SECOND)[:2]
    p50, _ = leads(("LUSTRE", lustre), ("NFS", nfs))
    assert [(lvl.margin, lvl.confounds) for lvl in p50.levels] == [
        ("confounded", ["two cells on NFS"]),
        (
            "hollow",
            [
                "NFS: stop differs: fixed work vs duration",
                "stop differs: fixed work vs duration",
            ],
        ),
    ]
    assert p50.text == (
        "step p50 medians: lower on LUSTRE at 1, hollow at 4 agents/node; not a"
        " lead: two cells on NFS"
    )


def test_lead_confounds() -> None:
    """An unknown CPU allocation, phases that stopped differently, and nodes
    that ran other tool binaries each confound a level, by the rule of the
    `comparisons` confounds."""
    own = {k: v for k, v in CPU_64.items() if k != "cpu_max_ancestors"}
    p50, _ = leads(*systems(1, cpu=own))
    assert [lvl.confounds for lvl in p50.levels] == [["effective_cpus unknown"]]
    p50, _ = leads(*systems(1, nfs={"stonewall_ns": 60 * SECOND}))
    assert [lvl.confounds for lvl in p50.levels] == [
        ["stop differs: fixed work vs duration"]
    ]
    (lustre, a), (nfs, b) = systems(1)
    p50, _ = leads((lustre, tooled(a, "a" * 16)), (nfs, tooled(b, "b" * 16)))
    assert [(lvl.margin, lvl.confounds) for lvl in p50.levels] == [
        ("confounded", [f"tools_digest differs: {'a' * 16} vs {'b' * 16}"])
    ]


def test_confounded_sweep_level() -> None:
    """A system whose sweep level is confounded, here because no collector
    proved that its CPU allocation held, confounds the lead map level in that
    level's words, so no level names a leader that `agent_scaling` calls
    confounded. An unknown allocation that the sweep level already names is
    stated once."""
    p50, _ = leads(*systems(1, 4, 8, nfs={"cpu": CPU_64}))
    unproved = "NFS: allocation stability unproved"
    found = [(lvl.margin, lvl.leader, lvl.confounds) for lvl in p50.levels]
    assert found == [("confounded", None, [unproved])] * 3
    assert p50.text == (
        "step p50 medians: lower on LUSTRE at 1, ranges overlap at 4, lower on"
        " NFS at 8 agents/node; medians cross between 1 and 8 agents/node (ranges"
        f" overlap at 4; 2 not run); not a lead: {unproved}"
    )
    own = {k: v for k, v in CPU_64.items() if k != "cpu_max_ancestors"}
    p50, _ = leads(*systems(1, 4, cpu=own))
    gap = "allocation unproved: effective_cpus own cgroup only"
    assert [lvl.confounds for lvl in p50.levels] == [
        [f"LUSTRE: {gap}", f"NFS: {gap}"]
    ] * 2


def tooled(sweep: Sweep, digest: str) -> Sweep:
    """Return `sweep` with each record's node naming tool binaries `digest`."""
    out = []
    for r, docs in sweep:
        assert r.node_facts is not None
        facts = r.node_facts[0].model_copy(update={"tools_digest": digest})
        out.append((r.model_copy(update={"node_facts": [facts]}), docs))
    return out


def test_lead_hollow() -> None:
    """A system whose sweep level counts 2 repeats is hollow there, in the
    level's words, even when the clients also differ, and the text names the
    level hollow. A cell without a step p50 has no entry and is hollow too."""
    lustre, (name, nfs) = systems(1, 4)
    p50, _ = leads(lustre, (name, nfs[:5]))
    assert [(lvl.level, lvl.margin, lvl.hollow) for lvl in p50.levels] == [
        (1, "stands", []),
        (4, "hollow", ["NFS: 2 of 2 repeats count"]),
    ]
    assert lead_answer(p50)[3].endswith("; no lead: hollow (NFS: 2 of 2 repeats count)")
    assert p50.text == "lower step p50: LUSTRE at 1, hollow at 4 agents/node"
    lustre, (name, nfs) = systems(1, 4, 8)
    p50, _ = leads(lustre, (name, nfs[:8]))
    assert p50.text == "lower step p50: LUSTRE at 1, tie at 4, hollow at 8 agents/node"
    lustre, (name, nfs) = systems(4, nfs={"kernel": "6.0.1-test"})
    p50, _ = leads(lustre, (name, nfs[:2]))
    assert [(lvl.margin, lvl.confounds) for lvl in p50.levels] == [
        ("hollow", ["agent client differs: node_facts.kernel"])
    ]
    runs = Runs()
    lustre, _ = systems(1, runs=runs)
    no_p50 = [runs.steady(NFS, 1, None, 1, 60000, 10**6) for _ in range(3)]
    p50, _ = leads(lustre, ("NFS", no_p50))
    found = [(lvl.margin, lvl.hollow, lvl.entries) for lvl in p50.levels]
    assert [(m, h, [e.system for e in entries]) for m, h, entries in found] == [
        ("hollow", ["NFS: no p50"], ["LUSTRE"])
    ]


def test_lead_hollow_where_a_cell_kept_a_defect() -> None:
    """LUSTRE leads at 1 agent/node in the known answer, but there one of its
    repeats broke a promised check, a defect that its cell keeps, so the level
    is hollow with LUSTRE's defect and no system leads it."""
    (name, lustre), nfs = systems(1, 4, 8)
    (r, docs), *rest = lustre
    broke = [(r.model_copy(update={"semantics": [BROKE]}), docs), *rest]
    p50, _ = leads((name, broke), nfs)
    assert [(lvl.level, lvl.margin, lvl.leader, lvl.hollow) for lvl in p50.levels] == [
        (1, "hollow", None, ["LUSTRE: close_to_open broken"]),
        (4, "tie", None, []),
        (8, "stands", "NFS", []),
    ]
    assert p50.text == "lower step p50: hollow at 1, tie at 4, NFS at 8 agents/node"


def test_level_without_order_ends_a_run() -> None:
    """A hollow level, or one that a single system ran, between two levels
    that LUSTRE leads splits LUSTRE's run, and between two leaders it is
    named in the crossover, so no span or crossover passes over it unsaid."""
    runs = Runs()
    lustre = [x for n in (1, 2) for x in level(runs, LUSTRE, n, LUSTRE_P50[n])]
    lustre_leads = lustre + level(runs, LUSTRE, 4, LUSTRE_P50[1])
    nfs_leads = lustre + level(runs, LUSTRE, 4, LUSTRE_P50[8])
    nfs = [x for n in (1, 4) for x in level(runs, NFS, n, NFS_P50[n])]
    hollow = nfs[:3] + level(runs, NFS, 2, NFS_P50[2])[:2] + nfs[3:]
    p50, _ = leads(("LUSTRE", lustre_leads), ("NFS", hollow))
    assert [lvl.margin for lvl in p50.levels] == ["stands", "hollow", "stands"]
    assert p50.text == (
        "lower step p50: LUSTRE at 1, hollow at 2, LUSTRE at 4 agents/node"
    )
    p50, _ = leads(("LUSTRE", lustre_leads), ("NFS", nfs))
    assert [lvl.margin for lvl in p50.levels] == ["stands", "one system", "stands"]
    assert p50.text == (
        "lower step p50: LUSTRE at 1, one system at 2, LUSTRE at 4 agents/node"
    )
    p50, _ = leads(("LUSTRE", nfs_leads), ("NFS", hollow))
    assert p50.text == (
        "lower step p50: LUSTRE at 1, hollow at 2, NFS at 4 agents/node;"
        " crossover between 1 and 4 agents/node (hollow at 2)"
    )


def test_only_agent_steady_cells_are_ranked() -> None:
    """A `coord.visibility` cell, whose raw files the summary reads too, gives
    no row though two shared targets ran it, and an `agent.session` startup
    phase, which has no raw files, joins no level."""
    found = []
    for minute, (fs_type, path) in enumerate((("nfs4", "/mnt/a"), ("lustre", "/b"))):
        phase = make_phase([(0, SECOND, 0, 1)], name="visibility")
        start = T0 + timedelta(minutes=minute)
        found.append(
            make_record(
                phase,
                scenario="coord.visibility",
                fs_type=fs_type,
                path=path,
                started_at=start,
            )
        )
    raws = {r.run_id: {"visibility": [None]} for r in found}
    assert build_summary(found, raws=raws).lead_map == []
    (lustre, a), (nfs, b) = systems(1)
    p50, _ = leads((lustre, started(a)), (nfs, started(b)))
    assert margins(p50) == [(1, "stands", "LUSTRE", 19_800_000 / 12_400_000)]


def started(sweep: Sweep) -> Sweep:
    """Return `sweep` with a startup phase before each record's steady one."""
    out = []
    for r, docs in sweep:
        first = make_phase([(0, SECOND, 0, 1)], name="startup", started_at=r.started_at)
        out.append((r.model_copy(update={"phases": [first, *r.phases]}), docs))
    return out


def test_local_never_ranked() -> None:
    """Node-local cells are controls: they join no row, and a shared target
    beside a node-local one alone gives no row."""
    runs = Runs()
    lustre, nfs = systems(1, 4, runs=runs)
    xfs = [x for n in (1, 4) for x in level(runs, "xfs:/tmp", n, LUSTRE_P50[n])]
    tmpfs = [x for n in (1, 4) for x in level(runs, "tmpfs:/dev/shm", n, NFS_P50[n])]
    overlay = [
        x for n in (1, 4) for x in level(runs, "overlay:/scratch", n, LUSTRE_P50[n])
    ]
    rows = leads(lustre, nfs, ("XFS", xfs), ("TMPFS", tmpfs))
    assert [r.systems for r in rows] == [["LUSTRE", "NFS"]] * 2
    assert leads(nfs, ("XFS", xfs)) == []
    assert leads(nfs, ("OVERLAY", overlay)) == []


def test_lead_single_level_runs() -> None:
    """Without a tie or an untested doubling between the two leaders, the
    crossover has no parenthesis."""
    runs = Runs()
    lustre = [x for n in (1, 2) for x in level(runs, LUSTRE, n, LUSTRE_P50[n])]
    lustre += level(runs, LUSTRE, 4, LUSTRE_P50[8])
    nfs = [x for n in (1, 2, 4) for x in level(runs, NFS, n, NFS_P50[n])]
    p50, _ = leads(("LUSTRE", lustre), ("NFS", nfs))
    assert p50.text == (
        "lower step p50: LUSTRE at 1 to 2, NFS at 4 agents/node;"
        " crossover between 2 and 4 agents/node"
    )


def test_one_system_per_level() -> None:
    """Two systems that ran no level in common give a row whose levels each
    have one system, hollow or not, and no level to order."""
    runs = Runs()
    lustre = level(runs, LUSTRE, 1, LUSTRE_P50[1])
    nfs = level(runs, NFS, 2, NFS_P50[2])[:2]
    p50, _ = leads(("LUSTRE", lustre), ("NFS", nfs))
    found = [(lvl.margin, lvl.hollow) for lvl in p50.levels]
    assert found == [
        ("one system", []),
        ("one system", ["NFS: 2 repeats"]),
    ]
    assert lead_answer(p50)[2].endswith("; no lead: one system")
    assert p50.text == "lower step p50: no level has two solid systems"


def test_two_cells_on_one_system() -> None:
    """A system whose records at a level split into two cells, here by their
    `iterations`, names no leader there."""
    runs = Runs()
    lustre, (name, nfs) = systems(1, runs=runs)
    other = [runs.steady(NFS, 1, p50, 2 * p50, 60000, 10**5) for p50 in NFS_P50[1]]
    p50, _ = leads(lustre, (name, nfs + other))
    assert [(lvl.margin, lvl.confounds) for lvl in p50.levels] == [
        ("confounded", ["two cells on NFS"])
    ]


def test_think_gives_no_rate_row() -> None:
    """A profile with think time gives the step p50 row alone, since its steps
    per second count its pauses too. Rows sort by profile, whatever the
    record order."""
    runs = Runs()
    (lustre, a), (nfs, b) = systems(1, runs=runs)
    (_, c), (_, d) = systems(1, runs=runs, params={"think_ms": 50.0})
    rows = leads((lustre, a + c), (nfs, b + d))
    assert [(r.held.split(" · ")[1], r.profile, r.metric) for r in rows] == [
        ("think 50 ms mean, exponential", "966a40eff469", "latency_p50_ns"),
        ("think 0", "b08f7e0bb561", "latency_p50_ns"),
        ("think 0", "b08f7e0bb561", "ops_per_s_per_node"),
    ]


def test_nodes_sweep() -> None:
    """Cells of 1 rank per node at one agents per rank give a nodes sweep
    when they hold two node counts, read per node, beside the agents sweep of
    their 1-node cells. Cells of 2 ranks on one node join neither sweep."""
    runs = Runs()
    sides = []
    for name, fs_type, p50s in (("LUSTRE", LUSTRE, LUSTRE_P50), ("NFS", NFS, NFS_P50)):
        found = level(runs, fs_type, 4, p50s[1])
        found += level(runs, fs_type, 4, p50s[8], hosts=(0, 1))
        found += level(runs, fs_type, 4, p50s[2], hosts=(0, 0))
        sides.append((name, found))
    rows = leads(*sides)
    assert [(r.sweep, r.agents_per_node, r.metric) for r in rows] == [
        ("agents", None, "latency_p50_ns"),
        ("agents", None, "ops_per_s_per_node"),
        ("nodes", 4, "latency_p50_ns"),
        ("nodes", 4, "ops_per_s_per_node"),
    ]
    assert margins(rows[0]) == [(4, "stands", "LUSTRE", 19_800_000 / 12_400_000)]
    nodes = rows[2]
    assert nodes.text == (
        "lower step p50: LUSTRE at 1, NFS at 2 nodes at 4 agents/node;"
        " crossover between 1 and 2 nodes at 4 agents/node"
    )
    assert lead_answer(nodes)[0] == (
        "lead map: agent.session steady, step p50 at the same node count at 4"
        " agents/node (lower leads)"
    )
    assert [lead_answer(nodes)[k].split(":")[0] for k in (2, 3)] == [
        "1 node",
        "2 nodes",
    ]
    assert [e.value.median for e in rows[3].levels[1].entries] == [1000.0, 1000.0]


def test_report_section_and_json() -> None:
    """The text report prints each row after a blank line, its head line flush
    and its other lines indented, and ends with the last row's text and a
    blank line, and `prism report --json` gives the rows."""
    sides = systems(1, 4, 8)
    found = [x for _, sweep in sides for x in sweep]
    s = summary(found, {r.run_id: name for name, sweep in sides for r, _ in sweep})
    text = render_answers(s, {f"{r.run_id}.json": r for r, _ in found})
    assert (
        "\n\nlead map: agent.session steady, step p50 at the same agents per node"
        " (lower leads)\n  held: closed-loop synthetic step · think 0 · 1,000 files"
        " · 16 MiB · private · peer reads 0 · 1 rank/node\n  1 agent/node: LUSTRE"
        " 12.4 ms (11.5 ms to 13.4 ms), NFS 19.8 ms (18.9 ms to 21.7 ms); LUSTRE"
        " leads (stands: 1.6x, margin 1.25x)\n"
    ) in text
    assert text.endswith("\n  higher steps/s per node: tie at 1 to 8 agents/node\n\n")
    doc = render_json([r for r, _ in found], summary=s)
    assert [row["metric"] for row in doc["lead_map"]] == [
        "latency_p50_ns",
        "ops_per_s_per_node",
    ]
