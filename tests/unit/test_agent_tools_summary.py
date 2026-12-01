# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism report` judges the steady turns of `agent.tools` as it judges the
steps of `agent.session`: its steady cells get the agent fields and
`tool_classes`, its sweeps the slowdown rule under a held line of its own
words, its shared cells a node-local cost per turn, and its run page answer a
line per cell that gives each tool class's turn latency."""

import re
from dataclasses import asdict
from datetime import timedelta
from typing import Any, Literal

import yaml
from support.dashboard import section
from support.records import T0, make_phase, make_record
from test_agent_cost import HELD, STABLE_64

from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.page import render_evidence
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.plan import QualificationPlan, expand
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.scenarios import load_scenario
from prism_bench.stats import latency_histogram
from prism_bench.summary import (
    CAP_HIT,
    Summary,
    build_summary,
    part_confounds,
    scaling_gap,
)

MS = 10**6
SECOND = 10**9
NFS = "nfs4:/mnt/shared"
XFS = "xfs:/tmp"
EXT4 = "ext4:/scratch"
TURN_NS = {NFS: (4 * MS, 9 * MS), XFS: (1 * MS, 2 * MS), EXT4: (1 * MS, 2 * MS)}
"""The view and test turn latencies of each target."""

Raws = dict[str, list[dict[str, Any] | None]]
Found = list[tuple[RunRecord, Raws]]


class Tools:
    """Records of `agent.tools` and `agent.session` steady phases on 1 rank of
    1 node, or on `hosts`, each one minute after the last, so every run id
    differs."""

    def __init__(self) -> None:
        self.minute = 0

    def record(
        self,
        fs: str,
        agents: int,
        view: int,
        test: int,
        params: dict[str, Any] | None = None,
        status: Literal["ok", "failed"] = "ok",
        hosts: tuple[int, ...] = (0,),
        kernel: str | None = None,
        listed: int | None = None,
        scenario: str = "agent.tools",
        job_id: str | None = None,
    ) -> tuple[RunRecord, Raws]:
        """Return one record of a 60 s steady phase on `fs` whose ranks each ran
        `view` view turns and `test` test turns, each of `TURN_NS[fs]`, split
        evenly over `agents` agents, and its raw steady docs, each listing
        `listed` agents, by default `agents`. Each child used 0.5 ms of user CPU
        for a view and 1.5 ms for a test. Without `think_scale` in `params` the
        agents do not think. A failed record ends with an `io_error` on rank 0."""
        self.minute += 1
        start = T0 + timedelta(minutes=self.minute)
        view_ns, test_ns = TURN_NS[fs]
        turns = view + test
        phase = make_phase(
            [(h, 60 * SECOND, 0, turns) for h in hosts], name="steady", started_at=start
        )
        latency = phase.latency.model_copy(
            update={"p50_ns": view_ns, "p99_ns": test_ns}
        )
        phase = phase.model_copy(update={"latency": latency})
        base: dict[str, Any] = {"think_scale": 0.0, "duration_s": 60.0}
        if scenario == "agent.session":
            base = {**HELD}
        error = None
        if status == "failed":
            error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="read", rank=0)
        r = make_record(
            phase,
            scenario=scenario,
            params={
                **base,
                **(params or {}),
                "agents_per_rank": agents,
                "iterations": 20000,
            },
            job_id=job_id,
            started_at=start,
            fs_type=fs.partition(":")[0],
            path=fs.partition(":")[2],
            status=status,
            error=error,
        )
        update: dict[str, Any] = {"workload": load_scenario(scenario).workload}
        if kernel is not None:
            assert r.node_facts is not None
            update["node_facts"] = [
                f.model_copy(update={"kernel": kernel}) for f in r.node_facts
            ]
        n = agents if listed is None else listed
        doc: dict[str, Any] = {
            "agent_ops": [turns // agents] * n,
            "agent_think_ns": [0] * n,
            "class_calls": {"test": test, "view": view},
            "mix_planned": {"test": 40.0, "view": 60.0},
            "class_cpu": {
                "test": {
                    "children": test,
                    "user_us": 1500 * test,
                    "system_us": 0,
                    "voluntary_switches": 0,
                },
                "view": {
                    "children": view,
                    "user_us": 500 * view,
                    "system_us": 0,
                    "voluntary_switches": 0,
                },
            },
            "class_latency": {
                "test": asdict(latency_histogram([test_ns] * test)),
                "view": asdict(latency_histogram([view_ns] * view)),
            },
            "class_span_ns": {"test": test * test_ns, "view": view * view_ns},
            "think_ns": {"n": turns, "p50": 0, "p99": 0, "max": 0},
            "cpu": STABLE_64,
        }
        return r.model_copy(update=update), {"steady": [doc] * len(hosts)}

    def sweep(self, fs: str, *levels: int, **kw: Any) -> Found:
        """Return 3 repeats of each level of agents per node on `fs`, each agent
        running 120 view and 80 test turns."""
        return [
            self.record(fs, n, 120 * n, 80 * n, **kw) for n in levels for _ in range(3)
        ]


def summary(found: Found, plan: QualificationPlan | None = None) -> Summary:
    raws = {r.run_id: docs for r, docs in found}
    return build_summary([r for r, _ in found], plan=plan, raws=raws)


def lead(found: Found) -> dict[str, list[str]]:
    """Return the answers of each benchmark of the one run of `found`."""
    s = summary(found)
    (run,) = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    return {b.name: b.answers for b in run_view(run).benchmarks}


def test_tools_answer_lines() -> None:
    """The run page answers an `agent.tools` sweep on NFS beside its node-local
    sweep with the difference from node-local per turn at each level, the held line
    of each target, the slowdown rule of each sweep, and one line per cell of each
    class's turn latency and child CPU share, and keeps them out of the
    `agent.session` answers of the same run, which state the difference per step."""
    tools = Tools()
    session = [
        tools.record(fs, 1, 100, 100, scenario="agent.session")
        for fs in (NFS, XFS)
        for _ in range(3)
    ]
    found = tools.sweep(NFS, 1, 2) + tools.sweep(XFS, 1, 2) + session
    answers = lead(found)
    held = "agent.tools turn · think 0 · mix bash-only@1 · repo repo-medium@1"
    held += " · 1 rank/node · effective CPUs 64"
    level = (
        "{n} pass (efficiency {e}, p99 ratio 1, slowest ratio n/a: {n} agent{s}, "
        "effective_cpus 64)"
    )
    rule = (
        "agent.tools: slowdown rule: agents per node on {fs}: at least 2"
        " agents/node (highest level tested; 4 not run) at 64 CPUs per rank;"
        f" levels {level.format(n=1, e=1, s='')};"
        f" {level.format(n=2, e=1, s='s')}"
    )
    cls = (
        "agent.tools agents_per_rank={n} ranks=1 steady on {fs} per class turn"
        " latency: view p50 {v}, p99 {v}, child CPU {vc} of turn time; test p50"
        " {t}, p99 {t}, child CPU {tc} of turn time"
    )
    cost = (
        "agent.tools: difference of nfs4:/mnt/shared from node-local control"
        " xfs:/tmp (xfs) at the same agents per node, turn"
    )
    assert answers["agent.tools"][:10] == [
        (
            f"{cost} p50: +3.00 ms at 1, +3.00 ms at 2 agents/node; 75% of the turn at"
            " 1, 75% at 2 (closed loop, think 0)"
        ),
        f"{cost} p99: +7.00 ms at 1, +7.00 ms at 2 agents/node",
        f"agent.tools: held on {NFS}: {held}",
        f"agent.tools: held on {XFS}: {held}",
        rule.format(fs=NFS),
        rule.format(fs=XFS),
        cls.format(n=1, fs=NFS, v="4.06 ms", vc="12.5%", t="9.18 ms", tc="16.7%"),
        cls.format(n=1, fs=XFS, v="1.02 ms", vc="50%", t="2.03 ms", tc="75%"),
        cls.format(n=2, fs=NFS, v="4.06 ms", vc="12.5%", t="9.18 ms", tc="16.7%"),
        cls.format(n=2, fs=XFS, v="1.02 ms", vc="50%", t="2.03 ms", tc="75%"),
    ]
    assert answers["agent.session"][:2] == [
        (
            "agent.session: difference of nfs4:/mnt/shared from node-local"
            " control xfs:/tmp (xfs) at the same agents per node, step p50: +3.00 ms"
            " at 1 agents/node; 75% of the step at 1 (closed loop, think 0)"
        ),
        (
            "agent.session: difference of nfs4:/mnt/shared from node-local"
            " control xfs:/tmp (xfs) at the same agents per node, step p99: +7.00 ms"
            " at 1 agents/node"
        ),
    ]
    assert not any("agent.tools" in a for a in answers["agent.session"])
    s = summary(found)
    assert s.agent_scaling[0].held is not None
    assert s.agent_scaling[0].held.workload == [
        "mix bash-only@1",
        "repo repo-medium@1",
        "edit inplace",
        "60 s",
    ]
    assert [(a.scenario, a.target_label) for a in s.agent_scaling] == [
        ("agent.tools", NFS),
        ("agent.tools", XFS),
    ]
    assert [c.scenario for c in s.capacity_surface] == ["agent.tools"] * 2
    assert sorted({c.scenario for c in s.agent_cost}) == [
        "agent.session",
        "agent.tools",
    ]


def test_tool_classes_pool_every_repeat() -> None:
    """A cell's classes pool the calls, histograms, and CPU of every rank of
    every repeat in mix order, and its agent fields come from the same docs."""
    tools = Tools()
    found = [tools.record(NFS, 2, 30, 20, hosts=(0, 1)) for _ in range(3)]
    (c,) = summary(found).cells
    assert c.tool_classes is not None
    assert {k: v.model_dump() for k, v in c.tool_classes.items()} == {
        "view": {
            "calls": 180,
            "planned_pct": 60.0,
            "achieved_pct": 60.0,
            "p50_ns": 4063231,
            "p99_ns": 4063231,
            "cpu_share": 0.125,
            "cdf": [(4063231, 180)],
        },
        "test": {
            "calls": 120,
            "planned_pct": 40.0,
            "achieved_pct": 40.0,
            "p50_ns": 9175039,
            "p99_ns": 9175039,
            "cpu_share": 1 / 6,
            "cdf": [(9175039, 120)],
        },
    }
    assert (c.agents, c.agents_per_node, c.cap_hit_repeats) == (4, 2, 0)


def test_class_latency_floor() -> None:
    """A class of 40 pooled turns has a p50 but no p99, and one of 1 turn has
    neither, and the class line says so with the turns of each."""
    tools = Tools()
    found = [tools.record(NFS, 1, 1, 40)]
    (c,) = summary(found).cells
    assert c.tool_classes is not None
    assert (c.tool_classes["test"].p50_ns, c.tool_classes["test"].p99_ns) == (
        9175039,
        None,
    )
    assert [a for a in lead(found)["agent.tools"] if "per class" in a] == [
        (
            "agent.tools ranks=1 steady on nfs4:/mnt/shared per class turn latency:"
            " view p50 n/a · 1 turn, p99 n/a · 1 turn, child CPU 12.5% of turn"
            " time; test p50 9.18 ms, p99 n/a · 40 turns, child CPU 16.7% of turn time"
        )
    ]


def test_held_line_names_changed_params() -> None:
    """The held line names the missing time limit and each other param that is
    not its default."""
    params = {"duration_s": None, "spawn_control": True}
    (a,) = summary(Tools().sweep(NFS, 1, 2, params=params)).agent_scaling
    assert a.held is not None
    assert a.held.workload == [
        "mix bash-only@1",
        "repo repo-medium@1",
        "edit inplace",
        "no time limit",
        "spawn_control=true",
    ]


def test_tool_classes_need_every_rank() -> None:
    """A repeat whose raw doc lists one of its two agents may miss the slowest
    calls, so its cell has no classes and no class line, and its row gets the
    caveat of the missing rank."""
    tools = Tools()
    found = [tools.record(NFS, 2, 100, 100, listed=1)]
    s = summary(found)
    (c,) = s.cells
    assert c.tool_classes is None
    assert "missing raw rank 0" in s.phases[0].caveats
    assert not any("per class" in a for a in lead(found)["agent.tools"])


def test_no_class_line_without_calls() -> None:
    """When no agent ran a turn, as when every first think gap outlasts the
    phase, no class has an achieved share and the cell gives no class line."""
    tools = Tools()
    r, raws = tools.record(NFS, 1, 0, 0)
    for doc in raws["steady"]:
        assert doc is not None
        doc |= {"class_calls": {}, "class_latency": {}, "class_span_ns": {}}
    (c,) = summary([(r, raws)]).cells
    assert c.tool_classes is not None
    assert [t.achieved_pct for t in c.tool_classes.values()] == [None, None]
    assert not any("per class" in a for a in lead([(r, raws)])["agent.tools"])


def test_think_profile_judged_on_busy_time() -> None:
    """`agent.tools` draws every pause from its think profile, so at the
    default think scale its sweep is judged on busy time under the profile's
    think words, and a pair whose docs lack the planned pauses states why the
    turn has no share."""
    tools = Tools()
    found = tools.sweep(NFS, 1, 2, params={"think_scale": 0.1})
    found += tools.sweep(XFS, 1, 2, params={"think_scale": 0.1})
    for _, raws in found:
        for doc in raws["steady"]:
            assert doc is not None
            del doc["think_ns"]
    s = summary(found)
    assert [(a.basis, a.held and a.held.think) for a in s.agent_scaling] == [
        ("think", "think public-openhands@1 x 0.1")
    ] * 2
    assert lead(found)["agent.tools"][0].endswith(
        "agents/node; share of turn time: think not recorded"
    )


def test_tools_client_differs_confounds_the_pair() -> None:
    """Agents spend their time on the client's CPUs, so a node-local control
    on another kernel confounds an `agent.tools` pair."""
    tools = Tools()
    found = tools.sweep(NFS, 1) + tools.sweep(XFS, 1, kernel="6.0.1-test")
    assert [(c.state, c.confounds) for c in summary(found).agent_cost] == [
        ("paired", ["agent client differs: node_facts.kernel"])
    ]


def test_two_ranks_on_a_node_and_cap() -> None:
    """Two ranks on one node give 2 agents per node and no placement caveat, and
    an agent that reached `iterations` keeps its repeat from counting."""
    tools = Tools()
    r, raws = tools.record(NFS, 1, 100, 100, hosts=(0, 0))
    for doc in raws["steady"]:
        assert doc is not None
        doc["agent_ops"] = [20000]
    s = summary([(r, raws)])
    (c,) = s.cells
    assert s.phases[0].caveats == []
    assert (c.agents, c.agents_per_node, c.cap_hit_repeats) == (2, 2, 1)
    assert scaling_gap(c) == CAP_HIT


def test_failed_records_leave_levels_hollow() -> None:
    """A failed record at a shared level is a repeat that does not count, and
    a failed node-local record names why its shared cell has no partner."""
    tools = Tools()
    failed = [tools.record(NFS, 2, 240, 160, status="failed") for _ in range(3)]
    s = summary(tools.sweep(NFS, 1) + failed)
    (a,) = s.agent_scaling
    assert [(lv.level, lv.verdict, lv.repeats) for lv in a.levels] == [
        (1, "pass", 3),
        (2, "hollow", 3),
    ]
    local = [tools.record(XFS, 1, 120, 80, status="failed")]
    rows = summary(tools.sweep(NFS, 1) + local).agent_cost
    assert [(c.state, c.reasons) for c in rows] == [
        ("unpaired", ["node-local records failed at this level (io_error)"])
    ]


def test_failed_tools_row_has_no_polls() -> None:
    """A failed `agent.tools` steady phase keeps its numbers but no poll
    fields, even when its raw doc counts faults, since its turns poll
    nothing."""
    r, raws = Tools().record(NFS, 1, 30, 20, status="failed")
    (doc,) = raws["steady"]
    assert doc is not None
    doc["faults"] = {"read EIO": 1}
    (row,) = summary([(r, raws)]).failed_phases
    assert (row.scenario, row.phase, row.ops) == ("agent.tools", "steady", 50)
    assert [row.polls, row.tries, row.timeouts, row.estale] == [None] * 4
    assert (row.faults, row.witnesses) == (None, None)


PLAN = """
schema: prism.plan/v1
name: sweep
intent: agents per node
targets: {fs: /mnt/shared}
defaults: {repeat: 3}
jobs:
  - name: node
    scenario: agent.tools
    target: fs
    params: {think_scale: 0, duration_s: 60}
    matrix: {ranks: [1], agents_per_rank: [1, 2, 4]}
"""


def test_planned_level_without_record_is_hollow() -> None:
    """Under the plan, a level whose jobs left no record stays in the sweep as
    a hollow level."""
    plan = QualificationPlan.model_validate(yaml.safe_load(PLAN))
    tools = Tools()
    found = [
        tools.record(
            NFS,
            n := pj.spec.params["agents_per_rank"],
            120 * n,
            80 * n,
            job_id=pj.spec.job_id,
        )
        for pj in expand(plan, None, require_paths=False)
        if pj.spec.params["agents_per_rank"] != 4
    ]
    (a,) = summary(found, plan).agent_scaling
    assert [(lv.level, lv.verdict, lv.unrecorded) for lv in a.levels] == [
        (1, "pass", 0),
        (2, "pass", 0),
        (4, "hollow", 3),
    ]


def test_other_phases_take_the_level_judgment() -> None:
    """The startup phase of a record whose steady level is hollow is drawn
    hollow with the steady phase's reason."""
    tools = Tools()
    found = tools.sweep(NFS, 1)
    for _ in range(3):
        r, raws = tools.record(NFS, 2, 240, 160)
        steady = r.phases[0]
        degraded = steady.model_copy(update={"timing_quality": "degraded"})
        first = steady.model_copy(update={"name": "startup"})
        found.append((r.model_copy(update={"phases": [first, degraded]}), raws))
    s = summary(found)
    startup = next(c for c in s.cells if c.phase == "startup" and c.agents == 2)
    assert part_confounds(s.agent_scaling, startup, s.cells) == [
        "steady hollow: 0 of 3 repeats count, 3 degraded timing"
    ]


def test_nodes_sweep_line_stays_with_its_scenario() -> None:
    """The agents line of an `agent.tools` sweep of nodes answers for
    `agent.tools` only, beside an `agent.session` cell of the same run, on the
    run page and on the evidence page."""
    tools = Tools()
    found = [
        tools.record(NFS, 2, 240, 160, hosts=hosts)
        for hosts in ((0,), (0, 1))
        for _ in range(3)
    ]
    found += [tools.record(NFS, 1, 100, 100, scenario="agent.session")]
    answers = lead(found)
    line = "agent.tools: agents on nfs4:/mnt/shared across nodes at 2 agents/node: "
    assert [a for a in answers["agent.tools"] if a.startswith(line)] == [
        line + "at least 4 agents on this filesystem (2 nodes at 2 agents/node;"
        " 4 nodes not run) at 64 CPUs per rank"
    ]
    assert not any("across nodes" in a for a in answers["agent.session"])
    html = section(render_evidence(summary(found)), "Agent capacity")
    assert [
        a for a in re.findall(r"<li>([^<]*)</li>", html) if "across nodes" in a
    ] == [
        line + "at least 4 agents on this filesystem (2 nodes at 2 agents/node;"
        " 4 nodes not run) at 64 CPUs per rank"
    ]


def test_evidence_page_names_each_scenario() -> None:
    """The evidence page's Agent capacity section names the scenario of each
    capacity line and of each cost row, so an `agent.session` sweep and an
    `agent.tools` sweep on the same targets read apart."""
    tools = Tools()
    found = tools.sweep(NFS, 1, 2) + tools.sweep(XFS, 1, 2)
    found += [
        tools.record(fs, n, 100 * n, 100 * n, scenario="agent.session")
        for fs in (NFS, XFS)
        for n in (1, 2)
        for _ in range(3)
    ]
    html = section(render_evidence(summary(found)), "Agent capacity")
    lines = re.findall(r"<li>([^<]*)</li>", html)
    assert [line.split(" on ")[0] for line in lines] == [
        f"{name}: {head}"
        for name, op in (("agent.session", "step"), ("agent.tools", "turn"))
        for head in [
            (
                f"difference of {NFS} from node-local control {XFS} (xfs) at the same "
                f"agents per node, {op} p50: +3.00 ms at 1, +3.00 ms at 2 agents/node; "
                f"75% of the {op} at 1, 75% at 2 (closed loop, think 0)"
            ),
            (
                f"difference of {NFS} from node-local control {XFS} (xfs) at the same "
                f"agents per node, {op} p99: +7.00 ms at 1, +7.00 ms at 2 agents/node"
            ),
        ]
        + ["held"] * 2
        + ["slowdown rule: agents per node"] * 2
    ]
    rows = re.findall(r"<tr><td>(.*?)</td></tr>", html)
    assert [row.split("</td><td>")[:2] for row in rows] == [
        ["agent.session", NFS],
        ["agent.tools", NFS],
        ["agent.session", NFS],
        ["agent.tools", NFS],
    ]
    assert re.findall(r"<th>([^<]*)</th>", html)[:2] == ["scenario", "shared"]


HARNESS = {"harness": "home"}


def with_parts(found: Found, ms: dict[str, float], repeat: int = -1) -> Found:
    """Return `found` with each raw steady doc split into turn parts of `ms` per
    turn, with every part but `tools` doubled in repeat `repeat`."""
    for k, (_, raws) in enumerate(found):
        for doc in raws["steady"]:
            assert doc is not None
            turns = sum(doc["agent_ops"])
            scale = {p: 2 if k == repeat and p != "tools" else 1 for p in ms}
            doc["turn_part_ns"] = {
                p: {"ops": turns, "ns": round(turns * v * scale[p] * MS)}
                for p, v in ms.items()
            }
    return found


def test_harness_answer_line() -> None:
    """Under `harness=home` each steady cell's turn parts are their ns over
    the repeat's turns, the harness share is the parts but `tools` over all of
    them, never over the turn latency, and its answer line gives each part's
    median in the order a turn runs them, then the median share. The held line
    names the harness home's params."""
    parts = {"db": 0.5, "tools": 4.0, "transcript": 1.0}
    found = with_parts(Tools().sweep(NFS, 1, 2, params=HARNESS), parts, repeat=0)
    s = summary(found)
    c = next(c for c in s.cells if c.agents == 1)
    assert c.turn_part_ms is not None and c.harness_share is not None
    assert {k: v.model_dump() for k, v in c.turn_part_ms.items()} == {
        "db": {"median": 0.5, "min": 0.5, "max": 1.0},
        "tools": {"median": 4.0, "min": 4.0, "max": 4.0},
        "transcript": {"median": 1.0, "min": 1.0, "max": 2.0},
    }
    assert c.harness_share.model_dump() == {
        "median": 1 - 4 / 5.5,
        "min": 1 - 4 / 5.5,
        "max": 1 - 4 / 7,
    }
    assert [a for a in lead(found)["agent.tools"] if "turn parts" in a] == [
        (
            f"agent.tools agents_per_rank={n} ranks=1 steady on {NFS}"
            " turn parts, mean per turn: transcript 1.00 ms, tools 4.00 ms, db 500"
            " µs; harness 27.3% of turn time"
        )
        for n in (1, 2)
    ]
    (a,) = s.agent_scaling
    assert a.held is not None
    assert a.held.workload[4:] == [
        "harness home",
        "2 records/call",
        "db agent",
        "state every 10",
        "0 hooks/call",
        "home on target",
    ]
    assert a.held.short == (
        "held: agent.tools turn · think 0 · mix bash-only@1 · repo repo-medium@1"
        " · harness home · 1 rank/node · effective CPUs 64"
    )


def test_harness_share_of_a_hundredth_of_a_percent() -> None:
    """Each turn spends 9.999 ms in tools and 0.001 ms in the db, so the harness
    takes exactly 1/10000 of the turn, though 1 - 0.9999 puts the float share at
    9.999999999998899e-05. The answer line reads 0.01%, not under it."""
    parts = {"db": 0.001, "tools": 9.999}
    found = with_parts(Tools().sweep(NFS, 1, 2, params=HARNESS), parts)
    assert [a for a in lead(found)["agent.tools"] if "turn parts" in a] == [
        (
            f"agent.tools agents_per_rank={n} ranks=1 steady on {NFS}"
            " turn parts, mean per turn: tools 10.0 ms, db 1.00 µs; harness 0.01% of"
            " turn time"
        )
        for n in (1, 2)
    ]


def test_harness_words_name_a_home_without_state() -> None:
    """A held line names the home's directory, and `no state` when the agents
    never rewrite their state file."""
    params = HARNESS | {"state_every": 0, "home_target": "/srv/agent-homes"}
    found = with_parts(Tools().sweep(NFS, 1, 2, params=params), {"tools": 4.0})
    (a,) = summary(found).agent_scaling
    assert a.held is not None
    assert a.held.workload[5:] == [
        "2 records/call",
        "db agent",
        "no state",
        "0 hooks/call",
        "home on /srv/agent-homes",
    ]


def test_harness_parts_not_recorded() -> None:
    """A `harness=home` steady cell whose raw docs hold no turn parts says so,
    and neither its startup cell nor a cell without the harness gives a
    harness line."""
    tools = Tools()
    r, raws = tools.record(NFS, 1, 30, 20, params=HARNESS)
    startup = r.phases[0].model_copy(update={"name": "startup"})
    r = r.model_copy(update={"phases": [startup, r.phases[0]]})
    found = [(r, raws), tools.record(XFS, 1, 30, 20)]
    c = next(c for c in summary(found).cells if c.phase == "steady")
    assert (c.turn_part_ms, c.harness_share) == (None, None)
    assert [a for a in lead(found)["agent.tools"] if "turn parts" in a] == [
        f"agent.tools harness=home ranks=1 steady on {NFS} turn parts: not recorded"
    ]
