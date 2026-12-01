# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent_cost` pairs each shared `agent.session` steady cell with the
node-local cell of the same run, phase, profile, ranks per node, and agents
per rank. It uses the same node count first and falls back to one node. It states
the step p50 and p99 cost of the shared target at that density, and
`cost_answer` words it."""

from collections.abc import Collection, Sequence
from datetime import datetime, timedelta
from typing import Any, Literal

import pytest
from support.policy import UNMOVED, proved
from support.records import GIT_2_39, GIT_2_43, T0, make_phase, make_record, with_tools

from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind
from prism_bench.record import (
    ErrorInfo,
    ModuleIdentity,
    NodeMount,
    PhaseRecord,
    RunRecord,
    SemanticsCheck,
)
from prism_bench.scenarios import load_scenario
from prism_bench.summary import (
    AgentCostRow,
    Summary,
    build_summary,
    cost_answer,
    cost_flags,
)

SECOND = 10**9
CPU_64 = {
    "busy_pct": 1.0,
    "cpus": 64,
    "allowed_cpus": 64,
    "cpu_max": {"quota_us": None, "period_us": 100000},
    "cpu_max_ancestors": [],
    "cgroup": "0::/job",
    **UNMOVED,
}
"""The raw `cpu` doc of a rank with 64 CPUs that read every cgroup above it,
so its allocation is known, though no collector proved that it held."""
STABLE_64 = proved(CPU_64)
"""`CPU_64` with readings that prove its allocation held for the whole record."""
HELD = {
    "num_files": 1000,
    "total_bytes": 16 * 2**20,
    "files_per_dir": 1000,
    "start_method": "copy",
    "share": "private",
    "search": "pick",
    "search_files": 20,
    "edit_files": 2,
    "note_size": 256,
    "peer_reads": 0,
    "duration_s": 60.0,
    "think_ms": 0.0,
}
NFS = "nfs4:/mnt/shared"
XFS = "xfs:/tmp"
SHARED_P50 = {
    1: (18_900_000, 19_800_000, 21_700_000),
    128: (36_200_000, 37_400_000, 38_100_000),
}
SHARED_P99 = {
    1: (42_200_000, 81_400_000, 138_000_000),
    128: (48_600_000, 52_300_000, 56_400_000),
}
LOCAL_P50 = {
    1: (1_460_000, 1_520_000, 1_580_000),
    128: (5_370_000, 5_600_000, 5_820_000),
}
LOCAL_P99 = {
    1: (2_540_000, 2_790_000, 2_980_000),
    128: (169_000_000, 174_000_000, 180_000_000),
}

Raws = dict[str, list[dict[str, Any]]]
Sweep = list[tuple[RunRecord, Raws]]


def steady_phase(
    name: str,
    start: datetime,
    p50: int | None,
    p99: int,
    ops: int,
    hosts: Sequence[int] = (0,),
    skew_bound_ns: int = 0,
    stonewall_ns: int | None = None,
) -> PhaseRecord:
    """Return the steady phase `name` of `ops` steps per rank over 60 s with
    step p50 `p50` and p99 `p99`, rank i on node `hosts[i]`."""
    phase = make_phase(
        [(h, 60 * SECOND, 0, ops) for h in hosts],
        name=name,
        started_at=start,
        skew_bound_ns=skew_bound_ns,
        stonewall_ns=stonewall_ns,
    )
    latency = phase.latency.model_copy(update={"p50_ns": p50, "p99_ns": p99})
    return phase.model_copy(update={"latency": latency})


class Runs:
    """Records of `agent.session` steady phases, each one minute after the
    last, so every run id differs."""

    def __init__(self) -> None:
        self.minute = 0

    def start(self) -> datetime:
        """Return the start of the next record."""
        self.minute += 1
        return T0 + timedelta(minutes=self.minute - 1)

    def steady(
        self,
        fs_type: str,
        agents: int,
        p50: int | None,
        p99: int,
        ops: int,
        iterations: int,
        params: dict[str, Any] | None = None,
        cpu: dict[str, Any] = STABLE_64,
        status: Literal["ok", "failed", "skipped"] = "ok",
        skew_bound_ns: int = 0,
        busy: bool = False,
        kernel: str | None = None,
        capped: bool = False,
        hosts: Sequence[int] = (0,),
        stonewall_ns: int | None = None,
        parts: dict[str, float] | None = None,
    ) -> tuple[RunRecord, Raws]:
        """Return one record of a steady phase of `ops` steps per rank over 60 s
        with step p50 `p50` and p99 `p99` on `fs_type`, rank i on node
        `hosts[i]`, and the `workload` this build declares, and its raw steady
        docs, whose `agent_ops` splits each rank's steps evenly over `agents`,
        or gives the first agent `iterations` steps when `capped`, whose
        `step_part_ns` gives each step part of `parts` its ms per step, and
        whose `think_ns` has p50 0 at `think_ms` 0, as `agent.session` writes
        it."""
        start = self.start()
        phase = steady_phase(
            "steady", start, p50, p99, ops, hosts, skew_bound_ns, stonewall_ns
        )
        error = None
        if status == "failed":
            error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="read", rank=0)
        if status == "skipped":
            error = ErrorInfo(kind=ErrorKind.MISSING_DEPENDENCY, message="git", rank=0)
        r = make_record(
            phase,
            scenario="agent.session",
            params={
                **HELD,
                **(params or {}),
                "agents_per_rank": agents,
                "iterations": iterations,
            },
            started_at=start,
            fs_type=fs_type.partition(":")[0],
            path=fs_type.partition(":")[2],
            status=status,
            error=error,
        )
        update: dict[str, Any] = {
            "client_idle": not busy,
            "workload": load_scenario("agent.session").workload,
        }
        if kernel is not None:
            assert r.node_facts is not None
            facts = r.node_facts[0].model_copy(update={"kernel": kernel})
            update["node_facts"] = [facts]
        steps = [ops // agents] * agents
        if capped:
            steps[0] = iterations
        doc: dict[str, Any] = {"agent_ops": steps, "cpu": cpu}
        if not r.params["think_ms"]:
            doc["think_ns"] = {"p50": 0}
        if parts is not None:
            doc["step_part_ns"] = {
                name: {"ns": round(ms * 10**6 * ops)} for name, ms in parts.items()
            }
        return r.model_copy(update=update), {"steady": [doc] * len(hosts)}

    def shared(self, *levels: int, **kw: Any) -> Sweep:
        """Return 3 repeats per level of the shared side of the known answer,
        7000 iterations, 6000 steps per agent."""
        return [
            self.steady(
                NFS,
                n,
                SHARED_P50[n][i],
                SHARED_P99[n][i],
                6000 * n,
                7000,
                **kw,
            )
            for n in levels
            for i in range(3)
        ]

    def local(self, *levels: int, **kw: Any) -> Sweep:
        """Return 3 repeats per level of the node-local side of the known answer,
        60000 iterations, 25,600 steps at level 1 and 512,000 at 128, an
        efficiency of 0.156, so level 128 fails the slowdown rule."""
        ops = {1: 25_600, 128: 512_000}
        return [
            self.steady(
                XFS,
                n,
                LOCAL_P50[n][i],
                LOCAL_P99[n][i],
                ops[n],
                60000,
                **kw,
            )
            for n in levels
            for i in range(3)
        ]

    def episodes(
        self,
        fs_type: str,
        agents: int,
        steps: Sequence[tuple[int, int, int]],
        iterations: int,
        stonewalled: Collection[int] = (),
    ) -> tuple[RunRecord, Raws]:
        """Return one record of a 1-rank 1-node `agent.session` with one episode
        per entry of `steps`, the step p50, p99, and count of its steady phase,
        between a startup and a cleanup phase on `fs_type`, and its raw
        steady docs, whose `agent_ops` splits each phase's steps evenly over
        `agents` and whose `think_ns` has p50 0. The steady phase of each
        episode k in `stonewalled` ends at its 60 s stonewall."""
        start = self.start()
        edge = [(0, SECOND, 0, agents)]
        r = make_record(
            make_phase(edge, name="startup", started_at=start),
            *(
                steady_phase(
                    f"steady-{k}",
                    start,
                    p50,
                    p99,
                    ops,
                    stonewall_ns=60 * SECOND if k in stonewalled else None,
                )
                for k, (p50, p99, ops) in enumerate(steps)
            ),
            make_phase(edge, name="cleanup", started_at=start),
            scenario="agent.session",
            params={
                **HELD,
                "episodes": len(steps),
                "agents_per_rank": agents,
                "iterations": iterations,
            },
            started_at=start,
            fs_type=fs_type.partition(":")[0],
            path=fs_type.partition(":")[2],
        )
        return r, {
            f"steady-{k}": [
                {
                    "agent_ops": [ops // agents] * agents,
                    "cpu": STABLE_64,
                    "think_ns": {"p50": 0},
                }
            ]
            for k, (_, _, ops) in enumerate(steps)
        }


def summary(found: Sweep, runs: dict[str, str] | None = None) -> Summary:
    raws = {r.run_id: docs for r, docs in found}
    return build_summary([r for r, _ in found], raws=raws, runs=runs)


def cost(found: Sweep, runs: dict[str, str] | None = None) -> list[AgentCostRow]:
    return summary(found, runs).agent_cost


def cost_lines(found: Sweep) -> list[str]:
    """Return the answer lines of the difference from node-local for these
    records and their cells."""
    s = summary(found)
    return cost_answer(s.agent_cost, s.cells)


HOSTS_4 = (0, 0, 0, 0)
HOSTS_8 = (0, 0, 0, 0, 1, 1, 1, 1)


def density_control(
    local_hosts: Sequence[int] = HOSTS_4, local_agents: int = 2
) -> Sweep:
    """Return the records of shared cells at 4r·1n and 8r·2n and of a node-local
    control at `local_hosts` with `local_agents` agents per rank."""
    runs = Runs()
    found = []
    for fs, hosts, agents, medians in (
        (NFS, HOSTS_4, 2, (21_000_000, 21_500_000, 22_000_000)),
        (NFS, HOSTS_8, 2, (25_000_000, 26_000_000, 27_000_000)),
        (XFS, local_hosts, local_agents, (2_000_000, 2_100_000, 2_200_000)),
    ):
        for p50 in medians:
            r, raw = runs.steady(fs, agents, p50, 3 * p50, 12000, 70000, hosts=hosts)
            found.append((with_tools(r, *[(GIT_2_39,)] * r.ranks.num_nodes), raw))
    return found


def test_agent_cost_pairs_at_the_same_density() -> None:
    """The 8r·2n shared cell uses the 4r·1n control at equal density and
    reports the paired bounds and p99 cost, while 4r·1n keeps its exact pair."""
    s = summary(density_control())
    one, two = s.agent_cost
    assert two.state == "paired"
    assert two.local_cell == next(c.cell for c in s.cells if c.target_label == XFS)
    assert two.cost_p50_ns == 23_900_000
    assert two.cost_p50_low_ns == 22_800_000
    assert two.cost_p50_high_ns == 25_000_000
    assert two.cost_p99_ns == 71_700_000
    assert two.confounds == []
    assert two.reasons == []
    assert one.cost_p50_ns == 19_400_000


def test_cost_lines_name_the_one_node_control() -> None:
    """Both cost answer lines for 8r·2n name the control's placement, 4r·1n."""
    assert cost_lines(density_control())[2:] == [
        (
            "difference of nfs4:/mnt/shared from node-local control"
            " xfs:/tmp (xfs) on 4r·1n at the same agents per node, step p50:"
            " +23.9 ms at 2 agents_per_rank on 8 ranks and 2 nodes;"
            " 91.9% of the step at 2 (closed loop, think 0)"
        ),
        (
            "difference of nfs4:/mnt/shared from node-local control"
            " xfs:/tmp (xfs) on 4r·1n at the same agents per node, step p99:"
            " +71.7 ms at 2 agents_per_rank on 8 ranks and 2 nodes"
        ),
    ]


def test_evidence_agent_cost_table_names_the_control_placement() -> None:
    """The evidence table puts the control placement beside the shared one."""
    html = render_evidence(summary(density_control()))
    assert "<td>8r·2n · control 4r·1n</td>" in html


def _control_on_h9(found: Sweep, node_hosts: list[str]) -> Sweep:
    """Return the records in `found` with the node-local control moved to `h9`."""
    moved = []
    for r, raw in found:
        if r.target.fs_type == "xfs":
            ranks = r.ranks.model_copy(
                update={"nodes": ["h9"], "node_hosts": node_hosts}
            )
            r = r.model_copy(update={"ranks": ranks})
        moved.append((r, raw))
    return moved


@pytest.mark.parametrize(
    "node_hosts",
    [pytest.param(["h9"], id="node-hosts"), pytest.param([], id="nodes-only")],
)
def test_agent_cost_names_disjoint_hosts(node_hosts: list[str]) -> None:
    """Both pairs name their disjoint hosts with either host field.
    The pairs have empty confounds and cost flags."""
    original = density_control()
    one, two = cost(_control_on_h9(original, node_hosts))
    assert one.caveats == [
        "no host shared with the node-local control (shared h0, node-local h9)"
    ]
    assert two.caveats == [
        "no host shared with the node-local control (shared 2 hosts, node-local h9)"
    ]
    baseline = [r.confounds for r in cost(original)]
    assert [one.confounds, two.confounds] == baseline == [[], []]
    assert [cost_flags(one), cost_flags(two)] == [[], []]


def test_a_shared_host_gives_no_host_caveat() -> None:
    """Both pairs have empty caveats when they share a host with the control."""
    original = density_control()
    assert [r.caveats for r in cost(original)] == [[], []]


@pytest.mark.parametrize(
    "fs_type", [pytest.param("nfs4", id="shared"), pytest.param("xfs", id="node-local")]
)
def test_a_side_without_hosts_gives_no_host_caveat(fs_type: str) -> None:
    """A side whose records name no host gives no host caveat."""
    found = []
    for r, raw in density_control():
        if r.target.fs_type == fs_type:
            ranks = r.ranks.model_copy(update={"nodes": [], "node_hosts": []})
            r = r.model_copy(update={"ranks": ranks})
        found.append((r, raw))
    assert [r.caveats for r in cost(found)] == [[], []]


def test_host_caveat_follows_the_busy_client_caveats() -> None:
    """The host caveat follows the busy-client caveats."""
    found = density_control()
    busy = []
    for r, raw in _control_on_h9(found, ["h9"]):
        if r.target.fs_type == "xfs":
            r = r.model_copy(update={"client_idle": False})
        busy.append((r, raw))
    assert [r.caveats for r in cost(busy)] == [
        [
            "node-local: busy client in 3 of 3 repeats",
            "no host shared with the node-local control (shared h0, node-local h9)",
        ],
        [
            "node-local: busy client in 3 of 3 repeats",
            (
                "no host shared with the node-local control "
                "(shared 2 hosts, node-local h9)"
            ),
        ],
    ]


def test_host_caveat_counts_over_a_thousand_hosts() -> None:
    """The caveat counts 1,200 shared hosts with a comma."""
    runs = Runs()
    found = [
        runs.steady(
            NFS, 2, 21_000_000, 30_000_000, 32, 70_000, cpu=STABLE_64, hosts=range(1200)
        )
    ]
    for _ in range(3):
        r, raw = runs.steady(XFS, 2, 2_000_000, 3_000_000, 32, 70_000, cpu=STABLE_64)
        ranks = r.ranks.model_copy(update={"nodes": ["h1200"], "node_hosts": ["h1200"]})
        found.append((r.model_copy(update={"ranks": ranks}), raw))
    (row,) = cost(found)
    assert row.caveats == [
        (
            "no host shared with the node-local control "
            "(shared 1,200 hosts, node-local h1200)"
        )
    ]


def test_evidence_table_lists_caveats_after_confounds() -> None:
    """The evidence table shows the host caveat alone or after a kernel confound."""
    s = summary(_control_on_h9(density_control(), ["h9"]))
    one, two = s.agent_cost
    assert (
        "<td>no host shared with the node-local control (shared h0, node-local h9)"
        "</td></tr>"
    ) in render_evidence(s)
    one = one.model_copy(
        update={"confounds": ["agent client differs: node_facts.kernel"]}
    )
    s = s.model_copy(update={"agent_cost": [one, two]})
    assert (
        "<td>agent client differs: node_facts.kernel, "
        "no host shared with the node-local control (shared h0, node-local h9)"
        "</td></tr>"
    ) in render_evidence(s)


@pytest.mark.parametrize(
    ("hosts", "agents"), [((0,) * 8, 2), (HOSTS_4, 4)], ids=["ranks", "agents"]
)
def test_fallback_requires_the_same_density(
    hosts: tuple[int, ...], agents: int
) -> None:
    """A change in either ranks per node or agents per rank leaves both
    shared cells unpaired."""
    rows = cost(density_control(hosts, agents))
    assert [(r.state, r.reasons) for r in rows] == [
        ("unpaired", ["no node-local cell at this level"]),
        ("unpaired", ["no node-local cell at this level"]),
    ]


def test_same_placement_control_takes_precedence() -> None:
    """A control at 8r·2n supplies the cost when 4r·1n also matches the
    density, and the answer line keeps its same-placement wording."""
    found = density_control()
    runs = Runs()
    runs.minute = len(found)
    found += [
        runs.steady(XFS, 2, 5_000_000, 15_000_000, 12000, 70000, hosts=HOSTS_8)
        for _ in range(3)
    ]
    s = summary(found)
    _, two = s.agent_cost
    (local,) = [c for c in s.cells if c.target_label == XFS and c.num_nodes == 2]
    assert (two.local_cell, two.cost_p50_ns) == (local.cell, 21_000_000)
    assert cost_answer(s.agent_cost, s.cells)[3] == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p99: +63.0 ms at 2 agents_per_rank"
        " on 8 ranks and 2 nodes"
    )


def test_fallback_takes_precedence_over_failed_records() -> None:
    """An eligible one-node control supplies the cost when the node-local
    records at the shared placement all failed with a context conflict."""
    found = density_control()
    error = ErrorInfo(kind=ErrorKind.CONTEXT_CONFLICT, message="node-local", rank=0)
    found += [
        (
            r.model_copy(
                update={
                    "run_id": f"{r.run_id[:-8]}00000001",
                    "status": "failed",
                    "error": error,
                    "phases": [],
                }
            ),
            {},
        )
        for r, _ in density_control(HOSTS_8)[6:]
    ]
    _, two = cost(found)
    assert (two.state, two.cost_p50_ns, two.reasons) == ("paired", 23_900_000, [])


STABLE_32 = {**STABLE_64, "cpus": 32, "allowed_cpus": 32}


@pytest.mark.parametrize(
    ("index", "rank", "cpu", "reason"),
    [
        pytest.param(
            3,
            7,
            STABLE_32,
            "effective_cpus differs on 1 of 2 nodes (64/64/64/32 vs 64/64/64/64)",
            id="one-shared-node",
        ),
        pytest.param(
            6,
            3,
            STABLE_32,
            "effective_cpus differs by node: node-local"
            " 64/64/64/32 (1 of 3) + 64/64/64/64 (2 of 3)",
            id="varying-control",
        ),
        pytest.param(3, 7, None, "effective_cpus unknown", id="unknown-allocation"),
    ],
)
def test_fallback_cpu_confounds_name_the_node(
    index: int, rank: int, cpu: dict[str, Any] | None, reason: str
) -> None:
    """Across placements the CPU confound names a shared node whose CPUs
    differ from the control's, the control's allocations with their counts
    when its repeats vary, or an unknown allocation."""
    found = density_control()
    _, raw = found[index]
    doc = dict(raw["steady"][rank])
    if cpu is None:
        del doc["cpu"]
    else:
        doc["cpu"] = cpu
    raw["steady"][rank] = doc
    assert cost(found)[1].confounds == [reason]


def _density_control_with_varying_node() -> Sweep:
    """Return the density records with two differing CPU tuples on shared node 1."""
    found = density_control()
    for index, rank in ((3, 7), (4, 6)):
        _, raw = found[index]
        raw["steady"][rank] = {**raw["steady"][rank], "cpu": STABLE_32}
    return found


def test_fallback_cpu_confounds_count_a_node_once() -> None:
    """A node counts once and is named by both differing tuples joined by `or`."""
    found = _density_control_with_varying_node()
    assert cost(found)[1].confounds == [
        (
            "effective_cpus differs on 1 of 2 nodes "
            "(64/64/32/64 or 64/64/64/32 vs 64/64/64/64)"
        )
    ]


def test_fallback_cpu_confounds_count_nodes_by_name() -> None:
    """The tuple names are counted over the differing nodes."""
    found = _density_control_with_varying_node()
    _, raw = found[5]
    raw["steady"][0] = {**raw["steady"][0], "cpu": STABLE_32}
    assert cost(found)[1].confounds == [
        (
            "effective_cpus differs on 2 of 2 nodes "
            "(32/64/64/64 (1 of 2) + 64/64/32/64 or 64/64/64/32 (1 of 2) "
            "vs 64/64/64/64)"
        )
    ]


def test_same_placement_cpu_confounds_keep_the_whole_record() -> None:
    """Exact pairs compare CPU allocations without regard to rank order.
    The pair across placements still checks the allocation on each node."""
    found = density_control()
    for index, rank in ((0, 0), (1, 0), (2, 0), (6, 3), (7, 3), (8, 3)):
        _, raw = found[index]
        raw["steady"][rank] = {**raw["steady"][rank], "cpu": STABLE_32}
    one, two = cost(found)
    assert one.confounds == []
    assert two.confounds == [
        "effective_cpus differs on 2 of 2 nodes (64/64/64/64 vs 64/64/64/32)"
    ]


def test_fallback_cpu_confounds_count_shared_nodes() -> None:
    """Three repeats on 1,200 shared nodes with the same differing allocation
    give one count of those nodes and one tuple for each side."""
    runs = Runs()
    found = []
    for fs, hosts, p50, p99, cpu in (
        (NFS, range(1200), 21_000_000, 30_000_000, STABLE_64),
        (XFS, range(1), 2_000_000, 3_000_000, STABLE_32),
    ):
        for _ in range(3):
            r, raw = runs.steady(fs, 2, p50, p99, 32, 70_000, cpu=cpu, hosts=hosts)
            found.append((with_tools(r, *[(GIT_2_39,)] * len(hosts)), raw))
    (row,) = cost(found)
    assert row.confounds == [
        "effective_cpus differs on 1,200 of 1,200 nodes (64 vs 32)"
    ]


def test_cost_known_answer_nfs_sweep() -> None:
    """Each level pairs the shared cell with the node-local cell of its agents
    per rank, though `iterations` differs, and gives exact differences of the
    medians and the widest differences the repeats allow."""
    runs = Runs()
    rows = cost(runs.shared(1, 128) + runs.local(1, 128))
    assert [(r.agents_per_rank, r.state, r.reasons, r.confounds) for r in rows] == [
        (1, "paired", [], []),
        (128, "paired", [], []),
    ]
    one, top = rows
    assert (one.shared_label, one.local_label, one.local_fs_type) == (NFS, XFS, "xfs")
    assert [one.cost_p50_ns, one.cost_p50_low_ns, one.cost_p50_high_ns] == [
        18_280_000,
        17_320_000,
        20_240_000,
    ]
    assert [one.cost_p99_ns, one.cost_p99_low_ns, one.cost_p99_high_ns] == [
        78_610_000,
        39_220_000,
        135_460_000,
    ]
    assert (one.cost_share, one.share_reason) == (18_280_000 / 19_800_000, None)
    assert (one.think, one.think_p50_ns) == ("think 0", None)
    assert (one.local_p99_ratio, one.local_verdict) == (1.0, "pass")
    assert [top.cost_p50_ns, top.cost_p50_low_ns, top.cost_p50_high_ns] == [
        31_800_000,
        30_380_000,
        32_730_000,
    ]
    assert [top.cost_p99_ns, top.cost_p99_low_ns, top.cost_p99_high_ns] == [
        -121_700_000,
        -131_400_000,
        -112_600_000,
    ]
    assert (top.local_p99_ratio, top.local_verdict) == (174_000_000 / 2_790_000, "fail")


def test_cost_answer_lines() -> None:
    """The p50 line gives each level's cost, its share of the step at the
    first and last level, and the level from which the node-local control
    fails the slowdown rule. The p99 line names the levels where the
    control's p99 grew past twice its level 1 p99."""
    runs = Runs()
    p50, p99 = cost_lines(runs.shared(1, 128) + runs.local(1, 128))
    assert p50 == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p50: +18.3 ms at 1, +31.8 ms at 128"
        " agents/node; 92.3% of the step at 1, 85% at 128 (closed loop, think 0);"
        " node-local control xfs:/tmp fails the slowdown rule from 128"
        " agents/node, so the difference may be smaller than against a control"
        " that kept pace there"
    )
    assert p99 == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p99: +78.6 ms at 1, -122 ms at 128"
        " agents/node; node-local control xfs:/tmp p99 grew past 2x its level 1"
        " p99 from 128 agents/node (62.4x at 128)"
    )


BROKE = SemanticsCheck(
    property="close_to_open", promised=True, checked=1, violations=1, example=None
)


@pytest.mark.parametrize(
    ("slow", "clause"),
    [
        pytest.param(False, "", id="defect"),
        pytest.param(
            True,
            "; node-local control xfs:/tmp fails the slowdown rule from 128"
            " agents/node, so the difference may be smaller than against a control"
            " that kept pace there",
            id="defect-and-slow",
        ),
    ],
)
def test_cost_line_leaves_out_a_control_that_failed_only_on_a_defect(
    slow: bool, clause: str
) -> None:
    """The node-local control ran 600 steps per agent at the known answer's
    level 1 p50 and p99, and at 128 agents/node broke a promised check in each
    repeat. When it kept 600 steps per agent there at 2.0 ms p50 and 2.3 ms
    p99, it failed only on the defect, which slows nothing, so the p50 line
    names no slowed control. At a tenth of those steps and the known answer's
    p50 and p99, it also fails the efficiency and p99 tests, so the line keeps
    the clause. Either way the control kept a defect at 128, so the pair there
    is hollow: the line flags its cost, states no share there, and says why
    last."""
    runs = Runs()
    found = runs.shared(1, 128)
    found += [
        runs.steady(XFS, 1, LOCAL_P50[1][i], LOCAL_P99[1][i], 600, 60000)
        for i in range(3)
    ]
    top = [
        runs.steady(XFS, 128, LOCAL_P50[128][i], LOCAL_P99[128][i], 7680, 60000)
        if slow
        else runs.steady(XFS, 128, 2_000_000, 2_300_000, 600 * 128, 60000)
        for i in range(3)
    ]
    found += [(r.model_copy(update={"semantics": [BROKE]}), d) for r, d in top]
    p50, _ = cost_lines(found)
    at_128 = "+31.8 ms" if slow else "+35.4 ms"
    assert p50 == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        f" at the same agents per node, step p50: +18.3 ms at 1, {at_128} (hollow)"
        " at 128 agents/node; 92.3% of the step at 1 (closed loop, think 0)"
        f"{clause}; hollow at 128: node-local: close_to_open broken"
    )


@pytest.mark.parametrize(
    ("capped", "reasons"),
    [
        pytest.param(False, ["shared: verify mismatch"], id="defect"),
        pytest.param(
            True,
            ["shared: verify mismatch", "shared: 2 of 4 repeats count"],
            id="defect-and-hollow-level",
        ),
    ],
)
def test_pair_whose_shared_cell_kept_a_defect_is_hollow(
    capped: bool, reasons: list[str]
) -> None:
    """Beside its 3 `ok` repeats at 128 agents/node, the shared cell has
    another attempt that read back wrong. The pair there is hollow, its
    reasons naming the shared side's defect first. When an agent of one `ok`
    repeat also ran out of iterations, that repeat does not count, nor does
    the failed one, so the shared level is hollow too and its words follow
    the defect. The p50 line keeps the cost, flags it, states no share there,
    and says why, and the capacity surface's level 128 holds no cost."""
    runs = Runs()
    found = runs.shared(1)
    found += [
        runs.steady(
            NFS,
            128,
            SHARED_P50[128][i],
            SHARED_P99[128][i],
            6000 * 128,
            7000,
            capped=capped and i == 0,
        )
        for i in range(3)
    ]
    failed, docs = runs.steady(NFS, 128, None, 1, 6000 * 128, 7000, status="failed")
    wrong = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="read back wrong", rank=0)
    found.append((failed.model_copy(update={"error": wrong, "phases": []}), docs))
    s = summary(found + runs.local(1, 128))
    rows = s.agent_cost
    assert [(r.agents_per_rank, r.state, r.reasons) for r in rows] == [
        (1, "paired", []),
        (128, "hollow", reasons),
    ]
    [shared_sweep] = [c for c in s.capacity_surface if c.target_label == NFS]
    assert [lvl.cost_p50_ns for lvl in shared_sweep.levels] == [18_280_000, None]
    p50, _ = cost_answer(rows, s.cells)
    assert p50 == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p50: +18.3 ms at 1, +31.8 ms (hollow)"
        " at 128 agents/node; 92.3% of the step at 1 (closed loop, think 0);"
        " node-local control xfs:/tmp fails the slowdown rule from 128"
        " agents/node, so the difference may be smaller than against a control"
        " that kept pace there;"
        f" hollow at 128: {'; '.join(reasons)}"
    )


def test_pair_ignores_iterations_only() -> None:
    """`iterations` may differ between the two sides, and any other param
    may not."""
    runs = Runs()
    rows = cost(runs.shared(1) + runs.local(1, params={"edit_files": 3}))
    assert [(r.state, r.reasons) for r in rows] == [
        ("unpaired", ["no node-local cell in this run"])
    ]


def test_pair_needs_same_ranks_and_nodes() -> None:
    """A node-local cell at another placement with a different number of ranks
    per node is no partner."""
    for shared_hosts, local_hosts in (((0, 0), (0,)), ((0, 1), (0, 0))):
        runs = Runs()
        found = runs.shared(1, hosts=shared_hosts) + runs.local(1, hosts=local_hosts)
        assert [(r.state, r.reasons) for r in cost(found)] == [
            ("unpaired", ["no node-local cell at this level"])
        ]


def test_part_costs() -> None:
    """Each step part that both cells time costs the shared median minus the
    node-local median, and a part that only one side times gives none."""
    runs = Runs()
    shared = runs.shared(1, parts={"search": 15.0, "edit": 3.0})
    rows = cost(shared + runs.local(1, parts={"search": 2.0}))
    assert [r.part_cost_ms for r in rows] == [{"search": 13.0}]


def test_pair_stays_within_run() -> None:
    """A shared cell never pairs with a node-local cell of another run."""
    runs = Runs()
    shared, local = runs.shared(1), runs.local(1)
    names = {r.run_id: "A" for r, _ in shared} | {r.run_id: "B" for r, _ in local}
    rows = cost(shared + local, names)
    assert [(r.run_name, r.state, r.reasons) for r in rows] == [
        ("A", "unpaired", ["no node-local cell in this run"])
    ]


def test_unpaired_reasons() -> None:
    """A shared level without a node-local cell of its agents per rank names
    the node-local records of that level that failed or were skipped, with
    their error kinds, else whether the run has a node-local cell of the
    sweep at all, and its answer line names the levels and says how to get
    the pair."""
    runs = Runs()
    shared = [
        runs.steady(NFS, n, 21 * 10**6, 40 * 10**6, 6000 * n, 7000)
        for n in (1, 4)
        for _ in range(3)
    ]
    local = runs.local(1)
    failed = runs.steady(XFS, 4, 3 * 10**6, 4 * 10**6, 9000, 60000, status="failed")
    s = summary(shared + local)
    rows = s.agent_cost
    assert [(r.agents_per_rank, r.state, r.reasons) for r in rows] == [
        (1, "paired", []),
        (4, "unpaired", ["no node-local cell at this level"]),
    ]
    unpaired = (
        "difference of nfs4:/mnt/shared from node-local at 4 agents/node:"
        " no node-local cell at"
        " this level; run the same job on node-local disk on 1 node at 1 rank per"
        " node and 4 agents_per_rank, as examples/plans/agents-per-node.yaml does"
    )
    assert cost_answer(rows, s.cells)[2:] == [unpaired]
    rows = cost([*shared, *local, failed])
    assert rows[1].reasons == ["node-local records failed at this level (io_error)"]
    skipped = runs.steady(XFS, 4, None, 0, 0, 60000, status="skipped")
    rows = cost([*shared, *local, failed, skipped])
    both = "failed and skipped at this level (io_error, missing_dependency)"
    assert rows[1].reasons == [f"node-local records {both}"]
    failed = runs.steady(NFS, 4, 21 * 10**6, 40 * 10**6, 24000, 7000, status="failed")
    rows = cost([*shared, *local, failed])
    assert rows[1].reasons == ["no node-local cell at this level"]
    assert [r.reasons for r in cost(shared)] == [["no node-local cell in this run"]] * 2


def test_unpaired_reasons_give_one_line_each() -> None:
    """The unpaired levels of one sweep give one line per reason, each naming
    its levels."""
    runs = Runs()
    shared = [
        runs.steady(NFS, n, 21 * 10**6, 40 * 10**6, 6000 * n, 7000)
        for n in (1, 4, 8)
        for _ in range(3)
    ]
    failed = runs.steady(XFS, 4, 3 * 10**6, 4 * 10**6, 9000, 60000, status="failed")
    lines = cost_lines([*shared, *runs.local(1), failed])
    assert lines[2:] == [
        (
            "difference of nfs4:/mnt/shared from node-local at 4 agents/node:"
            " node-local records"
            " failed at this level (io_error); run the same job on node-local disk"
            " on 1 node at 1 rank per node and 4 agents_per_rank, as"
            " examples/plans/agents-per-node.yaml does"
        ),
        (
            "difference of nfs4:/mnt/shared from node-local at 8 agents/node:"
            " no node-local cell"
            " at this level; run the same job on node-local disk on 1 node at"
            " 1 rank per node and 8 agents_per_rank, as"
            " examples/plans/agents-per-node.yaml does"
        ),
    ]


@pytest.mark.parametrize(
    ("nodes_at", "ranks_per_node", "agents", "repeats", "expected"),
    [
        pytest.param(
            (600,),
            4,
            (4,),
            1,
            [
                (
                    "difference of nfs4:/mnt/shared from node-local at"
                    " 4 agents_per_rank on 2400"
                    " ranks and 600 nodes: no node-local cell at this level; run"
                    " the same job on node-local disk on 1 node at 4 ranks per node"
                    " and 4 agents_per_rank, as examples/plans/agents-per-node.yaml"
                    " does"
                )
            ],
            id="2400-ranks-on-600-nodes",
        ),
        pytest.param(
            (1, 2, 4),
            1,
            (16,),
            3,
            [
                (
                    "difference of nfs4:/mnt/shared from node-local at"
                    " 1, 2, 4 nodes at 16"
                    " agents/node: no node-local cell at this level; run the same"
                    " job on node-local disk on 1 node at 1 rank per node and 16"
                    " agents_per_rank, as examples/plans/agents-per-node.yaml does"
                )
            ],
            id="nodes-sweep",
        ),
        pytest.param(
            (2,),
            4,
            (2, 4),
            3,
            [
                (
                    "difference of nfs4:/mnt/shared from node-local at"
                    " 2, 4 agents_per_rank"
                    " on 8 ranks and 2 nodes: no node-local cell at this level;"
                    " run the same job on node-local disk on 1 node at 4 ranks"
                    " per node and 2, 4 agents_per_rank, as"
                    " examples/plans/agents-per-node.yaml does"
                )
            ],
            id="two-agents-levels",
        ),
    ],
)
def test_unpaired_advice_asks_for_one_node(
    nodes_at: tuple[int, ...],
    ranks_per_node: int,
    agents: tuple[int, ...],
    repeats: int,
    expected: list[str],
) -> None:
    """A shared cell on 600 nodes or a sweep of nodes or agents gets one line
    when the only control runs 1 agent per rank. The line asks for the same job
    on node-local disk on 1 node at the shared cells' ranks per node and agents
    per rank."""
    runs = Runs()
    found = [
        runs.steady(
            NFS,
            agents_per_rank,
            21_000_000,
            40_000_000,
            32,
            70_000,
            hosts=tuple(r // ranks_per_node for r in range(n * ranks_per_node)),
        )
        for n in nodes_at
        for agents_per_rank in agents
        for _ in range(repeats)
    ]
    found += [
        runs.steady(
            XFS,
            1,
            2_000_000,
            4_000_000,
            32,
            70_000,
            hosts=(0,) * ranks_per_node,
        )
        for _ in range(3)
    ]
    assert cost_lines(found) == expected
    assert [(r.state, r.reasons) for r in cost(found)] == [
        ("unpaired", ["no node-local cell at this level"])
    ] * (len(nodes_at) * len(agents))


def test_two_node_local_partners() -> None:
    """A shared cell pairs with each node-local cell of its key, in order of
    the node-local target, though `cells` puts xfs first by its lower
    `iterations`."""
    runs = Runs()
    tmpfs = [
        runs.steady("tmpfs:/dev/shm", 1, 10**6, 2 * 10**6, 25_600, 90000)
        for _ in range(3)
    ]
    rows = cost(runs.shared(1) + runs.local(1) + tmpfs)
    assert [(r.local_label, r.cost_p50_ns) for r in rows] == [
        ("tmpfs:/dev/shm", 19_800_000 - 10**6),
        ("xfs:/tmp", 19_800_000 - 1_520_000),
    ]


def test_other_raw_scenarios_give_no_row() -> None:
    """A `coord.visibility` cell on a shared target, whose raw files the
    summary reads too, is no agent cell and gives no row."""
    measured = make_phase([(n, SECOND, 0, 1) for n in (0, 1)], name="visibility")
    r = make_record(
        measured,
        scenario="coord.visibility",
        fs_type="nfs4",
        path="/mnt/shared",
    )
    raws = {r.run_id: {"visibility": [None, None]}}
    assert build_summary([r], raws=raws).agent_cost == []


def test_hollow_states() -> None:
    """A side that is no sweep level is hollow with fewer than 3 repeats or
    an agent at the iteration cap, and a side that is a sweep level is hollow
    when its level is, in the level's words. A side whose repeat has no step
    p50 is hollow too. A hollow row keeps the numbers it has."""
    runs = Runs()
    two = runs.shared(1) + runs.local(1)[:2]
    s = summary(two)
    (row,) = s.agent_cost
    assert (row.state, row.reasons) == ("hollow", ["node-local: 2 repeats"])
    assert row.cost_p50_ns == 19_800_000 - 1_460_000
    assert cost_answer([row], s.cells)[0].endswith(
        "; hollow at 1: node-local: 2 repeats"
    )
    s = summary(runs.shared(1)[:2] + runs.local(1)[:1])
    (row,) = s.agent_cost
    assert cost_answer([row], s.cells)[0].endswith(
        "; hollow at 1: shared: 2 repeats; node-local: 1 repeat"
    )
    local = runs.local(1, 128)
    degraded = runs.steady(
        XFS, 1, LOCAL_P50[1][0], LOCAL_P99[1][0], 25_600, 60000, skew_bound_ns=SECOND
    )
    s = summary(runs.shared(1, 128) + [degraded, *local[1:]])
    rows = s.agent_cost
    assert [r.reasons for r in rows] == [
        ["node-local: 2 of 3 repeats count, 1 degraded timing"],
        ["node-local: no reference"],
    ]
    assert cost_answer(rows, s.cells)[0].endswith(
        "; hollow at 1: node-local: 2 of 3 repeats count, 1 degraded timing"
        "; hollow at 128: node-local: no reference"
    )
    capped = runs.steady(
        XFS, 1, LOCAL_P50[1][0], LOCAL_P99[1][0], 25_600, 60000, capped=True
    )
    (row,) = cost(runs.shared(1) + [capped, *runs.local(1)[1:]])
    assert (row.state, row.reasons) == (
        "hollow",
        ["node-local: agent at iteration cap"],
    )
    one_step = runs.steady(NFS, 1, None, SHARED_P99[1][0], 6000, 7000)
    s = summary([one_step, *runs.shared(1)[1:], *runs.local(1)])
    (row,) = s.agent_cost
    assert (row.state, row.reasons, row.cost_p50_ns) == (
        "hollow",
        ["shared: no p50"],
        None,
    )
    assert cost_answer([row], s.cells)[0] == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p50: n/a; hollow at 1: shared: no p50"
    )


def test_hollow_without_a_sweep() -> None:
    """A side that is no sweep level, here a lone level, is hollow when a
    repeat has degraded timing or a rank that ran out of work before the
    stonewall ended the phase."""
    runs = Runs()
    degraded = runs.steady(
        XFS, 1, LOCAL_P50[1][0], LOCAL_P99[1][0], 25_600, 60000, skew_bound_ns=SECOND
    )
    (row,) = cost(runs.shared(1) + [degraded, *runs.local(1)[1:]])
    assert (row.state, row.reasons) == ("hollow", ["node-local: degraded timing"])
    timed = {"hosts": (0, 1), "stonewall_ns": 60 * SECOND}
    (r, docs), *shared = runs.shared(1, **timed)
    phase = r.phases[0].model_copy(update={"exhausted_ranks": 1})
    exhausted = r.model_copy(update={"phases": [phase]})
    (row,) = cost([(exhausted, docs), *shared, *runs.local(1, **timed)])
    assert (row.state, row.reasons) == ("hollow", ["shared: work exhausted"])


def unsent(found: Sweep, i: int) -> Sweep:
    """Return `found` with its record `i` written before every rank's findings
    reached rank 0."""
    r, docs = found[i]
    return [*found[:i], (r.model_copy(update={"findings_complete": False}), docs)] + (
        found[i + 1 :]
    )


def test_an_unsettled_side_gives_no_cost() -> None:
    """A shared record that lacks findings of its run leaves its cell unsettled,
    so its pair gives no cost: at 128 agents per node of a sweep its level is
    hollow, since no repeat of the cell counts, and level 1 keeps its cost, and
    on a lone level the side gives `unsettled record`."""
    runs = Runs()
    rows = cost(unsent(runs.shared(1, 128), 3) + runs.local(1, 128))
    assert [(r.agents_per_rank, r.state, r.reasons) for r in rows] == [
        (1, "paired", []),
        (128, "hollow", ["shared: 0 of 3 repeats count, 3 unsettled"]),
    ]
    (row,) = cost(unsent(runs.shared(1), 0) + runs.local(1))
    assert (row.state, row.reasons) == ("hollow", ["shared: unsettled record"])


def test_unproved_allocation_confounds_the_pair() -> None:
    """A side whose sweep level is confounded, here because no collector
    proved that its CPU allocation held, confounds the pair in that level's
    words, so the p50 line never states a cost as if both sides were
    proved."""
    runs = Runs()
    s = summary(runs.shared(1, 128) + runs.local(1, 128, cpu=CPU_64))
    assert [
        (a.target_label, [v.confound for v in a.levels]) for a in s.agent_scaling
    ] == [
        (NFS, [None, None]),
        (XFS, ["allocation stability unproved"] * 2),
    ]
    assert [(r.state, r.confounds) for r in s.agent_cost] == [
        ("paired", ["node-local: allocation stability unproved"])
    ] * 2
    assert cost_answer(s.agent_cost, s.cells)[0].endswith(
        "; confounded at every level: node-local: allocation stability unproved"
    )
    rows = cost(runs.shared(1, 128, cpu=CPU_64) + runs.local(1, 128))
    assert [r.confounds for r in rows] == [
        ["shared: allocation stability unproved"]
    ] * 2


def test_busy_client_is_a_caveat() -> None:
    """A repeat on a busy client still counts, so it names the side's busy
    repeats and leaves the pair and its numbers as they were."""
    runs = Runs()
    shared = runs.shared(1)
    busy = runs.steady(
        NFS, 1, SHARED_P50[1][0], SHARED_P99[1][0], 6000, 7000, busy=True
    )
    s = summary([busy, *shared[1:], *runs.local(1)])
    (row,) = s.agent_cost
    assert (row.state, row.reasons, row.cost_p50_ns) == ("paired", [], 18_280_000)
    assert row.caveats == ["shared: busy client in 1 of 3 repeats"]
    assert cost_answer([row], s.cells)[0].endswith(
        "; shared: busy client in 1 of 3 repeats at 1"
    )


def test_pair_confounds() -> None:
    """Clients whose CPU model, CPU count, or kernel differ, CPU allocations
    that differ, and an allocation that is unknown confound a pair, as they do
    an A/B of `comparisons`, and leave its state as it was. An unknown
    allocation that a side's sweep level already names is stated once, and
    the confounds of the same levels share one clause."""
    runs = Runs()
    rows = cost(runs.shared(1) + runs.local(1, kernel="6.0.1-test"))
    assert [(r.state, r.confounds) for r in rows] == [
        ("paired", ["agent client differs: node_facts.kernel"])
    ]
    cpu_112 = proved({**CPU_64, "cpus": 112, "allowed_cpus": 112})
    s = summary(runs.shared(1, 128) + runs.local(1, 128, cpu=cpu_112))
    rows = s.agent_cost
    assert [r.confounds for r in rows] == [["effective_cpus differs: 64 vs 112"]] * 2
    assert cost_answer(rows, s.cells)[0].endswith(
        "; confounded at every level: effective_cpus differs: 64 vs 112"
    )
    own = {k: v for k, v in CPU_64.items() if k != "cpu_max_ancestors"}
    rows = cost(runs.shared(1, cpu=own) + runs.local(1, cpu=own))
    assert [r.confounds for r in rows] == [["effective_cpus unknown"]]
    s = summary(runs.shared(1, 128, cpu=own) + runs.local(1, 128, cpu=own))
    rows = s.agent_cost
    unproved = "allocation unproved: effective_cpus own cgroup only"
    assert [r.confounds for r in rows] == [
        [f"node-local: {unproved}", f"shared: {unproved}"]
    ] * 2
    assert cost_answer(rows, s.cells)[0] == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p50: +18.3 ms (confounded) at 1,"
        " +31.8 ms (confounded) at 128 agents/node; node-local control xfs:/tmp"
        " fails the slowdown rule from 128 agents/node, so the difference may"
        " be smaller than against a control that kept pace there;"
        " confounded at every level:"
        f" node-local: {unproved}; shared: {unproved}"
    )
    timed = runs.shared(1, stonewall_ns=60 * SECOND)
    rows = cost(timed + runs.local(1))
    assert [(r.state, r.confounds) for r in rows] == [
        ("paired", ["stop differs: duration vs fixed work"])
    ]


def test_pair_names_a_toolchain_difference() -> None:
    """The shared repeats ran git 2.43 and the node-local ones git 2.39, so the
    two sides ran other tool binaries. The pair's confounds name them, as an
    A/B of `comparisons` does. Its lines flag the cost as confounded, the p50
    line states no share of the step and names the confound, and the capacity
    surface's level holds no cost."""
    runs = Runs()
    shared = [(with_tools(r, [GIT_2_43]), d) for r, d in runs.shared(1, 128)]
    local = [(with_tools(r, [GIT_2_39]), d) for r, d in runs.local(1, 128)]
    s = summary(shared + local)
    differs = "tools_digest differs: 5e6d2d8042d22b50 vs 8a6d22231f153cfc"
    assert [(r.state, r.confounds) for r in s.agent_cost] == [("paired", [differs])] * 2
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step"
    )
    assert cost_answer(s.agent_cost, s.cells) == [
        (
            f"{head} p50: +18.3 ms (confounded) at 1, +31.8 ms (confounded) at 128"
            " agents/node; node-local control xfs:/tmp fails the slowdown rule from"
            " 128 agents/node, so the difference may be smaller than against a"
            f" control that kept pace there; confounded at every level: {differs}"
        ),
        (
            f"{head} p99: +78.6 ms (confounded) at 1, -122 ms (confounded) at 128"
            " agents/node; node-local control xfs:/tmp p99 grew past 2x its level 1"
            " p99 from 128 agents/node (62.4x at 128)"
        ),
    ]
    [shared_sweep] = [c for c in s.capacity_surface if c.target_label == NFS]
    assert [
        (lvl.cost_p50_ns, lvl.cost_p99_ns, lvl.cost_share)
        for lvl in shared_sweep.levels
    ] == [(None, None, None)] * 2


def test_lines_flag_a_hollow_and_confounded_cost() -> None:
    """The node-local control ran one repeat, on git 2.39, beside the shared
    cell's 3 on git 2.43, so the pair is hollow and confounded. Each line gives
    both flags after the cost, and the p50 line states no share of the step
    and names both reasons."""
    runs = Runs()
    shared = [(with_tools(r, [GIT_2_43]), d) for r, d in runs.shared(1)]
    local = [(with_tools(r, [GIT_2_39]), d) for r, d in runs.local(1)[:1]]
    s = summary(shared + local)
    rows = s.agent_cost
    differs = "tools_digest differs: 5e6d2d8042d22b50 vs 8a6d22231f153cfc"
    assert [(r.state, r.reasons, r.confounds) for r in rows] == [
        ("hollow", ["node-local: 1 repeat"], [differs])
    ]
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step"
    )
    assert cost_answer(rows, s.cells) == [
        (
            f"{head} p50: +18.3 ms (hollow and confounded) at 1 agents/node; hollow"
            f" at 1: node-local: 1 repeat; confounded at 1: {differs}"
        ),
        f"{head} p99: +78.9 ms (hollow and confounded) at 1 agents/node",
    ]


def test_sweep_level_on_other_tools_is_confounded() -> None:
    """Level 1 of the shared sweep ran git 2.39 and level 128 git 2.43, so
    level 128 measures the tools as much as the agents, and the scan stops
    before it."""
    runs = Runs()
    found = [(with_tools(r, [GIT_2_39]), d) for r, d in runs.shared(1)]
    found += [(with_tools(r, [GIT_2_43]), d) for r, d in runs.shared(128)]
    [row] = summary(found).agent_scaling
    differs = "tools_digest differs: 8a6d22231f153cfc vs 5e6d2d8042d22b50"
    assert [lvl.confound for lvl in row.levels] == [None, differs]
    assert row.text == (
        f"unknown beyond 1 at 64 CPUs per rank; confounded at 128: {differs}"
    )


def mounted(found: Sweep, nconnect: str, module: str | None = None) -> Sweep:
    """Return the records of `found` on nodes that mounted their nfs4 target with
    `nconnect` and, when `module` is given, show the nfs module at that
    srcversion."""
    options = {"vers": "4.2", "nconnect": nconnect}
    mount = NodeMount(source="srv:/export", options=options)
    modules = (
        None
        if module is None
        else {"nfs": ModuleIdentity(version=None, srcversion=module)}
    )
    out = []
    for r, docs in found:
        facts = [
            f.model_copy(update={"mounts": [mount], "modules": modules})
            for f in r.node_facts or []
        ]
        target = r.target.model_copy(update={"mount_options": options})
        out.append((r.model_copy(update={"node_facts": facts, "target": target}), docs))
    return out


@pytest.mark.parametrize(
    ("level_1", "level_128", "confound"),
    [
        pytest.param([("1", None)], [("8", None)], "nconnect", id="mount-differs"),
        pytest.param([("1", None)], [("1", None)], None, id="same-mount"),
        pytest.param(
            [("1", "v1"), ("8", "v2")],
            [("8", "v1"), ("1", "v2")],
            "nconnect, agent client differs: node_facts.modules.nfs",
            id="mounts-crossed-with-modules",
        ),
        pytest.param(
            [("1", "v1"), ("8", "v2")],
            [("8", "v2"), ("1", "v1")],
            None,
            id="mounts-and-modules-in-another-order",
        ),
    ],
)
def test_sweep_level_on_another_mount_is_confounded(
    level_1: list[tuple[str, str | None]],
    level_128: list[tuple[str, str | None]],
    confound: str | None,
) -> None:
    """Level 1 and level 128 of the shared sweep each ran 3 repeats per entry
    `(nconnect, module)` of `level_1` or `level_128`, its node mounting the
    target with that nconnect and showing the nfs module at that srcversion,
    if any. A level compares with level 1 as an A/B with `clients` in `vary`
    does, so level 128 on another mount, or on mounts that pair otherwise with
    the module versions, measures the mount as much as the agents, while the
    same mounts and modules in another order do not."""
    runs = Runs()
    found = [
        x
        for n, entries in ((1, level_1), (128, level_128))
        for nconnect, module in entries
        for x in mounted(runs.shared(n), nconnect, module)
    ]
    [row] = summary(found).agent_scaling
    assert [lvl.confound for lvl in row.levels] == [None, confound]


def test_each_episodes_sweep_compares_its_levels_in_its_own_phase() -> None:
    """Level 1 and level 128 of the shared sweep each ran 3 repeats of two
    episodes, and only level 128's `steady-1` phase ended at its stonewall.
    Each `steady-<k>` phase has its own sweep, whose level 128 compares with
    level 1 in that phase, so only `steady-1` names the stop at level 128."""
    runs = Runs()
    found = [
        runs.episodes(
            NFS,
            n,
            [(SHARED_P50[n][i], SHARED_P99[n][i], 6000 * n)] * 2,
            7000,
            stonewalled=(1,) if n == 128 else (),
        )
        for n in (1, 128)
        for i in range(3)
    ]
    rows = summary(found).agent_scaling
    assert [(row.phase, [lvl.confound for lvl in row.levels]) for row in rows] == [
        ("steady-0", [None, None]),
        ("steady-1", [None, "stop differs: fixed work vs duration"]),
    ]


def test_sweep_level_beside_a_level_1_that_never_counts() -> None:
    """Level 1 of the shared sweep failed in every record, so no repeat of it
    counts and level 128 has no records to compare with. Level 128 names level
    1's unknown allocation alone."""
    runs = Runs()
    [row] = summary(runs.shared(1, status="failed") + runs.shared(128)).agent_scaling
    unknown = "allocation unproved: level 1 effective_cpus unknown"
    assert [lvl.confound for lvl in row.levels] == [None, unknown]


def test_share_rules() -> None:
    """With think time the share is of the turn, the step p50 plus the lower
    median over repeats and ranks of the recorded pause p50, and no share is
    stated when a repeat has no recorded pauses, nor for a cost that is not
    positive, zero included."""
    runs = Runs()
    think = {"think_ms": 50.0}
    s = summary(runs.shared(1, params=think) + runs.local(1, params=think))
    (row,) = s.agent_cost
    assert (row.cost_share, row.share_reason) == (None, "think not recorded")
    assert (row.think, row.think_p50_ns) == ("think 50 ms mean, exponential", None)
    assert "; share of step time: think not recorded" in cost_answer([row], s.cells)[0]
    pauses = [
        (5000000000, 9000000000),
        (5430000000, 5430000000),
        (6000000000, 6000000000),
    ]
    shared = [
        (r, {"steady": [{**docs["steady"][0], "think_ns": {"p50": p}} for p in p50s]})
        for (r, docs), p50s in zip(
            runs.shared(1, params=think, hosts=(0, 0)), pauses, strict=True
        )
    ]
    found = shared + runs.local(1, params=think, hosts=(0, 0))
    s = summary(found)
    (row,) = s.agent_cost
    assert (row.cost_share, row.think_p50_ns, row.share_reason) == (
        18_280_000 / (19_800_000 + 5430000000),
        5430000000,
        None,
    )
    turn = "; 0.335% of the turn at 1 (think 50 ms mean, exponential)"
    assert turn in cost_answer([row], s.cells)[0]
    r, docs = runs.steady(
        NFS,
        1,
        SHARED_P50[1][0],
        SHARED_P99[1][0],
        6000,
        7000,
        params=think,
        hosts=(0, 0),
    )
    late = [{**d, "think_ns": {"p50": 7000000000}} for d in docs["steady"]]
    (row,) = cost([*found, (r, {"steady": late})])
    assert row.think_p50_ns == 5430000000
    unrecorded = runs.shared(1, params=think, hosts=(0, 0))[2]
    (row,) = cost([*found[:2], unrecorded, *found[3:]])
    assert (row.cost_share, row.share_reason) == (None, "think not recorded")
    slow = [runs.steady(XFS, 1, 30 * 10**6, 40 * 10**6, 6000, 60000) for _ in range(3)]
    (row,) = cost(runs.shared(1) + slow)
    assert (row.cost_share, row.share_reason) == (None, "cost not positive")
    same = [runs.steady(XFS, 1, p50, 40 * 10**6, 6000, 60000) for p50 in SHARED_P50[1]]
    (row,) = cost(runs.shared(1) + same)
    assert (row.cost_p50_ns, row.cost_share, row.share_reason) == (
        0,
        None,
        "cost not positive",
    )


def test_local_only_shared_only() -> None:
    """Node-local cells alone give no row, since they are the control, and
    shared cells alone give one unpaired row each."""
    runs = Runs()
    tmpfs = [
        runs.steady("tmpfs:/dev/shm", n, 10**6, 2 * 10**6, 9000 * n, 60000)
        for n in (1, 2)
        for _ in range(3)
    ]
    assert cost(runs.local(1, 128) + tmpfs) == []
    assert [r.state for r in cost(runs.shared(1, 128))] == ["unpaired"] * 2


def test_answer_units_by_ranks_and_nodes() -> None:
    """Levels with one rank per node read in agents per node on that many
    nodes, and levels with more ranks than nodes in agents per rank."""
    lines = []
    for hosts in ((0, 1), (0, 0)):
        runs = Runs()
        found = [
            runs.steady(fs, n, p50, 10 * p50, 6000 * n, 60000, hosts=hosts)
            for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
            for n in (1, 4)
            for _ in range(3)
        ]
        lines.append(cost_lines(found)[1])
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p99: +160 ms at 1, +160 ms at 4 "
    )
    assert lines == [
        head + "agents/node on 2 nodes",
        head + "agents_per_rank on 2 ranks and 1 node",
    ]


def test_episodes_pair_each_steady_phase() -> None:
    """With `episodes` 2, each steady phase pairs with the node-local phase of
    its episode and reads that phase's sweep level, here a node-local control
    that fails the slowdown rule at 4 in its second episode only, and the
    startup and cleanup phases give no row."""
    runs = Runs()
    found = [
        runs.episodes(NFS, n, [(21 * 10**6, 40 * 10**6, 6000 * n)] * 2, 7000)
        for n in (1, 4)
        for _ in range(3)
    ]
    found += [
        runs.episodes(
            XFS,
            n,
            [(2 * 10**6, 4 * 10**6, 1000 * n), (2 * 10**6, 4 * 10**6, 1000)],
            60000,
        )
        for n in (1, 4)
        for _ in range(3)
    ]
    s = summary(found)
    rows = s.agent_cost
    assert [(r.phase, r.agents_per_rank, r.local_verdict) for r in rows] == [
        ("steady-0", 1, "pass"),
        ("steady-0", 4, "pass"),
        ("steady-1", 1, "pass"),
        ("steady-1", 4, "fail"),
    ]
    assert cost_answer(rows, s.cells)[2] == (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step p50 in steady-1: +19.0 ms at 1, +19.0 ms"
        " at 4 agents/node; 90.5% of the step at 1, 90.5% at 4 (closed loop, think 0);"
        " node-local control xfs:/tmp fails the slowdown rule from 4 agents/node, so"
        " the difference may be smaller than against a control that kept pace there"
    )


def test_node_sweep_lines() -> None:
    """Levels with one rank per node and one agents per rank that span node
    counts read as one sweep of nodes, and the slowdown clause names the
    lowest of the levels where the node-local control fails, 2 and 4. Agents
    per node levels at one node still give their own lines. The 1-node cell
    is level 1 of the nodes sweep, so its failing agents per node level
    gives no slowdown or p99 clause on the nodes sweep's lines. A 2-node
    level whose 1 agent per node is in no sweep of nodes keeps its line."""
    runs = Runs()
    per_rank = {NFS: {1: 48000, 2: 48000, 4: 48000}, XFS: {1: 48000, 2: 4800, 4: 4800}}
    found = [
        runs.steady(fs, 16, p50, 2 * p50, per_rank[fs][n], 60000, hosts=range(n))
        for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
        for n in (1, 2, 4)
        for _ in range(3)
    ]
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step"
    )
    nodes = "+16.0 ms at 1, +16.0 ms at 2, +16.0 ms at 4 nodes at 16 agents/node"
    tails = "+32.0 ms at 1, +32.0 ms at 2, +32.0 ms at 4 nodes at 16 agents/node"
    slow = (
        "; 80% of the step at 1, 80% at 4 (closed loop, think 0); node-local"
        " control xfs:/tmp fails the slowdown rule from 2 nodes at 16 agents/node,"
        " so the difference may be smaller than against a control that kept pace there"
    )
    assert cost_lines(found) == [
        f"{head} p50: {nodes}{slow}",
        f"{head} p99: {tails}",
    ]
    found += [
        runs.steady(fs, 1, p50, 2 * p50, 3000, 60000)
        for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
        for _ in range(3)
    ]
    lines = cost_lines(found)
    assert [line.partition(";")[0] for line in lines] == [
        f"{head} p50: +16.0 ms at 1, +16.0 ms at 16 agents/node",
        f"{head} p99: +32.0 ms at 1, +32.0 ms at 16 agents/node",
        f"{head} p50: {nodes}",
        f"{head} p99: {tails}",
    ]
    runs = Runs()
    found = [
        runs.steady(fs, 16, p50, 2 * p50, 48000, 60000, hosts=range(n))
        for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
        for n in (1, 2, 4)
        for _ in range(3)
    ]
    found += [
        runs.steady(fs, 1, p50, p99, ops, 60000)
        for fs, p50, p99, ops in (
            (NFS, 20 * 10**6, 40 * 10**6, 3000),
            (XFS, 10**6, 10**6, 30000),
        )
        for _ in range(3)
    ]
    assert cost_lines(found) == [
        (
            f"{head} p50: +19.0 ms at 1, +16.0 ms at 16 agents/node; 95% of the step"
            " at 1, 80% at 16 (closed loop, think 0); node-local control xfs:/tmp"
            " fails the slowdown rule from 16 agents/node, so the difference may"
            " be smaller than against a control that kept pace there"
        ),
        (
            f"{head} p99: +39.0 ms at 1, +32.0 ms at 16 agents/node; node-local"
            " control xfs:/tmp p99 grew past 2x its level 1 p99 from 16 agents/node"
            " (8x at 16)"
        ),
        f"{head} p50: {nodes}; 80% of the step at 1, 80% at 4 (closed loop, think 0)",
        f"{head} p99: {tails}",
    ]
    runs = Runs()
    found = [
        runs.steady(fs, agents, p50, 2 * p50, ops, 60000, hosts=range(n))
        for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
        for agents, n, ops in ((16, 1, 48000), (16, 2, 48000), (1, 2, 3000))
        for _ in range(3)
    ]
    assert [line.partition(";")[0] for line in cost_lines(found)] == [
        f"{head} p50: +16.0 ms at 1, +16.0 ms at 16 agents/node on 2 nodes",
        f"{head} p99: +32.0 ms at 1, +32.0 ms at 16 agents/node on 2 nodes",
        f"{head} p50: +16.0 ms at 1, +16.0 ms at 2 nodes at 16 agents/node",
        f"{head} p99: +32.0 ms at 1, +32.0 ms at 2 nodes at 16 agents/node",
    ]


def _nodes_sweep_with_fallback(same_placement: bool, *, last_repeats: int = 3) -> Sweep:
    """Build a nodes sweep with `last_repeats` shared repeats at level 4 and
    a two-node control when `same_placement` is set."""
    runs = Runs()
    found = [
        runs.steady(NFS, n, 20_000_000, 40_000_000, 3000 * n, 70000, hosts=range(k))
        for n, k in ((1, 1), (16, 1), (16, 2), (16, 4))
        for _ in range(last_repeats if k == 4 else 3)
    ]
    found += [
        runs.steady(XFS, n, p50, p99, ops, 70000)
        for n, p50, p99, ops in (
            (1, 1_000_000, 1_000_000, 30000),
            (16, 4_000_000, 8_000_000, 48000),
        )
        for _ in range(3)
    ]
    if same_placement:
        found += [
            runs.steady(XFS, 16, 4_000_000, 8_000_000, 48000, 70000, hosts=(0, 1))
            for _ in range(3)
        ]
    return found


@pytest.mark.parametrize("same_placement", [False, True], ids=["fallback", "mixed"])
def test_nodes_sweep_rates_the_control_at_its_own_level(same_placement: bool) -> None:
    """A one-node control common to every level above 1 gives one slowdown
    clause and one p99 clause at its own level. A sweep whose controls differ
    by level omits that control's clauses."""
    found = _nodes_sweep_with_fallback(same_placement)
    lines = cost_lines(found)[-2:]
    p50 = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " on 1r·1n at the same agents per node, step p50: +16.0 ms at 1, +16.0 ms"
        " at 2, +16.0 ms at 4 nodes at 16 agents/node;"
        " 80% of the step at 1, 80% at 4 (closed loop, think 0)"
    )
    p99 = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " on 1r·1n at the same agents per node, step p99: +32.0 ms at 1, +32.0 ms"
        " at 2, +32.0 ms at 4 nodes at 16 agents/node"
    )
    if same_placement:
        assert lines == [
            (
                "difference of nfs4:/mnt/shared from node-local control xfs:/tmp"
                " (xfs) at the same agents per node, step p50: +16.0 ms at 1,"
                " +16.0 ms at 2, +16.0 ms (control 1r·1n) at 4 nodes at 16 agents/node;"
                " 80% of the step at 1, 80% at 4 (closed loop, think 0)"
            ),
            (
                "difference of nfs4:/mnt/shared from node-local control xfs:/tmp"
                " (xfs) at the same agents per node, step p99: +32.0 ms at 1,"
                " +32.0 ms at 2, +32.0 ms (control 1r·1n) at 4 nodes at 16 agents/node"
            ),
        ]
    else:
        assert lines == [
            p50 + "; node-local control xfs:/tmp fails the slowdown rule at 16"
            " agents/node on 1r·1n, the control of every level, so the difference"
            " may be smaller than against a control that kept pace there",
            p99 + "; node-local control xfs:/tmp p99 grew past 2x its level 1 p99"
            " at 16 agents/node on 1r·1n, the control of every level (8x)",
        ]
    assert all("from 2 nodes" not in line for line in lines)


def test_a_hollow_cost_names_its_control_in_one_mark() -> None:
    """A hollow cost paired across placements gives its flag and control in one mark."""
    found = _nodes_sweep_with_fallback(same_placement=True, last_repeats=2)
    assert cost_lines(found)[-2:] == [
        (
            "difference of nfs4:/mnt/shared from node-local control xfs:/tmp"
            " (xfs) at the same agents per node, step p50: +16.0 ms at 1,"
            " +16.0 ms at 2, +16.0 ms (hollow, control 1r·1n) at 4 nodes at 16"
            " agents/node; 80% of the step at 1, 80% at 2 (closed loop, think 0);"
            " hollow at 4: shared: 2 of 2 repeats count"
        ),
        (
            "difference of nfs4:/mnt/shared from node-local control xfs:/tmp"
            " (xfs) at the same agents per node, step p99: +32.0 ms at 1,"
            " +32.0 ms at 2, +32.0 ms (hollow, control 1r·1n) at 4 nodes at 16"
            " agents/node"
        ),
    ]


def test_agents_line_on_many_nodes_gives_no_verdict() -> None:
    """`agent_scaling` judges agents per node only on one node, so the line of
    1 and 16 agents per node on 2 nodes gives no slowdown or p99 clause,
    though the 2-node row carries the failing level of the sweep of nodes at
    16 agents per node, whose own lines give them."""
    runs = Runs()
    found = [
        runs.steady(fs, agents, p50, p99, ops, 60000, hosts=range(n))
        for fs, agents, n, p50, p99, ops in (
            (NFS, 16, 1, 20 * 10**6, 40 * 10**6, 48000),
            (NFS, 16, 2, 20 * 10**6, 40 * 10**6, 48000),
            (NFS, 1, 2, 20 * 10**6, 40 * 10**6, 3000),
            (XFS, 16, 1, 4 * 10**6, 8 * 10**6, 48000),
            (XFS, 16, 2, 4 * 10**6, 20 * 10**6, 4800),
            (XFS, 1, 2, 4 * 10**6, 8 * 10**6, 3000),
        )
        for _ in range(3)
    ]
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step"
    )
    assert cost_lines(found) == [
        (
            f"{head} p50: +16.0 ms at 1, +16.0 ms at 16 agents/node on 2 nodes; 80%"
            " of the step at 1, 80% at 16 (closed loop, think 0)"
        ),
        f"{head} p99: +32.0 ms at 1, +20.0 ms at 16 agents/node on 2 nodes",
        (
            f"{head} p50: +16.0 ms at 1, +16.0 ms at 2 nodes at 16 agents/node; 80%"
            " of the step at 1, 80% at 2 (closed loop, think 0); node-local control"
            " xfs:/tmp fails the slowdown rule from 2 nodes at 16 agents/node, so the"
            " difference may be smaller than against a control that kept pace there"
        ),
        (
            f"{head} p99: +32.0 ms at 1, +20.0 ms at 2 nodes at 16 agents/node;"
            " node-local control xfs:/tmp p99 grew past 2x its level 1 p99 from 2"
            " nodes at 16 agents/node (2.5x at 2)"
        ),
    ]


def test_full_matrix_keeps_the_agents_sweep() -> None:
    """With 1, 2, and 4 nodes at both 1 and 16 agents per node, every row
    sits in a sweep of nodes, yet the 1-node rows still give their agents per
    node lines: the sweeps of nodes leave them out as level 1, so only those
    lines say that the node-local control fails at 16 agents/node. Rows with
    more ranks than nodes are in no sweep of nodes, so they give their own
    lines."""
    runs = Runs()
    found = [
        runs.steady(fs, agents, p50, p99, ops, 60000, hosts=range(n))
        for fs, agents, p50, p99, ops in (
            (NFS, 1, 20 * 10**6, 40 * 10**6, 3000),
            (NFS, 16, 20 * 10**6, 40 * 10**6, 48000),
            (XFS, 1, 10**6, 10**6, 30000),
            (XFS, 16, 4 * 10**6, 8 * 10**6, 48000),
        )
        for n in (1, 2, 4)
        for _ in range(3)
    ]
    head = (
        "difference of nfs4:/mnt/shared from node-local control xfs:/tmp (xfs)"
        " at the same agents per node, step"
    )
    assert cost_lines(found) == [
        (
            f"{head} p50: +19.0 ms at 1, +16.0 ms at 16 agents/node; 95% of the step"
            " at 1, 80% at 16 (closed loop, think 0); node-local control xfs:/tmp"
            " fails the slowdown rule from 16 agents/node, so the difference may"
            " be smaller than against a control that kept pace there"
        ),
        (
            f"{head} p99: +39.0 ms at 1, +32.0 ms at 16 agents/node; node-local"
            " control xfs:/tmp p99 grew past 2x its level 1 p99 from 16 agents/node"
            " (8x at 16)"
        ),
        (
            f"{head} p50: +19.0 ms at 1, +19.0 ms at 2, +19.0 ms at 4 nodes at 1"
            " agents/node; 95% of the step at 1, 95% at 4 (closed loop, think 0)"
        ),
        f"{head} p99: +39.0 ms at 1, +39.0 ms at 2, +39.0 ms at 4 nodes at 1 agents/node",
        (
            f"{head} p50: +16.0 ms at 1, +16.0 ms at 2, +16.0 ms at 4 nodes at 16"
            " agents/node; 80% of the step at 1, 80% at 4 (closed loop, think 0)"
        ),
        f"{head} p99: +32.0 ms at 1, +32.0 ms at 2, +32.0 ms at 4 nodes at 16 agents/node",
    ]
    found += [
        runs.steady(fs, 16, p50, 2 * p50, 48000, 60000, hosts=(0, 0))
        for fs, p50 in ((NFS, 20 * 10**6), (XFS, 4 * 10**6))
        for _ in range(3)
    ]
    assert [line.partition(";")[0] for line in cost_lines(found)][2:4] == [
        f"{head} p50: +16.0 ms at 16 agents_per_rank on 2 ranks and 1 node",
        f"{head} p99: +32.0 ms at 16 agents_per_rank on 2 ranks and 1 node",
    ]
