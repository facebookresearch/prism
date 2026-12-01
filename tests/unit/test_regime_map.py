# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The think rows of the graphs page's think grid, which line up the shared
`agent.session` steady cells of one system that differ only in their think
time, and the NFS calls per op of a phase."""

from typing import Any

from support.records import make_phase
from test_agent_cost import NFS, XFS, Runs, Sweep, summary

from prism_bench.dashboard.chart_rules import _think_rows, parts_of, parts_of_cells
from prism_bench.record import ClientCounters, NfsCalls
from prism_bench.summary import _calls_per_op

LUSTRE = "lustre:/mnt/lustre"
MS = 10**6


def cell(
    runs: Runs,
    fs_type: str,
    agents: int,
    p50: int,
    switches: float | None,
    lstats: int | None = None,
    files: int = 1000,
    size: int = 16384,
    params: dict[str, Any] | None = None,
    client: list[ClientCounters] | None = None,
    think_p50: int | None = None,
    repeats: int = 3,
    hosts: tuple[int, ...] = (0,),
) -> Sweep:
    """Return `repeats` repeats of one steady cell of `agents` agents on
    `fs_type` with step p50 `p50`, `files` files of mean size `size`, and the
    other `params`, whose raw docs give `switches` voluntary switches per step
    unless None, an lstat pass of `lstats` lstats per step unless None, and a planned pause
    p50 of `think_p50` unless None, and whose phase has the client counters
    `client`, rank i on node `hosts[i]`."""
    steps = 6000 * agents
    out = []
    for _ in range(repeats):
        r, raws = runs.steady(
            fs_type,
            agents,
            p50,
            2 * p50,
            steps,
            30000,
            params={"num_files": files, "total_bytes": size * files, **(params or {})},
            hosts=hosts,
        )
        doc = dict(raws["steady"][0])
        if switches is not None:
            doc["agent_cpu"] = [
                {
                    "user_us": 1000,
                    "system_us": 0,
                    "voluntary_switches": round(switches * 6000),
                }
            ] * agents
        if lstats is not None:
            part = {"n": steps, "ops": lstats * steps, "ns": steps * MS}
            doc["step_part_ns"] = {"lstat_pass": part}
        if think_p50 is not None:
            doc["think_ns"] = {"p50": think_p50}
        if client is not None:
            phase = r.phases[0].model_copy(update={"client": client})
            r = r.model_copy(update={"phases": [phase]})
        out.append((r, {"steady": [doc] * len(hosts)}))
    return out


def getattrs(calls: int) -> list[ClientCounters]:
    """Return the client counters of an NFS node that sent `calls` GETATTR calls
    and 500 LOOKUP calls in the phase, split over two op class entries."""

    def counted(ops: int) -> NfsCalls:
        return NfsCalls(
            ops=ops,
            bytes_sent=0,
            bytes_recv=0,
            rtt_sum_ns=0,
            execute_sum_ns=0,
            errors=0,
        )

    return [
        ClientCounters(node=0, rpc_ops=calls, calls={"GETATTR": counted(calls)}),
        ClientCounters(node=0, rpc_ops=500, calls={"LOOKUP": counted(500)}),
    ]


def think(runs: Runs) -> Sweep:
    """Return the think fixture at 16 agents: think 0 and `think_ms` 500 on NFS
    and LUSTRE, `think_ms` 2000 at 120 s on NFS alone, `think_ms` 1000 on NFS without a
    recorded pause, and think 0 on node-local XFS. NFS counts GETATTRs."""
    return [
        *cell(runs, NFS, 16, 21 * MS, 6.0, 1000, client=getattrs(144_000)),
        *cell(
            runs,
            NFS,
            16,
            21_200_000,
            7.0,
            1000,
            params={"think_ms": 500.0},
            client=getattrs(5_500_000),
            think_p50=346_573_590,
        ),
        *cell(
            runs,
            NFS,
            16,
            21_500_000,
            8.0,
            1000,
            params={"think_ms": 2000.0, "duration_s": 120.0},
            client=getattrs(16_224_000),
            think_p50=1_386_294_361,
        ),
        *cell(runs, NFS, 16, 21_400_000, 8.0, 1000, params={"think_ms": 1000.0}),
        *cell(runs, LUSTRE, 16, 13 * MS, 6.0, 1000),
        *cell(
            runs,
            LUSTRE,
            16,
            21_900_000,
            7.0,
            1000,
            params={"think_ms": 500.0},
            think_p50=346_573_590,
        ),
        *cell(runs, XFS, 16, 2_800_000, 3.0, 1000),
    ]


def test_think_rows() -> None:
    """Each shared system gives one think row, its points sorted by the planned
    pause p50 in ms. The think 0 cells pair with XFS, so their pause is 0, and
    the other cells, without a node-local partner, have no pause. Node-local
    XFS gives no row. A cell on two ranks and a cell with think time that pairs
    with XFS but recorded no pause join no row."""
    runs = Runs()
    two_ranks = cell(runs, NFS, 16, 22 * MS, 8.0, 1000, hosts=(0, 0))
    unpaused = {"think_ms": 4000.0}
    paired = [
        *cell(runs, NFS, 16, 23 * MS, 8.0, 1000, params=unpaused),
        *cell(runs, XFS, 16, 3 * MS, 3.0, 1000, params=unpaused),
    ]
    built = summary([*think(runs), *two_ranks, *paired])
    rows = _think_rows(built, parts_of_cells(parts_of(built), "agent.session"))
    assert [(r.phase, r.system) for r in rows] == [
        ("steady", LUSTRE),
        ("steady", NFS),
    ]
    assert [(p.x, p.label) for p in rows[0].points] == [
        (0.0, "think 0"),
        (None, "think 500 ms mean, exponential"),
    ]
    assert [p.label for p in rows[1].points] == [
        "think 0",
        "think 1000 ms mean, exponential",
        "think 2000 ms mean, exponential",
        "think 500 ms mean, exponential",
    ]
    assert [p.x for p in rows[1].points] == [0.0, None, None, None]


def test_getattrs_need_a_step() -> None:
    """A phase in which no step ran gives no GETATTRs per step, though its
    client counted calls."""
    phase = make_phase([(0, 60 * 10**9, 0, 0)], name="steady")
    phase = phase.model_copy(update={"client": getattrs(10)})
    assert _calls_per_op(phase, "GETATTR") is None
