# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Hand-built hazard blocks and the records of two targets that hold them: `nfs_a`,
whose `coord.append`, `coord.lock`, and `swarm.board` phases count lost appends,
long lock waits, and stale polls, and `local_a`, whose one `coord.claim` record
checks a promised property and counts no hazard. The numbers are synthetic."""

from __future__ import annotations

from datetime import timedelta

from prism_bench.record import (
    AppendNode,
    AppendOutcome,
    LockWait,
    PhaseHazards,
    PhaseRecord,
    RunRecord,
    SemanticsCheck,
    StaleRead,
)
from support.records import T0, make_phase, make_record

LABELS = {"nfs4:/mnt/nfs_a": "nfs_a", "ext4:/mnt/local_a": "local_a"}
"""The `--label` renames that name the two targets."""

LOST_WITNESS = "record 0 of rank 0 on node 0 is missing from /mnt/nfs_a/prism-r/log"
LOCK_WITNESS = (
    "rank 2 waited 11.0 s for the fcntl lock of counter-0 from 999 ms into the "
    "phase, at counter-0; it took the lock 1 time in a 12.0 s window"
)


def append_outcome(lost: int, appended: int = 100) -> AppendOutcome:
    """Return the outcome of 2 writers on 2 nodes that appended `appended` records
    and lost `lost` of them, all from node 0."""
    half = appended // 2
    nodes = [
        AppendNode(
            node=n,
            writers=1,
            appended=half,
            lost=lost if n == 0 else 0,
            torn=0,
            duplicated=0,
            out_of_order=0,
            lost_share=(lost if n == 0 else 0) / half,
        )
        for n in (0, 1)
    ]
    return AppendOutcome(
        writers=2,
        appended=appended,
        lost=lost,
        torn=0,
        duplicated=0,
        out_of_order=0,
        foreign=0,
        lost_share=lost / appended,
        by_node=nodes,
        witness={"lost": LOST_WITNESS} if lost else {},
    )


LOCK = LockWait(
    lock="fcntl lock of counter-0",
    contenders=3,
    acquisitions=21,
    wait_p50_ns=2_031_615,
    wait_p99_ns=None,
    wait_p999_ns=None,
    wait_max_ns=11_000_000_000,
    waits_over_1s=2,
    waits_over_10s=1,
    hold_p50_ns=1_015_807,
    hold_p99_ns=None,
    hold_max_ns=1_000_000,
    wait_share=0.9986046511627907,
    jain_fairness=0.7208765859284891,
    starved=1,
    witness=LOCK_WITNESS,
)

STALE = StaleRead(
    method="stat",
    polls=8,
    first_try_stale=6,
    first_try_stale_share=0.75,
    timeouts=0,
    delay_p50_ns=3_019_898_879,
    delay_p99_ns=None,
    delay_max_ns=3_019_898_879,
    delay_censored=[],
    pollers=2,
    poller_spread=4.0,
    witness="reader r1 board b0 round 0: first try missed the new state",
)

RACE = StaleRead(
    method="stat",
    polls=0,
    first_try_stale=0,
    first_try_stale_share=None,
    timeouts=0,
    delay_p50_ns=None,
    delay_p99_ns=None,
    delay_max_ns=None,
    delay_censored=[],
    pollers=4,
    poller_spread=234.4,
    witness=None,
)


def check(prop: str, promised: bool, checked: int, violations: int) -> SemanticsCheck:
    return SemanticsCheck.model_validate(
        {
            "property": prop,
            "promised": promised,
            "checked": checked,
            "violations": violations,
            "example": None,
        }
    )


def with_hazards(phase: PhaseRecord, hazards: PhaseHazards | None) -> PhaseRecord:
    return phase.model_copy(update={"hazards": hazards})


def nfs_a() -> list[RunRecord]:
    """Return the `coord.append`, `coord.lock`, and `swarm.board` records of
    `nfs_a`, one repeat each."""
    append = make_phase([(0, 10**8, 0, 50), (1, 10**8, 0, 50)], name="append")
    lock = make_phase([(0, 10**9, 0, 10)] * 3, name="lock")
    visibility = make_phase([(0, 10**9, 0, 4), (0, 10**9, 0, 4)], name="visibility")
    race = make_phase([(0, 10**9, 0, 4), (0, 10**9, 0, 4)], name="race")
    return [
        make_record(
            with_hazards(append, PhaseHazards(append=append_outcome(50))),
            scenario="coord.append",
            semantics=[check("append_atomic", False, 100, 50)],
            path="/mnt/nfs_a",
            fs_type="nfs4",
        ),
        make_record(
            with_hazards(lock, PhaseHazards(lock_wait=LOCK)),
            scenario="coord.lock",
            started_at=T0 + timedelta(minutes=1),
            semantics=[check("fcntl_exclusion", True, 21, 0)],
            path="/mnt/nfs_a",
            fs_type="nfs4",
        ),
        make_record(
            with_hazards(visibility, PhaseHazards(stale_read=STALE)),
            with_hazards(race, PhaseHazards(stale_read=RACE)),
            scenario="swarm.board",
            started_at=T0 + timedelta(minutes=2),
            semantics=[check("visible_within_timeout", False, 8, 0)],
            path="/mnt/nfs_a",
            fs_type="nfs4",
        ),
    ]


def local_a() -> list[RunRecord]:
    """Return the `coord.claim` record of `local_a`."""
    claim = make_phase([(0, 10**9, 0, 10)], name="claim")
    return [
        make_record(
            claim,
            scenario="coord.claim",
            started_at=T0 + timedelta(minutes=3),
            path="/mnt/local_a",
            semantics=[check("rename_exclusive", True, 10, 0)],
        )
    ]
