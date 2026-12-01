# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Survivorship over as many draws as the active hypothesis profile makes: an
attempt whose ranks may have run, by its `started` marker or by a sign that a
rank started where that marker is missing, and that left no record reads as
`lost` unless it was cancelled, is in flight, or awaits a fetch, and a cell's
counts add up to its attempts."""

from typing import get_args

from hypothesis import given
from hypothesis import strategies as st

from prism_bench.plan import QualificationPlan, expand
from prism_bench.remote.campaign import CampaignJob, Incomplete, State
from prism_bench.summary import AttemptRow, Outcome
from prism_bench.survivorship import AttemptMarkers, classify, survivorship

PLAN = QualificationPlan.model_validate(
    {
        "schema": "prism.plan/v1",
        "name": "surv",
        "intent": "count every attempt of one cell",
        "targets": {"fs": "/mnt/fixture"},
        "jobs": [
            {
                "name": "s",
                "scenario": "selftest.sleep",
                "params": {"ops": 10},
                "target": "fs",
                "ranks": 1,
                "repeat": 3,
            }
        ],
    }
)
PLANNED = expand(PLAN)
IDS = [p.spec.job_id for p in PLANNED]

MARKERS = st.builds(
    AttemptMarkers,
    exit_code=st.sampled_from([None, 0, 4, 143, 233]),
    started=st.booleans(),
    cancel=st.booleans(),
    ranks_started=st.sampled_from([None, 0, 8]),
    tail=st.sampled_from(
        [
            None,
            "",
            "srun: error: node-a: task 1: Exited\n",
            "prism: rank 0 setup start\nkilled\n",
        ]
    ),
)


@given(
    MARKERS,
    st.sampled_from(get_args(State)),
    st.sampled_from([None, *get_args(Incomplete)]),
    st.sampled_from([None, 4]),
    st.integers(min_value=1, max_value=3),
)
def test_unrecorded_started_attempt_is_lost(
    m: AttemptMarkers,
    state: State,
    incomplete: Incomplete | None,
    exit_code: int | None,
    n: int,
) -> None:
    job = CampaignJob(
        job_id=IDS[0],
        job="s",
        role="plan",
        nodes=1,
        state=state,
        attempt=3,
        exit_code=exit_code,
        incomplete=incomplete,
    )
    outcome, _ = classify(job, n, m, None)
    newest = n == job.attempt
    unfetched = m.exit_code is None and exit_code is not None
    waiting = incomplete == "older_attempt" or (
        newest
        and (state in ("submitted", "running", "cancelled") or incomplete or unfetched)
    )
    fetched = m.exit_code is None or m.tail is not None
    setup = m.tail is not None and "setup start" in m.tail
    ran = (m.started or bool(m.ranks_started) or setup) and m.ranks_started != 0
    if ran and not m.cancel and not waiting and fetched:
        assert outcome == "lost"
    else:
        assert outcome != "lost"


ROWS = st.lists(
    st.tuples(st.sampled_from(IDS), st.sampled_from(get_args(Outcome))), max_size=12
)


@given(ROWS)
def test_cell_counts_add_up(drawn: list[tuple[str, Outcome]]) -> None:
    attempts = [
        AttemptRow(
            campaign="q1",
            job_id=job_id,
            job="s",
            role="plan",
            attempt=n,
            outcome=outcome,
            exit_code=None,
            run_id=None,
            reason=None,
        )
        for n, (job_id, outcome) in enumerate(drawn, 1)
    ]
    [row] = survivorship("q1", PLAN, PLANNED, attempts, {})
    assert row.ok + row.failed + row.skipped + row.lost == row.attempts
    others = row.cancelled + row.not_started + row.in_flight + row.incomplete
    assert row.attempts + others == len(attempts)
    assert (row.state == "lost") == (
        row.lost > 0 and row.in_flight == 0 and row.incomplete == 0
    )
