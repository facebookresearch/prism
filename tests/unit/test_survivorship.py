# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Survivorship: each attempt's outcome and reason by the rules of `classify`, the
attempt rows read from a campaign dir's markers and records, the counts and state
of each plan cell, and the summary's `attempts left a record` gate and its `lost
attempt` and `unattributed record` findings."""

from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from support.records import T0, make_phase, make_record

from prism_bench.errors import ErrorKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.remote.campaign import Campaign, CampaignDeploy, CampaignJob
from prism_bench.summary import AttemptRow, Outcome, build_summary
from prism_bench.survivorship import (
    AttemptMarkers,
    attempt_rows,
    classify,
    lost_by_job,
    survivorship,
)

SECOND = 10**9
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
                "matrix": {"ranks": [1]},
                "repeat": 3,
            }
        ],
    }
)
PLANNED = expand(PLAN)
J1, J2, J3 = (p.spec.job_id for p in PLANNED)
CANARY = "cccccccccccc"
SRUN = "srun: error: node-b: tasks 4-7: Exited with exit code 4"
NODE_FAIL = (
    "slurmstepd: error: *** JOB 77 ON node-c CANCELLED AT 2026-11-04T10:00:00 DUE TO"
    " NODE FAILURE ***"
)


def run(
    job_id: str,
    minute: int,
    status: Literal["ok", "failed", "skipped"] = "ok",
    **error: Any,
) -> RunRecord:
    """A `selftest.sleep` record of `job_id` that started `minute` minutes after
    T0, with an `ErrorInfo` of `error` when given."""
    return make_record(
        make_phase([(0, SECOND, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        job_id=job_id,
        run_id=f"selftest.sleep-20261104T10{minute:02d}00Z-00000000",
        started_at=T0 + timedelta(minutes=minute),
        status=status,
        error=ErrorInfo(rank=0, **error) if error else None,
    )


def job(**fields: Any) -> CampaignJob:
    return CampaignJob(
        **{
            "job_id": J1,
            "job": "s",
            "role": "plan",
            "nodes": 1,
            "state": "succeeded",
            "attempt": 2,
            **fields,
        }
    )


EIO = {"kind": ErrorKind.IO_ERROR, "message": "write of rank0/f0 raised EIO"}
REFUSAL_MISSING = (
    "evidence missing: the attempt left no marker and no refusal or fence of it is"
    " recorded, so it may have run"
)
FENCED = "fenced by a later attempt's claim"
CLAIMED_FENCED = (
    "evidence missing: a step may have claimed the attempt before a later"
    " attempt's claim fenced it, so it may have run"
)
UNANSWERED = (
    "submit unanswered: no answer from the scheduler is recorded for an attempt"
    " that a submit step may have claimed, so it may have run"
)
REFUSAL_GONE = (
    "evidence missing: the refused marker of the attempt is gone, and a failed"
    " scheduler call may still have queued a run, so it may have run"
)
UNSETTLED = "no exit code, so a rank may have started after the count was read"


@pytest.mark.parametrize(
    ("n", "markers", "own", "fields", "expected"),
    [
        pytest.param(2, AttemptMarkers(0, True), run(J1, 0), {}, ("ok", None), id="ok"),
        pytest.param(
            1,
            AttemptMarkers(4, True),
            run(J1, 0, "failed", **EIO),
            {},
            ("failed", "io_error: write of rank0/f0 raised EIO"),
            id="failed",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, True, cancel=True),
            None,
            {},
            ("cancelled", "cancelled"),
            id="cancelled",
        ),
        pytest.param(
            2,
            AttemptMarkers(started=True),
            None,
            {"state": "cancelled"},
            ("cancelled", "cancelled"),
            id="cancelled-job",
        ),
        pytest.param(
            2,
            AttemptMarkers(started=True),
            None,
            {"state": "running"},
            ("in_flight", None),
            id="in-flight",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"other_runs": ["1005"]},
            ("in_flight", None),
            id="older-run-live",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, True, ranks_started=2, tail="srun: error\n"),
            None,
            {"other_runs": ["1005"]},
            ("lost", "exit 143 (SIGTERM), no record: srun: error"),
            id="older-run-live-beside-an-ended-attempt",
        ),
        pytest.param(
            2,
            AttemptMarkers(started=True, ranks_started=8, tail=f"{SRUN}\n"),
            None,
            {"state": "lost", "incomplete": "stale_tail"},
            ("incomplete", "fetched incomplete: stale_tail"),
            id="fetched-incomplete",
        ),
        pytest.param(
            1,
            AttemptMarkers(started=True, ranks_started=0, tail="prism: launching\n"),
            None,
            {"incomplete": "older_attempt"},
            ("incomplete", "fetched incomplete: older_attempt"),
            id="older-attempt-fetched-incomplete",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, True, ranks_started=2, tail="srun: error\n"),
            None,
            {"state": "lost", "incomplete": "stale_tail"},
            ("lost", "exit 143 (SIGTERM), no record: srun: error"),
            id="older-attempt-beside-a-stale-newest-tail",
        ),
        pytest.param(
            1,
            AttemptMarkers(started=True, ranks_started=0, tail="prism: launching\n"),
            None,
            {"submitted": [2]},
            ("incomplete", "markers not read by status"),
            id="markers-not-read-by-status",
        ),
        pytest.param(
            1,
            AttemptMarkers(ranks_started=0, tail="prism: launching\n"),
            None,
            {"submitted": [2]},
            ("incomplete", "markers not read by status"),
            id="tail-not-read-by-status",
        ),
        pytest.param(
            1,
            AttemptMarkers(started=True),
            None,
            {"submitted": [2]},
            ("incomplete", "markers not read by status"),
            id="started-not-read-by-status",
        ),
        pytest.param(
            1,
            AttemptMarkers(started=True, ranks_started=0, tail="prism: launching\n"),
            None,
            {"submitted": [1, 2]},
            ("incomplete", UNSETTLED),
            id="no-rank-yet-without-an-exit-code",
        ),
        pytest.param(
            2,
            AttemptMarkers(started=True, ranks_started=0, tail="prism: launching\n"),
            None,
            {"state": "lost", "submitted": [1, 2]},
            ("incomplete", UNSETTLED),
            id="lost-with-no-rank-yet",
        ),
        pytest.param(
            1,
            AttemptMarkers(233, True, ranks_started=0, tail="srun: error\n"),
            None,
            {},
            ("not_started", "no rank started"),
            id="no-rank",
        ),
        pytest.param(
            1,
            AttemptMarkers(
                143,
                True,
                ranks_started=0,
                tail="prism: rank 0 setup start\nsrun: error\n",
            ),
            None,
            {},
            ("incomplete", "rank count contradicts the log tail"),
            id="no-rank-beside-a-setup-start",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"state": "failed", "exit_code": 4},
            ("incomplete", REFUSAL_MISSING),
            id="never",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"state": "failed", "exit_code": 4, "refused": [1]},
            ("not_started", "submit refused"),
            id="refused",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"state": "failed", "exit_code": 4, "fenced": [1]},
            ("not_started", FENCED),
            id="fenced",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"state": "failed", "exit_code": 4, "fenced": [1], "claimed": [1, 2]},
            ("incomplete", CLAIMED_FENCED),
            id="fenced-after-a-claim",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"submitting": [1]},
            ("in_flight", None),
            id="submit-unanswered",
        ),
        pytest.param(
            1,
            AttemptMarkers(cancel=True),
            None,
            {"submitting": [1]},
            ("in_flight", None),
            id="submit-unanswered-cancel",
        ),
        pytest.param(
            1,
            AttemptMarkers(cancel=True),
            None,
            {"unresolved": [1]},
            ("incomplete", UNANSWERED),
            id="unresolved-cancel",
        ),
        pytest.param(
            1,
            AttemptMarkers(),
            None,
            {"refused": [1], "unresolved": [1]},
            ("incomplete", REFUSAL_GONE),
            id="refusal-gone",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, ranks_started=1, tail="prism: error: rank 0 killed\n"),
            None,
            {},
            ("lost", "exit 143 (SIGTERM), no record: prism: error: rank 0 killed"),
            id="ranks-without-started",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, tail="prism: rank 1 setup start\nkilled\n"),
            None,
            {},
            ("lost", "exit 143 (SIGTERM), no record: killed"),
            id="setup-line-without-started",
        ),
        pytest.param(
            1,
            AttemptMarkers(143),
            None,
            {},
            ("incomplete", "rank start not known"),
            id="exit-without-started",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, tail="srun: error: no nodes\n"),
            None,
            {},
            ("incomplete", "rank start not known"),
            id="tail-without-ranks",
        ),
        pytest.param(
            2,
            AttemptMarkers(),
            None,
            {"state": "failed", "exit_code": 4},
            ("incomplete", "markers not fetched"),
            id="markers-unfetched",
        ),
        pytest.param(
            2,
            AttemptMarkers(143, True, ranks_started=8),
            None,
            {"state": "failed", "exit_code": 143},
            ("incomplete", "log tail not fetched"),
            id="unfetched",
        ),
        pytest.param(
            1,
            AttemptMarkers(
                143,
                True,
                ranks_started=8,
                tail="\nprism: rank 0 setup start\nprism: error: rank 3 lost\n"
                f"{SRUN}\nprism: rank 0 verify end 0.2 s\n",
            ),
            None,
            {},
            ("lost", f"exit 143 (SIGTERM), no record: {SRUN}"),
            id="lost-143",
        ),
        pytest.param(
            1,
            AttemptMarkers(143, True, ranks_started=8, tail=f"{SRUN}\n"),
            None,
            {"state": "running"},
            ("lost", f"exit 143 (SIGTERM), no record: {SRUN}"),
            id="lost-before-running-retry",
        ),
        pytest.param(
            1,
            AttemptMarkers(129, True, ranks_started=2, tail=""),
            None,
            {},
            ("lost", "exit 129 (SIGHUP), no record"),
            id="lost-129",
        ),
        pytest.param(
            1,
            AttemptMarkers(4, True, ranks_started=2, tail="x" * 200 + "\n"),
            None,
            {},
            ("lost", "exit 4, no record: " + "x" * 160 + "..."),
            id="lost-long",
        ),
        pytest.param(
            1,
            AttemptMarkers(
                1, True, ranks_started=2, tail="srun: error: node-a: task 1: Exited\n"
            ),
            None,
            {},
            ("lost", "exit 1, no record: srun: error: node-a: task 1: Exited"),
            id="lost-first-line-kept",
        ),
        pytest.param(
            1,
            AttemptMarkers(
                143,
                True,
                ranks_started=2,
                tail="prism-out/records/selftest.sleep-20261104T100000Z-00000000.json\n",
            ),
            None,
            {},
            ("lost", "exit 143 (SIGTERM), no record"),
            id="lost-record-line-only",
        ),
        pytest.param(
            1,
            AttemptMarkers(started=True, ranks_started=8, tail=f"{NODE_FAIL}\n"),
            None,
            {},
            ("lost", f"no exit code, no record: {NODE_FAIL}"),
            id="node-fail",
        ),
    ],
)
def test_classify_table(
    n: int,
    markers: AttemptMarkers,
    own: RunRecord | None,
    fields: dict[str, Any],
    expected: tuple[str, str | None],
) -> None:
    assert classify(job(**fields), n, markers, own) == expected


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def campaign(*jobs: CampaignJob) -> Campaign:
    return Campaign(
        schema="prism.campaign/v1",
        name="q1",
        site="/c/site.yaml",
        plan="/c/plan.yaml",
        plan_sha256="ab" * 32,
        remote_dir="/w/campaigns/q1",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=30,
        jobs=list(jobs),
    )


def test_attempt_rows_read_the_campaign_dir(tmp_path: Path) -> None:
    """Each attempt reads its markers and the record of its job that its log tail
    names: a tail that names a record of another job, or one fetch did not
    bring, leaves the attempt lost, an exit code that does not parse reads as
    none, an attempt with no dir reads as one with no marker, which no recorded
    refusal makes `not_started`, and a canary reads its records under
    `canary/`."""
    r1, r3, rc = run(J1, 1), run(J3, 3), run(CANARY, 0)
    for sub, r in (("records", r1), ("records", r3), ("canary/records", rc)):
        write(tmp_path / sub / f"{r.run_id}.json", r.model_dump_json())
    files = {
        f"jobs/{J1}/attempts/1": {
            "exit_code": "143\n",
            "started": "77\n",
            "log.tail": f"ranks_started 8\n\nprism: rank 0 setup start\n{SRUN}\n",
        },
        f"jobs/{J1}/attempts/2": {
            "exit_code": "0\n",
            "started": "78\n",
            "log.tail": f"ranks_started 1\nprism-out/records/{r1.run_id}.json\n",
        },
        f"jobs/{J2}/attempts/1": {
            "exit_code": "0\n",
            "started": "79\n",
            "log.tail": f"ranks_started 1\nprism-out/records/{r3.run_id}.json\n",
        },
        f"jobs/{J3}/attempts/2": {
            "exit_code": "abc\n",
            "started": "80\n",
            "cancel": "",
            "log.tail": "ranks_started 1\nx\n",
        },
        f"canary/jobs/{CANARY}/attempts/1": {
            "exit_code": "0\n",
            "started": "70\n",
            "log.tail": f"ranks_started 1\nprism-out/records/{rc.run_id}.json\n",
        },
    }
    for attempt, markers in files.items():
        for name, text in markers.items():
            write(tmp_path / attempt / name, text)
    c = campaign(
        job(attempt=2),
        job(job_id=J2, attempt=1),
        job(job_id=J3, state="failed", attempt=2),
        job(job_id=CANARY, job="canary-1", role="canary", attempt=1),
    )
    found = attempt_rows(tmp_path, c, "q1", [r1, r3])
    rows = [tuple(r.model_dump().values()) for r in found]
    assert rows == [
        (
            "q1",
            J1,
            "s",
            None,
            None,
            "plan",
            1,
            "lost",
            143,
            None,
            f"exit 143 (SIGTERM), no record: {SRUN}",
        ),
        ("q1", J1, "s", None, None, "plan", 2, "ok", 0, r1.run_id, None),
        ("q1", J2, "s", None, None, "plan", 1, "lost", 0, None, "exit 0, no record"),
        (
            "q1",
            J3,
            "s",
            None,
            None,
            "plan",
            1,
            "incomplete",
            None,
            None,
            REFUSAL_MISSING,
        ),
        ("q1", J3, "s", None, None, "plan", 2, "cancelled", None, None, "cancelled"),
        ("q1", CANARY, "canary-1", None, None, "canary", 1, "ok", 0, rc.run_id, None),
    ]


def attempt(
    job_id: str,
    n: int,
    outcome: Outcome,
    reason: str | None = None,
    role: Literal["canary", "plan"] = "plan",
    run_id: str | None = None,
) -> AttemptRow:
    return AttemptRow(
        campaign="q1",
        job_id=job_id,
        job="s",
        role=role,
        attempt=n,
        outcome=outcome,
        exit_code=None,
        run_id=run_id,
        reason=reason,
    )


LOST = "exit 143 (SIGTERM), no record"


def test_cell_counts_literal() -> None:
    """Attempt 1 of J1 was lost and its retry passed, J3's first attempt failed
    and its retry passed, and no cell counts the cancelled canary."""
    attempts = [
        attempt(J1, 1, "lost", LOST),
        attempt(J1, 2, "ok"),
        attempt(J2, 1, "ok"),
        attempt(J3, 1, "failed", "io_error: write of rank0/f0 raised EIO"),
        attempt(J3, 2, "ok"),
        attempt(CANARY, 1, "cancelled", "cancelled", role="canary"),
    ]
    [row] = survivorship("q1", PLAN, PLANNED, attempts, {})
    assert row.model_dump() == {
        "campaign": "q1",
        "job": "s",
        "target_label": "fs",
        "cell_label": "s ranks=1 fs",
        "scenario": "selftest.sleep",
        "ranks": 1,
        "planned": 3,
        "attempts": 5,
        "ok": 3,
        "failed": 1,
        "skipped": 0,
        "lost": 1,
        "cancelled": 0,
        "not_started": 0,
        "in_flight": 0,
        "incomplete": 0,
        "state": "lost",
        "lost_detail": [f"job {J1} attempt 1: {LOST}"],
    }


@pytest.mark.parametrize(
    ("extra", "state"),
    [
        ([attempt(J1, 1, "cancelled", "cancelled")], "complete"),
        ([attempt(J1, 1, "not_started", "no rank started")], "complete"),
        ([attempt(J1, 1, "failed", "io_error: x")], "complete"),
        ([attempt(J1, 1, "lost", LOST)], "lost"),
        ([attempt(J1, 1, "lost", LOST), attempt(J1, 3, "in_flight")], "in flight"),
        (
            [attempt(J1, 1, "lost", LOST), attempt(J1, 3, "incomplete", "x")],
            "incomplete",
        ),
        ([attempt(J1, 3, "incomplete", "x"), attempt(J2, 2, "in_flight")], "in flight"),
        ([attempt(J1, 3, "failed", "io_error: x")], "failed"),
        ([attempt(J1, 3, "skipped", "missing_dependency: fio")], "skipped"),
        (
            [
                attempt(J1, 3, "failed", "io_error: x"),
                attempt(J2, 2, "skipped", "missing_dependency: fio"),
            ],
            "failed",
        ),
        (
            [
                attempt(J1, 3, "failed", "io_error: x"),
                attempt(J1, 4, "cancelled", "cancelled"),
            ],
            "failed",
        ),
    ],
    ids=[
        "cancelled-retried",
        "not-started-retried",
        "failed-retried",
        "lost-retried",
        "lost-in-flight",
        "lost-incomplete",
        "incomplete-in-flight",
        "failed",
        "skipped",
        "failed-skipped",
        "failed-cancelled",
    ],
)
def test_cell_state(extra: list[AttemptRow], state: str) -> None:
    """A cancelled, not started, or failed attempt before a passing retry leaves
    the cell complete, a lost one never does, an attempt in flight or awaiting a
    fetch holds the state until it ends, in flight first, and the last attempt
    that ended of each job decides between failed and skipped, failed first."""
    attempts = sorted(
        [*extra, attempt(J1, 2, "ok"), attempt(J2, 1, "ok"), attempt(J3, 1, "ok")],
        key=lambda a: (a.job_id, a.attempt),
    )
    [row] = survivorship("q1", PLAN, PLANNED, attempts, {})
    assert row.state == state


def test_cell_without_attempts_is_missing() -> None:
    [row] = survivorship("q1", PLAN, PLANNED, [attempt(J1, 1, "ok")], {})
    assert (row.state, row.planned, row.attempts) == ("missing", 3, 1)


CELLS = QualificationPlan.model_validate(
    {
        "schema": "prism.plan/v1",
        "name": "cells",
        "intent": "count the attempts of many cells",
        "targets": {"x": "/mnt/x", "y": "/mnt/y", "base": "/mnt/base"},
        "jobs": [
            {
                "name": name,
                "scenario": "selftest.sleep",
                "params": {"ops": 10},
                "target": target,
                "matrix": {"ranks": [1, 2]},
                "repeat": repeat,
            }
            for name, target, repeat in (("a", "x", 1), ("b", "y", 2))
        ],
        "criteria": [
            {
                "job": name,
                "phase": "sleep",
                "metric": "ops_per_s",
                "aggregate": "median",
                "op": ">=",
                "value": 0.5,
                "unit": "ratio",
                "baseline_target": "base",
            }
            for name in "ab"
        ],
    }
)


def test_cells_split_by_job_target_and_matrix_value() -> None:
    """Each plan job, target, and matrix value is one cell. Repeat 0 of `b` on
    `base` has the job id of `a`'s, so it counts in `a`'s cell only, and `b`'s
    `base` cells hold its repeat 1 alone."""
    planned = expand(CELLS)
    shared = planned[1].spec.job_id
    assert (planned[1].job, planned[5].job, planned[5].spec.job_id) == (
        "a",
        "b",
        shared,
    )
    ids = list(dict.fromkeys(p.spec.job_id for p in planned))
    attempts = [attempt(shared, 1, "lost", LOST), attempt(shared, 2, "ok")]
    attempts += [attempt(i, 1, "ok") for i in ids if i != shared]
    rows = survivorship("q1", CELLS, planned, attempts, {})
    assert [(r.cell_label, r.planned, r.attempts, r.lost, r.state) for r in rows] == [
        ("a ranks=1 x", 1, 1, 0, "complete"),
        ("a ranks=1 base", 1, 2, 1, "lost"),
        ("a ranks=2 x", 1, 1, 0, "complete"),
        ("a ranks=2 base", 1, 1, 0, "complete"),
        ("b ranks=1 y", 2, 2, 0, "complete"),
        ("b ranks=2 y", 2, 2, 0, "complete"),
        ("b ranks=1 base", 1, 1, 0, "complete"),
        ("b ranks=2 base", 1, 1, 0, "complete"),
    ]


def test_summary_counts_attempts_and_names_unattributed_records() -> None:
    """With attempts, the summary gains the `attempts left a record` gate over the
    plan attempts that ended, which leaves out J2's attempt that never started
    and the lost canary, as the findings do, a `lost attempt` finding per lost
    attempt of a cell, and an `unattributed record` finding for a record that no
    attempt names, here a hand run of J2. The gate names each item an `attempt`.
    Without attempts the summary keeps its 15 gates."""
    records = [run(J1, 1), run(J2, 2), run(J3, 3), run(J2, 0)]
    r1, r2, r3, hand = (r.run_id for r in records)
    attempts = [
        attempt(J1, 1, "lost", LOST),
        attempt(J1, 2, "ok", run_id=r1),
        attempt(J2, 1, "not_started", "no rank started"),
        attempt(J2, 2, "ok", run_id=r2),
        attempt(J3, 1, "failed", "io_error: x", run_id=run(J3, 4).run_id),
        attempt(J3, 2, "ok", run_id=r3),
        attempt(CANARY, 1, "lost", LOST, role="canary"),
        attempt(CANARY, 2, "ok", role="canary", run_id=run(CANARY, 9).run_id),
    ]
    cells = survivorship("q1", PLAN, PLANNED, attempts, {})
    summary = build_summary(records, PLAN, attempts=attempts, survivorship=cells)
    gate = summary.gates[-1]
    assert (
        gate.tier,
        gate.gate,
        gate.state,
        gate.passed,
        gate.total,
        gate.unit,
        gate.detail,
    ) == (
        "execution",
        "attempts left a record",
        "fail",
        4,
        5,
        "attempt",
        "1 lost",
    )
    kinds = [f.kind for f in summary.findings]
    assert (kinds.count("lost attempt"), kinds.count("unattributed record")) == (1, 1)
    found = {f.kind: f for f in summary.findings}
    lost, unnamed = found["lost attempt"], found["unattributed record"]
    assert (lost.severity, lost.title, lost.detail, lost.scopes) == (
        "critical",
        "1 attempt left no record on fs",
        f"q1 s ranks=1 fs job {J1} attempt 1: {LOST}",
        [f"q1 s ranks=1 fs job {J1} attempt 1"],
    )
    assert (unnamed.severity, unnamed.title, unnamed.detail, unnamed.scopes) == (
        "info",
        "1 record named by no attempt's log tail on fs",
        f"{hand} of job {J2}",
        [hand],
    )
    plain = build_summary(records, PLAN)
    assert len(plain.gates) == 15
    assert {"lost attempt", "unattributed record"}.isdisjoint(
        f.kind for f in plain.findings
    )


def test_lost_attempt_detail_is_the_docs_example() -> None:
    """A lost first attempt of J2 in campaign q1 gives the `lost attempt`
    finding the detail that docs/summary.md quotes."""
    records = [run(J2, 2)]
    attempts = [
        attempt(J2, 1, "lost", LOST),
        attempt(J2, 2, "ok", run_id=records[0].run_id),
    ]
    cells = survivorship("q1", PLAN, PLANNED, attempts, {})
    summary = build_summary(records, PLAN, attempts=attempts, survivorship=cells)
    (detail,) = [f.detail for f in summary.findings if f.kind == "lost attempt"]
    assert detail == (
        "q1 s ranks=1 fs job 07dacfe0c46a attempt 1: exit 143 (SIGTERM), no record"
    )
    doc = (Path(__file__).parents[2] / "docs" / "summary.md").read_text()
    assert f"`{detail}`" in doc


def test_lost_by_job_keeps_campaign_order() -> None:
    attempts = [
        attempt(J2, 1, "lost", "no exit code, no record"),
        attempt(J1, 1, "lost", LOST),
        attempt(J2, 2, "lost", "exit 1, no record"),
        attempt(J2, 3, "ok"),
    ]
    assert lost_by_job(attempts) == {
        J2: [
            f"job {J2} attempt 1: no exit code, no record",
            f"job {J2} attempt 2: exit 1, no record",
        ],
        J1: [f"job {J1} attempt 1: {LOST}"],
    }


def test_lost_by_job_counts_an_unknown_outcome_only_when_asked() -> None:
    """An `incomplete` attempt stays out of `lost_detail`, and with `unknown`,
    the input of `evaluate`, it counts in campaign order beside the lost ones."""
    attempts = [
        attempt(J1, 1, "incomplete", "rank start not known"),
        attempt(J1, 2, "lost", LOST),
        attempt(J1, 3, "ok"),
    ]
    assert lost_by_job(attempts) == {J1: [f"job {J1} attempt 2: {LOST}"]}
    assert lost_by_job(attempts, unknown=True) == {
        J1: [
            f"job {J1} attempt 1 (outcome unknown): rank start not known",
            f"job {J1} attempt 2: {LOST}",
        ]
    }


KILLED = (
    "prism: rank 0 setup start\nprism: rank 0 setup end 0.01 s\n"
    "prism: error: rank 0 was killed before saving its record\n"
)


@pytest.mark.parametrize(
    ("markers", "tail", "outcome", "verdict"),
    [
        pytest.param(
            {"started": "8812345\n"},
            f"ranks_started 1\n{KILLED}",
            "lost",
            "inconclusive",
            id="started-held",
        ),
        pytest.param(
            {}, f"ranks_started 1\n{KILLED}", "lost", "inconclusive", id="started-lost"
        ),
        pytest.param(
            {"started": "8812345\n"},
            "ranks_started 0\nsrun: error: node-a: task 0: Killed\n",
            "not_started",
            "pass",
            id="no-rank",
        ),
    ],
)
def test_a_rank_that_started_keeps_its_attempt_lost_without_a_started_marker(
    tmp_path: Path, markers: dict[str, str], tail: str, outcome: str, verdict: str
) -> None:
    """Attempt 1 of a job exited 143 after its rank 0 started setup, with no
    record, and attempt 2 passed. Whether a purge or a failed stat left attempt 1
    without its `started` marker or not, its rank count shows that it ran, so it
    is `lost` and the plan verdict is inconclusive. With no rank started it ran
    no benchmark code, and the healthy retry passes the plan."""
    success = run(J1, 1)
    (tmp_path / "records").mkdir()
    (tmp_path / "records" / f"{success.run_id}.json").write_text(
        success.model_dump_json()
    )
    old = tmp_path / "jobs" / J1 / "attempts" / "1"
    latest = tmp_path / "jobs" / J1 / "attempts" / "2"
    files = {
        old: {**markers, "exit_code": "143\n", "log.tail": tail},
        latest: {
            "started": "8812346\n",
            "exit_code": "0\n",
            "log.tail": f"ranks_started 1\n/remote/records/{success.run_id}.json\n",
        },
    }
    for d, marks in files.items():
        d.mkdir(parents=True)
        for name, text in marks.items():
            (d / name).write_text(text)
    plan = PLAN.model_copy(
        update={"jobs": [PLAN.jobs[0].model_copy(update={"repeat": 1})]}
    )
    attempts = attempt_rows(tmp_path, campaign(job(exit_code=0)), "q1", [success])
    result = evaluate(plan, [success], lost=lost_by_job(attempts))
    assert (attempts[0].outcome, result.verdict) == (outcome, verdict)


MISSING = (
    "evidence missing: the attempt was submitted but left no marker, so it may have run"
)


@pytest.mark.parametrize(
    ("fields", "old", "outcome", "reason", "verdict"),
    [
        pytest.param(
            {"submitted": [1, 2]},
            {},
            "incomplete",
            MISSING,
            "inconclusive",
            id="purged",
        ),
        pytest.param(
            {"submitted": [2], "refused": [1]},
            {},
            "not_started",
            "submit refused",
            "pass",
            id="rejected",
        ),
        pytest.param(
            {"submitted": [2], "fenced": [1]},
            {},
            "not_started",
            FENCED,
            "pass",
            id="fenced",
        ),
        pytest.param(
            {"submitted": [1, 2], "fenced": [1]},
            {},
            "incomplete",
            MISSING,
            "inconclusive",
            id="purged-then-fenced",
        ),
        pytest.param(
            {"submitted": [2], "claimed": [1, 2], "fenced": [1]},
            {},
            "incomplete",
            CLAIMED_FENCED,
            "inconclusive",
            id="claimed-purged-then-fenced",
        ),
        pytest.param(
            {"submitted": [1, 2], "refused": [1]},
            {},
            "incomplete",
            MISSING,
            "inconclusive",
            id="purged-and-refused",
        ),
        pytest.param(
            {"submitted": [2]},
            {},
            "incomplete",
            REFUSAL_MISSING,
            "inconclusive",
            id="no-answer",
        ),
        pytest.param(
            {"submitted": [2], "submitting": [1]},
            {},
            "in_flight",
            None,
            "inconclusive",
            id="submit-unanswered",
        ),
        pytest.param(
            {"submitted": [2], "unresolved": [1]},
            {"cancel": ""},
            "incomplete",
            UNANSWERED,
            "inconclusive",
            id="unresolved-cancelled",
        ),
        pytest.param(
            {"submitted": [1, 2], "other_runs": ["2001"]},
            {},
            "in_flight",
            None,
            "inconclusive",
            id="older-run-live",
        ),
        pytest.param(
            {"submitted": [1, 2]},
            {"cancel": ""},
            "cancelled",
            "cancelled",
            "pass",
            id="cancelled-pending",
        ),
        pytest.param(
            {"submitted": None},
            {},
            "incomplete",
            REFUSAL_MISSING,
            "inconclusive",
            id="no-submitted-list",
        ),
    ],
)
def test_a_submitted_attempt_without_markers_keeps_the_plan_inconclusive(
    tmp_path: Path,
    fields: dict[str, Any],
    old: dict[str, str],
    outcome: str,
    reason: str | None,
    verdict: str,
) -> None:
    """Attempt 1 of J1 left no marker in the campaign dir and attempt 2 passed.
    When `submitted` lists attempt 1, the scheduler took it and a purge or an
    outside cancel took its evidence, so it may have run: `incomplete`, and the
    plan is inconclusive. `submitted` outranks `refused` and `fenced`: an
    attempt it lists too reads `incomplete`, as when a purge removed the dir of
    an attempt that the scheduler took before a later claim fenced it, or the
    dir of one whose call failed though a poll had read its `started` marker.
    An attempt that none of the three lists names may have gone out too, as one
    whose step timed out before the scheduler answered it, and so may one of a
    campaign.json whose null `submitted` says nothing of it: `incomplete`. An
    attempt in `submitting`, whose step still waits for the scheduler, and one
    whose run `other_runs` lists as still queued, read `in_flight`, and keep
    the plan inconclusive too, since either may still run and fail. An attempt
    with a `cancel` marker was cancelled, unless `unresolved` lists it, since
    no cancel stops a run that its unanswered scheduler call queues later."""
    ok = run(J1, 2)
    write(tmp_path / "records" / f"{ok.run_id}.json", ok.model_dump_json())
    for name, text in old.items():
        write(tmp_path / f"jobs/{J1}/attempts/1" / name, text)
    for name, text in {
        "exit_code": "0\n",
        "started": "78\n",
        "log.tail": f"ranks_started 1\nprism-out/records/{ok.run_id}.json\n",
    }.items():
        write(tmp_path / f"jobs/{J1}/attempts/2" / name, text)
    rows = attempt_rows(tmp_path, campaign(job(**fields)), "q1", [ok])
    plan = PLAN.model_copy(
        update={"jobs": [PLAN.jobs[0].model_copy(update={"repeat": 1})]}
    )
    result = evaluate(plan, [ok], lost=lost_by_job(rows, unknown=True))
    found = [r.reason for r in result.results if r.metric == "survivorship"]
    unknown = (
        f"lost attempt: job {J1} attempt 1 (outcome unknown): {reason or 'in flight'}"
    )
    assert (rows[0].outcome, rows[0].reason, result.verdict, found) == (
        outcome,
        reason,
        verdict,
        [] if verdict == "pass" else [unknown],
    )
