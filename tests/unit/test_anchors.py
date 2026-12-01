# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Plan anchors: job ids that change only for the anchor's two runs, which run
first and last, the anchor's validation and run profile, its canary and node
counts on a site, anchor records that leave cells and criteria, and the drift
and window of one campaign's anchor runs."""

import re
from datetime import timedelta
from typing import Any, Literal

import pytest
from support.dashboard import section
from support.records import T0, fio_top_bin_doc, make_phase, make_record

from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.plan.evaluate import Verdict, worst_verdict
from prism_bench.plan.expand import apply_profile, job_id_of, validate_plan
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.remote.campaign import canary_plan
from prism_bench.report import render_campaigns
from prism_bench.sites import check_node_counts
from prism_bench.sites.profile import parse_site
from prism_bench.stats import FIO_TOP_BIN_EDGE_NS as EDGE
from prism_bench.summary import (
    AnchorRow,
    AnchorState,
    CampaignRow,
    anchor_drift,
    anchor_rows,
    build_summary,
    outside_window,
)

SECOND = 10**9
SLEEP = {"scenario": "selftest.sleep", "params": {"ops": 10}, "target": "fs"}
ANCHOR = {**SLEEP, "ranks": 1}
SITE = parse_site(
    {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"fs": "/mnt/fs", "other": "/mnt/other"},
        "launch": {"command": "srun {prism}", "ranks_per_node": 8},
        "limits": {"max_nodes": 1, "max_job_minutes": 30, "max_node_hours": 2},
    }
)


def plan(
    anchor: dict[str, Any] | None = ANCHOR, *jobs: dict[str, Any]
) -> QualificationPlan:
    """A plan on targets fs and other, with `jobs`, else one `selftest.sleep` job
    `s` at 1 rank, and `anchor`."""
    return QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "t",
            "intent": "t",
            "targets": {"fs": "/mnt/fs", "other": "/mnt/other"},
            "jobs": list(jobs) or [{"name": "s", **SLEEP, "ranks": 1}],
            "anchor": anchor,
        }
    )


def record(job_id: str, minute: int, ops: int = 10, ok: bool = True) -> RunRecord:
    """A `selftest.sleep` record of `job_id` that ran `ops` ops in 1 s, starting
    `minute` minutes after T0, `failed` with an IO error unless `ok`."""
    return make_record(
        make_phase([(0, SECOND, 0, ops)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        job_id=job_id,
        run_id=f"selftest.sleep-20261001T12{minute:02d}00Z-00000000",
        started_at=T0 + timedelta(minutes=minute),
        path="/mnt/fs",
        status="ok" if ok else "failed",
        error=None if ok else ErrorInfo(kind=ErrorKind.IO_ERROR, message="x", rank=0),
    )


def test_job_id_without_anchor_unchanged() -> None:
    """A job keeps the id it had before plans had anchors, and each anchor run
    hashes which run it is."""
    ids = [
        job_id_of("selftest.sleep", {"ops": 10}, "fs", 1, 0, anchor=at)
        for at in (None, "start", "end")
    ]
    assert ids == ["e4f0adf9fca0", "aa4725e5831d", "1eefcd79adde"]


def test_anchor_order() -> None:
    """The anchor runs before the first repeat of every job and after the last,
    on its own target, at repeat index 0."""
    jobs = expand(
        plan(
            {**ANCHOR, "target": "other"},
            {"name": "a", **SLEEP, "ranks": 1, "repeat": 2},
            {"name": "b", **SLEEP, "ranks": 2, "repeat": 2},
        )
    )
    assert [(p.job, p.spec.anchor, p.spec.repeat_index) for p in jobs] == [
        ("anchor-start", "start", 0),
        ("a", None, 0),
        ("b", None, 0),
        ("a", None, 1),
        ("b", None, 1),
        ("anchor-end", "end", 0),
    ]
    assert [jobs[0].spec.target, jobs[-1].spec.target] == ["/mnt/other"] * 2
    assert jobs[1].spec.job_id == "e4f0adf9fca0"


@pytest.mark.parametrize(
    ("anchor", "jobs", "site", "errors"),
    [
        pytest.param(
            {**ANCHOR, "scenario": "x.y"},
            [],
            None,
            [("anchor.scenario", "unknown scenario 'x.y'")],
            id="scenario",
        ),
        pytest.param(
            {**ANCHOR, "target": "nope"},
            [],
            None,
            [("anchor.target", "no target named 'nope'")],
            id="target",
        ),
        pytest.param(
            {**ANCHOR, "params": {"ops": 0, "bogus": 1}},
            [],
            None,
            [
                ("anchor.params.ops", "Input should be greater than 0"),
                ("anchor.params.bogus", "unknown parameter 'bogus' for selftest.sleep"),
            ],
            id="params",
        ),
        pytest.param(
            {**ANCHOR, "scenario": "coord.pingpong", "params": {}, "ranks": 3},
            [],
            None,
            [
                (
                    "anchor.ranks",
                    (
                        "coord.pingpong needs an even world size, got 3; launch an "
                        "even number of ranks, at least 2"
                    ),
                )
            ],
            id="world",
        ),
        pytest.param(
            {**ANCHOR, "scenario": "coord.pingpong", "params": {}, "ranks": 2},
            [],
            SITE,
            [
                (
                    "anchor.ranks",
                    (
                        "pairing=cross_node needs at least 2 nodes, the job has 1; "
                        "set pairing=same_node"
                    ),
                )
            ],
            id="nodes",
        ),
        pytest.param(
            ANCHOR,
            [{"name": "anchor-end", **SLEEP, "ranks": 2}],
            None,
            [("jobs[0].name", "the name anchor-end is reserved for the plan's anchor")],
            id="reserved",
        ),
        pytest.param(
            None, [{"name": "anchor-end", **SLEEP, "ranks": 2}], None, [], id="free"
        ),
    ],
)
def test_anchor_validation(
    anchor: dict[str, Any] | None,
    jobs: list[dict[str, Any]],
    site: Any,
    errors: list[tuple[str, str]],
) -> None:
    """Each anchor error is located at its field, and a job may take an anchor
    run's name only in a plan without an anchor."""
    got = validate_plan(plan(anchor, *jobs), site)
    assert got == [{"loc": loc, "msg": msg} for loc, msg in errors]


def test_profile_reaches_anchor() -> None:
    """The quick profile adds `duration_s` to the anchor's params, and a param the
    anchor names keeps its value."""
    lock = {**ANCHOR, "scenario": "coord.lock", "params": {}}
    assert (
        apply_profile(plan(lock), "quick").anchor
        == plan({**lock, "params": {"duration_s": 30}}).anchor
    )
    named = {**lock, "params": {"duration_s": 5}}
    assert apply_profile(plan(named), "quick").anchor == plan(named).anchor


def test_anchor_node_count_on_site() -> None:
    """An anchor wider than the site's node limit is an error at `anchor.ranks`."""
    doc = plan({**ANCHOR, "ranks": 16})
    with pytest.raises(UsageError) as err:
        check_node_counts(SITE, doc, expand(doc, SITE))
    assert (err.value.message, err.value.details) == (
        "plan has 1 error on site c1",
        [{"loc": "anchor.ranks", "msg": "needs 2 nodes, site limit is 1"}],
    )


def test_canary_covers_anchor_target() -> None:
    """The anchor's target, which no job uses, gets a canary."""
    canary = canary_plan(plan({**ANCHOR, "target": "other"}), SITE)
    assert [j.target for j in canary.jobs] == ["other", "fs"]


SLEEP_CRITERION = {
    "job": "s",
    "phase": "sleep",
    "metric": "ops_per_s",
    "op": ">=",
    "value": 5,
    "unit": "ops/s",
    "aggregate": "median",
    "timing": "any",
}
BROKEN = SemanticsCheck(
    property="atomic_replace", promised=True, checked=10, violations=1, example=None
)
MISMATCH = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="read back wrong", rank=0)
LOST = ErrorInfo(kind=ErrorKind.RANK_LOST, message="lost rank 1", rank=1)


def test_criteria_judge_only_the_jobs_records() -> None:
    """A criterion judges only the job's records, so the anchor's runs, each
    `ok` at another rate, change no observed value."""
    doc = QualificationPlan.model_validate(
        {**plan().model_dump(by_alias=True), "criteria": [SLEEP_CRITERION]}
    )
    records = [
        record("aa4725e5831d", 0, 1),
        record("e4f0adf9fca0", 1),
        record("1eefcd79adde", 2, 1),
    ]
    verdict = evaluate(doc, records)
    assert verdict.verdict == "pass"
    assert [(r.job, r.metric, r.observed) for r in verdict.results] == [
        ("s", "ops_per_s", 10.0)
    ]


@pytest.mark.parametrize(
    ("start", "results"),
    [
        ({}, []),
        (
            {"status": "failed", "error": MISMATCH},
            [
                ("anchor-start", "records", "inconclusive", "run failed"),
                ("anchor-start", "verify", "fail", "verify mismatch"),
            ],
        ),
        (
            {"status": "failed", "semantics": [BROKEN]},
            [
                ("anchor-start", "records", "inconclusive", "run failed"),
                (
                    "anchor-start",
                    "semantics",
                    "fail",
                    "promised property violated",
                ),
            ],
        ),
        (
            {"status": "failed", "error": LOST, "findings_complete": False},
            [
                ("anchor-start", "records", "inconclusive", "run failed"),
                (
                    "anchor-start",
                    "verify",
                    "inconclusive",
                    "unsettled: job aa4725e5831d: rank_lost: lost rank 1",
                ),
            ],
        ),
        (None, [("anchor-start", "records", "inconclusive", "missing record")]),
    ],
    ids=["healthy", "mismatch", "violation", "unsettled", "no-record"],
)
def test_anchor_runs_take_the_built_in_checks(
    start: dict[str, Any] | None,
    results: list[tuple[str, str, Verdict, str]],
) -> None:
    """The anchor runs on a plan target, so its runs take the built-in checks of
    every plan job: data that read back wrong or a broken promise fails the
    plan, and a run without an `ok` record, or one that lacks findings of its
    run, leaves it inconclusive, even when the job itself passes."""
    doc = QualificationPlan.model_validate(
        {**plan().model_dump(by_alias=True), "criteria": [SLEEP_CRITERION]}
    )
    records = [record("e4f0adf9fca0", 1), record("1eefcd79adde", 2)]
    if start is not None:
        records.append(record("aa4725e5831d", 0).model_copy(update=start))
    verdict = evaluate(doc, records)
    assert [
        (r.job, r.metric, r.verdict, r.reason) for r in verdict.results if r.job != "s"
    ] == results
    assert verdict.verdict == worst_verdict(r[2] for r in results)


def test_anchor_records_leave_cells() -> None:
    """The anchor's records stay in `runs` under their job names and in the gate
    of plan jobs, and no phase or cell holds them, so the job's cell has its one
    repeat."""
    records = [record("aa4725e5831d", 0, 4), record("e4f0adf9fca0", 1)]
    summary = build_summary(records, plan())
    assert [(r.job, r.selected) for r in summary.runs] == [
        ("anchor-start", True),
        ("s", True),
    ]
    assert [(c.scenario, c.repeats) for c in summary.cells] == [("selftest.sleep", 1)]
    assert [p.job_id for p in summary.phases] == ["e4f0adf9fca0"]
    assert [m["job"] for m in summary.missing_jobs] == ["anchor-end"]
    [jobs] = [g for g in summary.gates if g.gate == "plan jobs have an ok record"]
    assert (jobs.passed, jobs.total) == (2, 3)


def anchor(
    at: Literal["start", "end"],
    ops_per_s: float | None,
    p50_ms: float | None,
    minute: int = 0,
) -> AnchorRow:
    """The anchor row of run `at` of campaign q1, `ok` with `ops_per_s` and a p50
    of `p50_ms`, else, with neither, `failed`, its record starting `minute`
    minutes after T0 and running 1 s."""
    started = T0 + timedelta(minutes=minute)
    return AnchorRow(
        campaign="q1",
        at=at,
        job_id=at,
        run_id=at,
        status="failed" if ops_per_s is None else "ok",
        started_at=started,
        finished_at=started + timedelta(seconds=1),
        phase=None if ops_per_s is None else "stat",
        ops_per_s=ops_per_s,
        latency_p50_ns=None if p50_ms is None else round(p50_ms * 10**6),
    )


def test_anchor_checks_reach_the_posix_gate() -> None:
    """The job's `ok` record held its promised check, and the anchor's start
    run, also `ok`, broke its own. Both checks stay in `semantics`, so the gate
    `POSIX promises held` fails on 1 of 2, and no cell holds the anchor's
    record."""
    held = BROKEN.model_copy(update={"violations": 0})
    records = [
        record("aa4725e5831d", 0).model_copy(update={"semantics": [BROKEN]}),
        record("e4f0adf9fca0", 1).model_copy(update={"semantics": [held]}),
    ]
    summary = build_summary(records, plan())
    assert [(c.job, c.property, c.violations) for c in summary.semantics] == [
        ("anchor-start", "atomic_replace", 1),
        ("s", "atomic_replace", 0),
    ]
    [gate] = [g for g in summary.gates if g.gate == "POSIX promises held"]
    assert (gate.state, gate.passed, gate.total) == ("fail", 1, 2)
    assert [(c.scenario, c.repeats) for c in summary.cells] == [("selftest.sleep", 1)]


@pytest.mark.parametrize(
    ("start", "end", "drift", "state"),
    [
        ((1000, 1.0), (780, 1.0), 1.282051, "drifted"),
        ((1000, 1.0), (800, 1.0), 1.25, "ok"),
        ((1000, 1.0), (820, 1.0), 1.219512, "ok"),
        ((1000, 1.0), (900, 1.3), 1.3, "drifted"),
        ((1000, 1.0), (0, None), None, "unknown"),
        ((1000, 1.0), (None, None), None, "unknown"),
    ],
    ids=["drifted", "boundary", "within", "p50", "no-ops", "failed-end"],
)
def test_anchor_drift_literal(
    start: tuple[float | None, float | None],
    end: tuple[float | None, float | None],
    drift: float | None,
    state: str,
) -> None:
    """The drift is the larger ratio of the rates or of the p50s, and only a
    drift above 1.25 drifts."""
    got, got_state, bound = anchor_drift([anchor("start", *start), anchor("end", *end)])
    assert (None if got is None else round(got, 6), got_state, bound) == (
        drift,
        state,
        False,
    )


def test_no_anchor_no_drift() -> None:
    assert anchor_drift([]) == (None, "none", False)


def test_anchor_rows_without_records() -> None:
    """A campaign without anchor records gives both rows with no record."""
    rows = anchor_rows("q1", None, expand(plan()), [])
    assert [(r.at, r.job_id, r.run_id, r.ops_per_s) for r in rows] == [
        ("start", "aa4725e5831d", None, None),
        ("end", "1eefcd79adde", None, None),
    ]


def test_anchor_rows_read_the_record_that_counts() -> None:
    """Each anchor row reads its job's latest `ok` record before a later failed
    one, and takes no phase values from a failed record."""
    records = [
        record("aa4725e5831d", 0, 4),
        record("aa4725e5831d", 1, 5, ok=False),
        record("1eefcd79adde", 9, 4, ok=False),
    ]
    rows = anchor_rows("q1", None, expand(plan()), records)
    assert [(r.at, r.status, r.phase, r.ops_per_s, r.latency_p50_ns) for r in rows] == [
        ("start", "ok", "sleep", 4.0, 250_000_000),
        ("end", "failed", None, None, None),
    ]
    assert rows[0].run_id == "selftest.sleep-20261001T120000Z-00000000"


def campaign(name: str, state: AnchorState, drift: float | None = None) -> CampaignRow:
    return CampaignRow(
        name=name,
        nonce=None,
        records=4,
        attempts=4,
        lost=0,
        not_started=0,
        max_job_minutes=30,
        verdict="pass",
        anchor_drift=drift,
        anchor_state=state,
        outside_window=0,
    )


def test_anchor_gate_and_finding() -> None:
    """The gate counts the campaigns with an anchor and passes only `ok` ones, and
    only a drifted campaign is a finding, with each ratio its runs know."""
    rows = [
        campaign("q1", "ok", 1.1),
        campaign("q2", "drifted", 1.5),
        campaign("q3", "unknown"),
        campaign("q4", "none"),
    ]
    anchors = [
        anchor("start", 10, 100).model_copy(update={"campaign": "q2"}),
        anchor("end", 15, None).model_copy(update={"campaign": "q2"}),
    ]
    summary = build_summary([], campaigns=rows, anchors=anchors)
    gate = summary.gates[-1]
    assert (gate.gate, gate.state, gate.passed, gate.total, gate.detail) == (
        "anchors within 1.25x",
        "warn",
        1,
        3,
        "2 drifted or unknown",
    )
    found = [(f.title, f.detail) for f in summary.findings if f.kind == "anchor drift"]
    assert found == [("1 campaign drifted between its anchors", "q2: op rate 1.50x")]
    plain = build_summary([], campaigns=[campaign("q4", "none")])
    assert all(g.gate != "anchors within 1.25x" for g in plain.gates)


@pytest.fixture
def fio_anchors() -> list[AnchorRow]:
    fio = RunRecord.model_validate(fio_top_bin_doc())
    planned = expand(
        plan({"scenario": "fio.job", "target": "fs", "ranks": 1, "params": fio.params})
    )
    records = []
    for job in planned:
        at = job.spec.anchor
        if at is None:
            continue
        phase = fio.phases[0].model_copy(
            update={"ops_per_s": 100.0 if at == "start" else 150.0}
        )
        records.append(
            fio.model_copy(
                update={
                    "job_id": job.spec.job_id,
                    "run_id": f"{fio.run_id}-{at}",
                    "phases": [phase],
                }
            )
        )
    return anchor_rows("q1", None, planned, records)


def test_fio_anchor_drift_finding(fio_anchors: list[AnchorRow]) -> None:
    summary = build_summary(
        [], campaigns=[campaign("q1", "drifted", 1.5)], anchors=fio_anchors
    )
    assert [f.detail for f in summary.findings if f.kind == "anchor drift"] == [
        "q1: op rate 1.50x"
    ]
    assert anchor_drift(fio_anchors) == (1.5, "drifted", False)


@pytest.mark.parametrize(
    ("bound_at", "exact_p50_ns", "expected", "drift_cell", "findings", "evidence_cell"),
    [
        pytest.param(
            "start",
            2_000_000_000,
            (8.522825728, "drifted", True),
            "at least 8.52x drifted",
            ["q1: op rate 1.00x, p50 at least 8.52x"],
            "at least 8.52x drifted",
            id="crossing-start",
        ),
        pytest.param(
            "end",
            2_000_000_000,
            (8.522825728, "drifted", True),
            "at least 8.52x drifted",
            ["q1: op rate 1.00x, p50 at least 8.52x"],
            "at least 8.52x drifted",
            id="crossing-end",
        ),
        pytest.param(
            "start",
            15_000_000_000,
            (1.0, "ok", False),
            "1.00x ok",
            [],
            "1.00x ok",
            id="below-threshold",
        ),
    ],
)
def test_fio_anchor_drift_with_one_bound(
    fio_anchors: list[AnchorRow],
    bound_at: Literal["start", "end"],
    exact_p50_ns: int,
    expected: tuple[float, AnchorState, bool],
    drift_cell: str,
    findings: list[str],
    evidence_cell: str,
) -> None:
    anchors = [
        r.model_copy(
            update={
                "ops_per_s": 100.0,
                "latency_p50_ns": EDGE if r.at == bound_at else exact_p50_ns,
                "latency_open_from_ns": EDGE if r.at == bound_at else None,
            }
        )
        for r in fio_anchors
    ]
    result = anchor_drift(anchors)
    assert result == expected
    drift, state, bound = result
    row = campaign("q1", state, drift).model_copy(
        update={"anchor_drift_lower_bound": bound}
    )
    summary = build_summary([], campaigns=[row], anchors=anchors)
    _, header, cells, *_ = render_campaigns(summary).splitlines()
    assert (
        cells[header.index("anchors") : header.index("outside")].strip() == drift_cell
    )
    assert [f.detail for f in summary.findings if f.kind == "anchor drift"] == findings
    evidence = section(render_evidence(summary), "Survivorship")
    first_table = evidence.split("</table>", 1)[0]
    assert f"<td>{evidence_cell}</td>" in first_table


def test_fio_anchor_text_table(fio_anchors: list[AnchorRow]) -> None:
    summary = build_summary(
        [], campaigns=[campaign("q1", "drifted", 1.5)], anchors=fio_anchors
    )
    table = render_campaigns(summary).split("\nanchors\n", 1)[1]
    header, *rows = table.strip().splitlines()
    p50_column = header.index("p50")
    assert [r[p50_column:] for r in rows] == ["at least 17.0 s", "at least 17.0 s"]


def test_fio_anchor_evidence_table(fio_anchors: list[AnchorRow]) -> None:
    summary = build_summary(
        [], campaigns=[campaign("q1", "drifted", 1.5)], anchors=fio_anchors
    )
    evidence = section(render_evidence(summary), "Survivorship")
    table = evidence.split("<h3>Anchors</h3>", 1)[1]
    assert re.findall(r"<td>([^<]*)</td></tr>", table) == [
        "at least 17.0 s",
        "at least 17.0 s",
    ]


def test_outside_window() -> None:
    """Plan records that started before the start anchor finished or after the
    end anchor started count, records inside the window and the anchor's own
    records do not, and with an anchor run missing its side has no bound."""
    rows = [anchor("start", 10, 100, 0), anchor("end", 10, 100, 9)]
    records = [
        record("e4f0adf9fca0", 0),
        record("e4f0adf9fca0", 5),
        record("e4f0adf9fca0", 10),
        record("aa4725e5831d", 0),
        record("1eefcd79adde", 10),
        record("cccccccccccc", 10),
    ]
    planned = expand(plan())
    assert outside_window(rows, planned, records) == 2
    no_start = [anchor("start", None, None, 0).model_copy(update={"finished_at": None})]
    assert outside_window([*no_start, rows[1]], planned, records) == 1
    assert outside_window([], planned, records) == 0
