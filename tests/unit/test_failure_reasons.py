# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Why a system has no point, and which repeats failed, as the pages word it from
synthetic records: a skip reads its message cut short, the tooltip of each
failure and cut skip holds the whole message, a skip stays a skip on the
scoreboard strip whatever its message says, an axis panel takes its reasons
from its own placements and held values, and a cell whose repeats partly failed
says how many on the graphs page, the run page, and the side-by-side rows."""

from datetime import timedelta
from typing import Any, Literal

import pytest
from support.records import T0, make_phase, make_record
from test_plan_evaluate import LOCAL_SITE
from test_replication import ROW
from test_run_page import sweep_by_twos

from prism_bench.dashboard import graphs_page
from prism_bench.dashboard.chart_rules import (
    ChartSpec,
    RowSpec,
    card_parts,
    missing_reasons,
    part_charts,
    parts_of,
    reason_messages,
    systems_of,
)
from prism_bench.dashboard.common import judged_rate, side_cells, targets
from prism_bench.dashboard.compare_page import compare_view
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.plan import QualificationPlan, expand
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.sites.profile import MountSpec
from prism_bench.summary import (
    AttemptRow,
    CampaignJobs,
    CampaignRow,
    Outcome,
    Summary,
    build_summary,
)

SECOND = 10**9
LONG = "conda package demo-1.0-py310_0.conda is missing from the package cache"


def rec(
    hour: int,
    scenario: str,
    phase: str,
    ranks: int,
    nodes: int,
    *,
    params: dict[str, Any] | None = None,
    path: str = "/mnt/a",
    fs: str = "nfs4",
    status: Literal["ok", "failed", "skipped"] = "ok",
    kind: ErrorKind = ErrorKind.IO_ERROR,
    message: str = "disk full",
    job: str | None = None,
) -> RunRecord:
    """A `scenario` record of plan job `job` on `fs` at `path` of `ranks` ranks
    spread evenly over `nodes` nodes, each rank doing 4 ops of phase `phase` in
    1 s, started `hour` hours after T0, with error `kind` and `message` unless it
    is ok."""
    start = T0 + timedelta(hours=hour)
    per = ranks // nodes
    return make_record(
        make_phase(
            [(i // per, SECOND, 0, 4) for i in range(ranks)],
            name=phase,
            started_at=start,
        ),
        scenario=scenario,
        params=params or {},
        job_id=job,
        started_at=start,
        path=path,
        fs_type=fs,
        status=status,
        error=None if status == "ok" else ErrorInfo(kind=kind, message=message, rank=0),
    )


def copy(hour: int, method: str, ranks: int, nodes: int, **kw: Any) -> RunRecord:
    return rec(
        hour,
        "workflow.copy_tree",
        "copy",
        ranks,
        nodes,
        params={"method": method},
        **kw,
    )


def test_skip_reads_its_message_cut_short_and_the_tooltip_holds_it_whole() -> None:
    """A skip names its message, not its error kind, cut to 40 characters with
    the space at the cut dropped, and a failure keeps its kind. The tooltip map holds the first failure's message
    and the whole message of a cut skip, and nothing for a skip shown whole."""
    skip = {"status": "skipped", "kind": ErrorKind.MISSING_DEPENDENCY}
    summary = build_summary(
        [
            copy(0, "copy", 2, 2, **skip, message=LONG),
            copy(1, "reflink", 2, 2, **skip, message="reflink not supported on nfs4"),
            copy(2, "hardlink", 2, 2, status="failed"),
            copy(3, "hardlink", 2, 2, status="failed", message="disk full again"),
        ]
    )
    (target,) = {r.target_label for r in summary.runs}
    cut = "skipped: conda package demo-1.0-py310_0.conda is…"
    assert missing_reasons(summary, "workflow.copy_tree", "2r·2n") == {
        target: f"failed: io_error, {cut}, skipped: reflink not supported on nfs4"
    }
    assert reason_messages(summary) == {
        "workflow.copy_tree": {target: {"failed: io_error": "disk full", cut: LONG}}
    }


def test_skip_whose_message_says_failed_marks_the_strip_skipped() -> None:
    """b's one record at 2r·2n was skipped with a message that holds the word
    `failed`, so its scoreboard strip marks that placement skipped."""
    records = [rec(i, "metadata.create", "create", 2, 2) for i in range(3)]
    records.append(
        rec(
            3,
            "metadata.create",
            "create",
            2,
            2,
            path="/mnt/b",
            status="skipped",
            kind=ErrorKind.MISSING_DEPENDENCY,
            message="mount failed",
        )
    )
    summary = build_summary(records)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    view = graphs_page.graphs_view(runs, summary, "t")
    (row,) = [
        r for r in view.overview.boards["2r·2n"] if r.benchmark == "metadata.create"
    ]
    assert {(c.system, c.reason, tuple(c.strip)) for c in row.cells} == {
        ("nfs4:/mnt/a", None, ("solid",)),
        ("nfs4:/mnt/b", "skipped: mount failed", ("skipped",)),
    }


def test_axis_panel_takes_reasons_from_its_own_placements_and_held_values() -> None:
    """a copies by every method on 1 node and b copies on 2 nodes, so each Pack
    panel of the scale charts lacks one system. b's reflink skip on 1 node holds
    another method than the held `copy`, and its failed copy sits on 2 nodes, so
    the 1-node panel names neither and says where b's cells are not. A panel whose
    every point is under its floor never says `no cell` of a system it holds. b's
    planned job at 8 ranks, which left no record, sits in neither panel, so
    neither reads `missing record`."""
    records = [
        copy(i, m, 4, 1) for i, m in enumerate(("copy", "copy_file_range", "reflink"))
    ]
    records += [
        copy(3, "hardlink", 4, 1),
        *(copy(4 + i, "copy", 2, 2, path="/mnt/b", fs="lustre") for i in range(3)),
        copy(7, "reflink", 4, 1, path="/mnt/b", fs="lustre", status="skipped"),
        copy(8, "copy", 2, 2, path="/mnt/b", fs="lustre", status="failed"),
    ]
    planned = {
        "job_id": "b8",
        "job": "b8",
        "repeat_index": 0,
        "scenario": "workflow.copy_tree",
        "target": "lustre:/mnt/b",
        "ranks": 8,
        "params": {"method": "copy"},
    }
    summary = build_summary(records).model_copy(update={"missing_jobs": [planned]})
    found = {
        (c.id.rsplit(":", 1)[1], tuple(c.coverage.reasons.items()))
        for c in charts(summary, "workflow.copy_tree")
        if c.panel == "pack"
    }
    assert found == {
        ("pack1", (("lustre:/mnt/b", "no cell at 4r·1n"),)),
        ("pack2", (("nfs4:/mnt/a", "no cell at 2r·2n"),)),
        (
            "pack1",
            (("lustre:/mnt/b", "no cell at 4r·1n"), ("nfs4:/mnt/a", "no record")),
        ),
        (
            "pack2",
            (
                ("lustre:/mnt/b", "failed: io_error"),
                ("nfs4:/mnt/a", "no cell at 2r·2n"),
            ),
        ),
    }


def charts(summary: Summary, benchmark: str) -> list[Any]:
    systems = systems_of(targets(summary))
    return [
        c
        for part, found in card_parts(parts_of(summary)[benchmark]).items()
        for c in part_charts(benchmark, part, found, systems, summary)
    ]


def test_partly_failed_cell_says_how_many_repeats_failed() -> None:
    """a's cell holds 4 good repeats, the last a retry of a failed attempt, and 1
    failed one: its graphs page mark and run page point name `1 of 5 repeats
    failed: io_error`, not counting the superseded attempt, and stay solid, and
    the side-by-side row against b gives the caveat among a's reasons."""
    records = [rec(i, "metadata.create", "create", 1, 1) for i in range(3)]
    records += [
        rec(3, "metadata.create", "create", 1, 1, job="j", status="failed"),
        rec(4, "metadata.create", "create", 1, 1, job="j"),
        rec(5, "metadata.create", "create", 1, 1, status="failed"),
        *(
            rec(6 + i, "metadata.create", "create", 1, 1, path="/mnt/b")
            for i in range(3)
        ),
    ]
    summary = build_summary(records)
    lost = "1 of 5 repeats failed: io_error"
    marks = {
        (s.system, lost in p.caveats, p.hollow)
        for c in charts(summary, "metadata.create")
        for s in c.series
        for p in s.points
    }
    assert marks == {("nfs4:/mnt/a", True, False), ("nfs4:/mnt/b", False, False)}
    (run,) = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    (bench,) = run_view(run).benchmarks
    assert {(lost in p.caveats, p.solid) for p in bench.parts[0].points} == {
        (True, True),
        (False, True),
    }
    assert [
        side_cells(r, summary, ())[-1] for r in summary.comparisons if judged_rate(r)
    ] == [f"nfs4:/mnt/a: {lost}"]


def _attempt(
    campaign: str,
    job_id: str,
    number: int,
    outcome: Outcome,
    reason: str,
    run_id: str | None = None,
    *,
    target: str | None = "nfs4:/mnt/a",
) -> AttemptRow:
    return AttemptRow(
        campaign=campaign,
        job_id=job_id,
        job=job_id,
        target_label=target,
        role="plan",
        attempt=number,
        outcome=outcome,
        reason=reason,
        run_id=run_id,
        exit_code=None,
    )


def _create_records_and_attempts() -> tuple[list[RunRecord], list[AttemptRow]]:
    records = [
        rec(i, "metadata.create", "create", 1, 1, job=f"ja{i + 1}") for i in range(3)
    ] + [
        rec(i + 3, "metadata.create", "create", 1, 1, path="/mnt/b", job=f"jb{i + 1}")
        for i in range(3)
    ]
    attempts = [
        _attempt("c1", "ja1", 1, "lost", "time limit"),
        _attempt("c2", "ja1", 1, "lost", "time limit"),
        _attempt("c2", "ja1", 2, "ok", "retry passed", records[0].run_id),
        _attempt("c1", "ja2", 1, "incomplete", "log tail not fetched"),
        _attempt("c1", "ja2", 2, "ok", "retry passed"),
        _attempt("c1", "ja3", 1, "cancelled", "cancelled by user"),
        _attempt("c1", "ja3", 2, "not_started", "no rank started"),
        _attempt("c1", "ja3", 3, "ok", "retry passed"),
        _attempt("c1", "jz", 1, "lost", "time limit"),
    ]
    return records, attempts


def test_solid_points_name_attempt_history_of_their_jobs() -> None:
    """Solid points and side-by-side reasons name lost and unknown attempts of
    their jobs across campaigns. Cancelled, unstarted, and unrelated attempts
    add nothing to the caveats.
    """
    records, attempts = _create_records_and_attempts()
    summary = build_summary(records, attempts=attempts)
    (run,) = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    (bench,) = run_view(run).benchmarks
    view = graphs_page.graphs_view([run], summary, "t")
    (row,) = [
        row
        for row in view.overview.boards["1r·1n"]
        if row.benchmark == "metadata.create"
    ]
    caveat = "2 lost attempts, 1 attempt of unknown outcome"
    marks = {
        (s.system, tuple(p.caveats), p.hollow)
        for c in charts(summary, "metadata.create")
        for s in c.series
        for p in s.points
    }
    assert marks == {("nfs4:/mnt/a", (caveat,), False), ("nfs4:/mnt/b", (), False)}
    assert {c.system: c.tip for c in row.cells} == {
        "nfs4:/mnt/a": f"4–4, 3 repeats, {caveat}",
        "nfs4:/mnt/b": "4–4, 3 repeats",
    }
    assert {(p.at["target"], p.caveats, p.solid) for p in bench.parts[0].points} == {
        ("nfs4:/mnt/a", caveat, True),
        ("nfs4:/mnt/b", "", True),
    }
    assert [
        side_cells(r, summary, ())[-1] for r in summary.comparisons if judged_rate(r)
    ] == ["nfs4:/mnt/a: 2 lost attempts, 1 attempt of unknown outcome"]


@pytest.mark.parametrize("fsync_dir", [True, False], ids=["other-work", "own-work"])
def test_side_by_side_reasons_name_only_attempts_of_the_cells_work(
    fsync_dir: bool,
) -> None:
    """A side's ok record names a campaign job's lost attempt when it ran
    the job's work. Changing directory fsync leaves the job missing.
    """
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "create",
            "intent": "Measure creates without a directory fsync.",
            "targets": {"a": "/mnt/a"},
            "jobs": [
                {
                    "name": "create",
                    "scenario": "metadata.create",
                    "target": "a",
                    "ranks": 1,
                    "params": {"files_per_rank": 4},
                }
            ],
        }
    )
    site = LOCAL_SITE.model_copy(update={"mounts": {"a": MountSpec(path="/mnt/a")}})
    jobs = expand(plan, site)
    (job,) = jobs
    params = {"files_per_rank": 4, "fsync_dir": fsync_dir}
    a = rec(0, "metadata.create", "create", 1, 1, params=params, job=job.spec.job_id)
    b = rec(1, "metadata.create", "create", 1, 1, params=params, path="/mnt/b")
    summary = build_summary(
        [a, b],
        attempts=[
            _attempt("c1", job.spec.job_id, 1, "lost", "time limit", target=None)
        ],
        campaign_jobs=[CampaignJobs("c1", site, jobs, None, {a.run_id})],
    )
    assert [(m["job"], m["target"], m["records"]) for m in summary.missing_jobs] == (
        [("create", "nfs4:/mnt/a", [])] if fsync_dir else []
    )
    assert [
        side_cells(r, summary, ())[-1] for r in summary.comparisons if judged_rate(r)
    ] == (["-"] if fsync_dir else ["nfs4:/mnt/a: 1 lost attempt"])


def test_dossier_numbers_notes_name_each_jobs_campaigns() -> None:
    """A numbers row links one note per job with lost or unknown attempts.
    Each note gives the attempt campaigns and time limits, and names the
    counted record's campaign when an attempt names that record.
    """
    records, attempts = _create_records_and_attempts()
    summary = build_summary(
        records,
        attempts=attempts,
        campaigns=[
            CampaignRow(name="c1", **(ROW | {"max_job_minutes": 7})),
            CampaignRow(name="c2", **(ROW | {"max_job_minutes": 9})),
        ],
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    (bench,) = graphs_page.graphs_view(runs, summary, "t").benchmarks
    (part,) = bench.parts
    assert {
        row.system: row.model_dump().get("attempt_notes") for row in part.numbers
    } == {
        "nfs4:/mnt/a": [
            {
                "text": (
                    "job ja1: lost in c1 attempt 1 (7 min limit, placement unknown); "
                    "lost in c2 attempt 1 (9 min limit, placement unknown); "
                    "counted record from c2 (9 min limit, placement unknown)"
                ),
                "href": "../evidence.html#job-ja1",
            },
            {
                "text": (
                    "job ja2: outcome unknown in c1 attempt 1 "
                    "(7 min limit, placement unknown); "
                    "counted record from an unknown campaign"
                ),
                "href": "../evidence.html#job-ja2",
            },
        ],
        "nfs4:/mnt/b": [],
    }


def test_dossier_attempt_note_for_failed_repeat_omits_counted_record() -> None:
    """A failed repeat's Dossier note lists its lost attempt without a counted record."""
    records = [
        *(rec(i, "metadata.create", "create", 1, 1) for i in range(3)),
        rec(3, "metadata.create", "create", 1, 1, status="failed", job="jf"),
    ]
    summary = build_summary(
        records,
        attempts=[_attempt("c1", "jf", 1, "lost", "time limit")],
        campaigns=[CampaignRow(name="c1", **(ROW | {"max_job_minutes": 7}))],
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    (bench,) = graphs_page.graphs_view(runs, summary, "t").benchmarks
    (part,) = bench.parts
    (row,) = [r for r in part.numbers if r.system == "nfs4:/mnt/a"]
    assert row.model_dump().get("attempt_notes") == [
        {
            "text": "job jf: lost in c1 attempt 1 (7 min limit, placement unknown)",
            "href": "../evidence.html#job-jf",
        }
    ]


def test_failed_record_gap_names_its_unknown_attempt() -> None:
    """The rail, scoreboard, and Dossier add an unknown attempt of a failed job
    to the failure reason at its placement.
    """
    records = [
        rec(0, "metadata.create", "create", 1, 1, status="failed", job="jf"),
        *(
            rec(i, "metadata.create", "create", 1, 1, path="/mnt/b")
            for i in range(1, 4)
        ),
    ]
    summary = build_summary(
        records,
        attempts=[_attempt("c1", "jf", 1, "incomplete", "log tail not fetched")],
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    view = graphs_page.graphs_view(runs, summary, "t")
    rail = next(r for r in view.overview.rail if r.name == "metadata.create")
    (row,) = [
        r for r in view.overview.boards["1r·1n"] if r.benchmark == "metadata.create"
    ]
    (bench,) = view.benchmarks
    (part,) = bench.parts
    chart = part.lead.spec
    assert isinstance(chart, (ChartSpec, RowSpec))
    reason = "failed: io_error, 1 attempt of unknown outcome"
    assert {
        "outcomes": rail.outcomes["1r·1n"],
        "rail": rail.reasons["1r·1n"],
        "scoreboard": {c.system: c.reason for c in row.cells},
        "dossier": chart.coverage.places,
    } == {
        "outcomes": {"nfs4:/mnt/a": [("failed", reason)]},
        "rail": {"nfs4:/mnt/a": reason},
        "scoreboard": {"nfs4:/mnt/a": reason, "nfs4:/mnt/b": None},
        "dossier": {"1r·1n": {"nfs4:/mnt/a": reason}},
    }


def test_compare_gap_keeps_the_failure_reason_without_attempt_words() -> None:
    """Graphs names the unknown attempt behind x's failure. Compare names the error."""
    failed = rec(0, "metadata.create", "create", 1, 1, status="failed", job="jf")
    passed = [
        rec(i, "metadata.create", "create", 1, 1, path="/mnt/b") for i in range(1, 4)
    ]
    records = [failed, *passed]
    summary = build_summary(
        records,
        runs={failed.run_id: "x", **{r.run_id: "y" for r in passed}},
        attempts=[
            _attempt("c1", "jf", 1, "incomplete", "log tail not fetched", target="x")
        ],
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    assert missing_reasons(summary, "metadata.create") == {
        "x": "failed: io_error, 1 attempt of unknown outcome"
    }
    view = compare_view(runs, summary)
    assert view.missing["metadata.create"] == []
    benchmark = next(b for b in view.benchmarks if b.name == "metadata.create")
    assert [
        (row.run, row.why, row.place, row.message)
        for part in benchmark.parts
        for row in part.lost
    ] == [("x", "failed: io_error", "1r·1n", "disk full")]


def test_ok_node_sweep_reason_omits_attempt_words() -> None:
    """An ok node sweep directs readers to the run page with its sub-phases."""
    r = sweep_by_twos(0, 1).model_copy(update={"job_id": "js"})
    summary = build_summary(
        [r],
        attempts=[
            _attempt("c1", "js", 1, "lost", "time limit", target="ext4:/mnt/fixture")
        ],
    )
    assert missing_reasons(summary, "data.write") == {
        "ext4:/mnt/fixture": "node sweep: see the run page"
    }


def test_run_page_lost_level_names_its_unknown_attempt() -> None:
    """A failed level in a run's rank sweep names the job's unknown attempt
    after the failure kind.
    """
    records = [
        rec(0, "metadata.create", "create", 1, 1),
        rec(1, "metadata.create", "create", 2, 1, status="failed", job="jf"),
        rec(2, "metadata.create", "create", 4, 1),
    ]
    summary = build_summary(
        records,
        attempts=[_attempt("c1", "jf", 1, "incomplete", "log tail not fetched")],
    )
    (run,) = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    (bench,) = run_view(run).benchmarks
    (sweep,) = bench.parts[0].sweeps
    (line,) = sweep.lines
    assert [(level.x, level.reason) for level in line.lost] == [
        (2, "failed (io_error), 1 attempt of unknown outcome")
    ]


def test_rail_outcomes_name_variants_that_differ_from_the_headline() -> None:
    """A failed record and a missing plan job show their differing duration
    before the rail reason. The missing job names one lost attempt and two
    attempts of unknown outcome, one still in flight and one incomplete.
    """
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "duration-variants",
            "intent": "Measure creates at two durations.",
            "targets": {"a": "/mnt/a", "b": "/mnt/b"},
            "jobs": [
                {
                    "name": "longer",
                    "scenario": "metadata.create",
                    "target": "a",
                    "ranks": 1,
                    "repeat": 2,
                    "params": {"duration_s": 20},
                }
            ],
        }
    )
    failed, missing = expand(plan)
    records = [
        rec(
            i,
            "metadata.create",
            "create",
            1,
            1,
            params={"duration_s": duration},
            path="/mnt/b",
        )
        for i, duration in enumerate((10.0, 20.0))
    ]
    records.append(
        rec(
            2,
            "metadata.create",
            "create",
            1,
            1,
            params={"duration_s": 20.0},
            status="failed",
            job=failed.spec.job_id,
        )
    )
    summary = build_summary(
        records,
        plan=plan,
        attempts=[
            _attempt("c1", missing.spec.job_id, 1, "lost", "time limit", target="a"),
            _attempt(
                "c1", missing.spec.job_id, 2, "in_flight", "still running", target="a"
            ),
            _attempt(
                "c2",
                missing.spec.job_id,
                1,
                "incomplete",
                "log not fetched",
                target="a",
            ),
        ],
    )
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    view = graphs_page.graphs_view(runs, summary, "t")
    rail = next(r for r in view.overview.rail if r.name == "metadata.create")
    assert rail.outcomes["1r·1n"] == {
        "a": [
            ("failed", "duration_s 20.0: failed: io_error"),
            (
                "missing",
                (
                    "duration_s 20.0: missing record, 1 lost attempt, "
                    "2 attempts of unknown outcome"
                ),
            ),
        ]
    }


def _create_graphs_view(
    records: list[RunRecord], summary: Summary
) -> graphs_page.GraphsView:
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    return graphs_page.graphs_view(runs, summary, "t")


def _create_gap_reasons(view: graphs_page.GraphsView) -> dict[str, Any]:
    rail = next(r for r in view.overview.rail if r.name == "metadata.create")
    (row,) = [
        r for r in view.overview.boards["1r·1n"] if r.benchmark == "metadata.create"
    ]
    bench = next(b for b in view.benchmarks if b.name == "metadata.create")
    (part,) = bench.parts
    chart = part.lead.spec
    assert isinstance(chart, (ChartSpec, RowSpec))
    return {
        "outcomes": rail.outcomes["1r·1n"],
        "rail": rail.reasons["1r·1n"],
        "scoreboard": {c.system: c.reason for c in row.cells},
        "dossier": chart.coverage.places,
    }


def _numbers_row_on_a(view: graphs_page.GraphsView) -> dict[str, Any]:
    (bench,) = view.benchmarks
    (part,) = bench.parts
    (row,) = [r for r in part.numbers if r.system == "nfs4:/mnt/a"]
    return row.model_dump()


def _ok_create_records(a_prefix: str) -> list[RunRecord]:
    return [
        rec(i, "metadata.create", "create", 1, 1, job=f"{a_prefix}{i + 1}")
        for i in range(3)
    ] + [
        rec(i + 3, "metadata.create", "create", 1, 1, path="/mnt/b", job=f"jb{i + 1}")
        for i in range(3)
    ]


def test_gap_of_several_failed_jobs_counts_every_jobs_attempts() -> None:
    """Two failed jobs share a placement and a failure reason. The rail,
    scoreboard, and Dossier count both attempts with unknown outcomes.
    """
    records = [
        rec(0, "metadata.create", "create", 1, 1, status="failed", job="jf1"),
        rec(1, "metadata.create", "create", 1, 1, status="failed", job="jf2"),
        *(
            rec(i, "metadata.create", "create", 1, 1, path="/mnt/b")
            for i in range(2, 5)
        ),
    ]
    summary = build_summary(
        records,
        attempts=[
            _attempt("c1", "jf1", 1, "incomplete", "log tail not fetched"),
            _attempt("c1", "jf2", 1, "incomplete", "log tail not fetched"),
        ],
    )
    reason = "failed: io_error, 2 attempts of unknown outcome"
    assert _create_gap_reasons(_create_graphs_view(records, summary)) == {
        "outcomes": {"nfs4:/mnt/a": [("failed", reason)]},
        "rail": {"nfs4:/mnt/a": reason},
        "scoreboard": {"nfs4:/mnt/a": reason, "nfs4:/mnt/b": None},
        "dossier": {"1r·1n": {"nfs4:/mnt/a": reason}},
    }


def test_gap_of_several_missing_jobs_counts_every_jobs_attempts() -> None:
    """Two missing jobs share a placement on a target with other records.
    The rail and Dossier count both lost attempts in that placement's gap.
    """
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "missing-repeats",
            "intent": "Measure creates on two targets.",
            "targets": {"a": "/mnt/a", "b": "/mnt/b"},
            "jobs": [
                {
                    "name": "j",
                    "scenario": "metadata.create",
                    "target": "a",
                    "ranks": 1,
                    "repeat": 2,
                },
                {
                    "name": "k",
                    "scenario": "metadata.create",
                    "target": "b",
                    "ranks": 1,
                    "repeat": 3,
                },
                {
                    "name": "s",
                    "scenario": "selftest.sleep",
                    "target": "a",
                    "ranks": 1,
                    "repeat": 1,
                },
            ],
        }
    )
    jobs = expand(plan)
    (sleep_job,) = [job.spec for job in jobs if job.job == "s"]
    records = [
        rec(0, "selftest.sleep", "sleep", 1, 1, path="/mnt/a", job=sleep_job.job_id)
    ] + [
        rec(i, "metadata.create", "create", 1, 1, path="/mnt/b", job=job.spec.job_id)
        for i, job in enumerate(jobs)
        if job.job == "k"
    ]
    summary = build_summary(
        records,
        plan=plan,
        attempts=[
            _attempt("c1", job.spec.job_id, 1, "lost", "time limit", target="a")
            for job in jobs
            if job.job == "j"
        ],
    )
    reasons = _create_gap_reasons(_create_graphs_view(records, summary))
    assert {
        "outcomes": reasons["outcomes"].get("a"),
        "dossier": reasons["dossier"].get("1r·1n", {}).get("a"),
    } == {
        "outcomes": [("missing", "missing record, 2 lost attempts")],
        "dossier": "missing record, 2 lost attempts",
    }


@pytest.mark.parametrize(
    ("record_kind", "outcomes"),
    [
        pytest.param(
            "failed",
            {"1r·1n": {"fs (nfs4:/mnt/a)": [("failed", "failed: io_error")]}},
            id="failed",
        ),
        pytest.param("other-work", {"1r·1n": {}}, id="other-work"),
        pytest.param(
            "none",
            {"1r·1n": {"fs": [("missing", "missing record")]}},
            id="none",
        ),
    ],
)
def test_split_plan_target_keeps_the_gap_of_a_job_with_a_record(
    record_kind: Literal["failed", "other-work", "none"],
    outcomes: dict[str, dict[str, list[tuple[str, str]]]],
) -> None:
    """The plan pools records across its target's mounts. A record with j's id
    keeps j off the rail's missing records, even if it failed or ran other work.
    This rule predates counting campaign plan jobs per mount. With no record,
    j is missing under fs.
    """
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "split",
            "intent": "split target",
            "targets": {"fs": "/mnt/a"},
            "jobs": [
                {
                    "name": "k",
                    "scenario": "metadata.create",
                    "params": {},
                    "target": "fs",
                    "matrix": {"ranks": [1]},
                    "repeat": 2,
                },
                {
                    "name": "j",
                    "scenario": "metadata.create",
                    "params": {"files_per_rank": 50},
                    "target": "fs",
                    "matrix": {"ranks": [1]},
                    "repeat": 1,
                },
            ],
            "criteria": [],
        }
    )
    k1, k2, j = (job.spec for job in expand(plan))
    records = [
        rec(0, "metadata.create", "create", 1, 1, job=k1.job_id, params=k1.params),
        rec(
            1,
            "metadata.create",
            "create",
            1,
            1,
            job=k2.job_id,
            params=k2.params,
            path="/mnt/b",
        ),
    ]
    if record_kind == "failed":
        records.append(
            rec(
                2,
                "metadata.create",
                "create",
                1,
                1,
                job=j.job_id,
                params=j.params,
                status="failed",
            )
        )
    elif record_kind == "other-work":
        records.append(
            rec(
                2,
                "metadata.create",
                "create",
                1,
                1,
                job=j.job_id,
                params={"files_per_rank": 7},
            )
        )
    summary = build_summary(records, plan=plan)
    view = _create_graphs_view(records, summary)
    rail = next(r for r in view.overview.rail if r.name == "metadata.create")
    assert {
        "missing_jobs": [job["target"] for job in summary.missing_jobs],
        "outcomes": rail.outcomes,
    } == {
        "missing_jobs": ["fs"],
        "outcomes": outcomes,
    }


def test_dossier_note_names_placement_options_inside_longer_sbatch_entries() -> None:
    """A failed repeat's Dossier note includes placement phrases inside
    longer sbatch entries. It gives the node exclusion and constraint in
    entry order along with the campaign's time limit.
    """
    records = [
        *(rec(i, "metadata.create", "create", 1, 1) for i in range(3)),
        rec(3, "metadata.create", "create", 1, 1, status="failed", job="jf"),
    ]
    summary = build_summary(
        records,
        attempts=[_attempt("c1", "jf", 1, "lost", "time limit")],
        campaigns=[
            CampaignRow(
                name="c1",
                **(
                    ROW
                    | {
                        "max_job_minutes": 7,
                        "sbatch": [
                            "--exclusive 300 nodes excluded",
                            "--exclusive -C gpu",
                            "--comment=keep",
                        ],
                    }
                ),
            )
        ],
    )
    row = _numbers_row_on_a(_create_graphs_view(records, summary))
    assert row["attempt_notes"] == [
        {
            "text": "job jf: lost in c1 attempt 1 (7 min limit, 300 nodes excluded, -C gpu)",
            "href": "../evidence.html#job-jf",
        }
    ]


def test_dossier_note_names_every_campaign_that_holds_the_counted_record() -> None:
    """Two campaigns name the counted record in their attempts. The Dossier
    lists both campaigns in summary order with their own time limits and placement.
    """
    records = _ok_create_records("ja")
    run_id = records[0].run_id
    summary = build_summary(
        records,
        attempts=[
            _attempt("c1", "ja1", 1, "lost", "time limit"),
            _attempt("c1", "ja1", 2, "ok", "retry passed", run_id),
            _attempt("c2", "ja1", 1, "ok", "passed", run_id),
        ],
        campaigns=[
            CampaignRow(name="c1", **(ROW | {"max_job_minutes": 7})),
            CampaignRow(name="c2", **(ROW | {"max_job_minutes": 9})),
        ],
    )
    row = _numbers_row_on_a(_create_graphs_view(records, summary))
    assert row["attempt_notes"] == [
        {
            "text": (
                "job ja1: lost in c1 attempt 1 (7 min limit, placement unknown); "
                "counted record from c1 (7 min limit, placement unknown) "
                "and c2 (9 min limit, placement unknown)"
            ),
            "href": "../evidence.html#job-ja1",
        }
    ]


def test_skipped_record_gap_names_its_lost_attempt() -> None:
    """The rail, scoreboard, and Dossier show the skip message and lost
    attempt together at the skipped job's placement.
    """
    records = [
        rec(0, "metadata.create", "create", 1, 1, status="skipped", job="js"),
        *(
            rec(i, "metadata.create", "create", 1, 1, path="/mnt/b")
            for i in range(1, 4)
        ),
    ]
    summary = build_summary(
        records, attempts=[_attempt("c1", "js", 1, "lost", "time limit")]
    )
    reason = "skipped: disk full, 1 lost attempt"
    assert _create_gap_reasons(_create_graphs_view(records, summary)) == {
        "outcomes": {"nfs4:/mnt/a": [("skipped", reason)]},
        "rail": {"nfs4:/mnt/a": reason},
        "scoreboard": {"nfs4:/mnt/a": reason, "nfs4:/mnt/b": None},
        "dossier": {"1r·1n": {"nfs4:/mnt/a": reason}},
    }


def test_dossier_note_names_an_in_flight_attempt() -> None:
    """The Dossier counts an in-flight attempt as an unknown outcome.
    Its note names the campaign and time limit. No attempt names the
    counted record, so its campaign is unknown.
    """
    records = _ok_create_records("ji")
    summary = build_summary(
        records,
        attempts=[_attempt("c1", "ji1", 2, "in_flight", "still running")],
        campaigns=[CampaignRow(name="c1", **(ROW | {"max_job_minutes": 7}))],
    )
    row = _numbers_row_on_a(_create_graphs_view(records, summary))
    assert {"caveats": row["caveats"], "attempt_notes": row["attempt_notes"]} == {
        "caveats": ["1 attempt of unknown outcome"],
        "attempt_notes": [
            {
                "text": (
                    "job ji1: outcome unknown in c1 attempt 2 "
                    "(7 min limit, placement unknown); "
                    "counted record from an unknown campaign"
                ),
                "href": "../evidence.html#job-ji1",
            }
        ],
    }
