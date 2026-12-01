# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Report coverage says which jobs and attempts the available inputs can account for."""

import re
from datetime import timedelta
from pathlib import Path
from typing import Literal

import pytest
from support.fake_dom import dom
from support.node import needs_node
from support.records import T0, make_phase, make_record, ran_job
from test_graphs_page import text, walk
from test_replication import ROW

from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind
from prism_bench.export import write_explorer
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.sites.profile import parse_site
from prism_bench.summary import (
    CampaignJobs,
    CampaignRow,
    Summary,
    SurvivorshipRow,
    build_summary,
)

PLAN_NOTE = (
    "No plan was given, so jobs that never ran, such as a whole placement, are not "
    "shown, and a missing cell has no known cause."
)
CAMPAIGN_NOTE = (
    "No campaign was given, so attempts that left no record, such as ones a later "
    "retry replaced, are not shown."
)

Source = Literal[
    "records",
    "plan",
    "campaign",
    "campaign-without-attempts",
    "campaign-dirs",
    "campaign-dirs-complete",
    "campaign-dirs-mixed",
    "campaign-dirs-short",
]
SurvivorshipState = Literal["complete", "lost", "failed", "missing"]

CAMPAIGN_CELLS: dict[Source, list[tuple[str, str, SurvivorshipState, str]]] = {
    "campaign-dirs": [
        ("create", "create local", "complete", "metadata.create"),
        ("create", "create local 2", "lost", "metadata.create"),
    ],
    "campaign-dirs-complete": [
        ("create", "create local", "complete", "metadata.create"),
        ("create", "create local 2", "complete", "metadata.create"),
    ],
    "campaign-dirs-mixed": [
        ("create", "create local", "complete", "metadata.create"),
        ("create", "create local 2", "lost", "metadata.create"),
        ("delete", "delete local", "complete", "metadata.delete"),
    ],
    "campaign-dirs-short": [
        ("create", "create local", "complete", "metadata.create"),
        ("create", "create local 2", "failed", "metadata.create"),
        ("delete", "delete local", "missing", "metadata.delete"),
    ],
}


def _survivorship_row(
    job: str,
    cell_label: str,
    state: SurvivorshipState,
    scenario: str,
) -> SurvivorshipRow:
    detail = "job x attempt 1: exit 143 (SIGTERM), no record"
    return SurvivorshipRow(
        campaign="local",
        job=job,
        target_label="local",
        cell_label=cell_label,
        scenario=scenario,
        ranks=1,
        planned=1,
        attempts=2 if state == "lost" else int(state != "missing"),
        ok=int(state in ("complete", "lost")),
        failed=int(state == "failed"),
        skipped=0,
        lost=int(state == "lost"),
        cancelled=0,
        not_started=0,
        in_flight=0,
        incomplete=0,
        state=state,
        lost_detail=[detail] if state == "lost" else [],
    )


def _report(source: Source) -> tuple[Summary, list[RunRecord]]:
    record = make_record(
        make_phase([(0, 10**9, 0, 10)], name="create"), scenario="metadata.create"
    )
    if source == "records":
        records = [
            record,
            make_record(
                make_phase([(0, 10**9, 0, 10)] * 4, name="create"),
                scenario="metadata.create",
                started_at=T0 + timedelta(minutes=1),
            ),
        ]
        return build_summary(records), records
    cells = CAMPAIGN_CELLS.get(source)
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "Create",
            "intent": "Measure file creation on a local mount",
            "targets": {"local": "/mnt/fixture"},
            "jobs": [
                {
                    "name": job,
                    "scenario": scenario,
                    "repeat": sum(cell[0] == job for cell in cells),
                    "target": "local",
                    "ranks": 1,
                }
                for job, scenario in dict.fromkeys(
                    (job, scenario) for job, _, _, scenario in cells
                )
            ]
            if cells is not None
            else [
                {
                    "name": "create",
                    "scenario": "metadata.create",
                    "target": "local",
                    "ranks": 1,
                }
            ],
        }
    )
    if cells is not None:
        site = parse_site(
            {
                "schema": "prism.site/v1",
                "name": "local",
                "scheduler": "local",
                "mounts": {"local": "/mnt/fixture"},
                "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
            }
        )
        jobs = expand(plan, site)
        job_order = list(dict.fromkeys(job for job, _, _, _ in cells))
        cell_jobs = sorted(
            jobs, key=lambda job: (job_order.index(job.job), job.spec.repeat_index)
        )
        records = [
            ran_job(
                make_record(
                    make_phase([(0, 10**9, 0, 10)], name=job),
                    scenario=scenario,
                    started_at=T0 + timedelta(minutes=i),
                    status="failed" if state == "failed" else "ok",
                    error=ErrorInfo(
                        kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                    )
                    if state == "failed"
                    else None,
                ),
                planned.spec,
            )
            for i, (planned, (job, _, state, scenario)) in enumerate(
                zip(cell_jobs, cells)
            )
            if state != "missing"
        ]
        return build_summary(
            records,
            campaigns=[CampaignRow(name="local", **ROW)],
            survivorship=[_survivorship_row(*cell) for cell in cells],
            campaign_jobs=[
                CampaignJobs("local", site, jobs, None, {r.run_id for r in records})
            ],
        ), records
    [job] = expand(plan)
    record = ran_job(record, job.spec)
    campaigns = []
    if source in ("campaign", "campaign-without-attempts"):
        count = 0 if source == "campaign-without-attempts" else 1
        campaigns.append(
            CampaignRow(
                **(ROW | {"name": "local", "records": count, "attempts": count})
            )
        )
    return build_summary(
        [record], plan, evaluate(plan, [record]), campaigns=campaigns
    ), [record]


@needs_node
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "records",
            [
                "Coverage",
                "records only",
                "jobs and attempts that left no record are not shown",
            ],
            id="records-only",
        ),
        pytest.param(
            "plan",
            ["Coverage", "✓ 1 / 1", "ok · planned jobs with an ok record"],
            id="with-plan",
        ),
        pytest.param(
            "campaign-dirs",
            ["Coverage", "✓ 2 / 2", "ok · planned jobs with an ok record"],
            id="campaign-dirs",
        ),
        pytest.param(
            "campaign-dirs-complete",
            ["Coverage", "✓ 2 / 2", "ok · planned jobs with an ok record"],
            id="campaign-dirs-complete",
        ),
        pytest.param(
            "campaign-dirs-short",
            ["Coverage", "✕ 1 / 3", "fail · planned jobs with an ok record"],
            id="campaign-dirs-short",
        ),
    ],
)
def test_coverage_tile_matches_report_inputs(
    source: Source, expected: list[str]
) -> None:
    """Coverage counts jobs with an ok record from the report or campaign plan."""
    summary, records = _report(source)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    overview = dom(render_graphs(runs, summary, "Create"), "overview")
    [tile] = [
        n
        for n in walk(overview)
        if n["attrs"].get("class") == "kpi" and text(n["children"][0]) == "Coverage"
    ]
    assert [text(n) for n in tile["children"]] == expected


@needs_node
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param(
            "records",
            "No record on any system at any placement (1): metadata.delete. "
            "No plan was given, so the cause is unknown.",
            id="records-only",
        ),
        pytest.param(
            "plan",
            "No record on any system at any placement (1): metadata.delete",
            id="with-plan",
        ),
        pytest.param(
            "campaign-dirs",
            "No record on any system at any placement (1): metadata.delete",
            id="campaign-dirs",
        ),
    ],
)
def test_scoreboard_fold_line_explains_absence(source: Source, expected: str) -> None:
    """Without a plan, the folded benchmarks are missing for an unknown cause."""
    summary, records = _report(source)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    overview = dom(
        render_graphs(runs, summary, "Create"),
        "overview",
        "?pick=metadata.create,metadata.delete",
    )
    assert [
        text(n) for n in walk(overview) if n["attrs"].get("class") == "note unrun"
    ] == [expected]


@needs_node
@pytest.mark.parametrize(
    ("source", "rows", "notes"),
    [
        pytest.param(
            "campaign-dirs",
            [],
            [],
            id="campaign-dirs",
        ),
        pytest.param(
            "campaign-dirs-mixed",
            [],
            [],
            id="campaign-dirs-mixed",
        ),
        pytest.param(
            "campaign-dirs-short",
            ["metadata.create · MD ops/s ↑", "metadata.delete · rate ↑"],
            [],
            id="campaign-dirs-short",
        ),
        pytest.param("campaign-dirs-complete", [], [], id="campaign-dirs-complete"),
        pytest.param(
            "plan",
            [],
            [],
            id="with-plan",
        ),
    ],
)
def test_coverage_tile_filters_scoreboard(
    source: Source, rows: list[str], notes: list[str]
) -> None:
    """Coverage keeps scoreboard rows and folded notes for the gaps it counts."""
    summary, records = _report(source)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    overview = dom(
        render_graphs(runs, summary, "Create"),
        "overview",
        "?pick=metadata.create,metadata.delete&kpi=coverage",
    )
    [body] = [n for n in walk(overview) if n["tag"] == "tbody"]
    assert [
        text(tr["children"][0])
        for tr in body["children"]
        if tr["attrs"].get("class") != "famrow"
    ] == rows
    assert [
        text(n) for n in walk(overview) if n["attrs"].get("class") == "note unrun"
    ] == notes


@needs_node
def test_scoreboard_shows_a_complete_benchmark_before_a_coverage_click() -> None:
    """Before a Coverage click, the scoreboard shows a benchmark whose cells are all
    complete beside one with a lost cell."""
    summary, records = _report("campaign-dirs-mixed")
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    overview = dom(
        render_graphs(runs, summary, "Create"),
        "overview",
        "?pick=metadata.create,metadata.delete",
    )
    [body] = [n for n in walk(overview) if n["tag"] == "tbody"]
    rows = [tr for tr in body["children"] if tr["attrs"].get("class") != "famrow"]
    assert [text(tr["children"][0]) for tr in rows] == [
        "metadata.create · MD ops/s ↑",
        "metadata.delete · MD ops/s ↑",
    ]
    assert [text(n) for n in walk(rows[1]) if n["attrs"].get("class") == "v"] == ["10"]


note_cases = pytest.mark.parametrize(
    ("source", "expected"),
    [
        pytest.param("records", [PLAN_NOTE + " " + CAMPAIGN_NOTE], id="records-only"),
        pytest.param("plan", [CAMPAIGN_NOTE], id="with-plan"),
        pytest.param("campaign", [], id="with-campaign"),
        pytest.param("campaign-without-attempts", [], id="campaign-without-attempts"),
        pytest.param("campaign-dirs", [], id="campaign-dirs"),
    ],
)


@note_cases
def test_execution_note_names_missing_inputs(
    source: Source, expected: list[str]
) -> None:
    """Execution gives one note after its gates for the inputs the report lacks."""
    summary, _ = _report(source)
    execution = (
        render_evidence(summary).split("<h3>Execution</h3>", 1)[1].split("</div>", 1)[0]
    )
    after_gates = execution.split("</ul>", 1)[1]
    assert (
        re.findall(
            r'<p class="note">(No (?:plan|campaign) was given[^<]+)</p>', after_gates
        )
        == expected
    )


@note_cases
def test_run_index_note_names_missing_inputs(
    source: Source, expected: list[str], tmp_path: Path
) -> None:
    """The run index names the missing inputs in one note above its table."""
    summary, records = _report(source)
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    write_explorer(runs, summary, tmp_path, lambda _run, _view: None)
    html = (tmp_path / "explorer" / "index.html").read_text()
    above_table = html.split('<section id="runs">', 1)[1].split("<table", 1)[0]
    assert (
        re.findall(
            r'<p class="note">(No (?:plan|campaign) was given[^<]+)</p>', above_table
        )
        == expected
    )
