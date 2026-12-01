# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Record status and final findings have separate counts in the evidence and health views."""

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml
from support.dashboard import section
from support.fake_dom import dom
from support.hazards import check
from support.node import needs_node
from support.records import T0, make_phase, make_record

from prism_bench.cli import main
from prism_bench.dashboard.common import report_input_notes
from prism_bench.dashboard.explorer import build_explorer, render_index
from prism_bench.dashboard.page import render_evidence
from prism_bench.dashboard.run_page import render_run
from prism_bench.errors import ErrorKind
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.scenarios import load_scenario
from prism_bench.summary import Summary, build_summary


def _write(minute: int, job_id: str | None = None) -> RunRecord:
    return make_record(
        make_phase([(0, 10**9, 4096, 1)]),
        started_at=T0 + timedelta(minutes=minute),
        job_id=job_id,
    ).model_copy(update={"findings_complete": True, "teardown": "done"})


def _pending(record: RunRecord) -> RunRecord:
    return record.model_copy(update={"findings_complete": False, "teardown": "pending"})


CLEAN = _write(0)
ATTEMPT = _write(1, "write")
RETRY = _write(2, "write")
FAILED = _write(3).model_copy(
    update={
        "status": "failed",
        "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    }
)
SKIPPED = _write(4).model_copy(
    update={
        "status": "skipped",
        "error": ErrorInfo(
            kind=ErrorKind.MISSING_DEPENDENCY, message="direct I/O unavailable", rank=0
        ),
        "phases": [],
    }
)
MISMATCH = ATTEMPT.model_copy(
    update={
        "status": "failed",
        "error": ErrorInfo(
            kind=ErrorKind.VERIFY_MISMATCH, message="file read back wrong", rank=0
        ),
    }
)
REPLACE_PHASE = make_phase([(0, 10**9, 0, 10)], name="replace")
BROKEN_PROMISE = make_record(
    REPLACE_PHASE,
    scenario="coord.replace",
    job_id="replace",
    status="failed",
    error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="file unavailable", rank=0),
    semantics=[check("atomic_replace", True, 10, 1)],
)
PROMISE_RETRY = make_record(
    REPLACE_PHASE,
    scenario="coord.replace",
    job_id="replace",
    started_at=T0 + timedelta(minutes=1),
    semantics=[check("atomic_replace", True, 10, 0)],
)
OTHER_CELL = make_record(
    make_phase([(0, 10**9, 0, 10)], name="create"), scenario="metadata.create"
)
PENDING = [_pending(_write(i)) for i in (0, 1, 2)]

ExecutionRow = tuple[str, str, int, int, str]


class Settlement(NamedTuple):
    """Records and the expected class and execution gates of their evidence page."""

    records: list[RunRecord]
    classification: str
    gates: list[ExecutionRow]


settlement_cases = pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            Settlement(
                [CLEAN, OTHER_CELL],
                "first pass",
                [
                    ("records finished ok", "ok", 2, 2, ""),
                    ("records in cells with final findings", "ok", 2, 2, ""),
                    ("records hold no kept defect", "ok", 2, 2, ""),
                ],
            ),
            id="all-clean",
        ),
        pytest.param(
            Settlement(
                [FAILED, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "fail", 1, 2, "1 failed or skipped"),
                    ("records in cells with final findings", "ok", 2, 2, ""),
                    ("records hold no kept defect", "ok", 2, 2, ""),
                ],
            ),
            id="failed",
        ),
        pytest.param(
            Settlement(
                [SKIPPED, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "fail", 1, 2, "1 failed or skipped"),
                    ("records in cells with final findings", "ok", 2, 2, ""),
                    ("records hold no kept defect", "ok", 2, 2, ""),
                ],
            ),
            id="skipped",
        ),
        pytest.param(
            Settlement(
                [_pending(CLEAN), RETRY, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "ok", 3, 3, ""),
                    (
                        "records in cells with final findings",
                        "fail",
                        1,
                        3,
                        "2 in cells left without final findings",
                    ),
                    ("records hold no kept defect", "ok", 3, 3, ""),
                ],
            ),
            id="unsettled-ok",
        ),
        pytest.param(
            Settlement(
                [_pending(ATTEMPT), RETRY, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "ok", 2, 2, ""),
                    (
                        "records in cells with final findings",
                        "fail",
                        1,
                        2,
                        "1 in cells left without final findings",
                    ),
                    ("records hold no kept defect", "ok", 2, 2, ""),
                ],
            ),
            id="unsettled-replaced",
        ),
        pytest.param(
            Settlement(
                [MISMATCH, RETRY, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "ok", 2, 2, ""),
                    ("records in cells with final findings", "ok", 2, 2, ""),
                    (
                        "records hold no kept defect",
                        "fail",
                        1,
                        2,
                        "1 with a kept defect",
                    ),
                ],
            ),
            id="kept-mismatch",
        ),
        pytest.param(
            Settlement(
                [BROKEN_PROMISE, PROMISE_RETRY, OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "ok", 2, 2, ""),
                    ("records in cells with final findings", "ok", 2, 2, ""),
                    (
                        "records hold no kept defect",
                        "fail",
                        1,
                        2,
                        "1 with a kept defect",
                    ),
                ],
            ),
            id="kept-promise",
        ),
        pytest.param(
            Settlement(
                [MISMATCH, RETRY, _pending(CLEAN), OTHER_CELL],
                "incomplete",
                [
                    ("records finished ok", "ok", 3, 3, ""),
                    ("records in cells with final findings", "ok", 3, 3, ""),
                    (
                        "records hold no kept defect",
                        "fail",
                        1,
                        3,
                        "2 with a kept defect",
                    ),
                ],
            ),
            id="defect-and-incomplete-findings",
        ),
    ],
)


@settlement_cases
def test_classification(case: Settlement) -> None:
    """Failed, skipped, unsettled, and defective results leave the class incomplete."""
    assert build_summary(case.records).classification == case.classification


def _execution_rows(html: str) -> list[ExecutionRow]:
    execution = html.split('<div class="tier"><h3>Execution</h3>', 1)[1].split(
        "</ul>", 1
    )[0]
    rows = re.findall(
        r'<li><span class="badge \w+">\S+ (\w+)</span><span>([^<]+)'
        r"<small>(\d+) of (\d+) [^<,]+(?:, ([^<]+))?</small></span></li>",
        execution,
    )
    return [
        (gate, state, int(passed), int(total), detail)
        for state, gate, passed, total, detail in rows
    ]


@settlement_cases
def test_record_execution_gates(case: Settlement) -> None:
    """Execution counts status, records in cells with final findings, and records
    in cells without kept defects in separate gates."""
    html = render_evidence(build_summary(case.records))
    assert _execution_rows(html)[:3] == case.gates


def test_incomplete_stamp_explains_settlement() -> None:
    """The incomplete stamp directs readers to the Execution gates for the cause."""
    html = render_evidence(build_summary(PENDING))
    assert re.findall(r"<b>incomplete</b><p>([^<]+)</p>", html) == [
        (
            "A record failed, was skipped, ended without final findings, or holds a kept "
            "defect. The Execution gates say which."
        )
    ]


def _issue_titles(html: str) -> list[str]:
    issues = section(html, "Issues and missing evidence")
    return re.findall(r"<b>([^<]+)</b></header>", issues)


@pytest.mark.parametrize(
    ("records", "titles"),
    [
        pytest.param(
            [_pending(CLEAN)],
            [
                "1 record ended without final findings on ext4:/mnt/fixture",
                "1 workload ran fewer than 3 times on ext4:/mnt/fixture",
            ],
            id="one-record",
        ),
        pytest.param(
            PENDING,
            ["3 records ended without final findings on ext4:/mnt/fixture"],
            id="three-records",
        ),
    ],
)
def test_unsettled_finding_title(records: list[RunRecord], titles: list[str]) -> None:
    """The issues register counts the records that ended without final findings
    and uses the singular title for one record."""
    assert _issue_titles(render_evidence(build_summary(records))) == titles


health_cases = pytest.mark.parametrize(
    ("records", "line"),
    [
        pytest.param(
            [*PENDING, OTHER_CELL],
            "4 of 4 records finished, 3 without final findings",
            id="all-ok",
        ),
        pytest.param(
            [_pending(ATTEMPT), RETRY, FAILED, SKIPPED],
            "1 of 3 records finished, 1 failed, 1 skipped, 1 without final findings, "
            "1 superseded",
            id="mixed-statuses-in-one-cell",
        ),
    ],
)


def _health_line(summary: Summary, records: list[RunRecord]) -> list[str]:
    runs = build_explorer(summary, {f"{r.run_id}.json": r for r in records})
    html = render_index(runs, report_input_notes(summary))
    return re.findall(r"<td>(\d+ of \d+ records finished[^<]*)<br>", html)


def _strip_records(records: list[RunRecord]) -> tuple[str, str]:
    runs = build_explorer(
        build_summary(records), {f"{r.run_id}.json": r for r in records}
    )
    item = dom(render_run(runs), "strip")["children"][0]
    return item["attrs"]["class"], item["text"]


@health_cases
def test_index_health_counts_records_without_final_findings(
    records: list[RunRecord], line: str
) -> None:
    """The run index's count includes only records that lack final findings."""
    assert _health_line(build_summary(records), records) == [line]


@needs_node
@health_cases
def test_run_health_warns_about_records_without_final_findings(
    records: list[RunRecord], line: str
) -> None:
    """The Health strip warns about records that lack final findings and counts
    only those records."""
    assert _strip_records(records) == ("warn", line)


class MixedCell(NamedTuple):
    """Records and the expected Execution row, index line, finding titles, and strip."""

    records: list[RunRecord]
    evidence_and_index: tuple[ExecutionRow, list[str], list[str]]
    strip: tuple[str, str]


mixed_cell_cases = pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            MixedCell(
                [_pending(CLEAN), RETRY, OTHER_CELL],
                (
                    (
                        "records in cells with final findings",
                        "fail",
                        1,
                        3,
                        "2 in cells left without final findings",
                    ),
                    ["3 of 3 records finished, 1 without final findings"],
                    [
                        "1 record ended without final findings on ext4:/mnt/fixture",
                        "2 workloads ran fewer than 3 times on ext4:/mnt/fixture",
                    ],
                ),
                ("warn", "3 of 3 records finished, 1 without final findings"),
            ),
            id="unsettled-ok",
        ),
        pytest.param(
            MixedCell(
                [_pending(ATTEMPT), RETRY, OTHER_CELL],
                (
                    (
                        "records in cells with final findings",
                        "fail",
                        1,
                        2,
                        "1 in cells left without final findings",
                    ),
                    ["2 of 2 records finished, 1 without final findings, 1 superseded"],
                    [
                        "1 record ended without final findings on ext4:/mnt/fixture",
                        "2 workloads ran fewer than 3 times on ext4:/mnt/fixture",
                        "1 record replaced by a later record of the same job on ext4:/mnt/fixture",
                    ],
                ),
                (
                    "warn",
                    "2 of 2 records finished, 1 without final findings, 1 superseded",
                ),
            ),
            id="unsettled-replaced",
        ),
    ],
)


@mixed_cell_cases
def test_mixed_cell_evidence_and_index(case: MixedCell) -> None:
    """The gate counts selected records by cell. The index and finding count
    the individual records that lack final findings, including replaced attempts."""
    summary = build_summary(case.records)
    html = render_evidence(summary)
    assert (
        _execution_rows(html)[1],
        _health_line(summary, case.records),
        _issue_titles(html),
    ) == case.evidence_and_index


@needs_node
@mixed_cell_cases
def test_mixed_cell_run_health(case: MixedCell) -> None:
    """The strip warns about the one record that lacks final findings, even
    when every record finished and a later attempt replaced it."""
    assert _strip_records(case.records) == case.strip


def test_settled_index_and_stamp() -> None:
    """Settled records give an unqualified finished count and a first-pass stamp."""
    summary = build_summary([CLEAN])
    assert _health_line(summary, [CLEAN]) == ["1 of 1 records finished"]
    assert "<small>Evidence class</small><b>first pass</b>" in render_evidence(summary)


def _index_health_lines(explorer: Path) -> list[str]:
    index = (explorer / "index.html").read_text()
    return re.findall(
        r"(?:<td>|<br>)(\d+ of \d+ records finished[^<]*|Idle client:[^<]*)", index
    )


def _run_strip(explorer: Path) -> list[list[str]]:
    html = (explorer / "run.html").read_text()
    (data,) = re.findall(r'id="run-views">(.*?)</script>', html)
    (view,) = json.loads(data)["runs"]
    strip: list[list[str]] = view["strip"]
    return strip


@pytest.mark.parametrize(
    ("attempts", "expected_gates", "expected_index", "expected_strip"),
    [
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                        ),
                        "client_idle": False,
                    },
                ),
                (10, "j0", {"client_idle": True}),
                (
                    20,
                    "j1",
                    {
                        "client_idle": True,
                        "findings_complete": False,
                        "teardown": "pending",
                    },
                ),
                (30, "j2", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 3, 3, ""),
                (
                    "records in cells with final findings",
                    "fail",
                    0,
                    3,
                    "3 in cells left without final findings",
                ),
                ("records hold no kept defect", "ok", 3, 3, ""),
                ("client idle before each job", "ok", 3, 3, ""),
            ],
            [
                "3 of 3 records finished, 1 without final findings, 1 superseded",
                "Idle client: idle on 3 of 3 records",
            ],
            [
                [
                    "warn",
                    "3 of 3 records finished, 1 without final findings, 1 superseded",
                ],
                ["ok", "Idle client: idle on 3 of 3 records"],
            ],
            id="failed-busy-attempt",
        ),
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "skipped",
                        "error": ErrorInfo(
                            kind=ErrorKind.MISSING_DEPENDENCY,
                            message="direct I/O unavailable",
                            rank=0,
                        ),
                        "phases": [],
                        "client_idle": True,
                    },
                ),
                (10, "j0", {"client_idle": False}),
                (20, "j1", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 2, 2, ""),
                ("records in cells with final findings", "ok", 2, 2, ""),
                ("records hold no kept defect", "ok", 2, 2, ""),
                ("client idle before each job", "warn", 1, 2, "1 saw another process"),
            ],
            [
                "2 of 2 records finished, 1 superseded",
                "Idle client: busy on 1, idle on 1 of 2 records",
            ],
            [
                ["ok", "2 of 2 records finished, 1 superseded"],
                ["warn", "Idle client: busy on 1, idle on 1 of 2 records"],
            ],
            id="skipped-idle-attempt",
        ),
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.VERIFY_MISMATCH,
                            message="byte 7 of /mnt/fixture/f differs",
                            rank=0,
                        ),
                        "client_idle": True,
                    },
                ),
                (10, "j0", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 1, 1, ""),
                ("records in cells with final findings", "ok", 1, 1, ""),
                ("records hold no kept defect", "fail", 0, 1, "1 with a kept defect"),
                ("client idle before each job", "ok", 1, 1, ""),
            ],
            [
                "1 of 1 records finished, 1 with a kept defect, 1 superseded",
                "Idle client: idle on 1 of 1 records",
            ],
            [
                ["warn", "1 of 1 records finished, 1 with a kept defect, 1 superseded"],
                ["ok", "Idle client: idle on 1 of 1 records"],
            ],
            id="verify-mismatch-attempt",
        ),
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.VERIFY_MISMATCH,
                            message="byte 7 of /mnt/fixture/f differs",
                            rank=0,
                        ),
                        "client_idle": True,
                    },
                ),
                (10, "j0", {"client_idle": True}),
                (20, "j1", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 2, 2, ""),
                ("records in cells with final findings", "ok", 2, 2, ""),
                ("records hold no kept defect", "fail", 0, 2, "2 with a kept defect"),
                ("client idle before each job", "ok", 2, 2, ""),
            ],
            [
                "2 of 2 records finished, 2 with a kept defect, 1 superseded",
                "Idle client: idle on 2 of 2 records",
            ],
            [
                ["warn", "2 of 2 records finished, 2 with a kept defect, 1 superseded"],
                ["ok", "Idle client: idle on 2 of 2 records"],
            ],
            id="verify-mismatch-attempt-beside-another-job",
        ),
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                        ),
                        "client_idle": True,
                    },
                ),
                (10, "j0", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 1, 1, ""),
                ("records in cells with final findings", "ok", 1, 1, ""),
                ("records hold no kept defect", "ok", 1, 1, ""),
                ("client idle before each job", "ok", 1, 1, ""),
            ],
            [
                "1 of 1 records finished, 1 superseded",
                "Idle client: idle on 1 of 1 records",
            ],
            [
                ["ok", "1 of 1 records finished, 1 superseded"],
                ["ok", "Idle client: idle on 1 of 1 records"],
            ],
            id="io-error-attempt",
        ),
        pytest.param(
            [
                (
                    0,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                        ),
                        "client_idle": True,
                    },
                ),
                (
                    5,
                    "j0",
                    {
                        "status": "failed",
                        "error": ErrorInfo(
                            kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                        ),
                        "client_idle": True,
                    },
                ),
                (10, "j0", {"client_idle": True}),
            ],
            [
                ("records finished ok", "ok", 1, 1, ""),
                ("records in cells with final findings", "ok", 1, 1, ""),
                ("records hold no kept defect", "ok", 1, 1, ""),
                ("client idle before each job", "ok", 1, 1, ""),
            ],
            [
                "1 of 1 records finished, 2 superseded",
                "Idle client: idle on 1 of 1 records",
            ],
            [
                ["ok", "1 of 1 records finished, 2 superseded"],
                ["ok", "Idle client: idle on 1 of 1 records"],
            ],
            id="two-io-error-attempts",
        ),
    ],
)
def test_health_counts_selected_records_and_names_the_superseded(
    tmp_path: Path,
    attempts: list[tuple[int, str, dict[str, object]]],
    expected_gates: list[ExecutionRow],
    expected_index: list[str],
    expected_strip: list[list[str]],
) -> None:
    """The run index and the run page strip count the selected records, as the gates do,
    so an attempt that a retry superseded, failed or skipped, leaves the finished,
    status, and idle counts. They count each such attempt as superseded, and an
    unsettled record still counts as without final findings. A superseded attempt that
    kept a defect, such as a verify mismatch, makes each selected record of its cell
    count as with a kept defect, one count per record as the gate counts them, and the
    record item warns."""
    records = [
        _write(minute, job_id).model_copy(update=update)
        for minute, job_id, update in attempts
    ]
    inputs = tmp_path / "records"
    inputs.mkdir()
    for record in records:
        (inputs / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(inputs), "--out", str(out), "--json"]) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert [
        (g["gate"], g["state"], g["passed"], g["total"], g["detail"])
        for g in summary["gates"]
        if g["gate"]
        in (
            "records finished ok",
            "records in cells with final findings",
            "records hold no kept defect",
            "client idle before each job",
        )
    ] == expected_gates
    explorer = out / "explorer"
    assert _index_health_lines(explorer) == expected_index
    assert [
        [state, line]
        for state, line in _run_strip(explorer)
        if "records finished" in line or line.startswith("Idle client")
    ] == expected_strip


@pytest.mark.parametrize(
    ("records", "expected_gates", "expected_index", "expected_strip"),
    [
        pytest.param(
            [BROKEN_PROMISE, PROMISE_RETRY, OTHER_CELL],
            [
                ("records finished ok", "ok", 2, 2, ""),
                ("records in cells with final findings", "ok", 2, 2, ""),
                ("records hold no kept defect", "fail", 1, 2, "1 with a kept defect"),
            ],
            [
                "2 of 2 records finished, 1 with a kept defect, 1 superseded",
                "Idle client: unknown on 2 of 2 records",
            ],
            [["warn", "2 of 2 records finished, 1 with a kept defect, 1 superseded"]],
            id="promised",
        ),
        pytest.param(
            [
                BROKEN_PROMISE.model_copy(
                    update={"semantics": [check("atomic_replace", False, 10, 1)]}
                ),
                PROMISE_RETRY,
                OTHER_CELL,
            ],
            [
                ("records finished ok", "ok", 2, 2, ""),
                ("records in cells with final findings", "ok", 2, 2, ""),
                ("records hold no kept defect", "ok", 2, 2, ""),
            ],
            [
                "2 of 2 records finished, 1 superseded",
                "Idle client: unknown on 2 of 2 records",
            ],
            [["ok", "2 of 2 records finished, 1 superseded"]],
            id="unpromised",
        ),
    ],
)
def test_health_counts_a_broken_promise_of_a_superseded_attempt(
    tmp_path: Path,
    records: list[RunRecord],
    expected_gates: list[ExecutionRow],
    expected_index: list[str],
    expected_strip: list[list[str]],
) -> None:
    """A superseded attempt whose promised check broke kept a defect, so the Health
    lines count the selected record of its cell as with a kept defect and the record
    item warns, while a broken unpromised property keeps no defect."""
    inputs = tmp_path / "records"
    inputs.mkdir()
    for record in records:
        (inputs / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(inputs), "--out", str(out), "--json"]) == 0

    summary = json.loads((out / "summary.json").read_text())
    assert [
        (g["gate"], g["state"], g["passed"], g["total"], g["detail"])
        for g in summary["gates"]
        if g["gate"]
        in (
            "records finished ok",
            "records in cells with final findings",
            "records hold no kept defect",
        )
    ] == expected_gates
    explorer = out / "explorer"
    assert _index_health_lines(explorer) == expected_index
    assert [
        [state, line]
        for state, line in _run_strip(explorer)
        if "records finished" in line
    ] == expected_strip


@pytest.mark.parametrize(
    ("records", "expected_rc", "expected_index", "expected_strip"),
    [
        pytest.param(
            [(0, True)],
            5,
            ["0 of 0 records finished, 1 wrong work", "Idle client: no records"],
            [
                ["warn", "0 of 0 records finished, 1 wrong work"],
                ["info", "Idle client: no records"],
            ],
            id="wrong-work-alone",
        ),
        pytest.param(
            [(0, True), (10, True)],
            5,
            ["0 of 0 records finished, 2 wrong work", "Idle client: no records"],
            [
                ["warn", "0 of 0 records finished, 2 wrong work"],
                ["info", "Idle client: no records"],
            ],
            id="two-wrong-work-records",
        ),
        pytest.param(
            [(0, False), (10, True)],
            0,
            [
                "1 of 1 records finished, 1 wrong work",
                "Idle client: unknown on 1 of 1 records",
            ],
            [
                ["warn", "1 of 1 records finished, 1 wrong work"],
                ["info", "Idle client: unknown on 1 of 1 records"],
            ],
            id="wrong-work-beside-a-correct-record",
        ),
    ],
)
def test_health_names_wrong_work(
    tmp_path: Path,
    records: list[tuple[int, bool]],
    expected_rc: int,
    expected_index: list[str],
    expected_strip: list[list[str]],
) -> None:
    """A record that ran wrong work counts for no plan job, so the Health lines leave it
    out of the record counts and count each such record as wrong work, a warn item on
    the strip, whether or not the run has a selected record. A run whose records all ran
    wrong work counts 0 of 0 records, and its idle line reads `Idle client: no records`,
    an info item."""
    plan = {
        "schema": "prism.plan/v1",
        "name": "w",
        "intent": "One write job.",
        "targets": {"fs": "/mnt/fixture"},
        "jobs": [{"name": "w", "scenario": "data.write", "target": "fs", "ranks": 1}],
    }
    plan_file = tmp_path / "plan.yaml"
    plan_file.write_text(yaml.safe_dump(plan))
    (job,) = expand(QualificationPlan.model_validate(plan))
    inputs = tmp_path / "records"
    inputs.mkdir()
    for minute, wrong in records:
        record = _write(minute, job.spec.job_id)
        if wrong:
            record = record.model_copy(update={"params": {"file_size": [4096]}})
        (inputs / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = tmp_path / "out"
    assert (
        main(
            [
                "report",
                str(inputs),
                "--plan",
                str(plan_file),
                "--out",
                str(out),
                "--json",
            ]
        )
        == expected_rc
    )

    explorer = out / "explorer"
    assert _index_health_lines(explorer) == expected_index
    assert [
        [state, line]
        for state, line in _run_strip(explorer)
        if "records finished" in line or line.startswith("Idle client")
    ] == expected_strip


@pytest.mark.parametrize(
    ("attempt_version", "retry_version", "expected_index", "expected_strip"),
    [
        pytest.param("old", "now", [], [], id="superseded-old"),
        pytest.param(
            "now",
            "old",
            ["Older scenario versions: data.write v{old} (current v{now})"],
            [
                [
                    "warn",
                    (
                        "Recorded by older scenario versions than this PRISM: "
                        "data.write v{old} (current v{now}) in 1 record"
                    ),
                ]
            ],
            id="selected-old",
        ),
    ],
)
def test_older_versions_count_selected_records(
    tmp_path: Path,
    attempt_version: str,
    retry_version: str,
    expected_index: list[str],
    expected_strip: list[list[str]],
) -> None:
    """The index and the strip name an older scenario version only when a selected
    record holds it, so a superseded attempt at an older version adds none."""
    now = load_scenario("data.write").version
    old = now - 1
    versions = {"old": old, "now": now}
    paths = []
    for minute, name in enumerate((attempt_version, retry_version), start=1):
        record = _write(minute, "write").model_copy(
            update={"scenario_version": versions[name]}
        )
        path = tmp_path / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["report", *paths, "--out", str(out), "--json"]) == 0

    explorer = out / "explorer"
    index = (explorer / "index.html").read_text()
    index_lines = re.findall(r"Older scenario versions:[^<]*", index)
    strip_items = [
        [state, line]
        for state, line in _run_strip(explorer)
        if line.startswith("Recorded by older scenario versions")
    ]
    assert index_lines == [line.format(old=old, now=now) for line in expected_index]
    assert strip_items == [
        [state, line.format(old=old, now=now)] for state, line in expected_strip
    ]


@needs_node
@pytest.mark.parametrize(
    ("records", "expected_head", "expected_recorded"),
    [
        pytest.param(
            [("write", "old"), ("write", "now")],
            ["Repeats", "Jobs", "Caveats"],
            [None],
            id="superseded-old",
        ),
        pytest.param(
            [("write", "now"), ("write", "old")],
            ["Repeats", "Jobs", "Caveats", "Recorded at"],
            ["data.write v{old}, current v{now}"],
            id="selected-old",
        ),
        pytest.param(
            [("j0", "old"), ("j1", "now")],
            ["Repeats", "Jobs", "Caveats", "Recorded at"],
            ["data.write v{old}, current v{now}", "this PRISM's version"],
            id="older-beside-current",
        ),
    ],
)
def test_cells_view_adds_recorded_at_when_any_point_is_older(
    tmp_path: Path,
    records: list[tuple[str, str]],
    expected_head: list[str],
    expected_recorded: list[str | None],
) -> None:
    """The run page's Cells view adds a `Recorded at` column when any point it shows
    holds a record that an older scenario version wrote, with each point's version, or
    `this PRISM's version` for a point at the current one, so a superseded attempt at
    an older version adds no column."""
    now = load_scenario("data.write").version
    old = now - 1
    versions = {"old": old, "now": now}
    paths = []
    for minute, (job_id, version) in enumerate(records, start=1):
        record = _write(minute, job_id).model_copy(
            update={"scenario_version": versions[version]}
        )
        path = tmp_path / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["report", *paths, "--out", str(out), "--json"]) == 0

    page = (out / "explorer" / "run.html").read_text()
    head, body = dom(page, "points")["children"]
    heads = [th["text"] for th in head["children"][0]["children"]]
    assert heads[heads.index("Repeats") :] == expected_head
    assert [
        dict(zip(heads, [td["text"] for td in row["children"]], strict=True)).get(
            "Recorded at"
        )
        for row in body["children"]
    ] == [
        cell.format(old=old, now=now) if cell is not None else None
        for cell in expected_recorded
    ]
