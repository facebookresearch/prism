# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A definite defect that a replaced attempt holds, data that read back wrong or a
promised property that broke, stays on every view of its cell after a later
attempt passes: the cell's `defects`, its hollow point, the `records hold no kept defect`
gate and the classification, the run page's answers, the graphs page's Board,
and the scoreboard cell, with and without a plan. So does a replaced attempt
that rank 0 wrote before every rank's findings reached it, as the cell's
`unsettled` reason, unless a known defect fails the cell."""

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from test_overview import walk

from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.errors import ErrorKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.report import render_answers
from prism_bench.summary import Summary, build_summary, hollow_reasons

BASE = RunRecord.model_validate_json(
    (
        Path(__file__).resolve().parents[1] / "fixtures/records/rate-10gbps.json"
    ).read_text()
)
PLAN = QualificationPlan.model_validate(
    {
        "schema": "prism.plan/v1",
        "name": "kept",
        "intent": "judge one data.write job",
        "targets": {"a": "/mnt/fixture"},
        "jobs": [
            {
                "name": "w",
                "scenario": "data.write",
                "target": "a",
                "ranks": 1,
                "repeat": 3,
                "params": {"file_size": 10_000_000, "files_per_rank": 1000},
            }
        ],
    }
)
IDS = [p.spec.job_id for p in expand(PLAN)]
EARLIER: dict[str, dict[str, Any] | None] = {
    "none": None,
    "io-error": {
        "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
    },
    "mismatch": {
        "error": ErrorInfo(
            kind=ErrorKind.VERIFY_MISMATCH, message="file 3 read back wrong", rank=0
        ),
    },
    "violation": {
        "error": ErrorInfo(
            kind=ErrorKind.VERIFY_MISMATCH, message="atomic_replace broke", rank=0
        ),
        "semantics": [
            SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=10,
                violations=1,
                example=None,
            )
        ],
    },
}
DEFECTS = {
    "none": [],
    "io-error": [],
    "mismatch": ["verify mismatch"],
    "violation": ["atomic_replace broken", "verify mismatch"],
}


def records(update: dict[str, Any] | None) -> list[RunRecord]:
    """Three `ok` repeats of the plan's job, and before them a failed attempt of
    repeat 0 with the fields `update`, none when it is None."""
    found = [
        BASE.model_copy(
            update={
                "run_id": f"data.write-20261001T12{k + 1:02d}00Z-0000000{k}",
                "job_id": job_id,
                "finished_at": BASE.finished_at + timedelta(minutes=k + 1),
            }
        )
        for k, job_id in enumerate(IDS)
    ]
    if update is not None:
        failed = {"run_id": "data.write-20261001T120000Z-0000000f", "status": "failed"}
        found.append(found[0].model_copy(update={**failed, **update}))
    return found


def summarize(
    update: dict[str, Any] | None, plan: bool
) -> tuple[Summary, list[RunRecord]]:
    rs = records(update)
    verdict = evaluate(PLAN, rs) if plan else None
    return build_summary(rs, PLAN if plan else None, verdict), rs


def text(node: Any) -> str:
    if isinstance(node, dict):
        kids = "".join(text(c) for c in node.get("children", []))
        return str(node.get("text", "")) + kids
    return ""


def listed(node: Any) -> list[tuple[str, str, str]]:
    """Return each item of each `criteria` list under `node`, the Dossier's lines
    under its question, as its badge's class and words and its line."""
    found = []
    if isinstance(node, dict):
        if node.get("tag") == "ul" and node.get("attrs", {}).get("class") == "criteria":
            for item in node["children"]:
                badge, line = item["children"]
                found.append((badge["attrs"]["class"], badge["text"], line["text"]))
        for child in node.get("children", []):
            found += listed(child)
    return found


@pytest.mark.parametrize("plan", [False, True], ids=["records", "plan"])
@pytest.mark.parametrize("earlier", list(EARLIER))
def test_kept_defect_reaches_the_cell_and_the_gate(earlier: str, plan: bool) -> None:
    """The cell holds the defects of every record of it, its point is hollow for
    them, and their selected records fail `records hold no kept defect`.
    A report without a plan then reads `incomplete`.
    An ordinary failure that a retry replaced changes none of them."""
    summary, _ = summarize(EARLIER[earlier], plan)
    [cell] = [c for c in summary.cells if c.direction == "all"]
    defects = DEFECTS[earlier]
    assert cell.defects == defects
    assert [
        r
        for r in hollow_reasons(summary.agent_scaling, cell, summary.cells)
        if r in defects
    ] == defects
    assert [
        (g.gate, g.state, g.passed, g.total, g.detail) for g in summary.gates[:3]
    ] == [
        ("records finished ok", "ok", 3, 3, ""),
        ("records in cells with final findings", "ok", 3, 3, ""),
        ("records hold no kept defect", "fail", 0, 3, "3 with a kept defect")
        if defects
        else ("records hold no kept defect", "ok", 3, 3, ""),
    ]
    if not plan:
        assert summary.classification == ("incomplete" if defects else "repeatable")


@pytest.mark.parametrize(
    ("earlier", "cell"),
    [
        ("io-error", "10 GB/s"),
        ("mismatch", "10 GB/skept verify mismatch"),
        ("violation", "10 GB/spromise broken 1 / 10 ✕"),
    ],
)
def test_kept_defect_reaches_answers_board_and_scoreboard(
    earlier: str, cell: str
) -> None:
    """The run page's answers and the Board of the benchmark name the defects a
    replaced attempt holds, and its scoreboard cell reads the broken promise, or
    `kept <defects>` when no broken check names them. None of them names a
    replaced ordinary failure."""
    summary, rs = summarize(EARLIER[earlier], plan=False)
    paths = {f"{r.run_id}.json": r for r in rs}
    answers = render_answers(summary, paths)
    html = render_graphs(build_explorer(summary, paths), summary, "kept")
    board = text(fake_dom.dom(html, "families", "?view=bench&b=data.write"))
    overview = list(walk(fake_dom.dom(html, "overview", "")))
    line = (
        f"data.write ranks=1 on ext4:/mnt/fixture: kept {', '.join(DEFECTS[earlier])}"
        ", which no later attempt that passes undoes"
    )
    assert [f"  {line}" in answers.splitlines(), line in board] == [
        bool(DEFECTS[earlier])
    ] * 2, (answers, board[:300])
    assert [text(n) for n in overview if n["attrs"].get("scope") == "row"] == [
        "data.write · throughput ↑"
    ]
    assert [
        text(n) for n in overview if "score" in n["attrs"].get("class", "").split()
    ] == [cell]


LOSS = "EIO; rank 2 also failed, rank_lost: lost rank 2"
UNSETTLED: dict[str, tuple[dict[str, Any], str | None, list[str]]] = {
    "loss": (
        {
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message=LOSS, rank=0),
            "findings_complete": False,
        },
        f"unsettled: job {IDS[0]}: io_error: {LOSS}",
        [],
    ),
    "loss-and-mismatch": (
        {
            "error": ErrorInfo(
                kind=ErrorKind.VERIFY_MISMATCH, message="file 3 read back wrong", rank=0
            ),
            "findings_complete": False,
        },
        None,
        ["verify mismatch"],
    ),
    "complete": (
        {
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO", rank=0),
            "findings_complete": True,
        },
        None,
        [],
    ),
}
"""Each earlier attempt of repeat 0, with the cell's `unsettled` reason and
`defects` beside the three `ok` repeats."""


@pytest.mark.parametrize("plan", [False, True], ids=["records", "plan"])
@pytest.mark.parametrize("earlier", list(UNSETTLED))
def test_unsettled_cell_reaches_every_view(earlier: str, plan: bool) -> None:
    """A replaced attempt that ended without final findings leaves its cell
    unsettled after three later attempts pass: the cell holds the reason, its
    point is hollow, the `records in cells with final findings` gate counts
    none of its selected records, so a report without a plan reads `incomplete`
    and one with a plan `inconclusive`, the run page's answers and the graphs
    page's Board name it, and the Board's Dossier lists it under an
    `inconclusive` badge. A known defect beside the loss fails the cell instead,
    under a `fail` badge, and a failure whose findings all reached rank 0
    changes none of them."""
    update, why, defects = UNSETTLED[earlier]
    summary, rs = summarize(update, plan)
    [cell] = [c for c in summary.cells if c.direction == "all"]
    hollow = hollow_reasons(summary.agent_scaling, cell, summary.cells)
    assert (cell.unsettled, cell.defects) == (why, defects)
    assert ("unsettled record" in hollow) == (why is not None)
    assert [r.unsettled for r in summary.runs] == [why is not None] + [False] * 3
    passed = why is None and not defects
    assert [
        (g.gate, g.state, g.passed, g.total, g.detail) for g in summary.gates[:3]
    ] == [
        ("records finished ok", "ok", 3, 3, ""),
        (
            "records in cells with final findings",
            "fail",
            0,
            3,
            "3 in cells left without final findings",
        )
        if why is not None
        else ("records in cells with final findings", "ok", 3, 3, ""),
        ("records hold no kept defect", "fail", 0, 3, "3 with a kept defect")
        if defects
        else ("records hold no kept defect", "ok", 3, 3, ""),
    ]
    if plan:
        verdict = "inconclusive" if why else "fail" if defects else "pass"
        assert summary.verdict == verdict
    else:
        assert summary.classification == ("repeatable" if passed else "incomplete")
    paths = {f"{r.run_id}.json": r for r in rs}
    answers = render_answers(summary, paths)
    html = render_graphs(build_explorer(summary, paths), summary, "kept")
    node = fake_dom.dom(html, "families", "?view=bench&b=data.write")
    board = text(node)
    line = f"data.write ranks=1 on {cell.target_label}: {why}"
    assert [f"  {line}" in answers.splitlines(), line in board] == [
        why is not None
    ] * 2, (answers, board[:300])
    kept = (
        f"data.write ranks=1 on {cell.target_label}: kept verify mismatch, which no "
        "later attempt that passes undoes"
    )
    assert (
        listed(node)
        == {
            "loss": [("badge inconclusive", "? inconclusive", line)],
            "loss-and-mismatch": [("badge fail", "✗ fail", kept)],
            "complete": [],
        }[earlier]
    )


def test_unsettled_side_names_its_reason_in_each_comparison() -> None:
    """Beside three `ok` repeats of the job on another target, each comparison row
    gives `unsettled record` among the reasons of the side whose cell a replaced
    attempt left unsettled, and none for the other side."""
    update, _, _ = UNSETTLED["loss"]
    other = BASE.target.model_copy(
        update={"path_template": "/mnt/other", "path": "/mnt/other", "fs_type": "xfs"}
    )
    moved = [
        r.model_copy(
            update={
                "run_id": r.run_id.replace("T12", "T13"),
                "target": other,
                "finished_at": r.finished_at + timedelta(hours=1),
            }
        )
        for r in records(None)
    ]
    rows = build_summary([*records(update), *moved]).comparisons
    assert rows
    assert {
        (
            row.metric,
            row.baseline,
            *row.baseline_reasons,
            row.target,
            *row.target_reasons,
        )
        for row in rows
    } == {
        (row.metric, "ext4:/mnt/fixture", "unsettled record", "xfs:/mnt/other")
        for row in rows
    }
