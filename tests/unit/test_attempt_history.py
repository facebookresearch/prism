# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Campaign attempt history in the report, its dashboard pages, and exports."""

import copy
import csv
import json
import re
import shutil
from datetime import timedelta
from html import unescape
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from support.dashboard import section
from support.node import needs_node
from support.records import T0, make_phase, make_record, ran_job
from test_caption_outcomes import lead_table
from test_cli_report_campaign import (
    J1,
    J2,
    PLAN,
    SRUN,
    campaign_dir,
    markers,
    record,
    recorded,
    report,
)
from test_failure_reasons import rec
from test_graphs_page import drawn, graphs_view, text, walk
from test_plan_evaluate import LOCAL_SITE, neighbor_doc

from prism_bench.cli import main
from prism_bench.dashboard.chart_rules import missing_reasons, parts_of
from prism_bench.dashboard.glossary import GLOSSARY
from prism_bench.errors import ErrorKind
from prism_bench.plan import QualificationPlan, expand
from prism_bench.plan.expand import load_plan
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.sites.profile import LaunchSpec, MountSpec
from prism_bench.summary import (
    AttemptRow,
    CampaignJobs,
    Outcome,
    build_summary,
    campaign_sbatch,
)


def _summary(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "summary.json").read_text()))


def _page_view(out: Path, page: str, element: str) -> dict[str, Any]:
    html = (out / "explorer" / page).read_text()
    found = re.search(rf'id="{element}">(.*?)</script>', html)
    assert found is not None
    return dict(json.loads(found[1]))


def _sleep_part(view: dict[str, Any]) -> dict[str, Any]:
    benchmark = next(b for b in view["benchmarks"] if b["name"] == "selftest.sleep")
    (part,) = benchmark["parts"]
    return dict(part)


def _numbers_row(view: dict[str, Any]) -> dict[str, Any]:
    (row,) = _sleep_part(view)["numbers"]
    return dict(row)


def _run_points(out: Path) -> list[dict[str, Any]]:
    (run,) = _page_view(out, "run.html", "run-views")["runs"]
    return list(_sleep_part(run)["points"])


def _compare_points(out: Path) -> list[dict[str, Any]]:
    return list(_sleep_part(_page_view(out, "compare.html", "compare-view"))["points"])


def _coverage(view: dict[str, Any]) -> dict[str, Any]:
    overview = view["overview"]
    (tile,) = [
        k for k in overview["kpis"][overview["default"]] if k["id"] == "coverage"
    ]
    return {key: tile[key] for key in ("value", "caption", "state", "rows")}


def _plan_gate(summary: dict[str, Any]) -> tuple[str, int, int]:
    (gate,) = [
        g for g in summary["gates"] if g["gate"] == "plan jobs have an ok record"
    ]
    return gate["state"], gate["passed"], gate["total"]


def _rail_outcomes(view: dict[str, Any]) -> dict[str, list[list[str]]]:
    (row,) = [r for r in view["overview"]["rail"] if r["name"] == "selftest.sleep"]
    return dict(row["outcomes"]["1r·1n"])


def _leave_j1_lost(directory: Path, *, suffix: str = "00000000") -> None:
    """Leave J1 with its lost first attempt and no record."""
    (directory / "records" / f"{record(J1, 1, suffix=suffix).run_id}.json").unlink()
    shutil.rmtree(directory / "jobs" / J1 / "attempts" / "2")
    cache = directory / "campaign.json"
    campaign = json.loads(cache.read_text())
    (job,) = [j for j in campaign["jobs"] if j["job_id"] == J1]
    job.update(attempt=1, state="failed")
    cache.write_text(json.dumps(campaign))


def _two_site_campaigns(root: Path) -> tuple[Path, Path]:
    a = campaign_dir(root, "a", nonce="a" * 16, lost=True, mount="/mnt/east")
    b = campaign_dir(
        root, "b", nonce="b" * 16, lost=False, mount="/mnt/west", suffix="0000000b"
    )
    return a, b


def _leave_both_jobs_lost(directory: Path, *, suffix: str = "00000000") -> None:
    """Leave each of the two planned jobs with one lost attempt."""
    _leave_j1_lost(directory, suffix=suffix)
    (directory / "records" / f"{record(J2, 2, suffix=suffix).run_id}.json").unlink()
    attempt = directory / "jobs" / J2 / "attempts" / "1"
    (attempt / "exit_code").write_text("143\n")
    (attempt / "log.tail").write_text(
        f"ranks_started 1\nprism: rank 0 setup start\n{SRUN}\n"
    )
    cache = directory / "campaign.json"
    campaign = json.loads(cache.read_text())
    (job,) = [j for j in campaign["jobs"] if j["job_id"] == J2]
    job["state"] = "failed"
    cache.write_text(json.dumps(campaign))


COMPLETE_COVERAGE = {
    "value": "2 / 2",
    "caption": "planned jobs with an ok record",
    "state": "ok",
    "rows": [],
}


def test_campaign_record_path_shows_attempt_history_and_job_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reporting a campaign as records counts its two planned jobs. The Dossier,
    run page, and compare page name the lost attempt behind the passing retry.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    view = graphs_view(out)
    assert {
        "numbers": _numbers_row(view)["caveats"],
        "run": [p["caveats"] for p in _run_points(out)],
        "compare": [p["caveats"] for p in _compare_points(out)],
        "coverage": _coverage(view),
        "gate": _plan_gate(_summary(out)),
    } == {
        "numbers": ["1 lost attempt"],
        "run": ["1 lost attempt"],
        "compare": ["1 lost attempt"],
        "coverage": COMPLETE_COVERAGE,
        "gate": ("ok", 2, 2),
    }


def test_campaign_flag_shows_attempt_history_with_complete_coverage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the campaign flag, the Dossier names the lost attempt and Coverage
    counts both planned jobs because each has an ok record.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    out = tmp_path / "out"
    code, doc = report(capsys, "--campaign", str(q1), "--out", str(out))
    assert code == 5, doc

    view = graphs_view(out)
    assert _numbers_row(view)["caveats"] == ["1 lost attempt"]
    assert _coverage(view) == COMPLETE_COVERAGE


@pytest.mark.parametrize(
    ("mount", "expected"),
    [
        pytest.param(
            "/mnt/fixture",
            {
                "caveats": ["1 lost attempt"],
                "attempt_notes": [
                    {
                        "text": (
                            f"job {J1}: lost in b attempt 1 (30 min limit, placement unknown); "
                            "counted record from a (30 min limit, placement unknown)"
                        ),
                        "href": f"../evidence.html#job-{J1}",
                    }
                ],
            },
            id="same-mount",
        ),
        pytest.param(
            "/mnt/weka", {"caveats": [], "attempt_notes": []}, id="other-mount"
        ),
    ],
)
def test_later_campaign_attempts_reach_points_only_on_its_own_mount(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mount: str,
    expected: dict[str, Any],
) -> None:
    """The report shows campaign a's records. Campaign b's lost attempt reaches
    a's point only when b ran J1 on a's mount.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    b = campaign_dir(
        tmp_path, "b", nonce="b" * 16, lost=True, mount=mount, suffix="0000000b"
    )
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--campaign", str(a), "--campaign", str(b), "--out", str(out)
    )
    assert code == 5, doc

    row = _numbers_row(graphs_view(out))
    assert {
        "caveats": row["caveats"],
        "attempt_notes": row["attempt_notes"],
    } == expected


@pytest.mark.parametrize(
    ("mount", "expected"),
    [
        pytest.param(
            "/mnt/west",
            {
                "missing": [(J1, "fs")],
                "lost": [("b", J1, None)],
                "rail": {"fs": [["missing", "missing record"]]},
            },
            id="other-mount",
        ),
        pytest.param(
            "/mnt/east",
            {
                "missing": [(J1, "fs")],
                "lost": [("b", J1, "fs")],
                "rail": {"fs": [["missing", "missing record, 1 lost attempt"]]},
            },
            id="same-mount",
        ),
    ],
)
def test_later_campaign_attempts_reach_a_gap_only_on_its_own_mount(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mount: str,
    expected: dict[str, Any],
) -> None:
    """The report shows campaign a's records and plan. Campaign a never ran J1.
    Campaign b's lost attempt reaches a's gap only when b ran J1 on a's mount.
    """
    a = campaign_dir(
        tmp_path, "a", nonce="a" * 16, lost=False, selected={0: None}, mount="/mnt/east"
    )
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, mount=mount, suffix="0000000b")
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--campaign", str(a), "--campaign", str(b), "--out", str(out)
    )
    assert code == 5, doc

    summary = _summary(out)
    assert {
        "missing": [(m["job_id"], m["target"]) for m in summary["missing_jobs"]],
        "lost": [
            (r["campaign"], r["job_id"], r["target_label"])
            for r in summary["attempts"]
            if r["outcome"] == "lost"
        ],
        "rail": _rail_outcomes(graphs_view(out)),
    } == expected


@pytest.mark.parametrize(
    "earlier",
    [
        pytest.param(None, id="passed-first-time"),
        pytest.param(
            {"error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)},
            id="failed-with-record",
        ),
    ],
)
def test_campaign_points_without_lost_or_unknown_attempts_have_no_attempt_caveat(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    earlier: dict[str, Any] | None,
) -> None:
    """Passing jobs and failed attempts with their own records add no attempt
    caveat. Coverage counts both planned jobs with ok records.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=False, earlier=earlier)
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    view = graphs_view(out)
    opening = (
        []
        if earlier is None
        else [("failed", "selftest.sleep-20261001T120000Z-0000000f")]
    )
    attempts = [
        (a["outcome"], a["run_id"])
        for a in _summary(out)["attempts"]
        if a["job_id"] == J1
    ]
    assert {
        "attempts": attempts,
        "numbers": _numbers_row(view)["caveats"],
        "run": [p["caveats"] for p in _run_points(out)],
        "compare": [p["caveats"] for p in _compare_points(out)],
        "coverage": _coverage(view),
    } == {
        "attempts": [*opening, ("ok", "selftest.sleep-20261001T120100Z-00000000")],
        "numbers": [],
        "run": [""],
        "compare": [""],
        "coverage": COMPLETE_COVERAGE,
    }


def test_campaign_record_paths_count_each_job_once_across_campaigns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns of one plan count each job once. An ok record in either
    campaign covers the job, and the pooled cell still names its lost attempt.
    """
    a = campaign_dir(tmp_path, "a", nonce="aaaaaaaaaaaaaaaa", lost=True)
    _leave_j1_lost(a)
    b = campaign_dir(
        tmp_path,
        "b",
        nonce="bbbbbbbbbbbbbbbb",
        lost=False,
        selected={1: None},
        suffix="0000000b",
        minutes=45,
    )
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc

    view = graphs_view(out)
    summary = _summary(out)
    assert (
        _coverage(view),
        _numbers_row(view)["caveats"],
        summary["missing_jobs"],
        _plan_gate(summary),
    ) == (COMPLETE_COVERAGE, ["1 lost attempt"], [], ("ok", 2, 2))


@pytest.mark.parametrize("fs_type", ["xfs", "ext4"])
def test_campaign_jobs_on_one_path_pool_only_on_the_same_filesystem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fs_type: str
) -> None:
    """Campaign b lost J1. Campaign a's ok record covers it only on ext4."""
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, suffix=suffix)
    _leave_j1_lost(b, suffix=suffix)
    for path in (b / "records").glob("*.json"):
        stored = json.loads(path.read_text())
        stored["target"]["fs_type"] = fs_type
        path.write_text(json.dumps(stored))

    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc
    summary, view = _summary(out), graphs_view(out)
    assert doc["missing_jobs"] == [
        {k: v for k, v in m.items() if k != "records"} for m in summary["missing_jobs"]
    ]
    actual = {
        "missing": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "coverage": _coverage(view),
        "rail": _rail_outcomes(view),
        "numbers": {r["system"]: r["caveats"] for r in _sleep_part(view)["numbers"]},
        "attempts": [
            (r["target_label"], r["outcome"])
            for r in summary["attempts"]
            if r["campaign"] == "b" and r["job_id"] == J1
        ],
    }
    if fs_type == "xfs":
        assert actual == {
            "missing": [
                {
                    "job_id": "e4f0adf9fca0",
                    "job": "s",
                    "repeat_index": 0,
                    "scenario": "selftest.sleep",
                    "target": "xfs:/mnt/fixture",
                    "ranks": 1,
                    "params": {"ops": 10},
                    "records": [],
                },
            ],
            "gate": ("fail", 3, 4),
            "coverage": {
                "value": "3 / 4",
                "caption": "planned jobs with an ok record",
                "state": "fail",
                "rows": ["selftest.sleep"],
            },
            "rail": {
                "xfs:/mnt/fixture": [["missing", "missing record, 1 lost attempt"]]
            },
            "numbers": {"ext4:/mnt/fixture": [], "xfs:/mnt/fixture": []},
            "attempts": [("xfs:/mnt/fixture", "lost")],
        }
    else:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "coverage": COMPLETE_COVERAGE,
            "rail": {},
            "numbers": {"ext4:/mnt/fixture": ["1 lost attempt"]},
            "attempts": [("ext4:/mnt/fixture", "lost")],
        }


@pytest.mark.parametrize("neighbor_path", ["/mnt/other", "/mnt/load"])
def test_campaign_jobs_on_one_victim_pool_only_with_the_same_neighbor(
    neighbor_path: str,
) -> None:
    """The passed job covers the lost job only if their neighbor paths agree."""
    doc = neighbor_doc()
    doc["targets"]["load"] = "/mnt/load"
    doc["jobs"][0]["repeat"] = 1
    doc["jobs"][0]["neighbor"]["target"] = "load"
    plan = QualificationPlan.model_validate(doc)
    mounts = {"a": MountSpec(path="/mnt/fixture"), "load": MountSpec(path="/mnt/load")}
    a = LOCAL_SITE.model_copy(update={"mounts": mounts})
    b = LOCAL_SITE.model_copy(
        update={"mounts": mounts | {"load": MountSpec(path=neighbor_path)}}
    )
    (job_a,), jobs_b = expand(plan, a), expand(plan, b)
    r = ran_job(
        make_record(
            make_phase([(0, 10**9, 4096, 1)], name="write-10000000"),
            path="/mnt/fixture",
        ),
        job_a.spec,
    )
    summary = build_summary(
        [r],
        campaign_jobs=[
            CampaignJobs("a", a, [job_a], None, {r.run_id}),
            CampaignJobs("b", b, jobs_b, None, set()),
        ],
        attempts=[
            AttemptRow(
                campaign="b",
                job_id=job_a.spec.job_id,
                job="w",
                role="plan",
                attempt=1,
                outcome="lost",
                exit_code=143,
                run_id=None,
                reason="time limit",
            )
        ],
    )
    gate = next(g for g in summary.gates if g.gate == "plan jobs have an ok record")
    missing = [(m["job"], m["target"], m.get("records")) for m in summary.missing_jobs]
    assert (missing, (gate.state, gate.passed, gate.total)) == (
        ([], ("ok", 1, 1))
        if neighbor_path == "/mnt/load"
        else ([("w", "ext4:/mnt/fixture", [])], ("fail", 1, 2))
    )


@pytest.mark.parametrize("order", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
@pytest.mark.parametrize(
    "b_paths",
    [["/mnt/a", "/mnt/b", "/mnt/a"], ["/mnt/a", "/mnt/a", "/mnt/b"]],
    ids=["other-order", "same-order"],
)
def test_campaign_jobs_on_one_label_pool_only_with_the_same_target_paths(
    b_paths: list[str], order: tuple[str, str]
) -> None:
    """Campaigns a and b ran one job with a target list. Their records print one
    label. Campaign a passed and b failed. The job pools only when both sites
    give its target paths in the same order. When the paths differ, b's failed
    record never counts for a's layout. Each attempt lists the records of its own
    layout.
    """
    names = ["first", "second", "third"]
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "layout",
            "intent": "compare layouts",
            "targets": dict.fromkeys(names),
            "jobs": [
                {
                    "name": "sleep",
                    "scenario": "selftest.sleep",
                    "target": names,
                    "ranks": 3,
                }
            ],
        }
    )

    def make_campaign(
        name: str, paths: list[str], minute: int, *, passed: bool
    ) -> tuple[CampaignJobs, RunRecord]:
        mounts = {
            target: MountSpec(path=path)
            for target, path in zip(names, paths, strict=True)
        }
        site = LOCAL_SITE.model_copy(update={"mounts": mounts})
        (job,) = expand(plan, site)
        r = record(
            job.spec.job_id, minute, ranks=3, params=recorded(job.spec), mount=paths[0]
        )
        second = r.target.model_copy(
            update={"path": "/mnt/b", "path_template": "/mnt/b"}
        )
        update: dict[str, object] = {
            "target_list": paths,
            "targets": [r.target, second],
        }
        if not passed:
            update.update(
                phases=[],
                status="failed",
                error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="fixture", rank=0),
            )
        r = type(r).model_validate(
            r.model_copy(update=update).model_dump(by_alias=True, mode="json")
        )
        return CampaignJobs(name, site, [job], None, {r.run_id}), r

    a_paths = ["/mnt/a", "/mnt/a", "/mnt/b"]
    a, record_a = make_campaign("a", a_paths, 1, passed=True)
    b, record_b = make_campaign("b", b_paths, 2, passed=False)
    campaigns = {"a": a, "b": b}
    attempts = [
        AttemptRow(
            campaign=c.name,
            job_id=c.jobs[0].spec.job_id,
            job="sleep",
            role="plan",
            attempt=1,
            outcome="lost",
            exit_code=None,
            run_id=None,
            reason="fixture",
        )
        for c in (a, b)
    ]
    summary = build_summary(
        [record_a, record_b],
        attempts=attempts,
        campaign_jobs=[campaigns[name] for name in order],
    )
    gate = next(g for g in summary.gates if g.gate == "plan jobs have an ok record")
    assert {
        "gate": (gate.state, gate.passed, gate.total),
        "missing": [(m["target"], m["records"]) for m in summary.missing_jobs],
        "attempts": {r.campaign: (r.target_label, r.records) for r in summary.attempts},
    } == (
        {
            "gate": ("ok", 1, 1),
            "missing": [],
            "attempts": {
                "a": (
                    "ext4:/mnt/a,ext4:/mnt/b",
                    [
                        "selftest.sleep-20261001T120100Z-00000000",
                        "selftest.sleep-20261001T120200Z-00000000",
                    ],
                ),
                "b": (
                    "ext4:/mnt/a,ext4:/mnt/b",
                    [
                        "selftest.sleep-20261001T120100Z-00000000",
                        "selftest.sleep-20261001T120200Z-00000000",
                    ],
                ),
            },
        }
        if b_paths == a_paths
        else {
            "gate": ("fail", 1, 2),
            "missing": [
                (
                    "ext4:/mnt/a,ext4:/mnt/b",
                    ["selftest.sleep-20261001T120200Z-00000000"],
                )
            ],
            "attempts": {
                "a": (
                    "ext4:/mnt/a,ext4:/mnt/b",
                    ["selftest.sleep-20261001T120100Z-00000000"],
                ),
                "b": (
                    "ext4:/mnt/a,ext4:/mnt/b",
                    ["selftest.sleep-20261001T120200Z-00000000"],
                ),
            },
        }
    )


@pytest.mark.parametrize(
    ("label", "point", "gap"),
    [
        ("ext4:/mnt/vast=fs", "fs", "/mnt/weka"),
        ("", "ext4:/mnt/vast", "fs"),
    ],
    ids=["collision", "distinct"],
)
def test_recordless_campaign_avoids_a_report_label_on_another_mount(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], label: str, point: str, gap: str
) -> None:
    """Both lost jobs on /mnt/weka appear under a label distinct from the point."""
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, mount="/mnt/vast")
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, mount="/mnt/weka", suffix=suffix)
    _leave_both_jobs_lost(b, suffix=suffix)
    out = tmp_path / "out"
    labels = ["--label", label] if label else []
    code, doc = report(capsys, str(a), str(b), "--out", str(out), *labels)
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    row = _numbers_row(view)
    assert {
        "missing": [(m["job_id"], m["target"]) for m in summary["missing_jobs"]],
        "gate": _plan_gate(summary),
        "rail": _rail_outcomes(view),
        "point": row["system"],
        "caveats": row["caveats"],
        "notes": row["attempt_notes"],
    } == {
        "missing": [("07dacfe0c46a", gap), ("e4f0adf9fca0", gap)],
        "gate": ("fail", 2, 4),
        "rail": {gap: [["missing", "missing record, 2 lost attempts"]]},
        "point": point,
        "caveats": ["1 lost attempt"],
        "notes": [
            {
                "text": (
                    "job e4f0adf9fca0: lost in a attempt 1 (30 min limit, placement unknown); "
                    "counted record from a (30 min limit, placement unknown)"
                ),
                "href": "../evidence.html#job-e4f0adf9fca0",
            }
        ],
    }


@pytest.mark.parametrize("west", ["/mnt/west", "/mnt/east"], ids=["distinct", "same"])
def test_recordless_campaigns_take_distinct_labels_for_distinct_mounts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], west: str
) -> None:
    """Recordless campaigns pool jobs when they share a mount."""
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, mount="/mnt/east")
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, mount=west, suffix=suffix)
    _leave_both_jobs_lost(a)
    _leave_both_jobs_lost(b, suffix=suffix)
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    missing = [(m["job_id"], m["target"]) for m in summary["missing_jobs"]]
    assert (missing, _plan_gate(summary)) == (
        ([("07dacfe0c46a", "fs"), ("e4f0adf9fca0", "fs")], ("fail", 0, 2))
        if west == "/mnt/east"
        else (
            [
                ("07dacfe0c46a", "/mnt/east"),
                ("07dacfe0c46a", "/mnt/west"),
                ("e4f0adf9fca0", "/mnt/east"),
                ("e4f0adf9fca0", "/mnt/west"),
            ],
            ("fail", 0, 4),
        )
    )


SSH = {"via": "ssh", "host": "login-1", "port": 2222, "jump": "gate-1"}
"""An access block that reaches a login node by ssh."""
COMMAND = {"via": "command", "exec": ["kubectl", "exec", "-i", "login-1", "--"]}
"""An access block that reaches a login node by a command."""


def _site_copy(
    directory: Path, name: str, access: dict[str, Any], **fields: Any
) -> None:
    """Give the site copy of the campaign dir `directory` the name `name`, the
    access block `access` with workdir /w, and the other site fields `fields`."""
    path = directory / "site.yaml"
    copy = yaml.safe_load(path.read_text())
    copy |= {"name": name, "access": {"workdir": "/w", **access}, **fields}
    path.write_text(yaml.safe_dump(copy))


def _loose_records(root: Path, *jobs: tuple[str, int, str]) -> Path:
    """Write an ok record of the work of each `(job_id, minute, suffix)` of PLAN
    on /mnt/fixture into a records dir outside every campaign dir."""
    specs = {
        p.spec.job_id: p.spec for p in expand(QualificationPlan.model_validate(PLAN))
    }
    loose = root / "loose"
    loose.mkdir()
    for job_id, minute, suffix in jobs:
        r = record(job_id, minute, suffix=suffix, params=recorded(specs[job_id]))
        (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    return loose


@pytest.mark.parametrize(
    ("a_access", "b_access", "pooled"),
    [
        (SSH, SSH, True),
        (SSH, SSH | {"host": "login-2"}, False),
        (SSH, SSH | {"port": 2223}, False),
        (SSH, SSH | {"jump": "gate-2"}, False),
        (SSH, {"via": "local"}, False),
        (COMMAND, COMMAND, True),
        (
            COMMAND,
            {"via": "command", "exec": ["kubectl", "exec", "-i", "login-2"]},
            False,
        ),
    ],
    ids=["same-ssh", "host", "port", "jump", "via", "same-command", "command"],
)
def test_campaign_without_records_counts_apart_from_another_logins_records(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    a_access: dict[str, Any],
    b_access: dict[str, Any],
    pooled: bool,
) -> None:
    """Campaign b mounts the plan target at a's path and ran no plan job. Its
    site copy differs from a's in its name, limits, and sbatch options. Its jobs
    pool with a's when its access reaches a's login node by the same `via`,
    host, port, and jump host, or by the same command, and count apart when one
    of those differs.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    b = campaign_dir(
        tmp_path,
        "b",
        nonce="b" * 16,
        lost=False,
        suffix="0000000b",
        selected={0: None, 1: None},
    )
    _write_slurm_site(a, ["--constraint=zone-a"])
    _write_slurm_site(b, ["--constraint=zone-b", "--exclude=node-1"])
    _site_copy(a, "c1", a_access)
    limits = {"max_nodes": 2, "max_job_minutes": 45, "max_node_hours": 3}
    _site_copy(b, "c2", b_access | {"timeout_s": 90}, limits=limits)
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    actual = {
        "missing": [
            (m["job_id"], m["target"], m["records"]) for m in summary["missing_jobs"]
        ],
        "gate": _plan_gate(summary),
        "coverage": _coverage(view),
        "rail": _rail_outcomes(view),
    }
    if not pooled:
        assert actual == {
            "missing": [("07dacfe0c46a", "fs", []), ("e4f0adf9fca0", "fs", [])],
            "gate": ("fail", 2, 4),
            "coverage": {
                "value": "2 / 4",
                "caption": "planned jobs with an ok record",
                "state": "fail",
                "rows": ["selftest.sleep"],
            },
            "rail": {"fs": [["missing", "missing record"]]},
        }
    else:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "coverage": COMPLETE_COVERAGE,
            "rail": {},
        }


@pytest.mark.parametrize(
    "a_record", [False, True], ids=["both-recordless", "a-recorded"]
)
def test_campaigns_without_records_share_one_label_whatever_their_login_nodes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], a_record: bool
) -> None:
    """Campaigns a and b reach different login nodes. Campaign b lost J1 without
    a record. When a also left no record at the path, both jobs take the plan
    target name and count once. When a kept its record, b's job counts apart
    from a's.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, repeat=1)
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, repeat=1, suffix="0000000b")
    if not a_record:
        _leave_j1_lost(a)
    _leave_j1_lost(b, suffix="0000000b")
    _site_copy(a, "c1", SSH)
    _site_copy(b, "c2", SSH | {"host": "login-2"})
    control = campaign_dir(
        tmp_path,
        "control",
        nonce="c" * 16,
        repeat=1,
        lost=False,
        mount="/mnt/control",
        suffix="0000000c",
    )
    out = tmp_path / "out"
    code, doc = report(
        capsys, str(a), str(b), str(control / "records"), "--out", str(out)
    )
    assert code == 0, doc

    summary = _summary(out)
    assert {
        "gate": _plan_gate(summary),
        "missing": [
            (m["job_id"], m["target"], m["records"]) for m in summary["missing_jobs"]
        ],
        "lost": [
            (r["campaign"], r["target_label"], r["records"])
            for r in summary["attempts"]
            if r["outcome"] == "lost"
        ],
    } == (
        {
            "gate": ("fail", 1, 2),
            "missing": [(J1, "fs", [])],
            "lost": [
                (
                    "a",
                    "ext4:/mnt/fixture",
                    ["selftest.sleep-20261001T120100Z-00000000"],
                ),
                ("b", "fs", []),
            ],
        }
        if a_record
        else {
            "gate": ("fail", 0, 1),
            "missing": [(J1, "fs", [])],
            "lost": [("a", "fs", []), ("b", "fs", [])],
        }
    )


@pytest.mark.parametrize("host", ["login-2", "login-1"], ids=["host", "renamed"])
def test_lost_attempts_of_a_campaign_without_records_stay_off_another_logins_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], host: str
) -> None:
    """Campaign b lost both jobs at a's path and left no record. When b's site
    reaches another login node, its lost attempts stay off a's point and count
    on the fs rail entry of its missing jobs. When b's site copy differs only
    in its name, they read on a's point.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, suffix=suffix)
    _leave_both_jobs_lost(b, suffix=suffix)
    _site_copy(a, "c1", SSH)
    _site_copy(b, "c2", SSH | {"host": host})
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    row = _numbers_row(view)
    actual = {
        "missing": [(m["job_id"], m["target"]) for m in summary["missing_jobs"]],
        "gate": _plan_gate(summary),
        "caveats": row["caveats"],
        "notes": [n["text"] for n in row["attempt_notes"]],
        "rail": _rail_outcomes(view),
    }
    if host == "login-2":
        assert actual == {
            "missing": [("07dacfe0c46a", "fs"), ("e4f0adf9fca0", "fs")],
            "gate": ("fail", 2, 4),
            "caveats": [],
            "notes": [],
            "rail": {"fs": [["missing", "missing record, 2 lost attempts"]]},
        }
    else:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "caveats": ["2 lost attempts"],
            "notes": [
                f"job {job_id}: lost in b attempt 1 (30 min limit, placement "
                "unknown); counted record from a (30 min limit, placement unknown)"
                for job_id in ("07dacfe0c46a", "e4f0adf9fca0")
            ],
            "rail": {},
        }


@pytest.mark.parametrize("other_login", [True, False], ids=["with-a", "loose-only"])
def test_loose_records_label_a_campaign_without_records_unless_another_login_has_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], other_login: bool
) -> None:
    """Campaign b ran no plan job. Loose ok records of both jobs sit at its
    path. They label and cover b's jobs, unless campaign a, whose site reaches
    another login node, gives a record of their label there.
    """
    b = campaign_dir(
        tmp_path,
        "b",
        nonce="b" * 16,
        lost=False,
        suffix="0000000b",
        selected={0: None, 1: None},
    )
    _site_copy(b, "c1", SSH)
    loose = _loose_records(tmp_path, (J1, 9, "0000000e"), (J2, 10, "0000000e"))
    dirs = [str(b), str(loose)]
    if other_login:
        a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
        _site_copy(a, "c2", SSH | {"host": "login-2"})
        dirs.insert(0, str(a))
    out = tmp_path / "out"
    code, doc = report(capsys, *dirs, "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert (
        [(m["job_id"], m["target"]) for m in summary["missing_jobs"]],
        _plan_gate(summary),
    ) == (
        ([("07dacfe0c46a", "fs"), ("e4f0adf9fca0", "fs")], ("fail", 2, 4))
        if other_login
        else ([], ("ok", 2, 2))
    )


def test_named_run_mounts_without_records_take_their_paths_after_the_run_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run r holds two campaigns without records on two mounts. Both would take
    `r fs`, so each takes its paths after the run name.
    """
    east = campaign_dir(tmp_path, "east", nonce="a" * 16, mount="/mnt/east")
    _leave_both_jobs_lost(east)
    suffix = "0000000b"
    west = campaign_dir(
        tmp_path, "west", nonce="b" * 16, mount="/mnt/west", suffix=suffix
    )
    _leave_both_jobs_lost(west, suffix=suffix)
    r = make_record(
        make_phase([(0, 10**9, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        path="/mnt/other",
    )
    loose = tmp_path / f"{r.run_id}.json"
    loose.write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        "--run",
        f"r={east}",
        "--run",
        f"r={west}",
        "--run",
        f"r={loose}",
        "--out",
        str(out),
    )
    assert code == 0, doc

    summary = _summary(out)
    assert [(m["job_id"], m["target"]) for m in summary["missing_jobs"]] == [
        ("07dacfe0c46a", "r /mnt/east"),
        ("07dacfe0c46a", "r /mnt/west"),
        ("e4f0adf9fca0", "r /mnt/east"),
        ("e4f0adf9fca0", "r /mnt/west"),
    ]
    assert _plan_gate(summary) == ("fail", 0, 4)


def test_mount_without_records_whose_paths_a_record_label_takes_adds_its_campaign(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--label` gives a's records the plan target name and a loose record the
    name of b's path, so b's jobs take that path and b's name.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, mount="/mnt/vast")
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, mount="/mnt/weka", suffix=suffix)
    _leave_both_jobs_lost(b, suffix=suffix)
    r = make_record(
        make_phase([(0, 10**9, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        path="/mnt/other",
    )
    loose = tmp_path / f"{r.run_id}.json"
    loose.write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        str(a),
        str(b),
        str(loose),
        "--label",
        "ext4:/mnt/vast=fs",
        "--label",
        "ext4:/mnt/other=/mnt/weka",
        "--out",
        str(out),
    )
    assert code == 0, doc

    summary = _summary(out)
    assert {
        "missing": [(m["job_id"], m["target"]) for m in summary["missing_jobs"]],
        "rail": _rail_outcomes(graphs_view(out)),
    } == {
        "missing": [
            ("07dacfe0c46a", "/mnt/weka (b)"),
            ("e4f0adf9fca0", "/mnt/weka (b)"),
        ],
        "rail": {"/mnt/weka (b)": [["missing", "missing record, 2 lost attempts"]]},
    }


def test_job_without_own_records_at_its_paths_keeps_its_plan_target_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The campaign's only record ran job o on /mnt/other. Job s on /mnt/fixture
    never ran, so it takes its plan target name, not the label of o's record.
    """
    job = PLAN["jobs"][0]
    plan = PLAN | {
        "targets": {"fs": "/mnt/fixture", "other": "/mnt/other"},
        "jobs": [job, {**job, "name": "o", "target": "other", "params": {"ops": 20}}],
        "criteria": [],
    }
    q1 = campaign_dir(tmp_path, plan=plan, repeat=1, lost=False, selected={0: None})
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert (
        [(m["job"], m["target"]) for m in summary["missing_jobs"]],
        _plan_gate(summary),
    ) == ([("s", "fs")], ("fail", 1, 2))


def test_jobs_without_records_at_one_path_keep_their_own_plan_target_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Jobs cold and warm never ran, and the site maps both targets to one
    path, so each takes its own plan target name.
    """
    job = PLAN["jobs"][0]
    plan = PLAN | {
        "targets": {"fs": "/mnt/fixture", "cold": "/mnt/empty", "warm": "/mnt/empty"},
        "jobs": [
            job,
            {**job, "name": "cold", "target": "cold"},
            {**job, "name": "warm", "target": "warm"},
        ],
        "criteria": [],
    }
    q1 = campaign_dir(
        tmp_path, plan=plan, repeat=1, lost=False, selected={1: None, 2: None}
    )
    code, doc = report(capsys, str(q1))
    assert code == 0, doc
    assert sorted((m["job"], m["target"]) for m in doc["missing_jobs"]) == [
        ("cold", "cold"),
        ("warm", "warm"),
    ]


@pytest.mark.parametrize("failed_record", [False, True], ids=["lost", "failed"])
def test_job_missing_finding_uses_the_jobs_own_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failed_record: bool
) -> None:
    """An ok record on /mnt/weka leaves a finding for a lost job on /mnt/vast."""
    selected: dict[int, dict[str, Any] | None] | None = (
        {
            0: {
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            }
        }
        if failed_record
        else None
    )
    a = campaign_dir(
        tmp_path, "a", nonce="a" * 16, mount="/mnt/vast", selected=selected
    )
    if not failed_record:
        _leave_j1_lost(a)
    b = campaign_dir(
        tmp_path, "b", nonce="b" * 16, lost=False, mount="/mnt/weka", suffix="0000000b"
    )
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc
    summary = _summary(out)
    assert _plan_gate(summary) == ("fail", 3, 4)
    assert [
        (f["kind"], f["detail"])
        for f in summary["findings"]
        if f["kind"] == "job missing"
    ] == (
        []
        if failed_record
        else [("job missing", "job s repeat 0, job_id e4f0adf9fca0")]
    )


def test_campaign_job_counts_on_each_site_of_its_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each site plans both jobs. The missing job on /mnt/east uses its mount's
    label. Coverage counts three of four jobs, and the rail shows the lost
    attempt on /mnt/east. The Dossier rows for /mnt/east and /mnt/west have
    empty caveats.
    """
    a, b = _two_site_campaigns(tmp_path)
    _leave_j1_lost(a)
    out = tmp_path / "out"
    code, doc = report(capsys, str(a), str(b), "--out", str(out))
    assert code == 0, doc

    view = graphs_view(out)
    summary = _summary(out)
    assert {
        "missing_jobs": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "coverage": _coverage(view),
        "rail": _rail_outcomes(view),
        "numbers": {r["system"]: r["caveats"] for r in _sleep_part(view)["numbers"]},
    } == {
        "missing_jobs": [
            {
                "job_id": J1,
                "job": "s",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "ext4:/mnt/east",
                "ranks": 1,
                "params": {"ops": 10},
                "records": [],
            }
        ],
        "gate": ("fail", 3, 4),
        "coverage": {
            "value": "3 / 4",
            "caption": "planned jobs with an ok record",
            "state": "fail",
            "rows": ["selftest.sleep"],
        },
        "rail": {"ext4:/mnt/east": [["missing", "missing record, 1 lost attempt"]]},
        "numbers": {"ext4:/mnt/east": [], "ext4:/mnt/west": []},
    }


def test_named_runs_count_a_job_on_one_mount_once_per_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two runs on one mount each plan J1. Run a's ok record covers only its
    own J1. The report lists J1 as missing in run b. The rail gap names run b's
    lost attempt.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    suffix = "0000000b"
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, lost=True, suffix=suffix)
    _leave_j1_lost(b, suffix=suffix)
    out = tmp_path / "out"
    code, doc = report(capsys, "--run", f"a={a}", "--run", f"b={b}", "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert {
        "missing_jobs": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "rail": _rail_outcomes(graphs_view(out)),
    } == {
        "missing_jobs": [
            {
                "job_id": J1,
                "job": "s",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "b",
                "ranks": 1,
                "params": {"ops": 10},
                "records": [],
            }
        ],
        "gate": ("fail", 3, 4),
        "rail": {"b": [["missing", "missing record, 1 lost attempt"]]},
    }


def test_named_runs_give_a_recordless_campaign_a_label_of_its_own_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run b holds no record at the job's paths, so its jobs take the plan
    target name after the run name, apart from run a's label.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=False)
    b = campaign_dir(tmp_path, "b", nonce="b" * 16, suffix="0000000b")
    _leave_both_jobs_lost(b, suffix="0000000b")
    r = make_record(
        make_phase([(0, 10**9, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        path="/mnt/other",
    )
    loose = tmp_path / f"{r.run_id}.json"
    loose.write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        "--run",
        f"a={a}",
        "--run",
        f"b={b}",
        "--run",
        f"b={loose}",
        "--out",
        str(out),
    )
    assert code == 0, doc

    summary = _summary(out)
    assert [(m["job_id"], m["target"]) for m in summary["missing_jobs"]] == [
        ("07dacfe0c46a", "b fs"),
        ("e4f0adf9fca0", "b fs"),
    ]
    assert _plan_gate(summary) == ("fail", 2, 4)


@pytest.mark.parametrize("mode", ["records", "runs"], ids=["records", "runs"])
def test_campaign_attempts_stay_on_their_own_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], mode: str
) -> None:
    """The report counts both jobs on each site. The lost attempt on /mnt/east
    appears on its point and in its Dossier note. The point on /mnt/west has
    an empty caveat. Named runs keep that history on their run and compare points.
    """
    a, b = _two_site_campaigns(tmp_path)
    paths = (
        [str(a), str(b)]
        if mode == "records"
        else ["--run", f"east={a}", "--run", f"west={b}"]
    )
    out = tmp_path / "out"
    code, doc = report(capsys, *paths, "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    plan_results = {
        "missing_jobs": summary["missing_jobs"],
        "gate": _plan_gate(summary),
    }
    if mode == "records":
        rows = _sleep_part(graphs_view(out))["numbers"]
        assert {
            **plan_results,
            "numbers": {r["system"]: r["caveats"] for r in rows},
            "attempt_notes": {r["system"]: r["attempt_notes"] for r in rows},
            "runs": {p["at"]["target"]: p["caveats"] for p in _run_points(out)},
        } == {
            "missing_jobs": [],
            "gate": ("ok", 4, 4),
            "numbers": {"ext4:/mnt/east": ["1 lost attempt"], "ext4:/mnt/west": []},
            "attempt_notes": {
                "ext4:/mnt/east": [
                    {
                        "text": (
                            f"job {J1}: lost in a attempt 1 (30 min limit, placement unknown); "
                            "counted record from a (30 min limit, placement unknown)"
                        ),
                        "href": f"../evidence.html#job-{J1}",
                    }
                ],
                "ext4:/mnt/west": [],
            },
            "runs": {"ext4:/mnt/east": "1 lost attempt", "ext4:/mnt/west": ""},
        }
    else:
        runs = _page_view(out, "run.html", "run-views")["runs"]
        assert {
            **plan_results,
            "runs": {
                run["id"]: [p["caveats"] for p in _sleep_part(run)["points"]]
                for run in runs
            },
            "compare": {p["run"]: p["caveats"] for p in _compare_points(out)},
        } == {
            "missing_jobs": [],
            "gate": ("ok", 4, 4),
            "runs": {"east": ["1 lost attempt"], "west": [""]},
            "compare": {"east": "1 lost attempt", "west": ""},
        }


def test_compare_keeps_the_second_named_runs_attempt_history(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compare keeps the second named run's lost attempt on its point. The first
    run has different jobs and keeps an empty caveat.
    """
    plan = copy.deepcopy(PLAN)
    plan["jobs"][0]["params"] = {"ops": 20}
    before = campaign_dir(
        tmp_path, "before", nonce="aaaaaaaaaaaaaaaa", lost=False, ops=20, plan=plan
    )
    after = campaign_dir(
        tmp_path, "after", nonce="bbbbbbbbbbbbbbbb", lost=True, suffix="0000000b"
    )
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        "--run",
        f"before={before}",
        "--run",
        f"after={after}",
        "--out",
        str(out),
    )
    assert code == 0, doc
    assert {p["run"]: p["caveats"] for p in _compare_points(out)} == {
        "before": "",
        "after": "1 lost attempt",
    }


def test_named_runs_keep_attempt_history_on_their_own_campaign_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run b's campaign passed at once. Its point names no attempt of run a's
    campaign.
    """
    a = campaign_dir(tmp_path, "q1", lost=True)
    b = campaign_dir(
        tmp_path, "q2", nonce="bbbbbbbbbbbbbbbb", lost=False, suffix="0000000b"
    )
    out = tmp_path / "out"
    code, doc = report(capsys, "--run", f"a={a}", "--run", f"b={b}", "--out", str(out))
    assert code == 0, doc

    runs = _page_view(out, "run.html", "run-views")["runs"]
    assert {
        "compare": {p["run"]: p["caveats"] for p in _compare_points(out)},
        "runs": {
            run["id"]: [p["caveats"] for p in _sleep_part(run)["points"]]
            for run in runs
        },
    } == {
        "compare": {"a": "1 lost attempt", "b": ""},
        "runs": {"a": ["1 lost attempt"], "b": [""]},
    }


@pytest.fixture
def recordless_campaign(tmp_path: Path) -> Path:
    """Write a campaign where s passed and t lost its only attempt."""
    plan = copy.deepcopy(PLAN)
    first = plan["jobs"][0]
    plan["jobs"].append({**first, "name": "t", "params": {"ops": 20}})
    plan["criteria"] = []
    campaign = campaign_dir(
        tmp_path, "c", lost=False, plan=plan, repeat=1, selected={1: None}
    )
    _, missing = expand(load_plan(campaign / "plan.yaml"))
    job_id = missing.spec.job_id
    cache = campaign / "campaign.json"
    doc = json.loads(cache.read_text())
    doc["jobs"].append(
        {
            **doc["jobs"][1],
            "job_id": job_id,
            "job": "t",
            "attempt": 1,
            "state": "failed",
        }
    )
    cache.write_text(json.dumps(doc))
    markers(
        campaign / "jobs" / job_id / "attempts" / "1",
        exit_code="143\n",
        started="1\n",
        **{"log.tail": f"ranks_started 1\nprism: rank 0 setup start\n{SRUN}\n"},
    )
    return campaign


def test_campaign_record_path_reports_a_recordless_job_on_its_mount(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recordless_campaign: Path
) -> None:
    """A campaign's recordless job uses the mount's report label. The rail and
    Dossier name its lost attempt, and the Coverage tile opens its benchmark.
    """
    out = tmp_path / "out"
    code, doc = report(capsys, str(recordless_campaign), "--out", str(out))
    assert code == 0, doc

    view = graphs_view(out)
    assert {
        "missing_jobs": _summary(out)["missing_jobs"],
        "rail": _rail_outcomes(view),
        "dossier": _sleep_part(view)["lead"]["spec"]["coverage"]["places"],
        "coverage": _coverage(view),
    } == {
        "missing_jobs": [
            {
                "job_id": "f98fe461139d",
                "job": "t",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "ext4:/mnt/fixture",
                "ranks": 1,
                "params": {"ops": 20},
                "records": [],
            }
        ],
        "rail": {"ext4:/mnt/fixture": [["missing", "missing record, 1 lost attempt"]]},
        "dossier": {"1r·1n": {"ext4:/mnt/fixture": "missing record, 1 lost attempt"}},
        "coverage": {
            "value": "1 / 2",
            "caption": "planned jobs with an ok record",
            "state": "fail",
            "rows": ["selftest.sleep"],
        },
    }


def test_campaign_job_ignores_a_record_of_its_job_on_another_target(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recordless_campaign: Path
) -> None:
    """The campaign's job stays missing on its mount when its only ok record
    comes from a different mount. The rail shows the lost attempt on the
    campaign's mount. Both run page points keep empty caveats.
    """
    _, missing = expand(load_plan(recordless_campaign / "plan.yaml"))
    loose = tmp_path / "loose"
    loose.mkdir()
    r = record(
        missing.spec.job_id,
        9,
        mount="/other/fs",
        suffix="0000000e",
        params=recorded(missing.spec),
    )
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(recordless_campaign), str(loose), "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert {
        "missing_jobs": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "rail": _rail_outcomes(graphs_view(out)),
        "runs": {p["at"]["target"]: p["caveats"] for p in _run_points(out)},
    } == {
        "missing_jobs": [
            {
                "job_id": "f98fe461139d",
                "job": "t",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "ext4:/mnt/fixture",
                "ranks": 1,
                "params": {"ops": 20},
                "records": [],
            }
        ],
        "gate": ("fail", 1, 2),
        "rail": {"ext4:/mnt/fixture": [["missing", "missing record, 1 lost attempt"]]},
        "runs": {"ext4:/mnt/fixture": "", "ext4:/other/fs": ""},
    }


@pytest.mark.parametrize(
    ("ops", "failed"),
    [(30, False), (20, False), (30, True)],
    ids=["wrong-work", "planned-work", "failed-wrong-work"],
)
def test_campaign_gap_keeps_attempts_off_records_of_other_work(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    recordless_campaign: Path,
    ops: int,
    failed: bool,
) -> None:
    """Only a record of t's work can take its lost attempt off the gap."""
    _, missing = expand(load_plan(recordless_campaign / "plan.yaml"))
    r = record(
        missing.spec.job_id,
        9,
        suffix="0000000e",
        params={**recorded(missing.spec), "ops": ops},
    )
    if failed:
        r = r.model_copy(
            update={
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            }
        )
    loose = tmp_path / f"{r.run_id}.json"
    loose.write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(recordless_campaign), str(loose), "--out", str(out))
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    numbers = _sleep_part(view)["numbers"]
    actual = {
        "missing": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "rail": _rail_outcomes(view),
        "dossier": _sleep_part(view)["lead"]["spec"]["coverage"]["places"],
        "numbers": [(n["caveats"], len(n["attempt_notes"])) for n in numbers],
        "points": [p["caveats"] for p in _run_points(out)],
    }
    if ops == 20:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "rail": {},
            "dossier": {},
            "numbers": [([], 0), (["1 lost attempt"], 1)],
            "points": ["", "1 lost attempt"],
        }
    else:
        assert actual == {
            "missing": [
                {
                    "job_id": "f98fe461139d",
                    "job": "t",
                    "repeat_index": 0,
                    "scenario": "selftest.sleep",
                    "target": "ext4:/mnt/fixture",
                    "ranks": 1,
                    "params": {"ops": 20},
                    "records": [],
                }
            ],
            "gate": ("fail", 1, 2),
            "rail": {
                "ext4:/mnt/fixture": (
                    [
                        ["failed", "failed: io_error"],
                        ["missing", "missing record, 1 lost attempt"],
                    ]
                    if failed
                    else [["missing", "missing record, 1 lost attempt"]]
                )
            },
            "dossier": {
                "1r·1n": {
                    "ext4:/mnt/fixture": (
                        "missing record, 1 lost attempt, failed: io_error"
                        if failed
                        else "missing record, 1 lost attempt"
                    )
                }
            },
            "numbers": [([], 0)] if failed else [([], 0), ([], 0)],
            "points": [""] if failed else ["", ""],
        }
        assert all(n["attempt_notes"] == [] for n in numbers)


@pytest.mark.parametrize("ops", [30, 10], ids=["other-work", "own-work"])
def test_point_of_other_work_beside_a_failed_record_of_the_job_names_no_attempt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ops: int
) -> None:
    """When J1 is missing, its failed record gives the lost attempt to its
    cell. A point of other work names none on the graphs page or the run page.
    """
    q1 = campaign_dir(
        tmp_path,
        "q1",
        lost=True,
        selected={
            0: {
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            },
        },
    )
    first, _ = expand(load_plan(q1 / "plan.yaml"))
    r = record(J1, 9, suffix="0000000e", params={**recorded(first.spec), "ops": ops})
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(loose), "--out", str(out))
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    actual = {
        "missing_jobs": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "rail": _rail_outcomes(view),
        "numbers": {
            row["params"].get("ops"): (row["caveats"], row["attempt_notes"])
            for row in _sleep_part(view)["numbers"]
        },
        "points": {p["at"].get("ops"): p["caveats"] for p in _run_points(out)},
    }
    if ops == 30:
        expected: dict[str, object] = {
            "missing_jobs": [
                {
                    "job_id": "e4f0adf9fca0",
                    "job": "s",
                    "repeat_index": 0,
                    "scenario": "selftest.sleep",
                    "target": "ext4:/mnt/fixture",
                    "ranks": 1,
                    "params": {"ops": 10},
                    "records": ["selftest.sleep-20261001T120100Z-00000000"],
                }
            ],
            "gate": ("fail", 1, 2),
            "rail": {},
            "numbers": {
                "10": (
                    ["1 lost attempt"],
                    [
                        {
                            "text": (
                                "job e4f0adf9fca0: lost in q1 attempt 1 "
                                "(30 min limit, placement unknown)"
                            ),
                            "href": "../evidence.html#job-e4f0adf9fca0",
                        }
                    ],
                ),
                "30": ([], []),
            },
            "points": {"10": "1 lost attempt", "30": ""},
        }
    else:
        expected = {
            "missing_jobs": [],
            "gate": ("ok", 2, 2),
            "rail": {},
            "numbers": {
                None: (
                    ["1 lost attempt"],
                    [
                        {
                            "text": (
                                "job e4f0adf9fca0: lost in q1 attempt 1 (30 min limit, "
                                "placement unknown); counted record from an unknown campaign"
                            ),
                            "href": "../evidence.html#job-e4f0adf9fca0",
                        }
                    ],
                ),
            },
            "points": {None: "1 lost attempt"},
        }
    assert actual == expected


@pytest.mark.parametrize("other_work", [True, False], ids=["other-work", "own-work"])
def test_run_page_lost_level_names_attempts_only_for_the_jobs_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], other_work: bool
) -> None:
    """The run page names a lost attempt at a failed rank level of the job's
    work. A later failure of other work at the same job id shows its error alone.
    """
    plan = PLAN | {
        "jobs": [
            {
                "name": "create",
                "scenario": "metadata.create",
                "target": "fs",
                "matrix": {"ranks": [1, 4]},
                "params": {"files_per_rank": 10},
                "repeat": 1,
            }
        ],
        "criteria": [],
    }
    first, _ = expand(QualificationPlan.model_validate(plan))

    def create(
        minute: int, ranks: int, files: int, *, failed: bool = False
    ) -> RunRecord:
        start = T0 + timedelta(minutes=minute)
        return make_record(
            make_phase([(0, 10**9, 0, files)] * ranks, name="create", started_at=start),
            scenario="metadata.create",
            params=recorded(first.spec) | {"files_per_rank": files},
            started_at=start,
            status="failed" if failed else "ok",
            error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
            if failed
            else None,
        )

    q1 = campaign_dir(
        tmp_path,
        "q1",
        lost=True,
        plan=plan,
        repeat=1,
        selected={
            i: {
                "scenario": r.scenario,
                "run_id": r.run_id,
                "phases": r.phases,
                "status": r.status,
                "error": r.error,
            }
            for i, r in enumerate((create(1, 1, 10, failed=True), create(2, 4, 10)))
        },
    )
    loose = tmp_path / "loose"
    loose.mkdir()
    r = create(3, 2, 30)
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    if other_work:
        r = create(9, 1, 30, failed=True).model_copy(
            update={"job_id": first.spec.job_id}
        )
        (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(loose), "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert summary["missing_jobs"] == [
        {
            "job_id": "6fd88f373d71",
            "job": "create",
            "repeat_index": 0,
            "scenario": "metadata.create",
            "target": "ext4:/mnt/fixture",
            "ranks": 1,
            "params": {"files_per_rank": 10},
            "records": ["metadata.create-20261001T120100Z-00000000"],
        }
    ]
    assert _plan_gate(summary) == ("fail", 1, 2)

    (run,) = _page_view(out, "run.html", "run-views")["runs"]
    (bench,) = run["benchmarks"]
    (part,) = bench["parts"]
    (sweep,) = part["sweeps"]
    assert sweep["x"] == "ranks"
    assert {
        part["points"][line["points"][0]]["at"]["files_per_rank"]: line["lost"]
        for line in sweep["lines"]
    } == (
        {"10": [], "30": [{"x": 1, "reason": "failed (io_error)"}]}
        if other_work
        else {"10": [{"x": 1, "reason": "failed (io_error), 1 lost attempt"}], "30": []}
    )


@pytest.mark.parametrize("ops", [30, 10], ids=["other-work", "own-work"])
def test_covered_job_names_its_attempts_only_on_records_of_its_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ops: int
) -> None:
    """J1 lost its first attempt and passed its second. A later loose ok record
    of J1's job id names J1's lost attempt only when it ran J1's work.
    """
    c = campaign_dir(tmp_path, "c", lost=True)
    first, _ = expand(load_plan(c / "plan.yaml"))
    r = record(J1, 9, suffix="0000000e", params={**recorded(first.spec), "ops": ops})
    loose = tmp_path / "loose"
    loose.mkdir()
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(c), str(loose), "--out", str(out))
    assert code == 0, doc

    summary, view = _summary(out), graphs_view(out)
    actual = {
        "missing": summary["missing_jobs"],
        "gate": _plan_gate(summary),
        "numbers": {
            row["params"].get("ops"): (
                row["caveats"],
                [n["text"] for n in row["attempt_notes"]],
            )
            for row in _sleep_part(view)["numbers"]
        },
        "points": {p["at"].get("ops"): p["caveats"] for p in _run_points(out)},
    }
    lost = "job e4f0adf9fca0: lost in c attempt 1 (30 min limit, placement unknown)"
    if ops == 30:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "numbers": {"10": (["1 lost attempt"], [lost]), "30": ([], [])},
            "points": {"10": "1 lost attempt", "30": ""},
        }
    else:
        assert actual == {
            "missing": [],
            "gate": ("ok", 2, 2),
            "numbers": {
                None: (
                    ["1 lost attempt"],
                    [f"{lost}; counted record from an unknown campaign"],
                )
            },
            "points": {None: "1 lost attempt"},
        }


@pytest.mark.parametrize("plan", [False, True], ids=["records", "plan"])
def test_attempts_list_the_records_bound_to_their_campaign_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], plan: bool
) -> None:
    """Without a plan, each plan attempt lists the records bound to its job.
    With `--plan`, and for the canary, an attempt lists none.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    out = tmp_path / "out"
    argv = ["--plan", str(q1 / "plan.yaml")] if plan else []
    code, doc = report(capsys, str(q1), *argv, "--out", str(out))
    assert code == (5 if plan else 0), doc

    first = "selftest.sleep-20261001T120100Z-00000000"
    second = "selftest.sleep-20261001T120200Z-00000000"
    assert [
        (a["job_id"], a["attempt"], a["records"]) for a in _summary(out)["attempts"]
    ] == [
        ("cccccccccccc", 1, None),
        ("cccccccccccc", 2, None),
        (J1, 1, None if plan else [first]),
        (J1, 2, None if plan else [first]),
        (J2, 1, None if plan else [second]),
    ]


@pytest.mark.parametrize("ops", [20, 10], ids=["other-work", "own-work"])
def test_explicit_plan_names_no_attempt_through_a_record_of_other_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ops: int
) -> None:
    """J1 lost its first attempt, then its record ran `ops`. Under `--plan`,
    a record of other work in job t's cell gives t's point no attempt words.
    """
    job = PLAN["jobs"][0]
    plan = PLAN | {"jobs": [job, {**job, "name": "t", "params": {"ops": 20}}]}
    first = expand(QualificationPlan.model_validate(plan))[0]
    params = {**recorded(first.spec), "ops": ops}
    c = campaign_dir(tmp_path, plan=plan, repeat=1, selected={0: {"params": params}})
    out = tmp_path / "out"
    code, doc = report(
        capsys, str(c), "--plan", str(c / "plan.yaml"), "--out", str(out)
    )
    assert code == 5, doc

    assert [(p["at"], p["caveats"]) for p in _run_points(out)] == (
        [({}, "")]
        if ops == 20
        else [({"ops": "10"}, "1 lost attempt"), ({"ops": "20"}, "")]
    )


def test_explicit_plan_keeps_a_jobs_label_beside_a_record_of_other_work(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """J1's attempts keep its label when a loose record with its job id ran
    job t's work. Only J1's point names its lost attempt.
    """
    job = PLAN["jobs"][0]
    plan = PLAN | {"jobs": [job, {**job, "name": "t", "params": {"ops": 20}}]}
    first = expand(QualificationPlan.model_validate(plan))[0]
    c = campaign_dir(tmp_path, plan=plan, repeat=1)
    loose = tmp_path / "loose"
    loose.mkdir()
    r = record(
        first.spec.job_id,
        9,
        suffix="0000000e",
        params={**recorded(first.spec), "ops": 20},
    )
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(
        capsys, str(c), str(loose), "--plan", str(c / "plan.yaml"), "--out", str(out)
    )
    summary = _summary(out)
    (loose_row,) = [row for row in summary["runs"] if row["run_id"] == r.run_id]
    actual = {
        "code": code,
        "points": [(p["at"], p["caveats"]) for p in _run_points(out)],
        "attempts": [
            (a["job_id"], a["attempt"], a["target_label"])
            for a in summary["attempts"]
            if a["job_id"] == J1
        ],
        "wrong_work": loose_row["wrong_work"],
    }
    assert actual == {
        "code": 5,
        "points": [({"ops": "10"}, "1 lost attempt"), ({"ops": "20"}, "")],
        "attempts": [("e4f0adf9fca0", 1, "fs"), ("e4f0adf9fca0", 2, "fs")],
        "wrong_work": "job e4f0adf9fca0: record ran params ops=20, plan expands ops=10",
    }, doc


@pytest.mark.parametrize("b_record", [False, True], ids=["recordless", "both-failed"])
def test_neighbor_layouts_of_one_job_keep_their_own_attempts(b_record: bool) -> None:
    """Campaigns a and b ran one job beside neighbors on /mnt/load and on
    /mnt/other. a lost attempt 1 and b's attempt 1 has an unknown outcome. A
    point or gap names only the attempts of its own layout. When both records
    failed, b's newer record of the job id supersedes a's, so a's lost attempt
    shows in no point or gap.
    """
    doc = neighbor_doc()
    doc["targets"]["load"] = "/mnt/load"
    doc["jobs"][0]["repeat"] = 1
    doc["jobs"][0]["neighbor"]["target"] = "load"
    plan = QualificationPlan.model_validate(doc)
    sites = [
        LOCAL_SITE.model_copy(
            update={
                "mounts": {
                    "a": MountSpec(path="/mnt/fixture"),
                    "load": MountSpec(path=path),
                }
            }
        )
        for path in ("/mnt/load", "/mnt/other")
    ]
    (job_a,), (job_b,) = (expand(plan, site) for site in sites)
    scenario = job_a.spec.scenario
    status: Literal["ok", "failed"] = "failed" if b_record else "ok"
    records = [
        ran_job(
            rec(
                0, scenario, "write-10000000", 2, 1, path="/mnt/fixture", status=status
            ),
            job_a.spec,
        )
    ]
    if b_record:
        records.append(
            ran_job(
                rec(
                    1,
                    scenario,
                    "write-10000000",
                    2,
                    1,
                    path="/mnt/fixture",
                    status="failed",
                ),
                job_b.spec,
            )
        )
    outcomes: tuple[tuple[str, Outcome], ...] = (("a", "lost"), ("b", "incomplete"))
    summary = build_summary(
        records,
        attempts=[
            AttemptRow(
                campaign=campaign,
                job_id=job_a.spec.job_id,
                job="w",
                role="plan",
                attempt=1,
                outcome=outcome,
                exit_code=None,
                run_id=None,
                reason="fixture",
            )
            for campaign, outcome in outcomes
        ],
        campaign_jobs=[
            CampaignJobs("a", sites[0], [job_a], None, {records[0].run_id}),
            CampaignJobs("b", sites[1], [job_b], None, {r.run_id for r in records[1:]}),
        ],
    )
    points = [
        c.attempts
        for part in parts_of(summary).get(scenario, {}).values()
        for c in part.cells
    ]
    assert (points, missing_reasons(summary, scenario)) == (
        ([], {"nfs4:/mnt/fixture": "failed: io_error, 1 attempt of unknown outcome"})
        if b_record
        else (
            ["1 lost attempt"],
            {"nfs4:/mnt/fixture": "missing record, 1 attempt of unknown outcome"},
        )
    )


def test_campaign_job_takes_the_label_of_its_own_records_on_a_mount_split_by_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """J1's failed record sits on export /x of a mount that the report labels
    twice. J1 takes its own record's label. Its missing job and lost attempt
    stay on the failed record's gap. The plan target name has no gap.
    """
    q1 = campaign_dir(
        tmp_path,
        "q1",
        lost=True,
        selected={
            0: {
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            }
        },
    )
    for path in (q1 / "records").glob("*.json"):
        stored = json.loads(path.read_text())
        stored["target"]["mount_source"] = (
            "srv:/x" if stored["job_id"] == J1 else "srv:/y"
        )
        path.write_text(json.dumps(stored))

    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    assert {
        "missing_jobs": _summary(out)["missing_jobs"],
        "rail": _rail_outcomes(graphs_view(out)),
    } == {
        "missing_jobs": [
            {
                "job_id": J1,
                "job": "s",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "ext4:/mnt/fixture (/x)",
                "ranks": 1,
                "params": {"ops": 10},
                "records": ["selftest.sleep-20261001T120100Z-00000000"],
            }
        ],
        "rail": {
            "ext4:/mnt/fixture (/x)": [["failed", "failed: io_error, 1 lost attempt"]]
        },
    }


@pytest.fixture
def other_filesystem_records(tmp_path: Path) -> Path:
    """Write an unrelated xfs record on the campaign's ext4 path."""
    loose = tmp_path / "loose"
    loose.mkdir()
    r = make_record(
        make_phase([(0, 10**9, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10},
        run_id="selftest.sleep-20261001T125000Z-0000000c",
        path="/mnt/fixture",
        fs_type="xfs",
    )
    (loose / f"{r.run_id}.json").write_text(r.model_dump_json())
    return loose


def test_recordless_job_uses_its_campaigns_label_when_its_mount_has_two_labels(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    recordless_campaign: Path,
    other_filesystem_records: Path,
) -> None:
    """The missing job takes the ext4 label of the campaign's own record."""
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        str(recordless_campaign),
        str(other_filesystem_records),
        "--out",
        str(out),
    )
    assert code == 0, doc

    summary = _summary(out)
    assert summary["missing_jobs"] == [
        {
            "job_id": "f98fe461139d",
            "job": "t",
            "repeat_index": 0,
            "scenario": "selftest.sleep",
            "target": "ext4:/mnt/fixture",
            "ranks": 1,
            "params": {"ops": 20},
            "records": [],
        }
    ]
    assert _plan_gate(summary) == ("fail", 1, 2)


def test_campaign_without_own_records_at_a_mount_with_two_labels_uses_its_plan_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    recordless_campaign: Path,
    other_filesystem_records: Path,
) -> None:
    """Without its own record, a campaign uses fs when neither label is unique."""
    (s,) = (recordless_campaign / "records").glob("*.json")
    s.rename(other_filesystem_records / s.name)
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        str(recordless_campaign),
        str(other_filesystem_records),
        "--out",
        str(out),
    )
    assert code == 0, doc

    summary = _summary(out)
    assert [
        (m["job"], m["target"], m.get("records")) for m in summary["missing_jobs"]
    ] == [
        ("s", "fs", []),
        ("t", "fs", []),
    ]
    assert _plan_gate(summary) == ("fail", 0, 2)


def test_named_runs_list_a_missing_job_under_each_campaign_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recordless_campaign: Path
) -> None:
    """Both campaigns plan t. Neither run has a record of t. Run a lost its
    only attempt at t. Run b never ran it. The report lists t under each run
    and counts two of the four planned jobs as having an ok record.
    """
    a = recordless_campaign
    b = campaign_dir(
        tmp_path,
        "d",
        nonce="bbbbbbbbbbbbbbbb",
        lost=False,
        repeat=1,
        selected={1: None},
        plan=yaml.safe_load((a / "plan.yaml").read_text()),
        suffix="0000000b",
    )
    out = tmp_path / "out"
    code, doc = report(capsys, "--run", f"a={a}", "--run", f"b={b}", "--out", str(out))
    assert code == 0, doc

    summary = _summary(out)
    assert [(row["run_name"], row["target_label"]) for row in summary["runs"]] == [
        ("a", "a"),
        ("b", "b"),
    ]
    assert {"missing_jobs": summary["missing_jobs"], "gate": _plan_gate(summary)} == {
        "missing_jobs": [
            {
                "job_id": "f98fe461139d",
                "job": "t",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "a",
                "ranks": 1,
                "params": {"ops": 20},
                "records": [],
            },
            {
                "job_id": "f98fe461139d",
                "job": "t",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "b",
                "ranks": 1,
                "params": {"ops": 20},
                "records": [],
            },
        ],
        "gate": ("fail", 2, 4),
    }


def test_explicit_plan_keeps_attempt_history_on_the_recordless_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recordless_campaign: Path
) -> None:
    """With an explicit plan, the rail uses the plan's target name and names
    the lost attempt. Coverage opens the benchmark of the recordless job.
    """
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        str(recordless_campaign),
        "--plan",
        str(recordless_campaign / "plan.yaml"),
        "--out",
        str(out),
    )
    assert code == 5, doc
    view = graphs_view(out)
    assert _rail_outcomes(view) == {
        "fs": [["missing", "missing record, 1 lost attempt"]]
    }
    assert _coverage(view) == {
        "value": "1 / 2",
        "caption": "planned jobs with an ok record",
        "state": "fail",
        "rows": ["selftest.sleep"],
    }


def test_explicit_plan_names_a_lost_attempt_of_a_job_missing_on_both_mounts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan's target fs ran on two mounts. J1 has no record on either
    mount, so the plan lists it once under fs. The rail gap names the lost
    attempt on /mnt/east.
    """
    a = campaign_dir(tmp_path, "a", nonce="a" * 16, lost=True, mount="/mnt/east")
    _leave_j1_lost(a)
    b = campaign_dir(
        tmp_path,
        "b",
        nonce="b" * 16,
        lost=False,
        mount="/mnt/west",
        suffix="0000000b",
        selected={0: None},
    )
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--plan", str(a / "plan.yaml"), str(a), str(b), "--out", str(out)
    )
    assert code == 5, doc

    assert {
        "missing_jobs": _summary(out)["missing_jobs"],
        "rail": _rail_outcomes(graphs_view(out)),
    } == {
        "missing_jobs": [
            {
                "job_id": J1,
                "job": "s",
                "repeat_index": 0,
                "scenario": "selftest.sleep",
                "target": "fs",
                "ranks": 1,
                "params": {"ops": 10},
            }
        ],
        "rail": {"fs": [["missing", "missing record, 1 lost attempt"]]},
    }


def test_campaign_flag_keeps_the_plan_target_on_a_recordless_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], recordless_campaign: Path
) -> None:
    """A recordless job keeps its plan target under the campaign flag, and the
    rail names the job's lost attempt.
    """
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--campaign", str(recordless_campaign), "--out", str(out)
    )
    assert code == 5, doc
    assert _summary(out)["missing_jobs"] == [
        {
            "job_id": "f98fe461139d",
            "job": "t",
            "repeat_index": 0,
            "scenario": "selftest.sleep",
            "target": "fs",
            "ranks": 1,
            "params": {"ops": 20},
        }
    ]
    assert _rail_outcomes(graphs_view(out)) == {
        "fs": [["missing", "missing record, 1 lost attempt"]]
    }


LONG_SBATCH = "--comment=" + "x" * 60
SLURM_PLACEMENT_ENTRIES = [
    "--constraint=zone-a",
    "--exclude=n[1-3]",
    "-w a,b",
    "-C gpu",
]
SLURM_SBATCH = [
    "--partition=p",
    "--account=acct",
    "--constraint=zone-a",
    "3 nodes excluded",
    "2 nodes listed",
    "1 node listed",
    "nodes excluded",
    "-C gpu",
    LONG_SBATCH,
]
SLURM_TABLE_CELL = (
    "--partition=p --account=acct --constraint=zone-a 3 nodes excluded "
    "2 nodes listed 1 node listed nodes excluded -C gpu --comment=" + "x" * 30 + "…"
)


def _write_slurm_site(campaign: Path, sbatch: list[str]) -> None:
    site_path = campaign / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["scheduler"] = "slurm"
    site["launch"] = {
        "command": "srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} {prism}",
        "ranks_per_node": 1,
        "partition": "p",
        "account": "acct",
        "sbatch": sbatch,
    }
    site_path.write_text(yaml.safe_dump(site))


@pytest.mark.parametrize(
    ("scheduler", "entries", "table_cell"),
    [("slurm", SLURM_SBATCH, SLURM_TABLE_CELL), ("local", [], "-")],
    ids=["slurm", "local"],
)
def test_campaign_sbatch_options_in_exports_and_tables(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    scheduler: str,
    entries: list[str],
    table_cell: str,
) -> None:
    """Campaign exports count named nodes and keep the other Slurm options whole.
    An unreadable node list gives no count. The text and Evidence tables
    shorten long entries and show a dash for a local campaign, in a column
    after the time limit.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=False)
    if scheduler == "slurm":
        *placement, short_constraint = SLURM_PLACEMENT_ENTRIES
        _write_slurm_site(
            q1, [*placement, "--nodelist c", "-xbad[", short_constraint, LONG_SBATCH]
        )

    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc
    campaigns = _summary(out)["campaigns"]
    with (out / "csv" / "campaigns.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))

    text_out = tmp_path / "text"
    assert main(["report", str(q1), "--out", str(text_out)]) == 0
    text_report = capsys.readouterr().out
    _, _, tables = text_report.partition("\ncampaigns\n")
    text_table = [
        re.split(r" {2,}", line) for line in tables.split("\n\n", 1)[0].splitlines()
    ]
    evidence = section((text_out / "evidence.html").read_text(), "Survivorship")
    evidence_table = [
        [
            unescape(re.sub(r"<[^>]+>", "", cell))
            for cell in re.findall(r"<t[dh]>(.*?)</t[dh]>", row)
        ]
        for row in re.findall(r"<tr>(.*?)</tr>", evidence.split("</table>", 1)[0])
    ]

    campaign_row = {
        "name": "q1",
        "nonce": "0123456789abcdef",
        "records": 2,
        "attempts": 3,
        "lost": 0,
        "not_started": 1,
        "verdict": "pass",
        "anchor_drift": None,
        "anchor_drift_lower_bound": False,
        "anchor_state": "none",
        "outside_window": 0,
        "max_job_minutes": 30,
        "sbatch": entries,
    }
    headers = [
        "records",
        "attempts",
        "lost",
        "not started",
        "time limit",
        "sbatch",
        "anchors",
        "outside",
        "verdict",
    ]
    values = ["q1", "2", "3", "0", "1", "30 min", table_cell, "none", "0"]
    assert doc["campaigns"] == [campaign_row]
    assert campaigns == [campaign_row]
    assert [
        {key: row[key] for key in ("name", "sbatch") if key in row} for row in csv_rows
    ] == [{"name": "q1", "sbatch": ";".join(entries)}]
    assert text_table == [["name", *headers], [*values, "pass"]]
    assert evidence_table == [["campaign", *headers], [*values, "✓ pass"]]


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param(
            "--exclusive --exclude=gpu[001-300]",
            ["--exclusive 300 nodes excluded"],
            id="combined-options",
        ),
        pytest.param(
            '"--exclude=node[06-08]"', ["3 nodes excluded"], id="quoted-option"
        ),
        pytest.param(
            "--nodelist=node[01-02] # backup nodes node[03-05]",
            ["2 nodes listed"],
            id="trailing-comment",
        ),
        pytest.param(
            "--exclude=/etc/slurm/bad_nodes", ["nodes excluded"], id="long-host-file"
        ),
        pytest.param("-w /shared/hosts", ["nodes listed"], id="short-host-file"),
        pytest.param(
            "--nodelist node[1-2],gpu[01-03]x[1-2]",
            ["8 nodes listed"],
            id="range-product",
        ),
        pytest.param("-x n[3-1]", ["nodes excluded"], id="descending-range"),
        pytest.param(
            "--constraint=zone-a # main zone",
            ["--constraint=zone-a # main zone"],
            id="no-node-list",
        ),
        pytest.param("-wa,b", ["2 nodes listed"], id="attached-short-list"),
        pytest.param(
            "--exclude=" + "a" * 64 + "[",
            ["nodes excluded"],
            id="long-unclosed-bracket",
        ),
        pytest.param(
            "--nodelist=r[00-99]c[00-99]n[00-99]s[00-99]",
            ["100000000 nodes listed"],
            id="hundred-million-hosts",
        ),
    ],
)
def test_campaign_sbatch_reads_node_lists_as_sbatch_splits_entries(
    entry: str, expected: list[str]
) -> None:
    """The campaigns column splits entries as sbatch does. It drops quotes
    and ends the line at a comment outside quotes. It replaces each node list
    option and its argument with a count and rejoins the words with single
    spaces. It counts hosts in one pass by multiplying the bracket range sizes
    in each comma item and summing the results. Host files and invalid lists
    give just the action. Entries without a node list option keep their text.
    """
    assert campaign_sbatch(LaunchSpec(command="x", sbatch=[entry])) == expected


@needs_node
@pytest.mark.parametrize(
    ("sbatch", "placement"),
    [
        pytest.param(None, "placement unknown", id="local"),
        pytest.param(
            SLURM_PLACEMENT_ENTRIES,
            "--constraint=zone-a, 3 nodes excluded, 2 nodes listed, -C gpu",
            id="slurm",
        ),
    ],
)
def test_dossier_attempt_note_links_to_the_jobs_first_evidence_row(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sbatch: list[str] | None,
    placement: str,
) -> None:
    """The Dossier numbers note names the lost attempt and the counted record's
    campaign, time limit, and placement. Slurm placement shows both forms of
    the constraint option with the node counts. The link goes to the first
    Evidence attempt row of the job, and that destination appears once.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    if sbatch is not None:
        _write_slurm_site(q1, sbatch)
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    row = _numbers_row(graphs_view(out))
    nodes, _ = drawn(out, "?view=bench&b=selftest.sleep", read_url=False)
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    links = [
        {"text": text(a), "href": a["attrs"].get("href")}
        for tr in table["children"]
        if tr["attrs"].get("class") == "rownote"
        for a in walk(tr)
        if a["tag"] == "a"
    ]
    evidence = (out / "evidence.html").read_text()
    _, _, attempts = evidence.partition("<h3>Attempts not ok</h3>")
    attempt_rows = [
        (re.findall(r'\sid="([^"]+)"', attrs), re.findall(r"<td>(.*?)</td>", body))
        for attrs, body in re.findall(
            r"<tr([^>]*)>(.*?)</tr>", attempts.split("</table>", 1)[0]
        )
    ]
    anchor = f"job-{J1}"
    note = (
        f"job {J1}: lost in q1 attempt 1 (30 min limit, {placement}); "
        f"counted record from q1 (30 min limit, {placement})"
    )
    link = {"text": note, "href": f"../evidence.html#{anchor}"}
    assert {"attempt_notes": row.get("attempt_notes")} == {"attempt_notes": [link]}
    assert [r["note"] for r in lead_table(nodes)] == [note]
    assert links == [link]
    assert [(ids, cells[:5]) for ids, cells in attempt_rows if cells[2:3] == [J1]] == [
        ([anchor], ["q1", "s", J1, "1", "lost"])
    ]
    assert re.findall(rf'\sid="({anchor})"', evidence) == [anchor]


def test_evidence_anchor_sits_on_the_first_of_a_jobs_attempts_not_ok(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job loses two attempts before it passes. The Dossier names both
    losses and the counted record's campaign. Its link anchors to just the
    first lost attempt in Evidence.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    attempts = q1 / "jobs" / J1 / "attempts"
    (attempts / "2").rename(attempts / "3")
    markers(
        attempts / "2",
        exit_code="143\n",
        started="1\n",
        **{"log.tail": f"ranks_started 1\nprism: rank 0 setup start\n{SRUN}\n"},
    )
    cache = q1 / "campaign.json"
    campaign = json.loads(cache.read_text())
    (job,) = [j for j in campaign["jobs"] if j["job_id"] == J1]
    job["attempt"] = 3
    cache.write_text(json.dumps(campaign))
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    evidence = (out / "evidence.html").read_text()
    _, _, not_ok = evidence.partition("<h3>Attempts not ok</h3>")
    attempt_rows = [
        (re.findall(r'\sid="([^"]+)"', attrs), cells[:5])
        for attrs, body in re.findall(
            r"<tr([^>]*)>(.*?)</tr>", not_ok.split("</table>", 1)[0]
        )
        if (cells := re.findall(r"<td>(.*?)</td>", body))[2:3] == [J1]
    ]
    anchor = f"job-{J1}"
    assert {
        "rows": attempt_rows,
        "anchors": re.findall(rf'\sid="({anchor})"', evidence),
        "attempt_notes": _numbers_row(graphs_view(out))["attempt_notes"],
    } == {
        "rows": [
            ([anchor], ["q1", "s", J1, "1", "lost"]),
            ([], ["q1", "s", J1, "2", "lost"]),
        ],
        "anchors": [anchor],
        "attempt_notes": [
            {
                "text": (
                    f"job {J1}: lost in q1 attempts 1, 2 (30 min limit, placement unknown); "
                    "counted record from q1 (30 min limit, placement unknown)"
                ),
                "href": f"../evidence.html#{anchor}",
            }
        ],
    }


def test_attempt_and_campaign_terms_link_from_the_dashboard_pages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The glossary defines Attempt and Campaign. The graphs, run, and compare
    pages link both definitions in their Terms notes.
    """
    q1 = campaign_dir(tmp_path, "q1", lost=True)
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0, doc

    page_links = {}
    for page in ("graphs.html", "run.html", "compare.html"):
        html = (out / "explorer" / page).read_text()
        notes = re.findall(r'<p class="note terms">Terms: (.*?)</p>', html)
        page_links[page] = {
            (href, name)
            for snippet in notes
            for href, name in re.findall(
                r'<a href="(glossary\.html#(?:attempt|campaign))"[^>]*>([^<]+)</a>',
                snippet,
            )
        }
    links = {
        ("glossary.html#attempt", "Attempt"),
        ("glossary.html#campaign", "Campaign"),
    }
    assert {
        "glossary": sorted(GLOSSARY.keys() & {"Attempt", "Campaign"}),
        "pages": page_links,
    } == {
        "glossary": ["Attempt", "Campaign"],
        "pages": {"graphs.html": links, "run.html": links, "compare.html": links},
    }
