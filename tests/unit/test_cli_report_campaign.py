# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism report --campaign`: the usage and validation errors, the campaign tables
of the text report and the JSON document, the worst verdict of several
campaigns, and `--label` on the plan cells."""

import copy
import csv
import hashlib
import json
import math
import re
import shutil
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from support import report_oracle as oracle
from support.dashboard import section
from support.records import T0, make_phase, make_record
from test_agent_cost import CPU_64

from prism_bench.cli import main
from prism_bench.plan import JobSpec, QualificationPlan, expand
from prism_bench.record import RunRecord, SideFile
from prism_bench.remote.campaign import (
    Campaign,
    CampaignDeploy,
    CampaignJob,
    write_campaign,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.stats import FIO_TOP_BIN_EDGE_NS as EDGE

SECOND = 10**9
PLAN: dict[str, Any] = {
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
            "repeat": 2,
        }
    ],
    "criteria": [
        {
            "job": "s",
            "phase": "sleep",
            "metric": "ops_per_s",
            "op": ">=",
            "value": 5,
            "unit": "ops/s",
            "aggregate": "median",
            "timing": "any",
        }
    ],
}
J1, J2 = (p.spec.job_id for p in expand(QualificationPlan.model_validate(PLAN)))
ANCHOR = {
    "scenario": "selftest.sleep",
    "params": {"ops": 10},
    "target": "fs",
    "ranks": 1,
}
A1, _, _, A2 = (
    p.spec.job_id
    for p in expand(QualificationPlan.model_validate({**PLAN, "anchor": ANCHOR}))
)
CANARY = "cccccccccccc"
SRUN = "srun: error: node-b: tasks 4-7: Exited with exit code 4"


def record(
    job_id: str,
    minute: int,
    ops: int = 10,
    mount: str = "/mnt/fixture",
    suffix: str = "00000000",
    ranks: int = 1,
    params: dict[str, Any] | None = None,
) -> RunRecord:
    """A `selftest.sleep` record of `job_id` with `params`, `{"ops": 10}` when
    None, on `mount`, whose `ranks` ranks each ran `ops` ops in 1 s, starting
    `minute` minutes after T0, whose run id ends in `suffix`."""
    return make_record(
        make_phase([(0, SECOND, 0, ops)] * ranks, name="sleep"),
        scenario="selftest.sleep",
        params={"ops": 10} if params is None else params,
        job_id=job_id,
        run_id=f"selftest.sleep-20261001T12{minute:02d}00Z-{suffix}",
        started_at=T0 + timedelta(minutes=minute),
        path=mount,
    )


def campaign_dir(
    root: Path,
    name: str = "q1",
    nonce: str | None = "0123456789abcdef",
    lost: bool = True,
    ops: int = 10,
    sha: str = "ab" * 32,
    mount: str = "/mnt/fixture",
    anchor: tuple[int, int] | None = None,
    repeat: int = 2,
    earlier: dict[str, Any] | None = None,
    selected: dict[int, dict[str, Any] | None] | None = None,
    plan: dict[str, Any] | None = None,
    *,
    canary_first_ok: bool = False,
    suffix: str = "00000000",
    minutes: int = 30,
) -> Path:
    """Write the campaign dir `root/<name>` of `plan`, PLAN when None, with
    `repeat` repeats of each job, as fetch leaves it once every job succeeded:
    the canary, whose first attempt started no rank before a successful retry,
    or whose first attempt passed when `canary_first_ok` is set, the first
    planned job, J1 of PLAN, whose attempt 1 exited 4 with a failed record that
    holds the fields `earlier` when that is given, else died of SIGTERM without
    a record when `lost`, and whose last attempt passed, and each later planned
    job, which passed at once. The last record of the planned job at index `i`
    of the plan's expand list, anchor runs left out, holds the fields
    `selected[i]`, and its attempt exited 4 when that record failed. A planned
    job whose `selected[i]` is None never ran: it has no record, no attempt,
    and no entry in `campaign.json`. Each plan
    record holds its job's params as the runner records them, every default
    filled in, and ran on its job's ranks, each rank `ops` ops in 1 s, on its
    site's mount of its target, `mount` for target fs and the plan's path for
    any other. With `anchor`, the plan has ANCHOR, whose start run A1
    passed before J1 and whose end run A2 passed after the second planned job,
    with the two counts of ops in 1 s. `suffix` replaces the default run id
    suffix and `minutes` sets the campaign's job time limit. Return the dir."""
    directory = root / name
    directory.mkdir()
    plan = copy.deepcopy(PLAN if plan is None else plan)
    for each in plan["jobs"]:
        each["repeat"] = repeat
    if anchor is not None:
        plan["anchor"] = ANCHOR
    (directory / "plan.yaml").write_text(yaml.safe_dump(plan))
    mounts = {k: mount if k == "fs" else path for k, path in plan["targets"].items()}
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "local",
        "mounts": mounts,
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "access": {"via": "local", "workdir": "/w"},
        "limits": {"max_nodes": 1, "max_job_minutes": 30, "max_node_hours": 2},
    }
    (directory / "site.yaml").write_text(yaml.safe_dump(site))
    planned = [
        p
        for p in expand(QualificationPlan.model_validate(plan))
        if p.spec.anchor is None
    ]
    fields = selected or {}
    attempted = [(i, p) for i, p in enumerate(planned) if fields.get(i, {}) is not None]
    first = planned[0]
    retried = (lost or earlier is not None) and (0, first) in attempted
    j1 = 2 if retried else 1
    canary_attempt = 1 if canary_first_ok else 2
    runs = {(f"canary/jobs/{CANARY}", canary_attempt): record(CANARY, 0, suffix=suffix)}
    for i, p in attempted:
        # Minute 3 is the anchor end's.
        r = record(
            p.spec.job_id,
            i + 1 if i < 2 else i + 2,
            ops,
            mounts[p.target],
            suffix=suffix,
            ranks=p.spec.ranks,
            params=recorded(p.spec),
        )
        update = fields.get(i) or {}
        runs[f"jobs/{p.spec.job_id}", j1 if i == 0 else 1] = r.model_copy(update=update)
    if anchor is not None:
        runs[f"jobs/{A1}", 1] = record(A1, 0, anchor[0], mount, "0000000a")
        runs[f"jobs/{A2}", 1] = record(A2, 3, anchor[1], mount, suffix=suffix)
    for (jobs_dir, n), r in runs.items():
        records = directory / jobs_dir.split("jobs/")[0] / "records"
        records.mkdir(parents=True, exist_ok=True)
        (records / f"{r.run_id}.json").write_text(r.model_dump_json())
        tail = "ranks_started 1\nprism: rank 0 setup start\n"
        tail += f"prism-out/records/{r.run_id}.json\n"
        markers(
            directory / jobs_dir / "attempts" / str(n),
            exit_code="0\n" if r.status == "ok" else "4\n",
            started="1\n",
            **{"log.tail": tail},
        )
    if not canary_first_ok:
        markers(
            directory / "canary" / "jobs" / CANARY / "attempts" / "1",
            exit_code="233\n",
            started="1\n",
            **{"log.tail": "ranks_started 0\nsrun: error\n"},
        )
    if retried and earlier is None:
        markers(
            directory / "jobs" / first.spec.job_id / "attempts" / "1",
            exit_code="143\n",
            started="1\n",
            **{"log.tail": f"ranks_started 1\nprism: rank 0 setup start\n{SRUN}\n"},
        )
    if retried and earlier is not None:
        failed = record(
            first.spec.job_id,
            0,
            ops,
            mounts[first.target],
            "0000000f",
            ranks=first.spec.ranks,
            params=recorded(first.spec),
        )
        failed = failed.model_copy(update={"status": "failed", **earlier})
        (directory / "records" / f"{failed.run_id}.json").write_text(
            failed.model_dump_json()
        )
        tail = "ranks_started 1\nprism: rank 0 setup start\n"
        tail += f"prism-out/records/{failed.run_id}.json\n"
        markers(
            directory / "jobs" / first.spec.job_id / "attempts" / "1",
            exit_code="4\n",
            started="1\n",
            **{"log.tail": tail},
        )
    jobs = [
        job(CANARY, "canary-1", "canary", canary_attempt),
        *(job(p.spec.job_id, p.job, "plan", j1 if i == 0 else 1) for i, p in attempted),
    ]
    if anchor is not None:
        jobs[1:1] = [job(A1, "anchor-start", "plan", 1)]
        jobs.append(job(A2, "anchor-end", "plan", 1))
    c = Campaign(
        schema="prism.campaign/v1",
        name=name,
        nonce=nonce,
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256=sha,
        remote_dir=f"/w/campaigns/{name}",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=minutes,
        jobs=jobs,
    )
    write_campaign(c, directory / "campaign.json")
    return directory


def unmarked_canary(directory: Path, state: str) -> None:
    """Set the canary job to `state` with three unmarked attempts and remove
    all plan attempts."""
    for name in ("canary", "jobs", "records"):
        shutil.rmtree(directory / name)
    path = directory / "campaign.json"
    doc = json.loads(path.read_text())
    canary, *planned = doc["jobs"]
    canary.update(state=state, attempt=3, submitted=[1, 2, 3], claimed=[1, 2, 3])
    for job in planned:
        job.update(state="planned", attempt=0, submitted=[], claimed=[])
    path.write_text(json.dumps(doc))


def recorded(spec: JobSpec) -> dict[str, Any]:
    """The params that the runner records for a run of `spec`: the job's params
    as its scenario's params model dumps them, every default filled in."""
    params: dict[str, Any] = (
        load_scenario(spec.scenario)
        .Params.model_validate(spec.params)
        .model_dump(mode="json")
    )
    return params


def job(job_id: str, name: str, role: str, attempt: int) -> CampaignJob:
    return CampaignJob.model_validate(
        {
            "job_id": job_id,
            "job": name,
            "role": role,
            "nodes": 1,
            "state": "succeeded",
            "attempt": attempt,
        }
    )


def markers(attempt: Path, **files: str) -> None:
    attempt.mkdir(parents=True)
    for name, text in files.items():
        (attempt / name).write_text(text)


def report(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, Any]:
    """Run `prism report <argv> --json` and return its exit code and document."""
    code = main(["report", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


SECTIONS = f"""campaigns
name  records  attempts  lost  not started  time limit  sbatch  anchors  outside  \
verdict
q1    2        4         1     1            30 min      \
-       none     0        inconclusive

survivorship of q1
cell          benchmark       ranks  planned  attempts  ok  failed  skipped  lost  cancelled  not started  in flight  incomplete  state
s ranks=1 fs  selftest.sleep  1      2        3         2   0       0        1     0          0            0          0           lost

attempts not ok
campaign  job       job_id        attempt  outcome      reason
q1        canary-1  cccccccccccc  1        not_started  no rank started
q1        s         {J1}  1        lost         exit 143 (SIGTERM), no record: {SRUN}

target /mnt/fixture"""


def test_campaign_sections_literal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text report prints the campaign tables between the answers and the
    target line, and a lost attempt of J1 makes the plan inconclusive although
    its retry passed."""
    q1 = campaign_dir(tmp_path)
    assert main(["report", "--campaign", str(q1)]) == 5
    text = capsys.readouterr().out
    assert SECTIONS in text
    assert text.index("answers for run fs") < text.index("campaigns")
    lost = f"job {J1} attempt 1: exit 143 (SIGTERM), no record: {SRUN}"
    assert f"inconclusive (lost attempt: {lost})" in text
    assert text.endswith(
        "verdict: inconclusive, 0 failed, 0 inconclusive, 1 passed of 1 criterion "
        f"cell, 1 cell has a lost attempt; first: selftest.sleep survivorship at "
        f"ranks=1: lost attempt: {lost}\n"
    )


def test_no_campaign_sections_without_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A report of the campaign's records without `--campaign` prints no campaign
    table, nor a blank line for one, between the answers and the target line."""
    q1 = campaign_dir(tmp_path)
    plan, site = str(q1 / "plan.yaml"), str(q1 / "site.yaml")
    assert main(["report", str(q1 / "records"), "--plan", plan, "--site", site]) == 0
    assert capsys.readouterr().out.startswith(
        "answers for run fs\n\ntarget /mnt/fixture "
    )


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("campaign.json", "Is a directory"),
        (f"jobs/{J1}/attempts/1/exit_code", "Is a directory"),
        (f"jobs/{J1}/attempts", "Not a directory"),
    ],
    ids=["campaign", "marker", "attempts"],
)
def test_unreadable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str, why: str
) -> None:
    """The campaign's campaign.json and J1's exit code are dirs here, so they
    cannot be read, and J1's dir of attempts is a file, so it cannot be listed.
    Each exits 4 with kind io_error naming it."""
    q1 = campaign_dir(tmp_path)
    path = q1 / name
    if path.is_dir():
        shutil.rmtree(path)
        path.write_text("")
    else:
        path.unlink()
        path.mkdir()
    code, doc = report(capsys, "--campaign", str(q1))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        4,
        "io_error",
        f"cannot read {path}: {why}",
    )


def test_json_document(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The JSON document holds the campaign row, the plan cell, and the
    survivorship result of J1's lost attempt."""
    q1 = campaign_dir(tmp_path)
    code, doc = report(capsys, "--campaign", str(q1))
    lost = f"job {J1} attempt 1: exit 143 (SIGTERM), no record: {SRUN}"
    assert (code, doc["verdict"]) == (5, "inconclusive")
    assert doc["campaigns"] == [
        {
            "name": "q1",
            "nonce": "0123456789abcdef",
            "records": 2,
            "attempts": 4,
            "lost": 1,
            "not_started": 1,
            "max_job_minutes": 30,
            "sbatch": [],
            "verdict": "inconclusive",
            "anchor_drift": None,
            "anchor_drift_lower_bound": False,
            "anchor_state": "none",
            "outside_window": 0,
        }
    ]
    [cell] = doc["survivorship"]
    assert (cell["campaign"], cell["cell_label"], cell["state"]) == (
        "q1",
        "s ranks=1 fs",
        "lost",
    )
    assert cell["lost_detail"] == [lost]
    found = [c for c in doc["criteria"] if c["metric"] == "survivorship"]
    assert [(c["verdict"], c["reason"]) for c in found] == [
        ("inconclusive", f"lost attempt: {lost}")
    ]


@pytest.mark.parametrize(
    ("drop", "tail", "reason"),
    [
        pytest.param(
            ("started",),
            "srun: error: node-b: task 0: Killed\n",
            "rank start not known",
            id="rank-start-unknown",
        ),
        pytest.param(("log.tail",), None, "log tail not fetched", id="tail-unfetched"),
    ],
)
def test_an_incomplete_attempt_keeps_the_plan_inconclusive_after_a_retry_passed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    drop: tuple[str, ...],
    tail: str | None,
    reason: str,
) -> None:
    """J1's attempt 1 exited 143 without a record, and its markers do not settle
    whether it ran: here without its `started` marker and with a log tail that lacks
    the count line, or without its log tail. Its outcome is unknown, so the healthy
    retry does not pass the plan: the cell's `survivorship` result is inconclusive
    and names the attempt, which `lost_detail` leaves out."""
    q1 = campaign_dir(tmp_path)
    old = q1 / "jobs" / J1 / "attempts" / "1"
    for name in drop:
        (old / name).unlink()
    if tail is not None:
        (old / "log.tail").write_text(tail)
    code, doc = report(capsys, "--campaign", str(q1))
    [cell] = doc["survivorship"]
    found = [c for c in doc["criteria"] if c["metric"] == "survivorship"]
    assert (code, doc["verdict"], cell["state"], cell["lost_detail"]) == (
        5,
        "inconclusive",
        "incomplete",
        [],
    )
    assert [(c["verdict"], c["reason"]) for c in found] == [
        (
            "inconclusive",
            f"lost attempt: job {J1} attempt 1 (outcome unknown): {reason}",
        )
    ]


def test_clean_campaign_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without a lost attempt the plan passes and the report prints the canary's
    attempt that started no rank."""
    q2 = campaign_dir(tmp_path, "q2", lost=False)
    assert main(["report", "--campaign", str(q2)]) == 0
    text = capsys.readouterr().out
    assert "survivorship of q2" in text
    assert (
        "attempts not ok\n"
        "campaign  job       job_id        attempt  outcome      reason\n"
        "q2        canary-1  cccccccccccc  1        not_started  no rank started"
    ) in text.split("\n\n")
    assert text.endswith(
        "verdict: pass, 0 failed, 0 inconclusive, 1 passed of 1 criterion cell\n"
    )


@pytest.mark.parametrize(
    ("state", "last_attempt"),
    [
        (
            "lost",
            (
                "incomplete  evidence missing: the attempt was submitted but left "
                "no marker, so it may have run"
            ),
        ),
        ("running", "in_flight   -"),
    ],
    ids=["lost", "running"],
)
def test_canary_attempts_without_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], state: str, last_attempt: str
) -> None:
    """With no plan job submitted, the report lists every unmarked canary
    attempt, including the latest one when it is still running."""
    q1 = campaign_dir(tmp_path, lost=False)
    unmarked_canary(q1, state)

    assert main(["report", "--campaign", str(q1)]) == 5
    sections = capsys.readouterr().out.split("\n\n")
    assert (
        "campaigns\n"
        "name  records  attempts  lost  not started  time limit  sbatch  anchors  "
        "outside  verdict\n"
        "q1    0        0         0     0            "
        "30 min      -       none     0        "
        "inconclusive"
    ) in sections
    assert (
        "attempts not ok\n"
        "campaign  job       job_id        attempt  outcome     reason\n"
        "q1        canary-1  cccccccccccc  1        incomplete  evidence missing: "
        "the attempt was submitted but left no marker, so it may have run\n"
        "q1        canary-1  cccccccccccc  2        incomplete  evidence missing: "
        "the attempt was submitted but left no marker, so it may have run\n"
        f"q1        canary-1  cccccccccccc  3        {last_attempt}"
    ) in sections


def test_campaign_with_only_ok_attempts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text has no attempt table when every job passed at once."""
    q1 = campaign_dir(tmp_path, lost=False, canary_first_ok=True)
    assert main(["report", "--campaign", str(q1)]) == 0
    text = capsys.readouterr().out
    assert (
        "campaigns\n"
        "name  records  attempts  lost  not started  time limit  sbatch  anchors  "
        "outside  verdict\n"
        "q1    2        3         0     0            "
        "30 min      -       none     0        "
        "pass\n\n"
        "survivorship of q1\n"
        "cell          benchmark       ranks  planned  attempts  ok  failed  skipped  "
        "lost  cancelled  not started  in flight  incomplete  state\n"
        "s ranks=1 fs  selftest.sleep  1      2        2         2   0       0        "
        "0     0          0            0          0           complete\n\n"
        "target /mnt/fixture"
    ) in text
    assert "attempts not ok" not in text


@pytest.mark.parametrize(
    ("attempt", "dirs", "unlisted"),
    [
        pytest.param(1, [1], None, id="listed"),
        pytest.param(0, [1], 1, id="attempt-dir"),
        pytest.param(0, [], 1, id="record-alone"),
        pytest.param(1, [1, 2], 2, id="newer-attempt-dir"),
    ],
)
def test_an_attempt_that_campaign_json_does_not_list_never_passes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    attempt: int,
    dirs: list[int],
    unlisted: int | None,
) -> None:
    """J2 passed at once, and its campaign.json lists it at `attempt` while the
    campaign dir holds its attempt dirs `dirs`, each with J2's ok record, as a
    copy of the campaign dir that missed another copy's submit and then ran
    fetch holds them. An attempt dir above the listed attempt, or for a job
    that campaign.json lists at attempt 0, its record alone, gives an attempt
    that campaign.json does not list. That attempt reads incomplete, because
    campaign.json is older than its records, so the cell reads incomplete and
    the plan inconclusive, exit 5, and the reason names the status that merges
    the uploaded campaign.json. The listed attempt passes."""
    q1 = campaign_dir(tmp_path, lost=False)
    here = q1 / "jobs" / J2 / "attempts"
    for n in dirs[1:]:
        shutil.copytree(here / "1", here / str(n))
    if not dirs:
        shutil.rmtree(here)
    c = Campaign.model_validate_json((q1 / "campaign.json").read_text())
    jobs = [
        j.model_copy(update={"attempt": attempt}) if j.job_id == J2 else j
        for j in c.jobs
    ]
    write_campaign(c.model_copy(update={"jobs": jobs}), q1 / "campaign.json")
    code, doc = report(capsys, "--campaign", str(q1))
    [cell] = doc["survivorship"]
    found = [c["reason"] for c in doc["criteria"] if c["metric"] == "survivorship"]
    older = (
        f"lost attempt: job {J2} attempt {unlisted} (outcome unknown): campaign.json"
        " is older than its records: it lists no such attempt; run prism remote"
        f" status --campaign {q1}, which merges the campaign.json that submit"
        " uploaded"
    )
    if unlisted is None:
        assert (code, doc["verdict"], cell["state"], found) == (
            0,
            "pass",
            "complete",
            [],
        )
    else:
        assert (code, doc["verdict"], cell["state"], found) == (
            5,
            "inconclusive",
            "incomplete",
            [older],
        )


ANCHOR_SECTIONS = """campaigns
name  records  attempts  lost  not started  time limit  \
sbatch  anchors        outside  verdict
q1    4        5         0     1            30 min      \
-       1.43x drifted  0        pass

survivorship of q1
cell             benchmark       ranks  planned  attempts  ok  failed  skipped  lost  cancelled  not started  in flight  incomplete  state
anchor-start fs  selftest.sleep  1      1        1         1   0       0        0     0          0            0          0           complete
s ranks=1 fs     selftest.sleep  1      2        2         2   0       0        0     0          0            0          0           complete
anchor-end fs    selftest.sleep  1      1        1         1   0       0        0     0          0            0          0           complete

attempts not ok
campaign  job       job_id        attempt  outcome      reason
q1        canary-1  cccccccccccc  1        not_started  no rank started

anchors
campaign  at     run_id                                    status  rate        p50
q1        start  selftest.sleep-20261001T120000Z-0000000a  ok      10.0 ops/s  100 ms
q1        end    selftest.sleep-20261001T120300Z-00000000  ok      7.0 ops/s   143 ms

target /mnt/fixture"""


def test_anchor_sections_literal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign whose anchor ran 10 ops/s first and 7 ops/s last reads drifted,
    each anchor run is a survivorship cell of its own, and the anchors table
    gives both runs. The drift leaves the verdict `pass`."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    assert main(["report", "--campaign", str(q1)]) == 0
    text = capsys.readouterr().out
    assert ANCHOR_SECTIONS in text
    assert text.startswith("answers for run fs\n\ncampaigns\n")


def test_anchor_rows_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The campaign row holds the drift and counts a record of J2 that started
    after the end anchor, and summary.json holds the anchor runs, the warning
    gate, and the `anchor drift` finding."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    late = record(J2, 4)
    (q1 / "records" / f"{late.run_id}.json").write_text(late.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, "--campaign", str(q1), "--out", str(out))
    [row] = doc["campaigns"]
    assert (code, row["anchor_state"], row["outside_window"]) == (0, "drifted", 1)
    assert round(row["anchor_drift"], 6) == 1.428571
    summary = json.loads((out / "summary.json").read_text())
    assert [(a["at"], a["job_id"], a["ops_per_s"]) for a in summary["anchors"]] == [
        ("start", A1, 10.0),
        ("end", A2, 7.0),
    ]
    assert summary["gates"][-1] == {
        "tier": "measurement",
        "gate": "anchors within 1.25x",
        "state": "warn",
        "passed": 0,
        "total": 1,
        "unit": "campaign",
        "detail": "1 drifted or unknown",
    }
    [finding] = [f for f in summary["findings"] if f["kind"] == "anchor drift"]
    assert (finding["title"], finding["detail"], finding["scopes"]) == (
        "1 campaign drifted between its anchors",
        "q1: op rate 1.43x, p50 1.43x",
        ["q1"],
    )


def test_anchor_drift_lower_bound_in_campaign_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A p50 in the open top bin can put a campaign's drift above 1.25x.
    Its JSON row then holds the bound flag, and its text row reads `at least`."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 10))
    start = q1 / "records" / "selftest.sleep-20261001T120000Z-0000000a.json"
    record_doc = json.loads(start.read_text())
    record_doc["phases"][0]["latency"].update(
        p50_ns=EDGE, p90_ns=EDGE, max_ns=EDGE, open_from_ns=EDGE
    )
    start.write_text(json.dumps(record_doc))

    code, doc = report(capsys, "--campaign", str(q1))
    assert code == 0
    [row] = doc["campaigns"]
    assert (
        row["anchor_drift"],
        row["anchor_drift_lower_bound"],
        row["anchor_state"],
    ) == (170.45651456, True, "drifted")

    assert main(["report", "--campaign", str(q1)]) == 0
    table = capsys.readouterr().out.split("\ncampaigns\n", 1)[1]
    header, cells = table.split("\n\n", 1)[0].splitlines()
    assert cells.split()[0] == "q1"
    assert (
        cells[header.index("anchors") : header.index("outside")].strip()
        == "at least 170.46x drifted"
    )


def test_steady_anchor_passes_its_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Anchor runs within 1.25x read `ok`, pass the gate, and give no finding."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 9))
    out = tmp_path / "out"
    code, doc = report(capsys, "--campaign", str(q1), "--out", str(out))
    assert (code, doc["campaigns"][0]["anchor_state"]) == (0, "ok")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["gates"][-1]["state"] == "ok"
    assert all(f["kind"] != "anchor drift" for f in summary["findings"])


@pytest.mark.parametrize(
    ("first", "second", "verdict"),
    [
        ({"lost": False}, {"lost": True}, "inconclusive"),
        ({"lost": True}, {"lost": False}, "inconclusive"),
        ({"lost": True}, {"lost": False, "ops": 2}, "fail"),
        ({"lost": False, "ops": 2}, {"lost": True}, "fail"),
    ],
    ids=["pass-then-lost", "lost-then-pass", "lost-then-fail", "fail-then-lost"],
)
def test_worst_verdict_of_two_campaigns(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    first: dict[str, Any],
    second: dict[str, Any],
    verdict: str,
) -> None:
    """Two campaigns of one plan: the report shows the first one's records and
    takes the worst verdict, fail before inconclusive before pass, in whichever
    order the campaigns come."""
    a = campaign_dir(tmp_path, "a", "1" * 16, **first)
    b = campaign_dir(tmp_path, "b", "2" * 16, **second)
    code, doc = report(capsys, "--campaign", str(a), "--campaign", str(b))
    assert (code, doc["verdict"]) == (5, verdict)
    assert [c["name"] for c in doc["campaigns"]] == ["a", "b"]
    assert [c["campaign"] for c in doc["survivorship"]] == ["a", "b"]
    assert len(doc["records"]) == 2
    assert {r["run_id"] for r in doc["records"]} == {
        p.stem for p in (a / "records").glob("*.json")
    }


@pytest.mark.parametrize(
    ("first", "second", "results", "line"),
    [
        (
            {"lost": False},
            {"lost": False, "ops": 2},
            [
                (
                    "campaign",
                    "fail",
                    (
                        "campaign b: sleep ops_per_s: median of 2 repeats, 2.0 ops/s "
                        "against >= 5.0 ops/s"
                    ),
                )
            ],
            (
                "verdict: fail, 1 failed, 0 inconclusive, 1 passed of 2 criterion cells, "
                "1 cell has a worse verdict in another campaign; first: selftest.sleep "
                "campaign at ranks=1: campaign b: sleep ops_per_s: median of 2 repeats, "
                "2.0 ops/s against >= 5.0 ops/s"
            ),
        ),
        (
            {"lost": False, "ops": 2},
            {"lost": False},
            [],
            (
                "verdict: fail, 1 failed, 0 inconclusive, 0 passed of 1 criterion cell; "
                "first: selftest.sleep sleep ops_per_s at ranks=1: median of 2 repeats, "
                "2.0 ops/s against >= 5.0 ops/s"
            ),
        ),
    ],
    ids=["pass-then-fail", "fail-then-pass"],
)
def test_worse_campaign_names_its_result(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    first: dict[str, Any],
    second: dict[str, Any],
    results: list[tuple[str, str, str]],
    line: str,
) -> None:
    """A campaign after the first whose verdict is worse adds one result with
    metric `campaign` that names its first result that did not pass, so the
    closing line, the criteria, and the `plan criteria pass` gate all say why the
    verdict is the worse one, and the closing line's count, which counts that
    result, agrees with the verdict and the gate. A first campaign that is
    already the worst adds none."""
    a = campaign_dir(tmp_path, "a", "1" * 16, **first)
    b = campaign_dir(tmp_path, "b", "2" * 16, **second)
    out = tmp_path / "out"
    code, doc = report(capsys, "--campaign", str(a), "--campaign", str(b))
    assert (code, doc["verdict"]) == (5, "fail")
    assert [
        (c["metric"], c["verdict"], c["reason"])
        for c in doc["criteria"]
        if c["metric"] == "campaign"
    ] == results
    main(["report", "--campaign", str(a), "--campaign", str(b), "--out", str(out)])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "0 failed, 0 inconclusive" not in last
    assert last == line
    summary = json.loads((out / "summary.json").read_text())
    [gate] = [g for g in summary["gates"] if g["gate"] == "plan criteria pass"]
    [count] = re.findall(r"(\d+) passed of (\d+) criterion", last)
    assert (gate["state"], gate["passed"], gate["total"]) == (
        "fail",
        *map(int, count),
    )


def test_each_campaign_reads_its_own_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second campaign ran on a site that mounts fs elsewhere, and its records
    count against its own site."""
    a = campaign_dir(tmp_path, "a", "1" * 16, lost=False)
    b = campaign_dir(tmp_path, "b", "2" * 16, lost=False, mount="/mnt/other")
    code, doc = report(capsys, "--campaign", str(a), "--campaign", str(b))
    assert (code, [c["verdict"] for c in doc["campaigns"]]) == (0, ["pass", "pass"])


def test_each_campaign_dir_reads_its_own_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each campaign dir uses its own site to judge records from its mount."""
    a = campaign_dir(tmp_path, "a", "1" * 16, lost=False)
    b = campaign_dir(
        tmp_path, "b", "2" * 16, lost=False, mount="/mnt/other", suffix="00000002"
    )
    elsewhere = record(J1, 1, mount="/mnt/fixture", suffix="00000003")
    (b / "records" / f"{elsewhere.run_id}.json").write_text(elsewhere.model_dump_json())
    code, doc = report(capsys, str(a), str(b))
    assert code == 0
    assert [c["verdict"] for c in doc["campaigns"]] == ["pass", "pass"]


def test_disclosure_reads_every_campaign(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The second campaign lacks J2's record and holds a record of no plan job,
    and the disclosure reads the 4 records of both campaigns."""
    a = campaign_dir(tmp_path, "a", "1" * 16, lost=False)
    b = campaign_dir(tmp_path, "b", "2" * 16, lost=False)
    (b / "records" / f"{record(J2, 2).run_id}.json").unlink()
    stray = record("0123456789ab", 3)
    (b / "records" / f"{stray.run_id}.json").write_text(stray.model_dump_json())
    _, doc = report(capsys, "--campaign", str(a), "--campaign", str(b))
    assert doc["disclosure"]["schedule_checked"] == 4


def test_campaigns_of_one_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns named q1 read as q1@1 and q1@2, so their sections stay
    apart."""
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = campaign_dir(tmp_path / "x", nonce="1" * 16)
    b = campaign_dir(tmp_path / "y", nonce="2" * 16, lost=False)
    assert main(["report", "--campaign", str(a), "--campaign", str(b)]) == 5
    text = capsys.readouterr().out
    assert "survivorship of q1@1\n" in text
    assert "survivorship of q1@2\n" in text
    assert text.count("\ns ranks=1 fs  selftest.sleep  1      2") == 2
    assert f"q1@1      s         {J1}  1        lost         exit 143" in text


def test_campaigns_without_nonces(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns written before campaigns held a nonce are two campaigns, not
    one of a null nonce."""
    a = campaign_dir(tmp_path, "a", None)
    b = campaign_dir(tmp_path, "b", None, lost=False)
    code, doc = report(capsys, "--campaign", str(a), "--campaign", str(b))
    found = [(c["name"], c["nonce"], c["verdict"]) for c in doc["campaigns"]]
    assert (code, found) == (5, [("a", None, "inconclusive"), ("b", None, "pass")])


def test_campaign_without_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign dir that holds no records dir still reports its attempts, each
    plan job a missing record."""
    q1 = campaign_dir(tmp_path)
    shutil.rmtree(q1 / "records")
    code, doc = report(capsys, "--campaign", str(q1))
    assert (code, doc["records"], doc["campaigns"][0]["records"]) == (5, [], 0)
    assert [c["reason"] for c in doc["criteria"] if c["metric"] == "records"] == [
        "missing record"
    ]


def two_plans(root: Path) -> tuple[Path, Path]:
    """Write campaigns of a single-placement plan and a two-placement plan."""
    plan2 = copy.deepcopy(PLAN)
    plan2["jobs"][0]["matrix"] = {"ranks": [1, 2]}
    q1 = campaign_dir(root, "q1", "1" * 16)
    q2 = campaign_dir(
        root,
        "q2",
        "2" * 16,
        lost=False,
        sha="cd" * 32,
        plan=plan2,
        selected={1: None, 3: None},
        suffix="00000002",
        minutes=75,
    )
    return q1, q2


def different_plans(root: Path, outcome: str) -> tuple[Path, Path]:
    """Write the campaign dirs q1 of PLAN, which passes, and q2 of a copy of PLAN
    named `other`, each job with 3 repeats, so the repeats gate holds. q2 passes for
    `outcome` `pass`, fails its criterion `ops_per_s >= 1000000000` for `fail`, and
    for `inconclusive` loses its first attempt without a record, so its cell is
    inconclusive after the retry passed."""
    plan2 = copy.deepcopy(PLAN)
    plan2["name"] = "other"
    if outcome == "fail":
        plan2["criteria"][0]["value"] = 1_000_000_000
    q1 = campaign_dir(root, "q1", "1" * 16, lost=False, repeat=3)
    q2 = campaign_dir(
        root,
        "q2",
        "2" * 16,
        lost=outcome == "inconclusive",
        sha="cd" * 32,
        repeat=3,
        plan=plan2,
        suffix="00000002",
    )
    return q1, q2


def plan_criteria_gate(out: Path) -> tuple[str, str, str, int, int, str, str]:
    """Read the plan criteria gate from summary.json in table column order."""
    summary = json.loads((out / "summary.json").read_text())
    (gate,) = [g for g in summary["gates"] if g["gate"] == "plan criteria pass"]
    return (
        gate["tier"],
        gate["gate"],
        gate["state"],
        gate["passed"],
        gate["total"],
        gate["unit"],
        gate["detail"],
    )


def graphs_tiers(out: Path) -> list[dict[str, str]]:
    """Read the verdict band tiers for each placement on the graphs page."""
    page = (out / "explorer" / "graphs.html").read_text()
    view = json.loads(page.split('id="graphs-view">', 1)[1].split("</script>", 1)[0])
    return [dict(p["tiers"]) for p in view["overview"]["verdicts"].values()]


def verdict_sentence(out: Path) -> str:
    """Read the verdict sentence on the evidence page."""
    sentence: str
    [sentence] = re.findall(
        r'<div class="verdict"><small>Verdict</small><h1>([^<]*)</h1>',
        (out / "evidence.html").read_text(),
    )
    return sentence


def oracle_run(out: Path, doc: Any, *dirs: Path) -> oracle.Run:
    """Build the report oracle's view of the report that wrote `out` and printed
    `doc`, from the records of the campaign dirs `dirs`."""
    return oracle.Run(
        records=[
            json.loads(p.read_text())
            for directory in dirs
            for p in sorted((directory / "records").glob("*.json"))
        ],
        summary=json.loads((out / "summary.json").read_text()),
        page=(out / "evidence.html").read_text(),
        report=doc,
        declared={
            name: load_scenario(name).Params.added_at_defaults for name in REGISTRY
        },
    )


def criteria_gate_mismatches(run: oracle.Run) -> list[str]:
    """Return the report oracle's mismatches on the plan criteria gate of `run`."""
    return [
        m
        for m in oracle.check_decision_gates(run).mismatches
        if "gate plan criteria pass:" in m
    ]


def test_campaign_dirs_of_different_plans_fail_the_plan_criteria_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaign dirs of different plans as RECORD paths, one failing its own
    plan, give exit 0, no verdict, and no criteria, while the `plan criteria pass`
    gate counts each campaign's verdict. It fails 1 of 2 campaigns, so the
    Qualification tier of every placement fails, and the verdict sentence counts the
    campaigns. The same records named by their records dirs hold no campaign, so the
    gate has nothing to judge and the sentence names no plan."""
    q1, q2 = different_plans(tmp_path, "fail")
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(q2), "--out", str(out))
    assert code == 0
    assert doc["verdict"] is None
    assert doc["criteria"] == []
    assert [(c["name"], c["verdict"]) for c in doc["campaigns"]] == [
        ("q1", "pass"),
        ("q2", "fail"),
    ]
    assert plan_criteria_gate(out) == (
        "qualification",
        "plan criteria pass",
        "fail",
        1,
        2,
        "campaign",
        "1 failed or inconclusive on its own plan",
    )
    assert (
        "qualification,plan criteria pass,fail,1,2,campaign,"
        "1 failed or inconclusive on its own plan"
    ) in (out / "csv" / "gates.csv").read_text().splitlines()
    assert {pair for tiers in graphs_tiers(out) for pair in tiers.items()} == {
        ("Execution", "ok"),
        ("Measurement", "ok"),
        ("Qualification", "fail"),
    }
    assert verdict_sentence(out) == (
        "No combined plan verdict: 2 campaigns judged on their own plans, "
        "1 failed, 0 inconclusive, 1 passed"
    )
    assert (
        "No plan, so no criteria were judged" not in (out / "evidence.html").read_text()
    )

    records_out = tmp_path / "records-out"
    code, doc = report(
        capsys, str(q1 / "records"), str(q2 / "records"), "--out", str(records_out)
    )
    assert code == 0
    assert doc["campaigns"] == []
    assert plan_criteria_gate(records_out) == (
        "qualification",
        "plan criteria pass",
        "n/a",
        0,
        0,
        "criterion cell",
        "",
    )
    assert verdict_sentence(records_out) == "No plan, so no criteria were judged"


@pytest.mark.parametrize(
    ("outcome", "gate", "qualification", "sentence"),
    [
        pytest.param(
            "pass",
            ("qualification", "plan criteria pass", "ok", 2, 2, "campaign", ""),
            "ok",
            "No combined plan verdict: 2 campaigns judged on their own plans, "
            "0 failed, 0 inconclusive, 2 passed",
            id="pass",
        ),
        pytest.param(
            "inconclusive",
            (
                "qualification",
                "plan criteria pass",
                "warn",
                1,
                2,
                "campaign",
                "1 failed or inconclusive on its own plan",
            ),
            "warn",
            "No combined plan verdict: 2 campaigns judged on their own plans, "
            "0 failed, 1 inconclusive, 1 passed",
            id="inconclusive",
        ),
    ],
)
def test_campaign_dirs_without_a_failed_plan_pass_or_warn_the_plan_criteria_gate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
    gate: tuple[str, str, str, int, int, str, str],
    qualification: str,
    sentence: str,
) -> None:
    """An inconclusive campaign beside a passing one leaves the gate at `warn`, and
    two passing campaigns pass it. The Qualification tier of every placement takes
    the gate's state, and the verdict sentence counts the campaigns."""
    q1, q2 = different_plans(tmp_path, outcome)
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(q2), "--out", str(out))
    assert code == 0
    assert doc["verdict"] is None
    assert plan_criteria_gate(out) == gate
    assert {tiers["Qualification"] for tiers in graphs_tiers(out)} == {qualification}
    assert verdict_sentence(out) == sentence


def test_failing_campaign_dir_as_a_named_run_fails_the_plan_criteria_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The failing campaign dir alone as a `--run` path fails the gate with 0 of 1
    campaign and fails the Qualification tier, and the verdict sentence names one
    campaign."""
    _, q2 = different_plans(tmp_path, "fail")
    out = tmp_path / "out"
    code, doc = report(capsys, "--run", f"solo={q2}", "--out", str(out))
    assert code == 0
    assert doc["verdict"] is None
    assert plan_criteria_gate(out) == (
        "qualification",
        "plan criteria pass",
        "fail",
        0,
        1,
        "campaign",
        "1 failed or inconclusive on its own plan",
    )
    assert {tiers["Qualification"] for tiers in graphs_tiers(out)} == {"fail"}
    assert verdict_sentence(out) == (
        "No combined plan verdict: 1 campaign judged on its own plan, "
        "1 failed, 0 inconclusive, 0 passed"
    )


@pytest.mark.parametrize(
    ("mode", "result", "gate", "sentence"),
    [
        pytest.param(
            "plan",
            (0, "pass"),
            ("qualification", "plan criteria pass", "ok", 1, 1, "criterion cell", ""),
            "The plan passes: 0 failed, 0 inconclusive, 1 passed of 1 criterion cell",
            id="plan",
        ),
        pytest.param(
            "campaign",
            (5, "fail"),
            (
                "qualification",
                "plan criteria pass",
                "fail",
                0,
                1,
                "criterion cell",
                "1 failed or inconclusive",
            ),
            "The plan fails: 1 failed, 0 inconclusive, 0 passed of 1 criterion cell",
            id="campaign",
        ),
        pytest.param(
            "campaign-without-criteria",
            (0, "pass"),
            ("qualification", "plan criteria pass", "n/a", 0, 0, "criterion cell", ""),
            "The plan passes: no criteria of its own, built-in checks passed",
            id="campaign-without-criteria",
        ),
    ],
)
def test_a_plan_verdict_keeps_the_plan_criteria_gate_on_criterion_cells(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    result: tuple[int, str],
    gate: tuple[str, str, str, int, int, str, str],
    sentence: str,
) -> None:
    """A verdict, from `--plan` over both campaign dirs, or from `--campaign` on the
    failing one or on one whose plan has no criteria, keeps the gate on the plan's
    criterion cells and the verdict sentence on the plan, though the report holds
    campaign rows, and the report oracle recomputes the same gate."""
    q1, q2 = different_plans(tmp_path, "fail")
    out = tmp_path / "out"
    dirs: tuple[Path, ...]
    if mode == "plan":
        dirs = (q1, q2)
        argv = [
            str(q1),
            str(q2),
            "--plan",
            str(q1 / "plan.yaml"),
            "--site",
            str(q1 / "site.yaml"),
        ]
    elif mode == "campaign":
        dirs = (q2,)
        argv = ["--campaign", str(q2)]
    else:
        bare = copy.deepcopy(PLAN)
        bare["name"] = "bare"
        bare["criteria"] = []
        q3 = campaign_dir(tmp_path, "q3", "3" * 16, lost=False, repeat=3, plan=bare)
        dirs = (q3,)
        argv = ["--campaign", str(q3)]
    code, doc = report(capsys, *argv, "--out", str(out))
    assert (code, doc["verdict"]) == result
    assert plan_criteria_gate(out) == gate
    assert verdict_sentence(out) == sentence
    assert criteria_gate_mismatches(oracle_run(out, doc, *dirs)) == []


def test_report_oracle_counts_campaign_verdicts_in_the_plan_criteria_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report oracle recomputes the `plan criteria pass` gate of the report of
    two campaign dirs from the report JSON's campaigns and verdict, agrees with
    summary.json and the evidence page, and catches a planted `warn` in
    summary.json's row. A campaign verdict changed in the report JSON moves its
    expected state, and a report JSON that keeps only the failed campaign moves its
    expected counts to 0 of 1, so the oracle derives both from the campaigns of the
    report JSON and copies neither from summary.json. A report JSON without
    `campaigns` leaves the gate on the criteria. The oracle models no gate of campaign
    attempts, so only its lines on this gate count."""
    q1, q2 = different_plans(tmp_path, "fail")
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(q2), "--out", str(out))
    assert code == 0
    run = oracle_run(out, doc, q1, q2)
    assert criteria_gate_mismatches(run) == []

    planted = copy.deepcopy(run.summary)
    (gate,) = [g for g in planted["gates"] if g["gate"] == "plan criteria pass"]
    gate["state"] = "warn"
    assert criteria_gate_mismatches(replace(run, summary=planted)) == [
        (
            "summary gate plan criteria pass: expected "
            "('qualification', 'fail', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan'), found "
            "('qualification', 'warn', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan')"
        ),
    ]

    changed = copy.deepcopy(doc)
    changed["campaigns"][1]["verdict"] = "inconclusive"
    assert criteria_gate_mismatches(replace(run, report=changed)) == [
        (
            "summary gate plan criteria pass: expected "
            "('qualification', 'warn', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan'), found "
            "('qualification', 'fail', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan')"
        ),
        (
            "page gate plan criteria pass: expected "
            "('warn', '1 of 2 campaigns, 1 failed or inconclusive on its own plan'), "
            "found ('fail', '1 of 2 campaigns, "
            "1 failed or inconclusive on its own plan')"
        ),
    ]

    failed_only = dict(
        doc, campaigns=[c for c in doc["campaigns"] if c["verdict"] == "fail"]
    )
    assert criteria_gate_mismatches(replace(run, report=failed_only)) == [
        (
            "summary gate plan criteria pass: expected "
            "('qualification', 'fail', 0, 1, 'campaign', "
            "'1 failed or inconclusive on its own plan'), found "
            "('qualification', 'fail', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan')"
        ),
        (
            "page gate plan criteria pass: expected "
            "('fail', '0 of 1 campaign, 1 failed or inconclusive on its own plan'), "
            "found ('fail', '1 of 2 campaigns, "
            "1 failed or inconclusive on its own plan')"
        ),
    ]

    without_campaigns = {k: v for k, v in doc.items() if k != "campaigns"}
    assert criteria_gate_mismatches(replace(run, report=without_campaigns)) == [
        (
            "summary gate plan criteria pass: expected "
            "('qualification', 'n/a', 0, 0, 'criterion cell', ''), found "
            "('qualification', 'fail', 1, 2, 'campaign', "
            "'1 failed or inconclusive on its own plan')"
        ),
        (
            "page gate plan criteria pass: expected ('n/a', ''), found "
            "('fail', '1 of 2 campaigns, 1 failed or inconclusive on its own plan')"
        ),
    ]


def test_campaign_dirs_as_record_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Campaign paths report each plan's execution evidence without replication."""
    q1, q2 = two_plans(tmp_path)
    quarantine = q1 / "quarantine"
    quarantine.mkdir()
    (quarantine / "invalid.json").write_text("{")
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), str(q2), "--out", str(out))
    assert code == 0, doc.get("error")
    assert doc["verdict"] is None
    assert sorted(r["run_id"] for r in doc["records"]) == [
        "selftest.sleep-20261001T120100Z-00000000",
        "selftest.sleep-20261001T120100Z-00000002",
        "selftest.sleep-20261001T120200Z-00000000",
        "selftest.sleep-20261001T120400Z-00000002",
    ]
    q1_row = {
        "name": "q1",
        "nonce": "1111111111111111",
        "records": 2,
        "attempts": 4,
        "lost": 1,
        "not_started": 1,
        "verdict": "inconclusive",
        "anchor_drift": None,
        "anchor_drift_lower_bound": False,
        "anchor_state": "none",
        "outside_window": 0,
        "max_job_minutes": 30,
        "sbatch": [],
    }
    assert doc["campaigns"] == [
        q1_row,
        {
            "name": "q2",
            "nonce": "2222222222222222",
            "records": 2,
            "attempts": 3,
            "lost": 0,
            "not_started": 1,
            "verdict": "inconclusive",
            "anchor_drift": None,
            "anchor_drift_lower_bound": False,
            "anchor_state": "none",
            "outside_window": 0,
            "max_job_minutes": 75,
            "sbatch": [],
        },
    ]
    lost = f"job {J1} attempt 1: exit 143 (SIGTERM), no record: {SRUN}"
    q1_cell = {
        "campaign": "q1",
        "job": "s",
        "scenario": "selftest.sleep",
        "ranks": 1,
        "target_label": "fs",
        "cell_label": "s ranks=1 fs",
        "planned": 2,
        "attempts": 3,
        "ok": 2,
        "failed": 0,
        "skipped": 0,
        "lost": 1,
        "cancelled": 0,
        "not_started": 0,
        "in_flight": 0,
        "incomplete": 0,
        "state": "lost",
        "lost_detail": [lost],
    }
    assert doc["survivorship"] == [
        q1_cell,
        {
            "campaign": "q2",
            "job": "s",
            "scenario": "selftest.sleep",
            "ranks": 1,
            "target_label": "fs",
            "cell_label": "s ranks=1 fs",
            "planned": 2,
            "attempts": 2,
            "ok": 2,
            "failed": 0,
            "skipped": 0,
            "lost": 0,
            "cancelled": 0,
            "not_started": 0,
            "in_flight": 0,
            "incomplete": 0,
            "state": "complete",
            "lost_detail": [],
        },
        {
            "campaign": "q2",
            "job": "s",
            "scenario": "selftest.sleep",
            "ranks": 2,
            "target_label": "fs",
            "cell_label": "s ranks=2 fs",
            "planned": 2,
            "attempts": 0,
            "ok": 0,
            "failed": 0,
            "skipped": 0,
            "lost": 0,
            "cancelled": 0,
            "not_started": 0,
            "in_flight": 0,
            "incomplete": 0,
            "state": "missing",
            "lost_detail": [],
        },
    ]
    assert doc["replication"] == []
    assert not (out / "noise.json").exists()
    with (out / "csv" / "attempts.csv").open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 9
    gates = (out / "csv" / "gates.csv").read_text().splitlines()
    assert "execution,attempts left a record,fail,4,5,attempt,1 lost" in gates
    with (out / "csv" / "findings.csv").open(newline="") as stream:
        findings = list(csv.DictReader(stream))
    [finding] = [row for row in findings if row["kind"] == "lost attempt"]
    assert (finding["severity"], finding["target"], finding["count"]) == (
        "critical",
        "fs",
        "1",
    )
    assert finding["detail"] == f"q1 s ranks=1 fs {lost}"
    assert all(row["kind"] != "unattributed record" for row in findings)

    code, doc = report(capsys, str(q1 / "records"), str(q2 / "records"))
    assert (code, doc["campaigns"], doc["survivorship"]) == (0, [], [])

    code, doc = report(capsys, "--campaign", str(q1))
    assert (code, doc["campaigns"], doc["survivorship"]) == (5, [q1_row], [q1_cell])

    code, doc = report(capsys, "--campaign", str(q1), "--campaign", str(q2))
    message = (
        f"--campaign {q2} runs plan cdcdcdcdcdcd, but --campaign {q1} runs "
        "abababababab; give campaigns of one plan; name campaign dirs of different "
        "plans as RECORD paths"
    )
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        message,
    )


def test_campaign_dirs_as_named_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Named runs can read campaign evidence from different plans."""
    q1, q2 = two_plans(tmp_path)
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--run", f"a={q1}", "--run", f"b={q2}", "--out", str(out)
    )
    assert code == 0, doc.get("error")
    assert [(c["name"], c["records"]) for c in doc["campaigns"]] == [
        ("q1", 2),
        ("q2", 2),
    ]
    assert [c["state"] for c in doc["survivorship"]] == ["lost", "complete", "missing"]


def test_campaign_dir_attempts_judge_explicit_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lost attempt makes the explicit plan inconclusive after a passing retry."""
    q1 = campaign_dir(tmp_path, "q1", "1" * 16)
    args = ("--plan", str(q1 / "plan.yaml"), "--site", str(q1 / "site.yaml"))
    code, doc = report(capsys, str(q1), *args)
    assert code == 5, doc.get("error")
    assert doc["verdict"] == "inconclusive"
    assert [
        (c["verdict"], c["reason"])
        for c in doc["criteria"]
        if c["metric"] == "survivorship"
    ] == [
        (
            "inconclusive",
            f"lost attempt: job {J1} attempt 1: exit 143 (SIGTERM), no record: {SRUN}",
        )
    ]

    code, doc = report(capsys, str(q1 / "records"), *args)
    assert code == 0
    assert all(c["metric"] != "survivorship" for c in doc["criteria"])


def test_campaign_dirs_as_record_paths_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text report lists both campaigns' cells and attempts that did not pass."""
    q1, q2 = two_plans(tmp_path)
    code = main(["report", str(q1), str(q2)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    lines = captured.out.splitlines()
    assert "survivorship of q1" in lines
    assert "survivorship of q2" in lines
    assert (
        "\ncampaigns\n"
        "name  records  attempts  lost  not started  time limit  sbatch  anchors  "
        "outside  verdict\n"
        "q1    2        4         1     1            "
        "30 min      -       none     0        "
        "inconclusive\n"
        "q2    2        3         0     1            "
        "75 min      -       none     0        "
        "inconclusive\n\n"
        "survivorship of q1\n"
        "cell          benchmark       ranks  planned  attempts  ok  failed  "
        "skipped  lost  cancelled  not started  in flight  incomplete  state\n"
        "s ranks=1 fs  selftest.sleep  1      2        3         2   0       0        "
        "1     0          0            0          0           lost\n\n"
        "survivorship of q2\n"
        "cell          benchmark       ranks  planned  attempts  ok  failed  "
        "skipped  lost  cancelled  not started  in flight  incomplete  state\n"
        "s ranks=1 fs  selftest.sleep  1      2        2         2   0       0        "
        "0     0          0            0          0           complete\n"
        "s ranks=2 fs  selftest.sleep  2      2        0         0   0       0        "
        "0     0          0            0          0           missing\n\n"
    ) in captured.out
    assert (
        "\nattempts not ok\n"
        "campaign  job       job_id        attempt  outcome      reason\n"
        "q1        canary-1  cccccccccccc  1        not_started  no rank started\n"
        f"q1        s         {J1}  1        lost         "
        f"exit 143 (SIGTERM), no record: {SRUN}\n"
        "q2        canary-1  cccccccccccc  1        not_started  no rank started\n\n"
    ) in captured.out
    assert "replication" not in lines


def test_campaign_dir_unknown_attempt_judges_explicit_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unknown attempt makes the explicit plan inconclusive after a passing retry."""
    q1 = campaign_dir(tmp_path, "q1", "1" * 16)
    (q1 / "jobs" / J1 / "attempts" / "1" / "log.tail").unlink()
    code, doc = report(
        capsys,
        str(q1),
        "--plan",
        str(q1 / "plan.yaml"),
        "--site",
        str(q1 / "site.yaml"),
    )
    assert (code, doc["verdict"]) == (5, "inconclusive")
    assert [
        (c["verdict"], c["reason"])
        for c in doc["criteria"]
        if c["metric"] == "survivorship"
    ] == [
        (
            "inconclusive",
            f"lost attempt: job {J1} attempt 1 (outcome unknown): log tail not fetched",
        )
    ]


def test_evidence_page_tables_of_campaign_dirs(tmp_path: Path) -> None:
    """The evidence page gives each campaign's time limit and each cell's placement."""
    q1, q2 = two_plans(tmp_path)
    out = tmp_path / "out"
    assert main(["report", str(q1), str(q2), "--out", str(out)]) == 0
    found = section((out / "evidence.html").read_text(), "Survivorship")
    campaigns = found.split("</table>", 1)[0]
    cells = found.split("<h3>Survivorship of q2</h3>", 1)[1].split("</table>", 1)[0]
    assert re.findall(r"<th>(.*?)</th>", campaigns)[:6] == [
        "campaign",
        "records",
        "attempts",
        "lost",
        "not started",
        "time limit",
    ]
    assert [
        re.findall(r"<td>(.*?)</td>", row)[5]
        for row in re.findall(r"<tr>(.*?)</tr>", campaigns)[1:]
    ] == ["30 min", "75 min"]
    assert re.findall(r"<th>(.*?)</th>", cells)[:4] == [
        "cell",
        "benchmark",
        "ranks",
        "planned",
    ]
    assert [
        re.findall(r"<td>(.*?)</td>", row)[:4]
        for row in re.findall(r"<tr>(.*?)</tr>", cells)[1:]
    ] == [
        ["s ranks=1 fs", "selftest.sleep", "1", "2"],
        ["s ranks=2 fs", "selftest.sleep", "2", "2"],
    ]


@pytest.mark.parametrize("alias", ["same-path", "copy", "legacy", "run"])
def test_duplicate_campaign_dirs_rejected_before_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], alias: str
) -> None:
    """A duplicate campaign fails validation before its malformed record is read."""
    if alias == "legacy":
        first = campaign_dir(tmp_path, "q3", None)
        second = first / ".." / "q3"
    else:
        first = campaign_dir(tmp_path, "q1", "1" * 16)
        second = first
    (first / "records" / "invalid.json").write_text("{")
    if alias == "copy":
        second = tmp_path / "copy"
        shutil.copytree(first, second)
    if alias == "run":
        out = tmp_path / "out"
        argv = ["--run", f"a={first}", "--run", f"b={second}", "--out", str(out)]
    else:
        argv = [str(first), str(second)]
    code, doc = report(capsys, *argv)
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"{first} and {second} are one campaign",
    )


def test_label_renames_plan_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--label fs=nfs` renames the target of the plan cell, and `--out` writes
    the campaign row to csv/campaigns.csv."""
    q1 = campaign_dir(tmp_path)
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--campaign", str(q1), "--label", "fs=nfs", "--out", str(out)
    )
    assert code == 5
    [cell] = doc["survivorship"]
    assert (cell["target_label"], cell["cell_label"]) == ("nfs", "s ranks=1 nfs")
    assert (out / "csv" / "campaigns.csv").read_text().splitlines() == [
        (
            "name,nonce,records,attempts,lost,not_started,max_job_minutes,"
            "sbatch,verdict,anchor_drift,"
            "anchor_drift_lower_bound,anchor_state,outside_window"
        ),
        "q1,0123456789abcdef,2,4,1,1,30,,inconclusive,,false,none,0",
    ]


def test_campaign_dir_as_record_path_writes_anchors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign given as a RECORD path writes its anchor runs, gate, and finding."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    late = record(J2, 4)
    (q1 / "records" / f"{late.run_id}.json").write_text(late.model_dump_json())
    out = tmp_path / "out"
    code, doc = report(capsys, str(q1), "--out", str(out))
    assert code == 0
    assert doc["verdict"] is None
    [row] = doc["campaigns"]
    assert (row["anchor_state"], row["outside_window"]) == ("drifted", 1)
    assert round(row["anchor_drift"], 6) == 1.428571
    summary = json.loads((out / "summary.json").read_text())
    assert summary["anchors"] == [
        {
            "at": "start",
            "campaign": "q1",
            "finished_at": "2026-10-01T12:00:01.000000Z",
            "job_id": A1,
            "latency_open_from_ns": None,
            "latency_p50_ns": 100_000_000,
            "ops_per_s": 10.0,
            "phase": "sleep",
            "run_id": "selftest.sleep-20261001T120000Z-0000000a",
            "started_at": "2026-10-01T12:00:00.000000Z",
            "status": "ok",
        },
        {
            "at": "end",
            "campaign": "q1",
            "finished_at": "2026-10-01T12:03:01.000000Z",
            "job_id": A2,
            "latency_open_from_ns": None,
            "latency_p50_ns": 142_857_142,
            "ops_per_s": 7.0,
            "phase": "sleep",
            "run_id": "selftest.sleep-20261001T120300Z-00000000",
            "started_at": "2026-10-01T12:03:00.000000Z",
            "status": "ok",
        },
    ]
    assert summary["gates"][-1] == {
        "tier": "measurement",
        "gate": "anchors within 1.25x",
        "state": "warn",
        "passed": 0,
        "total": 1,
        "unit": "campaign",
        "detail": "1 drifted or unknown",
    }
    [finding] = [f for f in summary["findings"] if f["kind"] == "anchor drift"]
    assert (finding["title"], finding["detail"], finding["scopes"]) == (
        "1 campaign drifted between its anchors",
        "q1: op rate 1.43x, p50 1.43x",
        ["q1"],
    )


@pytest.mark.parametrize(
    "case",
    [
        "alone",
        "dotdot-records-first",
        "symlink-records-first",
        "absolute-records-first",
        "absolute-file-first",
        "copied-records-first",
        "run-absolute-records-first",
    ],
)
def test_campaign_dir_judges_its_records_however_an_earlier_path_names_them(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A campaign dir judges the runs of its records dir as it does alone, however an
    earlier path names them."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    link = tmp_path / "link"
    link.symlink_to(q1, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    records = q1 / "records"
    first = min(records.glob("*.json"))
    copied = shutil.copytree(records, tmp_path / "all")
    argv = {
        "alone": [str(q1)],
        "dotdot-records-first": [str(q1 / ".." / "q1" / "records"), str(q1)],
        "symlink-records-first": [str(link / "records"), str(q1)],
        "absolute-records-first": [str(records), "q1"],
        "absolute-file-first": [str(first), "q1"],
        "copied-records-first": [str(copied), str(q1)],
        "run-absolute-records-first": [
            "--run",
            f"a={records}",
            "--run",
            "a=q1",
            "--out",
            str(tmp_path / "out"),
        ],
    }[case]
    code, doc = report(capsys, *argv)
    assert code == 0
    assert len(doc["records"]) == 4
    assert [
        (c["records"], c["verdict"], c["anchor_state"]) for c in doc["campaigns"]
    ] == [(4, "pass", "drifted")]


def test_campaign_dir_keeps_the_place_of_each_run_an_earlier_path_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report lists each run where a path first names it, also when a campaign
    dir later names it again."""
    q1 = campaign_dir(tmp_path, lost=False, anchor=(10, 7))
    files = sorted((q1 / "records").glob("*.json"))
    for directory in (q1, q1 / ".." / q1.name):
        code, doc = report(capsys, str(files[2]), str(files[0]), str(directory))
        assert code == 0
        assert [r["run_id"] for r in doc["records"]] == [
            "selftest.sleep-20261001T120200Z-00000000",
            "selftest.sleep-20261001T120000Z-0000000a",
            "selftest.sleep-20261001T120100Z-00000000",
            "selftest.sleep-20261001T120300Z-00000000",
        ]
        assert [
            (c["records"], c["verdict"], c["anchor_state"]) for c in doc["campaigns"]
        ] == [(4, "pass", "drifted")]


@pytest.mark.parametrize("case", ["other-first", "other-last", "run-other-first"])
def test_campaign_dir_judges_a_run_that_another_campaign_dir_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """A campaign dir among RECORD or --run paths counts a run of its records dir that
    an earlier campaign dir also holds, as it does alone."""
    a = campaign_dir(tmp_path, "a", "1" * 16, lost=False)
    b = campaign_dir(tmp_path, "b", "2" * 16, lost=False, suffix="00000002")
    files = sorted((a / "records").glob("*.json"))
    first = files[0]
    shutil.copy(first, b / "records" / first.name)
    argv, expected = {
        "other-first": ([str(b), str(a)], [("b", 3, "pass"), ("a", 2, "pass")]),
        "other-last": ([str(a), str(b)], [("a", 2, "pass"), ("b", 3, "pass")]),
        "run-other-first": (
            [
                "--run",
                "x=" + str(b),
                "--run",
                "x=" + str(a),
                "--out",
                str(tmp_path / "out"),
            ],
            [("b", 3, "pass"), ("a", 2, "pass")],
        ),
    }[case]
    code, doc = report(capsys, *argv)
    assert code == 0
    assert len(doc["records"]) == 4
    assert [
        (c["name"], c["records"], c["verdict"]) for c in doc["campaigns"]
    ] == expected


def test_copy_of_a_campaign_dir_without_a_nonce_reads_its_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A copy of a campaign dir without a nonce reads every record of its records dir
    among RECORD paths, as with --campaign."""
    q3 = campaign_dir(tmp_path, "q3", None, lost=False)
    copy = shutil.copytree(q3, tmp_path / "backup" / "q3")
    for dirs in ([q3, copy], [copy, q3]):
        code, doc = report(capsys, *map(str, dirs))
        assert code == 0
        assert len(doc["records"]) == 2
        assert [(c["name"], c["records"], c["verdict"]) for c in doc["campaigns"]] == [
            ("q3@1", 2, "pass"),
            ("q3@2", 2, "pass"),
        ]

    code, doc = report(capsys, "--campaign", str(q3), "--campaign", str(copy))
    assert code == 0
    assert [(c["name"], c["records"], c["verdict"]) for c in doc["campaigns"]] == [
        ("q3@1", 2, "pass"),
        ("q3@2", 2, "pass"),
    ]


def test_a_differing_record_named_before_its_campaign_dir_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record that differs from the campaign dir's record of its run_id exits 2,
    whether a path names it before or after the campaign dir."""
    q1 = campaign_dir(tmp_path, lost=False)
    files = sorted((q1 / "records").glob("*.json"))
    mine = files[0]
    data = json.loads(mine.read_text())
    data["params"]["ops"] = 11
    other = tmp_path / "other.json"
    other.write_text(json.dumps(data))
    run_id = data["run_id"]

    code, doc = report(capsys, str(other), str(q1))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"records {other} and {mine} have run_id {run_id} but differ",
    )

    code, doc = report(capsys, str(q1), str(other))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"records {mine} and {other} have run_id {run_id} but differ",
    )


def test_campaign_dir_as_record_path_counts_each_run_of_its_records_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign dir counts a run that two files of its records dir hold once, among
    RECORD paths as with --campaign."""
    q1 = campaign_dir(tmp_path, lost=False)
    files = sorted((q1 / "records").glob("*.json"))
    first = files[0]
    shutil.copy(first, q1 / "records" / ("z-" + first.name))
    for argv in ([str(q1)], ["--campaign", str(q1)]):
        code, doc = report(capsys, *argv)
        assert code == 0
        assert len(doc["records"]) == 2
        assert [(c["records"], c["verdict"]) for c in doc["campaigns"]] == [(2, "pass")]


@pytest.mark.parametrize(
    ("campaign_count", "expected"),
    [
        pytest.param(1, {"1 campaign"}, id="one"),
        pytest.param(2, {"not compared"}, id="two"),
    ],
)
def test_scoreboard_cells_of_campaign_dirs_say_why_they_do_not_replicate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    campaign_count: int,
    expected: set[str],
) -> None:
    """The scoreboard cells of one campaign dir read `1 campaign`, and those of two
    read `not compared`, since replication compares only repeated `--campaign` dirs."""
    q1, q2 = two_plans(tmp_path)
    dirs = [q1, q2][:campaign_count]
    out = tmp_path / "out"
    code, _ = report(capsys, *map(str, dirs), "--out", str(out))
    assert code == 0
    page = (out / "explorer" / "graphs.html").read_text()
    view = json.loads(page.split('id="graphs-view">', 1)[1].split("</script>", 1)[0])

    def unreplicated(node: Any) -> Iterator[str]:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "unreplicated" and value is not None:
                    yield value
                yield from unreplicated(value)
        elif isinstance(node, list):
            for item in node:
                yield from unreplicated(item)

    assert set(unreplicated(view)) == expected


def test_campaign_reads_records_with_a_campaign_json_filename(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--campaign` reads both records when its records dir contains campaign.json."""
    q1 = campaign_dir(tmp_path, lost=False)
    records_dir = q1 / "records"
    record_paths = sorted(records_dir.glob("*.json"))
    shutil.copy(record_paths[0], records_dir / "campaign.json")
    code, doc = report(capsys, "--campaign", str(q1))
    assert (code, doc["verdict"]) == (0, "pass")
    assert sorted(r["run_id"] for r in doc["records"]) == [
        "selftest.sleep-20261001T120100Z-00000000",
        "selftest.sleep-20261001T120200Z-00000000",
    ]
    [row] = doc["campaigns"]
    assert (row["records"], row["verdict"]) == (2, "pass")


def test_campaign_dir_as_record_path_keeps_its_plan_cell_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--label` renames the report's records and the plan cells of `--campaign`.
    A campaign given as a RECORD path keeps its own plan cell labels."""
    q1 = campaign_dir(tmp_path)
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        str(q1),
        "--plan",
        str(q1 / "plan.yaml"),
        "--site",
        str(q1 / "site.yaml"),
        "--label",
        "fs=nfs",
        "--out",
        str(out),
    )
    assert code == 5
    [record_cell] = doc["survivorship"]
    summary = json.loads((out / "summary.json").read_text())
    assert {r["target_label"] for r in summary["runs"]} == {"nfs"}

    out2 = tmp_path / "out2"
    _, doc = report(
        capsys, "--campaign", str(q1), "--label", "fs=nfs", "--out", str(out2)
    )
    [campaign_cell] = doc["survivorship"]
    assert (campaign_cell["target_label"], campaign_cell["cell_label"]) == (
        "nfs",
        "s ranks=1 nfs",
    )
    assert (record_cell["target_label"], record_cell["cell_label"]) == (
        "fs",
        "s ranks=1 fs",
    )


def test_campaign_rows_are_grouped_by_run_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Campaign and survivorship rows keep the paths of each named run together."""
    c1 = campaign_dir(tmp_path, "c1", "1" * 16, suffix="00000001")
    c2 = campaign_dir(tmp_path, "c2", "2" * 16, suffix="00000002")
    c3 = campaign_dir(tmp_path, "c3", "3" * 16, suffix="00000003")
    out = tmp_path / "out"
    code, doc = report(
        capsys,
        "--run",
        f"a={c1}",
        "--run",
        f"b={c2}",
        "--run",
        f"a={c3}",
        "--out",
        str(out),
    )
    assert code == 0
    assert [c["name"] for c in doc["campaigns"]] == ["c1", "c3", "c2"]
    assert [c["campaign"] for c in doc["survivorship"]] == ["c1", "c3", "c2"]


def test_campaign_dir_without_records_as_record_or_run_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign without a records dir contributes zero records.
    A named run with no records reports the campaign path."""
    q1 = campaign_dir(tmp_path, "q1", "1" * 16)
    q2 = campaign_dir(tmp_path, "q2", "2" * 16, suffix="00000002")
    shutil.rmtree(q2 / "records")

    code, doc = report(capsys, str(q1), str(q2))
    assert code == 0
    assert [(c["name"], c["records"]) for c in doc["campaigns"]] == [
        ("q1", 2),
        ("q2", 0),
    ]
    assert sorted(r["run_id"] for r in doc["records"]) == [
        "selftest.sleep-20261001T120100Z-00000000",
        "selftest.sleep-20261001T120200Z-00000000",
    ]

    out = tmp_path / "out"
    code, doc = report(
        capsys, "--run", f"a={q1}", "--run", f"b={q2}", "--out", str(out)
    )
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        f"--run b: no records in {q2}",
    )


RECORDS = (
    "--campaign reads the records of the campaign dir; drop the RECORD paths and --run"
)
PLAN_SITE = (
    "--campaign reads the plan, site, and CPU policy readings of the campaign dir; "
    "drop --plan, --site, --profile, and --policy"
)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--campaign", "q1", "x.json"], RECORDS),
        (["--campaign", "q1", "--run", "a=x"], RECORDS),
        (["--campaign", "q1", "--plan", "p.yaml"], PLAN_SITE),
        (["--campaign", "q1", "--site", "s.yaml"], PLAN_SITE),
        (["--campaign", "q1", "--profile", "quick"], PLAN_SITE),
        (["--campaign", "q1", "--policy", "p"], PLAN_SITE),
    ],
    ids=["records", "run", "plan", "site", "profile", "policy"],
)
def test_usage_errors(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, doc = report(capsys, *argv)
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "usage",
        message,
    )


def test_validation_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A dir without a campaign, a dir whose campaign.json is not a
    `prism.campaign/v1` document, a campaign of another plan, one dir under two
    paths, and a copy of a campaign, which holds its nonce, each exit 2 with kind
    validation."""
    q1 = campaign_dir(tmp_path)
    other = campaign_dir(tmp_path, "q2", "2" * 16, sha="cd" * 32)
    plans = (
        f"--campaign {other} runs plan {'cd' * 6}, but --campaign {q1} runs "
        f"{'ab' * 6}; give campaigns of one plan; name campaign dirs of different "
        "plans as RECORD paths"
    )
    legacy = campaign_dir(tmp_path, "q3", None)
    again = legacy / ".." / "q3"
    copy = tmp_path / "copy"
    shutil.copytree(q1, copy)
    empty = tmp_path / "empty"
    empty.mkdir()
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    (invalid / "campaign.json").write_text('{"schema": "x"}\n')
    cases = [
        ([empty], f"no campaign at {empty}"),
        ([invalid], "campaign.json is invalid"),
        ([q1, other], plans),
        ([legacy, again], f"--campaign {legacy} and {again} are one campaign"),
        ([q1, copy], f"--campaign {q1} and {copy} are one campaign"),
    ]
    for dirs, message in cases:
        argv = [a for d in dirs for a in ("--campaign", str(d))]
        code, doc = report(capsys, *argv)
        assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
            2,
            "validation",
            message,
        )


@pytest.mark.parametrize(
    "valid", [pytest.param(True, id="healthy"), pytest.param(False, id="invalid")]
)
def test_report_campaign_text_error_names_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], valid: bool
) -> None:
    """In text mode, `prism report --campaign` exits 0 with no error line on a
    valid campaign. On an invalid campaign.json it prints the file's path on
    stderr before the error line."""
    if valid:
        directory = campaign_dir(tmp_path, lost=False)
    else:
        directory = tmp_path / "invalid"
        directory.mkdir()
        (directory / "campaign.json").write_text('{"schema": "x"}\n')

    code = main(["report", "--campaign", str(directory)])
    stderr = capsys.readouterr().err
    if valid:
        assert code == 0
        assert not any(line.startswith("prism: error:") for line in stderr.splitlines())
    else:
        assert code == 2
        assert stderr == (
            f"campaign: {directory}/campaign.json is not a prism.campaign/v1 document\n"
            "prism: error: campaign.json is invalid\n"
        )


def test_report_refuses_a_campaign_json_that_names_a_key_twice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign.json that names a key twice is not a `prism.campaign/v1`
    document, where the file as written reports."""
    directory = campaign_dir(tmp_path, lost=False)
    path = directory / "campaign.json"
    good = path.read_bytes()
    assert report(capsys, "--campaign", str(directory))[0] == 0
    path.write_bytes(good.replace(b'"name":', b'"name": "forged", "name":', 1))
    msg = f"{path} is not a prism.campaign/v1 document"
    assert report(capsys, "--campaign", str(directory)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": "campaign.json is invalid",
                "rank": None,
                "details": [{"loc": "campaign", "msg": msg}],
            }
        },
    )


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(b"{", id="not-json"),
        pytest.param(b"[" * 100_000 + b"]" * 100_000, id="nested-too-deep"),
    ],
)
def test_report_campaign_skips_a_saved_reading_that_does_not_parse(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad: bytes
) -> None:
    """A saved CPU policy reading that is not JSON, or nests deeper than the
    JSON parser can go, holds no reading, so the report of its campaign skips it
    and reads as the campaign without it."""
    directory = campaign_dir(tmp_path, lost=False)
    healthy = report(capsys, "--campaign", str(directory))
    assert healthy[0] == 0
    reading = directory / "policy" / "j1" / "h0" / "1-first.json"
    reading.parent.mkdir(parents=True)
    reading.write_bytes(bad)
    assert report(capsys, "--campaign", str(directory)) == healthy


@pytest.mark.parametrize(
    ("earlier", "kept"),
    [
        pytest.param(b'{"schema": "prism.noise/v1"}', False, id="noise-document"),
        pytest.param(b"[" * 100_000 + b"]" * 100_000, True, id="nested-too-deep"),
        pytest.param(
            b'{"schema": "mine/v1", "schema": "prism.noise/v1"}', True, id="key-twice"
        ),
    ],
)
def test_report_out_keeps_a_noise_json_that_no_report_wrote(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], earlier: bytes, kept: bool
) -> None:
    """A report of one campaign, which writes no noise document, removes an
    earlier `noise.json` that holds one, and keeps one nested too deep or naming a
    key twice, as a file that no report wrote."""
    directory = campaign_dir(tmp_path, lost=False)
    out = tmp_path / "out"
    out.mkdir()
    (out / "noise.json").write_bytes(earlier)
    assert report(capsys, "--campaign", str(directory), "--out", str(out))[0] == 0
    assert [p.read_bytes() for p in out.glob("noise.json")] == [earlier] * kept


def noise_file(path: Path, band: object) -> Path:
    """Write a noise document of one ops_per_s band `band` on ext4 /dev/loop0,
    the mount of every record here, to `path`."""
    doc = {
        "schema": "prism.noise/v1",
        "plan": "aa",
        "source_digest": None,
        "campaigns": [],
        "days_apart": 3,
        "valid": True,
        "why": None,
        "bands": [
            {
                "target_label": "fs",
                "fs_type": "ext4",
                "export": "/dev/loop0",
                "metric": "ops_per_s",
                "band": band,
                "factor": 1.2,
                "cells": 6,
                "worst": "stat sleep",
            }
        ],
        "excluded": [],
    }
    path.write_text(json.dumps(doc))
    return path


REPLICATION = """replication
cell                       phase  metric          q1          q2          ratio  band  pooled      state
selftest.sleep ranks=1 fs  sleep  ops_per_s       10.0 ops/s  20.0 ops/s  2.00x  -     10.0 ops/s  hollow: q1 repeats 2, below 3
selftest.sleep ranks=1 fs  sleep  latency_p50_ns  100 ms      50.0 ms     2.00x  -     50.0 ms     hollow: q1 repeats 2, below 3

"""


def test_replication_of_two_campaigns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns put the medians of each cell and metric side by side, the
    p99 left out because 10 ops give none, and 2 repeats make the cell hollow.
    `--out` writes the campaigns' noise document, which the JSON report holds
    too, and the text report ends the campaign tables with the replication
    table. One campaign has neither, and its report into the same directory
    removes the noise document of the two, but not a `noise.json` of another
    schema."""
    q1 = campaign_dir(tmp_path, lost=False)
    q2 = campaign_dir(tmp_path, "q2", "fedcba9876543210", lost=False, ops=20)
    out = tmp_path / "out"
    code, doc = report(
        capsys, "--campaign", str(q1), "--campaign", str(q2), "--out", str(out)
    )
    assert code == 0
    assert [(r["metric"], r["medians"], r["state"]) for r in doc["replication"]] == [
        ("ops_per_s", [10.0, 20.0], "hollow"),
        ("latency_p50_ns", [100_000_000.0, 50_000_000.0], "hollow"),
    ]
    noise = json.loads((out / "noise.json").read_text())
    assert noise == doc["noise"]
    assert (noise["valid"], noise["why"], noise["bands"]) == (
        False,
        "the campaigns started on one UTC day",
        [],
    )
    assert [e["reason"] for e in noise["excluded"]] == [
        "hollow: q1 repeats 2, below 3"
    ] * 2
    assert "noise.json" in doc["written"]
    assert main(["report", "--campaign", str(q1), "--campaign", str(q2)]) == 0
    text = capsys.readouterr().out
    assert REPLICATION in text
    assert text.index("survivorship of q2") < text.index(REPLICATION)
    code, doc = report(capsys, "--campaign", str(q1), "--out", str(out))
    assert (code, doc["replication"], doc["noise"]) == (0, [], None)
    assert not (out / "noise.json").exists()
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "noise.json").write_text('{"schema": "mine/v1"}')
    assert report(capsys, "--campaign", str(q1), "--out", str(mine))[0] == 0
    assert (mine / "noise.json").read_text() == '{"schema": "mine/v1"}'


def test_noise_judges_solid_cells(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three repeats of 200 and 260 ops make the cell solid, so the noise
    document holds a band of ln 1.3 for each metric, and `--noise` judges the
    rate against the band of 1.2x of its export, so the rate differs. Without
    `--noise`, no row is judged by the campaigns' own band."""
    q1 = campaign_dir(tmp_path, lost=False, ops=200, repeat=3)
    q2 = campaign_dir(tmp_path, "q2", "fedcba9876543210", lost=False, ops=260, repeat=3)
    given = noise_file(tmp_path / "aa.json", math.log(1.2))
    code, doc = report(
        capsys, "--campaign", str(q1), "--campaign", str(q2), "--noise", str(given)
    )
    assert code == 0
    assert [(b["metric"], round(b["factor"], 6)) for b in doc["noise"]["bands"]] == [
        ("ops_per_s", 1.3),
        ("latency_p50_ns", 1.3),
        ("latency_p99_ns", 1.3),
    ]
    assert [(r["metric"], r["state"]) for r in doc["replication"]] == [
        ("ops_per_s", "differs"),
        ("latency_p50_ns", "no band"),
        ("latency_p99_ns", "no band"),
    ]
    code, doc = report(capsys, "--campaign", str(q1), "--campaign", str(q2))
    assert {(r["state"], r["reason"]) for r in doc["replication"]} == {
        ("no band", f"no A/A band for ext4 /dev/loop0 {m}")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    }


AGENTS = {
    "schema": "prism.plan/v1",
    "name": "agents",
    "intent": "replicate one agent cell",
    "targets": {"fs": "/mnt/fixture"},
    "jobs": [
        {
            "name": "s",
            "scenario": "agent.session",
            "params": {"agents_per_rank": 8, "iterations": 30000},
            "target": "fs",
            "ranks": 1,
            "repeat": 3,
        }
    ],
}


def agent_campaign_dir(root: Path, name: str, day: int) -> Path:
    """Write the campaign dir `root/<name>` of AGENTS, its 3 records starting
    `day` days after T0, each of a steady phase of 2700 steps per agent in 60 s
    and its raw side file `r0-steady.json`, which gives the rank 64 CPUs, and
    return the dir."""
    directory = root / name
    records = directory / "records"
    records.mkdir(parents=True)
    (directory / "plan.yaml").write_text(yaml.safe_dump(AGENTS))
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "local",
        "mounts": {"fs": "/mnt/fixture"},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "access": {"via": "local", "workdir": "/w"},
        "limits": {"max_nodes": 1, "max_job_minutes": 30, "max_node_hours": 2},
    }
    (directory / "site.yaml").write_text(yaml.safe_dump(site))
    for i, p in enumerate(expand(QualificationPlan.model_validate(AGENTS))):
        start = T0 + timedelta(days=day, minutes=10 * i)
        run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-0000000{i}"
        doc = {"agent_ops": [2700] * 8, "cpu": CPU_64, "think_ns": {"p50": 0}}
        raw = json.dumps(doc).encode()
        path = f"{run_id}-agent/r0-steady.json"
        (records / f"{run_id}-agent").mkdir()
        (records / path).write_bytes(raw)
        r = make_record(
            make_phase(
                [(0, 60 * SECOND, 0, 2700 * 8)], name="steady", started_at=start
            ),
            scenario="agent.session",
            job_id=p.spec.job_id,
            run_id=run_id,
            params={"agents_per_rank": 8, "iterations": 30000},
            started_at=start,
        )
        digest = hashlib.sha256(raw).hexdigest()
        side = SideFile(path=path, kind="raw", sha256=digest)
        r = r.model_copy(update={"side_files": [side]})
        (records / f"{run_id}.json").write_text(r.model_dump_json())
    c = Campaign(
        schema="prism.campaign/v1",
        name=name,
        site=str(directory / "site.yaml"),
        plan=str(directory / "plan.yaml"),
        plan_sha256="ab" * 32,
        remote_dir=f"/w/campaigns/{name}",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=30,
        jobs=[],
    )
    write_campaign(c, directory / "campaign.json")
    return directory


def test_agent_campaigns_replicate_with_their_raw_side_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two campaigns of one agent.session cell, whose records' raw side files
    give each rank 64 CPUs, compare their allocations from those files, so the
    cell's rows are judged, here without a band."""
    q1 = agent_campaign_dir(tmp_path, "q1", 0)
    q2 = agent_campaign_dir(tmp_path, "q2", 3)
    code, doc = report(capsys, "--campaign", str(q1), "--campaign", str(q2))
    assert code == 0
    assert [(r["metric"], r["state"], r["reason"]) for r in doc["replication"]] == [
        (m, "no band", f"no A/A band for ext4 /dev/loop0 {m}")
        for m in ("ops_per_s", "latency_p50_ns", "latency_p99_ns")
    ]


def test_noise_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """`--noise` needs two campaigns, and a noise document whose band is not a
    number names the field."""
    q1 = campaign_dir(tmp_path)
    q2 = campaign_dir(tmp_path, "q2", "fedcba9876543210")
    bad = noise_file(tmp_path / "bad.json", "x")
    code, doc = report(capsys, "--campaign", str(q1), "--noise", str(bad))
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "usage",
        "--noise needs two or more --campaign dirs",
    )
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(bad)]
    code, doc = report(capsys, *argv)
    assert (code, doc["error"]["kind"]) == (2, "validation")
    assert doc["error"]["message"].startswith(
        f"invalid noise document {bad}: bands.0.band: "
    )


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(None, "is not UTF-8", id="not-utf8"),
        pytest.param(
            b'{"schema": ',
            "is not valid JSON: Expecting value: line 1 column 12 (char 11)",
            id="not-json",
        ),
        pytest.param(
            b'{"schema": "prism.noise/v1", "schema": "x"}',
            "is not valid JSON: found key 'schema' twice",
            id="key-twice",
        ),
        pytest.param(
            b"[" * 100_000 + b"]" * 100_000,
            "is not valid JSON: nested too deep",
            id="nested-too-deep",
        ),
    ],
)
def test_report_refuses_a_noise_file_that_does_not_parse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad: bytes | None,
    message: str,
) -> None:
    """A noise file with a non-UTF-8 byte or invalid JSON, including a key named
    twice or nesting deeper than the JSON parser can go, fails validation and
    names the file."""
    q1 = campaign_dir(tmp_path, lost=False, ops=200, repeat=3)
    q2 = campaign_dir(tmp_path, "q2", "fedcba9876543210", lost=False, ops=260, repeat=3)
    path = noise_file(tmp_path / "aa.json", math.log(1.2))
    good = path.read_bytes().replace(b'"aa"', b'"caf\xc3\xa9"', 1)
    path.write_bytes(good)
    argv = ["--campaign", str(q1), "--campaign", str(q2), "--noise", str(path)]
    code, doc = report(capsys, *argv)
    assert (code, doc["replication"][0]["state"]) == (0, "differs")
    path.write_bytes(good.replace(b"\xc3\xa9", b"\xe9", 1) if bad is None else bad)
    assert report(capsys, *argv) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"{path} {message}",
                "rank": None,
                "details": [],
            }
        },
    )
