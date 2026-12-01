# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism remote follow`: the step `decide` takes for each `next`, and the stops,
reconnects, and Ctrl-C of the CLI on a campaign through `access: {via: local}` with
the fakeslurm scripts on PATH and the jobs held in the queue."""

import json
import os
import shlex
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism_bench import cli
from prism_bench.clock import FakeClock
from prism_bench.remote import fetch as fetch_module
from prism_bench.remote import follow as follow_module
from prism_bench.remote.campaign import (
    Campaign,
    CampaignDeploy,
    CampaignJob,
    NextAction,
    next_action,
    write_campaign,
)
from prism_bench.remote.campaign import status as campaign_status
from prism_bench.remote.campaign import submit as campaign_submit
from prism_bench.remote.exec import StepTimeout
from prism_bench.remote.follow import Stop, decide

ROOT = Path(__file__).resolve().parents[2]
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
PRISM = str(Path(sys.executable).with_name("prism"))
DIR = "prism-work/c1/campaigns/q1"
CANARY_ID = "e4ffe6018c13"
PLAN_IDS = ["8ebd2d97e3e7", "b656a6a63d9d"]
SLEEP = {"scenario": "selftest.sleep", "target": "scratch", "ranks": 1}
PLAN = {
    "schema": "prism.plan/v1",
    "name": "loop",
    "intent": "two sleeps",
    "targets": {"scratch": None},
    "jobs": [
        {**SLEEP, "name": "a", "params": {"ops": 2}},
        {**SLEEP, "name": "b", "params": {"ops": 3}},
    ],
}
# A refused connection and one dropped mid-step, which follow retries, and a
# changed host key, which it never retries, each as the stderr and exit 255 of ssh.
REFUSED = "ssh: connect to host login1 port 22: Connection refused"
BROKEN = "client_loop: send disconnect: Broken pipe"
HOST_KEY = "Host key verification failed."


def _campaign(*jobs: CampaignJob, **fields: Any) -> Campaign:
    return Campaign(
        schema="prism.campaign/v1",
        name="q1",
        site="/c/q1/site.yaml",
        plan="/c/q1/plan.yaml",
        plan_sha256="ab" * 32,
        remote_dir="/w/campaigns/q1",
        deploy=CampaignDeploy(version="0.1.0", digest=None),
        max_job_minutes=30,
        kill_grace_s=30,
        jobs=list(jobs),
        **fields,
    )


def _job(job_id: str, role: str, state: str, attempt: int = 1) -> CampaignJob:
    return CampaignJob.model_validate(
        {"job_id": job_id, "job": job_id, "role": role, "nodes": 1, "state": state}
        | {"attempt": attempt}
    )


CANARY_OK = _job("c", "canary", "succeeded")
PLANNED = [_job("a", "plan", "planned", 0), _job("b", "plan", "planned", 0)]
SUBMIT = ["prism", "remote", "submit", "--site", "/c/q1/site.yaml", "--plan"]
SUBMIT += ["/c/q1/plan.yaml", "--campaign", "/c/q1"]
NEEDS = "The next submit needs a limit of 1.53 node-hours, and "
CONFIRM = ". Confirm the limit, then run the command."


def _run(*argv: str) -> NextAction:
    return NextAction(argv=list(argv), ask_user=False, why="why")


@pytest.mark.parametrize(
    ("action", "jobs", "fields", "want"),
    [
        pytest.param(
            _run("prism", "remote", "status", "--campaign", "/c/q1", "--json"),
            [CANARY_OK],
            {},
            "status",
            id="status",
        ),
        pytest.param(
            _run("prism", "remote", "fetch", "--campaign", "/c/q1", "--json"),
            [CANARY_OK],
            {},
            "fetch",
            id="fetch",
        ),
        pytest.param(
            _run("prism", "report", "--campaign", "/c/q1", "--json"),
            [CANARY_OK],
            {},
            "report",
            id="report",
        ),
        pytest.param(
            _run(*SUBMIT, "--max-node-hours", "1.53", "--json"),
            [CANARY_OK, *PLANNED],
            {"max_node_hours": 1.53},
            "submit",
            id="submit-at-limit",
        ),
        pytest.param(
            _run(*SUBMIT, "--max-node-hours", "1.53", "--json"),
            [CANARY_OK, *PLANNED],
            {"max_node_hours": 1.52},
            Stop(
                why=NEEDS + "the newest submit approved 1.52" + CONFIRM,
                argv=[*SUBMIT, "--max-node-hours", "1.53", "--json"],
            ),
            id="submit-over-limit",
        ),
        pytest.param(
            _run(*SUBMIT, "--max-node-hours", "1.53", "--json"),
            [CANARY_OK, *PLANNED],
            {},
            Stop(
                why=NEEDS + "no submit recorded a limit" + CONFIRM,
                argv=[*SUBMIT, "--max-node-hours", "1.53", "--json"],
            ),
            id="submit-no-limit",
        ),
        pytest.param(
            NextAction(
                argv=["prism", "remote", "deploy", "--site", "/c/q1/site.yaml"],
                ask_user=False,
                why="the bundle is missing",
            ),
            [CANARY_OK],
            {"max_node_hours": 10.0},
            Stop(
                why="the bundle is missing",
                argv=["prism", "remote", "deploy", "--site", "/c/q1/site.yaml"],
            ),
            id="deploy",
        ),
        pytest.param(
            NextAction(argv=None, ask_user=True, why="1 job failed"),
            [CANARY_OK, _job("a", "plan", "failed"), _job("b", "plan", "lost")],
            {"max_node_hours": 10.0},
            Stop(
                why="1 job failed",
                argv=[*SUBMIT, "--retry", "failed,lost"]
                + ["--max-node-hours", "2.68", "--json"],
            ),
            id="retry",
        ),
        pytest.param(
            NextAction(argv=None, ask_user=True, why="1 job lost"),
            [
                CANARY_OK,
                _job("a", "plan", "failed").model_copy(
                    update={"incomplete": "stale_tail"}
                ),
                _job("b", "plan", "lost"),
            ],
            {"max_node_hours": 10.0},
            Stop(
                why="1 job lost",
                argv=[*SUBMIT, "--retry", "lost"]
                + ["--max-node-hours", "2.15", "--json"],
            ),
            id="retry-leaves-out-incomplete",
        ),
        pytest.param(
            NextAction(
                argv=None,
                ask_user=True,
                why="1 job planned; the bound is above the site's limit",
            ),
            [
                CANARY_OK,
                _job("a", "plan", "failed").model_copy(
                    update={"incomplete": "stale_tail"}
                ),
                PLANNED[1],
            ],
            {"max_node_hours": 10.0},
            Stop(why="1 job planned; the bound is above the site's limit", argv=None),
            id="retry-all-incomplete",
        ),
        pytest.param(
            NextAction(argv=None, ask_user=True, why="1 job cancelled"),
            [CANARY_OK, _job("a", "plan", "cancelled"), PLANNED[1]],
            {"max_node_hours": 10.0},
            Stop(why="1 job cancelled", argv=None),
            id="cancelled",
        ),
        pytest.param(
            NextAction(argv=None, ask_user=True, why="submit refuses it"),
            [CANARY_OK, _job("a", "plan", "failed"), PLANNED[1]],
            {"max_node_hours": 10.0, "spend_unknown": True},
            Stop(why="submit refuses it", argv=None),
            id="spend-unknown",
        ),
        pytest.param(
            NextAction(
                argv=["prism", "remote", "status", "--campaign", "/c/q1", "--json"],
                ask_user=True,
                why="job a attempt 1 has no answer from the scheduler",
            ),
            [CANARY_OK, _job("a", "plan", "failed"), PLANNED[1]],
            {"max_node_hours": 10.0},
            Stop(
                why="job a attempt 1 has no answer from the scheduler",
                argv=["prism", "remote", "status", "--campaign", "/c/q1", "--json"],
            ),
            id="unresolved",
        ),
    ],
)
def test_decide(
    action: NextAction, jobs: list[CampaignJob], fields: dict[str, Any], want: Any
) -> None:
    """Follow runs status, fetch, the report, and a submit within the limit the
    newest submit approved. It stops at every other step with the command to run:
    a submit over the limit or with none, a deploy, and a question, whose command
    is the one `next` names with it, as the status for an attempt in
    `unresolved`, else the submit that retries each retryable state unless
    submit refuses the campaign, leaving out
    a state that holds a job fetched incomplete, which a fetch may still show
    measured, so
    the lost retry counts four runs, 2.04 node-hours. Each run
    counts 30 min plus the 30 s kill grace, so the retry counts five runs, 2.55
    node-hours rounded up. Each retry carries its bound plus the 5% buffer, 2.15
    and 2.68, which the approved 10 covers. It reads the limit of the campaign's
    site copy once for that retry submit and for no other step."""
    campaign = _campaign(*jobs, **fields)
    reads: list[str] = []

    def load_limit(path: str) -> None:
        reads.append(path)

    assert decide(action, campaign, load_limit) == want
    retried = (
        isinstance(want, dict) and action["argv"] is None and want["argv"] is not None
    )
    assert reads == ([campaign.site] if retried else [])


def test_follow_stops_while_a_stage_is_planned() -> None:
    """With the canary fetched and one plan job running under a limit that
    approved those two, `next` names the submit of the planned job, not a status
    poll, and follow stops at it, since its bound of three runs, 1.53, plus the
    5% buffer is above the limit of two."""
    fetched = CANARY_OK.model_copy(update={"log_tail": "/t/c"})
    campaign = _campaign(
        fetched, _job("a", "plan", "running"), PLANNED[1], max_node_hours=1.02
    )
    action = next_action(campaign, 540, bundle_ready=True, allowed=None)
    assert decide(action, campaign, load_limit=lambda _: None) == Stop(
        why=NEEDS.replace("1.53", "1.61") + "the newest submit approved 1.02" + CONFIRM,
        argv=[*SUBMIT, "--max-node-hours", "1.61", "--json"],
    )


def test_submit_then_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status that times out runs again. Follow runs a submit within the limit
    with the argv of `next`, prints its warnings, and at the report runs
    `prism report` with `--out` and exits with its code, 5 for this inconclusive
    verdict. Each poll waits 540 s without `--wait-s`, and each poll line opens
    with the time since follow started."""
    local = tmp_path / "q1"
    local.mkdir()
    campaign = _campaign(CANARY_OK, *PLANNED, max_node_hours=10.0)
    write_campaign(campaign, local / "campaign.json")
    record = str(ROOT / "tests" / "fixtures" / "records" / "rate-10gbps.json")
    smoke = str(ROOT / "examples" / "plans" / "local-smoke.yaml")
    submit = [*SUBMIT, "--max-node-hours", "1.53", "--json"]
    docs = [
        {"summary": "1 of 3 jobs done, 2 planned.", "next": _run(*submit)},
        {
            "summary": "3 of 3 jobs done.",
            "next": _run("prism", "report", record, "--plan", smoke, "--json"),
        },
    ]
    clock, polls, submits = FakeClock(), [], []

    def status(*args: Any, **_: Any) -> dict[str, Any]:
        polls.append(args)
        if len(polls) == 1:
            raise StepTimeout("status", 60)
        clock.advance(61_000_000_000)
        return docs.pop(0)

    def run_submit(*args: Any) -> dict[str, Any]:
        submits.append(args)
        return {"warnings": ["submitting job a failed: Socket timed out"]}

    monkeypatch.setattr(follow_module, "status", status)
    monkeypatch.setattr(follow_module, "submit", run_submit)
    monkeypatch.setattr(cli, "MonotonicClock", lambda: clock)
    monkeypatch.setattr(follow_module, "RECONNECT_DELAYS_S", (0, 0))
    argv = ["remote", "follow", "--campaign", str(local), "--report-out"]
    code = cli.main([*argv, str(tmp_path / "out")])
    out = capsys.readouterr().out.splitlines()
    assert code == 5
    assert polls == [(str(local), None, 540)] * 3
    assert submits == [("/c/q1/site.yaml", "/c/q1/plan.yaml", "/c/q1", 1.53)]
    hours = "Node-hours: at most 0.51 used, bound 1.53, limit 10."
    assert out[:6] == [
        "cannot reach the cluster, try 1 of 3: timed out after 60 s",
        "trying again in 0 s",
        f"[0:01:01] 1 of 3 jobs done, 2 planned. {hours}",
        "ran " + shlex.join(submit),
        "warning: submitting job a failed: Socket timed out",
        f"[0:02:02] 3 of 3 jobs done. {hours}",
    ]
    assert out[-1] == (
        "verdict: inconclusive, 0 failed, 6 inconclusive, 0 passed of 6 criterion "
        "cells, 6 cells have a repeat without an ok record; first: metadata.create "
        "create ops_per_s at ranks=1: median of 3 repeats, unknown against >= 1,000 "
        "ops/s, missing record"
    )
    assert (tmp_path / "out" / "summary.json").is_file()


def test_newest_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The newest failure is the failed job whose log tail follow saw last, not
    the last one in job order. Each poll passes `--site` and `--wait-s` to status,
    and a campaign with no limit prints none."""
    local = tmp_path / "q1"
    local.mkdir()
    (local / "site.yaml").write_text(
        "schema: prism.site/v1\nname: c1\nscheduler: local\nmounts: {}\n"
        "launch: {command: '{prism}'}\n"
    )
    running = _job("a", "plan", "running")
    tails = {
        job: CampaignJob.model_validate(
            {**_job(job, "plan", "failed").model_dump(), "log_tail": f"/t/{job}"}
        )
        for job in ("a", "b")
    }
    states = [[running, tails["b"]], [tails["a"], tails["b"]], [tails["a"], tails["b"]]]
    status_run = _run("prism", "remote", "status", "--campaign", "/c/q1", "--json")
    ask = NextAction(argv=None, ask_user=True, why="2 jobs failed")
    nexts, polls = [status_run, status_run, ask], []

    def status(*args: Any, **_: Any) -> dict[str, Any]:
        polls.append(args)
        write_campaign(_campaign(CANARY_OK, *states.pop(0)), local / "campaign.json")
        return {"summary": f"poll {len(polls)}.", "next": nexts.pop(0)}

    monkeypatch.setattr(follow_module, "status", status)
    resume = ["prism", "remote", "follow", "--campaign", str(local), "--wait-s", "7"]
    got = follow_module.follow(
        str(local), "s.yaml", 7, resume=resume, as_json=False, clock=FakeClock()
    )
    hours = "Node-hours: at most 1.53 used, bound 1.53, limit none."
    retry = ["prism", "remote", "submit", "--site", f"{local}/site.yaml", "--plan"]
    retry += [f"{local}/plan.yaml", "--campaign", str(local), "--retry", "failed"]
    retry += ["--max-node-hours", "2.68", "--json"]
    assert got is None
    assert polls == [(str(local), "s.yaml", 7)] * 3
    assert capsys.readouterr().out.splitlines() == [
        f"[0:00:00] poll 1. {hours} Newest failure: b attempt 1, log tail /t/b.",
        f"[0:00:00] poll 2. {hours} Newest failure: a attempt 1, log tail /t/a.",
        f"[0:00:00] poll 3. {hours} Newest failure: a attempt 1, log tail /t/a.",
        "stopped for a decision: 2 jobs failed",
        f"next: {shlex.join(retry)}",
        f"then resume: prism remote follow --campaign {local} --wait-s 7",
    ]


FIRST_100_MISSING = [f"records/r{i:03}.ranks.json.gz" for i in range(100)]


@pytest.mark.parametrize(
    ("doc", "warning"),
    [
        pytest.param(
            {
                "missing": FIRST_100_MISSING,
                "missing_count": 150,
                "deferred_side_files": 0,
            },
            "warning: 150 side files missing: " + ", ".join(FIRST_100_MISSING) + ", "
            "and 50 more; no fetch can bring them, as for one too large for any "
            "fetch or gone from the cluster, and they do not hold back the report",
            id="none-deferred",
        ),
        pytest.param(
            {
                "missing": [
                    "records/r1.ranks.json.gz",
                    "canary/records/r2.ranks.json.gz",
                ],
                "missing_count": 2,
                "deferred_side_files": 3,
            },
            "warning: 2 side files missing: records/r1.ranks.json.gz, "
            "canary/records/r2.ranks.json.gz; the cluster deferred 3 records and "
            "side files to a later fetch",
            id="some-deferred",
        ),
    ],
)
def test_fetch_missing_side_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    doc: dict[str, int | list[str]],
    warning: str,
) -> None:
    """After its `ran` line, follow reports the missing count and up to 100
    names. It says when it will fetch again and when no fetch can bring them."""
    local = tmp_path / "q1"
    local.mkdir()
    write_campaign(_campaign(CANARY_OK), local / "campaign.json")
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    ask = NextAction(argv=None, ask_user=True, why="1 job lost")
    nexts = [_run(*fetch), ask]
    monkeypatch.setattr(
        follow_module,
        "status",
        lambda *_, **__: {"summary": "s.", "next": nexts.pop(0)},
    )
    monkeypatch.setattr(follow_module, "fetch", lambda _: doc)
    follow_module.follow(
        str(local), None, 1, resume=["r"], as_json=False, clock=FakeClock()
    )
    assert capsys.readouterr().out.splitlines()[1:3] == [
        "ran " + shlex.join(fetch),
        warning,
    ]


def test_fetch_that_changes_nothing_stops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status that names fetch again after a fetch that left the campaign as it
    was stops follow with that fetch, instead of fetching again in a loop."""
    local = tmp_path / "q1"
    local.mkdir()
    write_campaign(_campaign(CANARY_OK), local / "campaign.json")
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    action = NextAction(
        argv=fetch, ask_user=False, why="1 job finished and not fetched"
    )
    monkeypatch.setattr(
        follow_module, "status", lambda *_, **__: {"summary": "s.", "next": action}
    )
    fetches: list[str] = []

    def fetch_once(campaign: str) -> dict[str, Any]:
        fetches.append(campaign)
        if len(fetches) > 1:
            raise AssertionError("follow fetched again")
        return {}

    monkeypatch.setattr(follow_module, "fetch", fetch_once)
    got = follow_module.follow(
        str(local), None, 1, resume=["r"], as_json=False, clock=FakeClock()
    )
    assert (got, fetches) == (None, [str(local)])
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "stopped for a decision: a fetch changed nothing and status still reads: 1 "
        + "job finished and not fetched",
        "next: " + shlex.join(fetch),
        "then resume: r",
    ]


LOST = CampaignJob.model_validate(
    {**_job("a", "plan", "lost").model_dump(), "incomplete": "stale_tail"}
)
DONE = [_job(f"b{k}", "plan", "succeeded") for k in range(5)]


def _records(fetches: int) -> dict[str, Any]:
    """The campaign's records after `fetches` fetches that each brought one."""
    return {"records": [f"records/r{k}.json" for k in range(fetches)]}


def _tails_of_done(fetches: int) -> dict[str, Any]:
    """The campaign's jobs after `fetches` fetches that each brought the log tail
    of one more job of `DONE`."""
    tailed = [j.model_copy(update={"log_tail": f"/t/{j.job}"}) for j in DONE]
    return {"jobs": [CANARY_OK, LOST, *tailed[:fetches], *DONE[fetches:]]}


@pytest.mark.parametrize(
    ("change", "tail", "fetches"),
    [
        pytest.param(_records, False, 5, id="records"),
        pytest.param(_records, True, 5, id="records-and-tail"),
        pytest.param(
            lambda n: {"deferred_markers": 5 - n}, True, 5, id="markers-and-tail"
        ),
        pytest.param(
            lambda n: {"deferred_side_files": 5 - n},
            True,
            5,
            id="side-files-and-tail",
        ),
        pytest.param(_tails_of_done, True, 5, id="job-tails-and-tail"),
        pytest.param(
            lambda n: _records(1) if n >= 2 else {}, True, 5, id="record-between-tails"
        ),
        pytest.param(lambda n: {}, True, 3, id="tail"),
    ],
)
def test_refresh_limit_counts_fetches_that_change_only_a_tail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[int], dict[str, Any]],
    tail: bool,
    fetches: int,
) -> None:
    """A lost job is fetched incomplete, and status names a fetch until 5 fetches
    have run, then the report. `change` gives the campaign after `n` fetches. A
    fetch that changes the campaign brings a record, as fetches do while the
    records ahead of the job's log tail drain after a rebuild, lowers
    `deferred_markers` or `deferred_side_files`, as fetches do while markers or
    side files drain, or brings another job's log tail. Under `tail` each fetch
    also brings a new local log tail of the lost job. Follow stops after 3
    fetches in a row that changed only that log tail, as for a log that keeps
    growing after its job ended. A fetch that changed the campaign starts the
    count again, from 0. So follow runs all 5 fetches and reaches the report when
    each fetch changes the campaign. It does so too when only fetch 2 does:
    fetches 1, 3, and 4 change only the tail and count 1, 1, and 2, where a count
    that fetch 2 kept, or started at 1, reaches 3 at fetch 4 and stops follow
    there."""
    local = tmp_path / "q1"
    local.mkdir()
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    report = ["prism", "report", "--campaign", str(local), "--json"]
    ran: list[str] = []

    def status(*_: Any, **__: Any) -> dict[str, Any]:
        doc = _campaign(CANARY_OK, LOST, *DONE).model_copy(update=change(len(ran)))
        write_campaign(doc, local / "campaign.json")
        why = "1 job fetched incomplete"
        action = _run(*report) if len(ran) == 5 else _run(*fetch)
        return {"summary": "s.", "next": {**action, "why": why}}

    def run_fetch(campaign: str) -> dict[str, Any]:
        ran.append(campaign)
        if tail:
            path = local / "jobs" / "a" / "attempts" / "1" / "log.tail"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"line {len(ran)}\n")
        return {}

    monkeypatch.setattr(follow_module, "status", status)
    monkeypatch.setattr(follow_module, "fetch", run_fetch)
    got = follow_module.follow(
        str(local), None, 1, resume=["r"], as_json=False, clock=FakeClock()
    )
    out = capsys.readouterr().out.splitlines()
    stopped = (
        "stopped for a decision: 3 fetches in a row brought a new log tail and "
        "status still reads: 1 job fetched incomplete"
    )
    assert len(ran) == fetches
    if fetches == 5:
        assert got == report
    else:
        assert (got, out[-3:]) == (
            None,
            [stopped, "next: " + shlex.join(fetch), "then resume: r"],
        )


def test_refresh_limit_counts_an_older_attempts_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Job a passed at attempt 2 and is fetched incomplete, because its attempt 1
    holds evidence that the campaign dir lacks, and each fetch brings a new local
    log tail of attempt 1 alone, as for a log that a process of that attempt's
    run keeps writing. Follow counts each such fetch as one that brought a new
    log tail and stops after 3 of them, not after the first as a fetch that
    changed nothing."""
    local = tmp_path / "q1"
    local.mkdir()
    older = _job("a", "plan", "succeeded", 2).model_copy(
        update={"incomplete": "older_attempt"}
    )
    write_campaign(_campaign(CANARY_OK, older), local / "campaign.json")
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    action = {**_run(*fetch), "why": "1 job fetched incomplete"}
    monkeypatch.setattr(
        follow_module, "status", lambda *_, **__: {"summary": "s.", "next": action}
    )
    ran: list[str] = []

    def run_fetch(campaign: str) -> dict[str, Any]:
        ran.append(campaign)
        path = local / "jobs" / "a" / "attempts" / "1" / "log.tail"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"line {len(ran)}\n")
        return {}

    monkeypatch.setattr(follow_module, "fetch", run_fetch)
    got = follow_module.follow(
        str(local), None, 1, resume=["r"], as_json=False, clock=FakeClock()
    )
    stopped = (
        "stopped for a decision: 3 fetches in a row brought a new log tail and "
        "status still reads: 1 job fetched incomplete"
    )
    assert (got, len(ran), capsys.readouterr().out.splitlines()[-3]) == (
        None,
        3,
        stopped,
    )


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run in `tmp_path` with fakeslurm first on PATH, held jobs, `site.yaml`, and
    `plan.yaml`, and yield the fake's state dir."""
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(follow_module, "RECONNECT_DELAYS_S", (0, 0))
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": str(tmp_path / "scratch")},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "install": {"bin": PRISM},
        "access": {"via": "local", "workdir": str(tmp_path / "w")},
        "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16},
    }
    Path("site.yaml").write_text(yaml.safe_dump(site))
    Path("plan.yaml").write_text(yaml.safe_dump(PLAN))
    yield state
    for job in (state / "jobs").glob("*"):
        job.unlink()
    (state / "hold").unlink()


def _submit(capsys: pytest.CaptureFixture[str], *args: str) -> None:
    argv = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    code = cli.main([*argv, "--campaign", DIR, *args, "--json"])
    assert code == 0, capsys.readouterr().out
    capsys.readouterr()


def _follow(capsys: pytest.CaptureFixture[str]) -> tuple[int, list[Any], str]:
    """Run follow with `--json` and return its exit code, its stdout lines as
    JSON, and its stderr."""
    code = cli.main(["remote", "follow", "--campaign", DIR, "--wait-s", "1", "--json"])
    out, err = capsys.readouterr()
    return code, [json.loads(line) for line in out.splitlines()], err


def _canary_exited(fake: Path, root: Path, code: int) -> None:
    """End the held canary with `code`, as its EXIT trap and slurmctld would."""
    attempt = root / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (attempt / "attempts" / "1" / "exit_code").write_text(f"{code}\n")
    (fake / "jobs" / "1001").unlink()


def _access(root: Path, script: str) -> None:
    """Reach the cluster through `sh -c script`, which ends by running the step."""
    path = root / DIR / "site.yaml"
    site = yaml.safe_load(path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", script, "access"],
        "workdir": str(root / "w"),
    }
    path.write_text(yaml.safe_dump(site))


def _events(lines: list[Any]) -> list[str]:
    return [line.get("event", "error" if "error" in line else "?") for line in lines]


@pytest.mark.integration
def test_failed_canary_after_reconnects(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A status cut after `begin` by a dropped connection and a refused
    connection to fetch each cost a reconnect, and follow fetches the failed
    canary and stops with the retry submit, whose bound counts the canary twice
    and both plan jobs once, 2.04 node-hours rounded up, and whose limit is that
    plus the 5% buffer, 2.15, within the approved 10. Its submit and follow run the
    remote scripts under sh against the fake cluster and take over 2 s on CI, so it
    runs with the integration tests."""
    _submit(capsys, "--max-node-hours", "10")
    _canary_exited(fake, tmp_path, 3)
    count = tmp_path / "tries"
    _access(
        tmp_path,
        f"echo x >>{count}; case $(($(wc -l <{count}))) in "
        f"1) \"$@\" | sed '/@@prism@@ begin/q'; echo '{BROKEN}' >&2; exit 255 ;; "
        f"3) echo '{REFUSED}' >&2; exit 255 ;; esac; exec \"$@\"",
    )
    code, lines, _ = _follow(capsys)
    assert code == 0
    assert _events(lines) == ["reconnect", "poll", "reconnect", "ran", "poll", "stop"]
    assert [lines[0]["msg"], lines[2]["msg"]] == ["script ended early", REFUSED]
    local = str(tmp_path / DIR)
    fetch = ["prism", "remote", "fetch", "--campaign", local, "--json"]
    assert lines[1]["next"]["argv"] == lines[3]["argv"] == fetch
    poll = lines[4]
    assert (poll["counts"]["failed"], poll["node_hours"]) == (
        1,
        {"used_at_most": 0.51, "bound": 1.53, "limit": 10.0},
    )
    assert poll["newest_failure"] == {
        "job_id": CANARY_ID,
        "job": "canary-1",
        "attempt": 1,
        "log_tail": f"{local}/canary/jobs/{CANARY_ID}/attempts/1/log.tail",
    }
    retry = ["prism", "remote", "submit", "--site", f"{local}/site.yaml", "--plan"]
    retry += [f"{local}/plan.yaml", "--campaign", local, "--retry", "failed"]
    assert lines[5] == {
        "event": "stop",
        "why": poll["next"]["why"],
        "argv": [*retry, "--max-node-hours", "2.15", "--json"],
        "resume": ["prism", "remote", "follow", "--campaign", DIR]
        + ["--wait-s", "1", "--json"],
    }


@pytest.mark.integration
def test_follow_fetches_the_tail_of_a_log_of_long_lines(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow fetches the bounded tail of a failed canary's log and stops with
    the retry submit command. Submit and follow run remote scripts under sh
    against the fake cluster and take over 2 s on CI, so this is an integration
    test."""
    for name, cap in (
        ("MEMBER_CAP", 16),
        ("STREAM_CAP", 256),
        ("SIDE_CAP", 128),
        ("FETCH_MAX_BYTES", 358),
    ):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)
    _submit(capsys, "--max-node-hours", "10")
    attempt = f"canary/jobs/{CANARY_ID}/attempts/1"
    line = b"y" * 249 + b"\n"
    (tmp_path / "w" / "campaigns" / "q1" / attempt / "log").write_bytes(line * 200)
    _canary_exited(fake, tmp_path, 3)

    code, lines, _ = _follow(capsys)
    assert code == 0
    assert _events(lines) == ["poll", "ran", "poll", "stop"]
    local = str(tmp_path / DIR)
    fetch = ["prism", "remote", "fetch", "--campaign", local, "--json"]
    assert lines[1]["argv"] == fetch
    retry = ["prism", "remote", "submit", "--site", f"{local}/site.yaml", "--plan"]
    retry += [f"{local}/plan.yaml", "--campaign", local, "--retry", "failed"]
    assert lines[-1] == {
        "event": "stop",
        "why": lines[2]["next"]["why"],
        "argv": [*retry, "--max-node-hours", "2.15", "--json"],
        "resume": ["prism", "remote", "follow", "--campaign", DIR]
        + ["--wait-s", "1", "--json"],
    }
    assert (tmp_path / DIR / attempt / "log.tail").read_bytes() == (
        b"ranks_started 0\n" + line * 65
    )


@pytest.mark.integration
def test_budget_stop(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A first submit with `--only` approves the canary and one plan job, 1.02
    node-hours, so after the canary follow stops at the submit of both plan jobs,
    whose bound is 1.53 and whose suggested limit with the 5% buffer is 1.61, and
    prints it in text with a resume that keeps every flag. It starts sh children and
    took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    _submit(capsys, "--only", PLAN_IDS[0], "--max-node-hours", "1.02")
    _canary_exited(fake, tmp_path, 0)
    flags = ["--site", "site.yaml", "--wait-s", "1", "--report-out", "out"]
    code = cli.main(["remote", "follow", "--campaign", DIR, *flags])
    out = capsys.readouterr().out.splitlines()
    local = tmp_path / DIR
    assert code == 0
    assert out[0].endswith(
        "] 1 of 3 jobs done, 2 planned. Node-hours: at most 0.51 used, "
        "bound 1.53, limit 1.02."
    )
    assert out[1] == f"ran prism remote fetch --campaign {local} --json"
    stop = (
        "stopped for a decision: The next submit needs a limit of 1.61 node-hours, "
        "and the newest submit approved 1.02. Confirm the limit, then run the "
        "command."
    )
    assert out[-3:] == [
        stop,
        "next: "
        + shlex.join(
            ["prism", "remote", "submit", "--site", f"{local}/site.yaml", "--plan"]
            + [f"{local}/plan.yaml", "--campaign", str(local)]
            + ["--max-node-hours", "1.61", "--json"]
        ),
        f"then resume: prism remote follow --campaign {DIR} {shlex.join(flags)}",
    ]


@pytest.mark.integration
def test_retry_stop_names_the_site_limit_to_raise(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying a lost canary has a bound of 2.04 node-hours, above the site's
    1.61, so follow stops with no command and names the site file, its
    `limits.max_node_hours` field, and the required 2.04. Once the site allows
    2.04, follow prints a retry submit with that limit, and it passes.
    The test starts sh and prism children of the fake cluster and takes over
    2 s of CPU time.
    """
    site_path = tmp_path / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["limits"]["max_node_hours"] = 1.61
    site_path.write_text(yaml.safe_dump(site))
    _submit(capsys, "--max-node-hours", "1.61")

    (fake / "jobs" / "1001").unlink()
    assert cli.main(["remote", "status", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    fakeclock = ROOT / "tests" / "support" / "fakeclock"
    monkeypatch.setenv("PATH", f"{fakeclock}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLOCK_SKEW", "61")

    directory = (tmp_path / DIR).resolve()
    campaign_site = directory / "site.yaml"
    workdir = tmp_path / "w"
    started = (
        workdir / "campaigns" / "q1" / f"canary/jobs/{CANARY_ID}/attempts/1/started"
    )
    why = (
        f"1 job lost; canary {CANARY_ID} left the queue with no exit_code; "
        f"if {started} is missing, compute nodes may not see "
        f"the workdir {workdir}; retry with --retry lost"
    )
    resume = ["prism", "remote", "follow", "--campaign", DIR, "--wait-s", "1", "--json"]
    code, lines, _ = _follow(capsys)
    assert code == 0
    assert lines[-1] == {
        "event": "stop",
        "why": why + "; the bound is 2.04 node-hours, above the limits.max_node_hours "
        f"of 1.61 in {campaign_site}, so raise that limit to at least 2.04 first",
        "argv": None,
        "resume": resume,
    }

    site = yaml.safe_load(campaign_site.read_text())
    site["limits"]["max_node_hours"] = 2.04
    campaign_site.write_text(yaml.safe_dump(site))

    argv = ["prism", "remote", "submit", "--site", str(campaign_site), "--plan"]
    argv += [str(directory / "plan.yaml"), "--campaign", str(directory)]
    argv += ["--retry", "lost", "--max-node-hours", "2.04", "--json"]
    code, lines, _ = _follow(capsys)
    assert code == 0
    assert lines[-1] == {"event": "stop", "why": why, "argv": argv, "resume": resume}

    assert cli.main(argv[1:]) == 0
    assert json.loads(capsys.readouterr().out)["submitted"] == [
        {"job_id": CANARY_ID, "role": "canary", "attempt": 2, "handle": "1002"}
    ]


def _remove_copy_after_status(monkeypatch: pytest.MonkeyPatch, copy: Path) -> None:
    """Make each status of follow remove the campaign's site copy right after it
    read it, so only a later read of the copy meets the break."""

    def status_then_remove(*args: Any, **kwargs: Any) -> dict[str, Any]:
        doc = campaign_status(*args, **kwargs)
        copy.unlink()
        return doc

    monkeypatch.setattr(follow_module, "status", status_then_remove)


@pytest.mark.integration
def test_follow_exits_when_the_site_copy_breaks_before_the_retry_stop(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canary is lost, so follow's stop builds the retry submit, whose limit
    it reads from the campaign's site copy. The copy is removed right after
    status read it, so follow exits 2 with an error that names the copy, and
    prints no stop and no command. Its submit, status and follow run the remote
    scripts under sh against the fake cluster and took 1.4 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""
    _submit(capsys, "--max-node-hours", "10")
    (fake / "jobs" / "1001").unlink()
    assert cli.main(["remote", "status", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    fakeclock = ROOT / "tests" / "support" / "fakeclock"
    monkeypatch.setenv("PATH", f"{fakeclock}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLOCK_SKEW", "61")
    copy = (tmp_path / DIR).resolve() / "site.yaml"
    _remove_copy_after_status(monkeypatch, copy)

    code, lines, _ = _follow(capsys)
    assert code == 2
    assert _events(lines) == ["poll", "error"]
    assert lines[1]["error"]["kind"] == "usage"
    assert lines[1]["error"]["message"] == (
        f"cannot read {copy}: No such file or directory"
    )


@pytest.mark.integration
def test_follow_reads_no_site_copy_for_a_stop_without_a_retry(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canary is cancelled, so follow's stop has no command and no job to
    retry, and follow reads nothing of the campaign's site copy beyond what
    status read. With the copy removed right after status read it, follow
    still stops with no command and exits 0. Its submit, cancel and follow run the
    remote scripts under sh against the fake cluster and took 1.2 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""
    _submit(capsys, "--max-node-hours", "10")
    assert cli.main(["remote", "cancel", "--campaign", DIR, "--json"]) == 0
    capsys.readouterr()
    _remove_copy_after_status(monkeypatch, (tmp_path / DIR).resolve() / "site.yaml")

    code, lines, _ = _follow(capsys)
    assert code == 0
    assert _events(lines) == ["poll", "stop"]
    resume = ["prism", "remote", "follow", "--campaign", DIR, "--wait-s", "1", "--json"]
    assert lines[1] == {
        "event": "stop",
        "why": "1 job cancelled",
        "argv": None,
        "resume": resume,
    }


def test_host_key_stops_at_once(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A changed host key exits 3 on the first try, with no reconnect, and prints
    the command that checks the key and the follow that resumes."""
    _submit(capsys, "--max-node-hours", "10")
    script = f"echo '{HOST_KEY}' >&2; exit 255"
    _access(tmp_path, script)
    code = cli.main(["remote", "follow", "--campaign", DIR, "--wait-s", "1"])
    out, err = capsys.readouterr()
    check = shlex.join(["sh", "-c", script, "access", "true"])
    assert (code, out) == (3, "")
    hint = (
        "access: ssh cannot verify the host key; check and accept it by running "
        f"this once in your own terminal, then rerun: {check}"
    )
    assert err.splitlines() == [
        hint,
        f"access: {HOST_KEY}",
        f"resume after the fix: prism remote follow --campaign {DIR} --wait-s 1",
        "prism: error: cannot reach the cluster through the access argv",
    ]


def test_gives_up_after_reconnects(
    fake: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cluster that refuses every connection exits 3 after one try per wait
    and one more, and the error counts the tries."""
    _submit(capsys, "--max-node-hours", "10")
    _access(tmp_path, f"echo '{REFUSED}' >&2; exit 255")
    code, lines, _ = _follow(capsys)
    assert code == 3
    assert _events(lines) == ["reconnect", "reconnect", "error"]
    assert [(line["try"], line["delay_s"]) for line in lines[:2]] == [(1, 0), (2, 0)]
    assert lines[2]["error"]["details"] == [
        {"loc": "access", "msg": REFUSED},
        {"loc": "access", "msg": "gave up after 3 tries over 0 s"},
    ]


@pytest.mark.integration
def test_never_retries_submit(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submit that cannot reach the cluster exits 3 on the first try, because a
    rerun could submit twice: the cluster refuses every connection once follow
    starts the plan submit, and sbatch saw only the canary. Its submit and follow run
    the remote scripts under sh against the fake cluster and take over 2 s on CI, so
    it runs with the integration tests."""
    _submit(capsys, "--max-node-hours", "10")
    _canary_exited(fake, tmp_path, 0)
    refuse = tmp_path / "refuse"
    _access(
        tmp_path,
        f"if [ -e {refuse} ]; then echo '{REFUSED}' >&2; exit 255; fi; exec \"$@\"",
    )

    def refused_submit(*args: Any) -> dict[str, Any]:
        refuse.touch()
        return campaign_submit(*args)

    monkeypatch.setattr(follow_module, "submit", refused_submit)
    code, lines, _ = _follow(capsys)
    assert code == 3
    assert _events(lines) == ["poll", "ran", "poll", "error"]
    assert lines[2]["next"]["argv"][2] == "submit"
    assert lines[3]["error"]["details"][-1] == {"loc": "access", "msg": REFUSED}
    assert (fake / "sbatch.count").read_text() == "x\n"


@pytest.mark.integration
def test_submit_never_waits_on_the_cpu_policy_collector(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Follow runs the plan submit while the collector of the canary's readings
    still runs, here one that waits until the submit has started, and before it
    exits it waits for that collector, which keeps both readings. Its submit and
    follow run the remote scripts under sh against the fake cluster and take over 2 s
    on CI, so it runs with the integration tests."""
    _submit(capsys, "--max-node-hours", "10")
    docs = tmp_path / "docs"
    docs.mkdir()
    files = ("cpu.max", "cpu.max.burst", "cpuset.cpus.effective", "cpu.weight")
    top = {name: {"exists": False, "text": None} for name in files}
    doc = {
        "schema": "prism.cpu_policy/v1",
        "node": "n1",
        "read_from": "2026-11-06T00:00:00Z",
        "read_to": "2026-11-06T00:00:01Z",
        "identity": {"container": "c1"},
        "levels": [{"path": "/", "shared": None, **top}],
    }
    (docs / "n1.json").write_text(json.dumps(doc))
    wait = 'until [ -e "$0/release" ]; do sleep 0.02; done; cat "$0/$1.json"'
    path = tmp_path / DIR / "site.yaml"
    site = yaml.safe_load(path.read_text())
    site["cpu_policy"] = {
        "collector": ["sh", "-c", wait, str(docs), "{node}"],
        "timeout_s": 10,
    }
    path.write_text(yaml.safe_dump(site))
    attempt = tmp_path / "w" / "campaigns" / "q1" / "canary" / "jobs" / CANARY_ID
    (attempt / "attempts" / "1" / "nodes").write_text("n1\n")
    _canary_exited(fake, tmp_path, 0)
    readings = tmp_path / DIR / "policy" / CANARY_ID
    refuse = tmp_path / "refuse"
    _access(
        tmp_path,
        f"if [ -e {refuse} ]; then echo '{REFUSED}' >&2; exit 255; fi; exec \"$@\"",
    )
    seen = []

    def watched_submit(*args: Any) -> dict[str, Any]:
        seen.append(sorted(p.name for p in readings.glob("*/*.json")))
        (docs / "release").touch()
        refuse.touch()
        return campaign_submit(*args)

    monkeypatch.setattr(follow_module, "submit", watched_submit)
    code, lines, _ = _follow(capsys)
    assert (code, _events(lines)) == (3, ["poll", "ran", "poll", "error"])
    assert seen == [[]]
    kept = {
        f"{p.parent.name}/{p.name}": json.loads(p.read_text())
        for p in readings.glob("*/*.json")
    }
    assert {name: r["outcome"] for name, r in kept.items()} == {
        "n1/1-first.json": "ok",
        "n1/1-last.json": "ok",
    }


def test_ctrl_c_mid_poll(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C while status waits on the held canary exits 130, says the campaign
    is intact and how to resume, and leaves campaign.json for a status that reads
    the canary still submitted."""
    _submit(capsys, "--max-node-hours", "10")
    before = Path(DIR, "campaign.json").read_bytes()

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(time, "sleep", interrupt)
        code, lines, err = _follow(capsys)
    assert (code, lines) == (130, [])
    resume = f"prism remote follow --campaign {DIR} --wait-s 1 --json"
    assert err.splitlines() == [
        f"prism: the campaign is intact; resume with: {resume}",
        "prism: interrupted",
    ]
    assert Path(DIR, "campaign.json").read_bytes() == before
    assert cli.main(["remote", "status", "--campaign", DIR, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert (doc["counts"]["submitted"], doc["next"]["argv"][2]) == (1, "status")
