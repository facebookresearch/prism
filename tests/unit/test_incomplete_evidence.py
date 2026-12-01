# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A campaign never advises or runs a retry, and never advises the report, on
evidence it knows is incomplete (docs/remote.md#next-action): a log tail that
the log outgrew, that a failed read kept, or that a fetch from another machine
wrote again, a lost job's log tail not fetched yet, and a tail that names a
record the cluster holds and the campaign dir lacks, make `next` a fetch, which
follow runs, and follow stops with the reason once such a fetch changes nothing.
The report also waits for side files that the cluster holds and a fetch's cap
left for a later one. Each case runs follow through `access: {via: command}` on
the cluster scripts, with the cluster changing after the first fetch or during
it."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
import yaml
from support.records import make_record
from test_remote_fetch import (
    JOB,
    PHASE,
    STRANGER,
    _pad_record,
    _record,
    _scale_fetch_caps,
    _seed,
)

from prism_bench import cli
from prism_bench.clock import FakeClock
from prism_bench.record import SideFile
from prism_bench.remote import fetch as fetch_module
from prism_bench.remote import follow as follow_module
from prism_bench.remote.campaign import Campaign

ROOT = Path(__file__).resolve().parents[2]
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
RUN_ID = "selftest.sleep-20260101T000000Z-00000000"
HANDLE = "1002"
Change = Literal[
    "record",
    "line",
    "both",
    "plain",
    "unreadable",
    "elsewhere",
    "rewritten",
    "gone",
    "exits",
]
When = Literal["after-first-fetch", "mid-read", "mid-fetch", "mid-tar"]


@dataclass(frozen=True)
class Case:
    """The plan job `read` exits `code`, or with `lost` has no exit code, left
    the queue two minutes ago, and has a `started` marker and a log only when
    `started`, or with `log_only` a log alone, as when the launch preamble failed
    before it wrote `started`. The canary's log tail is fetched already when
    `canary_fetched`.
    Its log names its record when `named`, and ends with a line that
    names a file in another records dir when `stray`. Its record is on the
    cluster when `recorded`, as another job's record, which fetch quarantines,
    when `foreign`, and as a link to a file outside the records dir, which fetch
    rejects, when `linked`. With `renumbered`, each `ls -di` numbers files anew,
    as login nodes that give one file different inode numbers do. `change` happens
    `when`: `record` puts the record on the cluster, `line` appends the line
    that names it to the log, `both` does both, `plain` appends a line of 3
    bytes that names no record, `unreadable` appends the line that names the
    record and makes the log unreadable, `elsewhere` appends that line and
    writes the log tail and its stamp again as a fetch from another machine
    does, `rewritten` does so after a `plain` line, so the tail keeps its
    length, `gone` puts the record on the cluster and moves the log out of the
    attempt dir, and `exits` ends a job the queue lists as running with its
    record, a whole log, and its exit code. `after-first-fetch` is before each
    of the first `times` steps that find the job's log tail on the cluster,
    `mid-read` right after the first fetch reads the log, after it listed the
    records, `mid-fetch` when the first fetch starts, and `mid-tar` when the
    first fetch's tar has read the job's log tail and not the members after it.
    The change `then` happens when the second fetch's tar has read the job's
    log tail."""

    code: int = 0
    named: bool = True
    stray: bool = False
    recorded: bool = True
    foreign: bool = False
    linked: bool = False
    lost: bool = False
    started: bool = True
    log_only: bool = False
    renumbered: bool = False
    canary_fetched: bool = False
    change: Change | None = None
    when: When = "after-first-fetch"
    times: int = 1
    then: Change | None = None


_FIRST = "canary finished and not fetched"
_REPORT = "every job succeeded and is fetched"
_REFRESH = "1 job fetched incomplete, so fetch again before any retry or report: "
_STALE = _REFRESH + (
    "read attempt 1, whose log.tail here is missing or not the one the log on the"
    " cluster gives now, or whose last read failed"
)
_MISSING = _REFRESH + "read attempt 1, whose log.tail names a record that the"
_MISSING += " cluster holds and this campaign dir lacks"
_FAILED = (
    f"1 job failed; log tail at <local>/jobs/{JOB}/attempts/1/log.tail; retry"
    " with --retry failed"
)
_LOST = "1 job lost; retry with --retry lost"
_NOTHING = "a fetch changed nothing and status still reads: "
_BOUND = "3 fetches in a row brought a new log tail and status still reads: "
_HEALTHY = [
    ("poll", _FIRST),
    ("ran", "fetch"),
    ("poll", _REPORT),
]
_REFRESHED = [("poll", _FIRST), ("ran", "fetch"), ("poll", _STALE), ("ran", "fetch")]
_REFETCHED = [("poll", _FIRST), ("ran", "fetch"), ("poll", _MISSING), ("ran", "fetch")]
_RETRY = [("poll", _FIRST), ("ran", "fetch"), ("poll", _FAILED), ("stop", _FAILED)]
# A fetch whose read of the log fails keeps the tail without its count line, a
# new tail, so follow fetches once more before it finds a fetch that changed
# nothing.
_UNCOUNTED = [*_REFRESHED, ("poll", _STALE), ("ran", "fetch")]
CASES: dict[str, tuple[Case, list[tuple[str, str]], str]] = {
    "healthy": (Case(), _HEALTHY, "succeeded"),
    "healthy-inodes-renumbered": (Case(renumbered=True), _HEALTHY, "succeeded"),
    "record-kept-after-exit-3": (Case(code=3), _HEALTHY, "succeeded"),
    "genuinely-failed": (
        Case(code=3, named=False, recorded=False),
        _RETRY,
        "failed",
    ),
    "genuinely-failed-stray-record-line": (
        Case(code=3, named=False, stray=True, recorded=False),
        _RETRY,
        "failed",
    ),
    "named-record-quarantined": (Case(code=3, foreign=True), _RETRY, "failed"),
    "named-record-linked": (Case(code=3, linked=True), _RETRY, "failed"),
    "named-record-not-on-cluster": (Case(code=3, recorded=False), _RETRY, "failed"),
    "exit-0-record-not-on-cluster": (Case(recorded=False), _HEALTHY, "succeeded"),
    "short-tail-recovers": (
        Case(code=3, named=False, change="line"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "tail-rewritten-elsewhere": (
        Case(code=3, named=False, change="elsewhere"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "tail-rewritten-elsewhere-mid-tar": (
        Case(code=3, named=False, change="elsewhere", when="mid-tar"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "record-lands-late": (
        Case(recorded=False, change="record"),
        [*_REFETCHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "record-lands-late-log-grows": (
        Case(recorded=False, change="both"),
        [*_REFETCHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "record-lands-late-after-exit-3": (
        Case(code=3, recorded=False, change="record"),
        [*_REFETCHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "finishes-mid-read": (
        Case(code=3, named=False, recorded=False, change="both", when="mid-read"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "exits-mid-fetch": (
        Case(code=3, change="exits", when="mid-fetch"),
        [
            ("poll", _FIRST),
            ("ran", "fetch"),
            ("poll", "1 job finished and not fetched"),
            ("ran", "fetch"),
            ("poll", _REPORT),
        ],
        "succeeded",
    ),
    "log-unreadable-after-growing": (
        Case(code=3, named=False, change="unreadable"),
        [*_UNCOUNTED, ("poll", _STALE), ("stop", _NOTHING + _STALE)],
        "failed",
    ),
    "tail-rewritten-same-length-mid-tar": (
        Case(code=3, named=False, recorded=False, change="rewritten", when="mid-tar"),
        [*_REFRESHED, ("poll", _FAILED), ("stop", _FAILED)],
        "failed",
    ),
    "interleave-twice": (
        Case(code=3, named=False, change="plain", then="elsewhere"),
        [*_REFRESHED, ("poll", _STALE), ("ran", "fetch"), ("poll", _REPORT)],
        "succeeded",
    ),
    "drain-after-exit-143": (
        Case(code=143, change="plain", times=3),
        _HEALTHY,
        "succeeded",
    ),
    "exit-0-log-keeps-growing": (
        Case(change="plain", times=99),
        _HEALTHY,
        "succeeded",
    ),
    "failed-log-keeps-growing": (
        Case(code=3, named=False, change="plain", times=99),
        [
            *_REFRESHED,
            *[("poll", _STALE), ("ran", "fetch")] * 2,
            ("poll", _STALE),
            ("stop", _BOUND + _STALE),
        ],
        "failed",
    ),
    "log-moved-away-keeps-tail": (
        Case(code=3, recorded=False, change="gone"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "lost-after-its-record": (Case(lost=True), _HEALTHY, "succeeded"),
    "lost-after-its-record-canary-fetched": (
        Case(lost=True, canary_fetched=True),
        [("poll", _STALE), ("ran", "fetch"), ("poll", _REPORT)],
        "succeeded",
    ),
    "lost-log-grows": (
        Case(lost=True, named=False, change="line"),
        [*_REFRESHED, ("poll", _REPORT)],
        "succeeded",
    ),
    "lost-without-record": (
        Case(lost=True, named=False, recorded=False),
        [("poll", _FIRST), ("ran", "fetch"), ("poll", _LOST), ("stop", _LOST)],
        "lost",
    ),
    "lost-before-its-started-marker": (
        Case(
            lost=True,
            started=False,
            log_only=True,
            named=False,
            recorded=False,
            canary_fetched=True,
        ),
        [("poll", _STALE), ("ran", "fetch"), ("poll", _LOST), ("stop", _LOST)],
        "lost",
    ),
    "lost-never-started": (
        Case(lost=True, started=False, named=False, recorded=False),
        [("poll", _FIRST), ("ran", "fetch"), ("poll", _LOST), ("stop", _LOST)],
        "lost",
    ),
}


def _hook(path: Path, count: Path, guard: str, steps: str, times: int = 1) -> None:
    """Write a hook that runs `steps` the first `times` times `guard` holds."""
    path.write_text(
        f'n=$(cat "{count}" 2>/dev/null || echo 0)\n'
        f'if {guard} && [ "$n" -lt {times} ]; then\necho $((n + 1)) >"{count}"\n'
        f"{steps}fi\n"
    )


def _shim(shims: Path, tool: str, body: str) -> None:
    """Put a `tool` in `shims` that runs `body`, where `$real` is the real one,
    and then the real one unless `body` exits."""
    shims.mkdir(exist_ok=True)
    real = shutil.which(tool)
    (shims / tool).write_text(f'#!/bin/sh\nreal={real}\n{body}exec "$real" "$@"\n')
    (shims / tool).chmod(0o755)


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case) -> Path:
    """Seed the campaign of `case` and return the local campaign dir."""
    (tmp_path / "fake" / "state" / "jobs").mkdir(parents=True)
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    path = f"{FAKESLURM}:{os.environ['PATH']}"
    local, remote = _seed(tmp_path)
    (remote / "records" / "x.json").unlink()
    attempt = remote / "jobs" / JOB / "attempts" / "1"
    record = remote / "records" / f"{RUN_ID}.json"
    held = tmp_path / "held.json"
    (remote / "records" / f"{JOB}.json").rename(record if case.recorded else held)
    if case.foreign:
        record.write_bytes(_record(STRANGER))
    if case.linked:
        record.rename(remote / "linked.json")
        record.symlink_to(remote / "linked.json")
    body = "".join(f"{i}\n" for i in range(250))
    body += "cannot open input /data/records/inputs.json\n" if case.stray else ""
    line = f"{record}\n"
    log = attempt / "log"
    log.write_text(line + body if case.named else body)
    (attempt / "exit_code").write_text(f"{case.code}\n")
    # What fetch.sh writes for the log as it is, from another machine.
    rewrite = (
        f"{{ echo \"ranks_started $(grep -c '^prism: rank [0-9]* setup start'"
        f' "{log}")"\n'
        f"grep -E '/records/[^/]*\\.json$' \"{log}\" | tail -n 1\n"
        f'tail -n 200 "{log}"; }} >"{log}.tail.new"\n'
        f'mv "{log}.tail.new" "{log}.tail"\n'
        f'echo "$(($(wc -c <"{log}"))) $(cksum <"{log}.tail")" >"{log}.tail.stamp"\n'
    )
    steps = {
        "record": f'mv "{held}" "{record}"\n',
        "line": f"printf '%s' '{line}' >>\"{log}\"\n",
        "plain": f'echo ab >>"{log}"\n',
        "unreadable": f"printf '%s' '{line}' >>\"{log}\"\nchmod 0 \"{log}\"\n",
        "gone": f'mv "{held}" "{record}"\nmv "{log}" "{tmp_path}/moved.log"\n',
        "exits": f'echo {case.code} >"{attempt}/exit_code"\n'
        f'rm "{tmp_path}/fake/state/jobs/{HANDLE}"\n',
    }
    steps["both"] = steps["record"] + steps["line"]
    steps["elsewhere"] = steps["line"] + rewrite
    steps["rewritten"] = steps["plain"] + rewrite
    hook = tmp_path / "hook.sh"
    shims = tmp_path / "shim"
    access = ["sh", "-c", 'exec "$@"', "access"]
    if case.change == "exits" or case.lost:
        (attempt / "exit_code").unlink()
        (attempt / "handle").write_text(f"{HANDLE}\n")
        doc = json.loads((local / "campaign.json").read_text())
        doc["jobs"][1] |= {"state": "running", "handle": HANDLE}
        if case.lost:
            doc["jobs"][1] |= {"absent_since": int(time.time()) - 120}
        else:
            (tmp_path / "fake" / "state" / "jobs" / HANDLE).write_text(
                f"RUNNING prism:{JOB}:0123456789abcdef read\n"
            )
        (local / "campaign.json").write_text(json.dumps(doc))
    if case.lost and case.started:
        (attempt / "started").write_text(f"{HANDLE}\n")
    elif case.lost and not case.log_only:
        log.unlink()
    if case.canary_fetched:
        doc = json.loads((local / "campaign.json").read_text())
        doc["jobs"][0] |= {"log_tail": str(local / "canary.log.tail")}
        (local / "campaign.json").write_text(json.dumps(doc))
    if case.renumbered:
        count = tmp_path / "ls.count"
        _shim(
            shims,
            "ls",
            f'case "$1" in -di)\n  n=$(($(cat {count} 2>/dev/null || echo 0) + 1))\n'
            f'  echo $n >{count}\n  out=$("$real" "$@") || exit\n'
            "  printf '%s\\n' \"$out\" | awk -v n=$n '{ $1 += 1000 * n; print }'\n"
            "  exit ;;\nesac\n",
        )
    if case.change is not None and case.when == "after-first-fetch":
        guard = f'[ -f "{attempt}/log.tail" ]'
        _hook(hook, tmp_path / "changed", guard, steps[case.change], case.times)
        access = ["sh", "-c", f'sh {hook}; exec "$@"', "access"]
    elif case.change is not None:
        _hook(hook, tmp_path / "changed", "true", steps[case.change])
    if case.change is not None and case.when == "mid-read":
        match = f"*jobs/{JOB}/attempts/1/log"
        run = f'"$real" "$@"; rc=$?; sh {hook}; exit $rc'
        _shim(shims, "awk", f'case "$*" in {match}) {run} ;;\nesac\n')
    elif case.change is not None and case.when == "mid-fetch":
        _shim(shims, "uname", f'case "$*" in -n) sh {hook} ;;\nesac\n')
    # The tar of the nth fetch runs the hook tar<n>.sh, when there is one, after
    # the members up to the job's log tail and before the rest.
    if case.change is not None and case.when == "mid-tar":
        shutil.copy(hook, tmp_path / "tar1.sh")
    if case.then is not None:
        _hook(tmp_path / "tar2.sh", tmp_path / "then", "true", steps[case.then])
    if (tmp_path / "tar1.sh").exists() or (tmp_path / "tar2.sh").exists():
        count = tmp_path / "tar.count"
        split = (
            f"n=$(($(cat {count} 2>/dev/null || echo 0) + 1))\necho $n >{count}\n"
            f'if [ "$1" = -cf ] && [ -f "{tmp_path}/tar$n.sh" ]; then\n'
            f'k=$(grep -n "jobs/{JOB}/attempts/1/log.tail$" "$4" | cut -d: -f1)\n'
            'head -n "$k" "$4" >"$4.a"\ntail -n +"$((k + 1))" "$4" >"$4.b"\n'
            f'"$real" -cf "$2" -T "$4.a" && sh "{tmp_path}/tar$n.sh" &&\n'
            '"$real" -rf "$2" -T "$4.b"\nexit\nfi\n'
        )
        _shim(shims, "tar", split)
    if shims.is_dir():
        path = f"{shims}:{path}"
    monkeypatch.setenv("PATH", path)
    site = yaml.safe_load((local / "site.yaml").read_text())
    site["access"] = {"via": "command", "exec": access, "workdir": str(tmp_path)}
    (local / "site.yaml").write_text(yaml.safe_dump(site))
    return local


def _follow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: Case
) -> tuple[list[str] | None, Path]:
    """Seed the campaign of `case`, run follow, and return what it returned and
    the local campaign dir."""
    local = _setup(tmp_path, monkeypatch, case)
    got = follow_module.follow(
        str(local), None, 0, resume=["resume"], as_json=True, clock=FakeClock()
    )
    return got, local


@pytest.mark.parametrize("name", list(CASES))
def test_refresh_before_retry_or_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """Follow fetches again for a job whose fetched log tail is not the cluster's
    current one, for a lost job whose attempt started, and for a tail that names
    a record the cluster holds and the campaign dir lacks, and reaches the report
    with no new attempt once that fetch brings the rest, whether the cluster
    changed after the first fetch or during it. A job that genuinely failed or
    was lost gets the retry at once, and a fetch that changes nothing stops
    follow with the reason and that fetch."""
    case, want, state = CASES[name]
    if case.change == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads every file")
    got, local = _follow(tmp_path, monkeypatch, case)
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    texts = {"ran": lambda d: d["argv"][2], "poll": lambda d: d["next"]["why"]}
    trace = [(d["event"], texts.get(d["event"], lambda d: d["why"])(d)) for d in lines]
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    jobs = [(j.job, j.state, j.attempt) for j in campaign.jobs]
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    report = ["prism", "report", "--campaign", str(local)]
    retry = ["prism", "remote", "submit", "--site", f"{local}/site.yaml", "--plan"]
    retry += [f"{local}/plan.yaml", "--campaign", str(local), "--retry"]
    stop = lines[-1].get("argv")
    assert [(e, w.replace(str(local), "<local>")) for e, w in trace] == want
    assert jobs == [("canary-1", "succeeded", 1), ("read", state, 1)]
    if want[-1][0] != "stop":
        assert (got, stop) == ([*report, "--json"], None)
    elif want[-1][1] in (_FAILED, _LOST):
        bound = ["--max-node-hours", "1.61", "--json"]
        assert (got, stop) == (None, [*retry, state, *bound])
    else:
        assert (got, stop) == (None, fetch)


def test_cancel_skips_incomplete_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SIGKILL ended the plan job after it wrote its ok record, and no fetch has
    brought its log tail. Cancel leaves the lost job in its state, writes no
    cancel marker, and warns with the fetch to run, so follow then fetches and
    reaches the report with the job succeeded."""
    local = _setup(tmp_path, monkeypatch, Case(lost=True))
    assert cli.main(["remote", "cancel", "--campaign", str(local), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    marker = tmp_path / "w" / "jobs" / JOB / "attempts" / "1" / "cancel"
    got = follow_module.follow(
        str(local), None, 0, resume=["resume"], as_json=True, clock=FakeClock()
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    trace = [(d["event"], d["next"]["why"] if "next" in d else "") for d in lines]
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    warning = (
        "read attempt 1 was fetched incomplete, so cancel left it; run prism"
        f" remote fetch --campaign {local}, then prism remote status, and"
        " cancel again if it is still lost"
    )
    assert (doc["cancelled"], doc["warnings"], marker.exists()) == (
        [],
        [warning],
        False,
    )
    assert trace == [("poll", _FIRST), ("ran", ""), ("poll", _REPORT)]
    assert got == ["prism", "report", "--campaign", str(local), "--json"]
    assert [(j.job, j.state) for j in campaign.jobs] == [
        ("canary-1", "succeeded"),
        ("read", "succeeded"),
    ]


@pytest.mark.parametrize("size", [260_096, 260_097], ids=["at-bound", "past-bound"])
def test_report_after_fetch_quarantines_oversized_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """A record at the stream bound reaches the report and counts as one ok
    attempt. A larger record leaves a quarantine note, and the report reads one
    lost attempt and a missing record. Status names the report for both sizes
    once the markers arrive."""
    local = _setup(tmp_path, monkeypatch, Case())
    _scale_fetch_caps(monkeypatch)
    remote = tmp_path / "w"
    record = remote / "records" / f"{RUN_ID}.json"
    record.write_bytes(_pad_record(_record(JOB), size))
    log = remote / "jobs" / JOB / "attempts" / "1" / "log"
    log.write_text("prism: rank 0 setup start\n" + log.read_text())

    campaign = ["--campaign", str(local), "--json"]
    fetch = ["remote", "fetch", *campaign]
    assert cli.main(fetch) == 0
    fetched = json.loads(capsys.readouterr().out)
    cell: dict[str, object] = {
        "campaign": "q1",
        "job": "sleep",
        "target_label": "scratch",
        "cell_label": "sleep scratch",
        "scenario": "selftest.sleep",
        "ranks": 16,
        "planned": 1,
        "attempts": 1,
        "failed": 0,
        "skipped": 0,
        "cancelled": 0,
        "not_started": 0,
        "in_flight": 0,
        "incomplete": 0,
    }
    criteria: list[dict[str, object]] = []
    if size == 260_096:
        assert fetched["quarantined"] == []
        assert cli.main(fetch) == 0
        assert json.loads(capsys.readouterr().out)["quarantined"] == []
        report_exit, verdict = 0, "pass"
        cell |= {"ok": 1, "lost": 0, "state": "complete", "lost_detail": []}
    else:
        assert fetched["quarantined"] == [f"{RUN_ID}.json"]
        report_exit, verdict = 5, "inconclusive"
        lost = "job 475554858914 attempt 1: exit 0, no record: 249"
        cell |= {"ok": 0, "lost": 1, "state": "lost", "lost_detail": [lost]}
        criterion: dict[str, object] = {
            "job": "sleep",
            "cell": {},
            "target": "scratch",
            "baseline_target": None,
            "repeats": 1,
            "phase": None,
            "aggregate": None,
            "observed": None,
            "op": None,
            "value": None,
            "unit": None,
            "verdict": "inconclusive",
            "compare": None,
            "plane": None,
            "open_from_ns": None,
        }
        criteria = [
            {**criterion, "metric": "records", "reason": "missing record"},
            {**criterion, "metric": "survivorship", "reason": f"lost attempt: {lost}"},
        ]

    assert cli.main(["remote", "status", *campaign]) == 0
    status = json.loads(capsys.readouterr().out)
    assert [(job["job"], job["incomplete"]) for job in status["jobs"]] == [
        ("canary-1", None),
        ("read", None),
    ]
    report = ["prism", "report", *campaign]
    assert status["next"]["argv"] == report

    assert cli.main(report[1:]) == report_exit
    result = json.loads(capsys.readouterr().out)
    assert result["verdict"] == verdict
    assert result["survivorship"] == [cell]
    assert result["criteria"] == criteria


@pytest.mark.integration
def test_retry_warns_on_incomplete_evidence(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submitted canary fails, and fetch brings its log tail. Its log then grows
    and turns unreadable, so status names a fetch, and a fetch changes nothing.
    `--retry failed` still sends the canary again, with a warning that names it
    and why, so a log that can never be read does not block the retry."""
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.chdir(tmp_path)
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": str(tmp_path / "scratch")},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "install": {"bin": str(Path(sys.executable).with_name("prism"))},
        "access": {"via": "local", "workdir": str(tmp_path / "w")},
        "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16},
    }
    job = {"scenario": "selftest.sleep", "target": "scratch", "ranks": 1}
    plan = {
        "schema": "prism.plan/v1",
        "name": "loop",
        "intent": "retry",
        "targets": {"scratch": None},
        "jobs": [{**job, "name": "a", "params": {"ops": 2}}],
    }
    Path("site.yaml").write_text(yaml.safe_dump(site))
    Path("plan.yaml").write_text(yaml.safe_dump(plan))
    local = "laptop/campaigns/q1"
    submit = ["remote", "submit", "--site", "site.yaml", "--plan", "plan.yaml"]
    submit += ["--campaign", local, "--max-node-hours", "10"]
    try:
        assert cli.main([*submit, "--json"]) == 0
        (job_file,) = (state / "jobs").iterdir()
        (attempt,) = (tmp_path / "w/campaigns/q1/canary/jobs").glob("*/attempts/1")
        log = attempt / "log"
        log.write_text("prism: rank 0 setup start\n")
        (attempt / "exit_code").write_text("1\n")
        job_file.unlink()
        status = ["remote", "status", "--campaign", local, "--json"]
        fetch = ["remote", "fetch", "--campaign", local, "--json"]
        assert cli.main(status) == 0
        assert cli.main(fetch) == 0
        capsys.readouterr()
        with log.open("a") as f:
            f.write("prism: needs Python\n")
        log.chmod(0)
        assert cli.main(status) == 0
        why = json.loads(capsys.readouterr().out)["next"]["why"]
        assert cli.main(fetch) == 0
        capsys.readouterr()
        assert cli.main(status) == 0
        again = json.loads(capsys.readouterr().out)["next"]["why"]
        assert cli.main([*submit, "--retry", "failed", "--json"]) == 0
        warnings = json.loads(capsys.readouterr().out)["warnings"]
    finally:
        for entry in (state / "jobs").glob("*"):
            entry.unlink()  # so the retried job, still pending, never runs
        (state / "hold").unlink()
    campaign = Campaign.model_validate_json(Path(local, "campaign.json").read_text())
    want = (
        "canary fetched incomplete, so fetch again before any retry or report:"
        " canary-1 attempt 1, whose log.tail here is missing or not the one the log"
        " on the cluster gives now, or whose last read failed"
    )
    assert (why, again) == (want, want)
    warning = (
        "canary-1 attempt 1, whose log.tail here is missing or not the one the log"
        " on the cluster gives now, or whose last read failed, was retried though"
        " a fetch may still show that it measured"
    )
    assert warnings == [warning]
    assert (state / "sbatch.count").read_text() == "x\nx\n"
    assert [(j.job, j.attempt) for j in campaign.jobs] == [("canary-1", 2), ("a", 0)]


def _trace(local: Path, capsys: pytest.CaptureFixture[str]) -> list[tuple[str, str]]:
    """Follow the campaign in `local` and return each event with its reason."""
    follow_module.follow(
        str(local), None, 0, resume=["resume"], as_json=True, clock=FakeClock()
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    texts = {"ran": lambda d: d["argv"][2], "poll": lambda d: d["next"]["why"]}
    return [
        (
            d["event"],
            texts.get(d["event"], lambda d: d["why"])(d).replace(str(local), "<local>"),
        )
        for d in lines
    ]


def test_moved_log_keeps_a_tail_its_read_missed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The job exits 3, the first fetch reads a short tail, and then the line that
    names its record lands in the log and the log turns unreadable, so a fetch's
    read of it fails and follow stops. A move of the log out of the attempt dir
    does not make that tail current, so follow stops again with no retry advice.
    Removing the cluster's log.tail as well gives up on the log, and the job gets
    the retry advice of a failed job at once."""
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    case = Case(code=3, named=False, change="unreadable")
    local = _setup(tmp_path, monkeypatch, case)
    attempt = tmp_path / "w" / "jobs" / JOB / "attempts" / "1"
    stop = ("stop", _NOTHING + _STALE)
    assert _trace(local, capsys) == [*_UNCOUNTED, ("poll", _STALE), stop]
    (attempt / "log").rename(tmp_path / "moved.log")
    moved = [("poll", _STALE), ("ran", "fetch"), ("poll", _STALE), stop]
    assert _trace(local, capsys) == moved
    (attempt / "log.tail").unlink()
    assert _trace(local, capsys) == [("poll", _FAILED), ("stop", _FAILED)]


_DEFERRED = (
    "1 file that the cluster holds did not fit in the last fetch, so fetch"
    " again before the report"
)


@pytest.mark.parametrize(
    ("on_cluster", "want"),
    [
        (
            2,
            [
                ("poll", _FIRST),
                ("ran", "fetch"),
                ("poll", _DEFERRED),
                ("ran", "fetch"),
                ("poll", _REPORT),
            ],
        ),
        (1, _HEALTHY),
    ],
    ids=["second-deferred", "second-gone-from-cluster"],
)
def test_report_waits_for_deferred_side_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    on_cluster: int,
    want: list[tuple[str, str]],
) -> None:
    """The job's record lists two raw side files of 100 bytes, and a fetch has room
    for one, with its 2 KiB of tar headers. When the cluster holds both, follow
    fetches again before it names the report, which reads raw side files. A side
    file gone from the cluster, which no fetch brings, does not hold back the
    report."""
    local = _setup(tmp_path, monkeypatch, Case())
    records = tmp_path / "w" / "records"
    files = {
        f"{RUN_ID}-selftest/r{i}-sleep.json": bytes([48 + i]) * 100 for i in (0, 1)
    }
    side = [
        SideFile(path=p, kind="raw", sha256=hashlib.sha256(b).hexdigest())
        for p, b in files.items()
    ]
    record = make_record(PHASE, scenario="selftest.sleep", job_id=JOB, run_id=RUN_ID)
    (records / f"{RUN_ID}.json").write_text(
        record.model_copy(update={"side_files": side}).model_dump_json()
    )
    (records / f"{RUN_ID}-selftest").mkdir()
    for path, body in list(files.items())[:on_cluster]:
        (records / path).write_bytes(body)
    monkeypatch.setattr(fetch_module, "SIDE_CAP", 2048 + 100)
    assert _trace(local, capsys) == want
    fetched = sorted(
        p.name for p in (local / "records" / f"{RUN_ID}-selftest").iterdir()
    )
    assert fetched == ["r0-sleep.json", "r1-sleep.json"][:on_cluster]
