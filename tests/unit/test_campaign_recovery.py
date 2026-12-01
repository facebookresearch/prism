# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Campaign recovery keeps identity and complete state (docs/remote.md#campaigns,
docs/remote.md#fetch): a first submit acts only on the owner file it holds and
read, whatever the order of competing claims, a loser stages and queues nothing,
and a refused submit removes only its own claim; fetch publishes only whole log
tails, warns for a log or dir it cannot read, and writes a tail again once its
log changed size, and status and campaigns end with `io_error` on a marker or dir
they cannot read, so each fault ends, at the next command, in the state a run
without it reaches."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import pytest
import test_remote_campaign as remote_campaign
import test_remote_ownership as ownership
from test_remote_campaign import DIR, _seed_remote
from test_remote_fetch import CANARY, JOB, _seed
from test_remote_ownership import (
    OTHER_NONCE,
    OTHER_SOURCE,
    A,
    Env,
    _commands,
    _identity,
    _local,
)

from prism_bench import cli
from prism_bench.clock import FakeClock
from prism_bench.remote import campaign as campaign_module
from prism_bench.remote import exec as remote_exec
from prism_bench.remote import follow as follow_module
from prism_bench.remote.campaign import (
    Campaign,
    CampaignDeploy,
    CampaignJob,
    NextAction,
    State,
    write_campaign,
)

cluster = ownership.cluster
fake = remote_campaign.fake
HOST = os.uname().nodename
BUNDLE = "abcdef012345"
OTHER = f"{OTHER_NONCE} {'0' * 64} {OTHER_SOURCE} -\n"
THIRD = f"{'1' * 16} {'0' * 64} {OTHER_SOURCE} -\n"
Holder = Literal[
    "live-here",
    "elsewhere",
    "gone-here",
    "elsewhere-next",
    "gone-here-next",
    "own-name-next",
]
Counted = Literal[
    "releasing-third",
    "released-third",
    "started",
    "unlistable",
    "unenterable-canary",
    "taken",
]


@dataclass(frozen=True)
class Schedule:
    """What a first submit's claim of the owner file meets. `found` is the claim
    there at the first link: another campaign's, or this campaign's own on another
    source and bundle, or none. `holder` names the step holding that claim through a
    second name of the owner file, `own-name-next` one that had this submit's host
    and pid and died mid-takeover, leaving the `.next` and `.new` names of this
    submit's own temp file before the submit's claim starts. `released` removes the
    found claim right after the first link fails. `third` links a third campaign's
    claim right after that link, before the submit reads the owner file, or after
    that read, at the next link. `counted` plays what another step does while the
    submit counts the holders of the owner file it read: the holder releases the
    name and a third campaign claims it, while the holder still ends or after it
    ended, the holder starts a job and ends, the holder starts a job in a jobs dir
    this login node cannot list, or starts the canary job under a canary/ it cannot
    enter, or a second submit of this campaign links to the owner file to take it
    over. `replaced` swaps the owner file for a third campaign's claim, as by hand,
    before the scheduler refuses the canary's `--test-only` submit."""

    found: Literal["other", "mine"] | None
    holder: Holder | None = None
    released: bool = False
    third: Literal["before-read", "after-read"] | None = None
    counted: Counted | None = None
    replaced: bool = False


_CONFLICT = (
    2,
    "context_conflict",
    (
        "--campaign: <tmp>/w/campaigns/q1 holds another campaign of this name, "
        "which another campaign dir created. A campaign dir keeps the name of its "
        "first submit, so submit from a new campaign dir with another name"
    ),
)
_BUNDLE = (
    2,
    "context_conflict",
    (
        "--campaign: <tmp>/w/campaigns/q1 runs this campaign on bundle "
        f"{BUNDLE}, which a submit of this campaign started after this one "
        "polled; submit again, which adopts that bundle"
    ),
)
_REFUSED = (2, "validation", "launch: sbatch: error: Batch job submission failed")


def _held(name: str) -> tuple[int, str, str]:
    path = f"<tmp>/w/campaigns/q1/{name}"
    return (
        2,
        "context_conflict",
        (
            f"--campaign: {path} holds the claim of <tmp>/w/campaigns/q1 for a "
            "submit of this campaign that has not started a job; let that submit "
            f"end and submit again, or, once no submit of this name runs, remove "
            f"{path}"
        ),
    )


ELSEWHERE = "owner.login9.example.1.tmp"
TAKER = "owner.login9.example.7.tmp"
_STAGED = [
    "campaign.json",
    "canary",
    "canary.yaml",
    "jobs",
    "manifest.json",
    "owner",
    "plan.yaml",
    "site.yaml",
]
CLAIMS: dict[str, tuple[Schedule, dict[str, Any]]] = {
    "other-kept": (
        Schedule("other"),
        {"submit": _CONFLICT, "owner": OTHER, "left": ["owner"], "sbatch": 0},
    ),
    "other-released-third-before-read": (
        Schedule("other", released=True, third="before-read"),
        {
            "submit": _CONFLICT,
            "owner": THIRD,
            "left": ["owner", "owner.third.9.tmp"],
            "sbatch": 0,
        },
    ),
    "other-released-third-after-read": (
        Schedule("other", released=True, third="after-read"),
        {
            "submit": _CONFLICT,
            "owner": THIRD,
            "left": ["owner", "owner.third.9.tmp"],
            "sbatch": 0,
        },
    ),
    "other-released": (
        Schedule("other", released=True),
        {"submit": (0, None, None), "owner": "mine", "left": _STAGED, "sbatch": 1},
    ),
    "mine-held-here": (
        Schedule("mine", holder="live-here"),
        {
            "submit": _held("owner.<host>.<pid>.tmp"),
            "owner": "found",
            "left": ["owner", "owner.<host>.<pid>.tmp"],
            "sbatch": 0,
        },
    ),
    "mine-held-elsewhere": (
        Schedule("mine", holder="elsewhere"),
        {
            "submit": _held(ELSEWHERE),
            "owner": "found",
            "left": ["owner", ELSEWHERE],
            "sbatch": 0,
        },
    ),
    "mine-holder-gone": (
        Schedule("mine", holder="gone-here"),
        {"submit": (0, None, None), "owner": "mine", "left": _STAGED, "sbatch": 1},
    ),
    "mine-held-elsewhere-mid-replace": (
        Schedule("mine", holder="elsewhere-next"),
        {
            "submit": _held(f"{ELSEWHERE}.next"),
            "owner": "found",
            "left": ["owner", f"{ELSEWHERE}.next"],
            "sbatch": 0,
        },
    ),
    "mine-holder-gone-mid-replace": (
        Schedule("mine", holder="gone-here-next"),
        {"submit": (0, None, None), "owner": "mine", "left": _STAGED, "sbatch": 1},
    ),
    "mine-own-name-gone-mid-replace": (
        Schedule("mine", holder="own-name-next"),
        {"submit": (0, None, None), "owner": "mine", "left": _STAGED, "sbatch": 1},
    ),
    "mine-unheld": (
        Schedule("mine"),
        {"submit": (0, None, None), "owner": "mine", "left": _STAGED, "sbatch": 1},
    ),
    "mine-held-releasing-third-at-count": (
        Schedule("mine", holder="elsewhere", counted="releasing-third"),
        {
            "submit": _CONFLICT,
            "owner": THIRD,
            "left": ["owner", ELSEWHERE, "owner.third.9.tmp"],
            "sbatch": 0,
        },
    ),
    "mine-held-released-third-at-count": (
        Schedule("mine", holder="elsewhere", counted="released-third"),
        {
            "submit": _CONFLICT,
            "owner": THIRD,
            "left": ["owner", "owner.third.9.tmp"],
            "sbatch": 0,
        },
    ),
    "mine-held-started-at-count": (
        Schedule("mine", holder="elsewhere", counted="started"),
        {"submit": _BUNDLE, "owner": "found", "left": ["jobs", "owner"], "sbatch": 0},
    ),
    "mine-unheld-unlistable-jobs-at-count": (
        Schedule("mine", counted="unlistable"),
        {"submit": _BUNDLE, "owner": "found", "left": ["jobs", "owner"], "sbatch": 0},
    ),
    "mine-unheld-unenterable-canary-at-count": (
        Schedule("mine", counted="unenterable-canary"),
        {
            "submit": _BUNDLE,
            "owner": "found",
            "left": ["canary", "owner"],
            "sbatch": 0,
        },
    ),
    "mine-unheld-taken-at-count": (
        Schedule("mine", counted="taken"),
        {
            "submit": _held(TAKER),
            "owner": "found",
            "left": ["owner", TAKER],
            "sbatch": 0,
        },
    ),
    "first-replaced-then-refused": (
        Schedule(None, replaced=True),
        {
            "submit": _REFUSED,
            "owner": THIRD,
            "left": [*_STAGED[1:5], "owner", "owner.third.9.tmp", *_STAGED[6:]],
            "sbatch": 0,
        },
    ),
}


def _holder_name(holder: Holder) -> tuple[str, str]:
    """The holder's temp file name, and the same name as the case reads it. A
    `-next` holder holds the owner file by the `.next` name that a step killed
    between its two renames of a takeover leaves."""
    end = ".next" if holder.endswith("-next") else ""
    if holder.startswith("elsewhere"):
        return ELSEWHERE + end, ELSEWHERE + end
    pid = os.getpid()
    if holder.startswith("gone-here"):
        gone = subprocess.Popen(["true"])
        gone.wait()
        pid = gone.pid
    return f"owner.{HOST}.{pid}.tmp{end}", f"owner.<host>.<pid>.tmp{end}"


def _shims(tmp_path: Path, schedule: Schedule) -> dict[str, str]:
    """Put an `ln`, a `find`, an `sbatch`, and an `rm` first on PATH that play
    `schedule` around the submit's links of the owner file, its counts of links,
    the canary's `--test-only` submit, and, for an `own-name-next` holder, the
    claim's first removal of its temp file, just before which the `rm` leaves
    the `.next` and `.new` names of that file, and return the names the case
    reads back in place of the holder's temp file."""
    real, mark = shutil.which("ln"), tmp_path / "linked"
    shim = tmp_path / "shim"
    shim.mkdir()
    third = (
        f'printf %s "{THIRD}" >"${{d:?}}/owner.third.9.tmp"; '
        f'{real} "$d/owner.third.9.tmp" "$d/owner"'
    )
    names: dict[str, str] = {}
    if schedule.found is not None:
        found = {
            "other": f'printf %s "{OTHER}" >"$2"',
            "mine": f'read -r n p s b <"$1"; echo "$n $p {OTHER_SOURCE} {BUNDLE}" >"$2"',
        }[schedule.found]
        held = ""
        if schedule.holder == "own-name-next":
            rm = shutil.which("rm")
            held = (
                f'[ ! -e "$1.next" ] || {{ {rm} -f "$1.next"; {real} "$2" "$1.next"; }}'
            )
            (shim / "rm").write_text(
                "#!/bin/sh\n"
                "for a; do case $a in */owner.*.tmp)\n"
                f'  if [ ! -e "{mark}.left" ]; then : >"{mark}.left"; : >"$a.next"; : >"$a.new"; fi ;;\n'
                "esac; done\n"
                f'exec {rm} "$@"\n'
            )
        elif schedule.holder is not None:
            name, shown = _holder_name(schedule.holder)
            names[name] = shown
            held = f'{real} "$2" "$d/{name}"'
        first_after = ('rm -f "$2"' if schedule.released else ":") + (
            f"; {third}" if schedule.third == "before-read" else ""
        )
        second_before = third if schedule.third == "after-read" else ":"
        (shim / "ln").write_text(
            "#!/bin/sh\n"
            f'case $2 in */owner) d=${{2%/owner}} ;; *) exec {real} "$@" ;; esac\n'
            f'if [ ! -e "{mark}.1" ]; then\n'
            f'  : >"{mark}.1"; {found}; {held}\n'
            f'  {real} "$@"; rc=$?; {first_after}; exit $rc\n'
            "fi\n"
            f'if [ ! -e "{mark}.2" ]; then : >"{mark}.2"; {second_before}; fi\n'
            f'exec {real} "$@"\n'
        )
    if schedule.counted is not None:
        # The first count of links follows the failed first link, and the second
        # counts the holders of the owner file the submit read.
        act = {
            "releasing-third": f'rm -f "${{d:?}}/owner"; {third}',
            "released-third": f'rm -f "${{d:?}}/owner" "$d/{ELSEWHERE}"; {third}',
            "started": (
                f'mkdir -p "${{d:?}}/jobs/{"a" * 12}/attempts/1"; '
                f'rm -f "$d/{ELSEWHERE}"'
            ),
            "unlistable": (
                f'mkdir -p "${{d:?}}/jobs/{"a" * 12}/attempts/1"; chmod 300 "$d/jobs"'
            ),
            "unenterable-canary": (
                f'mkdir -p "${{d:?}}/canary/jobs/{"a" * 12}/attempts/1"; '
                'chmod 600 "$d/canary"'
            ),
            "taken": f'{real} "${{d:?}}/owner" "$d/{TAKER}"',
        }[schedule.counted]
        (shim / "find").write_text(
            "#!/bin/sh\n"
            'case "$*" in *" -links "*)\n'
            f'  if [ -e "{mark}.count" ] && [ ! -e "{mark}.counted" ]; then\n'
            f'    : >"{mark}.counted"; d=$(dirname "$1"); {act}\n'
            "  fi\n"
            f'  : >"{mark}.count" ;;\n'
            "esac\n"
            f'exec {shutil.which("find")} "$@"\n'
        )
    if schedule.replaced:
        (shim / "sbatch").write_text(
            "#!/bin/sh\n"
            'case "$*" in *--test-only*)\n'
            f'  d={tmp_path / "w" / "campaigns" / "q1"}; rm -f "${{d:?}}/owner"\n'
            f"  {third}\n"
            '  echo "sbatch: error: Batch job submission failed" >&2; exit 1 ;;\n'
            "esac\n"
            f'exec {shutil.which("sbatch")} "$@"\n'
        )
    for tool in shim.iterdir():
        tool.chmod(0o755)
    return names


@ownership._SLOW
@pytest.mark.parametrize("case", list(CLAIMS))
def test_claim_schedules(
    cluster: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A first submit acts only on the owner file it holds and read: another
    campaign's claim, whether it was there at the first link or arrived after a
    release, before or after the submit read the owner file or while it counted the
    holders, keeps the name, and the submit exits 2 with nothing staged and nothing
    queued. This campaign's own claim that a live step holds, on this host or
    another, also by the `.next` name of a takeover, or that a second submit links
    to meanwhile, is left as it is, and so is one whose holder started a job on
    another bundle, also in a jobs dir this login node cannot list or under a
    canary/ it cannot enter. One whose step is gone, also when that step left the
    `.next` name, also under this submit's own temp file name, or that no step
    holds, takes this submit's source and bundle, and the submit queues the canary.
    A refused first submit removes no claim that replaced its own."""
    (tmp_path / "release").touch()
    schedule, want = CLAIMS[case]
    names = _shims(tmp_path, schedule)
    monkeypatch.setenv("PATH", f"{tmp_path / 'shim'}:{os.environ['PATH']}")
    env = Env(tmp_path, cluster, capsys, monkeypatch)
    remote = tmp_path / "w" / "campaigns" / "q1"
    code, kind, msg = env.run(*_commands(A, "planA.yaml")["submit"])
    for sub in ("jobs", "canary"):
        if (remote / sub).is_dir():
            (remote / sub).chmod(0o755)
    for name, shown in names.items():
        msg = msg and msg.replace(name, shown)
    owner = (remote / "owner").read_text()
    mine = _identity(_local(A)) if Path(A, "campaign.json").exists() else None
    found = f"{owner.split()[0]} {owner.split()[1]} {OTHER_SOURCE} {BUNDLE}\n"
    named = {mine: "mine", found: "found"}
    left = sorted(names.get(p.name, p.name) for p in remote.iterdir())
    assert {
        "submit": (code, kind, msg),
        "owner": named.get(owner, owner),
        "left": left,
        "sbatch": env.sbatches(),
    } == want


RUN_ID = "selftest.sleep-20260101T000000Z-00000000"
Fault = Literal["read", "partial", "mode", "dir"]
Grows = Literal["later", "same-second", "behind", "during-read"]
# The seconds the log's mtime is ahead of the tail's once it grew, both whole
# seconds, as a filesystem of 1 s timestamps or a node whose clock is behind
# stores them.
_AHEAD = {"later": 1, "same-second": 0, "behind": -1}


@dataclass(frozen=True)
class TailCase:
    """A fetch of a job that exited 3 after it wrote its `ok` record, so the record
    its log tail names makes it `succeeded`. `fault` fails the first read of the
    log, `partial` after printing one line, `mode` makes the log unreadable for
    the first fetch, and `dir` the attempt dir unsearchable. `stale` starts from
    the empty `log.tail` an earlier PRISM left on both sides after a failed read.
    `grows` starts from a log that lacks the record line, as a fetch may read it
    before the job's last write reached the cluster's filesystem, which gains
    that line after the first fetch, with its mtime ahead of, equal to, or behind
    the tail's, or while the first fetch reads it."""

    fault: Fault | None = None
    stale: bool = False
    grows: Grows | None = None


def _read_shim(tmp_path: Path, fault: Literal["read", "partial"]) -> None:
    """Make the first `awk` that reads the job's log fail as on EIO, after it
    printed one line for `partial`."""
    real = shutil.which("awk")
    shim = tmp_path / "shim"
    shim.mkdir()
    out = "echo 1" if fault == "partial" else ":"
    (shim / "awk").write_text(
        "#!/bin/sh\n"
        f'case "$*" in *"jobs/{JOB}/attempts/1/log")\n'
        f'  if mkdir "{tmp_path}/faulted" 2>/dev/null; then {out}; '
        'echo "awk: read error (Input/output error)" >&2; exit 2; fi ;;\n'
        "esac\n"
        f'exec {real} "$@"\n'
    )
    (shim / "awk").chmod(0o755)


def _append_shim(tmp_path: Path, log: Path, line: str) -> None:
    """Make the first `awk` that reads `log` append `line` to it after it read
    the log and before it prints what it read, so the tail fetch writes is newer
    than the log, or in the same clock tick."""
    real = shutil.which("awk")
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "awk").write_text(
        "#!/bin/sh\n"
        f'case "$*" in *"jobs/{JOB}/attempts/1/log")\n'
        f'  if mkdir "{tmp_path}/appended" 2>/dev/null; then\n'
        f'    out=$({real} "$@") && printf "%s\\n" "{line}" >>"{log}" &&\n'
        '    printf "%s\\n" "$out"; exit\n'
        "  fi ;;\n"
        "esac\n"
        f'exec {real} "$@"\n'
    )
    (shim / "awk").chmod(0o755)


def _fetched(
    local: Path,
    remote: Path,
    capsys: pytest.CaptureFixture[str],
    fault: Fault | None = None,
) -> Any:
    """Fetch, undo the `mode` or `dir` fault the fetch ran with, and return the
    exit code, the job's state and log tail, the log tail each side holds,
    `whole` for the tail a healthy fetch writes, and the warnings, with
    `<remote>` for the remote dir."""
    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    attempt = remote / "jobs" / JOB / "attempts" / "1"
    if fault == "dir":
        attempt.chmod(0o755)
    elif fault == "mode":
        (attempt / "log").chmod(0o644)
    doc = json.loads(capsys.readouterr().out.replace(str(remote), "<remote>"))
    whole = f"ranks_started 0\n<remote>/records/{RUN_ID}.json\n" + "".join(
        f"{i}\n" for i in range(50, 250)
    )
    tail = Path("jobs") / JOB / "attempts" / "1" / "log.tail"
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    job = next(j for j in campaign.jobs if j.job_id == JOB)
    sides = [
        "whole" if t == whole else t
        for t in (
            (d / tail).read_text().replace(str(remote), "<remote>")
            if (d / tail).exists()
            else None
            for d in (local, remote)
        )
    ]
    warnings = doc.get("warnings")
    return code, job.state, job.log_tail == str(local / tail), *sides, warnings


_HEALTHY = (0, "succeeded", True, "whole", "whole", None)
_UNREAD = (
    0,
    "failed",
    False,
    None,
    None,
    [
        (
            f"cannot read <remote>/jobs/{JOB}/attempts/1/log into its log.tail, so"
            " the attempt reads as not fetched; the next fetch reads the log again"
        )
    ],
)
_LINES = "".join(f"{i}\n" for i in range(50, 250))
_PARTIAL = f"ranks_started 0\n{_LINES}"
_SHORT = (0, "failed", True, _PARTIAL, _PARTIAL, None)
_RECORD = f"<remote>/records/{RUN_ID}.json\n"
_APPENDED = "ranks_started 0\n" + _RECORD
_APPENDED += "".join(f"{i}\n" for i in range(51, 250)) + _RECORD
TAILS: dict[str, tuple[TailCase, list[Any]]] = {
    "healthy": (TailCase(), [_HEALTHY, _HEALTHY]),
    "read-fails-once": (TailCase(fault="read"), [_UNREAD, _HEALTHY]),
    "read-fails-after-a-line-once": (TailCase(fault="partial"), [_UNREAD, _HEALTHY]),
    "log-unreadable-once": (TailCase(fault="mode"), [_UNREAD, _HEALTHY]),
    "attempt-dir-unsearchable-once": (
        TailCase(fault="dir"),
        [
            (
                *_UNREAD[:5],
                [
                    (
                        f"cannot read <remote>/jobs/{JOB}/attempts/1; the next"
                        " fetch reads it again"
                    )
                ],
            ),
            _HEALTHY,
        ],
    ),
    "stale-empty-tails": (TailCase(stale=True), [_HEALTHY, _HEALTHY]),
    "log-grows-later": (TailCase(grows="later"), [_SHORT, _HEALTHY, _HEALTHY]),
    "log-grows-same-second": (
        TailCase(grows="same-second"),
        [_SHORT, _HEALTHY, _HEALTHY],
    ),
    "log-grows-clock-behind": (
        TailCase(grows="behind"),
        [_SHORT, _HEALTHY, _HEALTHY],
    ),
    "log-grows-during-read": (
        TailCase(grows="during-read"),
        [
            _SHORT,
            (0, "succeeded", True, _APPENDED, _APPENDED, None),
            (0, "succeeded", True, _APPENDED, _APPENDED, None),
        ],
    ),
}


@pytest.mark.parametrize("case", list(TAILS))
def test_tail_fault_recovers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A fetch whose read of a job's log or attempt dir fails publishes no log
    tail on either side, leaves the job `failed` without `log_tail`, so status names fetch again,
    warns, and exits 0, and the next fetch reaches the healthy fetch's `succeeded`
    job and whole tail. An empty tail an earlier PRISM left is written again, and
    so is a tail of a log that grew after or while the fetch read it, whatever its
    mtime, and once written the tail stays."""
    tail_case, want = TAILS[case]
    if tail_case.fault in ("mode", "dir") and os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    local, remote = _seed(tmp_path)
    (remote / "records" / f"{JOB}.json").rename(remote / "records" / f"{RUN_ID}.json")
    log = remote / "jobs" / JOB / "attempts" / "1" / "log"
    body = "".join(f"{i}\n" for i in range(250))
    record = f"{remote}/records/{RUN_ID}.json"
    log.write_text(body if tail_case.grows else f"{record}\n{body}")
    if tail_case.stale:
        for side in (local, remote):
            (side / log.parent.relative_to(remote)).mkdir(parents=True, exist_ok=True)
            (side / log.parent.relative_to(remote) / "log.tail").write_text("")
    if tail_case.fault == "mode":
        log.chmod(0)
    elif tail_case.fault == "dir":
        log.parent.chmod(0o600)
    elif tail_case.fault is not None:
        _read_shim(tmp_path, tail_case.fault)
    if tail_case.grows == "during-read":
        _append_shim(tmp_path, log, record)
    monkeypatch.setenv("PATH", f"{tmp_path / 'shim'}:{os.environ['PATH']}")
    got = [_fetched(local, remote, capsys, tail_case.fault)]
    if tail_case.grows in _AHEAD:
        log.write_text(f"{record}\n{body}")
        tail = log.with_name("log.tail")
        second = tail.stat().st_mtime_ns // 10**9 * 10**9
        os.utime(tail, ns=(second, second))
        ahead = second + _AHEAD[tail_case.grows] * 10**9
        os.utime(log, ns=(ahead, ahead))
    got += [_fetched(local, remote, capsys) for _ in want[1:]]
    assert got == want


def test_tail_unreadable_beside_old_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A log that grew after the first fetch wrote a short tail, and then cannot
    be read, keeps that older tail on both sides, without its count line, since
    the log may have gained rank start lines since, and the job `failed` with its
    `log_tail`, and the warning says so. Once the log reads again, the next
    fetch writes the whole tail and the job is `succeeded`."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    local, remote = _seed(tmp_path)
    (remote / "records" / f"{JOB}.json").rename(remote / "records" / f"{RUN_ID}.json")
    log = remote / "jobs" / JOB / "attempts" / "1" / "log"
    body = "".join(f"{i}\n" for i in range(250))
    log.write_text(body)
    got = [_fetched(local, remote, capsys)]
    log.write_text(f"{remote}/records/{RUN_ID}.json\n{body}")
    log.chmod(0)
    got += [_fetched(local, remote, capsys, "mode"), _fetched(local, remote, capsys)]
    assert got == [
        _SHORT,
        (
            0,
            "failed",
            True,
            _LINES,
            _LINES,
            [
                (
                    f"cannot read <remote>/jobs/{JOB}/attempts/1/log into its"
                    " log.tail, so the attempt keeps the log.tail an earlier"
                    " fetch wrote, which may lack the log's last lines; the next"
                    " fetch reads the log again"
                )
            ],
        ),
        _HEALTHY,
    ]


@pytest.mark.parametrize(
    "case",
    [
        "log-with-tail",
        "log-without-tail",
        "log-without-markers",
        "log.tail",
        "late-tail",
    ],
)
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "loop"])
def test_fetch_warns_about_lost_tail_stats(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    fault: bool,
) -> None:
    """A lost log or tail stat warns and leaves the next fetch able to retry."""
    local, remote = _seed(tmp_path)
    relative = Path("jobs") / JOB / "attempts" / "1"
    attempt = remote / relative
    log, tail = attempt / "log", attempt / "log.tail"
    stamp = attempt / "log.tail.stamp"
    if case == "log-with-tail":
        old = b"ranks_started 0\nold lines\n"
        tail.write_bytes(old)
        stamp.write_bytes(b"- " + subprocess.check_output(["cksum"], input=old))
    if case == "log-without-markers":
        (attempt / "exit_code").unlink()
    path = tail if case in {"log.tail", "late-tail"} else log
    body = log.read_bytes()
    args = ["remote", "fetch", "--campaign", str(local), "--json"]
    with monkeypatch.context() as patch:
        if fault and case == "late-tail":
            remote_campaign._loop_after(
                patch,
                "fetch.sh",
                '          rm -f "$A/log.tail.$TMP" "$A/log.tail.stamp.$TMP"\n',
                tail,
            )
        elif fault:
            path.unlink(missing_ok=True)
            path.symlink_to(path.name)
        assert cli.main(args) == 0
        doc = json.loads(capsys.readouterr().out)
    warning = {
        "log-with-tail": (
            f"cannot read {log} into its log.tail, so the attempt keeps the log.tail "
            "an earlier fetch wrote, which may lack the log's last lines; "
            "the next fetch reads the log again"
        ),
        "log-without-tail": (
            f"cannot read {log} into its log.tail, so the attempt reads as not "
            "fetched; the next fetch reads the log again"
        ),
        "log-without-markers": f"cannot read {log}; the next fetch reads it again",
        "log.tail": f"cannot read {tail}; the next fetch reads it again",
        "late-tail": f"cannot read {tail}; the next fetch reads it again",
    }[case]
    assert doc.get("warnings") == ([warning] if fault else None)
    local_attempt = local / relative
    assert (local_attempt / "exit_code").is_file() is (
        case != "log-without-markers" and not (fault and path == tail)
    )
    local_tail = local_attempt / "log.tail"
    if fault:
        if case == "log-with-tail":
            assert stamp.read_text().startswith("x ")
            assert local_tail.read_text() == "old lines\n"
        else:
            assert not local_tail.exists()
        path.unlink()
        if path == log:
            log.write_bytes(body)
        assert cli.main(args) == 0
        assert "warnings" not in json.loads(capsys.readouterr().out)
    assert local_tail.read_text().startswith(f"ranks_started 0\n{remote}/records/")


def test_fetch_does_not_probe_absent_logs_and_tails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queued logs and unwritten tails need no ls, and started logs still come back."""
    local, remote = _seed(tmp_path)
    queued = Path("canary") / "jobs" / CANARY / "attempts"
    started = Path("jobs") / JOB / "attempts"
    for attempts in (queued, started):
        (remote / attempts / "1" / "exit_code").unlink()
    (remote / queued / "1" / "log").unlink()
    for n in range(1, 31):
        claim, running = (remote / attempts / str(n) for attempts in (queued, started))
        claim.mkdir(exist_ok=True)
        (claim / "submitting").write_text("login 1 1\n")
        (claim / "handle").write_text(f"{1000 + n}\n")
        running.mkdir(exist_ok=True)
        (running / "started").write_text(f"{2000 + n}\n")
        (running / "log").write_text(f"attempt {n}\n")
    counter = remote_campaign._count_forking_attempt_probes(monkeypatch, tmp_path)
    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    assert code == 0, capsys.readouterr().out
    for n in range(1, 31):
        assert (local / started / str(n) / "log.tail").read_text() == (
            f"ranks_started 0\nattempt {n}\n"
        )
    assert counter.read_text() == ""


def test_recovered_job_leaves_newest_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job that a later fetch turns from `failed` to `succeeded` at the same
    attempt, as when it refreshes a log tail an earlier PRISM cut short, is no
    longer the newest failure that follow prints."""
    local = tmp_path / "q1"
    local.mkdir()

    def job(state: str) -> CampaignJob:
        return CampaignJob.model_validate(
            {"job_id": "a", "job": "a", "role": "plan", "nodes": 1, "state": state}
            | {"attempt": 1, "log_tail": "/t/a"}
        )

    states = [job("failed"), job("succeeded")]
    status_run = NextAction(
        argv=["prism", "remote", "status", "--campaign", "/c/q1", "--json"],
        ask_user=False,
        why="why",
    )
    nexts = [status_run, NextAction(argv=None, ask_user=True, why="decide")]

    def status(*_: Any, **__: Any) -> dict[str, Any]:
        campaign = Campaign(
            schema="prism.campaign/v1",
            name="q1",
            site="/c/q1/site.yaml",
            plan="/c/q1/plan.yaml",
            plan_sha256="ab" * 32,
            remote_dir="/w/campaigns/q1",
            deploy=CampaignDeploy(version="0.1.0", digest=None),
            max_job_minutes=30,
            kill_grace_s=30,
            jobs=[states.pop(0)],
        )
        write_campaign(campaign, local / "campaign.json")
        return {"summary": "s.", "next": nexts.pop(0)}

    monkeypatch.setattr(follow_module, "status", status)
    follow_module.follow(
        str(local), None, 1, resume=["r"], as_json=False, clock=FakeClock()
    )
    hours = "Node-hours: at most 0.51 used, bound 0.51, limit none."
    assert capsys.readouterr().out.splitlines()[:2] == [
        f"[0:00:00] s. {hours} Newest failure: a attempt 1, log tail /t/a.",
        f"[0:00:00] s. {hours}",
    ]


# What each marker fault makes unreadable, relative to the canary's attempt dir,
# and the mode it sets. Status reads the faults up to the workdir, and campaigns
# all of them.
_MARKER_FAULTS = {
    "exit_code-unreadable": ("exit_code", 0),
    "attempt-dir-unsearchable": (".", 0o600),
    "job-dir-unsearchable": ("../..", 0o600),
    "jobs-dir-unlistable": ("../../..", 0o300),
    "canary-dir-unsearchable": ("../../../..", 0o600),
    "campaign-dir-unsearchable": ("../../../../..", 0o600),
    "workdir-unsearchable": ("../../../../../../..", 0o600),
    "campaigns-dir-unlistable": ("../../../../../..", 0o300),
    "log-unreadable": ("log", 0),
    "records-dir-unsearchable": ("../../../../records", 0o600),
    "record-unreadable": ("../../../../records/r.json", 0),
}
_STATUS_FAULTS = list(_MARKER_FAULTS)[:7]


@pytest.mark.parametrize(
    ("command", "fault"),
    [
        *(("status", f) for f in _STATUS_FAULTS),
        *(("campaigns", f) for f in _MARKER_FAULTS),
    ],
)
def test_marker_read_fault_recovers(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    fault: str,
) -> None:
    """A marker that the login node cannot read, a dir on the way to one that it
    cannot list or enter, canary/, the campaign dir, and the workdir included,
    and for campaigns the campaigns dir, the log that names a failed attempt's
    record, the records dir, and that record, are `io_error` at
    `remote.<command>` naming that path, and status leaves campaign.json as it
    was. Once the path reads again, the same command
    counts the job `failed`, as for its `exit_code` of 3 with a record that is
    not `ok`."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    attempt = _seed_remote(tmp_path, queue=None)
    (attempt / "exit_code").write_text("3\n")
    records = attempt.parents[3] / "records"
    records.mkdir()
    (records / "r.json").write_text('{"status": "failed"}\n')
    (attempt / "log").write_text(f"{records}/r.json\n")
    name, mode = _MARKER_FAULTS[fault]
    target = Path(os.path.normpath(attempt / name))
    restore = target.stat().st_mode
    target.chmod(mode)
    local = tmp_path / DIR / "campaign.json"
    before = local.read_bytes()
    argv = {
        "status": ["remote", "status", "--campaign", DIR, "--json"],
        "campaigns": ["remote", "campaigns", "--site", "site.yaml", "--json"],
    }[command]
    out = capsys.readouterr
    faulted = cli.main(argv), json.loads(out().out), local.read_bytes()
    target.chmod(restore)
    code, doc = cli.main(argv), json.loads(out().out)
    counts = doc["counts"] if command == "status" else doc["campaigns"][0]["counts"]
    error = {
        "kind": "io_error",
        "message": f"the remote step {command} failed",
        "rank": None,
        "details": [{"loc": f"remote.{command}", "msg": f"cannot read {target}"}],
    }
    assert faulted == (4, {"error": error}, before)
    assert (code, counts) == (
        0,
        dict.fromkeys(get_args(State), 0) | {"planned": 2, "failed": 1},
    )


_FETCH_DIRS = [
    "records",
    "canary",
    "canary/records",
    "jobs",
    f"jobs/{JOB}",
    f"jobs/{JOB}/attempts",
]


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.integration) if n == "records" else n
        for n in _FETCH_DIRS
    ],
)
def test_fetch_dir_fault_warns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    """A records dir, canary/, or a dir on the way to a job's newest attempt that
    the login node cannot enter adds a warning that names it, and the fetch
    exits 0. Once the dir reads again, the next fetch warns no more and brings
    each job's record, exit code, and log tail. Its `records` case starts sh children
    and took over 2 s in a floor-check run on CI, so it runs with the integration
    tests."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    local, remote = _seed(tmp_path)
    (remote / name).chmod(0o600)
    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    (remote / name).chmod(0o755)
    doc = json.loads(capsys.readouterr().out.replace(str(remote), "<remote>"))
    second = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    after = json.loads(capsys.readouterr().out)
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    jobs = [(j.job_id, j.state, j.log_tail is not None) for j in campaign.jobs]
    assert (code, doc.get("warnings"), second, after.get("warnings"), jobs) == (
        0,
        [f"cannot read <remote>/{name}; the next fetch reads it again"],
        0,
        None,
        [(CANARY, "succeeded", True), (JOB, "failed", True)],
    )


@pytest.mark.parametrize("case", ["records", "jobs", "listed-record", "listed-marker"])
@pytest.mark.parametrize("fault", [False, True], ids=["healthy", "unread"])
def test_fetch_warns_about_unread_listings_and_members(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    fault: bool,
) -> None:
    """A failed walk or stat of a listed member warns and leaves it for the retry."""
    local, remote = _seed(tmp_path)
    record = Path("records") / f"{JOB}.json"
    marker = Path("jobs") / JOB / "attempts" / "1" / "exit_code"
    path, member = {
        "records": (remote / "records", record),
        "jobs": (remote / "jobs", marker),
        "listed-record": (remote / record, record),
        "listed-marker": (remote / marker, marker),
    }[case]
    body = None
    args = ["remote", "fetch", "--campaign", str(local), "--json"]
    with monkeypatch.context() as patch:
        if fault and path.is_dir():
            remote_campaign._fail_find_in(tmp_path, patch, path)
        elif fault:
            body = path.read_bytes()
            path.unlink()
            path.symlink_to(path.name)
        assert cli.main(args) == 0
        doc = json.loads(capsys.readouterr().out)
    assert doc.get("warnings") == (
        [f"cannot read {path}; the next fetch reads it again"] if fault else None
    )
    assert (local / member).is_file() is not fault
    if fault:
        if body is not None:
            path.unlink()
            path.write_bytes(body)
        assert cli.main(args) == 0
        assert "warnings" not in json.loads(capsys.readouterr().out)
        assert (local / member).is_file()


def test_cancel_unlistable_attempts_dir(
    fake: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An attempts dir that the login node cannot list once cancel's poll read
    it, as after another controller's retry claimed attempt 2 there, ends the
    cancel step with `io_error` at `remote.cancel` naming that dir before it
    writes a marker or cancels a handle, so the newer attempt never runs on
    behind a job that reads as cancelled. Once the dir reads again, cancel marks
    attempt 2, and attempt 1, whose run the queue still lists."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    attempt = _seed_remote(tmp_path, queue="RUNNING")
    real = remote_exec.run_step

    def step(access: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cancel" and not (attempt.parent / "2").exists():
            (attempt.parent / "2").mkdir()
            attempt.parent.chmod(0o300)
        return real(access, name, *args, **kwargs)

    monkeypatch.setattr(campaign_module, "run_step", step)
    argv = ["remote", "cancel", "--campaign", DIR, "--json"]
    code = cli.main(argv)
    attempt.parent.chmod(0o755)
    doc = json.loads(capsys.readouterr().out)
    marked = [(attempt.parent / n / "cancel").exists() for n in ("1", "2")]
    scancel = (fake / "scancel.argv").exists()
    saved = Campaign.model_validate_json((tmp_path / DIR / "campaign.json").read_text())
    error = {
        "kind": "io_error",
        "message": "the remote step cancel failed",
        "rank": None,
        "details": [{"loc": "remote.cancel", "msg": f"cannot read {attempt.parent}"}],
    }
    assert (code, doc, marked, scancel, saved.jobs[0].state) == (
        4,
        {"error": error},
        [False, False],
        False,
        "submitted",
    )
    assert cli.main(argv) == 0
    capsys.readouterr()
    marked = [(attempt.parent / n / "cancel").exists() for n in ("1", "2")]
    assert marked == [True, True]


def test_fetch_campaign_dir_unsearchable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign dir that the login node cannot enter is `io_error` at
    `remote.fetch` naming it, and the campaign dir here stays as it was."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    local, remote = _seed(tmp_path)
    before = (local / "campaign.json").read_bytes()
    remote.chmod(0o600)
    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    remote.chmod(0o755)
    doc = json.loads(capsys.readouterr().out)
    error = {
        "kind": "io_error",
        "message": "the remote step fetch failed",
        "rank": None,
        "details": [{"loc": "remote.fetch", "msg": f"cannot read {remote}"}],
    }
    assert (code, doc, (local / "campaign.json").read_bytes()) == (
        4,
        {"error": error},
        before,
    )
