# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Campaign ownership on one fake-Slurm cluster (docs/remote.md#campaigns): the
first submit of a name claims its remote dir before it stages anything, every
remote command acts only for that owner, from any PRISM source, one process drives
a campaign dir at a time, status adopts and cancel signals only the owner's runs,
a damaged fetch keeps what was already fetched, and each command's stdout meets
the `--json` contract of docs/remote.md#exit-codes."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from support.ranks import HANG_S, HOLD_S

from prism_bench import cli
from prism_bench.errors import UsageError
from prism_bench.remote import campaign as campaign_module
from prism_bench.remote import exec as remote_exec
from prism_bench.remote.campaign import Campaign, controlling, write_campaign
from prism_bench.remote.exec import StepCut
from prism_bench.source import source_digest

ROOT = Path(__file__).resolve().parents[2]
FAKESLURM = ROOT / "tests" / "support" / "fakeslurm"
PRISM = str(Path(sys.executable).with_name("prism"))
CANARY_ID = "e4ffe6018c13"
OTHER_NONCE = "fedcba9876543210"
OTHER_SOURCE = "0123456789ab"
D1, D2 = "111111111111", "222222222222"
A, B, C = "laptopA/campaigns/q1", "laptopB/campaigns/q1", "laptopC/campaigns/q1"
SLEEP = {"scenario": "selftest.sleep", "target": "scratch", "ranks": 1}

# The cases that drive the fake cluster through the remote scripts run in the
# integration step, which keeps the unit step inside its 240 s budget.
_SLOW = pytest.mark.integration


def _plan(intent: str, ops: int) -> dict[str, Any]:
    return {
        "schema": "prism.plan/v1",
        "name": "loop",
        "intent": intent,
        "targets": {"scratch": None},
        "jobs": [
            {**SLEEP, "name": "a", "params": {"ops": ops}},
            {**SLEEP, "name": "b", "params": {"ops": ops + 1}},
        ],
    }


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run in `tmp_path` with fakeslurm first on PATH and jobs held, a site whose
    install.bin waits at the `plan expand` of a `plan.yaml` until `release` exists, and the plans
    `planA.yaml` and `planB.yaml`. Yield the fake's state dir."""
    state = tmp_path / "fake" / "state"
    state.mkdir(parents=True)
    (state / "hold").touch()
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.chdir(tmp_path)
    bin_ = tmp_path / "bin" / "prism"
    bin_.parent.mkdir()
    bin_.write_text(
        "#!/bin/sh\n"
        'case "$1 $2 $3" in "plan expand "*/plan.yaml)\n'
        f'  : >"{tmp_path}/arrived.$$"; i=0\n'
        f'  while [ ! -e "{tmp_path}/release" ] && [ $i -lt 200 ]; do\n'
        "    sleep 0.1; i=$((i + 1)); done ;;\n"
        "esac\n"
        f'exec {PRISM} "$@"\n'
    )
    bin_.chmod(0o755)
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": str(tmp_path / "scratch")},
        "launch": {"command": "{bin} launch --ranks {ranks} -- {prism}"},
        "install": {"bin": str(bin_)},
        "access": {"via": "local", "workdir": str(tmp_path / "w")},
        "limits": {"max_nodes": 4, "max_job_minutes": 30, "max_node_hours": 16},
    }
    Path("site.yaml").write_text(yaml.safe_dump(site))
    Path("planA.yaml").write_text(yaml.safe_dump(_plan("plan A", 2)))
    Path("planB.yaml").write_text(yaml.safe_dump(_plan("plan B", 7)))
    yield state
    for job in (state / "jobs").glob("*"):
        job.unlink()
    (state / "hold").unlink()


def _race(tmp_path: Path) -> tuple[str, str]:
    """Run the first submits of A with planA and B with planB in two threads, let
    the `plan expand` they reach go once both arrived or one finished, and return
    the winner's and the loser's campaign dirs."""
    out: dict[str, BaseException | None] = {}

    def run(directory: str, plan: str) -> None:
        try:
            campaign_module.submit("site.yaml", plan, directory, 10.0)
            out[directory] = None
        except BaseException as err:  # noqa: BLE001 - reported by the asserts
            out[directory] = err

    threads = [
        threading.Thread(target=run, args=(d, p))
        for d, p in ((A, "planA.yaml"), (B, "planB.yaml"))
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + HANG_S
    while time.monotonic() < deadline and not out and len(_arrived(tmp_path)) < 2:
        time.sleep(0.05)
    (tmp_path / "release").touch()
    for t in threads:
        t.join(HANG_S)
    winners = [d for d, err in out.items() if err is None]
    losers = [d for d, err in out.items() if isinstance(err, UsageError)]
    assert (len(winners), len(losers)) == (1, 1), out
    err = out[losers[0]]
    assert isinstance(err, UsageError)
    assert (err.kind.value, err.details[0]["loc"]) == ("context_conflict", "--campaign")
    return winners[0], losers[0]


def _arrived(tmp_path: Path) -> list[Path]:
    return list(tmp_path.glob("arrived.*"))


def _one_doc(out: str) -> dict[str, Any]:
    """The stdout contract of every command but follow: one JSON document."""
    doc = json.loads(out)
    assert isinstance(doc, dict)
    return doc


def _json_lines(out: str) -> list[dict[str, Any]]:
    """The stdout contract of follow: JSON Lines whose events come first and whose
    last line is the `stop` event, the report, or an error document."""
    lines = [json.loads(line) for line in out.splitlines()]
    assert lines
    assert all("event" in line for line in lines[:-1])
    last = lines[-1]
    assert last.get("event") == "stop" or "error" in last or "schema" in last
    return lines


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = cli.main(["remote", *argv, "--json"])
    return code, capsys.readouterr().out


def _commands(directory: str, plan: str) -> dict[str, list[str]]:
    """Every remote command that acts on the campaign dir `directory`."""
    submit = ["submit", "--site", "site.yaml", "--plan", plan, "--campaign", directory]
    return {
        "submit": [*submit, "--max-node-hours", "10"],
        "retry": [*submit, "--max-node-hours", "10", "--retry", "failed,ambiguous"],
        "status": ["status", "--campaign", directory],
        "reconstruct": ["status", "--site", "site.yaml", "--campaign", directory],
        "fetch": ["fetch", "--campaign", directory],
        "follow": ["follow", "--campaign", directory],
        "cancel": ["cancel", "--campaign", directory],
    }


def _local(directory: str) -> Campaign:
    return Campaign.model_validate_json(Path(directory, "campaign.json").read_text())


def _identity(campaign: Campaign, bundle: str = "-") -> str:
    """The owner line a submit of `campaign` from this PRISM writes."""
    return f"{campaign.nonce} {campaign.plan_sha256} {source_digest()} {bundle}\n"


@_SLOW
def test_ownership_through_every_command(
    cluster: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two first submits of one name from two campaign dirs, raced at the login
    node's `plan expand`: one claims and stages, the other exits 2 at
    `--campaign`, and so does every later command of the loser. A copy of the
    winner's dir driven by another PRISM source tree reads its status with a
    warning that names both sources. The winner's files stay byte-identical and
    the scheduler gets one canary. Status adopts the queued run
    of an attempt whose handle was never written by its nonce tag, not a run of
    another campaign of the name, and no submit sends it again. A fetch whose
    stream is cut keeps what an earlier fetch brought. Cancel sends only the
    active owned run. Every command meets its stdout contract."""
    remote = tmp_path / "w" / "campaigns" / "q1"
    winner, loser = _race(tmp_path)
    plans = {A: "planA.yaml", B: "planB.yaml"}
    won = _local(winner)
    assert len(_arrived(tmp_path)) == 1
    assert (remote / "owner").read_text() == _identity(won)
    assert json.loads((remote / "campaign.json").read_text())["nonce"] == won.nonce
    intent = yaml.safe_load((remote / "plan.yaml").read_text())["intent"]
    assert intent == yaml.safe_load(Path(plans[winner]).read_text())["intent"]
    assert (cluster / "sbatch.count").read_text() == "x\n"
    files = ("owner", "campaign.json", "plan.yaml", "site.yaml", "canary.yaml")
    before = {f: (remote / f).read_bytes() for f in files}

    other = f"{remote} holds another campaign of this name, which another campaign dir created. A campaign dir keeps the name of its first submit, so submit from a new campaign dir with another name"
    for name, argv in _commands(loser, plans[loser]).items():
        code, out = _run(capsys, *argv)
        doc = _json_lines(out)[-1] if name == "follow" else _one_doc(out)
        assert (name, code, doc["error"]["kind"], doc["error"]["details"]) == (
            name,
            2,
            "context_conflict",
            [
                {"loc": "--campaign", "msg": other},
            ],
        )
    shutil.copytree(Path(winner).parent.parent, "laptopX")
    with monkeypatch.context() as patched:
        patched.setattr(campaign_module, "source_digest", lambda: OTHER_SOURCE)
        code, out = _run(capsys, *_commands("laptopX/campaigns/q1", "x")["status"])
    doc = _one_doc(out)
    assert (code, doc["warnings"]) == (
        0,
        [
            f"the jobs of {remote} went out from PRISM source {source_digest()}, and this PRISM's source is {OTHER_SOURCE}; the step went on, because the campaign's nonce and plan own the dir"
        ],
    )
    assert {f: (remote / f).read_bytes() for f in files} == before
    assert (cluster / "sbatch.count").read_text() == "x\n"
    assert not (cluster / "scancel.argv").exists()

    # The laptop died between the scheduler's answer and the handle's rename: no
    # handle marker, no cached handle. Another campaign of the name, under another
    # workdir, has a run tagged with the same job id.
    canary = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "1"
    (canary / "handle").unlink()
    jobs = [
        j.model_copy(update={"handle": None, "state": "ambiguous"})
        if j.role == "canary"
        else j
        for j in won.jobs
    ]
    write_campaign(won.model_copy(update={"jobs": jobs}), Path(winner, "campaign.json"))
    (cluster / "jobs" / "1002").write_text(
        f"PENDING prism:{CANARY_ID}:{OTHER_NONCE} prism-q1\n"
    )
    code, out = _run(capsys, *_commands(winner, plans[winner])["status"])
    doc = _one_doc(out)
    assert (code, doc["jobs"][0]["state"], doc["jobs"][0]["handle"]) == (
        0,
        "submitted",
        "1001",
    )
    code, out = _run(capsys, *_commands(winner, plans[winner])["retry"])
    assert (code, _one_doc(out)["submitted"]) == (0, [])
    assert (cluster / "sbatch.count").read_text() == "x\n"

    # A rebuild into a new dir adopts the owner's identity.
    code, out = _run(capsys, *_commands(C, plans[winner])["reconstruct"])
    assert (code, _one_doc(out)["campaign"]) == (0, "q1")
    assert _local(C).nonce == won.nonce

    # The canary failed and wrote its log; a first fetch brings its markers, and a
    # second whose stream is cut keeps them.
    (canary / "log").write_text("prism: rank 0 setup start\n")
    (canary / "exit_code").write_text("1\n")
    (cluster / "jobs" / "1001").unlink()
    code, out = _run(capsys, *_commands(winner, plans[winner])["fetch"])
    assert (code, _one_doc(out)["fetched"]) == (0, 0)
    local_attempt = Path(winner, "canary", "jobs", CANARY_ID, "attempts", "1")
    kept = {p.name: p.read_bytes() for p in local_attempt.iterdir()}
    assert sorted(kept) == ["exit_code", "log.tail"]
    (canary / "log.tail").write_text("changed\n")
    shutil.rmtree(local_attempt)
    local_attempt.mkdir()
    (local_attempt / "exit_code").write_bytes(kept["exit_code"])
    cut = tmp_path / "cut"
    cut.mkdir()
    real = shutil.which("base64")
    (cut / "base64").write_text(f'#!/bin/sh\n"{real}" "$@" | head -n 3\n')
    (cut / "base64").chmod(0o755)
    path = os.environ["PATH"]
    os.environ["PATH"] = f"{cut}:{path}"
    try:
        code, out = _run(capsys, *_commands(winner, plans[winner])["fetch"])
    finally:
        os.environ["PATH"] = path
    doc = _one_doc(out)
    assert (code, doc["error"]["kind"]) == (4, "io_error")
    assert doc["error"]["details"][0]["msg"].startswith("the stream is not a tar")
    assert "kept the 0 record(s)" in doc["error"]["details"][0]["msg"]
    assert (local_attempt / "exit_code").read_bytes() == kept["exit_code"]

    # Follow fetches, then stops at the failed canary: JSON Lines ending in stop.
    code, out = _run(capsys, *_commands(winner, plans[winner])["follow"])
    events = [line.get("event") for line in _json_lines(out)]
    assert (code, events[-1]) == (0, "stop")

    # Cancel: the finished canary, an active plan job, and a plan job whose cached
    # id the scheduler reused for another campaign's run.
    plan_a, plan_b = (j for j in _local(winner).jobs if j.role == "plan")
    for job, handle in ((plan_a, "1003"), (plan_b, "1004")):
        attempt = remote / "jobs" / job.job_id / "attempts" / "1"
        attempt.mkdir(parents=True)
        (attempt / "handle").write_text(f"{handle}\n")
    (cluster / "jobs" / "1003").write_text(
        f"RUNNING prism:{plan_a.job_id}:{won.nonce} prism-q1\n"
    )
    (cluster / "jobs" / "1004").write_text(
        f"RUNNING prism:{plan_b.job_id}:{OTHER_NONCE} prism-q1\n"
    )
    (cluster / "jobs" / "1500").write_text("PENDING - other\n")
    current = _local(winner)
    jobs = [
        j.model_copy(update={"state": "submitted", "handle": "1001", "attempt": 1})
        if j.role == "canary"
        else j.model_copy(
            update={
                "state": "running",
                "attempt": 1,
                "handle": "1003" if j.job_id == plan_a.job_id else "1004",
            }
        )
        for j in current.jobs
    ]
    write_campaign(
        current.model_copy(update={"jobs": jobs}), Path(winner, "campaign.json")
    )
    code, out = _run(capsys, *_commands(winner, plans[winner])["cancel"])
    doc = _one_doc(out)
    assert code == 0
    assert (cluster / "scancel.argv").read_text().splitlines() == ["1003"]
    assert sorted(j["job_id"] for j in doc["cancelled"]) == sorted(
        [plan_a.job_id, plan_b.job_id]
    )
    assert not (canary / "cancel").exists()
    assert sorted(p.name for p in (cluster / "jobs").iterdir()) == [
        "1002",
        "1004",
        "1500",
    ]


@dataclass(frozen=True)
class OwnerCase:
    """One state of a campaign's remote dir that the ownership check reads, as a
    writer could leave it. `owner` maps the owner line this campaign dir's submit
    wrote to the owner file's text, or is None for no owner file. `copy` is the
    nonce of the uploaded campaign.json: this campaign's, another campaign's,
    none, or no copy. `nonce` is false for a local campaign.json an earlier PRISM
    wrote without one. `started` is false when no job has gone out. `owns` says
    whether the campaign dir may act, `warns` whether it then warns that its jobs
    went out from another PRISM source, `after` is the owner line a submit then
    leaves, and `adopts` the bundle a poll of status or submit pins locally."""

    owner: Callable[[list[str]], str] | None
    owns: bool
    copy: Literal["mine", "other", "none", "absent"] = "mine"
    nonce: bool = True
    started: bool = True
    warns: bool = False
    after: Callable[[list[str]], str] | None = None
    adopts: str | None = None


def _line(*fields: str) -> str:
    return " ".join(fields) + "\n"


OWNER_CASES = {
    "owner": OwnerCase(lambda me: _line(*me), True),
    "another-campaign": OwnerCase(
        lambda me: _line(OTHER_NONCE, me[1], me[2], "-"), False
    ),
    "another-source": OwnerCase(
        lambda me: _line(me[0], me[1], OTHER_SOURCE, "-"),
        True,
        warns=True,
        after=lambda me: _line(me[0], me[1], OTHER_SOURCE, "-"),
    ),
    "another-source-and-bundle": OwnerCase(
        lambda me: _line(me[0], me[1], OTHER_SOURCE, "abcdef012345"),
        True,
        warns=True,
        after=lambda me: _line(me[0], me[1], OTHER_SOURCE, "abcdef012345"),
        adopts="abcdef012345",
    ),
    "another-source-unstarted": OwnerCase(
        lambda me: _line(me[0], me[1], OTHER_SOURCE, "-"),
        True,
        copy="absent",
        started=False,
        after=lambda me: _line(*me),
    ),
    "another-bundle": OwnerCase(
        lambda me: _line(*me[:3], "abcdef012345"), True, adopts="abcdef012345"
    ),
    "another-bundle-unstarted": OwnerCase(
        lambda me: _line(*me[:3], "abcdef012345"),
        True,
        copy="absent",
        started=False,
        after=lambda me: _line(*me),
    ),
    "earlier-prism-same-nonce": OwnerCase(None, True),
    "earlier-prism-other-nonce": OwnerCase(None, False, copy="other"),
    "unclaimed": OwnerCase(None, True, copy="absent"),
    "no-nonce-claimed": OwnerCase(lambda me: _line(*me), False, nonce=False),
    "no-nonce-earlier-dir": OwnerCase(
        None,
        True,
        copy="none",
        nonce=False,
        started=False,
        after=lambda me: _line("-", *me[1:]),
    ),
    "no-nonce-dir-with-nonce": OwnerCase(None, False, nonce=False),
}


def _restore(saved: Path, dirs: list[Path]) -> None:
    """Replace the entries of each of `dirs` with their copies under `saved`,
    except fakeslurm's `hold`, which stays in place so that no held job starts."""
    for d in dirs:
        for entry in d.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            elif entry.name != "hold":
                entry.unlink()
        for entry in (saved / d.name).iterdir():
            if entry.is_dir():
                shutil.copytree(entry, d / entry.name, symlinks=True)
            elif entry.name != "hold":
                shutil.copy2(entry, d / entry.name)


@_SLOW
@pytest.mark.parametrize("case", list(OWNER_CASES))
def test_owner_check_table(
    cluster: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """Every command that reads or changes a campaign's remote dir runs the one
    ownership check of owner.sh first and agrees on each state of that dir: it
    goes on for its own nonce and plan, from any PRISM source, with a warning
    that names both sources once a job went out from another, and adopts the
    owner's bundle once a job has gone out, for a dir an earlier PRISM staged
    with its nonce or, for a campaign without one, with none, and otherwise exits
    2 with `context_conflict` at `--campaign`, one JSON document, and the dir as
    it was. A campaign without a nonce acts on no dir that a campaign with one
    staged or claimed, and claims a dir it stages with `-` for its nonce. Each
    command starts from the same first submit, restored from a copy."""
    (tmp_path / "release").touch()
    assert _run(capsys, *_commands(A, "planA.yaml")["submit"])[0] == 0
    dirs = [tmp_path / "w", tmp_path / "laptopA", cluster]
    saved = tmp_path / "saved"
    for d in dirs:
        shutil.copytree(d, saved / d.name, symlinks=True)
    for command in ("submit", "status", "fetch", "cancel"):
        _restore(saved, dirs)
        _owner_check(cluster, tmp_path, capsys, OWNER_CASES[case], command)


def _owner_check(
    cluster: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    spec: OwnerCase,
    command: str,
) -> None:
    remote = tmp_path / "w" / "campaigns" / "q1"
    me = (remote / "owner").read_text().split()
    local = _local(A)
    if not spec.started:
        shutil.rmtree(remote / "canary" / "jobs")
        for job in (cluster / "jobs").iterdir():
            job.unlink()
        jobs = [
            j.model_copy(update={"state": "planned", "attempt": 0, "handle": None})
            for j in local.jobs
        ]
        local = local.model_copy(update={"jobs": jobs})
    if not spec.nonce:
        local = local.model_copy(update={"nonce": None})
    write_campaign(local, Path(A, "campaign.json"))
    copy = remote / "campaign.json"
    mine = f'"nonce":"{me[0]}"'
    if spec.copy == "absent":
        copy.unlink()
    elif spec.copy != "mine":
        theirs = f'"nonce":"{OTHER_NONCE}"' if spec.copy == "other" else '"nonce":null'
        copy.write_text(copy.read_text().replace(mine, theirs))
    if spec.owner is None:
        (remote / "owner").unlink()
    else:
        (remote / "owner").write_text(spec.owner(me))
    before = {p.name: p.read_bytes() for p in remote.iterdir() if p.is_file()}
    count = (cluster / "sbatch.count").read_text()
    code, out = _run(capsys, *_commands(A, "planA.yaml")[command])
    doc = _one_doc(out)
    if spec.owns:
        assert (code, "error" in doc) == (0, False), (command, doc)
        warning = f"the jobs of {remote} went out from PRISM source {OTHER_SOURCE}, and this PRISM's source is {source_digest()}; the step went on, because the campaign's nonce and plan own the dir"
        assert (warning in doc.get("warnings", [])) == spec.warns, (command, doc)
        if spec.after is not None and command == "submit":
            assert (remote / "owner").read_text() == spec.after(me), command
        if spec.adopts is not None and command in ("submit", "status"):
            assert _local(A).deploy.digest == spec.adopts, command
        return
    assert (code, doc["error"]["kind"], doc["error"]["details"][0]["loc"]) == (
        2,
        "context_conflict",
        "--campaign",
    ), command
    assert {p.name: p.read_bytes() for p in remote.iterdir() if p.is_file()} == before
    assert (cluster / "sbatch.count").read_text() == count, command
    assert not (cluster / "scancel.argv").exists(), command


@_SLOW
@pytest.mark.parametrize("has_nonce", [False, True], ids=["no-nonce", "nonce"])
@pytest.mark.parametrize(
    ("command", "step"),
    [
        ("status", "status"),
        ("submit", "status"),
        ("cancel", "status"),
        ("fetch", "fetch"),
        ("submit", "submit"),
        ("cancel", "cancel"),
    ],
)
def test_owner_campaign_json_grep_unreadable(
    cluster: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    has_nonce: bool,
    command: str,
    step: str,
) -> None:
    """The first submit stages the campaign through the fake cluster and can take
    over 2 s, so this runs with the integration tests."""
    after_poll = command == step and step in {"submit", "cancel"}
    if not after_poll and os.geteuid() == 0:
        pytest.skip("root can read a file at mode 000")
    (tmp_path / "release").touch()
    argv = _commands(A, "planA.yaml")
    assert _run(capsys, *argv["submit"])[0] == 0
    remote = tmp_path / "w" / "campaigns" / "q1"
    copy = remote / "campaign.json"
    local = _local(A)
    if not has_nonce:
        local = local.model_copy(update={"nonce": None})
    if step == "submit":
        shutil.rmtree(remote / "canary" / "jobs" / CANARY_ID / "attempts")
        (cluster / "jobs" / "1001").unlink()
        local = local.model_copy(
            update={
                "jobs": [
                    j.model_copy(
                        update={
                            "state": "planned",
                            "attempt": 0,
                            "handle": None,
                            "claimed": [],
                            "submitted": [],
                        }
                    )
                    if j.role == "canary"
                    else j
                    for j in local.jobs
                ]
            }
        )
    write_campaign(local, Path(A, "campaign.json"))
    if after_poll:
        copy.write_text(local.model_dump_json(by_alias=True) + "\n")
        real = shutil.which("grep")
        assert real is not None
        seen = shlex.quote(str(tmp_path / "seen"))
        stub = tmp_path / "bin" / "grep"
        stub.write_text(
            "#!/bin/sh\n"
            f'if [ "$#" -eq 3 ] && [ "$3" = {shlex.quote(str(copy))} ]; then\n'
            f"  if [ -e {seen} ]; then\n"
            "    printf 'grep: %s: Input/output error\\n' \"$3\" >&2\n"
            "    exit 2\n"
            "  fi\n"
            f"  : >{seen}\n"
            "fi\n"
            f'exec {shlex.quote(real)} "$@"\n'
        )
        stub.chmod(0o755)
        monkeypatch.setenv("PATH", f"{stub.parent}:{os.environ['PATH']}")
    (remote / "owner").unlink()
    before = {p: p.read_bytes() if p.is_file() else None for p in remote.rglob("*")}
    if not after_poll:
        copy.chmod(0)
    try:
        code, out = _run(capsys, *argv[command])
    finally:
        if not after_poll:
            copy.chmod(0o644)
    assert (code, _one_doc(out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": f"the remote step {step} failed",
                "rank": None,
                "details": [{"loc": f"remote.{step}", "msg": f"cannot read {copy}"}],
            }
        },
    )
    assert not (remote / "owner").exists()
    assert (cluster / "sbatch.count").read_text() == "x\n"
    assert not (cluster / "scancel.argv").exists()
    assert {
        p: p.read_bytes() if p.is_file() else None for p in remote.rglob("*")
    } == before


@dataclass(frozen=True)
class Env:
    tmp_path: Path
    state: Path
    capsys: pytest.CaptureFixture[str]
    monkeypatch: pytest.MonkeyPatch

    def run(self, *argv: str) -> tuple[int, str | None, str | None]:
        """Run `prism remote <argv> --json` and return its exit code, and for an
        error its kind and the first detail's `loc` and msg with `tmp_path` read
        as `<tmp>`."""
        code, out = _run(self.capsys, *argv)
        doc = _json_lines(out)[-1] if argv[0] == "follow" else _one_doc(out)
        if "error" not in doc:
            return code, None, None
        detail = doc["error"]["details"][0]
        msg = f"{detail['loc']}: {detail['msg']}".replace(str(self.tmp_path), "<tmp>")
        return code, doc["error"]["kind"], msg

    def sbatches(self) -> int:
        path = self.state / "sbatch.count"
        return len(path.read_text().split()) if path.exists() else 0


def _second_controller(env: Env) -> dict[str, Any]:
    """A follow holds campaign dir A while a second controller drives A. The
    canary has failed, so a follow that got past the lock would fetch and stop
    instead of polling a job in flight."""
    assert env.run(*_commands(A, "planA.yaml")["submit"])[0] == 0
    attempt = env.tmp_path / "w/campaigns/q1/canary/jobs" / CANARY_ID / "attempts/1"
    (attempt / "exit_code").write_text("1\n")
    (env.state / "jobs" / "1001").unlink()
    directory = Path(A).resolve()
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        with controlling(directory):
            held.set()
            done.wait(HOLD_S)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(HANG_S)
    before = Path(A, "campaign.json").read_bytes()
    commands = _commands(A, "planA.yaml")
    seen: dict[str, Any] = {
        name: env.run(*commands[name])
        for name in ("follow", "submit", "retry", "status", "fetch", "cancel")
    }
    seen["unchanged"] = Path(A, "campaign.json").read_bytes() == before
    seen["sbatch"] = env.sbatches()
    seen["scancel"] = (env.state / "scancel.argv").exists()
    done.set()
    thread.join(HANG_S)
    seen["after"] = env.run(*commands["status"])
    return seen


def _cut(env: Env, argv: list[str]) -> tuple[int, str | None, str | None]:
    """Run a submit whose step runs on the login node while none of its payload
    lines reach the laptop, and end it as cut once the step has run, so the
    laptop records each job it sent the step at its new attempt with no
    handle."""
    real = remote_exec.run_step

    def cut(access: Any, step: str, *args: Any, **kwargs: Any) -> Any:
        if step != "submit":
            return real(access, step, *args, **kwargs)
        kwargs.pop("on_line", None)
        real(access, step, *args, **kwargs)
        raise StepCut(step)

    with env.monkeypatch.context() as dropped:
        dropped.setattr(campaign_module, "run_step", cut)
        return env.run(*argv)


def _cancel_after(env: Env, cut: list[str]) -> dict[str, Any]:
    """Cut the submit `cut` after its step, then cancel and poll status."""
    seen: dict[str, Any] = {"cut": _cut(env, cut)}
    seen["cached"] = [(j.state, j.attempt) for j in _local(A).jobs]
    return {**seen, **_cancelled(env)}


def _cancelled(env: Env) -> dict[str, Any]:
    """Cancel from campaign dir A, then poll status."""
    commands = _commands(A, "planA.yaml")
    seen: dict[str, Any] = {}
    code, out = _run(env.capsys, *commands["cancel"])
    doc = _one_doc(out)
    seen["cancel"] = (code, doc["cancelled"], doc.get("warnings"))
    attempts = env.tmp_path / "w/campaigns/q1/canary/jobs" / CANARY_ID / "attempts"
    seen["markers"] = sorted(p.parent.name for p in attempts.glob("*/cancel"))
    scancel = env.state / "scancel.argv"
    seen["scancel"] = scancel.read_text().split() if scancel.exists() else []
    seen["queue"] = sorted(p.name for p in (env.state / "jobs").iterdir())
    code, out = _run(env.capsys, *commands["status"])
    seen["status"] = [(j["state"], j["attempt"]) for j in _one_doc(out)["jobs"]]
    return seen


def _cancel_after_cut_submit(env: Env) -> dict[str, Any]:
    """A first submit is cut after the scheduler queued the canary, so the cached
    campaign.json holds the canary at the attempt the cut step may have claimed,
    with no handle, and the plan jobs planned."""
    return _cancel_after(env, _commands(A, "planA.yaml")["submit"])


def _cancel_after_cut_retry(env: Env) -> dict[str, Any]:
    """The canary failed, status recorded it, and the retry is cut after the
    scheduler queued attempt 2, so the cached campaign.json holds attempt 2, which
    the cut step may have claimed, with no handle."""
    commands = _commands(A, "planA.yaml")
    assert env.run(*commands["submit"])[0] == 0
    attempt = env.tmp_path / "w/campaigns/q1/canary/jobs" / CANARY_ID / "attempts/1"
    (attempt / "log").write_text("prism: rank 0 setup start\n")
    (attempt / "exit_code").write_text("1\n")
    (env.state / "jobs" / "1001").unlink()
    assert env.run(*commands["status"])[0] == 0
    return _cancel_after(env, commands["retry"])


def _cancel_after_other_retry(env: Env) -> dict[str, Any]:
    """Campaign dir B, a copy of A on a second machine, retries the failed canary
    after the poll of A's cancel and before its cancel step, so attempt 2 runs
    while that poll named attempt 1."""
    assert env.run(*_commands(A, "planA.yaml")["submit"])[0] == 0
    shutil.copytree(A, B)
    attempt = env.tmp_path / "w/campaigns/q1/canary/jobs" / CANARY_ID / "attempts/1"
    real = campaign_module._cancel_step

    def after_retry(*args: Any) -> list[bytes]:
        (attempt / "log").write_text("prism: rank 0 setup start\n")
        (attempt / "exit_code").write_text("1\n")
        (env.state / "jobs" / "1001").unlink()
        assert env.run(*_commands(B, "planA.yaml")["retry"])[0] == 0
        return real(*args)

    env.monkeypatch.setattr(campaign_module, "_cancel_step", after_retry)
    return _cancelled(env)


def _fetch_beside_other(env: Env) -> dict[str, Any]:
    """Campaign dir B, a copy of A on a second machine, fetches while A's fetch
    reads the log of the failed canary for its first log tail."""
    commands = _commands(A, "planA.yaml")
    assert env.run(*commands["submit"])[0] == 0
    attempt = env.tmp_path / "w/campaigns/q1/canary/jobs" / CANARY_ID / "attempts/1"
    (attempt / "log").write_text("prism: rank 0 setup start\n")
    (attempt / "exit_code").write_text("1\n")
    (env.state / "jobs" / "1001").unlink()
    shutil.copytree(A, B)
    shim = env.tmp_path / "shim"
    shim.mkdir()
    second = shim / "second.json"
    (shim / "awk").write_text(
        '#!/bin/sh\ncase "$*" in *attempts/1/log)\n'
        f'  if mkdir "{shim}/went" 2>/dev/null; then\n'
        f'    (cd "{env.tmp_path}" && "{PRISM}" remote fetch --campaign "{B}" --json'
        f' >"{second}")\n  fi ;;\nesac\nexec {shutil.which("awk")} "$@"\n'
    )
    (shim / "awk").chmod(0o755)
    env.monkeypatch.setenv("PATH", f"{shim}:{os.environ['PATH']}")
    seen: dict[str, Any] = {"first": env.run(*commands["fetch"])}
    seen["second"] = "error" not in json.loads(second.read_text())
    seen["tail"] = (attempt / "log.tail").read_text()
    seen["left"] = sorted(p.name for p in attempt.iterdir())
    return seen


def _claim_write_fails(env: Env) -> dict[str, Any]:
    """The workdir is full during a first submit, so no write succeeds. Then a
    first submit has room for its owner line only. Then the space comes back."""
    limit = env.tmp_path / "limit"
    shim = env.tmp_path / "shim"
    shim.mkdir()
    (shim / "sh").write_text(
        f'#!/bin/sh\nif [ -e "{limit}" ]; then ulimit -f "$(cat "{limit}")"; '
        'trap "" XFSZ; fi\nexec /bin/sh "$@"\n'
    )
    (shim / "sh").chmod(0o755)
    env.monkeypatch.setenv("PATH", f"{shim}:{os.environ['PATH']}")
    remote = env.tmp_path / "w" / "campaigns" / "q1"
    submit = _commands(A, "planA.yaml")["submit"]
    seen: dict[str, Any] = {}
    for blocks in ("0", "1"):
        limit.write_text(blocks)
        seen[f"limit {blocks}"] = env.run(*submit)
        seen[f"left {blocks}"] = sorted(p.name for p in remote.iterdir())
    limit.unlink()
    seen["resubmit"] = env.run(*submit)
    seen["owner"] = (remote / "owner").read_text() == _identity(_local(A))
    seen["sbatch"] = env.sbatches()
    return seen


def _claim_without_links(env: Env) -> dict[str, Any]:
    """The workdir's filesystem refuses hard links."""
    shim = env.tmp_path / "shim"
    shim.mkdir()
    (shim / "ln").write_text(
        "#!/bin/sh\necho 'ln: Operation not permitted' >&2\nexit 1\n"
    )
    (shim / "ln").chmod(0o755)
    env.monkeypatch.setenv("PATH", f"{shim}:{os.environ['PATH']}")
    remote = env.tmp_path / "w" / "campaigns" / "q1"
    seen: dict[str, Any] = {"submit": env.run(*_commands(A, "planA.yaml")["submit"])}
    seen["left"] = sorted(p.name for p in remote.iterdir())
    seen["sbatch"] = env.sbatches()
    return seen


def _bundle(workdir: Path, digest: str) -> None:
    root = workdir / "prism" / digest
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "prism").write_text(f'#!/bin/sh\nexec {PRISM} "$@"\n')
    (root / "bin" / "prism").chmod(0o755)
    (root / "f").write_text("x")
    (root / "SHA256SUMS").write_text(
        "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881  f\n"
    )
    (root / "READY").write_text(
        json.dumps({"digest": digest, "manifest": "SHA256SUMS"}) + "\n"
    )


def _repin_cut(env: Env) -> dict[str, Any]:
    """In deploy mode, the scheduler refuses the first submit on bundle D1, the
    user deploys D2, and the next submit, which pins D2, is cut after its step
    submitted the canary. The campaign dir that submitted it still drives it."""
    workdir = env.tmp_path / "w"
    for digest in (D1, D2):
        _bundle(workdir, digest)
    site = yaml.safe_load(Path("site.yaml").read_text())
    site["install"] = {"python": sys.executable, "platforms": ["cp312-x86_64-glibc"]}
    Path("site.yaml").write_text(yaml.safe_dump(site))
    patch = env.monkeypatch
    commands = _commands(A, "planA.yaml")
    seen: dict[str, Any] = {}
    patch.setattr(campaign_module, "deployed_digest", lambda *_: D1)
    with patch.context() as refused:
        refused.setenv("FAKE_TESTONLY_ERR", "invalid partition")
        seen["refused"] = env.run(*commands["submit"])
    seen["claim kept"] = (workdir / "campaigns" / "q1" / "owner").exists()
    patch.setattr(campaign_module, "deployed_digest", lambda *_: D2)
    seen["cut"] = _cut(env, commands["submit"])
    local = _local(A)
    seen["pinned"] = local.deploy.digest
    owner = (workdir / "campaigns" / "q1" / "owner").read_text()
    seen["owner"] = owner == _identity(local, D2)
    seen["sbatch"] = env.sbatches()
    stale = local.deploy.model_copy(update={"digest": D1})
    write_campaign(local.model_copy(update={"deploy": stale}), Path(A, "campaign.json"))
    seen["status"] = env.run(*commands["status"])
    seen["adopted"] = _local(A).deploy.digest
    for name in ("fetch", "cancel", "follow"):
        seen[name] = env.run(*commands[name])
    seen["scancel"] = (env.state / "scancel.argv").read_text().split()
    return seen


def _repin_refused(env: Env) -> dict[str, Any]:
    """In deploy mode, the scheduler refuses the first submit on bundle D1, the
    user deploys D2, and the budget check on the polled view refuses the next
    submit. The local campaign.json keeps D1, and the submit after it pins D2."""
    workdir = env.tmp_path / "w"
    for digest in (D1, D2):
        _bundle(workdir, digest)
    site = yaml.safe_load(Path("site.yaml").read_text())
    site["install"] = {"python": sys.executable, "platforms": ["cp312-x86_64-glibc"]}
    Path("site.yaml").write_text(yaml.safe_dump(site))
    patch = env.monkeypatch
    submit = _commands(A, "planA.yaml")["submit"]
    patch.setattr(campaign_module, "deployed_digest", lambda *_: D1)
    with patch.context() as refused:
        refused.setenv("FAKE_TESTONLY_ERR", "invalid partition")
        env.run(*submit)
    before = Path(A, "campaign.json").read_bytes()
    patch.setattr(campaign_module, "deployed_digest", lambda *_: D2)
    real = campaign_module._check_budget
    checks: list[bool] = []

    def check(*args: Any) -> None:
        checks.append(Path(A, "campaign.json").read_bytes() == before)
        if len(checks) == 2:
            msg = "bound of the polled view"
            raise campaign_module._invalid("over the limit", "--max-node-hours", msg)
        real(*args)

    with patch.context() as polled:
        polled.setattr(campaign_module, "_check_budget", check)
        seen: dict[str, Any] = {"refused": env.run(*submit)}
    seen["checks"] = checks
    seen["unchanged"] = Path(A, "campaign.json").read_bytes() == before
    seen["submit"] = env.run(*submit)
    seen["pinned"] = _local(A).deploy.digest
    return seen


def _refused_first_submit(env: Env) -> dict[str, Any]:
    """The scheduler refuses a first submit, the user removes the campaign dir and
    starts over under the same name, and a name whose first submit was killed
    after its claim reads the same in a rebuild and the campaign list."""
    remote = env.tmp_path / "w" / "campaigns"
    seen: dict[str, Any] = {}
    with env.monkeypatch.context() as refused:
        refused.setenv("FAKE_TESTONLY_ERR", "invalid partition")
        seen["refused"] = env.run(*_commands(A, "planA.yaml")["submit"])
    seen["left"] = sorted(p.name for p in (remote / "q1").iterdir())
    shutil.rmtree(A)
    seen["fresh"] = env.run(*_commands(A, "planB.yaml")["submit"])
    seen["owner"] = (remote / "q1" / "owner").read_text() == _identity(_local(A))
    (remote / "q2").mkdir()
    (remote / "q2" / "owner").write_text(f"{OTHER_NONCE} {'0' * 64} {OTHER_SOURCE} -\n")
    seen["rebuild"] = env.run(*_commands("laptopC/campaigns/q2", "x")["reconstruct"])
    code, out = _run(env.capsys, "campaigns", "--site", "site.yaml")
    doc = _one_doc(out)
    seen["campaigns"] = (
        code,
        [c["name"] for c in doc["campaigns"]],
        [w.replace(str(env.tmp_path), "<tmp>") for w in doc["warnings"]],
    )
    return seen


def _loser_new_dir(env: Env) -> dict[str, Any]:
    """The loser of a name renames its campaign dir, then submits from a new
    campaign dir with another name, as the conflict says."""
    assert env.run(*_commands(A, "planA.yaml")["submit"])[0] == 0
    seen: dict[str, Any] = {"loser": env.run(*_commands(B, "planB.yaml")["submit"])}
    renamed, fresh = "laptopB/campaigns/q2", "laptopB/campaigns/q3"
    shutil.move(B, renamed)
    seen["renamed"] = env.run(*_commands(renamed, "planB.yaml")["submit"])
    seen["fresh"] = env.run(*_commands(fresh, "planB.yaml")["submit"])
    remote = env.tmp_path / "w" / "campaigns"
    seen["claims"] = sorted(p.parent.name for p in remote.glob("*/owner"))
    seen["sbatch"] = env.sbatches()
    return seen


def _bundle_race(env: Env, source: str | None = None) -> dict[str, Any]:
    """Between a retry's poll and its step, another submit of this campaign,
    from this PRISM source or from `source`, started a job on another bundle."""
    commands = _commands(A, "planA.yaml")
    assert env.run(*commands["submit"])[0] == 0
    remote = env.tmp_path / "w" / "campaigns" / "q1"
    attempt = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "1"
    (attempt / "log").write_text("prism: rank 0 setup start\n")
    (attempt / "exit_code").write_text("1\n")
    (env.state / "jobs" / "1001").unlink()
    local = _local(A)
    raced = (
        f"{local.nonce} {local.plan_sha256} {source or source_digest()} abcdef012345\n"
    )
    real = remote_exec.run_step

    def race(access: Any, step: str, *args: Any, **kwargs: Any) -> Any:
        if step == "submit":
            (remote / "owner").write_text(raced)
        return real(access, step, *args, **kwargs)

    with env.monkeypatch.context() as patched:
        patched.setattr(campaign_module, "run_step", race)
        seen: dict[str, Any] = {"retry": env.run(*commands["retry"])}
    seen["owner"] = (remote / "owner").read_text() == raced
    seen["sbatch"] = env.sbatches()
    return seen


def _retry_other_source(env: Env) -> dict[str, Any]:
    """The canary failed, and a controller whose PRISM is another source tree,
    such as the same checkout after a docs edit, retries it on the campaign's
    bundle."""
    commands = _commands(A, "planA.yaml")
    assert env.run(*commands["submit"])[0] == 0
    remote = env.tmp_path / "w" / "campaigns" / "q1"
    owner = (remote / "owner").read_text()
    attempt = remote / "canary" / "jobs" / CANARY_ID / "attempts" / "1"
    (attempt / "log").write_text("prism: rank 0 setup start\n")
    (attempt / "exit_code").write_text("1\n")
    (env.state / "jobs" / "1001").unlink()
    with env.monkeypatch.context() as patched:
        patched.setattr(campaign_module, "source_digest", lambda: OTHER_SOURCE)
        code, out = _run(env.capsys, *commands["retry"])
    out = out.replace(str(env.tmp_path), "<tmp>").replace(source_digest(), "<source>")
    doc = _one_doc(out)
    return {
        "retry": (code, [j["attempt"] for j in doc["submitted"]], doc["warnings"]),
        "owner": (remote / "owner").read_text() == owner,
        "sbatch": env.sbatches(),
    }


def _foreign_copy(env: Env) -> dict[str, Any]:
    """The uploaded campaign.json names another nonce than the owner file, as a
    campaign dir without the ownership check left it, and a rebuild reads it."""
    assert env.run(*_commands(A, "planA.yaml")["submit"])[0] == 0
    copy = env.tmp_path / "w" / "campaigns" / "q1" / "campaign.json"
    nonce = _local(A).nonce
    copy.write_text(copy.read_text().replace(f'"nonce":"{nonce}"', '"nonce":null'))
    code, kind, msg = env.run(*_commands(C, "planA.yaml")["reconstruct"])
    seen: dict[str, Any] = {
        "rebuild": (code, kind, str(msg).replace(str(nonce), "<nonce>"))
    }
    seen["written"] = Path(C, "campaign.json").exists()
    return seen


_OTHER = "--campaign: <tmp>/w/campaigns/q1 holds another campaign of this name, which another campaign dir created. A campaign dir keeps the name of its first submit, so submit from a new campaign dir with another name"
_IN_USE = "--campaign: another prism remote command, such as a follow, drives <tmp>/laptopA/campaigns/q1; let it end or stop it, then run this command again"
_CLAIMED = "--campaign: <tmp>/w/campaigns/q2/owner names nonce fedcba9876543210, and <tmp>/w/campaigns/q2/campaign.json does not exist. A first submit claimed the name and has not staged a job. Submit again from the campaign dir that holds that nonce, or, once no submit of this name runs, remove <tmp>/w/campaigns/q2/owner"
EPISODES: dict[str, tuple[Callable[[Env], dict[str, Any]], dict[str, Any]]] = {
    "second-controller": (
        _second_controller,
        {
            **{
                name: (2, "context_conflict", _IN_USE)
                for name in ("follow", "submit", "retry", "status", "fetch", "cancel")
            },
            "unchanged": True,
            "sbatch": 1,
            "scancel": False,
            "after": (0, None, None),
        },
    ),
    "repin-refused-by-budget": (
        _repin_refused,
        {
            "refused": (
                2,
                "validation",
                "--max-node-hours: bound of the polled view",
            ),
            "checks": [True, True],
            "unchanged": True,
            "submit": (0, None, None),
            "pinned": D2,
        },
    ),
    "repin-cut-after-sbatch": (
        _repin_cut,
        {
            "refused": (
                2,
                "validation",
                "launch: sbatch: error: invalid partition",
            ),
            "claim kept": False,
            "cut": (4, "io_error", "remote.submit: script ended early"),
            "pinned": D2,
            "owner": True,
            "sbatch": 1,
            "status": (0, None, None),
            "adopted": D2,
            "fetch": (0, None, None),
            "cancel": (0, None, None),
            "follow": (0, None, None),
            "scancel": ["1001"],
        },
    ),
    "refused-first-submit": (
        _refused_first_submit,
        {
            "refused": (2, "validation", "launch: sbatch: error: invalid partition"),
            "left": [
                "canary",
                "canary.yaml",
                "jobs",
                "manifest.json",
                "plan.yaml",
                "site.yaml",
            ],
            "fresh": (0, None, None),
            "owner": True,
            "rebuild": (2, "validation", _CLAIMED),
            "campaigns": (0, ["q1"], [_CLAIMED.removeprefix("--campaign: ")]),
        },
    ),
    "cancel-after-cut-submit": (
        _cancel_after_cut_submit,
        {
            "cut": (4, "io_error", "remote.submit: script ended early"),
            "cached": [("submitted", 1), ("planned", 0), ("planned", 0)],
            "cancel": (
                0,
                [
                    {
                        "job_id": CANARY_ID,
                        "role": "canary",
                        "attempt": 1,
                        "handle": "1001",
                    }
                ],
                None,
            ),
            "markers": ["1"],
            "scancel": ["1001"],
            "queue": [],
            "status": [("cancelled", 1), ("planned", 0), ("planned", 0)],
        },
    ),
    "cancel-after-cut-retry": (
        _cancel_after_cut_retry,
        {
            "cut": (4, "io_error", "remote.submit: script ended early"),
            "cached": [("submitted", 2), ("planned", 0), ("planned", 0)],
            "cancel": (
                0,
                [
                    {
                        "job_id": CANARY_ID,
                        "role": "canary",
                        "attempt": 2,
                        "handle": "1002",
                    }
                ],
                None,
            ),
            "markers": ["2"],
            "scancel": ["1002"],
            "queue": [],
            "status": [("cancelled", 2), ("planned", 0), ("planned", 0)],
        },
    ),
    "cancel-after-other-retry": (
        _cancel_after_other_retry,
        {
            "cancel": (
                0,
                [
                    {
                        "job_id": CANARY_ID,
                        "role": "canary",
                        "attempt": 2,
                        "handle": "1002",
                    }
                ],
                None,
            ),
            "markers": ["2"],
            "scancel": ["1002"],
            "queue": [],
            "status": [("cancelled", 2), ("planned", 0), ("planned", 0)],
        },
    ),
    "fetch-beside-other": (
        _fetch_beside_other,
        {
            "first": (0, None, None),
            "second": True,
            "tail": "ranks_started 1\nprism: rank 0 setup start\n",
            "left": [
                "exit_code",
                "handle",
                "log",
                "log.tail",
                "log.tail.stamp",
                "submit.err",
                "submitting",
            ],
        },
    ),
    "claim-write-fails": (
        _claim_write_fails,
        {
            "limit 0": (
                4,
                "io_error",
                "remote.submit: cannot write <tmp>/w/campaigns/q1/owner",
            ),
            "left 0": [],
            "limit 1": (
                4,
                "io_error",
                "remote.submit: cannot write <tmp>/w/campaigns/q1/site.yaml",
            ),
            "left 1": ["canary", "plan.yaml"],
            "resubmit": (0, None, None),
            "owner": True,
            "sbatch": 1,
        },
    ),
    "claim-without-links": (
        _claim_without_links,
        {
            "submit": (
                4,
                "io_error",
                "remote.submit: cannot link <tmp>/w/campaigns/q1/owner: ln: Operation not permitted",
            ),
            "left": [],
            "sbatch": 0,
        },
    ),
    "loser-new-dir": (
        _loser_new_dir,
        {
            "loser": (2, "context_conflict", _OTHER),
            "renamed": (2, "context_conflict", _OTHER),
            "fresh": (0, None, None),
            "claims": ["q1", "q3"],
            "sbatch": 2,
        },
    ),
    "bundle-race": (
        _bundle_race,
        {
            "retry": (
                2,
                "context_conflict",
                "--campaign: <tmp>/w/campaigns/q1 runs this campaign on bundle abcdef012345, which a submit of this campaign started after this one polled; submit again, which adopts that bundle",
            ),
            "owner": True,
            "sbatch": 1,
        },
    ),
    "bundle-race-other-source": (
        partial(_bundle_race, source=OTHER_SOURCE),
        {
            "retry": (
                2,
                "context_conflict",
                "--campaign: <tmp>/w/campaigns/q1 runs this campaign on bundle abcdef012345, which a submit of this campaign started after this one polled; submit again, which adopts that bundle",
            ),
            "owner": True,
            "sbatch": 1,
        },
    ),
    "retry-other-source": (
        _retry_other_source,
        {
            "retry": (
                0,
                [2],
                [
                    f"the jobs of <tmp>/w/campaigns/q1 went out from PRISM source <source>, and this PRISM's source is {OTHER_SOURCE}; the step went on, because the campaign's nonce and plan own the dir"
                ],
            ),
            "owner": True,
            "sbatch": 2,
        },
    ),
    "rebuild-foreign-copy": (
        _foreign_copy,
        {
            "rebuild": (
                2,
                "context_conflict",
                "--campaign: <tmp>/w/campaigns/q1/campaign.json names nonce - and its owner file nonce <nonce>, so a rebuild cannot adopt the copy; drive the campaign from the campaign dir that holds the owner's nonce",
            ),
            "written": False,
        },
    ),
}


@_SLOW
@pytest.mark.parametrize("episode", list(EPISODES))
def test_controller_episodes(
    cluster: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    episode: str,
) -> None:
    """Each episode of two controllers, a cut step, or a refused first submit
    leaves every command an answer that agrees with the owner file: a second
    process on one campaign dir exits 2 and changes nothing, a submit cut after
    its claim leaves the local pin on the bundle it published, a refused first
    submit leaves the name free, a budget check that refuses a resume leaves its
    pin as it was, a claimed name without a campaign reads the same
    in a rebuild and the list, a bundle that another submit started first is
    refused, and a rebuild adopts no copy that the owner file does not name."""
    (tmp_path / "release").touch()
    run, want = EPISODES[episode]
    assert run(Env(tmp_path, cluster, capsys, monkeypatch)) == want


def test_controlling_releases_its_lock(tmp_path: Path) -> None:
    """Each `controlling` block closes the descriptor it locks, so a process that
    polls a campaign many times does not run out of descriptors."""
    probe = os.open(os.devnull, os.O_RDONLY)
    os.close(probe)
    for _ in range(20):
        with controlling(tmp_path) as held:
            assert held
    again = os.open(os.devnull, os.O_RDONLY)
    os.close(again)
    assert again == probe
