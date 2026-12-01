# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`extract_stream`, the allowlist that every byte from the cluster passes, and
`remote fetch` through `access: {via: local}`: what it writes, what it skips on a
rerun, the side files it copies and reports missing, and the `log_tail` and
`records` it sets."""

import base64
import errno
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import tracemalloc
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import IO, Any, final
from unittest.mock import Mock

import pytest
import yaml
from support.forked import in_fork
from support.records import INVALID_SIDE_FILE_PATHS, make_phase, make_record, ran_job

import prism_bench
from prism_bench import cli
from prism_bench.errors import ScenarioError
from prism_bench.plan.expand import expand, load_plan
from prism_bench.record import SideFile
from prism_bench.remote import campaign as campaign_module
from prism_bench.remote import fetch as fetch_module
from prism_bench.remote.campaign import (
    Campaign,
    CampaignDeploy,
    CampaignJob,
    next_action,
    read_record,
    write_campaign,
)
from prism_bench.remote.fetch import extract_stream
from prism_bench.survivorship import attempt_rows

JOB = "475554858914"
CANARY = "0a1b2c3d4e5f"
STRANGER = "ffffffffffff"
PHASE = make_phase([(0, 10**9, 0, 10)], name="sleep")
MARKERS = ("exit_code", "log.tail")
# The plan whose one job is JOB, as the seeded campaign's plan copy.
PLAN = Path(__file__).resolve().parents[1] / "fixtures" / "plans" / "render.yaml"
FAKESLURM = Path(__file__).resolve().parents[1] / "support" / "fakeslurm"
[JOB_SPEC] = [p.spec for p in expand(load_plan(PLAN))]
assert JOB_SPEC.job_id == JOB
# The seeded site mounts the plan's target at the plan's path, where JOB's
# records ran, so status and fetch bind them to the site.
assert isinstance(JOB_SPEC.target, str)
SCRATCH = JOB_SPEC.target


def _record(job_id: str, second: int = 0) -> bytes:
    """The record of `job_id`, of JOB's work for JOB, written `second` s in."""
    run_id = f"selftest.sleep-20260101T00000{second}Z-00000000"
    record = make_record(PHASE, job_id=job_id, run_id=run_id)
    if job_id == JOB:
        record = ran_job(record, JOB_SPEC)
    return record.model_dump_json().encode()


def _pad_record(record: bytes, size: int) -> bytes:
    return b"{" + b" " * (size - len(record)) + record[1:]


def _scale_fetch_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, cap in (
        ("MEMBER_CAP", 16),
        ("STREAM_CAP", 256),
        ("SIDE_CAP", 128),
        ("FETCH_MAX_BYTES", 358),
    ):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)


def _listing(
    job_id: str, files: dict[str, bytes], scenario: str = "selftest.sleep"
) -> bytes:
    """The `scenario` record of `job_id` with `files` as its raw side files."""
    record = make_record(
        PHASE, scenario=scenario, job_id=job_id, run_id="selftest.sleep-r"
    )
    side = [
        SideFile(path=p, kind="raw", sha256=hashlib.sha256(b).hexdigest())
        for p, b in files.items()
    ]
    return record.model_copy(update={"side_files": side}).model_dump_json().encode()


def _tar(*members: tuple[str, bytes | str]) -> io.BytesIO:
    """A tar of regular files, or of symlinks for `str` members, in order."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, body in members:
            info = tarfile.TarInfo(name)
            if isinstance(body, str):
                info.type, info.linkname = tarfile.SYMTYPE, body
                tar.addfile(info)
            else:
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
    out.seek(0)
    return out


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_a_fetch_killed_before_the_link_leaves_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fetch process that SIGKILL ends after it wrote a record's temp file and
    before the link leaves only that temp file, so the rerun writes the whole
    record under its name."""
    record = _record(JOB)

    def kill(src: object, dst: object) -> None:
        os.kill(os.getpid(), signal.SIGKILL)

    def killed_at_the_link() -> None:
        monkeypatch.setattr(os, "link", kill)  # in the forked child only
        extract_stream(_tar(("records/good.json", record)), tmp_path, {JOB})

    with pytest.raises(AssertionError, match="ended with status 9$"):
        in_fork(killed_at_the_link)
    (temp,) = _files(tmp_path)
    assert re.fullmatch(r"records/\.good\.json\.[0-9a-f]{8}\.tmp", temp)
    result = extract_stream(_tar(("records/good.json", record)), tmp_path, {JOB})
    assert result == {"fetched": 1, "rejected": 0, "quarantined": []}
    assert (tmp_path / "records" / "good.json").read_bytes() == record


@pytest.mark.parametrize(
    ("member", "held", "local", "sent"),
    [
        pytest.param(
            "records/good.json",
            "records/good.json",
            _record(JOB),
            _record(JOB, second=1),
            id="record",
        ),
        pytest.param(
            "records/bad.json", "quarantine/bad.json", b"local", b"{}", id="quarantined"
        ),
    ],
)
def test_a_record_the_campaign_dir_holds_keeps_its_bytes(
    tmp_path: Path, member: str, held: str, local: bytes, sent: bytes
) -> None:
    """A record that the stream sends under a name the campaign dir already holds
    with other bytes, in `records/` or, for a record that is not valid, in
    `quarantine/`, leaves the local file as it was and counts as neither fetched
    nor quarantined, since fetch never replaces a record that is not `pending`."""
    (tmp_path / held).parent.mkdir()
    (tmp_path / held).write_bytes(local)
    result = extract_stream(_tar((member, sent)), tmp_path, {JOB})
    assert result == {"fetched": 0, "rejected": 0, "quarantined": []}
    assert _files(tmp_path) == [held]
    assert (tmp_path / held).read_bytes() == local


@pytest.mark.parametrize("case", ["mixed", "oversize"])
def test_fetch_allowlist(tmp_path: Path, case: str) -> None:
    """Only allowlisted regular files are written, among them the four markers of
    any attempt but not its `handle` or `log`. Invalid or foreign records go to
    quarantine. A listed side file over 16 MiB is written if it fits the stream.
    A member over 16 MiB that is neither a record nor a listed side file stops
    the fetch before its data is read."""
    log_tail = f"jobs/{JOB}/attempts/1/log.tail"
    exit_code = f"canary/jobs/{CANARY}/attempts/1/exit_code"
    killed = [f"jobs/{JOB}/attempts/2/cancel"]
    started = f"jobs/{JOB}/attempts/2/started"
    if case == "oversize":
        data = b"x" * (17 * 2**20)
        side = f"records/{JOB}.ranks.json.gz"
        wanted = {side: hashlib.sha256(data).hexdigest()}
        for name in (log_tail, "etc/passwd"):
            with pytest.raises(ScenarioError) as err:
                extract_stream(_tar((name, data)), tmp_path, {JOB}, wanted=wanted)
            assert (err.value.kind.exit_code, err.value.kind.value) == (4, "io_error")
            assert err.value.details == [
                {"loc": "remote.fetch", "msg": f"member {name} exceeds 16 MiB"}
            ]
            assert list(tmp_path.iterdir()) == []
        assert extract_stream(_tar((side, data)), tmp_path, {JOB}, wanted=wanted) == {
            "fetched": 0,
            "rejected": 0,
            "quarantined": [],
        }
        assert _files(tmp_path) == [side]
        assert (tmp_path / side).read_bytes() == data
        return
    stream = _tar(
        ("../x", b"escape"),
        ("records/link.json", "/etc/passwd"),
        ("etc/passwd", b"root:x:0:0"),
        ("records/bad.json", b"{not json"),
        ("records/stranger.json", _record(STRANGER)),
        ("records/good.json", _record(JOB)),
        (log_tail, b"done\n"),
        (exit_code, b"0\n"),
        *((name, b"2\n") for name in killed),
        (started, b"77\n"),
        (f"jobs/{JOB}/attempts/2/handle", b"77\n"),
        (f"jobs/{JOB}/attempts/2/log", b"log\n"),
    )
    result = extract_stream(stream, tmp_path / "c", {JOB, CANARY})
    assert result == {
        "fetched": 1,
        "rejected": 5,
        "quarantined": ["bad.json", "stranger.json"],
    }
    assert _files(tmp_path) == [
        f"c/{exit_code}",
        f"c/{log_tail}",
        *(f"c/{name}" for name in killed),
        f"c/{started}",
        "c/quarantine/bad.json",
        "c/quarantine/stranger.json",
        "c/records/good.json",
    ]
    assert (tmp_path / "c" / exit_code).read_bytes() == b"0\n"


@pytest.mark.parametrize(
    "data, expected_result, expected_path",
    [
        pytest.param(
            _record(JOB),
            {"fetched": 1, "rejected": 0, "quarantined": []},
            "records/r.json",
            id="healthy",
        ),
        pytest.param(
            _record(JOB).replace(b'"run_id":', b'"run_id":"dup","run_id":', 1),
            {"fetched": 0, "rejected": 0, "quarantined": ["r.json"]},
            "quarantine/r.json",
            id="key-twice",
        ),
        pytest.param(
            _record(JOB).replace(b'"run_id":"', b'"run_id":"\\ud800', 1),
            {"fetched": 0, "rejected": 0, "quarantined": ["r.json"]},
            "quarantine/r.json",
            id="lone-surrogate",
        ),
        pytest.param(
            b"[" * 100_000 + b"]" * 100_000,
            {"fetched": 0, "rejected": 0, "quarantined": ["r.json"]},
            "quarantine/r.json",
            id="too-deep",
        ),
    ],
)
def test_fetch_quarantines_a_record_that_does_not_parse(
    tmp_path: Path,
    data: bytes,
    expected_result: fetch_module.Extracted,
    expected_path: str,
) -> None:
    """Fetch keeps a valid record and quarantines one that names a key twice,
    holds a lone surrogate escape, or nests too deep to parse."""
    result = extract_stream(_tar(("records/r.json", data)), tmp_path, {JOB})
    assert result == expected_result
    assert _files(tmp_path) == [expected_path]


def test_side_file_allowlist(tmp_path: Path) -> None:
    """A side file is written only after a valid record lists it, or when the
    fetch asked for it, and only when its sha256 matches. It replaces a local copy
    whose bytes differ. A listed path that `runner._save` would not write beside
    the record, so one that makes a dir named like a record or names another run's
    side file, is never written. That holds for a record whose family holds a `-`:
    `h.json` of family `v-selftest` would name the raw dir of the local record
    `h-v.json`."""
    evil = (
        "x.json/y",
        "w.json/y",
        "w.ranks.json.gz",
        "w-selftest/r0-a.json",
    )
    record = _listing(
        JOB,
        {
            "r.ranks.json.gz": b"ranks",
            "r-selftest/r0-a.json": b"raw",
            **dict.fromkeys(evil, b"evil"),
        },
    )
    stale = tmp_path / "records" / "w.ranks.json.gz"
    stale.parent.mkdir()
    stale.write_bytes(b"stale")
    (tmp_path / "records" / "w.json").write_bytes(b"local record")
    (tmp_path / "records" / "h-v.json").write_bytes(b"local record")
    victim = tmp_path / "records" / "h-v-selftest" / "r0-a.json"
    victim.parent.mkdir()
    victim.write_bytes(b"good")
    hostile = _listing(JOB, {"h-v-selftest/r0-a.json": b"evil"}, "v-selftest.x")
    stream = _tar(
        ("records/r.ranks.json.gz", b"early"),
        ("records/r.json", record),
        ("records/r.ranks.json.gz", b"ranks"),
        ("records/r-selftest/r0-a.json", b"tampered"),
        *((f"records/{path}", b"evil") for path in evil),
        ("records/r-selftest/r1-a.json", b"raw"),
        ("records/w.ranks.json.gz", b"wanted"),
        ("records/h.json", hostile),
        ("records/h-v-selftest/r0-a.json", b"evil"),
    )
    wanted = {"records/w.ranks.json.gz": hashlib.sha256(b"wanted").hexdigest()}
    result = extract_stream(stream, tmp_path, {JOB}, wanted=wanted)
    assert result == {"fetched": 2, "rejected": 8, "quarantined": []}
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")) == [
        "records",
        "records/h-v-selftest",
        "records/h-v-selftest/r0-a.json",
        "records/h-v.json",
        "records/h.json",
        "records/r.json",
        "records/r.ranks.json.gz",
        "records/w.json",
        "records/w.ranks.json.gz",
    ]
    assert (tmp_path / "records" / "r.ranks.json.gz").read_bytes() == b"ranks"
    assert stale.read_bytes() == b"wanted"
    assert victim.read_bytes() == b"good"


@pytest.mark.parametrize(
    ("path", "members"),
    [
        pytest.param("../evil", [("records/../evil", b"ranks")], id="dotdot"),
        pytest.param("/etc/evil", [], id="absolute"),
        pytest.param("r.ranks\0.json.gz", [], id="nul"),
    ],
)
def test_fetch_quarantines_a_record_whose_side_file_path_rank_0_never_writes(
    tmp_path: Path, path: str, members: list[tuple[str, bytes]]
) -> None:
    """Fetch quarantines a record that lists a side file at a path that rank 0
    never writes, and writes no side file of it."""
    doc = json.loads(_listing(JOB, {"r.ranks.json.gz": b"ranks"}))
    doc["side_files"][0]["path"] = path
    stream = _tar(("records/r.json", json.dumps(doc).encode()), *members)
    assert extract_stream(stream, tmp_path, {JOB}) == {
        "fetched": 0,
        "rejected": len(members),
        "quarantined": ["r.json"],
    }
    assert _files(tmp_path) == ["quarantine/r.json"]


def test_stream_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stream cap counts every member, so members each under the cap still
    stop once their sum passes it, before the member past it is written."""
    monkeypatch.setattr(fetch_module, "STREAM_CAP", 3 * 512)
    first, second = (f"jobs/{JOB}/attempts/{n}/exit_code" for n in (1, 2))
    stream = _tar((first, b"0\n"), (second, b"0\n"))
    with pytest.raises(ScenarioError) as err:
        extract_stream(stream, tmp_path, {JOB})
    assert err.value.details == [
        {"loc": "remote.fetch", "msg": "the stream exceeds 256 MiB"}
    ]
    assert _files(tmp_path) == [first]


def test_extract_large_members(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A record can exceed the marker cap. The stream cap rejects a record
    from its header alone."""
    _scale_fetch_caps(monkeypatch)
    data = _pad_record(_record(JOB), 20_480)
    name = "records/big.json"
    assert extract_stream(_tar((name, data)), tmp_path / "record", {JOB}) == {
        "fetched": 1,
        "rejected": 0,
        "quarantined": [],
    }
    assert (tmp_path / "record" / name).read_bytes() == data

    marker = f"jobs/{JOB}/attempts/1/log.tail"
    with pytest.raises(ScenarioError) as err:
        extract_stream(_tar((marker, data)), tmp_path / "marker", {JOB})
    assert err.value.details == [
        {
            "loc": "remote.fetch",
            "msg": "member jobs/475554858914/attempts/1/log.tail exceeds 16 MiB",
        }
    ]
    header = tarfile.TarInfo(name)
    header.size = 262_145
    with pytest.raises(ScenarioError) as err:
        extract_stream(io.BytesIO(header.tobuf()), tmp_path / "stream", {JOB})
    assert err.value.details == [
        {"loc": "remote.fetch", "msg": "the stream exceeds 256 MiB"}
    ]
    assert _files(tmp_path) == ["record/records/big.json"]


def test_fetch_markers_of_every_attempt(tmp_path: Path) -> None:
    """The markers of attempt n are written, though not counted as fetched records,
    for every n that a campaign's `attempts/<n>/` dir holds, 1000 and past, and a
    number with a leading zero, which no attempt dir has, is rejected."""
    names = [f"jobs/{JOB}/attempts/{n}/exit_code" for n in ("999", "1000", "01")]
    stream = _tar(*((name, b"0\n") for name in names))
    assert extract_stream(stream, tmp_path, {JOB}) == {
        "fetched": 0,
        "rejected": 1,
        "quarantined": [],
    }
    assert _files(tmp_path) == [
        f"jobs/{JOB}/attempts/1000/exit_code",
        f"jobs/{JOB}/attempts/999/exit_code",
    ]


def _seed(root: Path) -> tuple[Path, Path]:
    """Write a local campaign of a succeeded canary and a failed plan job, with a
    copy of the plan of JOB, and its
    remote dir with both records, a foreign record, exit codes, and logs. Return
    the local and remote campaign dirs."""
    local, remote = root / "prism-work" / "c1" / "campaigns" / "q1", root / "w"
    local.mkdir(parents=True)
    site = {
        "schema": "prism.site/v1",
        "name": "c1",
        "scheduler": "slurm",
        "mounts": {"scratch": SCRATCH},
        "launch": {"command": "{prism}"},
        "install": {"bin": "prism"},
        "access": {"via": "local", "workdir": str(root)},
    }
    (local / "site.yaml").write_text(yaml.safe_dump(site))
    shutil.copy(PLAN, local / "plan.yaml")
    jobs = [
        CampaignJob(
            job_id=CANARY, job="canary-1", role="canary", nodes=1, state="succeeded"
        ),
        CampaignJob(job_id=JOB, job="read", role="plan", nodes=1, state="failed"),
    ]
    campaign = Campaign(
        schema="prism.campaign/v1",
        name="q1",
        site=str(local / "site.yaml"),
        plan=str(local / "plan.yaml"),
        nonce="0123456789abcdef",
        plan_sha256="ab" * 32,
        remote_dir=str(remote),
        deploy=CampaignDeploy(version=prism_bench.__version__, digest=None),
        max_job_minutes=30,
        kill_grace_s=30,
        mounts={"scratch": SCRATCH},
        cache_drop=None,
        jobs=[j.model_copy(update={"attempt": 1}) for j in jobs],
    )
    write_campaign(campaign, local / "campaign.json")
    for sub, job_id, code in (("canary/", CANARY, 0), ("", JOB, 3)):
        (remote / f"{sub}records").mkdir(parents=True, exist_ok=True)
        (remote / f"{sub}records" / f"{job_id}.json").write_bytes(_record(job_id))
        attempts = remote / f"{sub}jobs" / job_id / "attempts"
        (attempts / "1").mkdir(parents=True)
        (attempts / "1" / "exit_code").write_text(f"{code}\n")
        printed = f"{remote}/{sub}records/{job_id}.json\n"
        lines = "".join(f"{i}\n" for i in range(250))
        (attempts / "1" / "log").write_text(printed + lines)
    (remote / "records" / "x.json").write_bytes(_record(STRANGER, 1))
    return local, remote


def _fetch(local: Path, capsys: pytest.CaptureFixture[str]) -> object:
    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def _fetch_reply(local: Path, reply: Path, data: bytes) -> None:
    """Set the campaign's access to print a canned reply."""
    reply.write_bytes(data)
    site_path = local / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", 'cat "$1"', "reply", str(reply)],
        "workdir": str(reply.parent),
    }
    site_path.write_text(yaml.safe_dump(site))


def _deferred(local: Path) -> tuple[int, int]:
    """The `deferred_side_files` and `deferred_markers` that the last fetch wrote
    to campaign.json."""
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    return campaign.deferred_side_files, campaign.deferred_markers


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ((20_480, 260_096), [(1, 3, (1, 0)), (1, 4, (0, 0))]),
        (
            (204_800, 204_800, 204_800, 204_800),
            [(1, 3, (3, 0)), (1, 4, (2, 0)), (1, 5, (1, 0)), (1, 6, (0, 0))],
        ),
    ],
    ids=["at-bound", "backlog"],
)
def test_fetch_large_records(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    sizes: tuple[int, ...],
    expected: list[tuple[int, int, tuple[int, int]]],
) -> None:
    """Successive fetches bring at least one large record in full, including
    one exactly at the bound, until no record is deferred."""
    local, remote = _seed(tmp_path)
    _fetch(local, capsys)
    _scale_fetch_caps(monkeypatch)
    records = []
    for i, size in enumerate(sizes, 1):
        name = f"records/selftest.sleep-20260101T00000{i}Z-00000000.json"
        data = _pad_record(_record(JOB, i), size)
        (remote / name).write_bytes(data)
        records.append((name, data))
    seen = []
    for name, data in records:
        doc = _fetch(local, capsys)
        assert isinstance(doc, dict)
        seen.append((doc["fetched"], doc["skipped"], _deferred(local)))
        assert (local / name).read_bytes() == data
    assert seen == expected


@pytest.mark.parametrize("size", [260_096, 260_097], ids=["at-bound", "past-bound"])
def test_fetch_record_with_side_files_at_stream_bound(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """A record at the bound fits. One byte more leaves a quarantine note
    and sends neither side file, while the later records and all markers go."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    member = f"records/{JOB}.json"
    files = {
        f"{JOB}.ranks.json.gz": b"ranks",
        f"{JOB}-selftest/r0-sleep.json": b"{}",
    }
    for path, data in files.items():
        side = remote / "records" / path
        side.parent.mkdir(exist_ok=True)
        side.write_bytes(data)
    record = _pad_record(_listing(JOB, files), size)
    (remote / member).write_bytes(record)
    later_side = "records/zz-later.ranks.json.gz"
    later_data = b"later ranks"
    (remote / later_side).write_bytes(later_data)
    later_doc = json.loads(_record(JOB, 2))
    later_doc["side_files"] = [
        SideFile(
            path="zz-later.ranks.json.gz",
            kind="ranks",
            sha256=hashlib.sha256(later_data).hexdigest(),
        ).model_dump()
    ]
    later = json.dumps(later_doc).encode()
    (remote / "records/zz-later.json").write_bytes(later)
    first = f"jobs/{JOB}/attempts/1"
    second = f"jobs/{JOB}/attempts/2"
    (remote / second).mkdir()
    (remote / second / "started").write_text("77\n")
    (remote / second / "cancel").write_text("\n")
    (remote / second / "log").write_text("prism: rank 0 setup start\n")
    doc = _fetch(local, capsys)
    if size == 260_096:
        assert doc == {
            "fetched": 1,
            "skipped": 0,
            "rejected": 0,
            "quarantined": [],
            "missing": [f"records/{path}" for path in sorted(files)],
            "missing_count": 2,
            "deferred_side_files": 6,
        }
        assert (local / member).read_bytes() == record
        assert _deferred(local) == (6, 7)
        _fetch(local, capsys)
        assert (local / "records/zz-later.json").read_bytes() == later
        assert (local / later_side).read_bytes() == later_data
        assert _deferred(local) == (0, 0)
        for path, data in files.items():
            assert (local / "records" / path).read_bytes() == data
        return

    name = f"{JOB}.json"
    path = f"{remote}/{member}"
    assert doc == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json", name],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [
            (
                f"{path} holds 260097 bytes, more than the 260096 bytes that one fetch"
                f" carries, so no fetch brings it; quarantine/{name} in this campaign"
                " dir notes it"
            )
        ],
    }
    assert (local / "quarantine" / name).read_bytes() == (
        f'{{"path": "{path}", "bytes": 260097, "max_bytes": 260096}}\n'.encode()
    )
    assert (local / "records/zz-later.json").read_bytes() == later
    assert (local / later_side).read_bytes() == b"later ranks"
    assert not (local / member).exists()
    for path in files:
        assert not (local / "records" / path).exists()
    canary = f"canary/jobs/{CANARY}/attempts/1"
    markers = [
        f"{canary}/exit_code",
        f"{canary}/log.tail",
        f"{first}/exit_code",
        f"{first}/log.tail",
        f"{second}/cancel",
        f"{second}/log.tail",
        f"{second}/started",
    ]
    for marker in markers:
        assert (local / marker).read_bytes() == (remote / marker).read_bytes()
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    assert [j.log_tail for j in campaign.jobs] == [
        f"{local}/{canary}/log.tail",
        f"{local}/{first}/log.tail",
    ]
    assert _deferred(local) == (0, 0)
    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 4,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before


def test_fetch_tail_keeps_the_whole_lines_that_fit_the_marker_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetch keeps the rank count, the record line, and then the newest whole
    lines that fit in what those leave of the marker cap, newline included. It
    saves both jobs' tail paths and a repeat fetch leaves the campaign files as
    they were."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    attempt = f"jobs/{JOB}/attempts/1"
    record_line = f"/x/records/{JOB}.json\n".encode()
    line = b"x" * 85 + b"\n"
    (remote / attempt / "log").write_bytes(record_line + line * 200)

    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert (local / attempt / "log.tail").read_bytes() == (
        b"ranks_started 0\n" + record_line + line * 189
    )
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    assert [j.log_tail for j in campaign.jobs] == [
        f"{local}/canary/jobs/{CANARY}/attempts/1/log.tail",
        f"{local}/{attempt}/log.tail",
    ]
    before = {path: (local / path).read_bytes() for path in _files(local)}
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert {path: (local / path).read_bytes() for path in _files(local)} == before


@pytest.mark.parametrize(
    ("record_prefix", "line", "kept", "size"),
    [
        pytest.param(
            f"/x/records/{JOB}.json\n".encode(),
            b"0123456789" * 2000,
            (b"0123456789" * 2000)[3668:],
            16384,
            id="ascii",
        ),
        pytest.param(
            f"/x/records/{JOB}.json\n".encode(),
            ("€" * 7000 + "z").encode(),
            ("€" * 5443 + "z").encode(),
            16382,
            id="multibyte",
        ),
        pytest.param(
            b"",
            b"r" * 20000 + f"/records/{JOB}.json".encode(),
            (b"r" * 20000 + f"/records/{JOB}.json".encode())[3665:],
            16384,
            id="record-line",
        ),
        pytest.param(
            b"",
            b"r" * 16342 + f"/records/{JOB}.json".encode(),
            (b"r" * 16342 + f"/records/{JOB}.json".encode())[7:],
            16384,
            id="record-line-at-cap",
        ),
        pytest.param(
            f"/x/records/{JOB}.json\n".encode(),
            b"\x80" * 20000 + b"z",
            (b"\x80" * 20000 + b"z")[3672:],
            16381,
            id="invalid-utf8",
        ),
    ],
)
def test_fetch_tail_cuts_a_line_longer_than_the_cap_to_its_last_bytes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    record_prefix: bytes,
    line: bytes,
    kept: bytes,
    size: int,
) -> None:
    """A record line longer than what the count line leaves of the marker cap
    keeps its last bytes after a `[cut] ` mark, ahead of any later line, and
    so does a last line when no whole line fits. The cut drops at most 3
    leading UTF-8 continuation bytes, so no kept line starts inside a
    character, and the tail never passes the cap."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    attempt = f"jobs/{JOB}/attempts/1"
    after = b"" if record_prefix else b"after\n"
    (remote / attempt / "log").write_bytes(record_prefix + line + b"\n" + after)

    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    tail = (local / attempt / "log.tail").read_bytes()
    assert tail == b"ranks_started 0\n" + record_prefix + b"[cut] " + kept + b"\n"
    assert len(tail) == size


def test_fetch_rewrites_a_tail_an_earlier_prism_left_over_the_cap(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetch rewrites a tail an earlier PRISM left over the marker cap when its
    log is still present, even if the old stamp matches. The next fetch leaves
    the rewritten tail and its stamp in place."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    attempt = f"jobs/{JOB}/attempts/1"
    tail = remote / attempt / "log.tail"
    stamp = remote / attempt / "log.tail.stamp"
    line = b"x" * 99 + b"\n"
    log = line * 200
    old_tail = b"ranks_started 0\n" + log
    (remote / attempt / "log").write_bytes(log)
    tail.write_bytes(old_tail)
    old_checksum = subprocess.run(
        ["cksum"], input=old_tail, check=True, capture_output=True
    ).stdout
    stamp.write_bytes(b"20000 " + old_checksum)
    expected_tail = b"ranks_started 0\n" + line * 163
    checksum = subprocess.run(
        ["cksum"], input=expected_tail, check=True, capture_output=True
    ).stdout
    expected_stamp = b"20000 " + checksum

    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert (local / attempt / "log.tail").read_bytes() == expected_tail
    assert tail.read_bytes() == expected_tail
    assert stamp.read_bytes() == expected_stamp
    before = {path: (local / path).read_bytes() for path in _files(local)}
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert {path: (local / path).read_bytes() for path in _files(local)} == before
    assert tail.read_bytes() == expected_tail
    assert stamp.read_bytes() == expected_stamp


def test_fetch_oversized_log_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cluster keeps the oversized tail an earlier PRISM wrote after its
    log goes away. Fetch warns about the tail and brings the exit code, the
    other attempt's markers, and the records."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    attempt = f"jobs/{JOB}/attempts/1"
    (remote / attempt / "log").unlink()
    (remote / attempt / "log.tail").write_bytes(
        b"ranks_started 0\n" + (b"x" * 99 + b"\n") * 200
    )
    (remote / "records/x.json").unlink()
    warning = (
        f"{remote}/{attempt}/log.tail holds 20016 bytes, more than the 16384"
        " bytes a marker may hold, so this fetch left it out; the next fetch"
        " tries it again"
    )
    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [warning],
    }
    assert _files(local) == [
        "campaign.json",
        f"canary/jobs/{CANARY}/attempts/1/exit_code",
        f"canary/jobs/{CANARY}/attempts/1/log.tail",
        f"canary/records/{CANARY}.json",
        f"{attempt}/exit_code",
        "plan.yaml",
        f"records/{JOB}.json",
        "site.yaml",
    ]
    assert (local / attempt / "exit_code").read_bytes() == b"3\n"
    assert (local / "records" / f"{JOB}.json").read_bytes() == _record(JOB)
    assert _deferred(local) == (0, 0)
    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 2,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [warning],
    }
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("wire", ["empty", "bad-base64", "bad-tar", "over-output-cap"])
def test_fetch_toolarge_preamble(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    wire: str,
) -> None:
    """An empty tar still leaves notes for valid lines. Fetch ignores invalid lines
    and sizes at the cap, and keeps a note already present. Invalid base64, an
    invalid tar, and output over the cap leave no new note."""
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    suffix = {
        "empty": b"",
        "bad-base64": b"!\n",
        "bad-tar": b"bm90IGEgdGFy\n",
        "over-output-cap": (b"A" * 76 + b"\n") * 5000,
    }[wire]
    _fetch_reply(
        local,
        tmp_path / "reply",
        b"@@prism@@ begin\n"
        b"toolarge 260097 records/held.json\n"
        b"toolarge 260097 canary/records/new.json\n"
        b"toolarge 260096 records/fits.json\n"
        b"toolarge 16384 jobs/475554858914/attempts/1/log.tail\n"
        b"toolarge +260097 records/plus.json\n"
        b"toolarge 260097 records/\xff.json\n"
        b"toolarge 260097 records/../escape.json\n"
        + b"toolarge "
        + b"9" * 4301
        + b" records/digits.json\n"
        + b"toolarge_side_files 0\ndeferred_side_files 0\ndeferred_markers 0\n"
        + b"skipped 0\n"
        + suffix
        + b"@@prism@@ end 0\n",
    )
    held = local / "quarantine/held.json"
    held.parent.mkdir()
    held.write_bytes(b"existing\n")
    if suffix:
        before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
        assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
        error = json.loads(capsys.readouterr().out)["error"]
        assert error["kind"] == "io_error"
        if wire == "over-output-cap":
            msg = "output exceeds 366592 bytes"
        elif wire == "bad-tar":
            msg = (
                "the stream is not a tar: truncated header; kept the 0 record(s)"
                " and the markers before the damage, and a rerun fetches the rest"
            )
        else:
            reason = (
                "Only base64 data is allowed"
                if sys.version_info >= (3, 11)
                else "Non-base64 digit found"
            )
            msg = f"the stream is not base64: {reason}; this campaign dir is unchanged"
        assert error["details"] == [{"loc": "remote.fetch", "msg": msg}]
        assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before
        return

    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["new.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [
            f"{remote}/{path} holds 260097 bytes, more than the 260096 bytes that"
            f" one fetch carries, so no fetch brings it; quarantine/{name} in this"
            " campaign dir notes it"
            for path, name in (
                ("records/held.json", "held.json"),
                ("canary/records/new.json", "new.json"),
            )
        ],
    }
    assert _files(local / "quarantine") == ["held.json", "new.json"]
    assert held.read_bytes() == b"existing\n"
    assert (local / "quarantine/new.json").read_bytes() == (
        f'{{"path": "{remote}/canary/records/new.json", "bytes": 260097, '
        '"max_bytes": 260096}\n'.encode()
    )


@pytest.mark.parametrize(
    "count", [2, 3, 100_000], ids=["at-bound", "past-bound", "flood"]
)
def test_fetch_bounds_the_count_of_oversized_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], count: int
) -> None:
    """The count of oversized record lines may reach the sum of all attempts,
    canaries included. The first line past that count fails fetch before decoding
    the payload or writing anything."""
    local, remote = _seed(tmp_path)
    lines = b"".join(
        f"toolarge 300000000 records/n{i:06d}.json\n".encode() for i in range(count)
    )
    payload = b"!\n" if count == 3 else b""
    _fetch_reply(
        local,
        tmp_path / "reply",
        b"@@prism@@ begin\n"
        + lines
        + b"toolarge_side_files 0\ndeferred_side_files 0\ndeferred_markers 0\n"
        + b"skipped 0\n"
        + payload
        + b"@@prism@@ end 0\n",
    )
    if count == 2:
        assert _fetch(local, capsys) == {
            "fetched": 0,
            "skipped": 0,
            "rejected": 0,
            "quarantined": ["n000000.json", "n000001.json"],
            "missing": [],
            "missing_count": 0,
            "deferred_side_files": 0,
            "warnings": [
                f"{remote}/records/{name} holds 300000000 bytes, more than the"
                " 268433408 bytes that one fetch carries, so no fetch brings it;"
                f" quarantine/{name} in this campaign dir notes it"
                for name in ("n000000.json", "n000001.json")
            ],
        }
        assert _files(local / "quarantine") == ["n000000.json", "n000001.json"]
        return

    before = {p: p.read_bytes() if p.is_file() else None for p in local.rglob("*")}
    argv = ["remote", "fetch", "--campaign", str(local), "--json"]
    assert cli.main(argv) == 4
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": "the remote step fetch failed",
            "rank": None,
            "details": [
                {
                    "loc": "remote.fetch",
                    "msg": "the cluster named 3 records too large to fetch, more"
                    " than the 2 attempts of this campaign; this campaign dir"
                    " is unchanged",
                }
            ],
        }
    }
    assert {
        p: p.read_bytes() if p.is_file() else None for p in local.rglob("*")
    } == before


def test_fetch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Fetch brings each record and the finished attempt's exit code, and a log
    tail of the count of lines at which a rank starts setup, 0 here, then the
    line naming its record, which the canary gate matches however many lines
    follow it, then the last 200 lines. It sets `log_tail` and
    `records`, and a rerun counts every record it already has, quarantined ones
    too, as skipped, and changes nothing but a marker that differs from the
    cluster's copy, which it puts back."""
    local, remote = _seed(tmp_path)
    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    tail = local / "jobs" / JOB / "attempts" / "1" / "log.tail"
    printed = f"{remote}/records/{JOB}.json\n"
    lines = "".join(f"{i}\n" for i in range(50, 250))
    assert tail.read_text() == f"ranks_started 0\n{printed}{lines}"
    assert _files(local) == [
        "campaign.json",
        f"canary/jobs/{CANARY}/attempts/1/exit_code",
        f"canary/jobs/{CANARY}/attempts/1/log.tail",
        f"canary/records/{CANARY}.json",
        f"jobs/{JOB}/attempts/1/exit_code",
        f"jobs/{JOB}/attempts/1/log.tail",
        "plan.yaml",
        "quarantine/x.json",
        f"records/{JOB}.json",
        "site.yaml",
    ]
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    assert [j.log_tail for j in campaign.jobs] == [
        str(local / "canary" / "jobs" / CANARY / "attempts" / "1" / "log.tail"),
        str(tail),
    ]
    assert campaign.records == [f"canary/records/{CANARY}.json", f"records/{JOB}.json"]
    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    tail.write_text("cut short\n")
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before


def test_a_record_that_is_not_valid_stops_fetch_until_removed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record in the campaign dir that is not a valid record, such as an empty
    one, stops fetch with exit 2 and kind `validation` at `record`, naming the
    file, and changes nothing there. Once the file is removed, the next fetch
    brings the record again."""
    local, _ = _seed(tmp_path)
    _fetch(local, capsys)
    record = local / "records" / f"{JOB}.json"
    whole = record.read_bytes()
    record.write_bytes(b"")
    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}
    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "a fetched record is invalid",
            "rank": None,
            "details": [
                {
                    "loc": "record",
                    "msg": f"{record} is not a valid record; remove it and fetch again",
                }
            ],
        }
    }
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before
    record.unlink()
    assert _fetch(local, capsys) == {
        "fetched": 1,
        "skipped": 2,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert record.read_bytes() == whole


@pytest.mark.parametrize("fault", ["cut-short", "key-twice", "bad-status"])
@pytest.mark.parametrize(
    ("argv", "record"),
    [
        pytest.param(["remote", "status"], f"records/{JOB}.json", id="status"),
        pytest.param(["remote", "cancel"], f"records/{JOB}.json", id="cancel"),
        pytest.param(["report"], f"canary/records/{CANARY}.json", id="report"),
        pytest.param(["remote", "fetch"], f"canary/records/{CANARY}.json", id="fetch"),
        pytest.param(["remote", "fetch"], f"records/{JOB}.json", id="fetch-failed-job"),
    ],
)
def test_a_record_that_is_not_valid_stops_each_command_that_reads_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    record: str,
    fault: str,
) -> None:
    """Status and cancel, which read the record that the failed job's log tail
    names, and the report of the campaign, which reads the record that the
    canary's log tail names, stop with exit 2 and kind `validation` at `record`,
    naming the file, when that record is not valid, as when it is cut short,
    names a key twice, or holds an unknown status. Fetch stops the same way on
    the failed job's record, which it reads whole to decide whether the job
    turns succeeded. Of the canary's record, which no failed or lost job's log
    tail names, it reads only the scenario, teardown, and side files, so it
    stops only on the one cut short and leaves the other two as they are. Each
    exits 0 on the record as fetched."""
    local, _ = _seed(tmp_path)
    _fetch(local, capsys)
    (tmp_path / "fake" / "state" / "jobs").mkdir(parents=True)
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    assert cli.main([*argv, "--campaign", str(local), "--json"]) == 0
    capsys.readouterr()
    path = local / record
    good = path.read_bytes()
    bad = {
        "cut-short": good[:-1],
        "key-twice": good.replace(b'"run_id":', b'"run_id": "forged", "run_id":', 1),
        "bad-status": good.replace(b'"status":"ok"', b'"status":"bogus"', 1),
    }[fault]
    path.write_bytes(bad)
    expected_exit = 2
    if (
        argv == ["remote", "fetch"]
        and record == f"canary/records/{CANARY}.json"
        and fault != "cut-short"
    ):
        expected_exit = 0
    assert cli.main([*argv, "--campaign", str(local), "--json"]) == expected_exit
    doc = json.loads(capsys.readouterr().out)
    if expected_exit == 0:
        assert path.read_bytes() == bad
        return
    assert doc == {
        "error": {
            "kind": "validation",
            "message": "a fetched record is invalid",
            "rank": None,
            "details": [
                {
                    "loc": "record",
                    "msg": f"{path} is not a valid record; remove it and fetch again",
                }
            ],
        }
    }


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_fetch_refuses_an_invalid_record_that_a_failed_job_names_with_or_without_a_kept_verdict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    warm: bool,
) -> None:
    """Fetch reads whole, and refuses, an invalid record that the failed job's
    newest log tail names, both when campaign.json holds no verdict on it and
    when it holds one on an earlier copy of the file."""
    local, _ = _seed(tmp_path)
    _fetch(local, capsys)
    campaign_path = local / "campaign.json"
    campaign = Campaign.model_validate_json(campaign_path.read_bytes())
    path = local / "records" / f"{JOB}.json"
    job = next(job for job in campaign.jobs if job.job_id == JOB)
    assert job.state == "failed"
    assert [verdict.run_id for verdict in job.judged] == [path.stem]
    path.write_bytes(
        path.read_bytes().replace(b'"status":"ok"', b'"status":"bogus"', 1)
    )
    if not warm:
        jobs = [
            job.model_copy(update={"judged": []}) if job.job_id == JOB else job
            for job in campaign.jobs
        ]
        write_campaign(campaign.model_copy(update={"jobs": jobs}), campaign_path)
    record_reader = Mock(wraps=read_record)
    monkeypatch.setattr(campaign_module, "read_record", record_reader)

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "a fetched record is invalid",
            "rank": None,
            "details": [
                {
                    "loc": "record",
                    "msg": f"{path} is not a valid record; remove it and fetch again",
                }
            ],
        }
    }
    record_reader.assert_called_once_with(path)


@pytest.mark.parametrize("side_path", INVALID_SIDE_FILE_PATHS)
def test_fetch_refuses_a_local_record_that_lists_a_side_file_path_rank_0_never_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], side_path: str
) -> None:
    """A local record that lists a side file at a path that rank 0 never writes,
    each path that test_side_file_refuses_a_path_that_rank_0_never_writes
    refuses, stops fetch with exit 2 and kind `validation` at `record`, naming
    the file, and fetch changes no file. The record is the canary's, which no
    failed or lost job's log tail names, so only fetch's own read of local
    records judges it."""
    local, _ = _seed(tmp_path)
    _fetch(local, capsys)
    record = local / "canary" / "records" / f"{CANARY}.json"
    doc = json.loads(record.read_bytes())
    doc["side_files"] = [{"path": side_path, "kind": "raw", "sha256": "0" * 64}]
    record.write_text(json.dumps(doc))
    before = {p: p.read_bytes() for p in local.rglob("*") if p.is_file()}

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "a fetched record is invalid",
            "rank": None,
            "details": [
                {
                    "loc": "record",
                    "msg": f"{record} is not a valid record; remove it and fetch again",
                }
            ],
        }
    }
    assert {p: p.read_bytes() for p in local.rglob("*") if p.is_file()} == before


def test_fetch_sends_every_attempt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fetch brings the markers of every attempt, not only the newest: a
    superseded attempt that exited 3, and one that SIGKILL ended after a cancel,
    with no exit_code, each with its log tail, whose first line counts only the
    lines that start with a rank's setup start. A newest attempt that has not
    started sends nothing, not its `handle` either."""
    local, remote = _seed(tmp_path)
    attempts = remote / "jobs" / JOB / "attempts"
    (attempts / "2").mkdir()
    (attempts / "2" / "started").write_text("77\n")
    (attempts / "2" / "cancel").write_text("\n")
    (attempts / "2" / "log").write_text(
        "srun: error: node1: task 2: Killed\n"
        "prism: rank 0 setup start\n"
        "prism: rank 1 setup start\n"
        "prism: rank 0 setup end 0.010 s\n"
        "prism: rank 0 verify start\n"
        " prism: rank 2 setup start\n"
        "prism: rank x setup start\n"
    )
    (attempts / "3").mkdir()
    (attempts / "3" / "handle").write_text("78\n")
    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    here = local / "jobs" / JOB / "attempts"
    assert _files(here) == [
        "1/exit_code",
        "1/log.tail",
        "2/cancel",
        "2/log.tail",
        "2/started",
    ]
    log = (attempts / "2" / "log").read_text()
    assert (here / "2" / "log.tail").read_text() == f"ranks_started 2\n{log}"


# The log of an attempt whose launcher started two ranks, which then died of
# SIGTERM before either wrote a record, as its first line alone and whole.
DIED = (
    "prism: launching 2 ranks on node-a\n",
    (
        "prism: rank 0 setup start\nprism: rank 1 setup start\n"
        "srun: error: node-b: tasks 0-1: Terminated\n"
    ),
)
LOST = "exit 143 (SIGTERM), no record"


def _died(remote: Path, local: Path) -> Path:
    """Add attempt 2 of JOB on the cluster, started, with the first line of DIED
    as its log, and count a third attempt of JOB in the local campaign, so a
    retry replaced attempt 2. Return attempt 2's dir on the cluster."""
    attempt = remote / "jobs" / JOB / "attempts" / "2"
    attempt.mkdir()
    (attempt / "started").write_text("1002\n")
    (attempt / "log").write_text(DIED[0])
    doc = json.loads((local / "campaign.json").read_text())
    doc["jobs"][1] |= {"attempt": 3}
    (local / "campaign.json").write_text(json.dumps(doc))
    return attempt


def _second(local: Path) -> tuple[str, str | None]:
    """The outcome and reason of attempt 2 of JOB in the campaign dir `local`."""
    campaign = Campaign.model_validate_json((local / "campaign.json").read_text())
    rows = attempt_rows(local, campaign, "q1", ())
    return next(
        (r.outcome, r.reason) for r in rows if (r.job_id, r.attempt) == (JOB, 2)
    )


def _strict_text_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Model a text tool that refuses invalid UTF-8 outside the C locale."""
    real = shutil.which(tool)
    assert real is not None
    bin_dir = tmp_path / "strict-bin"
    bin_dir.mkdir()
    stub = bin_dir / tool
    stub.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys
from pathlib import Path

real = {os.path.abspath(real)!r}
argv = [real, *sys.argv[1:]]
locale = next((os.environ[k] for k in ('LC_ALL', 'LC_CTYPE', 'LANG')
               if os.environ.get(k)), 'C')
if locale in ('C', 'POSIX'):
    os.execv(real, argv)
for arg in sys.argv[1:]:
    path = Path(arg)
    if path.is_file():
        try:
            path.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            sys.exit('{tool}: Illegal byte sequence')
        os.execv(real, argv)
data = sys.stdin.buffer.read()
try:
    data.decode('utf-8')
except UnicodeDecodeError as exc:
    subprocess.run(argv, input=data[:exc.start], check=False)
    sys.exit('{tool}: Illegal byte sequence')
sys.exit(subprocess.run(argv, input=data, check=False).returncode)
"""
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")


@pytest.mark.parametrize("suffix", [b"e", b"\xe9"], ids=["ascii", "non-utf8"])
def test_fetch_keeps_old_tail_bytes_without_stale_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: bytes,
) -> None:
    """Fetch drops the stale rank count and keeps every byte of the old log lines."""
    local, remote = _seed(tmp_path)
    (remote / "records" / "x.json").unlink()
    rel = Path("jobs") / JOB / "attempts" / "1"
    attempt = remote / rel
    (attempt / "log").unlink()
    (attempt / "log").mkdir()
    tail = b"job output: caf" + suffix + b"\nstill here\n"
    (attempt / "log.tail").write_bytes(b"ranks_started 0\n" + tail)
    _strict_text_tool(tmp_path, monkeypatch, "sed")

    assert _fetch(local, capsys) == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
        "warnings": [
            (
                f"cannot read {attempt}/log into its log.tail, so the attempt keeps"
                " the log.tail an earlier fetch wrote, which may lack the log's"
                " last lines; the next fetch reads the log again"
            )
        ],
    }
    assert (local / rel / "log.tail").read_bytes() == tail
    assert (attempt / "log.tail").read_bytes() == tail


def test_concurrent_fetches_keep_each_count_with_its_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two machines fetch one campaign at once while attempt 2 of a job starts
    two ranks and dies of SIGTERM with no record. Machine A reads the log before
    the ranks start and machine B after, and A's renames after its log tail wait
    for B's stamp, so B's log tail and stamp land between A's log tail and A's
    stamp. Both campaign dirs read attempt 2 as lost, with B's count of two ranks
    and the last line of B's tail, because the count goes out in the file that
    holds the lines it was read with, and A's lacks the exit code, which A listed
    before the attempt died. The stamp left beside B's tail is A's, which names
    the log as A read it, so the next fetch reads the log again. An `mv` first on
    PATH orders the renames through FIFOs."""
    local, remote = _seed(tmp_path)
    attempt = _died(remote, local)
    other = tmp_path / "machine2" / "q1"
    shutil.copytree(local, other)
    doc = json.loads((other / "campaign.json").read_text())
    doc |= {"site": str(other / "site.yaml"), "plan": str(other / "plan.yaml")}
    (other / "campaign.json").write_text(json.dumps(doc))
    for role, d in (("A", local), ("B", other)):
        site = yaml.safe_load((d / "site.yaml").read_text())
        argv = ["env", f"ROLE={role}", "sh", "-c", 'exec "$@"', "access"]
        site["access"] = {"via": "command", "exec": argv, "workdir": str(tmp_path)}
        (d / "site.yaml").write_text(yaml.safe_dump(site))
    sync, shim = tmp_path / "sync", tmp_path / "shim"
    sync.mkdir()
    shim.mkdir()
    for name in ("A-tail", "B-stamp"):
        os.mkfifo(sync / name)
    # macOS has no GNU timeout, so each FIFO wait is bounded by an alarm, which
    # the exec keeps.
    (shim / "bounded").write_text(
        f"#!{sys.executable}\nimport os, signal, sys\n"
        "signal.alarm(int(sys.argv[1]))\nos.execvp(sys.argv[2], sys.argv[2:])\n"
    )
    (shim / "bounded").chmod(0o755)
    (shim / "mv").write_text(
        f"#!/bin/sh\nreal={shutil.which('mv')}\n"
        '[ "${2%/*}" = "$TARGET" ] || exec "$real" "$@"\n'
        "case $ROLE:${2##*/} in\n"
        "  A:log.tail) ;;\n"
        '  A:*) if mkdir "$SYNC/A-waited" 2>/dev/null; then\n'
        '    bounded 30 cat "$SYNC/B-stamp" >/dev/null; fi ;;\n'
        "esac\n"
        '"$real" "$@" || exit\n'
        "case $ROLE:${2##*/} in\n"
        f"  A:log.tail) printf %s '{DIED[1]}' >>\"$TARGET/log\"\n"
        '    echo 143 >"$TARGET/exit_code"; printf x >"$SYNC/A-tail" ;;\n'
        '  B:log.tail.stamp) bounded 30 sh -c \'printf x >"$1"\' sh "$SYNC/B-stamp" ;;\n'
        "esac\n"
    )
    (shim / "mv").chmod(0o755)
    path = os.environ["PATH"]
    monkeypatch.setenv("PATH", f"{shim}:{path}")
    monkeypatch.setenv("TARGET", str(attempt.relative_to(remote)))
    monkeypatch.setenv("SYNC", str(sync))
    started = os.open(sync / "A-tail", os.O_RDWR | os.O_NONBLOCK)
    threads = [
        threading.Thread(target=fetch_module.fetch, args=(str(d),))
        for d in (local, other)
    ]
    threads[0].start()
    select.select([started], [], [], 30)
    os.close(started)
    threads[1].start()
    for thread in threads:
        thread.join(60)
    why = "no record: srun: error: node-b: tasks 0-1: Terminated"
    tails = [
        (d / "jobs" / JOB / "attempts" / "2" / "log.tail").read_text().split("\n")[0]
        for d in (local, other)
    ]
    read = (attempt / "log.tail.stamp").read_text().split()[0]
    assert ([_second(d) for d in (local, other)], tails, read) == (
        [("lost", f"no exit code, {why}"), ("lost", f"exit 143 (SIGTERM), {why}")],
        ["ranks_started 2", "ranks_started 2"],
        str(len(DIED[0])),
    )
    monkeypatch.setenv("PATH", path)
    fetch_module.fetch(str(local))
    read = (attempt / "log.tail.stamp").read_text().split()[0]
    assert read == str(len(DIED[0] + DIED[1]))


@pytest.mark.parametrize("after", [1, 2, 3])
def test_published_count_describes_its_lines(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    after: int,
) -> None:
    """While a fetch reads the log of attempt 2, the attempt's two ranks start
    and die of SIGTERM: the log gains their lines right after the fetch's first,
    second, or third read of the log, as `awk`, `grep`, and `tail` shims first
    on PATH play. Whichever read the growth follows, the count on the first line
    of the published log.tail is the number of setup start lines below it, which
    here is the whole log as read, so a count of 0 never sits above a rank's
    setup start line."""
    local, remote = _seed(tmp_path)
    _died(remote, local)
    shim, grow, reads = tmp_path / "shim", tmp_path / "grow", tmp_path / "reads"
    shim.mkdir()
    grow.write_text(DIED[1])
    for name in ("awk", "grep", "tail"):
        (shim / name).write_text(
            f"#!/bin/sh\nlog=\nfor a; do case $a in *attempts/2/log) log=$a ;; esac; done\n"
            f'{shutil.which(name)} "$@"\nrc=$?\n'
            'if [ -n "$log" ]; then\n'
            f'  echo x >>"{reads}"\n'
            f'  if [ "$(wc -l <"{reads}")" -eq {after} ]; then\n'
            f'    cat "{grow}" >>"$log"; echo 143 >"${{log%/log}}/exit_code"\n'
            "  fi\nfi\nexit $rc\n"
        )
        (shim / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{shim}:{os.environ['PATH']}")
    _fetch(local, capsys)
    first, _, lines = (
        (local / "jobs" / JOB / "attempts" / "2" / "log.tail")
        .read_text()
        .partition("\n")
    )
    held = sum(line.endswith(" setup start") for line in lines.splitlines())
    assert first == f"ranks_started {held}"


@pytest.mark.parametrize(
    ("gave_up", "reason"),
    [
        (False, f"{LOST}: prism: launching 2 ranks on node-a"),
        (True, LOST),
    ],
    ids=["read-fails", "log-given-up"],
)
def test_unread_count_is_unknown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], gave_up: bool, reason: str
) -> None:
    """A first fetch reads the log of attempt 2 before any rank starts, and then
    two ranks start and the attempt dies of SIGTERM with no record. When the next
    fetch cannot read the log, or when the log has been moved out and the
    cluster's log.tail removed to give the log up, the campaign dir holds no
    rank count for attempt 2, so it reads as lost, never as an attempt that ran
    no benchmark code."""
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    local, remote = _seed(tmp_path)
    attempt = _died(remote, local)
    _fetch(local, capsys)
    with (attempt / "log").open("a") as log:
        log.write(DIED[1])
    (attempt / "exit_code").write_text("143\n")
    if gave_up:
        (attempt / "log").rename(tmp_path / "moved.log")
        (attempt / "log.tail").unlink()
    else:
        (attempt / "log").chmod(0)
    _fetch(local, capsys)
    assert _second(local) == ("lost", reason)


@pytest.mark.parametrize(
    ("exit_code", "expected"),
    [
        pytest.param(
            None,
            (
                "incomplete",
                "no exit code, so a rank may have started after the count was read",
            ),
            id="before-the-exit-trap",
        ),
        pytest.param("1\n", ("not_started", "no rank started"), id="exit-code"),
    ],
)
def test_fetch_tails_a_log_without_markers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    exit_code: str | None,
    expected: tuple[str, str],
) -> None:
    """The launch preamble of attempt 2 failed before it wrote `started`, so the
    attempt holds its `handle` and the log the scheduler created. Fetch brings
    that log's tail, which names the cause and counts no rank. When the batch
    script exited before its EXIT trap was set, no exit code shows that the run
    ended before a rank could start, so the report reads the attempt as
    incomplete. With the exit code that the trap writes, it reads the attempt as
    one that ran no benchmark code."""
    local, remote = _seed(tmp_path)
    attempt = remote / "jobs" / JOB / "attempts" / "2"
    attempt.mkdir()
    (attempt / "handle").write_text("1002\n")
    error = f"launch.sh: line 6: {attempt}/started: Disk quota exceeded\n"
    (attempt / "log").write_text(error)
    if exit_code is not None:
        (attempt / "exit_code").write_text(exit_code)
    doc = json.loads((local / "campaign.json").read_text())
    doc["jobs"][1] |= {"attempt": 3, "submitted": [1, 2, 3]}
    (local / "campaign.json").write_text(json.dumps(doc))
    _fetch(local, capsys)
    tail = local / "jobs" / JOB / "attempts" / "2" / "log.tail"
    assert tail.read_text() == f"ranks_started 0\n{error}"
    assert _second(local) == expected


def test_ranks_started_follows_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A started attempt with no log yet gets an empty log tail, with no count
    line, since no count can be read. Once the log is there, and again once it
    grows, the tail starts with the count of lines at which a rank starts setup.
    A tail that an earlier PRISM wrote without that line, under a stamp that
    still matches the log, gets it at the next fetch."""
    local, remote = _seed(tmp_path)
    attempt = remote / "jobs" / JOB / "attempts" / "2"
    attempt.mkdir()
    (attempt / "started").write_text("77\n")
    here = local / "jobs" / JOB / "attempts" / "2"
    setup = "prism: rank 0 setup start\n"
    restamp = 'echo "$(($(wc -c <log))) $(cksum <log.tail)" >log.tail.stamp'
    docs, tails = [], []
    for lines, earlier in ((None, False), (1, False), (2, False), (2, True)):
        if lines is not None:
            (attempt / "log").write_text(setup * lines)
        if earlier:
            (attempt / "log.tail").write_text((attempt / "log").read_text())
            subprocess.run(["sh", "-c", restamp], cwd=attempt, check=True)
        docs.append(_fetch(local, capsys))
        tails.append((attempt / "log.tail").read_text())
    first = {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    again = {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    counted = f"ranks_started 2\n{setup * 2}"
    assert docs == [first, again, again, again]
    assert tails == ["", f"ranks_started 1\n{setup}", counted, counted]
    assert (here / "log.tail").read_text() == counted


def test_fetch_nothing_finished(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A campaign with no record and no finished attempt fetches an empty stream
    and reports nothing, instead of failing on a missing tar."""
    local, remote = _seed(tmp_path)
    for sub in ("records", "jobs", "canary"):
        shutil.rmtree(remote / sub)
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }


def test_fetch_log_tail_finished_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A job cached as running that finished since the last status gets its log
    tail written but no `log_tail`, which fetch sets on succeeded and failed jobs
    only."""
    local, _ = _seed(tmp_path)
    path = local / "campaign.json"
    campaign = Campaign.model_validate_json(path.read_text())
    running = campaign.jobs[1].model_copy(update={"state": "running"})
    write_campaign(
        campaign.model_copy(update={"jobs": [campaign.jobs[0], running]}), path
    )
    _fetch(local, capsys)
    assert (local / "jobs" / JOB / "attempts" / "1" / "log.tail").is_file()
    campaign = Campaign.model_validate_json(path.read_text())
    canary_tail = local / "canary" / "jobs" / CANARY / "attempts" / "1" / "log.tail"
    assert [j.log_tail for j in campaign.jobs] == [str(canary_tail), None]


def test_fetch_side_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetch copies the side files that fit in `SIDE_CAP`, counting 2 KiB for each
    one's tar headers, reports the rest missing, counts in `deferred_side_files`
    the ones the cap left, and asks for them on the next fetch without the
    record. A side file over `MEMBER_CAP` waits and arrives like the others. A
    side file at a path that names a dir like a record stays missing, is never
    asked for, and is never counted as deferred."""
    local, remote = _seed(tmp_path)
    monkeypatch.setattr(fetch_module, "MEMBER_CAP", 2**16)
    # One byte short of the ranks file and r0-sleep.json.
    side_cap = len(b"ranks") + len(b"{}") + 2 * 2048 - 1
    monkeypatch.setattr(fetch_module, "SIDE_CAP", side_cap)
    files = {
        f"{JOB}.ranks.json.gz": b"ranks",
        f"{JOB}-selftest/r0-sleep.json": b"{}",
        f"{JOB}-selftest/r1-sleep.json": b"x" * (2**16 + 1),
        "z.json/y": b"{}",
    }
    (remote / "records" / f"{JOB}.json").write_bytes(_listing(JOB, files))
    for path, body in files.items():
        (remote / "records" / path).parent.mkdir(exist_ok=True)
        (remote / "records" / path).write_bytes(body)
    first = _fetch(local, capsys)
    assert first == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [
            f"records/{JOB}-selftest/r0-sleep.json",
            f"records/{JOB}-selftest/r1-sleep.json",
            "records/z.json/y",
        ],
        "missing_count": 3,
        "deferred_side_files": 2,
    }
    assert (local / "records" / f"{JOB}.ranks.json.gz").read_bytes() == b"ranks"
    assert _deferred(local) == (2, 0)
    monkeypatch.setattr(fetch_module, "SIDE_CAP", 2**20)
    second = _fetch(local, capsys)
    assert second == {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": ["records/z.json/y"],
        "missing_count": 1,
        "deferred_side_files": 0,
    }
    assert (local / "records" / f"{JOB}-selftest" / "r0-sleep.json").read_bytes() == (
        b"{}"
    )
    assert (local / "records" / f"{JOB}-selftest" / "r1-sleep.json").read_bytes() == (
        files[f"{JOB}-selftest/r1-sleep.json"]
    )
    assert not (local / "records" / "z.json").exists()
    assert _deferred(local) == (0, 0)


def test_a_record_that_lists_a_parent_dir_side_file_is_refused_wherever_it_loads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record that lists the side file `../outside.json`, a path rank 0 never
    writes, is refused wherever it loads. Fetched from the remote dir, it goes to
    `quarantine/` and fetch exits 0. Left in `records/` by an older fetch, it stops
    fetch, status, and cancel with exit 2 and kind `validation` at `record`, and the
    report of the campaign with exit 2 and kind `validation`, each naming the file,
    and fetch changes no file. Once the file is removed, the next fetch puts the
    record in `quarantine/`. No fetch writes `outside.json`, and the first writes no
    file outside the campaign dir and its remote dir."""
    local, remote = _seed(tmp_path)
    doc = json.loads(_listing(JOB, {"r.json": b"{}"}))
    doc["side_files"][0]["path"] = "../outside.json"
    (remote / "records" / f"{JOB}.json").write_text(json.dumps(doc))
    (remote / "outside.json").write_bytes(b"{}")
    assert _fetch(local, capsys) == {
        "fetched": 1,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [f"{JOB}.json", "x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    campaign_files = [
        "campaign.json",
        f"canary/jobs/{CANARY}/attempts/1/exit_code",
        f"canary/jobs/{CANARY}/attempts/1/log.tail",
        f"canary/records/{CANARY}.json",
        f"jobs/{JOB}/attempts/1/exit_code",
        f"jobs/{JOB}/attempts/1/log.tail",
        "plan.yaml",
        f"quarantine/{JOB}.json",
        "quarantine/x.json",
        "site.yaml",
    ]
    assert _files(local) == campaign_files
    remote_files = [f"{remote.relative_to(tmp_path)}/{p}" for p in _files(remote)]
    local_files = [f"{local.relative_to(tmp_path)}/{p}" for p in _files(local)]
    assert _files(tmp_path) == sorted(remote_files + local_files)
    record = local / "records" / f"{JOB}.json"
    record.parent.mkdir(exist_ok=True)
    (local / "quarantine" / f"{JOB}.json").rename(record)
    refused = {
        "error": {
            "kind": "validation",
            "message": "a fetched record is invalid",
            "rank": None,
            "details": [
                {
                    "loc": "record",
                    "msg": f"{record} is not a valid record; remove it and fetch again",
                }
            ],
        }
    }
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == refused
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    (tmp_path / "fake" / "state" / "jobs").mkdir(parents=True)
    monkeypatch.setenv("FAKE", str(tmp_path / "fake"))
    monkeypatch.setenv("PATH", f"{FAKESLURM}:{os.environ['PATH']}")
    for argv in (["remote", "status"], ["remote", "cancel"]):
        assert cli.main([*argv, "--campaign", str(local), "--json"]) == 2
        assert json.loads(capsys.readouterr().out) == refused
    assert cli.main(["report", "--campaign", str(local), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["details"][0]["loc"]) == (
        "validation",
        "side_files.0.path",
    )
    assert error["message"].startswith(f"invalid record {record}: ")
    record.unlink()
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 2,
        "rejected": 0,
        "quarantined": [f"{JOB}.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert _files(local) == campaign_files


def _seed_without_remote_results(root: Path) -> tuple[Path, Path]:
    local, remote = _seed(root)
    for sub in ("records", "jobs", "canary"):
        shutil.rmtree(remote / sub)
    return local, remote


def _seed_succeeded_records(root: Path, count: int) -> tuple[Path, list[Path]]:
    local, _ = _seed_without_remote_results(root)
    campaign_path = local / "campaign.json"
    campaign = Campaign.model_validate_json(campaign_path.read_bytes())
    jobs = [job.model_copy(update={"state": "succeeded"}) for job in campaign.jobs]
    jobs.extend(
        jobs[1].model_copy(update={"job_id": f"{i:012x}"})
        for i in range(count - len(jobs))
    )
    write_campaign(campaign.model_copy(update={"jobs": jobs}), campaign_path)
    paths = []
    for job in jobs:
        records = local / ("canary/records" if job.role == "canary" else "records")
        records.mkdir(parents=True, exist_ok=True)
        path = records / f"{job.job_id}.json"
        path.write_bytes(_record(job.job_id))
        paths.append(path)
    return local, paths


def test_fetch_reads_each_local_record_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetch reads each local record file once, and takes the sha256 that it
    sends for a pending record from that same read."""
    local, paths = _seed_succeeded_records(tmp_path, 3)
    pending = paths[-1]
    doc = json.loads(pending.read_bytes())
    pending.write_text(json.dumps({**doc, "teardown": "pending"}))
    reads = dict.fromkeys(paths, 0)
    read_bytes = Path.read_bytes

    def count_read(path: Path) -> bytes:
        if path in reads:
            reads[path] += 1
        return read_bytes(path)

    record_reader = Mock(wraps=read_record)
    monkeypatch.setattr(Path, "read_bytes", count_read)
    monkeypatch.setattr(campaign_module, "read_record", record_reader)
    _fetch(local, capsys)
    assert (reads, record_reader.call_count) == (dict.fromkeys(paths, 1), 0)


def test_fetch_holds_no_parsed_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each record holds a list of 50,000 ints in about 300 KB of JSON. Parsed,
    each int and its list slot take about 36 bytes, about 1.8 MB a record, so
    ten parsed records take about 18 MB, and 8 MiB leaves room to parse one at
    a time."""
    local, paths = _seed_succeeded_records(tmp_path, 10)
    values = list(range(1001, 51_001))
    for path in paths:
        record = json.loads(path.read_bytes())
        record["params"]["values"] = values
        path.write_text(json.dumps(record, separators=(",", ":")))

    def trace_fetch() -> int:
        tracemalloc.start()
        try:
            _fetch(local, capsys)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    peak = in_fork(trace_fetch)
    assert peak < 8 * 2**20


def _seed_listed_sides(
    root: Path, stem: str, files: dict[str, bytes]
) -> tuple[Path, Path]:
    local, remote = _seed_without_remote_results(root)
    (local / "records").mkdir()
    (local / "records" / f"{stem}.json").write_bytes(_listing(JOB, files))
    for name, body in files.items():
        side = remote / "records" / name
        side.parent.mkdir(parents=True, exist_ok=True)
        side.write_bytes(body)
    return local, remote


@pytest.mark.parametrize("count", [150, 3], ids=["150-gone", "3-gone"])
def test_fetch_names_the_first_100_missing_side_files_and_counts_them_all(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], count: int
) -> None:
    """Fetch counts all missing side files and lists up to 100 in sorted order.
    The cluster defers none when it has none of those files."""
    files = {
        f"{JOB}-selftest/r{i:03d}-sleep.json": b"{}" for i in reversed(range(count))
    }
    local, _ = _seed_without_remote_results(tmp_path)
    (local / "records").mkdir()
    (local / "records" / f"{JOB}.json").write_bytes(_listing(JOB, files))
    paths = [f"records/{name}" for name in files]

    doc = _fetch(local, capsys)
    assert isinstance(doc, dict)
    assert doc["missing"] == sorted(paths)[:100]
    assert doc["missing_count"] == count
    assert doc["deferred_side_files"] == 0


def test_fetch_sizes_at_most_one_batch_past_the_last_side_file_it_sends(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten 1 KiB files with 2 KiB of tar overhead each fill the 30 KiB side
    cap. With no records or markers to send, only the ten files and at most
    one more batch of eight need sizes.
    """
    _scale_fetch_caps(monkeypatch)
    monkeypatch.setattr(fetch_module, "SIDE_CAP", 30 * 2**10)
    monkeypatch.setattr(fetch_module, "SIDE_BATCH", 8)
    files = {f"{JOB}-selftest/r{i:03d}-sleep.json": b"x" * 1024 for i in range(200)}
    local, _ = _seed_listed_sides(tmp_path, JOB, files)
    real_wc = shutil.which("wc")
    assert real_wc is not None
    log = tmp_path / "wc.log"
    shim = tmp_path / "wc"
    shim.write_text(
        "#!/bin/sh\n"
        "files=0\n"
        "for arg do\n"
        '  case "$arg" in -c|--) ;; *) files=$((files + 1)) ;; esac\n'
        "done\n"
        'printf "%s\\n" "$files" >> "$PRISM_FETCH_WC_LOG"\n'
        'exec "$PRISM_FETCH_REAL_WC" "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PRISM_FETCH_WC_LOG", str(log))
    monkeypatch.setenv("PRISM_FETCH_REAL_WC", real_wc)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)

    _fetch(local, capsys)
    sent = sum((local / "records" / name).is_file() for name in files)
    assert sent == 10
    sized = sum(int(line) for line in log.read_text().splitlines())
    assert sized <= sent + 8


def test_fetch_side_files_stop_at_the_first_that_does_not_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _scale_fetch_caps(monkeypatch)
    small1, big, small2 = (f"{JOB}-selftest/r{i}-sleep.json" for i in range(3))
    files = {
        small1: b"a" * (10 * 2**10),
        big: b"b" * (125 * 2**10),
        small2: b"c" * (10 * 2**10),
    }
    local, _ = _seed_listed_sides(tmp_path, JOB, files)
    arrivals = []
    deferred = []
    missing = []
    have: set[str] = set()
    for _ in range(3):
        doc = _fetch(local, capsys)
        assert isinstance(doc, dict)
        arrived = [name for name in files if (local / "records" / name).is_file()]
        arrivals.append([name for name in arrived if name not in have])
        have.update(arrived)
        deferred.append(_deferred(local))
        missing.append(doc["missing"])

    assert arrivals == [[small1], [big], [small2]]
    assert deferred == [(2, 0), (1, 0), (0, 0)]
    assert missing == [
        [f"records/{big}", f"records/{small2}"],
        [f"records/{small2}"],
        [],
    ]


@pytest.mark.parametrize("make_link", [False, True], ids=["directory", "symlink"])
def test_fetch_offers_only_regular_files_the_walk_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], make_link: bool
) -> None:
    directory = f"{JOB}-selftest/r0-dir.json"
    symlink = f"{JOB}-selftest/r1-link.json"
    files = {directory: b"dir", symlink: b"target"}
    local, remote = _seed_listed_sides(tmp_path, JOB, files)
    (remote / "records" / directory).unlink()
    (remote / "records" / directory).mkdir()
    link = remote / "records" / symlink
    link.unlink()
    if make_link:
        target = remote / "target"
        target.write_bytes(files[symlink])
        link.symlink_to(target)

    doc = _fetch(local, capsys)
    assert isinstance(doc, dict)
    assert doc["rejected"] == 0
    assert doc["missing"] == [f"records/{directory}", f"records/{symlink}"]
    assert _deferred(local) == (0, 0)
    assert all(not (local / "records" / name).exists() for name in files)


_FETCH_PREAMBLE = (
    b"@@prism@@ begin\n"
    b"toolarge_side_files 0\n"
    b"deferred_side_files 0\n"
    b"deferred_markers 0\n"
    b"skipped 0\n"
)


def test_fetch_decodes_wrapped_base64_as_one_stream(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fetch decodes a tar whose base64 lines are 64, 75, or 76 characters long
    as one stream, and refuses a stream with a padded group before more data
    with no file changed."""
    member = f"records/{JOB}.json"
    record = _pad_record(_record(JOB), 800 * 2**10)
    encoded = base64.b64encode(_tar((member, record)).getvalue())

    def reply(data: bytes, width: int) -> bytes:
        lines = [data[i : i + width] for i in range(0, len(data), width)]
        return _FETCH_PREAMBLE + b"\n".join(lines) + b"\n@@prism@@ end 0\n"

    docs = []
    for width in (76, 64, 75):
        local, _ = _seed(tmp_path / str(width))
        _fetch_reply(local, tmp_path / "reply", reply(encoded, width))
        docs.append(_fetch(local, capsys))
        assert (local / member).read_bytes() == record
    assert (
        docs[0]
        == docs[1]
        == docs[2]
        == {
            "fetched": 1,
            "skipped": 0,
            "rejected": 0,
            "quarantined": [],
            "missing": [],
            "missing_count": 0,
            "deferred_side_files": 0,
        }
    )

    # Put a padded group just before, then as, the last group of the first 1 MiB.
    for at in (2**20 - 8, 2**20 - 4):
        root = tmp_path / f"damaged-{at}"
        local, _ = _seed(root)
        damaged = encoded[:at] + b"YQ==" + encoded[at:]
        with pytest.raises(ValueError):
            base64.b64decode(damaged, validate=True)
        _fetch_reply(local, root / "reply", reply(damaged, 64))
        before = {name: (local / name).read_bytes() for name in _files(local)}
        assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
        msg = json.loads(capsys.readouterr().out)["error"]["details"][0]["msg"]
        assert msg.startswith("the stream is not base64: ")
        assert msg.endswith("; this campaign dir is unchanged")
        assert {name: (local / name).read_bytes() for name in _files(local)} == before


@pytest.mark.parametrize(
    "output_filter",
    [
        pytest.param("cat", id="lf"),
        pytest.param(r"""awk '{ printf "%s\r\n", $0 }'""", id="crlf"),
        pytest.param(
            r"""awk 'tar { print; next } { printf "%s\r\n", $0 }"""
            " /^skipped / { tar = 1 }'",
            id="cr-only-on-preamble",
        ),
        pytest.param(
            r"""awk 'tar && !/^@/ { print substr($0, 1, 4) "\r" substr($0, 5); next }"""
            " { print } /^skipped / { tar = 1 }'",
            id="cr-inside-base64",
        ),
        pytest.param(
            r"""awk '/^@@prism@@ begin$/ { printf "noise\r" } { print }'""",
            id="cr-before-begin",
        ),
    ],
)
def test_fetch_reads_a_stream_whose_access_adds_carriage_returns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], output_filter: str
) -> None:
    """Fetch reports the same result and writes the same record bytes with LF
    throughout, CRLF throughout or through the preamble, a lone CR inside
    base64, or a lone CR before the begin line."""
    local, remote = _seed(tmp_path)
    site_path = local / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", '"$@" | ' + output_filter, "filter"],
        "workdir": site["access"]["workdir"],
    }
    site_path.write_text(yaml.safe_dump(site))

    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 0, doc
    assert doc == {
        "fetched": 2,
        "skipped": 0,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    for name in (f"records/{JOB}.json", f"canary/records/{CANARY}.json"):
        assert (local / name).read_bytes() == (remote / name).read_bytes()


def _fetch_cut_reply(
    local: Path,
    reply: Path,
    complete: tuple[str, bytes],
    partial: tuple[str, bytes],
    command: str,
) -> None:
    """Cut the reply at a base64 line break within the second member's data."""
    block = tarfile.BLOCKSIZE
    complete_data_blocks = (len(complete[1]) + block - 1) // block
    partial_data_offset = (complete_data_blocks + 2) * block
    lines_to_keep = (partial_data_offset + len(partial[1]) // 2) // 57
    lines = base64.encodebytes(_tar(complete, partial).getvalue()).splitlines(
        keepends=True
    )
    _fetch_reply(local, reply, _FETCH_PREAMBLE + b"".join(lines[:lines_to_keep]))
    site_path = local / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["access"]["exec"][2] = command
    site["access"]["timeout_s"] = 1
    site_path.write_text(yaml.safe_dump(site))


@pytest.mark.parametrize(
    ("command", "timed_out"),
    [
        pytest.param('cat "$1"; sleep 30', True, id="timeout"),
        pytest.param('cat "$1"; exit 3', False, id="cut"),
    ],
)
def test_fetch_keeps_records_that_arrive_before_the_step_times_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    timed_out: bool,
) -> None:
    local, _ = _seed(tmp_path)
    member, partial = f"records/{JOB}.json", f"canary/records/{CANARY}.json"
    record = _record(JOB)
    _fetch_cut_reply(
        local, tmp_path / "reply", (member, record), (partial, _record(CANARY)), command
    )
    before = _files(local)
    campaign = (local / "campaign.json").read_bytes()

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["details"][0] == {
        "loc": "remote.fetch",
        "msg": "kept 1 new record(s), and the markers and side files that passed "
        "fetch's checks, of the members that arrived whole before the step ended; "
        "a rerun fetches the rest",
    }
    assert error["details"][-1]["loc"] == "remote.fetch"
    if timed_out:
        assert error["details"][-1] == {
            "loc": "remote.fetch",
            "msg": "timed out after 1 s",
        }
    assert (local / "campaign.json").read_bytes() == campaign
    assert not (local / partial).exists()
    assert _files(local) == sorted([*before, member])
    assert (local / member).read_bytes() == record


def test_fetch_keeps_no_part_of_a_side_file_cut_by_a_timeout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    local, _ = _seed(tmp_path)
    name = f"{JOB}-selftest/r0-sleep.json"
    data = b"x" * (8 * 2**10)
    member, side = f"records/{JOB}.json", f"records/{name}"
    record = _listing(JOB, {name: data})
    reply = tmp_path / "reply"
    _fetch_cut_reply(local, reply, (member, record), (side, data), 'cat "$1"; sleep 30')
    before = _files(local)
    campaign = (local / "campaign.json").read_bytes()

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["details"][0] == {
        "loc": "remote.fetch",
        "msg": "kept 1 new record(s), and the markers and side files that passed "
        "fetch's checks, of the members that arrived whole before the step ended; "
        "a rerun fetches the rest",
    }
    assert error["details"][-1] == {"loc": "remote.fetch", "msg": "timed out after 1 s"}
    assert (local / "campaign.json").read_bytes() == campaign
    assert not (local / side).exists()
    assert _files(local) == sorted([*before, member])
    assert (local / member).read_bytes() == record

    _fetch_reply(local, reply, _FETCH_PREAMBLE + b"@@prism@@ end 0\n")
    doc = _fetch(local, capsys)
    assert isinstance(doc, dict)
    assert doc["missing"] == [side]


def test_fetch_counts_no_record_when_only_markers_arrive_before_a_timeout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A step that times out after a whole marker and before any whole record
    keeps the marker, writes no campaign.json, and counts 0 new records in its
    first detail."""
    local, _ = _seed(tmp_path)
    attempts = f"jobs/{JOB}/attempts/1"
    marker, tail = f"{attempts}/exit_code", f"{attempts}/log.tail"
    _fetch_cut_reply(
        local,
        tmp_path / "reply",
        (marker, b"3\n"),
        (tail, b"x" * (8 * 2**10)),
        'cat "$1"; sleep 30',
    )
    campaign = (local / "campaign.json").read_bytes()

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["details"][0] == {
        "loc": "remote.fetch",
        "msg": "kept 0 new record(s), and the markers and side files that passed "
        "fetch's checks, of the members that arrived whole before the step ended; "
        "a rerun fetches the rest",
    }
    assert error["details"][-1] == {"loc": "remote.fetch", "msg": "timed out after 1 s"}
    assert (local / marker).read_bytes() == b"3\n"
    assert not (local / tail).exists()
    assert (local / "campaign.json").read_bytes() == campaign


@final
class _UnwritableSpool:
    def __init__(self, file: IO[bytes], code: int) -> None:
        self._code = code
        self._file = file

    def write(self, data: bytes) -> int:
        raise OSError(self._code, os.strerror(self._code))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._file, name)

    def __enter__(self) -> "_UnwritableSpool":
        self._file.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._file.__exit__(exc_type, exc, traceback)


def _fail_fetch_spool(
    monkeypatch: pytest.MonkeyPatch, code: int, *, create: bool = False
) -> None:
    def fake() -> _UnwritableSpool:
        if create:
            raise OSError(code, os.strerror(code))
        return _UnwritableSpool(tempfile.TemporaryFile(), code)

    monkeypatch.setattr(
        fetch_module,
        "tempfile",
        SimpleNamespace(TemporaryFile=fake, gettempdir=tempfile.gettempdir),
    )


def _spool_error(code: int) -> str:
    return (
        f"cannot write the fetched stream to a temporary file in {tempfile.gettempdir()}: "
        f"{os.strerror(code)} ({errno.errorcode[code]}); this campaign dir is unchanged"
    )


@pytest.mark.parametrize(
    ("create", "error_code"),
    [
        pytest.param(True, errno.EACCES, id="create-EACCES"),
        pytest.param(False, errno.ENOSPC, id="write-ENOSPC"),
        pytest.param(False, errno.EIO, id="write-EIO"),
    ],
)
def test_fetch_names_the_temporary_directory_when_it_cannot_spool_the_stream(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    create: bool,
    error_code: int,
) -> None:
    """If fetch cannot create or write its spool file, it names the temporary
    directory and the errno, and leaves every campaign file unchanged."""
    local, _ = _seed(tmp_path)
    _fail_fetch_spool(monkeypatch, error_code, create=create)
    before = {name: (local / name).read_bytes() for name in _files(local)}

    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 4, doc
    assert doc == {
        "error": {
            "kind": "io_error",
            "message": "the remote step fetch failed",
            "rank": None,
            "details": [{"loc": "remote.fetch", "msg": _spool_error(error_code)}],
        }
    }
    assert {name: (local / name).read_bytes() for name in _files(local)} == before


def test_fetch_names_the_directories_python_tried_when_no_temporary_directory_is_usable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no temporary directory is usable, fetch reports the directories
    Python tried and leaves every campaign file unchanged."""
    local, _ = _seed(tmp_path)

    def none_usable() -> None:
        raise FileNotFoundError(
            errno.ENOENT, "No usable temporary directory found in ['/nonexistent']"
        )

    monkeypatch.setattr(
        fetch_module,
        "tempfile",
        SimpleNamespace(TemporaryFile=none_usable, gettempdir=none_usable),
    )
    before = {name: (local / name).read_bytes() for name in _files(local)}

    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert code == 4, doc
    assert doc == {
        "error": {
            "kind": "io_error",
            "message": "the remote step fetch failed",
            "rank": None,
            "details": [
                {
                    "loc": "remote.fetch",
                    "msg": "cannot write the fetched stream to a temporary file: "
                    "No usable temporary directory found in ['/nonexistent'] (ENOENT); "
                    "this campaign dir is unchanged",
                }
            ],
        }
    }
    assert {name: (local / name).read_bytes() for name in _files(local)} == before


def test_fetch_keeps_a_spool_error_beside_the_step_error_after_a_timeout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a step times out and fetch cannot write the tar to its spool file,
    fetch reports both errors and leaves every campaign file unchanged."""
    local, _ = _seed(tmp_path)
    _fetch_cut_reply(
        local,
        tmp_path / "reply",
        (f"records/{JOB}.json", _record(JOB)),
        (f"canary/records/{CANARY}.json", _record(CANARY)),
        'cat "$1"; sleep 30',
    )
    _fail_fetch_spool(monkeypatch, errno.ENOSPC)
    before = {name: (local / name).read_bytes() for name in _files(local)}

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["details"] == [
        {"loc": "remote.fetch", "msg": _spool_error(errno.ENOSPC)},
        {"loc": "remote.fetch", "msg": "timed out after 1 s"},
    ]
    assert {name: (local / name).read_bytes() for name in _files(local)} == before


@pytest.mark.parametrize(
    ("end", "shell", "msg"),
    [
        pytest.param(
            b"@@prism@@ end 3\n",
            'cat "$1"',
            "script ended with rc 3",
            id="ended-with-rc",
        ),
        pytest.param(b"", 'cat "$1"; exit 3', "script ended early", id="cut"),
    ],
)
def test_fetch_puts_a_spool_error_before_the_error_of_a_step_that_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    end: bytes,
    shell: str,
    msg: str,
) -> None:
    """When fetch's spool write fails before the step fails, fetch reports the
    spool error first and leaves every campaign file unchanged."""
    local, _ = _seed(tmp_path)
    reply = tmp_path / "reply"
    reply.write_bytes(_FETCH_PREAMBLE + b"A" * (2**20 + 4) + b"\n" + end)
    site_path = local / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", shell, "reply", str(reply)],
        "workdir": site["access"]["workdir"],
    }
    site_path.write_text(yaml.safe_dump(site))
    _fail_fetch_spool(monkeypatch, errno.ENOSPC)
    before = {name: (local / name).read_bytes() for name in _files(local)}

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error"
    assert error["details"] == [
        {"loc": "remote.fetch", "msg": _spool_error(errno.ENOSPC)},
        {"loc": "remote.fetch", "msg": msg},
    ]
    assert {name: (local / name).read_bytes() for name in _files(local)} == before


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"", id="nothing"),
        pytest.param(b"@@prism@@ begin\n", id="begin-only"),
        pytest.param(
            _FETCH_PREAMBLE.removesuffix(b"skipped 0\n"), id="counts-no-skipped"
        ),
        pytest.param(_FETCH_PREAMBLE + b"AB==CDEF\n", id="preamble-then-bad-base64"),
    ],
)
def test_fetch_keeps_nothing_when_the_step_times_out_before_its_preamble_ends_or_its_base64_decodes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], data: bytes
) -> None:
    """When a step times out with an incomplete preamble or invalid base64,
    fetch reports the timeout and leaves every campaign file unchanged."""
    local, _ = _seed(tmp_path)
    reply = tmp_path / "reply"
    reply.write_bytes(data)
    site_path = local / "site.yaml"
    site = yaml.safe_load(site_path.read_text())
    site["access"] = {
        "via": "command",
        "exec": ["sh", "-c", 'cat "$1"; exec sleep 30', "reply", str(reply)],
        "workdir": site["access"]["workdir"],
        "timeout_s": 1,
    }
    site_path.write_text(yaml.safe_dump(site))
    before = {name: (local / name).read_bytes() for name in _files(local)}

    assert cli.main(["remote", "fetch", "--campaign", str(local), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["details"] == [{"loc": "remote.fetch", "msg": "timed out after 1 s"}]
    assert {name: (local / name).read_bytes() for name in _files(local)} == before


def _seed_side_files_named_total(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, bytes]]:
    _scale_fetch_caps(monkeypatch)
    monkeypatch.setattr(fetch_module, "SIDE_BATCH", 4)
    names = [
        "total.ranks.json.gz",
        *(f"total-selftest/r{i}-total.json" for i in range(4)),
    ]
    sizes_kib = [12, 28, 32, 45, 2]
    files = {
        name: b"x" * (size * 2**10) for name, size in zip(names, sizes_kib, strict=True)
    }
    local, _ = _seed_listed_sides(root, "total", files)
    return local, files


def test_fetch_sizes_side_files_named_total(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first four files cost 125 KiB with tar overhead, leaving 3 KiB.
    Using their 117 KiB total for any one file changes which files fit.
    The fifth file costs 4 KiB and waits. Its size output has only one line.
    """
    local, files = _seed_side_files_named_total(tmp_path, monkeypatch)
    names = list(files)
    first = _fetch(local, capsys)
    assert isinstance(first, dict)
    assert first["missing"] == ["records/total-selftest/r3-total.json"]
    assert _deferred(local) == (1, 0)
    assert {
        name: (local / "records" / name).read_bytes()
        for name in files
        if (local / "records" / name).is_file()
    } == {name: files[name] for name in names[:4]}

    second = _fetch(local, capsys)
    assert isinstance(second, dict)
    assert second["missing"] == []
    assert _deferred(local) == (0, 0)
    assert (local / "records/total-selftest/r3-total.json").read_bytes() == files[
        names[4]
    ]


def test_fetch_prints_the_side_files_the_cluster_deferred(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """When only four of five side files fit, the fetch document reports the
    one side file the cluster deferred."""
    local, _ = _seed_side_files_named_total(tmp_path, monkeypatch)

    doc = _fetch(local, capsys)
    assert isinstance(doc, dict)
    deferred, _ = _deferred(local)
    assert deferred == 1
    assert doc["deferred_side_files"] == deferred


@pytest.mark.parametrize(
    ("root", "job"),
    [("records", JOB), ("canary/records", CANARY)],
    ids=["records", "canary"],
)
def test_fetch_writes_side_files_when_records_sit_on_another_filesystem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], root: str, job: str
) -> None:
    """Fetch installs raw and ranks side files through a records symlink to
    another filesystem and removes its temporary files."""
    shm = Path("/dev/shm")
    if not shm.is_dir() or not os.access(shm, os.W_OK | os.X_OK):
        pytest.skip("/dev/shm is not a writable directory")
    if shm.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("/dev/shm and tmp_path are on the same filesystem")

    local, remote = _seed(tmp_path)
    local_records = local / root
    local_records.parent.mkdir(exist_ok=True)
    other = Path(tempfile.mkdtemp(dir=shm))
    try:
        local_records.symlink_to(other, target_is_directory=True)
        files = {
            f"{job}-selftest/r0-sleep.json": b"raw" * 1024,
            f"{job}.ranks.json.gz": b"ranks" * 1024,
        }
        remote_records = remote / root
        (remote_records / f"{job}.json").write_bytes(_listing(job, files))
        for name, body in files.items():
            side = remote_records / name
            side.parent.mkdir(exist_ok=True)
            side.write_bytes(body)

        doc = _fetch(local, capsys)
        assert isinstance(doc, dict)
        assert doc["missing"] == []
        for name, body in files.items():
            assert (local_records / name).read_bytes() == body
        assert not list(local.rglob("*.tmp"))
        assert not list(other.rglob("*.tmp"))
    finally:
        shutil.rmtree(other)


def test_fetch_past_the_stream_cap_converges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Records the campaign dir lacks go under the stream cap, in order, then the
    markers it lacks, and the ones that do not fit are deferred to the next fetch,
    so a campaign dir that lacks more records than one fetch may carry fills in
    over a few fetches instead of failing every one at `FETCH_MAX_BYTES`. Every
    cap is scaled by 1/1024, so the 24 records of 12 KiB stand for 288 MiB. The
    first fetch brings 17 of them, `x.json`, and the canary's record, then one of
    the 4 markers, and defers 7 records and 3 markers."""
    local, remote = _seed(tmp_path)
    for name, cap in (("MEMBER_CAP", 16), ("STREAM_CAP", 256), ("SIDE_CAP", 128)):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)
    monkeypatch.setattr(fetch_module, "FETCH_MAX_BYTES", 358 * 2**10)
    for i in range(24):
        (remote / "records" / f"big{i:02}.json").write_bytes(b"x" * 12 * 2**10)
    landed, deferred = [], []
    for _ in range(3):
        doc = _fetch(local, capsys)
        assert isinstance(doc, dict)
        landed.append(len(doc["quarantined"]))
        deferred.append(_deferred(local))
    assert (landed, deferred) == ([18, 7, 0], [(7, 3), (0, 0), (0, 0)])
    assert sorted(p.name for p in (local / "quarantine").glob("big*.json")) == [
        f"big{i:02}.json" for i in range(24)
    ]


def test_fetch_side_files_after_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Side files get only the stream bytes that the records and markers leave, so
    records near the stream cap still fetch and the side files wait in `missing`
    for the next fetch, which `deferred_side_files` counts. Every cap is scaled
    by 1/1024. The listing record's name
    holds `-`s, as a run id does, so the cluster must find a raw file's record at
    the last `-` of its dir."""
    local, remote = _seed(tmp_path)
    for name, cap in (("MEMBER_CAP", 16), ("STREAM_CAP", 256), ("SIDE_CAP", 128)):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)
    monkeypatch.setattr(fetch_module, "FETCH_MAX_BYTES", 358 * 2**10)
    for i in range(10):
        (remote / "records" / f"big{i}.json").write_bytes(b"x" * 15 * 2**10)
    run = f"selftest.sleep-{JOB}-0"
    files = {f"{run}-selftest/r{i}-a.json": b"y" * 15 * 2**10 for i in range(9)}
    (remote / "records" / f"{run}.json").write_bytes(_listing(JOB, files))
    (remote / "records" / f"{run}-selftest").mkdir()
    for path, body in files.items():
        (remote / "records" / path).write_bytes(body)
    first = _fetch(local, capsys)
    assert first == {
        "fetched": 3,
        "skipped": 0,
        "rejected": 0,
        "quarantined": [*(f"big{i}.json" for i in range(10)), "x.json"],
        "missing": [f"records/{run}-selftest/r{i}-a.json" for i in range(3, 9)],
        "missing_count": 6,
        "deferred_side_files": 6,
    }
    assert _deferred(local) == (6, 0)
    second = _fetch(local, capsys)
    assert second == {
        "fetched": 0,
        "skipped": 14,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    for path, body in files.items():
        assert (local / "records" / path).read_bytes() == body
    assert _deferred(local) == (0, 0)


def test_fetch_sends_no_side_file_while_a_record_waits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A waiting record defers both a requested side file and one beside a sent
    record. The fillers and sent record cost 228 KiB of 256 KiB, leaving 28 KiB
    for the markers and two 4 KiB side-file costs while the waiting record needs
    42 KiB.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    remote_records = remote / "records"
    (remote_records / "x.json").unlink()
    fillers = [f"big{i:02}.json" for i in range(12)]
    for name in fillers:
        (remote_records / name).write_bytes(b"x" * 16 * 2**10)

    wanted, beside = f"{JOB}.ranks.json.gz", "a.ranks.json.gz"
    wanted_data, beside_data = b"w" * 2**11, b"b" * 2**11
    held = _listing(JOB, {wanted: wanted_data})
    (local / "records").mkdir()
    for root in (local, remote):
        (root / "records" / f"{JOB}.json").write_bytes(held)
    (remote_records / "a.json").write_bytes(
        _pad_record(_listing(JOB, {beside: beside_data}), 10 * 2**10)
    )
    (remote_records / wanted).write_bytes(wanted_data)
    (remote_records / beside).write_bytes(beside_data)
    waiting = f"canary/records/{CANARY}.json"
    waiting_data = _pad_record(_record(CANARY), 40 * 2**10)
    (remote / waiting).write_bytes(waiting_data)

    assert _fetch(local, capsys) == {
        "fetched": 1,
        "skipped": 1,
        "rejected": 0,
        "quarantined": fillers,
        "missing": [f"records/{wanted}", f"records/{beside}"],
        "missing_count": 2,
        "deferred_side_files": 3,
    }
    assert not (local / waiting).exists()
    assert not (local / "records" / wanted).exists()
    assert not (local / "records" / beside).exists()
    assert _deferred(local) == (3, 0)

    assert _fetch(local, capsys) == {
        "fetched": 1,
        "skipped": 14,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert (local / waiting).read_bytes() == waiting_data
    assert (local / "records" / wanted).read_bytes() == wanted_data
    assert (local / "records" / beside).read_bytes() == beside_data
    assert _deferred(local) == (0, 0)


@pytest.mark.parametrize(
    ("final", "expected"),
    [
        pytest.param(
            False, [(0, 4, (2, 0)), (0, 4, (0, 0)), (0, 4, (0, 0))], id="pending"
        ),
        pytest.param(
            True, [(0, 4, (2, 0)), (1, 3, (5, 0)), (0, 4, (0, 0))], id="final"
        ),
    ],
)
def test_fetch_side_files_of_a_pending_record(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    final: bool,
    expected: list[tuple[int, int, tuple[int, int]]],
) -> None:
    """A record whose teardown stays `pending`, as after a time limit in teardown,
    still gets every side file: fetch sends the record's sha256, the cluster skips
    its unchanged copy and counts it in `skipped`, and fetch asks for the side
    files that the campaign dir lacks, so each arrives once and
    `deferred_side_files` falls to 0. When rank 0 writes the final record after
    the first fetch, the second brings it in place of the pending copy, then
    offers the two side files still missing and then the record's other side
    files, each once, so the side cap leaves 5 that the campaign dir holds, and
    the third fetch asks for none. Every cap is scaled by 1/1024, so 7 of the
    15 KiB side files, 17,408 bytes each with their tar headers, fill the 128 KiB
    side cap. Each step of `expected` is `(fetched, skipped, deferred)`."""
    local, remote = _seed(tmp_path)
    _fetch(local, capsys)
    for name, cap in (("MEMBER_CAP", 16), ("STREAM_CAP", 256), ("SIDE_CAP", 128)):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)
    monkeypatch.setattr(fetch_module, "FETCH_MAX_BYTES", 358 * 2**10)
    run = f"selftest.sleep-{JOB}-1"
    files = {
        f"{run}-selftest/r{i:02}-a.json": bytes([65 + i]) * 15 * 2**10
        for i in range(12)
    }
    doc = json.loads(_listing(JOB, files))
    for root, held in ((remote, files), (local, dict(list(files.items())[:3]))):
        (root / "records" / f"{run}.json").write_text(
            json.dumps({**doc, "teardown": "pending"})
        )
        (root / "records" / f"{run}-selftest").mkdir()
        for path, body in held.items():
            (root / "records" / path).write_bytes(body)
    docs, seen = [], []
    for i in range(3):
        if final and i == 1:
            (remote / "records" / f"{run}.json").write_text(
                json.dumps({**doc, "teardown": "done"})
            )
        docs.append(_fetch(local, capsys))
        assert isinstance(docs[-1], dict)
        seen.append((docs[-1]["fetched"], docs[-1]["skipped"], _deferred(local)))
    left = [f"records/{run}-selftest/r{i}-a.json" for i in (10, 11)]
    assert seen == expected
    assert docs == [
        {
            "fetched": fetched,
            "skipped": skipped,
            "rejected": 0,
            "quarantined": [],
            "missing": missing,
            "missing_count": missing_count,
            "deferred_side_files": deferred_sides,
        }
        for (fetched, skipped, (deferred_sides, _)), (missing, missing_count) in zip(
            expected, [(left, 2), ([], 0), ([], 0)], strict=True
        )
    ]
    for path, body in files.items():
        assert (local / "records" / path).read_bytes() == body


@pytest.mark.integration
def test_fetch_markers_past_the_stream_cap_converge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers go under the stream cap after the records, and fetch sends the
    sha256 of each marker it holds, so the cluster sends only the markers that the
    campaign dir lacks or holds with other bytes. Markers that pass the stream
    cap, as after a rebuild on a new machine, then fill the campaign dir over a
    few fetches instead of failing each at `FETCH_MAX_BYTES`, a deferred log tail
    that changes between fetches arrives in its newest bytes, and a fetch once all
    are held sends nothing. Every cap is scaled by 1/1024. Each of 24 attempts
    holds a log tail of its 16-byte count line and 200 lines of 81 bytes, so its
    exit code and log tail cost 2,050 and 18,264 bytes with their tar headers.
    After the 3 records, 15,148 bytes with theirs, 12 attempts fit in the 256 KiB
    stream cap and the log tail of a 13th does not, so the first fetch defers it
    and every marker after it, 26 of the 50, attempt 9's among them, and brings
    no attempt's exit code while its log tail waits. The second brings the rest. It
    starts sh children and took 1.5 s or more in each of two local 2-CPU runs, so it
    runs with the integration tests."""
    local, remote = _seed(tmp_path)
    for name, cap in (("MEMBER_CAP", 16), ("STREAM_CAP", 256), ("SIDE_CAP", 128)):
        monkeypatch.setattr(fetch_module, name, cap * 2**10)
    monkeypatch.setattr(fetch_module, "FETCH_MAX_BYTES", 358 * 2**10)
    attempts = remote / "jobs" / JOB / "attempts"
    line = "x" * 80 + "\n"
    for n in range(1, 25):
        (attempts / str(n)).mkdir(exist_ok=True)
        (attempts / str(n) / "exit_code").write_text("3\n")
        (attempts / str(n) / "log").write_text(line * 250)
    here = local / "jobs" / JOB / "attempts"
    docs, deferred, alone = [], [], []
    for i in range(3):
        if i == 1:
            with (attempts / "9" / "log").open("a") as log:
                log.write("y" * 80 + "\n")
        docs.append(_fetch(local, capsys))
        deferred.append(_deferred(local))
        alone += [
            (i, n)
            for n in range(1, 25)
            if (here / str(n) / "exit_code").exists()
            and not (here / str(n) / "log.tail").exists()
        ]
    again = {
        "fetched": 0,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    first = {**again, "fetched": 2, "skipped": 0, "quarantined": ["x.json"]}
    assert (docs, deferred, alone) == (
        [first, again, again],
        [(0, 26), (0, 0), (0, 0)],
        [],
    )
    for n in range(1, 25):
        tail = line * 200 if n != 9 else line * 199 + "y" * 80 + "\n"
        markers = [(here / str(n) / m).read_text() for m in MARKERS]
        assert markers == ["3\n", f"ranks_started 0\n{tail}"], n
    monkeypatch.setattr(fetch_module, "FETCH_MAX_BYTES", 8 * 2**10)
    assert _fetch(local, capsys) == again


@pytest.mark.parametrize(
    ("count", "first_deferred"),
    [pytest.param(2, 3, id="few-paths"), pytest.param(32, 33, id="many-paths")],
)
def test_fetch_deferral_counts_fit_the_output_cap(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    first_deferred: int,
) -> None:
    """The first record costs 260,096 + 2,048 bytes, so the second waits.
    Its tar uses 359,659 bytes as base64 with line breaks. A 259-byte
    `deferred` line per waiting side file would push that past the
    366,592-byte cap at 32 files and not at 2. All 32 side files cost
    65,568 bytes and fit the next fetch.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    _fetch(local, capsys)
    stem = "a" * 111
    member = f"records/{stem}.json"
    waiting = "records/zz-waits.json"
    files = {
        f"{stem}-selftest/r{i:02d}-{'b' * 111}.json": bytes([i]) for i in range(count)
    }
    large_record = _pad_record(_listing(JOB, files), 260_096)
    waiting_record = _record(JOB, 2)
    (remote / member).write_bytes(large_record)
    (remote / waiting).write_bytes(waiting_record)
    (remote / "records" / f"{stem}-selftest").mkdir()
    for path, data in files.items():
        (remote / "records" / path).write_bytes(data)

    argv = ["remote", "fetch", "--campaign", str(local), "--json"]
    exits, docs, deferred, landed = [], [], [], []
    for _ in range(2):
        code = cli.main(argv)
        doc = json.loads(capsys.readouterr().out)
        exits.append((code, doc.get("error")))
        docs.append(doc)
        deferred.append(_deferred(local))
        landed.append((local / waiting).is_file())

    assert exits == [(0, None), (0, None)], exits
    assert docs == [
        {
            "fetched": 1,
            "skipped": 3,
            "rejected": 0,
            "quarantined": [],
            "missing": [f"records/{path}" for path in files],
            "missing_count": count,
            "deferred_side_files": first_deferred,
        },
        {
            "fetched": 1,
            "skipped": 4,
            "rejected": 0,
            "quarantined": [],
            "missing": [],
            "missing_count": 0,
            "deferred_side_files": 0,
        },
    ]
    assert (deferred, landed) == ([(first_deferred, 0), (0, 0)], [False, True])
    assert (local / member).read_bytes() == large_record
    assert (local / waiting).read_bytes() == waiting_record
    for path, data in files.items():
        assert (local / "records" / path).read_bytes() == data


@pytest.mark.parametrize("size", [16_383, 16_385], ids=["under-member", "over-member"])
def test_fetch_side_file_over_marker_cap_fits_side_room(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """A side file one byte under or over the 16,384-byte marker cap costs
    18,431 or 18,433 bytes, within the 131,072-byte side cap, so it goes on the
    first fetch.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    side = f"{JOB}.ranks.json.gz"
    path = f"records/{side}"
    data = b"s" * size
    record = _listing(JOB, {side: data})
    (remote / "records" / f"{JOB}.json").write_bytes(record)
    (remote / path).write_bytes(data)

    docs, deferred, landed = [], [], []
    for _ in range(2):
        docs.append(_fetch(local, capsys))
        deferred.append(_deferred(local))
        landed.append((local / path).read_bytes() if (local / path).is_file() else None)

    assert docs == [
        {
            "fetched": 2,
            "skipped": 0,
            "rejected": 0,
            "quarantined": ["x.json"],
            "missing": [],
            "missing_count": 0,
            "deferred_side_files": 0,
        },
        {
            "fetched": 0,
            "skipped": 3,
            "rejected": 0,
            "quarantined": [],
            "missing": [],
            "missing_count": 0,
            "deferred_side_files": 0,
        },
    ]
    assert deferred == [(0, 0), (0, 0)]
    assert landed == [data, data]
    assert (local / "records" / f"{JOB}.json").read_bytes() == record


@pytest.mark.parametrize(
    ("size", "arrived", "deferred_sides"),
    [
        pytest.param(16_383, [8, 10, 10], [2, 0, 0], id="fits-side-cap"),
        pytest.param(250_000, [8, 9, 10], [2, 1, 0], id="fits-alone"),
    ],
)
def test_fetch_side_file_goes_alone_with_a_growing_log_tail(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    size: int,
    arrived: list[int],
    deferred_sides: list[int],
) -> None:
    """Eight files of 14 KiB plus 2 KiB each fill 128 KiB on the first fetch.
    On the second, 250,000 + 2,048 bytes fit the 262,144-byte stream with
    the new 24-byte tail and its 2,048 bytes. The tenth file costs 2,052
    bytes and waits for the third fetch even though it also fits the stream.
    A 16,383-byte ninth file fits the side cap with the tenth on the second.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    attempt = f"jobs/{JOB}/attempts/1"
    (remote / attempt / "log").write_bytes(b"")
    _fetch(local, capsys)
    files = {
        f"growing-selftest/r{i:02d}-a.json": bytes([65 + i]) * 14 * 2**10
        for i in range(8)
    }
    files["growing-selftest/r08-a.json"] = b"B" * size
    files["growing-selftest/r09-a.json"] = b"last"
    record = _listing(JOB, files)
    (remote / "records/growing.json").write_bytes(record)
    (remote / "records/growing-selftest").mkdir()
    for name, data in files.items():
        (remote / "records" / name).write_bytes(data)

    docs, deferred, tails, held = [], [], [], []
    for log in (b"one\n", b"two\n", b"three\n"):
        with (remote / attempt / "log").open("ab") as file:
            file.write(log)
        docs.append(_fetch(local, capsys))
        deferred.append(_deferred(local))
        tails.append((local / attempt / "log.tail").read_bytes())
        held.append(
            {
                name: path.read_bytes()
                for name in files
                if (path := local / "records" / name).is_file()
            }
        )

    assert docs == [
        {
            "fetched": fetched,
            "skipped": skipped,
            "rejected": 0,
            "quarantined": [],
            "missing": [f"records/{name}" for name in list(files)[kept:]],
            "missing_count": waiting,
            "deferred_side_files": waiting,
        }
        for (fetched, skipped), kept, waiting in zip(
            [(1, 3), (0, 4), (0, 4)], arrived, deferred_sides, strict=True
        )
    ]
    assert deferred == [(count, 0) for count in deferred_sides]
    assert tails == [
        b"ranks_started 0\none\n",
        b"ranks_started 0\none\ntwo\n",
        b"ranks_started 0\none\ntwo\nthree\n",
    ]
    assert held == [dict(list(files.items())[:kept]) for kept in arrived]
    assert (local / "records/growing.json").read_bytes() == record


def _side_size_warning(remote: Path, path: str, size: int) -> str:
    return (
        f"{remote}/{path} holds {size} bytes, more than the 260096 bytes that one "
        "fetch carries, so no fetch brings it; it stays missing"
    )


def _side_count_warning(remote: Path, count: int) -> str:
    return (
        f"{remote} holds {count} more side files over the 260096 bytes that one "
        "fetch carries, so no fetch brings them; they stay missing"
    )


@pytest.mark.parametrize(
    ("count", "size", "first_arrived", "first_deferred", "first_missing_count"),
    [
        pytest.param(1, 0, 1, 0, 0, id="one-fits"),
        pytest.param(1, 260_097, 0, 0, 1, id="one-too-large"),
        pytest.param(103, 0, 64, 40, 40, id="all-fit"),
        pytest.param(103, 260_097, 0, 0, 103, id="warning-limit"),
    ],
)
def test_fetch_warns_about_unfetchable_side_files_in_offer_order(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    size: int,
    first_arrived: int,
    first_deferred: int,
    first_missing_count: int,
) -> None:
    """A sparse file costs 260,097 + 2,048 bytes, one byte too many.
    The first 100 of 103 get names. The count warning covers the last three.
    Empty files cost 2,048 bytes each. Sixty-four use all 131,072 bytes of
    the side cap, so the other 39 and the 2,050-byte good file wait one fetch.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    listing = "records/sized.json"
    names = [f"sized-selftest/r{i:03d}-a.json" for i in reversed(range(count))]
    good = "sized.ranks.json.gz"
    zeros = bytes(size)
    record = _listing(JOB, {**dict.fromkeys(names, zeros), good: b"ok"})
    (local / "records").mkdir()
    for root in (local, remote):
        (root / listing).write_bytes(record)
    (remote / "records/sized-selftest").mkdir()
    for name in names:
        with (remote / "records" / name).open("wb") as file:
            file.truncate(size)
    (remote / "records" / good).write_bytes(b"ok")

    campaign_path = local / "campaign.json"
    campaign = Campaign.model_validate_json(campaign_path.read_bytes())
    write_campaign(
        campaign.model_copy(
            update={
                "jobs": [
                    j.model_copy(update={"state": "succeeded"}) for j in campaign.jobs
                ]
            }
        ),
        campaign_path,
    )
    (remote / f"jobs/{JOB}/attempts/1/exit_code").write_bytes(b"0\n")

    docs, deferred, held, actions = [], [], [], []
    for _ in range(2):
        docs.append(_fetch(local, capsys))
        deferred.append(_deferred(local))
        held.append(
            {
                name: path.read_bytes()
                for name in [*names, good]
                if (path := local / "records" / name).is_file()
            }
        )
        campaign = Campaign.model_validate_json(campaign_path.read_bytes())
        actions.append(
            next_action(campaign, 540, bundle_ready=True, allowed=None)["argv"]
        )

    warnings = []
    if size:
        warnings = [
            _side_size_warning(remote, f"records/{name}", 260_097)
            for name in names[:100]
        ]
        if count == 103:
            warnings.append(_side_count_warning(remote, 3))
    first_missing = [f"records/{name}" for name in reversed(names[first_arrived:])]
    if first_deferred:
        first_missing.append(f"records/{good}")
    first = {
        "fetched": 2,
        "skipped": 1,
        "rejected": 0,
        "quarantined": ["x.json"],
        "missing": first_missing[:100],
        "missing_count": first_missing_count,
        "deferred_side_files": first_deferred,
    }
    second = {
        "fetched": 0,
        "skipped": 4,
        "rejected": 0,
        "quarantined": [],
        "missing": first_missing[:100] if size else [],
        "missing_count": first_missing_count if size else 0,
        "deferred_side_files": 0,
    }
    if warnings:
        first["warnings"] = second["warnings"] = warnings
    assert docs == [first, second]
    assert deferred == [(first_deferred, 0), (0, 0)]
    first_held = dict.fromkeys(names[:first_arrived], b"")
    if not first_deferred:
        first_held[good] = b"ok"
    assert held == [
        first_held,
        {**dict.fromkeys([] if size else names, b""), good: b"ok"},
    ]
    report = ["prism", "report", "--campaign", str(local), "--json"]
    fetch = ["prism", "remote", "fetch", "--campaign", str(local), "--json"]
    assert actions == [fetch if first_deferred else report, report]


def test_fetch_accepts_live_counts_before_the_tar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 260,096-byte record plus 2,048 bytes leaves no room for one changed
    marker. The first reply defers only that marker. The second brings it.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    _fetch(local, capsys)
    member = "records/full.json"
    record = _pad_record(_record(JOB, 2), 260_096)
    (remote / member).write_bytes(record)
    attempt = f"jobs/{JOB}/attempts/1"
    tail = local / attempt / "log.tail"
    before = tail.read_bytes()
    (remote / attempt / "log").write_bytes(b"done\n")

    assert _fetch(local, capsys) == {
        "fetched": 1,
        "skipped": 3,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert _deferred(local) == (0, 1)
    assert (local / member).read_bytes() == record
    assert tail.read_bytes() == before
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 4,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 0,
    }
    assert _deferred(local) == (0, 0)
    assert tail.read_bytes() == b"ranks_started 0\ndone\n"


def test_fetch_reads_side_file_warnings_and_deferral_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 262,144-byte stream leaves 260,096 bytes for one file. Two
    named side files exceed that bound. The count covers three more.
    """
    local, remote = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    _fetch_reply(
        local,
        tmp_path / "reply",
        b"@@prism@@ begin\n"
        b"toolarge 260097 records/r.ranks.json.gz\n"
        b"toolarge 262144 canary/records/c-selftest/r0-a.json\n"
        b"toolarge 260096 records/fits.ranks.json.gz\n"
        b"toolarge +260097 records/plus.ranks.json.gz\n"
        b"toolarge 260097 records/../escape.ranks.json.gz\n"
        b"toolarge 260097 canary/records/caf\xc3\xa9.ranks.json.gz\n"
        b"toolarge_side_files 5\n"
        b"deferred_side_files 7\n"
        b"deferred_markers 11\n"
        b"skipped 13\n"
        b"@@prism@@ end 0\n",
    )
    assert _fetch(local, capsys) == {
        "fetched": 0,
        "skipped": 13,
        "rejected": 0,
        "quarantined": [],
        "missing": [],
        "missing_count": 0,
        "deferred_side_files": 7,
        "warnings": [
            _side_size_warning(remote, "records/r.ranks.json.gz", 260_097),
            _side_size_warning(remote, "canary/records/c-selftest/r0-a.json", 262_144),
            _side_count_warning(remote, 3),
        ],
    }
    assert _deferred(local) == (7, 11)
    assert _files(local) == ["campaign.json", "plan.yaml", "site.yaml"]


@pytest.mark.parametrize(
    ("index", "replacement", "message"),
    [
        pytest.param(
            0,
            b"",
            "the toolarge_side_files line holds no number: deferred_side_files 7",
            id="missing-toolarge-side-files",
        ),
        pytest.param(
            0,
            b"toolarge_side_files x\n",
            "the toolarge_side_files line holds no number: toolarge_side_files x",
            id="bad-toolarge-side-files",
        ),
        pytest.param(
            1,
            b"",
            "the deferred_side_files line holds no number: deferred_markers 11",
            id="missing-deferred-side-files",
        ),
        pytest.param(
            1,
            b"deferred_side_files x\n",
            "the deferred_side_files line holds no number: deferred_side_files x",
            id="bad-deferred-side-files",
        ),
        pytest.param(
            2,
            b"",
            "the deferred_markers line holds no number: skipped 0",
            id="missing-deferred-markers",
        ),
        pytest.param(
            2,
            b"deferred_markers x\n",
            "the deferred_markers line holds no number: deferred_markers x",
            id="bad-deferred-markers",
        ),
    ],
)
def test_fetch_refuses_a_missing_or_invalid_count_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    index: int,
    replacement: bytes,
    message: str,
) -> None:
    """The error quotes the line after a missing count line, or the damaged
    count line itself. The 260,097-byte record would leave a note and the tar
    would change a marker if fetch used the reply.
    """
    local, _ = _seed(tmp_path)
    _scale_fetch_caps(monkeypatch)
    _fetch(local, capsys)
    counts = [
        b"toolarge_side_files 0\n",
        b"deferred_side_files 7\n",
        b"deferred_markers 11\n",
    ]
    counts[index] = replacement
    marker = f"jobs/{JOB}/attempts/1/exit_code"
    payload = base64.encodebytes(_tar((marker, b"0\n")).getvalue())
    _fetch_reply(
        local,
        tmp_path / "reply",
        b"@@prism@@ begin\n"
        b"toolarge 260097 records/oversized.json\n"
        + b"".join(counts)
        + b"skipped 0\n"
        + payload
        + b"@@prism@@ end 0\n",
    )
    before = {p: p.read_bytes() if p.is_file() else None for p in local.rglob("*")}

    code = cli.main(["remote", "fetch", "--campaign", str(local), "--json"])
    doc = json.loads(capsys.readouterr().out)

    assert {
        p: p.read_bytes() if p.is_file() else None for p in local.rglob("*")
    } == before
    assert (code, doc) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step fetch failed",
                "rank": None,
                "details": [{"loc": "remote.fetch", "msg": message}],
            }
        },
    )


@pytest.mark.parametrize(
    "size", [16_383, 20_480, 260_096], ids=["under-member", "over-member", "at-bound"]
)
def test_extract_stream_writes_listed_side_files_up_to_the_stream_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """The 262,144-byte stream leaves 260,096 bytes after 2,048 bytes for tar
    headers. All three listed files fit, including the two over 16,384.
    """
    _scale_fetch_caps(monkeypatch)
    name = "records/r-selftest/r0-a.json"
    data = b"s" * size
    wanted = {name: hashlib.sha256(data).hexdigest()}
    assert extract_stream(_tar((name, data)), tmp_path, {JOB}, wanted=wanted) == {
        "fetched": 0,
        "rejected": 0,
        "quarantined": [],
    }
    assert _files(tmp_path) == [name]
    assert (tmp_path / name).read_bytes() == data


@pytest.mark.parametrize(
    ("name", "size", "listed", "limit"),
    [
        pytest.param(
            "records/r-selftest/r0-a.json",
            260_097,
            True,
            "260096 bytes",
            id="side-file",
        ),
        pytest.param(
            f"jobs/{JOB}/attempts/1/log.tail", 16_385, False, "16 MiB", id="marker"
        ),
        pytest.param(
            "records/r-selftest/r0-a.json", 16_385, False, "16 MiB", id="unlisted"
        ),
    ],
)
def test_extract_stream_refuses_oversized_headers_without_member_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    size: int,
    listed: bool,
    limit: str,
) -> None:
    """The listed file is one byte past 262,144 minus 2,048. The marker
    and unlisted file are one byte past 16,384. The tar has only a header.
    """
    _scale_fetch_caps(monkeypatch)
    header = tarfile.TarInfo(name)
    header.size = size
    wanted = {name: "a" * 64} if listed else {}
    with pytest.raises(ScenarioError) as err:
        extract_stream(io.BytesIO(header.tobuf()), tmp_path, {JOB}, wanted=wanted)
    assert (err.value.kind.exit_code, err.value.kind.value) == (4, "io_error")
    assert err.value.details == [
        {"loc": "remote.fetch", "msg": f"member {name} exceeds {limit}"}
    ]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("size", "local_copy", "matches"),
    [
        pytest.param(64 * 2**10, "different", True, id="small-replacement"),
        pytest.param(8 * 2**20, "absent", True, id="new"),
        pytest.param(8 * 2**20, "identical", True, id="identical"),
        pytest.param(8 * 2**20, "different", True, id="replace"),
        pytest.param(64 * 2**10, "larger", True, id="replace-large-local-copy"),
        pytest.param(8 * 2**20, "absent", False, id="wrong-digest"),
    ],
)
def test_extract_stream_copies_and_hashes_side_files_in_chunks(
    tmp_path: Path, size: int, local_copy: str, matches: bool
) -> None:
    """An 8 MiB member or local copy fits below the 16 MiB marker cap. The
    4 MiB bound on the traced peak leaves room for 1 MiB chunks and tar
    buffers. A 64 KiB member over an 8 MiB local copy passes the bound only if
    fetch does not read the local copy whole.
    The trace starts after the test builds the stream, so the bound covers what
    extraction allocates beyond the stream it reads.
    """
    name = "records/r.ranks.json.gz"
    path = tmp_path / name
    data = b"a" * size
    stream = _tar((name, data))
    wanted = {name: hashlib.sha256(data if matches else b"different").hexdigest()}
    previous_inode = None
    if local_copy != "absent":
        path.parent.mkdir()
        old = data
        if local_copy == "different":
            old = data[:-1] + b"b"
        elif local_copy == "larger":
            old = b"b" * (8 * 2**20)
        path.write_bytes(old)
        previous_inode = path.stat().st_ino

    def traced() -> tuple[fetch_module.Extracted, int]:
        tracemalloc.start()
        try:
            result = extract_stream(stream, tmp_path, {JOB}, wanted=wanted)
            return result, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    result, peak = in_fork(traced)
    if matches:
        assert result == {"fetched": 0, "rejected": 0, "quarantined": []}
        assert _files(tmp_path) == [name]
        assert path.read_bytes() == data
        if previous_inode is not None:
            assert (path.stat().st_ino == previous_inode) == (local_copy == "identical")
    else:
        assert result == {"fetched": 0, "rejected": 1, "quarantined": []}
        assert _files(tmp_path) == []
    assert peak < 4 * 2**20, f"peak traced allocation was {peak} bytes"
