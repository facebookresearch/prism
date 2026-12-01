# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism env --target` in process: the `target` block with its capability facts,
a target that rejects O_DIRECT, exit 2 for a path that is not a directory, and exit
4 for a directory that denies create."""

import errno
import json
import os
import re
from pathlib import Path
from typing import Any, get_args

import pytest

from prism_bench.cli import main
from prism_bench.record import Capabilities, Capability, TargetInfo
from prism_bench.storage import posix

pytestmark = pytest.mark.usefixtures("empty_path")


def test_env_target_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["env", "--target", str(tmp_path), "--json"]) == 0
    target = json.loads(capsys.readouterr().out)["target"]
    assert sorted(target) == [
        "block_size",
        "capabilities",
        "direct_io_supported",
        "free_bytes",
        "fs_type",
        "mount_options",
        "mount_source",
        "path",
        "path_template",
    ]
    del target["free_bytes"], target["capabilities"]
    info = TargetInfo.model_validate(target)
    assert (info.path, info.path_template) == (str(tmp_path), str(tmp_path))
    assert list(tmp_path.iterdir()) == []


def test_env_reports_capabilities(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The target's 15 capability facts, probed in a directory that is gone after."""
    assert main(["env", "--target", str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    caps = Capabilities.model_validate(doc["target"]["capabilities"])
    assert list(caps.facts) == list(get_args(Capability))
    assert (caps.probe_ns > 0, caps.left) == (True, None)
    assert list(tmp_path.iterdir()) == []


def test_env_target_rejects_direct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_open = os.open

    def no_direct(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags & ~os.O_DIRECT, *args, **kwargs)
        if flags & os.O_DIRECT:
            # Linux creates the file before it rejects O_DIRECT, as probe_direct says.
            os.close(fd)
            raise OSError(errno.EINVAL, "Invalid argument")
        return fd

    monkeypatch.setattr(os, "open", no_direct)
    assert main(["env", "--target", str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    fact = doc["target"]["capabilities"]["facts"]["direct_io"]
    assert (
        doc["target"]["direct_io_supported"],
        doc["requirements"]["direct_io"],
        fact,
    ) == (False, False, {"supported": False, "errno": "EINVAL", "note": None})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE], ids=["EMFILE", "ENFILE"])
def test_env_target_probe_create_runs_out_of_fds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: int,
) -> None:
    real_open_for = posix.open_for

    def open_for(path: str, *args: Any, **kwargs: Any) -> int:
        if path.startswith(f"{tmp_path}/.prism-direct-probe-"):
            raise OSError(code, os.strerror(code), path)
        return real_open_for(path, *args, **kwargs)

    monkeypatch.setattr(posix, "open_for", open_for)

    assert main(["env", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "scenario_error", error
    assert re.fullmatch(
        rf"open of {re.escape(str(tmp_path))}/\.prism-direct-probe-[^/]+-\d+-[0-9a-f]{{8}} "
        f"raised {errno.errorcode[code]}: the client ran out of file descriptors, "
        r"a client limit and not a storage error; raise RLIMIT_NOFILE or fs\.file-max",
        error["message"],
    ), error


@pytest.mark.parametrize("code, name", [(errno.ENOSPC, "ENOSPC"), (errno.EIO, "EIO")])
def test_env_target_probe_create_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    code: int,
    name: str,
) -> None:
    real_open_for = posix.open_for

    def open_for(path: str, *args: Any, **kwargs: Any) -> int:
        if path.startswith(f"{tmp_path}/.prism-direct-probe-"):
            raise OSError(code, os.strerror(code), path)
        return real_open_for(path, *args, **kwargs)

    monkeypatch.setattr(posix, "open_for", open_for)

    assert main(["env", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error", error
    assert re.fullmatch(
        rf"open of {re.escape(str(tmp_path))}/\.prism-direct-probe-[^/]+-\d+-[0-9a-f]{{8}} "
        f"raised {name}",
        error["message"],
    ), error


def test_env_target_probe_unlink_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real_unlink = os.unlink

    def unlink(path: str | os.PathLike[str], *, dir_fd: int | None = None) -> None:
        if os.fspath(path).startswith(f"{tmp_path}/.prism-direct-probe-"):
            raise OSError(errno.EIO, "Input/output error", path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)

    assert main(["env", "--target", str(tmp_path), "--json"]) == 4
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "io_error", error
    assert re.fullmatch(
        rf"unlink of (?P<probe>{re.escape(str(tmp_path))}/\.prism-direct-probe-"
        r"[^/]+-\d+-[0-9a-f]{8}) raised EIO, remove (?P=probe) by hand",
        error["message"],
    ), error


def test_env_target_missing_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["env", "--target", "/nonexistent/prism", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "usage",
            "message": "argument --target: /nonexistent/prism is not a directory",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
def test_env_target_denied_exit_4(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    denied = tmp_path / "denied"
    denied.mkdir()
    denied.chmod(0o555)
    try:
        assert main(["env", "--target", str(denied), "--json"]) == 4
    finally:
        denied.chmod(0o755)
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": f"target {denied} denies create: EACCES",
            "rank": None,
            "details": [],
        }
    }
