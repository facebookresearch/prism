# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""File descriptors of the scenarios that leave fds open under `durability=none`
until the phase ends: under a soft RLIMIT_NOFILE below what a phase holds, setup
raises the soft limit and the run passes; a hard limit below it fails setup with
`validation` before any op; a rank that runs out of descriptors anyway fails with
`scenario_error` and never with a storage error; and a copy or link route from a
`source_dir` on another filesystem is refused in setup with `missing_dependency`."""

import errno
import json
import os
import resource
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support.fakes import HeldDescriptors

import prism_bench.scenarios.agent
import prism_bench.scenarios.base
import prism_bench.scenarios.workflow
import prism_bench.storage.posix
from prism_bench.errors import ErrorKind, ScenarioError
from prism_bench.runner import run_job
from prism_bench.storage.faults import classify

_TREE = {"total_bytes": 4096, "size_distribution": "fixed", "durability": "none"}
_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="no git")
_CHECKOUT = {
    "readers": 0,
    "experiments_per_rank": 3,
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "durability": "none",
    "duration_s": None,
}
_SPENT = (
    "EMFILE: the client ran out of file descriptors, a client limit and not a "
    "storage error; raise RLIMIT_NOFILE or fs.file-max"
)
_AGENT = {"search_files": 2, "peer_reads": 0, "edit_files": 2, "duration_s": None}

# Each case defers 300 or more fds in one phase of one process.
_CASES = [
    pytest.param(
        "workflow.copy_tree", {**_TREE, "num_files": 100, "events": 3}, id="copy_tree"
    ),
    pytest.param(
        "workflow.untar", {**_TREE, "num_files": 100, "events": 3}, id="untar"
    ),
    pytest.param("workflow.tar", {**_TREE, "num_files": 4, "events": 300}, id="tar"),
    pytest.param(
        "agent.session",
        {**_TREE, **_AGENT, "num_files": 10, "iterations": 100},
        id="agent.session",
    ),
    pytest.param(
        "swarm.checkout",
        {**_CHECKOUT, "files_per_commit": 100},
        id="swarm.checkout",
        marks=[_GIT, pytest.mark.integration],
    ),
]


def run(
    tmp_path: Path, scenario: str, params: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` with `params` on `tmp_path/target` and return the exit code
    and record."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir(exist_ok=True)
    code = run_job(scenario, str(target), params, out, environ={})
    [path] = out.glob("*.json")
    return code, json.loads(path.read_text())


@pytest.mark.parametrize(("scenario", "params"), _CASES)
def test_none_fits_its_open_files(
    scenario: str, params: dict[str, Any], tmp_path: Path
) -> None:
    """With the soft limit 51 above the highest fd open now, a phase that keeps
    300 fds open gets every one: setup raises the soft limit. The swarm.checkout
    case runs in the integration step, because its run starts real git
    children."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    # The lowest free fd can sit below fds that earlier tests left open.
    highest = max(int(fd) for fd in os.listdir("/proc/self/fd"))
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (highest + 51, hard))
        code, record = run(tmp_path, scenario, params)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    assert (code, record["status"], record["error"]) == (0, "ok", None)


@pytest.mark.parametrize(
    ("scenario", "params", "files", "lower"),
    [
        pytest.param(
            "workflow.copy_tree",
            {**_TREE, "num_files": 7, "events": 3},
            21,
            "num_files or events",
            id="copy_tree",
        ),
        pytest.param(
            "workflow.untar",
            {**_TREE, "num_files": 7, "events": 3},
            21,
            "num_files or events",
            id="untar",
        ),
        pytest.param(
            "workflow.tar",
            {**_TREE, "num_files": 2, "events": 9},
            9,
            "events",
            id="tar",
        ),
        pytest.param(
            "agent.session",
            {**_TREE, **_AGENT, "num_files": 10, "iterations": 8},
            24,
            "iterations or edit_files",
            id="agent-steady",
        ),
        pytest.param(
            "agent.session",
            {**_TREE, **_AGENT, "num_files": 30, "iterations": 2},
            30,
            "num_files",
            id="agent-startup",
        ),
        pytest.param(
            "swarm.checkout",
            {**_CHECKOUT, "files_per_commit": 4},
            12,
            "experiments_per_rank or files_per_commit",
            id="swarm.checkout",
            marks=_GIT,
        ),
    ],
)
@pytest.mark.parametrize("short", [False, True], ids=["raises", "refuses"])
def test_none_reserves_what_a_phase_defers(
    scenario: str,
    params: dict[str, Any],
    files: int,
    lower: str,
    short: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setup raises the soft limit to the most fds one phase of one process
    defers, beside 40 held and a margin of 64, and fails with `validation` before
    any phase when the hard limit is 1 short."""
    need = files + 40 + 64
    hard = need - 1 if short else 1 << 20
    calls: list[tuple[int, tuple[int, int]]] = []
    held = HeldDescriptors(40)
    monkeypatch.setattr(prism_bench.scenarios.base, "os", held)
    # agent.session's node check counts the rank's descriptors through its own
    # `os`, so it sees the same 40 whatever earlier tests left open.
    monkeypatch.setattr(prism_bench.scenarios.agent, "os", held)
    real_getrlimit = resource.getrlimit

    def getrlimit(which: int) -> tuple[int, int]:
        return (32, hard) if which == resource.RLIMIT_NOFILE else real_getrlimit(which)

    monkeypatch.setattr(resource, "getrlimit", getrlimit)
    monkeypatch.setattr(resource, "setrlimit", lambda *a: calls.append(a))

    code, record = run(tmp_path, scenario, params)

    # agent.session's node check first raises the soft limit to the rank's own
    # need, its agent sockets beside its descriptors, which is below `need`.
    raised = [c for c in calls if c[1][0] >= need]
    assert all(c[0] == resource.RLIMIT_NOFILE for c in calls), calls
    if not short:
        assert (code, raised) == (0, [(resource.RLIMIT_NOFILE, (need, hard))])
        return
    error = record["error"]
    assert (code, raised, error["kind"], record["phases"]) == (2, [], "validation", [])
    assert error["message"] == (
        f"durability=none keeps {files} files open until the phase ends, beside the "
        f"40 file descriptors this rank holds, so it needs {need}, but the hard "
        f"RLIMIT_NOFILE is {hard}: lower {lower} or raise it with ulimit -Hn"
    )


def test_fd_exhaustion_is_not_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EMFILE from the open of a copied file fails the run with
    `scenario_error` naming the descriptor limit, not with `io_error`."""
    real = prism_bench.storage.posix.open_for

    def open_for(path: str, mode: Any, io_mode: Any) -> int:
        if mode == "w" and "/copy" in path:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
        return real(path, mode, io_mode)

    monkeypatch.setattr(prism_bench.scenarios.workflow, "open_for", open_for)
    params = {**_TREE, "num_files": 3, "events": 1, "durability": "close"}

    code, record = run(tmp_path, "workflow.copy_tree", params)

    assert (code, record["error"]["kind"]) == (4, "scenario_error")
    assert record["error"]["message"].endswith(f"; {_SPENT}")


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE])
def test_fd_exhaustion_is_never_a_read_fault(code: int) -> None:
    """A reader's open that runs out of descriptors raises rather than counting as
    a storage fault of the file it opened."""
    with pytest.raises(ScenarioError) as raised:
        classify(OSError(code, os.strerror(code)), "open", "/t/f")

    spent = _SPENT.replace("EMFILE", errno.errorcode[code])
    message = f"open of /t/f raised {spent}"
    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.SCENARIO_ERROR,
        message,
    )


@pytest.fixture
def other_fs(tmp_path: Path) -> Iterator[Path]:
    """A directory on another filesystem than `tmp_path`, removed after the test."""
    if not os.path.isdir("/dev/shm"):
        pytest.skip("no /dev/shm")
    root = Path(tempfile.mkdtemp(dir="/dev/shm"))
    try:
        if os.stat(root).st_dev == os.stat(tmp_path).st_dev:
            pytest.skip("/dev/shm is on the filesystem of tmp_path")
        yield root
    finally:
        shutil.rmtree(root)


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        pytest.param(
            "workflow.copy_tree", {"method": "hardlink"}, id="copy_tree-hardlink"
        ),
        pytest.param(
            "workflow.copy_tree", {"method": "reflink"}, id="copy_tree-reflink"
        ),
        pytest.param(
            "workflow.copy_tree",
            {"method": "copy_file_range"},
            id="copy_tree-copy_file_range",
        ),
        pytest.param(
            "agent.session",
            {**_AGENT, "iterations": 2, "start_method": "hardlink"},
            id="agent-hardlink",
        ),
        pytest.param(
            "agent.session",
            {**_AGENT, "iterations": 2, "start_method": "reflink"},
            id="agent-reflink",
        ),
    ],
)
def test_source_on_another_filesystem_is_refused_in_setup(
    scenario: str, params: dict[str, Any], tmp_path: Path, other_fs: Path
) -> None:
    """A link or clone from a `source_dir` on another filesystem than the target
    cannot work, so setup refuses it with `missing_dependency` before any phase."""
    source = {"source_dir": str(other_fs / "src"), "num_files": 4, "events": 1}
    if scenario == "agent.session":
        del source["events"]

    code, record = run(tmp_path, scenario, {**_TREE, **source, **params})

    error = record["error"]
    assert (code, error["kind"], record["phases"]) == (3, "missing_dependency", [])
