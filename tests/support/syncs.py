# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`synced_writes`, which records the files that real `os.fsync` calls sync through
a descriptor open for writing, the writer's own, as a cold read needs, and
`git_flushes`, which counts the fsyncs of the git processes PRISM starts, with
`needs_git_flushes`, which skips a test where git cannot report them."""

import fcntl
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from prism_bench.toolchain import GIT_ENV


def synced_writes(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], dict[str, int]]:
    """Wrap `os.fsync` until the test ends, and return a function that maps each
    regular file under a directory to the size it had at its fsyncs through a
    writable descriptor, for the files that had any."""
    synced: dict[int, int] = {}
    fsync = os.fsync

    def recording(fd: int) -> None:
        if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY:
            synced[os.fstat(fd).st_ino] = os.fstat(fd).st_size
        fsync(fd)

    monkeypatch.setattr(os, "fsync", recording)

    def under(root: Path) -> dict[str, int]:
        files = (p for p in root.rglob("*") if p.is_file())
        return {
            str(p.relative_to(root)): synced[p.stat().st_ino]
            for p in files
            if p.stat().st_ino in synced
        }

    return under


def git_flushes(monkeypatch: pytest.MonkeyPatch, trace: Path) -> Callable[[], int]:
    """Have every git PRISM starts until the test ends append its trace2 events to
    `trace`, and return a function that sums their fsync `hardware-flush` counters,
    one per fsync git made. git reports them as counters from 2.42 on (its 2.42.0
    release notes)."""
    monkeypatch.setitem(GIT_ENV, "GIT_TRACE2_EVENT", str(trace))

    def count() -> int:
        if not trace.exists():
            return 0
        events = map(json.loads, trace.read_text().splitlines())
        return sum(
            e["count"]
            for e in events
            if (e["event"], e.get("category"), e.get("name"))
            == ("counter", "fsync", "hardware-flush")
        )

    return count


def _git_version() -> tuple[int, int] | None:
    """Return the major and minor version of the git on PATH, or None without git."""
    if shutil.which("git") is None:
        return None
    out = subprocess.run(
        ["git", "--version"], capture_output=True, text=True, check=True
    ).stdout
    found = re.search(r"(\d+)\.(\d+)", out)
    return (int(found[1]), int(found[2])) if found else None


# An older git counts no fsync in its trace2 events, so a count would read 0.
needs_git_flushes = pytest.mark.skipif(
    (_git_version() or (0, 0)) < (2, 42),
    reason="needs git 2.42 or later, whose trace2 events count fsyncs",
)
