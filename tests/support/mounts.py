# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`other_mount`, which makes the scenarios' target check see one directory as
another mount, so a test can point a path param at it without a second real
filesystem, and `runner_mounts` and `rank_mounts`, which make the runner read
another filesystem type and other mount options for each rank's target, so a
test can give a run any rank's mount without that filesystem."""

import os
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

import prism_bench.runner
import prism_bench.scenarios.base
from prism_bench.scenarios.base import Mount
from prism_bench.storage.posix import MountEntry


def other_mount(monkeypatch: pytest.MonkeyPatch, directory: Path) -> Path:
    """Make `check_on_target` see `directory`, and every path below it, as a tmpfs
    mounted at `directory`, and any other path on its real mount. Returns the real
    path of `directory`, the mount point that error messages name."""
    other = Path(os.path.realpath(directory))
    # The check's current lookup, so a second call keeps the first one's mount.
    real: Callable[[str, str], MountEntry] = vars(prism_bench.scenarios.base)[
        "mount_entry"
    ]

    def entry(mountinfo: str, path: str) -> MountEntry:
        found = real(mountinfo, path)
        resolved = Path(os.path.realpath(path))
        if resolved == other or other in resolved.parents:
            return found._replace(mount_point=str(other), fs_type="tmpfs")
        return found

    monkeypatch.setattr(prism_bench.scenarios.base, "mount_entry", entry)
    return other


def runner_mounts(
    monkeypatch: pytest.MonkeyPatch, mount_of: Callable[[str], Mount]
) -> None:
    """Make the runner read `mount_of(path)` as the filesystem type and the mount
    options of the mount that holds each target path it looks up, with the rest of
    that mount's real entry, so the runner's `RunContext.promises` and
    `RunContext.mounts` follow it."""
    real: Callable[[str, str], MountEntry] = vars(prism_bench.runner)["mount_entry"]

    def entry(mountinfo: str, path: str) -> MountEntry:
        fs_type, options = mount_of(path)
        return real(mountinfo, path)._replace(fs_type=fs_type, options=dict(options))

    monkeypatch.setattr(prism_bench.runner, "mount_entry", entry)


def thread_rank() -> int:
    """Return the rank of the calling thread rank, from the name `rank<r>` that
    `support.ranks.run_thread_ranks` gives it."""
    return int(threading.current_thread().name.removeprefix("rank"))


def rank_mounts(monkeypatch: pytest.MonkeyPatch, *mounts: Mount) -> None:
    """Make the runner read `mounts[r]` as the mount of rank r's target in a run
    whose ranks are the threads of `support.ranks.run_thread_ranks`."""
    runner_mounts(monkeypatch, lambda path: mounts[thread_rank()])
