# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`mount_entry` picks the mountinfo line whose mount ID is the one the kernel gives
the path, never a longer mount point that the path no longer reaches."""

import os
from pathlib import Path

import pytest

from prism_bench.storage.posix import MountEntry, mount_entry


def _mnt_id(path: Path) -> int:
    fd = os.open(path, os.O_PATH)
    try:
        fdinfo = Path(f"/proc/self/fdinfo/{fd}").read_text()
    finally:
        os.close(fd)
    fields = (line.partition(":") for line in fdinfo.splitlines())
    return next(int(value) for key, _, value in fields if key == "mnt_id")


def test_hidden_child_mount_is_not_picked(tmp_path: Path) -> None:
    # A mount covering the parent hides the child mounted on tmp_path, yet the child
    # stays listed, so a longest-prefix pick would name tmpfs. The picked line's
    # options carry values, and size, in both fields, takes the super value.
    mnt = _mnt_id(tmp_path)
    mountinfo = (
        f"{mnt + 1} 1 0:30 / / rw,relatime shared:1 - btrfs /dev/vda3 rw\n"
        f"{mnt} 1 0:52 / /mnt/with\\040space rw,noatime,size=1k shared:9"
        " - nfs4 filer:/export rw,vers=4.2,size=2k\n"
        f"{mnt + 2} {mnt + 1} 0:60 / {tmp_path} rw - tmpfs tmpfs rw,size=1048576k\n"
    )
    assert mount_entry(mountinfo, str(tmp_path)) == MountEntry(
        "/mnt/with space",
        "nfs4",
        "filer:/export",
        {"rw": "", "noatime": "", "size": "2k", "vers": "4.2"},
    )


def test_missing_mount_id_raises(tmp_path: Path) -> None:
    # The mount table changed after it was read, so no line has the path's mount ID.
    mnt = _mnt_id(tmp_path)
    mountinfo = f"{mnt + 1} 1 0:30 / / rw shared:1 - btrfs /dev/vda3 rw\n"
    with pytest.raises(KeyError, match=f"mount {mnt} of {tmp_path} is not in"):
        mount_entry(mountinfo, str(tmp_path))
