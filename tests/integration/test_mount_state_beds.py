# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""On the ext4, xfs, and tmpfs beds, the statfs readings around a phase of
`metadata.create` show each file it created as one inode used."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prism_bench import runner
from prism_bench.cli import main
from prism_bench.record import Statfs
from prism_bench.storage.clientstats import read_statfs

pytestmark = pytest.mark.integration

# XFS_IOC_FREE_EOFBLOCKS with a minimum file size no file reaches trims nothing,
# then calls xfs_inodegc_flush, which waits for the background worker to free
# every inode unlinked so far (fs/xfs/xfs_icache.c, xfs_blockgc_free_space). It
# needs CAP_SYS_ADMIN.
_FLUSH_INODEGC = """
import fcntl, os, struct, sys
# struct xfs_fs_eofblocks: version 1, flags XFS_EOF_FLAGS_MINFILESIZE, then the
# uid, gid, prid, and pad that the flag leaves unused, the size, and 12 pads.
arg = bytearray(struct.pack("=6IQ12Q", 1, 16, 0, 0, 0, 0, 2**63 - 1, *[0] * 12))
fd = os.open(sys.argv[1], os.O_RDONLY)
fcntl.ioctl(fd, 0x8080583A, arg)
"""


def test_create_drops_inodes_exactly(
    beds: dict[str, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On xfs the file of the O_DIRECT probe, unlinked just before the phase,
    would otherwise be freed during it and leave the drop at 999 in about one run
    in three, so each statfs reading on xfs first waits for those frees."""

    def read_after_flush(path: str) -> Statfs | str:
        if path == str(beds["xfs"]):
            argv = ["sudo", "-n", sys.executable, "-I", "-c", _FLUSH_INODEGC]
            subprocess.run([*argv, path], check=True)
        return read_statfs(path)

    monkeypatch.setattr(runner, "read_statfs", read_after_flush)
    drops = {}
    for fs in ("ext4", "xfs", "tmpfs"):
        argv = ["run", "metadata.create", "--target", str(beds[fs])]
        argv += ["--set", "files_per_rank=1000", "--set", "duration_s=null"]
        assert main([*argv, "--out", str(tmp_path / fs), "--json"]) == 0
        [phase] = json.loads(capsys.readouterr().out)["phases"]
        [state] = phase["mount_state"]
        before, after = state["statfs_before"], state["statfs_after"]
        drops[fs] = before["inodes_free"] - after["inodes_free"]

    assert drops == {"ext4": 1000, "xfs": 1000, "tmpfs": 1000}
