# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""On a loop-mounted ext4 bed, the loop device uses direct IO, an aligned O_DIRECT
write succeeds, and the same write from an odd address exits 3 instead of falling
back to buffered IO. Some kernels accept any buffer address the device's DMA
alignment allows, so there the kernel never gives EINVAL and the test skips;
tests/unit/test_posix.py pins the EINVAL mapping on every kernel."""

import os
import subprocess
from pathlib import Path

import pytest

from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import IoMode
from prism_bench.storage.posix import DirectIOUnsupported, open_for, write_full

pytestmark = pytest.mark.integration


def test_unaligned_direct_raises(ext4: Path) -> None:
    fd = open_for(str(ext4 / "direct.bin"), "w", IoMode.DIRECT)
    try:
        assert write_full(fd, AlignedBuffer(2**20).view) == 1048576
        try:
            write_full(fd, memoryview(bytes(2**20 + 1))[1:])
        except DirectIOUnsupported as err:
            assert err.kind.exit_code == 3
        else:
            pytest.skip(f"kernel {os.uname().release} accepts an odd O_DIRECT address")
    finally:
        os.close(fd)


def test_loop_bed_uses_direct_io(ext4: Path) -> None:
    source = ["findmnt", "--noheadings", "--output", "SOURCE", "--target", str(ext4)]
    dev = subprocess.run(source, check=True, capture_output=True, text=True).stdout
    dio = ["losetup", "--list", "--noheadings", "--output", "NAME,DIO", dev.strip()]
    listed = subprocess.run(dio, check=True, capture_output=True, text=True).stdout
    assert listed.split() == [dev.strip(), "1"]
