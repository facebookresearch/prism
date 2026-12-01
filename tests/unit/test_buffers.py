# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`AlignedBuffer` meets the O_DIRECT alignment rule, never takes huge pages, and its
seeded stream is fixed, split-invariant, and incompressible. `seeded_bytes` returns the
bytes of `randbytes` and leaves the generator in the same state."""

import random
import zlib

import pytest

from prism_bench.storage.buffers import AlignedBuffer, seeded_bytes


@pytest.mark.parametrize("size", [0, 1, 3, 4, 5, 1048575, 1048576, 1048577, 2097155])
def test_seeded_bytes_matches_randbytes(size: int) -> None:
    rng = random.Random(42)
    native = random.Random(42)
    assert seeded_bytes(rng, size) == native.randbytes(size)
    assert rng.getrandbits(32) == native.getrandbits(32)


def test_aligned_address() -> None:
    buf = AlignedBuffer(1048577)
    assert buf.address % 4096 == 0
    assert len(buf.view) == 1048577


def test_base_pages_only() -> None:
    buf = AlignedBuffer(64 * 2**20)
    buf.view[:] = bytes(len(buf.view))
    with open("/proc/self/smaps") as smaps:
        mapping = smaps.read().split(f"\n{buf.address:x}-", 1)[1]
    head, vm_flags = mapping.split("\nVmFlags:", 1)
    fields = dict(line.split(":", 1) for line in head.splitlines()[1:])
    # A shared map counts 0 kB Anonymous, and "nh" is VM_NOHUGEPAGE (proc(5),
    # /proc/pid/smaps).
    # The kernel may merge a neighbouring anonymous mapping into this VMA, so
    # Anonymous can exceed the buffer by a few pages; huge pages must stay at 0.
    assert int(fields["Anonymous"].split()[0]) >= 65536
    assert fields["AnonHugePages"].split() == ["0", "kB"]
    assert "nh" in vm_flags.split("\n", 1)[0].split()


def test_fill_seeded_stream() -> None:
    small = AlignedBuffer(4096)
    small.fill_seeded(0, 0)
    assert bytes(small.view[:8]) == bytes.fromhex("cd072cd8be6f9f62")

    whole = AlignedBuffer(2 * 2**20)
    whole.fill_seeded(42, 0)
    halves = AlignedBuffer(2**20)
    halves.fill_seeded(42, 0)
    first = bytes(halves.view)
    halves.fill_seeded(42, 2**20)
    assert bytes(whole.view) == first + bytes(halves.view)
    straddle = AlignedBuffer(4096)
    straddle.fill_seeded(42, 2**20 - 2048)
    assert bytes(straddle.view) == bytes(whole.view[2**20 - 2048 : 2**20 + 2048])

    other = AlignedBuffer(4096)
    other.fill_seeded(43, 0)
    assert bytes(other.view[:16]) != bytes(whole.view[:16])

    noise = AlignedBuffer(2**20)
    noise.fill_seeded(7, 0)
    assert len(zlib.compress(noise.view, 6)) / len(noise.view) > 0.99
