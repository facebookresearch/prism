# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`AlignedBuffer`, page-aligned memory that O_DIRECT accepts, and its seeded payload
stream, which reproduces the same file bytes for any split of the file.
`seeded_bytes` returns the bytes of `randbytes` at any size."""

import ctypes
import mmap
import random

SEED_CHUNK = 2**20


def seeded_bytes(rng: random.Random, size: int) -> bytes:
    """Return the bytes of `rng.randbytes(size)` for any size, and leave `rng` in the
    state that call leaves it. `randbytes` itself raises `OverflowError` from 2**28
    bytes on CPython 3.10 and 3.12, since it passes `size * 8` to `getrandbits`, whose
    bit count is a C int there (Lib/random.py, Modules/_randommodule.c)."""
    if size <= SEED_CHUNK:
        return rng.randbytes(size)
    # CPython's getrandbits uses 32-bit words (Modules/_randommodule.c), so
    # every chunk except the last must be a multiple of 4 bytes.
    return b"".join(
        rng.randbytes(min(SEED_CHUNK, size - start))
        for start in range(0, size, SEED_CHUNK)
    )


class AlignedBuffer:
    """`size` bytes of zeroed private anonymous memory in base pages. `view` is a
    writable `memoryview` of exactly `size` bytes and `address` its start.

    Linux page-aligns every anonymous map, which meets the 4096-byte O_DIRECT
    alignment rule (open(2), "O_DIRECT"). `size` must be at least 1, else `mmap`
    raises `ValueError` or `OSError`.
    """

    def __init__(self, size: int) -> None:
        self._map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE)
        # Base pages, as in the malloc'd buffers of fio and dd. A huge page makes each
        # block physically contiguous, so a 1 MiB O_DIRECT write fits a device's
        # segment limit in one request instead of two, which ran 3.6 against 2.7 GB/s
        # on a loop device with max_segments=128 (measured, Linux 6.16, 2026-10-19).
        # The shared map that mmap makes by default took huge pages from shmem
        # (Documentation/admin-guide/mm/transhuge.rst, "shmem_enabled").
        self._map.madvise(mmap.MADV_NOHUGEPAGE)
        self.view = memoryview(self._map)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self._map))

    def fill_seeded(self, seed: int, offset: int) -> None:
        """Fill the view with the bytes at position `offset` of the stream for `seed`.

        The stream is a run of `SEED_CHUNK`-byte chunks, chunk `i` being
        `random.Random((seed << 32) | i).randbytes(SEED_CHUNK)`, so the bytes at a file
        offset do not depend on how the file was split into writes.
        """
        index, skip = divmod(offset, SEED_CHUNK)
        pos = 0
        while pos < len(self.view):
            chunk = random.Random((seed << 32) | index).randbytes(SEED_CHUNK)
            n = min(SEED_CHUNK - skip, len(self.view) - pos)
            self.view[pos : pos + n] = chunk[skip : skip + n]
            pos += n
            index += 1
            skip = 0
