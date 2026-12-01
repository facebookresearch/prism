# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`pread_full` over reads that each return at most a drawn number of bytes, as
many as the active hypothesis profile draws: it returns the bytes one whole read
would, in at most one call more than there are drawn limits, and one more again
when the file ends before the bytes it asked for, since reaching the end costs a
read that returns none."""

import os

import pytest
from hypothesis import given
from hypothesis import strategies as st

from prism_bench.storage.faults import pread_full


@given(
    data=st.binary(max_size=4096),
    offset=st.integers(min_value=0, max_value=4096),
    size=st.integers(min_value=0, max_value=4096),
    limits=st.lists(st.integers(min_value=1, max_value=4096), max_size=8),
)
def test_short_reads_return_what_one_read_would(
    data: bytes, offset: int, size: int, limits: list[int]
) -> None:
    caps = iter(limits)
    calls = []

    def pread(fd: int, n: int, at: int) -> bytes:
        calls.append(n)
        return data[at : at + min(n, next(caps, n))]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "pread", pread)
        got = pread_full(-1, size, offset)
    assert got == data[offset : offset + size]
    assert len(calls) <= len(limits) + 1 + (offset + size > len(data))
