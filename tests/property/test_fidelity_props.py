# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The op-mix distance over as many draws as the active hypothesis profile makes: it
lies from 0 to 1, is symmetric and 0 from a mix to itself, ignores a side's scale,
and obeys the triangle inequality."""

from fidelity.judge import tvd
from hypothesis import given
from hypothesis import strategies as st

MIXES = st.dictionaries(
    st.sampled_from(
        ["GETATTR", "LOOKUP", "ACCESS", "READ", "READDIRPLUS", "WRITE", "OPEN", "CLOSE"]
    ),
    st.integers(min_value=1, max_value=10**6),
    min_size=1,
    max_size=8,
)


@given(MIXES, MIXES)
def test_tvd_bounds_and_symmetry(p: dict[str, int], q: dict[str, int]) -> None:
    assert 0 <= tvd(p, q) <= 1
    assert tvd(p, q) == tvd(q, p)
    assert tvd(p, p) == 0


@given(MIXES, MIXES, st.integers(min_value=2, max_value=50))
def test_tvd_ignores_scale(p: dict[str, int], q: dict[str, int], k: int) -> None:
    assert tvd({op: k * n for op, n in p.items()}, q) == tvd(p, q)


@given(MIXES, MIXES, MIXES)
def test_tvd_triangle(p: dict[str, int], q: dict[str, int], r: dict[str, int]) -> None:
    assert tvd(p, r) <= tvd(p, q) + tvd(q, r)
