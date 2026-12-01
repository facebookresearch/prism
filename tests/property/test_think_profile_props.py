# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A think profile's pause over as many tables as the active hypothesis profile
makes: it never falls as the probability grows and stays within the table's first
and last seconds."""

from hypothesis import given
from hypothesis import strategies as st
from support.profiles import think_doc

from prism_bench.scenarios.think import ThinkProfile

UNIT = st.floats(min_value=0.0, max_value=1.0)


@st.composite
def tables(draw: st.DrawFn) -> ThinkProfile:
    inner = draw(st.lists(st.floats(0.0, 1.0, exclude_min=True, exclude_max=True)))
    ps = [0.0, *sorted(set(inner)), 1.0]
    steps = draw(st.lists(st.floats(0.0, 1e3), min_size=len(ps), max_size=len(ps)))
    seconds = [1e-3 + sum(steps[: i + 1]) for i in range(len(ps))]
    return ThinkProfile.model_validate(think_doc("t", 1, list(zip(ps, seconds))))


@given(tables(), UNIT, UNIT)
def test_profile_monotone(table: ThinkProfile, u: float, v: float) -> None:
    lo, hi = sorted([u, v])
    first, last = table.quantiles[0][1], table.quantiles[-1][1]
    assert first <= table.seconds(lo) <= table.seconds(hi) <= last
