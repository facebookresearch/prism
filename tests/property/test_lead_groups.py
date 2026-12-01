# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`lead_groups` over as many values as the active hypothesis profile draws:
its groups split the keys, two keys whose min to max ranges overlap share a
group, and every range of a group lies wholly on the better side of every
range of the next."""

from itertools import pairwise

from hypothesis import example, given
from hypothesis import strategies as st

from prism_bench.summary import Aggregate, lead_groups


@st.composite
def values(draw: st.DrawFn) -> dict[str, Aggregate]:
    """Draw up to 8 keys, each with a median inside its min to max range."""
    found = {}
    for k in range(draw(st.integers(min_value=0, max_value=8))):
        low, mid, high = sorted(
            draw(st.lists(st.integers(0, 50), min_size=3, max_size=3))
        )
        found[f"k{k}"] = Aggregate(median=mid, min=low, max=high)
    return found


APART = {"a": Aggregate(median=0, min=0, max=0), "b": Aggregate(median=1, min=1, max=1)}
"""Two ranges apart, so `b` leads when higher is better."""


@given(values=values(), lower=st.booleans())
@example(values=APART, lower=False)
def test_lead_groups_partition(values: dict[str, Aggregate], lower: bool) -> None:
    groups = lead_groups(values, lower)
    assert sorted(k for g in groups for k in g) == sorted(values)
    group_of = {k: i for i, g in enumerate(groups) for k in g}
    for a, x in values.items():
        for b, y in values.items():
            if x.min <= y.max and y.min <= x.max:
                assert group_of[a] == group_of[b]
    for better, worse in pairwise(groups):
        if lower:
            assert max(values[k].max for k in better) < min(
                values[k].min for k in worse
            )
        else:
            assert min(values[k].min for k in better) > max(
                values[k].max for k in worse
            )
