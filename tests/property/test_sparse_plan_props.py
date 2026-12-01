# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The range plan of a sparse `data.read` over as many draws as the active
hypothesis profile makes: its ranges are disjoint, lie inside the file, number at
least one and at most the file's ranges, start at the first range in offset order
under `access=sequential`, and cover the whole file at fraction 1."""

import itertools
import math

from hypothesis import given
from hypothesis import strategies as st

from prism_bench.scenarios.data import DataReadParams, _range_plan


@given(
    n=st.integers(min_value=1, max_value=4096),
    step=st.integers(min_value=1, max_value=2**20),
    tail=st.floats(min_value=0, max_value=1, exclude_min=True),
    fraction=st.floats(min_value=0, max_value=1, exclude_min=True),
    access=st.sampled_from(["sequential", "random"]),
    seed=st.integers(min_value=0, max_value=2**32),
    index=st.integers(min_value=0, max_value=10**6),
)
def test_ranges_fit_the_file(
    n: int,
    step: int,
    tail: float,
    fraction: float,
    access: str,
    seed: int,
    index: int,
) -> None:
    """A file of `n` ranges of `step` bytes, the last one `tail` of a range. A
    sparse read sets `step` as `range_bytes` beside the default `block_size`, and a
    whole-file one, which takes no `range_bytes`, as `block_size`."""
    size = (n - 1) * step + max(1, math.floor(tail * step))
    sparse = fraction < 1 or access == "random"
    params = DataReadParams.model_validate(
        {
            "read_fraction": fraction,
            "access": access,
            "range_bytes" if sparse else "block_size": step,
            "seed": seed,
        }
    )
    plan = _range_plan(params, size, index)
    assert 1 <= len(plan) <= n
    ordered = sorted(plan)
    assert all(a + la <= b for (a, la), (b, _) in itertools.pairwise(ordered))
    assert all(0 <= o and 0 < la <= step and o + la <= size for o, la in plan)
    if access == "sequential":
        assert [o for o, _ in plan] == [i * step for i in range(len(plan))]
    if fraction == 1:
        assert sum(la for _, la in plan) == size
