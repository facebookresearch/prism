# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The cross-check rules over as many draws as the active hypothesis profile makes,
25 for the band verdict in the unit suite (`unit_examples`): the order interval
holds the median, the band verdict ignores round order and never contradicts its
band, and the binomial interval holds the observed share."""

import random
import statistics
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples

from prism_bench.crosscheck import (
    Count,
    band_verdict,
    binomial_bounds,
    order_interval,
)

RATIOS = st.lists(
    st.fractions(min_value=Fraction(1, 100), max_value=100, max_denominator=1000),
    min_size=12,
    max_size=12,
)
TOLERANCE = st.fractions(min_value=0, max_value=1, max_denominator=100)


@unit_examples(25)
@given(RATIOS, TOLERANCE, st.randoms(use_true_random=False))
def test_band_verdict_agrees_with_its_band(
    ratios: list[Fraction], tolerance: Fraction, rng: random.Random
) -> None:
    lo, hi = order_interval(ratios)
    median = statistics.median(ratios)
    assert lo <= median <= hi
    verdict = band_verdict(ratios, tolerance)
    shuffled = list(ratios)
    rng.shuffle(shuffled)
    assert band_verdict(shuffled, tolerance) == verdict
    if abs(median - 1) > tolerance:
        assert verdict != "pass"
    if hi >= 1 - tolerance and lo <= 1 + tolerance:
        assert verdict != "out_of_band"


@st.composite
def counts(draw: st.DrawFn) -> Count:
    n = draw(st.integers(min_value=1, max_value=10_000))
    return Count(draw(st.integers(min_value=0, max_value=n)), n)


@pytest.mark.integration
@given(counts())
def test_binomial_bounds_hold_the_share(c: Count) -> None:
    """Its 100 examples under the default profile take over 2 s on CI, so it runs
    with the integration tests rather than with fewer examples."""
    lo, hi = binomial_bounds(c.k, c.n)
    assert 0 <= lo <= c.k / c.n <= hi <= 1
    assert (lo == 0, hi == 1) == (c.k == 0, c.k == c.n)
