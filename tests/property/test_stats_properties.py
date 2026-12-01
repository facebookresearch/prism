# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Percentiles against a Fraction oracle and numpy, the log histogram's error bound
and merge laws, and the latency histogram's quantile bounds and pooling, over as many
arrays as the active hypothesis profile draws, 60 for the merge laws in the unit suite
(`unit_examples`)."""

import math
import random
from array import array
from fractions import Fraction

import numpy
from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples

from prism_bench.measure import RankPhase, SpanKind
from prism_bench.stats import (
    LogHistogram,
    histogram_quantile,
    nearest_rank,
    pool_histograms,
    reduce_phase,
)

# The fewest samples that define each percentile.
MIN_N = {
    Fraction(1, 2): 2,
    Fraction(9, 10): 10,
    Fraction(99, 100): 100,
    Fraction(999, 1000): 1000,
    Fraction(1): 1,
}


@st.composite
def tied_arrays(draw: st.DrawFn, max_size: int) -> list[int]:
    """Arrays of up to `max_size` values with many, some, or almost no ties."""
    n = draw(st.integers(0, max_size))
    top = draw(st.sampled_from([2, 1_000, 10**12]))
    rnd = random.Random(draw(st.integers(0, 2**32 - 1)))
    return rnd.choices(range(top), k=n)


@st.composite
def log_uniform_arrays(draw: st.DrawFn) -> list[int]:
    """Arrays of 1 to 2,000 values spread log-uniformly from 1 to 10**12."""
    n = draw(st.integers(1, 2_000))
    rnd = random.Random(draw(st.integers(0, 2**32 - 1)))
    return [round(10 ** rnd.uniform(0, 12)) for _ in range(n)]


def histogram(values: list[int]) -> LogHistogram:
    h = LogHistogram()
    for v in values:
        h.add(v)
    return h


def latency_counts(values: list[int]) -> dict[int, int]:
    rank = RankPhase(
        rank=0,
        name="read",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=1,
        bytes=0,
        ops=len(values),
        latencies_ns=array("q", values),
    )
    return reduce_phase([rank], 0).latency.histogram.counts


def summary(h: LogHistogram) -> tuple[int | None, ...]:
    return (h.count, h.min, h.max, h.sum, *(h.percentile(p) for p in MIN_N))


@given(tied_arrays(2_100))
def test_nearest_rank_matches_fraction_oracle(a: list[int]) -> None:
    s = sorted(a)
    for p, min_n in MIN_N.items():
        oracle = s[math.ceil(p * len(a)) - 1] if len(a) >= min_n else None
        assert nearest_rank(s, p) == oracle


@given(tied_arrays(2_100))
def test_nearest_rank_matches_numpy_inverted_cdf(a: list[int]) -> None:
    s = sorted(a)
    for q in (50, 90, 99):
        got = nearest_rank(s, Fraction(q, 100))
        if got is not None:
            assert got == numpy.percentile(a, q, method="inverted_cdf")


@given(log_uniform_arrays())
def test_histogram_relative_error(a: list[int]) -> None:
    h, s = histogram(a), sorted(a)
    for p in MIN_N:
        exact = nearest_rank(s, p)
        got = h.percentile(p)
        if exact is None:
            assert got is None
        else:
            assert got is not None
            assert 0 <= Fraction(got - exact, exact) <= Fraction(1, 128)


@unit_examples(60)
@given(tied_arrays(300), tied_arrays(300), tied_arrays(300))
def test_histogram_merge_associative(a: list[int], b: list[int], c: list[int]) -> None:
    abc = a + b + c
    ha, hb, hc = histogram(a), histogram(b), histogram(c)
    before = [summary(h) for h in (ha, hb, hc)]
    left = ha.merge(hb).merge(hc)
    right = ha.merge(hb.merge(hc))
    assert summary(left) == summary(right) == summary(histogram(abc))
    assert summary(left)[:4] == (
        len(abc),
        min(abc, default=None),
        max(abc, default=None),
        sum(abc),
    )
    assert [summary(h) for h in (ha, hb, hc)] == before


@given(log_uniform_arrays())
def test_quantile_bounds_hold_the_exact_value(a: list[int]) -> None:
    counts, s = latency_counts(a), sorted(a)
    for p in MIN_N:
        exact = nearest_rank(s, p)
        bounds = histogram_quantile(counts, p)
        if exact is None:
            assert bounds is None
        else:
            assert bounds is not None
            lo, hi = bounds
            assert lo <= exact <= hi
            assert 32 * (hi - lo) < max(lo, 1)


@given(tied_arrays(300), tied_arrays(300))
def test_pooled_histograms_count_the_pooled_latencies(
    a: list[int], b: list[int]
) -> None:
    assert pool_histograms([latency_counts(a), latency_counts(b)]) == latency_counts(
        a + b
    )
