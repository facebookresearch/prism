# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The judges of a cross-check case: the band verdict of a ratio case's 12 rounds
with the floor below which the tools' own per-op cost decides a timing ratio, and
the overlap of the exact binomial intervals of an outcome case's two counts."""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from prism_bench.crosscheck import (
    Count,
    Verdict,
    band_verdict,
    binomial_bounds,
    order_interval,
)


@dataclass(frozen=True)
class RatioRow:
    """One timing comparison: PRISM's sample over the reference tool's in each round,
    exact and in round order, their median, its distance from 1, its
    `order_interval`, and the verdict. `reason` says why the ratios did not decide a
    `below_floor` row, and is None on any other."""

    name: str
    verdict: Verdict
    reason: str | None
    ratios: tuple[Fraction, ...]
    median_ratio: Fraction
    rel_diff: Fraction
    interval: tuple[Fraction, Fraction]


def ratio_row(
    name: str,
    prism: Sequence[float],
    reference: Sequence[float],
    tolerance: Fraction,
    floor_ns: int | None,
) -> RatioRow:
    """Judge the row `name` from PRISM's and the reference tool's sample of each of
    12 rounds, in round order and in one unit, ns for a timing. The verdict is
    `below_floor` when `floor_ns` is set and the reference's median sample is below
    it, whatever the ratios say, since a few µs of either tool's own cost per op
    would then move the ratio by more than the band. Otherwise it is `band_verdict`
    of the ratios. Raises ValueError naming the round and side of a sample that is
    not above 0."""
    for side, samples in (("prism", prism), ("reference", reference)):
        for i, x in enumerate(samples):
            if x <= 0:
                raise ValueError(
                    f"{name}: round {i} {side} sample is {x:g}, not above 0"
                )
    ratios = tuple(
        Fraction(p) / Fraction(r) for p, r in zip(prism, reference, strict=True)
    )
    median = statistics.median(ratios)
    ref_median = statistics.median(reference)
    verdict: Verdict
    reason = None
    if floor_ns is not None and ref_median < floor_ns:
        verdict = "below_floor"
        reason = (
            f"reference median {ref_median / 1000:g} us is below the "
            f"{floor_ns / 1000:g} us floor, so the tools' own cost decides the ratio"
        )
    else:
        verdict = band_verdict(ratios, tolerance)
    return RatioRow(
        name, verdict, reason, ratios, median, abs(median - 1), order_interval(ratios)
    )


@dataclass(frozen=True)
class OutcomeRow:
    """One outcome comparison: PRISM's and the tool's counts, the exact 95% interval
    of each count's share, None on an `inconclusive` row, and the verdict. `reason`
    says why an `inconclusive` row could not be judged, or which count above its
    checks was judged as all of them, and is None on any other."""

    name: str
    verdict: Verdict
    reason: str | None
    prism: Count
    tool: Count
    prism_bounds: tuple[float, float] | None
    tool_bounds: tuple[float, float] | None


def outcome_row(name: str, prism: Count, tool: Count, min_trials: int) -> OutcomeRow:
    """Judge the row `name` from PRISM's and the tool's pooled counts: `pass` when
    the `binomial_bounds` of their shares overlap, touching included, and
    `out_of_band` when they do not. Overlap is a conservative test of equal shares:
    it misses some real differences but rarely flags equal ones. The row is
    `inconclusive` when either side has fewer than `min_trials` checks. A side
    that counts more outcomes than checks, as an append check can, since it counts
    both the chunks of a torn record and the record, and a lock check, since it
    counts both a lost update and the overlap that lost it, is judged as an
    outcome in every check, which `reason` names, so a side far above its checks
    still disagrees with a side that counts none."""
    if prism.n < min_trials or tool.n < min_trials:
        reason = f"fewer than {min_trials} checks (PRISM {prism.n}, tool {tool.n})"
        return OutcomeRow(name, "inconclusive", reason, prism, tool, None, None)
    over = [
        f"{side} counts {c.k} violations in {c.n} checks, judged as {c.n}"
        for side, c in (("PRISM", prism), ("the tool", tool))
        if c.k > c.n
    ]
    lo1, hi1 = ours = binomial_bounds(min(prism.k, prism.n), prism.n)
    lo2, hi2 = theirs = binomial_bounds(min(tool.k, tool.n), tool.n)
    verdict: Verdict = "pass" if max(lo1, lo2) <= min(hi1, hi2) else "out_of_band"
    return OutcomeRow(name, verdict, "; ".join(over) or None, prism, tool, ours, theirs)
