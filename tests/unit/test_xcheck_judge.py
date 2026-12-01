# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Known answers for the cross-check kit's judges: the floor and band of a timing
row, and the overlap of two outcome counts' exact binomial intervals, with a count
above its checks judged as all of them."""

from fractions import Fraction

import pytest
from xcheck import judge
from xcheck.judge import RatioRow, outcome_row, ratio_row

from prism_bench.crosscheck import Count, binomial_bounds


def test_ratio_row_below_floor() -> None:
    five_thirds = Fraction(5, 3)
    assert ratio_row("lstat", [30000] * 12, [18000] * 12, Fraction(1, 10), 20000) == (
        RatioRow(
            name="lstat",
            verdict="below_floor",
            reason="reference median 18 us is below the 20 us floor, "
            "so the tools' own cost decides the ratio",
            ratios=(five_thirds,) * 12,
            median_ratio=five_thirds,
            rel_diff=Fraction(2, 3),
            interval=(five_thirds, five_thirds),
        )
    )


@pytest.mark.parametrize(
    ("prism", "reference", "verdict"),
    [([30000] * 12, [18000] * 12, "out_of_band"), ([20500] * 12, [20000] * 12, "pass")],
)
def test_ratio_row_judges_the_band(
    prism: list[float], reference: list[float], verdict: str
) -> None:
    assert ratio_row("herd", prism, reference, Fraction(1, 5), None).verdict == verdict
    # At the floor itself the ratios decide.
    assert ratio_row("herd", prism, reference, Fraction(1, 5), 18000).verdict == verdict


def test_ratio_row_on_the_band_edge_passes() -> None:
    """PRISM's mean time is 7.7 and the tool's 7.0 in every round, exactly 1.1
    times in decimals, though the float 7.7 puts the exact ratio a few ulps over
    1.1. The row reads it as on the band's edge."""
    row = ratio_row("commit", [7.7] * 12, [7.0] * 12, Fraction(1, 10), None)
    assert (row.verdict, row.reason) == ("pass", None)


def test_ratio_row_rejects_a_sample_not_above_0() -> None:
    reference = [2000.0] * 12
    reference[4] = 0
    with pytest.raises(
        ValueError, match="^commit: round 4 reference sample is 0, not above 0$"
    ):
        ratio_row("commit", [1000.0] * 12, reference, Fraction(1, 10), None)


@pytest.mark.parametrize(
    ("prism", "tool", "verdict", "prism_bounds", "tool_bounds"),
    [
        (
            Count(40000, 80000),
            Count(39800, 80000),
            "pass",
            (0.496529, 0.503471),
            (0.4940292, 0.500971),
        ),
        (
            Count(40000, 80000),
            Count(38900, 80000),
            "out_of_band",
            (0.496529, 0.503471),
            (0.4827809, 0.4897201),
        ),
        (
            Count(0, 80000),
            Count(3, 80000),
            "pass",
            (0.0, 4.610993e-5),
            (7.733468e-6, 1.09587e-4),
        ),
        (
            Count(7, 1000),
            Count(0, 1000),
            "pass",
            (2.818859e-3, 1.436919e-2),
            (0.0, 3.682084e-3),
        ),
        (
            Count(12, 1000),
            Count(0, 1000),
            "out_of_band",
            (6.215526e-3, 2.086768e-2),
            (0.0, 3.682084e-3),
        ),
    ],
)
def test_outcome_row_overlap(
    prism: Count,
    tool: Count,
    verdict: str,
    prism_bounds: tuple[float, float],
    tool_bounds: tuple[float, float],
) -> None:
    row = outcome_row("lost", prism, tool, 1000)
    assert (row.verdict, row.reason) == (verdict, None)
    assert row.prism_bounds == pytest.approx(prism_bounds, rel=1e-6)
    assert row.tool_bounds == pytest.approx(tool_bounds, rel=1e-6)


@pytest.mark.parametrize(
    ("prism", "tool", "verdict", "reason"),
    [
        (
            Count(0, 4000),
            Count(4563, 4000),
            "out_of_band",
            "the tool counts 4563 violations in 4000 checks, judged as 4000",
        ),
        (
            Count(5, 4),
            Count(0, 4000),
            "out_of_band",
            "PRISM counts 5 violations in 4 checks, judged as 4",
        ),
        (
            Count(4100, 4000),
            Count(4563, 4000),
            "pass",
            (
                "PRISM counts 4100 violations in 4000 checks, judged as 4000; the tool "
                "counts 4563 violations in 4000 checks, judged as 4000"
            ),
        ),
        (Count(0, 4000), Count(3990, 4000), "out_of_band", None),
    ],
)
def test_outcome_row_judges_a_count_above_its_checks_as_all(
    prism: Count, tool: Count, verdict: str, reason: str | None
) -> None:
    """A side that counts more outcomes than checks is judged as an outcome in
    every check, so it disagrees with a side that counts none as a side just
    below its checks does, and two such sides agree."""
    row = outcome_row("violations", prism, tool, 1)
    assert (row.verdict, row.reason) == (verdict, reason)
    assert row.prism_bounds == binomial_bounds(min(prism.k, prism.n), prism.n)
    assert row.tool_bounds == binomial_bounds(min(tool.k, tool.n), tool.n)


@pytest.mark.parametrize(
    ("prism", "tool", "min_trials", "reason"),
    [
        (
            Count(0, 999),
            Count(0, 5000),
            1000,
            "fewer than 1000 checks (PRISM 999, tool 5000)",
        ),
        (
            Count(0, 5000),
            Count(0, 999),
            1000,
            "fewer than 1000 checks (PRISM 5000, tool 999)",
        ),
    ],
)
def test_outcome_row_inconclusive(
    prism: Count, tool: Count, min_trials: int, reason: str
) -> None:
    row = outcome_row("faults", prism, tool, min_trials)
    assert (row.verdict, row.reason, row.prism_bounds, row.tool_bounds) == (
        "inconclusive",
        reason,
        None,
        None,
    )


def test_outcome_row_touching_intervals_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real counts almost never give intervals that share one end, so stand-in bounds
    # pin that touching counts as overlap.
    bounds = {(15, 100): (0.1, 0.2), (25, 100): (0.2, 0.3)}
    monkeypatch.setattr(judge, "binomial_bounds", lambda k, n: bounds[k, n])
    assert outcome_row("lost", Count(15, 100), Count(25, 100), 1).verdict == "pass"
