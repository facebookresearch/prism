# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Known answers for the cross-check rules: the order interval, the band verdict at
its inclusive edges, the exact binomial intervals and the upper bound of a zero
count, and the prism.xcheck/v1 document with the words it prints."""

import json
from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from prism_bench.crosscheck import (
    Count,
    Mode,
    OutcomeResult,
    RatioResult,
    Verdict,
    XcheckDocument,
    XcheckSample,
    XcheckTool,
    band_verdict,
    binomial_bounds,
    display_version,
    mode_note,
    order_interval,
    result_text,
    share_text,
    zero_upper,
)


def hundredths(*values: int) -> list[Fraction]:
    return [Fraction(v, 100) for v in values]


A = hundredths(95, 97, 98, 99, 100, 100, 101, 102, 103, 104, 106, 120)
SPREAD = hundredths(95, 97, 100, 105, 110, 112, 114, 116, 120, 125, 130, 140)
UPPER, LOWER = Fraction(11, 10), Fraction(9, 10)


def test_order_interval() -> None:
    assert order_interval(A) == (Fraction(98, 100), Fraction(104, 100))
    with pytest.raises(ValueError, match="^order_interval needs 12 ratios, got 11$"):
        order_interval(A[:11])


@pytest.mark.parametrize(
    ("ratios", "tolerance", "verdict"),
    [
        (A, Fraction(1, 10), "pass"),
        (hundredths(*range(125, 137)), Fraction(1, 10), "out_of_band"),
        (SPREAD, Fraction(1, 10), "inconclusive"),
        (SPREAD, Fraction(1, 5), "pass"),
        (hundredths(*[100] * 5, 110, 110, *[120] * 5), Fraction(1, 10), "pass"),
        (hundredths(*[115] * 6, *[125] * 6), Fraction(1, 10), "out_of_band"),
        (hundredths(*[115] * 6, *[125] * 6), Fraction(1, 5), "pass"),
        (
            hundredths(118, 119, 120, 120, 121, 121, 121, 122, 123, 124, 125, 130),
            Fraction(1, 5),
            "inconclusive",
        ),
        ([Fraction(7.7) / Fraction(7.0)] * 12, Fraction(1, 10), "pass"),
        ([Fraction(6.3) / Fraction(7.0)] * 12, Fraction(1, 10), "pass"),
        ([UPPER * (1 + Fraction(5, 10**10))] * 12, Fraction(1, 10), "pass"),
        ([LOWER * (1 - Fraction(5, 10**10))] * 12, Fraction(1, 10), "pass"),
        ([UPPER * (1 + Fraction(2, 10**9))] * 12, Fraction(1, 10), "out_of_band"),
        ([LOWER * (1 - Fraction(2, 10**9))] * 12, Fraction(1, 10), "out_of_band"),
        (
            [Fraction(7.7) / Fraction(7.0)] * 3 + [Fraction(12, 10)] * 9,
            Fraction(1, 10),
            "inconclusive",
        ),
        (
            [Fraction(8, 10)] * 9 + [Fraction(6.3) / Fraction(7.0)] * 3,
            Fraction(1, 10),
            "inconclusive",
        ),
    ],
    ids=[
        "median-1.005",
        "above",
        "spread",
        "spread-wide-band",
        "median-on-edge",
        "interval-above",
        "median-on-wide-edge",
        "interval-touches-edge",
        "float-ratio-on-upper-edge",
        "float-ratio-on-lower-edge",
        "within-the-slack-above",
        "within-the-slack-below",
        "past-the-slack-above",
        "past-the-slack-below",
        "interval-on-upper-edge-as-float-ratio",
        "interval-on-lower-edge-as-float-ratio",
    ],
)
def test_band_verdict(
    ratios: list[Fraction], tolerance: Fraction, verdict: str
) -> None:
    """The float-ratio cases are rates of 7.7 and 6.3 against 7.0, exactly 1.1 and
    0.9 of it in their decimal counts, whose floats put the exact ratio a few ulps
    outside the band, which each edge reads as on it. The slack cases hold 12
    equal ratios a relative 5e-10 or 2e-9 past an edge, so each falls within the
    1e-9 slack of the edge or past it, and is `pass` or `out_of_band`. The last two
    cases have a median past the band and an interval that ends at an edge in
    float ratios, so the interval does not lie wholly outside the band."""
    assert band_verdict(ratios, tolerance) == verdict


@pytest.mark.parametrize(
    ("k", "n", "bounds"),
    [
        (1, 10, (0.0025286, 0.44502)),
        (5, 10, (0.18709, 0.81291)),
        (0, 1, (0.0, 0.975)),
        (1, 1, (0.025, 1.0)),
        (0, 1000, (0.0, 1 - 0.025 ** (1 / 1000))),
        (58, 73_651_204, (5.9798e-07, 1.0180e-06)),
        (2468, 146_953, (0.016144, 0.017465)),
        (47, 527_419, (6.5478e-05, 1.1850e-04)),
    ],
)
def test_binomial_bounds(k: int, n: int, bounds: tuple[float, float]) -> None:
    assert binomial_bounds(k, n) == pytest.approx(bounds, rel=5e-5)


@pytest.mark.parametrize(("k", "n"), [(3, 2), (0, 0), (-1, 5)])
def test_binomial_bounds_rejects(k: int, n: int) -> None:
    message = f"^binomial_bounds needs 0 <= k <= n and n > 0, got k={k} n={n}$"
    with pytest.raises(ValueError, match=message):
        binomial_bounds(k, n)


@pytest.mark.parametrize(
    ("n", "upper"), [(1, 0.95), (149_267, 2.00694e-05), (3_000_000, 9.98577e-07)]
)
def test_zero_upper(n: int, upper: float) -> None:
    """The one-sided bound, not the two-sided interval's 1 - 0.025 ** (1 / n), and
    not the rule of three's 3 / n, which is 1.0e-06 at 3,000,000."""
    assert zero_upper(n) == pytest.approx(upper, rel=5e-5)


@pytest.mark.parametrize(
    ("k", "n", "text"),
    [
        (113, 1_087_342, "1.04e-4 [8.56e-5, 1.25e-4]"),
        (2, 3000, "6.67e-4 [8.07e-5, 2.41e-3]"),
        (8431, 562_907, "1.50e-2 [1.47e-2, 1.53e-2]"),
        (0, 739_516, "< 4.05e-6"),
    ],
)
def test_share_text(k: int, n: int, text: str) -> None:
    """Three digits in scientific form at every size, never `8.56e-05` or
    `0.000667`, and a share seen in no trial reads as its one-sided bound."""
    assert share_text(k, n) == text


def document(**fields: Any) -> XcheckDocument:
    """A compare document of a fio ratio case on xfs that passed, with `fields`
    replacing its own."""
    doc: dict[str, Any] = {
        "schema": "prism.xcheck/v1",
        "case": "agent.session/steady-lstat",
        "scenario": "agent.session",
        "scenario_version": 8,
        "mode": "compare",
        "row": "lstat",
        "statistic": "mean time of one lstat",
        "params": {"agents_per_rank": 1},
        "world_size": 1,
        "num_nodes": 1,
        "fs_type": "xfs",
        "export": None,
        "source_digest": "3f1c9a20b7d4",
        "bundle_digest": None,
        "run_ids": ["agent.session-20261110T101500Z-1a2b3c4d"],
        "tool": XcheckTool(name="fio", license="GPL-2.0", version="fio-3.43"),
        "started_at": "2026-11-10T10:15:00.000000Z",
        "samples": [
            XcheckSample(round=0, side="prism", t_start_s=0, wall_s=1.5, value=2e6),
            XcheckSample(
                round=0, side="reference", t_start_s=1.5, wall_s=1, value=Count(3, 4)
            ),
        ],
        "notes": [],
        "verdict": "pass",
        "reason": None,
        "result": RatioResult(
            median_ratio=0.97256, interval=(0.9596, 0.98544), band=(0.9, 1.1)
        ),
    }
    return XcheckDocument.model_validate({**doc, **fields})


def test_document_round_trip() -> None:
    doc = document()
    text = doc.model_dump_json(by_alias=True)
    assert json.loads(text)["schema"] == "prism.xcheck/v1"
    assert XcheckDocument.model_validate_json(text) == doc
    with pytest.raises(ValidationError, match=r"schema\n  Field required"):
        XcheckDocument.model_validate({"schema_version": 2, "run_id": "x"})


CLAMPED = "the tool counts 4563 violations in 4000 checks, judged as 4000"
OUTCOME = OutcomeResult(
    prism=Count(40000, 80000),
    reference=Count(0, 8000),
    prism_bounds=binomial_bounds(40000, 80000),
    reference_bounds=binomial_bounds(0, 8000),
)


@pytest.mark.parametrize(
    ("fields", "text"),
    [
        (
            {},
            "PRISM/fio 0.973, interval 0.960 to 0.985, band 0.9 to 1.1 (provisional)",
        ),
        (
            {"mode": "aa"},
            "fio/fio 0.973, interval 0.960 to 0.985, band 0.9 to 1.1 (provisional)",
        ),
        (
            {"verdict": "below_floor", "reason": "reference median 1.8 us is low"},
            "PRISM/fio 0.973, but the reference median 1.8 us is low",
        ),
        (
            {"result": OUTCOME},
            (
                "PRISM 40000 of 80000 (5.00e-01 [4.97e-01, 5.03e-01]) "
                "vs fio 0 of 8000 (< 4.61e-04)"
            ),
        ),
        (
            {
                "verdict": "inconclusive",
                "reason": "fewer than 10 checks (PRISM 4, tool 4)",
                "result": OutcomeResult(
                    prism=Count(0, 4),
                    reference=Count(0, 4),
                    prism_bounds=None,
                    reference_bounds=None,
                ),
            },
            "fewer than 10 checks (PRISM 4, tool 4)",
        ),
        (
            {
                "verdict": "out_of_band",
                "reason": CLAMPED,
                "result": OutcomeResult(
                    prism=Count(0, 4000),
                    reference=Count(4563, 4000),
                    prism_bounds=binomial_bounds(0, 4000),
                    reference_bounds=binomial_bounds(4000, 4000),
                ),
            },
            (
                "PRISM 0 of 4000 (< 9.22e-04) vs fio 4563 of 4000 (1.00e+00 "
                f"[9.99e-01, 1.00e+00]); {CLAMPED}"
            ),
        ),
        (
            {"verdict": "not_run", "reason": "fio not found", "result": None},
            "fio not found",
        ),
    ],
    ids=[
        "ratio",
        "aa",
        "below-floor",
        "outcome",
        "outcome-unjudged",
        "outcome-clamped",
        "not-run",
    ],
)
def test_result_text(fields: dict[str, Any], text: str) -> None:
    assert result_text(document(**fields)) == text


@pytest.mark.parametrize(
    ("line", "version"),
    [
        ("fio-3.43", "fio-3.43"),
        ("3.34.1 2021-01-20 14:10:07 10e20c0b", "3.34.1"),
        ("hyperfine 2.0.0", "2.0.0"),
        ("GNU bash, version 5.1.8(1)-release (x86_64-redhat-linux-gnu)", "5.1.8"),
        ("flock from util-linux 2.37.4", "2.37.4"),
        ("no number here", "unknown"),
        (None, "unknown"),
    ],
)
def test_display_version(line: str | None, version: str) -> None:
    assert display_version(line) == version


@pytest.mark.parametrize(
    ("mode", "verdict", "note"),
    [
        ("compare", "out_of_band", ""),
        ("aa", "below_floor", " (A/A: expected)"),
        ("aa", "inconclusive", " (A/A: FAILED)"),
        ("control", "out_of_band", " (control: expected)"),
        ("control", "pass", " (control: FAILED)"),
    ],
)
def test_mode_note(mode: Mode, verdict: Verdict, note: str) -> None:
    """A control must end out of band and an A/A run must pass or fall below the
    floor; a compare run's verdict needs no note."""
    assert mode_note(mode, verdict) == note
