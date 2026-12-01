# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The rules that judge an independent tool against PRISM over rounds that run both:
the band verdict of the median of the per-round ratios and its order-statistic
interval, which `prism selfcheck` and `tools/xcheck/judge.py` judge by, and the
exact binomial bounds of a counted share, with the prism.xcheck/v1 document that
`tools/xcheck/kit.py` writes."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.stats import above, below

Verdict = Literal["pass", "below_floor", "not_run", "inconclusive", "out_of_band"]
"""How a cross-check ended. `not_run` means it judged nothing, because a tool was
missing, a run failed, or a sample could not be read."""
Side = Literal["prism", "reference"]
"""The two sides of a cross-check: PRISM and the reference tool."""
Mode = Literal["compare", "aa", "control"]
"""How a cross-check ran: PRISM against the tool, `aa`, a second run of the tool in
PRISM's place, or `control`, the tool doing different work on purpose."""
BandVerdict = Literal["pass", "inconclusive", "out_of_band"]

BAND_VERDICTS: tuple[BandVerdict, ...] = ("pass", "inconclusive", "out_of_band")
"""Every verdict of `band_verdict`, from best to worst. A report's verdict is its
worst row's."""


def order_interval(ratios: Sequence[Fraction]) -> tuple[Fraction, Fraction]:
    """Return the 3rd and 10th smallest of 12 ratios. When rounds are independent,
    the interval holds the median of the distribution the ratios come from with
    probability 1 - 2 P(Bin(12, 1/2) <= 2) = 0.961, whatever that distribution (the
    order-statistic interval for a median). Raises ValueError for any other count of
    ratios, since the probability holds for 12 only."""
    if len(ratios) != 12:
        raise ValueError(f"order_interval needs 12 ratios, got {len(ratios)}")
    s = sorted(ratios)
    return s[2], s[9]


def band_verdict(ratios: Sequence[Fraction], tolerance: Fraction) -> BandVerdict:
    """Return `pass` when the median of the 12 ratios lies from `1 - tolerance` to
    `1 + tolerance`, inclusive, `out_of_band` when their `order_interval` lies
    wholly below `1 - tolerance` or wholly above `1 + tolerance`, and
    `inconclusive` otherwise, when the median is outside the band but the ratios
    spread across it. So it never passes a median outside the band. Both tests read
    an edge by `stats.below` and `stats.above`, within a relative 1e-9 of the edge,
    since a ratio of two rates that their counts put exactly at an edge lands a few
    ulps past it when the rates are floats. Each edge has that one slack in both
    tests, so 12 equal ratios are `pass` or `out_of_band`, never `inconclusive`."""
    low, high = 1 - tolerance, 1 + tolerance
    median = statistics.median(ratios)
    if not below(median, low) and not above(median, high):
        return "pass"
    lo, hi = order_interval(ratios)
    if below(hi, low) or above(lo, high):
        return "out_of_band"
    return "inconclusive"


@dataclass(frozen=True)
class Count:
    """`k` outcomes, such as lost appends, in `n` checks."""

    k: int
    n: int


def binomial_bounds(k: int, n: int) -> tuple[float, float]:
    """Return the exact two-sided 95% Clopper-Pearson interval of the share of `k`
    outcomes in `n` trials: the shares at which `k` or more outcomes, and `k` or
    fewer, each have probability 0.025, with 0 for `k` 0 and 1 for `k` equal to `n`.
    Raises ValueError unless 0 <= k <= n and n > 0."""
    if not 0 <= k <= n or n == 0:
        raise ValueError(
            f"binomial_bounds needs 0 <= k <= n and n > 0, got k={k} n={n}"
        )
    # P(X >= k) at share p is I_p(k, n - k + 1), and P(X <= k) is 1 - I_p(k + 1, n - k).
    lo = 0.0 if k == 0 else _invert(lambda p: _beta_cdf(k, n - k + 1, p), 0.025)
    hi = 1.0 if k == n else _invert(lambda p: _beta_cdf(k + 1, n - k, p), 0.975)
    return lo, hi


def zero_upper(n: int) -> float:
    """Return the exact one-sided 95% upper bound of the share of an outcome seen in
    none of `n` trials, `1 - 0.05 ** (1 / n)`, the share at which 0 outcomes have
    probability 0.05, about 3/n for large `n` (Hanley and Lippman-Hand, "If nothing
    goes wrong, is everything all right?", JAMA 1983)."""
    return 1 - math.pow(0.05, 1 / n)


def share_bounds(k: int, n: int) -> tuple[float, float]:
    """Return the 95% bounds of the share of `k` outcomes in `n` trials: 0 and
    `zero_upper` for no outcome, else the two-sided `binomial_bounds`. Raises
    ValueError as `binomial_bounds` does."""
    return (0.0, zero_upper(n)) if k == 0 else binomial_bounds(k, n)


def share_text(k: int, n: int) -> str:
    """Return the share of `k` outcomes in `n` trials with its `share_bounds`, such
    as `1.29e-4 [1.17e-4, 1.43e-4]`, or `< 9.99e-7` for no outcome. Raises
    ValueError as `binomial_bounds` does."""
    low, high = share_bounds(k, n)
    if k == 0:
        return f"< {sci(high)}"
    return f"{sci(k / n)} [{sci(low)}, {sci(high)}]"


def sci(x: float) -> str:
    """Return `x` with three digits in scientific form at every size, `8.79e-5` for
    8.7872e-5, where `.3g` would pad the exponent, `8.79e-05`, and print 0.000667
    as a decimal."""
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _invert(cdf: Callable[[float], float], target: float) -> float:
    # Bisection: 100 halvings of [0, 1] reach float resolution at any share.
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if cdf(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _beta_cdf(a: int, b: int, x: float) -> float:
    # The regularized incomplete beta function I_x(a, b) by its continued fraction,
    # which converges fast on the side of the mean where it is evaluated (Numerical
    # Recipes, 3rd ed., section 6.4).
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return front * _beta_fraction(a, b, x) / a
    return 1 - front * _beta_fraction(b, a, 1 - x) / b


def _beta_fraction(a: int, b: int, x: float) -> float:
    # Modified Lentz evaluation; `tiny` keeps a zero denominator from dividing.
    tiny = 1e-300
    c, d = 1.0, 1 / (1 - (a + b) * x / (a + 1) or tiny)
    h = d
    m = 0
    while True:
        m += 1
        even = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        odd = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        for coef in (even, odd):
            d = 1 / (1 + coef * d or tiny)
            c = 1 + coef / c or tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            return h


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class XcheckTool(_Model):
    """The independent tool of a cross-check, as `tools/xcheck` found it. `path` is
    where the tools directory or `PATH` led, `real` that path with every symlink
    resolved, `version` the first line `--version` printed, `sha256` the hash of the
    file at `real`, `fs_type` the type of the mount holding it, and `origin`
    `pinned` when the tools directory's `tools.json` lists that hash, as
    `tools/xcheck/fetch_tools.sh` writes it, else `host`. A fact that could not be
    read is None, and `error` says why, such as `not found in --tools-dir or on
    PATH`."""

    name: str
    license: str
    path: str | None = None
    real: str | None = None
    version: str | None = None
    sha256: str | None = None
    fs_type: str | None = None
    origin: Literal["pinned", "host"] | None = None
    error: str | None = None


class XcheckSample(_Model):
    """One run of one side of a cross-check: its round, its side, its start in
    seconds after the document's `started_at`, its wall time in seconds as the
    driver timed it, which no verdict reads, and `value`, what the side measured,
    a time in ns or a `Count`."""

    round: int
    side: Side
    t_start_s: float
    wall_s: float
    value: float | Count


class RatioResult(_Model):
    """A judged timing comparison: the median of the per-round ratios of PRISM's
    sample over the tool's, its `order_interval`, and the band it was judged by."""

    median_ratio: float
    interval: tuple[float, float]
    band: tuple[float, float]


class OutcomeResult(_Model):
    """A judged outcome comparison: each side's pooled count and the exact 95%
    interval of its share, both None when the counts could not be judged."""

    prism: Count
    reference: Count
    prism_bounds: tuple[float, float] | None
    reference_bounds: tuple[float, float] | None


class XcheckDocument(_Model):
    """One cross-check of one case on one target, as `tools/xcheck/kit.py run`
    writes it. `params` are every param of PRISM's runs, defaults included, in the
    form a record holds them, such as 4096 for `4KiB`, `export` an anonymized name
    of the target's export, and `world_size`, `num_nodes`, `source_digest`,
    `bundle_digest`, and `run_ids` come from PRISM's records, null and empty when
    no PRISM run finished. Every PRISM run of one document ran on the same ranks
    and nodes, and a document written before the kit recorded them has none.
    `result` holds the judged numbers, null on `not_run`, and `reason` says why the
    verdict is not decided by them, or which outcome count above its checks was
    judged as all of them, null otherwise."""

    schema_: Literal["prism.xcheck/v1"] = Field(alias="schema")
    case: str
    scenario: str
    scenario_version: int | None
    mode: Mode
    row: str
    statistic: str
    params: dict[str, Any]
    world_size: int | None = None
    num_nodes: int | None = None
    fs_type: str
    export: str | None
    source_digest: str | None
    bundle_digest: str | None
    run_ids: list[str]
    tool: XcheckTool
    started_at: str
    samples: list[XcheckSample]
    notes: list[str]
    verdict: Verdict
    reason: str | None
    result: RatioResult | OutcomeResult | None


def result_text(doc: XcheckDocument) -> str:
    """Return the judged numbers of `doc` in words, such as `PRISM/fio 0.973,
    interval 0.960 to 0.985, band 0.9 to 1.1 (provisional)`, followed by the
    `reason` when the ratio did not decide or an outcome count was above its
    checks, or the `reason` alone when nothing was judged. An A/A document names
    the tool on both sides."""
    tool = doc.tool.name
    left = tool if doc.mode == "aa" else "PRISM"
    r = doc.result
    if isinstance(r, RatioResult):
        ratio = f"{left}/{tool} {r.median_ratio:.3f}"
        if doc.reason is not None:
            return f"{ratio}, but the {doc.reason}"
        (lo, hi), (b_lo, b_hi) = r.interval, r.band
        return (
            f"{ratio}, interval {lo:.3f} to {hi:.3f}, "
            f"band {b_lo:g} to {b_hi:g} (provisional)"
        )
    if isinstance(r, OutcomeResult) and r.prism_bounds and r.reference_bounds:
        ours = _share(r.prism, r.prism_bounds)
        theirs = _share(r.reference, r.reference_bounds)
        shares = f"{left} {ours} vs {tool} {theirs}"
        return shares if doc.reason is None else f"{shares}; {doc.reason}"
    return str(doc.reason)


def _share(count: Count, bounds: tuple[float, float]) -> str:
    lo, hi = bounds
    if count.k == 0:
        return f"0 of {count.n} (< {hi:.2e})"
    share = min(count.k, count.n) / count.n
    return f"{count.k} of {count.n} ({share:.2e} [{lo:.2e}, {hi:.2e}])"


def as_expected(mode: Mode, verdict: Verdict) -> bool:
    """Return whether a cross-check ended as its mode expects: `pass`, or
    `below_floor`, for a compare or A/A run, and `out_of_band` for a control, whose
    tool does different work on purpose."""
    if mode == "control":
        return verdict == "out_of_band"
    return verdict in ("pass", "below_floor")


def mode_note(mode: Mode, verdict: Verdict) -> str:
    """Return what follows the result of a control or A/A run, ` (control:
    expected)` or ` (A/A: FAILED)` as `as_expected` judges it, so no reader takes
    its verdict for PRISM's, or "" for a compare run."""
    if mode == "compare":
        return ""
    label = "control" if mode == "control" else "A/A"
    return f" ({label}: {'expected' if as_expected(mode, verdict) else 'FAILED'})"


def display_version(line: str | None) -> str:
    """Return the version number in a tool's version line: its first word that holds
    a digit, cut at its first `(`, such as `5.1.8` from `GNU bash, version
    5.1.8(1)-release`, or `unknown` for None or a line without a digit."""
    for word in (line or "").split():
        if any(c.isdigit() for c in word):
            return word.split("(")[0]
    return "unknown"
