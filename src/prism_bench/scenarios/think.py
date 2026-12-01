# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Think time, the planned pause between two of an agent's steps: its mean,
spread, and words for a scenario's params, the think profiles that
`think_dist=profile` draws pauses from, and `stratified_uniforms`, seeded uniform
draws with one draw in each stratum of a block."""

from __future__ import annotations

import functools
import itertools
import math
import random
from collections.abc import Mapping
from statistics import NormalDist, fmean
from typing import Any, Literal

from pydantic import Field, PositiveInt, model_validator

from prism_bench.scenarios.agent_profiles import (
    PROFILE_DIR,
    Profile,
    check_quantiles,
    read_profiles,
)

_NORMAL = NormalDist()

THINK_PROFILE_DIR = PROFILE_DIR / "think"
"""The think profiles installed with PRISM, one `<name>@<version>.json` file each."""

THINK_PARAMS = (
    "think_ms",
    "think_dist",
    "think_sigma",
    "think_profile",
    "think_scale",
    "think_max_ms",
)
"""The `agent.session` params that set its think time, which `think_words`
words."""

MAX_THINK_SCALE = 1000
"""The largest `think_scale`, which keeps a pause of the installed profiles, at most
141 s, under `MAX_WAIT_S`."""

_PROFILE_CELLS = 4096
"""Equal-probability cells of the midpoint rule that gives a profile's moments."""


class ThinkProfile(Profile):
    """A think profile, the `prism.think_profile/v1` document: `quantiles` lists
    `[p, seconds]` knots of the distribution of pauses, each two finite numbers,
    from p 0.0 to p 1.0, with p increasing and seconds above 0 and never
    decreasing, and `n` counts the pauses they were taken from."""

    schema_: Literal["prism.think_profile/v1"] = Field(alias="schema")
    n: PositiveInt
    quantiles: tuple[tuple[float, float], ...]

    @model_validator(mode="after")
    def _knots(self) -> ThinkProfile:
        check_quantiles(self.quantiles, "seconds")
        if self.quantiles[0][1] <= 0:
            raise ValueError("seconds must be above 0")
        return self

    def seconds(self, u: float) -> float:
        """Return the pause in s at probability `u` in [0, 1]. The log of the
        seconds is linear in p between two knots."""
        (p0, s0), (p1, s1) = next(
            pair for pair in itertools.pairwise(self.quantiles) if u <= pair[1][0]
        )
        # Rounding can put the product an ulp above the upper knot.
        return min(s0 * math.pow(s1 / s0, (u - p0) / (p1 - p0)), s1)


@functools.cache
def think_profiles() -> dict[str, ThinkProfile]:
    """Return the installed think profiles by `<name>@<version>`, in name and
    version order, read once per process from `THINK_PROFILE_DIR` by
    `read_profiles`, which names the first broken file."""
    return read_profiles(THINK_PROFILE_DIR, ThinkProfile)


def installed_profiles() -> str:
    """Return the installed think profiles as `a@1, b@2`, or `none`, for a
    message."""
    return ", ".join(think_profiles()) or "none"


@functools.cache
def _cell_seconds(table: ThinkProfile) -> tuple[float, ...]:
    """Return the pause in s at the middle of each of the `_PROFILE_CELLS`
    equal-probability cells of `table`."""
    return tuple(
        table.seconds((i + 0.5) / _PROFILE_CELLS) for i in range(_PROFILE_CELLS)
    )


def _moments(params: Mapping[str, Any]) -> tuple[float, float]:
    """Return the mean and the mean square of one pause of `agent.session`, in ns
    and ns squared, after `think_scale` and `think_max_ms`. A param the record
    lacks counts at its default."""
    scale = params.get("think_scale", 1.0)
    cap = params.get("think_max_ms")
    dist = params.get("think_dist", "exponential")
    if dist == "profile":
        table = think_profiles()[params["think_profile"]]
        c = math.inf if cap is None else cap * 1_000_000
        gaps = [min(s * 1e9 * scale, c) for s in _cell_seconds(table)]
        return fmean(gaps), fmean(g * g for g in gaps)
    m = params["think_ms"] * scale * 1_000_000
    if m == 0 or dist == "fixed":
        gap = m if cap is None else min(m, cap * 1_000_000)
        return gap, gap * gap
    if dist == "exponential":
        if cap is None:
            return m, 2 * m * m
        # `expm1` keeps 1 - exp(-r) accurate when the cap is far below the mean.
        r = cap * 1_000_000 / m
        below = -math.expm1(-r)
        return m * below, 2 * m * m * (below - r * math.exp(-r))
    # The moments of a lognormal cut at the cap: below it the partial moments,
    # above it the cap times the chance of a longer draw.
    sigma = params["think_sigma"]
    if cap is None:
        return m, m * m * math.exp(sigma * sigma)
    c = cap * 1_000_000
    mu = math.log(m) - sigma * sigma / 2
    z = (math.log(c) - mu) / sigma
    over = 1 - _NORMAL.cdf(z)
    mean = m * _NORMAL.cdf(z - sigma) + c * over
    square = m * m * math.exp(sigma * sigma) * _NORMAL.cdf(z - 2 * sigma)
    return mean, square + c * c * over


def think_mean_ns(scenario: str, params: Mapping[str, Any]) -> float:
    """Return the mean planned pause between two steps, in ns, that `params` of
    `scenario` give, 0.0 for a scenario without think time."""
    if scenario != "agent.session":
        return 0.0
    return _moments(params)[0]


def has_think(scenario: str, params: Mapping[str, Any]) -> bool:
    """Return whether `params` of `scenario` pause between steps. Every pause of a
    profile is above 0, so only `think_scale` 0 stops them, and the answer never
    reads the profile, which a host that reads the record may lack. `agent.tools`
    always draws its pauses from a profile."""
    if scenario == "agent.tools" or params.get("think_dist") == "profile":
        scale: float = params.get("think_scale", 1.0)
        return scale != 0
    return think_mean_ns(scenario, params) != 0


def think_cv(scenario: str, params: Mapping[str, Any]) -> float:
    """Return the coefficient of variation of one pause, 0.0 without think time."""
    if think_mean_ns(scenario, params) == 0:
        return 0.0
    mean, square = _moments(params)
    # Rounding can leave a variance just below 0 when a cap far below the mean
    # makes every pause almost the cap.
    return math.sqrt(max(square - mean * mean, 0.0)) / mean


def think_words(scenario: str, params: Mapping[str, Any]) -> str:
    """Return `think 0`, or the mean or fixed pause in ms or the think profile,
    which `agent.tools` always names, ` x <think_scale>` when it is not 1, the
    distribution unless a profile gives the pauses, and `, at most
    <think_max_ms> ms` when set, such as
    `think 8215 ms mean x 0.1, lognormal sigma 0.91, at most 60000 ms` or
    `think gaps@1 x 0.1`."""
    if not has_think(scenario, params):
        return "think 0"
    dist = (
        "profile"
        if scenario == "agent.tools"
        else params.get("think_dist", "exponential")
    )
    scale = params.get("think_scale", 1.0)
    cap = params.get("think_max_ms")
    if dist == "profile":
        words = f"think {params['think_profile']}"
    elif dist == "fixed":
        words = f"think {params['think_ms']:g} ms"
    else:
        words = f"think {params['think_ms']:g} ms mean"
    if scale != 1:
        words += f" x {scale:g}"
    if dist == "lognormal":
        words += f", lognormal sigma {params['think_sigma']:g}"
    elif dist != "profile":
        words += f", {dist}"
    if cap is not None:
        words += f", at most {cap:g} ms"
    return words


def stratified_uniforms(key: str, n: int, block: int = 16) -> list[float]:
    """Return `n` seeded uniforms in [0, 1], for `key`, in blocks of `block`. Each
    whole block holds one value from `j / block` to `(j + 1) / block` for each `j`,
    in shuffled order, so a sum of an agent's pauses varies less than with
    independent draws. Rounding can put a value on either end of [0, 1]."""
    out: list[float] = []
    for b in range(-(-n // block)):
        rng = random.Random(f"{key}:strata:{b}")
        cells = [(j + rng.random()) / block for j in range(block)]
        rng.shuffle(cells)
        out.extend(cells)
    return out[:n]
