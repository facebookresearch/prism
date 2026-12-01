# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted examples of the rule `floor` of tools/scenario_boundary.py. Each
`# boundary:` comment names the sites of its line. The module never runs."""

from prism_bench.scenarios.base import Floor


def assignments(top: int, tops: list[int], i: int, v: int) -> tuple[int, int]:
    top = max(top, v)  # boundary: floor
    tops[i] = max(tops[i], v)  # boundary: floor
    other = top = max(v, top)  # boundary: floor
    return other, top


class Initial:
    def __init__(self, top: int) -> None:
        self.top = top


class Planted(Initial):
    def assign(self, v: int) -> None:
        self.top = max(self.top, v)  # boundary: floor

    def annotate(self, v: int) -> None:
        self.top: int = max(self.top, v)  # boundary: floor


def comparisons(top: int, v: int, enabled: bool) -> tuple[int, int]:
    updates = 0
    if top < v:  # boundary: floor
        top = v
        updates += 1
    if top <= v:  # boundary: floor
        top = v
        updates += 1
    if v > top:  # boundary: floor
        top = v
        updates += 1
    if v >= top:  # boundary: floor
        top = v
        updates += 1
    if enabled and v > top:  # boundary: floor
        top = v
        updates += 1
    return top, updates


def allowed(
    top: int, low: int, v: int, limit: int, enabled: bool
) -> tuple[int, int, int, int]:
    updates = 0
    low = min(low, v)
    if v < low:
        low = v
        updates += 1
    other = max(top, v)
    if top < v:
        top = v + 1
    if top < v:
        if enabled:
            top = v
        updates += 1
    if top < v < limit:
        top = v
    if enabled or v > top:
        top = v
    floor = Floor(top)
    floor.see(v)
    return top, low, other, updates
