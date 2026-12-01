# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The clock every timed span reads: a monotonic nanosecond counter in runs, and a
hand-advanced counter in tests, and `wall_offset`, which maps its readings to the
wall clock."""

import time
from typing import Protocol


class Clock(Protocol):
    """A source of monotonic integer nanoseconds. Only differences between readings
    on one host mean anything."""

    def now_ns(self) -> int: ...


class MonotonicClock:
    """The run clock, `time.perf_counter_ns`."""

    def now_ns(self) -> int:
        return time.perf_counter_ns()


class FakeClock:
    """A clock that moves only when `advance` is called."""

    def __init__(self, start_ns: int = 0) -> None:
        self._ns = start_ns

    def now_ns(self) -> int:
        return self._ns

    def advance(self, ns: int) -> None:
        """Move the clock forward by `ns`. Raises `ValueError` when `ns` is negative."""
        if ns < 0:
            raise ValueError(f"a clock cannot go back, got advance({ns})")
        self._ns += ns


def wall_offset(clock: Clock) -> tuple[int, int]:
    """Return the least and the greatest value that `time.time_ns()` minus
    `clock.now_ns()` can have had at the instant of one wall-clock read. Raises
    nothing.

    The wall read falls between two reads of `clock`, so the offset lies between the
    wall reading less the second and less the first. A process descheduled between
    them widens that range, so this keeps the narrowest of five tries.
    """
    tries = []
    for _ in range(5):
        before = clock.now_ns()
        wall = time.time_ns()
        tries.append((wall - clock.now_ns(), wall - before))
    return min(tries, key=lambda offset: offset[1] - offset[0])
