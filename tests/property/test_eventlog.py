# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The seal-to-consume delay bound of `swarm.eventlog` over as many calibrations
as the active hypothesis profile draws: wherever each rank's true clock offset
lies within the start and end calibrations' error intervals, the recorded bound
is at least the true delay."""

from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from prism_bench.dist.calibrate import Calibration, on_rank0
from prism_bench.scenarios.swarm_eventlog import segment_outcome

OFFSETS = st.tuples(st.integers(-(10**9), 10**9), st.integers(-(10**9), 10**9))
RTTS = st.tuples(st.integers(0, 10**7), st.integers(0, 10**7))
COUNTS = [
    "torn_tails",
    "bad_lines",
    "duplicated_lines",
    "dangling_lines",
    "dangling_unresolved",
    "short_reads",
    "zero_filled_reads",
    "mismatched_reads",
]


def _calibration(offsets: tuple[int, int], rtts: tuple[int, int]) -> Calibration:
    """Return a calibration of ranks 1 and 2 against rank 0."""
    return Calibration(0, 0, 0, (0, *offsets), (0, *rtts))


@given(
    start=st.tuples(OFFSETS, RTTS),
    end=st.none() | st.tuples(OFFSETS, RTTS),
    write=st.integers(0, 10**12),
    delay=st.integers(0, 10**10),
    data=st.data(),
)
def test_delay_bound_holds(
    start: tuple[tuple[int, int], tuple[int, int]],
    end: tuple[tuple[int, int], tuple[int, int]] | None,
    write: int,
    delay: int,
    data: st.DataObject,
) -> None:
    """Writer rank 1 starts its line at `write` on rank 0's clock, and consumer rank
    2 reads it `delay` ns later. Each reads its own clock, rank 0's plus a true
    offset drawn anywhere in the envelope that `on_rank0` assumes."""
    first = _calibration(*start)
    last = None if end is None else _calibration(*end)
    calibrations = [first] if last is None else [first, last]

    def reading(rank: int, t_ns: int) -> int:
        low = min(c.offsets_ns[rank] - c.offset_err_ns(rank) for c in calibrations)
        high = max(c.offsets_ns[rank] + c.offset_err_ns(rank) for c in calibrations)
        return t_ns + data.draw(st.integers(low, high))

    reports: list[dict[str, Any]] = [
        {
            "writers": [
                {
                    "w": 0,
                    "seals": 0,
                    "defect": False,
                    "line_ns": [],
                    "rename_replays": 0,
                }
            ]
        },
        {
            "writers": [
                {
                    "w": 1,
                    "seals": 1,
                    "defect": False,
                    "line_ns": [reading(1, write)],
                    "rename_replays": 0,
                }
            ]
        },
        {
            "seen": [[0, []], [1, [[0, reading(2, write + delay)]]]],
            "counts": dict.fromkeys(COUNTS, 0),
            "faults": {"estale": 0},
        },
    ]
    got = segment_outcome(reports, lambda r, t: on_rank0(t, r, first, last), False)
    assert got.delay_max_ns is not None
    assert got.delay_max_ns >= delay
