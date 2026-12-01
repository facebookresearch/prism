# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op of `workflow.mixed_dir` does, on its contract case."""

from check_scenario import PhaseShape, run_case

NAME = "workflow.mixed_dir"
CASE = {"steps": 2, "large_size": 65536, "small_size": 512, "small_per_large": 3}


def test_shape() -> None:
    assert list(run_case(NAME, CASE).phases) == [
        PhaseShape(
            "large",
            ops=2,
            bytes=131072,
            wall_ns=56,
            calls_per_op={"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0},
        ),
        PhaseShape(
            "small",
            ops=6,
            bytes=3072,
            wall_ns=168,
            calls_per_op={"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0},
        ),
    ]
