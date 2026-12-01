# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op of `agent.grep_scan` does, on its contract case."""

from check_scenario import PhaseShape, run_case

NAME = "agent.grep_scan"
CASE = {"dirs": 2, "files_per_dir": 2, "file_size": 4096}


def test_shape() -> None:
    assert list(run_case(NAME, CASE).phases) == [
        PhaseShape(
            "scan",
            ops=2,
            bytes=0,
            wall_ns=42,
            calls_per_op={"scandir": 1.0, "stat": 2.0},
        ),
        PhaseShape(
            "read",
            ops=4,
            bytes=16384,
            wall_ns=84,
            calls_per_op={"close": 1.0, "open": 1.0, "readv": 1.0},
        ),
    ]
