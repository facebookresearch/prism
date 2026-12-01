# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op of `agent.append_log` does, on its contract case."""

from check_scenario import PhaseShape, run_case

NAME = "agent.append_log"
CASE = {"records_per_rank": 3, "record_size": 512}


def test_shape() -> None:
    assert list(run_case(NAME, CASE).phases) == [
        PhaseShape(
            "append",
            ops=3,
            bytes=1536,
            wall_ns=42,
            calls_per_op={"fsync": 1.0, "write": 1.0},
        ),
    ]
