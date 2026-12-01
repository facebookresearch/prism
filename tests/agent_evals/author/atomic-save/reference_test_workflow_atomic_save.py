# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op of `workflow.atomic_save` does, on its contract case."""

from check_scenario import PhaseShape, run_case

NAME = "workflow.atomic_save"
CASE = {"saves_per_rank": 3, "file_size": 4096}


def test_shape() -> None:
    assert list(run_case(NAME, CASE).phases) == [
        PhaseShape(
            "save",
            ops=3,
            bytes=12288,
            wall_ns=105,
            calls_per_op={
                "close": 1.0,
                "fsync": 1.0,
                "open": 1.0,
                "rename": 1.0,
                "write": 1.0,
            },
        ),
    ]
