# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Only storage/buffers.py, under src/prism_bench, holds the text `.randbytes(`."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "prism_bench"


def test_only_buffers_holds_randbytes() -> None:
    """No .py file under src/prism_bench other than storage/buffers.py contains
    `.randbytes(`, because `randbytes` raises `OverflowError` from 2**28 bytes on
    CPython 3.10 and 3.12."""
    holders = [
        path.relative_to(SRC).as_posix()
        for path in sorted(SRC.rglob("*.py"))
        if b".randbytes(" in path.read_bytes()
    ]
    assert holders == ["storage/buffers.py"]
