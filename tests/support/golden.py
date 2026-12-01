# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Read the expected output that tests compare byte for byte, kept under
`tests/golden/`, one file or one tree at a time."""

from collections.abc import Sequence
from pathlib import Path

GOLDEN = Path(__file__).resolve().parents[1] / "golden"


def read_golden(name: str, expected: Sequence[str] = ()) -> str:
    """Return the UTF-8 text of `tests/golden/<name>` after checking that it holds
    every `expected` string."""
    golden = (GOLDEN / name).read_text(encoding="utf-8")
    missing = [s for s in expected if s not in golden]
    assert missing == [], f"{name} lacks {missing}"
    return golden


def read_tree(root: Path) -> dict[str, str]:
    """Map the path of each file under `root`, relative to it, to its UTF-8 text."""
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8")
        for p in root.rglob("*")
        if p.is_file()
    }
