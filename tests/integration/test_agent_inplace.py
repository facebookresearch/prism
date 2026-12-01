# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.session` with 4 agents that read and edit one shared file, run by
`prism run`: in-place edits show peers torn reads, which `inplace_atomic` counts
without failing the run, and edits by rename show none."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

SETS = [
    "agents_per_rank=4",
    "share=file",
    "num_files=4",
    "search_files=1",
    "edit_files=1",
    "peer_reads=0",
    "iterations=200",
    "duration_s=null",
    "total_bytes=1MiB",
]


def run(target: Path, edit_mode: str) -> dict[str, Any]:
    """Run the job with `edit_mode` on `target` and return its record."""
    sets = [w for s in [*SETS, f"edit_mode={edit_mode}"] for w in ("--set", s)]
    proc = subprocess.run(
        [sys.executable, "-m", "prism_bench", "run", "agent.session"]
        + ["--target", str(target), "--out", str(target / "out"), "--json", *sets],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    record: dict[str, Any] = json.loads(proc.stdout)
    return record


def test_inplace_edits_tear_shared_reads(tmp_path: Path) -> None:
    """A reader between a peer's `O_TRUNC` and its write reads the file empty or
    short, which every filesystem allows, so of 3 in-place runs at least one
    counts violations, and none fails. Each of the 800 steps judges 4 lstats
    and 1 read, and rank 0 reads the 4 files. The rename run, on the same local
    filesystem, holds `atomic_replace`."""
    found = []
    for _ in range(3):
        [first, second] = run(tmp_path, "inplace")["semantics"]
        found.append(first["violations"])
        assert (first["property"], first["promised"], first["checked"]) == (
            "inplace_atomic",
            False,
            4004,
        )
        assert (second["property"], second["violations"]) == ("no_estale", 0)
        if first["violations"]:
            break
    assert found[-1] > 0, found

    checks = run(tmp_path, "rename")["semantics"]

    assert [(c["property"], c["promised"], c["violations"]) for c in checks] == [
        ("atomic_replace", True, 0),
        ("no_estale", True, 0),
    ]
