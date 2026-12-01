# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.board` under `writer_fd=held` on 3 subprocess ranks started by `prism
launch`, one writer that syncs each generation with `fdatasync` and two readers on
one node: on the local test directory, which promises `write_visible`, every read
of every reader pattern sees what the writer appended, and the writer's `append`
phase makes one op per generation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch", "--ranks", "3", "--"]
SETS = [
    "placement=same_node",
    "publish=append",
    "writer_fd=held",
    "flush=fdatasync",
    "post_size=1KiB",
    "flushes=20",
    "duration_s=null",
]


@pytest.mark.parametrize("check", ["size", "digest", "held"])
def test_held_writer_on_real_ranks(tmp_path: Path, check: str) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, sys.executable, "-m", "prism_bench", "run", "swarm.board"]
        + ["--target", str(target), "--out", str(out)]
        + [arg for s in [*SETS, f"check={check}"] for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    checks = [
        (s["property"], s["promised"], s["violations"], s["timed_out"])
        for s in record["semantics"]
    ]
    *_, append = record["phases"]
    assert (
        record["status"],
        record["durability"],
        checks,
        [p["name"] for p in record["phases"]],
        (append["ops"], append["bytes"]),
    ) == (
        "ok",
        "fdatasync",
        [("write_visible", True, 0, 0), ("visible_within_timeout", False, 0, 0)],
        ["visibility", "race", "race-publish", "append"],
        (20, 20 * 4 * 1024),
    )
    raw = out / f"{record['run_id']}-swarm"
    for reader in ("r1", "r2"):
        race = json.loads((raw / f"{reader}-race.json").read_text())
        assert race["timed_out"] == []
