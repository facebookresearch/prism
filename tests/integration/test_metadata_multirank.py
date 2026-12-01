# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`metadata.list` under the `shared` layout and `metadata.stat` with `revisit_s`
across subprocess ranks started by `prism launch`: every listing sees the files of
all ranks, and each rank starts every revisit stat on a real clock in time."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from support.ranks import HANG_S

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]


def test_shared_list_sees_every_rank(tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "4", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["metadata.list", "--target", str(target), "--set", "layout=shared"]
        + ["--set", "files_per_rank=250", "--set", "listings=5", "--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["phases"][-1]["ops"]) == ("ok", 20)
    assert list(target.iterdir()) == []


def test_revisit_two_ranks(tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["metadata.stat", "--target", str(target), "--set", "revisit_s=0.2,0.4"]
        + ["--set", "files_per_rank=20", "--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    phases = json.loads(path.read_text())["phases"]
    assert [p["name"] for p in phases] == [
        "warm-0.2",
        "stat-0.2",
        "warm-0.4",
        "stat-0.4",
    ]
    for p in phases[1::2]:
        assert (p["revisit"]["due"], p["revisit"]["done"]) == (160, 160)
        assert p["revisit"]["bridge_ns"] > 0
    assert list(target.iterdir()) == []
