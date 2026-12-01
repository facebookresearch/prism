# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.board` at `flushes=240` on 2 subprocess ranks started by `prism launch`,
one writer and one reader of 10 KiB posts: the largest resident set of any process
stays under 300 MiB, because the reader judges each read between ops and the
writer builds each generation just before it is due."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from prism_bench.scenarios import load_scenario

pytestmark = pytest.mark.integration

# Runs its arguments as a child and prints the largest resident set, in KiB, of
# any descendant it waited for, `prism launch` and the ranks it reaped included.
PEAK = (
    "import resource, subprocess, sys\n"
    "code = subprocess.run(sys.argv[1:]).returncode\n"
    "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)\n"
    "sys.exit(code)\n"
)


def test_forum_length_board_memory(tmp_path: Path) -> None:
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    sets = [
        "flushes=240",
        "posts_per_flush=1",
        "post_size=10KiB",
        "publish=replace",
        "check=digest",
        "placement=same_node",
        "duration_s=null",
    ]
    proc = subprocess.run(
        [sys.executable, "-c", PEAK, sys.executable, "-m", "prism_bench", "launch"]
        + ["--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["swarm.board", "--target", str(target), "--out", str(out)]
        + [arg for s in sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["scenario_version"]) == (
        "ok",
        load_scenario("swarm.board").version,
    )
    assert int(proc.stdout.split()[-1]) < 300 * 1024
