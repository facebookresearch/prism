# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""On the ext4, xfs, and tmpfs beds, `agent.session` with `walk=readdir` lists
every directory of the agent's files each step and finds every file in the
listing, in whatever order the filesystem returns the names."""

import json
from pathlib import Path

import pytest

from prism_bench.cli import main

pytestmark = pytest.mark.integration


def test_walk_readdir_on_beds(
    beds: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each of the 20 steps lists 10 directories and lstats their 1000 files."""
    walks = {}
    for fs in ("ext4", "xfs", "tmpfs"):
        out = tmp_path / fs
        argv = ["run", "agent.session", "--target", str(beds[fs]), "--out", str(out)]
        for s in ("walk=readdir", "files_per_dir=100", "iterations=20"):
            argv += ["--set", s]
        assert main([*argv, "--json"]) == 0
        run_id = json.loads(capsys.readouterr().out)["run_id"]
        steady = json.loads((out / f"{run_id}-agent" / "r0-steady.json").read_text())
        walks[fs] = (steady["step_part_ns"]["walk"]["ops"], steady["walk_unlisted"])

    assert walks == {fs: (20 * 1010, 0) for fs in ("ext4", "xfs", "tmpfs")}
