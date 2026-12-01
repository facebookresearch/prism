# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The site's `cache_drop` hook on subprocess ranks as 2 simulated nodes: the lowest
preparing rank of each node runs it once before each cold phase, also beside a cold
neighbor on the same nodes, and each phase's `cache` says which drop ran."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.storage.posix import mount_entry

pytestmark = pytest.mark.integration

PRISM = [sys.executable, "-m", "prism_bench"]


READ = {"file_size": "1MiB", "files_per_rank": 1, "cache": "cold"}
# Beside a same_nodes neighbor, local rank 1 of each node leads the neighbor's
# cache preparation, and local rank 0 drops the node's cache once for both roles.
NEIGHBOR = {
    "ranks": 2,
    "scenario": "data.read",
    "params": READ,
    "placement": "same_nodes",
    "lead_s": 0.1,
    "tail_s": 0.1,
}


@pytest.mark.parametrize(
    ("ranks", "params", "neighbor", "expected", "drops"),
    [
        pytest.param(
            8,
            {**READ, "duration_s": None},
            None,
            ["0 0", "4 0"],
            ["hook"],
            id="2-nodes-of-4",
        ),
        pytest.param(
            4,
            {**READ, "duration_s": 0.2},
            NEIGHBOR,
            ["0 0", "2 0"],
            ["hook", "hook", "hook", "hook"],
            id="neighbor",
        ),
    ],
)
def test_hook_once_per_node(
    ranks: int,
    params: dict[str, Any],
    neighbor: dict[str, Any] | None,
    expected: list[str],
    drops: list[str],
    tmp_path: Path,
) -> None:
    mounts = Path("/proc/self/mountinfo").read_text()
    if mount_entry(mounts, os.path.realpath(tmp_path)).fs_type == "tmpfs":
        pytest.skip("cold exits 3 on tmpfs, whose pages cannot be dropped")
    log = tmp_path / "hook.log"
    job = JobSpec(
        job_id="cafe00000048",
        scenario="data.read",
        params=params,
        target=str(tmp_path),
        ranks=ranks,
        repeat_index=0,
        neighbor=None if neighbor is None else NeighborSpec.model_validate(neighbor),
        cache_drop=["sh", "-c", f"echo $RANK $LOCAL_RANK >> {log}"],
    )
    job_file = tmp_path / "job.json"
    job_file.write_text(job.model_dump_json())
    out = tmp_path / "records"
    argv = [*PRISM, "launch", "--ranks", str(ranks), "--nodes", "2", "--", *PRISM]
    argv += ["run", "data.read", "--job", str(job_file), "--out", str(out)]
    proc = subprocess.run(argv, check=False, capture_output=True, timeout=120)
    assert proc.returncode == 0, proc.stderr.decode()

    lines = log.read_text().splitlines()
    assert sorted(set(lines)) == expected
    assert lines.count(expected[0]) == lines.count(expected[1])
    [record] = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert [p["cache"]["drop_method"] for p in record["phases"]] == drops
