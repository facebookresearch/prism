# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.session` under a real `RLIMIT_NOFILE` too low for its agents, run by
`prism run`: setup refuses before any agent forks."""

import json
import re
import resource
import subprocess
import sys
from pathlib import Path

import pytest

from prism_bench.scenarios import agent
from prism_bench.scenarios.agent import AgentSessionParams

pytestmark = pytest.mark.integration


def test_preflight_refuses_low_nofile(tmp_path: Path) -> None:
    """600 agents need their 600 sockets beside the descriptors the rank holds,
    plus 64, more than a hard `RLIMIT_NOFILE` of 512, so the job exits 2 with
    kind `context_conflict` and leaves nothing on the target. A host whose pids
    or nproc limits, checked first, cannot hold the agents skips."""
    # Every check from the open files on is lifted, so only pids or nproc fail.
    roomy = agent._preflight_facts()._replace(
        nofile_hard=1 << 62,
        file_max=1 << 62,
        phys_bytes=1 << 62,
        mem_available_bytes=None,
        cgroup_room_bytes=None,
    )
    params = AgentSessionParams.model_validate({"agents_per_rank": 600})
    early = agent._preflight_verdict(roomy, params, 1, 0).failure
    if early is not None:
        pytest.skip(early)
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_NOFILE, (512, 512))

    proc = subprocess.run(
        [sys.executable, "-m", "prism_bench", "run", "agent.session"]
        + ["--target", str(target), "--out", str(out), "--json"]
        + ["--set", "agents_per_rank=600"],
        preexec_fn=limit,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    error = json.loads(proc.stdout)["error"]
    assert (proc.returncode, error["kind"]) == (2, "context_conflict"), proc.stderr
    found = re.fullmatch(
        r"agent\.session rank 0 needs (\d+) open files in one process \(600 agent "
        r"sockets beside the (\d+) descriptors the rank holds\), above the hard "
        r"RLIMIT_NOFILE 512\. Raise it with ulimit -Hn",
        error["message"],
    )
    assert found is not None, error["message"]
    assert int(found[1]) == int(found[2]) + 664
    assert list(target.iterdir()) == []
