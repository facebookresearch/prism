# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A rank killed mid-barrier makes every surviving subprocess rank exit 4 with a
`rank_lost` error document naming it."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from support.ranks import HANG_S, free_port

pytestmark = pytest.mark.integration

BENCH_BARRIER = Path(__file__).resolve().parents[2] / "tools" / "bench_barrier.py"
# Runs the tool named by argv[2] and creates the file named by argv[1] once the
# rank's join returns, so the test kills a rank only after every rank joined.
JOINED = """
import runpy, sys
from pathlib import Path
from prism_bench.dist import comm
flag, real = Path(sys.argv[1]), comm.connect
def connect(ctx):
    joined = real(ctx)
    flag.touch()
    return joined
comm.connect = connect
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_rank_lost_on_kill(tmp_path: Path) -> None:
    """Once every rank joined, rank 2 is killed, and ranks 0, 1, and 3, which run
    barriers with no end, each exit 4 naming it. No wait times the host: the kill
    waits for each rank's join, and each survivor has `HANG_S` to exit."""
    port = free_port()
    flags = [tmp_path / f"joined.{rank}" for rank in range(4)]
    ranks = [
        subprocess.Popen(
            [sys.executable, "-c", JOINED, str(flags[rank]), str(BENCH_BARRIER)]
            + ["--backend", "hub", "--warmup", "0", "--iters", str(10**9)],
            env={
                **os.environ,
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": "4",
                "PRISM_RDZV": f"127.0.0.1:{port}",
                "PRISM_RDZV_TIMEOUT_S": str(HANG_S),
            },
            stdout=subprocess.PIPE,
            text=True,
        )
        for rank in range(4)
    ]
    try:
        until = time.monotonic() + HANG_S
        while not all(flag.exists() for flag in flags):
            assert [p.poll() for p in ranks] == [None] * 4, "a rank ended early"
            assert time.monotonic() < until, "the ranks did not join"
            time.sleep(0.01)
        ranks[2].send_signal(signal.SIGKILL)
        outcomes = {}
        for rank in (0, 1, 3):
            stdout, _ = ranks[rank].communicate(timeout=HANG_S)
            outcomes[rank] = (ranks[rank].returncode, json.loads(stdout)["error"])
    finally:
        for p in ranks:
            p.kill()
            p.wait()
    error = {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "details": []}
    assert outcomes == {rank: (4, error) for rank in (0, 1, 3)}
