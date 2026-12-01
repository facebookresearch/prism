# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.sqlite` with `sessions_per_rank` above 1 or with readers under `prism
launch`: each rank's sessions commit inside the rank's window, the ops grow with
the sessions of every rank, readers end with their rank's sessions and pause
`read_interval_ms` between reads, and no session or reader process is left when
the launcher returns."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from smoke import window_faults

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]


def _launch(tmp_path: Path, ranks: int, sets: list[str]) -> dict[str, Any]:
    """Run swarm.sqlite on `ranks` ranks with the params of `sets`, check that it
    passed the smoke job's window rules and left no process or file, and return
    its record."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", str(ranks), "--", sys.executable, "-m", "prism_bench"]
        + ["run", "swarm.sqlite", "--target", str(target), "--out", str(out)]
        + [arg for s in sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    assert window_faults(record) == []
    left = [
        p
        for p in Path("/proc").iterdir()
        if p.name.isdigit() and str(target) in _cmdline(p)
    ]
    assert (left, list(target.iterdir())) == ([], [])
    return record


def _reads(tmp_path: Path, record: dict[str, Any], rank: int) -> int:
    side = tmp_path / "out" / f"{record['run_id']}-swarm" / f"r{rank}-txn.json"
    reads: int = json.loads(side.read_text())["reads"]
    return reads


@pytest.mark.parametrize(
    ("ranks", "sessions", "per_rank"), [(1, 2, [100]), (2, 4, [200, 200])]
)
def test_sessions_scale_per_rank(
    tmp_path: Path, ranks: int, sessions: int, per_rank: list[int]
) -> None:
    sets = ["duration_s=null", "txns_per_rank=50", f"sessions_per_rank={sessions}"]
    record = _launch(tmp_path, ranks, sets)
    assert [r["ops"] for r in record["phases"][0]["per_rank"]] == per_rank


def test_host_sessions_and_readers(tmp_path: Path) -> None:
    """Two ranks of 2 sessions and 2 readers on one node's database: the readers
    end within the window rules after their sessions."""
    sets = ["share=host", "sessions_per_rank=2", "readers_per_rank=2"]
    record = _launch(tmp_path, 2, [*sets, "txns_per_rank=50", "duration_s=null"])
    assert [r["ops"] for r in record["phases"][0]["per_rank"]] == [100, 100]
    assert min(_reads(tmp_path, record, rank) for rank in (0, 1)) >= 2


def test_read_interval_paces_readers(tmp_path: Path) -> None:
    """One reader that pauses 50 ms after each read, beside a session that the
    1 s stonewall stops, reads at most once plus once per whole 50 ms of its rank's
    phase `duration_ns`. The reader starts after the phase starts, each read after
    its first follows a whole pause, and the phase ends after the reader stops,
    which it does only after the session's last commit ends, however far past the
    stonewall. At least 10 reads, one per 100 ms of the stonewall, rule out a
    stalled reader."""
    sets = ["share=host", "readers_per_rank=1", "read_interval_ms=50"]
    sets += ["duration_s=1", "txns_per_rank=200000", "row_size=16"]
    record = _launch(tmp_path, 1, sets)
    phase_ns = record["phases"][0]["per_rank"][0]["duration_ns"]
    assert 10 <= _reads(tmp_path, record, 0) <= 1 + phase_ns // 50_000_000


def _cmdline(proc: Path) -> str:
    try:
        return (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""
