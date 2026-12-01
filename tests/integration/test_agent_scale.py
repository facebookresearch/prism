# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.session` with many forked agents on one rank, run by `prism run`:
under `release=deadline` every agent of every phase waits for one shared start
time, and a slow gather of the agents' reports gives the steady row of `prism
report` the `harness ceiling:` caveat."""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from prism_bench.cli import main
from prism_bench.measure import Recorder
from prism_bench.scenarios.base import PhaseSpec, RunContext
from prism_bench.scenarios.workers import Workers

pytestmark = pytest.mark.integration

SETS = [
    "agents_per_rank=64",
    "release=deadline",
    "duration_s=2",
    "num_files=20",
    "search_files=4",
    "total_bytes=64KiB",
    "cleanup=true",
]


def test_deadline_release_live(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each phase's start time is 2 ms plus 20 us for each of the 64 agents after
    the phase start, and each of the 64 agents reports its go miss."""
    out = tmp_path / "out"
    argv = ["run", "agent.session", "--target", str(tmp_path), "--out", str(out)]
    for s in SETS:
        argv += ["--set", s]

    assert main([*argv, "--json"]) == 0

    run_id = json.loads(capsys.readouterr().out)["run_id"]
    raws = {}
    for phase in ("startup", "steady", "cleanup"):
        raw = json.loads((out / f"{run_id}-agent" / f"r0-{phase}.json").read_text())
        raws[phase] = (raw["release_margin_ns"], raw["release_go_miss_ns"]["n"])
    assert raws == {p: (3_280_000, 64) for p in ("startup", "steady", "cleanup")}


def test_harness_ceiling_live_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A rank that, once its 8 agents' reports are in, sleeps a tenth of the phase
    so far before it reads its clock spends about 9% of the steady phase after the
    last agent op, over 1% however late the agents end, so `prism report` gives
    the steady row the caveat."""
    finish = Workers.finish

    def slow_finish(
        self: Workers, ctx: RunContext, phase: PhaseSpec, rec: Recorder, *rest: Any
    ) -> list[dict[str, Any]]:
        frames = finish(self, ctx, phase, rec, *rest)
        time.sleep((ctx.clock.now_ns() - rec.t0_ns) / 10 / 10**9)
        return frames

    monkeypatch.setattr(Workers, "finish", slow_finish)
    out = tmp_path / "out"
    argv = ["run", "agent.session", "--target", str(tmp_path), "--out", str(out)]
    for s in ["agents_per_rank=8", "duration_s=2", "num_files=20", "search_files=4"]:
        argv += ["--set", s]
    assert main([*argv, "--set", "total_bytes=64KiB"]) == 0
    capsys.readouterr()
    assert main(["report", str(out)]) == 0
    assert "harness ceiling: gathering agent reports took" in capsys.readouterr().out
