# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`selftest.sleep` through `run_job` on a hand-advanced clock, so every number in its
record is a literal: the fixed-work record, the stonewall stop, and the timing check.
A `require` the host lacks skips the run with a message that says how to add it."""

import json
import shutil
import socket
import sys
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.custody import findings
from support.mounts import thread_rank
from support.planted import run_ranks
from support.records import utc_time
from test_doc_links import ROOT

from prism_bench import runner
from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.measure import Recorder, SpanKind
from prism_bench.runner import run_job
from prism_bench.scenarios.base import RunContext
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from prism_bench.verdict import Finding, Kept


def run_sleep(
    tmp_path: Path,
    params: dict[str, Any],
    extra_ns: Sequence[int] = (),
    code: int = 0,
) -> dict[str, Any]:
    """Run one rank whose op `i` sleeps `extra_ns[i]` past what it asked for."""
    clock = FakeClock()
    extras = iter(extra_ns)
    out = tmp_path / "out"
    got = run_job(
        "selftest.sleep",
        str(tmp_path),
        params,
        out,
        environ={},
        clock=clock,
        sleep=lambda ns: clock.advance(ns + next(extras, 0)),
    )
    assert got == code
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def test_sleep_record_under_fake_clock(tmp_path: Path) -> None:
    record = run_sleep(
        tmp_path, {"sleep_ns": 1000, "ops": 10, "warmup_ops": 2, "bytes_per_op": "4KiB"}
    )
    warmup, measured = record["phases"]
    assert record["params"]["bytes_per_op"] == 4096
    assert [warmup["kind"], measured["kind"]] == ["warmup", "measured"]
    assert {
        k: measured[k]
        for k in [
            "wall_ns",
            "ops",
            "bytes",
            "ops_per_s",
            "throughput_bps",
            "straggler_ratio",
            "timing_quality",
            "stonewall_ns",
            "exhausted_ranks",
        ]
    } == {
        "wall_ns": 10_000,
        "ops": 10,
        "bytes": 40_960,
        "ops_per_s": 1_000_000.0,
        "throughput_bps": 4_096_000_000.0,
        "straggler_ratio": 1.0,
        "timing_quality": "good",
        "stonewall_ns": None,
        "exhausted_ranks": None,
    }
    latency = measured["latency"]
    assert (latency["n"], latency["p50_ns"], latency["p90_ns"], latency["p99_ns"]) == (
        10,
        1000,
        1000,
        None,
    )
    assert (warmup["wall_ns"], warmup["ops"], warmup["latency"]["n"]) == (2000, 2, 2)
    assert record["ranks"]["nodes"] == [socket.gethostname()]
    started = [utc_time(p["started_at"]) for p in (warmup, measured)]
    assert started[1] - started[0] == timedelta(microseconds=2)


@pytest.mark.parametrize(
    ("world", "slow", "planned", "p50", "code"),
    [
        (4, 2, False, 1_000_001, 4),
        (1, 0, False, 1_200_001, 4),
        (4, 2, True, 1_000_001, 0),
    ],
)
def test_sleep_explainer_uses_each_ranks_median(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    slow: int,
    planned: bool,
    p50: int,
    code: int,
) -> None:
    class RankClock(FakeClock):
        def now_ns(self) -> int:
            ns = super().now_ns()
            super().advance(1)
            return ns

        def advance(self, ns: int) -> None:
            super().advance(
                ns + (200_000 if thread_rank() == slow and not planned else 0)
            )

    params = {"sleep_ns": 1_000_000, "ops": 9}
    if planned:
        params.update(straggler_rank=slow, straggler_sleep_ns=200_000)
    codes, record = run_ranks(
        "selftest.sleep",
        tmp_path,
        params,
        world,
        monkeypatch,
        own_clock=RankClock,
    )
    [phase] = record["phases"]
    assert (codes, phase["ops"], phase["latency"]["p50_ns"]) == (
        [code] * world,
        9 * world,
        p50,
    )
    if planned:
        assert record["error"] is None
    else:
        assert record["error"] == {
            "kind": "verify_mismatch",
            "rank": slow,
            "capability": None,
            "message": "median op took 1,200,003 ns for a 1,000,000 ns sleep, "
            "more than tolerance_ns 100,000 off",
        }
    explainer = (
        ROOT / "docs/benchmarks/figure/selftest.sleep/explain.json"
    ).read_text()
    assert (
        "The run fails if any rank's median op differs from its requested sleep"
        in explainer
    )
    assert "A run whose median op is more than" not in explainer


@pytest.mark.parametrize(
    ("ops", "expected"),
    [
        # The check at start + 3000 passes and the one at start + 4000 stops.
        pytest.param(
            10,
            {"ops": 4, "wall_ns": 4000, "exhausted_ranks": 0, "straggler_ratio": 1.0},
            id="deadline",
        ),
        pytest.param(
            3,
            {"ops": 3, "wall_ns": 3000, "exhausted_ranks": 1, "straggler_ratio": 1.0},
            id="exhausted",
        ),
    ],
)
def test_stonewall_under_fake_clock(
    tmp_path: Path, ops: int, expected: dict[str, Any]
) -> None:
    record = run_sleep(tmp_path, {"sleep_ns": 1000, "ops": ops, "duration_s": 3.5e-06})
    [measured] = record["phases"]
    assert measured["stonewall_ns"] == 3500
    assert measured["ops_per_s"] == 1_000_000.0
    assert {k: measured[k] for k in expected} == expected


@pytest.mark.parametrize(
    ("params", "extra_ns"),
    [
        pytest.param({}, [100_000] * 5, id="on_tolerance"),
        pytest.param({}, [10**7, 0, 0, 0, 0], id="one_slow_op"),
        pytest.param(
            {"straggler_rank": 0, "straggler_sleep_ns": 500_000},
            [0] * 5,
            id="straggler",
        ),
        pytest.param({"tolerance_ns": 200_000}, [150_000] * 5, id="wider_tolerance"),
    ],
)
def test_sleep_within_tolerance_passes(
    tmp_path: Path, params: dict[str, Any], extra_ns: list[int]
) -> None:
    record = run_sleep(tmp_path, {"ops": 5, **params}, extra_ns)
    assert record["status"] == "ok"


@pytest.mark.parametrize(
    ("extra_ns", "median_ns"),
    [
        pytest.param(100_001, "1,100,001", id="late"),
        pytest.param(-100_001, "899,999", id="early"),
    ],
)
def test_sleep_past_tolerance_fails(
    tmp_path: Path, extra_ns: int, median_ns: str
) -> None:
    record = run_sleep(tmp_path, {"ops": 5}, [extra_ns] * 5, code=4)
    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "verify_mismatch",
            "message": f"median op took {median_ns} ns for a 1,000,000 ns "
            "sleep, more than tolerance_ns 100,000 off",
            "rank": 0,
            "capability": None,
        },
    )


def test_verify_records_a_slow_median_and_raises_nothing(tmp_path: Path) -> None:
    """A median op past `tolerance_ns` is wrong data that `verify` records in the
    rank's store as it judges it, and `verify` raises nothing, so no later step can
    drop it."""
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve({}),
        LocalComm(),
        clock,
        lambda ns: clock.advance(ns + 100_001),
        tmp_path,
        "r1",
    )
    scenario, params = SleepScenario(), SleepParams(ops=3)
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=0, name="sleep", kind=SpanKind.MEASURED, t0_ns=0)
    scenario.setup(ctx, params)
    scenario.run_phase(phase, ctx, params, rec)

    scenario.verify(ctx, params)

    own, named = findings(ctx.store)
    assert (own, named) == (
        {
            Finding(None, "verify", "judged", None, ""): Kept(1, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
            Finding(None, "verify", "wrong", None, ""): Kept(
                1,
                "median op took 1,100,001 ns for a 1,000,000 ns sleep, more than "
                "tolerance_ns 100,000 off",
            ),
        },
        {},
    )


@pytest.mark.parametrize(
    ("name", "message", "capability"),
    [
        pytest.param(
            "git",
            "requirement git is not met: install git and put it on PATH on every node",
            None,
            id="git",
        ),
        pytest.param(
            "conda",
            (
                "requirement conda is not met: install conda and put it on PATH on "
                "every node"
            ),
            None,
            id="conda",
        ),
        pytest.param(
            "numpy",
            (
                "requirement numpy is not met: run pip install '.[torch]' from the "
                "repository root, or set install.python, or rank_python when set, to a "
                "Python that has numpy"
            ),
            None,
            id="numpy",
        ),
        pytest.param("gpu", "requirement gpu is not met", None, id="gpu"),
        pytest.param(
            "direct_io", "requirement direct_io is not met", "direct_io", id="direct_io"
        ),
    ],
)
def test_missing_requirement_says_how_to_add_it(
    name: str,
    message: str,
    capability: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing requirement skips the run, and a missing `direct_io` names its
    capability."""
    monkeypatch.setattr(shutil, "which", lambda tool: None)
    monkeypatch.setitem(sys.modules, "numpy", None)
    # An empty PATH also hides nvidia-smi from the gpu probe.
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.setattr(runner, "direct_io_supported", lambda target: False)

    record = run_sleep(tmp_path, {"ops": 1, "require": name}, code=3)

    assert (record["status"], record["error"]) == (
        "skipped",
        {
            "kind": "missing_dependency",
            "message": message,
            "rank": 0,
            "capability": capability,
        },
    )


def test_a_gpu_probe_without_an_answer_skips_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A canary that requires `gpu` on a node whose `nvidia-smi -L` gives no answer
    within `GPU_PROBE_S`, here 0.3 s, says that whether the node has a GPU is
    unknown, not that it has none."""
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.setattr(runner, "GPU_PROBE_S", 0.3)

    record = run_sleep(tmp_path, {"ops": 1, "require": "gpu"}, code=3)

    assert (record["status"], record["error"]) == (
        "skipped",
        {
            "kind": "missing_dependency",
            "message": "requirement gpu is unknown: nvidia-smi -L gave no answer "
            "within 0.3 s",
            "rank": 0,
            "capability": None,
        },
    )
