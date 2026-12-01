# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The prime-cost leak harness: a scenario whose every step makes `FakeStorage` calls
runs through `run_job`, and each phase's `wall_ns` must hold only its own ops' cost,
and a failed op must still be followed by teardown and nothing else."""

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
from support.fakes import FakeStorage

from prism_bench.clock import FakeClock
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import CacheInfo, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, Requirement, RunContext
from prism_bench.storage.cache import CachePolicy, Prepared

FILES = 3


class LeakProbeScenario:
    """One fake call per file in setup, verify, and teardown, and one per op."""

    name: ClassVar[str] = "test.leak_probe"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one fake call",
        synchronized=False,
        param_scale={},
    )
    Params = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self.fds: list[int] = []

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("warmup", SpanKind.WARMUP, CachePolicy.AS_IS, 2),
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, 5),
        ]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self.fds = [
            os.open(ctx.workdir / f"f{i}", os.O_CREAT | os.O_RDWR) for i in range(FILES)
        ]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for _ in range(phase.iterations):
            with rec.op(1):
                os.write(self.fds[0], b"x")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        for fd in self.fds:
            os.read(fd, 1)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        for i in range(FILES):
            os.unlink(ctx.workdir / f"f{i}")


class FailingProbeScenario(LeakProbeScenario):
    """`LeakProbeScenario` whose measured op 3 raises before its fake call."""

    name: ClassVar[str] = "test.failing_probe"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for i in range(phase.iterations):
            with rec.op(1):
                if phase.kind is SpanKind.MEASURED and i == 2:
                    raise RuntimeError("op 3 fails")
                os.write(self.fds[0], b"x")


def run_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: type[LeakProbeScenario]
) -> tuple[int, dict[str, Any], FakeClock, FakeStorage]:
    """Run `scenario` under `FakeStorage` at world size 1, with one fake `stat` per
    phase in `prepare_cache`, and return the exit code, the record, the clock, and
    the storage."""
    clock = FakeClock()
    fs = FakeStorage(clock)
    fs.patch_os(monkeypatch, sys.modules[__name__])
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    target = tmp_path / "target"
    target.mkdir()
    fs.dirs.add(str(target))

    def stat_target(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        fs.os.stat(target)
        info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
        return Prepared(info, [0] * len(paths))

    prepare = fs.instrument(monkeypatch, scenario, stat_target)
    code = run_job(
        scenario.name,
        str(target),
        {},
        tmp_path / "out",
        environ={},
        clock=clock,
        sleep=clock.advance,
        prepare_cache=prepare,
    )
    [path] = (tmp_path / "out").glob("*.json")
    return code, json.loads(path.read_text()), clock, fs


def test_measured_wall_equals_measured_op_primes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, record, clock, _ = run_probe(tmp_path, monkeypatch, LeakProbeScenario)

    assert code == 0
    warmup, measured = record["phases"]
    assert (warmup["wall_ns"], measured["wall_ns"], measured["latency"]["p50_ns"]) == (
        14,
        35,
        7,
    )
    # 3 setup calls at 11, 2 cache stats at 13, 7 ops at 7, 3 verify reads at 17,
    # and 3 teardown unlinks at 19.
    assert clock.now_ns() == 216


def test_teardown_runs_after_phase_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, record, clock, fs = run_probe(tmp_path, monkeypatch, FailingProbeScenario)

    assert (code, record["status"], record["error"]["kind"], fs.files) == (
        4,
        "failed",
        "scenario_error",
        {},
    )
    assert [p["kind"] for p in record["phases"]] == ["warmup"]
    # 3 setup calls at 11, 2 cache stats at 13, 4 ops at 7, no verify, and 3
    # teardown unlinks at 19.
    assert clock.now_ns() == 144
