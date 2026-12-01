# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted scenarios for `tools/check_scenario.py`: `Honest`, one subclass per
way a scenario can report dishonest numbers, `CoPhase`, an honest one with a
co-phase, and `OwnStonewall`, an honest one whose phase has a stonewall of its
own. Tests register them; `REGISTRY` never names them. Also `run_ranks`,
which runs a registered scenario on thread or process ranks so a test can plant a
fault in it, and `sigterm_rank1`, which plants SIGTERM in rank 1's first phase."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import threading
from collections.abc import Callable, Mapping
from contextlib import suppress
from importlib.util import find_spec
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import PositiveInt, model_validator

from prism_bench.clock import Clock, FakeClock, MonotonicClock
from prism_bench.errors import Terminated, VerifyMismatch
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import TargetInfo, WorkloadInfo
from prism_bench.runner import precise_sleep, run_job
from prism_bench.scenarios import coord, load_scenario
from prism_bench.scenarios.base import (
    Mount,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    op_range,
)
from prism_bench.storage import posix
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from support.mounts import runner_mounts
from support.ranks import run_thread_ranks

PAYLOAD = b"p" * 4096
_MONOTONIC = MonotonicClock()


class PlantedParams(ParamsBase):
    files: PositiveInt = 3
    """Files per rank, one per op."""


class Honest:
    """Write 4 KiB files, each op an open, write, fsync, and close inside the span,
    and read every written file back in verify."""

    name: ClassVar[str] = "planted.honest"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one 4 KiB file write",
        synchronized=False,
        param_scale={"files": "per_rank"},
    )
    Params = PlantedParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self.written: list[str] = []

    def phases(self, params: PlantedParams) -> list[PhaseSpec]:
        return [PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, params.files)]

    def path(self, ctx: RunContext, i: int) -> str:
        return str(ctx.workdir / f"f{i}")

    def write(self, path: str) -> int:
        fd = os.open(path, os.O_CREAT | os.O_WRONLY)
        n = os.write(fd, PAYLOAD)
        os.fsync(fd)
        os.close(fd)
        self.written.append(path)
        return n

    def op(self, ctx: RunContext, i: int) -> int:
        """Run op `i` and return the bytes it moved."""
        return self.write(self.path(ctx, i))

    def setup(self, ctx: RunContext, params: PlantedParams) -> None:
        ctx.record_data(IoMode.BUFFERED, Durability.FSYNC, 0)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))

    def verify(self, ctx: RunContext, params: PlantedParams) -> None:
        for path in self.written:
            fd = os.open(path, os.O_RDONLY)
            data = os.read(fd, len(PAYLOAD) + 1)
            os.close(fd)
            if data != PAYLOAD:
                raise VerifyMismatch(f"{path} differs")

    def teardown(self, ctx: RunContext, params: PlantedParams) -> None:
        for i in range(params.files):
            with suppress(FileNotFoundError):
                os.unlink(self.path(ctx, i))


class Phantom(Honest):
    """Reports 4 KiB for each op, but only opens and closes."""

    name: ClassVar[str] = "planted.phantom"

    def op(self, ctx: RunContext, i: int) -> int:
        os.close(os.open(self.path(ctx, i), os.O_CREAT | os.O_WRONLY))
        return len(PAYLOAD)


class SetupIo(Honest):
    """Writes every file in setup, then the op only opens and closes it."""

    name: ClassVar[str] = "planted.setup_io"

    def setup(self, ctx: RunContext, params: PlantedParams) -> None:
        super().setup(ctx, params)
        for i in range(params.files):
            self.write(self.path(ctx, i))

    def op(self, ctx: RunContext, i: int) -> int:
        os.close(os.open(self.path(ctx, i), os.O_RDONLY))
        return len(PAYLOAD)


class IdleOps(Honest):
    """Leaves every second op empty, which inflates ops/s."""

    name: ClassVar[str] = "planted.idle_ops"

    def op(self, ctx: RunContext, i: int) -> int:
        return 0 if i % 2 else super().op(ctx, i)


class OutsideWorkdir(Honest):
    """Writes into the target root, which the runner never removes, and leaves the
    files there."""

    name: ClassVar[str] = "planted.outside_workdir"

    def path(self, ctx: RunContext, i: int) -> str:
        return str(ctx.target / f"f{i}")

    def teardown(self, ctx: RunContext, params: PlantedParams) -> None:
        pass


class FsyncOutside(Honest):
    """Runs fsync and close after the span, which hides them from latency."""

    name: ClassVar[str] = "planted.fsync_outside"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(PAYLOAD)) as op:
                fd = os.open(self.path(ctx, i), os.O_CREAT | os.O_WRONLY)
                op.set_bytes(os.write(fd, PAYLOAD))
            os.fsync(fd)
            os.close(fd)
            self.written.append(self.path(ctx, i))


class Sleepy(Honest):
    """`Honest`, plus a 100 ns `ctx.sleep` after each span, which is honest."""

    name: ClassVar[str] = "planted.sleepy"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))
            ctx.sleep(100)


class NegLookup(Honest):
    """`Honest`, plus a stat of a missing path in each op, which is honest."""

    name: ClassVar[str] = "planted.neg_lookup"

    def op(self, ctx: RunContext, i: int) -> int:
        with suppress(FileNotFoundError):
            os.stat(ctx.workdir / f"missing{i}")
        return super().op(ctx, i)


class LazyVerify(Honest):
    """Honest ops, but `verify` checks nothing."""

    name: ClassVar[str] = "planted.lazy_verify"

    def verify(self, ctx: RunContext, params: PlantedParams) -> None:
        pass


class StonewallParams(PlantedParams):
    duration_s: float | None = None
    """Stop each phase once this many seconds have passed."""


class NoStonewall(Honest):
    """Takes `duration_s`, but builds its phase without `stonewall_ns` and loops over
    `range`, so every op runs."""

    name: ClassVar[str] = "planted.no_stonewall"
    Params = StonewallParams

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        for i in range(phase.iterations):
            with rec.op(len(PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))


class RefusesDuration(StonewallParams):
    @model_validator(mode="after")
    def _no_duration(self) -> RefusesDuration:
        if self.duration_s is not None:
            raise ValueError("duration_s does not apply")
        return self


class NoOwnStonewall(Honest):
    """Has `duration_s` but refuses any value of it, and builds its phase without
    `stonewall_ns`."""

    name: ClassVar[str] = "planted.no_own_stonewall"
    Params = RefusesDuration


class OwnStonewall(NoOwnStonewall):
    """`NoOwnStonewall` whose phase has a stonewall of its own, 1 s, which every op
    of the run ends well before."""

    name: ClassVar[str] = "planted.own_stonewall"

    def phases(self, params: PlantedParams) -> list[PhaseSpec]:
        return [
            PhaseSpec(
                "write", SpanKind.MEASURED, CachePolicy.AS_IS, params.files, 10**9
            )
        ]


class Empty(Honest):
    """Makes no storage call in any op."""

    name: ClassVar[str] = "planted.empty"

    def op(self, ctx: RunContext, i: int) -> int:
        return 0


class CoPhase(Honest):
    """`Honest` with a co-phase: before each write after the first, a read of the
    file written last, an op of phase `read` in the window of phase `write`, so
    `read` counts one op fewer than `write`. A write sleeps 3 ns and a read 5 ns
    inside the span, so a test can read each population on a hand-advanced
    clock."""

    name: ClassVar[str] = "planted.co_phase"
    Params = StonewallParams

    def phases(self, params: PlantedParams) -> list[PhaseSpec]:
        assert isinstance(params, StonewallParams)
        cut = None if params.duration_s is None else round(params.duration_s * 1e9)
        return [
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, params.files, cut),
            PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 0, cut, "write"),
        ]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        read = ctx.co_recorders["read"]
        for i in op_range(phase.iterations, phase, ctx):
            if i:
                with read.op(len(PAYLOAD)) as op:
                    fd = os.open(self.path(ctx, i - 1), os.O_RDONLY)
                    op.set_bytes(len(os.read(fd, len(PAYLOAD))))
                    os.close(fd)
                    ctx.sleep(5)
            with rec.op(len(PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))
                ctx.sleep(3)


class LateCoPhase(CoPhase):
    """`CoPhase` whose read of the file just written follows each write in the same
    op index, so under a stonewall the read starts after it."""

    name: ClassVar[str] = "planted.late_co_phase"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PlantedParams, rec: Recorder
    ) -> None:
        read = ctx.co_recorders["read"]
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))
            with read.op(len(PAYLOAD)) as op:
                fd = os.open(self.path(ctx, i), os.O_RDONLY)
                op.set_bytes(len(os.read(fd, len(PAYLOAD))))
                os.close(fd)


def requirement_marks(scenario: str) -> list[pytest.MarkDecorator]:
    """Return a skip mark for registered scenario `scenario` when it requires
    torch and torch cannot be imported, as on CI's check job, else no mark."""
    if "torch" in load_scenario(scenario).requires and find_spec("torch") is None:
        return [pytest.mark.skip(reason="requires torch")]
    return []


def sqlite_dotfile_vfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each `sqlite3.connect` call without `uri` open its database through
    SQLite's `unix-dotfile` VFS, which answers a switch to WAL with `delete`, and
    pass every call with `uri` through unchanged."""
    real: Callable[..., sqlite3.Connection] = sqlite3.connect

    def connect(database: str | Path, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        if "uri" not in kwargs:
            return real(
                f"{Path(database).as_uri()}?vfs=unix-dotfile", *args, uri=True, **kwargs
            )
        return real(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)


def sqlite_no_journal_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each `sqlite3.connect` call set an authorizer that ignores
    `PRAGMA journal_mode`, so SQLite answers it with no row."""
    real: Callable[..., sqlite3.Connection] = sqlite3.connect

    def connect(database: str | Path, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real(database, *args, **kwargs)
        conn.set_authorizer(
            lambda action, arg, *_: (
                sqlite3.SQLITE_IGNORE
                if action == sqlite3.SQLITE_PRAGMA and arg == "journal_mode"
                else sqlite3.SQLITE_OK
            )
        )
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)


def run_ranks(
    scenario: str,
    root: Path,
    params: Mapping[str, object],
    world: int,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int = 1,
    probe: Callable[[str], TargetInfo] = posix.target_info,
    sleep: Callable[[int], None] = precise_sleep,
    clock: Clock = _MONOTONIC,
    own_clock: Callable[[], FakeClock] | None = None,
    ranks: Callable[
        [int, Callable[[int, str], int]], dict[int, int]
    ] = run_thread_ranks,
) -> tuple[list[int], dict[str, Any]]:
    """Run `scenario` with `params` on target `root` at `world` ranks spread in
    blocks over `nodes` nodes, each rank a thread of this process, or with `ranks`
    `run_process_ranks` a process forked from it, as a run whose ranks fork
    workers needs, with `probe` as the `target_info` that `coord` setups read,
    and the filesystem type and the mount options it gives as those of the mount
    that the runner reads for each rank's target, `sleep` as the scenarios'
    sleep, and `clock` as every rank's clock, and return the exit code of each
    rank that returned, in rank order, and the record from `root/out`. With
    `own_clock`, each rank times on its own clock from it, which only that rank's
    sleeps and readings move, in place of `sleep` and `clock`."""
    if probe is not posix.target_info:
        monkeypatch.setattr(coord, "target_info", probe)

        def mount_of(path: str) -> Mount:
            info = probe(path)
            return info.fs_type, info.mount_options

        runner_mounts(monkeypatch, mount_of)
    local = world // nodes

    def rank_main(rank: int, rdzv: str) -> int:
        timing: dict[str, Any] = {"sleep": sleep, "clock": clock}
        if own_clock is not None:
            own = own_clock()
            timing = {"sleep": own.advance, "clock": own}
        return run_job(
            scenario,
            str(root),
            params,
            root / "out",
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": str(world),
                "PRISM_LOCAL_RANK": str(rank % local),
                "PRISM_LOCAL_WORLD_SIZE": str(local),
                "PRISM_RDZV": rdzv,
            },
            **timing,
        )

    codes = ranks(world, rank_main)
    [path] = (root / "out").glob("*.json")
    return [codes[r] for r in sorted(codes)], json.loads(path.read_text())


def sigterm_rank1(
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Any],
    matches: Callable[[str, int], bool],
    close_eio: bool,
) -> list[int]:
    """Make thread rank 1 raise `Terminated`, as the SIGTERM handler of `run_job`
    does, when its first phase of scenario class `cls` starts. Return the list that
    collects the fd of each close by rank 1 of a file it opened whose path and
    flags `matches` accepts. Under `close_eio` the first such close raises EIO
    after the fd closes."""
    real_open, real_close, real_phase = os.open, os.close, cls.run_phase
    held: set[int] = set()
    closes: list[int] = []

    def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        held.discard(fd)
        if threading.current_thread().name == "rank1" and matches(str(path), flags):
            held.add(fd)
        return fd

    def spy_close(fd: int) -> None:
        mine = fd in held and threading.current_thread().name == "rank1"
        held.discard(fd)
        real_close(fd)
        if mine:
            closes.append(fd)
            if close_eio and len(closes) == 1:
                raise OSError(errno.EIO, "Input/output error")

    def run_phase(
        self: Any, phase: PhaseSpec, ctx: RunContext, params: Any, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1:
            raise Terminated()
        real_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(cls, "run_phase", run_phase)
    return closes
