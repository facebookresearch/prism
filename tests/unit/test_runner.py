# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The runner: failures that end the run on every rank with one record, including a
failed target probe, workdir creation, or deferred close, a workdir on every node
that a per-rank target makes node-local, a stonewall run across two thread ranks
over loopback sockets, the ranks it counts in `exhausted_ranks` and the `op_range`
mark behind them, the deferred close after `t1`, the `phase_skew` known answers
and the start lags the runner passes it, degraded timing without an end calibration,
the raw outputs it keeps per rank, the /proc/self/io readings around each phase and
the child records it sums over the ranks, the cache state each phase records, the checks a scenario records in `semantics`, the
calls a scenario queues for after every rank's verify, the
host of each node, the NFS client counters, idle verdict, and idle-window ops it
records from mountstats, the rows text mode prints, the one reduction of each phase that
both records of a run share, the time of each untimed stage and its
stderr lines, the CPU policy lead that `launch.sh` waited, and workdir removal that a stale NFS handle does not fail and a
leftover fails only on a passing run."""

import errno
import hashlib
import json
import os
import random
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from array import array
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal

import pytest
import smoke
from support import planted, workflow_runs
from support.custody import record_semantics
from support.fakes import FakeStorage, TickingClock, as_is, stale_lookups
from support.fds import held
from support.ranks import (
    HANG_S,
    RankGone,
    break_hub_link,
    drop_rank,
    rank0_frames,
    run_thread_ranks,
)
from support.records import utc_time
from support.verdicts import judge_attempts
from test_comm import run_ranks

import prism_bench.runner
import prism_bench.storage.capabilities
import prism_bench.storage.clientstats
import prism_bench.storage.faults
import prism_bench.storage.posix
from prism_bench.cli import describe
from prism_bench.clock import Clock, FakeClock, wall_offset
from prism_bench.dist import context
from prism_bench.dist.calibrate import Calibration, calibrate
from prism_bench.dist.comm import (
    CollectiveMismatch,
    Comm,
    LocalComm,
    RankLost,
    TcpHubComm,
    connect,
)
from prism_bench.dist.context import RankContext
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    RequirementMissing,
    ScenarioError,
    StdoutClosed,
    Terminated,
    UsageError,
    VerifyMismatch,
)
from prism_bench.measure import RankPhase, Recorder, SpanKind
from prism_bench.plan.evaluate import phase_caveats
from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.record import (
    CacheInfo,
    Capabilities,
    CapabilityFact,
    ChildIo,
    ChildRecord,
    ClientCounters,
    ErrorInfo,
    Leftovers,
    NodeFacts,
    OpClass,
    PhaseHazards,
    PhaseRecord,
    RevisitTally,
    RunRecord,
    ScanTally,
    SemanticsCheck,
    TargetInfo,
    ToolInfo,
    WorkloadInfo,
    tool_info,
)
from prism_bench.runner import (
    check_job,
    error_info,
    make_root,
    phase_skew,
    remove_roots,
    run_job,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import (
    Json,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    op_range,
)
from prism_bench.scenarios.data import DataRead, DataReadParams
from prism_bench.scenarios.metadata import CreateScenario, StatParams, StatScenario
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from prism_bench.source import source_digest
from prism_bench.storage import cache
from prism_bench.storage.cache import (
    CachePolicy,
    CachePolicyUnmet,
    Cursor,
    Prepared,
    prepare,
)
from prism_bench.storage.clientstats import (
    ClientReading,
    NfsBlock,
    NfsOp,
    NodeReading,
    node_facts,
    parse_nfs_ops,
)
from prism_bench.storage.faults import Fault
from prism_bench.storage.posix import IoError, MountEntry, target_info
from prism_bench.verdict import outcome


class DeferredCloseScenario:
    """Each measured op opens one file and leaves its close to the runner."""

    name: ClassVar[str] = "test.deferred_close"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one file open",
        synchronized=False,
        param_scale={},
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("open", SpanKind.MEASURED, CachePolicy.AS_IS, 5)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for i in range(phase.iterations):
            with rec.op(0):
                ctx.defer_close(
                    os.open(ctx.workdir / f"f{i}", os.O_CREAT | os.O_WRONLY)
                )

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def run_deferred_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environ: dict[str, str] | None = None,
) -> tuple[FakeStorage, dict[str, Any]]:
    """Run `DeferredCloseScenario` alone on `FakeStorage` under `environ`, empty
    when None, and return the storage and the record."""
    clock = FakeClock()
    fs = FakeStorage(clock)
    fs.patch_os(monkeypatch, sys.modules[__name__])
    fs.patch_os(monkeypatch, prism_bench.runner)
    fs.patch_os(monkeypatch, prism_bench.storage.faults)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    fs.dirs.add(str(tmp_path))
    prepare = fs.instrument(monkeypatch, DeferredCloseScenario, as_is)
    code = run_job(
        DeferredCloseScenario.name,
        str(tmp_path),
        {},
        tmp_path / "out",
        environ=environ or {},
        clock=clock,
        sleep=clock.advance,
        prepare_cache=prepare,
    )
    assert code == 0
    [path] = (tmp_path / "out").glob("*.json")
    return fs, json.loads(path.read_text())


def test_deferred_close_runs_after_t1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs, record = run_deferred_close(tmp_path, monkeypatch)
    [phase] = record["phases"]
    assert phase["wall_ns"] == 35
    assert (fs.fds, fs.files, fs.dirs) == ({}, {}, {str(tmp_path)})


def test_stage_times_count_the_runner_work_in_each_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prepare holds the runner's walk of the workdir, 1 scandir, deferred the
    phase's 5 deferred closes, and teardown its removal of the workdir, 1 scandir,
    5 unlinks, and 1 rmdir, each 23 ns of runner time on `FakeStorage`. Setup and
    verify make no call."""
    _, record = run_deferred_close(tmp_path, monkeypatch)
    assert (stage_times(record), record["deferred_ns"]) == ([0, 23, 0, 161], 115)


@pytest.mark.parametrize(
    ("value", "lead"),
    [(None, 0), ("42000000000", 42000000000), ("4.2e10", None)],
    ids=["unset", "set", "not-a-whole-number"],
)
def test_record_carries_the_cpu_policy_lead(
    value: str | None,
    lead: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record holds the lead that `launch.sh` waited before PRISM started, from
    `PRISM_CPU_POLICY_LEAD_NS`: 0 when it is unset, as on a site without
    `cpu_policy`, and null when it holds no whole number. The runner itself waits
    no lead, so the phase's wall time and the stage times stay as without it."""
    environ = {} if value is None else {"PRISM_CPU_POLICY_LEAD_NS": value}
    _, record = run_deferred_close(tmp_path, monkeypatch, environ)
    [phase] = record["phases"]
    assert record["cpu_policy_lead_ns"] == lead
    assert (phase["wall_ns"], stage_times(record)) == (35, [0, 23, 0, 161])


def test_proc_io_read_last_before_and_first_after_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner reads /proc/self/io after /proc/stat ahead of the agreement before
    `t0`, and before /proc/stat right after `t1`, so the rank's own reads stay out
    of the rise, and a call the phase deferred finds both readings."""
    events: list[str] = []
    seen: list[tuple[bytes | None, bytes | None]] = []
    texts = iter([b"before", b"after"])

    def proc_io() -> bytes:
        events.append("io")
        return next(texts)

    def logged(name: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            events.append(name)
            return f(*args)

        return call

    run_phase = DeferredCloseScenario.run_phase

    def deferring(
        self: DeferredCloseScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        ctx.defer_call(lambda: seen.append(ctx.proc_io[phase.name]))

    runner = prism_bench.runner
    monkeypatch.setattr(runner, "read_proc_io", proc_io)
    monkeypatch.setattr(runner, "_proc_stat", logged("stat", runner._proc_stat))
    monkeypatch.setattr(runner, "_agree", logged("agree", runner._agree))
    monkeypatch.setattr(runner, "_timed_phase", logged("window", runner._timed_phase))
    monkeypatch.setattr(Recorder, "finish", logged("t1", Recorder.finish))
    monkeypatch.setattr(DeferredCloseScenario, "run_phase", deferring)

    run_deferred_close(tmp_path, monkeypatch)

    window = events.index("window")
    assert events[window - 3 : window + 4] == [
        *("stat", "io", "agree", "window"),
        *("t1", "io", "stat"),
    ]
    assert (events.count("io"), seen) == (2, [(b"before", b"after")])


def test_boundary_read_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The watching rank reads its target's statfs before its first counter reading
    and after its second, since a statvfs of an NFS mount may send an RPC, and
    every reading, the node's too, falls outside the window from `t0` to `t1`."""
    events: list[str] = []

    def logged(name: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            events.append(name)
            return f(*args)

        return call

    runner, stats = prism_bench.runner, prism_bench.storage.clientstats
    monkeypatch.setattr(runner, "read_statfs", logged("statfs", stats.read_statfs))
    monkeypatch.setattr(runner, "read_client", logged("client", stats.read_client))
    monkeypatch.setattr(runner, "read_node", logged("node", stats.read_node))
    monkeypatch.setattr(runner, "_timed_phase", logged("window", runner._timed_phase))
    monkeypatch.setattr(Recorder, "finish", logged("t1", Recorder.finish))

    _, record = run_deferred_close(tmp_path, monkeypatch)

    assert events == [
        *("statfs", "client", "node", "window"),
        *("t1", "client", "statfs", "node"),
    ]
    [state] = record["phases"][0]["mount_state"]
    size = shutil.disk_usage(tmp_path).total
    assert [state[f"statfs_{at}"]["total_bytes"] for at in ("before", "after")] == [
        size,
        size,
    ]


def child_record(io: ChildIo | None, why: str | None, **counts: Any) -> ChildRecord:
    """A child record of 2 exits 0 or of `counts`, with `io` or why it is
    unknown."""
    fields = {
        "children": 2,
        "exit_codes": {"0": 2},
        "user_us": 100,
        "system_us": 10,
        "voluntary_switches": 3,
        "involuntary_switches": 1,
    }
    return ChildRecord(**{**fields, **counts}, io=io, io_unknown=why)


def child_io(n: int) -> ChildIo:
    return ChildIo(**dict.fromkeys(ChildIo.model_fields, n))


class KeptChildScenario(DeferredCloseScenario):
    """Each rank keeps the child record of its rank in `kept` after its phase."""

    name: ClassVar[str] = "test.kept_child"
    kept: ClassVar[list[ChildRecord]] = []

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        record = self.kept[ctx.rank.rank]
        ctx.defer_call(lambda: ctx.keep_child(phase.name, record))


@pytest.mark.parametrize(
    ("rank1_fields", "io", "why", "groups_live"),
    [
        ({"io": child_io(5), "why": None, "groups_live": 2}, child_io(12), None, 3),
        (
            {
                "io": None,
                "why": "the rank's own reads and writes exceed the rise",
                "groups_live": None,
            },
            None,
            "rank 1: the rank's own reads and writes exceed the rise",
            None,
        ),
    ],
    ids=["known", "unknown"],
)
def test_phase_child_sums_every_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank1_fields: dict[str, Any],
    io: ChildIo | None,
    why: str | None,
    groups_live: int | None,
) -> None:
    """Rank 0's record holds 3 children, one SIGKILLed, one group still live, and
    IO of 7 in each counter; rank 1's 2 exits 0, 2 groups still live, and IO of 5,
    or neither IO nor a count of live groups."""
    rank0 = child_record(
        child_io(7),
        None,
        children=3,
        exit_codes={"0": 2, "signal 9": 1},
        user_us=200,
        groups_live=1,
    )
    rank1 = child_record(**rank1_fields)
    monkeypatch.setattr(KeptChildScenario, "kept", [rank0, rank1])
    monkeypatch.setitem(
        REGISTRY, KeptChildScenario.name, f"{__name__}:KeptChildScenario"
    )

    record = _run_ranks(tmp_path, 2, 1, KeptChildScenario.name)

    [phase] = record["phases"]
    assert phase["child"] == {
        "children": 5,
        "exit_codes": {"0": 4, "signal 9": 1},
        "user_us": 300,
        "system_us": 20,
        "voluntary_switches": 6,
        "involuntary_switches": 2,
        "io": None if io is None else io.model_dump(),
        "io_unknown": why,
        "groups_live": groups_live,
    }


class KeptRevisitScenario(DeferredCloseScenario):
    """Runs warmup phase `warm` before measured phase `open`, and each rank keeps
    the revisit tally of its rank in `kept[phase]` after each phase."""

    name: ClassVar[str] = "test.kept_revisit"
    kept: ClassVar[dict[str, list[RevisitTally]]] = {}

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("warm", SpanKind.WARMUP, CachePolicy.AS_IS, 2),
            *super().phases(params),
        ]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        ctx.keep_revisit(phase.name, self.kept[phase.name][ctx.rank.rank])


def revisit_tally(
    rounds: int, late: int, response_ns: list[int], bridge_ns: int | None
) -> RevisitTally:
    return RevisitTally(
        interval_s=1.0,
        rounds=rounds,
        due=8,
        late=late,
        response_ns=response_ns,
        bridge_ns=bridge_ns,
    )


def test_phase_revisit_pools_every_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank had 8 stats due in each phase. The record sums due and late,
    counts the stats started as done, pools the responses for the nearest-rank
    p50, and keeps the larger bridge, None on the warmup phase that has none."""
    kept = {
        "warm": [
            revisit_tally(3, 1, [500, 900], None),
            revisit_tally(3, 2, [700], None),
        ],
        "open": [
            revisit_tally(4, 0, [1000, 3000], 5),
            revisit_tally(4, 1, [2000, 4000], 7),
        ],
    }
    monkeypatch.setattr(KeptRevisitScenario, "kept", kept)
    monkeypatch.setitem(
        REGISTRY, KeptRevisitScenario.name, f"{__name__}:KeptRevisitScenario"
    )

    record = _run_ranks(tmp_path, 2, 1, KeptRevisitScenario.name)

    assert [phase["revisit"] for phase in record["phases"]] == [
        {
            "interval_s": 1.0,
            "rounds": 3,
            "due": 16,
            "done": 3,
            "late": 3,
            "response": {"p50_ns": 700, "p90_ns": None, "p99_ns": None},
            "bridge_ns": None,
        },
        {
            "interval_s": 1.0,
            "rounds": 4,
            "due": 16,
            "done": 4,
            "late": 1,
            "response": {"p50_ns": 2000, "p90_ns": None, "p99_ns": None},
            "bridge_ns": 7,
        },
    ]


HAZARDS = PhaseHazards(
    leftovers=Leftovers(
        fallbacks=1, retries=2, silly_renamed=0, enotempty=0, witness="exp/r0-0"
    )
)
KEPT = {
    "append": None,
    "lock_wait": None,
    "stale_read": None,
    "leftovers": {
        "fallbacks": 1,
        "retries": 2,
        "silly_renamed": 0,
        "enotempty": 0,
        "witness": "exp/r0-0",
    },
    "segments": None,
    "sqlite": None,
}


def unknown_phase(name: str) -> tuple[str, str]:
    """The error of a run whose hazards name phase `name`, which is not measured."""
    return (
        "internal",
        f"hazards of phase {name!r} recorded, but no measured phase has that name",
    )


class HazardsScenario(DeferredCloseScenario):
    """Runs warmup phase `warm` before measured phase `open`, and rank 0's verify
    records `HAZARDS` for each phase of `phases_named`, then raises `then` when it
    is set."""

    name: ClassVar[str] = "test.hazards"
    phases_named: ClassVar[list[str]] = []
    then: ClassVar[Exception | None] = None

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("warm", SpanKind.WARMUP, CachePolicy.AS_IS, 2),
            *super().phases(params),
        ]

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            for phase in self.phases_named:
                ctx.record_hazards(phase, HAZARDS)
            if self.then is not None:
                raise self.then


@pytest.mark.parametrize(
    ("phases_named", "then", "code", "error", "hazards"),
    [
        (["open"], None, 0, None, KEPT),
        (
            ["open"],
            VerifyMismatch("f0 is stale"),
            4,
            ("verify_mismatch", "f0 is stale"),
            KEPT,
        ),
        (
            ["open", "open"],
            None,
            70,
            ("internal", "hazards of phase 'open' recorded twice"),
            KEPT,
        ),
        (["nope"], None, 70, unknown_phase("nope"), None),
        (
            ["nope"],
            VerifyMismatch("f0 is stale"),
            4,
            (
                "verify_mismatch",
                f"f0 is stale; rank 0 also failed, internal: {unknown_phase('nope')[1]}",
            ),
            None,
        ),
        (["warm"], None, 70, unknown_phase("warm"), None),
    ],
    ids=[
        "ok",
        "verify_fails",
        "twice",
        "unknown_phase",
        "unknown_over_mismatch",
        "warmup_phase",
    ],
)
def test_recorded_hazards_reach_their_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phases_named: list[str],
    then: Exception | None,
    code: int,
    error: tuple[str, str] | None,
    hazards: dict[str, Any] | None,
) -> None:
    """The record keeps rank 0's hazards on their measured phase, also when verify
    fails, and never on a warmup phase. A phase recorded twice, or one with no
    measured phase of its name, fails every rank with kind internal, except that
    the wrong data verify raised meanwhile leads it."""
    monkeypatch.setattr(HazardsScenario, "phases_named", phases_named)
    monkeypatch.setattr(HazardsScenario, "then", then)
    monkeypatch.setitem(REGISTRY, HazardsScenario.name, f"{__name__}:HazardsScenario")

    record = _run_ranks(tmp_path, 2, 1, HazardsScenario.name, code=code)

    got = record["error"]
    assert (got and (got["kind"], got["message"])) == error
    assert [(p["name"], p["hazards"]) for p in record["phases"]] == [
        ("warm", None),
        ("open", hazards),
    ]


class GoneSourceScenario(HazardsScenario):
    """`HazardsScenario` whose phases come from file `source`, as `fio.job` reads its
    job file, which each rank removes after its measured phase, so a later read of
    its phases raises `UsageError` with kind validation, as `read_job` does."""

    name: ClassVar[str] = "test.gone_source"
    source: ClassVar[Path]

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        if not self.source.exists():
            raise UsageError(ErrorKind.VALIDATION, f"cannot read {self.source}")
        return super().phases(params)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if phase.kind is SpanKind.MEASURED:
            self.source.unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("phases_named", "code", "error", "hazards"),
    [(["open"], 0, None, KEPT), (["nope"], 70, unknown_phase("nope"), None)],
    ids=["known_phase", "unknown_phase"],
)
def test_hazards_are_checked_against_the_phases_read_before_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phases_named: list[str],
    code: int,
    error: tuple[str, str] | None,
    hazards: dict[str, Any] | None,
) -> None:
    """A scenario whose phases can no longer be read once its measured phase ran,
    as `fio.job`'s cannot once its job file is gone, keeps its record. The runner
    checks the hazards of rank 0's verify against the phases it read before
    setup, so those of a measured phase stay on it and those of an unknown phase
    still fail every rank with kind internal, as in
    `test_recorded_hazards_reach_their_phase`, where the phases stay readable."""
    source = tmp_path / "job"
    source.write_text("")
    monkeypatch.setattr(GoneSourceScenario, "source", source, raising=False)
    monkeypatch.setattr(GoneSourceScenario, "phases_named", phases_named)
    monkeypatch.setitem(
        REGISTRY, GoneSourceScenario.name, f"{__name__}:GoneSourceScenario"
    )

    record = _run_ranks(tmp_path, 2, 1, GoneSourceScenario.name, code=code)

    got = record["error"]
    assert (got and (got["kind"], got["message"])) == error
    assert [(p["name"], p["hazards"]) for p in record["phases"]] == [
        ("warm", None),
        ("open", hazards),
    ]
    assert not source.exists()


class NeedsFioScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.needs_fio"
    requires: ClassVar[frozenset[Requirement]] = frozenset({"fio"})


class NeedsGpuScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.needs_gpu"
    requires: ClassVar[frozenset[Requirement]] = frozenset({"gpu"})


class VerifyMismatchScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.verify_mismatch"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        raise VerifyMismatch("f0 holds 0 bytes, expected 1")


class NestedOpScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.nested_op"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0), rec.op(0):
            pass


def run_alone(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario: type[DeferredCloseScenario],
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` at world size 1 and return the exit code and the record."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    out = tmp_path / "out"
    code = run_job(scenario.name, str(tmp_path), {}, out, environ={})
    [path] = out.glob("*.json")
    return code, json.loads(path.read_text())


def test_verify_mismatch_keeps_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, record = run_alone(monkeypatch, tmp_path, VerifyMismatchScenario)
    assert (code, record["status"], record["error"]) == (
        4,
        "failed",
        {
            "kind": "verify_mismatch",
            "message": "f0 holds 0 bytes, expected 1",
            "rank": 0,
            "capability": None,
        },
    )
    # Verify runs after the end calibration, so the drift term is set.
    assert [p["ops"] for p in record["phases"]] == [5]
    assert record["timing"]["drift_err_ns"] == 0


class AfterVerifyScenario(DeferredCloseScenario):
    """Verify queues a call that appends to `calls`."""

    name: ClassVar[str] = "test.after_verify"
    calls: ClassVar[list[str]] = []

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.after_verify(lambda: self.calls.append("called"))


class AfterVerifyThenMismatchScenario(AfterVerifyScenario):
    name: ClassVar[str] = "test.after_verify_then_mismatch"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        super().verify(ctx, params)
        raise VerifyMismatch("f0 holds 0 bytes, expected 1")


class FailingAfterVerifyScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.failing_after_verify"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        def fail() -> None:
            raise IoError("cannot write the manifest")

        ctx.after_verify(fail)


@pytest.mark.parametrize(
    ("scenario", "code", "error", "calls"),
    [
        (AfterVerifyScenario, 0, None, ["called"]),
        (AfterVerifyThenMismatchScenario, 4, "verify_mismatch", []),
        (FailingAfterVerifyScenario, 4, "io_error", []),
    ],
    ids=["verified", "verify-fails", "call-fails"],
)
def test_after_verify_runs_only_once_verify_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[DeferredCloseScenario],
    code: int,
    error: str | None,
    calls: list[str],
) -> None:
    monkeypatch.setattr(AfterVerifyScenario, "calls", [])
    got, record = run_alone(monkeypatch, tmp_path, scenario)

    assert (got, (record["error"] or {}).get("kind")) == (code, error)
    assert AfterVerifyScenario.calls == calls


class CalibrationsScenario(DeferredCloseScenario):
    """Setup and verify note how many calibrations each rank's context holds."""

    name: ClassVar[str] = "test.calibrations"
    held: ClassVar[dict[tuple[str, int], int]] = {}

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self.held["setup", ctx.rank.rank] = len(ctx.calibrations)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        self.held["verify", ctx.rank.rank] = len(ctx.calibrations)


def test_runner_keeps_both_calibrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CalibrationsScenario, "held", {})
    monkeypatch.setitem(
        REGISTRY, CalibrationsScenario.name, f"{__name__}:CalibrationsScenario"
    )
    _run_ranks(tmp_path, 2, 1, CalibrationsScenario.name)

    assert CalibrationsScenario.held == {
        ("setup", 0): 1,
        ("setup", 1): 0,
        ("verify", 0): 2,
        ("verify", 1): 0,
    }


def _co_phase_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]
) -> RunRecord:
    """Run `planted.CoPhase` with `params` on one rank and a clock that each
    reading moves 1 ns, so phases that read their own t1 end apart, and return its
    record."""
    cls = planted.CoPhase
    monkeypatch.setitem(REGISTRY, cls.name, f"{cls.__module__}:{cls.__name__}")
    clock = TickingClock()
    out = tmp_path / "out"
    code = run_job(
        cls.name,
        str(tmp_path),
        params,
        out,
        environ={},
        clock=clock,
        sleep=clock.advance,
    )
    assert code == 0
    [path] = out.glob("*.json")
    return RunRecord.model_validate_json(path.read_text())


def test_co_phases_share_one_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writes that sleep 3 ns and one read that sleeps 5 ns between them, each op
    1 ns longer for the clock's reading at its start, run in one window of 20 ns,
    which every phase of it reports, and each phase keeps its own ops, bytes, and
    latencies. The lead holds the window's cache and mount state, the co-phase
    takes the lead's `exhausted_ranks`, and the co-phase names its lead."""
    write, read = _co_phase_record(
        tmp_path, monkeypatch, {"files": 2, "duration_s": 1.0}
    ).phases

    assert [
        (
            p.name,
            p.window,
            p.wall_ns,
            [r.duration_ns for r in p.per_rank],
            p.ops,
            p.bytes,
            p.latency.max_ns,
        )
        for p in (write, read)
    ] == [
        ("write", None, 20, [20], 2, 8192, 4),
        ("read", "write", 20, [20], 1, 4096, 6),
    ]
    assert [(p.stonewall_ns, p.exhausted_ranks) for p in (write, read)] == [
        (10**9, 1),
        (10**9, 1),
    ]
    assert (write.cache is None, write.mount_state is None) == (False, False)
    assert (read.cache, read.client, read.node_counters, read.mount_state) == (
        None,
        None,
        None,
        None,
    )


@pytest.mark.parametrize(
    ("params", "exhausted"),
    [({"files": 4, "duration_s": 1e-9}, 0), ({"files": 1, "duration_s": 1.0}, 1)],
    ids=["cut", "out_of_work"],
)
def test_co_phase_takes_the_leads_exhausted_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    exhausted: int,
) -> None:
    """The lead writes one file and the co-phase reads none, so only the lead's
    loop tells whether the rank ran out of work. A 1 ns stonewall cuts the loop
    after the first of 4 files, and 1 file runs out before a 1 s stonewall, so
    the co-phase takes the lead's `exhausted_ranks`, 0 and then 1. Neither phase
    has a `work exhausted` caveat, since the one rank either ran to the stonewall
    or ran out of work."""
    phases = _co_phase_record(tmp_path, monkeypatch, params).phases

    assert [(p.name, p.ops, p.exhausted_ranks, phase_caveats(p)) for p in phases] == [
        ("write", 1, exhausted, ()),
        ("read", 0, exhausted, ()),
    ]


def test_co_phase_straggler_counts_its_own_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 3 ranks with an 80 ns stonewall, rank 2's sleeps run 5 times slower, so
    it writes 3 files and reads 2 where the others write 11 and read 10. Each
    phase's `straggler_ratio` is its lower median ops over its least, 11 / 3 and
    10 / 2, not the ratio of the window's durations, 95 / 83, and no rank ran
    out of work."""
    cls = planted.CoPhase
    monkeypatch.setitem(REGISTRY, cls.name, f"{cls.__module__}:{cls.__name__}")

    def timing(rank: int) -> dict[str, Any]:
        clock = FakeClock()
        speed = 5 if rank == 2 else 1
        return {"clock": clock, "sleep": lambda ns: clock.advance(ns * speed)}

    record = _run_ranks(
        tmp_path,
        3,
        3,
        cls.name,
        params={"files": 20, "duration_s": 80e-9},
        rank_kwargs=timing,
    )

    assert [
        (
            p["name"],
            [r["ops"] for r in p["per_rank"]],
            [r["duration_ns"] for r in p["per_rank"]],
            p["straggler_ratio"],
            p["exhausted_ranks"],
        )
        for p in record["phases"]
    ] == [
        ("write", [11, 11, 3], [83, 83, 95], 11 / 3, 0),
        ("read", [10, 10, 2], [83, 83, 95], 5.0, 0),
    ]


class KeepingCoPhase(planted.CoPhase):
    """`planted.CoPhase` that keeps a raw doc, a scan tally, a revisit tally, and a
    child record for each phase of its window, with 1 entry, round, and child for
    `write` and 2 for `read`, then raises EIO when `fail` is set, and notes the
    co-phase recorders that `verify` finds."""

    name: ClassVar[str] = "test.keeping_co_phase"
    fail: ClassVar[bool] = False
    seen: ClassVar[list[dict[str, Recorder]]] = []

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        for entries, name in enumerate(("write", "read"), 1):
            ctx.keep_raw(name, {"phase": name})
            ctx.keep_scans(
                name,
                ScanTally(
                    scan_rate=1.0,
                    due=1,
                    entries=entries,
                    response_ns=[],
                    per_entry_ns=[],
                ),
            )
            ctx.keep_revisit(name, revisit_tally(entries, 0, [1], None))
            ctx.keep_child(
                name,
                child_record(None, "none", children=entries, exit_codes={"0": entries}),
            )
        if self.fail:
            raise OSError(errno.EIO, "planted")

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        self.seen.append(dict(ctx.co_recorders))
        super().verify(ctx, params)


@pytest.mark.parametrize(
    ("fail", "code", "phases", "failed"),
    [
        (False, 0, [("write", 1, 1, 1), ("read", 2, 2, 2)], None),
        (True, 4, [], "write"),
    ],
    ids=["ok", "failed"],
)
def test_co_phase_keeps_its_raw_doc_and_scans(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
    code: int,
    phases: list[tuple[str, int, int, int]],
    failed: str | None,
) -> None:
    """Each phase of a window gathers its own raw doc, which stays a side file when
    the window fails, and its own scan tally, revisit tally, and child record. A
    failed window's `failed_phase` takes the lead's name. `verify` finds no
    co-phase recorder, since the runner holds them only while their lead runs."""
    cls = KeepingCoPhase
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "fail", fail)
    monkeypatch.setattr(cls, "seen", [])
    out = tmp_path / "out"

    assert run_job(cls.name, str(tmp_path), {"files": 2}, out, environ={}) == code
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    raws = {
        f.path: json.loads((out / f.path).read_text())
        for f in record.side_files or []
        if f.kind == "raw"
    }
    assert raws == {
        f"{record.run_id}-test/r0-write.json": {"phase": "write"},
        f"{record.run_id}-test/r0-read.json": {"phase": "read"},
    }
    assert [
        (
            p.name,
            p.scans and p.scans.entries,
            p.revisit and p.revisit.rounds,
            p.child and p.child.children,
        )
        for p in record.phases
    ] == phases
    assert (record.failed_phase and record.failed_phase.name) == failed
    assert cls.seen == ([] if fail else [{}])


@pytest.mark.parametrize("name", sorted(prism_bench.runner.PER_RANK_SCENARIOS))
def test_per_rank_scenarios_declare_no_co_phase(name: str) -> None:
    """The runner splits only single phases between node groups and passes, so no
    scenario that runs with a neighbor, a target list, or `node_sweep` declares a
    co-phase."""
    assert {p["window"] for p in describe(name)["phases"]} == {None}


AS_IS = CachePolicy.AS_IS
WRITE = PhaseSpec("write", SpanKind.MEASURED, AS_IS, 2)
NOT_LEAD = (
    "phase 'stat' shares the window of 'write', which is not the lead phase before it"
)


@pytest.mark.parametrize(
    ("phases", "message"),
    [
        (
            [PhaseSpec("stat", SpanKind.MEASURED, AS_IS, 0, window="write"), WRITE],
            NOT_LEAD,
        ),
        (
            [
                WRITE,
                PhaseSpec("read", SpanKind.MEASURED, AS_IS, 2),
                PhaseSpec("stat", SpanKind.MEASURED, AS_IS, 0, window="write"),
            ],
            NOT_LEAD,
        ),
        (
            [WRITE, PhaseSpec("stat", SpanKind.WARMUP, AS_IS, 0, window="write")],
            "co-phase 'stat' has kind warmup, its lead 'write' has measured",
        ),
        (
            [
                WRITE,
                PhaseSpec(
                    "stat", SpanKind.MEASURED, CachePolicy.COLD, 0, window="write"
                ),
            ],
            "co-phase 'stat' has cache cold, its lead 'write' has as-is",
        ),
        (
            [WRITE, PhaseSpec("stat", SpanKind.MEASURED, AS_IS, 0, 5, "write")],
            "co-phase 'stat' has stonewall_ns 5, its lead 'write' has None",
        ),
        (
            [WRITE, PhaseSpec("stat", SpanKind.MEASURED, AS_IS, 5, window="write")],
            "co-phase 'stat' has iterations 5, a co-phase has 0",
        ),
    ],
    ids=["after", "apart", "kind", "cache", "stonewall", "iterations"],
)
def test_co_phase_rules(
    phases: list[PhaseSpec],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A co-phase that breaks a rule of `PhaseSpec` is a bug in its scenario, so the
    job exits 70 before any rank connects."""
    cls = planted.CoPhase
    monkeypatch.setitem(REGISTRY, cls.name, f"{cls.__module__}:{cls.__name__}")
    monkeypatch.setattr(cls, "phases", lambda self, params: phases)
    with pytest.raises(PrismError) as err:
        run_job(cls.name, str(tmp_path), {}, tmp_path / "out", environ={})
    assert (err.value.kind, err.value.message) == (ErrorKind.INTERNAL, message)


class VerifyDocScenario(SleepScenario):
    """`selftest.sleep` whose verify keeps a raw doc on every rank, then fails on
    rank `failing_rank`."""

    name: ClassVar[str] = "test.verify_doc"
    failing_rank: ClassVar[int | None] = None

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        ctx.keep_raw("verify", {"x": ctx.rank.rank})
        if ctx.rank.rank == self.failing_rank:
            raise VerifyMismatch("planted")


@pytest.mark.parametrize(
    ("failing_rank", "codes", "error", "docs"),
    [
        (
            None,
            {0: 0, 1: 0},
            None,
            {"r0-verify.json": {"x": 0}, "r1-verify.json": {"x": 1}},
        ),
        (
            1,
            {0: 4, 1: 4},
            {
                "kind": "verify_mismatch",
                "message": "planted",
                "rank": 1,
                "capability": None,
            },
            {},
        ),
    ],
    ids=["passed", "failed"],
)
def test_verify_raw_docs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_rank: int | None,
    codes: dict[int, int],
    error: dict[str, Any] | None,
    docs: dict[str, Any],
) -> None:
    """The verify docs of every rank become raw side files of both records of a
    run whose verify passed, and a failed verify keeps none. Neither record has a
    `failed_phase`, since no phase failed."""
    cls = VerifyDocScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "failing_rank", failing_rank)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    save = prism_bench.runner._save
    saved: list[list[str]] = []

    def logged(record: RunRecord, *args: Any) -> tuple[RunRecord, Path]:
        record, path = save(record, *args)
        saved.append([f.path for f in record.side_files or [] if f.kind == "raw"])
        return record, path

    monkeypatch.setattr(prism_bench.runner, "_save", logged)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job(cls.name, str(tmp_path), {"ops": 2}, out, environ=environ)

    assert run_thread_ranks(2, rank_main) == codes
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    raw = f"{record.run_id}-test"
    assert (record.error and record.error.model_dump(), saved) == (
        error,
        [[f"{raw}/{name}" for name in docs]] * 2,
    )
    assert {
        f.path: (json.loads((out / f.path).read_text()), f.sha256)
        for f in record.side_files or []
        if f.kind == "raw"
    } == {
        f"{raw}/{name}": (doc, hashlib.sha256(json.dumps(doc).encode()).hexdigest())
        for name, doc in docs.items()
    }
    assert sorted(p.name for p in out.glob(f"{raw}/*")) == sorted(docs)
    assert record.failed_phase is None


class OutOfStepScenario(DeferredCloseScenario):
    """Rank `failing_rank` raises after the first of four barriers that the other
    rank meets in the phase, as the swarm.eventlog writer whose merge raised did,
    and teardown meets at a barrier, as `coord.remove_shared` does."""

    name: ClassVar[str] = "test.out_of_step"
    failing_rank: ClassVar[int] = 0

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        ctx.comm.barrier()
        if ctx.rank.rank == self.failing_rank:
            raise ValueError(f"planted on rank {self.failing_rank}")
        for _ in range(3):
            ctx.comm.barrier()

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        with suppress(RankLost):
            ctx.comm.barrier()


def _out_of_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_rank: int
) -> dict[str, Any]:
    """Run `OutOfStepScenario` failing on `failing_rank` on two thread ranks, check
    that both exit 70, and return the record."""
    cls = OutOfStepScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "failing_rank", failing_rank)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job(cls.name, str(tmp_path), {}, out, environ=environ)

    assert run_thread_ranks(2, rank_main) == {0: 70, 1: 70}
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    assert record["status"] == "failed"
    return record


def test_ranks_out_of_step_end_with_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's runner pairs its two barriers after the phase with rank 1's, and its
    agreement on the failure reads rank 1's last arrive frame. Every rank then exits
    70, and rank 0 writes the failed record, which names the mismatch and rank 0's
    own failure, and rank 0 as the failed rank."""
    error = _out_of_step(tmp_path, monkeypatch, 0)["error"]
    seq = re.fullmatch(r"rank 0 expected frame gather (\d+) .*", error["message"])
    assert seq is not None
    assert error == {
        "kind": "internal",
        "message": f"rank 0 expected frame gather {seq[1]} and rank 1 sent arrive "
        f"{seq[1]}: the ranks called collectives in different orders; before it, "
        "rank 0 failed, scenario_error: planted on rank 0",
        "rank": 0,
        "capability": None,
    }


def test_a_peer_out_of_step_names_its_own_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When rank 1 fails, rank 0 reads rank 1's gather frame in its last barrier of
    the phase. Rank 0 knows no failure of its own, so the record names no rank,
    and after the mismatch it names rank 1's failure, which `Comm.finish` carried
    to rank 0, while rank 1, which meets the mismatch in the broadcast of its
    agreement, names its own failure in its error line."""
    error = _out_of_step(tmp_path, monkeypatch, 1)["error"]
    seq = re.fullmatch(r"rank 0 expected frame arrive (\d+) .*", error["message"])
    assert seq is not None
    words = (
        f"rank 0 expected frame arrive {seq[1]} and rank 1 sent gather {seq[1]}: the "
        "ranks called collectives in different orders"
    )
    carried = f"{words}; rank 1 also failed, scenario_error: planted on rank 1"
    assert error == {
        "kind": "internal",
        "message": carried,
        "rank": None,
        "capability": None,
    }
    own = "before it, rank 1 failed, scenario_error: planted on rank 1"
    lines = [x for x in capsys.readouterr().err.splitlines() if "error:" in x]
    assert sorted(lines) == [
        f"prism: error: {words}; {own}",
        f"prism: error: {carried}",
    ]


class KilledInTeardownScenario(DeferredCloseScenario):
    """The process ends in teardown, as SIGKILL after a job's time limit ends it."""

    name: ClassVar[str] = "test.killed_in_teardown"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        raise RankGone


class FailingTeardownScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.failing_teardown_after_verify"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        raise RuntimeError("teardown failed")


TEARDOWN_FAILED = {
    "kind": "scenario_error",
    "message": "teardown failed",
    "rank": 0,
    "capability": None,
}


@pytest.mark.parametrize(
    ("scenario", "status", "error", "teardown"),
    [
        (DeferredCloseScenario, "ok", None, "done"),
        (KilledInTeardownScenario, "ok", None, "pending"),
        (FailingTeardownScenario, "failed", TEARDOWN_FAILED, "failed"),
    ],
    ids=["finished", "killed-in-teardown", "teardown-raises"],
)
def test_record_written_before_teardown_survives_a_kill_or_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: type[DeferredCloseScenario],
    status: str,
    error: dict[str, Any] | None,
    teardown: str,
) -> None:
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    out = tmp_path / "out"
    with suppress(RankGone):
        run_job(scenario.name, str(tmp_path), {}, out, environ={})
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    got = (
        record["status"],
        record["error"],
        record["teardown"],
        record["phases"][0]["ops"],
    )
    assert got == (status, error, teardown, 5)
    printed = capsys.readouterr()
    lines = printed.err.splitlines()
    assert lines.index(f"prism: rank 0 wrote the record {path}") < lines.index(
        "prism: rank 0 teardown start"
    )
    if teardown == "pending":
        assert printed.out == ""
    else:
        assert printed.out.splitlines()[0] == str(path)


class TerminatedInPhaseScenario(DeferredCloseScenario):
    """SIGTERM arrives after the second of five creates, and a teardown would unlink
    f0."""

    name: ClassVar[str] = "test.terminated_in_phase"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for i in range(phase.iterations):
            with rec.op(0):
                os.close(os.open(ctx.workdir / f"f{i}", os.O_CREAT | os.O_WRONLY))
            if i == 1:
                signal.raise_signal(signal.SIGTERM)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        os.unlink(ctx.workdir / "f0")


class TerminatedInTeardownScenario(TerminatedInPhaseScenario):
    """All five creates run, and SIGTERM arrives once teardown unlinked f0."""

    name: ClassVar[str] = "test.terminated_in_teardown"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        DeferredCloseScenario.run_phase(self, phase, ctx, params, rec)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        super().teardown(ctx, params)
        signal.raise_signal(signal.SIGTERM)


@pytest.mark.parametrize(
    ("scenario", "handler", "outcome", "unlinked", "records"),
    [
        (TerminatedInPhaseScenario, signal.SIG_DFL, Terminated, [], []),
        (
            TerminatedInTeardownScenario,
            signal.SIG_DFL,
            Terminated,
            [("unlink", "f0")],
            ["pending"],
        ),
        (TerminatedInPhaseScenario, signal.SIG_IGN, 0, [("unlink", "f0")], ["done"]),
    ],
    ids=["in-phase", "in-teardown", "ignored"],
)
def test_sigterm_releases_and_removes_the_workdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[TerminatedInPhaseScenario],
    handler: signal.Handlers,
    outcome: object,
    unlinked: list[tuple[str, str]],
    records: list[str],
) -> None:
    """SIGTERM ends the run, not the process. Before teardown a rank that gets it
    runs no teardown, as a rank that met a lost rank does, and in teardown it stops
    there. Either way the workdir and every file the phase left in it go, only a
    record written before teardown stays, and `run_job` raises `Terminated`. A
    SIGTERM ignored when the run starts stays ignored, as `nohup` intends."""
    clock = FakeClock()
    fs = FakeStorage(clock)
    fs.patch_os(monkeypatch, sys.modules[__name__])
    fs.patch_os(monkeypatch, prism_bench.runner)
    fs.patch_os(monkeypatch, prism_bench.storage.faults)
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    fs.dirs.add(str(tmp_path))
    prepare = fs.instrument(monkeypatch, scenario, as_is)
    out = tmp_path / "out"
    previous = signal.signal(signal.SIGTERM, handler)
    try:
        try:
            got: object = run_job(
                scenario.name,
                str(tmp_path),
                {},
                out,
                environ={},
                clock=clock,
                sleep=clock.advance,
                prepare_cache=prepare,
            )
        except Terminated:
            got = Terminated
        after = signal.getsignal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)

    torn = [(c.op, Path(str(c.path)).name) for c in fs.calls if c.mode == "teardown"]
    saved = [json.loads(p.read_text())["teardown"] for p in out.glob("*.json")]
    assert (got, after) == (outcome, handler)
    assert (torn, saved) == (unlinked, records)
    assert (fs.fds, fs.files, fs.dirs) == ({}, {}, {str(tmp_path)})


class TerminatedInSetupScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.terminated_in_setup"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        signal.raise_signal(signal.SIGTERM)


@pytest.mark.parametrize(
    ("scenario", "stages"),
    [
        (TerminatedInSetupScenario, ["setup start"]),
        (
            TerminatedInPhaseScenario,
            ["setup start", "setup end", "prepare start", "prepare end"],
        ),
        (
            TerminatedInTeardownScenario,
            [
                "setup start",
                "setup end",
                "prepare start",
                "prepare end",
                "deferred start",
                "deferred end",
                "verify start",
                "verify end",
                "teardown start",
            ],
        ),
    ],
    ids=["in-setup", "in-phase", "in-teardown"],
)
def test_sigterm_leaves_the_stage_it_hit_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: type[DeferredCloseScenario],
    stages: list[str],
) -> None:
    """A rank that SIGTERM ends logs no end for the stage it was in and nothing for
    the `release` that SIGTERM still runs, so its last stage line is the start of
    the stage it was killed in, or the end of the one before the phase it was
    killed in. The run starts with SIGTERM at its default action, the one that
    `run_job` turns into `Terminated`, however the suite was started."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with pytest.raises(Terminated):
            run_job(scenario.name, str(tmp_path), {}, tmp_path / "out", environ={})
    finally:
        signal.signal(signal.SIGTERM, previous)
    printed = capsys.readouterr()
    assert printed.out == ""
    expected = [f"prism: rank 0 {stage}" for stage in stages]
    if scenario is TerminatedInTeardownScenario:
        [path] = (tmp_path / "out").glob("*.json")
        expected.insert(-1, f"prism: rank 0 wrote the record {path}")
    assert [
        re.sub(r" end \d+\.\d{3} s$", " end", line) for line in printed.err.splitlines()
    ] == expected


class DescriptorExhaustionScenario(DeferredCloseScenario):
    """Uses up the descriptor table in setup and holds it until its release step, as
    `swarm.state` holds its key lock files."""

    name: ClassVar[str] = "test.descriptor_exhaustion"
    sigterm_in_teardown: ClassVar[bool] = False

    def __init__(self) -> None:
        self.fds: list[int] = []

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        try:
            while True:
                self.fds.append(os.open(os.devnull, os.O_RDONLY))
        except OSError as err:
            assert err.errno == errno.EMFILE
            raise

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        while self.fds:
            os.close(self.fds.pop())

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.sigterm_in_teardown:
            signal.raise_signal(signal.SIGTERM)


@pytest.mark.parametrize(
    ("sigterm_in_teardown", "expected_result", "teardown"),
    [
        pytest.param(False, 4, "done", id="plain"),
        pytest.param(True, Terminated, "pending", id="sigterm_in_teardown"),
    ],
)
def test_rank0_writes_the_record_before_teardown_with_a_full_descriptor_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    sigterm_in_teardown: bool,
    expected_result: int | type[Terminated],
    teardown: str,
) -> None:
    scenario = DescriptorExhaustionScenario
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setattr(scenario, "sigterm_in_teardown", sigterm_in_teardown)
    monkeypatch.setattr(
        prism_bench.storage.capabilities, "probe_capabilities", lambda *_: CAPS
    )
    source_digest.cache_clear()
    out = tmp_path / "out"
    limits = resource.getrlimit(resource.RLIMIT_NOFILE)
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        # Listing /proc/self/fd includes the listing's directory fd (opendir(3)).
        open_fds = len(os.listdir("/proc/self/fd")) - 1
        resource.setrlimit(resource.RLIMIT_NOFILE, (open_fds + 32, limits[1]))
        result: int | type[Terminated] = run_job(
            scenario.name, str(tmp_path), {}, out, environ={}
        )
    except Terminated:
        result = Terminated
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, limits)
        signal.signal(signal.SIGTERM, previous)

    assert result == expected_result
    records = list(out.glob("*.json"))
    assert len(records) == 1
    [path] = records
    record = json.loads(path.read_text(encoding="utf-8"))
    lines = capsys.readouterr().err.splitlines()
    wrote = f"prism: rank 0 wrote the record {path}"
    assert wrote in lines
    assert lines.index(wrote) < lines.index("prism: rank 0 teardown start")
    assert (record["status"], record["teardown"], record["error"]) == (
        "failed",
        teardown,
        {
            "kind": "scenario_error",
            "message": "[Errno 24] Too many open files: '/dev/null'; EMFILE: the client "
            "ran out of file descriptors, a client limit and not a storage error; "
            "raise RLIMIT_NOFILE or fs.file-max",
            "rank": 0,
            "capability": None,
        },
    )


def test_rank0_builds_the_tool_block_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = DeferredCloseScenario
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setattr(
        prism_bench.storage.capabilities, "probe_capabilities", lambda *_: CAPS
    )
    built: list[ToolInfo] = []

    def build_tool() -> ToolInfo:
        tool = tool_info()
        built.append(tool)
        return tool

    monkeypatch.setattr(prism_bench.runner, "tool_info", build_tool)
    code = run_job(scenario.name, str(tmp_path), {}, tmp_path / "out", environ={})
    assert (code, len(built)) == (0, 1)


class FailingInSetupScenario(DeferredCloseScenario):
    name: ClassVar[str] = "test.failing_in_setup"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, "setup failed")


@pytest.mark.parametrize(
    "path",
    [
        "passing",
        "setup_failure",
        "sigterm_in_setup",
        "sigterm_in_teardown",
        "write_fails",
        "tool_block_fails",
        "join_fails",
        "lost_rank",
        "spare_fails",
    ],
)
def test_rank0_frees_its_spare_descriptor_on_every_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    scenario, expected, at_setup, at_record, at_save = {
        "passing": (
            DeferredCloseScenario,
            0,
            [1],
            [1, 0],
            [("pending", 0), ("done", 0)],
        ),
        "setup_failure": (
            FailingInSetupScenario,
            4,
            [1],
            [1, 0],
            [("pending", 0), ("done", 0)],
        ),
        "sigterm_in_setup": (TerminatedInSetupScenario, Terminated, [1], [], []),
        "sigterm_in_teardown": (
            TerminatedInTeardownScenario,
            Terminated,
            [1],
            [1],
            [("pending", 0)],
        ),
        "write_fails": (
            DeferredCloseScenario,
            4,
            [1],
            [1, 0, 0],
            [("pending", 0), ("pending", 0), ("done", 0)],
        ),
        "tool_block_fails": (
            DeferredCloseScenario,
            (IoError, "cannot read /pkg/prism_bench/source.py: Permission denied"),
            [],
            [],
            [],
        ),
        "join_fails": (DeferredCloseScenario, (RankLost, "lost rank 1"), [], [], []),
        "lost_rank": (
            LostRankScenario,
            {0: 4, 1: 4},
            [1],
            [1, 0],
            [("pending", 0), ("failed", 0)],
        ),
        "spare_fails": (
            DeferredCloseScenario,
            (OSError, "[Errno 24] Too many open files: '/dev/null'"),
            [],
            [],
            [],
        ),
    }[path]
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setattr(
        prism_bench.storage.capabilities, "probe_capabilities", lambda *_: CAPS
    )
    if path == "tool_block_fails":

        def unreadable_source() -> str:
            raise IoError("cannot read /pkg/prism_bench/source.py: Permission denied")

        monkeypatch.setattr("prism_bench.record.source_digest", unreadable_source)
    elif path == "join_fails":

        def fail_join(_rank: RankContext) -> Comm:
            raise RankLost(1)

        monkeypatch.setattr(prism_bench.runner, "connect", fail_join)
    elif path == "spare_fails":
        real_open = os.open

        def open_no_spare(file: Any, *args: Any, **kwargs: Any) -> int:
            if file == os.devnull:
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), file)
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(os, "open", open_no_spare)

    def spare_count() -> int:
        return sum(link == os.devnull for _, link in held() - before)

    setup_counts: list[int] = []
    record_counts: list[int] = []
    save_counts: list[tuple[str | None, int]] = []
    setup, save = prism_bench.runner._set_up, prism_bench.runner._save
    make_record = prism_bench.runner._record

    def count_setup(layout: prism_bench.runner._JobLayout, *args: Any) -> None:
        if layout.rank.rank == 0:
            setup_counts.append(spare_count())
        setup(layout, *args)

    def count_record(*args: Any) -> RunRecord:
        record_counts.append(spare_count())
        return make_record(*args)

    def count_save(record: RunRecord, *args: Any) -> tuple[RunRecord, Path]:
        save_counts.append((record.teardown, spare_count()))
        if path == "write_fails" and record.teardown == "pending":
            raise OSError(errno.ENOSPC, "No space left on device")
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_set_up", count_setup)
    monkeypatch.setattr(prism_bench.runner, "_record", count_record)
    monkeypatch.setattr(prism_bench.runner, "_save", count_save)
    before = held()
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    outcome: object
    try:
        if path == "lost_rank":
            outcome, _ = run_losing_rank2(monkeypatch, tmp_path, LostRankScenario)
        else:
            outcome = run_job(
                scenario.name, str(tmp_path), {}, tmp_path / "out", environ={}
            )
    except Terminated:
        outcome = Terminated
    except (OSError, ScenarioError) as err:
        outcome = (type(err), str(err))
    finally:
        signal.signal(signal.SIGTERM, previous)

    assert (outcome, setup_counts, record_counts, save_counts, spare_count()) == (
        expected,
        at_setup,
        at_record,
        at_save,
        0,
    )


class StagedScenario(DeferredCloseScenario):
    """Two phases of one 1 us op. Rank r's setup takes r + 1 s, its verify
    (2 - r) / 10 s, and its teardown 3 (r + 1) s on its own clock."""

    name: ClassVar[str] = "test.staged"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec(n, SpanKind.MEASURED, CachePolicy.AS_IS, 1) for n in "ab"]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.sleep((ctx.rank.rank + 1) * 10**9)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            ctx.sleep(1000)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.sleep((2 - ctx.rank.rank) * 10**8)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.sleep(3 * (ctx.rank.rank + 1) * 10**9)


class KilledInStagedTeardownScenario(StagedScenario):
    name: ClassVar[str] = "test.killed_in_staged_teardown"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        raise RankGone


def staged_timing(rank: int) -> dict[str, Any]:
    """Give a thread rank its own `FakeClock`, which its sleeps and each of its cache
    preparations, (r + 1) / 4 s, advance."""
    clock = FakeClock()

    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        clock.advance((rank + 1) * 250_000_000)
        return as_is(policy, paths, sizes)

    return {"clock": clock, "sleep": clock.advance, "prepare_cache": prepare}


def stage_times(record: dict[str, Any]) -> list[int | None]:
    return [record[f"{s}_ns"] for s in ("setup", "prepare", "verify", "teardown")]


def test_record_keeps_the_longest_rank_time_of_each_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each stage field is the largest over ranks of a rank's time in the stage,
    summed over phases, and each rank logs every start and end of a stage."""
    name = StagedScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:StagedScenario")

    record = _run_ranks(tmp_path, 2, 1, name, rank_kwargs=staged_timing)

    assert stage_times(record) == [2 * 10**9, 10**9, 2 * 10**8, 6 * 10**9]
    assert [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("prism: rank 1 ")
    ] == [
        "prism: rank 1 setup start",
        "prism: rank 1 setup end 2.000 s",
        "prism: rank 1 prepare start",
        "prism: rank 1 prepare end 0.500 s",
        "prism: rank 1 prepare start",
        "prism: rank 1 prepare end 0.500 s",
        "prism: rank 1 verify start",
        "prism: rank 1 verify end 0.100 s",
        "prism: rank 1 teardown start",
        "prism: rank 1 teardown end 6.000 s",
    ]


class DeferredWorkScenario(StagedScenario):
    """`StagedScenario` whose phase a defers a call that takes r + 1 s of rank r's
    clock, after the phase's window, as a herd warmup of `agent.tools` does."""

    name: ClassVar[str] = "test.deferred_work"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if phase.name == "a":
            ctx.defer_call(lambda: ctx.sleep((ctx.rank.rank + 1) * 10**9))


def test_deferred_work_is_its_own_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The work a phase defers past its window is the stage `deferred`, which each
    rank logs after that phase, and `deferred_ns` keeps the longest rank's time.
    A phase that defers nothing logs no such stage, and the other stages keep
    their times."""
    name = DeferredWorkScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:DeferredWorkScenario")

    record = _run_ranks(tmp_path, 2, 1, name, rank_kwargs=staged_timing)

    assert (record["deferred_ns"], stage_times(record)) == (
        2 * 10**9,
        [2 * 10**9, 10**9, 2 * 10**8, 6 * 10**9],
    )
    assert [
        line
        for line in capsys.readouterr().err.splitlines()
        if line.startswith("prism: rank 1 ")
    ] == [
        "prism: rank 1 setup start",
        "prism: rank 1 setup end 2.000 s",
        "prism: rank 1 prepare start",
        "prism: rank 1 prepare end 0.500 s",
        "prism: rank 1 deferred start",
        "prism: rank 1 deferred end 2.000 s",
        "prism: rank 1 prepare start",
        "prism: rank 1 prepare end 0.500 s",
        "prism: rank 1 verify start",
        "prism: rank 1 verify end 0.100 s",
        "prism: rank 1 teardown start",
        "prism: rank 1 teardown end 6.000 s",
    ]


class JudgedStagedScenario(StagedScenario):
    """`StagedScenario` with an `exchange` that takes (r + 1) / 10 s of rank r's
    clock, and a judge that takes 0.5 s of rank 0's."""

    name: ClassVar[str] = "test.judged_staged"

    def exchange(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.sleep((ctx.rank.rank + 1) * 10**8)

    def judge(self, ctx: RunContext, params: ParamsBase, docs: list[Any]) -> None:
        ctx.sleep(5 * 10**8)


def test_verify_time_holds_the_exchange_and_rank_0s_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each rank's verify stage holds its `exchange` and its `verify`, 0.3 s on
    either rank, and rank 0's also its `judge`, which it logs as a second part of
    the stage, so `verify_ns` is rank 0's 0.8 s."""
    name = JudgedStagedScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:JudgedStagedScenario")

    record = _run_ranks(tmp_path, 2, 1, name, rank_kwargs=staged_timing)

    err = capsys.readouterr().err.splitlines()
    lines = {
        r: [line for line in err if line.startswith(f"prism: rank {r} verify")]
        for r in (0, 1)
    }
    assert (record["verify_ns"], lines) == (
        8 * 10**8,
        {
            0: [
                "prism: rank 0 verify start",
                "prism: rank 0 verify end 0.300 s",
                "prism: rank 0 verify start",
                "prism: rank 0 verify end 0.500 s",
            ],
            1: ["prism: rank 1 verify start", "prism: rank 1 verify end 0.300 s"],
        },
    )


class DeferredBugScenario(DeferredCloseScenario):
    """One phase whose `mode` fails it as `scenario_error` ("phase"), or defers a
    call that raises `IoError` ("close"), before it defers a call with a bug, a
    `TypeError`, unless `mode` is "alone"."""

    name: ClassVar[str] = "test.deferred_bug"
    mode: ClassVar[str]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

        def bug() -> None:
            raise TypeError("bug in a deferred call")

        def close() -> None:
            raise IoError("close of f0 raised EIO")

        if self.mode == "close":
            ctx.defer_call(close)
        ctx.defer_call(bug)
        if self.mode == "phase":
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "phase failed")


@pytest.mark.parametrize(
    ("mode", "kind", "message"),
    [
        ("alone", "scenario_error", "bug in a deferred call"),
        (
            "phase",
            "scenario_error",
            "phase failed; also failed, scenario_error: bug in a deferred call",
        ),
        (
            "close",
            "io_error",
            "close of f0 raised EIO; also failed, scenario_error: bug in a deferred call",
        ),
    ],
)
def test_a_bug_in_deferred_work_stays_visible_behind_a_failure(
    mode: str,
    kind: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deferred call with a bug that runs after the phase failed, or after an
    earlier deferred call failed, stays in the record's message."""
    cls = DeferredBugScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "mode", mode, raising=False)

    record = _run_ranks(tmp_path, 1, 1, cls.name, code=4)

    assert (record["error"]["kind"], record["error"]["message"]) == (kind, message)


class DeferredAfterCountersScenario(DeferredCloseScenario):
    """One phase of one op that passes `ctx.defer_next` a call, which logs itself
    in `EVENTS`, as `agent.tools` passes its herd warmup."""

    name: ClassVar[str] = "test.deferred_after_counters"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        ctx.defer_next(lambda: EVENTS.append("next"))


EVENTS: list[str] = []


def test_deferred_work_runs_after_the_closing_counters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The node counter reading that closes a phase comes before the work the phase
    passed to `ctx.defer_next`, so a herd warmup for the next phase never counts
    in this one's node or client counters, and the work runs as the stage
    `deferred`."""
    name = DeferredAfterCountersScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:DeferredAfterCountersScenario")
    read_node = prism_bench.storage.clientstats.read_node

    def logged(mounts: Sequence[str], now_ns: int) -> Any:
        EVENTS.append("read_node")
        return read_node(mounts, now_ns)

    monkeypatch.setattr(prism_bench.runner, "read_node", logged)
    monkeypatch.setattr(sys.modules[__name__], "EVENTS", [])

    assert run_job(name, str(tmp_path), {}, tmp_path / "out", environ={}) == 0
    assert EVENTS == ["read_node", "read_node", "next"]
    [path] = (tmp_path / "out").glob("*.json")
    assert json.loads(path.read_text())["deferred_ns"] is not None


class FailingStagedSetupScenario(StagedScenario):
    name: ClassVar[str] = "test.failing_staged_setup"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        super().setup(ctx, params)
        raise IoError("setup failed")


def test_failed_stage_ends_and_keeps_its_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A setup that raises after 1 s logs its end and keeps its time in the failed
    run's record, and the 3 s teardown that follows does too."""
    name = FailingStagedSetupScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:FailingStagedSetupScenario")
    out = tmp_path / "out"
    code = run_job(name, str(tmp_path), {}, out, environ={}, **staged_timing(0))
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (code, stage_times(record)) == (4, [10**9, None, None, 3 * 10**9])
    assert capsys.readouterr().err.splitlines() == [
        "prism: rank 0 setup start",
        "prism: rank 0 setup end 1.000 s",
        f"prism: rank 0 wrote the record {path}",
        "prism: rank 0 teardown start",
        "prism: rank 0 teardown end 3.000 s",
        "prism: error: setup failed",
    ]


def test_record_written_before_teardown_has_no_teardown_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = KilledInStagedTeardownScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:KilledInStagedTeardownScenario")
    out = tmp_path / "out"
    with pytest.raises(RankGone):
        run_job(name, str(tmp_path), {}, out, environ={}, **staged_timing(0))
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert [record["teardown"], *stage_times(record)] == [
        "pending",
        10**9,
        5 * 10**8,
        2 * 10**8,
        None,
    ]


def test_rank_lost_after_the_workdir_removal_fails_the_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 drops its hub link once the workdir is removed, so rank 0 finds the
    link closed at the end of the run before rank 1's end doc came. The record
    fails with rank_lost and teardown failed, and keeps the stage times gathered
    before teardown, with rank 0's own teardown time."""
    name = StagedScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:StagedScenario")
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    close = prism_bench.runner._close

    def lose_rank1(layout: Any, ctx: RunContext, *args: Any) -> Any:
        closed = close(layout, ctx, *args)
        if ctx.rank.rank == 1:
            ctx.comm.close()
            raise RankGone
        return closed

    monkeypatch.setattr(prism_bench.runner, "_close", lose_rank1)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job(
            name, str(tmp_path), {}, out, environ=environ, **staged_timing(rank)
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (codes, record["status"], record["error"], record["teardown"]) == (
        {0: 4},
        "failed",
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        "failed",
    )
    assert stage_times(record) == [2 * 10**9, 5 * 10**8, 2 * 10**8, 3 * 10**9]


class LostInStagedVerifyScenario(StagedScenario):
    """`StagedScenario` whose rank 1 drops its hub link at the end of its verify, as
    a killed rank does."""

    name: ClassVar[str] = "test.lost_in_staged_verify"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        super().verify(ctx, params)
        if ctx.rank.rank == 1:
            drop_rank(ctx.comm)


def test_a_rank_lost_before_any_gather_keeps_the_survivors_stage_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 of 3 is lost in verify, before rank 0 gathers any stage times, so the
    record takes each stage's largest time over what ranks 0 and 2 hand rank 0 at
    the end of the run: rank 2's setup of 3 s and preparations of 1.5 s, rank 0's
    verify of 0.2 s, and no time in teardown, where a rank that met a lost rank
    runs only its release step."""
    cls = LostInStagedVerifyScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "3",
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            cls.name, str(tmp_path), {}, out, environ=environ, **staged_timing(rank)
        )

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (codes, record["error"], record["teardown"]) == (
        {0: 4, 2: 4},
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        "failed",
    )
    assert stage_times(record) == [3 * 10**9, 15 * 10**8, 2 * 10**8, 0]


def test_record_write_after_teardown_fails_with_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 0's write of the record after teardown meets ENOSPC, so the passing run
    exits 4, stderr names the output directory, the record written before teardown
    stays, and with `as_json` rank 0 prints the record it could not write, as its
    one JSON document."""
    save = prism_bench.runner._save

    def full_after_teardown(record: Any, *args: Any) -> tuple[Any, Path]:
        if record.teardown != "pending":
            raise OSError(errno.ENOSPC, "No space left on device")
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", full_after_teardown)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    out = tmp_path / "out"
    code = run_job(
        DeferredCloseScenario.name, str(tmp_path), {}, out, environ={}, as_json=True
    )
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    printed = capsys.readouterr()
    shown = json.loads(printed.out)
    full = f"cannot write the record to {out}: [Errno 28] No space left on device"
    assert (code, record["status"], record["error"], record["teardown"]) == (
        4,
        "ok",
        None,
        "pending",
    )
    assert (shown["status"], shown["error"], shown["teardown"]) == (
        "failed",
        {"kind": "io_error", "message": full, "rank": 0, "capability": None},
        "done",
    )
    errors = [e for e in printed.err.splitlines() if "error" in e]
    assert errors == [f"prism: error: {full}"]


def test_a_rank_lost_after_the_last_meeting_fails_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 2 of 3 drops its hub link once the workdir is removed, after the last
    meeting of the ranks, so only rank 0's `Comm.finish` finds it gone. Rank 0
    answers rank 1 with the record's error, so rank 1 exits 4 too and prints the
    error, which names the loss."""
    name = StagedScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:StagedScenario")
    close = prism_bench.runner._close

    def lose_rank2(layout: Any, ctx: RunContext, *args: Any) -> Any:
        closed = close(layout, ctx, *args)
        if ctx.rank.rank == 2:
            ctx.comm.close()
            raise RankGone
        return closed

    monkeypatch.setattr(prism_bench.runner, "_close", lose_rank2)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "3", "PRISM_RDZV": rdzv}
        return run_job(
            name, str(tmp_path), {}, out, environ=environ, **staged_timing(rank)
        )

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    errors = [e for e in capsys.readouterr().err.splitlines() if "error" in e]
    assert (codes, record["error"], record["teardown"], errors) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        "failed",
        ["prism: error: lost rank 2"] * 2,
    )


def test_a_failed_write_after_teardown_fails_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 0's write of the record after teardown meets ENOSPC on a passing run of
    two ranks. Rank 0 answers rank 1 with the io_error only after that write, so
    both exit 4 and print it, and the record written before teardown stays."""
    save = prism_bench.runner._save

    def full_after_teardown(record: Any, *args: Any) -> tuple[Any, Path]:
        if record.teardown != "pending":
            raise OSError(errno.ENOSPC, "No space left on device")
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", full_after_teardown)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job(
            DeferredCloseScenario.name, str(tmp_path), {}, out, environ=environ
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    full = f"cannot write the record to {out}: [Errno 28] No space left on device"
    errors = [e for e in capsys.readouterr().err.splitlines() if "error" in e]
    assert (codes, record["status"], record["teardown"], errors) == (
        {0: 4, 1: 4},
        "ok",
        "pending",
        [f"prism: error: {full}"] * 2,
    )


class SkippedInSetupScenario(DeferredCloseScenario):
    """A scenario whose setup finds the target without reflink."""

    name: ClassVar[str] = "test.skipped_in_setup"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        raise RequirementMissing("reflink not supported", capability="reflink")


def _joined(failed: str, unwritten: str) -> dict[str, Any]:
    """Return the error of a run that `passing`, that setup `skipped`, or that
    verify failed on wrong data (`mismatch`), once the record write failure
    `unwritten` comes after the run's own error."""
    if failed == "passing":
        return {"kind": "io_error", "message": unwritten, "rank": 0, "capability": None}
    if failed == "skipped":
        note = "rank 0 also failed, missing_dependency: reflink not supported"
        return {
            "kind": "io_error",
            "message": f"{unwritten}; {note}",
            "rank": 0,
            "capability": None,
        }
    return {
        "kind": "verify_mismatch",
        "message": f"f0 holds 0 bytes, expected 1; rank 0 also failed, io_error: "
        f"{unwritten}",
        "rank": 0,
        "capability": None,
    }


_RUNS: dict[str, type[DeferredCloseScenario]] = {
    "passing": DeferredCloseScenario,
    "skipped": SkippedInSetupScenario,
    "mismatch": VerifyMismatchScenario,
}


@pytest.mark.parametrize("failed", ["passing", "skipped", "mismatch"])
def test_a_failed_write_after_teardown_joins_the_runs_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failed: str,
) -> None:
    """A run that passed, that setup skipped, exit 3, or that verify failed on
    wrong data meets EIO in rank 0's write of the record after teardown, and a
    close that fails after it. The write failure, its close included, comes after
    the run's error by the rule that leads a step, so it is a passing run's error,
    leads the skip, and follows the wrong data. stderr shows that error once, the
    record written before teardown stays, and rank 0 prints the record it could
    not write."""
    save = prism_bench.runner._save
    out = tmp_path / "out"

    def eio_after_teardown(record: Any, *args: Any) -> tuple[Any, Path]:
        if record.teardown != "pending":
            err = OSError(errno.EIO, "Input/output error")
            vars(err).setdefault("__notes__", []).append(f"close of {out} raised EIO")
            raise err
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", eio_after_teardown)
    cls = _RUNS[failed]
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    code = run_job(cls.name, str(tmp_path), {}, out, environ={}, as_json=True)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    printed = capsys.readouterr()
    shown = json.loads(printed.out)
    unwritten = (
        f"cannot write the record to {out}: [Errno 5] Input/output error; close of "
        f"{out} raised EIO"
    )
    joined = _joined(failed, unwritten)
    first = {
        "passing": None,
        "skipped": {
            "kind": "missing_dependency",
            "message": "reflink not supported",
            "rank": 0,
            "capability": "reflink",
        },
        "mismatch": {
            "kind": "verify_mismatch",
            "message": "f0 holds 0 bytes, expected 1",
            "rank": 0,
            "capability": None,
        },
    }[failed]
    assert (code, record["error"], record["teardown"]) == (4, first, "pending")
    assert (shown["status"], shown["error"], shown["teardown"]) == (
        "failed",
        joined,
        "done",
    )
    assert [e for e in printed.err.splitlines() if "error" in e] == [
        f"prism: error: {joined['message']}"
    ]


@pytest.mark.parametrize("failed", ["skipped", "mismatch"])
def test_a_failed_write_before_teardown_joins_the_runs_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: str
) -> None:
    """Rank 0's write of the failed record before teardown meets ENOSPC, and its
    write after teardown works. The record written then holds the write failure
    after the run's error, by the rule that leads a step, as a failed write after
    teardown would."""
    save = prism_bench.runner._save

    def full_before_teardown(record: Any, *args: Any) -> tuple[Any, Path]:
        if record.teardown == "pending":
            raise OSError(errno.ENOSPC, "No space left on device")
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", full_before_teardown)
    code, record = run_alone(monkeypatch, tmp_path, _RUNS[failed])
    unwritten = (
        f"cannot write the record to {tmp_path / 'out'}: [Errno 28] No space left "
        "on device"
    )
    assert (code, record["status"], record["error"], record["teardown"]) == (
        4,
        "failed",
        _joined(failed, unwritten),
        "done",
    )


def test_failed_early_record_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record that rank 0 cannot write before teardown fails the run. Rank 0 then
    tries the failed record before teardown, whose failure leaves the run's error
    as it was, and writes it after teardown."""
    save = prism_bench.runner._save
    calls: list[str] = []

    def fail_first(
        record: Any, ranks: Any, gathered: Any, out_dir: Path
    ) -> tuple[Any, Path]:
        calls.append(record.teardown)
        if len(calls) <= 2:
            raise PermissionError(errno.EACCES, "Permission denied")
        return save(record, ranks, gathered, out_dir)

    monkeypatch.setattr(prism_bench.runner, "_save", fail_first)
    code, record = run_alone(monkeypatch, tmp_path, DeferredCloseScenario)
    assert (code, record["status"], record["error"], calls) == (
        4,
        "failed",
        {
            "kind": "io_error",
            "message": (
                f"cannot write the record to {tmp_path / 'out'}: [Errno 13] "
                "Permission denied"
            ),
            "rank": 0,
            "capability": None,
        },
        ["pending", "pending", "done"],
    )


def test_each_phase_is_reduced_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 writes the record after teardown with the phases and per-rank side
    file it reduced for the record before teardown."""
    calls: list[str] = []

    def counted(name: str) -> Callable[..., Any]:
        real = getattr(prism_bench.runner, name)

        def call(ranks: Sequence[RankPhase], *args: Any) -> Any:
            calls.append(f"{name} {ranks[0].name}")
            return real(ranks, *args)

        return call

    for name in ("reduce_phase", "rank_details"):
        monkeypatch.setattr(prism_bench.runner, name, counted(name))
    code, record = run_alone(monkeypatch, tmp_path, DeferredCloseScenario)
    assert (code, record["teardown"], calls) == (
        0,
        "done",
        ["reduce_phase open", "rank_details open"],
    )
    assert [p["ops"] for p in record["phases"]] == [5]
    assert [f["kind"] for f in record["side_files"]] == ["ranks"]


class LeftoverScenario(DeferredCloseScenario):
    """Teardown leaves a file in a read-only directory, so the workdir stays."""

    name: ClassVar[str] = "test.leftover"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        (ctx.workdir / "ro").mkdir()
        (ctx.workdir / "ro" / "f").touch()
        os.chmod(ctx.workdir / "ro", 0o500)


class LeftoverMismatchScenario(LeftoverScenario, VerifyMismatchScenario):
    name: ClassVar[str] = "test.leftover_mismatch"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory modes")
@pytest.mark.parametrize(
    ("scenario", "kind", "message", "teardown"),
    [
        pytest.param(
            LeftoverScenario,
            "io_error",
            "cannot remove {w}: [Errno 13] Permission denied: '{w}/ro/f'",
            "failed",
            id="passing",
        ),
        pytest.param(
            LeftoverMismatchScenario,
            "verify_mismatch",
            "f0 holds 0 bytes, expected 1",
            "done",
            id="failed",
        ),
    ],
)
def test_workdir_left(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[LeftoverScenario],
    kind: str,
    message: str,
    teardown: str,
) -> None:
    # A passing run fails on its leftover, and a failed run keeps its own error.
    code, record = run_alone(monkeypatch, tmp_path, scenario)
    workdir = tmp_path / f"prism-{record['run_id']}"
    os.chmod(workdir / "ro", 0o700)
    assert (code, record["error"], record["teardown"]) == (
        4,
        {
            "kind": kind,
            "message": message.format(w=workdir),
            "rank": 0,
            "capability": None,
        },
        teardown,
    )


@pytest.mark.parametrize("case", ["released", "held", "busy", "eio"])
def test_workdir_removal_retries_while_an_entry_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Workdir removal retries a held entry until it clears or the wait ends.
    A workdir that stays busy with no entry left is named in the retry note.
    EIO fails at once without a retry note."""
    target = tmp_path / "target"
    target.mkdir()
    out = tmp_path / "out"
    clock = FakeClock()
    if case in ("held", "busy"):
        monkeypatch.setattr(prism_bench.runner, "REMOVE_WAIT_S", 2.0)
    real_rmdir, real_unlink = os.rmdir, os.unlink
    workdir: Path | None = None
    planted_at: int | None = None
    held_unlinks = 0
    busy_rmdirs = 0

    def resolved_path(path: Any, dir_fd: int | None) -> Path:
        entry = Path(os.fsdecode(path))
        if dir_fd is not None:
            return Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / entry
        return entry

    def rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        nonlocal workdir, planted_at, busy_rmdirs
        directory = resolved_path(path, dir_fd)
        if (
            workdir is None
            and directory.parent == target
            and directory.name.startswith("prism-selftest.sleep-")
        ):
            workdir = directory
            if case == "eio":
                raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
            if case != "busy":
                with (directory / ".nfs000001").open("wb"):
                    pass
                planted_at = clock.now_ns()
        if case == "busy" and directory == workdir:
            busy_rmdirs += 1
            if busy_rmdirs > 100:
                raise AssertionError("still retrying")
            # A mount on the directory keeps it busy with nothing in it (rmdir(2)).
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), os.fspath(path))
        real_rmdir(path, dir_fd=dir_fd)

    def unlink(path: Any, *, dir_fd: int | None = None) -> None:
        nonlocal held_unlinks
        if (
            workdir is not None
            and planted_at is not None
            and resolved_path(path, dir_fd) == workdir / ".nfs000001"
        ):
            held_unlinks += 1
            if held_unlinks > 100:
                raise AssertionError("still retrying")
            elapsed = clock.now_ns() - planted_at
            if case == "held" or elapsed < 300_000_000:
                raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), os.fspath(path))
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", rmdir)
    monkeypatch.setattr(os, "unlink", unlink)
    code = run_job(
        "selftest.sleep",
        str(target),
        {"ops": 2},
        out,
        environ={},
        clock=clock,
        sleep=clock.advance,
    )
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    w = target / f"prism-{record['run_id']}"
    left = sorted(str(p.relative_to(target)) for p in target.rglob("*"))
    result = (
        code,
        record["status"],
        record["teardown"],
        record["error"],
        record["teardown_ns"],
        left,
    )
    if case == "released":
        assert result == (0, "ok", "done", None, 350_000_000, [])
    elif case == "held":
        assert result == (
            4,
            "failed",
            "failed",
            {
                "kind": "io_error",
                "message": (
                    f"cannot remove {w}: [Errno 16] Device or resource busy: "
                    f"'{w}/.nfs000001'; retried for 2 s, and "
                    f"{w}/.nfs000001 was still present"
                ),
                "rank": 0,
                "capability": None,
            },
            2_000_000_000,
            [w.name, f"{w.name}/.nfs000001"],
        )
    elif case == "busy":
        assert result == (
            4,
            "failed",
            "failed",
            {
                "kind": "io_error",
                "message": (
                    f"cannot remove {w}: [Errno 16] Device or resource busy: "
                    f"'{w}'; retried for 2 s, and {w} was still present"
                ),
                "rank": 0,
                "capability": None,
            },
            2_000_000_000,
            [w.name],
        )
    else:
        assert result == (
            4,
            "failed",
            "failed",
            {
                "kind": "io_error",
                "message": f"cannot remove {w}: [Errno 5] Input/output error: '{w}'",
                "rank": 0,
                "capability": None,
            },
            0,
            [],
        )


def test_make_root_reports_only_the_call_that_created_it(tmp_path: Path) -> None:
    """The call that creates the root and its parent returns True, the next returns
    False, and a file at the root raises FileExistsError."""
    root = tmp_path / "a" / "b"
    assert make_root(str(root)) is True
    assert root.parent.is_dir() and root.is_dir()
    assert make_root(str(root)) is False
    root.rmdir()
    root.touch()
    with pytest.raises(FileExistsError):
        make_root(str(root))


def test_make_root_raises_when_its_mkdir_fails_after_creating_the_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller gets EIO even when mkdir created the root before reporting it."""
    root = tmp_path / "a" / "b"
    real_mkdir = os.mkdir

    def mkdir(path: str | Path, mode: int = 0o777) -> None:
        real_mkdir(path, mode)
        if Path(path) == root:
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    monkeypatch.setattr(os, "mkdir", mkdir)
    with pytest.raises(OSError) as caught:
        make_root(str(root))
    assert (caught.value.errno, root.is_dir()) == (errno.EIO, True)


@pytest.mark.parametrize(
    "code", [errno.EEXIST, errno.EACCES, errno.EROFS], ids=["eexist", "eacces", "erofs"]
)
def test_make_root_returns_false_when_mkdir_reports_an_existing_root(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing root stays in place and its caller gets False for each errno."""
    root = tmp_path / "a" / "b"
    root.mkdir(parents=True)
    real_mkdir = os.mkdir

    def mkdir(path: str | Path, mode: int = 0o777) -> None:
        if Path(path) == root:
            raise OSError(code, os.strerror(code), path)
        real_mkdir(path, mode)

    monkeypatch.setattr(os, "mkdir", mkdir)
    assert make_root(str(root)) is False
    assert root.is_dir()


def test_make_root_returns_false_when_another_caller_creates_the_root_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller gets False when another caller creates the root just before mkdir."""
    root = tmp_path / "a" / "b"
    real_mkdir = os.mkdir

    def mkdir(path: str | Path, mode: int = 0o777) -> None:
        if Path(path) == root:
            real_mkdir(root)
        real_mkdir(path, mode)

    monkeypatch.setattr(os, "mkdir", mkdir)
    assert make_root(str(root)) is False


def test_remove_roots_retries_enotempty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the first listing misses an entry, ENOTEMPTY makes removal list again."""
    root = tmp_path / "outside" / "r1"
    root.mkdir(parents=True)
    (root / "entry").touch()
    comm, clock = LocalComm(), FakeClock()
    barriers: list[bool] = []
    pauses: list[int] = []
    listings = 0
    real_scandir = os.scandir

    def sleep(ns: int) -> None:
        pauses.append(ns)
        clock.advance(ns)

    def scandir(path: Any = None) -> Any:
        nonlocal listings
        if path in (root, str(root)):
            assert barriers == [True]
            listings += 1
            if listings == 1:
                return iter(())
        return real_scandir(path)

    monkeypatch.setattr(comm, "barrier", lambda: barriers.append(root.exists()))
    monkeypatch.setattr(os, "scandir", scandir)
    ctx = RunContext(RankContext.resolve({}), comm, clock, sleep, tmp_path, "r1")

    remove_roots(ctx, [str(root)])

    assert (barriers, listings, pauses, os.listdir(tmp_path)) == (
        [True],
        2,
        [50_000_000],
        [],
    )


def test_remove_roots_removes_only_the_created_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the meeting, the rank removes the root it made and its empty parent.
    The other root keeps its file."""
    kept, created = (tmp_path / parent / "r1" for parent in ("kept", "created"))
    for root in (kept, created):
        root.mkdir(parents=True)
        (root / "entry").write_text(root.parent.name)
    comm, clock = LocalComm(), FakeClock()
    barriers: list[tuple[bool, bool]] = []
    monkeypatch.setattr(
        comm, "barrier", lambda: barriers.append((kept.exists(), created.exists()))
    )
    ctx = RunContext(
        RankContext.resolve({}), comm, clock, clock.advance, tmp_path, "r1"
    )

    remove_roots(ctx, [str(created)])

    assert (barriers, os.listdir(tmp_path), os.listdir(kept)) == (
        [(True, True)],
        ["kept"],
        ["entry"],
    )
    assert (kept / "entry").read_text() == "kept"


def test_remove_roots_keeps_the_root_after_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank lost at the barrier leaves the root in place and teardown returns."""
    root = tmp_path / "outside" / "r1"
    root.mkdir(parents=True)
    (root / "entry").write_text("kept")
    comm, clock = LocalComm(), FakeClock()
    barriers = 0

    def barrier() -> None:
        nonlocal barriers
        barriers += 1
        raise RankLost(1)

    monkeypatch.setattr(comm, "barrier", barrier)
    ctx = RunContext(
        RankContext.resolve({}), comm, clock, clock.advance, tmp_path, "r1"
    )

    remove_roots(ctx, [str(root)])

    assert (barriers, os.listdir(tmp_path), os.listdir(root)) == (
        1,
        ["outside"],
        ["entry"],
    )
    assert (root / "entry").read_text() == "kept"


@pytest.mark.parametrize("count", [False, True], ids=["fail", "count"])
def test_remove_roots_names_the_parent_it_cannot_remove(
    count: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Once the root is gone, a failed removal names its parent in the error or
    on stderr."""
    parent = tmp_path / "outside"
    root = parent / "r1"
    root.mkdir(parents=True)
    (root / "entry").touch()
    clock = FakeClock()
    ctx = RunContext(
        RankContext.resolve({}), LocalComm(), clock, clock.advance, tmp_path, "r1"
    )
    real_rmdir = os.rmdir

    def rmdir(path: str | Path, *, dir_fd: int | None = None) -> None:
        if Path(path) == parent:
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "rmdir", rmdir)
    if count:
        remove_roots(ctx, [str(root)], count=True)
        assert capfd.readouterr().err == (
            f"prism: rank 0 teardown left {parent}: "
            f"[Errno 5] Input/output error: '{parent}'\n"
        )
    else:
        with pytest.raises(IoError) as caught:
            remove_roots(ctx, [str(root)])
        assert caught.value.message == (
            f"cannot remove {parent}: [Errno 5] Input/output error: '{parent}'"
        )
    assert os.listdir(parent) == []


class PromisedCheckScenario(DeferredCloseScenario):
    """Verify records one append check with one violation in 10 events."""

    name: ClassVar[str] = "test.promised_check"
    promised: ClassVar[bool] = True

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        check = SemanticsCheck(
            property="append_atomic",
            promised=self.promised,
            checked=10,
            violations=1,
            example="chunk 3 fails its digest",
        )
        record_semantics(ctx, check)


class UnpromisedCheckScenario(PromisedCheckScenario):
    name: ClassVar[str] = "test.unpromised_check"
    promised: ClassVar[bool] = False


@pytest.mark.parametrize(
    ("scenario", "code", "status", "error"),
    [
        pytest.param(
            PromisedCheckScenario,
            4,
            "failed",
            {
                "kind": "verify_mismatch",
                "message": "append_atomic violated 1 of 10, first chunk 3 fails its digest",
                "rank": 0,
                "capability": None,
            },
            id="promised",
        ),
        pytest.param(UnpromisedCheckScenario, 0, "ok", None, id="unpromised"),
    ],
)
def test_semantics_in_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[PromisedCheckScenario],
    code: int,
    status: str,
    error: dict[str, Any] | None,
) -> None:
    got, record = run_alone(monkeypatch, tmp_path, scenario)
    assert (got, record["status"], record["error"]) == (code, status, error)
    assert [p["ops"] for p in record["phases"]] == [5]
    assert record["semantics"] == [
        {
            "property": "append_atomic",
            "promised": scenario.promised,
            "checked": 10,
            "violations": 1,
            "example": "chunk 3 fails its digest",
            "timed_out": 0,
            "faults": {},
            "calls": {},
            "misses": {},
        }
    ]


MOUNTSTATS = Path(__file__).parents[1] / "fixtures" / "mountstats"
NODE = Path(__file__).parents[1] / "fixtures" / "node" / "before"
NO_CLIENT = ClientReading(None, None)
CAPS = Capabilities(
    facts={"direct_io": CapabilityFact(supported=True)},
    mtime_granularity_ns=1,
    probe_ns=5,
)
NFS_CLIENT = [
    {
        "node": 0,
        "target": None,
        "op_class": "data",
        "rpc_ops": 20,
        "rpc_retrans": 2,
        "queue_mean_ns": 500000.0,
        "rtt_mean_ns": 1500000.0,
        "exe_mean_ns": 2000000.0,
        "calls": {
            "READ": {
                "ops": 20,
                "bytes_sent": 3168,
                "bytes_recv": 20974400,
                "rtt_sum_ns": 30000000,
                "execute_sum_ns": 40000000,
                "errors": 0,
            }
        },
        "llite": None,
        "llite_unreadable": None,
        "ldlm": None,
        "mdc_max_rpcs_in_flight": None,
        "per_call": None,
    },
    {
        "node": 0,
        "target": None,
        "op_class": "metadata",
        "rpc_ops": 4,
        "rpc_retrans": 0,
        "queue_mean_ns": 500000.0,
        "rtt_mean_ns": 2000000.0,
        "exe_mean_ns": 3000000.0,
        "calls": {
            "CREATE": {
                "ops": 4,
                "bytes_sent": 1088,
                "bytes_recv": 1440,
                "rtt_sum_ns": 8000000,
                "execute_sum_ns": 12000000,
                "errors": 0,
            }
        },
        "llite": None,
        "llite_unreadable": None,
        "ldlm": None,
        "mdc_max_rpcs_in_flight": None,
        "per_call": None,
    },
]
LOCAL_CLIENT = [
    {
        "node": 0,
        "target": None,
        "op_class": None,
        "rpc_ops": None,
        "rpc_retrans": None,
        "queue_mean_ns": None,
        "rtt_mean_ns": None,
        "exe_mean_ns": None,
        "calls": None,
        "llite": None,
        "llite_unreadable": None,
        "ldlm": None,
        "mdc_max_rpcs_in_flight": None,
        "per_call": None,
    }
]


@pytest.mark.parametrize(
    ("window", "client_idle", "idle_use", "client", "slept"),
    [
        pytest.param(["before", "before"], True, [], NFS_CLIENT, [10**9], id="idle"),
        pytest.param(
            ["before", "after"],
            False,
            [{"node": 0, "target": None, "op_counts": {"CREATE": 4, "READ": 20}}],
            NFS_CLIENT,
            [10**9],
            id="used",
        ),
        pytest.param(
            ["pnfs-before", "pnfs-returns"],
            True,
            [],
            NFS_CLIENT,
            [10**9],
            id="layout-returns",
        ),
        pytest.param(
            ["pnfs-returns", "pnfs-read"],
            False,
            [{"node": 0, "target": None, "op_counts": {"READ": 1}}],
            NFS_CLIENT,
            [10**9],
            id="one-read",
        ),
        pytest.param(
            ["pnfs-read", "pnfs-before"],
            None,
            [],
            NFS_CLIENT,
            [10**9],
            id="counts-fall",
        ),
        pytest.param([None], None, [], LOCAL_CLIENT, [], id="local"),
    ],
)
def test_client_counters_in_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    window: list[str | None],
    client_idle: bool | None,
    idle_use: list[dict[str, Any]],
    client: list[dict[str, Any]],
    slept: list[int],
) -> None:
    """The idle window reads the per-op counters twice, 1 s apart, unless the first
    reading shows no NFS mount, and the record names each op that rose. A window
    in which a count fell, here READ and SEQUENCE, leaves `client_idle` null,
    since the fall can hide an op that ran. The phase
    counters read the `before` and `after` snapshots, and each entry's
    `interval_ns` spans those two readings, which hold the whole phase."""
    unread_window = list(window)
    unread_phase = ["before", "after"] if window[0] else [None, None]

    def read_window(mount_point: str) -> dict[str, NfsOp] | None:
        name = unread_window.pop(0)
        if name is None:
            return None
        text = (MOUNTSTATS / f"{name}.txt").read_text()
        return parse_nfs_ops(text, "/mnt/with space")

    def read_phase(mount: MountEntry) -> ClientReading:
        name = unread_phase.pop(0)
        if name is None:
            return NO_CLIENT
        text = (MOUNTSTATS / f"{name}.txt").read_text()
        return ClientReading(parse_nfs_ops(text, "/mnt/with space"), None)

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", read_window)
    monkeypatch.setattr(prism_bench.runner, "read_client", read_phase)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    sleeps: list[int] = []
    out = tmp_path / "out"
    code = run_job(
        DeferredCloseScenario.name,
        str(tmp_path),
        {},
        out,
        environ={},
        sleep=sleeps.append,
    )

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["client_idle"], record["client_idle_use"]) == (
        0,
        client_idle,
        idle_use,
    )
    assert (sleeps, unread_window, unread_phase) == (slept, [], [])
    [phase] = record["phases"]
    spans = {c.pop("interval_ns") for c in phase["client"]}
    depths = [c.pop("rpc_depth_mean") for c in phase["client"]]
    assert phase["client"] == client
    [span] = spans
    assert span > phase["wall_ns"]
    # READ's 40 ms and CREATE's 12 ms of execute time over the readings' span.
    nfs_depths = [40_000_000 / span, 12_000_000 / span]
    assert depths == ([None] if window == [None] else nfs_depths)
    # The lease op RENEW rose by 5 calls, which only the mount state keeps.
    renew = {
        "ops": 5,
        "bytes_sent": 700,
        "bytes_recv": 440,
        "rtt_sum_ns": 6_000_000,
        "execute_sum_ns": 7_000_000,
        "errors": 0,
    }
    assert [m["state_calls"] for m in phase["mount_state"]] == (
        [None] if window == [None] else [{"RENEW": renew}]
    )
    # READ's 20 and CREATE's 4 RPCs over the 5 opens, without RENEW's 5.
    assert phase["wire_per_op"] == (None if window == [None] else 24 / 5)


NODE_RPCS = [(0, "data", 50), (0, "metadata", 5_600), (1, "data", 30)]


@pytest.mark.parametrize(
    ("rpcs", "ops", "wire"),
    [
        pytest.param([*NODE_RPCS, (1, "metadata", 4_320)], 2_000, 5.0, id="nfs"),
        pytest.param([(0, None, None)], 2_000, None, id="local"),
        pytest.param([*NODE_RPCS, (2, None, None)], 2_000, None, id="unread-node"),
        pytest.param(NODE_RPCS, 0, None, id="no-ops"),
    ],
)
def test_wire_per_op_known_answer(
    rpcs: list[tuple[int, OpClass | None, int | None]], ops: int, wire: float | None
) -> None:
    """Each node's data and metadata RPCs, summed over nodes, over the phase's
    ops, and None when an entry has no RPC count or the phase no op."""
    client = [ClientCounters(node=n, op_class=c, rpc_ops=r) for n, c, r in rpcs]
    assert prism_bench.runner._wire_per_op(client, ops) == wire


def test_lead_with_co_phases_has_no_wire_per_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The counters around a window hold the RPCs of the co-phase's reads too, which
    the lead's 2 writes leave out, so the lead records its 24 RPCs and no
    `wire_per_op`."""

    def read_phase(mount: MountEntry) -> ClientReading:
        text = (MOUNTSTATS / f"{unread.pop(0)}.txt").read_text()
        return ClientReading(parse_nfs_ops(text, "/mnt/with space"), None)

    unread = ["before", "after"]
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda path: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", read_phase)
    write, read = _co_phase_record(tmp_path, monkeypatch, {"files": 2}).phases

    rpcs = [c.rpc_ops for c in write.client or []]
    assert (rpcs, write.ops, write.wire_per_op, read.wire_per_op) == (
        [20, 4],
        2,
        None,
        None,
    )


def test_idle_window_does_not_stat_the_mount(monkeypatch: pytest.MonkeyPatch) -> None:
    """The idle window finds its mount's counters by mount point and never stats it,
    because a stat on an expired attribute cache sends a GETATTR that the window
    would count as use."""
    real_parse = prism_bench.storage.clientstats.parse_nfs_block
    unread = ["pnfs-returns", "pnfs-read"]
    mounts: list[str] = []

    def parse(text: str, mount_point: str) -> NfsBlock | None:
        mounts.append(mount_point)
        name = unread.pop(0)
        return real_parse((MOUNTSTATS / f"{name}.txt").read_text(), "/mnt/with space")

    def no_stat(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"stat in the idle window: {args}")

    sleeps: list[int] = []
    monkeypatch.setattr(prism_bench.storage.clientstats, "parse_nfs_block", parse)
    with monkeypatch.context() as window:
        for name in ("stat", "lstat"):
            window.setattr(os, name, no_stat)
        window.setattr(os.path, "realpath", no_stat)
        used = prism_bench.runner._idle_window("/mnt/nfs", sleeps.append)

    assert (used, mounts, sleeps) == ({"READ": 1}, ["/mnt/nfs", "/mnt/nfs"], [10**9])


def _run_ranks(
    tmp_path: Path,
    world_size: int,
    local_world_size: int,
    scenario: str = DeferredCloseScenario.name,
    job: JobSpec | None = None,
    params: dict[str, Any] | None = None,
    rank_kwargs: Callable[[int], dict[str, Any]] = lambda rank: {},
    code: int = 0,
    target: str | list[str] | None = None,
    rank_env: Callable[[int], dict[str, str]] = lambda rank: {},
    **run_kwargs: Any,
) -> dict[str, Any]:
    """Run `scenario` with `params`, or `job` when set, against `target`, default
    `tmp_path`, on `world_size` thread ranks named `rank<i>` over loopback sockets,
    with `local_world_size` ranks per node, passing `rank_kwargs(rank)` to each and
    adding `rank_env(rank)` to its environment, and return the record after every
    rank exits `code`."""
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        return run_job(
            scenario,
            str(tmp_path) if target is None else target,
            job.params if job else params or {},
            out,
            environ={
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": str(world_size),
                "PRISM_LOCAL_RANK": str(rank % local_world_size),
                "PRISM_LOCAL_WORLD_SIZE": str(local_world_size),
                "PRISM_RDZV": rdzv,
                **rank_env(rank),
            },
            job=job,
            **run_kwargs,
            **rank_kwargs(rank),
        )

    codes = run_thread_ranks(world_size, rank_main)
    assert codes == dict.fromkeys(range(world_size), code)
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    return record


def test_counters_read_after_every_node_prepares_and_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Cache preparation and ops send RPCs on an NFS mount, so rank 0 must take
    # neither reading while another node still prepares or runs ops.
    events: list[tuple[str, str]] = []

    def read(mount_point: str) -> None:
        if threading.current_thread().name == "rank0":
            events.append(("rank0", "read"))

    def read_client(mount: MountEntry) -> ClientReading:
        read(mount.mount_point)
        return NO_CLIENT

    def read_node(nfs_mounts: Sequence[str], now_ns: int) -> NodeReading:
        if threading.current_thread().name == "rank0":
            events.append(("rank0", "node"))
        return NodeReading(None, None, None, None, None, now_ns, "not read", "not read")

    def read_facts(node: int, paths: Sequence[str]) -> NodeFacts:
        if threading.current_thread().name == "rank0":
            events.append(("rank0", "facts"))
        return node_facts(node, paths)

    def slow_prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        if threading.current_thread().name == "rank1":
            time.sleep(0.2)
        events.append((threading.current_thread().name, "prepared"))
        info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
        return Prepared(info, [0] * len(paths))

    run_phase = DeferredCloseScenario.run_phase

    def slow_phase(
        self: DeferredCloseScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        if threading.current_thread().name == "rank1":
            time.sleep(0.2)
            events.append(("rank1", "phase done"))

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", read)
    monkeypatch.setattr(prism_bench.runner, "read_client", read_client)
    monkeypatch.setattr(prism_bench.runner, "read_node", read_node)
    monkeypatch.setattr(prism_bench.runner, "node_facts", read_facts)
    monkeypatch.setattr(DeferredCloseScenario, "run_phase", slow_phase)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    _run_ranks(tmp_path, 2, 1, prepare_cache=slow_prepare)

    # The facts come before the idle window, whose first read ends it at once
    # without per-op stats.
    assert events == [
        ("rank0", "facts"),
        ("rank0", "read"),
        ("rank0", "prepared"),
        ("rank1", "prepared"),
        ("rank0", "read"),
        ("rank0", "node"),
        ("rank1", "phase done"),
        ("rank0", "read"),
        ("rank0", "node"),
    ]


class NamedFilesScenario(DeferredCloseScenario):
    """Rank 0 writes `seed` in the workdir, and each rank names one file of its own,
    whose name is one character longer for each rank before it on its node, and one
    that every rank shares, in the target, each holding as many bytes as its name
    has characters."""

    name: ClassVar[str] = "test.named_files"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            (ctx.workdir / "seed").write_bytes(b"")
        own = "r" * (ctx.rank.local_rank + 1) + str(ctx.rank.rank)
        named = [ctx.target / "shared", ctx.target / own]
        for path in named:
            path.write_bytes(b"x" * len(path.name))
        ctx.cache_files("open", [str(p) for p in named])


class ColdNamedFilesScenario(NamedFilesScenario):
    """`NamedFilesScenario` with its phase run cold."""

    name: ClassVar[str] = "test.cold_named_files"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("open", SpanKind.MEASURED, CachePolicy.COLD, 5)]


# A loaded host wakes a sleep late by more than the default 100 us tolerance, and
# the cache preparation, not the sleep's accuracy, is under test.
_SLEEP_1US = {"sleep_ns": 1000, "ops": 10, "tolerance_ns": 10**9}
_SAME_NODES = NeighborSpec(
    ranks=2,
    scenario="selftest.sleep",
    params=_SLEEP_1US,
    placement="same_nodes",
    lead_s=1e-04,
    tail_s=1e-04,
)


def _sleep_job(
    target: Path, scenario: str, ranks: int, neighbor: NeighborSpec | None
) -> JobSpec | None:
    """A 1 ms `selftest.sleep`-params job of `scenario` on `ranks` ranks with
    `neighbor` beside it, or None without a neighbor."""
    if neighbor is None:
        return None
    return JobSpec(
        job_id="0123456789ab",
        scenario=scenario,
        params={**_SLEEP_1US, "duration_s": 1e-03},
        target=str(target),
        ranks=ranks,
        repeat_index=0,
        neighbor=neighbor,
    )


@pytest.mark.parametrize(
    ("world_size", "scenario", "neighbor", "calls"),
    [
        pytest.param(
            6,
            NamedFilesScenario.name,
            None,
            [
                ("rank0", "as-is", ["seed", "shared", "r0", "rr1", "rrr2"], []),
                ("rank3", "as-is", ["seed", "shared", "r3", "rr4", "rrr5"], []),
            ],
            id="lowest_rank_per_node",
        ),
        # Each rank of a node drops its share of the node's files, and the lowest
        # also the workdir's, then measures them all.
        pytest.param(
            6,
            ColdNamedFilesScenario.name,
            None,
            [
                ("rank0", "as-is", ["seed", "shared", "r0", "rr1", "rrr2"], []),
                ("rank0", "cold", ["seed", "shared", "r0"], ["seed", "shared", "r0"]),
                ("rank1", "cold", ["rr1"], ["rr1"]),
                ("rank2", "cold", ["rrr2"], ["rrr2"]),
                ("rank3", "as-is", ["seed", "shared", "r3", "rr4", "rrr5"], []),
                ("rank3", "cold", ["seed", "shared", "r3"], ["seed", "shared", "r3"]),
                ("rank4", "cold", ["rr4"], ["rr4"]),
                ("rank5", "cold", ["rrr5"], ["rrr5"]),
            ],
            id="cold_shares_per_node",
        ),
        # Local rank 0 of each node is a victim and local rank 1 a neighbor, with
        # its own workdir and phase, so each prepares for its role: the victim in
        # each of three passes, the neighbor in the contended pass alone.
        pytest.param(
            4,
            "selftest.sleep",
            _SAME_NODES,
            [("rank0", "as-is", [], [])] * 3
            + [("rank1", "as-is", [], [])]
            + [("rank2", "as-is", [], [])] * 3
            + [("rank3", "as-is", [], [])],
            id="lowest_rank_per_node_and_role",
        ),
    ],
)
def test_cache_prepared_per_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    scenario: str,
    neighbor: NeighborSpec | None,
    calls: list[tuple[str, str, list[str], list[str]]],
) -> None:
    got: list[tuple[str, str, list[str], list[str]]] = []
    synced: dict[str, list[str]] = {}

    def sync(
        paths: Sequence[str], cursor: Cursor | None, keep: object
    ) -> dict[str, Fault]:
        synced[threading.current_thread().name] = [Path(p).name for p in paths]
        return {}

    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        me, names = threading.current_thread().name, [Path(p).name for p in paths]
        got.append((me, policy.value, names, synced.pop(me, [])))
        info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
        return Prepared(info, [0] * len(paths))

    monkeypatch.setattr(prism_bench.runner, "sync_filesystems", sync)
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    for cls in (NamedFilesScenario, ColdNamedFilesScenario):
        monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    job = _sleep_job(tmp_path, scenario, world_size, neighbor)

    _run_ranks(
        tmp_path,
        world_size,
        world_size // 2,
        scenario,
        job,
        prepare_cache=prepare,
        rank_kwargs=ticking_timing,
    )

    assert sorted(got) == calls


@pytest.mark.parametrize(
    ("scenario", "sizes"),
    [
        pytest.param(NamedFilesScenario.name, [0, 6, 2, 3, 4], id="as-is"),
        pytest.param(ColdNamedFilesScenario.name, [4, 6, 2, 3, 4], id="cold"),
    ],
)
def test_measuring_rank_gets_the_sizes_its_node_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, sizes: list[int]
) -> None:
    """The measuring rank of each node measures its node's files with the sizes
    that the node's ranks read of their shares, in the files' order: from a stat
    under `as-is`, and from the preparation, which this fake gives as each name's
    length, under `cold`."""
    measured: list[tuple[str, list[str], list[int] | None]] = []

    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        given: Sequence[int] | None,
    ) -> Prepared:
        names = [Path(p).name for p in paths]
        if policy is CachePolicy.AS_IS:
            given = None if given is None else list(given)
            measured.append((threading.current_thread().name, names, given))
        info = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=0.0)
        return Prepared(info, [len(n) for n in names])

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    for cls in (NamedFilesScenario, ColdNamedFilesScenario):
        monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")

    _run_ranks(tmp_path, 6, 3, scenario, prepare_cache=prepare)

    assert sorted(measured) == [
        ("rank0", ["seed", "shared", "r0", "rr1", "rrr2"], sizes),
        ("rank3", ["seed", "shared", "r3", "rr4", "rrr5"], sizes),
    ]


@pytest.mark.parametrize(("ranks", "ops"), [(4, 20), (8, 40)])
def test_measuring_ranks_keep_their_sizes_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranks: int, ops: int
) -> None:
    """The size gather carries no sizes when only the measuring ranks read them."""
    sent: list[int] = []
    real = prism_bench.runner._node_sizes

    def node_sizes(
        comm: Comm,
        rank: RankContext,
        plan: prism_bench.runner._CachePlan,
        sizes: Sequence[int | None],
        unread: str | None,
        absent: dict[str, str],
    ) -> tuple[list[int | None], str | None, dict[str, str]] | None:
        gather = comm.gather

        def count(obj: list[Any]) -> list[list[Any]] | None:
            sent.append(len(obj[1]))
            return gather(obj)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(comm, "gather", count)
            return real(comm, rank, plan, sizes, unread, absent)

    monkeypatch.setattr(prism_bench.runner, "_node_sizes", node_sizes)
    monkeypatch.setattr(
        prism_bench.runner, "probe_mounts", lambda paths, _: [None] * len(paths)
    )
    record = _run_ranks(
        tmp_path,
        ranks,
        2,
        "metadata.stat",
        params={"files_per_rank": 5},
        rank_kwargs=ticking_timing,
    )

    assert (len(sent), sum(sent), record["phases"][0]["ops"]) == (ranks, 0, ops)


class ColdAfterAsIsScenario(DeferredCloseScenario):
    """Phase `publish` leaves the page cache as it is and phase `evaluate` runs
    cold, as `swarm.publish` does by default."""

    name: ClassVar[str] = "test.cold_after_as_is"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("publish", SpanKind.MEASURED, CachePolicy.AS_IS, 5),
            PhaseSpec("evaluate", SpanKind.MEASURED, CachePolicy.COLD, 5),
        ]


def _cache(
    policy: str,
    drop_method: str,
    pct: float,
    cold_after_ns: int | None = None,
    sample_files: int | None = None,
    first_pass_ns: int | None = None,
    spread: tuple[float, float] | None = None,
) -> dict[str, Any]:
    low, high = (pct, pct) if spread is None else spread
    return {
        "policy": policy,
        "drop_method": drop_method,
        "residency_before_pct": pct,
        "residency_unknown": None,
        "cold_after_ns": cold_after_ns,
        "sample_files": sample_files,
        "first_pass_ns": first_pass_ns,
        "residency_min_pct": low,
        "residency_max_pct": high,
        "missing": 0,
        "missing_first": None,
    }


_AS_IS = ("as-is", "none")
# Each role runs on both nodes, so its residency spans its two measuring ranks.
_VICTIM_CACHE = _cache(*_AS_IS, 0.25, spread=(0.25, 2.25))


class SecondNodeReadsScenario(DeferredCloseScenario):
    """Rank 0 writes one file outside the workdir for the second node's ranks."""

    name = "test.second_node_reads"
    workload = WorkloadInfo(op_unit="one file read", synchronized=False, param_scale={})
    policy = CachePolicy.AS_IS
    names_file = True

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, self.policy, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        path = ctx.target / "outside.bin"

        def write() -> None:
            if ctx.rank.rank == 0:
                path.write_bytes(b"x" * 65536)

        ctx.step(write)
        self.read_path = path if self.names_file and ctx.rank.node_rank == 1 else None
        if self.read_path is not None:
            ctx.cache_files("read", [str(self.read_path)])

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if self.read_path is not None:
            with rec.op(65536):
                self.read_path.read_bytes()


@pytest.mark.parametrize(
    ("policy", "names_file", "unknown", "expected"),
    [
        pytest.param(
            CachePolicy.WARM,
            True,
            False,
            _cache("warm", "none", 100.0, sample_files=1),
            id="warm",
        ),
        pytest.param(
            CachePolicy.AS_IS,
            True,
            False,
            _cache("as-is", "none", 100.0, sample_files=1),
            id="as-is",
        ),
        pytest.param(
            CachePolicy.COLD,
            True,
            False,
            _cache(
                "cold",
                "fadvise",
                0.0,
                cold_after_ns=6,
                sample_files=1,
                first_pass_ns=3,
            ),
            id="cold",
        ),
        pytest.param(
            CachePolicy.COLD,
            False,
            False,
            _cache(
                "cold",
                "fadvise",
                0.0,
                cold_after_ns=2,
                sample_files=0,
                first_pass_ns=1,
            ),
            id="no-named-files",
        ),
        pytest.param(
            CachePolicy.AS_IS,
            True,
            True,
            {
                **_cache("as-is", "none", 0.0),
                "residency_before_pct": None,
                "residency_unknown": "stat raised ESTALE",
                "residency_min_pct": None,
                "residency_max_pct": None,
            },
            id="first-node-unknown",
        ),
    ],
)
def test_cache_record_uses_the_first_node_that_measured_a_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    names_file: bool,
    unknown: bool,
    expected: dict[str, Any],
) -> None:
    """The cache block and spread skip nodes with 0 sampled files, unless all
    measured no file. An unknown measurement remains eligible. Cold timings use
    a distinct clock on each rank to identify which rank supplied them."""
    cls = SecondNodeReadsScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cls, "names_file", names_file)
    monkeypatch.setattr(
        prism_bench.runner, "probe_mounts", lambda paths, _: [None] * len(paths)
    )

    def timing(rank: int) -> dict[str, Any]:
        clock = TickingClock(step_ns=rank + 1)

        def measure(
            policy: CachePolicy, paths: Sequence[str], sizes: Sequence[int] | None
        ) -> Prepared:
            if unknown and rank == 0:
                info = CacheInfo(
                    policy="as-is",
                    drop_method="none",
                    residency_before_pct=None,
                    residency_unknown="stat raised ESTALE",
                )
                return Prepared(info, [])
            return prepare(
                policy,
                paths,
                sizes,
                clock=clock,
                sleep=lambda seconds: clock.advance(round(seconds * 10**9)),
            )

        return {"clock": clock, "sleep": clock.advance, "prepare_cache": measure}

    record = _run_ranks(tmp_path, 4, 2, cls.name, rank_kwargs=timing)

    assert record["phases"][0]["cache"] == expected


class NamedCacheTreesScenario(DeferredCloseScenario):
    """Read two 64 KiB files below each rank's named directory."""

    name = "test.named_cache_trees"
    workload = WorkloadInfo(op_unit="one file read", synchronized=False, param_scale={})
    policy = CachePolicy.AS_IS
    shape = "named"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, self.policy, 2)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        rank = ctx.rank.rank
        root = ctx.workdir / f"t{rank}"
        root.mkdir()
        nested = root / "sub"
        leaf = nested if self.shape in {"overlap", "repeated-link"} else root
        if leaf == nested:
            nested.mkdir()
        self.paths = [root / "f0", leaf / "f1"]
        for path in self.paths:
            path.write_bytes(b"x" * 65536)
        if rank == 0:
            (ctx.workdir / "unread").write_bytes(b"x" * 1048576)
        if self.shape == "mixed" and rank == 1:
            return
        missing = str(ctx.workdir / "missing")
        ctx.cache_trees("read", [missing])
        if self.shape == "missing" and rank == 0:
            return
        trees = [str(root)]
        if self.shape == "overlap":
            trees.append(str(nested))
            ctx.cache_files("read", [str(self.paths[0])])
        elif self.shape == "repeated-link":
            link = ctx.workdir / f"link{rank}"
            link.symlink_to(root, target_is_directory=True)
            (root / "inner-link").symlink_to(nested, target_is_directory=True)
            trees = [str(link), str(link)]
        ctx.cache_trees("read", trees)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        for path in self.paths:
            with rec.op(65536):
                path.read_bytes()


@pytest.fixture
def named_cache_trees(monkeypatch: pytest.MonkeyPatch) -> type[NamedCacheTreesScenario]:
    cls = NamedCacheTreesScenario
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(
        prism_bench.runner, "probe_mounts", lambda paths, _: [None] * len(paths)
    )
    return cls


@pytest.mark.parametrize(
    ("policy", "shape", "pct", "samples", "listed"),
    [
        pytest.param(
            CachePolicy.COLD, "named", 0.0, 4, [["t0", "t1"], ["t2", "t3"]], id="cold"
        ),
        pytest.param(
            CachePolicy.WARM, "named", 100.0, 4, [["t0", "t1"], ["t2", "t3"]], id="warm"
        ),
        pytest.param(
            CachePolicy.AS_IS,
            "overlap",
            100.0,
            4,
            [["t0", "t0/sub", "t1", "t1/sub"], ["t2", "t2/sub", "t3", "t3/sub"]],
            id="nested-and-named",
        ),
        pytest.param(
            CachePolicy.AS_IS,
            "repeated-link",
            100.0,
            2,
            [["link0", "link0/sub"], ["link1", "link1/sub"]],
            id="repeated-symlink-root",
        ),
        pytest.param(
            CachePolicy.AS_IS,
            "stale",
            100.0,
            4,
            [["t0", "t0", "t1"], ["t2", "t3"]],
            id="stale-root",
        ),
        pytest.param(
            CachePolicy.AS_IS,
            "mixed",
            100.0,
            9,
            [[".", "t0", "t1", "t2", "t3"], ["t2", "t3"]],
            id="tree-and-default",
        ),
    ],
)
def test_cache_trees_prepares_the_named_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    shape: str,
    pct: float,
    samples: int,
    listed: list[list[str]],
) -> None:
    """Each node walks its named roots, retries a stale root, and retains a
    rank's default workdir. Overlapping roots and named files count once. A
    repeated symlink root is listed once, and a symlink below it is skipped."""
    cls = named_cache_trees
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cls, "shape", shape)
    real_listing = prism_bench.runner._listing
    real_stats = prism_bench.runner._stat_sizes
    real_setup = cls.setup
    ranks_per_node = 1 if shape == "repeated-link" else 2
    dirs: list[list[str]] = [[], []]
    stats: list[list[str]] = [[], []]

    def node() -> int:
        return (
            int(threading.current_thread().name.removeprefix("rank")) // ranks_per_node
        )

    def listing(path: str) -> list[prism_bench.runner._Listed] | OSError:
        dirs[node()].append(relative(path))
        return real_listing(path)

    def relative(path: str) -> str:
        return str(Path(*Path(path).relative_to(tmp_path).parts[1:]))

    def stat_sizes(
        paths: Sequence[str],
    ) -> tuple[list[int | None], str | None, dict[str, str]]:
        stats[node()].extend(map(relative, paths))
        return real_stats(paths)

    def setup(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        real_setup(self, ctx, params)
        if ctx.rank.rank == 0:
            assert stale_lookups(monkeypatch, ctx.workdir / "t0") == {
                str(ctx.workdir / "t0")
            }

    if shape == "stale":
        monkeypatch.setattr(cls, "setup", setup)
    monkeypatch.setattr(prism_bench.runner, "pmap", lambda fn, xs: [fn(x) for x in xs])
    monkeypatch.setattr(prism_bench.runner, "_listing", listing)
    monkeypatch.setattr(prism_bench.runner, "_stat_sizes", stat_sizes)
    record = _run_ranks(
        tmp_path,
        2 * ranks_per_node,
        ranks_per_node,
        cls.name,
        prepare_cache=_prepare_on_fake_clock,
    )
    assert [Counter(paths) for paths in dirs] == [Counter(paths) for paths in listed]
    if shape == "overlap":
        assert [Counter(paths) for paths in stats] == [
            Counter(["t0/f0", "t1/f0", "t0/sub/f1", "t1/sub/f1"]),
            Counter(["t2/f0", "t3/f0", "t2/sub/f1", "t3/sub/f1"]),
        ]
    elif shape == "repeated-link":
        assert [Counter(paths) for paths in stats] == [
            Counter(["link0/f0", "link0/sub/f1"]),
            Counter(["link1/f0", "link1/sub/f1"]),
        ]
    info = record["phases"][0]["cache"]
    assert (info["residency_before_pct"], info["sample_files"]) == (pct, samples)
    assert (info["residency_min_pct"], info["residency_max_pct"]) == (pct, pct)


def _prepare_on_fake_clock(
    policy: CachePolicy,
    paths: Sequence[str],
    sizes: Sequence[int] | None,
) -> Prepared:
    clock = FakeClock()
    return prepare(
        policy,
        paths,
        sizes,
        clock=clock,
        sleep=lambda seconds: clock.advance(round(seconds * 10**9)),
    )


@pytest.mark.parametrize(("reread", "code"), [("t0/f0", 3), ("unread", 0)])
def test_cold_cache_trees_revalidates_only_the_named_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    reread: str,
    code: int,
) -> None:
    """One reread file in the measurement raises residency to 25.0, while
    rereading the unnamed file leaves it at 0.0. Uses the real page cache."""
    cls = named_cache_trees
    monkeypatch.setattr(cls, "policy", CachePolicy.COLD)

    def prepare_and_reread(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        got = _prepare_on_fake_clock(policy, paths, sizes)
        if policy is CachePolicy.COLD and threading.current_thread().name == "rank0":
            (Path(paths[0]).parent.parent / reread).read_bytes()
        return got

    record = _run_ranks(
        tmp_path,
        4,
        2,
        cls.name,
        code=code,
        prepare_cache=prepare_and_reread,
    )
    if code == 3:
        assert record["error"]["kind"] == "cache_not_cold"
        assert "residency_before_pct=25.0 " in record["error"]["message"]
    else:
        info = record["phases"][0]["cache"]
        assert (info["residency_before_pct"], info["sample_files"]) == (0.0, 4)


@pytest.mark.parametrize(
    ("policy", "pct"), [(CachePolicy.AS_IS, 100.0), (CachePolicy.COLD, 0.0)]
)
def test_cache_trees_records_a_missing_root_and_runs_the_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    pct: float,
) -> None:
    """A missing tree counts once while the phase runs under as-is and cold."""
    cls = named_cache_trees
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cls, "shape", "missing")
    record = _run_ranks(
        tmp_path,
        4,
        2,
        cls.name,
        code=0,
        prepare_cache=_prepare_on_fake_clock,
    )
    root = tmp_path / f"prism-{record['run_id']}" / "missing"
    fault = f"listdir of {root} raised ENOENT"
    phase = record["phases"][0]
    info = phase["cache"]
    assert record["error"] is None
    assert phase["ops"] == 8
    assert (info["residency_before_pct"], info["residency_unknown"]) == (pct, None)
    assert (info["sample_files"], info["missing"], info["missing_first"]) == (
        2,
        1,
        fault,
    )


@pytest.mark.parametrize(
    ("policy", "drop", "pct", "ns"),
    [
        (CachePolicy.AS_IS, "none", 100.0, None),
        (CachePolicy.COLD, "fadvise", 0.0, 0),
        (CachePolicy.WARM, "none", 100.0, None),
    ],
)
def test_missing_cache_root_leaves_other_trees_prepared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    drop: str,
    pct: float,
    ns: int | None,
) -> None:
    """A missing named tree counts once and the other named trees are prepared."""
    cls = named_cache_trees
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cls, "shape", "missing")
    record = _run_ranks(tmp_path, 4, 2, cls.name, prepare_cache=_prepare_on_fake_clock)
    root = tmp_path / f"prism-{record['run_id']}" / "missing"

    [phase] = record["phases"]
    assert phase["ops"] == 8
    assert phase["cache"] == {
        "policy": policy.value,
        "drop_method": drop,
        "residency_before_pct": pct,
        "residency_unknown": None,
        "cold_after_ns": ns,
        "sample_files": 2,
        "first_pass_ns": ns,
        "residency_min_pct": pct,
        "residency_max_pct": pct,
        "missing": 1,
        "missing_first": f"listdir of {root} raised ENOENT",
    }


@pytest.mark.parametrize(
    ("policy", "call", "pct", "sync"),
    [
        (CachePolicy.AS_IS, "stat", 100.0, "ok"),
        (CachePolicy.COLD, "open", 0.0, "ok"),
        (CachePolicy.WARM, "open", 100.0, "ok"),
        (CachePolicy.COLD, "open", 0.0, "fallback"),
        (CachePolicy.COLD, "stat", 0.0, "missing-parent"),
    ],
)
@pytest.mark.usefixtures("real_syncfs")
def test_missing_named_file_is_left_out_of_both_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    call: str,
    pct: float,
    sync: str,
) -> None:
    """The second rank's missing file reaches neither sample and its peer's
    existing file is prepared."""
    cls = named_cache_trees
    setup = cls.setup
    real_sync = cache._syncfs
    kept: list[str] = []

    def syncfs(fd: int, path: str, keep: Callable[[Fault], object]) -> Fault | None:
        if sync == "fallback" and threading.current_thread().name == "rank1":
            fault = Fault("syncfs", "EIO", path)
            keep(fault)
            kept.append(path)
            return fault
        return real_sync(fd, path, keep)

    def name_files(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        ctx.cache_trees("read", [])
        rank = ctx.rank.rank
        path = self.paths[0]
        if rank == 1:
            path = path.with_name("gone")
            if sync == "missing-parent":
                path /= "file"
        elif policy is CachePolicy.COLD:
            with path.open("rb") as f:
                os.fsync(f.fileno())
        ctx.cache_files("read", [str(path)])

    monkeypatch.setattr(cls, "setup", name_files)
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cache._libc, "syncfs", lambda fd: 0)
    monkeypatch.setattr(cache, "_syncfs", syncfs)
    calls = _logged_calls(monkeypatch)
    record = _run_ranks(tmp_path, 4, 2, cls.name, prepare_cache=_prepare_on_fake_clock)
    gone = tmp_path / f"prism-{record['run_id']}" / "t1" / "gone"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (phase["ops"], info["sample_files"], info["residency_before_pct"]) == (
        8,
        1,
        pct,
    )
    assert (info["residency_unknown"], info["missing"], info["missing_first"]) == (
        None,
        1,
        f"{call} of {gone} raised ENOENT",
    )
    assert {key: n for key, n in calls.items() if key[1] == str(gone)} == {
        (call, str(gone)): 1,
    }
    assert sum(n for key, n in calls.items() if key[1] == str(gone / "file")) == 0
    assert kept == ([str(tmp_path)] if sync == "fallback" else [])


@pytest.mark.parametrize("ranks", [1, 2], ids=["same-rank", "peer-rank"])
@pytest.mark.usefixtures("real_syncfs")
def test_missing_cache_tree_keeps_first_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    ranks: int,
) -> None:
    """The walk's listing fault stays in `missing_first` when the cold sync on the
    measuring rank or its peer also finds the directory missing."""
    cls = named_cache_trees
    setup = cls.setup

    def name_paths(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        gone = ctx.workdir / "gone0"
        lead = ctx.rank.rank == 0
        ctx.cache_trees("read", [str(gone)] if lead else [])
        path = gone / "a"
        if lead and ranks == 2:
            path = ctx.workdir / "anchor"
            path.touch()
        ctx.cache_files("read", [str(path)])

    monkeypatch.setattr(cls, "setup", name_paths)
    monkeypatch.setattr(cls, "policy", CachePolicy.COLD)
    monkeypatch.setattr(cache._libc, "syncfs", lambda fd: 0)
    record = _run_ranks(
        tmp_path, ranks, ranks, cls.name, prepare_cache=_prepare_on_fake_clock
    )
    gone = tmp_path / f"prism-{record['run_id']}" / "gone0"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (info["missing"], info["missing_first"]) == (
        1,
        f"listdir of {gone} raised ENOENT",
    )


@pytest.mark.parametrize(
    ("policy", "count", "fault"),
    [
        (CachePolicy.AS_IS, 2, "stat of {gone}/a raised ENOENT"),
        (CachePolicy.COLD, 1, "stat of {gone} raised ENOENT"),
        (CachePolicy.WARM, 2, "open of {gone}/a raised ENOENT"),
    ],
    ids=["as-is", "cold", "warm"],
)
@pytest.mark.usefixtures("real_syncfs")
def test_missing_named_files_count_by_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    count: int,
    fault: str,
) -> None:
    """Cold preparation counts an absent parent. As-is and warm count its files."""
    cls = named_cache_trees
    setup = cls.setup

    def name_paths(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        gone = ctx.workdir / "gone0"
        ctx.cache_trees("read", [])
        ctx.cache_files("read", [str(gone / "a"), str(gone / "b")])

    monkeypatch.setattr(cls, "setup", name_paths)
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(cache._libc, "syncfs", lambda fd: 0)
    record = _run_ranks(tmp_path, 1, 1, cls.name, prepare_cache=_prepare_on_fake_clock)
    gone = tmp_path / f"prism-{record['run_id']}" / "gone0"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (info["missing"], info["missing_first"]) == (count, fault.format(gone=gone))


@pytest.mark.parametrize("policy", [CachePolicy.AS_IS, CachePolicy.COLD])
def test_walk_counts_an_entry_that_disappeared(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
) -> None:
    """The walk skips a subdirectory that disappeared and counts it once, with its
    listdir fault."""
    cls = named_cache_trees
    setup, listing = cls.setup, prism_bench.runner._listing
    listed: list[str] = []

    def name_tree(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        if ctx.rank.rank == 0:
            (self.paths[0].parent / "gone").mkdir()

    def list_tree(path: str) -> list[prism_bench.runner._Listed] | OSError:
        listed.append(path)
        if path.endswith("/t0/gone"):
            return FileNotFoundError(errno.ENOENT, "planted", path)
        return listing(path)

    monkeypatch.setattr(cls, "setup", name_tree)
    monkeypatch.setattr(cls, "policy", policy)
    monkeypatch.setattr(prism_bench.runner, "_listing", list_tree)
    record = _run_ranks(tmp_path, 4, 2, cls.name, prepare_cache=_prepare_on_fake_clock)
    gone = tmp_path / f"prism-{record['run_id']}" / "t0" / "gone"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (phase["ops"], info["sample_files"], info["residency_unknown"]) == (
        8,
        4,
        None,
    )
    assert (info["missing"], info["missing_first"], listed.count(str(gone))) == (
        1,
        f"listdir of {gone} raised ENOENT",
        1,
    )


def test_missing_walk_path_is_left_out_of_measurement_after_recreation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
) -> None:
    """The walk's missing path stays out of the sample when a peer stats its replacement."""
    cls = named_cache_trees
    setup = cls.setup
    real_scandir, real_stat = os.scandir, os.stat
    recreated = threading.Event()
    gone: Path | None = None

    def name_paths(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        nonlocal gone
        setup(self, ctx, params)
        tree = ctx.workdir / "t0"
        path = tree / "gone"
        if ctx.rank.rank == 0:
            path.mkdir()
            gone = path
            ctx.cache_trees("read", [str(tree)])
        else:
            self.paths[0] = path
            ctx.cache_trees("read", [])
        ctx.cache_files("read", [str(self.paths[0])])

    def scandir(path: Any = os.curdir) -> Any:
        if gone is not None and path == str(gone):
            gone.rmdir()
            try:
                return real_scandir(path)
            finally:
                gone.write_bytes(b"x" * 65536)
                recreated.set()
        return real_scandir(path)

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if gone is not None and path == str(gone):
            assert recreated.wait(2)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(cls, "setup", name_paths)
    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "stat", stat)
    record = _run_ranks(tmp_path, 2, 2, cls.name, prepare_cache=_prepare_on_fake_clock)
    [phase] = record["phases"]
    info = phase["cache"]
    assert (info["missing"], info["missing_first"], info["sample_files"]) == (
        1,
        f"listdir of {gone} raised ENOENT",
        2,
    )


def test_node_with_only_a_missing_tree_counts_outside_the_residency_spread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
) -> None:
    """The node that measured no file still supplies its missing path and witness."""
    cls = named_cache_trees
    setup = cls.setup

    def name_trees(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        if ctx.rank.rank < 2:
            ctx.cache_trees("read", [str(ctx.workdir / "gone")])

    monkeypatch.setattr(cls, "setup", name_trees)
    record = _run_ranks(tmp_path, 4, 2, cls.name)
    gone = tmp_path / f"prism-{record['run_id']}" / "gone"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (phase["ops"], info["sample_files"], info["residency_before_pct"]) == (
        8,
        4,
        100.0,
    )
    assert (info["residency_min_pct"], info["residency_max_pct"]) == (100.0, 100.0)
    assert (info["residency_unknown"], info["missing"], info["missing_first"]) == (
        None,
        1,
        f"listdir of {gone} raised ENOENT",
    )


@pytest.mark.parametrize(
    ("walk_first", "count", "first"),
    [(True, 5, "listdir of {root}/gone-tree"), (False, 4, "stat of {root}/gone-file0")],
)
def test_missing_cache_paths_keep_walk_and_rank_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    walk_first: bool,
    count: int,
    first: str,
) -> None:
    """The count includes both nodes, and the first node's walk precedes its shares."""
    cls = named_cache_trees
    setup = cls.setup

    def name_paths(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        rank = ctx.rank.rank
        if rank in (0, 1, 2):
            ctx.cache_files("read", [str(ctx.workdir / f"gone-file{rank % 2}")])
        if rank == 2 or (rank == 1 and walk_first):
            gone = ctx.workdir / ("a-gone-tree" if rank == 2 else "gone-tree")
            ctx.cache_trees("read", [str(self.paths[0].parent), str(gone)])

    monkeypatch.setattr(cls, "setup", name_paths)
    record = _run_ranks(tmp_path, 4, 2, cls.name)
    root = tmp_path / f"prism-{record['run_id']}"
    [phase] = record["phases"]
    info = phase["cache"]
    assert (
        phase["ops"],
        info["sample_files"],
        info["missing"],
        info["missing_first"],
    ) == (
        8,
        4,
        count,
        first.format(root=root) + " raised ENOENT",
    )


@pytest.mark.parametrize(
    ("policy", "code"), [(CachePolicy.AS_IS, 0), (CachePolicy.COLD, 4)]
)
@pytest.mark.parametrize("fault_at", ["root", "measurement"])
def test_only_preparation_lookups_can_find_a_missing_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    named_cache_trees: type[NamedCacheTreesScenario],
    policy: CachePolicy,
    code: int,
    fault_at: str,
) -> None:
    """ENOTDIR at a root and ENOENT in part 1c still count as storage errors."""
    cls = named_cache_trees
    monkeypatch.setattr(cls, "policy", policy)
    listing, resident = prism_bench.runner._listing, cache._resident_bytes

    def list_tree(path: str) -> list[prism_bench.runner._Listed] | OSError:
        if fault_at == "root" and path.endswith("/t0"):
            return NotADirectoryError(errno.ENOTDIR, "planted", path)
        return listing(path)

    def measure(
        phase_policy: CachePolicy, paths: Sequence[str], sizes: Sequence[int] | None
    ) -> Prepared:
        def count(path: str) -> tuple[int, int] | Fault:
            return (
                Fault("stat", "ENOENT", path)
                if path.endswith("/t0/f0")
                else resident(path)
            )

        if fault_at == "measurement" and phase_policy is CachePolicy.AS_IS:
            monkeypatch.setattr(cache, "_resident_bytes", count)
        return _prepare_on_fake_clock(phase_policy, paths, sizes)

    monkeypatch.setattr(prism_bench.runner, "_listing", list_tree)
    record = _run_ranks(tmp_path, 4, 2, cls.name, code=code, prepare_cache=measure)
    root = tmp_path / f"prism-{record['run_id']}" / "t0"
    fault = (
        f"listdir of {root} raised ENOTDIR"
        if fault_at == "root"
        else f"stat of {root}/f0 raised ENOENT"
    )
    if code == 4:
        assert record["error"] == {
            "kind": "io_error",
            "message": f"cold preparation: {fault}",
            "rank": 0,
            "capability": None,
        }
        assert record["phases"] == []
    else:
        [phase] = record["phases"]
        info = phase["cache"]
        assert (
            phase["ops"],
            info["residency_before_pct"],
            info["residency_unknown"],
        ) == (
            8,
            None,
            fault,
        )
        assert (info["missing"], info["missing_first"]) == (0, None)


@pytest.mark.parametrize(
    ("shape", "code", "verdict", "failed"),
    [("missing", 1, "FAIL", 1), ("named", 0, "ok", 0)],
)
def test_smoke_rejects_a_run_that_named_a_missing_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    named_cache_trees: type[NamedCacheTreesScenario],
    shape: str,
    code: int,
    verdict: str,
    failed: int,
) -> None:
    """Smoke rejects a typo in a named tree even when all ranks ran successfully."""
    cls = named_cache_trees
    setup = cls.setup

    def name_tree(
        self: NamedCacheTreesScenario, ctx: RunContext, params: ParamsBase
    ) -> None:
        setup(self, ctx, params)
        if shape == "missing" and ctx.rank.rank == 0:
            ctx.cache_trees("read", [str(self.paths[0].parent.with_name("tO"))])

    monkeypatch.setattr(cls, "setup", name_tree)
    record = _run_ranks(tmp_path, 4, 2, cls.name)
    root = tmp_path / f"prism-{record['run_id']}" / "tO"
    lines = (
        [
            (
                "phase read: cache preparation found 1 named path missing, "
                f"first listdir of {root} raised ENOENT"
            )
        ]
        if shape == "missing"
        else []
    )
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({cls.name: {}}))
    expanded = json.dumps({"jobs": [{"job": cls.name, "path": "read.json"}]})
    monkeypatch.setattr(smoke, "launch_run", lambda *args: (record, 0, ""))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda argv, **kw: subprocess.CompletedProcess(argv, 0, expanded),
    )
    capsys.readouterr()

    argv = ["--target", str(tmp_path), "--out", str(tmp_path / "smoke")]
    assert smoke.main([*argv, "--params", str(rows)]) == code
    assert record["phases"][0]["cache"]["missing"] == failed
    assert smoke.missing_paths(record) == lines
    out = capsys.readouterr().out.splitlines()
    assert out[0].split()[:2] == ["test.named_cache_trees", verdict]
    assert out[1:] == [
        *[f"  {line}" for line in lines],
        f"smoke: {failed} of 1 runs failed, prism report exit 0",
    ]


@pytest.mark.parametrize(
    ("world_size", "scenario", "neighbor", "phases"),
    [
        pytest.param(
            2,
            ColdAfterAsIsScenario.name,
            None,
            [
                ("publish", None, _cache("as-is", "none", 0.25)),
                ("evaluate", None, _cache("cold", "fadvise", 0.25)),
            ],
            id="as_is_then_cold",
        ),
        # Rank 1 leads the neighbor's preparation, so its residency marks that phase.
        pytest.param(
            4,
            "selftest.sleep",
            _SAME_NODES,
            [
                ("sleep", "victim", _VICTIM_CACHE),
                ("sleep", "victim", _VICTIM_CACHE),
                ("sleep", "neighbor", _cache(*_AS_IS, 1.25, spread=(1.25, 3.25))),
                ("sleep", "victim", _VICTIM_CACHE),
            ],
            id="neighbor_lead",
        ),
    ],
)
def test_each_phase_records_its_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    scenario: str,
    neighbor: NeighborSpec | None,
    phases: list[tuple[str, str | None, dict[str, Any]]],
) -> None:
    # Each preparing rank reports its own rank number as the residency, plus 0.25
    # when it only measures, so a cold phase records the measurement after every
    # rank of its node prepared.
    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        rank = float(threading.current_thread().name[len("rank") :])
        info = CacheInfo(
            policy=policy.value,
            drop_method="fadvise" if policy is CachePolicy.COLD else "none",
            residency_before_pct=rank + 0.25 * (policy is CachePolicy.AS_IS),
        )
        return Prepared(info, [0] * len(paths))

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setitem(
        REGISTRY, ColdAfterAsIsScenario.name, f"{__name__}:ColdAfterAsIsScenario"
    )
    job = _sleep_job(tmp_path, scenario, world_size, neighbor)

    record = _run_ranks(
        tmp_path,
        world_size,
        2,
        scenario,
        job,
        prepare_cache=prepare,
        rank_kwargs=ticking_timing,
    )

    got = [(p["name"], p["role"], p["cache"]) for p in record["phases"]]
    assert (got, record["cache"], record["schema_version"]) == (
        phases,
        None,
        "prism.record/v2",
    )


@pytest.mark.parametrize(
    ("unknown", "spread"),
    [
        pytest.param(None, (0.25, 4.25), id="known"),
        pytest.param(2, (None, None), id="one_node_unknown"),
    ],
)
def test_as_is_phase_records_the_residency_of_every_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unknown: int | None,
    spread: tuple[float | None, float | None],
) -> None:
    """An `as-is` phase on 3 nodes keeps the first node's residency and the lowest
    and highest over the nodes, as when setup left its files warm on one node only,
    or no spread when one node could not measure its residency."""

    def prepare(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        rank = int(threading.current_thread().name[len("rank") :])
        info = CacheInfo(
            policy=policy.value,
            drop_method="none",
            residency_before_pct=None if rank == unknown else rank + 0.25,
            residency_unknown="stat raised ESTALE" if rank == unknown else None,
        )
        return Prepared(info, [0] * len(paths))

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    record = _run_ranks(
        tmp_path, 6, 2, prepare_cache=prepare, rank_kwargs=ticking_timing
    )

    cache = record["phases"][0]["cache"]
    got = (cache["residency_before_pct"], cache["sample_files"])
    assert (got, cache["residency_min_pct"], cache["residency_max_pct"]) == (
        (0.25, None),
        *spread,
    )


_FILE_64K = {"file_size": 65536, "block_size": 65536, "files_per_rank": 1}
# A stand-in for a node-wide drop such as vm.drop_caches: fadvise every file under
# argv[1], whichever role wrote it.
_DROP_EVERY_FILE = (
    "import os, pathlib, sys\n"
    "for p in pathlib.Path(sys.argv[1]).rglob('*'):\n"
    "    if p.is_file():\n"
    "        fd = os.open(p, os.O_RDONLY)\n"
    "        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)\n"
    "        os.close(fd)\n"
)


def _read_job(
    target: Path,
    victim: tuple[str, dict[str, Any]],
    neighbor_cache: str,
    ranks: int,
    cache_drop: list[str],
) -> JobSpec:
    """A `same_nodes` job of `victim`, a scenario and its params, beside a 64 KiB
    `data.read` neighbor on half of `ranks` with cache policy `neighbor_cache`."""
    return JobSpec(
        job_id="0123456789ab",
        scenario=victim[0],
        params={**victim[1], "duration_s": 1e-3},
        target=str(target),
        ranks=ranks,
        repeat_index=0,
        cache_drop=cache_drop,
        neighbor=NeighborSpec(
            ranks=ranks // 2,
            scenario="data.read",
            params={**_FILE_64K, "cache": neighbor_cache},
            placement="same_nodes",
            lead_s=1e-4,
            tail_s=1e-4,
        ),
    )


def _role_phase(record: dict[str, Any], role: str) -> dict[str, Any]:
    phase: dict[str, Any] = next(
        p for p in record["phases"] if (p["role"], p["pass"]) == (role, "contended")
    )
    return phase


def test_cold_victim_drops_before_the_neighbor_warms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cold victim's node-wide drop evicts nothing the warm neighbor on its node
    prepared, so the neighbor's residency just before its read is the recorded
    one. Real files, fadvise, and mincore."""
    target = tmp_path / "t"
    target.mkdir()
    warmed = threading.Event()
    colds: list[str] = []

    # Hold the victim's cold preparation of the contended pass until the neighbor
    # has warmed, the order that let the drop undo the warming.
    def ordered(policy: CachePolicy, paths: Sequence[str], *rest: Any) -> Prepared:
        if policy is CachePolicy.COLD:
            colds.append(threading.current_thread().name)
            if len(colds) == 2:
                assert warmed.wait(HANG_S)
        info = prepare(policy, paths, *rest, clock=FakeClock())
        if policy is CachePolicy.WARM:
            warmed.set()
        return info

    before_read: list[float | None] = []
    run_phase = DataRead.run_phase

    def observed(
        self: DataRead,
        phase: PhaseSpec,
        ctx: RunContext,
        params: DataReadParams,
        rec: Recorder,
    ) -> None:
        if threading.current_thread().name == "rank1":
            files = ctx.phase_files[phase.name]
            before_read.append(
                prepare(CachePolicy.AS_IS, files).cache.residency_before_pct
            )
        run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(DataRead, "run_phase", observed)
    hook = [sys.executable, "-I", "-c", _DROP_EVERY_FILE, str(target)]
    job = _read_job(
        target, ("data.read", {**_FILE_64K, "cache": "cold"}), "warm", 2, hook
    )

    record = _run_ranks(
        tmp_path, 2, 2, job.scenario, job, target=str(target), prepare_cache=ordered
    )

    assert (_role_phase(record, "victim")["cache"], colds) == (
        _cache("cold", "hook", 0.0, 0, 1, 0),
        ["rank0"] * 3,
    )
    assert (_role_phase(record, "neighbor")["cache"], before_read) == (
        _cache("warm", "none", 100.0, sample_files=1),
        [100.0],
    )


_COLD_100 = {
    "file_size": 4096,
    "block_size": 4096,
    "files_per_rank": 25,
    "cache": "cold",
    "duration_s": None,
}


def test_cold_drop_splits_the_node_files_across_its_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Four ranks on one node read 25 files each, cold. Each rank fadvises 25 of the
    node's 100 files, and the lowest measures all 100. Real files and fadvise."""
    advised: dict[str, int] = {}
    real_fadvise = os.posix_fadvise

    def fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        name = threading.current_thread().name
        advised[name] = advised.get(name, 0) + 1
        real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(os, "posix_fadvise", fadvise)

    record = _run_ranks(tmp_path, 4, 4, "data.read", params=_COLD_100)

    [phase] = record["phases"]
    got = {k: phase["cache"][k] for k in ("drop_method", "residency_before_pct")}
    assert (advised, got, phase["cache"]["sample_files"]) == (
        {"rank0": 25, "rank1": 25, "rank2": 25, "rank3": 25},
        {"drop_method": "fadvise", "residency_before_pct": 0.0},
        100,
    )


def test_read_after_the_drop_fails_the_cold_measurement(tmp_path: Path) -> None:
    """A test hook reads 10 of the node's 100 files after every rank dropped its
    share and before the lowest rank measures, so the phase fails cold."""

    def rereads(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        if policy is CachePolicy.AS_IS:
            for path in paths[::10]:
                Path(path).read_bytes()
        return prepare(policy, paths, sizes)

    record = _run_ranks(
        tmp_path, 4, 4, "data.read", params=_COLD_100, prepare_cache=rereads, code=3
    )

    assert record["error"] == {
        "kind": "cache_not_cold",
        "message": "residency_before_pct=10.0 after every preparation on the node, "
        "above the cold limit of 1.0",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("policy", ["cold", "warm"])
def test_storage_error_in_the_node_measurement_fails_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """An open of a file that the lowest rank measures after every rank prepared
    its share raises EIO. That is a storage error, so the phase fails with
    `io_error` (exit 4), not with an unmet cache policy (exit 3)."""
    eio = prism_bench.storage.faults.Fault("open", "EIO", "/planted")

    def fails(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        if policy is CachePolicy.AS_IS:
            monkeypatch.setattr(cache, "_resident_bytes", lambda _: eio)
        return prepare(policy, paths, sizes)

    params = {**_COLD_100, "cache": policy}
    record = _run_ranks(
        tmp_path, 4, 4, "data.read", params=params, prepare_cache=fails, code=4
    )

    assert record["error"] == {
        "kind": "io_error",
        "message": f"{policy} preparation: open of /planted raised EIO",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("policy", ["cold", "warm"])
def test_storage_error_in_the_workdir_walk_fails_the_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """The listing of the workdir that the lowest rank adds to its share raises
    ESTALE, so the phase fails with `io_error` (exit 4), not with an unmet cache
    policy (exit 3)."""
    unread = "listdir of /planted raised ESTALE"
    monkeypatch.setattr(
        prism_bench.runner, "_regular_files", lambda _: ([], unread, {})
    )

    params = {**_COLD_100, "cache": policy}
    record = _run_ranks(tmp_path, 4, 4, "data.read", params=params, code=4)

    assert record["error"] == {
        "kind": "io_error",
        "message": f"{policy} preparation: {unread}",
        "rank": 0,
        "capability": None,
    }


@pytest.mark.parametrize("policy", ["cold", "warm"])
@pytest.mark.parametrize(
    ("stale", "errors"),
    [
        pytest.param(False, [None], id="visible"),
        pytest.param(True, [errno.ENOENT, None], id="stale"),
    ],
)
def test_data_read_retries_a_stale_workdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    stale: bool,
    errors: list[int | None],
) -> None:
    """A listing of the parent clears the default workdir's stale lookup
    before cold or warm preparation retries its listing."""
    real_setup = DataRead.setup
    real_listing = prism_bench.runner._listing
    attempts: list[int | None] = []

    def setup(self: DataRead, ctx: RunContext, params: DataReadParams) -> None:
        real_setup(self, ctx, params)
        if stale:
            stale_lookups(monkeypatch, ctx.workdir)

    def listing(path: str) -> list[prism_bench.runner._Listed] | OSError:
        result = real_listing(path)
        attempts.append(result.errno if isinstance(result, OSError) else None)
        return result

    monkeypatch.setattr(DataRead, "setup", setup)
    monkeypatch.setattr(prism_bench.runner, "_listing", listing)
    record = _run_ranks(
        tmp_path,
        1,
        1,
        "data.read",
        params={**_FILE_64K, "cache": policy, "duration_s": None},
        prepare_cache=_prepare_on_fake_clock,
    )
    [phase] = record["phases"]
    assert (record["status"], record["error"], phase["cache"]["sample_files"]) == (
        "ok",
        None,
        1,
    )
    assert attempts == errors


class TargetFilesScenario(DeferredCloseScenario):
    """Every rank names the same files `names` in the target, as every rank of
    `checkpoint.torch_load` names rank 0's checkpoint, and runs its phase under
    `policy`."""

    name: ClassVar[str] = "test.target_files"
    names: ClassVar[list[str]] = []
    policy: ClassVar[CachePolicy] = CachePolicy.WARM

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("open", SpanKind.MEASURED, self.policy, 5)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.cache_files("open", [str(ctx.target / n) for n in self.names])


@pytest.mark.parametrize(
    ("names", "policy", "residency", "shares"),
    [
        # Warming the lead's share alone would measure 0.0, under the warm floor.
        pytest.param(
            ["e0", "e1", "x"],
            "warm",
            100.0,
            {"rank0": ["e0", "e1"], "rank1": ["x"]},
            id="lead_share_empty_files",
        ),
        pytest.param(
            ["x", "e0"],
            "warm",
            100.0,
            {"rank0": ["x"], "rank1": ["e0"]},
            id="other_share_empty_files",
        ),
        pytest.param(
            ["x"], "warm", 100.0, {"rank0": ["x"], "rank1": []}, id="other_share_empty"
        ),
        pytest.param(
            ["x"], "cold", 0.0, {"rank0": ["x"], "rank1": []}, id="cold_share_empty"
        ),
    ],
)
def test_only_the_measuring_rank_holds_the_node_to_the_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: list[str],
    policy: str,
    residency: float,
    shares: dict[str, list[str]],
) -> None:
    """Two ranks of one node split the files they name, where `x` holds 64 KiB and
    each `e<i>` is empty. Each rank prepares its share, which may hold no page, and
    only the lowest rank's measurement of the node's files meets the limit. Real
    files, fadvise, and mincore."""
    for n in names:
        (tmp_path / n).write_bytes(b"x" * 65536 if n == "x" else b"")
    calls: dict[tuple[str, str], list[str]] = {}

    def logged(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        key = (threading.current_thread().name, policy.value)
        calls[key] = [Path(p).name for p in paths]
        return prepare(policy, paths, sizes)

    monkeypatch.setattr(TargetFilesScenario, "names", names)
    monkeypatch.setattr(TargetFilesScenario, "policy", CachePolicy(policy))
    monkeypatch.setitem(
        REGISTRY, TargetFilesScenario.name, f"{__name__}:TargetFilesScenario"
    )

    record = _run_ranks(tmp_path, 2, 2, TargetFilesScenario.name, prepare_cache=logged)

    [phase] = record["phases"]
    got = {k: phase["cache"][k] for k in ("residency_before_pct", "sample_files")}
    assert (got, calls) == (
        {"residency_before_pct": residency, "sample_files": len(names)},
        {
            **{(rank, policy): share for rank, share in shares.items()},
            ("rank0", "as-is"): names,
        },
    )


@pytest.mark.parametrize(
    ("planted", "code", "error"),
    [
        pytest.param(
            OSError(errno.EACCES, "Permission denied", "planted"),
            4,
            {
                "kind": "scenario_error",
                "message": "[Errno 13] Permission denied: 'planted'",
                "rank": 2,
                "capability": None,
            },
            id="os_error",
        ),
        pytest.param(
            CachePolicyUnmet(ErrorKind.CACHE_NOT_COLD, "planted"),
            3,
            {
                "kind": "cache_not_cold",
                "message": "planted",
                "rank": 2,
                "capability": None,
            },
            id="cache_policy_unmet",
        ),
    ],
)
def test_failed_share_keeps_its_rank_error(
    tmp_path: Path, planted: Exception, code: int, error: dict[str, Any]
) -> None:
    """Rank 2 of four on one node fails to drop its share, so the lowest rank skips
    the node's measurement and the record keeps rank 2's own error."""

    def fails_on_rank2(
        policy: CachePolicy,
        paths: Sequence[str],
        sizes: Sequence[int] | None,
    ) -> Prepared:
        if threading.current_thread().name == "rank2" and policy is CachePolicy.COLD:
            raise planted
        return prepare(policy, paths, sizes)

    record = _run_ranks(
        tmp_path,
        4,
        4,
        "data.read",
        params=_COLD_100,
        prepare_cache=fails_on_rank2,
        code=code,
    )

    assert record["error"] == error


@pytest.mark.parametrize(
    ("victim", "drops"),
    [
        # The neighbor runs cold on local rank 1 in the contended pass alone.
        pytest.param(("selftest.sleep", _SLEEP_1US), 2, id="cold_neighbor"),
        # Both roles run cold in the contended pass, and the victim in the others.
        pytest.param(("data.read", {**_FILE_64K, "cache": "cold"}), 6, id="both_cold"),
    ],
)
def test_drop_hook_runs_once_per_node_before_a_cold_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    victim: tuple[str, dict[str, Any]],
    drops: int,
) -> None:
    """On two nodes of two ranks each, the drop hook runs once per node for each
    phase that a rank of either role on it runs cold, and the cold neighbor phase
    records it."""
    marker = tmp_path / "drops"
    hook = [
        sys.executable,
        "-I",
        "-c",
        "import sys; open(sys.argv[1], 'a').write('x')",
        str(marker),
    ]
    job = _read_job(tmp_path, victim, "cold", 4, hook)

    record = _run_ranks(tmp_path, 4, 2, job.scenario, job, rank_kwargs=ticking_timing)

    assert (
        marker.read_text(),
        _role_phase(record, "neighbor")["cache"]["drop_method"],
    ) == ("x" * drops, "hook")


def test_drop_hook_runs_on_each_one_rank_node(tmp_path: Path) -> None:
    """On two nodes of one rank each, a cold phase runs the drop hook once per node
    and records it."""
    marker = tmp_path / "drops"
    hook = [
        sys.executable,
        "-I",
        "-c",
        "import sys; open(sys.argv[1], 'a').write('x')",
        str(marker),
    ]
    job = JobSpec(
        job_id="0123456789ab",
        scenario="data.read",
        params={**_FILE_64K, "cache": "cold", "duration_s": None},
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        cache_drop=hook,
    )

    record = _run_ranks(tmp_path, 2, 1, job.scenario, job)

    assert (
        marker.read_text(),
        [p["cache"]["drop_method"] for p in record["phases"]],
    ) == (
        "xx",
        ["hook"],
    )


def test_a_rank_of_another_job_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two ranks meet on one port with job files of two job ids and no launcher
    token, as under the plain env contract. Rank 0 refuses rank 1, so neither runs
    a job: rank 1 names the token mismatch, rank 0 misses rank 1 when its join
    ends, both raise `RankLost`, which the CLI turns into exit 4, and no record is
    written."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "1")
    jobs = [
        JobSpec(
            job_id=job_id,
            scenario="selftest.sleep",
            params={"ops": 1},
            target=str(tmp_path),
            ranks=2,
            repeat_index=0,
        )
        for job_id in ("0123456789ab", "ba9876543210")
    ]

    lost: dict[int, str] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        try:
            return run_job(
                "selftest.sleep",
                str(tmp_path),
                jobs[rank].params,
                tmp_path / "out",
                environ={
                    "PRISM_RANK": str(rank),
                    "PRISM_WORLD_SIZE": "2",
                    "PRISM_RDZV": rdzv,
                },
                job=jobs[rank],
            )
        except RankLost as err:
            lost[rank] = str(err)
            return err.kind.exit_code

    codes = run_thread_ranks(2, rank_main)
    assert (codes, lost, list(tmp_path.glob("out/*.json"))) == (
        {0: 4, 1: 4},
        {
            0: "lost rank 1",
            1: "rank 0 refused this rank for a job token mismatch: rank 0 runs "
            "another job on this port; set PRISM_RDZV or PRISM_PORT to a port no "
            "other job uses",
        },
        [],
    )


def test_unreadable_package_ends_all_ranks_before_a_record_or_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "1")
    monkeypatch.setattr(
        prism_bench.storage.capabilities, "probe_capabilities", lambda *_: CAPS
    )
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()

    def unreadable_source() -> str:
        raise IoError("cannot read /pkg/prism_bench/source.py: Permission denied")

    monkeypatch.setattr("prism_bench.record.source_digest", unreadable_source)
    raised: dict[int, tuple[type[PrismError], str, str]] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        try:
            return run_job(
                "selftest.sleep",
                str(target),
                {"ops": 1, "tolerance_ns": 1_000_000_000},
                out,
                environ={
                    "PRISM_RANK": str(rank),
                    "PRISM_WORLD_SIZE": "3",
                    "PRISM_RDZV": rdzv,
                },
            )
        except PrismError as err:
            raised[rank] = (type(err), err.kind.value, str(err))
            return err.kind.exit_code

    codes = run_thread_ranks(3, rank_main)
    assert (codes, raised) == (
        {0: 4, 1: 4, 2: 4},
        {
            0: (
                IoError,
                "io_error",
                "cannot read /pkg/prism_bench/source.py: Permission denied",
            ),
            1: (RankLost, "rank_lost", "lost rank 0"),
            2: (RankLost, "rank_lost", "lost rank 0"),
        },
    )
    assert list(out.glob("*.json")) == []
    assert list(target.iterdir()) == []
    lines = capsys.readouterr().err.splitlines()
    assert [line for line in lines if line.startswith("prism: rank")] == []


def test_client_has_one_entry_per_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    record = _run_ranks(tmp_path, 2, 1)

    assert [[c["node"], c["op_class"]] for c in record["phases"][0]["client"]] == [
        [0, None],
        [1, None],
    ]


@pytest.mark.parametrize(
    ("local_world_size", "nodes"),
    [pytest.param(1, [0, 1], id="two-nodes"), pytest.param(2, [0], id="one-node")],
)
def test_node_facts_and_counters_per_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_world_size: int,
    nodes: list[int],
) -> None:
    """Each node's local rank 0 reports its facts once and reads its node counters
    around each phase, and the record keeps one entry per node in node order."""
    reads: Counter[str] = Counter()
    times: dict[str, list[int]] = {}

    def read_node(nfs_mounts: Sequence[str], now_ns: int) -> NodeReading:
        name = threading.current_thread().name
        k = reads[name]
        reads[name] += 1
        times.setdefault(name, []).append(now_ns)
        delegs = {m: 5 * k for m in nfs_mounts}
        return NodeReading(
            (100 * k, 400 * k),
            {"eth0": (4096 * k, 0)},
            2**30,
            1000 * k,
            delegs,
            now_ns,
            "not read",
            "not read",
        )

    monkeypatch.setattr(prism_bench.runner, "read_node", read_node)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.storage.clientstats, "ROOT", NODE)
    monkeypatch.setattr(
        prism_bench.storage.clientstats,
        "mount_entry",
        lambda _, path: MountEntry(path, "nfs4", "10.1.0.7:/export", {"vers": "4.2"}),
    )
    monkeypatch.setattr(
        prism_bench.storage.capabilities, "probe_capabilities", lambda *_: CAPS
    )
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    record = _run_ranks(tmp_path, 2, local_world_size)

    assert reads == {f"rank{n * local_world_size}": 2 for n in nodes}
    intervals = [
        b - a for a, b in (times[f"rank{n * local_world_size}"] for n in nodes)
    ]
    assert all(i > 0 for i in intervals)
    assert record["phases"][0]["node_counters"] == [
        {
            "node": n,
            "cpu_busy_pct": 25.0,
            "net": {"eth0": {"rx_bytes": 4096, "tx_bytes": 0}},
            "mem_used_bytes": 1073741824,
            "cpu_some_us": 1000,
            "delegreturns": 5,
            "interval_ns": interval,
            "netns": None,
            "netns_host": None,
            "dentries_before": None,
            "dentries_after": None,
            "memory_cgroup": None,
            "unread": {"dentry_state": "not read", "memory_cgroup": "not read"},
        }
        for n, interval in zip(nodes, intervals, strict=True)
    ]
    assert record["node_facts"] == [
        {
            "node": n,
            "kernel": "6.16.1-example",
            "cpu_model": "Example CPU @ 2.00GHz",
            "cpus": 2,
            "mem_total_bytes": 33554432000,
            "nic_speeds_mbps": {"eth0": 100000, "eth1": None, "lo": None},
            "mounts": [
                {
                    "source": "10.1.0.7:/export",
                    "options": {"vers": "4.2"},
                    "effective_options": None,
                    "lustre_version": None,
                    "capabilities": CAPS.model_dump(),
                }
            ],
            "sources": {
                "kernel": "/proc/sys/kernel/osrelease",
                "cpus": "/proc/stat",
                "cpu_model": "/proc/cpuinfo",
            },
            "tools": [],
            "tool_path": None,
            "libc": None,
            "tools_digest": None,
            "modules": {},
        }
        for n in nodes
    ]


def test_node_facts_record_tools(tmp_path: Path) -> None:
    """The node facts identify each tool the job's params name."""
    code, record = workflow_runs.run(tmp_path, "workflow.python_import", {"events": 1})

    assert code == 0
    [facts] = record["node_facts"]
    assert [(t["name"], t["real"]) for t in facts["tools"]] == [
        ("python", os.path.realpath(sys.executable))
    ]
    vv = subprocess.check_output([sys.executable, "-VV"], text=True)
    assert facts["tools"][0]["version"] == vv.splitlines()[0]
    assert re.fullmatch("[0-9a-f]{16}", facts["tools_digest"])


def test_node_facts_name_every_target_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a job over [a, b], each node's facts hold the mount of a and then of b,
    including the target that node's ranks do not use."""
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    os.mkdir(a)
    os.mkdir(b)
    sources = {
        os.path.realpath(a): "10.1.0.7:/export",
        os.path.realpath(b): "10.1.0.8:/export",
    }
    monkeypatch.setattr(
        prism_bench.storage.clientstats,
        "mount_entry",
        lambda _, path: MountEntry(path, "nfs4", sources[path], {"vers": "4.2"}),
    )
    probed: list[tuple[str, str]] = []

    def probe(dir: str, *_: Any) -> Capabilities:
        probed.append((threading.current_thread().name, dir))
        return CAPS

    monkeypatch.setattr(prism_bench.storage.capabilities, "probe_capabilities", probe)
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10},
        target=[a, b],
        ranks=2,
        repeat_index=0,
    )

    record = _run_ranks(
        tmp_path, 2, 1, job.scenario, job, target=job.target, rank_kwargs=fake_timing
    )

    assert [f["mounts"] for f in record["node_facts"]] == [
        [
            {
                "source": f"10.1.0.{n}:/export",
                "options": {"vers": "4.2"},
                "effective_options": None,
                "lustre_version": None,
                "capabilities": CAPS.model_dump(),
            }
            for n in (7, 8)
        ]
    ] * 2
    assert sorted(probed) == [(r, p) for r in ("rank0", "rank1") for p in (a, b)]


def test_capabilities_after_every_idle_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each node's local rank 0 probes the capabilities after its node facts and
    after every rank's idle window, here the slow window of rank 3, a neighbor
    on its own mount on node 1, and the probes do not change `client_idle`."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    events: list[tuple[str, str]] = []

    def facts(node: int, paths: Sequence[str]) -> NodeFacts:
        events.append((threading.current_thread().name, "facts"))
        return node_facts(node, paths)

    def idle(mount_point: str, sleep: Callable[[int], None]) -> dict[str, int]:
        name = threading.current_thread().name
        if name == "rank3":
            time.sleep(0.3)
        events.append((name, "idle"))
        return {}

    def probe(paths: Sequence[str], clock: Clock) -> list[Capabilities | None]:
        events.append((threading.current_thread().name, "probe"))
        return [CAPS] * len(paths)

    monkeypatch.setattr(prism_bench.runner, "node_facts", facts)
    monkeypatch.setattr(prism_bench.runner, "_idle_window", idle)
    monkeypatch.setattr(prism_bench.runner, "probe_mounts", probe)
    monkeypatch.setattr(
        prism_bench.runner,
        "mount_entry",
        lambda _, path: MountEntry(path, "nfs4", "srv:/export", {}),
    )
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        target=str(a),
        ranks=4,
        repeat_index=0,
        neighbor=_SAME_NODES.model_copy(update={"target": str(b)}),
    )

    record = _run_ranks(
        tmp_path, 4, 2, job.scenario, job, target=str(a), rank_kwargs=fake_timing
    )

    node1 = [e for e in events if e[0] in ("rank2", "rank3")]
    probe_at = node1.index(("rank2", "probe"))
    assert sorted(node1[:probe_at]) == [
        ("rank2", "facts"),
        ("rank2", "idle"),
        ("rank3", "idle"),
    ]
    assert node1[probe_at:] == [("rank2", "probe")]
    assert record["client_idle"] is True
    assert [[m["capabilities"] for m in f["mounts"]] for f in record["node_facts"]] == [
        [CAPS.model_dump()] * 2
    ] * 2


def test_every_mount_on_a_node_is_watched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A neighbor on its own mount, on the victim's node, gets the idle window and
    the counter readings around the phases it runs, and its use in the window makes
    `client_idle` false. Each target directory stands for its own NFS mount. The
    node's counters cover both loads, so they sit on the victim's phase."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    reads: list[str] = []

    # Mount b counts 100 more READ and SEQUENCE ops at each reading, mount a none.
    def reads_of(mount_point: str) -> int:
        n = 100 * reads.count(mount_point) if mount_point == str(b) else 0
        reads.append(mount_point)
        return n

    def read_ops(mount_point: str) -> dict[str, NfsOp]:
        n = reads_of(mount_point)
        op = NfsOp(n, n, 0, 0, 0, 0, 0, 0)
        return {"READ": op, "SEQUENCE": op}

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", read_ops)
    monkeypatch.setattr(
        prism_bench.runner,
        "read_client",
        lambda mount: ClientReading(read_ops(mount.mount_point), None),
    )
    monkeypatch.setattr(
        prism_bench.runner,
        "mount_entry",
        lambda _, path: MountEntry(path, "nfs4", "srv:/export", {}),
    )
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        target=str(a),
        ranks=2,
        repeat_index=0,
        neighbor=_SAME_NODES.model_copy(update={"ranks": 1, "target": str(b)}),
    )

    record = _run_ranks(
        tmp_path, 2, 2, job.scenario, job, target=str(a), rank_kwargs=fake_timing
    )

    client = [
        (c["node"], c["target"], c["op_class"], c["rpc_ops"])
        for c in _role_phase(record, "victim")["client"]
    ]
    assert (record["client_idle"], sorted(set(reads))) == (False, [str(a), str(b)])
    assert record["client_idle_use"] == [
        {"node": 0, "target": 1, "op_counts": {"READ": 100}}
    ]
    assert client == [
        (0, 0, "data", 0),
        (0, 0, "metadata", 0),
        (0, 1, "data", 100),
        (0, 1, "metadata", 0),
    ]
    assert [
        [n["node"] for n in _role_phase(record, role)["node_counters"] or []]
        for role in ("victim", "neighbor")
    ] == [[0], []]
    assert [
        (m["node"], m["target"], m["state_calls"])
        for m in _role_phase(record, "victim")["mount_state"]
    ] == [
        (0, 0, {}),
        (
            0,
            1,
            {
                "SEQUENCE": {
                    "ops": 100,
                    "bytes_sent": 0,
                    "bytes_recv": 0,
                    "rtt_sum_ns": 0,
                    "execute_sum_ns": 0,
                    "errors": 0,
                }
            },
        ),
    ]
    assert _role_phase(record, "neighbor")["mount_state"] is None
    # The victim's mount sent no RPC, and the contended counters hold mount b's.
    assert [(p["role"], p["pass"], p["wire_per_op"]) for p in record["phases"]] == [
        ("victim", "quiet_pre", 0.0),
        ("victim", "contended", None),
        ("neighbor", "contended", None),
        ("victim", "quiet_post", 0.0),
    ]


@pytest.mark.parametrize(
    ("rises", "idle_use"),
    [
        pytest.param(
            {1: {"WRITE": 5}},
            [{"node": 1, "target": None, "op_counts": {"WRITE": 5}}],
            id="node-1",
        ),
        pytest.param(
            {0: {"READ": 3}, 1: {"WRITE": 5}},
            [
                {"node": 0, "target": None, "op_counts": {"READ": 3}},
                {"node": 1, "target": None, "op_counts": {"WRITE": 5}},
            ],
            id="both-in-node-order",
        ),
    ],
)
def test_idle_use_names_each_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rises: dict[int, dict[str, int]],
    idle_use: list[dict[str, Any]],
) -> None:
    """`client_idle_use` has one entry per node whose idle window saw use, naming
    that node, in node order."""
    readings: dict[int, int] = {}

    def read_ops(mount_point: str) -> dict[str, NfsOp]:
        node = int(threading.current_thread().name.removeprefix("rank"))
        scale = readings.get(node, 0)
        readings[node] = scale + 1
        return {
            op: NfsOp(n * scale, n * scale, 0, 0, 0, 0, 0, 0)
            for op, n in rises.get(node, {}).items()
        }

    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", read_ops)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    params = {"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4}

    record = _run_ranks(
        tmp_path, 2, 1, "selftest.sleep", params=params, rank_kwargs=fake_timing
    )

    assert (record["client_idle"], record["client_idle_use"]) == (False, idle_use)


@pytest.mark.parametrize(
    ("local_world_size", "hosts", "nodes", "node_hosts"),
    [
        # Slurm's node[9-10] makes node9 node 0, though node10 sorts first.
        (1, ["node9", "node10"], ["node10", "node9"], ["node9", "node10"]),
        (2, ["h", "h"], ["h"], ["h"]),
    ],
)
def test_node_hosts_follow_node_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_world_size: int,
    hosts: list[str],
    nodes: list[str],
    node_hosts: list[str],
) -> None:
    by_thread = {"rank0": hosts[0], "rank1": hosts[1]}
    fake = SimpleNamespace(
        gethostname=lambda: by_thread[threading.current_thread().name]
    )
    monkeypatch.setattr(prism_bench.runner, "socket", fake)
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    ranks = _run_ranks(tmp_path, 2, local_world_size)["ranks"]

    assert (ranks["nodes"], ranks["node_hosts"]) == (nodes, node_hosts)


@pytest.mark.parametrize(
    ("names", "node_names"),
    [
        ({0: "nid001", 1: "nid002"}, ["nid001", "nid002"]),
        ({0: "nid001"}, []),
        ({}, []),
    ],
    ids=["every node named", "one node unnamed", "local"],
)
def test_node_names_come_from_the_schedulers_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: dict[int, str],
    node_names: list[str],
) -> None:
    """Each node's `SLURMD_NODENAME` becomes its `ranks.node_names` entry beside
    the hostname, and a node whose environment gives none leaves the list
    empty, as a local run does."""
    fake = SimpleNamespace(
        gethostname=lambda: f"{threading.current_thread().name}.example.org"
    )
    monkeypatch.setattr(prism_bench.runner, "socket", fake)
    monkeypatch.setattr(prism_bench.runner, "read_mount_ops", lambda _: None)
    monkeypatch.setattr(prism_bench.runner, "read_client", lambda _: NO_CLIENT)
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )

    def env(rank: int) -> dict[str, str]:
        return {"SLURMD_NODENAME": names[rank]} if rank in names else {}

    ranks = _run_ranks(tmp_path, 2, 1, rank_env=env)["ranks"]

    assert (ranks["node_hosts"], ranks["node_names"]) == (
        ["rank0.example.org", "rank1.example.org"],
        node_names,
    )


def test_nested_op_exits_70(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, record = run_alone(monkeypatch, tmp_path, NestedOpScenario)
    assert (code, record["status"], record["error"]["kind"], record["phases"]) == (
        70,
        "failed",
        "internal",
        [],
    )
    err = capsys.readouterr().err
    assert "Traceback (most recent call last):" in err
    assert "NestedSpanError" in err


def test_missing_requirement_on_one_rank_fails_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only rank 1 lacks fio, so rank 0 can skip only through the gather.
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: (
            None if threading.current_thread().name == "rank1" else f"/usr/bin/{name}"
        ),
    )
    monkeypatch.setitem(REGISTRY, NeedsFioScenario.name, f"{__name__}:NeedsFioScenario")

    record = _run_ranks(tmp_path, 2, 2, NeedsFioScenario.name, code=3)

    assert (record["status"], record["error"], record["cache"]) == (
        "skipped",
        {
            "kind": "missing_dependency",
            "message": "requirement fio is not met on rank 1: install fio and put "
            "it on PATH on every node",
            "rank": 1,
            "capability": None,
        },
        None,
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


class SplitVerifyScenario(DeferredCloseScenario):
    """Rank `wrong_rank` finds wrong data in verify, and the other rank meets a
    storage error there."""

    name: ClassVar[str] = "test.split_verify"
    wrong_rank: ClassVar[int] = 0

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == self.wrong_rank:
            raise VerifyMismatch("f0 holds 0 bytes, expected 1")
        raise IoError("cannot read f0: [Errno 5] Input/output error")


@pytest.mark.parametrize(
    ("wrong_rank", "message"),
    [
        (
            0,
            (
                "f0 holds 0 bytes, expected 1; rank 1 also failed, io_error: "
                "cannot read f0: [Errno 5] Input/output error"
            ),
        ),
        (
            1,
            (
                "f0 holds 0 bytes, expected 1; rank 0 also failed, io_error: "
                "cannot read f0: [Errno 5] Input/output error"
            ),
        ),
    ],
    ids=["mismatch-on-lower-rank", "mismatch-on-higher-rank"],
)
def test_wrong_data_outranks_another_ranks_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong_rank: int, message: str
) -> None:
    """Wrong data on any rank is the run's error, and the message keeps the other
    rank's failure, lower or higher, that it outranks."""
    monkeypatch.setattr(SplitVerifyScenario, "wrong_rank", wrong_rank)
    monkeypatch.setitem(
        REGISTRY, SplitVerifyScenario.name, f"{__name__}:SplitVerifyScenario"
    )

    record = _run_ranks(tmp_path, 2, 2, SplitVerifyScenario.name, code=4)

    assert (record["status"], record["error"]) == (
        "failed",
        {
            "kind": "verify_mismatch",
            "message": message,
            "rank": wrong_rank,
            "capability": None,
        },
    )


class ManyFailuresScenario(DeferredCloseScenario):
    """Every rank fails verify: rank 1 and rank 5 with the same wrong data, the
    others each with an error of its own."""

    name: ClassVar[str] = "test.many_failures"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        rank = ctx.rank.rank
        if rank in (1, 5):
            raise VerifyMismatch("f1 holds 0 bytes, expected 1")
        if rank == 2:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "rank 2 stalled")
        raise IoError(f"cannot read f{rank}: [Errno 5] Input/output error")


def test_secondary_failures_follow_the_agreed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With six ranks failing in one step, rank 1's wrong data stays the run's
    error, and every rank ends with a message that adds the first three other
    ranks' failures in rank order and counts the fourth. Rank 5's failure, the
    same as rank 1's, adds nothing."""
    monkeypatch.setitem(
        REGISTRY, ManyFailuresScenario.name, f"{__name__}:ManyFailuresScenario"
    )
    ends: list[tuple[str, ErrorInfo]] = []
    agree = prism_bench.runner._agree

    def logged(
        ctx: RunContext, custody: Any, rank: int, mine: ErrorInfo | None, *args: Any
    ) -> ErrorInfo | None:
        agreed = agree(ctx, custody, rank, mine, *args)
        if agreed is not None:
            ends.append((threading.current_thread().name, agreed))
        return agreed

    monkeypatch.setattr(prism_bench.runner, "_agree", logged)

    record = _run_ranks(tmp_path, 6, 6, ManyFailuresScenario.name, code=4)

    message = (
        "f1 holds 0 bytes, expected 1; rank 0 also failed, io_error: cannot read "
        "f0: [Errno 5] Input/output error; rank 2 also failed, scenario_error: "
        "rank 2 stalled; rank 3 also failed, io_error: cannot read f3: [Errno 5] "
        "Input/output error; 1 more failed otherwise"
    )
    error = {
        "kind": "verify_mismatch",
        "message": message,
        "rank": 1,
        "capability": None,
    }
    assert (record["error"], sorted((r, e.model_dump()) for r, e in ends)) == (
        error,
        [(f"rank{r}", error) for r in range(6)],
    )


def test_a_gpu_probe_without_an_answer_fails_all_as_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `nvidia-smi -L` gives no answer within `GPU_PROBE_S`, here 0.3 s, every
    rank skips with `gpu` unknown on the lowest such rank, not as a node without
    a GPU."""
    fake = tmp_path / "bin" / "nvidia-smi"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:/usr/bin:/bin")
    monkeypatch.setattr(prism_bench.runner, "GPU_PROBE_S", 0.3)
    monkeypatch.setitem(REGISTRY, NeedsGpuScenario.name, f"{__name__}:NeedsGpuScenario")

    record = _run_ranks(tmp_path, 2, 2, NeedsGpuScenario.name, code=3)

    assert (record["status"], record["error"]) == (
        "skipped",
        {
            "kind": "missing_dependency",
            "message": "requirement gpu is unknown on rank 0: nvidia-smi -L gave no "
            "answer within 0.3 s",
            "rank": 0,
            "capability": None,
        },
    )


class LostRankScenario(DeferredCloseScenario):
    """Rank 2 drops its hub link mid-phase. No rank runs teardown or removes its
    workdir after that loss, so the files each rank's setup made stay there."""

    name: ClassVar[str] = "test.lost_rank"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        mine = ctx.workdir / f"r{ctx.rank.rank}"
        mine.mkdir()
        for i in range(100):
            (mine / f"f{i}").touch()

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 2:
            ctx.comm.close()
            raise RankGone

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank != 2:
            shutil.rmtree(ctx.workdir / f"r{ctx.rank.rank}")


class WritingSurvivorScenario(LostRankScenario):
    """Rank 1 is still creating files when rank 2 drops its link, so rank 0 keeps
    the workdir that rank 1 is writing in."""

    name: ClassVar[str] = "test.writing_survivor"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        end, i = time.monotonic() + 0.2, 0
        while ctx.rank.rank == 1 and time.monotonic() < end:
            (ctx.workdir / "r1" / f"w{i}").touch()
            i += 1


class TeardownDropScenario(LostRankScenario):
    """Rank 2 drops its hub link in teardown, after every rank finished the measured
    phase, so the survivors learn of the loss at the meeting after teardown."""

    name: ClassVar[str] = "test.teardown_drop"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        DeferredCloseScenario.run_phase(self, phase, ctx, params, rec)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            ctx.comm.close()
            raise RankGone
        super().teardown(ctx, params)


class LostNodeScenario(LostRankScenario):
    """Node 2 drops its hub link mid-phase, in a job of one rank per node whose
    scenario sees group ranks."""

    name: ClassVar[str] = "test.lost_node"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.node_rank == 2:
            ctx.comm.close()
            raise RankGone


class TeardownBarrierScenario(TeardownDropScenario):
    """Rank 2 drops its hub link in teardown while the survivors meet at a barrier
    there, as `swarm.publish` does, so they see the loss inside teardown."""

    name: ClassVar[str] = "test.teardown_barrier"

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        super().teardown(ctx, params)
        ctx.comm.barrier()


def run_losing_rank2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario: type[LostRankScenario],
    targets: list[str] | None = None,
    node_dirs: list[Path] | None = None,
    ended: threading.Event | None = None,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `scenario` on three thread ranks and return the survivors' exit codes and
    the one record. With `targets`, each rank is its own node, so rank 1 alone uses
    the second target. With `node_dirs`, each rank is its own node and its target
    expands to its own entry, as a node-local path does. `ended` is set once rank
    0's `run_job` has returned or raised."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    out = tmp_path / "out"
    environ = {"PRISM_WORLD_SIZE": "3"}
    target: str | list[str] = str(tmp_path) if targets is None else targets
    job = None
    if node_dirs is not None:
        environ |= {"PRISM_LOCAL_RANK": "0", "PRISM_LOCAL_WORLD_SIZE": "1"}
        target = "${PRISM_TEST_TARGET}"
    if targets is not None:
        monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", {scenario.name})
        environ |= {"PRISM_LOCAL_RANK": "0", "PRISM_LOCAL_WORLD_SIZE": "1"}
        job = JobSpec(
            job_id="0123456789ab",
            scenario=scenario.name,
            params={},
            target=targets,
            ranks=3,
            repeat_index=0,
        )

    def rank_main(rank: int, rdzv: str) -> int:
        mine = {} if node_dirs is None else {"PRISM_TEST_TARGET": str(node_dirs[rank])}
        env = {**environ, **mine, "PRISM_RANK": str(rank), "PRISM_RDZV": rdzv}
        try:
            return run_job(scenario.name, target, {}, out, environ=env, job=job)
        finally:
            if rank == 0 and ended is not None:
                ended.set()

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


def test_failed_phase_keeps_counters(tmp_path: Path) -> None:
    """Rank 1's first op of phase `sleep` raises after phase `warmup` passed, so
    `sleep` has no `phases` entry, and the record keeps what each node read around
    it in `failed_phase`."""
    record = _run_ranks(
        tmp_path,
        2,
        1,
        "selftest.sleep",
        params={"ops": 4, "warmup_ops": 2, "sleep_ns": 1000, "fail_rank": 1},
        code=4,
    )
    phases = [p["name"] for p in record["phases"]]
    assert (record["status"], record["error"]["kind"], phases) == (
        "failed",
        "scenario_error",
        ["warmup"],
    )
    failed = record["failed_phase"]
    assert failed["name"] == "sleep"
    assert [m["node"] for m in failed["mount_state"]] == [0, 1]
    assert [n["node"] for n in failed["node_counters"]] == [0, 1]
    for m in failed["mount_state"]:
        assert m["statfs_before"]["inodes_free"] >= 0
        assert m["statfs_after"]["inodes_free"] >= 0
    assert all(n["interval_ns"] > 0 for n in failed["node_counters"])


class BusyWitnessScenario(SleepScenario):
    """Unless `healthy`, rank 2 drops its hub link in verify, and rank 1 is still
    busy there until `waiting` is set, and then finds wrong data."""

    name: ClassVar[str] = "test.busy_witness"
    healthy: ClassVar[bool] = False
    waiting: ClassVar[threading.Event] = threading.Event()

    def setup(self, ctx: RunContext, params: SleepParams) -> None:
        super().setup(ctx, params)
        self._comm = ctx.comm

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        if self.healthy:
            return
        if ctx.rank.rank == 2:
            drop_rank(self._comm)
        if ctx.rank.rank == 1:
            assert self.waiting.wait(HANG_S), "rank 0 never released"
            raise VerifyMismatch("rank 1 read bad bytes in verify")


def _busy_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, healthy: bool
) -> tuple[dict[int, int], list[str], Path]:
    """Run `BusyWitnessScenario` on three thread ranks, with rank 0's release step
    setting `waiting` once it has kept the error kind of the record on disk, and
    return the exit codes, the kinds kept, and the record's path."""
    tmp_path.mkdir(exist_ok=True)
    monkeypatch.setitem(
        REGISTRY, BusyWitnessScenario.name, f"{__name__}:BusyWitnessScenario"
    )
    monkeypatch.setattr(BusyWitnessScenario, "healthy", healthy)
    monkeypatch.setattr(BusyWitnessScenario, "waiting", threading.Event())
    out = tmp_path / "out"
    seen: list[str] = []

    def release(self: BusyWitnessScenario, ctx: RunContext, params: Any) -> None:
        if ctx.rank.rank == 0:
            [path] = out.glob("*.json")
            error = json.loads(path.read_text())["error"]
            seen.append("ok" if error is None else error["kind"])
            self.waiting.set()

    monkeypatch.setattr(BusyWitnessScenario, "release", release, raising=False)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_WORLD_SIZE": "3", "PRISM_RANK": str(rank), "PRISM_RDZV": rdzv}
        return run_job(
            BusyWitnessScenario.name,
            str(tmp_path),
            {"ops": 2, "sleep_ns": 1000},
            out,
            environ=environ,
            **fake_timing(rank),
        )

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    return codes, seen, path


def test_a_busy_survivors_finding_reaches_the_record_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 finds wrong data only after rank 0 met rank 2's loss, wrote the
    failed record, and ran its release step. Rank 1's end doc carries the finding
    to rank 0's `Comm.finish`, so rank 0 writes the record again with rank 1's
    `verify_mismatch` and the loss after it."""
    codes, seen, path = _busy_witness(tmp_path, monkeypatch, healthy=False)
    record = json.loads(path.read_text())
    assert (codes, seen, record["error"], record["teardown"]) == (
        {0: 4, 1: 4},
        ["rank_lost"],
        {
            "kind": "verify_mismatch",
            "message": (
                "rank 1 read bad bytes in verify; rank 2 also failed, rank_lost: "
                "lost rank 2"
            ),
            "rank": 1,
            "capability": None,
        },
        "failed",
    )


def test_a_busy_survivors_finding_fails_the_plan_after_a_healthy_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record of the run whose busy survivor found wrong data after a loss,
    and a healthy retry of the job, leave the plan failed."""
    _, _, failed = _busy_witness(tmp_path / "a", monkeypatch, healthy=False)
    codes, seen, healthy = _busy_witness(tmp_path / "b", monkeypatch, healthy=True)
    assert (codes, seen) == ({0: 0, 1: 0, 2: 0}, ["ok"])
    judged = judge_attempts(
        tmp_path,
        BusyWitnessScenario.name,
        3,
        {"ops": 2, "sleep_ns": 1000},
        [failed, healthy],
        capsys,
    )
    assert (judged.code, judged.verdict) == (5, "fail")


class CompoundWitnessScenario(DeferredCloseScenario):
    """Rank `holder` witnesses wrong data in verify, and the run then fails again
    by `later`: rank 2 is lost at verify's own gather (`loss`), rank 2 calls a
    barrier while the others gather (`mismatch`), or rank 2 is lost and the
    holder's release then raises EIO (`loss-release`)."""

    name: ClassVar[str] = "test.compound_witness"
    holder: ClassVar[int] = 1
    later: ClassVar[str] = "loss"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == self.holder:
            ctx.witness(f"rank {self.holder} read bad bytes in verify")
        if ctx.rank.rank == 2 and self.later == "mismatch":
            ctx.comm.barrier()
            return
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        ctx.comm.gather(None)

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.later == "loss-release" and ctx.rank.rank == self.holder:
            raise OSError(errno.EIO, "close failed")


@pytest.mark.parametrize("later", ["loss", "mismatch", "loss-release"])
@pytest.mark.parametrize("holder", [0, 1])
def test_a_witnessed_defect_leads_a_later_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int, later: str
) -> None:
    """Rank 0 or rank 1 of three witnesses wrong data in verify, and then rank 2
    is lost at verify's gather, the ranks fall out of step there, or rank 2 is
    lost and the holder's release raises EIO. The record leads with the holder's
    `verify_mismatch`, followed under `loss-release` by the holder's failed
    release and then by the loss or the mismatch, which comes last, and every
    rank that reaches the end of the run exits 4."""
    name = CompoundWitnessScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:CompoundWitnessScenario")
    monkeypatch.setattr(CompoundWitnessScenario, "holder", holder)
    monkeypatch.setattr(CompoundWitnessScenario, "later", later)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "3", "PRISM_RDZV": rdzv}
        return run_job(name, str(tmp_path), {}, out, environ=environ)

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    error = json.loads(path.read_text())["error"]
    found = f"rank {holder} read bad bytes in verify"
    if later == "mismatch":
        seq = re.search(r"expected frame gather (\d+) and", error["message"])
        assert seq is not None, error
        after = (
            f"also failed, internal: rank 0 expected frame gather {seq[1]} and rank 2 "
            f"sent arrive {seq[1]}: the ranks called collectives in different orders"
        )
        ranks = {0: 4, 1: 4, 2: 4}
    else:
        after = "rank 2 also failed, rank_lost: lost rank 2"
        ranks = {0: 4, 1: 4}
    if later == "loss-release":
        torn = f"rank {holder} also failed, scenario_error: [Errno 5] close failed"
        after = f"{torn}; {after}"
    assert (codes, error) == (
        ranks,
        {
            "kind": "verify_mismatch",
            "message": f"{found}; {after}",
            "rank": holder,
            "capability": None,
        },
    )


class LateTeardownScenario(DeferredCloseScenario):
    """Rank 2 is lost, and a surviving rank's release step, teardown, or workdir
    removal fails with EIO, by `case`: rank 2 is lost in verify and the release
    step of rank 1 or of rank 0 raises (`release-1`, `release-0`), rank 2 is lost
    in its teardown and rank 1's teardown raises (`teardown-1`), or rank 2 is lost
    in its workdir removal and rank 1's removal raises (`removal-1`). `comms`
    keeps each rank's comm from its teardown, for the removal, which gets no
    `ctx`."""

    name: ClassVar[str] = "test.late_teardown"
    case: ClassVar[str] = "release-1"
    comms: ClassVar[dict[int, Comm]] = {}

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.case.startswith("release") and ctx.rank.rank == 2:
            drop_rank(ctx.comm)

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.case == f"release-{ctx.rank.rank}":
            raise OSError(errno.EIO, "release failed")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.comms[ctx.rank.rank] = ctx.comm
        if self.case == "teardown-1" and ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        if self.case == "teardown-1" and ctx.rank.rank == 1:
            raise OSError(errno.EIO, "teardown failed")


@pytest.mark.parametrize("case", ["release-1", "release-0", "teardown-1", "removal-1"])
def test_a_teardown_failure_after_a_loss_reaches_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Each rank of three is its own node and creates its own workdir. Rank 2 is
    lost, and a surviving rank's release step, teardown, or workdir removal fails
    with EIO, where no meeting of the ranks can carry the failure to rank 0. The
    record leads with that failure and the loss after it, as `errors.strongest`
    ranks a failure that ran over a lost rank."""
    name = LateTeardownScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:LateTeardownScenario")
    monkeypatch.setattr(LateTeardownScenario, "case", case)
    monkeypatch.setattr(LateTeardownScenario, "comms", {})
    nodes = [tmp_path / f"node{r}" for r in range(3)]
    for node in nodes:
        node.mkdir()
    remove = prism_bench.runner.remove_tree

    def removing(root: str | Path) -> None:
        if case == "removal-1" and Path(root).parent == nodes[1]:
            raise OSError(errno.EIO, "rmdir failed")
        if case == "removal-1" and Path(root).parent == nodes[2]:
            drop_rank(LateTeardownScenario.comms[2])
        remove(root)

    monkeypatch.setattr(prism_bench.runner, "remove_tree", removing)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "3",
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
            "PRISM_TEST_TARGET": str(nodes[rank]),
        }
        return run_job(name, "${PRISM_TEST_TARGET}", {}, out, environ=environ)

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    workdir = nodes[1] / f"prism-{record['run_id']}"
    failed = {
        "release-1": (1, "scenario_error", "[Errno 5] release failed"),
        "release-0": (0, "scenario_error", "[Errno 5] release failed"),
        "teardown-1": (1, "scenario_error", "[Errno 5] teardown failed"),
        "removal-1": (
            1,
            "io_error",
            f"cannot remove {workdir}: [Errno 5] rmdir failed",
        ),
    }
    rank, kind, words = failed[case]
    assert (codes, record["error"], record["teardown"]) == (
        {0: 4, 1: 4},
        {
            "kind": kind,
            "message": f"{words}; rank 2 also failed, rank_lost: lost rank 2",
            "rank": rank,
            "capability": None,
        },
        "failed",
    )


class AgreedThenTornScenario(DeferredCloseScenario):
    """Every rank's phase fails the same way, by `agreed`: it finds the target
    without reflink (`skip`) or raises EIO (`ran`). Rank `holder`'s release step
    then raises EIO, or instead the step that `wrong` names, `release` or
    `teardown`, raises wrong data there, and rank 2 is lost by `loss`: nowhere
    (`none`), in its teardown once rank 0 has started its own (`teardown`), or
    once the ranks agreed on the phase's failure (`phase`). `torn` is set when
    rank 0's teardown starts."""

    name: ClassVar[str] = "test.agreed_then_torn"
    agreed: ClassVar[str] = "skip"
    holder: ClassVar[int] = 1
    loss: ClassVar[str] = "none"
    wrong: ClassVar[str] = ""
    torn: ClassVar[threading.Event] = threading.Event()

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if self.agreed == "skip":
            raise RequirementMissing("reflink not supported", capability="reflink")
        raise OSError(errno.EIO, "phase failed")

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == self.holder and self.wrong != "teardown":
            if self.wrong == "release":
                raise VerifyMismatch("release read bad bytes")
            raise OSError(errno.EIO, "release failed")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            self.torn.set()
        if self.loss == "teardown" and ctx.rank.rank == 2:
            # Rank 0 gathers the failed phase's docs before its teardown, and a
            # link that closes while it still waits there loses rank 2 in that
            # gather, so rank 2 waits until rank 0 is past it.
            assert self.torn.wait(HANG_S), "rank 0 never started its teardown"
            drop_rank(ctx.comm)
        if ctx.rank.rank == self.holder and self.wrong == "teardown":
            raise VerifyMismatch("teardown read bad bytes")


def run_agreed_then_torn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agreed: str,
    loss: str,
    holder: int,
    wrong: str = "",
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `AgreedThenTornScenario` with these settings on three thread ranks and
    return the exit code of each rank that was not lost, and the one record."""
    name = AgreedThenTornScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:AgreedThenTornScenario")
    monkeypatch.setattr(AgreedThenTornScenario, "agreed", agreed)
    monkeypatch.setattr(AgreedThenTornScenario, "holder", holder)
    monkeypatch.setattr(AgreedThenTornScenario, "loss", loss)
    monkeypatch.setattr(AgreedThenTornScenario, "wrong", wrong)
    monkeypatch.setattr(AgreedThenTornScenario, "torn", threading.Event())
    gather_failed = prism_bench.runner._gather_failed

    def gathering(comm: Comm, *args: Any) -> None:
        if loss == "phase" and threading.current_thread().name == "rank2":
            drop_rank(comm)
        gather_failed(comm, *args)

    monkeypatch.setattr(prism_bench.runner, "_gather_failed", gathering)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "3", "PRISM_RDZV": rdzv}
        return run_job(name, str(tmp_path), {}, out, environ=environ)

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


@pytest.mark.parametrize(
    ("agreed", "loss", "holder"),
    [
        ("skip", "none", 1),
        ("skip", "teardown", 1),
        ("skip", "teardown", 0),
        ("skip", "phase", 0),
        ("ran", "teardown", 1),
    ],
)
def test_a_teardown_failure_follows_the_agreed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agreed: str,
    loss: str,
    holder: int,
) -> None:
    """The three ranks agree that the phase failed, for want of reflink or on EIO,
    and rank `holder`'s release step then raises EIO. Rank 2 is lost nowhere, in
    its teardown, so the meeting after teardown meets the loss, or just before
    the ranks gather the failed phase's docs, so rank 0 leaves the run alone and
    runs only its release step. The record keeps the agreed failure's kind, rank,
    and exit code, a skip included, and its teardown `failed`. The failed release
    follows the agreed failure as a note, whether the meeting after teardown
    carried it, rank 0 learned of it through `Comm.finish`, or it was rank 0's
    own, and the loss comes last."""
    codes, record = run_agreed_then_torn(tmp_path, monkeypatch, agreed, loss, holder)
    lost = "rank 2 also failed, rank_lost: lost rank 2"
    torn = f"rank {holder} also failed, scenario_error: [Errno 5] release failed"
    notes = {
        "none": f"; {torn}",
        "teardown": f"; {torn}; {lost}",
        "phase": f"; {torn}; {lost}",
    }
    code, kind, words, capability = {
        "skip": (3, "missing_dependency", "reflink not supported", "reflink"),
        "ran": (4, "scenario_error", "[Errno 5] phase failed", None),
    }[agreed]
    ranks = (0, 1, 2) if loss == "none" else (0, 1)
    assert (codes, record["status"], record["error"], record["teardown"]) == (
        dict.fromkeys(ranks, code),
        "skipped" if code == 3 else "failed",
        {
            "kind": kind,
            "message": f"{words}{notes[loss]}",
            "rank": 0,
            "capability": capability,
        },
        "failed",
    )


@pytest.mark.parametrize("step", ["release", "teardown"])
@pytest.mark.parametrize("loss", ["none", "teardown"])
def test_wrong_data_in_teardown_leads_the_agreed_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loss: str, step: str
) -> None:
    """The three ranks agree on a skip, for want of reflink, and rank 1's release
    step or `teardown`, as `step` says, then raises wrong data. Rank 2 is lost
    nowhere, so the meeting after teardown carries the wrong data, or in its
    teardown, so the loss keeps the wrong data from that meeting and
    `Comm.finish` carries it to rank 0. Either way the wrong data leads the
    record's error with exit 4, and the skip and the loss follow it as notes."""
    codes, record = run_agreed_then_torn(tmp_path, monkeypatch, "skip", loss, 1, step)
    notes = {"none": "", "teardown": "; rank 2 also failed, rank_lost: lost rank 2"}
    ranks = (0, 1, 2) if loss == "none" else (0, 1)
    assert (codes, record["status"], record["error"], record["teardown"]) == (
        dict.fromkeys(ranks, 4),
        "failed",
        {
            "kind": "verify_mismatch",
            "message": f"{step} read bad bytes; rank 0 also failed, "
            f"missing_dependency: reflink not supported{notes[loss]}",
            "rank": 1,
            "capability": None,
        },
        "failed",
    )


def test_lost_rank_ends_survivors_with_one_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run_losing_rank2(monkeypatch, tmp_path, LostRankScenario)
    assert (codes, record["status"], record["error"], record["phases"]) == (
        {0: 4, 1: 4},
        "failed",
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        [],
    )
    # Rank 0 met the loss at the barrier after the window, before its closing
    # counter readings, so the phase the loss ended has none.
    assert record["failed_phase"] == {
        "name": "open",
        "client": [],
        "node_counters": [],
        "mount_state": [],
    }
    # Rank 2 never tore down, so the record cannot say cleanup is done.
    assert record["teardown"] == "failed"
    workdir = f"prism-{record['run_id']}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", workdir]
    assert sorted(os.listdir(tmp_path / workdir)) == ["r0", "r1", "r2"]


class JudgedOwnFileScenario(LostRankScenario):
    """Rank 2 drops its hub link mid-phase after rank 1 passed to `defer_next` a
    judge of the file `r1/f0` that its setup made. The judge waits until rank 0's
    run has ended and then records the file as missing when it is gone, as the
    judge of an agent's workspace does."""

    name: ClassVar[str] = "test.judged_own_file"
    ended: ClassVar[threading.Event] = threading.Event()
    judged: ClassVar[list[bool]] = []
    """Whether each run of the judge found the file."""

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1:
            ctx.defer_next(partial(self._judge, ctx, phase.name))
        super().run_phase(phase, ctx, params, rec)

    def _judge(self, ctx: RunContext, stage: str) -> None:
        assert self.ended.wait(HANG_S), "rank 0 never ended its run"
        path = ctx.workdir / "r1" / "f0"
        self.judged.append(path.exists())
        ctx.check(stage).read(
            self.judged[-1], lambda there: None if there else f"{path} is missing"
        )


def test_a_survivors_deferred_judge_never_reads_a_file_rank0_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """After rank 2's loss, rank 1 runs alone the judge that its phase deferred,
    here only once rank 0's run has ended. Rank 0 leaves the workdir, as every
    survivor of a loss does, so the judge finds rank 1's own file and rank 1
    ends with the loss alone. Rank 1 reaches the end of the run only after that
    judge, so rank 0's wait there for rank 1 is cut to 0.15 s, the three
    quarters of a 0.2 s `finish_timeout_s` that rank 0 waits after a loss."""
    ended = threading.Event()
    judged: list[bool] = []
    monkeypatch.setattr(JudgedOwnFileScenario, "ended", ended)
    monkeypatch.setattr(JudgedOwnFileScenario, "judged", judged)
    monkeypatch.setattr(prism_bench.runner, "finish_timeout_s", lambda: 0.2)
    codes, record = run_losing_rank2(
        monkeypatch, tmp_path, JudgedOwnFileScenario, ended=ended
    )
    lines = sorted(
        line for line in capsys.readouterr().err.splitlines() if "error:" in line
    )
    kept = (tmp_path / f"prism-{record['run_id']}" / "r1" / "f0").exists()
    assert (codes, record["error"], lines, judged, kept) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        ["prism: error: lost rank 2", "prism: error: lost rank 2"],
        [True],
        True,
    )


class LostInRead:
    """Phases `fork` and `read` of one empty op each on two ranks. In `read` rank 0
    keeps the raw doc `{"rank": 0}` in a call it passes to `defer_next`, and rank 1
    leaves the run as a killed process does: as its op ends under `at` "window",
    so rank 0 meets the loss at the barrier after the window, before its closing
    counter readings and that call, or under `at` "agreement" in the call its
    phase passed to `defer_next`, so rank 0 meets it at the window's agreement,
    after them. Under `at` "gather" the test makes rank 1 leave as it starts to
    gather `read` once the window's agreement passed."""

    name: ClassVar[str] = "test.lost_in_read"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one empty op", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()
    at: ClassVar[str] = "window"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("fork", SpanKind.MEASURED, CachePolicy.AS_IS, 1),
            PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1),
        ]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if phase.name != "read":
            return
        if ctx.rank.rank == 0:
            ctx.defer_next(lambda: ctx.keep_raw("read", {"rank": 0}))
        elif self.at == "window":
            drop_rank(ctx.comm)
        elif self.at == "agreement":
            ctx.defer_next(lambda: drop_rank(ctx.comm))

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


@pytest.mark.parametrize(
    ("at", "nodes"),
    [
        pytest.param("window", [], id="window"),
        pytest.param("agreement", [0], id="agreement"),
        pytest.param("gather", [0], id="gather"),
    ],
)
def test_a_window_a_loss_ended_is_the_records_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str, nodes: list[int]
) -> None:
    """Rank 1, alone on node 1, is lost in phase `read`, or as rank 0 gathers it
    once its window passed, so the record keeps phase `fork` alone and names
    `read` as its `failed_phase`, with rank 0's own readings alone, none when
    rank 0 met the loss before its closing counter readings and node 0's when it
    met it after them, though rank 1 had read node 1's by then, and rank 0's raw
    doc of `read` as a side file."""
    monkeypatch.setitem(REGISTRY, LostInRead.name, f"{__name__}:LostInRead")
    monkeypatch.setattr(LostInRead, "at", at)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    if at == "gather":
        gather_phase = prism_bench.runner._gather_phase

        def leaving(comm: Any, phase: RankPhase | None, *rest: Any) -> Any:
            if comm._rank == 1 and phase is not None and phase.name == "read":
                drop_rank(comm)
            return gather_phase(comm, phase, *rest)

        monkeypatch.setattr(prism_bench.runner, "_gather_phase", leaving)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            LostInRead.name,
            str(tmp_path),
            {},
            out,
            environ=environ,
            prepare_cache=as_is,
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    failed = record.failed_phase
    raws = {
        f.path: json.loads((out / f.path).read_text())
        for f in record.side_files or []
        if f.kind == "raw"
    }
    assert failed is not None
    assert (
        codes,
        record.error and record.error.message,
        [p.name for p in record.phases],
        failed.name,
        [n.node for n in failed.node_counters],
        [m.node for m in failed.mount_state],
        raws,
    ) == (
        {0: 4},
        "lost rank 1",
        ["fork"],
        "read",
        nodes,
        nodes,
        {f"{record.run_id}-test/r0-read.json": {"rank": 0}},
    )


class CoPhaseCut:
    """A window of phase `write` and its co-phase `read`, one empty op each, on two
    ranks. Each rank keeps the raw doc `{"rank": <r>}` of both phases and of
    verify, and under `fails` rank 1 raises EIO at the end of the window, so the
    window fails. The test makes rank 1 leave as a killed process does as it
    starts a gather of the phase or stage that `cut` names, or under `leaves` at
    the end of the window."""

    name: ClassVar[str] = "test.co_phase_cut"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one empty op", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()
    fails: ClassVar[bool] = False
    leaves: ClassVar[bool] = False

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, 1),
            PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 0, window="write"),
        ]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        with ctx.co_recorders["read"].op(0):
            pass
        for name in ("write", "read"):
            ctx.keep_raw(name, {"rank": ctx.rank.rank})
        if self.leaves and ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        if self.fails and ctx.rank.rank == 1:
            raise OSError(errno.EIO, "planted", "x")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.keep_raw("verify", {"rank": ctx.rank.rank})

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


EIO_THEN_LOST = "[Errno 5] planted: 'x'; rank 1 also failed, rank_lost: lost rank 1"
"""The error of a record whose rank 1 raised EIO in the window and was then lost
as rank 0 gathered its raw docs."""

EVERY_RAW = ["r0-read", "r0-verify", "r0-write", "r1-read", "r1-verify", "r1-write"]
"""The raw side files of a `CoPhaseCut` record that holds every rank's docs."""


@pytest.mark.parametrize(
    ("cut", "fails", "codes", "error", "phases", "failed", "raws"),
    [
        pytest.param(
            "none",
            False,
            {0: 0, 1: 0},
            None,
            ["write", "read"],
            None,
            EVERY_RAW,
            id="none",
        ),
        pytest.param(
            "write",
            False,
            {0: 4},
            "lost rank 1",
            [],
            ("write", [0]),
            ["r0-read", "r0-write"],
            id="lead",
        ),
        pytest.param(
            "read",
            False,
            {0: 4},
            "lost rank 1",
            ["write"],
            None,
            ["r0-read", "r0-write", "r1-write"],
            id="co-phase",
        ),
        pytest.param(
            "verify",
            False,
            {0: 4},
            "lost rank 1",
            ["write", "read"],
            None,
            ["r0-read", "r0-verify", "r0-write", "r1-read", "r1-write"],
            id="verify",
        ),
        pytest.param(
            "after_verify",
            False,
            {0: 4},
            "lost rank 1",
            ["write", "read"],
            None,
            EVERY_RAW,
            id="after-verify",
        ),
        pytest.param(
            "write",
            True,
            {0: 4},
            EIO_THEN_LOST,
            [],
            ("write", [0]),
            ["r0-read", "r0-write"],
            id="failed-lead",
        ),
        pytest.param(
            "read",
            True,
            {0: 4},
            EIO_THEN_LOST,
            [],
            ("write", [0, 1]),
            ["r0-read", "r0-write", "r1-write"],
            id="failed-co-phase",
        ),
    ],
)
def test_a_gather_a_loss_cut_keeps_rank0s_share_of_each_phase_it_had_not_gathered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut: str,
    fails: bool,
    codes: dict[int, int],
    error: str | None,
    phases: list[str],
    failed: tuple[str, list[int]] | None,
    raws: list[str],
) -> None:
    """Rank 1, alone on node 1, is lost as rank 0 starts to gather the lead
    `write` of a window, its co-phase `read`, or the raw docs of verify, after the
    window passed, or after it failed, or in the after_verify step. Rank 0 keeps
    its raw doc of the phase whose gather the loss cut and of each later one,
    each once, and the ranks have gathered every verify doc before the
    after_verify step. The record names the window's lead as `failed_phase`,
    with rank 0's readings alone, when the loss cut the gather of the lead of a
    window that passed or of the lead's raw docs, and with every rank's when the
    ranks had gathered them. A lead that the ranks gathered keeps its `phases`
    entry, so a cut co-phase leaves `failed_phase` null. With no loss the run
    passes with every rank's docs."""
    monkeypatch.setitem(REGISTRY, CoPhaseCut.name, f"{__name__}:CoPhaseCut")
    monkeypatch.setattr(CoPhaseCut, "fails", fails)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    gather_phase = prism_bench.runner._gather_phase
    gather_raws = prism_bench.runner._gather_raws
    call_verified = prism_bench.runner._call_verified

    def phase_cut(comm: Any, phase: RankPhase | None, *rest: Any) -> Any:
        if comm._rank == 1 and phase is not None and phase.name == cut:
            drop_rank(comm)
        return gather_phase(comm, phase, *rest)

    def raws_cut(comm: Any, spec: PhaseSpec, *rest: Any) -> Any:
        if comm._rank == 1 and spec.name == cut:
            drop_rank(comm)
        return gather_raws(comm, spec, *rest)

    def verified_cut(ctx: RunContext) -> None:
        if ctx.rank.rank == 1 and cut == "after_verify":
            drop_rank(ctx.comm)
        call_verified(ctx)

    monkeypatch.setattr(prism_bench.runner, "_gather_phase", phase_cut)
    monkeypatch.setattr(prism_bench.runner, "_gather_raws", raws_cut)
    monkeypatch.setattr(prism_bench.runner, "_call_verified", verified_cut)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            CoPhaseCut.name,
            str(tmp_path),
            {},
            out,
            environ=environ,
            prepare_cache=as_is,
        )

    ends = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    kept = record.failed_phase
    assert (
        ends,
        record.error and record.error.message,
        [p.name for p in record.phases],
        kept and (kept.name, [m.node for m in kept.mount_state]),
        [
            Path(f.path).stem
            for f in sorted(record.side_files or [], key=lambda f: f.path)
            if f.kind == "raw"
        ],
    ) == (codes, error, phases, failed, raws)


def test_a_loss_in_a_window_keeps_rank0s_raw_doc_of_each_of_its_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1, alone on node 1, leaves the run at the end of the window of `write`
    and its co-phase `read`, so rank 0 meets the loss at the barrier after the
    window, before its closing counter readings. Rank 0 keeps its raw doc of
    both phases of the window, and the record names the lead `write` as its
    `failed_phase`, with no readings."""
    monkeypatch.setitem(REGISTRY, CoPhaseCut.name, f"{__name__}:CoPhaseCut")
    monkeypatch.setattr(CoPhaseCut, "leaves", True)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            CoPhaseCut.name,
            str(tmp_path),
            {},
            out,
            environ=environ,
            prepare_cache=as_is,
        )

    ends = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    kept = record.failed_phase
    assert (
        ends,
        record.error and record.error.message,
        [p.name for p in record.phases],
        kept and (kept.name, [m.node for m in kept.mount_state]),
        sorted(Path(f.path).stem for f in record.side_files or [] if f.kind == "raw"),
    ) == ({0: 4}, "lost rank 1", [], ("write", []), ["r0-read", "r0-write"])


def test_a_group_lead_keeps_its_workdir_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both group leads keep their targets' workdirs after a loss, rank 0 for
    target a and rank 1 for target b, where its setup's directory `r0` stays."""
    targets = [tmp_path / "a", tmp_path / "b"]
    for target in targets:
        target.mkdir()
    codes, record = run_losing_rank2(
        monkeypatch, tmp_path, LostNodeScenario, [str(t) for t in targets]
    )
    workdir = f"prism-{record['run_id']}"
    assert (codes, record["error"], [os.listdir(t) for t in targets]) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        [[workdir], [workdir]],
    )
    assert os.listdir(targets[1] / workdir) == ["r0"]

    root = Path(__file__).resolve().parents[2]
    starts = {
        "docs/launch-your-own.md": (
            "Start every rank of a job",
            "The ranks agree how the run ended once",
        ),
        "docs/remote.md": ("The launch preamble writes",),
        "docs/timing-protocol.md": ("A rank whose cache preparation",),
        "docs/design.md": ("Once the ranks share a run id",),
    }
    texts = {
        path: "\n".join(
            line
            for line in (root / path).read_text().splitlines()
            if line.startswith(s)
        )
        for path, s in starts.items()
    }
    texts["_Run"] = " ".join((prism_bench.runner._Run.__doc__ or "").split())
    expected = {
        "docs/launch-your-own.md": (
            "leaves the workdir it created, rank 0 included",
            "unless it met a lost rank before every rank agreed how the run ended",
            "or that a lost rank stops with no SIGTERM to rank 0 before its teardown stage ends",
        ),
        "docs/remote.md": ("a lost rank leaves rank 0's workdir too",),
        "docs/timing-protocol.md": (
            "which rank 0 removes only when SIGTERM stopped it",
            "unless it met a lost rank before the agreement",
            "unless its creator met a lost rank before the agreement",
        ),
        "docs/design.md": ("keeps the workdir it created, except rank 0 on SIGTERM",),
        "_Run": ("it created it and did not leave the run on its own",),
    }
    stale = (
        "Unless it is rank 0, it also leaves",
        "unless it is rank 0 it also leaves",
        "removes the workdir it created as far as it can",
        "is rank 0 or did not leave",
    )
    assert (
        [
            (path, p)
            for path, phrases in expected.items()
            for p in phrases
            if p not in texts[path]
        ],
        [(path, p) for path, text in texts.items() for p in stale if p in text],
    ) == ([], [])


def test_a_node_creator_keeps_its_workdir_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With node-local targets rank 0 and rank 1 each keep the workdir they
    created after a loss, as group leads do. Rank 1's setup directory `r1` stays."""
    nodes = [tmp_path / f"node{i}" for i in range(3)]
    for node in nodes:
        node.mkdir()
    codes, record = run_losing_rank2(
        monkeypatch, tmp_path, LostNodeScenario, node_dirs=nodes
    )
    workdir = f"prism-{record['run_id']}"
    assert (codes, record["error"], [os.listdir(n) for n in nodes[:2]]) == (
        {0: 4, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        [[workdir], [workdir]],
    )
    assert os.listdir(nodes[1] / workdir) == ["r1"]


@pytest.mark.parametrize(("leave", "code"), [("terminated", 143), ("link", 4)])
def test_a_group_lead_that_leaves_in_verify_keeps_its_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, leave: str, code: int
) -> None:
    """Under a target list rank 1 creates target b's workdir as the lead of b's
    group. Once it has sent its own verify result, it leaves the run at the
    broadcast that ends verify: SIGTERM stops it, or its link breaks on its side
    alone, so rank 0 still reads from it. Rank 3, the other rank of b's group,
    verifies only after rank 1's run ended, up to the wait of `Comm.finish` that
    ends only once rank 0 has written the record, and rank 1's socket closes only
    after rank 0's broadcast. Rank 1 keeps b's workdir, so rank 3's verify passes,
    the record names the loss, and the workdir stays."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    targets = [tmp_path / "a", tmp_path / "b"]
    for target in targets:
        target.mkdir()
    params = {"files_per_rank": 3, "duration_s": None}
    job = JobSpec(
        job_id="0123456789ab",
        scenario="metadata.create",
        params=params,
        target=[str(t) for t in targets],
        ranks=4,
        repeat_index=0,
    )
    verified = {0: threading.Event(), 1: threading.Event()}
    left, agreed = threading.Event(), threading.Event()

    def me() -> int:
        return int(threading.current_thread().name.removeprefix("rank"))

    real_verify = CreateScenario.verify

    def verify(self: CreateScenario, ctx: RunContext, p: Any) -> None:
        if me() == 3:
            assert left.wait(HANG_S), "rank 1 never ended its run"
        real_verify(self, ctx, p)
        if me() in verified:
            verified[me()].set()

    real_broadcast = TcpHubComm.broadcast

    def broadcast(self: TcpHubComm, obj: Any) -> Any:
        if me() == 1 and verified[1].is_set():
            verified[1].clear()
            if leave == "terminated":
                raise Terminated
            raise RankLost(0)
        got = real_broadcast(self, obj)
        if me() == 0 and verified[0].is_set():
            agreed.set()
        return got

    real_close = TcpHubComm.close

    def close(self: TcpHubComm) -> None:
        if me() != 1:
            real_close(self)
            return

        def late() -> None:
            agreed.wait(HANG_S)
            real_close(self)

        threading.Thread(target=late, daemon=True).start()

    real_finish = TcpHubComm.finish

    def finish(self: TcpHubComm, *args: Any) -> Any:
        if me() == 1:
            left.set()
        return real_finish(self, *args)

    monkeypatch.setattr(CreateScenario, "verify", verify)
    monkeypatch.setattr(TcpHubComm, "broadcast", broadcast)
    monkeypatch.setattr(TcpHubComm, "close", close)
    monkeypatch.setattr(TcpHubComm, "finish", finish)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "4",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        try:
            return run_job(
                job.scenario,
                job.target,
                params,
                tmp_path / "out",
                environ=environ,
                job=job,
            )
        finally:
            if rank == 1:
                left.set()

    codes = run_thread_ranks(4, rank_main)
    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (codes, record["error"], [os.listdir(t) for t in targets]) == (
        {0: 4, 1: code, 2: 4, 3: 4},
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        [[f"prism-{record['run_id']}"], [f"prism-{record['run_id']}"]],
    )


def test_lost_rank_record_outlives_a_writing_survivor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run_losing_rank2(monkeypatch, tmp_path, WritingSurvivorScenario)
    assert (codes, record["status"], record["error"], record["phases"]) == (
        {0: 4, 1: 4},
        "failed",
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        [],
    )


def test_rank_lost_in_teardown_still_writes_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run_losing_rank2(monkeypatch, tmp_path, TeardownDropScenario)
    assert (codes, record["status"], record["error"], record["teardown"]) == (
        {0: 4, 1: 4},
        "failed",
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        "failed",
    )
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [("open", 15)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


@pytest.mark.parametrize(
    "scenario",
    [TeardownBarrierScenario, TeardownDropScenario],
    ids=["in-teardown", "after-teardown"],
)
def test_rank0_writes_the_record_before_it_removes_the_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: type[LostRankScenario]
) -> None:
    # Rank 0 dies in the removal, as when a cap kills a long one, so the record
    # survives only if rank 0 wrote it first.
    def killed(root: str | Path) -> None:
        raise RankGone

    monkeypatch.setattr(prism_bench.runner, "remove_tree", killed)
    codes, record = run_losing_rank2(monkeypatch, tmp_path, scenario)
    assert (codes, record["status"], record["error"]) == (
        {1: 4},
        "failed",
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
    )


class ReleasingSleep(SleepScenario):
    """Keeps each rank's calls of `release` and `teardown` in `calls`. Under `leave`
    `killed` rank 2 ends its measured phase as a killed process does, under `link`
    as a rank whose hub link broke does, under `terminated` as SIGTERM does, and
    under `verify` rank 1's verify finds wrong data. With `deferred_term` rank 1
    passes to `defer_next` a call that raises `Terminated`, as SIGTERM does that
    lands in it."""

    name: ClassVar[str] = "test.releasing_sleep"
    calls: ClassVar[dict[int, list[str]]] = {}
    leave: ClassVar[str] = "verify"
    deferred_term: ClassVar[bool] = False

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1 and self.deferred_term:
            ctx.defer_next(_terminate)
        if ctx.rank.rank == 2 and self.leave == "killed":
            ctx.comm.close()
            raise RankGone
        if ctx.rank.rank == 2 and self.leave == "link":
            break_hub_link(ctx.comm)
        if ctx.rank.rank == 2 and self.leave == "terminated":
            raise Terminated
        super().run_phase(phase, ctx, params, rec)

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        if ctx.rank.rank == 1 and self.leave == "verify":
            raise VerifyMismatch("rank 1 read wrong data")
        super().verify(ctx, params)

    def release(self, ctx: RunContext, params: SleepParams) -> None:
        self.calls.setdefault(ctx.rank.rank, []).append("release")

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.calls.setdefault(ctx.rank.rank, []).append("teardown")


@pytest.mark.parametrize(
    ("leave", "codes", "calls"),
    [
        (
            "killed",
            {0: 4, 1: 4},
            {0: ["release"], 1: ["release"], 2: ["release"]},
        ),
        (
            "link",
            {0: 4, 1: 4, 2: 4},
            {0: ["release"], 1: ["release"], 2: ["release"]},
        ),
        (
            "terminated",
            {0: 4, 1: 4, 2: 143},
            {0: ["release"], 1: ["release"], 2: ["release"]},
        ),
        (
            "verify",
            {0: 4, 1: 4, 2: 4},
            {r: ["release", "teardown"] for r in range(3)},
        ),
    ],
    ids=["killed", "link", "terminated", "verify"],
)
def test_a_rank_that_leaves_releases_and_removes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leave: str,
    codes: dict[int, int],
    calls: dict[int, list[str]],
) -> None:
    """A rank that met a lost rank, got SIGTERM, or left on an exception the runner
    does not catch calls only the scenario's `release`, since rank 0 may still read
    its files in verify. After a failure that every rank agreed on, here a verify
    mismatch, every rank calls `release` and then `teardown`."""
    monkeypatch.setitem(REGISTRY, ReleasingSleep.name, f"{__name__}:ReleasingSleep")
    monkeypatch.setattr(ReleasingSleep, "calls", {})
    monkeypatch.setattr(ReleasingSleep, "leave", leave)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_WORLD_SIZE": "3", "PRISM_RANK": str(rank), "PRISM_RDZV": rdzv}
        return run_job(
            ReleasingSleep.name,
            str(tmp_path),
            {"ops": 2, "sleep_ns": 1000},
            tmp_path / "out",
            environ=environ,
            **fake_timing(rank),
        )

    assert (run_thread_ranks(3, rank_main), ReleasingSleep.calls) == (codes, calls)


@pytest.mark.parametrize(
    ("raised", "codes", "calls", "last"),
    [
        (
            Terminated(),
            {0: 143, 1: 4, 2: 4},
            {0: ["release"], 1: ["release", "teardown"], 2: ["release", "teardown"]},
            [],
        ),
        (
            OSError(errno.ENOSPC, "No space left on device"),
            {0: 4, 1: 4, 2: 4},
            {r: ["release", "teardown"] for r in range(3)},
            ["teardown start", "teardown end"],
        ),
    ],
    ids=["terminated", "enospc"],
)
def test_rank0_releases_when_its_failed_record_write_stops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raised: BaseException,
    codes: dict[int, int],
    calls: dict[int, list[str]],
    last: list[str],
) -> None:
    """Rank 1's verify finds wrong data, and SIGTERM lands in rank 0's write of the
    failed record before teardown, or the write meets ENOSPC. Under SIGTERM rank
    0 calls only the scenario's `release`, logs nothing for it, and exits 143.
    After ENOSPC it calls `release` and then `teardown`, as ranks 1 and 2 do
    either way."""
    monkeypatch.setitem(REGISTRY, ReleasingSleep.name, f"{__name__}:ReleasingSleep")
    monkeypatch.setattr(ReleasingSleep, "calls", {})
    monkeypatch.setattr(ReleasingSleep, "leave", "verify")
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    save = prism_bench.runner._save

    def stopped_before_teardown(record: Any, *args: Any) -> tuple[Any, Path]:
        if record.teardown == "pending":
            raise raised
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", stopped_before_teardown)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_WORLD_SIZE": "3", "PRISM_RANK": str(rank), "PRISM_RDZV": rdzv}
        return run_job(
            ReleasingSleep.name,
            str(tmp_path),
            {"ops": 2, "sleep_ns": 1000},
            tmp_path / "out",
            environ=environ,
            **fake_timing(rank),
        )

    assert (run_thread_ranks(3, rank_main), ReleasingSleep.calls) == (codes, calls)
    assert rank_stages(capsys.readouterr().err, 0) == [
        "setup start",
        "setup end",
        "prepare start",
        "prepare end",
        "verify start",
        "verify end",
        *last,
    ]


def _terminate() -> None:
    raise Terminated


@pytest.mark.parametrize(
    ("work", "last"),
    [
        pytest.param("deferred", ["prism: rank 1 deferred start"], id="deferred"),
        pytest.param("decide", [], id="decide"),
    ],
)
def test_sigterm_while_a_rank_judges_a_loss_removes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    work: str,
    last: list[str],
) -> None:
    """Rank 2 is killed mid-phase, and SIGTERM reaches rank 1 while it works alone
    after the loss: in the call that its phase passed to `defer_next`, which runs
    after the loss as the window's deferred work, or while it decides the loss.
    Rank 1 still calls only the scenario's `release`, as every rank that met the
    loss does, and exits 143. It counts as killed, so it logs nothing for its
    release step, and its last stage line is the start of the deferred work it
    was killed in, or else the end of the cache preparation before the phase in
    which it met the loss."""
    monkeypatch.setitem(REGISTRY, ReleasingSleep.name, f"{__name__}:ReleasingSleep")
    monkeypatch.setattr(ReleasingSleep, "calls", {})
    monkeypatch.setattr(ReleasingSleep, "leave", "killed")
    monkeypatch.setattr(ReleasingSleep, "deferred_term", work == "deferred")
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    ended = prism_bench.runner._ended

    def judge(ctx: RunContext, custody: Any, rank: int, ending: Any) -> Any:
        if rank == 1 and work == "decide":
            raise Terminated
        return ended(ctx, custody, rank, ending)

    monkeypatch.setattr(prism_bench.runner, "_ended", judge)

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {"PRISM_WORLD_SIZE": "3", "PRISM_RANK": str(rank), "PRISM_RDZV": rdzv}
        return run_job(
            ReleasingSleep.name,
            str(tmp_path),
            {"ops": 2, "sleep_ns": 1000},
            tmp_path / "out",
            environ=environ,
            **fake_timing(rank),
        )

    codes = run_thread_ranks(3, rank_main)
    lines = capsys.readouterr().err.splitlines()
    stages = [
        re.sub(r" end \d+\.\d{3} s$", " end", line)
        for line in lines
        if line.startswith("prism: rank 1 ")
    ]
    assert (codes, ReleasingSleep.calls, stages) == (
        {0: 4, 1: 143},
        {0: ["release"], 1: ["release"], 2: ["release"]},
        [
            "prism: rank 1 setup start",
            "prism: rank 1 setup end",
            "prism: rank 1 prepare start",
            "prism: rank 1 prepare end",
            *last,
        ],
    )


def run_on_own_nodes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scenario: type[LostRankScenario] | type[ReleasingSleep],
    params: dict[str, Any],
    neighbor: NeighborSpec | None = None,
) -> tuple[dict[int, int], dict[str, Any], list[list[str]]]:
    """Run `scenario` with `params` on three thread ranks, each its own node, whose
    target expands to that node's own directory, as a node-local path does, with
    `neighbor` on rank 2 when set. Return the exit codes, the one record, and what
    each node's directory holds."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    target = "${PRISM_TEST_TARGET}"
    job = None
    if neighbor is not None:
        monkeypatch.setattr(
            prism_bench.runner, "PER_RANK_SCENARIOS", {scenario.name, neighbor.scenario}
        )
        job = JobSpec(
            job_id="0123456789ab",
            scenario=scenario.name,
            params=params,
            target=target,
            ranks=3,
            repeat_index=0,
            neighbor=neighbor,
        )
    nodes = [tmp_path / f"node{i}" for i in range(3)]
    for node in nodes:
        node.mkdir()
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "3",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
            "PRISM_TEST_TARGET": str(nodes[rank]),
        }
        return run_job(
            scenario.name,
            target,
            params,
            out,
            environ=environ,
            job=job,
            **fake_timing(rank),
        )

    codes = run_thread_ranks(3, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text()), [os.listdir(n) for n in nodes]


def rank_stages(err: str, rank: int) -> list[str]:
    """Return the stage lines of rank `rank` in `err`, without their times."""
    return [
        re.sub(rf"^prism: rank {rank} (.*?)( \d+\.\d{{3}} s)?$", r"\1", line)
        for line in err.splitlines()
        if line.startswith(f"prism: rank {rank} ")
    ]


class SigtermInReleaseAfterLoss(LostNodeScenario):
    """Node 2 drops its hub link mid-phase, and SIGTERM reaches node 1 in the
    release step it runs after the loss."""

    name: ClassVar[str] = "test.sigterm_in_release_after_loss"

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.node_rank == 1:
            raise Terminated


def test_sigterm_in_the_release_step_after_a_loss_keeps_the_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 1 created node 1's workdir and met the loss of rank 2 before every rank
    agreed how the run ended, so it left the run on its own. SIGTERM then stops it
    in its release step, inside the teardown stage that it logged. It keeps node 1's
    workdir all the same and exits 143. Rank 0 also met the loss before that
    agreement, so it keeps node 0's workdir, and its record names rank 1 as lost
    too, since rank 1's link closed before it reached the end of the run."""
    codes, record, nodes = run_on_own_nodes(
        monkeypatch, tmp_path, SigtermInReleaseAfterLoss, {}
    )
    workdir = f"prism-{record['run_id']}"
    lost = "lost rank 2; rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"], nodes) == (
        {0: 4, 1: 143},
        {"kind": "rank_lost", "message": lost, "rank": 2, "capability": None},
        [[workdir], [workdir], [workdir]],
    )
    assert rank_stages(capsys.readouterr().err, 1) == [
        "setup start",
        "setup end",
        "prepare start",
        "prepare end",
        "teardown start",
    ]


class SigtermInRank0ReleaseAfterLoss(LostNodeScenario):
    """SIGTERM reaches node 0 during release after node 2 drops its hub link."""

    name: ClassVar[str] = "test.sigterm_in_rank0_release_after_loss"

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.node_rank == 0:
            raise Terminated


def test_sigterm_in_rank0s_release_step_after_a_loss_removes_its_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 removes its workdir on SIGTERM during release after a lost rank."""
    codes, record, nodes = run_on_own_nodes(
        monkeypatch, tmp_path, SigtermInRank0ReleaseAfterLoss, {}
    )
    workdir = f"prism-{record['run_id']}"
    assert (codes, record["error"], nodes) == (
        {0: 143, 1: 4},
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        [[], [workdir], [workdir]],
    )


class SigtermInVictimTeardown(ReleasingSleep):
    """No rank leaves in a phase or fails verify, and SIGTERM reaches node 1 in the
    teardown that it runs as a victim after the first pass."""

    name: ClassVar[str] = "test.sigterm_in_victim_teardown"
    leave: ClassVar[str] = "none"

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        super().teardown(ctx, params)
        if ctx.rank.node_rank == 1:
            raise Terminated


def test_sigterm_in_a_victims_teardown_between_passes_keeps_the_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """In a neighbor job, victim rank 1 created node 1's workdir. SIGTERM stops it
    in the teardown stage that it runs after the first pass, before every rank
    agreed how the run ended, so it leaves the run on its own: it keeps node 1's
    workdir and exits 143, and the record names it lost. The neighbor on node 2 met that
    loss, so it keeps the workdir it created too."""
    monkeypatch.setattr(ReleasingSleep, "calls", {})
    codes, record, nodes = run_on_own_nodes(
        monkeypatch,
        tmp_path,
        SigtermInVictimTeardown,
        {"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        NeighborSpec(ranks=1, scenario="selftest.sleep", params={"ops": 10}),
    )
    workdir = f"prism-{record['run_id']}"
    assert (codes, record["error"], nodes, ReleasingSleep.calls) == (
        {0: 4, 1: 143, 2: 4},
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        [[workdir], [workdir], [f"{workdir}-nb"]],
        {0: ["release", "teardown"], 1: ["release", "teardown"]},
    )
    assert rank_stages(capsys.readouterr().err, 1) == [
        "setup start",
        "setup end",
        "prepare start",
        "prepare end",
        "verify start",
        "verify end",
        "teardown start",
    ]


@pytest.mark.parametrize(
    ("where", "calls", "last"),
    [
        (
            "record",
            {r: ["release", "teardown"] for r in range(3)},
            ["teardown start", "teardown end"],
        ),
        (
            "teardown",
            {r: ["release", "teardown"] for r in range(3)},
            ["teardown start"],
        ),
    ],
    ids=["in-the-record-wait", "in-teardown"],
)
def test_sigterm_after_every_rank_agreed_how_the_run_ended_removes_the_workdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    where: str,
    calls: dict[int, list[str]],
    last: list[str],
) -> None:
    """Rank 1's verify finds wrong data, and every rank agrees on that failure.
    SIGTERM then stops rank 1 where it is, in its teardown, or after it in the wait
    for rank 0's record at the end of the run (`Comm.finish`). No rank still
    verifies, so rank 1 removes node 1's workdir, which it created, and exits 143.
    The record keeps the verify failure, with rank 1 lost after it."""
    monkeypatch.setattr(ReleasingSleep, "calls", {})
    monkeypatch.setattr(ReleasingSleep, "leave", "verify")
    real_finish = TcpHubComm.finish
    real_teardown = ReleasingSleep.teardown

    def finish(self: TcpHubComm, *args: Any) -> Any:
        if where == "record" and threading.current_thread().name == "rank1":
            raise Terminated
        return real_finish(self, *args)

    def teardown(self: ReleasingSleep, ctx: RunContext, params: SleepParams) -> None:
        real_teardown(self, ctx, params)
        if where == "teardown" and ctx.rank.rank == 1:
            raise Terminated

    monkeypatch.setattr(TcpHubComm, "finish", finish)
    monkeypatch.setattr(ReleasingSleep, "teardown", teardown)
    codes, record, nodes = run_on_own_nodes(
        monkeypatch, tmp_path, ReleasingSleep, {"ops": 2, "sleep_ns": 1000}
    )
    message = "rank 1 read wrong data; rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"], nodes, ReleasingSleep.calls) == (
        {0: 4, 1: 143, 2: 4},
        {"kind": "verify_mismatch", "message": message, "rank": 1, "capability": None},
        [[], [], []],
        calls,
    )
    assert rank_stages(capsys.readouterr().err, 1) == [
        "setup start",
        "setup end",
        "prepare start",
        "prepare end",
        "verify start",
        "verify end",
        *last,
    ]


class InterruptedSleep(ReleasingSleep):
    """Ctrl-C lands in the measured phase of a run whose setup made a directory
    outside the workdir."""

    name: ClassVar[str] = "test.interrupted_sleep"

    def setup(self, ctx: RunContext, params: SleepParams) -> None:
        super().setup(ctx, params)
        (ctx.target / f"outside-{ctx.run_id}").mkdir()

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        raise KeyboardInterrupt


def test_ctrl_c_releases_and_leaves_the_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank that Ctrl-C stops calls only the scenario's `release`, writes no
    record, and leaves both the workdir it created and the directory its setup made
    outside it, since the runner does not catch `KeyboardInterrupt`."""
    name = InterruptedSleep.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:InterruptedSleep")
    monkeypatch.setattr(InterruptedSleep, "calls", {})
    with pytest.raises(KeyboardInterrupt):
        run_job(name, str(tmp_path), {"ops": 2}, tmp_path / "out", environ={})
    left = sorted(p.name.split("-")[0] for p in tmp_path.iterdir())
    assert (InterruptedSleep.calls, left) == ({0: ["release"]}, ["outside", "prism"])


class FailingTeardownSleep(SleepScenario):
    """Every teardown fails, and each call is counted."""

    name: ClassVar[str] = "test.failing_teardown"
    calls: ClassVar[list[int]] = []

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.calls.append(ctx.rank.rank)
        raise RuntimeError("teardown failed")


def test_victim_teardown_failing_between_passes_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The victim tears down after quiet_pre. Its failure there ends the run, and the
    # victim does not tear down a second time on the way out.
    name = FailingTeardownSleep.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:FailingTeardownSleep")
    monkeypatch.setattr(
        prism_bench.runner, "PER_RANK_SCENARIOS", {name, "selftest.sleep"}
    )
    monkeypatch.setattr(FailingTeardownSleep, "calls", [])
    params = {"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4}
    job = JobSpec(
        job_id="0123456789ab",
        scenario=name,
        params=params,
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        neighbor=NeighborSpec(ranks=1, scenario="selftest.sleep", params={"ops": 10}),
    )
    record = _run_ranks(tmp_path, 2, 1, name, job, rank_kwargs=fake_timing, code=4)
    assert (record["error"], record["teardown"], FailingTeardownSleep.calls) == (
        {
            "kind": "scenario_error",
            "message": "teardown failed",
            "rank": 0,
            "capability": None,
        },
        "failed",
        [0],
    )


class RawOutputSleep(SleepScenario):
    """Keep raw output in every phase and optionally fail the second verify."""

    name: ClassVar[str] = "test.raw_output_sleep"
    fail_verify: ClassVar[bool] = False
    teardowns: ClassVar[list[int]] = []
    verify_calls = 0

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        ctx.keep_raw(phase.name, {"ops": 10})

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        self.verify_calls += 1
        if self.fail_verify and self.verify_calls == 2:
            raise IoError("verify failed")
        super().verify(ctx, params)

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.teardowns.append(ctx.rank.rank)


@pytest.mark.usefixtures("empty_path")
@pytest.mark.parametrize(
    ("fail_verify", "code", "kind", "prefix", "teardowns"),
    [
        (False, 70, "internal", "", [0, 0, 0]),
        (True, 4, "io_error", "verify failed; rank 0 also failed, internal: ", [0, 0]),
    ],
    ids=["passing-victim", "failing-victim"],
)
def test_duplicate_raw_path_keeps_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail_verify: bool,
    code: int,
    kind: str,
    prefix: str,
    teardowns: list[int],
) -> None:
    """A duplicate fails a passing run and adds a note to an agreed verify failure."""
    name = RawOutputSleep.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:RawOutputSleep")
    monkeypatch.setattr(
        prism_bench.runner, "PER_RANK_SCENARIOS", {name, "selftest.sleep"}
    )
    monkeypatch.setattr(RawOutputSleep, "fail_verify", fail_verify)
    monkeypatch.setattr(RawOutputSleep, "teardowns", [])
    job = JobSpec(
        job_id="0123456789ab",
        scenario=name,
        params={"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        neighbor=NeighborSpec(ranks=1, scenario="selftest.sleep", params={"ops": 10}),
    )
    record = _run_ranks(tmp_path, 2, 1, name, job, rank_kwargs=fake_timing, code=code)
    assert "Traceback" not in capsys.readouterr().err
    run_id = record["run_id"]
    message = (
        f"{prefix}duplicate side file {run_id}-test/r0-sleep.json: "
        "rank 0 phase 'sleep' pass 'quiet_pre' and rank 0 phase 'sleep' pass 'contended'"
    )
    assert record["status"] == "failed"
    assert record["error"] == {
        "kind": kind,
        "message": message,
        "rank": 0,
        "capability": None,
    }
    assert record["teardown"] == "done"
    assert RawOutputSleep.teardowns == teardowns
    assert [(f["kind"], f["path"]) for f in record["side_files"]] == [
        ("ranks", f"{run_id}.ranks.json.gz")
    ]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        f"{run_id}.json",
        f"{run_id}.ranks.json.gz",
    ]
    assert list(tmp_path.glob("prism-*")) == []


class CountingTeardownSleep(SleepScenario):
    """Record each rank that runs teardown."""

    name: ClassVar[str] = "test.counting_teardown_sleep"
    teardowns: ClassVar[list[int]] = []

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.teardowns.append(ctx.rank.rank)


@pytest.mark.usefixtures("empty_path")
@pytest.mark.parametrize(
    "fail",
    [True, False],
    ids=["failed", "passing"],
)
def test_broken_stdout_pipe_keeps_record_and_tears_down(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fail: bool,
) -> None:
    """A closed stdout leaves the record and teardown of either outcome intact."""
    cls = CountingTeardownSleep
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "teardowns", [])
    clock = FakeClock()
    out = tmp_path / "out"
    params = {"sleep_ns": 1000, "ops": 2}
    if fail:
        params["fail_rank"] = 0
    read_end, write_end = os.pipe()
    os.close(read_end)
    stream = os.fdopen(write_end, "w", buffering=1)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stream)
            run = partial(
                run_job,
                cls.name,
                str(tmp_path),
                params,
                out,
                environ={},
                as_json=False,
                clock=clock,
                sleep=clock.advance,
            )
            if fail:
                assert run() == 4
            else:
                with pytest.raises(StdoutClosed):
                    run()
    finally:
        with suppress(BrokenPipeError):
            stream.close()

    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert record["status"] == ("failed" if fail else "ok")
    assert record["teardown"] == "done"
    assert record["error"] == (
        {
            "kind": "scenario_error",
            "message": "selftest.sleep fails as fail_rank asks",
            "rank": 0,
            "capability": None,
        }
        if fail
        else None
    )
    assert capsys.readouterr().err.splitlines().count("prism: stdout closed") == int(
        fail
    )
    assert cls.teardowns == [0]
    assert list(tmp_path.glob("prism-*")) == []


@pytest.mark.usefixtures("empty_path")
def test_exception_writing_failed_record_before_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed run records an exception from its first save and still tears down."""
    cls = CountingTeardownSleep
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "teardowns", [])
    save = prism_bench.runner._save
    calls = 0

    def planted_save(record: RunRecord, *args: Any) -> tuple[RunRecord, Path]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("planted")
        return save(record, *args)

    monkeypatch.setattr(prism_bench.runner, "_save", planted_save)
    clock = FakeClock()
    out = tmp_path / "out"
    code = run_job(
        cls.name,
        str(tmp_path),
        {"sleep_ns": 1000, "ops": 2, "fail_rank": 0},
        out,
        environ={},
        clock=clock,
        sleep=clock.advance,
    )
    assert code == 4
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert record["status"] == "failed"
    assert record["teardown"] == "done"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": "selftest.sleep fails as fail_rank asks; rank 0 also failed, scenario_error: planted",
        "rank": 0,
        "capability": None,
    }
    assert cls.teardowns == [0]
    assert list(tmp_path.glob("prism-*")) == []


class StaleVerifyTeardownDrop(TeardownDropScenario):
    """Rank 2's verify fails, then rank 2 drops its hub link in teardown."""

    name: ClassVar[str] = "test.stale_verify_teardown_drop"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            raise VerifyMismatch("r2/f0 is stale")


def test_rank_lost_after_a_failure_keeps_the_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that already failed keeps that failure in the record, with the loss
    after it, when a rank is then lost at the meeting after teardown."""
    codes, record = run_losing_rank2(monkeypatch, tmp_path, StaleVerifyTeardownDrop)
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": "r2/f0 is stale; rank 2 also failed, rank_lost: lost rank 2",
            "rank": 2,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("spin", "busy", "message"),
    [
        (False, False, r"a rank hung: no CPU used in 0\.5 s"),
        (False, True, r"a rank hung: no CPU used in 0\.5 s"),
        (True, False, r"a rank hung: 0\.75 s of CPU used"),
    ],
    ids=["works-then-blocks", "blocks-beside-a-busy-thread", "spinning"],
)
def test_thread_ranks_fail_a_hung_rank(
    monkeypatch: pytest.MonkeyPatch, spin: bool, busy: bool, message: str
) -> None:
    """A rank that works and then blocks or spins forever fails the test instead
    of hanging the suite, which is how a lost rank's survivors show a missed
    collective (I9). The 20 ms of work before blocking means only an idle check
    that looks at each window on its own sees the hang. One rank spins, so a
    0.5 s window holds at most 0.51 s of CPU, and only a budget counted from the
    start reaches 0.75 s. With 100 busy loops on the host's CPUs, a 0.5 s window
    still holds over 3 ms of the spinner's CPU, so the spinner never looks idle
    (both measured on Linux 6.16 by sampling the process's CPU time per window).
    A thread that is not a rank and spins beside blocked ranks, as another thread
    of a pytest worker can, does not hide the hang. Each rank stops after 5 s of
    CPU and `HANG_S` of waiting, so a helper that misses the hang fails here
    instead of hanging."""
    monkeypatch.setattr("support.ranks.IDLE_S", 0.5)
    monkeypatch.setattr("support.ranks.CPU_BUDGET_S", 0.75)
    release = threading.Event()

    def rank_main(rank: int, rdzv: str) -> int:
        t0 = time.thread_time()
        while (elapsed := time.thread_time() - t0) < 0.02 or (
            spin and rank == 1 and not release.is_set() and elapsed < 5
        ):
            pass
        release.wait(timeout=HANG_S)
        return 0

    def spin_until_released() -> None:
        while not release.wait(timeout=0.001):
            pass

    if busy:
        threading.Thread(target=spin_until_released, daemon=True).start()
    try:
        with pytest.raises(AssertionError, match=message):
            run_thread_ranks(2, rank_main)
    finally:
        release.set()


def test_thread_ranks_keep_the_cpu_of_a_rank_that_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rank that ends while another works keeps its CPU in the count, so the
    window in which it ends does not read as idle. Rank 1 uses 0.5 s of CPU, so
    it ends in a later 0.2 s window, after at least 0.3 s of it was counted.
    Rank 0 waits for it, then uses about 2 ms of every 12 ms for 0.4 s, under
    the 0.3 s that a count without rank 1 would lose in that window."""
    monkeypatch.setattr("support.ranks.IDLE_S", 0.2)
    done = threading.Event()

    def spin(seconds: float) -> None:
        t0 = time.thread_time()
        while time.thread_time() - t0 < seconds:
            pass

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 1:
            spin(0.5)
            done.set()
            return 1
        done.wait()
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            spin(0.002)
            time.sleep(0.01)
        return 0

    assert run_thread_ranks(2, rank_main) == {0: 0, 1: 1}


def _node_dirs(tmp_path: Path) -> list[Path]:
    """Return two directories that stand in for one node-local path on two nodes."""
    nodes = [tmp_path / "node0", tmp_path / "node1"]
    for node in nodes:
        node.mkdir()
    return nodes


def _run_on_node_dirs(
    tmp_path: Path, nodes: list[Path], code: int = 0, **kwargs: Any
) -> dict[str, Any]:
    """Run `_run_ranks` on one rank per node, each rank's target expanding to its own
    node's directory."""
    return _run_ranks(
        tmp_path,
        2,
        1,
        target="${PRISM_TEST_TARGET}",
        rank_env=lambda rank: {"PRISM_TEST_TARGET": str(nodes[rank])},
        code=code,
        **kwargs,
    )


def test_every_node_gets_and_removes_its_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    nodes = _node_dirs(tmp_path)
    record = _run_on_node_dirs(tmp_path, nodes)
    assert (record["status"], [os.listdir(n) for n in nodes]) == ("ok", [[], []])


def test_first_rank_of_each_node_and_path_creates_the_workdir() -> None:
    # Ranks 0 and 1 share node 0, and ranks 2 and 3 node 1. On real nodes one path
    # can name a node-local directory on each.
    paths = ["/w", "/v", "/w", "/w"]
    firsts: dict[int, bool] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        host, port = rdzv.split(":")
        ctx = RankContext(
            rank, 4, rank % 2, 2, rank // 2, 2, "env", (host, int(port)), None
        )
        comm = connect(ctx)
        try:
            firsts[rank] = prism_bench.runner._first_on_node(
                comm, ctx, Path(paths[rank])
            )
        finally:
            comm.close()
        return 0

    run_thread_ranks(4, rank_main)
    assert firsts == {0: True, 1: True, 2: True, 3: False}


@pytest.mark.parametrize("nodes", [2, 4])
def test_first_on_node_sends_one_answer_per_rank(
    monkeypatch: pytest.MonkeyPatch, nodes: int
) -> None:
    frames = rank0_frames(monkeypatch)
    world = 2 * nodes

    def body(comm: Comm, rank: int) -> bool:
        ctx = RankContext(rank, world, rank % 2, 2, rank // 2, nodes, "env", None, None)
        return prism_bench.runner._first_on_node(comm, ctx, "/w")

    assert run_ranks(world, body) == [True, False] * nodes
    [frame] = frames[1]
    assert len(frame) == 44


@pytest.mark.parametrize(
    "fault",
    [
        "probe",
        pytest.param(
            "mkdir",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores directory modes"
            ),
        ),
    ],
)
def test_startup_failure_writes_a_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Rank 0 alone probes the target, and node 1's rank creates its own workdir.
    # The record never probes again: a failed probe leaves direct IO unknown.
    monkeypatch.setitem(
        REGISTRY, DeferredCloseScenario.name, f"{__name__}:DeferredCloseScenario"
    )
    nodes = _node_dirs(tmp_path)
    probes: list[str] = []

    def probe(dir: str) -> None:
        probes.append(dir)
        if fault == "probe":
            raise IoError("injected probe EIO")

    monkeypatch.setattr(prism_bench.storage.posix, "probe_direct", probe)
    if fault == "mkdir":
        nodes[1].chmod(0o500)
    record = _run_on_node_dirs(tmp_path, nodes, code=4)
    nodes[1].chmod(0o700)
    w = nodes[1] / f"prism-{record['run_id']}"
    expected = {
        "probe": {
            "kind": "io_error",
            "message": "injected probe EIO",
            "rank": 0,
            "capability": None,
        },
        "mkdir": {
            "kind": "io_error",
            "message": f"cannot create {w}: [Errno 13] Permission denied: '{w}'",
            "rank": 1,
            "capability": None,
        },
    }[fault]
    direct = {"probe": None, "mkdir": True}[fault]
    assert (
        record["error"],
        record["target"]["direct_io_supported"],
        probes,
        record["phases"],
        [os.listdir(n) for n in nodes],
    ) == (expected, direct, [str(nodes[0])], [], [[], []])


def test_failed_describe_before_the_run_id_is_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A statvfs of the target that fails in the describe before the run id raises
    `IoError` (kind `io_error`, exit 4) naming the target, as the describe after the
    run id does, and no `OSError`, which the CLI would report as a bug (exit 70)."""
    real = os.statvfs

    def statvfs(path: Any) -> os.statvfs_result:
        if str(path) == str(tmp_path):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return real(path)

    monkeypatch.setattr(os, "statvfs", statvfs)
    with pytest.raises(IoError) as caught:
        run_job(
            "selftest.sleep", str(tmp_path), {"ops": 1}, tmp_path / "out", environ={}
        )
    assert (caught.value.kind, caught.value.message, os.listdir(tmp_path)) == (
        ErrorKind.IO_ERROR,
        f"cannot describe target {tmp_path}: EIO",
        [],
    )


@pytest.mark.parametrize(
    ("fault", "world_size", "per_node", "failing", "code", "error", "direct"),
    [
        pytest.param("none", 1, 1, 0, 0, None, [True], id="healthy"),
        pytest.param(
            "create",
            1,
            1,
            0,
            4,
            {"kind": "io_error", "message": "target denies create: EIO"},
            [None],
            id="create_eio",
        ),
        pytest.param(
            "stale",
            1,
            1,
            0,
            4,
            {"kind": "io_error", "message": "cannot describe target {0}: ESTALE"},
            [None],
            id="metadata_estale",
        ),
        pytest.param(
            "stale",
            2,
            1,
            0,
            4,
            {"kind": "io_error", "message": "cannot describe target {0}: ESTALE"},
            [None, True],
            id="metadata_estale_rank0_of_two_nodes",
        ),
        pytest.param(
            "stale",
            2,
            1,
            1,
            4,
            {"kind": "io_error", "message": "cannot describe target {1}: ESTALE"},
            [True, None],
            id="metadata_estale_rank1_of_two_nodes",
        ),
        pytest.param(
            "none", 2, 2, 0, 0, None, [True, None], id="healthy_one_node_two_targets"
        ),
        pytest.param(
            "stale",
            2,
            2,
            0,
            4,
            {"kind": "io_error", "message": "cannot describe target {0}: ESTALE"},
            [None, None],
            id="metadata_estale_one_node_two_targets",
        ),
    ],
)
def test_failed_target_describe_writes_one_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    world_size: int,
    per_node: int,
    failing: int,
    code: int,
    error: dict[str, Any] | None,
    direct: list[bool | None],
) -> None:
    """A describe of the target after the run id that fails persistently, at its
    mount lookup or its direct IO probe, fails the run with kind `io_error` and the
    failed rank, and rank 0 writes one record that describes each target from what
    its describing rank saw before the run id, never looking it up again. On two
    nodes the peer that did not fail survives to the same record. On one node the
    second target has no rank, so rank 0 describes it before the run id, and the
    record never probes it."""
    paths = [tmp_path / "a", tmp_path / "b"][:world_size]
    for p in paths:
        p.mkdir()
    describing = threading.local()
    real_mount_id = prism_bench.storage.posix._mount_id
    real_direct = prism_bench.storage.posix.direct_io_supported

    def fails(kind: str) -> bool:
        return (
            fault == kind
            and getattr(describing, "on", False)
            and threading.current_thread().name == f"rank{failing}"
        )

    def mount_id(path: str) -> int:
        if fails("stale"):
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), path)
        return real_mount_id(path)

    def direct_io(path: str) -> bool:
        if fails("create"):
            raise IoError("target denies create: EIO")
        return real_direct(path)

    def describe(path: str, template: str, **kwargs: Any) -> TargetInfo:
        describing.on = True
        try:
            return target_info(path, template, **kwargs)
        finally:
            describing.on = False

    monkeypatch.setattr(prism_bench.storage.posix, "_mount_id", mount_id)
    monkeypatch.setattr(prism_bench.storage.posix, "direct_io_supported", direct_io)
    monkeypatch.setattr(prism_bench.runner, "target_info", describe)
    targets = [str(p) for p in paths]
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 3},
        target=targets if world_size > 1 else targets[0],
        ranks=world_size,
        repeat_index=0,
    )
    record = _run_ranks(
        tmp_path,
        world_size,
        per_node,
        job.scenario,
        job,
        target=job.target,
        code=code,
        rank_kwargs=fake_timing,
    )
    described = record["targets"] or [record["target"]]
    if error is not None:
        error = {
            **error,
            "message": error["message"].format(*targets),
            "rank": failing,
            "capability": None,
        }
    assert (
        record["status"],
        record["error"],
        [t["path"] for t in described],
        [t["block_size"] for t in described],
        [t["direct_io_supported"] for t in described],
    ) == (
        "ok" if error is None else "failed",
        error,
        targets,
        [os.statvfs(p).f_bsize for p in targets],
        direct,
    )


class FailingCloseScenario(DeferredCloseScenario):
    """The first two of rank 1's deferred closes free their fds and then fail with
    EIO, as close(2) can."""

    name: ClassVar[str] = "test.failing_close"
    doomed: ClassVar[set[int]] = set()
    calls_ran: ClassVar[list[str]] = []

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if ctx.rank.rank == 1:
            self.doomed.update(ctx.deferred_fds[:2])


class FailingPhaseAndCloseScenario(FailingCloseScenario):
    name: ClassVar[str] = "test.failing_phase_and_close"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if ctx.rank.rank == 1:
            raise VerifyMismatch("f0 holds 0 bytes, expected 1")


def _failing_deferred_call() -> None:
    raise VerifyMismatch("deferred check failed")


class FailingCloseAndCallsScenario(FailingCloseScenario):
    """Rank 1 also defers a call that raises and then one that notes it ran."""

    name: ClassVar[str] = "test.failing_close_and_calls"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if ctx.rank.rank == 1:
            ctx.defer_call(_failing_deferred_call)
            ctx.defer_call(lambda: self.calls_ran.append("second"))


class FailingCallScenario(FailingCloseScenario):
    """Rank 1 closes every fd cleanly and defers one call that raises."""

    name: ClassVar[str] = "test.failing_call"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        DeferredCloseScenario.run_phase(self, phase, ctx, params, rec)
        if ctx.rank.rank == 1:
            ctx.defer_call(_failing_deferred_call)


_BOTH_CLOSES = "close of {w}/f0 raised EIO; close of {w}/f1 raised EIO"
"""Each deferred close that fails joins the error before it, as both of rank 1's
do, and a phase's own error leads them. Wrong data that the phase or a deferred
call found leads them as `verify_mismatch`."""


def _open_under(root: Path) -> list[str]:
    """Return the files under `root` that this process still holds open."""
    links = []
    for fd in os.listdir("/proc/self/fd"):
        with suppress(OSError):
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
    return [link for link in links if link.startswith(str(root))]


@pytest.mark.parametrize(
    ("scenario", "error", "calls_ran"),
    [
        pytest.param(
            FailingCloseScenario,
            {"kind": "io_error", "message": _BOTH_CLOSES},
            [],
            id="close",
        ),
        pytest.param(
            FailingPhaseAndCloseScenario,
            {
                "kind": "verify_mismatch",
                "message": f"f0 holds 0 bytes, expected 1; {_BOTH_CLOSES}",
            },
            [],
            id="phase-then-close",
        ),
        pytest.param(
            FailingCloseAndCallsScenario,
            {
                "kind": "verify_mismatch",
                "message": "deferred check failed; also failed, io_error: "
                f"{_BOTH_CLOSES}",
            },
            ["second"],
            id="close-then-calls",
        ),
        pytest.param(
            FailingCallScenario,
            {"kind": "verify_mismatch", "message": "deferred check failed"},
            [],
            id="call",
        ),
    ],
)
def test_deferred_close_failure_ends_the_run_with_a_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[FailingCloseScenario],
    error: dict[str, Any],
    calls_ran: list[str],
) -> None:
    real_close = os.close

    def close(fd: int) -> None:
        doomed = fd in scenario.doomed
        scenario.doomed.discard(fd)
        real_close(fd)
        if doomed:
            raise OSError(errno.EIO, "EIO")

    scenario.doomed.clear()
    scenario.calls_ran.clear()
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    nodes = _node_dirs(tmp_path)
    record = _run_on_node_dirs(tmp_path, nodes, code=4, scenario=scenario.name)
    w = nodes[1] / f"prism-{record['run_id']}"
    # The failure keeps the rank's later deferred closes and calls, so no fd stays
    # open, and each node's workdir is still removed.
    assert (
        record["error"],
        _open_under(tmp_path),
        [os.listdir(n) for n in nodes],
        scenario.calls_ran,
    ) == (
        {
            **error,
            "message": error["message"].format(w=w),
            "rank": 1,
            "capability": None,
        },
        [],
        [[], []],
        calls_ran,
    )


class PhaseBarrierScenario(DeferredCloseScenario):
    """Each rank meets the others once inside its measured phase, as the coord
    scenarios do, and adds its thread's name to `entered`."""

    name: ClassVar[str] = "test.phase_barrier"
    entered: ClassVar[list[str]] = []

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        self.entered.append(threading.current_thread().name)
        ctx.comm.barrier()


def test_failed_cache_preparation_skips_the_phase_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's preparation fails, so no rank enters the phase, whose collectives
    rank 0 would not meet, and the record keeps rank 0's error."""

    def failing(policy: CachePolicy, paths: Sequence[str], *rest: Any) -> Prepared:
        if threading.current_thread().name == "rank0":
            raise OSError(errno.EIO, "injected")
        return as_is(policy, paths, *rest)

    monkeypatch.setitem(
        REGISTRY, PhaseBarrierScenario.name, f"{__name__}:PhaseBarrierScenario"
    )
    monkeypatch.setattr(PhaseBarrierScenario, "entered", [])

    record = _run_ranks(
        tmp_path, 2, 1, PhaseBarrierScenario.name, prepare_cache=failing, code=4
    )

    assert (record["status"], record["error"], record["phases"]) == (
        "failed",
        {
            "kind": "scenario_error",
            "message": "[Errno 5] injected",
            "rank": 0,
            "capability": None,
        },
        [],
    )
    assert record["failed_phase"] is None
    assert PhaseBarrierScenario.entered == []


@pytest.mark.parametrize(
    ("victim", "neighbor", "placement", "message"),
    [
        pytest.param(
            ("data.write", {**_FILE_64K, "keep": True}),
            ("selftest.sleep", {"sleep_ns": 1000, "ops": 10}),
            "same_nodes",
            "a neighbor job's victim cannot set keep=true, because every pass must "
            "start from the state the first started from",
            id="kept_victim",
        ),
        pytest.param(
            ("data.write", {**_FILE_64K, "dataset_dir": "ds"}),
            ("selftest.sleep", {"sleep_ns": 1000, "ops": 10}),
            "separate_nodes",
            "a neighbor job's victim cannot set dataset_dir with data.write, because "
            "every pass must start from the state the first started from",
            id="dataset_writing_victim",
        ),
        pytest.param(
            ("data.read", {**_FILE_64K, "cache": "cold", "dataset_dir": "/d"}),
            ("data.read", {**_FILE_64K, "cache": "warm", "dataset_dir": "/d/"}),
            "same_nodes",
            "under same_nodes the victim and the neighbor read the files of "
            "dataset_dir /d, one cold and one warm, and a node's page cache cannot "
            "be both",
            id="one_dataset_cold_and_warm",
        ),
        pytest.param(
            ("data.read", {**_FILE_64K, "cache": "cold", "dataset_dir": "/d"}),
            ("data.read", {**_FILE_64K, "cache": "warm", "dataset_dir": "/d"}),
            "separate_nodes",
            None,
            id="separate_page_caches",
        ),
    ],
)
def test_check_job_rejects_state_between_roles_and_passes(
    victim: tuple[str, dict[str, Any]],
    neighbor: tuple[str, dict[str, Any]],
    placement: Literal["separate_nodes", "same_nodes"],
    message: str | None,
) -> None:
    scenario = load_scenario(victim[0])()
    params = scenario.Params.model_validate({**victim[1], "duration_s": 1.0})
    job = JobSpec(
        job_id="0123456789ab",
        scenario=victim[0],
        params=params.model_dump(mode="json"),
        target="/t",
        ranks=2,
        repeat_index=0,
        neighbor=NeighborSpec(
            ranks=1, scenario=neighbor[0], params=neighbor[1], placement=placement
        ),
    )
    if message is None:
        assert check_job(scenario, params, "/t", job) is not None
        return
    with pytest.raises(UsageError) as caught:
        check_job(scenario, params, "/t", job)
    assert (caught.value.kind, caught.value.message) == (ErrorKind.VALIDATION, message)


def fake_timing(rank: int) -> dict[str, Any]:
    """Give a thread rank its own `FakeClock`, which only its sleeps advance."""
    clock = FakeClock()
    return {"clock": clock, "sleep": clock.advance}


def ticking_timing(rank: int) -> dict[str, Any]:
    """Give a thread rank its own `TickingClock`, which its sleeps and each reading
    advance."""
    clock = TickingClock()
    return {"clock": clock, "sleep": clock.advance}


def test_neighbor_on_the_victim_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A neighbor sharing the victim's one target describes it once, the record has
    no target list, and each printed row names the phase's role and pass."""
    described: list[str] = []

    def describe(path: str, template: str) -> TargetInfo:
        described.append(template)
        return target_info(path, template)

    monkeypatch.setattr(prism_bench.runner, "target_info", describe)
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        neighbor=NeighborSpec(
            ranks=1,
            scenario="selftest.sleep",
            params={"sleep_ns": 1000, "ops": 20},
            lead_s=1e-5,
            tail_s=1e-5,
        ),
    )

    record = _run_ranks(tmp_path, 2, 1, job.scenario, job, rank_kwargs=fake_timing)

    assert (described, record["targets"]) == ([str(tmp_path)], None)
    assert capsys.readouterr().out.splitlines()[1:] == [
        "sleep victim quiet_pre  10 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
        "sleep victim contended  10 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
        "sleep neighbor contended  20 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
        "sleep victim quiet_post  10 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
    ]


def test_each_rank_logs_the_stages_of_its_role(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """In a neighbor job the victim sets up, verifies, and tears down in each of
    its three passes, and the neighbor once."""
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10, "duration_s": 1e-4},
        target=str(tmp_path),
        ranks=2,
        repeat_index=0,
        neighbor=NeighborSpec(ranks=1, scenario="selftest.sleep", params={"ops": 10}),
    )

    _run_ranks(tmp_path, 2, 1, job.scenario, job, rank_kwargs=fake_timing)

    err = capsys.readouterr().err.splitlines()
    starts = {
        stage: [err.count(f"prism: rank {r} {stage} start") for r in (0, 1)]
        for stage in ("setup", "verify", "teardown")
    }
    assert starts == {"setup": [3, 1], "verify": [3, 1], "teardown": [3, 1]}


def test_record_keeps_the_target_list_as_given(tmp_path: Path) -> None:
    """A job on the list [a, b, a] records that list in `target_list` and each
    path once in `targets`."""
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    os.mkdir(a)
    os.mkdir(b)
    job = JobSpec(
        job_id="0123456789ab",
        scenario="selftest.sleep",
        params={"sleep_ns": 1000, "ops": 10},
        target=[a, b, a],
        ranks=3,
        repeat_index=0,
    )

    record = _run_ranks(
        tmp_path, 3, 1, job.scenario, job, target=job.target, rank_kwargs=fake_timing
    )

    assert (record["target_list"], [t["path"] for t in record["targets"]]) == (
        [a, b, a],
        [a, b],
    )


def test_node_sweep_rows_name_their_nodes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each printed row of a node-sweep phase names the nodes that ran it."""
    params = {"sleep_ns": 1000, "ops": 10, "node_sweep": 2}

    _run_ranks(tmp_path, 3, 1, "selftest.sleep", params=params, rank_kwargs=fake_timing)

    assert capsys.readouterr().out.splitlines()[1:] == [
        "sleep nodes 0,1  20 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
        "sleep nodes 2  10 ops  0 bytes  0.00 GB/s  0.00 GiB/s",
    ]


class LaggedPartScenario(DeferredCloseScenario):
    """Rank r merges one 10 ns op from an agent part that started `lags[r]` ns after
    `t0`, or times the op itself when that is None."""

    name: ClassVar[str] = "test.lagged_part"
    lags: ClassVar[tuple[int | None, ...]] = (1_000, 5_000, 3_000)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        lag = self.lags[ctx.rank.rank]
        if lag is None:
            with rec.op(0):
                ctx.sleep(10)
            return
        ctx.sleep(10)
        t0 = rec.t0_ns
        latencies = array("q", [10])
        rec.merge(
            RankPhase(
                ctx.rank.rank,
                phase.name,
                phase.kind,
                t0,
                t0 + 10,
                bytes=0,
                ops=1,
                latencies_ns=latencies,
                start_lag_ns=lag,
                op_ends_ns=(10,),
            )
        )


class PartlyLaggedScenario(LaggedPartScenario):
    name: ClassVar[str] = "test.partly_lagged"
    lags: ClassVar[tuple[int | None, ...]] = (1_000, 5_000, None)


@pytest.mark.parametrize(
    ("scenario", "skew_bound_ns"),
    [
        # The fake clocks agree, so the lag spread of 5,000 - 1,000 ns is the bound.
        pytest.param(LaggedPartScenario, 4_000, id="every_rank"),
        pytest.param(PartlyLaggedScenario, 0, id="one_rank_without"),
    ],
)
def test_skew_bound_counts_start_lags_only_from_every_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[LaggedPartScenario],
    skew_bound_ns: int,
) -> None:
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")

    record = _run_ranks(tmp_path, 3, 1, scenario.name, rank_kwargs=fake_timing)

    [phase] = record["phases"]
    assert phase["skew_bound_ns"] == skew_bound_ns


class LateStatScenario(StatScenario):
    """`metadata.stat` whose rank 0 spends 5 ms more in setup than the others, as a
    rank that the agreement reaches last does."""

    name: ClassVar[str] = "test.late_stat"

    def setup(self, ctx: RunContext, params: StatParams) -> None:
        super().setup(ctx, params)
        if ctx.rank.rank == 0:
            ctx.sleep(5_000_000)


class LateReadScenario(DataRead):
    """`data.read` whose rank 0 spends 5 ms more in setup than the others."""

    name: ClassVar[str] = "test.late_read"

    def setup(self, ctx: RunContext, params: DataReadParams) -> None:
        super().setup(ctx, params)
        if ctx.rank.rank == 0:
            ctx.sleep(5_000_000)


@pytest.mark.parametrize(
    ("offsets", "expected"),
    [
        ((0, -7), {0: 1_000_060, 1: 1_000_053}),
        ((0, -7, 19, -23), {0: 1_000_060, 1: 1_000_053, 2: 1_000_079, 3: 1_000_037}),
    ],
)
def test_release_sends_one_instant_per_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offsets: tuple[int, ...],
    expected: dict[int, int],
) -> None:
    frames = rank0_frames(monkeypatch)
    world = len(offsets)
    slept: dict[int, int] = {}

    def rank_main(rank: int, rdzv: str) -> int:
        layout = prism_bench.runner._job_layout(
            "selftest.sleep",
            str(tmp_path),
            {},
            {
                "PRISM_RANK": str(rank),
                "PRISM_WORLD_SIZE": str(world),
                "PRISM_RDZV": rdzv,
            },
            None,
        )
        comm = connect(layout.rank)
        clock = FakeClock(10**15)
        ctx = RunContext(layout.rank, comm, clock, clock.advance, tmp_path, "r")
        cal = Calibration(30, 0, 0, offsets if rank == 0 else (), ())
        try:
            prism_bench.runner._await_release(layout, ctx, cal)
            slept[rank] = clock.now_ns() - 10**15
        finally:
            comm.close()
        return 0

    run_thread_ranks(world, rank_main)
    assert slept == expected
    [frame] = frames[1]
    assert len(frame) == 55


@pytest.mark.parametrize("world", [2, 4])
def test_step_sends_equal_results_once(
    monkeypatch: pytest.MonkeyPatch, world: int
) -> None:
    frames = rank0_frames(monkeypatch)

    def body(comm: Comm, rank: int) -> list[None]:
        view = RankContext(rank, world, rank, world, 0, 1, "env", None, None)
        clock = FakeClock()
        ctx = RunContext(view, comm, clock, clock.advance, Path("/w"), "r")
        return ctx.step(lambda: None)

    assert run_ranks(world, body) == [[None] * world] * world
    _, results = frames[1]
    assert len(results) == 50


def test_step_preserves_json_types_and_copies_each_equal_result() -> None:
    mixed = [1, True, 1.0, None, None]
    numbers = [1, True, 1.0, True, 1]

    def body(
        comm: Comm, rank: int
    ) -> tuple[list[Json], list[Json], list[Json], dict[str, str]]:
        view = RankContext(rank, 5, rank, 5, 0, 1, "env", None, None)
        clock = FakeClock()
        ctx = RunContext(view, comm, clock, clock.advance, Path("/w"), "r")
        return (
            ctx.step(lambda: mixed[rank]),
            ctx.step(lambda: numbers[rank]),
            ctx.step(lambda: {"items": [1]}),
            ctx.step(lambda: None, lambda _: {"same": "combined"}),
        )

    for got_mixed, got_numbers, copies, combined in run_ranks(5, body):
        assert got_mixed == [1, True, 1.0, None, None]
        assert [type(item) for item in got_mixed] == [
            int,
            bool,
            float,
            type(None),
            type(None),
        ]
        assert got_numbers == [1, True, 1.0, True, 1]
        assert [type(item) for item in got_numbers] == [int, bool, float, bool, int]
        assert copies == [{"items": [1]}] * 5
        assert len({id(item) for item in copies}) == 5
        assert len({id(item["items"]) for item in copies}) == 5
        assert combined == {"same": "combined"}


def test_step_preserves_a_later_result_when_the_first_two_agree() -> None:
    world = 4
    results = [None, None, 1, None]

    def body(comm: Comm, rank: int) -> list[int | None]:
        view = RankContext(rank, world, rank, world, 0, 1, "env", None, None)
        clock = FakeClock()
        ctx = RunContext(view, comm, clock, clock.advance, Path("/w"), "r")
        return ctx.step(lambda: results[rank])

    assert run_ranks(world, body) == [[None, None, 1, None]] * world


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        pytest.param(
            LateStatScenario,
            {"hot": True, "layout": "shared", "files_per_rank": 3},
            id="stat",
        ),
        pytest.param(
            LateReadScenario,
            {"hot": True, "layout": "shared", "files_per_rank": 3, "file_size": [4096]},
            id="read",
        ),
    ],
)
def test_hot_ranks_start_at_one_instant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[StatScenario | DataRead],
    params: dict[str, Any],
) -> None:
    """In hot mode every rank reads `t0` at the instant rank 0 picked, on rank 0's
    clock, so a rank that the agreement reached early waits for the late one."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")

    record = _run_ranks(
        tmp_path, 2, 1, scenario.name, params=params, rank_kwargs=ticking_timing
    )

    [phase] = [p for p in record["phases"] if p["kind"] == "measured"]
    assert phase["start_spread_ns"] < 1_000
    assert phase["skew_bound_ns"] < 1_000


def test_hot_ranks_of_every_group_start_at_one_instant(tmp_path: Path) -> None:
    """With a target list, the aligned start maps each rank's instant by its rank in
    the run, not in its group, so ranks whose clocks sit 10^12 ns apart, as on
    separate nodes, still start together."""
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    os.mkdir(a)
    os.mkdir(b)
    job = JobSpec(
        job_id="0123456789ab",
        scenario=DataRead.name,
        params={"hot": True, "layout": "shared", "file_size": [4096]},
        target=[a, b],
        ranks=4,
        repeat_index=0,
    )

    def offset_timing(rank: int) -> dict[str, Any]:
        clock = TickingClock((3 - rank) * 10**12)
        return {"clock": clock, "sleep": clock.advance}

    record = _run_ranks(
        tmp_path, 4, 2, job.scenario, job, target=job.target, rank_kwargs=offset_timing
    )

    [phase] = [p for p in record["phases"] if p["kind"] == "measured"]
    assert phase["start_spread_ns"] < 1_000
    assert phase["skew_bound_ns"] < 1_000


class TwoPhaseScenario(DeferredCloseScenario):
    """Each rank times one 1 s op in each of two measured phases."""

    name: ClassVar[str] = "test.two_phase"

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [
            PhaseSpec(name, SpanKind.MEASURED, CachePolicy.AS_IS, 1)
            for name in ("first", "second")
        ]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            ctx.sleep(10**9)


class SecondPhaseFailsScenario(TwoPhaseScenario):
    """The last rank fails the second phase, so the run never reaches its end
    calibration."""

    name: ClassVar[str] = "test.second_phase_fails"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if phase.name == "second" and ctx.rank.rank == ctx.rank.world_size - 1:
            raise OSError(errno.EIO, "injected")
        super().run_phase(phase, ctx, params, rec)


@pytest.mark.parametrize(
    ("scenario", "ranks", "code", "quality"),
    [
        # The fake clocks agree, so the skew bound is 0 and the 1 s phase is good.
        pytest.param(TwoPhaseScenario, 2, 0, "good", id="ok"),
        # The kept phase's skew bound assumes no drift, which nothing checked.
        pytest.param(SecondPhaseFailsScenario, 2, 4, "degraded", id="failed"),
        # One rank compares no clocks.
        pytest.param(SecondPhaseFailsScenario, 1, 4, "good", id="failed_one_rank"),
    ],
)
def test_phase_without_end_calibration_is_degraded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[TwoPhaseScenario],
    ranks: int,
    code: int,
    quality: str,
) -> None:
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")

    record = _run_ranks(
        tmp_path, ranks, 1, scenario.name, rank_kwargs=fake_timing, code=code
    )

    first = record["phases"][0]
    assert (first["name"], first["skew_bound_ns"], first["timing_quality"]) == (
        "first",
        0,
        quality,
    )


class SweptRawParams(ParamsBase):
    node_sweep: int


class SweptRawScenario(DeferredCloseScenario):
    """Each rank keeps its rank as the raw tool output of the phase."""

    name: ClassVar[str] = "test.swept_raw"
    Params = SweptRawParams

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        ctx.raw_docs[phase.name] = {"rank": ctx.rank.rank}


def test_raw_output_keeps_its_rank_when_lower_ranks_sit_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `node_sweep` 1 rank 0 sits out the second run of the phase, and rank 1's
    raw output is still saved under rank 1."""
    name = SweptRawScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:SweptRawScenario")
    # The runner allows node_sweep only for the scenarios in this set.
    allowed = prism_bench.runner.PER_RANK_SCENARIOS | {name}
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", allowed)

    record = _run_ranks(tmp_path, 2, 1, name, params={"node_sweep": 1})

    raw_dir = tmp_path / "out" / f"{record['run_id']}-test"
    assert {p.name: json.loads(p.read_text()) for p in raw_dir.iterdir()} == {
        "r0-open.json": {"rank": 0},
        "r1-open.json": {"rank": 1},
    }


def test_node_counters_only_from_nodes_that_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `node_sweep` 1 each run of the phase holds the counters of its one
    node, since a node that sits a run out reads none."""
    name = SweptRawScenario.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:SweptRawScenario")
    allowed = prism_bench.runner.PER_RANK_SCENARIOS | {name}
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", allowed)

    record = _run_ranks(tmp_path, 2, 1, name, params={"node_sweep": 1})

    assert [[n["node"] for n in p["node_counters"]] for p in record["phases"]] == [
        [0],
        [1],
    ]


class SweptLost(DeferredCloseScenario):
    """Under `node_sweep` 1 on two nodes rank 1 runs phase `open` alone in the
    phase's second window, which rank 0 sits out, and there leaves the run as a
    killed process does under `at` "window", or raises EIO under `at` "gather",
    where the test makes it leave as it starts to gather the failed window."""

    name: ClassVar[str] = "test.swept_lost"
    Params = SweptRawParams
    at: ClassVar[str] = "window"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank != 1:
            return
        if self.at == "window":
            drop_rank(ctx.comm)
        raise OSError(errno.EIO, "planted", "x")


@pytest.mark.parametrize("at", ["window", "gather"])
def test_a_window_rank0_sat_out_is_named_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    """Rank 1 is lost in a window of phase `open` that rank 0 sat out, or as rank
    0 gathers that window once it failed with rank 1's EIO. Either way the record
    names `open` as its `failed_phase`, with no readings, since rank 0 read
    none, beside the window rank 0 ran."""
    name = SweptLost.name
    monkeypatch.setitem(REGISTRY, name, f"{__name__}:SweptLost")
    allowed = prism_bench.runner.PER_RANK_SCENARIOS | {name}
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", allowed)
    monkeypatch.setattr(SweptLost, "at", at)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))
    if at == "gather":
        gather_raws = prism_bench.runner._gather_raws

        def leaving(comm: Any, *args: Any) -> Any:
            if comm._rank == 1:
                drop_rank(comm)
            return gather_raws(comm, *args)

        monkeypatch.setattr(prism_bench.runner, "_gather_raws", leaving)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RANK": str(rank),
            "PRISM_LOCAL_RANK": "0",
            "PRISM_LOCAL_WORLD_SIZE": "1",
            "PRISM_RDZV": rdzv,
        }
        params = {"node_sweep": 1}
        return run_job(
            name, str(tmp_path), params, out, environ=environ, prepare_cache=as_is
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (
        codes,
        [(p["name"], p["sweep_nodes"]) for p in record["phases"]],
        record["failed_phase"],
    ) == (
        {0: 4},
        [("open", [0])],
        {"name": "open", "client": [], "node_counters": [], "mount_state": []},
    )


# The pooled p99 of 1 ms is only a diagnostic. Ranks 1 to 3 have offset errors of
# 15, 5, and 10 us, half their smallest round trips.
RTT_MIN = (0, 30_000, 10_000, 20_000)
START = Calibration(0, 10**6, 0, (0, 5_000_000, -3_000_000, 250_000), RTT_MIN)


@pytest.mark.parametrize(
    ("end", "start_lag_ns", "expected"),
    [
        pytest.param(
            Calibration(0, 0, 0, START.offsets_ns, RTT_MIN),
            None,
            (50_000, 75_000),
            id="no-drift",
        ),
        # Rank 1's offset falls 400 ns and rank 3's rises 100 ns, which widens
        # rank 1's latest start and rank 3's earliest by as much.
        pytest.param(
            Calibration(0, 0, 0, (0, 4_999_600, -3_000_000, 250_100), RTT_MIN),
            None,
            (50_250, 75_500),
            id="drift",
        ),
        # Rank 1's end round trip of 50,001 ns gives an error of 25,001 ns, rounded
        # up, so its latest start moves to 76,001 ns.
        pytest.param(
            Calibration(0, 0, 0, START.offsets_ns, (0, 50_001, 10_000, 20_000)),
            None,
            (50_000, 85_001),
            id="slower-end",
        ),
        pytest.param(
            Calibration(0, 0, 0, START.offsets_ns, RTT_MIN),
            [(lag, lag) for lag in (10_000_000, 12_000_000, 10_500_000, 11_000_000)],
            (50_000, 2_075_000),
            id="fio-lag",
        ),
        # Rank 2's IO began between 9 and 10.5 ms after its t0, so the lags spread
        # up to 3 ms.
        pytest.param(
            Calibration(0, 0, 0, START.offsets_ns, RTT_MIN),
            [
                (10_000_000, 10_000_000),
                (12_000_000, 12_000_000),
                (9_000_000, 10_500_000),
                (11_000_000, 11_000_000),
            ],
            (50_000, 3_075_000),
            id="fio-lag-interval",
        ),
        pytest.param(None, None, (50_000, 75_000), id="failed-run"),
    ],
)
def test_phase_skew_known_answer(
    end: Calibration | None,
    start_lag_ns: list[tuple[int, int]] | None,
    expected: tuple[int, int],
) -> None:
    # The four t0 values map to 1,000, 51,000, 1,000, and 1,000 ns on rank 0's
    # clock. Widened by each rank's error, the latest start is rank 1's 66,000 ns
    # and the earliest rank 3's -9,000 ns.
    t0_ns = (1_000, 5_051_000, -2_999_000, 251_000)
    assert phase_skew(t0_ns, START, end, start_lag_ns) == expected


@pytest.mark.parametrize(
    ("ops", "expected"),
    [
        # Rank 1's two 1,750 ns ops end exactly at the 3,500 ns stonewall, which is
        # not exhausted. The straggler ratio is the lower median of the per-rank ops
        # over their min, 2 / 2 in both cases (docs/metrics.md, `stonewall_ns`).
        pytest.param(
            10,
            {
                "per_rank_ops": [4, 2],
                "wall_ns": 4000,
                "exhausted_ranks": 0,
                "straggler_ratio": 1.0,
            },
            id="deadline",
        ),
        pytest.param(
            3,
            {
                "per_rank_ops": [3, 2],
                "wall_ns": 3500,
                "exhausted_ranks": 1,
                "straggler_ratio": 1.0,
            },
            id="exhausted",
        ),
    ],
)
def test_stonewall_across_two_ranks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    ops: int,
    expected: dict[str, Any],
) -> None:
    def rank_clock(rank: int) -> dict[str, Any]:
        # Rank 1's clock starts 1 ms ahead, and between the two calibrations it
        # advances 3,500 ns to rank 0's 4,000 or 3,000, a drift of 500 ns.
        clock = FakeClock(rank * 1_000_000)
        return {"clock": clock, "sleep": clock.advance}

    params = {
        "sleep_ns": 1000,
        "ops": ops,
        "duration_s": 3.5e-06,
        "straggler_rank": 1,
        "straggler_sleep_ns": 750,
    }
    record = _run_ranks(
        tmp_path, 2, 2, "selftest.sleep", params=params, rank_kwargs=rank_clock
    )
    [measured] = record["phases"]
    [path] = (tmp_path / "out").glob("*.json")
    assert capsys.readouterr().out.splitlines() == [
        str(path),
        f"sleep  {measured['ops']} ops  0 bytes  0.00 GB/s  0.00 GiB/s",
    ]
    assert {
        "world_size": record["ranks"]["world_size"],
        "nodes": record["ranks"]["nodes"],
        "skew_bound_ns": record["timing"]["skew_bound_ns"],
        "drift_err_ns": record["timing"]["drift_err_ns"],
        "per_rank_ops": [r["ops"] for r in measured["per_rank"]],
        "stonewall_ns": measured["stonewall_ns"],
        "start_spread_ns": measured["start_spread_ns"],
        "phase_skew_bound_ns": measured["skew_bound_ns"],
        **{k: measured[k] for k in ["wall_ns", "exhausted_ranks", "straggler_ratio"]},
    } == {
        "world_size": 2,
        "nodes": [socket.gethostname()],
        "skew_bound_ns": 0,
        "drift_err_ns": 500,
        "stonewall_ns": 3500,
        # Rank 1's t0 of 1,000,000 maps through its midpoint offset to 250 ns from
        # rank 0's t0 of 0. Its offset lies between the two calibrations' values,
        # so its t0 lies between 0 and 500 ns.
        "start_spread_ns": 250,
        "phase_skew_bound_ns": 500,
        **expected,
    }
    # Rank 0 reads its anchor at its t0, and the phase starts at the earliest rank's
    # early bound, which rank 1's clock error can put up to 500 ns before it. Both
    # times hold whole microseconds.
    early = utc_time(record["started_at"]) - utc_time(measured["started_at"])
    assert timedelta(0) <= early <= timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("ops", "expected"),
    [
        # Rank 0's 2 ops end at 2,000 ns and rank 1's at 3,500 ns, before the
        # 4,000 ns stonewall, so each rank did all its work. As in a fixed-work
        # phase, the ratio compares durations, 3,500 / 2,000, where the op counts
        # read 2 / 2 however slow rank 1 was.
        pytest.param(2, ([(2, 2_000), (2, 3_500)], 2, 1.75, False), id="all-ran-out"),
        # Rank 0 runs out at 3,000 ns while rank 1's third op ends at 5,250 ns,
        # past the stonewall, so the ratio stays the lower median ops over the
        # min, 3 / 3, and the phase is `work exhausted`.
        pytest.param(3, ([(3, 3_000), (3, 5_250)], 1, 1.0, True), id="mixed"),
    ],
)
def test_straggler_ratio_reads_durations_when_every_rank_ran_out(
    tmp_path: Path,
    ops: int,
    expected: tuple[list[tuple[int, int]], int, float, bool],
) -> None:
    """Rank 1's ops take 1,750 ns and rank 0's 1,000 ns under a 4,000 ns
    stonewall. When every rank ran out of work before the stonewall,
    `straggler_ratio` is the duration ratio of a fixed-work phase, and otherwise
    the ops ratio (docs/metrics.md, `exhausted_ranks`)."""
    params = {
        "sleep_ns": 1000,
        "ops": ops,
        "duration_s": 4e-06,
        "straggler_rank": 1,
        "straggler_sleep_ns": 750,
    }
    record = _run_ranks(
        tmp_path, 2, 2, "selftest.sleep", params=params, rank_kwargs=fake_timing
    )
    [measured] = record["phases"]
    per_rank = [(r["ops"], r["duration_ns"]) for r in measured["per_rank"]]
    assert (
        per_rank,
        measured["exhausted_ranks"],
        measured["straggler_ratio"],
        "work exhausted" in phase_caveats(PhaseRecord.model_validate(measured)),
    ) == expected


class DrainedRankScenario(DeferredCloseScenario):
    """A phase with a 3,500 ns stonewall. Rank 0 times ops of 1,000 ns until the
    stonewall. Rank 1 draws index 0 from `op_range` and finds no work, as a
    `coord.claim` rank does when it loses every rename it tries, and returns after
    1,000 ns without opening a span."""

    name: ClassVar[str] = "test.drained_rank"
    draws: ClassVar[bool] = True

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("drain", SpanKind.MEASURED, CachePolicy.AS_IS, 10, 3_500)]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1:
            if self.draws:
                next(op_range(phase.iterations, phase, ctx))
            ctx.sleep(1_000)
            return
        for _ in op_range(phase.iterations, phase, ctx):
            with rec.op(0):
                ctx.sleep(1_000)


class IdleRoleScenario(DrainedRankScenario):
    """`DrainedRankScenario` whose rank 1 never calls `op_range`, as a rank whose
    role has nothing to do in the phase."""

    name: ClassVar[str] = "test.idle_role"
    draws: ClassVar[bool] = False


class TimedRankScenario(DrainedRankScenario):
    """`DrainedRankScenario` whose rank 1 times one op of 1,000 ns without
    `op_range`, as an `agent.session` steady agent times its steps."""

    name: ClassVar[str] = "test.timed_rank"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1:
            with rec.op(0):
                ctx.sleep(1_000)
            return
        super().run_phase(phase, ctx, params, rec)


class RedrainedRankScenario(DrainedRankScenario):
    """`DrainedRankScenario` run as two phases of one name, as a neighbor job's
    victim runs its passes, whose rank 1 draws an index only in the first."""

    name: ClassVar[str] = "test.redrained_rank"

    def __init__(self) -> None:
        self.runs = 0

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return super().phases(params) * 2

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        self.runs += 1
        if ctx.rank.rank == 1 and self.runs > 1:
            ctx.sleep(1_000)
            return
        super().run_phase(phase, ctx, params, rec)


@pytest.mark.parametrize(
    ("scenario", "ops", "exhausted"),
    [
        pytest.param(DrainedRankScenario, 0, [1], id="drew-an-index"),
        pytest.param(IdleRoleScenario, 0, [0], id="no-work"),
        pytest.param(TimedRankScenario, 1, [1], id="op-without-an-index"),
        pytest.param(RedrainedRankScenario, 0, [1, 0], id="index-in-the-first-pass"),
    ],
)
def test_exhausted_ranks_count_only_ranks_that_had_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: type[DrainedRankScenario],
    ops: int,
    exhausted: list[int],
) -> None:
    """Rank 1 ends each phase at 1,000 ns with `ops` ops, before the 3,500 ns
    stonewall. It counts in `exhausted_ranks` only in a phase where it drew an
    index from `op_range` or completed an op, which is when it had work there. Rank
    0's fourth op ends at 4,000 ns, past the stonewall, so it does not count."""
    monkeypatch.setitem(REGISTRY, scenario.name, f"{__name__}:{scenario.__name__}")
    record = _run_ranks(tmp_path, 2, 2, scenario.name, rank_kwargs=fake_timing)
    phases = record["phases"]
    per_rank = [[(r["ops"], r["duration_ns"]) for r in p["per_rank"]] for p in phases]
    assert (per_rank, [p["exhausted_ranks"] for p in phases]) == (
        [[(4, 4_000), (ops, 1_000)]] * len(exhausted),
        exhausted,
    )


class SyncTailScenario(DrainedRankScenario):
    """`DrainedRankScenario` whose ranks each make 2 ops, rank 0's of 1,000 ns and
    rank 1's of 1,500 ns, and then sync for as long again after `rec.end_ops`, as a
    `metadata.create` rank with `fsync_dir` does."""

    name: ClassVar[str] = "test.sync_tail"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        op_ns = 1_000 + 500 * ctx.rank.rank
        for _ in op_range(2, phase, ctx):
            with rec.op(0):
                ctx.sleep(op_ns)
        rec.end_ops()
        ctx.sleep(2 * op_ns)


def test_straggler_ratio_reads_durations_when_a_sync_ends_after_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's ops end at 2,000 ns and rank 1's at 3,000 ns, before the 3,500 ns
    stonewall, so both ran out of work, though rank 1's sync ends at 6,000 ns and
    the phase's `wall_ns` passes the stonewall. As a fixed-work phase, the record's
    `straggler_ratio` is the duration ratio 6,000 / 4,000, where the op counts
    read 2 / 2."""
    monkeypatch.setitem(REGISTRY, SyncTailScenario.name, f"{__name__}:SyncTailScenario")
    record = _run_ranks(tmp_path, 2, 2, SyncTailScenario.name, rank_kwargs=fake_timing)
    [phase] = record["phases"]
    per_rank = [(r["ops"], r["duration_ns"]) for r in phase["per_rank"]]
    assert (
        per_rank,
        phase["wall_ns"],
        phase["exhausted_ranks"],
        phase["straggler_ratio"],
    ) == ([(2, 4_000), (2, 6_000)], 6_000, 2, 1.5)


def test_op_range_marks_the_phase_when_it_yields_index_0(tmp_path: Path) -> None:
    """Under a stonewall, draining `op_range` of 0 ops and making a generator
    without advancing it leave `ctx.indexed` empty, and the first index of 3 ops
    adds the phase's name."""
    rank = RankContext.resolve({})
    ctx = RunContext(rank, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r")
    phase = PhaseSpec("drain", SpanKind.MEASURED, CachePolicy.AS_IS, 3, 3_500)
    drained = list(op_range(0, phase, ctx))
    after_drain = set(ctx.indexed)
    ops = op_range(3, phase, ctx)
    before_next = set(ctx.indexed)
    first = next(ops)
    assert (drained, after_drain, before_next, first, ctx.indexed) == (
        [],
        set(),
        set(),
        0,
        {"drain"},
    )


def test_phase_starts_at_earliest_rank_early_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rank 1's clock runs 1 ms ahead, measured with a 3 ms error. Its t0 of 1 ms
    # maps to between -3 and 3 ms on rank 0's clock, so the phase starts 3 ms before
    # rank 0's anchor at its own t0, and the server-counter window from there holds
    # every rank's IO. Rank 0's wall read at 2026-01-01 lies between two monotonic
    # reads 2 us apart, so the anchor takes the earlier offset. Both ranks read
    # their wall clock 2 us wide at their clock's 0, rank 1's exact.
    wall_ns = 1_767_225_600 * 10**9
    walls = ((wall_ns - 2_000, wall_ns), (wall_ns - 1_002_000, wall_ns - 1_000_000))
    calibration = Calibration(0, 0, 0, (0, 1_000_000), (0, 6_000_000), walls)
    monkeypatch.setattr(
        prism_bench.runner, "calibrate", lambda comm, clock, domain=None: calibration
    )

    def offset(clock: FakeClock) -> tuple[int, int]:
        return wall_ns - 2_000 - clock.now_ns(), wall_ns - clock.now_ns()

    monkeypatch.setattr(prism_bench.runner, "wall_offset", offset)

    def rank_clock(rank: int) -> dict[str, Any]:
        clock = FakeClock(rank * 1_000_000)
        return {"clock": clock, "sleep": clock.advance}

    params = {"sleep_ns": 1000, "ops": 2, "duration_s": 3.5e-06}
    record = _run_ranks(
        tmp_path, 2, 2, "selftest.sleep", params=params, rank_kwargs=rank_clock
    )

    [measured] = record["phases"]
    assert (record["started_at"], measured["started_at"]) == (
        "2025-12-31T23:59:59.999998Z",
        "2025-12-31T23:59:59.996998Z",
    )
    # The record's clock is rank 0's plus its earlier wall offset, so rank 0's
    # wall clock lies 0 to 2 us after it. Rank 1's offset of 1 ms within 3 ms
    # and its wall offset 1 ms less put its wall clock between 3 ms before and
    # 3.002 ms after it, and both share node 0.
    assert record["timing"]["node_clock_ns"] == [[-3_000_000, 3_002_000]]


@pytest.mark.parametrize(
    ("use_default", "reads", "domains"),
    [
        pytest.param(True, 1, ["k", "k"], id="default"),
        pytest.param(False, 0, [None, None], id="injected"),
    ],
)
def test_runner_uses_one_clock_domain_for_both_calibrations(
    use_default: bool,
    reads: int,
    domains: list[str | None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_count = 0
    seen: list[str | None] = []

    def clock_domain() -> str:
        nonlocal read_count
        read_count += 1
        return "k"

    def track(comm: Comm, clock: Clock, *, domain: str | None = None) -> Calibration:
        seen.append(domain)
        return calibrate(comm, clock, domain=domain)

    monkeypatch.setattr(prism_bench.runner, "clock_domain", clock_domain)
    monkeypatch.setattr(prism_bench.runner, "calibrate", track)
    clock = FakeClock()
    _run_ranks(
        tmp_path,
        1,
        1,
        "selftest.sleep",
        params=_SLEEP_1US,
        rank_kwargs=lambda rank: (
            {} if use_default else {"clock": clock, "sleep": clock.advance}
        ),
    )
    assert (read_count, seen) == (reads, domains)


@pytest.mark.parametrize(
    "domain", [pytest.param("k", id="shared"), pytest.param(None, id="unknown")]
)
def test_one_clock_domain_records_exact_spreads(
    domain: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.runner, "clock_domain", lambda: domain)
    record = _run_ranks(tmp_path, 2, 2, "selftest.sleep", params=_SLEEP_1US)
    timing = record["timing"]
    if domain is None:
        assert timing["rtt_p99_ns"] > 0
        assert timing["skew_bound_ns"] > timing["barrier_spread_ns"]
    else:
        assert timing["rtt_p99_ns"] == 0
        assert timing["skew_bound_ns"] == timing["barrier_spread_ns"]
        assert timing["drift_err_ns"] == 0
        [phase] = record["phases"]
        assert phase["skew_bound_ns"] == phase["start_spread_ns"]


def test_non_utf8_boot_id_uses_separate_clock_domains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank with an undecodable boot ID forms its own clock domain.
    Both ranks succeed and the record reports a nonzero round-trip p99.
    """
    boot = tmp_path / "boot_id"
    boot.write_bytes(b"\xff\xfe\n")
    monkeypatch.setattr(context, "BOOT_ID", boot)
    out = tmp_path / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        env = {"PRISM_RANK": str(rank), "PRISM_WORLD_SIZE": "2", "PRISM_RDZV": rdzv}
        return run_job("selftest.sleep", str(tmp_path), _SLEEP_1US, out, environ=env)

    codes = run_thread_ranks(2, rank_main)
    records = [json.loads(path.read_text()) for path in out.glob("*.json")]
    assert (
        codes,
        [
            (record["status"], record["error"], record["timing"]["rtt_p99_ns"] > 0)
            for record in records
        ],
    ) == ({0: 0, 1: 0}, [("ok", None, True)])


def test_node_clock_spans_both_calibrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One rank reads its wall clock 2 us wide at the start calibration and
    5 ms further ahead at the end calibration. The record's clock is its clock
    plus the earlier wall offset at its anchor, so the node's wall clock lies
    0 to 2 us after the record's at the start and 5 to 5.002 ms after it at
    the end, and `node_clock_ns` spans both."""
    wall_ns = 1_767_225_600 * 10**9
    start = Calibration(0, 0, 0, (0,), (0,), ((wall_ns - 2_000, wall_ns),))
    end_walls = ((wall_ns + 4_998_000, wall_ns + 5_000_000),)
    calibrations = iter([start, Calibration(0, 0, 0, (0,), (0,), end_walls)])
    monkeypatch.setattr(
        prism_bench.runner,
        "calibrate",
        lambda comm, clock, domain=None: next(calibrations),
    )

    def offset(clock: FakeClock) -> tuple[int, int]:
        return wall_ns - 2_000 - clock.now_ns(), wall_ns - clock.now_ns()

    monkeypatch.setattr(prism_bench.runner, "wall_offset", offset)

    def rank_clock(rank: int) -> dict[str, Any]:
        clock = FakeClock(0)
        return {"clock": clock, "sleep": clock.advance}

    params = {"sleep_ns": 1000, "ops": 2, "duration_s": 3.5e-06}
    record = _run_ranks(
        tmp_path, 1, 1, "selftest.sleep", params=params, rank_kwargs=rank_clock
    )
    assert record["timing"]["node_clock_ns"] == [[0, 5_002_000]]


class SlowOpsScenario(DeferredCloseScenario):
    """Rank r runs 20 ops on files `f0` to `f19` that take `BASE_NS[r] + i` ns on
    its fake clock, except that rank 0's op on `f7` takes 1 s. Rank 1's first
    tries of `f3` and `f10` raise EIO after 5,000 ns and ESTALE after 100 ns, and
    each is retried. Rank 0's paths lie below the target, but `f4` has no path,
    and the other ranks' lie elsewhere."""

    name: ClassVar[str] = "test.slow_ops"
    BASE_NS: ClassVar[tuple[int, ...]] = (1000, 1000, 0)
    errors: ClassVar[dict[int, tuple[int, int]]] = {
        3: (errno.EIO, 5_000),
        10: (errno.ESTALE, 100),
    }

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("stat", SpanKind.MEASURED, CachePolicy.AS_IS, 20)]

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        clock, rank = ctx.clock, ctx.rank.rank
        assert isinstance(clock, FakeClock)
        root = ctx.target / "data" if rank == 0 else ctx.target.parent / "elsewhere"
        for i in range(phase.iterations):
            path = None if (rank, i) == (0, 4) else f"{root}/r{rank}-f{i}"
            if rank == 1 and i in self.errors:
                code, ns = self.errors[i]
                with suppress(OSError), rec.op(0, path):
                    clock.advance(ns)
                    raise OSError(code, os.strerror(code))
            with rec.op(0, path):
                clock.advance(10**9 if (rank, i) == (0, 7) else self.BASE_NS[rank] + i)


def test_slow_ops_and_errno_counts_in_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 keeps the 32 slowest of the ranks' 16 each, slowest first and of
    equal latencies the lower rank first, so none of rank 2's fastest ops, with
    each path relative to the target when below it and each start on the wall
    clock of the phase's `started_at`, and sums the errno counts. The calibration and wall clock are those of
    `test_phase_starts_at_earliest_rank_early_bound`, with rank 2's clock exact."""
    monkeypatch.setitem(REGISTRY, SlowOpsScenario.name, f"{__name__}:SlowOpsScenario")
    wall_ns = 1_767_225_600 * 10**9
    walls = ((wall_ns, wall_ns),) * 3
    calibration = Calibration(
        0, 0, 0, (0, 1_000_000, 2_000_000), (0, 6_000_000, 0), walls
    )
    monkeypatch.setattr(
        prism_bench.runner, "calibrate", lambda comm, clock, domain=None: calibration
    )

    def offset(clock: FakeClock) -> tuple[int, int]:
        return wall_ns - 2_000 - clock.now_ns(), wall_ns - clock.now_ns()

    monkeypatch.setattr(prism_bench.runner, "wall_offset", offset)

    def rank_clock(rank: int) -> dict[str, Any]:
        clock = FakeClock(rank * 1_000_000)
        return {"clock": clock, "sleep": clock.advance}

    record = _run_ranks(tmp_path, 3, 3, SlowOpsScenario.name, rank_kwargs=rank_clock)

    [phase] = record["phases"]
    ops = phase["slow_ops"]
    elsewhere = tmp_path.parent / "elsewhere"
    assert phase["started_at"] == "2025-12-31T23:59:59.996998Z"
    # Rank 0's op 7 starts 7 * 1000 + 21 ns after its t0, the wall anchor less
    # 2 us. Rank 1's op 3 starts 1000 + 1001 + 1002 ns after its t0, which maps
    # to 3 ms before rank 0's.
    assert ops[:2] == [
        {
            "rank": 0,
            "op_index": 7,
            "latency_ns": 10**9,
            "started_at": "2026-01-01T00:00:00.000005Z",
            "path": "data/r0-f7",
            "errno": None,
        },
        {
            "rank": 1,
            "op_index": 3,
            "latency_ns": 5_000,
            "started_at": "2025-12-31T23:59:59.997001Z",
            "path": f"{elsewhere}/r1-f3",
            "errno": "EIO",
        },
    ]
    # Rank 1's retries shift its later spans: f4 to f9 are spans 5 to 10, the
    # ESTALE try of f10 is span 11, and f10 to f19 are spans 12 to 21.
    rank1_span = {i: i + 2 if i >= 10 else i + 1 for i in range(5, 20)}
    assert [(op["rank"], op["op_index"], op["latency_ns"]) for op in ops[2:]] == [
        *(
            (r, span, 1000 + i)
            for i in range(19, 4, -1)
            for r, span in ((0, i), (1, rank1_span[i]))
            if (r, i) != (0, 7)
        ),
        (0, 4, 1004),
    ]
    assert ops[-1]["path"] is None
    assert phase["errno_counts"] == {"EIO": 1, "ESTALE": 1}
    assert phase["ops"] == 60


class SteppedClock:
    def __init__(self, readings: Sequence[int]) -> None:
        self._readings = iter(readings)

    def now_ns(self) -> int:
        return next(self._readings)


def test_wall_offset_keeps_the_narrowest_read(monkeypatch: pytest.MonkeyPatch) -> None:
    # Five wall reads lie between monotonic reads 50, 10, 3, 20, and 7 ns apart.
    # The third reads 3,000 ns between 200 and 203 ns.
    walls = iter([1000, 2000, 3000, 4000, 5000])
    monkeypatch.setattr(
        "prism_bench.clock.time", SimpleNamespace(time_ns=lambda: next(walls))
    )
    clock = SteppedClock([0, 50, 100, 110, 200, 203, 300, 320, 400, 407])
    assert wall_offset(clock) == (2797, 2800)


@pytest.mark.parametrize("call", ["scandir", "unlink", "rmdir"])
def test_remove_tree_stale_handle(
    call: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "w"
    root.mkdir()
    (root / "f").touch()
    real = getattr(os, call)

    def removed_elsewhere(path: Any) -> Any:
        # Another NFS client removed `path` first, so this client sees ESTALE.
        if call == "scandir":
            os.unlink(root / "f")
            os.rmdir(root)
        else:
            real(path)
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(path))

    monkeypatch.setattr(os, call, removed_elsewhere)

    prism_bench.runner.remove_tree(root)

    assert os.listdir(tmp_path) == []


def _prepare_threads(monkeypatch: pytest.MonkeyPatch, threads: int) -> None:
    """Make `pmap` run `threads` threads after its first call, whether or not that
    call waited, or no thread for 1."""
    monkeypatch.setattr(cache, "PREPARE_MAX_THREADS", threads)
    monkeypatch.setattr(cache, "WAIT_NS", -(10**9))
    monkeypatch.setattr(cache, "PROBE_CALLS", 1)


def _tree(root: Path, files: int) -> dict[str, int]:
    """Write `files` files of seeded sizes in nested directories under `root`,
    beside a symlink to a file and one to a directory, which a walk does not
    follow, and return each regular file's path and size."""
    rng = random.Random(7)
    made = {}
    for i in range(files):
        where = root / f"d{i % 7}" / f"e{i % 13}" / (f"f{i % 3}" if i % 2 else "")
        where.mkdir(parents=True, exist_ok=True)
        path = where / f"x{i}"
        size = rng.choice([0, 1, 4095, 4096, 9000])
        path.write_bytes(b"\x01" * size)
        made[str(path)] = size
    (root / "link").symlink_to(next(iter(made)))
    (root / "dirlink").symlink_to(root / "d0")
    return made


def _logged_calls(monkeypatch: pytest.MonkeyPatch) -> Counter[tuple[str, str]]:
    """Count each `scandir`, `stat`, and `open` from now on by call and path."""
    calls: Counter[tuple[str, str]] = Counter()
    lock = threading.Lock()
    for name in ("scandir", "stat", "open"):
        real = getattr(os, name)

        def logged(
            path: Any, *rest: Any, _n: str = name, _r: Any = real, **kw: Any
        ) -> Any:
            with lock:
                calls[_n, str(path)] += 1
            return _r(path, *rest, **kw)

        monkeypatch.setattr(os, name, logged)
    return calls


def test_threaded_preparation_makes_the_calls_of_a_serial_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workdir walk, the size stats, and the residency measurement give the
    same files, sizes, and cache block, from the same calls on the same paths,
    with 8 threads as with none, over a tree of more than `SAMPLE_FILES` files,
    here 256."""
    root = tmp_path / "w"
    made = _tree(root, 300)
    runs = []
    for threads in (1, 8):
        monkeypatch.setattr(cache, "SAMPLE_FILES", 256)
        _prepare_threads(monkeypatch, threads)
        calls = _logged_calls(monkeypatch)
        try:
            files, unread, missing_walk = prism_bench.runner._regular_files(root)
            sizes, missed, missing_stats = prism_bench.runner._stat_sizes(files)
            info = prepare(
                CachePolicy.AS_IS, files, [n for n in sizes if n is not None]
            ).cache
        finally:
            monkeypatch.undo()
        runs.append(
            (files, sizes, unread, missed, info, calls, missing_walk, missing_stats)
        )
    serial, threaded = runs
    dirs = {str(root), *(d for d, _, _ in os.walk(root) if d != str(root))}
    listed = {path for call, path in serial[5] if call == "scandir"}
    assert threaded == serial
    assert serial[:4] == (sorted(made), [made[f] for f in sorted(made)], None, None)
    assert (listed, serial[4].sample_files) == (dirs, 176)
    assert serial[6:] == ({}, {})


def _serial_walk(root: Path) -> tuple[list[str], str | None]:
    """Return the regular files under `root` and the first listing error, as the
    runner's walk did before it listed on threads."""

    def walk(path: str | Path) -> Iterator[os.DirEntry[str]]:
        for entry in list(os.scandir(path)):
            if entry.is_dir(follow_symlinks=False):
                yield from walk(entry.path)
            yield entry

    try:
        files = (e.path for e in walk(root) if e.is_file(follow_symlinks=False))
        return sorted(files), None
    except OSError as err:
        return [], f"listdir of {err.filename} raised {errno.errorcode[err.errno or 0]}"


def test_threaded_walk_reports_the_error_a_serial_walk_meets_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every `s` and the top directory that `scandir` lists last fail to list, so a
    walk that took the first error by depth would name that top directory, and a
    serial walk names the `s` under the top directory listed first."""
    for i in range(100):
        (tmp_path / f"d{i:03d}" / "s").mkdir(parents=True)
        (tmp_path / f"d{i:03d}" / "s" / "x").write_bytes(b"x")
    order = [e.name for e in os.scandir(tmp_path)]
    real = os.scandir

    def scandir(path: Any) -> Any:
        if str(path).endswith(("/s", f"/{order[-1]}")):
            raise OSError(errno.ESTALE, "planted", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    want = _serial_walk(tmp_path)
    _prepare_threads(monkeypatch, 8)
    files, unread, absent = prism_bench.runner._regular_files(tmp_path)
    assert absent == {}
    assert ((files, unread), want) == (
        want,
        ([], f"listdir of {tmp_path}/{order[0]}/s raised ESTALE"),
    )


class _FailingEntry:
    """A `DirEntry` whose `is_dir` or `is_file` raises ESTALE, as one of type
    DT_UNKNOWN does when the lstat behind the test meets a replaced file."""

    def __init__(self, entry: os.DirEntry[str], fails: str) -> None:
        self.path, self.name = entry.path, entry.name
        self._entry, self._fails = entry, fails

    def _test(self, name: str, follow_symlinks: bool) -> bool:
        if name == self._fails:
            raise OSError(errno.ESTALE, "planted", self.path)
        result: bool = getattr(self._entry, name)(follow_symlinks=follow_symlinks)
        return result

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._test("is_dir", follow_symlinks)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._test("is_file", follow_symlinks)


@pytest.mark.parametrize(
    ("fails", "want"),
    [
        # The entry's is_dir fails, which a walk that read it as False would miss.
        pytest.param("is_dir", "a", id="is_dir"),
        # The entry is a directory whose is_file fails and whose own subdirectory
        # fails to list: a serial walk descends first and meets the listing.
        pytest.param("is_file", "a/s", id="is_file-after-descent"),
    ],
)
def test_threaded_walk_reports_an_entry_test_error_as_a_serial_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: str, want: str
) -> None:
    (tmp_path / "a" / "s").mkdir(parents=True)
    (tmp_path / "a" / "x").write_bytes(b"x")
    real = os.scandir

    def scandir(path: Any) -> Any:
        if str(path) == f"{tmp_path}/a/s":
            raise OSError(errno.ESTALE, "planted", str(path))
        entries = list(real(path))
        if str(path) == str(tmp_path):
            return [_FailingEntry(e, fails) for e in entries]
        return entries

    monkeypatch.setattr(os, "scandir", scandir)
    serial = _serial_walk(tmp_path)
    _prepare_threads(monkeypatch, 8)
    files, unread, absent = prism_bench.runner._regular_files(tmp_path)
    assert absent == {}
    assert ((files, unread), serial) == (
        serial,
        ([], f"listdir of {tmp_path}/{want} raised ESTALE"),
    )


class WrongThenPeerLost:
    """Rank 0 reads wrong bytes in phase `read`, which it witnesses, raises as
    `VerifyMismatch`, or both, as `mode` says, and rank 1 may drop its hub link
    once rank 0 has read, before the ranks agree on the phase, or under
    `raised-gather-lost` once they agreed, as rank 0 gathers the raw docs."""

    name: ClassVar[str] = "test.wrong_then_peer_lost"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one completed read", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()
    read: ClassVar[threading.Event]
    mode: ClassVar[str]

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if ctx.rank.rank == 1:
            if self.mode in ("lost", "witnessed-lost", "raised-lost"):
                assert self.read.wait(HANG_S), "rank 0 never read"
                drop_rank(ctx.comm)
            with rec.op(0):
                pass
            if self.mode.endswith("-eio"):
                raise OSError(errno.EIO, "planted", "peer")
            return
        with rec.op(3):
            wrong = self.mode not in ("healthy", "lost")
        if self.mode.endswith("promised-eio"):
            promised = not self.mode.startswith("unpromised")
            ctx.witness("rank 0 read a stale file", "close_to_open", promised)
        elif wrong and self.mode != "raised-lost":
            ctx.witness("rank 0 read bad bytes, expected ok!")
        self.read.set()
        if self.mode in ("raised", "raised-lost", "raised-gather-lost"):
            raise VerifyMismatch("rank 0 read bad bytes, expected ok!")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.mode != "healthy":
            raise VerifyMismatch("rank 0 read bad bytes, expected ok!")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def _wrong_then_lost(
    root: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> tuple[dict[int, int], Path, dict[str, Any]]:
    """Run `WrongThenPeerLost` in `mode` on 2 thread ranks under `root`, and return
    the ranks' exit codes, the record's path, and the record."""
    cls = WrongThenPeerLost
    root.mkdir(exist_ok=True)
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "read", threading.Event(), raising=False)
    monkeypatch.setattr(cls, "mode", mode, raising=False)
    if mode == "raised-gather-lost":
        gather_failed = prism_bench.runner._gather_failed

        def lost_in_gather(comm: Any, *rest: Any) -> None:
            if threading.current_thread().name == "rank1":
                drop_rank(comm)
            gather_failed(comm, *rest)

        monkeypatch.setattr(prism_bench.runner, "_gather_failed", lost_in_gather)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            cls.name, str(root), {}, out, environ=environ, prepare_cache=as_is
        )

    codes = run_thread_ranks(2, rank_main)
    [path] = out.glob("*.json")
    return codes, path, json.loads(path.read_text())


@pytest.mark.parametrize(
    ("mode", "codes", "kind"),
    [
        pytest.param("healthy", {0: 0, 1: 0}, None, id="healthy"),
        pytest.param("lost", {0: 4}, "rank_lost", id="loss-only"),
        pytest.param("raised", {0: 4, 1: 4}, "verify_mismatch", id="mismatch-only"),
        pytest.param(
            "raised-gather-lost", {0: 4}, "verify_mismatch", id="agreed-then-lost"
        ),
        pytest.param(
            "witnessed-lost", {0: 4}, "verify_mismatch", id="witness-then-lost"
        ),
        pytest.param("raised-lost", {0: 4}, "verify_mismatch", id="raised-then-lost"),
    ],
)
def test_rank0_keeps_wrong_bytes_it_read_when_a_peer_is_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    codes: dict[int, int],
    kind: str | None,
) -> None:
    """Rank 0 reads wrong bytes, witnessed or raised as `verify_mismatch`, and rank
    1 is lost before the ranks agree on the phase, or after they agreed while rank
    0 gathers the raw docs. Rank 0 judges what it knows itself, so the record
    keeps the mismatch with the loss after it."""
    got, _, record = _wrong_then_lost(tmp_path, monkeypatch, mode)
    error = record["error"]
    assert (got, None if error is None else error["kind"]) == (codes, kind)
    if kind == "verify_mismatch":
        assert error["message"].startswith("rank 0 read bad bytes, expected ok!")
    if mode.endswith("lost") and kind == "verify_mismatch":
        assert error["message"].endswith("; rank 1 also failed, rank_lost: lost rank 1")


def test_a_failed_window_whose_gather_a_loss_cut_keeps_rank0s_readings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ranks agree that phase `read` failed, and rank 1 is lost as rank 0
    gathers what each rank kept of it, so the record names `read` as its
    `failed_phase` with rank 0's own readings, those of node 0."""
    _, _, record = _wrong_then_lost(tmp_path, monkeypatch, "raised-gather-lost")
    failed = record["failed_phase"] or {}
    assert (
        record["phases"],
        failed.get("name"),
        [n["node"] for n in failed.get("node_counters", [])],
        [m["node"] for m in failed.get("mount_state", [])],
    ) == ([], "read", [0], [0])


@pytest.mark.parametrize(
    ("mode", "kind", "message"),
    [
        pytest.param(
            "promised-eio",
            "verify_mismatch",
            "close_to_open violated 1 of 1, first rank 0 read a stale file; rank 1 "
            "also failed, scenario_error: [Errno 5] planted: 'peer'",
            id="promised",
        ),
        pytest.param(
            "unpromised-eio",
            "scenario_error",
            "[Errno 5] planted: 'peer'",
            id="unpromised",
        ),
    ],
)
def test_a_witnessed_violation_fails_a_failed_phase_only_when_promised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, kind: str, message: str
) -> None:
    """Rank 0 witnesses a `close_to_open` violation in a phase that rank 1 fails with
    EIO, so no verify runs. The record keeps the witnessed check either way, and
    the violation fails the run with `verify_mismatch` only when it is promised;
    an unpromised one leaves the phase's failure as it was."""
    _, _, record = _wrong_then_lost(tmp_path, monkeypatch, mode)
    promised = mode == "promised-eio"
    checks = [
        (c["property"], c["promised"], c["checked"], c["violations"])
        for c in record["semantics"]
    ]
    assert (record["error"]["kind"], record["error"]["message"], checks) == (
        kind,
        message,
        [("close_to_open", promised, 1, 1)],
    )


def test_wrong_bytes_before_a_loss_fail_the_plan_after_a_healthy_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The record of a run whose peer was lost after rank 0 witnessed wrong bytes
    leaves the plan failed after a healthy retry."""
    _, failed, record = _wrong_then_lost(tmp_path / "a", monkeypatch, "witnessed-lost")
    _, healthy, _ = _wrong_then_lost(tmp_path / "b", monkeypatch, "healthy")
    assert record["error"]["kind"] == "verify_mismatch"
    judged = judge_attempts(
        tmp_path, WrongThenPeerLost.name, 2, {}, [failed, healthy], capsys
    )
    assert (judged.code, judged.verdict) == (5, "fail")


def test_a_runner_bug_after_a_failure_stays_internal() -> None:
    """A `CollectiveMismatch` met after the ranks agreed on a failure, a runner bug
    that put the ranks out of step, stays the run's kind, exit 70, with the
    failure after it."""
    failure = ErrorInfo(kind=ErrorKind.IO_ERROR, message="EIO planted", rank=1)
    bug = CollectiveMismatch(1, "rank 1 sent gather 4, rank 0 is in broadcast 4")

    lost = outcome({1: failure}, {}, [], frozenset(), error_info(bug, 0))

    assert lost is not None
    assert (lost.kind, lost.message) == (
        ErrorKind.INTERNAL,
        (
            "rank 1 sent gather 4, rank 0 is in broadcast 4; rank 1 also failed, "
            "io_error: EIO planted"
        ),
    )
