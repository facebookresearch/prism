# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Findings in custody. Each judgment that a `Check` makes lands in its rank's
`Store` as it is made, under its pass, stage, and property. A finding of wrong
data that any rank recorded reaches the record and leads it as `verify_mismatch`,
naming that rank, whatever fails after it: a raise on any rank, a failed close,
deferred work, or a lost rank or a collective mismatch once an agreement carried
the finding to rank 0, also when every verify passed, so a healthy retry never
passes the plan (docs/timing-protocol.md, "Findings"). Each run here is a toy
scenario on thread ranks, and the sweep's is `Probe` of
`tests/support/custody.py`."""

import errno
import json
import os
import re
import select
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple

import pytest
from support.custody import (
    BAD_FD,
    STAGES,
    WORLD,
    Call,
    Collectives,
    Later,
    Plant,
    Point,
    Stage,
    findings,
    plan_verdict,
    record_semantics,
    run_probe,
    said,
    unanswered,
    words,
)
from support.fakes import as_is
from support.mounts import rank_mounts
from support.ranks import HANG_S, RankGone, drop_rank, run_thread_ranks
from support.verdicts import Judged, judge_attempts, untimed

import prism_bench.runner
import prism_bench.scenarios.base
from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm, RankLost, TcpHubComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    ScenarioError,
    VerifyMismatch,
)
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.model import JobSpec, NeighborSpec
from prism_bench.record import (
    ErrorInfo,
    Pass,
    Property,
    SemanticsCheck,
    WorkloadInfo,
    write_record,
)
from prism_bench.runner import PrepareCache, run_job
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import (
    Check,
    Json,
    JudgeContext,
    ParamsBase,
    PhaseSpec,
    PropertyCheck,
    RunContext,
    Store,
    VerifyContext,
)
from prism_bench.scenarios.selftest import SleepParams, SleepScenario
from prism_bench.storage.cache import CachePolicy, Prepared
from prism_bench.storage.faults import Fault
from prism_bench.verdict import (
    MARKS,
    Failure,
    Finding,
    Held,
    Kept,
    Kind,
    Tally,
    fold,
    merge,
    outcome,
)


class Toy:
    """One measured phase `read` of one empty op on every rank, and a verify and a
    teardown that do nothing. Each test's subclass plants what it needs."""

    name: ClassVar[str] = "test.toy"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one read", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    healthy: ClassVar[bool] = False

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy],
    world: int,
    healthy: bool = False,
    prepare_cache: PrepareCache = as_is,
) -> tuple[dict[int, int], Path, dict[str, Any]]:
    """Run `cls` on `world` thread ranks under `root`, with its planted faults off
    when `healthy`, preparing each phase's cache with `prepare_cache`, and return
    the exit code of each rank that ended, the record's path, and the record."""
    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "healthy", healthy)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    root.mkdir(exist_ok=True)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            cls.name, str(root), {}, out, environ=environ, prepare_cache=prepare_cache
        )

    codes = run_thread_ranks(world, rank_main)
    [path] = out.glob("*.json")
    return codes, path, json.loads(path.read_text())


def retried(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy],
    world: int,
    failed: Path,
    capsys: pytest.CaptureFixture[str],
) -> Judged:
    """Judge the record `failed` beside a healthy retry of `cls` on `world` ranks,
    as `prism report --plan` does, and return what its reports say."""
    _, healthy, record = run(root / "retry", monkeypatch, cls, world, healthy=True)
    assert record["status"] == "ok"
    return judge_attempts(root, cls.name, world, {}, [failed, healthy], capsys)


def fails_the_plan(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy],
    world: int,
    failed: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[int, str, list[tuple[str, str, str | None]]]:
    """Return the exit code, verdict, and criteria that `retried` gives."""
    judged = retried(root, monkeypatch, cls, world, failed, capsys)
    return judged.code, judged.verdict, judged.criteria


def error(kind: str, message: str, rank: int | None) -> dict[str, Any]:
    """Return a record's `error` block of `kind`, `message`, and `rank`."""
    return {"kind": kind, "message": message, "rank": rank, "capability": None}


class BehindBug(Toy):
    """Rank `witness_rank` witnesses wrong data in the phase, and in verify rank 2
    calls a barrier while the others gather, a bug that puts the ranks out of
    step."""

    name: ClassVar[str] = "test.behind_bug"
    witness_rank: ClassVar[int] = 0

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == self.witness_rank and not self.healthy:
            ctx.witness(f"rank {self.witness_rank} read bad bytes")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and not self.healthy:
            ctx.comm.barrier()
        else:
            ctx.comm.gather(None)


@pytest.mark.parametrize("witness_rank", [0, 1])
def test_a_known_mismatch_leads_a_runner_bug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    witness_rank: int,
) -> None:
    """A collective mismatch in verify, a runner bug, follows the wrong data that a
    rank witnessed in the phase, so the record is that rank's `verify_mismatch`
    and a healthy retry leaves the plan failed."""
    monkeypatch.setattr(BehindBug, "witness_rank", witness_rank)
    _, path, record = run(tmp_path, monkeypatch, BehindBug, 3)
    error = record["error"]
    words = (
        rf"rank {witness_rank} read bad bytes; also failed, internal: rank 0 "
        r"expected frame gather (\d+) and rank 2 sent arrive \1: the ranks called "
        "collectives in different orders"
    )
    matched = re.fullmatch(words, error["message"])
    assert (error["kind"], error["rank"], matched is not None) == (
        "verify_mismatch",
        witness_rank,
        True,
    ), error
    code, verdict, criteria = fails_the_plan(
        tmp_path, monkeypatch, BehindBug, 3, path, capsys
    )
    assert (code, verdict, ("verify", "fail", "verify mismatch") in criteria) == (
        5,
        "fail",
        True,
    )


class PassedOver(Toy):
    """Rank 1 witnesses 3 violations of `atomic_replace` in the phase, promised or
    not as `promised` says, and every verify passes."""

    name: ClassVar[str] = "test.passed_over"
    promised: ClassVar[bool] = True

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 1 and not self.healthy:
            ctx.witness("read bad bytes", "atomic_replace", self.promised, 3)


def _checks(record: dict[str, Any]) -> list[tuple[str, bool, int, int]]:
    return [
        (c["property"], c["promised"], c["checked"], c["violations"])
        for c in record["semantics"]
    ]


def test_a_violation_a_phase_witnessed_fails_a_passing_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A promised violation that a rank witnessed in a phase fails the run at the
    verify step that follows, though every verify passed, as `verify_mismatch`
    in the violation's own words, with its check recorded, so a healthy retry
    leaves the plan failed."""
    _, path, record = run(tmp_path, monkeypatch, PassedOver, 2)
    assert (record["status"], record["error"], _checks(record)) == (
        "failed",
        {
            "kind": "verify_mismatch",
            "message": "atomic_replace violated 3 of 3, first read bad bytes",
            "rank": 1,
            "capability": None,
        },
        [("atomic_replace", True, 3, 3)],
    )
    code, verdict, criteria = fails_the_plan(
        tmp_path, monkeypatch, PassedOver, 2, path, capsys
    )
    assert (code, verdict, ("verify", "fail", "verify mismatch") in criteria) == (
        5,
        "fail",
        True,
    )


def test_an_unpromised_violation_is_recorded_and_fails_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unpromised violation fails no run, and the record still keeps its check
    with the violations witnessed, as a measurement."""
    monkeypatch.setattr(PassedOver, "promised", False)
    codes, _, record = run(tmp_path, monkeypatch, PassedOver, 2)
    assert (codes, record["status"], record["error"], _checks(record)) == (
        {0: 0, 1: 0},
        "ok",
        None,
        [("atomic_replace", False, 3, 3)],
    )


class CheckedViolation(Toy):
    """Rank 1's verify judges one read of `atomic_replace` torn through
    `ctx.check`, and, when `marked`, rank 0's verify records a check of the
    property that counted nothing, promised, as a judge's tally with its mark."""

    name: ClassVar[str] = "test.checked_violation"
    marked: ClassVar[bool] = False

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            torn = ctx.check("verify", "atomic_replace")
            torn.read(b"x", lambda got: "read a torn file")
        if self.marked and ctx.rank.rank == 0:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="atomic_replace",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
            )


@pytest.mark.parametrize(
    ("marked", "codes", "error_", "promised"),
    [
        pytest.param(False, {0: 0, 1: 0}, None, False, id="unmarked"),
        pytest.param(
            True,
            {0: 4, 1: 4},
            error(
                "verify_mismatch",
                "atomic_replace violated 1 of 1, first read a torn file",
                1,
            ),
            True,
            id="marked",
        ),
    ],
)
def test_a_checked_violation_is_promised_only_where_a_finding_marks_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marked: bool,
    codes: dict[int, int],
    error_: dict[str, Any] | None,
    promised: bool,
) -> None:
    """Both ranks mount sshfs, which promises nothing, so a violation that
    `ctx.check` recorded is promised only where a `promised` finding marks its
    property, as `record_semantics` records one. Unmarked, it is only
    recorded and the run passes. Marked, it fails the run in its check's words,
    naming the rank that recorded it."""
    rank_mounts(monkeypatch, ("fuse.sshfs", {}), ("fuse.sshfs", {}))
    monkeypatch.setattr(CheckedViolation, "marked", marked)
    got, _, record = run(tmp_path, monkeypatch, CheckedViolation, 2)
    assert (got, record["error"], _checks(record)) == (
        codes,
        error_,
        [("atomic_replace", promised, 1, 1)],
    )


class TornViolation(PassedOver):
    """Rank 1 witnesses 3 violations of `atomic_replace` in its last teardown,
    promised or not as `promised` says, after every other step passed."""

    name: ClassVar[str] = "test.torn_violation"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            ctx.witness("read bad bytes", "atomic_replace", self.promised, 3)


@pytest.mark.parametrize(
    ("promised", "codes", "status", "error_"),
    [
        pytest.param(
            True,
            {0: 4, 1: 4},
            "failed",
            error(
                "verify_mismatch",
                "atomic_replace violated 3 of 3, first read bad bytes",
                1,
            ),
            id="promised",
        ),
        pytest.param(False, {0: 0, 1: 0}, "ok", None, id="unpromised"),
    ],
)
def test_a_violation_the_last_teardown_witnessed_is_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promised: bool,
    codes: dict[int, int],
    status: str,
    error_: dict[str, Any] | None,
) -> None:
    """The agreement after the last teardown settles what rank 0 holds, so a
    promised violation that a rank witnessed there fails the run in its check's
    words, as one witnessed in verify does, and an unpromised one is only
    recorded. Either way the record keeps its check, and teardown `done`, since
    no teardown raised."""
    monkeypatch.setattr(TornViolation, "promised", promised)
    got, _, record = run(tmp_path, monkeypatch, TornViolation, 2)
    assert (got, record["status"], record["error"], record["teardown"]) == (
        codes,
        status,
        error_,
        "done",
    )
    assert _checks(record) == [("atomic_replace", promised, 3, 3)]


class FailedThenTorn(Toy):
    """Rank 2's phase raises EIO, and rank 1's last teardown, which runs after any
    failure, finds wrong data."""

    name: ClassVar[str] = "test.failed_then_torn"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 2:
            raise OSError(errno.EIO, "planted", "x")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            words = "rank 1 read bad bytes in teardown"
            ctx.check("teardown").read(b"x", lambda got: words)


def test_a_finding_of_the_last_teardown_leads_an_earlier_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong data that the last teardown finds after a failed phase leads the
    record that rank 0 writes again after teardown, with the phase's failure
    after it, as wrong data found before the failure would."""
    codes, _, record = run(tmp_path, monkeypatch, FailedThenTorn, 3)
    message = (
        "rank 1 read bad bytes in teardown; rank 2 also failed, scenario_error: "
        "[Errno 5] planted: 'x'"
    )
    assert (codes, record["error"], record["teardown"]) == (
        {0: 4, 1: 4, 2: 4},
        error("verify_mismatch", message, 1),
        "done",
    )


class Down(NamedTuple):
    """What a rank's last teardown does in `FailedThenTornDown`: `raise`, or take a
    `ctx.step` with every rank whose part raises there (`step`), or record with a
    check of stage `label`, in its step `step`, a `close` that met EIO or a
    `late` wait of `visible_within_timeout`."""

    plant: Literal["raise", "step", "close", "late"]
    step: Literal["release", "teardown"] = "teardown"
    label: str = "teardown"


class FailedThenTornDown(Toy):
    """The run fails before its last teardown: rank 2's phase raises EIO, or rank
    1's setup raises a missing requirement when `skips`. Then rank `downer`'s last
    teardown does what `down` says: it raises EIO, or ENOENT when `skips`, or
    records a close that met EIO, or a wait of `visible_within_timeout` that
    passed its deadline, a property that rank 0's setup marks promised. With
    `lost` set, rank 2 leaves the run as a killed process does in the step of
    the teardown stage that `down` plants in, once rank 0 sets `lost` there, so
    rank 0 met no loss before it. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.failed_then_torn_down"
    downer: ClassVar[int] = 1
    skips: ClassVar[bool] = False
    down: ClassVar[Down] = Down("raise")
    lost: ClassVar[threading.Event | None] = None

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if self.skips and ctx.rank.rank == 1:
            raise RequirementMissing("fio is not on PATH", rank=1)
        if self.down.plant == "late" and ctx.rank.rank == 0:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="visible_within_timeout",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
            )

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 2 and not self.healthy:
            raise OSError(errno.EIO, "phase", "x")

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.down.step == "release":
            self._down(ctx)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.down.step == "teardown":
            self._down(ctx)

    def _down(self, ctx: RunContext) -> None:
        if self.healthy:
            return
        if self.lost is not None and ctx.rank.rank == 0:
            self.lost.set()
        if self.lost is not None and ctx.rank.rank == 2:
            assert self.lost.wait(HANG_S), "rank 0 never reached its last teardown"
            drop_rank(ctx.comm)
        plant, step, label = self.down
        if plant == "step":
            ctx.step(partial(self._raise, ctx.rank.rank))
        elif ctx.rank.rank != self.downer:
            return
        elif plant == "close":
            ctx.check(label).met(Fault("close", "EIO", "/w/f"), step)
        elif plant == "late":
            late = ctx.check(label, "visible_within_timeout")
            late.late("poll 0 saw nothing within 5 s")
        else:
            self._raise(ctx.rank.rank)

    def _raise(self, rank: int) -> Json:
        if rank == self.downer:
            raise OSError(errno.ENOENT if self.skips else errno.EIO, "teardown", "y")
        return None


SKIPPED = error("missing_dependency", "fio is not on PATH", 1)
PHASE_EIO = error("scenario_error", "[Errno 5] phase: 'x'", 2)
CLOSE_NOTE = (
    "also failed, scenario_error: teardown faults: close EIO 1, first teardown: "
    "close of /w/f raised EIO; 0 of 0 files checked"
)
RELEASE_NOTE = (
    "also failed, scenario_error: teardown faults: close EIO 1, first release: "
    "close of /w/f raised EIO; 0 of 0 files checked"
)
LATE_NOTE = (
    "also failed, scenario_error: visible_within_timeout inconclusive, 1 of 1 "
    "timed out, first poll 0 saw nothing within 5 s"
)
EIO_NOTE = "also failed, scenario_error: [Errno 5] teardown: 'y'"
ENOENT_NOTE = "also failed, scenario_error: [Errno 2] teardown: 'y'"


def noted(lead: dict[str, Any], note: str) -> dict[str, Any]:
    """Return the `error` block `lead` with `note` after its message."""
    return {**lead, "message": f"{lead['message']}; {note}"}


@pytest.mark.parametrize(
    ("downer", "skips", "down", "codes", "status", "lead", "teardown"),
    [
        pytest.param(
            1,
            False,
            Down("raise"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 1 {EIO_NOTE}"),
            "failed",
            id="eio-r1",
        ),
        pytest.param(
            0,
            False,
            Down("raise"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 0 {EIO_NOTE}"),
            "failed",
            id="eio-r0",
        ),
        pytest.param(
            0,
            True,
            Down("raise"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {ENOENT_NOTE}"),
            "failed",
            id="skip-r0",
        ),
        pytest.param(
            1,
            False,
            Down("step"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 1 {EIO_NOTE}"),
            "failed",
            id="eio-step-r1",
        ),
        pytest.param(
            0,
            True,
            Down("step", "release"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {ENOENT_NOTE}"),
            "failed",
            id="skip-release-step-r0",
        ),
        pytest.param(
            0,
            True,
            Down("close"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {CLOSE_NOTE}"),
            "done",
            id="skip-fault-r0",
        ),
        pytest.param(
            1,
            False,
            Down("close"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 1 {CLOSE_NOTE}"),
            "done",
            id="eio-fault-r1",
        ),
        pytest.param(
            0,
            True,
            Down("close", "release", "release"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {RELEASE_NOTE}"),
            "done",
            id="skip-release-fault-r0",
        ),
        pytest.param(
            1,
            False,
            Down("close", "teardown", "read"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 1 {CLOSE_NOTE}"),
            "done",
            id="eio-phase-label-fault-r1",
        ),
        pytest.param(
            0,
            True,
            Down("late"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {LATE_NOTE}"),
            "done",
            id="skip-late-r0",
        ),
    ],
)
def test_a_teardown_failure_never_leads_a_failed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    downer: int,
    skips: bool,
    down: Down,
    codes: int,
    status: str,
    lead: dict[str, Any],
    teardown: str,
) -> None:
    """A failure of the last teardown, which runs after the ranks agreed how the
    run ended, never leads that run: a teardown raise on a lower rank leaves rank
    2's phase EIO leading, and rank 0's raise leaves rank 1's skip leading, with
    every rank exiting 3, both failing the record's `teardown`. The raise, raised
    alone or in a step that every rank takes, and a close fault or a timed-out
    wait that a check recorded in the teardown stage, in `release` or
    `teardown`, follows the agreed failure as a note, whatever stage the check
    names."""
    monkeypatch.setattr(FailedThenTornDown, "downer", downer)
    monkeypatch.setattr(FailedThenTornDown, "skips", skips)
    monkeypatch.setattr(FailedThenTornDown, "down", down)
    got, _, record = run(tmp_path, monkeypatch, FailedThenTornDown, 3)
    assert (got, record["status"], record["error"], record["teardown"]) == (
        {0: codes, 1: codes, 2: codes},
        status,
        lead,
        teardown,
    )


LOST_2 = "rank 2 also failed, rank_lost: lost rank 2"
"""The note of the loss of rank 2."""


@pytest.mark.parametrize(
    ("downer", "skips", "down", "codes", "status", "lead"),
    [
        pytest.param(
            0,
            False,
            Down("step"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 0 {EIO_NOTE}"),
            id="step-r0",
        ),
        pytest.param(
            1,
            False,
            Down("step"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 1 {EIO_NOTE}"),
            id="step-r1",
        ),
        pytest.param(
            0,
            False,
            Down("raise"),
            4,
            "failed",
            noted(PHASE_EIO, f"rank 0 {EIO_NOTE}"),
            id="raise-r0",
        ),
        pytest.param(
            0,
            True,
            Down("step", "release"),
            3,
            "skipped",
            noted(SKIPPED, f"rank 0 {ENOENT_NOTE}"),
            id="skip-release-step-r0",
        ),
    ],
)
def test_a_teardown_failure_that_a_loss_keeps_from_every_agreement_is_noted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    downer: int,
    skips: bool,
    down: Down,
    codes: int,
    status: str,
    lead: dict[str, Any],
) -> None:
    """The ranks agree that the run failed before its last teardown, and there
    rank 2 leaves the run, so no agreement carries the raise that rank `downer`
    then meets, alone or in a step that every other rank takes. The raise
    follows the agreed failure as a note, and the loss follows it, whether rank
    0 kept it or rank 1 handed it to rank 0 at the end of the run, and a skipped
    run stays skipped."""
    monkeypatch.setattr(FailedThenTornDown, "downer", downer)
    monkeypatch.setattr(FailedThenTornDown, "skips", skips)
    monkeypatch.setattr(FailedThenTornDown, "down", down)
    monkeypatch.setattr(FailedThenTornDown, "lost", threading.Event())
    got, _, record = run(tmp_path, monkeypatch, FailedThenTornDown, 3)
    assert (got, record["status"], record["error"], record["teardown"]) == (
        {0: codes, 1: codes},
        status,
        noted(lead, LOST_2),
        "failed",
    )


class TornStep(Toy):
    """Rank 1's verify raises EIO, which the ranks agree on. In the last teardown
    every rank takes a step whose part on rank 2 raises EIO, and rank 0 records
    a close of the teardown that met EIO after the step, and with `twice` also
    before it. With `lost`, rank 2 then leaves the run as a killed process does,
    before the meeting after teardown. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.torn_step"
    twice: ClassVar[bool] = False
    lost: ClassVar[bool] = False

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            raise OSError(errno.EIO, "verify", "v")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        me = ctx.rank.rank
        if me == 0 and self.twice:
            ctx.check("teardown").met(Fault("close", "EIO", "/w/f"), "teardown")
        try:
            ctx.step(partial(self._part, me))
        finally:
            if me == 0:
                ctx.check("teardown").met(Fault("close", "EIO", "/w/f"), "teardown")
            if me == 2 and self.lost:
                drop_rank(ctx.comm)

    def _part(self, rank: int) -> Json:
        if rank == 2:
            raise OSError(errno.EIO, "teardown step", "s")
        return None


VERIFY_EIO = "[Errno 5] verify: 'v'"
"""The words of rank 1's verify EIO."""

TORN_STEP = "rank 2 also failed, scenario_error: [Errno 5] teardown step: 's'"
"""The note of rank 2's failed part of a step of the last teardown."""


def test_a_failed_teardown_steps_agreed_failure_is_never_sent_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step of the last teardown fails on rank 2 after the ranks agreed on rank
    1's verify EIO, so every rank raises the failure the step's agreement told,
    rank 0 records a close fault, and rank 2 is lost before the meeting after
    teardown. The record keeps the agreed failure once, with the close fault,
    rank 2's part, and the loss as notes."""
    monkeypatch.setattr(TornStep, "lost", True)
    codes, _, record = run(tmp_path, monkeypatch, TornStep, 3)
    message = f"{VERIFY_EIO}; rank 0 {CLOSE_NOTE}; {TORN_STEP}; {LOST_2}"
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        error("scenario_error", message, 1),
    )


def test_rank_0_words_what_came_after_the_first_failure_it_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's verify EIO is agreed, and in the last teardown rank 0 records a
    close fault before and after a step that fails on rank 2, whose agreement
    tells a failure that holds the first fault. Rank 0 decides the record from
    the first failure it told, with what came after it, so the record counts
    both faults in one note, `close EIO 2`, and names the step's failure once.
    Had rank 0 decided from the step's failure, the record would also name the
    first fault alone, as `close EIO 1`."""
    monkeypatch.setattr(TornStep, "twice", True)
    codes, _, record = run(tmp_path, monkeypatch, TornStep, 3)
    message = f"{VERIFY_EIO}; rank 0 {CLOSE_NOTE}; {TORN_STEP}".replace(
        "close EIO 1", "close EIO 2"
    )
    assert (codes, record["error"]) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", message, 1),
    )


class ReleaseThenTornStep(Toy):
    """Nothing fails before the last release, where rank 1 raises EIO. In the last
    teardown every rank then takes a step whose part on rank 2 raises EIO, and
    rank 2 leaves the run as a killed process does after the step, before the
    meeting after teardown. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.release_then_torn_step"

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            raise OSError(errno.EIO, "release", "r")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        me = ctx.rank.rank
        try:
            ctx.step(partial(self._part, me))
        finally:
            if me == 2:
                drop_rank(ctx.comm)

    def _part(self, rank: int) -> Json:
        if rank == 2:
            raise OSError(errno.EIO, "teardown step", "s")
        return None


def test_a_release_raise_before_a_teardown_steps_agreed_failure_outlives_a_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 1's last release raises EIO, and no agreement has carried that raise
    when the agreement of a step of the same teardown tells rank 2's failed part
    as the run's failure. Rank 2 is then lost before the meeting after
    teardown, so rank 1 hands its raise, which no agreement told, to rank 0 at
    the end of the run. The record keeps the step's failure with rank 1's raise
    and the loss as notes, and ranks 0 and 1 print its words. A meeting after
    teardown that kept no teardown failure of a rank once any failure was told
    would leave rank 1's raise out of both."""
    codes, _, record = run(tmp_path, monkeypatch, ReleaseThenTornStep, 3)
    message = (
        "[Errno 5] teardown step: 's'; rank 1 also failed, scenario_error: "
        f"[Errno 5] release: 'r'; {LOST_2}"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 1: 4},
        error("scenario_error", message, 2),
        [message] * 2,
    )


class LateAfterAgreed(Toy):
    """Rank 0's setup marks `atomic_replace` promised, and rank 2's verify raises
    EIO, which the ranks agree on. Then ranks 0 and 1 each count a wait of
    `atomic_replace` in the last teardown that passed its deadline. Nothing
    fails when `healthy`."""

    name: ClassVar[str] = "test.late_after_agreed"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0 and not self.healthy:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="atomic_replace",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
            )

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and not self.healthy:
            raise OSError(errno.EIO, "verify", "v")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank in (0, 1) and not self.healthy:
            late = ctx.check("teardown", "atomic_replace")
            late.late(f"rank {ctx.rank.rank} poll 0 saw nothing")


def test_each_rank_but_0_words_only_what_came_after_the_last_failure_it_was_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 2's verify EIO is agreed, and then ranks 0 and 1 each count a timed-out
    wait in the last teardown, which the meeting after teardown carries to rank
    0, whose failure it tells every rank. Each rank but 0 decides from that last
    failure, with only what it kept after it, so every rank prints the record's
    words, with the check's two waits in one note. Had rank 1 kept what it held
    when it was told the first failure, it would add its own wait again as a
    note of its own."""
    codes, _, record = run(tmp_path, monkeypatch, LateAfterAgreed, 3)
    message = (
        f"{VERIFY_EIO}; rank 0 also failed, scenario_error: atomic_replace "
        "inconclusive, 2 of 2 timed out, first rank 0 poll 0 saw nothing"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", message, 2),
        [message] * 3,
    )


class AgreedThenFound(Toy):
    """The ranks agree on a failure before the last teardown: rank 1's verify raises
    EIO, or wrong data under `wrong`, and rank 2's counts a wait of
    `visible_within_timeout` that passed its deadline, a property that rank 0's
    setup marks promised, while rank 0's keeps a tally of `judged` polls of it
    that held, or with `skips` rank 1's setup raises a missing requirement. Rank
    0's last teardown then records what `found` names: one more such wait
    (`late`), a tally of that property and one of `atomic_replace`, each of one
    wait that passed its deadline (`tallied`), wrong data (`wrong`), a violation
    of that property (`violated`), a tally of one poll of it that saw the
    violation (`tally-violated`), or nothing (""). Nothing fails when
    `healthy`."""

    name: ClassVar[str] = "test.agreed_then_found"
    skips: ClassVar[bool] = False
    wrong: ClassVar[bool] = False
    judged: ClassVar[int] = 0
    found: ClassVar[str] = ""

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if self.skips and ctx.rank.rank == 1:
            raise RequirementMissing("fio is not on PATH", rank=1)
        if not self.skips and ctx.rank.rank == 0:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="visible_within_timeout",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
            )

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy or self.skips:
            return
        if ctx.rank.rank == 0 and self.judged:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="visible_within_timeout",
                    promised=True,
                    checked=self.judged,
                    violations=0,
                    example=None,
                ),
            )
        if ctx.rank.rank == 1 and self.wrong:
            raise VerifyMismatch("rank 1 read bad bytes in verify")
        if ctx.rank.rank == 1:
            raise OSError(errno.EIO, "verify", "v")
        if ctx.rank.rank == 2:
            ctx.check("verify", "visible_within_timeout").late(
                "rank 2 poll 3 saw nothing"
            )

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy or ctx.rank.rank != 0:
            return
        if self.found == "late":
            late = ctx.check("teardown", "visible_within_timeout")
            late.late("rank 0 poll 0 saw nothing in teardown")
        elif self.found == "tallied":
            for prop in ("visible_within_timeout", "atomic_replace"):
                record_semantics(
                    ctx,
                    SemanticsCheck(
                        property=prop,
                        promised=True,
                        checked=1,
                        violations=0,
                        example=f"{prop} poll 0 saw nothing in teardown",
                        timed_out=1,
                    ),
                )
        elif self.found == "wrong":
            words = "rank 0 read bad bytes in teardown"
            ctx.check("teardown").read(b"x", lambda got: words)
        elif self.found == "violated":
            stale = "rank 0 saw a stale file in teardown"
            ctx.check("teardown", "visible_within_timeout").read(b"x", lambda _: stale)
        elif self.found == "tally-violated":
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="visible_within_timeout",
                    promised=True,
                    checked=1,
                    violations=1,
                    example="rank 0 saw a stale file in teardown",
                ),
            )


TIMED_OUT = (
    "[Errno 5] verify: 'v'; rank 2 also failed, scenario_error: "
    "visible_within_timeout inconclusive, 1 of 1 timed out, first rank 2 poll 3 saw "
    "nothing"
)
"""The words of the failure that rank 1's verify EIO and rank 2's timed-out wait
agree on."""


@pytest.mark.parametrize(
    ("skips", "found", "code", "kind", "message", "rank"),
    [
        pytest.param(False, "", 4, "scenario_error", TIMED_OUT, 1, id="timed-out"),
        pytest.param(
            False,
            "late",
            4,
            "scenario_error",
            f"{TIMED_OUT}; rank 0 also failed, scenario_error: visible_within_timeout "
            "inconclusive, 1 of 1 timed out, first rank 0 poll 0 saw nothing in "
            "teardown",
            1,
            id="timed-out-then-late",
        ),
        pytest.param(
            True,
            "tallied",
            3,
            "missing_dependency",
            "fio is not on PATH; rank 0 also failed, scenario_error: "
            "visible_within_timeout inconclusive, 1 of 1 timed out, first "
            "visible_within_timeout poll 0 saw nothing in teardown; rank 0 also "
            "failed, scenario_error: atomic_replace inconclusive, 1 of 1 timed out, "
            "first atomic_replace poll 0 saw nothing in teardown",
            1,
            id="skipped-then-tallied",
        ),
        pytest.param(
            False,
            "wrong",
            4,
            "verify_mismatch",
            f"rank 0 read bad bytes in teardown; rank 1 also failed, scenario_error: "
            f"{TIMED_OUT}",
            0,
            id="timed-out-then-wrong",
        ),
        pytest.param(
            True,
            "wrong",
            4,
            "verify_mismatch",
            "rank 0 read bad bytes in teardown; rank 1 also failed, "
            "missing_dependency: fio is not on PATH",
            0,
            id="skipped-then-wrong",
        ),
        pytest.param(
            False,
            "violated",
            4,
            "verify_mismatch",
            "visible_within_timeout violated 1 of 2, first rank 0 saw a stale file in "
            f"teardown; rank 1 also failed, scenario_error: {TIMED_OUT}",
            0,
            id="timed-out-then-violated",
        ),
    ],
)
def test_an_agreed_failure_stays_final_past_the_last_teardown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skips: bool,
    found: str,
    code: int,
    kind: str,
    message: str,
    rank: int,
) -> None:
    """The ranks agree that verify failed on rank 1's EIO and rank 2's timed-out
    wait, or that rank 1's setup skipped the run, and rank 0's last teardown then
    records `found`. The agreed failure is final: a timed-out wait or tally of
    the teardown follows it as a note, worded from what the teardown recorded
    alone, and every rank exits with its code, so the skipped run stays skipped.
    Wrong data or a promised violation of the teardown, a certain defect, leads
    with the agreed failure as its note, a violation in the counts of its check
    in the record's `semantics`, and a healthy retry leaves the plan failed."""
    monkeypatch.setattr(AgreedThenFound, "skips", skips)
    monkeypatch.setattr(AgreedThenFound, "found", found)
    codes, _, record = run(tmp_path / "found", monkeypatch, AgreedThenFound, 3)
    defect = kind == "verify_mismatch"
    verdict = None
    if defect:
        _, _, healthy = run(tmp_path / "retry", monkeypatch, AgreedThenFound, 3, True)
        verdict = plan_verdict(tmp_path, [record, healthy], AgreedThenFound.name)
    status = "skipped" if code == 3 else "failed"
    broken = [
        (c["property"], c["promised"], c["violations"], c["checked"], c["timed_out"])
        for c in record["semantics"]
        if c["violations"]
    ]
    assert (
        codes,
        record["status"],
        record["error"],
        record["teardown"],
        verdict,
        broken,
    ) == (
        {0: code, 1: code, 2: code},
        status,
        error(kind, message, rank),
        "done",
        "fail" if defect else None,
        [("visible_within_timeout", True, 1, 2, 1)] if found == "violated" else [],
    )


STALE = "first rank 0 saw a stale file in teardown"
"""The words of the violation that rank 0's last teardown records."""


@pytest.mark.parametrize(
    ("wrong", "judged", "found", "message", "rank", "broken"),
    [
        pytest.param(
            False,
            3,
            "violated",
            f"visible_within_timeout violated 1 of 5, {STALE}; rank 1 also failed, "
            "scenario_error: [Errno 5] verify: 'v'; rank 2 also failed, "
            "scenario_error: visible_within_timeout inconclusive, 1 of 4 timed out, "
            "first rank 2 poll 3 saw nothing",
            0,
            [("visible_within_timeout", True, 1, 5, 1)],
            id="tallied-then-violated",
        ),
        pytest.param(
            False,
            0,
            "tally-violated",
            f"visible_within_timeout violated 1 of 2, {STALE}; rank 1 also failed, "
            f"scenario_error: {TIMED_OUT}",
            0,
            [("visible_within_timeout", True, 1, 2, 1)],
            id="timed-out-then-tally-violated",
        ),
        pytest.param(
            True,
            0,
            "wrong",
            "rank 1 read bad bytes in verify; rank 2 also failed, scenario_error: "
            "visible_within_timeout inconclusive, 1 of 1 timed out, first rank 2 poll "
            "3 saw nothing; rank 0 also failed, verify_mismatch: rank 0 read bad "
            "bytes in teardown",
            1,
            [],
            id="wrong-then-wrong",
        ),
    ],
)
def test_a_defect_after_the_agreed_failure_fails_the_record_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wrong: bool,
    judged: int,
    found: str,
    message: str,
    rank: int,
    broken: list[tuple[str, bool, int, int, int]],
) -> None:
    """The ranks agree that verify failed, and rank 0's last teardown then records
    a certain defect, which fails the record and the plan after a healthy retry.
    A violation of the property that the teardown records, or that a tally of
    the teardown counts, leads with the agreed failure as its note, in the
    counts of its check in the record's `semantics`, which count rank 2's
    timed-out wait of verify, and with `judged` the tally of that many polls
    that rank 0's verify kept before the agreement. Wrong data of the teardown
    follows the wrong data that rank 1's verify raised, which the ranks agreed
    on, as a note, so the agreed failure keeps its place."""
    monkeypatch.setattr(AgreedThenFound, "wrong", wrong)
    monkeypatch.setattr(AgreedThenFound, "judged", judged)
    monkeypatch.setattr(AgreedThenFound, "found", found)
    codes, _, record = run(tmp_path / "found", monkeypatch, AgreedThenFound, 3)
    _, _, healthy = run(tmp_path / "retry", monkeypatch, AgreedThenFound, 3, True)
    verdict = plan_verdict(tmp_path, [record, healthy], AgreedThenFound.name)
    checks = [
        (c["property"], c["promised"], c["violations"], c["checked"], c["timed_out"])
        for c in record["semantics"]
        if c["violations"]
    ]
    assert (codes, record["error"], verdict, checks) == (
        {0: 4, 1: 4, 2: 4},
        error("verify_mismatch", message, rank),
        "fail",
        broken,
    )


@pytest.mark.parametrize("answered", [True, False])
def test_every_rank_ends_with_the_failure_the_last_agreement_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    answered: bool,
) -> None:
    """The ranks agree that rank 1's setup skipped the run, and rank 0's last
    teardown then records wrong data, which leads the failure that the agreement
    after teardown tells every rank. Every rank prints that failure and exits
    with its code, also when rank 0's answer at the end of the run never comes
    (`answered` False), and then each rank but 0 also says that no confirmation
    came."""
    monkeypatch.setattr(AgreedThenFound, "skips", True)
    monkeypatch.setattr(AgreedThenFound, "found", "wrong")
    if not answered:
        unanswered(monkeypatch)
    codes, path, record = run(tmp_path, monkeypatch, AgreedThenFound, 3)
    message = (
        "rank 0 read bad bytes in teardown; rank 1 also failed, "
        "missing_dependency: fio is not on PATH"
    )
    late = (
        "no confirmation within 5 s, PRISM_RDZV_TIMEOUT_S capped at 20 s, that "
        f"rank 0 wrote the record {path}"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 1: 4, 2: 4},
        error("verify_mismatch", message, 0),
        sorted([message] * 3 + ([] if answered else [late] * 2)),
    )


class FailedThenLost(Toy):
    """Rank 0 raises EIO in the step `stage`, its phase or its verify, and rank 2
    leaves the run as a killed process does in the same step, after which rank
    0 meets the loss at the next collective of the step, the barrier after the
    phase or verify's agreement. With `releases`, rank 0's `release`, which it
    then runs alone, raises EIO too. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.failed_then_lost"
    stage: ClassVar[str] = "verify"
    releases: ClassVar[bool] = False

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.releases and ctx.rank.rank == 0 and not self.healthy:
            raise IoError("release EIO")

    def _plant(self, ctx: RunContext, stage: str) -> None:
        if stage != self.stage or self.healthy:
            return
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        if ctx.rank.rank == 0:
            raise OSError(errno.EIO, "planted", "x")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        self._plant(ctx, "phase")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        self._plant(ctx, "verify")


@pytest.mark.parametrize("stage", ["phase", "verify"])
def test_a_survivors_own_failure_leads_the_loss_that_interrupts_its_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Rank 0's own EIO in the step that a lost rank interrupts leads its record,
    with the loss after it, also when the loss meets rank 0 at a collective of
    the step before its agreement."""
    monkeypatch.setattr(FailedThenLost, "stage", stage)
    _, _, record = run(tmp_path, monkeypatch, FailedThenLost, 3)
    assert (record["status"], record["error"]) == (
        "failed",
        error(
            "scenario_error",
            "[Errno 5] planted: 'x'; rank 2 also failed, rank_lost: lost rank 2",
            0,
        ),
    )


@pytest.mark.parametrize("stage", ["phase", "verify"])
def test_a_release_after_a_loss_never_takes_the_place_of_the_failure_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Rank 0's own EIO in the step that a lost rank interrupts leads its record,
    and the EIO of the release that it then runs alone follows it as a note,
    with the loss last, since deciding the loss marks the run ended, so the
    failed release adds no failure to its custody. Without that mark, the failed
    release took the place of rank 0's own failure and led the record."""
    monkeypatch.setattr(FailedThenLost, "stage", stage)
    monkeypatch.setattr(FailedThenLost, "releases", True)
    _, _, record = run(tmp_path, monkeypatch, FailedThenLost, 3)
    assert (record["status"], record["error"], record["teardown"]) == (
        "failed",
        error(
            "scenario_error",
            "[Errno 5] planted: 'x'; rank 0 also failed, io_error: release EIO; rank "
            "2 also failed, rank_lost: lost rank 2",
            0,
        ),
        "failed",
    )


class SkippedThenLost(Toy):
    """Rank 1's setup raises a missing requirement, and rank 2 leaves the run as a
    killed process does in setup, before the agreement that would carry rank 1's
    skip to rank 0. With `kept`, rank 0's setup keeps a tally of
    `atomic_replace`, which no mount promises, and its `release`, which it then
    runs alone, one of `visible_within_timeout`, promised, each of one wait that
    passed its deadline. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.skipped_then_lost"
    kept: ClassVar[bool] = False

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        if ctx.rank.rank == 1:
            raise RequirementMissing("fio is not on PATH", rank=1)
        if self.kept and ctx.rank.rank == 0:
            self._keep(ctx, "atomic_replace", False)

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.kept and ctx.rank.rank == 0 and not self.healthy:
            self._keep(ctx, "visible_within_timeout", True)

    def _keep(self, ctx: RunContext, prop: Property, promised: bool) -> None:
        record_semantics(
            ctx,
            SemanticsCheck(
                property=prop,
                promised=promised,
                checked=1,
                violations=0,
                example=f"{prop} poll 0 saw nothing",
                timed_out=1,
            ),
        )


def test_each_survivor_decides_from_its_own_failure_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 decides from its own skip in the step that the loss interrupted, and
    `Comm.finish` carries that skip to rank 0, so it leads the record with the
    loss after it, and every survivor exits 3."""
    codes, _, record = run(tmp_path, monkeypatch, SkippedThenLost, 3)
    assert ({r: codes[r] for r in (0, 1)}, record["status"], record["error"]) == (
        {0: 3, 1: 3},
        "skipped",
        error(
            "missing_dependency",
            "fio is not on PATH; rank 2 also failed, rank_lost: lost rank 2",
            1,
        ),
    )


def test_a_tally_that_timed_out_in_release_after_a_loss_leaves_the_skip_leading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's skip, which a loss kept from every agreement, leads the record, and
    a promised tally of one timed-out wait that rank 0's release kept after the
    loss follows it as a note of the teardown stage, beside a timed-out tally of
    another, unpromised property kept in setup, so every survivor exits 3. The
    record's `semantics` keeps both tallies."""
    monkeypatch.setattr(SkippedThenLost, "kept", True)
    codes, _, record = run(tmp_path, monkeypatch, SkippedThenLost, 3)
    message = (
        "fio is not on PATH; rank 0 also failed, scenario_error: "
        "visible_within_timeout inconclusive, 1 of 1 timed out, first "
        "visible_within_timeout poll 0 saw nothing; rank 2 also failed, rank_lost: "
        "lost rank 2"
    )
    checks = [
        (c["property"], c["promised"], c["violations"], c["checked"], c["timed_out"])
        for c in record["semantics"]
    ]
    assert (codes, record["status"], record["error"], checks) == (
        {0: 3, 1: 3},
        "skipped",
        error("missing_dependency", message, 1),
        [
            ("atomic_replace", False, 0, 1, 1),
            ("visible_within_timeout", True, 0, 1, 1),
        ],
    )


class TimedOutThenLost(Toy):
    """Rank 0's setup marks `visible_within_timeout` promised, rank 1's verify
    raises EIO, rank 2's counts a wait of that property that passed its
    deadline, and rank 3 leaves the run as a killed process does in verify,
    before the agreement that would carry them to rank 0. With `released`, rank
    0's `release`, which it then runs alone, counts one more such wait. Nothing
    fails when `healthy`."""

    name: ClassVar[str] = "test.timed_out_then_lost"
    released: ClassVar[bool] = False

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0 and not self.healthy:
            record_semantics(
                ctx,
                SemanticsCheck(
                    property="visible_within_timeout",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
            )

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if ctx.rank.rank == 1:
            raise OSError(errno.EIO, "verify", "v")
        if ctx.rank.rank == 2:
            late = ctx.check("verify", "visible_within_timeout")
            late.late("rank 2 poll 3 saw nothing")
        if ctx.rank.rank == 3:
            drop_rank(ctx.comm)

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.released and ctx.rank.rank == 0 and not self.healthy:
            late = ctx.check("teardown", "visible_within_timeout")
            late.late("rank 0 poll 0 saw nothing in release")


@pytest.mark.parametrize(("released", "waits"), [(False, 1), (True, 2)])
def test_a_wait_of_release_after_a_loss_never_names_a_timed_out_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, released: bool, waits: int
) -> None:
    """Rank 1's EIO in the verify that a lost rank interrupted leads the record,
    with rank 2's timed-out check of verify and the loss as notes. A wait that
    rank 0's release counts after the loss joins the check's counts, but the
    check keeps rank 2 and its words."""
    monkeypatch.setattr(TimedOutThenLost, "released", released)
    codes, _, record = run(tmp_path, monkeypatch, TimedOutThenLost, 4)
    message = (
        "[Errno 5] verify: 'v'; rank 2 also failed, scenario_error: "
        f"visible_within_timeout inconclusive, {waits} of {waits} timed out, first "
        "rank 2 poll 3 saw nothing; rank 3 also failed, rank_lost: lost rank 3"
    )
    assert (codes, record["status"], record["error"]) == (
        {0: 4, 1: 4, 2: 4},
        "failed",
        error("scenario_error", message, 1),
    )


def lost_at_last_agreement(
    root: Path, monkeypatch: pytest.MonkeyPatch, cls: type[Toy]
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `cls` on 3 thread ranks under `root`, once to count rank 2's calls, and
    once more with rank 2 leaving the run as a killed process does at the gather
    of the last agreement of the first run, and return each ending rank's exit
    code and the record of the second run."""
    clean = Collectives()
    clean.install(monkeypatch)
    run(root / "clean", monkeypatch, cls, 3)
    gathers = [i for i, c in enumerate(clean.calls[2]) if c[:2] == ("gather", True)]
    Collectives(2, drop_at=gathers[-1]).install(monkeypatch)
    codes, _, record = run(root / "lost", monkeypatch, cls, 3)
    return codes, record


class ReleaseFault(Toy):
    """A run that passes until rank 0's `release` records, with a check of stage
    `release`, a close that met EIO. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.release_fault"

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0 and not self.healthy:
            ctx.check("release").met(Fault("close", "EIO", "/w/f"), "release")


def test_a_loss_leads_a_fault_that_a_check_recorded_in_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's release records a close fault in a run that passed until then, and
    rank 2 is lost at the meeting after teardown, which that fault fails. The
    loss leads, and the fault follows it as one of the teardown stage, since the
    faults recorded in `release` or `teardown` follow every other failure."""
    codes, record = lost_at_last_agreement(tmp_path, monkeypatch, ReleaseFault)
    assert (codes, record["error"], record["teardown"]) == (
        {0: 4, 1: 4},
        error("rank_lost", f"lost rank 2; rank 0 {RELEASE_NOTE}", 2),
        "failed",
    )


def test_a_survivors_removal_failure_leads_the_loss_at_its_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 cannot remove the workdir of a run that passed, and rank 2 is lost at
    the agreement on that removal. Rank 0's own failure in the step that the
    loss interrupted leads its record, with the loss after it."""

    def refuse(root: str | Path) -> None:
        raise OSError(errno.EIO, "planted", str(root))

    monkeypatch.setattr(prism_bench.runner, "remove_tree", refuse)
    codes, record = lost_at_last_agreement(tmp_path, monkeypatch, Toy)
    workdir = tmp_path / "lost" / f"prism-{record['run_id']}"
    message = (
        f"cannot remove {workdir}: [Errno 5] planted: '{workdir}'; rank 2 also "
        "failed, rank_lost: lost rank 2"
    )
    assert (codes, record["error"], record["teardown"]) == (
        {0: 4, 1: 4},
        error("io_error", message, 0),
        "failed",
    )


@pytest.mark.parametrize(
    "cls",
    [
        FailedThenTornDown,
        FailedThenLost,
        SkippedThenLost,
        TimedOutThenLost,
        ReleaseFault,
        ReleaseThenTornStep,
    ],
    ids=[
        "torn-down",
        "lost",
        "skipped-lost",
        "timed-out-lost",
        "release-fault",
        "release-torn-step",
    ],
)
def test_the_end_of_run_toys_pass_without_their_plants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[Toy]
) -> None:
    """Each scenario of the controls for the end of a run passes on 3 ranks with
    nothing planted, so each control's failure comes from its plant."""
    codes, _, record = run(tmp_path, monkeypatch, cls, 3, healthy=True)
    assert (codes, record["status"], record["error"], record["teardown"]) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        None,
        "done",
    )


class Eraser(Toy):
    """In verify, rank 1 raises EIO when `raises`, and otherwise rank 0 records a
    promised violation of `atomic_replace` as a judge's tally with its mark. Rank
    0's last teardown then empties every list, dict, and set of its context, as
    scenario code that clears what it can reach would."""

    name: ClassVar[str] = "test.eraser"
    raises: ClassVar[bool] = True

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.raises and ctx.rank.rank == 1:
            raise OSError(errno.EIO, "planted", "x")
        if not self.raises and ctx.rank.rank == 0:
            broke = SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=1,
                violations=1,
                example="read a torn file",
            )
            record_semantics(ctx, broke)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            for value in vars(ctx).values():
                if isinstance(value, list | dict | set):
                    value.clear()


@pytest.mark.parametrize(
    ("raises", "lead", "checks"),
    [
        pytest.param(
            True,
            error("scenario_error", "[Errno 5] planted: 'x'", 1),
            [],
            id="raised",
        ),
        pytest.param(
            False,
            error(
                "verify_mismatch",
                "atomic_replace violated 1 of 1, first read a torn file",
                0,
            ),
            [("atomic_replace", True, 1, 1)],
            id="tallied",
        ),
    ],
)
def test_no_scenario_code_undoes_an_agreed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raises: bool,
    lead: dict[str, Any],
    checks: list[tuple[str, bool, int, int]],
) -> None:
    """A failure that the ranks agreed on in verify, rank 1's raised EIO or rank
    0's tally of a promised violation, still ends the run after rank 0's last
    teardown empties every list, dict, and set of its context, since what rank 0
    holds of every rank's failures and findings lies outside the context and the
    tallies lie in the store, which only grows. The record keeps the failure and
    the check, and both ranks exit 4."""
    monkeypatch.setattr(Eraser, "raises", raises)
    codes, _, record = run(tmp_path, monkeypatch, Eraser, 2)
    assert (codes, record["status"], record["error"], _checks(record)) == (
        {0: 4, 1: 4},
        "failed",
        lead,
        checks,
    )


class DeferredMismatch(Toy):
    """Rank 0's phase queues a judge that raises wrong data, or with `closes` a
    close that raises EIO, by `defer_call` or `defer_next` as `how` says, and
    then raises EIO."""

    name: ClassVar[str] = "test.deferred_mismatch"
    how: ClassVar[str] = "call"
    closes: ClassVar[bool] = False

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank != 0:
            return

        def judge() -> None:
            if self.closes:
                raise IoError("close of n raised EIO")
            raise VerifyMismatch("deferred hash found bad bytes")

        (ctx.defer_call if self.how == "call" else ctx.defer_next)(judge)
        raise OSError(errno.EIO, "planted", "x")


DEFERRED = {
    "kind": "verify_mismatch",
    "message": "deferred hash found bad bytes; rank 0 also failed, scenario_error: "
    "[Errno 5] planted: 'x'",
    "rank": 0,
    "capability": None,
}


@pytest.mark.parametrize("how", ["call", "next"])
def test_deferred_mismatch_after_phase_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Wrong data that a deferred judge raises behind the phase's own EIO leads
    the record, whichever queue held the judge."""
    monkeypatch.setattr(DeferredMismatch, "how", how)
    _, _, record = run(tmp_path, monkeypatch, DeferredMismatch, 1)
    assert record["error"] == DEFERRED


@pytest.mark.parametrize("how", ["call", "next"])
def test_a_deferred_close_behind_a_phase_error_joins_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A close that fails in work the phase deferred, behind the phase's own EIO,
    joins that EIO as a storage error, so the record keeps both, whichever
    queue held the close."""
    monkeypatch.setattr(DeferredMismatch, "how", how)
    monkeypatch.setattr(DeferredMismatch, "closes", True)
    codes, _, record = run(tmp_path, monkeypatch, DeferredMismatch, 2)
    message = "[Errno 5] planted: 'x'; close of n raised EIO"
    assert (codes, record["error"]) == ({0: 4, 1: 4}, error("io_error", message, 0))


@pytest.mark.parametrize("how", ["call", "next"])
def test_a_deferred_mismatch_behind_a_phase_error_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """On two ranks the agreement on rank 0's EIO carries the mismatch its
    deferred judge raised, which leads the record."""
    monkeypatch.setattr(DeferredMismatch, "how", how)
    codes, _, record = run(tmp_path, monkeypatch, DeferredMismatch, 2)
    assert (codes, record["error"]) == ({0: 4, 1: 4}, DEFERRED)


class PeerRank(Toy):
    """Rank 1 witnesses wrong data in the phase, and rank 0's phase raises EIO."""

    name: ClassVar[str] = "test.peer_rank"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 1:
            ctx.witness("rank 1 read bad bytes")
        if ctx.rank.rank == 0:
            raise OSError(errno.EIO, "planted", "x")


def test_witnessing_rank_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The record names the rank that witnessed the wrong data that leads it."""
    _, _, record = run(tmp_path, monkeypatch, PeerRank, 2)
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": "rank 1 read bad bytes; rank 0 also failed, scenario_error: "
        "[Errno 5] planted: 'x'",
        "rank": 1,
        "capability": None,
    }


class NamedThenLost(Toy):
    """In the phase rank 1 catches wrong data that rank 2 wrote, and in verify rank
    2 drops its hub link."""

    name: ClassVar[str] = "test.named_then_lost"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 1:
            wrong = ScenarioError(
                ErrorKind.VERIFY_MISMATCH, "rank 2 wrote bad bytes", rank=2
            )
            ctx.store._keep_raised(wrong, ctx.rank.rank)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        ctx.comm.gather(None)


def test_a_mismatch_naming_another_rank_keeps_that_rank_past_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong data that one rank caught and that names another rank keeps that rank
    in the record after a loss."""
    codes, _, record = run(tmp_path, monkeypatch, NamedThenLost, 3)
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": "rank 2 wrote bad bytes; rank 2 also failed, rank_lost: lost "
            "rank 2",
            "rank": 2,
            "capability": None,
        },
    )


class CountedNone(Toy):
    """Rank 1 witnesses 3 violations of `atomic_replace` in the phase, and rank 0's
    verify records a check of it that judged 10 events and found none, then
    fails."""

    name: ClassVar[str] = "test.counted_none"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 1:
            ctx.witness("read bad bytes", "atomic_replace", True, 3)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            check = SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=10,
                violations=0,
                example=None,
            )
            record_semantics(ctx, check)
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "verify stalled")


def test_a_violation_verify_counted_none_of_agrees_with_its_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A witnessed violation folds into verify's check of its property, so the
    record's message and its check count the same violations."""
    _, _, record = run(tmp_path, monkeypatch, CountedNone, 2)
    assert (record["error"], _checks(record)) == (
        {
            "kind": "verify_mismatch",
            "message": "atomic_replace violated 3 of 10, first read bad bytes; rank 0 "
            "also failed, scenario_error: verify stalled",
            "rank": 1,
            "capability": None,
        },
        [("atomic_replace", True, 10, 3)],
    )


class LowerWitness(Toy):
    """In verify rank 0 witnesses wrong data and then raises EIO, and rank 1 raises
    wrong data of its own."""

    name: ClassVar[str] = "test.lower_witness"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0:
            ctx.witness("src differs")
            raise OSError(errno.EIO, "planted", "x")
        raise VerifyMismatch("ws differs")


def test_a_witnessed_mismatch_leads_a_higher_ranks_raised_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lower rank's witnessed wrong data leads a higher rank's raised mismatch,
    which follows it, so neither rank's words are lost."""
    _, _, record = run(tmp_path, monkeypatch, LowerWitness, 2)
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": "src differs; rank 1 also failed, verify_mismatch: ws differs; "
        "rank 0 also failed, scenario_error: [Errno 5] planted: 'x'",
        "rank": 0,
        "capability": None,
    }


class Refused(Toy):
    """Rank 1's setup finds no reflink, and rank 2 drops its hub link in
    teardown."""

    name: ClassVar[str] = "test.refused"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1:
            raise RequirementMissing("reflink not supported", capability="reflink")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)


def test_after_loss_keeps_the_failures_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank lost after the ranks agreed on a skip follows it in the message and
    keeps its capability."""
    codes, _, record = run(tmp_path, monkeypatch, Refused, 3)
    assert (codes, record["status"], record["error"]) == (
        {0: 3, 1: 3},
        "skipped",
        {
            "kind": "missing_dependency",
            "message": "reflink not supported; rank 2 also failed, rank_lost: lost "
            "rank 2",
            "rank": 1,
            "capability": "reflink",
        },
    )


class NeighborVictim(SleepScenario):
    """`selftest.sleep` whose group rank 0 raises EIO in its phase number
    `fails_at` of the run, counting from 1, so 2 is the victim's phase of
    `contended` and 3 that of `quiet_post`, and in none when it is None."""

    name: ClassVar[str] = "test.neighbor_victim"
    fails_at: ClassVar[int | None] = None

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        self.runs = getattr(self, "runs", 0) + 1
        if self.runs == self.fails_at and ctx.rank.rank == 0:
            raise OSError(errno.EIO, "planted", "x")


class NeighborWitness(SleepScenario):
    """`selftest.sleep` whose group rank 0 witnesses wrong data in its phase, which
    it runs only in `contended`, when `witnesses`, and raises the same words in
    its verify after the last pass."""

    name: ClassVar[str] = "test.neighbor_witness"
    witnesses: ClassVar[bool] = True

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: SleepParams, rec: Recorder
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        if ctx.rank.rank == 0 and self.witnesses:
            ctx.witness("neighbor read bad bytes")

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        if ctx.rank.rank == 0:
            raise VerifyMismatch("neighbor read bad bytes")


def run_neighbor_job(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails_at: int | None = None,
    victim: type[SleepScenario] = NeighborVictim,
    witnesses: bool = True,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `victim` on ranks 0 and 2 beside `NeighborWitness` on ranks 1 and 3, two
    nodes of two ranks each, with `NeighborVictim` failing in its phase number
    `fails_at` and the neighbor witnessing when `witnesses`, and return the exit
    codes and the record."""
    for cls in (victim, NeighborWitness):
        monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(NeighborVictim, "fails_at", fails_at)
    monkeypatch.setattr(NeighborWitness, "witnesses", witnesses)
    names = {victim.name, NeighborWitness.name}
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", names)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    sleep = {"sleep_ns": 1000, "ops": 2, "tolerance_ns": 10**9}
    job = JobSpec(
        job_id="0123456789ab",
        scenario=victim.name,
        params={**sleep, "duration_s": 1e-3},
        target=str(root),
        ranks=4,
        repeat_index=0,
        neighbor=NeighborSpec(
            ranks=2,
            scenario=NeighborWitness.name,
            params=sleep,
            placement="same_nodes",
            lead_s=1e-4,
            tail_s=1e-4,
        ),
    )
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        clock = FakeClock()
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "4",
            "PRISM_LOCAL_RANK": str(rank % 2),
            "PRISM_LOCAL_WORLD_SIZE": "2",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            job.scenario,
            job.target,
            job.params,
            out,
            environ=environ,
            job=job,
            clock=clock,
            sleep=clock.advance,
            prepare_cache=as_is,
        )

    codes = run_thread_ranks(4, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


@pytest.mark.parametrize(
    ("fails_at", "words"),
    [
        pytest.param(None, "", id="no-victim-failure"),
        pytest.param(
            2,
            "; rank 0 also failed, scenario_error: [Errno 5] planted: 'x'",
            id="victim-fails-in-contended",
        ),
        pytest.param(3, "", id="victim-fails-in-quiet_post"),
    ],
)
def test_a_neighbor_witness_of_contended_fails_its_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails_at: int | None, words: str
) -> None:
    """The neighbor witnesses wrong data in `contended`. The agreement of that pass
    that a victim's failure there ends, or else its verify step, in which only
    the victims verify, holds every rank's findings, so the neighbor's words lead
    the record under the neighbor's rank, with the victim's failure after them
    when it failed in that pass. A victim that would fail in `quiet_post` never
    gets there."""
    codes, record = run_neighbor_job(tmp_path, monkeypatch, fails_at)
    assert (codes, record["error"]) == (
        dict.fromkeys(range(4), 4),
        {
            "kind": "verify_mismatch",
            "message": f"neighbor read bad bytes{words}",
            "rank": 1,
            "capability": None,
        },
    )


def one_rank(root: Path, promises: frozenset[Any] = frozenset()) -> RunContext:
    """Return the context of a run of one rank under `root`, with `promises`."""
    return RunContext(
        RankContext.resolve({}),
        LocalComm(),
        FakeClock(),
        lambda ns: None,
        root,
        "r1",
        promises,
    )


def test_a_check_records_each_judgment_where_it_is_made(tmp_path: Path) -> None:
    """A check records each read it judges, each defect it finds, and each fault
    and late wait it meets in the rank's store, in the order first met, and each
    read once more, of no property, as a read of its stage in the check's unit.
    A fault counts as a violation only where the check's evidence names it, a
    judged read when a read met it and no judged read when a close did, as no
    event where its expected keys name it, and as an unread read or a fault
    otherwise, and a check that judges nothing still names its property with 0
    judged."""
    ctx = one_rank(tmp_path)
    files = ctx.check("verify")
    got = [
        files.read(b"seeded", lambda b: None),
        files.read(b"other", lambda b: f"f1 holds {b!r}"),
        files.read(Fault("open", "EIO", "/w/f2"), lambda b: "never judged", "verify"),
    ]
    met = [files.met(Fault("close", "EIO", "/w/f0"), "verify"), files.met(None)]
    replace = ctx.check(
        "read",
        "atomic_replace",
        evidence=frozenset({"open ENOENT"}),
        expected=frozenset({"stat ESTALE"}),
        unit="lookups",
    )
    replace.read(Fault("open", "ENOENT", "/w/b"), lambda b: None, "reader r1")
    replace.read(Fault("stat", "ESTALE", "/w/b"), lambda b: None, "reader r1")
    replace.late("reader r1 saw no version 3 within 5 s")
    stale = ctx.check("verify", "no_estale", evidence=frozenset({"close ESTALE"}))
    met.append(stale.met(Fault("close", "ESTALE", "/w/b"), "verify"))
    ctx.check("read", "no_estale")
    own, named = findings(ctx.store)
    assert (got, met, list(own.items()), named) == (
        [b"seeded", b"other", None],
        [True, False, True],
        [
            (Finding(None, "verify", "judged", None, ""), Kept(2, "")),
            (Finding(None, "verify", "read", None, "", "files"), Kept(2, "")),
            (Finding(None, "verify", "wrong", None, ""), Kept(1, "f1 holds b'other'")),
            (
                Finding(None, "verify", "unjudged", None, "open EIO"),
                Kept(1, "verify: open of /w/f2 raised EIO"),
            ),
            (
                Finding(None, "verify", "unread", None, "open EIO", "files"),
                Kept(1, "verify: open of /w/f2 raised EIO"),
            ),
            (
                Finding(None, "verify", "fault", None, "close EIO"),
                Kept(1, "verify: close of /w/f0 raised EIO"),
            ),
            (Finding(None, "read", "judged", "atomic_replace", ""), Kept(1, "")),
            (Finding(None, "read", "read", None, "", "lookups"), Kept(1, "")),
            (
                Finding(None, "read", "violation", "atomic_replace", ""),
                Kept(1, "reader r1: open of /w/b raised ENOENT"),
            ),
            (
                Finding(None, "read", "unjudged", "atomic_replace", "stat ESTALE"),
                Kept(1, "reader r1: stat of /w/b raised ESTALE"),
            ),
            (
                Finding(None, "read", "late", "atomic_replace", ""),
                Kept(1, "reader r1 saw no version 3 within 5 s"),
            ),
            (Finding(None, "verify", "judged", "no_estale", ""), Kept(0, "")),
            (
                Finding(None, "verify", "violation", "no_estale", ""),
                Kept(1, "verify: close of /w/b raised ESTALE"),
            ),
            (Finding(None, "read", "judged", "no_estale", ""), Kept(0, "")),
            (Finding(None, "read", "read", None, "", "files"), Kept(0, "")),
        ],
        {},
    )


def test_a_read_counted_as_many_events_records_each(tmp_path: Path) -> None:
    """`Check.read` with `reads` counts what one call judged as that many reads,
    as the records of one file or the reads that a phase's op spans counted:
    held reads as judged, and a wrong value as that many judged reads with one
    violation. A fault counts once whatever the call stands for: a fault of the
    evidence as one judged read and one violation, an expected fault as no
    event, and any other as one read left unread, with the read's other events
    counted by `Check.skip`. The check records its own judgments, its faults as
    `unjudged`, and each call once more as reads of its stage of no property,
    `read`, `unread`, or `skipped`, and none for the expected fault. So the
    folded check counts one `read EIO` and one `stat ESTALE`, and the run's
    words count the 4 events of the EIO's read, and none of the expected
    fault's, in their total."""
    ctx = one_rank(tmp_path, frozenset({"atomic_replace"}))
    tree = ctx.check(
        "steady",
        "atomic_replace",
        evidence=frozenset({"open ENOENT"}),
        expected=frozenset({"stat ESTALE"}),
    )
    tree.read(None, lambda _: None, reads=7)
    tree.read(None, lambda _: "read of /w/f raised ENOENT", reads=2)
    tree.read(Fault("open", "ENOENT", "/w/g"), lambda _: None, "agent 0 step 1")
    tree.read(Fault("read", "EIO", "/w/h"), lambda _: None, "agent 0 step 2")
    tree.skip(3)
    tree.read(Fault("stat", "ESTALE", "/w/k"), lambda _: None, "agent 0 step 3")
    eio = "agent 0 step 2: read of /w/h raised EIO"
    stale = "agent 0 step 3: stat of /w/k raised ESTALE"
    assert findings(ctx.store)[0] == {
        Finding(None, "steady", "judged", "atomic_replace", ""): Kept(10, ""),
        Finding(None, "steady", "read", None, "", "files"): Kept(10, ""),
        Finding(None, "steady", "violation", "atomic_replace", ""): Kept(
            2, "read of /w/f raised ENOENT"
        ),
        Finding(None, "steady", "unjudged", "atomic_replace", "read EIO"): Kept(1, eio),
        Finding(None, "steady", "unread", None, "read EIO", "files"): Kept(1, eio),
        Finding(None, "steady", "skipped", None, "", "files"): Kept(3, ""),
        Finding(None, "steady", "unjudged", "atomic_replace", "stat ESTALE"): Kept(
            1, stale
        ),
    }
    held: Held = {}
    merge(held, 0, ctx.store.doc())
    [check] = fold([], held, ctx.promises, None)
    lead = outcome({}, held, [], ctx.promises)
    assert (check.checked, check.violations, check.faults, lead) == (
        10,
        2,
        {"read EIO": 1, "stat ESTALE": 1},
        Failure(
            kind=ErrorKind.VERIFY_MISMATCH,
            message=(
                "atomic_replace violated 2 of 10, first read of /w/f raised ENOENT; "
                f"steady faults: read EIO 1, first {eio}; 10 of 14 files checked"
            ),
            rank=0,
        ),
    )


@pytest.mark.parametrize(
    ("stage", "prop", "violations", "example", "defects"),
    [
        pytest.param(
            "verify",
            "fcntl_exclusion",
            2,
            "counter disagrees",
            [
                [
                    None,
                    None,
                    "verify",
                    "violation",
                    "fcntl_exclusion",
                    "",
                    "files",
                    "shared",
                    2,
                    "counter disagrees",
                ]
            ],
            id="violations",
        ),
        pytest.param(
            "verify",
            None,
            1,
            "",
            [[None, None, "verify", "wrong", None, "", "files", "shared", 1, ""]],
            id="wrong_data_with_empty_words",
        ),
        pytest.param("verify", "fcntl_exclusion", 0, None, [], id="all_hold"),
        pytest.param(
            "teardown",
            "fcntl_exclusion",
            2,
            "counter disagrees",
            [
                [
                    None,
                    None,
                    "teardown",
                    "violation",
                    "fcntl_exclusion",
                    "",
                    "files",
                    "shared",
                    2,
                    "counter disagrees",
                ]
            ],
            id="teardown",
        ),
    ],
)
def test_check_read_events_matches_single_reads(
    stage: str,
    prop: Property | None,
    violations: int,
    example: str | None,
    defects: list[list[Any]],
) -> None:
    def collect(aggregate: bool) -> list[list[Any]]:
        store = Store()
        store._stage = stage
        check = Check(
            store, "verify", prop, frozenset(), frozenset(), "events", "shared"
        )
        with pytest.raises(RuntimeError, match="later read failed"), check.planned(5):
            if aggregate:
                check.read_events(3, violations, example)
                check.read_events(0, 0, None)
            else:
                for i in range(3):
                    check.read(i, lambda k: example if k < violations else None)
            raise RuntimeError("later read failed")
        return store.doc()

    assert (
        collect(True)
        == collect(False)
        == [
            [None, None, stage, "judged", prop, "", "files", "shared", 3, ""],
            [None, None, stage, "read", None, "", "events", "", 3, ""],
            *defects,
            [None, None, stage, "skipped", None, "", "events", "", 2, ""],
        ]
    )


def test_check_read_events_matches_single_reads_on_an_owned_unit() -> None:
    """Both methods raise the same error and count nothing when another check
    already counts reads of the unit in the same pass and stage."""

    def collect(aggregate: bool) -> tuple[list[list[Any]], int, str]:
        store = Store()
        first = Check(
            store,
            "verify",
            "close_to_open",
            frozenset(),
            frozenset(),
            "events",
            "first",
        )
        first.read(0, lambda k: None)
        check = Check(
            store, "verify", None, frozenset(), frozenset(), "events", "shared"
        )
        with pytest.raises(PrismError) as raised:
            if aggregate:
                check.read_events(3, 1, "x")
            else:
                for i in range(3):
                    check.read(i, lambda k: "x" if k < 1 else None)
        return store.doc(), check._made, f"{raised.value.kind.value}: {raised.value}"

    assert (
        collect(True)
        == collect(False)
        == (
            [
                [
                    None,
                    None,
                    "verify",
                    "judged",
                    "close_to_open",
                    "",
                    "files",
                    "first",
                    1,
                    "",
                ],
                [None, None, "verify", "read", None, "", "events", "", 1, ""],
                [None, None, "verify", "judged", None, "", "files", "shared", 0, ""],
            ],
            0,
            (
                "internal: a check of wrong data counts events in verify, which a check "
                "of close_to_open counts there, where a read that several checks judge is "
                "one Check.read with also"
            ),
        )
    )


def test_a_check_of_wrong_data_counts_no_late_wait(tmp_path: Path) -> None:
    """A late wait leaves a property unproved, and a check of wrong data names no
    property, so it has no `late`, on the context and on both views. The type
    check holds the three ignores below, each failing as unused once that check
    gains one, and at run time the calls find no `late` and record nothing. A
    check of a property counts the late wait."""
    ctx = one_rank(tmp_path)
    seen: VerifyContext = ctx
    judged: JudgeContext = ctx
    calls: list[Callable[[], object]] = [
        lambda: ctx.check("verify").late("w"),  # type: ignore[attr-defined]
        lambda: seen.check("verify").late("w"),  # type: ignore[attr-defined]
        lambda: judged.check("verify").late("w"),  # type: ignore[attr-defined]
    ]
    missing = []
    for call in calls:
        with pytest.raises(AttributeError) as raised:
            call()
        missing.append(raised.value.name)
    ctx.check("read", "atomic_replace").late("reader r1 saw no version 3 in 5 s")
    assert (missing, findings(ctx.store)[0]) == (
        ["late"] * 3,
        {
            Finding(None, "verify", "judged", None, ""): Kept(0, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
            Finding(None, "read", "judged", "atomic_replace", ""): Kept(0, ""),
            Finding(None, "read", "read", None, "", "files"): Kept(0, ""),
            Finding(None, "read", "late", "atomic_replace", ""): Kept(
                1, "reader r1 saw no version 3 in 5 s"
            ),
        },
    )


def test_a_judge_that_raises_counts_no_read(tmp_path: Path) -> None:
    """A read counts as judged once its judge returns, so a judge that raises,
    such as a parse of a torn record, counts no judged read and no defect, and
    its error propagates. The next read, which its judge passes, counts one."""
    ctx = one_rank(tmp_path)
    records = ctx.check("verify", unit="records")
    with pytest.raises(json.JSONDecodeError):
        records.read(b'{"torn', json.loads)
    records.read(b'{"seq": 1}', lambda b: None)
    assert findings(ctx.store)[0] == {
        Finding(None, "verify", "judged", None, ""): Kept(1, ""),
        Finding(None, "verify", "read", None, "", "records"): Kept(1, ""),
    }


def test_a_store_only_grows() -> None:
    """A count below 0 is a bug of the caller, which raises `internal` (exit 70)
    and counts nothing, and the doc a caller gets is its own copy, so editing or
    clearing it leaves the store as it was."""
    store = Store()
    store._add("verify", "violation", "atomic_replace", "", "read 4 torn")
    with pytest.raises(PrismError) as raised:
        store._add("verify", "violation", "atomic_replace", "", "w", n=-1)
    doc = store.doc()
    doc[0][8] = 0
    doc.clear()
    row = [None, None, "verify", "violation", "atomic_replace", "", "files", "", 1]
    assert (raised.value.kind, raised.value.message, store.doc()) == (
        ErrorKind.INTERNAL,
        (
            "cannot count -1 findings of violation in verify, since the counts of a "
            "store only grow"
        ),
        [[*row, "read 4 torn"]],
    )


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_check_names_key_judgments_but_not_stage_reads(named: bool) -> None:
    """Two checks judge one read, with separate first words under distinct names.
    The stage counts the read once and keeps no check name on its unread fault."""
    store = Store()
    keys: frozenset[str] = frozenset()
    args = (store, "verify", None, keys, keys, "files")
    a = Check(*args, name="a") if named else Check(*args)
    b = Check(*args, name="b") if named else Check(*args)
    a.read(
        b"bytes",
        lambda _: "first words",
        also=[(b, b"bytes", lambda _: "second words")],
    )
    a.read(Fault("read", "EIO", "/w/f"), lambda _: None)
    assert store.doc() == (
        [
            [None, None, "verify", "judged", None, "", "files", "a", 1, ""],
            [None, None, "verify", "read", None, "", "files", "", 1, ""],
            [None, None, "verify", "judged", None, "", "files", "b", 1, ""],
            [None, None, "verify", "wrong", None, "", "files", "a", 1, "first words"],
            [None, None, "verify", "wrong", None, "", "files", "b", 1, "second words"],
            [
                None,
                None,
                "verify",
                "unjudged",
                None,
                "read EIO",
                "files",
                "",
                1,
                "read of /w/f raised EIO",
            ],
            [
                None,
                None,
                "verify",
                "unread",
                None,
                "read EIO",
                "files",
                "",
                1,
                "read of /w/f raised EIO",
            ],
        ]
        if named
        else [
            [None, None, "verify", "judged", None, "", "files", "", 2, ""],
            [None, None, "verify", "read", None, "", "files", "", 1, ""],
            [None, None, "verify", "wrong", None, "", "files", "", 2, "first words"],
            [
                None,
                None,
                "verify",
                "unjudged",
                None,
                "read EIO",
                "files",
                "",
                1,
                "read of /w/f raised EIO",
            ],
            [
                None,
                None,
                "verify",
                "unread",
                None,
                "read EIO",
                "files",
                "",
                1,
                "read of /w/f raised EIO",
            ],
        ]
    )


def test_check_names_key_late_and_violation_but_not_faults() -> None:
    """Two checks of `atomic_replace`, named `a` and `b`, each count a late wait,
    a close ENOENT that their evidence names, and a close EIO. Each name keeps
    its own late and violation findings, with its own words. The two EIO faults
    share one unnamed count of 2, with the words of `a`'s."""
    store = Store()
    prop: Property = "atomic_replace"
    expected: frozenset[str] = frozenset()
    args = (store, "verify", prop, frozenset({"close ENOENT"}), expected, "files")
    a = PropertyCheck(*args, name="a")
    b = PropertyCheck(*args, name="b")
    for name, check in (("a", a), ("b", b)):
        check.late(f"late {name}")
        check.met(Fault("close", "ENOENT", "/w/f"), name)
        check.met(Fault("close", "EIO", "/w/f"), name)

    assert store.doc() == [
        [None, None, "verify", "judged", "atomic_replace", "", "files", "a", 0, ""],
        [None, None, "verify", "read", None, "", "files", "", 0, ""],
        [None, None, "verify", "judged", "atomic_replace", "", "files", "b", 0, ""],
        [None, None, "verify", "late", "atomic_replace", "", "files", "a", 1, "late a"],
        [
            None,
            None,
            "verify",
            "violation",
            "atomic_replace",
            "",
            "files",
            "a",
            1,
            "a: close of /w/f raised ENOENT",
        ],
        [
            None,
            None,
            "verify",
            "fault",
            "atomic_replace",
            "close EIO",
            "files",
            "",
            2,
            "a: close of /w/f raised EIO",
        ],
        [None, None, "verify", "late", "atomic_replace", "", "files", "b", 1, "late b"],
        [
            None,
            None,
            "verify",
            "violation",
            "atomic_replace",
            "",
            "files",
            "b",
            1,
            "b: close of /w/f raised ENOENT",
        ],
    ]


@pytest.mark.parametrize(
    "prop", ["atomic_replace", None], ids=["same_prop", "wrong_data"]
)
def test_one_read_refuses_different_names_of_one_property(
    prop: Property | None,
) -> None:
    """Two checks of `atomic_replace` named `a` and `b` that judge one read
    would count it twice in `fold`, so `read` raises `internal` before any judge
    runs and leaves the store unchanged. A check of wrong data named `b` beside
    `a` is allowed, and the read folds to one checked event and one violation."""
    store = Store()
    keys: frozenset[str] = frozenset()
    a = Check(store, "verify", "atomic_replace", keys, keys, "files", name="a")
    b = Check(store, "verify", prop, keys, keys, "files", name="b")
    before = store.doc()
    judged: list[str] = []

    def wrong(words: str) -> str:
        judged.append(words)
        return words

    if prop is not None:
        with pytest.raises(PrismError) as raised:
            a.read("a's words", wrong, also=[(b, "b's words", wrong)])
        error = raised.value
        assert (error.kind.value, error.kind.exit_code, error.message) == (
            "internal",
            70,
            "checks of atomic_replace have different names in one read: 'a' and 'b'",
        )
        assert (judged, store.doc()) == ([], before)
    else:
        a.read("a's words", wrong, also=[(b, "b's words", wrong)])
        held: Held = {}
        merge(held, 0, store.doc())
        assert fold([], held, frozenset({"atomic_replace"}), None) == [
            SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=1,
                violations=1,
                example="a's words",
            )
        ]


def test_a_check_with_evidence_but_no_property_is_a_bug(tmp_path: Path) -> None:
    """A check of no property records a read judged wrong as wrong data, so its
    evidence would turn a fault into wrong data. The type check rejects the call
    on the context and on both views, which the ignores below hold, each failing
    as unused once its signature takes evidence for such a check, and at run time
    each call raises `internal` (exit 70) and records nothing. The same check
    without evidence records that it judged nothing."""
    ctx = one_rank(tmp_path)
    seen: VerifyContext = ctx
    judged: JudgeContext = ctx
    bad = frozenset({"read EIO"})
    calls: list[Callable[[], object]] = [
        lambda: ctx.check("verify", evidence=bad),  # type: ignore[call-overload]
        lambda: seen.check("verify", evidence=bad),  # type: ignore[call-overload]
        lambda: judged.check("verify", evidence=bad),  # type: ignore[call-overload]
    ]
    refused = []
    for call in calls:
        with pytest.raises(PrismError) as raised:
            call()
        refused.append((raised.value.kind, raised.value.message))
    found = findings(ctx.store)[0]
    ctx.check("verify")
    words = "check of verify names evidence read EIO but no property"
    assert (refused, found, findings(ctx.store)[0]) == (
        [(ErrorKind.INTERNAL, words)] * 3,
        {},
        {
            Finding(None, "verify", "judged", None, ""): Kept(0, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
        },
    )


@pytest.mark.parametrize(
    "evidence",
    [
        pytest.param(frozenset({"open ENOENT", "stat ENOENT"}), id="named"),
        pytest.param(None, id="from-the-table"),
    ],
)
def test_a_key_that_is_both_evidence_and_expected_is_a_bug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evidence: frozenset[str] | None
) -> None:
    """A fault whose key is both evidence and expected would count as a violation
    that the check expected, so making the check raises `internal` (exit 70) and
    records nothing, whether the check names its evidence or takes it from the
    table. The same check without that expected key records its property."""
    table = {"atomic_replace": frozenset({"open ENOENT"})}
    monkeypatch.setattr(prism_bench.scenarios.base, "EVIDENCE", table)
    ctx = one_rank(tmp_path)
    with pytest.raises(PrismError) as raised:
        ctx.check(
            "read",
            "atomic_replace",
            evidence=evidence,
            expected=frozenset({"open ENOENT", "read EIO"}),
        )
    found = findings(ctx.store)[0]
    ctx.check(
        "read", "atomic_replace", evidence=evidence, expected=frozenset({"read EIO"})
    )
    words = "check of atomic_replace in read names open ENOENT as both evidence"
    assert (raised.value.kind, raised.value.message, found, findings(ctx.store)[0]) == (
        ErrorKind.INTERNAL,
        f"{words} and expected",
        {},
        {
            Finding(None, "read", "judged", "atomic_replace", ""): Kept(0, ""),
            Finding(None, "read", "read", None, "", "files"): Kept(0, ""),
        },
    )


def read_back(ctx: VerifyContext) -> Json:
    """A verify that reads through its view: one read judged, and one that a fault
    left unread, and its doc."""
    files = ctx.check("verify")
    files.read(b"seeded", lambda b: None)
    files.read(Fault("read", "EIO", f"{ctx.workdir}/f1"), lambda b: None, "verify")
    return [ctx.rank.rank, ctx.run_id, sorted(ctx.promises), list(ctx.shared)]


def judge_docs(ctx: JudgeContext, docs: Sequence[Json]) -> None:
    """A judge that tallies one judged event per doc, under no single rank."""
    ctx.tally(Tally("atomic_replace", len(docs), 0, None))


def test_verify_and_judge_see_the_run_through_views_without_comm(
    tmp_path: Path,
) -> None:
    """`RunContext` satisfies `VerifyContext` and `JudgeContext`, and what a verify
    and a judge do through them, findings and tallies, lands in its store.
    Neither view has `comm`: the type check holds the two ignores below, which
    fail it as unused once a view gains one."""
    ctx = one_rank(tmp_path, frozenset({"atomic_replace"}))
    seen: VerifyContext = ctx
    judged: JudgeContext = ctx
    doc = read_back(seen)
    judge_docs(judged, [doc])
    _ = seen.comm  # type: ignore[attr-defined]
    _ = judged.comm  # type: ignore[attr-defined]
    assert (doc, findings(ctx.store)[0], ctx.store.tallied()) == (
        [0, "r1", ["atomic_replace"], []],
        {
            Finding(None, "verify", "judged", None, ""): Kept(1, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
            Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                1, f"verify: read of {tmp_path}/prism-r1/f1 raised EIO"
            ),
            Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                1, f"verify: read of {tmp_path}/prism-r1/f1 raised EIO"
            ),
        },
        ((None, None, Tally("atomic_replace", 1, 0, None)),),
    )


class PassVictim(SleepScenario):
    """`selftest.sleep` whose verify judges one read, so each pass that verifies
    records one judged read, and which keeps its store at teardown."""

    name: ClassVar[str] = "test.pass_victim"
    stores: ClassVar[dict[int, Store]] = {}

    def verify(self, ctx: VerifyContext, params: SleepParams) -> None:
        ctx.check("verify").read(b"seeded", lambda b: None)

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.stores[ctx.rank.rank] = ctx.store


def test_each_pass_keeps_its_own_findings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A victim verifies in each pass of a neighbor job, and the runner gives the
    store the pass it is in, so each pass's judged read counts under that pass
    and none adds to another's. The neighbor witnesses nothing, so every pass
    runs, and its own verify after the last pass fails the run."""
    monkeypatch.setattr(PassVictim, "stores", {})
    codes, record = run_neighbor_job(
        tmp_path, monkeypatch, None, PassVictim, witnesses=False
    )
    passes: tuple[Pass, ...] = ("quiet_pre", "contended", "quiet_post")
    judged = {
        found: Kept(1, "")
        for p in passes
        for found in (
            Finding(p, "verify", "judged", None, ""),
            Finding(p, "verify", "read", None, "", "files"),
        )
    }
    assert (
        codes,
        record["error"],
        [findings(PassVictim.stores[g])[0] for g in (0, 1)],
    ) == (
        dict.fromkeys(range(4), 4),
        {
            "kind": "verify_mismatch",
            "message": "neighbor read bad bytes",
            "rank": 1,
            "capability": None,
        },
        [judged, judged],
    )


class Raised(Toy):
    """In the step that `where` names, rank `copier` raises EIO from wrong data that
    names rank `owner`, and rank `owner` raises wrong data of its own, unless the
    run is `healthy`. Each rank keeps its store at teardown."""

    name: ClassVar[str] = "test.raised"
    where: ClassVar[str] = "read"
    copier: ClassVar[int] = 1
    owner: ClassVar[int] = 2
    stores: ClassVar[dict[int, Store]] = {}

    def plant(self, ctx: RunContext, where: str) -> None:
        if self.healthy or where != self.where:
            return
        if ctx.rank.rank == self.copier:
            wrong = ScenarioError(
                ErrorKind.VERIFY_MISMATCH,
                f"rank {self.owner} wrote bad bytes",
                rank=self.owner,
            )
            raise OSError(errno.EIO, "planted", "x") from wrong
        if ctx.rank.rank == self.owner:
            raise VerifyMismatch(f"rank {self.owner} read bad bytes")

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self.plant(ctx, "setup")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        ctx.defer_call(lambda: self.plant(ctx, "defer_call"))
        ctx.defer_next(lambda: self.plant(ctx, "defer_next"))
        self.plant(ctx, "read")

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        ctx.after_verify(lambda: self.plant(ctx, "after_verify"))
        self.plant(ctx, "verify")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store


@pytest.mark.parametrize(
    ("copier", "owner"),
    [
        pytest.param(1, 2, id="copier1-owner2"),
        pytest.param(2, 0, id="copier2-owner0"),
        pytest.param(0, 1, id="copier0-owner1"),
    ],
)
@pytest.mark.parametrize(
    ("where", "stage"),
    [
        ("setup", "setup"),
        ("read", "read"),
        ("defer_call", "read"),
        ("defer_next", "read"),
        ("verify", "verify"),
        ("after_verify", "after_verify"),
    ],
)
def test_a_raised_mismatch_is_kept_under_the_rank_it_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
    stage: str,
    copier: int,
    owner: int,
) -> None:
    """A `verify_mismatch` that a step raises, or that follows an error it raises,
    lands in the store of the rank that caught it as wrong data of the step's
    stage, under the rank it names when that is another rank, so a scenario that
    raises a finding keeps it as one that records it with `ctx.check` does, on
    rank 0, which holds the hub, as on the others. The record still leads with
    the owner's wrong data."""
    for attr, value in (("where", where), ("copier", copier), ("owner", owner)):
        monkeypatch.setattr(Raised, attr, value)
    monkeypatch.setattr(Raised, "stores", {})
    codes, _, record = run(tmp_path, monkeypatch, Raised, 3)
    wrong = Finding(None, stage, "wrong", None, "")
    stores = {r: findings(s) for r, s in Raised.stores.items()}
    want: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]]
    want = {r: ({}, {}) for r in range(3)}
    want[copier] = ({}, {owner: {wrong: Kept(1, f"rank {owner} wrote bad bytes")}})
    want[owner] = ({wrong: Kept(1, f"rank {owner} read bad bytes")}, {})
    assert (codes, record["error"]["kind"], record["error"]["rank"], stores) == (
        {0: 4, 1: 4, 2: 4},
        "verify_mismatch",
        owner,
        want,
    )


class SelfNamed(Toy):
    """In verify rank `holder` raises wrong data that names its own rank. Under
    `case` "checked" a check first judges a read of the rank wrong, and under
    "noted" the raised error already carries a close fault in its notes when the
    runner first catches it. Each rank keeps its store at teardown."""

    name: ClassVar[str] = "test.self_named"
    holder: ClassVar[int] = 1
    case: ClassVar[str] = "checked"
    stores: ClassVar[dict[int, Store]] = {}

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        r = ctx.rank.rank
        if r != self.holder:
            return
        if self.case == "checked":
            ctx.check("verify").read(b"old", lambda b: f"rank {r} read stale bytes")
        wrong = ScenarioError(
            ErrorKind.VERIFY_MISMATCH, f"rank {r} read bad bytes", rank=r
        )
        if self.case == "noted":
            vars(wrong)["__notes__"] = ["close of /w/f raised EIO"]
        raise wrong

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store


@pytest.mark.parametrize("holder", [0, 1])
@pytest.mark.parametrize(
    ("case", "kept"),
    [
        pytest.param(
            "checked",
            {
                Finding(None, "verify", "judged", None, ""): Kept(1, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
                Finding(None, "verify", "wrong", None, ""): Kept(
                    2, "rank {r} read stale bytes"
                ),
            },
            id="checked",
        ),
        pytest.param(
            "noted",
            {
                Finding(None, "verify", "wrong", None, ""): Kept(
                    1, "rank {r} read bad bytes; close of /w/f raised EIO"
                ),
            },
            id="noted",
        ),
    ],
)
def test_a_raised_mismatch_naming_its_own_rank_is_its_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: int,
    case: str,
    kept: dict[Finding, Kept],
) -> None:
    """Wrong data that a rank raises naming its own rank is that rank's own
    finding, so its count adds to the rank's other wrong data of the stage, as
    swarm.board's writer raises its final board's mismatch, on rank 0 and on
    another rank alike. The store keeps the words the error has when the runner
    first catches it, its notes included."""
    for attr, value in (("holder", holder), ("case", case)):
        monkeypatch.setattr(SelfNamed, attr, value)
    monkeypatch.setattr(SelfNamed, "stores", {})
    codes, _, _ = run(tmp_path, monkeypatch, SelfNamed, 2)
    want: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]]
    want = {r: ({}, {}) for r in range(2)}
    want[holder] = (
        {f: k._replace(first=k.first.format(r=holder)) for f, k in kept.items()},
        {},
    )
    stores = {r: findings(s) for r, s in SelfNamed.stores.items()}
    assert (codes, stores) == ({0: 4, 1: 4}, want)


class Behind(Toy):
    """Rank `holder`'s phase queues a call with `defer_call` or `defer_next`, as
    `how` says, and then raises. Under `lead` "eio" the phase raises EIO and the
    call wrong data, which stays behind the phase's EIO. Under `lead` "wrong" the
    phase raises wrong data and the call a close fault, which the runner joins to
    that wrong data and raises again. Each rank keeps its store at teardown."""

    name: ClassVar[str] = "test.behind"
    holder: ClassVar[int] = 1
    how: ClassVar[str] = "call"
    lead: ClassVar[str] = "eio"
    stores: ClassVar[dict[int, Store]] = {}

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank != self.holder:
            return
        wrong = VerifyMismatch(f"rank {self.holder} read bad bytes")

        def call() -> None:
            raise wrong if self.lead == "eio" else IoError("close of /w/f raised EIO")

        (ctx.defer_call if self.how == "call" else ctx.defer_next)(call)
        if self.lead == "eio":
            raise OSError(errno.EIO, "planted", "x")
        raise wrong

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store


@pytest.mark.parametrize("holder", [0, 1])
@pytest.mark.parametrize(
    ("lead", "how", "words"),
    [
        pytest.param(
            "eio",
            "call",
            "rank {r} read bad bytes; rank {r} also failed, scenario_error: "
            "[Errno 5] planted: 'x'",
            id="behind-eio-call",
        ),
        pytest.param(
            "eio",
            "next",
            "rank {r} read bad bytes; rank {r} also failed, scenario_error: "
            "[Errno 5] planted: 'x'",
            id="behind-eio-next",
        ),
        pytest.param(
            "wrong",
            "call",
            "rank {r} read bad bytes; close of /w/f raised EIO",
            id="raised-again",
        ),
    ],
)
def test_a_raised_mismatch_counts_once_however_often_it_is_caught(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lead: str,
    how: str,
    words: str,
    holder: int,
) -> None:
    """A deferred call's wrong data behind the phase's EIO never becomes the step's
    error, and the store still keeps it. A phase's wrong data that the runner
    raises again with a deferred close in its notes reaches a second catch as
    the same exception, and the store counts it once, in the words of its first
    catch. Rank 0 keeps it as the other ranks do."""
    for attr, value in (("holder", holder), ("how", how), ("lead", lead)):
        monkeypatch.setattr(Behind, attr, value)
    monkeypatch.setattr(Behind, "stores", {})
    codes, _, record = run(tmp_path, monkeypatch, Behind, 3)
    stores = {r: findings(s) for r, s in Behind.stores.items()}
    want: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]]
    want = {r: ({}, {}) for r in range(3)}
    found = Finding(None, "read", "wrong", None, "")
    want[holder] = ({found: Kept(1, f"rank {holder} read bad bytes")}, {})
    assert (codes, record["error"], stores) == (
        {0: 4, 1: 4, 2: 4},
        {
            "kind": "verify_mismatch",
            "message": words.format(r=holder),
            "rank": holder,
            "capability": None,
        },
        want,
    )


class TornVictim(SleepScenario):
    """`selftest.sleep` whose group rank 0 finds wrong data in its teardown, which
    a victim runs between passes, and raises it when `raises`, after it keeps
    its store there."""

    name: ClassVar[str] = "test.torn_victim"
    stores: ClassVar[dict[int, Store]] = {}
    raises: ClassVar[bool] = True

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        self.stores[ctx.rank.rank] = ctx.store
        if ctx.rank.rank != 0:
            return
        if self.raises:
            raise VerifyMismatch("victim teardown read bad bytes")
        ctx.check("teardown").read(b"x", lambda got: "victim teardown read bad bytes")


@pytest.mark.parametrize(("raises", "state"), [(True, "failed"), (False, "done")])
def test_a_mismatch_raised_in_teardown_between_passes_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: bool, state: str
) -> None:
    """A victim tears down between the passes of a neighbor job, and wrong data
    that its teardown raises, or records with a check, lands in its store under
    that pass and the stage `teardown`, then fails the run. The record keeps
    teardown `failed` only when the teardown raised."""
    monkeypatch.setattr(TornVictim, "stores", {})
    monkeypatch.setattr(TornVictim, "raises", raises)
    codes, record = run_neighbor_job(tmp_path, monkeypatch, None, TornVictim)
    torn = Finding("quiet_pre", "teardown", "wrong", None, "")
    verified = {
        Finding("quiet_pre", "verify", "judged", None, ""): Kept(1, ""),
        Finding("quiet_pre", "verify", "read", None, "", "files"): Kept(1, ""),
    }
    kept = {**verified, torn: Kept(1, "victim teardown read bad bytes")}
    if not raises:
        kept[Finding("quiet_pre", "teardown", "judged", None, "")] = Kept(1, "")
        kept[Finding("quiet_pre", "teardown", "read", None, "", "files")] = Kept(1, "")
    stores = {r: findings(s) for r, s in TornVictim.stores.items()}
    assert (codes, record["error"], record["teardown"], stores) == (
        dict.fromkeys(range(4), 4),
        {
            "kind": "verify_mismatch",
            "message": "victim teardown read bad bytes",
            "rank": 0,
            "capability": None,
        },
        state,
        {0: (kept, {}), 1: (verified, {})},
    )


class TornThenLost(SleepScenario):
    """`selftest.sleep` whose group rank 0 raises an EIO in its teardown, which a
    victim first runs between the passes `quiet_pre` and `contended`, after it
    notes in `counted` how many collectives it made before it."""

    name: ClassVar[str] = "test.torn_then_lost"
    counted: ClassVar[Collectives | None] = None

    def teardown(self, ctx: RunContext, params: SleepParams) -> None:
        if ctx.rank.rank == 0:
            assert self.counted is not None
            self.counted.note_finding(0)
            raise OSError(errno.EIO, "planted", "x")


def test_rank_0s_teardown_between_passes_leads_a_rank_lost_at_its_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A victim's teardown between the passes of a neighbor job raises an EIO on
    job rank 0, and job rank 1, a neighbor rank, leaves the run, as a killed
    process does, at the gather of the agreement on that teardown, the collective
    after it in a run with the same plant and no loss, which ends with the EIO
    alone. Rank 0 keeps its own failure from the capture that caught it, so the
    failure leads the record with the loss after it."""
    got = []
    drop_at = None
    for name, victim in (("clean", None), ("lost", 1)):
        root = tmp_path / name
        root.mkdir()
        counted = Collectives(victim, drop_at)
        monkeypatch.setattr(TornThenLost, "counted", counted)
        counted.install(monkeypatch)
        codes, record = run_neighbor_job(root, monkeypatch, None, TornThenLost)
        got.append((codes, record["error"]))
        drop_at = counted.start(1)
    planted = "[Errno 5] planted: 'x'"
    lost = f"{planted}; rank 1 also failed, rank_lost: lost rank 1"
    assert got == [
        (dict.fromkeys(range(4), 4), error("scenario_error", planted, 0)),
        ({0: 4, 2: 4, 3: 4}, error("scenario_error", lost, 0)),
    ]


class TornLast(Toy):
    """Rank `holder`'s teardown, the last step of a run of one pass, raises wrong
    data after the rank keeps its store there."""

    name: ClassVar[str] = "test.torn_last"
    holder: ClassVar[int] = 1
    stores: ClassVar[dict[int, Store]] = {}

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store
        if ctx.rank.rank == self.holder:
            raise VerifyMismatch(f"rank {self.holder} teardown read bad bytes")


@pytest.mark.parametrize("holder", [0, 1])
def test_a_mismatch_raised_in_the_last_teardown_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """The teardown that ends a run is a step with the stage `teardown` like any
    other, so wrong data that it raises lands in its rank's store, on rank 0 as
    on another rank."""
    monkeypatch.setattr(TornLast, "holder", holder)
    monkeypatch.setattr(TornLast, "stores", {})
    codes, _, record = run(tmp_path, monkeypatch, TornLast, 2)
    torn = Finding(None, "teardown", "wrong", None, "")
    want: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]]
    want = {r: ({}, {}) for r in range(2)}
    want[holder] = ({torn: Kept(1, f"rank {holder} teardown read bad bytes")}, {})
    stores = {r: findings(s) for r, s in TornLast.stores.items()}
    assert (codes, record["error"]["kind"], stores) == (
        {0: 4, 1: 4},
        "verify_mismatch",
        want,
    )


class Joined(Toy):
    """Rank `holder`'s phase raises wrong data, and a call it deferred with
    `defer_call` raises other wrong data, which the deferred calls join to the
    phase's as a note. Each rank keeps its store at teardown."""

    name: ClassVar[str] = "test.joined"
    holder: ClassVar[int] = 1
    stores: ClassVar[dict[int, Store]] = {}

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank != self.holder:
            return

        def digest() -> None:
            raise VerifyMismatch("deferred digest of f2 differs")

        ctx.defer_call(digest)
        raise VerifyMismatch("f1 differs")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store


@pytest.mark.parametrize("holder", [0, 1])
def test_each_mismatch_that_deferred_calls_join_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """A deferred call's wrong data that the deferred calls join to the phase's
    own wrong data as a note still counts in the store, so the phase's stage
    holds two findings of wrong data in the words of the first, while the
    record's message keeps the second as a note."""
    monkeypatch.setattr(Joined, "holder", holder)
    monkeypatch.setattr(Joined, "stores", {})
    codes, _, record = run(tmp_path, monkeypatch, Joined, 2)
    wrong = Finding(None, "read", "wrong", None, "")
    want: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]]
    want = {r: ({}, {}) for r in range(2)}
    want[holder] = ({wrong: Kept(2, "f1 differs")}, {})
    stores = {r: findings(s) for r, s in Joined.stores.items()}
    assert (codes, record["error"], stores) == (
        {0: 4, 1: 4},
        {
            "kind": "verify_mismatch",
            "message": "f1 differs; also failed, verify_mismatch: deferred digest "
            "of f2 differs",
            "rank": holder,
            "capability": None,
        },
        want,
    )


def test_a_run_that_raises_nothing_keeps_no_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same run with nothing planted ends `ok`, and every rank's store stays
    empty, so the capture keeps only a mismatch that a step raised."""
    monkeypatch.setattr(Raised, "stores", {})
    codes, _, record = run(tmp_path, monkeypatch, Raised, 3, healthy=True)
    stores = [findings(Raised.stores[r]) for r in range(3)]
    assert (codes, record["status"], record["error"], stores) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        None,
        [({}, {}), ({}, {}), ({}, {})],
    )


class LostBehind(Toy):
    """In verify rank 2 drops its hub link, and rank `holder` meets the loss at a
    barrier that it reaches while it raises wrong data of its own. Each rank keeps
    its store in `release`, which a rank that met a lost rank still runs."""

    name: ClassVar[str] = "test.lost_behind"
    holder: ClassVar[int] = 1
    stores: ClassVar[dict[int, Store]] = {}

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        try:
            if ctx.rank.rank == self.holder:
                raise VerifyMismatch(f"rank {self.holder} read bad bytes")
        finally:
            ctx.comm.barrier()

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        self.stores[ctx.rank.rank] = ctx.store


LOST_WRONG = Finding(None, "verify", "wrong", None, "")


@pytest.mark.parametrize(
    ("holder", "stores"),
    [
        pytest.param(
            0,
            {
                0: ({LOST_WRONG: Kept(1, "rank 0 read bad bytes")}, {}),
                1: ({}, {}),
                2: ({}, {}),
            },
            id="rank0",
        ),
        pytest.param(
            1,
            {
                0: ({}, {}),
                1: ({LOST_WRONG: Kept(1, "rank 1 read bad bytes")}, {}),
                2: ({}, {}),
            },
            id="rank1",
        ),
    ],
)
def test_a_mismatch_that_a_lost_rank_follows_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: int,
    stores: dict[int, tuple[dict[Finding, Kept], dict[int, dict[Finding, Kept]]]],
) -> None:
    """A `verify_mismatch` in the chain of the `RankLost` that ends a rank's verify
    lands in that rank's store before the loss propagates, on rank 0, which holds
    the hub, as on another rank, and the rank that dropped its link and the third
    rank keep none."""
    monkeypatch.setattr(LostBehind, "holder", holder)
    monkeypatch.setattr(LostBehind, "stores", {})
    codes, _, _ = run(tmp_path, monkeypatch, LostBehind, 3)
    kept = {r: findings(s) for r, s in LostBehind.stores.items()}
    assert (codes, kept) == ({0: 4, 1: 4}, stores)


SWEEP = [
    pytest.param(holder, stage, id=f"rank{holder}-{stage}")
    for holder in range(WORLD)
    for stage in STAGES
    if stage != "judge" or holder == 0
]
"""Each rank that can hold a probe's finding, with each stage it can record it
in. Rank 0 alone runs `judge`."""


SPENT = (
    "EMFILE: the client ran out of file descriptors, a client limit and not a "
    "storage error; raise RLIMIT_NOFILE or fs.file-max"
)
"""The words that follow an EMFILE, which names a client limit."""

LATER: list[Later] = ["raise_same", "raise_other", "close", "emfile"]
"""Each later failure of the sweeps."""


def later_failure(plant: Plant) -> dict[str, Any]:
    """Return the error that the later failure of `plant` gives a run alone: the
    EIO or the EMFILE that a rank raised, or the failed close of the deferred fd
    in a phase and of the step's fd otherwise."""
    if plant.later == "close":
        what = f"fd {BAD_FD}" if plant.stage == "phase" else "probe"
        return error("io_error", f"close of {what} raised EBADF", plant.rank)
    if plant.later == "emfile":
        message = f"[Errno 24] planted: 'x'; {SPENT}"
        return error("scenario_error", message, plant.rank)
    return error("scenario_error", "[Errno 5] planted: 'x'", plant.failing())


@pytest.fixture(scope="module")
def healthy(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The record of a probe run with nothing planted, which passes, as a healthy
    retry of each run of the sweep."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _, _, record = run_probe(tmp_path_factory.mktemp("healthy"), monkeypatch, None)
    assert (record["status"], record["error"]) == ("ok", None)
    return record


@pytest.mark.parametrize("later", LATER)
@pytest.mark.parametrize(("holder", "stage"), SWEEP)
def test_a_finding_outlives_a_later_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: dict[str, Any],
    holder: int,
    stage: Stage,
    later: Later,
) -> None:
    """A finding that rank `holder` records in `stage` leads the record as
    `verify_mismatch` in its own words, naming that rank, behind an EIO that the
    same rank or the next one raises after it, an EMFILE that the same rank
    raises, or the same rank's failed close, so `plan.evaluate` fails the plan
    though a healthy retry passes. The later failure follows it as a note, also
    behind a finding of rank 0's judge the next rank's raise, which it raises in
    teardown, the only step it runs after a judge, once the finding has ended
    the run. The record keeps a failed teardown when the later failure is in the
    last teardown stage: behind a finding there, and that raise."""
    plant = Plant(holder, stage, later)
    _, _, record = run_probe(tmp_path, monkeypatch, plant)
    after = later_failure(plant)
    ended = (stage, later) == ("judge", "raise_other")
    torn = stage in ("release", "teardown") or ended
    note = f"; rank {after['rank']} also failed, {after['kind']}: {after['message']}"
    verdict = plan_verdict(tmp_path, [record, healthy])
    assert (record["error"], record["teardown"], verdict) == (
        error("verify_mismatch", words(holder, stage) + note, holder),
        "failed" if torn else "done",
        "fail",
    )


@pytest.mark.parametrize(("holder", "stage"), SWEEP)
def test_a_finding_alone_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: dict[str, Any],
    holder: int,
    stage: Stage,
) -> None:
    """A finding that rank `holder` records in `stage`, with nothing else failing,
    fails the run as `verify_mismatch` in its own words, naming that rank, on
    every rank, also in the last `release` or `teardown`, whose agreement
    settles what rank 0 holds as verify's does. No teardown raised, so the
    record keeps teardown `done`, and a healthy retry leaves the plan failed."""
    codes, _, record = run_probe(tmp_path, monkeypatch, Plant(holder, stage))
    verdict = plan_verdict(tmp_path, [record, healthy])
    assert (codes, record["error"], record["teardown"], verdict) == (
        dict.fromkeys(range(WORLD), 4),
        error("verify_mismatch", words(holder, stage), holder),
        "done",
        "fail",
    )


@pytest.mark.parametrize("later", LATER)
@pytest.mark.parametrize(("rank", "stage"), SWEEP)
def test_a_later_failure_alone_is_no_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    stage: Stage,
    later: Later,
) -> None:
    """With no finding, each later failure of the sweep ends the run as itself,
    never as `verify_mismatch`."""
    plant = Plant(rank, stage, later, finds=False)
    _, _, record = run_probe(tmp_path, monkeypatch, plant)
    assert record["error"] == later_failure(plant)


def _out_of_step(victim: int) -> str:
    """Return the pattern of the words of the collective mismatch that rank
    `victim` causes when it calls a barrier at a gather."""
    return (
        rf"rank 0 expected frame gather (\d+) and rank {victim} sent arrive \1: the "
        r"ranks called collectives in different orders"
    )


@pytest.mark.integration
@pytest.mark.parametrize(("holder", "stage"), SWEEP)
def test_a_finding_outlives_a_collective_mismatch_at_each_later_gather(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: dict[str, Any],
    holder: int,
    stage: Stage,
) -> None:
    """Integration, since it runs one job for each gather of the victim's hub comm
    after the point of the finding, 1 to 20 of them, with the finding and without
    it.

    Rank `victim`, neither rank 0 nor the holder, calls a barrier at each gather
    after the point where rank `holder` records its finding in `stage`, a runner
    bug that puts the ranks out of step. The finding then leads the record as
    `verify_mismatch` in its words, naming the holder, with the collective
    mismatch after it, and a healthy retry leaves the plan failed, also where no
    agreement carried it to rank 0 before the mismatch, at each gather up to and
    including the gather of the first agreement after a finding of rank 1 or 2,
    since the holder still hands it to rank 0 at the end of the run
    (`Comm.finish`). Without the finding each mismatch ends the run as
    `internal`. The gathers are those of a run with the same plant and no
    mismatch."""
    victim = 2 if holder != 2 else 1
    lead = words(holder, stage)
    bug = _out_of_step(victim)
    for finds in (True, False):
        plant = Plant(holder, stage, finds=finds)
        clean = Collectives()
        run_probe(tmp_path / f"clean-{finds}", monkeypatch, plant, clean)
        calls = clean.calls[victim]
        got: dict[int, tuple[Any, ...]] = {}
        want: dict[int, tuple[Any, ...]] = {}
        for k in clean.points(victim):
            if calls[k][0] != "gather":
                continue
            swap = Collectives(victim, swap_at=k)
            codes, _, record = run_probe(
                tmp_path / f"{finds}-{k}", monkeypatch, plant, swap
            )
            error_ = record["error"]
            ends = (codes[0], error_["kind"], error_["rank"])
            if finds and error_["kind"] == "verify_mismatch":
                led = f"{re.escape(lead)}; also failed, internal: {bug}"
                shown = re.fullmatch(led, error_["message"]) is not None
                got[k] = (*ends, shown, plan_verdict(tmp_path, [record, healthy]))
            else:
                got[k] = (*ends, re.fullmatch(bug, error_["message"]) is not None)
            if finds:
                want[k] = (4, "verify_mismatch", holder, True, "fail")
            else:
                want[k] = (70, "internal", None, True)
        assert got == want


def shape(calls: list[Call]) -> tuple[int, ...]:
    """Return how many calls `calls` holds, then how many are barriers, gathers,
    gathers of an agreement, broadcasts, sends, receives, and checks that the
    other ranks are alive."""
    kinds = Counter(name for name, _, _ in calls)
    agreements = sum(
        1 for name, agrees, _ in calls if (name, agrees) == ("gather", True)
    )
    return (
        len(calls),
        kinds["barrier"],
        kinds["gather"],
        agreements,
        kinds["broadcast"],
        kinds["send"],
        kinds["recv"],
        kinds["check_alive"],
    )


FAILED = ("failed", (69, 7, 26, 8, 17, 10, 8, 1), (60, 7, 26, 8, 17, 4, 5, 1))
PASSED = ("ok", (77, 7, 31, 11, 20, 10, 8, 1), (68, 7, 31, 11, 20, 4, 5, 1))
TORN = ("failed", (75, 7, 30, 10, 19, 10, 8, 1), (66, 7, 30, 10, 19, 4, 5, 1))
"""The status and the shapes of rank 0's and rank 2's calls of a probe run that
a finding fails in verify, of one that passes, and of one that a finding fails
after the last teardown, which agrees on no removal."""


@pytest.mark.parametrize(
    ("stage", "found", "missed"),
    [
        pytest.param("setup", (*FAILED, 25, 25), (*PASSED, 25, 25), id="setup"),
        pytest.param("phase", (*FAILED, 37, 39), (*PASSED, 37, 39), id="phase"),
        pytest.param(
            "defer_call", (*FAILED, 37, 39), (*PASSED, 37, 39), id="defer_call"
        ),
        pytest.param(
            "defer_next", (*FAILED, 39, 39), (*PASSED, 39, 39), id="defer_next"
        ),
        pytest.param("verify", (*FAILED, 56, 56), (*PASSED, 56, 56), id="verify"),
        pytest.param("judge", (*FAILED, 57, 58), (*PASSED, 57, 59), id="judge"),
        pytest.param(
            "after_verify",
            (
                "failed",
                (72, 7, 28, 9, 18, 10, 8, 1),
                (63, 7, 28, 9, 18, 4, 5, 1),
                59,
                59,
            ),
            (*PASSED, 59, 59),
            id="after_verify",
        ),
        pytest.param("release", (*TORN, 64, 64), (*PASSED, 64, 64), id="release"),
        pytest.param("teardown", (*TORN, 64, 64), (*PASSED, 64, 64), id="teardown"),
    ],
)
def test_the_sweeps_see_every_call_of_a_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: Stage,
    found: tuple[Any, ...],
    missed: tuple[Any, ...],
) -> None:
    """The sweeps take their points from `Collectives`, so a call that it missed
    would go untried while they pass. With a finding of rank 0 in `stage` the
    run fails, and with none it passes. Each is pinned as its status, the shape
    of rank 0's calls and of rank 2's, then the index among rank 2's calls of
    the point of the finding and of the gather of the first agreement after it.
    In each of the 2 calibrations rank 0 scatters each peer its ping count,
    sends it 2 frames and reads 2 back. Rank 0 also sends each peer its cache
    plan for the phase, and every rank checks once in its phase that the others
    are alive."""
    got = []
    for finds in (True, False):
        clean = Collectives()
        plant = Plant(0, stage, finds=finds)
        _, _, record = run_probe(tmp_path / f"{finds}", monkeypatch, plant, clean)
        ranks = (shape(clean.calls[0]), shape(clean.calls[2]))
        got.append((record["status"], *ranks, clean.start(2), clean.carried(2)))
    assert got == [found, missed]


@pytest.mark.integration
@pytest.mark.parametrize(("holder", "stage"), SWEEP)
def test_a_finding_outlives_a_lost_rank_at_each_later_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: dict[str, Any],
    holder: int,
    stage: Stage,
) -> None:
    """Integration, since it runs one job for each call of the victim's hub comm
    after the point of the finding, 2 to 43 of them, with the finding and
    without it.

    Rank `victim`, neither rank 0 nor the holder, leaves the run at each call
    after the point where rank `holder` records its finding in `stage`, and for a
    finding in work that the phase deferred, at each call after the phase queued
    that work, as a killed process leaves it: at each collective, at each frame
    of a calibration that it reads from rank 0 or sends back, at its cache plan,
    and at its check that the others are alive. The finding then leads the record
    as `verify_mismatch` in its words, naming the holder, also when the loss came
    before the deferred work ran, since the holder then runs it alone, and a
    healthy retry leaves the plan failed, also where no agreement carried it to
    rank 0 before the loss, since the holder still hands it to rank 0 at the end
    of the run (`Comm.finish`). Without the finding each loss ends the run as
    `rank_lost`. The calls are those of a run with the same plant and no loss, in
    which the peers made the same ones and rank 0 answered each of the victim's.
    The victim leaves at each of them only once the holder has reached the point
    that precedes them."""
    victim = 2 if holder != 2 else 1
    lead = words(holder, stage)
    lost = error("rank_lost", f"lost rank {victim}", victim)
    point: Point = "queued" if stage in ("defer_call", "defer_next") else "found"
    for finds in (True, False):
        plant = Plant(holder, stage, finds=finds)
        clean = Collectives()
        run_probe(tmp_path / f"clean-{finds}", monkeypatch, plant, clean)
        points = clean.points(victim, queued=point == "queued")
        got: dict[int, tuple[Any, ...]] = {}
        want: dict[int, tuple[Any, ...]] = {}
        for k in points:
            drop = Collectives(victim, drop_at=k, after=point)
            codes, _, record = run_probe(
                tmp_path / f"{finds}-{k}", monkeypatch, plant, drop
            )
            error_ = record["error"]
            if finds and error_["kind"] == "verify_mismatch":
                verdict = plan_verdict(tmp_path, [record, healthy])
                note = f"; rank {victim} also failed, rank_lost: lost rank {victim}"
                shown = error_["message"] in (lead, lead + note)
                got[k] = (
                    victim in codes,
                    error_["kind"],
                    error_["rank"],
                    shown,
                    verdict,
                )
            else:
                got[k] = (victim in codes, error_)
            if finds:
                want[k] = (False, "verify_mismatch", holder, True, "fail")
            else:
                want[k] = (False, lost)
        assert got == want


class Unlinked:
    """The hub comm of job rank 2 with no link, which notes its close."""

    _rank = 2

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_a_victim_leaves_only_once_the_plant_reached_its_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 is in the barrier that pairs with the victim's first frame, and the
    victim has no time to wait. With `after` None the victim leaves the run at
    its call `drop_at`, whatever point the plant's rank has noted. With `after`
    "queued" or "found" it leaves only once the plant's rank has reached the
    point that `after` names. Until then it fails as a hung wait does and keeps
    its link, also when the plant's rank has reached only the other point."""
    monkeypatch.setattr("support.custody.HANG_S", 0.0)
    notes: list[tuple[Point | None, Callable[[Collectives, int], None] | None]] = [
        (None, None),
        (None, Collectives.note_queued),
        (None, Collectives.note_finding),
        ("queued", None),
        ("queued", Collectives.note_finding),
        ("queued", Collectives.note_queued),
        ("found", None),
        ("found", Collectives.note_queued),
        ("found", Collectives.note_finding),
    ]
    ends = []
    for after, note in notes:
        drop = Collectives(2, drop_at=0, after=after)
        drop.install(monkeypatch)
        drop.calls[0] = [("barrier", False, None)]
        if note is not None:
            note(drop, 1)
        comm = Unlinked()
        try:
            TcpHubComm.__dict__["barrier"](comm)
        except (AssertionError, RankGone) as err:
            ends.append((type(err).__name__, str(err), comm.closed))
    assert ends == [
        ("RankGone", "", True),
        ("RankGone", "", True),
        ("RankGone", "", True),
        ("AssertionError", "the plant never reached its point 'queued'", False),
        ("AssertionError", "the plant never reached its point 'queued'", False),
        ("RankGone", "", True),
        ("AssertionError", "the plant never reached its point 'found'", False),
        ("AssertionError", "the plant never reached its point 'found'", False),
        ("RankGone", "", True),
    ]


def test_a_victim_waits_for_rank_0_to_enter_the_call_its_frame_pairs_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The plant's rank has reached the point that `after` names, but rank 0 has
    made no call yet, so the victim fails as a hung wait does and keeps its link."""
    monkeypatch.setattr("support.custody.HANG_S", 0.0)
    drop = Collectives(2, drop_at=0, after="queued")
    drop.install(monkeypatch)
    drop.note_queued(1)
    comm = Unlinked()
    with pytest.raises(AssertionError) as err:
        TcpHubComm.__dict__["barrier"](comm)
    assert (str(err.value), comm.closed) == (
        "rank 0 never entered its call 0 with 2",
        False,
    )


@pytest.mark.parametrize("later", ["raise_same", "close"])
@pytest.mark.parametrize(
    ("stage", "points"),
    [
        ("setup", 1),
        ("phase", 3),
        ("defer_call", 3),
        ("defer_next", 1),
        ("verify", 1),
        ("judge", 2),
        ("after_verify", 1),
    ],
)
def test_rank_0s_own_failure_outlives_a_lost_rank_until_its_agreement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: Stage,
    points: int,
    later: Later,
) -> None:
    """Rank 0 raises an EIO in `stage`, or a close of its fd there fails, and rank 2
    leaves the run, as a killed process leaves it, at each of the `points`
    collectives from the point of that failure through the gather of the first
    agreement after it, such as the two barriers at the end of a phase before its
    agreement. Rank 0 keeps its own failure from the capture that caught it, so
    the failure leads the record at each of them, with the loss after it. The
    collectives are those of a run with the same plant and no loss."""
    plant = Plant(0, stage, later, finds=False)
    clean = Collectives()
    run_probe(tmp_path / "clean", monkeypatch, plant, clean)
    assert clean.found is not None
    alone = later_failure(plant)
    note = "; rank 2 also failed, rank_lost: lost rank 2"
    want = ({0: 4, 1: 4}, {**alone, "message": alone["message"] + note})
    got = []
    for k in range(clean.start(2), clean.carried(2) + 1):
        drop = Collectives(2, drop_at=k)
        codes, _, record = run_probe(tmp_path / f"{k}", monkeypatch, plant, drop)
        got.append((codes, record["error"]))
    assert got == [want] * points


class PeerThenLost(Toy):
    """Rank `finder` finds wrong data in the phase, which passes, and in verify
    rank 2 leaves the run as a killed process does, so the others meet the loss
    at verify's gather."""

    name: ClassVar[str] = "test.peer_then_lost"
    finder: ClassVar[int] = 1

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == self.finder and not self.healthy:
            words = f"rank {self.finder} read bad bytes"
            ctx.check(phase.name).read(b"x", lambda got: words)

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and not self.healthy:
            drop_rank(ctx.comm)
        ctx.comm.gather(None)


@pytest.mark.parametrize("finder", [0, 1])
def test_a_peer_phase_finding_survives_a_loss_in_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    finder: int,
) -> None:
    """Wrong data that rank 0 or rank 1 found in a passing phase reached rank 0
    in the phase's agreement, so a rank lost in verify follows it in the record,
    and a healthy retry leaves the plan failed."""
    monkeypatch.setattr(PeerThenLost, "finder", finder)
    _, path, record = run(tmp_path, monkeypatch, PeerThenLost, 3)
    code, verdict, _ = fails_the_plan(
        tmp_path, monkeypatch, PeerThenLost, 3, path, capsys
    )
    assert (record["error"], code, verdict) == (
        {
            "kind": "verify_mismatch",
            "message": f"rank {finder} read bad bytes; rank 2 also failed, "
            "rank_lost: lost rank 2",
            "rank": finder,
            "capability": None,
        },
        5,
        "fail",
    )


class VerifyThenLost(Toy):
    """Rank `finder` finds wrong data in verify, and waits for `written` when it is
    set, as a rank still busy reading, before verify's gather, where the others
    meet rank 2, which left the run as a killed process does as it began verify."""

    name: ClassVar[str] = "test.verify_then_lost"
    finder: ClassVar[int] = 1
    written: ClassVar[threading.Event | None] = None

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        me = ctx.rank.rank
        if me == 2:
            drop_rank(ctx.comm)
        if me == self.finder:
            words = f"rank {self.finder} read bad bytes in verify"
            ctx.check("verify").read(b"x", lambda got: words)
            if self.written is not None:
                assert self.written.wait(HANG_S), "rank 0 wrote no record"
        ctx.comm.gather(None)


@pytest.mark.parametrize("finder", [0, 1])
def test_a_verify_finding_survives_a_loss_at_verify_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finder: int
) -> None:
    """Wrong data that a rank found in verify leads the record when a rank is lost
    at verify's own gather, before any agreement carried it."""
    monkeypatch.setattr(VerifyThenLost, "finder", finder)
    _, _, record = run(tmp_path, monkeypatch, VerifyThenLost, 3)
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": f"rank {finder} read bad bytes in verify; rank 2 also failed, "
        "rank_lost: lost rank 2",
        "rank": finder,
        "capability": None,
    }


def leave_once_told_of_a_loss(comm: Any) -> None:
    """Make this rank leave the run as a killed process does, by `drop_rank`, once
    a broadcast of `comm` raises `RankLost`, as when it learns that a step failed
    on a lost rank or a collective mismatch, so it never hands rank 0 its store
    at the end of the run."""
    told = comm.broadcast

    def broadcast(obj: Any) -> Any:
        try:
            return told(obj)
        except RankLost:
            drop_rank(comm)

    comm.broadcast = broadcast


def gather_cut_on_rank_0(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Return an event that rank 0 sets once a loss ended a gather of its comm."""
    cut = threading.Event()
    collect = TcpHubComm._collect

    def watched(comm: TcpHubComm, op: str, seq: int, *rest: Any) -> Any:
        try:
            return collect(comm, op, seq, *rest)
        except RankLost:
            if (comm._rank, op) == (0, "gather"):
                cut.set()
            raise

    monkeypatch.setattr(TcpHubComm, "_collect", watched)
    return cut


class FrameThenLost(Toy):
    """Rank 1 finds wrong data in verify, or with `raises` its verify raises
    `IoError`, and it leaves the run as a killed process does once it learns that
    the verify step failed on a lost rank or a collective mismatch, so it never
    hands rank 0 its store at the end of the run. Rank 2 waits in verify until
    rank 0 has read rank 1's frame of the verify step's agreement, then leaves
    the run the same way, under `how` `lost`, or calls a barrier, under
    `out_of_step`, so rank 0 meets it inside that gather."""

    name: ClassVar[str] = "test.frame_then_lost"
    how: ClassVar[str] = "lost"
    raises: ClassVar[bool] = False
    read: ClassVar[threading.Event] = threading.Event()

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        comm = ctx.comm
        if ctx.rank.rank == 1:
            leave_once_told_of_a_loss(comm)
            if self.raises:
                raise IoError("read of /t/x raised EIO")
            ctx.check("verify").read(b"x", lambda got: "rank 1 read bad bytes")
        if ctx.rank.rank == 2:
            assert self.read.wait(HANG_S), "rank 0 never read rank 1's frame"
            if self.how == "lost":
                drop_rank(comm)
            comm.barrier()


def run_frame_then_lost(
    root: Path, monkeypatch: pytest.MonkeyPatch, how: str, raises: bool, sent: str
) -> tuple[dict[int, int], Path, dict[str, Any]]:
    """Run `FrameThenLost` on 3 thread ranks under `root` with `how` and `raises`,
    rank 2 going on once rank 0's gather has read a frame of rank 1 that holds
    `sent`, and return what `run` returns."""
    monkeypatch.setattr(FrameThenLost, "how", how)
    monkeypatch.setattr(FrameThenLost, "raises", raises)
    monkeypatch.setattr(FrameThenLost, "read", threading.Event())
    check = TcpHubComm._check

    def watched(comm: TcpHubComm, peer: int, op: str, *frame: Any) -> Any:
        got = check(comm, peer, op, *frame)
        if (comm._rank, peer, op) == (0, 1, "gather") and sent in str(got):
            FrameThenLost.read.set()
        return got

    monkeypatch.setattr(TcpHubComm, "_check", watched)
    return run(root, monkeypatch, FrameThenLost, 3)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("how", "note"),
    [
        pytest.param("lost", "rank 2 also failed, rank_lost: lost rank 2", id="lost"),
        pytest.param(
            "out_of_step",
            r"also failed, internal: rank 0 expected frame gather (\d+) and rank 2 "
            r"sent arrive \1: the ranks called collectives in different orders",
            id="out_of_step",
        ),
    ],
)
def test_a_frame_that_reached_rank_0_outlives_a_loss_in_its_gather(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    how: str,
    note: str,
) -> None:
    """Rank 0 reads rank 1's frame of the verify step's agreement, which carries
    rank 1's wrong data, then meets rank 2's loss, or rank 2's frame of a barrier,
    in the same gather, and rank 1 leaves the run before its end. Rank 1's wrong
    data leads the record, with the loss or the mismatch after it, and beside a
    healthy retry `prism report --plan` fails the plan on it with exit 5, in its
    JSON verdict and criteria, its text verdict, and the findings of its summary.
    The findings are compared without `slow op`, `degraded timing`, and
    `imbalanced`, which turn here on measured times: the phase's slowest op
    against its p50, its skew bound against its wall, and the share of its wall
    in which its ranks were active together (`summary._phase_hits`,
    `evaluate.phase_caveats`). Its two runs of three ranks and two reports took
    over 2 s under coverage on a loaded host, so it is an integration test."""
    _, path, record = run_frame_then_lost(
        tmp_path, monkeypatch, how, False, "read bad bytes"
    )
    judged = retried(tmp_path, monkeypatch, FrameThenLost, 3, path, capsys)
    error = record["error"]
    pattern = (
        rf"rank 1 read bad bytes; {note}; rank 1 also failed, rank_lost: lost rank 1"
    )
    assert (error["kind"], error["rank"]) == ("verify_mismatch", 1)
    assert re.fullmatch(pattern, error["message"]), error["message"]
    assert judged._replace(findings=untimed(judged.findings)) == (
        5,
        "fail",
        [("verify", "fail", "verify mismatch")],
        (
            "verdict: fail, no criteria of its own, built-in checks failed in 1 "
            "cell; first: test.frame_then_lost verify: verify mismatch"
        ),
        ["few repeats", "run failed", "verify mismatch"],
    )


def test_a_failure_that_reached_rank_0_outlives_a_loss_in_its_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's verify raises `IoError`, and rank 0 reads rank 1's frame of the
    verify step's agreement, which carries that failure, then meets rank 2's loss
    in the same gather, and rank 1 leaves the run before its end. Rank 1's
    `io_error`, an ordinary failure, leads the record, with both losses after it.
    A rank 0 that kept the store of each frame it read in a gather that a loss
    ended, but not its failure, led the record with rank 2's loss."""
    _, _, record = run_frame_then_lost(tmp_path, monkeypatch, "lost", True, "EIO")

    assert record["error"] == error(
        "io_error",
        "read of /t/x raised EIO; rank 2 also failed, rank_lost: lost rank 2; "
        "rank 1 also failed, rank_lost: lost rank 1",
        1,
    )


class TornFrameThenLost(Toy):
    """Rank 1's verify raises EIO, which the ranks agree on. In the last teardown
    every rank takes a step whose part on rank 1 raises EIO, and rank 1 leaves
    the run as a killed process does once it learns that the step failed on a
    lost rank, so it never hands rank 0 its raise at the end of the run. Rank 2
    leaves the run the same way before its part, once rank 0 has read rank 1's
    frame of the step's agreement, so rank 0 meets the loss inside that gather.
    Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.torn_frame_then_lost"
    read: ClassVar[threading.Event] = threading.Event()

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            raise OSError(errno.EIO, "verify", "v")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        comm = ctx.comm
        me = ctx.rank.rank
        if me == 1:
            leave_once_told_of_a_loss(comm)
        if me == 2:
            assert self.read.wait(HANG_S), "rank 0 never read rank 1's frame"
            drop_rank(comm)
        ctx.step(partial(self._part, me))

    def _part(self, rank: int) -> Json:
        if rank == 1:
            raise OSError(errno.EIO, "teardown step", "s")
        return None


def test_a_teardown_failure_that_reached_rank_0_outlives_a_loss_in_its_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's verify EIO is agreed, and in the last teardown rank 0 reads rank
    1's frame of a step's agreement, which carries rank 1's failed part, then
    meets rank 2's loss in the same gather, and rank 1 leaves the run before its
    end. The record keeps the agreed failure with rank 1's failed part and the
    losses as notes. A rank 0 that kept the failure of each frame it read in a
    gather that a loss ended only as a rank's failure in the step, which it keeps
    none of once the run has ended, left rank 1's part out of the record."""
    monkeypatch.setattr(TornFrameThenLost, "read", threading.Event())
    check = TcpHubComm._check

    def watched(comm: TcpHubComm, peer: int, op: str, *frame: Any) -> Any:
        got = check(comm, peer, op, *frame)
        if (comm._rank, peer, op) == (0, 1, "gather") and "teardown step" in str(got):
            TornFrameThenLost.read.set()
        return got

    monkeypatch.setattr(TcpHubComm, "_check", watched)
    codes, _, record = run(tmp_path, monkeypatch, TornFrameThenLost, 3)
    torn = "rank 1 also failed, scenario_error: [Errno 5] teardown step: 's'"
    lost_1 = "rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"]) == (
        {0: 4},
        error("scenario_error", f"{VERIFY_EIO}; {torn}; {LOST_2}; {lost_1}", 1),
    )


class FrameAfterLoss(Toy):
    """Rank 2 leaves the run in verify as a killed process does, so rank 0 meets
    its loss in the gather of the verify step's agreement while rank 1's frame
    has not come. Rank 1 finds wrong data in verify and sends its frame of that
    agreement once rank 0's gather ended (`cut`), then leaves the run the same
    way once it learns that the step failed, so it never hands rank 0 its store
    at the end of the run."""

    name: ClassVar[str] = "test.frame_after_loss"
    cut: ClassVar[threading.Event] = threading.Event()

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        if ctx.rank.rank == 1:
            leave_once_told_of_a_loss(ctx.comm)
            ctx.check("verify").read(b"x", lambda got: "rank 1 read bad bytes")
            assert self.cut.wait(HANG_S), "rank 0's gather never ended"


def test_a_frame_that_reached_rank_0_after_a_loss_in_its_gather_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 0 meets rank 2's loss in the gather of the verify step's agreement
    before rank 1's frame comes, and rank 1's frame, which carries its wrong
    data, reaches rank 0 after that, as rank 1 leaves the run before its end.
    Rank 1's wrong data leads the record, with both losses after it, and beside
    a healthy retry `prism report --plan` fails the plan on it with exit 5."""
    monkeypatch.setattr(FrameAfterLoss, "cut", gather_cut_on_rank_0(monkeypatch))
    codes, path, record = run(tmp_path, monkeypatch, FrameAfterLoss, 3)
    judged = retried(tmp_path, monkeypatch, FrameAfterLoss, 3, path, capsys)
    lost_1 = "rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"]) == (
        {0: 4},
        error("verify_mismatch", f"rank 1 read bad bytes; {LOST_2}; {lost_1}", 1),
    )
    assert judged[:3] == (5, "fail", [("verify", "fail", "verify mismatch")])


class TornFrameAfterLoss(Toy):
    """Rank 1's verify raises EIO, which the ranks agree on. In the last teardown
    every rank takes a step. Rank 2 leaves the run as a killed process does
    before its part, so rank 0 meets its loss in the gather of the step's
    agreement while rank 1's frame has not come. Rank 1's part raises EIO once
    rank 0's gather ended (`cut`), and rank 1 leaves the run the same way once
    it learns that the step failed. Nothing fails when `healthy`."""

    name: ClassVar[str] = "test.torn_frame_after_loss"
    cut: ClassVar[threading.Event] = threading.Event()

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            raise OSError(errno.EIO, "verify", "v")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        me = ctx.rank.rank
        if me == 2:
            drop_rank(ctx.comm)
        if me == 1:
            leave_once_told_of_a_loss(ctx.comm)
        ctx.step(partial(self._part, me))

    def _part(self, rank: int) -> Json:
        if rank == 1:
            assert self.cut.wait(HANG_S), "rank 0's gather never ended"
            raise OSError(errno.EIO, "teardown step", "s")
        return None


def test_a_teardown_failure_that_reached_rank_0_after_a_loss_in_its_gather_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's verify EIO is agreed, and in the last teardown rank 0 meets rank
    2's loss in the gather of a step's agreement before rank 1's frame, which
    carries rank 1's failed part, comes, and rank 1 leaves the run before its
    end. The record keeps the agreed failure with rank 1's failed part and the
    losses as notes, as when the frame came before the loss."""
    cut = gather_cut_on_rank_0(monkeypatch)
    monkeypatch.setattr(TornFrameAfterLoss, "cut", cut)
    codes, _, record = run(tmp_path, monkeypatch, TornFrameAfterLoss, 3)
    torn = "rank 1 also failed, scenario_error: [Errno 5] teardown step: 's'"
    lost_1 = "rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"]) == (
        {0: 4},
        error("scenario_error", f"{VERIFY_EIO}; {torn}; {LOST_2}; {lost_1}", 1),
    )


class RaiseAfterLoss(Toy):
    """Rank 2 leaves the run in verify as a killed process does, so rank 0 meets
    its loss in the gather of the verify step's agreement while rank 1's frame
    has not come. Once rank 0's gather ended (`cut`), rank 1's verify raises
    `IoError`, which its frame of that agreement carries, and rank 1 leaves the
    run the same way once it learns that the step failed."""

    name: ClassVar[str] = "test.raise_after_loss"
    cut: ClassVar[threading.Event] = threading.Event()

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        if ctx.rank.rank == 1:
            leave_once_told_of_a_loss(ctx.comm)
            assert self.cut.wait(HANG_S), "rank 0's gather never ended"
            raise IoError("read of /t/x raised EIO")


def test_a_failure_that_reached_rank_0_after_a_loss_before_any_told_one_leads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No failure was told when rank 0 meets rank 2's loss in the gather of the
    verify step's agreement, before rank 1's frame, which carries rank 1's
    failed verify, comes, and rank 1 leaves the run before its end. Rank 1's
    failure leads the record, as rank 1's failure in that step, with both
    losses after it."""
    monkeypatch.setattr(RaiseAfterLoss, "cut", gather_cut_on_rank_0(monkeypatch))
    codes, _, record = run(tmp_path, monkeypatch, RaiseAfterLoss, 3)
    lost_1 = "rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"]) == (
        {0: 4},
        error("io_error", f"read of /t/x raised EIO; {LOST_2}; {lost_1}", 1),
    )


class ProbedThenLost(Toy):
    """Rank 2 leaves the run in verify as a killed process does, and rank 0 meets
    its loss outside any collective, in the probe of the hub that a wait for
    workers makes (`check_alive`). Rank 1 finds wrong data in verify, sends its
    frame of the verify step's agreement once rank 0 met the loss (`seen`), and
    leaves the run the same way once it learns that the step failed, so it
    never hands rank 0 its store at the end of the run."""

    name: ClassVar[str] = "test.probed_then_lost"
    left: ClassVar[threading.Event] = threading.Event()
    seen: ClassVar[threading.Event] = threading.Event()
    met: ClassVar[list[str]] = []

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.healthy:
            return
        me = ctx.rank.rank
        if me == 2:
            try:
                drop_rank(ctx.comm)
            finally:
                self.left.set()
        if me == 0:
            assert isinstance(ctx.comm, TcpHubComm)
            assert self.left.wait(HANG_S), "rank 2 never left"
            # The closed link reads as ready once its end of file has come.
            select.select([ctx.comm._links[1]], [], [], HANG_S)
            try:
                ctx.comm.check_alive()
            except RankLost as err:
                self.met.append(str(err))
                raise
            finally:
                self.seen.set()
        if me == 1:
            leave_once_told_of_a_loss(ctx.comm)
            ctx.check("verify").read(b"x", lambda got: "rank 1 read bad bytes")
            assert self.seen.wait(HANG_S), "rank 0 never probed the hub"


def test_a_frame_that_reached_rank_0_after_a_loss_its_probe_met_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 0 meets rank 2's loss in verify by `check_alive`, outside any gather,
    as `agent.session` and `agent.tools` do in a wait for their workers, and rank
    1's frame of the verify step's agreement, which carries its wrong data,
    reaches rank 0 after that, as rank 1 leaves the run before its end. Rank 1's
    wrong data leads the record, with both losses after it, and beside a
    healthy retry `prism report --plan` fails the plan on it with exit 5."""
    monkeypatch.setattr(ProbedThenLost, "left", threading.Event())
    monkeypatch.setattr(ProbedThenLost, "seen", threading.Event())
    monkeypatch.setattr(ProbedThenLost, "met", [])
    codes, path, record = run(tmp_path, monkeypatch, ProbedThenLost, 3)
    judged = retried(tmp_path, monkeypatch, ProbedThenLost, 3, path, capsys)
    lost_1 = "rank 1 also failed, rank_lost: lost rank 1"
    assert (codes, record["error"], ProbedThenLost.met) == (
        {0: 4},
        error("verify_mismatch", f"rank 1 read bad bytes; {LOST_2}; {lost_1}", 1),
        ["lost rank 2"],
    )
    assert judged[:3] == (5, "fail", [("verify", "fail", "verify mismatch")])


def test_a_busy_ranks_finding_survives_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wrong data that rank 1 found in verify leads the record when rank 1 is still
    busy as rank 2 is lost and rank 0 writes the record, without a real wait:
    rank 1 waits until rank 0 wrote it."""
    written = threading.Event()

    def write(record: Any, out_dir: Path) -> Path:
        try:
            return write_record(record, out_dir)
        finally:
            written.set()

    monkeypatch.setattr(prism_bench.runner, "write_record", write)
    monkeypatch.setattr(VerifyThenLost, "written", written)
    _, _, record = run(tmp_path, monkeypatch, VerifyThenLost, 3)
    assert record["error"] == {
        "kind": "verify_mismatch",
        "message": "rank 1 read bad bytes in verify; rank 2 also failed, "
        "rank_lost: lost rank 2",
        "rank": 1,
        "capability": None,
    }


def victim_of(holder: int) -> int:
    """Return the rank that leaves the run beside a finding of rank `holder`: rank
    2, or rank 1 when the holder is rank 2, so neither is rank 0's or the
    holder's."""
    return 2 if holder != 2 else 1


class JudgedAfterLoss(Toy):
    """Rank `holder` passes to `defer_close` the write end of a pipe whose read end
    it keeps in `pipes`, passes to `defer_call` a barrier, which meets the other
    ranks, and queues a judge of its read with `defer_call`, or with
    `defer_next`, as `queue` says. Before all of them, under `before` "close" it
    passes to `defer_close` an fd that no process holds, whose close fails, and
    under "emfile" it passes to `defer_call` a call that raises EMFILE. Under
    `report` "check" the judge records bad bytes with a check, under "raise" it
    raises them as `VerifyMismatch`, under "eio" it records them and then raises
    EIO, and under "clean" its check finds nothing wrong. The holder notes in
    `events` "call" as its deferred barrier starts, and, as its judge starts,
    "closed" when the write end is closed by then, and "judge". Rank
    `victim_of(holder)` leaves the run as a killed process does: in the phase,
    at a barrier that every other rank meets there, under `at` "phase", or as
    its phase ends, so the others meet the loss after the window, at the barrier
    that the holder deferred or at the runner's first barrier, under `at`
    "window". Under `at` "mismatch" it calls a gather where every other rank
    calls that barrier, so the ranks fall out of step there."""

    name: ClassVar[str] = "test.judged_after_loss"
    holder: ClassVar[int] = 0
    queue: ClassVar[str] = "next"
    at: ClassVar[str] = "phase"
    report: ClassVar[str] = "check"
    before: ClassVar[str] = "none"
    pipes: ClassVar[dict[int, int]] = {}
    events: ClassVar[list[str]] = []

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if self.healthy:
            return
        me = ctx.rank.rank
        if me == self.holder:
            if self.before == "close":
                ctx.defer_close(BAD_FD)
            elif self.before == "emfile":
                ctx.defer_call(out_of_fds)
            self.pipes[me], write = os.pipe()
            ctx.defer_close(write)
            ctx.defer_call(partial(self._barrier, ctx))
            defer = ctx.defer_call if self.queue == "call" else ctx.defer_next
            defer(partial(self._judged, ctx, phase.name))
        victim = me == victim_of(self.holder)
        if victim and self.at == "mismatch":
            ctx.comm.gather(None)
        elif victim:
            drop_rank(ctx.comm)
        if self.at in ("phase", "mismatch"):
            ctx.comm.barrier()

    def _barrier(self, ctx: RunContext) -> None:
        self.events.append("call")
        ctx.comm.barrier()

    def _judged(self, ctx: RunContext, stage: str) -> None:
        if closed(self.pipes[ctx.rank.rank]):
            self.events.append("closed")
        self.events.append("judge")
        found = f"rank {ctx.rank.rank} read bad bytes in {self.queue}"
        if self.report == "raise":
            raise VerifyMismatch(found)
        ctx.check(stage).read(
            b"x", lambda got: None if self.report == "clean" else found
        )
        if self.report == "eio":
            raise OSError(errno.EIO, "planted", "x")


JUDGED_AFTER_LOSS = [
    pytest.param(queue, at, id=f"{queue}-{at}")
    for queue, at in (("call", "phase"), ("next", "phase"), ("next", "window"))
]
"""Each queue of a judge with a point of the loss before the judge runs: in the
phase, before the runner calls the `defer_call` and `defer_next` work, and after
the window, before it calls the `defer_next` work."""


def run_judged_after_loss(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: int,
    queue: str,
    at: str,
    report: str = "check",
    before: str = "none",
) -> tuple[dict[int, int], Path, dict[str, Any], list[str]]:
    """Run `JudgedAfterLoss` with `holder`, `queue`, `at`, `report`, and `before` on
    3 thread ranks under `root`, and return what `run` returns and the holder's
    `events`, closing every read end."""
    pipes: dict[int, int] = {}
    events: list[str] = []
    monkeypatch.setattr(JudgedAfterLoss, "pipes", pipes)
    monkeypatch.setattr(JudgedAfterLoss, "events", events)
    monkeypatch.setattr(JudgedAfterLoss, "holder", holder)
    monkeypatch.setattr(JudgedAfterLoss, "queue", queue)
    monkeypatch.setattr(JudgedAfterLoss, "at", at)
    monkeypatch.setattr(JudgedAfterLoss, "report", report)
    monkeypatch.setattr(JudgedAfterLoss, "before", before)
    try:
        codes, path, record = run(root, monkeypatch, JudgedAfterLoss, 3)
    finally:
        for read in pipes.values():
            os.close(read)
    return codes, path, record, events


def closed(read: int) -> bool:
    """Return whether the write end of the pipe whose read end is `read` is closed,
    so `read` reads end of file."""
    os.set_blocking(read, False)
    try:
        return os.read(read, 1) == b""
    except BlockingIOError:
        return False


def out_of_fds() -> None:
    """Fail as a call does in a process out of file descriptors."""
    raise OSError(errno.EMFILE, "Too many open files")


@pytest.mark.parametrize(
    ("before", "report"),
    [
        ("none", "check"),
        ("close", "check"),
        ("emfile", "check"),
        ("none", "raise"),
        ("none", "eio"),
    ],
)
@pytest.mark.parametrize(("queue", "at"), JUDGED_AFTER_LOSS)
@pytest.mark.parametrize("holder", [0, 1, 2])
def test_a_survivor_judges_its_deferred_reads_after_a_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holder: int,
    queue: str,
    at: str,
    before: str,
    report: str,
) -> None:
    """A rank lost before the work that rank `holder`'s phase deferred can run
    leaves that rank to run it alone: it closes the deferred fd, then calls the
    deferred barrier, which raises the loss at once, then the judge after it, in
    the same queue or in the next, which still records its finding, so the holder
    ends with its own wrong data, the loss after it. A failed close or an EMFILE
    in the deferred work before the judge, a judge that raises its finding, and
    an EIO after the finding change none of it, except that a failed close or an
    EMFILE that the holder met after the window, before its deferred barrier
    met the loss, follows its wrong data as its own failure."""
    victim = victim_of(holder)
    codes, _, _, events = run_judged_after_loss(
        tmp_path, monkeypatch, holder, queue, at, report, before
    )
    met = {
        "none": "",
        "close": f"; rank {holder} also failed, io_error: close of fd {BAD_FD} "
        "raised EBADF",
        "emfile": f"; rank {holder} also failed, scenario_error: [Errno 24] Too "
        f"many open files; {SPENT}",
    }
    own = met[before] if at == "window" else ""
    found = (
        f"prism: error: rank {holder} read bad bytes in {queue}{own}; rank {victim} "
        f"also failed, rank_lost: lost rank {victim}"
    )
    survivors = {r: 4 for r in range(WORLD) if r != victim}
    assert (codes, found in capsys.readouterr().err, events) == (
        survivors,
        True,
        ["call", "closed", "judge"],
    )


@pytest.mark.parametrize(("queue", "at"), JUDGED_AFTER_LOSS)
@pytest.mark.parametrize("holder", [0, 1, 2])
def test_a_deferred_judge_that_a_loss_preceded_leads_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holder: int,
    queue: str,
    at: str,
) -> None:
    """The finding of a judge that rank `holder` queued for its read, which runs
    only after a rank was lost, leads the record as `verify_mismatch` naming the
    holder, with the loss after it, and a healthy retry leaves the plan
    failed."""
    victim = victim_of(holder)
    _, path, record, _ = run_judged_after_loss(tmp_path, monkeypatch, holder, queue, at)
    code, verdict, _ = fails_the_plan(
        tmp_path, monkeypatch, JudgedAfterLoss, 3, path, capsys
    )
    assert (record["error"], code, verdict) == (
        {
            "kind": "verify_mismatch",
            "message": f"rank {holder} read bad bytes in {queue}; rank {victim} "
            f"also failed, rank_lost: lost rank {victim}",
            "rank": holder,
            "capability": None,
        },
        5,
        "fail",
    )


FOUND_AFTER_LOSS = {
    "kind": "verify_mismatch",
    "message": "rank 0 read bad bytes in {queue}; rank 2 also failed, "
    "rank_lost: lost rank 2",
    "rank": 0,
    "capability": None,
}
"""The error of a record whose rank 0 judged wrong data alone after rank 2's
loss, for each queue of the judge."""


@pytest.mark.parametrize(("queue", "at"), JUDGED_AFTER_LOSS)
@pytest.mark.parametrize(
    ("report", "error"),
    [
        pytest.param("raise", FOUND_AFTER_LOSS, id="raise"),
        pytest.param("eio", FOUND_AFTER_LOSS, id="eio"),
        pytest.param(
            "clean",
            {
                "kind": "rank_lost",
                "message": "lost rank 2",
                "rank": 2,
                "capability": None,
            },
            id="clean",
        ),
    ],
)
def test_a_deferred_judge_after_a_loss_runs_under_capture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    queue: str,
    at: str,
    report: str,
    error: dict[str, Any],
) -> None:
    """A judge that rank 0 runs alone after the loss and that raises its wrong data
    as `VerifyMismatch` leads the record with it, the loss after it, as one that
    records it with a check does, also when it raises EIO once it recorded it,
    and one that finds nothing wrong leaves the loss as the record's error,
    though the barrier queued before it raised the loss a second time."""
    _, _, record, _ = run_judged_after_loss(tmp_path, monkeypatch, 0, queue, at, report)
    message = error["message"].format(queue=queue)
    assert record["error"] == {**error, "message": message}


@pytest.mark.parametrize("queue", ["call", "next"])
@pytest.mark.parametrize("holder", [0, 1, 2])
def test_a_deferred_judge_outlives_a_collective_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    holder: int,
    queue: str,
) -> None:
    """Rank `victim_of(holder)` calls a gather where every other rank calls a
    barrier, after rank `holder` queued its judge. Every rank meets the mismatch,
    which ends the run as a loss does, and the holder runs its deferred work
    alone, so its finding leads its own error, the mismatch after it. The holder
    hands the finding to rank 0 at the end of the run (`Comm.finish`), so it leads
    the record for every holder, and every rank exits 4, the record's code. The
    holder prints its own error, and rank 0 prints the record's, the same
    words."""
    victim = victim_of(holder)
    codes, _, record, events = run_judged_after_loss(
        tmp_path, monkeypatch, holder, queue, "mismatch"
    )
    mismatch = (
        rf"rank 0 expected frame arrive \d+ and rank {victim} sent gather \d+: the "
        "ranks called collectives in different orders"
    )
    found = f"rank {holder} read bad bytes in {queue}; also failed, internal: "
    error = record["error"]
    lines = [
        line.removeprefix("prism: error: ")
        for line in capsys.readouterr().err.splitlines()
        if line.startswith(f"prism: error: rank {holder} read bad bytes")
    ]
    assert (
        codes,
        error["kind"],
        error["rank"],
        bool(re.fullmatch(f"{found}{mismatch}", error["message"])),
        [bool(re.fullmatch(f"{found}{mismatch}", line)) for line in lines],
        events,
    ) == (
        {r: 4 for r in range(WORLD)},
        "verify_mismatch",
        holder,
        True,
        [True] if holder == 0 else [True, True],
        ["call", "closed", "judge"],
    )


class JudgedDocs(Toy):
    """Each rank's verify returns its rank as its doc, rank 1's raises EIO
    instead when `fails`, and rank 0's judge keeps in `docs` each list of docs it
    gets and finds them wrong."""

    name: ClassVar[str] = "test.judged_docs"
    fails: ClassVar[bool] = True
    docs: ClassVar[list[list[Json]]] = []

    def verify(self, ctx: RunContext, params: ParamsBase) -> Json:
        if ctx.rank.rank == 1 and self.fails:
            raise OSError(errno.EIO, "planted", "x")
        return ctx.rank.rank

    def judge(self, ctx: RunContext, params: ParamsBase, docs: list[Json]) -> None:
        self.docs.append(list(docs))
        ctx.check("judge").read(docs, lambda got: f"judge read {got}")


@pytest.mark.parametrize(
    ("fails", "docs", "error"),
    [
        pytest.param(
            True,
            [],
            {
                "kind": "scenario_error",
                "message": "[Errno 5] planted: 'x'",
                "rank": 1,
                "capability": None,
            },
            id="a-verify-failed",
        ),
        pytest.param(
            False,
            [[0, 1, 2]],
            {
                "kind": "verify_mismatch",
                "message": "judge read [0, 1, 2]",
                "rank": 0,
                "capability": None,
            },
            id="every-verify-passed",
        ),
    ],
)
def test_the_judge_runs_only_on_every_ranks_doc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
    docs: list[list[Json]],
    error: dict[str, Any],
) -> None:
    """Rank 0's judge runs once every rank's verify returned its doc, with the docs
    in rank order, and never while a rank's verify failed, so it never judges a
    missing doc."""
    monkeypatch.setattr(JudgedDocs, "fails", fails)
    monkeypatch.setattr(JudgedDocs, "docs", [])
    _, _, record = run(tmp_path, monkeypatch, JudgedDocs, 3)
    assert (JudgedDocs.docs, record["error"]) == (docs, error)


class Exchanged(Toy):
    """Each rank's `exchange` returns `share <rank>`, rank 1's raises EIO instead
    when `fails`, rank 2's first records wrong data when `finds`, and each rank's
    verify keeps in `seen` the shares it got."""

    name: ClassVar[str] = "test.exchanged"
    fails: ClassVar[bool] = False
    finds: ClassVar[bool] = False
    seen: ClassVar[dict[int, list[Json]]] = {}

    def exchange(self, ctx: RunContext, params: ParamsBase) -> Json:
        me = ctx.rank.rank
        if me == 2 and self.finds:
            ctx.check("verify").read(b"x", lambda got: "rank 2 read bad bytes")
        if me == 1 and self.fails:
            raise OSError(errno.EIO, "planted", "x")
        return f"share {me}"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        self.seen[ctx.rank.rank] = list(ctx.shared)


EVERY_SHARE: list[Json] = ["share 0", "share 1", "share 2"]
NO_SHARE_OF_1: list[Json] = ["share 0", None, "share 2"]


@pytest.mark.parametrize(
    ("fails", "finds", "seen", "error"),
    [
        pytest.param(
            False,
            False,
            dict.fromkeys(range(3), EVERY_SHARE),
            None,
            id="every-exchange-passed",
        ),
        pytest.param(
            True,
            False,
            dict.fromkeys((0, 2), NO_SHARE_OF_1),
            error("scenario_error", "[Errno 5] planted: 'x'", 1),
            id="an-exchange-failed",
        ),
        pytest.param(
            True,
            True,
            dict.fromkeys((0, 2), NO_SHARE_OF_1),
            error(
                "verify_mismatch",
                "rank 2 read bad bytes; rank 1 also failed, scenario_error: "
                "[Errno 5] planted: 'x'",
                2,
            ),
            id="a-finding-in-exchange",
        ),
    ],
)
def test_every_rank_verifies_with_every_share(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
    finds: bool,
    seen: dict[int, list[Json]],
    error: dict[str, Any] | None,
) -> None:
    """The verify step gives each rank every rank's `exchange` share in rank order
    before its verify. A rank whose `exchange` raised shares None and skips its
    verify, and the others still verify, so none waits for it, and a finding
    recorded in `exchange` leads the record as one recorded in verify does."""
    monkeypatch.setattr(Exchanged, "fails", fails)
    monkeypatch.setattr(Exchanged, "finds", finds)
    monkeypatch.setattr(Exchanged, "seen", {})
    codes, _, record = run(tmp_path, monkeypatch, Exchanged, 3)
    code = 0 if error is None else 4
    assert (codes, Exchanged.seen, record["error"]) == (
        dict.fromkeys(range(3), code),
        seen,
        error,
    )


def test_no_scenario_that_runs_per_rank_exchanges_or_judges() -> None:
    """A neighbor job's pass runs only some ranks' verify, and a neighbor or a
    target list gives the ranks more than one scenario or rank 0, so the gather
    of an `exchange` or the docs of a `judge` would not line up across the ranks.
    No scenario of `runner.PER_RANK_SCENARIOS`, the only ones such a job runs,
    defines either."""
    hooks = [
        (name, hook)
        for name in sorted(prism_bench.runner.PER_RANK_SCENARIOS)
        for hook in ("exchange", "judge")
        if hasattr(load_scenario(name), hook)
    ]
    assert hooks == []


class FoundInVerify(Toy):
    """Rank 1 finds wrong data in verify, which raises nothing, and every rank
    queues an `after_verify` call that notes its rank in `called`."""

    name: ClassVar[str] = "test.found_in_verify"
    called: ClassVar[list[int]] = []

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            words = "rank 1 read bad bytes in verify"
            ctx.check("verify").read(b"x", lambda got: words)
        ctx.after_verify(partial(self.called.append, ctx.rank.rank))


def test_a_finding_fails_the_verify_step_that_carries_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verify step's agreement settles what rank 0 holds, so a finding that a
    verify recorded without raising fails that step, and no rank calls what its
    verify queued for after every verify passed."""
    monkeypatch.setattr(FoundInVerify, "called", [])
    codes, _, record = run(tmp_path, monkeypatch, FoundInVerify, 3)
    assert (codes, FoundInVerify.called, record["error"]) == (
        {0: 4, 1: 4, 2: 4},
        [],
        {
            "kind": "verify_mismatch",
            "message": "rank 1 read bad bytes in verify",
            "rank": 1,
            "capability": None,
        },
    )


Handed = Literal[
    "share",
    "doc",
    "setup raw",
    "phase raw",
    "verify raw",
    "after_verify raw",
    "judge raw",
    "teardown raw",
]
"""What a rank hands the runner that JSON cannot encode: its `exchange` share,
its verify doc, or a raw doc that it kept in setup, in its phase, in verify, in
a call that verify queued with `after_verify`, in rank 0's judge, or in its
teardown."""


class Unencodable(Toy):
    """Rank 1, or rank 0 in its judge, finds wrong data, when `finds`, where it
    hands the runner what `handed` names, a value that JSON cannot encode: a set
    as its `exchange` share, bytes as its verify doc or as a raw doc of its phase
    kept in setup or in the phase, or a path as a raw doc of verify kept in
    verify, in an `after_verify` call, in the judge, or in teardown. With a raw
    doc kept in setup, the phase is `cold`."""

    name: ClassVar[str] = "test.unencodable"
    handed: ClassVar[Handed] = "doc"
    finds: ClassVar[bool] = True

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        cold = self.handed == "setup raw"
        cache = CachePolicy.COLD if cold else CachePolicy.AS_IS
        return [PhaseSpec("read", SpanKind.MEASURED, cache, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if self._hands(ctx, "setup raw", "setup"):
            ctx.keep_raw("read", b"fio says hello")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if self._hands(ctx, "phase raw", phase.name):
            ctx.keep_raw(phase.name, b"fio says hello")

    def exchange(self, ctx: RunContext, params: ParamsBase) -> Json:
        return {1, 2} if self._hands(ctx, "share", "verify") else None

    def verify(self, ctx: RunContext, params: ParamsBase) -> Json:
        if self._hands(ctx, "verify raw", "verify"):
            ctx.keep_raw("verify", Path("/w/f"))
        ctx.after_verify(partial(self._after, ctx))
        return b"digest" if self._hands(ctx, "doc", "verify") else None

    def judge(self, ctx: RunContext, params: ParamsBase, docs: list[Json]) -> None:
        if self._hands(ctx, "judge raw", "judge", 0):
            ctx.keep_raw("verify", Path("/w/f"))

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if self._hands(ctx, "teardown raw", "teardown"):
            ctx.keep_raw("verify", Path("/w/f"))

    def _after(self, ctx: RunContext) -> None:
        if self._hands(ctx, "after_verify raw", "after_verify"):
            ctx.keep_raw("verify", Path("/w/f"))

    def _hands(
        self, ctx: RunContext, handed: Handed, stage: str, rank: int = 1
    ) -> bool:
        """Return whether this rank, `rank`, hands `handed` here, and record its
        finding in `stage` first when it finds one."""
        if ctx.rank.rank != rank or self.handed != handed:
            return False
        if self.finds:
            words = f"rank {rank} read bad bytes before its {handed}"
            ctx.check(stage).read(b"x", lambda got: words)
        return True


def cold_fails(
    policy: CachePolicy,
    paths: Sequence[str],
    sizes: Sequence[int] | None,
) -> Prepared:
    """A `prepare_cache` that raises EIO on every rank for a `cold` phase, which
    fails the phase before its window, and leaves the cache as it is otherwise."""
    if policy is CachePolicy.COLD:
        raise IoError("cannot drop the page cache: EIO")
    return as_is(policy, paths, sizes)


@pytest.mark.parametrize("finds", [True, False])
@pytest.mark.parametrize(
    ("handed", "words"),
    [
        pytest.param(
            "share",
            "a share of exchange that JSON cannot encode: Object of type set is not "
            "JSON serializable",
            id="share",
        ),
        pytest.param(
            "doc",
            "a doc of verify that JSON cannot encode: Object of type bytes is not "
            "JSON serializable",
            id="doc",
        ),
        pytest.param(
            "setup raw",
            "a raw doc of phase read that JSON cannot encode: Object of type bytes "
            "is not JSON serializable",
            id="setup-raw",
        ),
        pytest.param(
            "phase raw",
            "a raw doc of phase read that JSON cannot encode: Object of type bytes "
            "is not JSON serializable",
            id="phase-raw",
        ),
        pytest.param(
            "verify raw",
            "a raw doc of verify that JSON cannot encode: Object of type PosixPath "
            "is not JSON serializable",
            id="verify-raw",
        ),
        pytest.param(
            "after_verify raw",
            "a raw doc of verify that JSON cannot encode: Object of type PosixPath "
            "is not JSON serializable",
            id="after-verify-raw",
        ),
        pytest.param(
            "judge raw",
            "a raw doc of verify that JSON cannot encode: Object of type PosixPath "
            "is not JSON serializable",
            id="judge-raw",
        ),
        pytest.param(
            "teardown raw",
            "a raw doc of verify that JSON cannot encode: Object of type PosixPath "
            "is not JSON serializable",
            id="teardown-raw",
        ),
    ],
)
def test_a_value_json_cannot_encode_fails_its_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handed: Handed,
    words: str,
    finds: bool,
) -> None:
    """A share, a doc, or a raw doc that JSON cannot encode is a bug in the
    scenario, which fails the step of its rank that made it as `internal` (exit
    70) before any rank sends it, rank 0's judge included. So the rank still
    meets every other rank with its store, and its finding leads the record with
    the bug after it. A raw doc kept in setup fails setup, so a phase that then
    fails before its window never sends it."""
    monkeypatch.setattr(Unencodable, "handed", handed)
    monkeypatch.setattr(Unencodable, "finds", finds)
    codes, _, record = run(
        tmp_path, monkeypatch, Unencodable, 3, prepare_cache=cold_fails
    )
    rank = 0 if handed == "judge raw" else 1
    want = error("internal", words, rank)
    if finds:
        lead = f"rank {rank} read bad bytes before its {handed}"
        note = f"rank {rank} also failed, internal: {words}"
        want = error("verify_mismatch", f"{lead}; {note}", rank)
    assert (codes, record["error"]) == (
        dict.fromkeys(range(3), 4 if finds else 70),
        want,
    )


class RawThenLost(Toy):
    """Rank 0 keeps bytes, which JSON cannot encode, as the raw doc of its phase,
    and rank 2 leaves the run in the phase as a killed process does, so the
    others meet the loss at a barrier there, before the phase's agreement.
    Nothing is planted when `healthy`."""

    name: ClassVar[str] = "test.raw_then_lost"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if self.healthy:
            return
        if ctx.rank.rank == 0:
            ctx.keep_raw(phase.name, b"fio says hello")
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)
        ctx.comm.barrier()


def test_a_raw_doc_json_cannot_encode_fails_a_phase_a_loss_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raw doc that JSON cannot encode fails the phase of the rank that kept it
    as `internal` also when a lost rank ended the phase, before rank 0 keeps its
    own share of the window, so rank 0 still writes the record, with the bug
    leading and the loss after it, and every survivor exits 70, the record's
    code. With nothing planted the run passes."""
    root = tmp_path / "healthy"
    healthy, _, passed = run(root, monkeypatch, RawThenLost, 3, healthy=True)
    codes, _, record = run(tmp_path / "lost", monkeypatch, RawThenLost, 3)
    words = (
        "a raw doc of phase read that JSON cannot encode: Object of type bytes is "
        "not JSON serializable; rank 2 also failed, rank_lost: lost rank 2"
    )
    assert (healthy, passed["status"], codes, record["error"]) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        {0: 70, 1: 70},
        error("internal", words, 0),
    )


@pytest.mark.parametrize("kind", sorted(MARKS | {"judged"}))
def test_since_keeps_every_mark_and_judged_read_with_no_count(kind: Kind) -> None:
    """`_since` keeps each mark of `verdict.MARKS` and each judged read that the
    custody held when the failure it decides from was told, with a count of 0, so
    the properties the run promised, a `held_open` one taken away included, stay
    as they were when it decides what came later."""
    failure = ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message="failed", rank=1)
    finding = Finding(None, "verify", kind, "atomic_replace", "")
    held = {(1, 1, finding): Kept(1, "")}
    told = prism_bench.runner._Told(failure, (), failure, dict(held), 0)
    since, later = prism_bench.runner._since(held, told, [])
    assert (since, later) == ({(1, 1, finding): Kept(0, "")}, [])
