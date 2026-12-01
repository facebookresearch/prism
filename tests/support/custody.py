# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`findings`, which reads a rank's `Store` back through its doc, the only read
it offers, `witnessed`, which reads what a scenario kept there with
`RunContext.witness`, and `record_semantics`, which keeps a judge's check with
its promise mark there. `Probe` is a scenario on three thread ranks on which a
test plants one finding and one later failure, as a `Plant` says, and
`Collectives` counts every call that each rank's hub comm makes, its collectives
and its point-to-point frames, and can drop one rank, or put it out of step, at
one of them. `unanswered` keeps rank 0's answer at the end of a run from every
other thread rank, and `said` reads the error lines that the ranks wrote."""

import errno
import json
import re
import sys
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any, ClassVar, Literal, NamedTuple

import pytest

import prism_bench.runner
from prism_bench.dist.calibrate import calibrate
from prism_bench.dist.comm import TcpHubComm
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import Property, RunRecord, SemanticsCheck, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import Json, ParamsBase, PhaseSpec, RunContext, Store
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.faults import close_named
from prism_bench.verdict import Finding, Kept, Kind, Tally
from support.fakes import as_is
from support.ranks import HANG_S, drop_rank, run_thread_ranks

Own = dict[Finding, Kept]
Named = dict[int, dict[Finding, Kept]]


def record_semantics(ctx: RunContext, check: SemanticsCheck) -> None:
    """Keep `check` in `ctx` as a tally of rank 0's judge that names no rank, with a
    `promised` mark of its property when it is promised and an `unpromised` one
    otherwise, which `verdict.fold` and `verdict.outcome` read."""
    ctx.tally(Tally(*(getattr(check, f) for f in Tally._fields)))
    mark: Kind = "promised" if check.promised else "unpromised"
    ctx.store._add(ctx.store._stage, mark, check.property, "", "", 0)


def findings(store: Store) -> tuple[Own, Named]:
    """Return what `store` holds as its doc lists it: the rank's own findings, and
    by job rank the ones it keeps for another rank, each in the order first
    recorded."""
    own: Own = {}
    named: Named = {}
    for rank, *key, n, first in store.doc():
        at = own if rank is None else named.setdefault(rank, {})
        at[Finding(*key)] = Kept(n, first)
    return own, named


def witnessed(store: Store) -> dict[tuple[Property | None, bool], Kept]:
    """Return the defects that `store` holds as `RunContext.witness` kept them: for
    each property, None for wrong data, and whether a `promised` finding names
    it, the count over every stage and the words of the first."""
    own, _ = findings(store)
    marked = {f.prop for f in own if f.kind == "promised"}
    out: dict[tuple[Property | None, bool], Kept] = {}
    for f, kept in own.items():
        if f.kind in ("wrong", "violation", "witnessed"):
            key = (f.prop, f.prop is None or f.prop in marked)
            n, first = out.get(key, Kept(0, kept.first))
            out[key] = Kept(n + kept.n, first)
    return out


WORLD = 3
"""The ranks of every probe run."""

Stage = Literal[
    "setup",
    "phase",
    "defer_call",
    "defer_next",
    "verify",
    "judge",
    "after_verify",
    "release",
    "teardown",
]
STAGES: tuple[Stage, ...] = (
    "setup",
    "phase",
    "defer_call",
    "defer_next",
    "verify",
    "judge",
    "after_verify",
    "release",
    "teardown",
)
"""Where a probe records its finding: in `setup`, in its phase, in a call the
phase deferred with `defer_call` or `defer_next`, in `verify`, in rank 0's
`judge`, in a call that `verify` queued with `after_verify`, or in the last
teardown stage, in `release` or in `teardown`, whose store stage is
`teardown`."""

Later = Literal["none", "raise_same", "raise_other", "close", "emfile"]
"""What fails after the finding: nothing, an EIO that the finding's rank raises
in the same step, one that the next rank raises there, the finding's rank's
failed close, its phase's deferred close in a phase and a close in the step
otherwise, or an EMFILE that the finding's rank raises in the same step."""

PINGS = 2
"""The exchanges with each peer in each calibration of a probe run, in place of
the runner's 32, so a sweep tries each peer's first and last exchange of a
calibration, not 32 alike ones."""

BAD_FD = 1 << 30
"""An fd that no process holds, since Linux caps fds at `fs.nr_open`, at most
2**20 by default, so its close always fails with EBADF."""

Point = Literal["found", "queued"]
"""A point of the plant's rank: `found`, the point of its finding, or `queued`,
the point where its phase queued its deferred work."""


def words(rank: int, stage: Stage) -> str:
    """Return the words of the finding that rank `rank` records in `stage`."""
    return f"rank {rank} read bad bytes in {stage}"


class Plant(NamedTuple):
    """What a probe run plants: on job rank `rank`, a finding in `stage` when
    `finds`, and the `later` failure. Rank 0 alone runs `judge`, so the next
    rank's raise behind a finding there is in its teardown."""

    rank: int
    stage: Stage
    later: Later = "none"
    finds: bool = True

    def failing(self) -> int | None:
        """Return the job rank of the later failure, or None for none."""
        if self.later == "none":
            return None
        return (self.rank + 1) % WORLD if self.later == "raise_other" else self.rank


class Probe:
    """One measured phase `probe` of one empty op on every rank, after which each
    rank checks that the others are alive, as a scenario that waits on other
    ranks does between tries, a verify that returns no doc, a judge that judges
    nothing, and a release and a teardown that do nothing, on which `plant` puts
    one finding and one later failure. The plant's rank notes in `collectives`
    how many calls its hub comm made before the point of the finding, also when
    it records none there, and for a finding in deferred work, before its phase
    queued that work."""

    name: ClassVar[str] = "test.custody_probe"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one probe", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    plant: ClassVar[Plant | None] = None
    collectives: ClassVar["Collectives | None"] = None

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("probe", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self._at(ctx, "setup", "setup")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        self._at(ctx, "phase", phase.name)
        ctx.comm.check_alive()
        ctx.defer_call(partial(self._at, ctx, "defer_call", phase.name))
        ctx.defer_next(partial(self._at, ctx, "defer_next", phase.name))
        plant, me = self.plant, ctx.rank.rank
        if self.collectives is not None and plant is not None and me == plant.rank:
            self.collectives.note_queued(me)

    def verify(self, ctx: RunContext, params: ParamsBase) -> Json:
        self._at(ctx, "verify", "verify")
        ctx.after_verify(partial(self._at, ctx, "after_verify", "after_verify"))
        return None

    def judge(self, ctx: RunContext, params: ParamsBase, docs: list[Json]) -> None:
        self._at(ctx, "judge", "judge")

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        self._at(ctx, "release", "teardown")

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self._at(ctx, "teardown", "teardown")
        plant = self.plant
        if (
            plant is not None
            and (plant.stage, plant.later) == ("judge", "raise_other")
            and ctx.rank.rank == plant.failing()
        ):
            raise OSError(errno.EIO, "planted", "x")

    def _at(self, ctx: RunContext, stage: Stage, where: str) -> None:
        """Plant on this rank what `plant` puts in `stage`, whose store stage is
        `where`: the finding first, then the later failure."""
        plant, me = self.plant, ctx.rank.rank
        if plant is None or plant.stage != stage:
            return
        if me == plant.rank:
            if plant.finds:
                ctx.check(where).read(b"x", lambda got: words(me, stage))
            if self.collectives is not None:
                self.collectives.note_finding(me)
        if me != plant.failing() or (stage, plant.later) == ("judge", "raise_other"):
            return
        if plant.later == "close":
            if stage == "phase":
                ctx.defer_close(BAD_FD)
            else:
                close_named(BAD_FD, "probe")
        else:
            code = errno.EMFILE if plant.later == "emfile" else errno.EIO
            raise OSError(code, "planted", "x")


Call = tuple[str, bool, int | None]
"""One call of a rank's hub comm: `barrier`, `gather`, `broadcast` (including
`scatter`, which also sends from rank 0 to every peer), `send`, `recv`, or
`check_alive`. The second field says whether the runner's `_agree` made the
call, which carries the rank's store. The last field is the job rank at the
other end of a `send` or `recv`, None for the others."""

_CALLS = {
    name: TcpHubComm.__dict__[name]
    for name in (
        "barrier",
        "gather",
        "broadcast",
        "scatter",
        "send",
        "recv",
        "check_alive",
    )
}
"""The calls of `TcpHubComm` as the class defines them, which each
`Collectives.install` wraps, so a second install in one test counts each call
once."""

_ANSWER = {"send": "recv", "recv": "send"}
"""The call of rank 0 that answers each point-to-point call of a peer."""


def _agreeing() -> bool:
    """Return whether the runner's agreement is on the calling thread's stack."""
    frame: FrameType | None = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == "_agreed_failure":
            return True
        frame = frame.f_back
    return False


def _other_end(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int | None:
    """Return the job rank at the other end of a `send(obj, peer)` or a
    `recv(peer)` called with `args` and `kwargs`, or None for any other call."""
    if name == "send":
        return int(args[1] if len(args) > 1 else kwargs["peer"])
    if name == "recv":
        return int(args[0] if args else kwargs["peer"])
    return None


def _frames(calls: list[Call]) -> list[Call]:
    """Return the calls of `calls` that send or read a frame, every call but
    `check_alive`, which reads only a frame that aborts the run."""
    return [c for c in calls if c[0] != "check_alive"]


class Collectives:
    """Every call that each job rank's `TcpHubComm` makes, in order, in `calls`:
    its collectives, its point-to-point sends and receives, and its checks that
    the other ranks are alive, `found`, the plant's rank and the number of calls
    it made before the point of its finding, and `queued`, the plant's rank and
    the number of calls it made before its phase queued its deferred work. Rank
    `victim`, never rank 0, leaves the run at its call `drop_at`, counting from
    0, as `drop_rank` ends a killed rank, once rank 0 has entered the call that
    pairs with the victim's next frame, so rank 0 has read every frame that the
    victim sent before it and meets the loss there. `after` names `found` or
    `queued`, or None. When it names one, the victim also waits until the plant's
    rank has reached that point, so no rank meets the loss before then. At its
    call `swap_at`, a gather, the victim calls a barrier, so the ranks fall out
    of step there."""

    def __init__(
        self,
        victim: int | None = None,
        drop_at: int | None = None,
        swap_at: int | None = None,
        after: Point | None = None,
    ) -> None:
        self.calls: dict[int, list[Call]] = {}
        self.found: tuple[int, int] | None = None
        self.queued: tuple[int, int] | None = None
        self.victim = victim
        self.drop_at = drop_at
        self.swap_at = swap_at
        self.after = after
        self._lock = threading.Condition()

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Count every call of `_CALLS` on every `TcpHubComm`."""
        barrier = _CALLS["barrier"]
        for name, real in _CALLS.items():
            monkeypatch.setattr(TcpHubComm, name, self._counted(name, real, barrier))

    def _counted(
        self,
        name: str,
        real: Callable[..., Any],
        barrier: Callable[..., Any],
    ) -> Callable[..., Any]:
        kind = "broadcast" if name == "scatter" else name

        def call(comm: TcpHubComm, *args: Any, **kwargs: Any) -> Any:
            rank = comm._rank
            with self._lock:
                seen = self.calls.setdefault(rank, [])
                k = len(seen)
                seen.append((kind, _agreeing(), _other_end(name, args, kwargs)))
                self._lock.notify_all()
            if rank == self.victim and k == self.drop_at:
                sent = len(_frames(seen[:k]))
                with self._lock:
                    reached = self._lock.wait_for(self._reached, timeout=HANG_S)
                    entered = reached and self._lock.wait_for(
                        lambda: len(self.paired(rank)) > sent, timeout=HANG_S
                    )
                assert reached, f"the plant never reached its point {self.after!r}"
                assert entered, f"rank 0 never entered its call {sent} with {rank}"
                drop_rank(comm)
            if rank == self.victim and k == self.swap_at:
                assert name == "gather", f"call {k} of rank {rank} is a {name}"
                return barrier(comm)
            return real(comm, *args, **kwargs)

        return call

    def paired(self, peer: int) -> list[Call]:
        """Return the calls of rank 0 that pair with a frame of job rank `peer`:
        every collective, and every `send` to `peer` and `recv` from it."""
        return [c for c in _frames(self.calls.get(0, [])) if c[2] in (None, peer)]

    def _reached(self) -> bool:
        """Return whether the plant's rank has reached the point `after`, and True
        when `after` is None."""
        point = self.queued if self.after == "queued" else self.found
        return self.after is None or point is not None

    def note_finding(self, rank: int) -> None:
        """Note how many calls job rank `rank` made before the point of its
        finding."""
        with self._lock:
            self.found = (rank, len(self.calls.get(rank, [])))
            self._lock.notify_all()

    def note_queued(self, rank: int) -> None:
        """Note how many calls job rank `rank` made before its phase queued its
        deferred work."""
        with self._lock:
            self.queued = (rank, len(self.calls.get(rank, [])))
            self._lock.notify_all()

    def start(self, victim: int, queued: bool = False) -> int:
        """Return the number of calls that job rank `victim` made before the
        point of the finding, or with `queued` before the point where the plant's
        phase queued its deferred work: the plant's own count when the plant's
        rank is a peer, since every peer makes the same calls, and else the index
        of the victim's frame that pairs with rank 0's first frame with it after
        the point."""
        point = self.queued if queued else self.found
        assert point is not None, "the probe reached no such point"
        assert victim != 0, "rank 0 is never the victim"
        rank, made = point
        mine = [(name, agrees) for name, agrees, _ in _frames(self.calls[victim])]
        answers = [
            (_ANSWER.get(name, name), agrees) for name, agrees, _ in self.paired(victim)
        ]
        assert mine == answers, (mine, answers)
        if rank != 0:
            peers = {tuple(calls) for r, calls in self.calls.items() if r != 0}
            assert len(peers) == 1, self.calls
            return made
        before = [c for c in _frames(self.calls[0][:made]) if c[2] in (None, victim)]
        frames = [i for i, c in enumerate(self.calls[victim]) if c[0] != "check_alive"]
        return [*frames, len(self.calls[victim])][len(before)]

    def points(self, victim: int, queued: bool = False) -> range:
        """Return the index of each call of job rank `victim` after the point of
        the finding, or with `queued` after the point where the plant's phase
        queued its deferred work."""
        return range(self.start(victim, queued), len(self.calls[victim]))

    def carried(self, victim: int) -> int:
        """Return the index among job rank `victim`'s calls of the gather of the
        first agreement after the point of the finding, the first that carries a
        finding there to rank 0."""
        calls = self.calls[victim]
        return next(i for i in self.points(victim) if calls[i][:2] == ("gather", True))


def run_probe(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Plant | None,
    collectives: Collectives | None = None,
) -> tuple[dict[int, int], Path, dict[str, Any]]:
    """Run `Probe` with `plant` on `WORLD` thread ranks under `root`, with no clock
    domain key on any rank and `PINGS` exchanges per peer in each calibration,
    counting the calls of its hub comms in `collectives`, and return the exit code
    of each rank that ended, the record's path, and the record."""
    monkeypatch.setitem(REGISTRY, Probe.name, f"{__name__}:Probe")
    monkeypatch.setattr(Probe, "plant", plant)
    monkeypatch.setattr(Probe, "collectives", collectives)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    monkeypatch.setattr(
        prism_bench.runner, "calibrate", partial(calibrate, pings=PINGS)
    )
    monkeypatch.setattr(prism_bench.runner, "clock_domain", lambda: None)
    if collectives is not None:
        collectives.install(monkeypatch)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(WORLD),
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            Probe.name, str(root), {}, out, environ=environ, prepare_cache=as_is
        )

    codes = run_thread_ranks(WORLD, rank_main)
    [path] = out.glob("*.json")
    return codes, path, json.loads(path.read_text())


def plan_verdict(
    root: Path,
    records: list[dict[str, Any]],
    scenario: str = Probe.name,
    ranks: int = WORLD,
) -> str:
    """Return the verdict of a plan of one job of `scenario`, `Probe` by default,
    on `ranks` ranks, with no criteria, on `records`, each the record of one
    attempt of that job, as `plan.evaluate` gives it."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one job",
            "targets": {"target": str(root)},
            "jobs": [
                {
                    "name": "job",
                    "scenario": scenario,
                    "target": "target",
                    "ranks": ranks,
                    "params": {},
                }
            ],
        }
    )
    [planned] = expand(plan)
    runs = [
        RunRecord.model_validate({**r, "job_id": planned.spec.job_id}) for r in records
    ]
    return evaluate(plan, runs).verdict


def unanswered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every thread rank but 0 end its run as one whose answer from rank 0
    never came: its `Comm.finish` hands rank 0 its doc and then raises
    `TimeoutError` in place of the answer, so the rank exits with the code of
    the failure it decided itself."""
    real = TcpHubComm.finish

    def finish(self: TcpHubComm, doc: object, write: Any, timeout_s: float) -> Any:
        answer = real(self, doc, write, timeout_s)
        if threading.current_thread().name != "rank0":
            raise TimeoutError
        return answer

    monkeypatch.setattr(TcpHubComm, "finish", finish)


def said(err: str) -> list[str]:
    """Return the words of each `prism: error:` line of `err`, the stderr that
    thread ranks share, in sorted order. A line ends at its newline or where
    another rank's line starts, since `print` writes a line's newline apart."""
    return sorted(re.findall(r"prism: error: (.*?)(?=prism: |\n|$)", err))
