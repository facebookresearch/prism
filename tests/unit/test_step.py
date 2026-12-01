# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Scenario steps. `RunContext.step` runs a scenario's own work on every rank
under the runner's capture and agrees on it as the runner agrees on its steps,
so a collective after work that failed on one rank meets every rank: it returns
every rank's result, or what rank 0's `combine` made of them, or raises on every
rank the failure the ranks agreed on, which `verdict.outcome` picks from every
rank's failure and every rank's findings. Each run here is a toy scenario on
thread ranks. A bounded step runs its fn in a thread of its own and, once the
bound has passed, fails every rank with words that name each rank whose fn still
runs and where it waits, while a step without a bound runs as before."""

import errno
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st
from support.custody import Collectives, findings, plan_verdict, said
from support.fakes import as_is
from support.mounts import thread_rank
from support.ranks import HANG_S, drop_rank, run_process_ranks, run_thread_ranks
from test_custody import gather_cut_on_rank_0, leave_once_told_of_a_loss

import prism_bench.runner
from prism_bench.clock import FakeClock
from prism_bench.dist.comm import Comm, LocalComm, RankLost
from prism_bench.dist.context import RankContext
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    Terminated,
    VerifyMismatch,
)
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan.model import JobSpec
from prism_bench.record import ErrorInfo, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import (
    Json,
    ParamsBase,
    PhaseSpec,
    RunContext,
    VerifyContext,
)
from prism_bench.storage.cache import CachePolicy, run_drop_hook
from prism_bench.storage.faults import Fault, cleaning_up, close_after, close_named
from prism_bench.verdict import Finding, Kept

PLANTED = "[Errno 5] planted: 'x'"
"""The words of the EIO that a planted rank raises."""

BAD_FD = 1 << 30
"""An fd that no process holds, since Linux caps fds at `fs.nr_open`, at most
2**20 by default, so its close always fails with EBADF."""

WORLD = 3
"""The ranks of every run."""

_GATE = threading.Lock()


def held() -> Json:
    if _GATE.acquire(timeout=HANG_S):
        _GATE.release()
    return None


@pytest.fixture(autouse=True)
def _hold_gate() -> Iterator[None]:
    _GATE.acquire()
    try:
        yield
    finally:
        _GATE.release()
        deadline = time.monotonic() + HANG_S
        while prism_bench.runner.bounded_call_running():
            assert time.monotonic() < deadline, "a bounded call outlived its test"
            time.sleep(0.01)


def no_quorum(results: list[Json]) -> Json:
    raise ValueError("no quorum")


def planted_eio() -> Json:
    raise OSError(errno.EIO, "planted", "x")


def out_of_fds() -> Json:
    raise OSError(errno.EMFILE, "Too many open files", "x")


def bad_close() -> Json:
    close_named(BAD_FD, "probe")
    return None


def no_reflink() -> Json:
    err = RequirementMissing("no reflink on this target")
    err.capability = "reflink"
    raise err


def eio(rank: int) -> Callable[[], Json]:
    """Return a part of a step that raises an EIO worded `[Errno 5] planted <rank>:
    'f<rank>'`, so two ranks' failures read apart."""

    def planted() -> Json:
        raise OSError(errno.EIO, f"planted {rank}", f"f{rank}")

    return planted


class Steps:
    """A setup that takes one `ctx.step` on every rank, after rank `finds`, when
    set, or every rank under `all_find`, recorded wrong data with a check, and rank
    `faults`, when set, a check's read of `f9` that met an EIO. Its `fn` returns
    the rank times 10, or on each rank that `fails` names what that rank's
    function returns or raises.
    With `lose_at` set, rank 1 leaves the run as a killed process does at that
    collective of the step, counting from 0, once rank 0 has entered its own, and
    with `stray_at` set it calls one barrier there that no other rank calls, which
    puts the ranks out of step. With `takes` set, only the job ranks it holds take
    the step. Each rank keeps what its step returned or raised in `got`, then
    raises it again."""

    name: ClassVar[str] = "test.steps"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one read", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    fails: ClassVar[dict[int, Callable[[], Json]]] = {}
    finds: ClassVar[int | None] = None
    all_find: ClassVar[bool] = False
    faults: ClassVar[int | None] = None
    combine: ClassVar[Callable[[list[Json]], Json] | None] = None
    lose_at: ClassVar[int | None] = None
    stray_at: ClassVar[int | None] = None
    takes: ClassVar[frozenset[int] | None] = None
    got: ClassVar[dict[int, tuple[Any, ...]]] = {}
    bound: ClassVar[str | None] = None
    drops: ClassVar[int | None] = None
    threads: ClassVar[dict[int, bool]] = {}
    collectives: ClassVar[dict[int, Counter[str]]] = {}
    released: ClassVar[list[int]] = []

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if self.takes is not None and thread_rank() not in self.takes:
            return
        me = ctx.rank.rank
        check = ctx.check("setup")
        if me == self.finds or self.all_find:
            check.read(b"x", lambda got: f"rank {me} read bad bytes")
        if me == self.faults:
            check.read(Fault("read", "EIO", "f9"), lambda got: None)

        setup_thread = threading.current_thread()

        def fn() -> Json:
            if me == self.drops:
                drop_rank(ctx.comm)
            self.threads[me] = threading.current_thread() is setup_thread
            part = self.fails.get(me)
            return me * 10 if part is None else part()

        calls: Counter[str] = Counter()
        self.collectives[me] = calls

        def counted(name: str, real: Callable[..., Any]) -> Callable[..., Any]:
            def count(*args: Any, **kwargs: Any) -> Any:
                calls[name] += 1
                return real(*args, **kwargs)

            return count

        names = ("barrier", "gather", "broadcast")
        at = self.stray_at if self.lose_at is None else self.lose_at
        if at is not None and me in (0, 1):
            _meet(ctx, me, at, names, lose=self.lose_at is not None)
        wrappers = {
            name: counted(name, getattr(ctx.comm, name)) for name in (*names, "scatter")
        }
        for name, wrapper in wrappers.items():
            setattr(ctx.comm, name, wrapper)
        try:
            combine = Steps.combine
            value: Json = (
                ctx.step(fn, bound=self.bound)
                if combine is None
                else ctx.step(fn, combine, bound=self.bound)
            )
        except PrismError as err:
            self.got[thread_rank()] = (
                "raised",
                err.kind.value,
                err.message,
                err.rank,
                err.capability,
            )
            raise
        finally:
            for name, wrapper in wrappers.items():
                if getattr(ctx.comm, name) is wrapper:
                    delattr(ctx.comm, name)
        self.got[thread_rank()] = ("returned", value)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        self.released.append(thread_rank())

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


_entered: dict[int, threading.Event] = {}
"""Set as rank 0 enters each collective of its step, by number."""


def _meet(
    ctx: RunContext, me: int, at: int, names: tuple[str, ...], lose: bool
) -> None:
    """Count the collectives of rank `me`'s step: rank 0 sets `_entered` of each as
    it enters it, and rank 1 waits there for rank 0 at collective `at` and then,
    with `lose`, leaves the run as `drop_rank` ends a killed rank, or else calls
    one barrier before the collective."""
    comm, calls, barrier = ctx.comm, iter(range(1 << 30)), ctx.comm.barrier

    def counted(real: Callable[..., Any]) -> Callable[..., Any]:
        def meet(*args: Any, **kw: Any) -> Any:
            k = next(calls)
            if me == 0:
                _entered.setdefault(k, threading.Event()).set()
            elif k == at:
                entered = _entered.setdefault(k, threading.Event())
                assert entered.wait(HANG_S), f"rank 0 never entered collective {k}"
                if lose:
                    drop_rank(comm)
                else:
                    barrier()
            return real(*args, **kw)

        return meet

    for name in names:
        setattr(comm, name, counted(getattr(comm, name)))


def run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    job: JobSpec | None = None,
    *,
    ranks: Callable[..., Any] = run_thread_ranks,
    **plant: Any,
) -> tuple[dict[int, int], dict[str, Any]]:
    """Run `Steps` with `plant` set on it on `WORLD` thread ranks under `root`, or
    on the ranks of `job`, two to a node, and return the exit code of each rank
    that ended and the record."""
    monkeypatch.setitem(REGISTRY, Steps.name, f"{__name__}:{Steps.__name__}")
    monkeypatch.setattr(Steps, "got", {})
    monkeypatch.setattr(Steps, "bound", None)
    monkeypatch.setattr(Steps, "drops", None)
    monkeypatch.setattr(Steps, "threads", {})
    monkeypatch.setattr(Steps, "collectives", {})
    monkeypatch.setattr(Steps, "released", [])
    monkeypatch.setattr(f"{__name__}._entered", {})
    for key, value in plant.items():
        monkeypatch.setattr(Steps, key, value)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    out = root / "out"
    world = WORLD if job is None else job.ranks

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        if job is not None:
            environ |= {
                "PRISM_LOCAL_RANK": str(rank % 2),
                "PRISM_LOCAL_WORLD_SIZE": "2",
            }
        target = str(root) if job is None else job.target
        return run_job(
            Steps.name, target, {}, out, environ=environ, job=job, prepare_cache=as_is
        )

    codes: dict[int, int] = ranks(world, rank_main)
    [path] = out.glob("*.json")
    return codes, json.loads(path.read_text())


def error(kind: str, message: str, rank: int | None) -> dict[str, Any]:
    """Return a record's `error` block of `kind`, `message`, and `rank`."""
    return {"kind": kind, "message": message, "rank": rank, "capability": None}


def _line_numbers(message: str) -> str:
    return re.sub(r"(\([^()\n]+:)\d+\)", r"\g<1>N)", message)


@pytest.fixture(scope="module")
def healthy(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The record of a run with nothing planted, as a healthy retry."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        codes, record = run(tmp_path_factory.mktemp("healthy"), monkeypatch)
    assert (codes, record["status"]) == ({0: 0, 1: 0, 2: 0}, "ok")
    return record


def test_step_returns_every_ranks_result_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run(tmp_path, monkeypatch)
    seen = ("returned", [0, 10, 20])
    assert (codes, record["status"], Steps.got) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        {0: seen, 1: seen, 2: seen},
    )


def test_a_bounded_step_returns_every_ranks_result_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run(tmp_path, monkeypatch, bound="test call")
    seen = ("returned", [0, 10, 20])
    assert (codes, record["status"], Steps.got) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        {0: seen, 1: seen, 2: seen},
    )
    assert sorted(Steps.released) == [0, 1, 2]


@pytest.mark.parametrize("frames", ["found", "unknown", "raises"])
def test_a_bounded_step_names_where_each_rank_still_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: str
) -> None:
    monkeypatch.setattr(prism_bench.runner, "rdzv_timeout_s", lambda: 0.3)
    if frames != "found":

        def no_frames() -> dict[int, object]:
            if frames == "raises":
                raise RuntimeError("planted")
            return {}

        monkeypatch.setattr(sys, "_current_frames", no_frames)
    codes, record = run(
        tmp_path, monkeypatch, bound="test call", fails={0: held, 2: held}
    )
    message = (
        "setup's test call did not finish within 0.3 s on ranks 0, 2 in held "
        "(test_step.py:N), PRISM_RDZV_TIMEOUT_S"
        if frames == "found"
        else "setup's test call did not finish within 0.3 s on ranks 0, 2 in "
        "an unknown frame, PRISM_RDZV_TIMEOUT_S"
    )
    assert codes == {0: 4, 1: 4, 2: 4}
    failure = record["error"]
    assert {**failure, "message": _line_numbers(failure["message"])} == error(
        "scenario_error", message, 0
    )
    assert set(Steps.got) == {0, 1, 2}
    for action, kind, words, rank, capability in Steps.got.values():
        assert (action, kind, _line_numbers(words), rank, capability) == (
            "raised",
            "scenario_error",
            message,
            0,
            None,
        )
    assert Steps.released == []


def test_a_bounded_step_keeps_a_ranks_own_failure_as_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prism_bench.runner, "rdzv_timeout_s", lambda: 0.3)
    codes, record = run(
        tmp_path,
        monkeypatch,
        bound="test call",
        fails={0: held, 1: planted_eio, 2: held},
    )
    message = (
        "setup's test call did not finish within 0.3 s on ranks 0, 2 in held "
        "(test_step.py:N), PRISM_RDZV_TIMEOUT_S; rank 1 also failed, scenario_error: "
        "[Errno 5] planted: 'x'"
    )
    assert codes == {0: 4, 1: 4, 2: 4}
    failure = record["error"]
    assert {**failure, "message": _line_numbers(failure["message"])} == error(
        "scenario_error", message, 0
    )


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        pytest.param(
            RuntimeError("can't start new thread"),
            "can't start new thread",
            id="runtime",
        ),
        pytest.param(
            MemoryError("cannot allocate a thread"),
            "cannot allocate a thread",
            id="memory",
        ),
    ],
)
def test_a_bounded_step_whose_thread_cannot_start_fails_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception, message: str
) -> None:
    real_start = threading.Thread.start

    def start(thread: threading.Thread) -> None:
        if thread.name == "test call" and thread_rank() == 1:
            raise failure
        real_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    codes, record = run(tmp_path, monkeypatch, bound="test call")
    assert codes == {0: 4, 1: 4, 2: 4}
    assert record["error"] == error("scenario_error", message, 1)
    assert Steps.got == {
        0: ("raised", "scenario_error", message, 1, None),
        1: ("raised", "scenario_error", message, 1, None),
        2: ("raised", "scenario_error", message, 1, None),
    }


@pytest.mark.integration
def test_a_lost_rank_ends_a_bounded_wait_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank checks every second that every rank is alive, so the run takes one
    to two seconds and runs with the integration tests."""
    monkeypatch.setattr(prism_bench.runner, "rdzv_timeout_s", lambda: 60)
    start = time.monotonic()
    _, record = run(
        tmp_path, monkeypatch, bound="test call", fails={0: held, 2: held}, drops=1
    )
    assert time.monotonic() - start < 30
    assert record["error"] == error("rank_lost", "lost rank 1", 1)
    assert set(Steps.released) <= {1}


@pytest.mark.integration
def test_only_a_rank_whose_call_still_runs_leaves_out_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's call returns while ranks 0 and 2 still wait in theirs. Each rank
    runs in a process of its own, so only ranks 0 and 2 hold a call that still
    runs, and rank 1 runs its release."""
    monkeypatch.setattr(prism_bench.runner, "rdzv_timeout_s", lambda: 0.3)
    released = tmp_path / "released"
    released.mkdir()

    def release(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        (released / str(ctx.rank.rank)).touch()

    monkeypatch.setattr(Steps, "release", release)
    codes, _ = run(
        tmp_path,
        monkeypatch,
        bound="test call",
        fails={0: held, 2: held},
        ranks=run_process_ranks,
    )
    assert codes == {0: 4, 1: 4, 2: 4}
    assert sorted(path.name for path in released.iterdir()) == ["1"]


@pytest.mark.integration
def test_a_call_started_before_an_interrupt_stays_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's Thread.start starts the call's thread and then raises Terminated,
    as a SIGTERM that lands while Thread.start waits for the new thread does.
    The call still runs, so rank 1 leaves out its release, while ranks 0 and 2,
    whose calls ended, run theirs once they meet rank 1's loss. Each rank runs in
    a process of its own, since thread ranks share one list of running calls."""
    monkeypatch.setattr(prism_bench.runner, "rdzv_timeout_s", lambda: 0.3)
    released = tmp_path / "released"
    released.mkdir()

    def release(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        (released / str(ctx.rank.rank)).touch()

    monkeypatch.setattr(Steps, "release", release)
    real_start = threading.Thread.start

    def start(thread: threading.Thread) -> None:
        real_start(thread)
        if thread.name == "test call" and thread_rank() == 1:
            raise Terminated

    monkeypatch.setattr(threading.Thread, "start", start)
    codes, record = run(
        tmp_path,
        monkeypatch,
        bound="test call",
        fails={1: held},
        ranks=run_process_ranks,
    )
    assert codes == {0: 4, 1: 143, 2: 4}
    assert record["error"]["kind"] == "rank_lost"
    assert sorted(path.name for path in released.iterdir()) == ["0", "2"]


def test_a_step_without_bound_runs_on_the_rank_thread_with_no_extra_collective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    run(plain, monkeypatch)
    assert Steps.threads == {0: True, 1: True, 2: True}
    assert Steps.collectives == {
        rank: {"gather": 1, "broadcast": 2} for rank in range(WORLD)
    }

    bounded = tmp_path / "bounded"
    bounded.mkdir()
    run(bounded, monkeypatch, bound="test call")
    assert Steps.threads == {0: False, 1: False, 2: False}
    assert Steps.collectives == {
        rank: {"gather": 2, "broadcast": 3} for rank in range(WORLD)
    }


@pytest.mark.parametrize(
    ("frames", "words"),
    [
        ([None, "f (a.py:1)", None, "f (a.py:1)"], "ranks 1, 3 in f (a.py:1)"),
        (["f", "f", "f", "w", "f"], "ranks 0-2, 4 in f and rank 3 in w"),
        (["f"] * 1024, "ranks 0-1023 in f"),
        (
            ["f0", "f1", "f2", "f3", "f4", "f5"],
            (
                "rank 0 in f0 and rank 1 in f1 and rank 2 in f2 and rank 3 in f3 and "
                "2 more ranks in 2 frames"
            ),
        ),
        (
            ["f", "f", "f", "g", "g", "g", "h", "i", "j"],
            (
                "ranks 0-2 in f and ranks 3-5 in g and rank 6 in h and rank 7 in i and "
                "1 more rank in 1 frame"
            ),
        ),
        (["w", "w", "f", "w"], "ranks 0, 1, 3 in w and rank 2 in f"),
        (
            ["f" if r % 2 == 0 else "g" for r in range(32)],
            (
                "ranks 0, 2, 4, 6, 8, 10, 12, 14 and 8 more in f and "
                "ranks 1, 3, 5, 7, 9, 11, 13, 15 and 8 more in g"
            ),
        ),
        (["f", None] * 8, "ranks 0, 2, 4, 6, 8, 10, 12, 14 in f"),
        (
            ["g" if r % 4 == 3 else "f" for r in range(2400)],
            (
                "ranks 0-2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30 and "
                "1776 more in f and ranks 3, 7, 11, 15, 19, 23, 27, 31 and "
                "592 more in g"
            ),
        ),
        (
            ["f" if r % 2 == 0 or r == 15 else "g" for r in range(16)],
            (
                "ranks 0, 2, 4, 6, 8, 10, 12, 14 and 1 more in f and "
                "ranks 1, 3, 5, 7, 9, 11, 13 in g"
            ),
        ),
    ],
)
def test_late_words_group_ranks_by_frame(frames: list[str | None], words: str) -> None:
    assert prism_bench.runner._late_words(frames) == words


@pytest.mark.parametrize("running", [True, False])
def test_prism_ends_with_os_exit_only_while_a_bounded_call_runs(running: bool) -> None:
    """The CLI's output reaches stdout before `os._exit`. Without a running
    call the process ends as before and runs its `atexit` hook."""
    script = f"""
import atexit
import prism_bench.runner
from prism_bench.__main__ import main

prism_bench.runner.bounded_call_running = lambda: {running!r}
atexit.register(lambda: print("atexit ran", flush=True))
raise SystemExit(main(["list", "--json"]))
"""
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert "scenarios" in json.loads(lines[0])
    assert ("atexit ran" in lines) == (not running)


def test_step_returns_what_rank_0_combines_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's `combine` returns a tuple, which every rank gets as the wire
    delivers it, a list, rank 0 included."""
    codes, record = run(
        tmp_path, monkeypatch, combine=staticmethod(lambda rs: (min(rs), max(rs)))
    )
    seen = ("returned", [0, 20])
    assert (codes, record["status"], Steps.got) == (
        {0: 0, 1: 0, 2: 0},
        "ok",
        {0: seen, 1: seen, 2: seen},
    )


@pytest.mark.parametrize("fails", [0, 2])
def test_step_raises_one_ranks_failure_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: int
) -> None:
    codes, record = run(tmp_path, monkeypatch, fails={fails: planted_eio})
    seen = ("raised", "scenario_error", PLANTED, fails, None)
    assert (codes, record["error"], Steps.got) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", PLANTED, fails),
        {0: seen, 1: seen, 2: seen},
    )


LATER = [
    pytest.param(planted_eio, "scenario_error", PLANTED, id="eio"),
    pytest.param(
        out_of_fds,
        "scenario_error",
        "[Errno 24] Too many open files: 'x'; EMFILE: the client ran out of file "
        "descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE "
        "or fs.file-max",
        id="emfile",
    ),
    pytest.param(bad_close, "io_error", "close of probe raised EBADF", id="close"),
]
"""Each failure that rank 1's part of the step meets after a finding: an EIO, a
client out of descriptors, and a failed close, with the kind and the words of
each."""


@pytest.mark.parametrize(("failing", "kind", "words"), LATER)
@pytest.mark.parametrize("finds", [0, 2])
def test_step_failure_follows_wrong_data_found_before_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy: dict[str, Any],
    finds: int,
    failing: Callable[[], Json],
    kind: str,
    words: str,
) -> None:
    """Rank `finds` recorded wrong data before the step, and the step's agreement
    carries every rank's store, so the failure every rank raises when rank 1's
    part fails leads with that finding, with rank 1's failure after it, and a
    healthy retry leaves the plan failed."""
    codes, record = run(tmp_path, monkeypatch, fails={1: failing}, finds=finds)
    message = f"rank {finds} read bad bytes; rank 1 also failed, {kind}: {words}"
    seen = ("raised", "verify_mismatch", message, finds, None)
    verdict = plan_verdict(tmp_path, [record, healthy], Steps.name, WORLD)
    assert (codes, record["error"], Steps.got, verdict) == (
        {0: 4, 1: 4, 2: 4},
        error("verify_mismatch", message, finds),
        {0: seen, 1: seen, 2: seen},
        "fail",
    )


@pytest.mark.parametrize(("failing", "kind", "words"), LATER)
def test_step_failure_alone_is_no_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: Callable[[], Json],
    kind: str,
    words: str,
) -> None:
    codes, record = run(tmp_path, monkeypatch, fails={1: failing})
    assert (codes, record["error"]) == ({0: 4, 1: 4, 2: 4}, error(kind, words, 1))


TWO = [
    pytest.param(
        {0: eio(0), 2: eio(2)},
        "[Errno 5] planted 0: 'f0'; rank 2 also failed, scenario_error: [Errno 5] "
        "planted 2: 'f2'",
        0,
        id="0-and-2",
    ),
    pytest.param(
        {0: eio(0), 1: eio(1)},
        "[Errno 5] planted 0: 'f0'; rank 1 also failed, scenario_error: [Errno 5] "
        "planted 1: 'f1'",
        0,
        id="0-and-1",
    ),
    pytest.param(
        {1: eio(1), 2: eio(2)},
        "[Errno 5] planted 1: 'f1'; rank 2 also failed, scenario_error: [Errno 5] "
        "planted 2: 'f2'",
        1,
        id="1-and-2",
    ),
    pytest.param(
        {0: no_reflink, 1: eio(1)},
        "[Errno 5] planted 1: 'f1'; rank 0 also failed, missing_dependency: no "
        "reflink on this target",
        1,
        id="skip-0-and-1",
    ),
]
"""Two ranks whose parts of the step fail, with the words and the rank of the one
failure that every rank raises for both."""


@pytest.mark.parametrize(("fails", "message", "rank"), TWO)
def test_a_step_failed_on_two_ranks_names_each_failure_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: dict[int, Callable[[], Json]],
    message: str,
    rank: int,
) -> None:
    """Every rank raises the failure the step's agreement decided from both ranks'
    parts, and the setup step's agreement then carries it from every rank again,
    so the record holds it as the ranks raised it, each failure once, whichever
    two ranks failed. A failure leads a skip of a lower rank."""
    codes, record = run(tmp_path, monkeypatch, fails=fails)
    seen = ("raised", "scenario_error", message, rank, None)
    assert (codes, record["error"], Steps.got) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", message, rank),
        {0: seen, 1: seen, 2: seen},
    )


SIX = JobSpec(
    job_id="0123456789ab",
    scenario=Steps.name,
    params={},
    target="unused",
    ranks=6,
    repeat_index=0,
)
"""A job of six ranks, two to a node, whose target each test sets."""


@pytest.mark.parametrize(
    ("world", "plant", "message"),
    [
        pytest.param(
            WORLD,
            {"finds": 0, "faults": 0},
            "rank 0 read bad bytes; setup faults: read EIO 1, first read of f9 "
            "raised EIO; 1 of 2 files checked; rank 1 also failed, scenario_error: "
            f"{PLANTED}",
            id="faults-of-the-lead",
        ),
        pytest.param(
            6,
            {"all_find": True},
            "rank 0 read bad bytes; rank 1 also failed, verify_mismatch: rank 1 "
            "read bad bytes; rank 2 also failed, verify_mismatch: rank 2 read bad "
            "bytes; rank 3 also failed, verify_mismatch: rank 3 read bad bytes; 3 "
            "more failed otherwise",
            id="more-than-three",
        ),
    ],
)
def test_the_record_keeps_the_failure_every_rank_raised_for_a_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    plant: dict[str, Any],
    message: str,
) -> None:
    """Rank 1's part of the step fails after findings: rank 0's wrong data with a
    read that its rank met an EIO on, whose faults follow the lead's words, or
    every rank's wrong data, of which the words name three and count the rest.
    The runner's agreement on setup carries the failure that every rank raised
    for the step from every rank, and the record keeps it as the ranks raised it,
    each note once and the count last."""
    job = None if world == WORLD else SIX.model_copy(update={"target": str(tmp_path)})
    codes, record = run(tmp_path, monkeypatch, job, fails={1: planted_eio}, **plant)
    seen = ("raised", "verify_mismatch", message, 0, None)
    assert (codes, record["error"], Steps.got) == (
        dict.fromkeys(range(world), 4),
        error("verify_mismatch", message, 0),
        dict.fromkeys(range(world), seen),
    )


def defer_then_step(closer: int, deferred: str) -> Callable[..., None]:
    """Return a phase in which every rank under `all_find` records wrong data, rank
    `closer` defers work that fails, the close of an fd that no process holds
    (`close`), a call that raises EIO (`call`), or one queued with `defer_next`
    (`next`), and then every rank takes one step, whose part on each rank that
    `fails` names raises."""

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me = ctx.rank.rank
        if self.all_find:
            ctx.check(phase.name).read(b"x", partial(bad_bytes, me))
        if me == closer:
            if deferred == "close":
                ctx.defer_close(BAD_FD)
            elif deferred == "call":
                ctx.defer_call(lambda: deferred_eio("call", "c"))
            else:
                ctx.defer_next(lambda: deferred_eio("next", "n"))
        part = self.fails.get(me)
        ctx.step(lambda: me * 10 if part is None else part())

    return run_phase


def deferred_eio(where: str, path: str) -> None:
    raise OSError(errno.EIO, where, path)


SHUT = f"close of fd {BAD_FD} raised EBADF"
"""The words of the failed close of the fd that a rank deferred."""

FOUND = (
    "rank 0 read bad bytes; rank 1 also failed, verify_mismatch: rank 1 read bad "
    "bytes; rank 2 also failed, verify_mismatch: rank 2 read bad bytes"
)
"""The words of three ranks' wrong data."""

AGREED = (
    "rank 0 read bad bytes; rank 1 also failed, verify_mismatch: rank 1 read bad "
    "bytes; rank 2 also failed, verify_mismatch: rank 2 read bad bytes; rank 3 also "
    "failed, verify_mismatch: rank 3 read bad bytes; 3 more failed otherwise"
)
"""The words of the failure that six ranks' wrong data and rank 1's EIO agree on,
which name three and count the rest."""


@pytest.mark.parametrize(
    ("world", "failing", "closer", "deferred", "all_find", "kind", "message"),
    [
        pytest.param(
            WORLD,
            1,
            2,
            "close",
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, io_error: {SHUT}",
            id="rank-2-closes",
        ),
        pytest.param(
            WORLD,
            1,
            0,
            "close",
            False,
            "scenario_error",
            f"{PLANTED}; rank 0 also failed, io_error: {SHUT}",
            id="rank-0-closes",
        ),
        pytest.param(
            WORLD,
            1,
            1,
            "close",
            False,
            "scenario_error",
            f"{PLANTED}; rank 1 also failed, io_error: {SHUT}",
            id="the-failing-rank-closes",
        ),
        pytest.param(
            WORLD,
            0,
            0,
            "close",
            False,
            "scenario_error",
            f"{PLANTED}; rank 0 also failed, io_error: {SHUT}",
            id="the-failing-rank-0-closes",
        ),
        pytest.param(
            WORLD,
            1,
            2,
            "call",
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, scenario_error: [Errno 5] call: 'c'",
            id="rank-2-calls",
        ),
        pytest.param(
            WORLD,
            1,
            2,
            "next",
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, scenario_error: [Errno 5] next: 'n'",
            id="rank-2-readies-the-next-phase",
        ),
        pytest.param(
            WORLD,
            1,
            0,
            "next",
            False,
            "scenario_error",
            f"{PLANTED}; rank 0 also failed, scenario_error: [Errno 5] next: 'n'",
            id="rank-0-readies-the-next-phase",
        ),
        pytest.param(
            WORLD,
            1,
            0,
            "close",
            True,
            "verify_mismatch",
            f"{FOUND}; rank 1 also failed, scenario_error: {PLANTED}; rank 0 also "
            f"failed, io_error: {SHUT}",
            id="rank-0-closes-after-findings",
        ),
        pytest.param(
            6,
            1,
            2,
            "close",
            True,
            "verify_mismatch",
            f"{AGREED}; rank 2 also failed, io_error: {SHUT}",
            id="six-rank-2-closes",
        ),
        pytest.param(
            6,
            1,
            5,
            "close",
            True,
            "verify_mismatch",
            f"{AGREED}; rank 5 also failed, io_error: {SHUT}",
            id="six-rank-5-closes",
        ),
    ],
)
def test_deferred_work_after_a_failed_step_follows_the_agreed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    world: int,
    failing: int,
    closer: int,
    deferred: str,
    all_find: bool,
    kind: str,
    message: str,
) -> None:
    """Rank `failing`'s part of a step in the phase raises an EIO, after every rank
    under `all_find` recorded wrong data, and every rank raises the failure the
    ranks agreed on. The work that rank `closer` deferred, the failing rank's own
    included, then fails: a deferred close, a deferred call, or work for the next
    phase. The agreed failure is final, so the record keeps its kind, rank, and
    words, a count of the failures past the third included, and names the
    deferred failure once after them, under rank `closer`, and every rank prints
    the record's words, which the agreement after the deferred work told it, up
    to the third other failure they name, and counts the rest by kind."""
    job = None if world == WORLD else SIX.model_copy(update={"target": str(tmp_path)})
    monkeypatch.setattr(Steps, "run_phase", defer_then_step(closer, deferred))
    codes, record = run(
        tmp_path,
        monkeypatch,
        job,
        fails={failing: planted_eio},
        all_find=all_find,
        takes=frozenset(),
    )
    lead = 0 if all_find else failing
    printed = message
    if all_find:
        kept = (
            f"{FOUND}; rank 1 also failed, scenario_error: {PLANTED}"
            if world == WORLD
            else AGREED
        )
        printed = f"{kept}; and 1 more failed (io_error)"
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        dict.fromkeys(range(world), 4),
        error(kind, message, lead),
        [printed] * world,
    )


def helped_step(helper: str, holder: int) -> Callable[..., None]:
    """Return a phase in which every rank under `all_find` records wrong data, and
    then every rank takes one step in a scenario helper, whose part on each rank
    that `fails` names raises: `close_after`, which closes the fd that rank
    `holder` holds, one that no process holds, once the step raised, or
    `cleaning_up`, whose cleanup closes it there as the step ends."""

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me = ctx.rank.rank
        if self.all_find:
            ctx.check(phase.name).read(b"x", partial(bad_bytes, me))
        part = self.fails.get(me)

        def fn() -> Json:
            return me * 10 if part is None else part()

        held = [(BAD_FD, "held")] if me == holder else []
        if helper == "close_after":
            try:
                ctx.step(fn)
            except BaseException as err:  # noqa: BLE001, re-raised with its closes
                raise close_after(err, held)
            return

        def shut() -> None:
            for fd, path in held:
                close_named(fd, path)

        with cleaning_up(shut):
            ctx.step(fn)

    return run_phase


HELD = "close of held raised EBADF"
"""The words of the failed close of the fd that a helper closed after a step."""


@pytest.mark.parametrize("helper", ["close_after", "cleaning_up"])
@pytest.mark.parametrize(
    ("world", "holder", "all_find", "kind", "message"),
    [
        pytest.param(
            WORLD,
            2,
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, io_error: {HELD}",
            id="rank-2",
        ),
        pytest.param(
            WORLD,
            0,
            False,
            "scenario_error",
            f"{PLANTED}; rank 0 also failed, io_error: {HELD}",
            id="rank-0",
        ),
        pytest.param(
            WORLD,
            0,
            True,
            "verify_mismatch",
            f"{FOUND}; rank 1 also failed, scenario_error: {PLANTED}; rank 0 also "
            f"failed, io_error: {HELD}",
            id="rank-0-after-findings",
        ),
        pytest.param(
            6,
            5,
            True,
            "verify_mismatch",
            f"{AGREED}; rank 5 also failed, io_error: {HELD}",
            id="six-rank-5",
        ),
    ],
)
def test_a_helper_never_joins_a_failed_steps_agreed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helper: str,
    world: int,
    holder: int,
    all_find: bool,
    kind: str,
    message: str,
) -> None:
    """Every rank takes a step in `faults.close_after` or `faults.cleaning_up`, as a
    phase that holds fds across it does, and rank 1's part raises an EIO after
    every rank under `all_find` recorded wrong data. Rank `holder`'s close then
    fails as the step's agreed failure leaves the helper. The agreed failure is
    final, so neither helper joins the close to it, and the record keeps the
    agreed failure's kind, rank, and words and names the close once after them,
    under rank `holder`."""
    job = None if world == WORLD else SIX.model_copy(update={"target": str(tmp_path)})
    monkeypatch.setattr(Steps, "run_phase", helped_step(helper, holder))
    codes, record = run(
        tmp_path,
        monkeypatch,
        job,
        fails={1: planted_eio},
        all_find=all_find,
        takes=frozenset(),
    )
    assert (codes, record["error"]) == (
        dict.fromkeys(range(world), 4),
        error(kind, message, 0 if all_find else 1),
    )


def step_deferred(closer: int, close_first: bool, finds: bool) -> Callable[..., None]:
    """Return a phase in which rank 1 records wrong data when `finds`, every rank
    defers one step with `defer_call`, whose part on each rank that `fails` names
    raises, and rank `closer` defers failing work: a call after the step's that
    raises `close of y raised EIO`, or with `close_first` the close of an fd that
    no process holds, which the deferred work runs before every call."""

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me = ctx.rank.rank
        if finds and me == 1:
            ctx.check(phase.name).read(b"x", partial(bad_bytes, me))
        part = self.fails.get(me)

        def deferred_step() -> None:
            ctx.step(lambda: me * 10 if part is None else part())

        ctx.defer_call(deferred_step)
        if me == closer and close_first:
            ctx.defer_close(BAD_FD)
        elif me == closer:
            ctx.defer_call(closed_y)

    return run_phase


def closed_y() -> None:
    raise IoError("close of y raised EIO")


@pytest.mark.parametrize(
    ("closer", "close_first", "finds", "kind", "message"),
    [
        pytest.param(
            2,
            False,
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, io_error: close of y raised EIO",
            id="rank-2-calls-after",
        ),
        pytest.param(
            0,
            False,
            False,
            "scenario_error",
            f"{PLANTED}; rank 0 also failed, io_error: close of y raised EIO",
            id="rank-0-calls-after",
        ),
        pytest.param(
            2,
            True,
            False,
            "scenario_error",
            f"{PLANTED}; rank 2 also failed, io_error: {SHUT}",
            id="rank-2-closes-first",
        ),
        pytest.param(
            2,
            True,
            True,
            "verify_mismatch",
            f"rank 1 read bad bytes; rank 1 also failed, scenario_error: {PLANTED}; "
            f"rank 2 also failed, io_error: {SHUT}",
            id="rank-2-closes-first-after-wrong-data",
        ),
    ],
)
def test_a_step_in_deferred_work_keeps_its_agreed_failure_apart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    closer: int,
    close_first: bool,
    finds: bool,
    kind: str,
    message: str,
) -> None:
    """Every rank takes a step in a call that its phase deferred, as a phase that
    shares its readings after `t1` does, and rank 1's part raises an EIO, after
    rank 1 recorded wrong data when `finds`. Rank `closer`'s other deferred work
    fails too, a call after the step's or a close that runs before it. The
    agreed failure is final, so the deferred work joins nothing to it, and the
    record keeps its kind, rank, and words and names the other failure once
    after them, under rank `closer`."""
    monkeypatch.setattr(Steps, "run_phase", step_deferred(closer, close_first, finds))
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    assert (codes, record["error"]) == ({0: 4, 1: 4, 2: 4}, error(kind, message, 1))


def step_then_phase_eio(
    self: Steps, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
) -> None:
    """Every rank defers one step with `defer_call`, whose part on each rank that
    `fails` names raises, and then rank 2's phase raises an EIO."""
    with rec.op(0):
        pass
    me = ctx.rank.rank
    part = self.fails.get(me)

    def deferred_step() -> None:
        ctx.step(lambda: me * 10 if part is None else part())

    ctx.defer_call(deferred_step)
    if me == 2:
        raise OSError(errno.EIO, "phase", "p")


def step_eio() -> Json:
    raise IoError("rank 1 step EIO")


def test_a_steps_agreed_failure_in_deferred_work_joins_no_phase_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 2's phase raises an EIO, and then every rank takes a step in a call
    that its phase deferred, whose part on rank 1 raises an `io_error`. The
    deferred work raises the step's agreed failure on rank 2 as it is, joined to
    nothing, so rank 2 keeps its phase's failure, and the record names it once
    after the agreed failure, with its own kind. Joined, rank 2's failure turned
    `io_error` and repeated the agreed words after its own."""
    monkeypatch.setattr(Steps, "run_phase", step_then_phase_eio)
    codes, record = run(tmp_path, monkeypatch, fails={1: step_eio}, takes=frozenset())
    message = (
        "rank 1 step EIO; rank 2 also failed, scenario_error: [Errno 5] phase: 'p'"
    )
    assert (codes, record["error"]) == (
        {0: 4, 1: 4, 2: 4},
        error("io_error", message, 1),
    )


class Scripted:
    """Rank 0's comm in a world whose other ranks each send, at each gather, what
    the next of `sends` holds for them, and which delivers every broadcast as rank
    0 sends it."""

    def __init__(self, sends: list[list[Any]]) -> None:
        self.sends = sends

    def gather(self, obj: Any, keep_late: bool = False) -> list[Any]:
        return [obj, *self.sends.pop(0)]

    def broadcast(self, obj: Any) -> Any:
        return obj


Holds = tuple[bool, bool, str | None]
"""What one rank holds before an agreement: whether it recorded wrong data,
whether a read it judged met an EIO, and the failure it sends, `eio`, `skip`, or
None for none."""


def sent_failure(rank: int, raised: str | None) -> ErrorInfo | None:
    """Return the failure that job rank `rank` sends for `raised`."""
    if raised is None:
        return None
    if raised == "skip":
        return ErrorInfo(
            kind=ErrorKind.MISSING_DEPENDENCY,
            message="no reflink on this target",
            rank=rank,
            capability="reflink",
        )
    message = f"[Errno 5] planted {rank}: 'f{rank}'"
    return ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message=message, rank=rank)


def bad_bytes(rank: int, got: bytes) -> str:
    """Judge every read of job rank `rank` wrong, in the words of `Steps`."""
    return f"rank {rank} read bad bytes"


holdings = st.lists(
    st.tuples(st.booleans(), st.booleans(), st.sampled_from([None, "eio", "skip"])),
    min_size=2,
    max_size=6,
)


@given(holdings, st.booleans())
@example([(True, True, None), (False, False, "eio"), (False, False, None)], False)
@example([(True, False, None), (True, False, "eio"), *[(True, False, None)] * 4], False)
@example([(True, True, None), (True, False, None), (True, False, None)], True)
def test_an_agreed_failure_sent_back_by_every_rank_decides_itself(
    holds: list[Holds], settle: bool
) -> None:
    """Rank 0 agrees on a step whose ranks hold `holds`, settling what it holds when
    `settle`, as from verify on, then every rank sends the failure the ranks
    agreed on back in the next agreement, as every rank raises a failed step's
    failure and the runner's agreement on the stage carries it, or as every rank
    sends the failure of a failed teardown between passes to the last teardown's
    agreement. That agreement decides the same failure again, since an agreed
    failure is no rank's own failure."""
    root = Path("/nonexistent")
    script = Scripted([])
    zero = RunContext(
        RankContext(0, len(holds), 0, 1, 0, 1, "env", ("127.0.0.1", 1), None),
        cast(Comm, script),
        FakeClock(),
        lambda ns: None,
        root,
        "r1",
    )
    ranks = [zero, *(one_rank(root) for _ in holds[1:])]
    for r, (ctx, (wrong, faulted, _)) in enumerate(zip(ranks, holds, strict=True)):
        check = ctx.check("setup")
        if wrong:
            check.read(b"x", partial(bad_bytes, r))
        if faulted:
            check.read(Fault("read", "EIO", f"f{r}"), lambda got: None)
    sent = [sent_failure(r, raised) for r, (_, _, raised) in enumerate(holds)]

    def sends(failures: list[ErrorInfo | None]) -> list[Any]:
        dumped = [None if f is None else f.model_dump(mode="json") for f in failures]
        return [[dumped[r], ranks[r].store.doc(), None] for r in range(1, len(holds))]

    custody = prism_bench.runner._Custody()
    script.sends.append(sends(sent))
    agreed = prism_bench.runner._agree(zero, custody, 0, sent[0], settle)
    assume(agreed is not None)
    assert agreed is not None
    script.sends.append(sends([agreed] * len(holds)))
    assert prism_bench.runner._agree(zero, custody, 0, agreed, settle) == agreed


LOSS = "lost rank 1"
"""The words of the loss of rank 1 that rank 0 meets."""


@pytest.mark.parametrize(
    ("finds", "lose_at", "kind", "message", "rank"),
    [
        pytest.param(
            0,
            0,
            "verify_mismatch",
            f"rank 0 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            0,
            id="rank0-gather",
        ),
        pytest.param(
            0,
            1,
            "verify_mismatch",
            f"rank 0 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            0,
            id="rank0-agreed",
        ),
        pytest.param(
            0,
            2,
            "verify_mismatch",
            f"rank 0 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            0,
            id="rank0-results",
        ),
        pytest.param(
            2,
            0,
            "verify_mismatch",
            f"rank 2 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            2,
            id="rank2-gather",
        ),
        pytest.param(
            2,
            1,
            "verify_mismatch",
            f"rank 2 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            2,
            id="rank2-agreed",
        ),
        pytest.param(
            2,
            2,
            "verify_mismatch",
            f"rank 2 read bad bytes; rank 1 also failed, rank_lost: {LOSS}",
            2,
            id="rank2-results",
        ),
        pytest.param(None, 0, "rank_lost", LOSS, 1, id="none-gather"),
        pytest.param(None, 1, "rank_lost", LOSS, 1, id="none-agreed"),
        pytest.param(None, 2, "rank_lost", LOSS, 1, id="none-results"),
    ],
)
def test_a_finding_outlives_a_lost_rank_at_each_collective_of_a_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    finds: int | None,
    lose_at: int,
    kind: str,
    message: str,
    rank: int,
) -> None:
    """Rank `finds`, when set, records wrong data before the step, and rank 1
    leaves the run at the step's gather, at the broadcast of its agreement, or at
    the broadcast of the results. The finding leads the record, with the loss
    after it, at each of them. Rank 2's finding at the gather, which no agreement
    carried to rank 0, reaches it through `Comm.finish` at the end of the run.
    With no finding the loss alone is the record's error, never
    `verify_mismatch`. Rank 0 and rank 2 each exit 4."""
    codes, record = run(tmp_path, monkeypatch, finds=finds, lose_at=lose_at)
    assert (codes, record["error"]) == ({0: 4, 2: 4}, error(kind, message, rank))


@pytest.mark.parametrize(
    ("failing", "lose_at", "kind", "words", "capability"),
    [
        pytest.param(planted_eio, 0, "scenario_error", PLANTED, None, id="eio-gather"),
        pytest.param(planted_eio, 1, "scenario_error", PLANTED, None, id="eio-agreed"),
        pytest.param(
            no_reflink,
            0,
            "missing_dependency",
            "no reflink on this target",
            "reflink",
            id="skip-gather",
        ),
        pytest.param(
            no_reflink,
            1,
            "missing_dependency",
            "no reflink on this target",
            "reflink",
            id="skip-agreed",
        ),
    ],
)
def test_rank_0s_own_failure_leads_a_rank_lost_at_each_collective_of_a_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: Callable[[], Json],
    lose_at: int,
    kind: str,
    words: str,
    capability: str | None,
) -> None:
    """Rank 0's part of the step raises an EIO or finds no reflink, and rank 1
    leaves the run at the step's gather or at the broadcast of its agreement, the
    two collectives of a step that fails. Rank 0 keeps its own failure before the
    gather, so the failure leads the record at either collective with the loss
    after it, a skip keeps the record `skipped` with its capability, and rank 0
    exits with the lead's code, as rank 2 does, since rank 0's answer in
    `Comm.finish` carries the record's error."""
    codes, record = run(tmp_path, monkeypatch, fails={0: failing}, lose_at=lose_at)
    message = f"{words}; rank 1 also failed, rank_lost: {LOSS}"
    skips = capability is not None
    assert (codes, record["status"], record["error"]) == (
        {0: 3, 2: 3} if skips else {0: 4, 2: 4},
        "skipped" if skips else "failed",
        {**error(kind, message, 0), "capability": capability},
    )


def raise_then_lose(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
    """Rank 0 raises an EIO, and rank 1 leaves the run at its next collective, the
    gather of the runner's agreement on the step, once rank 0 has entered it."""
    me = ctx.rank.rank
    if me in (0, 1):
        _meet(ctx, me, 0, ("barrier", "gather", "broadcast"), lose=True)
    if me == 0:
        planted_eio()


@pytest.mark.parametrize("stage", ["setup", "verify"])
def test_rank_0s_own_failure_leads_a_rank_lost_in_the_runners_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Rank 0's setup or verify raises an EIO, and rank 1 leaves the run at the
    gather of the runner's agreement on that step. Rank 0's own failure leads
    the record with the loss after it, as in a step of the scenario's own."""
    codes, record = run(tmp_path, monkeypatch, None, **{stage: raise_then_lose})
    message = f"{PLANTED}; rank 1 also failed, rank_lost: {LOSS}"
    assert (codes, record["error"]) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 0),
    )


def lose_after(at: int, fails: bool, closes: bool = False) -> Callable[..., Json]:
    """Return a scenario method after which rank 1 leaves the run at the collective
    `at` that follows it, counting from 0, once rank 0 has entered its own, and
    rank 0 raises an EIO in it when it `fails`, after it defers the close of an fd
    that no process holds when it `closes`."""

    def method(self: Steps, *args: Any) -> Json:
        ctx = next(a for a in args if isinstance(a, RunContext))
        if isinstance(rec := args[-1], Recorder):
            with rec.op(0):
                pass
        me = ctx.rank.rank
        if me in (0, 1):
            _meet(ctx, me, at, ("barrier", "gather", "broadcast"), lose=True)
        if me == 0 and closes:
            ctx.defer_close(BAD_FD)
        if me == 0 and fails:
            planted_eio()
        return None

    return method


CLOSED = f"{PLANTED}; close of fd {BAD_FD} raised EBADF"
"""The words of rank 0's phase EIO with the failed close of the fd it deferred
behind it."""


@pytest.mark.parametrize(
    ("method", "at", "closes", "kind", "words"),
    [
        pytest.param(
            "run_phase", 0, False, "scenario_error", PLANTED, id="phase-end-barrier"
        ),
        pytest.param(
            "run_phase", 1, False, "scenario_error", PLANTED, id="closing-barrier"
        ),
        pytest.param(
            "run_phase", 2, False, "scenario_error", PLANTED, id="phase-agreement"
        ),
        pytest.param("run_phase", 0, True, "io_error", CLOSED, id="close-behind"),
        pytest.param(
            "exchange", 0, False, "scenario_error", PLANTED, id="exchange-gather"
        ),
        pytest.param(
            "exchange", 1, False, "scenario_error", PLANTED, id="exchange-broadcast"
        ),
    ],
)
def test_rank_0s_own_failure_leads_a_rank_lost_before_its_agreement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    at: int,
    closes: bool,
    kind: str,
    words: str,
) -> None:
    """Rank 0's phase or exchange raises an EIO, and rank 1 leaves the run at one of
    the collectives between it and the agreement that carries it: the barrier at
    the phase's end, the barrier after the closing counter reads, or the
    agreement's gather, and the gather or the broadcast of the shares. Rank 0
    keeps its own failure from the capture that caught it, with the failed close
    of a deferred fd that the phase's deferred work joined to it, so the failure
    leads the record with the loss after it at each of them."""
    plant = lose_after(at, True, closes)
    monkeypatch.setattr(Steps, method, plant, raising=False)
    codes, record = run(tmp_path, monkeypatch)
    message = f"{words}; rank 1 also failed, rank_lost: {LOSS}"
    assert (codes, record["error"]) == ({0: 4, 2: 4}, error(kind, message, 0))


def fail_on_the_loss(
    self: Steps, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
) -> None:
    """Every rank meets at a barrier of its phase, where rank 1 leaves the run once
    rank 0 has entered it, and rank 0 raises an EIO from the loss it meets
    there."""
    me = ctx.rank.rank
    if me in (0, 1):
        _meet(ctx, me, 0, ("barrier", "gather", "broadcast"), lose=True)
    try:
        ctx.comm.barrier()
    except RankLost as err:
        if me == 0:
            raise OSError(errno.EIO, "planted", "x") from err
        raise


def test_a_failure_raised_from_a_loss_is_no_rank_0_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's phase raises an EIO from the loss of rank 1 that it met at a
    barrier, which follows from the loss, so the loss alone is the record's
    error, as it is when the phase lets the loss propagate."""
    monkeypatch.setattr(Steps, "run_phase", fail_on_the_loss)
    codes, record = run(tmp_path, monkeypatch)
    assert (codes, record["error"]) == ({0: 4, 2: 4}, error("rank_lost", LOSS, 1))


def close_then_lose(finds: bool) -> Callable[..., None]:
    """Return a phase in which rank 0 records wrong data when `finds` and defers
    the close of an fd that no process holds, and every rank defers a barrier,
    at which rank 1 leaves the run once rank 0 has entered it, so rank 0's
    deferred work meets the loss after its close failed."""

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        me = ctx.rank.rank
        if me == 0:
            if finds:
                ctx.check(phase.name).read(b"x", lambda got: "rank 0 read bad bytes")
            ctx.defer_close(BAD_FD)
        if me in (0, 1):
            _meet(ctx, me, 0, ("barrier", "gather", "broadcast"), lose=True)
        ctx.defer_call(ctx.comm.barrier)

    return run_phase


@pytest.mark.parametrize(
    ("finds", "kind", "message"),
    [
        pytest.param(
            True,
            "verify_mismatch",
            f"rank 0 read bad bytes; rank 0 also failed, io_error: {SHUT}; rank 1 "
            f"also failed, rank_lost: {LOSS}",
            id="behind-wrong-data",
        ),
        pytest.param(
            False,
            "io_error",
            f"{SHUT}; rank 1 also failed, rank_lost: {LOSS}",
            id="alone",
        ),
    ],
)
def test_a_deferred_failure_before_a_deferred_loss_stays_rank_0s_own(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    finds: bool,
    kind: str,
    message: str,
) -> None:
    """Rank 0's deferred close fails before its deferred barrier meets the loss of
    rank 1. Rank 0 keeps the failed close as its own failure in the step that
    the loss ended, behind its wrong data when it recorded any, and the record
    names the loss once, after it."""
    monkeypatch.setattr(Steps, "run_phase", close_then_lose(finds))
    codes, record = run(tmp_path, monkeypatch)
    assert (codes, record["error"]) == ({0: 4, 2: 4}, error(kind, message, 0))


def step_then_lose(closer: int) -> Callable[..., None]:
    """Return the phase of `defer_then_step` with deferred work that fails on rank
    `closer`, in which every rank also defers a barrier, at which rank 1 leaves
    the run once rank 0 has entered it, so the deferred work meets the loss
    after the ranks agreed on the step's failure."""
    fails = defer_then_step(closer, "close")

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        me = ctx.rank.rank
        if me in (0, 1):
            # The step's gather and broadcast come first, then the barrier.
            _meet(ctx, me, 2, ("barrier", "gather", "broadcast"), lose=True)
        ctx.defer_call(ctx.comm.barrier)
        fails(self, phase, ctx, params, rec)

    return run_phase


AFTER_STEP = f"{PLANTED}; rank 1 also failed, rank_lost: {LOSS}"
"""The words of rank 2's agreed failure of the step with the loss of rank 1 after
it, as a rank that knows nothing after the step decides them."""

STEP_CLOSED = {
    r: f"{PLANTED}; rank {r} also failed, io_error: {SHUT}; rank 1 also failed, "
    f"rank_lost: {LOSS}"
    for r in (0, 2)
}
"""The words of the record whose rank closed a deferred fd that no process holds
after rank 2's step failed, by that rank."""


@pytest.mark.parametrize(
    ("closer", "other"),
    [
        pytest.param(0, AFTER_STEP, id="rank-0-closes"),
        pytest.param(2, STEP_CLOSED[2], id="the-failing-rank-closes"),
    ],
)
def test_a_deferred_failure_after_a_failed_step_outlives_a_deferred_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    closer: int,
    other: str,
) -> None:
    """Rank 2's part of a step in the phase raises an EIO, which the ranks agree
    on, and then rank `closer`'s deferred close fails before every rank's
    deferred barrier meets the loss of rank 1, so no agreement carries the
    close. The closing rank keeps it as its own failure after the agreed one,
    rank 2 hands it to rank 0 at the end of the run, and the record keeps the
    agreed failure with the close and then the loss after it. The closing rank
    prints the record's words, and the other survivor prints `other`, the
    agreed failure and the loss when it never learned of the close."""
    monkeypatch.setattr(Steps, "run_phase", step_then_lose(closer))
    codes, record = run(
        tmp_path, monkeypatch, fails={2: planted_eio}, takes=frozenset()
    )
    message = STEP_CLOSED[closer]
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 2),
        sorted([message, other]),
    )


def grow_then_lose(closer: int) -> Callable[..., None]:
    """Return a phase in which rank `closer` defers the close of an fd that no
    process holds and a call for the next phase that raises EIO, every rank
    takes one step, whose part on each rank that `fails` names raises, and rank
    1 leaves the run at the phase's own agreement once rank 0 has entered it."""

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me = ctx.rank.rank
        if me in (0, 1):
            # The step's gather and broadcast come first, then the two barriers
            # after the phase's window, then the phase's agreement.
            _meet(ctx, me, 4, ("barrier", "gather", "broadcast"), lose=True)
        if me == closer:
            ctx.defer_close(BAD_FD)
            ctx.defer_next(lambda: deferred_eio("next", "n"))
        part = self.fails.get(me)
        ctx.step(lambda: me * 10 if part is None else part())

    return run_phase


GROWN = {
    r: f"{PLANTED}; rank {r} also failed, io_error: {SHUT}; also failed, "
    f"scenario_error: [Errno 5] next: 'n'; rank 1 also failed, rank_lost: {LOSS}"
    for r in (0, 2)
}
"""The words of the record whose rank's failed close a failed call for the next
phase joined after rank 2's step failed, by that rank."""


@pytest.mark.parametrize(
    ("closer", "other"),
    [
        pytest.param(0, AFTER_STEP, id="rank-0-closes"),
        pytest.param(2, GROWN[2], id="the-failing-rank-closes"),
    ],
)
def test_a_failure_that_grows_in_its_step_after_the_agreed_failure_outlives_a_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    closer: int,
    other: str,
) -> None:
    """Rank 2's part of a step in the phase raises an EIO, which the ranks agree
    on. Then rank `closer`'s deferred close fails, and its call for the next
    phase raises an EIO that joins the close in the same step, before rank 1 is
    lost at the phase's own agreement. The closing rank keeps the grown failure
    in place of the close alone, so the record names the close once, with the
    call after it, and the closing rank prints the record's words, as rank 0
    does. The other survivor prints `other`. Keeping only the step's first
    failure would lose the call, and keeping each failure the step caught would
    name the close twice."""
    monkeypatch.setattr(Steps, "run_phase", grow_then_lose(closer))
    codes, record = run(
        tmp_path, monkeypatch, fails={2: planted_eio}, takes=frozenset()
    )
    message = GROWN[closer]
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 2),
        sorted([message, other]),
    )


RELEASED = "[Errno 5] planted in release: 'y'"
"""The words of the EIO that `release_eio` raises."""


def release_eio(rank: int) -> Callable[[Steps, RunContext, ParamsBase], None]:
    """Return a last release in which rank `rank` raises an EIO worded
    `RELEASED`."""

    def release(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == rank:
            raise OSError(errno.EIO, "planted in release", "y")

    return release


@pytest.mark.parametrize(
    ("releaser", "other"),
    [
        pytest.param(0, STEP_CLOSED[2], id="rank-0-releases"),
        pytest.param(2, None, id="the-closing-rank-releases"),
    ],
)
def test_a_phase_failure_after_the_agreed_failure_comes_before_a_release_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    releaser: int,
    other: str | None,
) -> None:
    """Rank 2's part of a step in the phase raises an EIO, which the ranks agree
    on, then rank 2's deferred close fails before every rank's deferred barrier
    meets the loss of rank 1, and then rank `releaser`'s last release raises an
    EIO. Each survivor keeps its own failure in each step after the agreed
    failure, so the record names rank 2's close and then the release raise,
    since a failure of the last teardown stage follows every other note,
    whatever its rank. The releasing rank prints the record's words, and so
    does rank 0, and rank 2 prints `other` when it did not release. Keeping one
    failure per rank would lose rank 2's close beside its own release raise, and
    taking the close for a failure of the last teardown stage would name rank
    0's release raise before it."""
    monkeypatch.setattr(Steps, "run_phase", step_then_lose(2))
    monkeypatch.setattr(Steps, "release", release_eio(releaser), raising=False)
    codes, record = run(
        tmp_path, monkeypatch, fails={2: planted_eio}, takes=frozenset()
    )
    message = (
        f"{PLANTED}; rank 2 also failed, io_error: {SHUT}; rank {releaser} also "
        f"failed, scenario_error: {RELEASED}; rank 1 also failed, rank_lost: {LOSS}"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 2),
        sorted([message, message if other is None else other]),
    )


LOST_2 = "rank 2 also failed, rank_lost: lost rank 2"
"""The note of the loss of rank 2."""


def late_teardown_step(cut: threading.Event) -> Callable[..., None]:
    """Return a last teardown in which every rank takes one step. Rank 2 leaves
    the run as a killed process does once rank 0 took its part, so rank 0 meets
    its loss in the gather of the step's agreement. Rank 1's part raises an EIO
    worded `teardown step` once that gather ended (`cut`), and rank 1 leaves the
    run the same way once it learns that the step failed."""
    entered = threading.Event()

    def teardown(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        me = ctx.rank.rank
        if me == 2:
            assert entered.wait(HANG_S), "rank 0 never took its part"
            drop_rank(ctx.comm)
        if me == 1:
            leave_once_told_of_a_loss(ctx.comm)

        def part() -> Json:
            if me == 0:
                entered.set()
            if me == 1:
                assert cut.wait(HANG_S), "rank 0's gather never ended"
                raise OSError(errno.EIO, "teardown step", "s")
            return None

        ctx.step(part)

    return teardown


def test_a_late_teardown_failure_follows_a_later_rank_phase_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 4 ranks rank 1's part of a step in the phase raises an EIO, which the
    ranks agree on, and rank 3's deferred close of the phase fails after it. In
    the last teardown rank 0 meets rank 2's loss in the gather of a step's
    agreement before rank 1's frame, which carries rank 1's failed part, comes.
    The record names rank 3's close and then rank 1's part, since a failure of
    the teardown stage follows every other note, whatever its rank, also when
    its frame reached rank 0 only at the end of the run. A rank 0 that took such
    a frame's failure for one of the phase named rank 1's part first."""
    monkeypatch.setattr(f"{__name__}.WORLD", 4)
    cut = gather_cut_on_rank_0(monkeypatch)
    monkeypatch.setattr(Steps, "run_phase", defer_then_step(3, "close"))
    monkeypatch.setattr(Steps, "teardown", late_teardown_step(cut))
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    message = (
        f"{PLANTED}; rank 3 also failed, io_error: {SHUT}; rank 1 also failed, "
        f"scenario_error: [Errno 5] teardown step: 's'; {LOST_2}; rank 1 also "
        f"failed, rank_lost: {LOSS}"
    )
    assert (codes, record["error"]) == (
        {0: 4, 3: 4},
        error("scenario_error", message, 1),
    )


def late_deferred_step(cut: threading.Event) -> Callable[..., None]:
    """Return a phase of one empty op in which every rank defers one step and then
    takes one, whose part on each rank that `fails` names raises. In the
    deferred step rank 2 leaves the run as a killed process does once rank 0
    took its part, so rank 0 meets its loss in the gather of that step's
    agreement. Rank 3's part raises an EIO worded `deferred step` once that
    gather ended (`cut`), and rank 3 leaves the run the same way once it learns
    that the step failed."""
    entered = threading.Event()

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me = ctx.rank.rank

        def deferred_part() -> Json:
            if me == 0:
                entered.set()
            if me == 3:
                assert cut.wait(HANG_S), "rank 0's gather never ended"
                raise OSError(errno.EIO, "deferred step", "d")
            return None

        def deferred() -> None:
            if me == 2:
                assert entered.wait(HANG_S), "rank 0 never took its part"
                drop_rank(ctx.comm)
            if me == 3:
                leave_once_told_of_a_loss(ctx.comm)
            ctx.step(deferred_part)

        ctx.defer_call(deferred)
        part = self.fails.get(me)
        ctx.step(lambda: me * 10 if part is None else part())

    return run_phase


def test_a_late_phase_failure_comes_before_an_earlier_rank_release_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 4 ranks rank 1's part of a step in the phase raises an EIO, which the
    ranks agree on. In the phase's deferred work rank 0 meets rank 2's loss in
    the gather of a step's agreement before rank 3's frame, which carries rank
    3's failed part, comes, and rank 1's last release raises. The record names
    rank 3's part of the phase before rank 1's release raise, since only a
    failure of the teardown stage follows every other note, also when the
    phase failure's frame reached rank 0 only at the end of the run. A rank 0
    that took such a frame's failure for one of the teardown stage named rank
    1's release raise first."""
    monkeypatch.setattr(f"{__name__}.WORLD", 4)
    cut = gather_cut_on_rank_0(monkeypatch)
    monkeypatch.setattr(Steps, "run_phase", late_deferred_step(cut))
    monkeypatch.setattr(Steps, "release", release_eio(1), raising=False)
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    message = (
        f"{PLANTED}; rank 3 also failed, scenario_error: [Errno 5] deferred step: "
        f"'d'; rank 1 also failed, scenario_error: {RELEASED}; {LOST_2}; rank 3 "
        "also failed, rank_lost: lost rank 3"
    )
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        error("scenario_error", message, 1),
    )


def test_a_late_frame_after_a_loss_in_a_raw_docs_gather_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On 4 ranks rank 1's part of a step in the phase raises an EIO, which the
    ranks agree on. Rank 2 sends its raw docs of the failed phase and leaves the
    run in release as a killed process does, so rank 0 meets its loss in the
    gather of those raw docs, which no agreement makes, while rank 3's raw docs
    have not come. Rank 3 then finds wrong data in teardown, sends it in its
    frame of a step's agreement, and leaves the run the same way once it learns
    that the step failed. Rank 3's wrong data leads the record, with the agreed
    failure and the losses after it."""
    monkeypatch.setattr(f"{__name__}.WORLD", 4)
    cut = gather_cut_on_rank_0(monkeypatch)
    gather_failed = prism_bench.runner._gather_failed

    def held(comm: Comm, *args: Any) -> None:
        if threading.current_thread().name == "rank3":
            assert cut.wait(HANG_S), "rank 0's gather of raw docs never ended"
        gather_failed(comm, *args)

    def run_phase(
        self: Steps,
        phase: PhaseSpec,
        ctx: RunContext,
        params: ParamsBase,
        rec: Recorder,
    ) -> None:
        with rec.op(0):
            pass
        me, part = ctx.rank.rank, self.fails.get(ctx.rank.rank)
        ctx.step(lambda: me * 10 if part is None else part())

    def release(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            drop_rank(ctx.comm)

    def teardown(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 3:
            leave_once_told_of_a_loss(ctx.comm)
            ctx.check("teardown").read(b"x", partial(bad_bytes, 3))
        ctx.step(lambda: None)

    monkeypatch.setattr(prism_bench.runner, "_gather_failed", held)
    monkeypatch.setattr(Steps, "run_phase", run_phase)
    monkeypatch.setattr(Steps, "release", release, raising=False)
    monkeypatch.setattr(Steps, "teardown", teardown)
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    message = (
        f"rank 3 read bad bytes; rank 1 also failed, scenario_error: {PLANTED}; "
        f"{LOST_2}; rank 3 also failed, rank_lost: lost rank 3"
    )
    assert (codes, record["error"]) == (
        {0: 4, 1: 4},
        error("verify_mismatch", message, 3),
    )


def two_closers_then_lose(
    self: Steps, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
) -> None:
    """Ranks 0 and 2 each defer the close of an fd that no process holds, `BAD_FD`
    plus the rank, every rank defers a barrier, at which rank 1 leaves the run
    once rank 0 has entered it, and every rank takes one step, whose part on
    each rank that `fails` names raises."""
    me = ctx.rank.rank
    if me in (0, 1):
        # The step's gather and broadcast come first, then the barrier.
        _meet(ctx, me, 2, ("barrier", "gather", "broadcast"), lose=True)
    ctx.defer_call(ctx.comm.barrier)
    with rec.op(0):
        pass
    if me in (0, 2):
        ctx.defer_close(BAD_FD + me)
    part = self.fails.get(me)
    ctx.step(lambda: me * 10 if part is None else part())


def test_phase_failures_of_two_ranks_after_the_agreed_failure_follow_in_rank_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 2's part of a step in the phase raises an EIO, which the ranks agree
    on, and then the deferred closes of ranks 0 and 2 fail before every rank's
    deferred barrier meets the loss of rank 1. Rank 0 decides the record with
    its own close and the close that rank 2 hands it at the end of the run, both
    failures of the phase, in rank order before the loss, and prints its words.
    Rank 2 prints the agreed failure with its own close and the loss. Taking
    rank 0's own close for a failure of the last teardown stage would name it
    after rank 2's."""
    monkeypatch.setattr(Steps, "run_phase", two_closers_then_lose)
    codes, record = run(
        tmp_path, monkeypatch, fails={2: planted_eio}, takes=frozenset()
    )
    other = f"close of fd {BAD_FD + 2} raised EBADF"
    message = (
        f"{PLANTED}; rank 0 also failed, io_error: {SHUT}; rank 2 also failed, "
        f"io_error: {other}; rank 1 also failed, rank_lost: {LOSS}"
    )
    rank_2 = (
        f"{PLANTED}; rank 2 also failed, io_error: {other}; rank 1 also failed, "
        f"rank_lost: {LOSS}"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 2),
        sorted([message, rank_2]),
    )


def tear_down_on_rank_0(step: bool) -> Callable[[Steps, RunContext, ParamsBase], None]:
    """Return a last teardown in which rank 0 raises an EIO, alone, or with `step`
    as its part of a step that every rank takes."""

    def teardown(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        me = ctx.rank.rank

        def part() -> Json:
            if me == 0:
                raise OSError(errno.EIO, "planted in teardown", "y")
            return None

        if step:
            ctx.step(part)
        else:
            part()

    return teardown


@pytest.mark.parametrize("step", [False, True], ids=["raised", "in-a-step"])
def test_a_last_teardown_failure_follows_a_later_failure_of_a_higher_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: bool
) -> None:
    """Rank 1's part of a step in the phase raises an EIO, which the ranks agree
    on, then rank 2's deferred close fails, and then rank 0's last teardown
    raises an EIO, alone or as its part of a step that every rank takes. The
    record names rank 2's close before rank 0's teardown failure, since each
    failure of the last teardown stage follows every other note, whatever its
    rank."""
    monkeypatch.setattr(Steps, "run_phase", defer_then_step(2, "close"))
    monkeypatch.setattr(Steps, "teardown", tear_down_on_rank_0(step))
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    message = (
        f"{PLANTED}; rank 2 also failed, io_error: {SHUT}; rank 0 also failed, "
        "scenario_error: [Errno 5] planted in teardown: 'y'"
    )
    assert (codes, record["error"]) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", message, 1),
    )


def fault_then_lose(faulted: threading.Event) -> Callable[..., None]:
    """Return a last teardown in which rank 2 records a close that met EIO and
    sets `faulted`, and rank 1 then leaves the run as a killed process does,
    before the meeting after teardown."""

    def teardown(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2:
            ctx.check("teardown").met(Fault("close", "EIO", "/w/f"), "teardown")
            faulted.set()
        if ctx.rank.rank == 1:
            assert faulted.wait(HANG_S), "rank 2 never recorded its close"
            drop_rank(ctx.comm)

    return teardown


def test_a_rank_names_its_own_told_failure_once_beside_what_it_found_later(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rank 1's part of a step in the phase raises an EIO, which the ranks agree
    on, and rank 2's deferred close then fails, which the phase's agreement
    carries to rank 0, whose next failure, with the close, it tells every rank.
    In the last teardown rank 2 records a close fault, and rank 1 is lost before
    the meeting after teardown. Rank 2 decides from that told failure, whose
    words already hold its failed close, so it names the close once, beside
    its later fault, and prints the record's words, as rank 0 does."""
    monkeypatch.setattr(Steps, "run_phase", defer_then_step(2, "close"))
    monkeypatch.setattr(Steps, "teardown", fault_then_lose(threading.Event()))
    codes, record = run(
        tmp_path, monkeypatch, fails={1: planted_eio}, takes=frozenset()
    )
    message = (
        f"{PLANTED}; rank 2 also failed, io_error: {SHUT}; rank 2 also failed, "
        "scenario_error: teardown faults: close EIO 1, first teardown: close of "
        f"/w/f raised EIO; 0 of 0 files checked; rank 1 also failed, rank_lost: {LOSS}"
    )
    assert (codes, record["error"], said(capsys.readouterr().err)) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 1),
        [message] * 2,
    )


def phase_fails(
    self: Steps, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
) -> None:
    """Rank 0's phase raises an EIO."""
    if ctx.rank.rank == 0:
        planted_eio()


def tear_down_then_lose(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
    """Rank 0's teardown fails, and rank 1 leaves the run at the gather of the
    teardown's agreement, its first collective after teardown, once rank 0 has
    entered it."""
    me = ctx.rank.rank
    if me in (0, 1):
        _meet(ctx, me, 0, ("barrier", "gather", "broadcast"), lose=True)
    if me == 0:
        raise OSError(errno.EIO, "planted in teardown", "y")


def test_rank_0s_first_failure_stays_its_own_past_its_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's phase raises an EIO, which fails the run, then its teardown fails
    too, and rank 1 leaves the run at the agreement after teardown. The record
    that rank 0 writes again after the loss keeps the phase's failure as rank
    0's, its first, with the failed teardown and then the loss after it."""
    monkeypatch.setattr(Steps, "run_phase", phase_fails)
    monkeypatch.setattr(Steps, "teardown", tear_down_then_lose)
    codes, record = run(tmp_path, monkeypatch)
    message = (
        f"{PLANTED}; rank 0 also failed, scenario_error: [Errno 5] planted in "
        f"teardown: 'y'; rank 1 also failed, rank_lost: {LOSS}"
    )
    assert (codes, record["error"]) == (
        {0: 4, 2: 4},
        error("scenario_error", message, 0),
    )


def test_rank_0s_failed_removal_leads_a_rank_lost_at_its_agreement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that passed tears down, and rank 0's removal of the workdir it made
    fails, and rank 1 leaves the run at the gather of the agreement on the
    removal, the collective after the two of the teardown's agreement. The
    record that rank 0 writes again after teardown keeps the failed removal,
    with the loss after it."""
    real = prism_bench.runner.remove_tree
    left: list[Path] = []

    def remove(root: str | Path) -> None:
        if thread_rank() != 0:
            real(root)
            return
        left.append(Path(root))
        raise OSError(errno.EACCES, "planted", str(root))

    monkeypatch.setattr(prism_bench.runner, "remove_tree", remove)
    monkeypatch.setattr(Steps, "teardown", lose_after(2, False))
    codes, record = run(tmp_path, monkeypatch)
    [workdir] = set(left)
    real(workdir)
    message = (
        f"cannot remove {workdir}: [Errno 13] planted: '{workdir}'; rank 1 also "
        f"failed, rank_lost: {LOSS}"
    )
    assert (codes, record["error"]) == ({0: 4, 2: 4}, error("io_error", message, 0))


COLD = JobSpec(
    job_id="0123456789ab",
    scenario=Steps.name,
    params={},
    target="unused",
    ranks=4,
    repeat_index=0,
    cache_drop=["false"],
)
"""A job of four ranks, two to a node, whose drop hook exits 1, and whose target
each run sets."""


@pytest.mark.parametrize(
    ("site", "world", "kind", "words"),
    [
        pytest.param("workdir", WORLD, "scenario_error", PLANTED, id="workdir"),
        pytest.param(
            "drop",
            COLD.ranks,
            "cache_not_cold",
            "drop hook ['false'] failed with exit=1",
            id="drop",
        ),
        pytest.param("teardown", WORLD, "scenario_error", PLANTED, id="last-teardown"),
    ],
)
def test_rank_0s_own_failure_leads_a_rank_lost_at_the_collective_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    world: int,
    kind: str,
    words: str,
) -> None:
    """Rank 0's creation of its workdir raises an EIO, or the drop hook before a
    cold phase exits 1 on the first rank of each node, rank 0 included, or rank
    0's teardown of a run that passed raises an EIO. Rank 1 then leaves the run,
    as a killed process does, at the collective after that failure: the gather
    of the agreement on the workdir, the barrier after the drop, or the gather of
    the agreement on the teardown. Rank 0 keeps its own failure from the capture
    that caught it, so the failure leads the record with the loss after it, a
    skip keeps the record `skipped`, and every survivor exits with the record's
    code. The collective is the one after the failure in a run with the same
    plant and no loss, which ends with the failure alone."""
    counts: list[Collectives] = []

    def noted() -> None:
        if thread_rank() == 0:
            counts[-1].note_finding(0)

    job = None
    if site == "workdir":
        made = prism_bench.runner._make_workdir

        def make(workdir: Path) -> bool:
            noted()
            if thread_rank() == 0:
                planted_eio()
            return made(workdir)

        monkeypatch.setattr(prism_bench.runner, "_make_workdir", make)
    elif site == "drop":

        def drop(argv: Sequence[str]) -> None:
            noted()
            run_drop_hook(argv)

        monkeypatch.setattr(prism_bench.runner, "run_drop_hook", drop)
        cold = [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.COLD, 1)]
        monkeypatch.setattr(Steps, "phases", lambda self, params: cold)
        job = COLD
    else:

        def teardown(self: Steps, ctx: RunContext, params: ParamsBase) -> None:
            noted()
            if ctx.rank.rank == 0:
                planted_eio()

        monkeypatch.setattr(Steps, "teardown", teardown)
    got = []
    drop_at = None
    for name, victim in (("clean", None), ("lost", 1)):
        root = tmp_path / name
        root.mkdir()
        counts.append(Collectives(victim, drop_at))
        counts[-1].install(monkeypatch)
        spec = None if job is None else job.model_copy(update={"target": str(root)})
        ended, record = run(root, monkeypatch, spec)
        got.append((ended, record["status"], record["error"]))
        drop_at = counts[-1].start(1)
    code, status = (3, "skipped") if kind == "cache_not_cold" else (4, "failed")
    lost = f"{words}; rank 1 also failed, rank_lost: {LOSS}"
    assert got == [
        (dict.fromkeys(range(world), code), status, error(kind, words, 0)),
        (
            {0: code, **dict.fromkeys(range(2, world), code)},
            status,
            error(kind, lost, 0),
        ),
    ]


OUT_OF_STEP = re.compile(
    r"rank 0 expected frame gather (\d+) and rank 1 sent arrive (\d+): the ranks "
    r"called collectives in different orders"
)
"""The words of the collective mismatch that rank 1's stray barrier causes, which
rank 0 meets at a gather, with the sequence numbers of both frames."""


@pytest.mark.parametrize(
    ("finds", "stray_at", "led", "codes"),
    [
        pytest.param(0, 0, 0, {0: 4, 1: 4, 2: 4}, id="rank0-gather"),
        pytest.param(0, 1, 0, {0: 4, 1: 4, 2: 4}, id="rank0-agreed"),
        pytest.param(0, 2, 0, {0: 4, 1: 4, 2: 4}, id="rank0-results"),
        pytest.param(2, 0, 2, {0: 4, 1: 4, 2: 4}, id="rank2-gather"),
        pytest.param(2, 1, 2, {0: 4, 1: 4, 2: 4}, id="rank2-agreed"),
        pytest.param(2, 2, 2, {0: 4, 1: 4, 2: 4}, id="rank2-results"),
        pytest.param(None, 0, None, {0: 70, 1: 70, 2: 70}, id="none-gather"),
        pytest.param(None, 1, None, {0: 70, 1: 70, 2: 70}, id="none-agreed"),
        pytest.param(None, 2, None, {0: 70, 1: 70, 2: 70}, id="none-results"),
    ],
)
def test_a_finding_leads_a_collective_mismatch_at_each_collective_of_a_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    finds: int | None,
    stray_at: int,
    led: int | None,
    codes: dict[int, int],
) -> None:
    """Rank `finds`, when set, records wrong data before the step, and rank 1 calls
    a barrier that no other rank calls at the step's gather, at the broadcast of
    its agreement, or at the broadcast of the results, a bug that puts the ranks
    out of step. The finding leads the record as `verify_mismatch`, with the
    mismatch after it, at each of them, rank 2's at the gather through
    `Comm.finish` at the end of the run, since no agreement carried it to rank 0.
    With no finding the mismatch alone is the record's error, `internal`, never
    `verify_mismatch`. Rank 0's answer in `Comm.finish` carries the record's
    error, so every rank exits 4 when a finding leads and 70 otherwise."""
    got, record = run(tmp_path, monkeypatch, finds=finds, stray_at=stray_at)
    seq = OUT_OF_STEP.search(record["error"]["message"])
    assert seq is not None, record["error"]
    mismatch = (
        f"rank 0 expected frame gather {seq[1]} and rank 1 sent arrive {seq[2]}: "
        "the ranks called collectives in different orders"
    )
    if led is None:
        want = error("internal", mismatch, None)
    else:
        lead = f"rank {led} read bad bytes; also failed, internal: {mismatch}"
        want = error("verify_mismatch", lead, led)
    assert (got, record["error"]) == (codes, want)


def test_step_keeps_a_skips_kind_and_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run(tmp_path, monkeypatch, fails={1: no_reflink})
    words = "no reflink on this target"
    seen = ("raised", "missing_dependency", words, 1, "reflink")
    assert (codes, record["status"], record["error"], Steps.got) == (
        {0: 3, 1: 3, 2: 3},
        "skipped",
        {**error("missing_dependency", words, 1), "capability": "reflink"},
        {0: seen, 1: seen, 2: seen},
    )


def test_step_fails_a_result_json_cannot_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's result is a set, which fails rank 1's part of the step before any
    rank sends it, so no rank dies in the gather."""
    codes, record = run(tmp_path, monkeypatch, fails={1: set})
    words = (
        "a result of step that JSON cannot encode: Object of type set is not "
        "JSON serializable"
    )
    seen = ("raised", "internal", words, 1, None)
    assert (codes, record["error"], Steps.got) == (
        {0: 70, 1: 70, 2: 70},
        error("internal", words, 1),
        {0: seen, 1: seen, 2: seen},
    )


def test_step_raises_rank_0s_combine_failure_on_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run(tmp_path, monkeypatch, combine=staticmethod(no_quorum))
    seen = ("raised", "scenario_error", "no quorum", 0, None)
    assert (codes, record["error"], Steps.got) == (
        {0: 4, 1: 4, 2: 4},
        error("scenario_error", "no quorum", 0),
        {0: seen, 1: seen, 2: seen},
    )


@pytest.mark.parametrize("listed", [False, True], ids=["one-target", "target-list"])
def test_a_scenario_that_runs_per_rank_takes_no_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listed: bool
) -> None:
    """A target list runs a scenario of `PER_RANK_SCENARIOS` on each target's group
    of ranks, whose rank 0 is not the job's, and `node_sweep` or a neighbor runs
    its phases on only some ranks, so a step there could not meet every rank of
    the job. It raises `internal` in such a scenario before it meets any rank, in
    a job of one target too. Only job rank 2 takes it here, so only rank 2 fails,
    and the record names job rank 2, which under the target list is the rank 0 of
    the second target's group."""
    monkeypatch.setattr(prism_bench.runner, "PER_RANK_SCENARIOS", {Steps.name})
    job = None
    if listed:
        targets = [tmp_path / "a", tmp_path / "b"]
        for target in targets:
            target.mkdir()
        job = JobSpec(
            job_id="0123456789ab",
            scenario=Steps.name,
            params={},
            target=[str(t) for t in targets],
            ranks=4,
            repeat_index=0,
        )
    codes, record = run(tmp_path, monkeypatch, job, takes=frozenset({2}))
    words = (
        "step in a scenario of PER_RANK_SCENARIOS, which a target list, a neighbor, "
        "or node_sweep runs on only some of the job's ranks"
    )
    assert (codes, record["error"], Steps.got) == (
        dict.fromkeys(range(4 if listed else WORLD), 70),
        error("internal", words, 2),
        {2: ("raised", "internal", words, None, None)},
    )


def one_rank(root: Path) -> RunContext:
    """Return the context of a run of one rank under `root`."""
    return RunContext(
        RankContext.resolve({}), LocalComm(), FakeClock(), lambda ns: None, root, "r1"
    )


def test_a_mismatch_a_step_raises_counts_once(tmp_path: Path) -> None:
    """The step keeps the `verify_mismatch` that its `fn` raised in the store once,
    and the failure it raises for it, which the runner's capture then catches,
    adds nothing, since the agreement already carried it."""
    ctx = one_rank(tmp_path)
    ctx.store._stage = "setup"

    def bad() -> Json:
        raise VerifyMismatch("f0 differs from its payload")

    with pytest.raises(PrismError) as raised:
        ctx.step(bad)
    ctx.store._keep_raised(raised.value, 0)
    err = raised.value
    assert ((err.kind.value, err.message, err.rank), findings(ctx.store)) == (
        ("verify_mismatch", "f0 differs from its payload", 0),
        ({Finding(None, "setup", "wrong", None, ""): Kept(1, err.message)}, {}),
    )


def test_verify_has_no_step(tmp_path: Path) -> None:
    """A step is a collective, so `VerifyContext` has none: the type check holds
    the ignore below, which fails it as unused once the view gains one."""
    seen: VerifyContext = one_rank(tmp_path)
    _ = seen.step  # type: ignore[attr-defined]
