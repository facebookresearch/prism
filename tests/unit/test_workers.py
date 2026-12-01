# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`Workers` forking real processes: what a worker's body returns reaches the rank
beside its spans, a worker closes its deferred fds before its report, and every
frame a worker writes carries its findings to the rank's store. `wait_due` sleeps
to a herd's due time. `Workers.verify` asks a window of workers at a time to verify
after their last phase."""

from __future__ import annotations

import ctypes
import errno
import inspect
import json
import os
import re
import resource
import select
import selectors
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from array import array
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager, nullcontext, suppress
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal, cast

import pytest
from support.custody import findings, witnessed
from support.fakes import TickingClock, as_is
from support.forked import in_fork
from support.planted import run_ranks
from support.profiles import small_tree_doc
from support.ranks import (
    HANG_S,
    Notes,
    drop_rank,
    reaped,
    run_process_ranks,
    run_thread_ranks,
)
from support.verdicts import judge_attempts, untimed

from prism_bench import runner
from prism_bench.clock import MonotonicClock
from prism_bench.dist.comm import LocalComm, RankLost, encode_frame
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    ScenarioError,
    Terminated,
    VerifyMismatch,
    error_words,
)
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord, WorkloadInfo
from prism_bench.runner import drain_deferred, run_job
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios import workers as worker_module
from prism_bench.scenarios.base import (
    Json,
    ParamsBase,
    PhaseSpec,
    RunContext,
    Scenario,
    VerifyContext,
)
from prism_bench.scenarios.swarm_sqlite import SqliteParams, SqliteScenario
from prism_bench.scenarios.workers import (
    WORKER_FD,
    Workers,
    ack,
    read_exact,
    wait_due,
    write_all,
)
from prism_bench.storage.cache import CachePolicy
from prism_bench.storage.faults import Fault
from prism_bench.toolchain import NodeTools
from prism_bench.verdict import Finding, Kept

PHASE = PhaseSpec("steady", SpanKind.MEASURED, CachePolicy.AS_IS, 3)
APPEND_LOCK_BULLET = (
    "CHANGELOG.md",
    "- `coord.append` and `coord.lock` gain `procs_per_rank`",
)


@pytest.mark.parametrize(
    ("name", "params", "expected", "sources"),
    [
        pytest.param(
            "agent.session",
            {
                "num_files": 1,
                "total_bytes": 1,
                "iterations": 1,
                "search_files": 0,
                "edit_files": 0,
                "agents_per_rank": 2,
            },
            [(0, 0, 2)],
            ("Params",),
            id="agent.session",
        ),
        pytest.param(
            "agent.tools",
            {
                "tree_profile": "small",
                "think_scale": 0,
                "iterations": 1,
                "agents_per_rank": 2,
            },
            [(0, 0, 2)],
            ("Params", Path("src/prism_bench/scenarios/docs/agent.tools.md")),
            id="agent.tools",
        ),
        pytest.param(
            "swarm.eventlog",
            {
                "duration_s": None,
                "records_per_writer": 1,
                "consumers": 0,
                "writers_per_rank": 2,
            },
            [(0, 0, 2)],
            (
                "Params",
                Path("src/prism_bench/scenarios/docs/swarm.eventlog.md"),
                "docstring",
            ),
            id="swarm.eventlog",
        ),
        pytest.param(
            "swarm.sqlite",
            {"sessions_per_rank": 2, "txns_per_rank": 1},
            [(0, 0, 2)],
            (
                "Params",
                Path("src/prism_bench/scenarios/docs/swarm.sqlite.md"),
                Path("docs/benchmarks/figure/swarm.sqlite/explain.json"),
                ("CHANGELOG.md", "- `swarm.sqlite` gains `sessions_per_rank`"),
            ),
            id="swarm.sqlite",
        ),
        pytest.param(
            "swarm.sqlite",
            {"txns_per_rank": 1},
            [(0, 0, 0)],
            (),
            id="swarm.sqlite-inline",
        ),
        pytest.param(
            "coord.append",
            {"procs_per_rank": 2, "records_per_rank": 2},
            [(0, 0, 2)],
            (APPEND_LOCK_BULLET,),
            id="coord.append",
        ),
        pytest.param(
            "coord.lock",
            {"procs_per_rank": 2, "ops_per_rank": 2},
            [(0, 0, 2)],
            (APPEND_LOCK_BULLET,),
            id="coord.lock",
        ),
        pytest.param(
            "coord.visibility",
            {
                "rounds": 1,
                "pairing": "same_node",
                "pollers_per_rank": 2,
            },
            [(0, 0, 0), (1, 0, 2)],
            (
                "Params",
                Path("src/prism_bench/scenarios/docs/coord.visibility.md"),
                ("CHANGELOG.md", "- `coord.visibility` gains `pollers_per_rank`"),
            ),
            marks=pytest.mark.integration,
            id="coord.visibility",
        ),
    ],
)
def test_scenario_workers_fork_during_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    forked: list[int],
    tree_dir: Path,
    name: str,
    params: dict[str, object],
    expected: list[tuple[int, int, int]],
    sources: tuple[Literal["Params", "docstring"] | Path | tuple[str, str], ...],
) -> None:
    """Each rank forks its workers inside setup, and a rank of one worker forks none."""
    if params.get("tree_profile") == "small":
        (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    cls = load_scenario(name)
    setup = cls.setup
    log = Notes(tmp_path / "fork-counts")

    def observed_setup(
        self: Scenario[Any], ctx: RunContext, params: ParamsBase
    ) -> None:
        before = len(forked)
        setup(self, ctx, params)
        log.add((ctx.rank.rank, before, len(forked)))

    monkeypatch.setattr(cls, "setup", observed_setup)
    world = len(expected)
    ranks = run_process_ranks if world > 1 else run_thread_ranks
    _, record = run_ranks(name, tmp_path, params, world, monkeypatch, ranks=ranks)
    assert record["error"] is None
    assert sorted(tuple(row) for row in log.read()) == expected

    root = Path(__file__).resolve().parents[2]
    texts: dict[str, str] = {}
    for source in sources:
        if source == "Params":
            texts[cls.Params.__name__] = inspect.getsource(cls.Params)
        elif source == "docstring":
            texts[cls.__name__] = cls.__doc__ or ""
        elif isinstance(source, Path):
            texts[str(source)] = (root / source).read_text()
        else:
            path, opening = source
            texts[path] = next(
                line
                for line in (root / path).read_text().splitlines()
                if line.startswith(opening)
            )
    assert {
        where: ("during setup" in words, "after setup" in words)
        for where, words in texts.items()
    } == dict.fromkeys(texts, (True, False))


def plant_end(monkeypatch: pytest.MonkeyPatch, phase: str, how: str) -> None:
    """Fail the first END send or second report read of phase. 'ok' leaves both alone."""
    if how == "ok":
        return
    real_end = Workers._end
    real_next = worker_module._ReportWait.next_frame
    real_send = socket.socket.sendall
    active = False
    reads = 0

    def end(workers: Workers, ctx: RunContext, name: str) -> None:
        nonlocal active, reads
        active, reads = name == phase, 0
        try:
            real_end(workers, ctx, name)
        finally:
            active = False

    def take(
        wait: worker_module._ReportWait,
        ctx: RunContext,
        read: Callable[[float], tuple[dict[str, Any], array[int]] | None],
    ) -> dict[str, Any] | None:
        nonlocal reads
        if active and how == "read":
            reads += 1
            if reads == 2:
                raise OSError(errno.EIO, "planted second END report read failure")
        return real_next(wait, ctx, read)

    def sendall(sock: socket.socket, data: bytes, *args: Any) -> None:
        if active and how == "send" and data == worker_module.END:
            raise OSError(errno.ENOBUFS, "planted first END send failure")
        real_send(sock, data, *args)

    monkeypatch.setattr(Workers, "_end", end)
    monkeypatch.setattr(worker_module._ReportWait, "next_frame", take)
    monkeypatch.setattr(socket.socket, "sendall", sendall)


def context(tmp_path: Path) -> RunContext:
    rank = RankContext.resolve({})
    return RunContext(rank, LocalComm(), MonotonicClock(), time.sleep, tmp_path, "r1")


def run(
    ctx: RunContext, workers: Workers, body: Any, report: Any = dict
) -> tuple[list[dict[str, Any]], int]:
    """Start `workers` on `body` and `report`, run `PHASE` and its deferred end,
    stop them, and return the frames and the ops merged into the rank's phase."""
    k_of: list[int] = []
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), report)
    clock = ctx.clock
    rec = Recorder(
        clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=clock.now_ns()
    )
    try:
        frames = workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            call()
    finally:
        workers.stop(ctx)
    return frames, rec.finish(clock.now_ns()).ops


def test_frames_carry_what_each_body_returned(tmp_path: Path) -> None:
    """Worker k times k + 1 ops and returns its index, and the rank gets each
    frame in worker order beside the three merged ops."""

    def body(k: int, rec: Recorder) -> dict[str, int]:
        for _ in range(k + 1):
            with rec.op(0):
                pass
        return {"worker": k}

    frames, ops = run(context(tmp_path), Workers(2, str), body)

    seen = [(f["phase"]["ops"], f["extra"]) for f in frames]
    assert (seen, ops) == ([(1, {"worker": 0}), (2, {"worker": 1})], 3)


def test_deferred_fds_close_before_the_report(tmp_path: Path) -> None:
    """A worker closes the fd its body passed to `ctx.defer_close` after the rank
    ends the phase and before it reports."""
    ctx = context(tmp_path)
    fds: list[int] = []

    def body(k: int, rec: Recorder) -> None:
        fds.append(os.open(tmp_path, os.O_RDONLY))
        ctx.defer_close(fds[0])

    def report() -> dict[str, bool]:
        try:
            os.fstat(fds[0])
        except OSError:
            return {"open": False}
        return {"open": True}

    workers = Workers(1, str)
    run(ctx, workers, body, report)

    assert workers.reports == [{"open": False}]


@pytest.mark.parametrize(
    ("mode", "close_errno", "bad_listing", "expected", "expected_faults"),
    [
        pytest.param(
            os.O_WRONLY,
            errno.EIO,
            False,
            None,
            {
                Finding(None, "steady", "fault", None, "close EIO"): Kept(
                    1, "0: close of <file> raised EIO"
                )
            },
            id="write-close-eio",
        ),
        pytest.param(os.O_WRONLY, None, False, None, {}, id="write-healthy"),
        pytest.param(os.O_RDONLY, errno.EIO, False, None, {}, id="read-only"),
        pytest.param(None, errno.EIO, False, None, {}, id="pipe"),
        pytest.param(
            os.O_WRONLY,
            None,
            True,
            ("scenario_error", "0: [Errno 5] planted fd listing"),
            {},
            id="listing-eio",
        ),
        pytest.param(
            os.O_WRONLY,
            errno.EMFILE,
            False,
            (
                "scenario_error",
                (
                    "0: close of <file> raised EMFILE: the client ran out of file "
                    "descriptors, a client limit and not a storage error; raise "
                    "RLIMIT_NOFILE or fs.file-max"
                ),
            ),
            {},
            id="close-emfile",
        ),
    ],
)
def test_worker_closes_writable_files_after_its_last_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: int | None,
    close_errno: int | None,
    bad_listing: bool,
    expected: tuple[str, str] | None,
    expected_faults: dict[Finding, Kept],
) -> None:
    """The end keeps the last report beside any close fault or fd listing error.

    The write-healthy, read-only, and pipe cases are counterparts, which also pass at
    a tree that closes nothing.
    """
    path = (tmp_path / "left-open").resolve()
    path.touch()
    close = os.close
    listdir = os.listdir
    left_fd = -1

    def body(k: int, rec: Recorder) -> None:
        nonlocal left_fd
        if mode is None:
            _, left_fd = os.pipe()
        else:
            left_fd = os.open(path, mode)

    def close_file(fd: int) -> None:
        close(fd)
        if fd == left_fd and close_errno is not None:
            raise OSError(close_errno, os.strerror(close_errno))

    def list_files(path: str) -> list[str]:
        if left_fd >= 0 and path == "/proc/self/fd":
            raise OSError(errno.EIO, "planted fd listing")
        return listdir(path)

    def report() -> dict[str, int]:
        return {"size": os.fstat(left_fd).st_size}

    if close_errno is not None:
        monkeypatch.setattr(os, "close", close_file)
    if bad_listing:
        monkeypatch.setattr(os, "listdir", list_files)
    workers = Workers(1, str)
    ctx = context(tmp_path)
    if expected is not None:
        with pytest.raises(PrismError) as raised:
            run(ctx, workers, body, report)
        assert (raised.value.kind.value, raised.value.message) == (
            expected[0],
            expected[1].replace("<file>", str(path)),
        )
    else:
        assert run(ctx, workers, body, report)[1] == 0
    assert workers.reports == [{"size": 0}]
    own, _ = findings(ctx.store)
    assert {f: kept for f, kept in own.items() if f.kind == "fault"} == {
        f: Kept(kept.n, kept.first.replace("<file>", str(path)))
        for f, kept in expected_faults.items()
    }


@pytest.mark.parametrize(
    "how",
    [
        "body-fails",
        "report-raises",
        "report-raises-and-listing-fails",
        "deferred-and-final-close",
        "deferred-close-with-verify",
    ],
)
def test_worker_closes_writable_files_after_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A worker counts a final close fault in its store beside the failed
    phase's errors.

    A failed deferred close keeps the worker for its verify, so it checks no final
    closes before that end frame.

    The report-raises-and-listing-fails and deferred-close-with-verify cases are
    counterparts, which also pass at a tree that closes no file before an end
    frame.
    """
    left = (tmp_path / "left").resolve()
    deferred = (tmp_path / "deferred").resolve()
    close, listdir = os.close, os.listdir
    planted: set[int] = set()
    ctx = context(tmp_path)

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        planted.add(os.open(left, os.O_WRONLY | os.O_CREAT, 0o600))
        if how == "body-fails":
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted body failure")
        if how in ("deferred-and-final-close", "deferred-close-with-verify"):
            fd = os.open(deferred, os.O_WRONLY | os.O_CREAT, 0o600)
            planted.add(fd)
            ctx.defer_close(fd)

    def report() -> dict[str, Any]:
        if how.startswith("report-raises"):
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted report failure")
        return {}

    def close_file(fd: int) -> None:
        close(fd)
        if fd in planted:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def list_files(path: str) -> list[str]:
        if planted and path == "/proc/self/fd":
            raise OSError(errno.EIO, "planted fd listing")
        return listdir(path)

    monkeypatch.setattr(os, "close", close_file)
    if how == "report-raises-and-listing-fails":
        monkeypatch.setattr(os, "listdir", list_files)
    workers = Workers(1, str)
    verify: Callable[[], dict[str, Any]] | None = (
        dict
        if how in ("body-fails", "report-raises", "deferred-close-with-verify")
        else None
    )
    workers.start(ctx, [PHASE], lambda k: None, body, report, verify)
    rec = Recorder(
        ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=ctx.clock.now_ns()
    )
    errors: list[tuple[str, str]] = []
    try:
        try:
            workers.run_phase(ctx, PHASE, rec)
        except PrismError as err:
            errors.append((err.kind.value, err.message))
        for call in ctx.deferred_calls:
            try:
                call()
            except PrismError as err:
                errors.append((err.kind.value, err.message))
    finally:
        workers.stop(ctx)
    own, _ = findings(ctx.store)
    faults = {f: kept for f, kept in own.items() if f.kind == "fault"}
    left_fault = {
        Finding(None, "steady", "fault", None, "close EIO"): Kept(
            1, f"0: close of {left} raised EIO"
        )
    }
    deferred_error = [("io_error", f"0: close of {deferred} raised EIO")]
    assert (errors, faults) == {
        "body-fails": ([("scenario_error", "0: planted body failure")], left_fault),
        "report-raises": (
            [("scenario_error", "0: planted report failure")],
            left_fault,
        ),
        "report-raises-and-listing-fails": (
            [("scenario_error", "0: planted report failure")],
            {},
        ),
        "deferred-and-final-close": (deferred_error, left_fault),
        "deferred-close-with-verify": (deferred_error, {}),
    }[how]


@pytest.mark.parametrize("when", ["before-release", "before-verify"])
def test_worker_stopped_before_its_last_frame_closes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """The rank shuts down the socket before release or verify. The worker exits
    on its own, so a kill cannot hide a checked close."""
    left = tmp_path / "left"
    closed = tmp_path / "closed"

    def init(k: int) -> None:
        os.open(left, os.O_WRONLY | os.O_CREAT, 0o600)

    def close_file(fd: int, path: str) -> None:
        with closed.open("a") as log:
            log.write(f"{path}\n")
        os.close(fd)

    monkeypatch.setattr(worker_module, "close_fault", close_file, raising=False)
    ctx = context(tmp_path)
    workers = Workers(1, str)
    workers.start(ctx, [PHASE], init, lambda p, r: None, dict, dict)
    try:
        if when == "before-verify":
            rec = Recorder(
                ctx.clock,
                rank=0,
                name=PHASE.name,
                kind=PHASE.kind,
                t0_ns=ctx.clock.now_ns(),
            )
            workers.run_phase(ctx, PHASE, rec)
            for call in ctx.deferred_calls:
                call()
        pid = workers.pids[0]
        workers._socks[0].shutdown(socket.SHUT_RDWR)
        deadline = time.monotonic() + 10
        while (
            exited := os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        ) is None:
            if time.monotonic() >= deadline:
                pytest.fail(f"worker {pid} did not exit within 10 s of socket shutdown")
            time.sleep(0.01)
    finally:
        workers.stop(ctx)
    assert (exited.si_code, exited.si_status) == (os.CLD_EXITED, 0)
    assert not closed.exists()


@pytest.mark.parametrize(
    ("how", "message", "expected"),
    [
        (
            "ok",
            None,
            [{"worker": 0, "phase": "steady"}, {"worker": 1, "phase": "steady"}],
        ),
        ("send", "[Errno 105] planted first END send failure", None),
        ("read", "[Errno 5] planted second END report read failure", None),
    ],
    ids=["healthy", "send", "read"],
)
def test_reports_are_current_and_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    message: str | None,
    expected: list[dict[str, Any]] | None,
) -> None:
    """Release invalidates the old reports. A failed END cannot publish a prefix."""
    ctx = context(tmp_path)
    startup = PhaseSpec("startup", SpanKind.MEASURED, CachePolicy.AS_IS, 1)
    workers = Workers(2, str)
    index: list[int] = []
    current = ""

    def body(spec: PhaseSpec, rec: Recorder) -> None:
        nonlocal current
        current = spec.name

    def report() -> dict[str, Any]:
        return {"worker": index[0], "phase": current}

    def measure(spec: PhaseSpec) -> Recorder:
        return Recorder(ctx.clock, rank=0, name=spec.name, kind=spec.kind, t0_ns=0)

    plant_end(monkeypatch, "steady", how)
    workers.start(ctx, [startup, PHASE], index.append, body, report)
    try:
        workers.run_phase(ctx, startup, measure(startup))
        drain_deferred(ctx)
        assert workers.complete_reports() == [
            {"worker": 0, "phase": "startup"},
            {"worker": 1, "phase": "startup"},
        ]
        workers.run_phase(ctx, PHASE, measure(PHASE))
        pending = workers.complete_reports()
        if message is None:
            drain_deferred(ctx)
        else:
            with pytest.raises(OSError) as raised:
                drain_deferred(ctx)
            assert str(raised.value) == message
        assert workers.complete_reports() == expected
        assert pending is None
    finally:
        workers.stop(ctx)


def die() -> None:
    """Kill this worker process, as SIGKILL would on a node out of memory."""
    os.kill(os.getpid(), signal.SIGKILL)


def test_a_worker_that_died_is_a_lost_rank(tmp_path: Path) -> None:
    """A worker that dies in a phase fails it as a lost rank does, with kind
    `rank_lost` and exit 4, since the findings it recorded after its last frame
    are lost with it."""

    def body(k: int, rec: Recorder) -> None:
        if k == 1:
            die()

    with pytest.raises(PrismError) as raised:
        run(context(tmp_path), Workers(2, lambda k: f"worker {k}"), body)

    error = raised.value
    pattern = r"worker 1 \(pid \d+\) died with signal 9 in phase steady"
    assert (error.kind, error.kind.exit_code) == (ErrorKind.RANK_LOST, 4)
    assert re.fullmatch(pattern, error.message), error.message


def test_a_dead_worker_counts_an_unsent_finding(tmp_path: Path) -> None:
    """A worker that dies in a phase, behind another worker's failure that leads
    the words, leaves in the rank's store one `unsent` finding of no property in
    the words of its death, which reaches rank 0 as the store does."""
    ctx = context(tmp_path)
    ctx.store._stage = PHASE.name

    def body(k: int, rec: Recorder) -> None:
        if k == 1:
            die()
        raise IoError(f"planted in worker {k}")

    with pytest.raises(PrismError) as raised:
        run(ctx, Workers(2, lambda k: f"worker {k}"), body)

    own, named = findings(ctx.store)
    lead, _, death = error_words(raised.value).partition("; also failed, rank_lost: ")
    assert (raised.value.kind, lead, named) == (
        ErrorKind.IO_ERROR,
        "worker 0: planted in worker 0",
        {},
    )
    assert list(own.items()) == [
        (Finding(None, "steady", "unsent", None, ""), Kept(1, death))
    ]


@pytest.mark.parametrize(
    ("dead", "kind", "words"),
    [
        pytest.param(
            0,
            ErrorKind.RANK_LOST,
            r"worker 0 \(pid \d+\) died with signal 9 in phase steady; also failed, "
            r"io_error: worker 1: planted in worker 1",
            id="0",
        ),
        pytest.param(
            1,
            ErrorKind.IO_ERROR,
            r"worker 0: planted in worker 0; also failed, rank_lost: worker 1 "
            r"\(pid \d+\) died with signal 9 in phase steady",
            id="1",
        ),
    ],
)
def test_phase_failures_lead_by_worker_index(
    tmp_path: Path, dead: int, kind: ErrorKind, words: str
) -> None:
    """A worker that dies in a phase is a failure as another worker's `io_error`
    is, so the lower worker index leads and the other follows, as the lower rank
    leads between ranks."""

    def body(k: int, rec: Recorder) -> None:
        if k == dead:
            die()
        raise IoError(f"planted in worker {k}")

    with pytest.raises(PrismError) as raised:
        run(context(tmp_path), Workers(2, lambda k: f"worker {k}"), body)

    assert raised.value.kind is kind
    assert re.fullmatch(words, error_words(raised.value)), error_words(raised.value)


@pytest.mark.parametrize("dead", [0, 1])
def test_a_dead_worker_leads_a_skip(tmp_path: Path, dead: int) -> None:
    """A worker that dies in a phase leads another worker's skip, in either worker
    order, so the phase fails with kind `rank_lost` and exit 4 and the skip
    follows."""

    def body(k: int, rec: Recorder) -> None:
        if k == dead:
            die()
        raise RequirementMissing(f"planted skip in worker {k}")

    with pytest.raises(PrismError) as raised:
        run(context(tmp_path), Workers(2, lambda k: f"worker {k}"), body)

    error = raised.value
    pattern = (
        rf"worker {dead} \(pid \d+\) died with signal 9 in phase steady; also "
        f"failed, missing_dependency: worker {1 - dead}: planted skip in worker "
        f"{1 - dead}"
    )
    assert (error.kind, error.kind.exit_code) == (ErrorKind.RANK_LOST, 4)
    assert re.fullmatch(pattern, error_words(error)), error_words(error)


def test_a_workers_wrong_data_notes_come_first(tmp_path: Path) -> None:
    """Of five workers that fail a phase, worker 1's mismatch leads, worker 2's
    mismatch is the first note, and the others follow in worker order, three
    notes at most and then a count of the rest, as notes follow between ranks."""

    def body(k: int, rec: Recorder) -> None:
        if k in (1, 2):
            raise VerifyMismatch(f"planted mismatch in worker {k}")
        raise IoError(f"planted in worker {k}")

    with pytest.raises(PrismError) as raised:
        run(context(tmp_path), Workers(5, lambda k: f"worker {k}"), body)

    words = (
        "worker 1: planted mismatch in worker 1; also failed, verify_mismatch: "
        "worker 2: planted mismatch in worker 2; also failed, io_error: worker 0: "
        "planted in worker 0; also failed, io_error: worker 3: planted in worker "
        "3; 1 more failed otherwise"
    )
    assert (raised.value.kind, error_words(raised.value)) == (
        ErrorKind.VERIFY_MISMATCH,
        words,
    )


@pytest.mark.parametrize("dead", [False, True])
def test_phase_mismatch_outranks_earlier_failures(tmp_path: Path, dead: bool) -> None:
    """Worker 1's `verify_mismatch` fails the phase ahead of worker 0's earlier
    `io_error`, or its death, which follows in its notes."""

    def body(k: int, rec: Recorder) -> None:
        if k == 1:
            raise VerifyMismatch("planted mismatch")
        if dead:
            die()
        raise IoError("planted in worker 0")

    with pytest.raises(PrismError) as raised:
        run(context(tmp_path), Workers(2, lambda k: f"worker {k}"), body)

    error = raised.value
    also = (
        r"rank_lost: worker 0 \(pid \d+\) died with signal 9 in phase steady"
        if dead
        else "io_error: worker 0: planted in worker 0"
    )
    assert error.kind is ErrorKind.VERIFY_MISMATCH
    pattern = f"worker 1: planted mismatch; also failed, {also}"
    assert re.fullmatch(pattern, error_words(error)), error_words(error)


def test_a_witness_that_arrived_outlives_a_later_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker 0 witnesses a defect in its phase, and while the rank waits for
    worker 1's frame the hub check finds a rank lost. The rank keeps the defect
    that worker 0's frame carried, for the runner to judge beside the loss."""
    ctx = context(tmp_path)

    def body(k: int, rec: Recorder) -> None:
        if k == 0:
            ctx.witness("planted defect")

    def lost() -> None:
        raise RankLost(1)

    workers = Workers(2, str)
    k_of: list[int] = []
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), dict)
    real = worker_module._readable
    first = workers._socks[0]
    monkeypatch.setattr(
        worker_module,
        "_readable",
        lambda sock, timeout_s: sock is first and real(sock, timeout_s),
    )
    monkeypatch.setattr(ctx.comm, "check_alive", lost)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        with pytest.raises(RankLost):
            workers.run_phase(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    assert witnessed(ctx.store) == {(None, True): (1, "planted defect")}


def bad_read(stage: str, k: int) -> list[tuple[Finding, Kept]]:
    """Return what one read of worker k judged wrong in `stage` adds to a store:
    the judged read, the read of the stage, and the wrong data in its words."""
    return [
        (Finding(None, stage, "judged", None, ""), Kept(1, "")),
        (Finding(None, stage, "read", None, "", "files"), Kept(1, "")),
        (
            Finding(None, stage, "wrong", None, ""),
            Kept(1, f"worker {k} read bad bytes"),
        ),
    ]


def held(*reads: list[tuple[Finding, Kept]]) -> tuple[Any, Any]:
    """Return `findings` of a store that holds `reads`, each count summed and the
    first wrong words kept."""
    own: dict[Finding, Kept] = {}
    for read in reads:
        for key, kept in read:
            n, first = own.get(key, Kept(0, kept.first))
            own[key] = Kept(n + kept.n, first)
    return own, {}


def read_bad(ctx: RunContext, stage: str, k: int) -> None:
    """Judge one read of worker k in `stage` as wrong data."""
    ctx.check(stage).read(b"x", lambda got: f"worker {k} read bad bytes")


def test_an_ack_frame_carries_the_workers_findings(tmp_path: Path) -> None:
    """Each worker records a finding before it answers its rank's message in a
    phase, and the rank holds both findings once `exchange` returns, before any
    phase frame."""
    ctx = context(tmp_path)

    def body(k: int, rec: Recorder) -> None:
        read_exact(WORKER_FD, 1)
        read_bad(ctx, PHASE.name, k)
        write_all(WORKER_FD, ack(ctx))
        read_exact(WORKER_FD, 1)

    workers = Workers(2, str)
    k_of: list[int] = []
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.begin(rec)
        workers.exchange(ctx, PHASE, b"x")
        got = findings(ctx.store)
    finally:
        workers.stop(ctx)

    assert got == held(bad_read(PHASE.name, 0), bad_read(PHASE.name, 1))


def test_the_end_frame_carries_the_workers_findings(tmp_path: Path) -> None:
    """A finding that worker 1's `report` records after its phase frame reaches the
    rank with the frame that ends the phase."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def report() -> dict[str, Any]:
        if k_of[0] == 1:
            read_bad(ctx, PHASE.name, 1)
        return {}

    workers = Workers(2, str)
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        end()
    finally:
        workers.stop(ctx)

    assert findings(ctx.store) == held(bad_read(PHASE.name, 1))


def test_a_verify_answer_carries_the_workers_findings(tmp_path: Path) -> None:
    """A defect that worker 1's `verify` keeps with `ctx.witness` reaches the rank
    with its answer, under the stage `verify`."""
    ctx = context(tmp_path)

    def verify(k: int) -> dict[str, Any]:
        if k == 1:
            ctx.witness("worker 1 read bad bytes")
        return {}

    verify_all(ctx, 2, 2, verify)

    wrong = Finding(None, "verify", "wrong", None, "")
    assert findings(ctx.store) == ({wrong: Kept(1, "worker 1 read bad bytes")}, {})


def test_a_failed_init_keeps_the_findings_it_recorded(tmp_path: Path) -> None:
    """Worker 1's `init` judges a read wrong and then raises: `start` raises its
    error once the rank holds the finding, which the frame of the failed `init`
    carries."""
    ctx = context(tmp_path)

    def init(k: int) -> None:
        if k == 1:
            read_bad(ctx, "setup", 1)
            raise IoError("planted in worker 1")

    workers = Workers(2, lambda k: f"worker {k}")
    try:
        with pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.IO_ERROR,
        "worker 1: planted in worker 1",
    )
    assert findings(ctx.store) == held(bad_read("setup", 1))


def test_a_failed_report_keeps_the_findings_it_recorded(tmp_path: Path) -> None:
    """Worker 1's `report` judges a read wrong and then raises: the end of the
    phase raises the report's error once the rank holds the finding, which the
    frame that ends the phase carries."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def report() -> dict[str, Any]:
        if k_of[0] == 1:
            read_bad(ctx, PHASE.name, 1)
            raise IoError("planted in report")
        return {}

    workers = Workers(2, lambda k: f"worker {k}")
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        with pytest.raises(PrismError) as raised:
            end()
    finally:
        workers.stop(ctx)

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.IO_ERROR,
        "worker 1: planted in report",
    )
    assert findings(ctx.store) == held(bad_read(PHASE.name, 1))


def test_a_failed_verify_keeps_the_findings_it_recorded(tmp_path: Path) -> None:
    """Worker 1's `verify` judges a read wrong and then raises: its answer
    carries the error and the finding, which the rank holds once `verify`
    returns."""
    ctx = context(tmp_path)

    def verify(k: int) -> dict[str, Any]:
        if k == 1:
            read_bad(ctx, "verify", 1)
            raise IoError("planted in verify")
        return {}

    frames, died = verify_all(ctx, 2, 2, verify)

    assert (frames, died) == (
        [
            {"verify": {}, "error": None},
            {"verify": None, "error": ["io_error", "planted in verify"]},
        ],
        [],
    )
    assert findings(ctx.store) == held(bad_read("verify", 1))


def test_a_worker_resends_none_of_the_ranks_findings(tmp_path: Path) -> None:
    """The rank judged a read wrong before it forked two workers that record
    nothing, and holds that finding once after a phase and its end. A worker's
    store starts as a copy of the rank's, so a worker that sent what the copy
    held at the fork would count the finding again for each worker."""
    ctx = context(tmp_path)
    read_bad(ctx, "setup", 0)

    run(ctx, Workers(2, str), lambda k, rec: None)

    assert findings(ctx.store) == held(bad_read("setup", 0))


def test_a_frame_without_its_store_fails_the_rank(tmp_path: Path) -> None:
    """A body that answers the rank's message with a frame of its own, without
    the store that `ack` adds, fails `exchange` at that frame, so a frame that
    leaves its findings out is never read as one that has none."""
    ctx = context(tmp_path)

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        read_exact(WORKER_FD, 1)
        write_all(WORKER_FD, encode_frame({"error": None}))
        read_exact(WORKER_FD, 1)

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, body, dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.begin(rec)
        with pytest.raises(KeyError, match="store"):
            workers.exchange(ctx, PHASE, b"x")
    finally:
        workers.stop(ctx)


def hub_waits_time_out(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Make every wait of a hub check end at once with nothing to read, leaving
    every look that does not wait real, and return the real `_readable`."""
    real = worker_module._readable

    def readable(sock: Any, timeout_s: float) -> bool:
        return timeout_s == 0.0 and real(sock, timeout_s)

    monkeypatch.setattr(worker_module, "_readable", readable)
    return real


def lose_when_sent(
    monkeypatch: pytest.MonkeyPatch, ctx: RunContext, workers: Workers, k: int
) -> None:
    """Make the hub check of `ctx` find rank 1 lost once worker k's frame can be
    read, after a hub check's wait that found nothing."""
    real = hub_waits_time_out(monkeypatch)
    sock = workers._socks[k]

    def lost() -> None:
        assert real(sock, HANG_S), f"worker {k} sent no frame"
        raise RankLost(1)

    monkeypatch.setattr(ctx.comm, "check_alive", lost)


def test_the_awaited_workers_frame_outlives_a_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While the rank waits for worker 0's phase frame, the frame arrives after a
    hub check's wait and before the check finds a rank lost. The rank takes the
    finding that the frame carries before it raises the loss."""
    ctx = context(tmp_path)

    def body(k: int, rec: Recorder) -> None:
        if k == 0:
            read_bad(ctx, PHASE.name, 0)

    workers = Workers(2, str)
    k_of: list[int] = []
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), dict)
    lose_when_sent(monkeypatch, ctx, workers, 0)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        with pytest.raises(RankLost):
            workers.run_phase(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    assert findings(ctx.store) == held(bad_read(PHASE.name, 0))


def test_a_later_workers_sent_frame_outlives_a_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker 0 sends no phase frame, worker 1 sends one with a finding, and while
    the rank waits for worker 0 the hub check finds a rank lost. The rank takes
    worker 1's finding before it raises the loss."""
    ctx = context(tmp_path)

    def body(k: int, rec: Recorder) -> None:
        if k == 0:
            # Worker 0 waits for a message that never comes until `stop`.
            read_exact(WORKER_FD, 1)
        else:
            read_bad(ctx, PHASE.name, 1)

    workers = Workers(2, str)
    k_of: list[int] = []
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), dict)
    lose_when_sent(monkeypatch, ctx, workers, 1)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        with pytest.raises(RankLost):
            workers.run_phase(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    assert findings(ctx.store) == held(bad_read(PHASE.name, 1))


def test_each_worker_counts_its_own_findings_once(tmp_path: Path) -> None:
    """The rank's store holds a finding of setup when it forks two workers, and
    each worker witnesses one defect in the phase. The rank then holds its own
    finding once, since a worker sends only what it recorded after the fork, and
    the workers' defects as two under the phase's stage, since each worker
    records under the phase it runs and the rank adds each worker's frame to its
    store."""
    ctx = context(tmp_path)
    ctx.store._stage = "setup"
    ctx.witness("rank 0 read bad bytes in setup")

    def body(k: int, rec: Recorder) -> None:
        ctx.witness(f"worker {k} read bad bytes")

    run(ctx, Workers(2, str), body)

    assert findings(ctx.store) == (
        {
            Finding(None, "setup", "wrong", None, ""): Kept(
                1, "rank 0 read bad bytes in setup"
            ),
            Finding(None, "steady", "wrong", None, ""): Kept(
                2, "worker 0 read bad bytes"
            ),
        },
        {},
    )


@pytest.mark.parametrize("step", ["report", "verify"])
def test_a_report_or_verify_finding_reaches_the_rank(tmp_path: Path, step: str) -> None:
    """Each of two workers records wrong data with `ctx.check` in its `report` or
    its `verify`, after its phase frame, and worker 1 then raises. Both findings
    reach the rank's store with the frame each worker sends next, in worker
    order, beside worker 1's error."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def judge() -> dict[str, Any]:
        k = k_of[0]
        ctx.check("verify").read(k, lambda k: f"worker {k} read bad bytes")
        if k == 1:
            raise ScenarioError(ErrorKind.IO_ERROR, "planted")
        return {}

    workers = Workers(2, lambda k: f"worker {k}")
    report = judge if step == "report" else dict
    verify = judge if step == "verify" else None
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: None, report, verify)
    clock = ctx.clock
    rec = Recorder(
        clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=clock.now_ns()
    )
    raised = []
    try:
        workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            try:
                call()
            except PrismError as err:
                raised.append(err.message)
        if step == "verify":
            frames, _ = workers.verify(2)
            raised += [f["error"][1] for f in frames if f["error"] is not None]
    finally:
        workers.stop(ctx)

    assert (witnessed(ctx.store), raised) == (
        {(None, True): (2, "worker 0 read bad bytes")},
        ["worker 1: planted" if step == "report" else "planted"],
    )


def test_deferred_death_keeps_reports_and_close_errors(tmp_path: Path) -> None:
    """Worker 0's deferred close fails and worker 1 dies before it reports: the
    end of the phase keeps worker 0's report, None in worker 1's slot, and raises
    worker 1's death with the failed close after it."""
    ctx = context(tmp_path)

    def body(k: int, rec: Recorder) -> None:
        ctx.defer_close(1 << 20)

    k_of: list[int] = []

    def report() -> dict[str, int]:
        if k_of[0] == 1:
            die()
        return {"worker": k_of[0]}

    workers = Workers(2, lambda k: f"worker {k}")
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), report)
    rec = Recorder(
        ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=ctx.clock.now_ns()
    )
    try:
        workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        with pytest.raises(PrismError) as raised:
            end()
    finally:
        workers.stop(ctx)

    error = raised.value
    assert error.kind is ErrorKind.RANK_LOST
    assert re.fullmatch(
        r"worker 1 \(pid \d+\) died with signal 9 in phase steady; also failed, "
        r"io_error: worker 0: close of fd 1048576 raised EBADF",
        error_words(error),
    ), error_words(error)
    assert workers.reports == [{"worker": 0}, None]
    assert workers.complete_reports() is None


def test_the_end_of_a_phase_raises_no_death_again(tmp_path: Path) -> None:
    """Worker 1 dies in the phase and worker 0's deferred close fails: the phase
    raises the death, and the end of the phase raises only the failed close, with
    None in worker 1's slot, so the run names the death once."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def body(k: int, rec: Recorder) -> None:
        if k == 1:
            die()
        ctx.defer_close(1 << 20)

    workers = Workers(2, lambda k: f"worker {k}")
    workers.start(
        ctx,
        [PHASE],
        k_of.append,
        lambda p, r: body(k_of[0], r),
        lambda: {"worker": k_of[0]},
    )
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        with pytest.raises(PrismError) as died:
            workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        with pytest.raises(PrismError) as closed:
            end()
    finally:
        workers.stop(ctx)

    death = r"worker 1 \(pid \d+\) died with signal 9 in phase steady"
    assert died.value.kind is ErrorKind.RANK_LOST
    assert re.fullmatch(death, error_words(died.value)), error_words(died.value)
    assert (closed.value.kind, error_words(closed.value)) == (
        ErrorKind.IO_ERROR,
        "worker 0: close of fd 1048576 raised EBADF",
    )
    assert workers.reports == [{"worker": 0}, None]


def test_deferred_closes_follow_every_workers_error(tmp_path: Path) -> None:
    """Both workers' deferred closes fail and worker 1's report raises: the end of
    the phase raises the report's error, with the failed closes of both workers
    after it as one `io_error`, joined by `; `."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def body(k: int, rec: Recorder) -> None:
        ctx.defer_close((1 << 20) + k)

    def report() -> dict[str, int]:
        if k_of[0] == 1:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted in report")
        return {}

    workers = Workers(2, lambda k: f"worker {k}")
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: body(k_of[0], r), report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        with pytest.raises(PrismError) as raised:
            end()
    finally:
        workers.stop(ctx)

    words = (
        "worker 1: planted in report; also failed, io_error: worker 0: close of fd "
        "1048576 raised EBADF; worker 1: close of fd 1048577 raised EBADF"
    )
    assert (raised.value.kind, error_words(raised.value)) == (
        ErrorKind.SCENARIO_ERROR,
        words,
    )


def wait(start: int, due: int) -> tuple[int, list[int]]:
    """Return the go miss of `wait_due` for `due` on a clock at `start` that each
    reading moves 1 ns, and the sleeps it asked for, which move the clock too."""
    clock, sleeps = TickingClock(start), []

    def sleep(ns: int) -> None:
        sleeps.append(ns)
        clock.advance(ns)

    return wait_due(clock, sleep, due), sleeps


def test_wait_due_sleeps_to_due() -> None:
    """The sleep ends at the due time, and the reading after it is 1 ns late."""
    assert wait(0, 1_000_000) == (1, [1_000_000])


def test_wait_due_returns_the_miss_of_a_past_due() -> None:
    assert wait(5_000, 1_000) == (4_001, [])


def lose_the_hub(ctx: RunContext, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every hub check of `ctx`'s comm raise `RankLost`, as after a loss, and
    every 1 s poll of a hub-checking wait return at once with what has come, as
    a poll that timed out does when nothing has."""
    real = worker_module._readable

    def poll(sock: Any, timeout_s: float) -> bool:
        return real(sock, 0.0 if timeout_s == 1.0 else timeout_s)

    def lost() -> None:
        raise RankLost(1)

    monkeypatch.setattr(worker_module, "_readable", poll)
    monkeypatch.setattr(ctx.comm, "check_alive", lost)


def gate(root: Path) -> tuple[Path, int]:
    """Return a FIFO under `root` that `pass_gate` waits at in a worker, which
    closed every fd it inherited, and an fd of it open for writing, so that
    writing one byte there lets the worker go on."""
    fifo = root / "gate"
    os.mkfifo(fifo)
    return fifo, os.open(fifo, os.O_RDWR)


def pass_gate(fifo: Path) -> None:
    """Wait until one byte is written to `fifo`, as `gate` gives it, or for at
    most `HANG_S`, so a rank that never lets the worker go on fails its test
    rather than hangs."""
    fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if select.select([fd], [], [], HANG_S)[0]:
            os.read(fd, 1)
    finally:
        os.close(fd)


def arrived(sock: Any) -> bool:
    """Return whether a frame has come on worker socket `sock` within `HANG_S`,
    without reading it, by poll(2), which takes an fd that select(2) refuses."""
    poll = select.poll()
    poll.register(sock, select.POLLIN)
    return bool(poll.poll(HANG_S * 1000))


FD_SETSIZE = 1024
"""The first fd that select(2) refuses (select(2), FD_SETSIZE)."""


@contextmanager
def fds_from(first: int) -> Iterator[None]:
    """Hold every free fd below `first` open, so the next fd opened is `first` or
    above, as the last sockets of a rank with that many workers are, with the soft
    RLIMIT_NOFILE raised to `first` + 64 when it is lower, and close them and
    restore the limit after. Skips when the hard limit is lower."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    need = first + 64
    if hard != resource.RLIM_INFINITY and hard < need:
        pytest.skip(f"RLIMIT_NOFILE allows {hard} fds, fewer than {need}")
    if soft != resource.RLIM_INFINITY and soft < need:
        resource.setrlimit(resource.RLIMIT_NOFILE, (need, hard))
    held: list[int] = []
    try:
        while (fd := os.open(os.devnull, os.O_RDONLY)) < first:
            held.append(fd)
        os.close(fd)
        yield
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.mark.parametrize("watch_hub", [False, True], ids=["blocking", "hub"])
def test_a_phase_and_its_end_read_workers_on_fds_that_select_refuses(
    tmp_path: Path, watch_hub: bool
) -> None:
    """Every fd below 1024 is held, so both workers' sockets land at 1024 or above,
    as the last sockets of a rank with 1024 workers do, where select(2) refuses an
    fd. The rank still reads both phase frames and keeps both reports, whether it
    checks the hub while it waits for a worker or not."""
    ctx = context(tmp_path)
    k_of: list[int] = []
    workers = Workers(2, str, watch_hub=watch_hub)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    with fds_from(FD_SETSIZE):
        workers.start(
            ctx,
            [PHASE],
            k_of.append,
            lambda p, r: {"body": k_of[0]},
            lambda: {"report": k_of[0]},
        )
        try:
            fds = [sock.fileno() for sock in workers._socks]
            frames = workers.run_phase(ctx, PHASE, rec)
            [end] = ctx.deferred_calls
            end()
        finally:
            workers.stop(ctx)

    assert (
        min(fds) >= FD_SETSIZE,
        [frame["extra"] for frame in frames],
        workers.reports,
    ) == (True, [{"body": 0}, {"body": 1}], [{"report": 0}, {"report": 1}])


def test_the_end_takes_a_phase_frame_that_came_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub check finds a rank lost while the rank waits for its worker's
    phase frame, and the frame, which carries a defect the worker witnessed,
    comes before the end of the phase runs, as a survivor runs it alone. The end
    takes the defect, then the worker's report after it."""
    ctx = context(tmp_path)
    go, release = gate(tmp_path)

    def body(phase: PhaseSpec, rec: Recorder) -> dict[str, int]:
        pass_gate(go)
        ctx.witness("planted defect")
        return {"count": 2}

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, body, lambda: {"worker": 0})
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    accepted: list[dict[str, Any] | None] = []
    try:
        workers.begin(rec)
        with monkeypatch.context() as m:
            lose_the_hub(ctx, m)
            with pytest.raises(RankLost):
                workers.finish(ctx, PHASE, rec, accepted=accepted)
        os.write(release, b"x")
        came = arrived(workers._socks[0])
        lose_the_hub(ctx, monkeypatch)
        [end] = ctx.deferred_calls
        end()
    finally:
        workers.stop(ctx)
        os.close(release)

    assert (came, workers.reports, witnessed(ctx.store)) == (
        True,
        [{"worker": 0}],
        {(None, True): (1, "planted defect")},
    )
    assert [f["extra"] if f else None for f in accepted] == [{"count": 2}]


@pytest.mark.parametrize("past_select", [False, True], ids=["low-fds", "past-select"])
def test_the_end_leaves_a_worker_still_in_its_phase_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, past_select: bool
) -> None:
    """The hub check finds a rank lost while the rank waits for worker 1, which is
    still in its phase, after worker 0's phase frame came. The end of the phase
    waits for worker 0's report and leaves worker 1 at once, so what worker 1
    records once it goes on, such as a poll that timed out because the lost rank
    never wrote, never reaches the rank, though its frame comes. Worker 1 goes on
    as soon as the end waits on it for any time, so an end that waited would take
    its late frame. Under `past_select` every fd below 1024 is held, so the end
    checks worker 1 on a socket that select(2) refuses."""
    ctx = context(tmp_path)
    go, release = gate(tmp_path)
    k_of: list[int] = []

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        if k_of[0] == 1:
            pass_gate(go)
            ctx.witness("planted timeout", "visible_within_timeout")

    workers = Workers(2, str)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    with fds_from(FD_SETSIZE) if past_select else nullcontext():
        workers.start(ctx, [PHASE], k_of.append, body, lambda: {"worker": k_of[0]})
        try:
            workers.begin(rec)
            first = arrived(workers._socks[0])
            lose_the_hub(ctx, monkeypatch)
            with pytest.raises(RankLost):
                workers.finish(ctx, PHASE, rec)
            [end] = ctx.deferred_calls
            polled = worker_module._readable

            def let_go(sock: Any, timeout_s: float) -> bool:
                if sock is workers._socks[1] and timeout_s > 0:
                    os.write(release, b"x")
                return polled(sock, timeout_s)

            with monkeypatch.context() as m:
                m.setattr(worker_module, "_readable", let_go)
                end()
            fds = [sock.fileno() for sock in workers._socks]
            os.write(release, b"x")
            later = arrived(workers._socks[1])
        finally:
            workers.stop(ctx)
            os.close(release)

    assert (
        min(fds) >= FD_SETSIZE,
        first,
        later,
        workers.reports,
        witnessed(ctx.store),
    ) == (past_select, True, True, [{"worker": 0}, None], {})


def test_the_end_waits_for_the_report_of_a_frame_the_loss_check_took(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hub check finds a rank lost while the rank waits for worker 0, which is
    still in its phase, and takes worker 1's phase frame, which came. The end of
    the phase leaves worker 0 and waits for worker 1's report, which carries a
    defect that worker 1 witnessed in it. The report goes on only after the end's
    first look at worker 1, so an end that took worker 1 for a worker still in its
    phase, as when the check left it among the unread, leaves it with no report
    and drops the defect."""
    ctx = context(tmp_path)
    for name in ("body", "report"):
        (tmp_path / name).mkdir()
    held, hold = gate(tmp_path / "body")
    go, release = gate(tmp_path / "report")
    k_of: list[int] = []

    def body(phase: PhaseSpec, rec: Recorder) -> dict[str, int]:
        if k_of[0] == 0:
            pass_gate(held)
        return {"count": k_of[0] + 2}

    def report() -> dict[str, int]:
        if k_of[0] == 1:
            pass_gate(go)
            ctx.witness("planted defect")
        return {"worker": k_of[0]}

    workers = Workers(2, str)
    workers.start(ctx, [PHASE], k_of.append, body, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    accepted: list[dict[str, Any] | None] = []
    try:
        workers.begin(rec)
        sent = arrived(workers._socks[1])
        lose_the_hub(ctx, monkeypatch)
        with pytest.raises(RankLost):
            workers.finish(ctx, PHASE, rec, accepted=accepted)
        polled = worker_module._readable
        one = workers._socks[1]

        def poll(sock: Any, timeout_s: float) -> bool:
            # Worker 1's report goes on after a look at it that does not wait, or
            # before a wait for it.
            if sock is not one:
                return polled(sock, timeout_s)
            if timeout_s != 0:
                os.write(release, b"x")
            got = polled(sock, timeout_s)
            if timeout_s == 0:
                os.write(release, b"x")
            return got

        monkeypatch.setattr(worker_module, "_readable", poll)
        [end] = ctx.deferred_calls
        end()
    finally:
        workers.stop(ctx)
        os.close(hold)
        os.close(release)

    assert (sent, workers.reports, witnessed(ctx.store)) == (
        True,
        [None, {"worker": 1}],
        {(None, True): (1, "planted defect")},
    )
    assert [f["extra"] if f else None for f in accepted] == [None, {"count": 3}]


def test_the_end_waits_for_each_report_without_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After every phase frame came, a rank is lost: each hub check raises, and
    no report has come at any 1 s poll, as a report that runs longer does. The end
    of the phase still waits for every report, so worker 1's report that raises
    wrong data reaches the rank, beside worker 0's report."""
    ctx = context(tmp_path)
    k_of: list[int] = []

    def report() -> dict[str, int]:
        if k_of[0] == 1:
            raise VerifyMismatch("read bad bytes in its report")
        return {"worker": k_of[0]}

    workers = Workers(2, lambda k: f"worker {k}")
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.run_phase(ctx, PHASE, rec)
        lose_the_hub(ctx, monkeypatch)
        polled = worker_module._readable
        monkeypatch.setattr(
            worker_module,
            "_readable",
            lambda sock, timeout_s: timeout_s != 1.0 and polled(sock, timeout_s),
        )
        [end] = ctx.deferred_calls
        with pytest.raises(PrismError) as raised:
            end()
    finally:
        workers.stop(ctx)

    error = raised.value
    assert (error.kind, error.message, workers.reports) == (
        ErrorKind.VERIFY_MISMATCH,
        "worker 1: read bad bytes in its report",
        [{"worker": 0}, None],
    )


class Elapsed:
    """The seconds that a rank's waits for its workers took, for `workers._now`.
    Only the waits that a test replaces move it."""

    def __init__(self) -> None:
        self.s = 0.0

    def now(self) -> float:
        return self.s


def timed_waits(
    monkeypatch: pytest.MonkeyPatch, elapsed: Elapsed, quiet: int | None = None
) -> None:
    """Time a rank's waits for its workers in `elapsed`. With `quiet` None, each
    wait returns at once with what has come, and when nothing has, as a wait
    that timed out does, it adds its whole timeout. Otherwise the first `quiet`
    waits return nothing in that way, and each later one waits as `_readable`
    does, adding nothing. A wait with no bound waits as `_readable` does."""
    real = worker_module._readable
    waits = 0

    def wait(sock: Any, timeout_s: float | None) -> bool:
        nonlocal waits
        waits += 1
        if timeout_s is None or (quiet is not None and waits > quiet):
            return real(sock, timeout_s)
        if quiet is None and real(sock, 0.0):
            return True
        elapsed.s += timeout_s
        return False

    monkeypatch.setattr(worker_module, "_now", elapsed.now)
    monkeypatch.setattr(worker_module, "_readable", wait)


@pytest.mark.parametrize(
    ("rdzv", "found", "n", "since", "took"),
    [
        pytest.param(None, "before", 1, 0.0, 10.0, id="before"),
        pytest.param("7", "before", 1, 0.0, 3.5, id="before-rdzv-7"),
        pytest.param(None, "during", 1, 0.0, 11.0, id="during"),
        pytest.param(None, "before", 2, 0.0, 10.0, id="two-workers"),
        pytest.param(None, "before", 1, 6.0, 4.0, id="comm-lost-6-s-before"),
    ],
)
def test_the_end_leaves_a_report_that_misses_the_bound_after_a_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rdzv: str | None,
    found: str,
    n: int,
    since: float,
    took: float,
) -> None:
    """A rank is lost, found by the hub check before the end of the phase waits or
    after its first 1 s wait, and the report of each of `n` workers never comes,
    as a report that hangs on storage does not. The end waits for them half of
    `PRISM_RDZV_TIMEOUT_S`, at most 20 s, less the `since` seconds by which the
    comm met the loss before that check (`Comm.lost_s`), one deadline for every
    worker, then leaves each with no report, so a rank that runs the end before
    rank 0's record holds it no longer."""
    if rdzv is None:
        monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", rdzv)
    ctx = context(tmp_path)
    go, release = gate(tmp_path)

    def report() -> dict[str, int]:
        pass_gate(go)
        return {"worker": 0}

    checks = iter([None] if found == "during" else [])

    def check() -> None:
        if next(checks, "lost") == "lost":
            raise RankLost(1)

    workers = Workers(n, str)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.run_phase(ctx, PHASE, rec)
        monkeypatch.setattr(ctx.comm, "check_alive", check)
        monkeypatch.setattr(ctx.comm, "lost_s", lambda: since)
        with monkeypatch.context() as m:
            timed_waits(m, elapsed)
            [end] = ctx.deferred_calls
            end()
    finally:
        workers.stop(ctx)
        os.close(release)

    assert (workers.reports, workers.complete_reports(), elapsed.s) == (
        [None] * n,
        None,
        took,
    )


def test_the_end_keeps_a_report_that_came_while_it_waited_out_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank is lost before the end of the phase waits. Worker 0's report never
    comes, and worker 1's comes whole while the end waits out the 10 s bound on
    worker 0, half of the 20 s that `PRISM_RDZV_TIMEOUT_S` unset gives. The end
    keeps worker 1's report, though the bound has passed by the time it reads
    it."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)
    go, release = gate(tmp_path)
    k_of: list[int] = []

    def report() -> dict[str, int]:
        if k_of[0] == 0:
            pass_gate(go)
        return {"worker": k_of[0]}

    def lost() -> None:
        raise RankLost(1)

    workers = Workers(2, str)
    workers.start(ctx, [PHASE], k_of.append, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    real = worker_module._readable

    def wait(sock: Any, timeout_s: float) -> bool:
        if sock is workers._socks[0] and timeout_s > 0:
            arrived(workers._socks[1])
        if real(sock, 0.0):
            return True
        elapsed.s += timeout_s
        return False

    try:
        workers.run_phase(ctx, PHASE, rec)
        monkeypatch.setattr(ctx.comm, "check_alive", lost)
        with monkeypatch.context() as m:
            m.setattr(worker_module, "_now", elapsed.now)
            m.setattr(worker_module, "_readable", wait)
            [end] = ctx.deferred_calls
            end()
    finally:
        workers.stop(ctx)
        os.close(release)

    assert (workers.reports, elapsed.s) == ([None, {"worker": 1}], 10.0)


def test_the_end_waits_for_a_slow_report_while_the_hub_lives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no rank lost, the end of the phase waits for each report however long
    it takes, here 30 s of 1 s waits, past the 10 s that bound the wait once a
    rank is lost, and keeps it."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)
    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, lambda: {"k": 0})
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.run_phase(ctx, PHASE, rec)
        with monkeypatch.context() as m:
            timed_waits(m, elapsed, quiet=30)
            [end] = ctx.deferred_calls
            end()
    finally:
        workers.stop(ctx)

    assert (workers.reports, elapsed.s) == ([{"k": 0}], 30.0)


@pytest.mark.parametrize(
    ("rdzv", "since", "took"),
    [
        pytest.param(None, None, 5.0, id="no-loss"),
        pytest.param("7", None, 5.0, id="rdzv-7-no-loss"),
        pytest.param(None, 0.0, 5.0, id="lost-now"),
        pytest.param(None, 9.0, 1.0, id="lost-9-s-before"),
        pytest.param(None, 12.0, 0.0, id="lost-12-s-before"),
        pytest.param("7", 0.0, 3.5, id="rdzv-7-lost-now"),
    ],
)
def test_stop_after_a_loss_leaves_a_worker_that_outlives_its_kill_sooner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rdzv: str | None,
    since: float | None,
    took: float,
) -> None:
    """A worker outlives its SIGKILL. With no loss `stop` waits for it `REAP_S`,
    5 s, also under a `PRISM_RDZV_TIMEOUT_S` of 7 s. After the comm met a loss
    `since` seconds before, it waits no longer than what is left of half of
    `finish_timeout_s()`: 5 s right after the loss, 1 s after a loss met 9 s
    before, none after one met 12 s before, and 3.5 s under a timeout of 7 s.
    Then it leaves the worker unreaped. The cases with no loss keep the
    `lost_s` of the `LocalComm` from `context`, which reads None, so a
    `LocalComm` whose `lost_s` read 0.0 would fail the 7 s case at 3.5 s. Here
    the kill is a no-op, the worker is a sleep, and `Elapsed` times the reap's
    polls, 0.25 s each."""
    if rdzv is None:
        monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", rdzv)
    ctx = context(tmp_path)
    if since is not None:
        monkeypatch.setattr(ctx.comm, "lost_s", lambda: since)
    proc = subprocess.Popen(["sleep", str(HANG_S)])
    mine, theirs = socket.socketpair()
    workers = Workers(1, str)
    workers.pids, workers._socks = [proc.pid], [mine]
    elapsed = Elapsed()

    def poll(s: float) -> None:
        elapsed.s += s

    try:
        with monkeypatch.context() as m:
            m.setattr(worker_module, "REAP_POLL_S", 0.25)
            m.setattr(worker_module, "_now", elapsed.now)
            m.setattr(time, "sleep", poll)
            m.setattr(os, "kill", lambda pid, sig: None)
            workers.stop(ctx)
    finally:
        theirs.close()
        lived = proc.poll() is None
        proc.kill()
        proc.wait()

    assert (workers.pids, mine.fileno(), lived, elapsed.s) == ([], -1, True, took)


def test_stop_after_a_spent_bound_reaps_a_worker_that_already_died(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker that a SIGKILL ended before `stop` runs, after the comm met a loss
    12 s before, so no time is left of the 10 s that every wait for a worker
    after a loss draws from. `stop` still reaps it, by one poll that waits for
    nothing. The worker is a sleep, and the test waits for its death without
    reaping it."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)
    monkeypatch.setattr(ctx.comm, "lost_s", lambda: 12.0)
    proc = subprocess.Popen(["sleep", str(HANG_S)])
    os.kill(proc.pid, signal.SIGKILL)
    os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
    mine, theirs = socket.socketpair()
    workers = Workers(1, str)
    workers.pids, workers._socks = [proc.pid], [mine]
    try:
        workers.stop(ctx)
        try:
            os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            reaped = False
        except ChildProcessError:
            reaped = True
    finally:
        theirs.close()
        proc.wait()

    assert (workers.pids, mine.fileno(), reaped) == ([], -1, True)


def close_error_socket(sock: socket.socket, error: OSError) -> socket.socket:
    """Give `stop` a socket stand-in that raises `error` after closing `sock`."""

    def close() -> None:
        sock.close()
        raise error

    return cast(socket.socket, SimpleNamespace(close=close))


_TOOLS = {
    "duration_s": None,
    "iterations": 4,
    "think_scale": 0,
    "tree_profile": "small",
    "agents_per_rank": 2,
}


_EXIT_CONFIGS = [
    pytest.param(
        "agent.session",
        {
            "num_files": 10,
            "total_bytes": 10000,
            "iterations": 3,
            "search_files": 2,
            "edit_files": 2,
            "peer_reads": 0,
            "agents_per_rank": 2,
            "durability": "none",
        },
        1,
        [[True, True]],
        id="agent.session",
    ),
    pytest.param("agent.tools", _TOOLS, 1, [[True, True]], id="agent.tools"),
    pytest.param(
        "agent.tools",
        {**_TOOLS, "harness": "home"},
        1,
        [[True, True]],
        id="agent.tools-home",
    ),
    pytest.param(
        "coord.append",
        {"records_per_rank": 20, "procs_per_rank": 2},
        1,
        [[True, True]],
        id="coord.append",
    ),
    pytest.param(
        "coord.lock",
        {"duration_s": None, "ops_per_rank": 20, "procs_per_rank": 2},
        1,
        [[True, True]],
        id="coord.lock",
    ),
    pytest.param(
        "coord.visibility",
        {
            "duration_s": None,
            "pairing": "same_node",
            "rounds": 4,
            "pollers_per_rank": 2,
        },
        2,
        [[True, True]],
        marks=pytest.mark.integration,
        id="coord.visibility",
    ),
    pytest.param(
        "swarm.eventlog",
        {
            "consumers": 0,
            "duration_s": None,
            "records_per_writer": 5,
            "segment_bytes": "64KiB",
            "writers_per_rank": 2,
            "records_per_s": 0,
        },
        1,
        [[True, True]],
        id="swarm.eventlog",
    ),
    pytest.param(
        "swarm.sqlite",
        {
            "duration_s": None,
            "readers_per_rank": 1,
            "sessions_per_rank": 2,
            "share": "host",
            "txns_per_rank": 10,
        },
        1,
        [[True, True, True]],
        id="swarm.sqlite",
    ),
]


@pytest.mark.parametrize("case", ["healthy", "close-eio", "phase-and-close-eio"])
@pytest.mark.parametrize(("scenario", "params", "world", "reaps"), _EXIT_CONFIGS)
def test_release_reaps_workers_after_socket_close_error(
    tmp_path: Path,
    tree_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    world: int,
    reaps: list[list[bool]],
    case: str,
) -> None:
    """Release reaps every worker even if a socket close raises EIO, which the
    run records as `scenario_error`, or as a note after a phase that failed
    first. A healthy release leaves no error.
    """
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    monkeypatch.setattr(
        runner, "node_tools", lambda tools: NodeTools([], None, None, None)
    )
    notes = Notes(tmp_path / "reaped")
    stop, finish = Workers.stop, Workers.finish

    def failing(self: Workers, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        if case == "phase-and-close-eio":
            raise PrismError(ErrorKind.IO_ERROR, "planted phase failure")
        return finish(self, *args, **kwargs)

    def noted(self: Workers, ctx: RunContext) -> None:
        pids = self.pids[:]
        if pids and case != "healthy":
            error = OSError(errno.EIO, os.strerror(errno.EIO))
            self._socks[0] = close_error_socket(self._socks[0], error)
        try:
            stop(self, ctx)
        finally:
            if pids:
                notes.add([reaped(pid) for pid in pids])

    monkeypatch.setattr(Workers, "finish", failing)
    monkeypatch.setattr(Workers, "stop", noted)
    ranks = run_process_ranks if world > 1 else run_thread_ranks
    codes, record = run_ranks(
        scenario, tmp_path, params, world, monkeypatch, ranks=ranks
    )
    error = record["error"]
    got_error = None if error is None else (error["kind"], error["message"])
    closed = "scenario_error", "[Errno 5] Input/output error"
    noted_close = (
        f"rank {world - 1} also failed, scenario_error: [Errno 5] Input/output error"
    )
    expected = {
        "healthy": ([0] * world, "ok", None),
        "close-eio": ([4] * world, "failed", closed),
        "phase-and-close-eio": (
            [4] * world,
            "failed",
            ("io_error", f"planted phase failure; {noted_close}"),
        ),
    }[case]
    assert (codes, record["status"], got_error, notes.read()) == (*expected, reaps)


@pytest.mark.parametrize("plant", [False, True], ids=["healthy", "close-eio"])
@pytest.mark.parametrize(
    ("scenario", "params", "world", "_reaps"),
    [
        *_EXIT_CONFIGS,
        pytest.param(
            "agent.tools",
            {**_TOOLS, "harness": "home", "cleanup": True},
            1,
            [[True, True]],
            marks=pytest.mark.integration,
            id="agent.tools-home-cleanup",
        ),
    ],
)
def test_scenario_worker_exit_closes(
    tmp_path: Path,
    tree_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, object],
    world: int,
    _reaps: list[list[bool]],
    plant: bool,
) -> None:
    """Each config's planted final close fault reaches the record. A run with
    no such file stays ok. The `coord.visibility` config runs two process ranks.
    The `agent.tools` home config with cleanup took over 2 s with the plant.
    Both run in the integration suite. With a planted close, the SQLite reader
    pauses until the sessions finish, so it checks one read."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    monkeypatch.setattr(
        runner, "node_tools", lambda tools: NodeTools([], None, None, None)
    )

    def close_eio(fd: int, path: str) -> Fault:
        os.close(fd)
        return Fault("close", "EIO", path)

    if plant:
        monkeypatch.setattr(worker_module, "close_fault", close_eio, raising=False)
        if scenario == "swarm.sqlite":
            params = {**params, "read_interval_ms": 1000 * HANG_S}
    ranks = run_process_ranks if world > 1 else run_thread_ranks
    codes, record = run_ranks(
        scenario, tmp_path, params, world, monkeypatch, ranks=ranks
    )
    workdir = tmp_path.resolve() / f"prism-{record['run_id']}"
    message = None
    if plant and scenario == "swarm.sqlite":
        db = workdir / "db/n000.sqlite"
        message = (
            f"txn faults: close EIO 9, first session 0 of rank 0: close of {db} "
            "raised EIO; 1 of 1 files checked"
        )
        assert [p["name"] for p in record["phases"]] == ["txn"]
    elif plant and scenario == "agent.tools" and params.get("harness") == "home":
        db0 = workdir / "harness/agent0/turns.sqlite"
        db1 = workdir / "harness/agent1/turns.sqlite"
        message = (
            f"close of {db0} raised EIO; "
            f"close of {db0}-wal raised EIO; close of {db0}-shm raised EIO; "
            f"also failed, io_error: close of {db1} raised EIO; "
            f"close of {db1}-wal raised EIO; close of {db1}-shm raised EIO"
        )
    if message is None:
        assert (codes, record["status"], record["error"]) == ([0] * world, "ok", None)
    else:
        assert (codes, record["status"], record["error"]) == (
            [4],
            "failed",
            {"kind": "io_error", "message": message, "rank": 0, "capability": None},
        )
    if not plant and scenario == "swarm.sqlite":
        raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r0-verify.json"
        assert json.loads(raw.read_text())["wal_bytes"] > 0


@pytest.mark.skipif(sys.platform != "linux", reason="APFS refuses non-UTF-8 names")
def test_scenario_worker_exit_close_names_a_path_that_is_not_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A final close error names the resolved path and leaves a JSON record."""
    real = tmp_path / os.fsdecode(b"real-\xff")
    real.mkdir()
    tgt = tmp_path / "tgt"
    tgt.symlink_to(real, target_is_directory=True)
    params = cast(
        dict[str, object],
        next(p.values[1] for p in _EXIT_CONFIGS if p.id == "swarm.sqlite"),
    )
    monkeypatch.setattr(
        runner, "node_tools", lambda tools: NodeTools([], None, None, None)
    )

    def close_eio(fd: int, path: str) -> Fault:
        os.close(fd)
        return Fault("close", "EIO", path)

    monkeypatch.setattr(worker_module, "close_fault", close_eio, raising=False)
    codes, record = run_ranks(
        "swarm.sqlite",
        tgt,
        {**params, "read_interval_ms": 1000 * HANG_S},
        1,
        monkeypatch,
        ranks=run_thread_ranks,
    )
    shown = f"{tmp_path.resolve()}/real-\\xff"
    db = f"{shown}/prism-{record['run_id']}/db/n000.sqlite"
    message = (
        f"txn faults: close EIO 9, first session 0 of rank 0: close of {db} "
        "raised EIO; 1 of 1 files checked"
    )
    assert (codes, record["status"], record["error"]) == (
        [4],
        "failed",
        {"kind": "io_error", "message": message, "rank": 0, "capability": None},
    )


@pytest.mark.parametrize("lost", [False, True], ids=["intact", "lost-row"])
@pytest.mark.parametrize("plant", [False, True], ids=["healthy", "close-eio"])
def test_scenario_worker_final_close_keeps_the_phase_and_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: bool, lost: bool
) -> None:
    """A final close fault in one session leaves the other database's rows
    checked. The two cases without the plant are counterparts, which also pass
    at a tree whose workers close nothing."""
    real_verify = SqliteScenario.verify

    def lose_row(
        self: SqliteScenario, ctx: VerifyContext, params: SqliteParams
    ) -> Json:
        path = ctx.workdir / "db" / "r00000-s000.sqlite"
        with closing(sqlite3.connect(path, isolation_level=None)) as conn:
            conn.execute("DELETE FROM rows WHERE i = 1")
        return real_verify(self, ctx, params)

    def close_eio(fd: int, path: str) -> Fault | None:
        os.close(fd)
        return Fault("close", "EIO", path) if "s001" in os.path.basename(path) else None

    monkeypatch.setattr(
        runner, "node_tools", lambda tools: NodeTools([], None, None, None)
    )
    if lost:
        monkeypatch.setattr(SqliteScenario, "verify", lose_row)
    if plant:
        monkeypatch.setattr(worker_module, "close_fault", close_eio, raising=False)
    params = {"sessions_per_rank": 2, "txns_per_rank": 4, "duration_s": None}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, ranks=run_thread_ranks
    )
    db = tmp_path / f"prism-{record['run_id']}" / "db"
    faults = (
        "txn faults: close EIO 3, first session 1 of rank 0: close of "
        f"{db}/r00000-s001.sqlite raised EIO; 0 of 0 files checked"
    )
    missing = f"{db}/r00000-s000.sqlite misses row (0, 1)"
    expected = {
        (False, False): ([0], "ok", None),
        (False, True): ([4], "failed", ("verify_mismatch", missing)),
        (True, False): ([4], "failed", ("io_error", faults)),
        (True, True): (
            [4],
            "failed",
            ("verify_mismatch", f"{missing}; rank 0 also failed, io_error: {faults}"),
        ),
    }[plant, lost]
    error = record["error"]
    got = None if error is None else (error["kind"], error["message"])
    assert (codes, record["status"], got) == expected
    assert [p["name"] for p in record["phases"]] == ["txn"]


def test_stop_raises_first_socket_close_error(tmp_path: Path) -> None:
    """`stop` closes both sockets and reaps both workers, then raises the first
    close's `OSError` object unchanged.
    """
    workers = Workers(2, str)
    procs: list[subprocess.Popen[bytes]] = []
    first = OSError(errno.EIO, os.strerror(errno.EIO))
    second = OSError(errno.EBADF, os.strerror(errno.EBADF))
    with (
        socket.socket(socket.AF_UNIX) as first_sock,
        socket.socket(socket.AF_UNIX) as second_sock,
    ):
        try:
            for _ in range(2):
                procs.append(subprocess.Popen(["sleep", str(HANG_S)]))
            workers.pids = [proc.pid for proc in procs]
            workers._socks = [
                close_error_socket(first_sock, first),
                close_error_socket(second_sock, second),
            ]

            with pytest.raises(OSError) as raised:
                workers.stop(context(tmp_path))

            assert raised.value is first
            assert (
                first_sock.fileno(),
                second_sock.fileno(),
                [reaped(proc.pid) for proc in procs],
                workers.pids,
            ) == (-1, -1, [True, True], [])
        finally:
            for proc in procs:
                proc.kill()
                proc.wait()


STALL_S = 1.5
"""How long a test lets the rank wait on a worker whose frame stopped partway
before it SIGKILLs the worker, so a rank that waits for the rest of the frame
fails its test rather than waiting forever."""

CHECK_S = 0.25
"""The `HUB_CHECK_S` of the tests of a frame that stopped partway, other than its
1 s default so a wait of 1 s shows, and timed by `Elapsed`."""


@contextmanager
def watchdog(*pids: int) -> Iterator[list[int]]:
    """SIGKILL each worker of `pids` once the block has run `STALL_S`, and yield a
    list that holds `pids` once that happened."""
    fired: list[int] = []

    def kill() -> None:
        fired.extend(pids)
        for pid in pids:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)

    timer = threading.Timer(STALL_S, kill)
    timer.start()
    try:
        yield fired
    finally:
        timer.cancel()


def stall() -> None:
    """Write the first 9 bytes of a frame to the rank, as a worker stopped partway
    through a write does, then wait until the rank closes the socket."""
    write_all(WORKER_FD, encode_frame({"error": None, "store": []})[:9])
    read_exact(WORKER_FD, 1)


def lose_rank_1() -> None:
    """A hub check that finds rank 1 lost."""
    raise RankLost(1)


def lose_once_sent(monkeypatch: pytest.MonkeyPatch, ctx: RunContext, sock: Any) -> None:
    """Make the hub check of `ctx` find rank 1 lost once bytes can be read on
    worker socket `sock`, waiting for them with `arrived`, so the wait counts in
    no `Elapsed`."""

    def lost() -> None:
        assert arrived(sock), "the worker wrote nothing"
        lose_rank_1()

    monkeypatch.setattr(ctx.comm, "check_alive", lost)


def test_a_stalled_frame_still_checks_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker writes the first 9 bytes of its phase frame and stops, and the
    hub check finds a rank lost. The rank checks the hub after the wait that
    brought those bytes, and raises `RankLost` once the rest of the frame has not
    come within `HUB_CHECK_S`, 0.25 s here on the clock of `Elapsed`."""
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", CHECK_S, raising=False)
    ctx = context(tmp_path)
    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: stall(), dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.begin(rec)
        came = arrived(workers._socks[0])
        monkeypatch.setattr(ctx.comm, "check_alive", lose_rank_1)
        with monkeypatch.context() as m, watchdog(workers.pids[0]) as fired:
            timed_waits(m, elapsed)
            with pytest.raises(PrismError) as raised:
                workers.finish(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    error = raised.value
    assert (came, type(error), error.message, elapsed.s, fired) == (
        True,
        RankLost,
        "lost rank 1",
        CHECK_S,
        [],
    )


@pytest.mark.parametrize(
    ("stalled", "since", "took"),
    [
        pytest.param(1, 0.0, 2 * CHECK_S, id="1"),
        pytest.param(2, 0.0, 2 * CHECK_S, id="2"),
        pytest.param(1, 25.0, 0.0, id="budget-spent"),
    ],
)
def test_a_later_stalled_frame_never_holds_a_known_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stalled: int,
    since: float,
    took: float,
) -> None:
    """Worker 0 sends nothing, each of the `stalled` workers after it writes the
    first 9 bytes of its phase frame and stops, and the hub check finds a rank
    lost after the rank's wait of `HUB_CHECK_S` for worker 0, 0.25 s here on the
    clock of `Elapsed`. The rank waits for the rest of the later workers' frames
    `HUB_CHECK_S` in all, not for each of them, so it raises `RankLost` at 0.5 s
    on that clock. When the comm met the loss 25 s before the wait
    (`Comm.lost_s`), past the 10 s that every wait for a worker after a loss
    draws from, the rank waits for no frame, takes only what has come of the
    later workers' frames, and raises at once."""
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", CHECK_S, raising=False)
    ctx = context(tmp_path)
    k_of: list[int] = []

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        if k_of[0] == 0:
            read_exact(WORKER_FD, 1)
        else:
            stall()

    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    workers = Workers(1 + stalled, str)
    workers.start(ctx, [PHASE], k_of.append, body, dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.begin(rec)
        came = [arrived(sock) for sock in workers._socks[1:]]
        monkeypatch.setattr(ctx.comm, "check_alive", lose_rank_1)
        monkeypatch.setattr(ctx.comm, "lost_s", lambda: since)
        with monkeypatch.context() as m, watchdog(*workers.pids[1:]) as fired:
            timed_waits(m, elapsed)
            with pytest.raises(PrismError) as raised:
                workers.finish(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    error = raised.value
    assert (came, type(error), error.message, elapsed.s, fired) == (
        [True] * stalled,
        RankLost,
        "lost rank 1",
        took,
        [],
    )


def test_a_frame_whose_start_came_before_a_loss_is_still_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker witnesses a defect, writes the first 9 bytes of a frame that
    carries it, and waits, and the rank reads them while it waits for the
    worker's phase frame. The hub check then finds a rank lost, and the worker
    writes the rest of the frame only once the rank waits for it again. The rank
    takes the frame and its defect before it raises `RankLost`, since part of the
    frame came, though the socket held no byte when the check found the loss. A
    rank that took a frame as started only when its socket held bytes left it and
    dropped the defect."""
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", HANG_S, raising=False)
    ctx = context(tmp_path)
    go, release = gate(tmp_path)

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        ctx.witness("planted defect")
        frame = encode_frame({"error": None, "store": ctx.store._delta()})
        write_all(WORKER_FD, frame[:9])
        pass_gate(go)
        write_all(WORKER_FD, frame[9:])
        read_exact(WORKER_FD, 1)

    lost: list[None] = []
    real = worker_module._readable

    def wait(sock: Any, timeout_s: float | None) -> bool:
        # Once the loss is found, a wait for the worker lets it write the rest.
        if lost and timeout_s:
            os.write(release, b"x")
        return real(sock, timeout_s)

    def check() -> None:
        lost.append(None)
        lose_rank_1()

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, body, dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.begin(rec)
        came = arrived(workers._socks[0])
        monkeypatch.setattr(ctx.comm, "check_alive", check)
        monkeypatch.setattr(worker_module, "_readable", wait)
        with watchdog(workers.pids[0]) as fired, pytest.raises(PrismError) as raised:
            workers.finish(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)
        os.close(release)

    error = raised.value
    assert (came, type(error), error.message, witnessed(ctx.store), fired) == (
        True,
        RankLost,
        "lost rank 1",
        {(None, True): (1, "planted defect")},
        [],
    )


def test_the_end_leaves_a_stalled_report_at_its_bound_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the worker's phase frame came, a rank is lost, and the worker writes
    the first 9 bytes of its report and stops. The end of the phase leaves the
    worker with no report and no error once its wait passes its bound, 10 s on
    the clock of `Elapsed` after the check that found the loss, half of the 20 s
    that `PRISM_RDZV_TIMEOUT_S` unset gives."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)

    def report() -> dict[str, int]:
        stall()
        return {}

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, report)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.run_phase(ctx, PHASE, rec)
        lose_once_sent(monkeypatch, ctx, workers._socks[0])
        [end] = ctx.deferred_calls
        with monkeypatch.context() as m, watchdog(workers.pids[0]) as fired:
            timed_waits(m, elapsed)
            end()
    finally:
        workers.stop(ctx)

    assert (workers.reports, elapsed.s, fired) == ([None], 10.0, [])


def test_the_end_after_a_loss_waits_for_a_closed_workers_exit_within_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the worker's phase frame came, a rank is lost that the comm met 6 s
    before, and the worker closes its socket in its report and stays alive, as a
    worker stuck in its exit after its socket closed does. The end of the phase
    waits for the worker's exit no longer than the 4 s left of the 10 s that
    every wait for a worker after a loss draws from, polling every 0.25 s on the
    clock of `Elapsed`, and fails the phase with the worker's death worded with
    no exit status."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)

    def report() -> dict[str, int]:
        os.close(WORKER_FD)
        time.sleep(HANG_S)
        return {}

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, report)
    [pid] = workers.pids
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()

    def poll(s: float) -> None:
        elapsed.s += s

    try:
        workers.run_phase(ctx, PHASE, rec)
        [end] = ctx.deferred_calls
        with monkeypatch.context() as m, watchdog(pid):
            m.setattr(ctx.comm, "check_alive", lose_rank_1)
            m.setattr(ctx.comm, "lost_s", lambda: 6.0)
            m.setattr(worker_module, "REAP_POLL_S", 0.25)
            m.setattr(worker_module, "_now", elapsed.now)
            m.setattr(time, "sleep", poll)
            with pytest.raises(PrismError) as raised:
                end()
    finally:
        workers.stop(ctx)

    error = raised.value
    assert (error.kind, error.message, elapsed.s) == (
        ErrorKind.RANK_LOST,
        f"0 (pid {pid}) died with no exit status in phase {PHASE.name}",
        4.0,
    )


def test_a_phase_death_after_a_loss_is_worded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank is lost that the comm met 6 s before, and the worker closes its
    socket in its phase and stays alive, as a worker stuck in its exit after its
    socket closed does. The phase finds it dead, waits for its exit no longer
    than the 4 s left of the 10 s that every wait for a worker after a loss
    draws from, and raises its death worded with no exit status. The end of the
    phase then leaves that worker with no report and raises nothing, so the
    rank's store counts the death as one `unsent` finding."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)

    def body(phase: PhaseSpec, rec: Recorder) -> None:
        os.close(WORKER_FD)
        time.sleep(HANG_S)

    workers = Workers(1, str)
    workers.start(ctx, [PHASE], lambda k: None, body, dict)
    [pid] = workers.pids
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()

    def poll(s: float) -> None:
        elapsed.s += s

    try:
        with monkeypatch.context() as m, watchdog(pid):
            m.setattr(ctx.comm, "check_alive", lose_rank_1)
            m.setattr(ctx.comm, "lost_s", lambda: 6.0)
            m.setattr(worker_module, "REAP_POLL_S", 0.25)
            m.setattr(worker_module, "_now", elapsed.now)
            m.setattr(time, "sleep", poll)
            with pytest.raises(PrismError) as raised:
                workers.run_phase(ctx, PHASE, rec)
            [end] = ctx.deferred_calls
            end()
    finally:
        workers.stop(ctx)

    words = f"0 (pid {pid}) died with no exit status in phase {PHASE.name}"
    unsent = Finding(None, "", "unsent", None, "")
    assert (raised.value.message, workers.reports, elapsed.s) == (words, [None], 4.0)
    assert findings(ctx.store)[0][unsent] == Kept(1, words)


@pytest.mark.parametrize(
    ("watch_hub", "since", "took"),
    [
        pytest.param(False, 0.0, 1.0, id="blocking-lost-now"),
        pytest.param(False, 9.5, 0.5, id="blocking-lost-9.5-s-before"),
        pytest.param(False, 12.0, 0.0, id="blocking-spent"),
        pytest.param(True, 12.0, 0.0, id="hub-spent"),
    ],
)
def test_a_phase_wait_after_a_loss_ends_within_the_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    watch_hub: bool,
    since: float,
    took: float,
) -> None:
    """The comm met a loss `since` seconds before the rank waits for a worker's
    phase frame that never comes. With or without `watch_hub`, the rank checks
    the hub after a wait of `HUB_CHECK_S`, 1 s, or of what is left of the 10 s
    that every wait for a worker after a loss draws from when that is less, on
    the clock of `Elapsed`, and raises the `RankLost` that the check finds."""
    monkeypatch.delenv("PRISM_RDZV_TIMEOUT_S", raising=False)
    ctx = context(tmp_path)
    workers = Workers(1, str, watch_hub=watch_hub)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: time.sleep(HANG_S), dict)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.begin(rec)
        with monkeypatch.context() as m, watchdog(*workers.pids) as fired:
            m.setattr(ctx.comm, "check_alive", lose_rank_1)
            m.setattr(ctx.comm, "lost_s", lambda: since)
            timed_waits(m, elapsed)
            with pytest.raises(PrismError) as raised:
                workers.finish(ctx, PHASE, rec)
    finally:
        workers.stop(ctx)

    error = raised.value
    assert (type(error), error.message, elapsed.s, fired) == (
        RankLost,
        "lost rank 1",
        took,
        [],
    )


def test_ready_carries_what_each_init_returned(tmp_path: Path) -> None:
    """The rank keeps what worker k's `init` returned in `ready`, in worker
    order."""
    ctx = context(tmp_path)
    workers = Workers(2, str)
    try:
        workers.start(ctx, [PHASE], lambda k: {"worker": k}, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert workers.ready == [{"worker": 0}, {"worker": 1}]


def test_a_workers_death_signal_is_sigkill_set_without_loading_libc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each worker reads SIGKILL, 9, as its death signal with PR_GET_PDEATHSIG,
    2 (prctl(2)), while `ctypes.CDLL` (dlopen(3)) and each symbol lookup in
    what it returns (dlsym(3)) raise in any process but the rank's: a worker
    sets its death signal through the prctl(2) that its rank resolved before
    the fork."""
    rank, real = os.getpid(), ctypes.CDLL
    read_death_signal = real(None).prctl

    class Library:
        def __init__(self, lib: ctypes.CDLL) -> None:
            self._lib = lib

        def __getattr__(self, name: str) -> Any:
            if os.getpid() != rank:
                raise OSError(f"dlsym of {name} in a worker")
            return getattr(self._lib, name)

    def cdll(name: str | None) -> Library:
        if os.getpid() != rank:
            raise OSError("dlopen in a worker")
        return Library(real(name))

    def init(k: int) -> dict[str, int]:
        got = ctypes.c_int()
        return {"prctl": read_death_signal(2, ctypes.byref(got)), "signal": got.value}

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    ctx = context(tmp_path)
    workers = Workers(2, str)
    try:
        workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert workers.ready == [{"prctl": 0, "signal": 9}, {"prctl": 0, "signal": 9}]


@contextmanager
def escapes_end() -> Iterator[None]:
    """Run the block, and end any forked child that leaves it, by a return or a
    raise, with exit 79, so a worker that reached the code after `Workers.start`
    dies with exit 79."""
    rank = os.getpid()
    try:
        yield
    finally:
        if os.getpid() != rank:
            os._exit(79)


@pytest.mark.parametrize(
    ("signum", "status"),
    [
        pytest.param(signal.SIGTERM, "signal 15", id="SIGTERM"),
        pytest.param(signal.SIGUSR1, "signal 10", id="SIGUSR1"),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_signal_at_a_workers_fork_takes_its_default_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signum: int, status: str
) -> None:
    """`signum` reaches each worker of a one-rank `ForkedProbe` run right after its
    fork, while the runner's SIGTERM handler, or the test's handler that raises
    `Terminated` on SIGUSR1, is installed: each worker dies by the signal's
    default action, the run fails as `worker 0 (pid N) died with <signal> in
    setup`, and only the rank runs the scenario's release and teardown."""
    rank, real = os.getpid(), os.fork
    ran = tmp_path / "ran"

    def fork() -> int:
        pid = real()
        if pid == 0:
            signal.raise_signal(signum)
        return pid

    def ended(self: ForkedProbe, ctx: RunContext, params: ParamsBase) -> None:
        with ran.open("a") as log:
            log.write("rank\n" if os.getpid() == rank else "worker\n")
        if os.getpid() != rank:
            os._exit(79)
        self._workers.stop(ctx)

    def terminated(signum: int, frame: Any) -> None:
        raise Terminated

    monkeypatch.setitem(REGISTRY, ForkedProbe.name, f"{__name__}:ForkedProbe")
    monkeypatch.setattr(ForkedProbe, "release", ended, raising=False)
    monkeypatch.setattr(ForkedProbe, "teardown", ended)
    monkeypatch.setattr(os, "fork", fork)
    out = tmp_path / "out"
    previous = signal.signal(signal.SIGUSR1, terminated)
    try:
        with escapes_end():
            code = run_job(
                ForkedProbe.name,
                str(tmp_path),
                {},
                out,
                environ={},
                prepare_cache=as_is,
            )
    finally:
        signal.signal(signal.SIGUSR1, previous)
    [path] = out.glob("*.json")
    error = json.loads(path.read_text())["error"]

    assert (code, error["kind"], ran.read_text().splitlines()) == (
        4,
        "rank_lost",
        ["rank", "rank"],
    )
    assert re.fullmatch(
        rf"worker 0 \(pid \d+\) died with {status} in setup; also failed, "
        rf"rank_lost: worker 1 \(pid \d+\) died with {status} in setup",
        error["message"],
    ), error["message"]


@pytest.mark.parametrize("fork", ["forks", "fails"])
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_signals_at_a_fork_wait_until_the_worker_is_in_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fork: str
) -> None:
    """Right after the rank forks its one worker, SIGINT reaches the worker and
    SIGTERM the rank, with SIGUSR2 blocked before `start`: the worker ignores
    SIGINT and runs `init` with only SIGUSR2 blocked, the rank's handler runs once
    the pid that the fork returned is in `pids` and the rank's end of the socket
    pair, itself, is the one socket in its list, open, and the worker's end
    closed, before the rank reads the ready frame, and `start` leaves the rank's
    mask as it found it. When the fork fails after SIGTERM reached the rank, the
    handler runs once both ends are closed and the list is empty."""
    real_fork, real_pair = os.fork, socket.socketpair
    pairs: list[tuple[socket.socket, socket.socket]] = []
    forked: list[int] = []
    seen: list[tuple[list[int], list[socket.socket], list[bool], int]] = []
    workers = Workers(1, str)

    def pair() -> tuple[socket.socket, socket.socket]:
        pairs.append(real_pair())
        return pairs[-1]

    def forking() -> int:
        if fork == "fails":
            signal.raise_signal(signal.SIGTERM)
            raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        pid = real_fork()
        if pid == 0:
            signal.raise_signal(signal.SIGINT)
            return pid
        forked.append(pid)
        signal.raise_signal(signal.SIGTERM)
        return pid

    def handler(signum: int, frame: Any) -> None:
        ends = [end.fileno() >= 0 for end in pairs[0]]
        seen.append(
            (list(workers.pids), list(workers._socks), ends, len(workers.ready))
        )

    def init(k: int) -> dict[str, list[int]]:
        return {"blocked": sorted(signal.pthread_sigmask(signal.SIG_BLOCK, []))}

    monkeypatch.setattr(os, "fork", forking)
    monkeypatch.setattr(socket, "socketpair", pair)
    ctx = context(tmp_path)
    failed = None
    previous = signal.signal(signal.SIGTERM, handler)
    before = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGUSR2])
    try:
        with escapes_end():
            try:
                workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
            except PrismError as err:
                failed = err.message
        after = signal.pthread_sigmask(signal.SIG_SETMASK, before)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)
        signal.signal(signal.SIGTERM, previous)
        workers.stop(ctx)

    expected = {
        "forks": (
            [(forked, [pairs[0][0]], [True, False], 0)],
            [{"blocked": [12]}],
            None,
        ),
        "fails": (
            [([], [], [False, False], 0)],
            [],
            "fork of 0 failed: [Errno 11] Resource temporarily unavailable",
        ),
    }
    assert (seen, workers.ready, failed, after) == (*expected[fork], {12})


@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_handler_set_between_forks_is_reset_in_the_next_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGUSR1 reaches the rank right after it forks worker 0, and the rank's
    handler for it, which runs once worker 0 is in `pids`, sets a handler for
    SIGUSR2. SIGUSR2 then reaches worker 1 right after its fork: worker 1 dies by
    SIGUSR2's default action, so `start` raises `worker 1 (pid N) died with signal
    12 in setup`."""
    rank, real = os.getpid(), os.fork
    forks: list[int] = []

    def late(signum: int, frame: Any) -> None:
        if os.getpid() != rank:
            os._exit(79)

    def sets_late(signum: int, frame: Any) -> None:
        signal.signal(signal.SIGUSR2, late)

    def forking() -> int:
        forks.append(len(forks))
        pid = real()
        if pid and len(forks) == 1:
            signal.raise_signal(signal.SIGUSR1)
        if not pid and len(forks) == 2:
            signal.raise_signal(signal.SIGUSR2)
        return pid

    monkeypatch.setattr(os, "fork", forking)
    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")
    previous = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGUSR2)}
    signal.signal(signal.SIGUSR1, sets_late)
    try:
        with escapes_end(), pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, dict)
    finally:
        for sig, action in previous.items():
            signal.signal(sig, action)
        workers.stop(ctx)

    assert raised.value.kind is ErrorKind.RANK_LOST
    assert re.fullmatch(
        r"worker 1 \(pid \d+\) died with signal 12 in setup", raised.value.message
    ), raised.value.message


@pytest.mark.parametrize(
    ("plant", "status"),
    [
        pytest.param("raise", "exit 1", id="raise"),
        pytest.param("return", "exit 0", id="return"),
        pytest.param(Terminated(), "exit 1", id="fork-returns-terminated"),
        pytest.param(
            OSError(errno.EIO, "planted"), "exit 1", id="fork-returns-oserror"
        ),
    ],
)
def test_a_worker_that_raises_or_returns_never_runs_the_code_after_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: str | BaseException,
    status: str,
) -> None:
    """The worker's end of its socket pair raises on `fileno` in the worker, before
    its setup, `_work` returns at once, or a profile function that the worker
    inherits from the rank raises `Terminated`, as the runner's SIGTERM handler
    does, or an `OSError`, as a failed fork does in the rank, where the call to
    `os.fork` returns in the worker: the worker exits, and `start` raises `worker
    0 (pid N) died with <status> in setup`, while no worker runs the code after
    `start`."""
    rank, real_fork = os.getpid(), os.fork
    if plant == "raise":
        real = socket.socketpair

        class Planted(socket.socket):
            def fileno(self) -> int:
                if os.getpid() != rank:
                    raise RuntimeError("planted in the worker")
                return super().fileno()

        def pair() -> tuple[socket.socket, socket.socket]:
            mine, theirs = real()
            return mine, Planted(fileno=theirs.detach())

        monkeypatch.setattr(socket, "socketpair", pair)
    elif plant == "return":
        monkeypatch.setattr(worker_module, "_work", lambda *args: 0)

    def profile(frame: Any, event: str, arg: Any) -> None:
        if event == "c_return" and arg is real_fork and os.getpid() != rank:
            assert isinstance(plant, BaseException)
            raise plant

    ctx = context(tmp_path)
    workers = Workers(1, lambda k: f"worker {k}")
    try:
        with escapes_end(), pytest.raises(PrismError) as raised:
            if isinstance(plant, BaseException):
                sys.setprofile(profile)
            try:
                workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, dict)
            finally:
                sys.setprofile(None)
    finally:
        workers.stop(ctx)

    assert raised.value.kind is ErrorKind.RANK_LOST
    assert re.fullmatch(
        rf"worker 0 \(pid \d+\) died with {status} in setup", raised.value.message
    ), raised.value.message


def stop_here() -> None:
    """Stop this process with SIGSTOP, which no mask or handler holds back."""
    os.kill(os.getpid(), signal.SIGSTOP)


class Poll:
    """A poll(2) object, as `select.poll` gives it, whose waits go through `wait`,
    called with the real poll object and each wait's timeout in ms."""

    def __init__(self, wait: Callable[[Any, float], list[tuple[int, int]]]) -> None:
        self._poll = select.poll()
        self._wait = wait

    def register(self, fd: Any, mask: int) -> None:
        self._poll.register(fd, mask)

    def unregister(self, fd: Any) -> None:
        self._poll.unregister(fd)

    def poll(self, timeout_ms: float) -> list[tuple[int, int]]:
        return self._wait(self._poll, timeout_ms)


class SetupClock:
    """Stands in for `_now`, `time`, and `select` in workers.py, so that a setup
    deadline passes at once and at its exact time: the clock starts at 0 and
    moves by each sleep, which also waits that long, and by the timeout of each
    poll(2) wait that finds nothing to read, which returns at once."""

    POLLIN = select.POLLIN

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 0.0
        monkeypatch.setattr(worker_module, "_now", lambda: self.now)
        monkeypatch.setattr(worker_module, "time", self)
        monkeypatch.setattr(worker_module, "select", self)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)
        self.now += seconds

    def poll(self) -> Poll:
        def wait(real: Any, timeout_ms: float) -> list[tuple[int, int]]:
            ready: list[tuple[int, int]] = real.poll(0)
            if not ready and timeout_ms:
                self.now += timeout_ms / 1000
            return ready

        return Poll(wait)


@pytest.mark.parametrize(
    ("plant", "how", "gone"),
    [
        pytest.param("open", "signal 9", True, id="open"),
        pytest.param("partial", "signal 9", True, id="partial"),
        pytest.param("closed", "signal 9", True, id="closed"),
        pytest.param("unkilled", "no exit status", False, id="unkilled"),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_worker_unready_at_the_setup_deadline_is_killed_in_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant: str, how: str, gone: bool
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 0.2 on a `SetupClock`, worker 0 stops right
    after its fork, its socket open, stops once its `init` wrote the first 3
    bytes of a frame, or stops once its `init` closed its socket, while worker 1
    judges a read wrong and sends its ready frame, which the rank reads before
    the deadline: the rank kills worker 0 at the deadline, 0.2 s after `start`
    began, or within one `REAP_POLL_S` after it, when it waited there for the
    exit of the worker whose socket closed, reaps it, and raises `worker 0 (pid
    N) died with signal 9 in setup` once it has taken worker 1's finding, so the
    test's watchdog, which would kill worker 0 after `HANG_S`, never fires. When
    the test drops the rank's SIGKILL to the stopped worker 0, which then lives
    on as a worker that a SIGKILL cannot end yet does, the rank waits `REAP_S`,
    here 0.1 s, from the kill and raises with `no exit status` in place of the
    signal, leaving the worker unreaped for `stop`."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.2")
    clock = SetupClock(monkeypatch)
    real_fork, real_pair, real_kill = os.fork, socket.socketpair, os.kill
    pairs: list[tuple[socket.socket, socket.socket]] = []
    missed: list[int] = []
    killed: list[float] = []
    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")

    def pair() -> tuple[socket.socket, socket.socket]:
        pairs.append(real_pair())
        return pairs[-1]

    def forking() -> int:
        k = len(workers.pids)
        pid = real_fork()
        if not pid and k == 0 and plant in ("open", "unkilled"):
            stop_here()
        if pid and k == 1:
            # So that the rank's first look reads worker 1's ready frame, and worker
            # 0's first bytes or the end of its socket.
            sent = [pairs[1][0]]
            if plant in ("partial", "closed"):
                sent.append(pairs[0][0])
            for end in sent:
                assert select.select([end], [], [], HANG_S)[0], "nothing came"
        return pid

    def init(k: int) -> None:
        if k == 1:
            read_bad(ctx, "setup", 1)
        elif plant == "partial":
            write_all(WORKER_FD, encode_frame({"ready": None})[:3])
            stop_here()
        elif plant == "closed":
            os.close(WORKER_FD)
            stop_here()

    def kill(pid: int, sig: int) -> None:
        if pid in workers.pids[:1]:
            killed.append(clock.now)
            if plant == "unkilled" and not missed:
                missed.append(sig)
                return
        real_kill(pid, sig)

    fired: list[None] = []

    def watchdog() -> None:
        fired.append(None)
        real_kill(workers.pids[0], signal.SIGKILL)

    monkeypatch.setattr(os, "fork", forking)
    monkeypatch.setattr(socket, "socketpair", pair)
    timer = threading.Timer(HANG_S, watchdog)
    timer.start()
    try:
        with monkeypatch.context() as m, escapes_end():
            m.setattr(os, "kill", kill)
            if plant == "unkilled":
                m.setattr(worker_module, "REAP_S", 0.1)
            with pytest.raises(PrismError) as raised:
                workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
        raised_at = clock.now
        reaped_by_start = reaped(workers.pids[0])
    finally:
        timer.cancel()
        workers.stop(ctx)

    assert (raised.value.kind, reaped_by_start, fired, missed) == (
        ErrorKind.RANK_LOST,
        gone,
        [],
        [] if gone else [signal.SIGKILL],
    )
    assert 0.2 <= killed[0] <= 0.2 + worker_module.REAP_POLL_S + 1e-9, killed
    if not gone:
        assert 0.1 <= raised_at - killed[0] <= 0.1 + worker_module.REAP_POLL_S + 1e-9
    assert re.fullmatch(
        rf"worker 0 \(pid \d+\) died with {how} in setup", raised.value.message
    ), raised.value.message
    own, named = held(bad_read("setup", 1))
    own[Finding(None, "", "unsent", None, "")] = Kept(1, raised.value.message)
    assert findings(ctx.store) == (own, named)


@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_every_unready_worker_is_killed_before_the_rank_waits_for_an_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 0.2 and `REAP_S` 0.1 on a `SetupClock`, both
    workers stop right after their forks, and the test drops the rank's SIGKILL to
    each, so neither exits: the rank gives both their SIGKILL at the deadline,
    0.2 s after `start` began, before it waits for any exit, and raises 0.1 s
    after them with `no exit status` for each, so the test's watchdog, which
    would kill both after `HANG_S`, never fires. Reaping worker 0 before killing
    worker 1 would kill worker 1 only 0.1 s later and raise 0.2 s after the
    deadline."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.2")
    monkeypatch.setattr(worker_module, "REAP_S", 0.1)
    clock = SetupClock(monkeypatch)
    real_fork, real_kill = os.fork, os.kill
    killed: list[float] = []
    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")

    def forking() -> int:
        pid = real_fork()
        if not pid:
            stop_here()
        return pid

    def kill(pid: int, sig: int) -> None:
        if sig != signal.SIGKILL or pid not in workers.pids:
            real_kill(pid, sig)
            return
        killed.append(clock.now)

    fired: list[None] = []

    def watchdog() -> None:
        fired.append(None)
        for pid in workers.pids:
            real_kill(pid, signal.SIGKILL)

    monkeypatch.setattr(os, "fork", forking)
    timer = threading.Timer(HANG_S, watchdog)
    timer.start()
    try:
        with monkeypatch.context() as m, escapes_end():
            m.setattr(os, "kill", kill)
            with pytest.raises(PrismError) as raised:
                workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, dict)
        raised_at = clock.now
    finally:
        timer.cancel()
        workers.stop(ctx)

    assert (killed, fired) == ([0.2, 0.2], [])
    assert 0.3 <= raised_at <= 0.3 + worker_module.REAP_POLL_S + 1e-9, raised_at
    assert re.fullmatch(
        r"worker 0 \(pid \d+\) died with no exit status in setup; also failed, "
        r"rank_lost: worker 1 \(pid \d+\) died with no exit status in setup",
        raised.value.message,
    ), raised.value.message


@pytest.mark.parametrize("late", ["buffered", "at-the-kill"])
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_ready_frame_sent_after_the_setup_deadline_is_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 0.2 on a `SetupClock`, each worker's `init`
    waits at a gate. Worker 0 passes its gate once the rank's clock is past the
    deadline, before the rank first looks at its socket, and its ready frame is
    in its socket when the rank looks. Or worker 1 passes its gate when the rank
    kills worker 0, after the rank found both unready at the deadline, and its
    ready frame is in its socket before the rank waits for any exit. Either way
    the frame is late: the rank kills both workers and raises `worker 0 (pid N)
    died with signal 9 in setup; also failed, rank_lost: worker 1 (pid M) died
    with signal 9 in setup`, and the test's watchdog, which would kill both after
    `HANG_S`, never fires."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.2")
    clock = SetupClock(monkeypatch)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    gates = [gate(tmp_path / "a"), gate(tmp_path / "b")]
    real_fork, real_pair, real_kill = os.fork, socket.socketpair, os.kill
    pairs: list[tuple[socket.socket, socket.socket]] = []
    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")

    def pair() -> tuple[socket.socket, socket.socket]:
        pairs.append(real_pair())
        return pairs[-1]

    def let_go(k: int) -> None:
        os.write(gates[k][1], b"g")
        assert select.select([pairs[k][0]], [], [], HANG_S)[0], f"no frame of {k}"

    def forking() -> int:
        pid = real_fork()
        if pid and len(workers.pids) == 1 and late == "buffered":
            clock.now = 1.0
            let_go(0)
        return pid

    def kill(pid: int, sig: int) -> None:
        if late == "at-the-kill" and workers.pids[:1] == [pid]:
            let_go(1)
        real_kill(pid, sig)

    fired: list[None] = []

    def watchdog() -> None:
        fired.append(None)
        for pid in workers.pids:
            real_kill(pid, signal.SIGKILL)

    monkeypatch.setattr(os, "fork", forking)
    monkeypatch.setattr(socket, "socketpair", pair)
    timer = threading.Timer(HANG_S, watchdog)
    timer.start()
    try:
        with monkeypatch.context() as m, escapes_end():
            m.setattr(os, "kill", kill)
            with pytest.raises(PrismError) as raised:
                workers.start(
                    ctx,
                    [PHASE],
                    lambda k: pass_gate(gates[k][0]),
                    lambda p, r: None,
                    dict,
                )
    finally:
        timer.cancel()
        workers.stop(ctx)
        for _, opened in gates:
            os.close(opened)

    assert (raised.value.kind, fired) == (ErrorKind.RANK_LOST, [])
    assert re.fullmatch(
        r"worker 0 \(pid \d+\) died with signal 9 in setup; also failed, rank_lost: "
        r"worker 1 \(pid \d+\) died with signal 9 in setup",
        raised.value.message,
    ), raised.value.message


@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_ready_frame_that_ends_past_the_setup_deadline_is_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 0.2 on a `SetupClock`, the one worker's `init`
    judges a read wrong, and the worker writes the 8-byte prefix of its ready
    frame, then the rest once the rank has read the prefix and the rank's clock
    reads 1.0, past the deadline, so the rank's read takes the rest in the same
    call: the frame ended past the deadline, so the rank kills the worker, raises
    `worker 0 (pid N) died with signal 9 in setup`, and keeps only the finding of
    the death, since the late frame's finding is lost with the worker."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.2")
    clock = SetupClock(monkeypatch)
    fifo, opened = gate(tmp_path)
    rank = os.getpid()
    real_fork, real_pair, real_write = os.fork, socket.socketpair, write_all
    ends: list[socket.socket] = []
    ctx = context(tmp_path)
    workers = Workers(1, lambda k: f"worker {k}")

    class Late(socket.socket):
        def recv_into(self, buffer: Any, nbytes: int = 0, flags: int = 0) -> int:
            got = super().recv_into(buffer, nbytes, flags)
            if clock.now < 1.0:
                clock.now = 1.0
                os.write(opened, b"g")
                assert select.select([self], [], [], HANG_S)[0], "no rest came"
            return got

    def pair() -> tuple[socket.socket, socket.socket]:
        mine, theirs = real_pair()
        ends.append(Late(fileno=mine.detach()))
        return ends[-1], theirs

    def forking() -> int:
        pid = real_fork()
        if pid:
            assert select.select(ends, [], [], HANG_S)[0], "no prefix came"
        return pid

    def split(fd: int, data: bytes) -> None:
        if os.getpid() != rank:
            real_write(fd, data[:8])
            pass_gate(fifo)
            data = data[8:]
        real_write(fd, data)

    monkeypatch.setattr(socket, "socketpair", pair)
    monkeypatch.setattr(os, "fork", forking)
    monkeypatch.setattr(worker_module, "write_all", split)
    try:
        with pytest.raises(PrismError) as raised, escapes_end():
            workers.start(
                ctx, [PHASE], partial(read_bad, ctx, "setup"), lambda p, r: None, dict
            )
    finally:
        workers.stop(ctx)
        os.close(opened)

    assert raised.value.kind is ErrorKind.RANK_LOST
    assert re.fullmatch(
        r"worker 0 \(pid \d+\) died with signal 9 in setup", raised.value.message
    ), raised.value.message
    unsent = Finding(None, "", "unsent", None, "")
    assert findings(ctx.store) == ({unsent: Kept(1, raised.value.message)}, {})


def test_a_setup_deadline_longer_than_a_poll_can_wait_sets_up_a_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 3000000, longer than the 2**31 - 1 ms that
    poll(2) can wait, the rank's first wait for the one worker's ready frame
    comes back empty, and only then does the worker's `init` pass its gate: the
    rank waits again, each wait asking for no longer than poll(2) takes, the
    frame comes, and `start` keeps what `init` returned. The first two waits
    each ask for `MAX_WAIT_S`, 10**9 ms. The worker runs no phase, so it exits once
    it has sent the frame, and a rank that stopped waiting after the empty wait
    would raise its exit in setup."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "3000000")
    fifo, opened = gate(tmp_path)
    waits: list[float] = []

    def empty_first(real: Any, timeout_ms: float) -> list[tuple[int, int]]:
        waits.append(timeout_ms)
        if len(waits) == 1:
            os.write(opened, b"g")
            return []
        ready: list[tuple[int, int]] = real.poll(timeout_ms)
        return ready

    def init(k: int) -> dict[str, int]:
        pass_gate(fifo)
        return {"worker": k}

    polls = SimpleNamespace(poll=lambda: Poll(empty_first), POLLIN=select.POLLIN)
    monkeypatch.setattr(worker_module, "select", polls)
    ctx = context(tmp_path)
    workers = Workers(1, str)
    try:
        workers.start(ctx, [], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)
        os.close(opened)

    assert (workers.ready, waits[:2]) == ([{"worker": 0}], [10**9, 10**9])


def test_an_infinite_setup_deadline_is_refused_before_any_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` inf, `start` raises `ContextConflict` with the
    words of `connect` before it forks any worker."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "inf")
    ctx = context(tmp_path)
    workers = Workers(1, str)
    try:
        with pytest.raises(ContextConflict) as raised:
            workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert (raised.value.message, forked) == (
        "PRISM_RDZV_TIMEOUT_S='inf' is not a positive number of seconds",
        [],
    )


@pytest.mark.integration
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_worker_stopped_at_its_fork_fails_setup_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a two-rank `ForkedProbe` run with `PRISM_RDZV_TIMEOUT_S` 2, rank 0's
    worker 0 stops right after its fork: rank 0 kills it at the setup deadline,
    both ranks exit 4, and the record fails with `worker 0 (pid N) died with
    signal 9 in setup` and a setup stage of at least the 2 s deadline and under
    the deadline and `REAP_S` together. The stopped worker first sets SIGKILL
    as its death signal, so it dies with rank 0 when rank 0 never kills it, and
    holds no inherited fd, such as the test run's output, past the test. It
    runs rank processes, so it is an integration test."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "2")
    real = os.fork
    stopped: list[int] = []

    def forking() -> int:
        first = threading.current_thread().name == "rank0" and not stopped
        prctl = ctypes.CDLL(None).prctl
        pid = real()
        if first:
            if not pid:
                prctl(worker_module._PR_SET_PDEATHSIG, signal.SIGKILL)
                stop_here()
            stopped.append(pid)
        return pid

    monkeypatch.setattr(os, "fork", forking)
    codes, record = run_forked(tmp_path, monkeypatch, 2)

    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        "rank_lost",
        0,
    )
    assert re.fullmatch(
        r"worker 0 \(pid \d+\) died with signal 9 in setup",
        record["error"]["message"],
    ), record["error"]["message"]
    assert 2e9 <= record["setup_ns"] < 7e9, record["setup_ns"]


def test_init_failure_keeps_its_cause(tmp_path: Path) -> None:
    """Worker 1's `init` raises an `IoError`, which the rank raises with its kind
    and words, naming the worker."""

    def init(k: int) -> None:
        if k == 1:
            raise IoError("connect to /w/db raised disk I/O error")

    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")
    try:
        with pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.IO_ERROR,
        "worker 1: connect to /w/db raised disk I/O error",
    )


@pytest.mark.parametrize(
    ("dies", "kind", "words"),
    [
        pytest.param(
            False, ErrorKind.IO_ERROR, "worker 0: planted in worker 0", id="raises"
        ),
        pytest.param(
            True,
            ErrorKind.RANK_LOST,
            r"worker 0 \(pid \d+\) died with signal 9 in setup",
            id="dies",
        ),
    ],
)
def test_setup_takes_every_ready_frame_before_raising(
    tmp_path: Path, dies: bool, kind: ErrorKind, words: str
) -> None:
    """Worker 0's `init` raises, or worker 0 dies in it, and worker 1's records a
    finding: `start` raises worker 0's failure once it has taken worker 1's
    finding from its ready frame. Raising at worker 0's frame, or at the end of
    its socket, would leave worker 1's frame unread. A death also counts its
    `unsent` finding."""
    ctx = context(tmp_path)

    def init(k: int) -> None:
        if k == 0:
            if dies:
                die()
            raise IoError("planted in worker 0")
        read_bad(ctx, "setup", 1)

    workers = Workers(2, lambda k: f"worker {k}")
    try:
        with pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert raised.value.kind is kind
    assert re.fullmatch(words, raised.value.message), raised.value.message
    own, named = held(bad_read("setup", 1))
    if dies:
        own[Finding(None, "", "unsent", None, "")] = Kept(1, raised.value.message)
    assert findings(ctx.store) == (own, named)


@pytest.mark.parametrize(
    ("call", "code", "note"),
    [
        pytest.param(
            "fork",
            errno.EAGAIN,
            "io_error: fork of worker 2 failed: [Errno 11] Resource temporarily "
            "unavailable",
            id="fork",
        ),
        pytest.param(
            "socketpair",
            errno.EMFILE,
            "scenario_error: socket of worker 2 failed: [Errno 24] Too many open "
            "files; EMFILE: the client ran out of file descriptors, a client limit "
            "and not a storage error; raise RLIMIT_NOFILE or fs.file-max",
            id="socketpair",
        ),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_failed_fork_follows_the_forked_workers_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, code: int, note: str
) -> None:
    """The fork of worker 2 of 3, or its socket pair, fails after worker 0's
    `init` judged a read wrong and worker 1's raised: `start` takes worker 0's
    finding from its ready frame and raises worker 1's error with the failed
    fork after it, an EMFILE as the client limit it is."""
    ctx = context(tmp_path)
    module = os if call == "fork" else socket
    real = getattr(module, call)
    made: list[None] = []

    def failing(*args: Any) -> Any:
        made.append(None)
        if len(made) == 3:
            raise OSError(code, os.strerror(code))
        return real(*args)

    monkeypatch.setattr(module, call, failing)

    def init(k: int) -> None:
        if k == 0:
            read_bad(ctx, "setup", 0)
        else:
            raise IoError("planted in worker 1")

    workers = Workers(3, lambda k: f"worker {k}")
    try:
        with pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert (raised.value.kind, raised.value.message) == (
        ErrorKind.IO_ERROR,
        f"worker 1: planted in worker 1; also failed, {note}",
    )
    assert findings(ctx.store) == held(bad_read("setup", 0))


@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_full_fd_table_after_a_fork_keeps_the_forked_workers_frames(
    tmp_path: Path,
) -> None:
    """In a child that the test forks, with a soft `RLIMIT_NOFILE` 32 above its
    highest fd, worker 0's `init` judges a read wrong, and once its ready frame
    is in the rank's socket every free fd is taken, so the socket pair of worker
    1 fails with EMFILE: `start` takes worker 0's finding from its ready frame
    and raises the failed socket pair as the client limit it is."""

    def full_table() -> list[object]:
        fds = [int(fd) for fd in os.listdir("/proc/self/fd")]
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(fds) + 32, hard))
        ctx = context(tmp_path)
        workers = Workers(2, lambda k: f"worker {k}")
        real_pair = socket.socketpair
        pairs: list[tuple[socket.socket, socket.socket]] = []
        taken: list[int] = []

        def pair() -> tuple[socket.socket, socket.socket]:
            if pairs:
                assert select.select([pairs[0][0]], [], [], HANG_S)[0], "no frame"
                with suppress(OSError):
                    while True:
                        taken.append(os.open(os.devnull, os.O_RDONLY))
            pairs.append(real_pair())
            return pairs[-1]

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(socket, "socketpair", pair)
                init = partial(read_bad, ctx, "setup")
                workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
            ended = ["returned"]
        except Exception as err:  # noqa: BLE001, the test compares what it raised
            ended = [type(err).__name__, str(err)]
        finally:
            for fd in taken:
                os.close(fd)
            workers.stop(ctx)
        return [*ended, ctx.store.doc()]

    bad = "worker 0 read bad bytes"
    assert in_fork(full_table) == [
        "PrismError",
        (
            "socket of worker 1 failed: [Errno 24] Too many open files; EMFILE: the "
            "client ran out of file descriptors, a client limit and not a storage "
            "error; raise RLIMIT_NOFILE or fs.file-max"
        ),
        [
            [None, None, "setup", "judged", None, "", "files", "", 1, ""],
            [None, None, "setup", "read", None, "", "files", "", 1, ""],
            [None, None, "setup", "wrong", None, "", "files", "", 1, bad],
        ],
    ]


@pytest.mark.parametrize(
    ("dies", "kind", "words"),
    [
        pytest.param(
            True,
            ErrorKind.RANK_LOST,
            r"worker 0 \(pid \d+\) died with signal 9 in setup; also failed, io_error: "
            r"fork of worker 1 failed: \[Errno 11\] Resource temporarily unavailable",
            id="dies",
        ),
        pytest.param(
            False,
            ErrorKind.IO_ERROR,
            r"fork of worker 1 failed: \[Errno 11\] Resource temporarily unavailable; "
            r"also failed, missing_dependency: worker 0: planted skip in worker 0",
            id="skips",
        ),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_failed_fork_takes_the_index_of_the_worker_it_did_not_fork(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dies: bool,
    kind: ErrorKind,
    words: str,
) -> None:
    """The fork of worker 1 of 2 fails after worker 0 died in its `init`, or after
    worker 0's `init` lacked a requirement: the failed fork is a failure under
    worker 1's index, so worker 0's death leads it and it leads worker 0's
    skip."""
    real = os.fork
    made: list[None] = []

    def fork() -> int:
        made.append(None)
        if len(made) == 2:
            raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        return real()

    monkeypatch.setattr(os, "fork", fork)

    def init(k: int) -> None:
        if dies:
            die()
        raise RequirementMissing("planted skip in worker 0")

    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}")
    try:
        with pytest.raises(PrismError) as raised:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
    finally:
        workers.stop(ctx)

    assert raised.value.kind is kind
    assert re.fullmatch(words, raised.value.message), raised.value.message


class ForkedProbe:
    """Two workers per rank, forked in setup, which each time one empty op of one
    phase. On job rank `holder`, worker 0's `init` raises `IoError` when `fails`,
    worker `finder`'s judges one read wrong when `finds`, and worker 1 dies in
    its `init` when `dies`. With `ends_badly`, worker 1 of rank `holder` dies in
    the phase and worker 0 defers the close of an fd that is not open. Job rank
    `skips`, when set, lacks a requirement in setup before it forks."""

    name: ClassVar[str] = "test.forked_probe"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one probe", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    holder: ClassVar[int] = 0
    fails: ClassVar[bool] = False
    finds: ClassVar[bool] = False
    finder: ClassVar[int] = 1
    dies: ClassVar[bool] = False
    ends_badly: ClassVar[bool] = False
    skips: ClassVar[int | None] = None

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("probe", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self._workers = Workers(2, lambda k: f"worker {k}")
        if ctx.rank.rank == self.skips:
            raise RequirementMissing(f"planted skip on rank {self.skips}")
        init = partial(self._init, ctx)
        body = partial(self._body, ctx)
        self._workers.start(ctx, self.phases(params), init, body, dict)

    def _init(self, ctx: RunContext, k: int) -> None:
        self._k = k
        if ctx.rank.rank != self.holder:
            return
        if k == 0 and self.fails:
            raise IoError("planted in worker 0")
        if k == self.finder and self.finds:
            read_bad(ctx, "setup", k)
        if k == 1 and self.dies:
            die()

    def _body(self, ctx: RunContext, phase: PhaseSpec, rec: Recorder) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == self.holder and self.ends_badly:
            if self._k == 1:
                die()
            ctx.defer_close(1 << 20)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        self._workers.run_phase(ctx, phase, rec)

    def verify(self, ctx: RunContext, params: ParamsBase) -> Json:
        return None

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self._workers.stop(ctx)


def run_forked(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    holder: int = 0,
    fails: bool = False,
    finds: bool = False,
    finder: int = 1,
    dies: bool = False,
    skips: int | None = None,
    ends_badly: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    """Run `ForkedProbe` under `root` with what it plants on rank `holder` and rank
    `skips`, on one thread rank, or on `world` process ranks when there is more
    than one, and return each rank's exit code in rank order and the record."""
    monkeypatch.setitem(REGISTRY, ForkedProbe.name, f"{__name__}:ForkedProbe")
    monkeypatch.setattr(ForkedProbe, "holder", holder)
    monkeypatch.setattr(ForkedProbe, "fails", fails)
    monkeypatch.setattr(ForkedProbe, "finds", finds)
    monkeypatch.setattr(ForkedProbe, "finder", finder)
    monkeypatch.setattr(ForkedProbe, "dies", dies)
    monkeypatch.setattr(ForkedProbe, "skips", skips)
    monkeypatch.setattr(ForkedProbe, "ends_badly", ends_badly)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(world),
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            ForkedProbe.name, str(root), {}, out, environ=environ, prepare_cache=as_is
        )

    codes = (run_process_ranks if world > 1 else run_thread_ranks)(world, rank_main)
    [path] = out.glob("*.json")
    return [codes[r] for r in sorted(codes)], json.loads(path.read_text())


def forked_verdict(root: Path, world: int, records: list[dict[str, Any]]) -> str:
    """Return the verdict of a plan of one `ForkedProbe` job on `world` ranks, with
    no criteria, on `records`, the records of its attempts."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one job",
            "targets": {"target": str(root)},
            "jobs": [
                {
                    "name": "job",
                    "scenario": ForkedProbe.name,
                    "target": "target",
                    "ranks": world,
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


@pytest.mark.parametrize(
    ("world", "holder"),
    [
        (1, 0),
        pytest.param(3, 0, marks=pytest.mark.integration),
        pytest.param(3, 1, marks=pytest.mark.integration),
    ],
)
def test_a_workers_setup_finding_leads_another_workers_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: int, holder: int
) -> None:
    """On rank `holder`, worker 0's `init` raises and worker 1's judges a read
    wrong: the record leads with worker 1's wrong data as `verify_mismatch`,
    naming that rank, with worker 0's error after it, every rank exits 4, and a
    healthy retry leaves the plan failed. The cases of 3 ranks run rank
    processes, so they are integration tests."""
    codes, record = run_forked(
        tmp_path / "a", monkeypatch, world, holder, fails=True, finds=True
    )
    _, retry = run_forked(tmp_path / "b", monkeypatch, world)

    assert (codes, record["error"]) == (
        [4] * world,
        {
            "kind": "verify_mismatch",
            "message": f"worker 1 read bad bytes; rank {holder} also failed, "
            "io_error: worker 0: planted in worker 0",
            "rank": holder,
            "capability": None,
        },
    )
    assert (retry["status"], forked_verdict(tmp_path, world, [record, retry])) == (
        "ok",
        "fail",
    )


@pytest.mark.integration
@pytest.mark.parametrize("holder", [0, 1])
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_workers_setup_finding_outlives_a_failed_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: int
) -> None:
    """On rank `holder` of 3, worker 0's `init` judges a read wrong and the fork of
    worker 1 fails: the record leads with worker 0's wrong data as
    `verify_mismatch` naming that rank, with the failed fork after it, every rank
    exits 4, and a healthy retry leaves the plan failed. It runs rank
    processes, so it is an integration test."""
    real = os.fork
    forks: list[None] = []

    def fork() -> int:
        if threading.current_thread().name == f"rank{holder}":
            forks.append(None)
            if len(forks) == 2:
                raise OSError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        return real()

    with monkeypatch.context() as patched:
        patched.setattr(os, "fork", fork)
        codes, record = run_forked(
            tmp_path / "a", monkeypatch, 3, holder, finds=True, finder=0
        )
    _, retry = run_forked(tmp_path / "b", monkeypatch, 3)

    assert (codes, record["error"]) == (
        [4, 4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"worker 0 read bad bytes; rank {holder} also failed, "
            "io_error: fork of worker 1 failed: [Errno 11] Resource temporarily "
            "unavailable",
            "rank": holder,
            "capability": None,
        },
    )
    assert (retry["status"], forked_verdict(tmp_path, 3, [record, retry])) == (
        "ok",
        "fail",
    )


@pytest.mark.parametrize(
    ("fails", "finds", "error"),
    [
        pytest.param(False, False, None, id="healthy"),
        pytest.param(
            True,
            False,
            {
                "kind": "io_error",
                "message": "worker 0: planted in worker 0",
                "rank": 0,
                "capability": None,
            },
            id="failure-alone",
        ),
    ],
)
def test_a_workers_setup_without_a_finding_ends_without_a_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fails: bool,
    finds: bool,
    error: dict[str, Any] | None,
) -> None:
    """With no finding, the run ends ok, or with worker 0's own error when its
    `init` raised, and never as `verify_mismatch`."""
    codes, record = run_forked(tmp_path, monkeypatch, 1, fails=fails, finds=finds)

    assert (codes, record["error"]) == ([4 if fails else 0], error)


@pytest.mark.integration
@pytest.mark.parametrize(("skips", "holder"), [(0, 1), (1, 0)])
def test_a_ranks_dead_worker_leads_another_ranks_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skips: int, holder: int
) -> None:
    """Rank `skips` lacks a requirement in setup while worker 1 of rank `holder`
    dies in its `init`: in either rank order the record leads with the death, as
    `rank_lost` naming rank `holder`, with the skip after it, and every rank exits
    4. It runs rank processes, so it is an integration test."""
    codes, record = run_forked(tmp_path, monkeypatch, 2, holder, dies=True, skips=skips)

    error = record["error"]
    pattern = (
        rf"worker 1 \(pid \d+\) died with signal 9 in setup; rank {skips} also "
        f"failed, missing_dependency: planted skip on rank {skips}"
    )
    assert (codes, record["status"], error["kind"], error["rank"]) == (
        [4, 4],
        "failed",
        "rank_lost",
        holder,
    )
    assert re.fullmatch(pattern, error["message"]), error["message"]


@pytest.mark.parametrize(
    ("world", "holder"),
    [(1, 0), pytest.param(3, 1, marks=pytest.mark.integration)],
)
def test_a_phase_death_beside_a_failed_close_is_named_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: int, holder: int
) -> None:
    """On rank `holder`, worker 1 dies in the phase and worker 0's deferred close
    fails: the record names the death once, followed by the failed close, which
    makes the run an `io_error` as a failed close does, and every rank exits 4.
    The case of 3 ranks runs rank processes, so it is an integration test."""
    codes, record = run_forked(tmp_path, monkeypatch, world, holder, ends_badly=True)

    error = record["error"]
    assert (codes, error["kind"], error["rank"]) == ([4] * world, "io_error", holder)
    assert re.fullmatch(
        r"worker 1 \(pid \d+\) died with signal 9 in phase probe; worker 0: close of "
        r"fd 1048576 raised EBADF",
        error["message"],
    ), error["message"]


class FindingThenLoss:
    """Job rank 1 forks two workers in setup and the other ranks fork none. Each
    rank times one phase `probe` of one empty op, which on rank 1 each worker
    runs. Unless `healthy`, rank 1's worker 1 judges a read of the phase wrong, so
    its phase frame carries the wrong data, and dies in its report, worker 0
    stays in its phase until the rank stops it, and rank 2 leaves the run, as a
    killed process does, once worker 1's phase frame has reached rank 1, which
    rank 1 tells it by one byte on the pipe `reached`. So rank 1 finds the loss
    while it waits for worker 0."""

    name: ClassVar[str] = "test.finding_then_loss"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one probe", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    healthy: ClassVar[bool] = False
    gate: ClassVar[Path] = Path()
    """The FIFO at which worker 0 of rank 1 waits in its phase."""
    reached: ClassVar[tuple[int, int]] = (-1, -1)
    """The read and write ends of the pipe from rank 1 to rank 2."""

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("probe", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        self._workers: Workers | None = None
        if ctx.rank.rank != 1:
            return
        self._workers = Workers(2, lambda k: f"worker {k}")
        body = partial(self._body, ctx)
        self._workers.start(ctx, self.phases(params), self._init, body, self._report)

    def _init(self, k: int) -> None:
        self._k = k

    def _body(self, ctx: RunContext, phase: PhaseSpec, rec: Recorder) -> None:
        with rec.op(0):
            pass
        if self.healthy:
            return
        if self._k == 1:
            read_bad(ctx, phase.name, 1)
        else:
            pass_gate(self.gate)

    def _report(self) -> dict[str, Any]:
        if self._k == 1 and not self.healthy:
            die()
        return {}

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        if self._workers is not None:
            self._workers.begin(rec)
            if not self.healthy:
                sock = self._workers._socks[1]
                assert select.select([sock], [], [], HANG_S)[0], "worker 1 sent none"
                os.write(self.reached[1], b"r")
            self._workers.finish(ctx, phase, rec)
            return
        with rec.op(0):
            pass
        if ctx.rank.rank == 2 and not self.healthy:
            assert select.select([self.reached[0]], [], [], HANG_S)[0], "rank 1 hung"
            drop_rank(ctx.comm)

    def verify(self, ctx: RunContext, params: ParamsBase) -> Json:
        return None

    def release(self, ctx: RunContext, params: ParamsBase) -> None:
        if self._workers is not None:
            self._workers.stop(ctx)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def run_finding_then_loss(
    root: Path, monkeypatch: pytest.MonkeyPatch, healthy: bool
) -> tuple[dict[int, int], Path, dict[str, Any]]:
    """Run `FindingThenLoss` on 3 process ranks under `root`, with what it plants
    off when `healthy`, and return the exit code of each rank that ended, the
    record's path, and the record."""
    monkeypatch.setitem(REGISTRY, FindingThenLoss.name, f"{__name__}:FindingThenLoss")
    monkeypatch.setattr(FindingThenLoss, "healthy", healthy)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "out"

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "3",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            FindingThenLoss.name,
            str(root),
            {},
            out,
            environ=environ,
            prepare_cache=as_is,
        )

    reached = os.pipe()
    monkeypatch.setattr(FindingThenLoss, "reached", reached)
    try:
        codes = run_process_ranks(3, rank_main)
    finally:
        for fd in reached:
            os.close(fd)
    [path] = out.glob("*.json")
    return codes, path, json.loads(path.read_text())


@pytest.mark.integration
def test_a_dead_workers_finding_taken_at_a_loss_fails_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """On rank 1 of 3, worker 1 judges a read of its phase wrong and later dies,
    worker 0 is still in its phase, and rank 2 leaves the run once worker 1's
    phase frame has reached rank 1. Rank 1 finds the loss while it waits for
    worker 0, takes worker 1's frame, and hands its wrong data to rank 0 at the
    end of the run, so the record leads with it, naming rank 1, with the loss
    after it, and beside a healthy retry `prism report --plan` fails the plan on
    it with exit 5, in its JSON verdict and criteria, its text verdict, and the
    findings of its summary. The findings are compared without `slow op`,
    `degraded timing`, and `imbalanced`, which turn here on measured times: the
    phase's slowest op against its p50, its skew bound against its wall, and the
    share of its wall in which its ranks were active together
    (`summary._phase_hits`, `evaluate.phase_caveats`).
    It runs rank processes, so it is an integration test."""
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", 0.05)
    fifo, release = gate(tmp_path)
    monkeypatch.setattr(FindingThenLoss, "gate", fifo)
    try:
        _, path, record = run_finding_then_loss(tmp_path / "a", monkeypatch, False)
    finally:
        os.close(release)
    _, healthy, retry = run_finding_then_loss(tmp_path / "b", monkeypatch, True)
    judged = judge_attempts(
        tmp_path, FindingThenLoss.name, 3, {}, [path, healthy], capsys
    )

    assert (record["error"], retry["status"]) == (
        {
            "kind": "verify_mismatch",
            "message": "worker 1 read bad bytes; rank 2 also failed, rank_lost: lost "
            "rank 2",
            "rank": 1,
            "capability": None,
        },
        "ok",
    )
    assert judged._replace(findings=untimed(judged.findings)) == (
        5,
        "fail",
        [("verify", "fail", "verify mismatch")],
        (
            "verdict: fail, no criteria of its own, built-in checks failed in 1 "
            "cell; first: test.finding_then_loss verify: verify mismatch"
        ),
        ["few repeats", "run failed", "verify mismatch"],
    )


def verify_all(
    ctx: RunContext,
    n: int,
    window: int,
    verify: Callable[[int], dict[str, Any]],
    selector: type[selectors.BaseSelector] = selectors.DefaultSelector,
) -> tuple[list[dict[str, Any]], list[ScenarioError]]:
    """Start `n` workers, run `PHASE` and its deferred end, ask them to run
    `verify(k)` at most `window` at a time, the rank waiting for their answers
    with `selector`, stop them, and return the frames of those that answered and
    the deaths of those that did not."""
    k_of: list[int] = []
    workers = Workers(n, lambda k: f"worker {k}")
    workers.start(
        ctx, [PHASE], k_of.append, lambda p, r: None, dict, lambda: verify(k_of[0])
    )
    clock = ctx.clock
    rec = Recorder(
        clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=clock.now_ns()
    )
    try:
        workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            call()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(selectors, "DefaultSelector", selector)
            return workers.verify(window)
    finally:
        workers.stop(ctx)


def test_verify_runs_window_workers_at_once(tmp_path: Path) -> None:
    """Of 4 workers at most 2 verify at once, workers 0 and 1 each wait until the
    other has started, whichever starts first, and the rank gets what each `verify`
    returned in worker order. The wait is bounded by HANG_S, so a window of one
    fails rather than hangs."""
    log = tmp_path / "log"

    def verify(k: int) -> dict[str, Any]:
        with open(log, "a") as f:
            f.write(f"+{k}\n")
        until = time.monotonic() + HANG_S
        other = f"+{1 - k}" if k < 2 else None
        while other and other not in log.read_text() and time.monotonic() < until:
            time.sleep(0.01)
        with open(log, "a") as f:
            f.write(f"-{k}\n")
        return {"worker": k}

    frames, died = verify_all(context(tmp_path), 4, 2, verify)

    assert frames == [{"verify": {"worker": k}, "error": None} for k in range(4)]
    assert died == []
    running, most = 0, 0
    for line in log.read_text().split():
        running += 1 if line[0] == "+" else -1
        most = max(most, running)
    assert most == 2


def test_verify_returns_what_a_worker_raised(tmp_path: Path) -> None:
    """An error that a worker's `verify` raises comes back in its frame, as its
    kind and message, and the rank decides what to raise."""

    def verify(k: int) -> dict[str, Any]:
        if k == 1:
            raise ScenarioError(ErrorKind.IO_ERROR, "planted")
        return {}

    frames, died = verify_all(context(tmp_path), 2, 2, verify)

    assert frames == [
        {"verify": {}, "error": None},
        {"verify": None, "error": ["io_error", "planted"]},
    ]
    assert died == []


@pytest.mark.parametrize("bad_listing", [False, True], ids=["close-eio", "listing-eio"])
@pytest.mark.parametrize("verify_raises", [False, True], ids=["returns", "raises"])
def test_worker_closes_writable_files_after_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verify_raises: bool,
    bad_listing: bool,
) -> None:
    """The answer keeps the verify result and the earlier error's kind.

    The case where verify and the listing both raise is a counterpart that
    also passes on a tree that lists no fds.
    """
    path = (tmp_path / "left-open").resolve()
    close = os.close
    listdir = os.listdir
    left_fd = -1

    def verify(k: int) -> dict[str, Any]:
        nonlocal left_fd
        left_fd = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
        if verify_raises:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted verify failure")
        return {"worker": k}

    def close_file(fd: int) -> None:
        close(fd)
        if fd == left_fd:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    def list_files(path: str) -> list[str]:
        if left_fd >= 0 and path == "/proc/self/fd":
            raise OSError(errno.EIO, "planted fd listing")
        return listdir(path)

    if bad_listing:
        monkeypatch.setattr(os, "listdir", list_files)
    else:
        monkeypatch.setattr(os, "close", close_file)
    frames, died = verify_all(context(tmp_path), 1, 1, verify)

    words = f"close of {path} raised EIO"
    expected: dict[str, Any]
    if verify_raises:
        message = (
            "planted verify failure"
            if bad_listing
            else f"planted verify failure; {words}"
        )
        expected = {"verify": None, "error": ["scenario_error", message]}
    elif bad_listing:
        expected = {
            "verify": {"worker": 0},
            "error": ["scenario_error", "[Errno 5] planted fd listing"],
        }
    else:
        expected = {"verify": {"worker": 0}, "error": ["io_error", words]}
    assert (frames, died) == (
        [expected],
        [],
    )


@pytest.mark.parametrize("watch_hub", [True, False])
def test_verify_wait_sees_a_lost_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, watch_hub: bool
) -> None:
    """Worker 1 never answers verify, and the hub's liveness probe that the rank
    gave its workers finds a rank lost: the rank's wait ends with that
    `RankLost` once `HUB_CHECK_S` passes with no answer, with or without
    `watch_hub`, which only phase waits read."""
    calls: list[int] = []

    def lost() -> None:
        calls.append(1)
        raise RankLost(2)

    def verify(k: int) -> dict[str, Any]:
        if k == 1:
            # Blocks until `stop` kills the worker.
            select.select([], [], [])
        return {}

    ctx = context(tmp_path)
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", 0.05)
    workers = Workers(2, lambda k: f"worker {k}", watch_hub=watch_hub, alive=lost)
    k_of: list[int] = []
    workers.start(
        ctx, [PHASE], k_of.append, lambda p, r: None, dict, lambda: verify(k_of[0])
    )
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    raised: list[BaseException] = []

    def wait() -> None:
        try:
            workers.verify(2)
        except BaseException as err:  # noqa: BLE001, the test reads it
            raised.append(err)

    try:
        workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            call()
        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        waiter.join(HANG_S)
    finally:
        workers.stop(ctx)

    assert ([(type(err), str(err)) for err in raised], calls) == (
        [(RankLost, "lost rank 2")],
        [1],
    )


@pytest.mark.parametrize("order", ["read-before-probe", "readable-at-probe"])
def test_verify_wait_keeps_the_answers_findings_past_a_lost_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    """Worker 0 judges a read of its verify wrong and answers, worker 1 never
    answers, and the hub's liveness probe finds a rank lost: the rank raises
    that `RankLost` holding worker 0's finding, both when its wait read the
    answer before the probe raised and when the answer came only while the
    probe ran, so the wait had never seen it."""
    ctx = context(tmp_path)
    workers = Workers(2, lambda k: f"worker {k}", alive=lambda: lost())
    fifo = tmp_path / "probed"
    os.mkfifo(fifo)
    until = time.monotonic() + HANG_S

    def taken() -> bool:
        # A worker exits once it has answered, so its socket reads as EOF once
        # the rank has read the whole answer, and as empty before it answered.
        try:
            return (
                workers._socks[0].recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
            )
        except BlockingIOError:
            return False

    def lost() -> None:
        assert time.monotonic() < until, "worker 0 never answered"
        if order == "read-before-probe":
            if taken():
                raise RankLost(2)
            return
        # A read-write open of a FIFO never waits, and it lets worker 0's open end.
        fd = os.open(fifo, os.O_RDWR)
        try:
            select.select([workers._socks[0]], [], [], HANG_S)
        finally:
            os.close(fd)
        raise RankLost(2)

    def verify(k: int) -> dict[str, Any]:
        if k == 0 and order == "readable-at-probe":
            # The open waits for the probe's open of the FIFO (fifo(7)), so the
            # rank's first look for an answer finds none. SIGALRM kills worker 0
            # if it waits HANG_S.
            signal.alarm(int(HANG_S))
            os.open(fifo, os.O_RDONLY)
            signal.alarm(0)
        read_bad(ctx, "verify", k)
        if k == 1:
            # Blocks until `stop` kills the worker.
            select.select([], [], [])
        return {}

    monkeypatch.setattr(worker_module, "HUB_CHECK_S", 0.05)
    k_of: list[int] = []
    workers.start(
        ctx, [PHASE], k_of.append, lambda p, r: None, dict, lambda: verify(k_of[0])
    )
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    try:
        workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            call()
        with pytest.raises(RankLost):
            workers.verify(2)
    finally:
        workers.stop(ctx)

    assert findings(ctx.store) == held(bad_read("verify", 0))


def test_verify_takes_a_started_answer_no_longer_than_the_wait_left_after_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker writes the first 9 bytes of its verify answer and stops, and the
    hub's liveness probe finds a rank lost. With `PRISM_RDZV_TIMEOUT_S` at 0.5 s,
    half of `finish_timeout_s()`, 0.25 s, is what is left of the wait after that
    loss (`_left`), so the rank raises `RankLost` after waiting 0.25 s for the rest
    of the answer, on the clock of `Elapsed`, which holds that wait and no other."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.5")
    monkeypatch.setattr(worker_module, "HUB_CHECK_S", HANG_S)
    ctx = context(tmp_path)

    def answer() -> dict[str, Any]:
        stall()
        return {}

    workers = Workers(1, str, alive=lose_rank_1)
    workers.start(ctx, [PHASE], lambda k: None, lambda p, r: None, dict, answer)
    rec = Recorder(ctx.clock, rank=0, name=PHASE.name, kind=PHASE.kind, t0_ns=0)
    elapsed = Elapsed()
    try:
        workers.run_phase(ctx, PHASE, rec)
        for call in ctx.deferred_calls:
            call()
        with monkeypatch.context() as m, watchdog(*workers.pids) as fired:
            timed_waits(m, elapsed)
            with pytest.raises(RankLost):
                workers.verify(1)
    finally:
        workers.stop(ctx)

    assert (elapsed.s, fired) == (0.25, [])


class HighestFirst(selectors.DefaultSelector):
    """A selector that reports the asked workers' answers only once each one can
    be read, waiting at most HANG_S for each, the highest worker first, at most
    `per_call` of them in each call, all of them when None, and keeps the workers
    that each call reported in `reported`."""

    per_call: ClassVar[int | None] = None
    reported: ClassVar[list[list[int]]] = []

    def select(
        self, timeout: float | None = None
    ) -> list[tuple[selectors.SelectorKey, int]]:
        for key in list(self.get_map().values()):
            ready = select.select([key.fileobj], [], [], HANG_S)[0]
            assert ready, f"worker {key.data} sent no answer"
        got = sorted(super().select(0), key=lambda got: got[0].data, reverse=True)
        got = got[: self.per_call]
        self.reported.append([key.data for key, _ in got])
        return got


@pytest.mark.parametrize(
    ("per_call", "reported"),
    [
        pytest.param(1, [[1], [0]], id="alone"),
        pytest.param(None, [[1, 0]], id="together"),
    ],
)
def test_verify_takes_the_answers_findings_in_worker_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    per_call: int | None,
    reported: list[list[int]],
) -> None:
    """Workers 0 and 1 each judge a read of their verify wrong, and the rank's
    selector reports worker 1's answer first, alone and then worker 0's in a
    second call, or both in one call: the rank keeps worker 0's words for the
    finding that both counted, as it does for every other frame, which it reads
    in worker order."""
    ctx = context(tmp_path)
    monkeypatch.setattr(HighestFirst, "per_call", per_call)
    monkeypatch.setattr(HighestFirst, "reported", [])

    def verify(k: int) -> dict[str, Any]:
        read_bad(ctx, "verify", k)
        return {}

    verify_all(ctx, 2, 2, verify, HighestFirst)

    assert (findings(ctx.store), HighestFirst.reported) == (
        held(bad_read("verify", 0), bad_read("verify", 1)),
        reported,
    )


@pytest.mark.parametrize("dead", [0, 1])
def test_verify_keeps_frames_beside_a_death(tmp_path: Path, dead: int) -> None:
    """A worker that dies before it answers comes back as its death, in either
    worker order, beside the frame of the worker that answered, which the rank
    still judges."""

    def verify(k: int) -> dict[str, Any]:
        if k == dead:
            die()
        raise VerifyMismatch("planted")

    frames, died = verify_all(context(tmp_path), 2, 2, verify)

    assert frames == [{"verify": None, "error": ["verify_mismatch", "planted"]}]
    [error] = died
    assert error.kind is ErrorKind.RANK_LOST
    pattern = rf"worker {dead} \(pid \d+\) died with signal 9 in verify"
    assert re.fullmatch(pattern, error.message), error.message
