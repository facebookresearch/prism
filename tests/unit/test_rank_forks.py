# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Ranks that fork: `run_thread_ranks` refuses a fork while it runs more than one
rank thread, and its refusal never fails a thread that sets a trace function,
`run_process_ranks` runs each rank in a process of its own and fails its test as
soon as a rank fails, also one whose child outlives it, and there a worker that
one rank forks while another rank holds a lock sends its ready frame."""

import _sqlite3
import ctypes
import os
import select
import signal
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import coverage
import pytest
from support import ranks
from support.features import require
from support.ranks import (
    HANG_S,
    HOLD_S,
    Notes,
    RankGone,
    reaped,
    run_process_ranks,
    run_thread_ranks,
)
from test_workers import PHASE, context

from prism_bench.errors import Terminated
from prism_bench.scenarios.workers import Workers

if TYPE_CHECKING:
    from _typeshed import TraceFunction

REFUSED = "rank0 forked while 2 thread ranks ran: run them with run_process_ranks"
SAVED_FORK = os.fork
"""`os.fork` as a name bound before any test runs holds it."""


@pytest.mark.parametrize(
    ("world", "peer", "fork", "failure", "got", "wrote"),
    [
        pytest.param(1, None, "os.fork", None, [0], b"x", id="alone"),
        pytest.param(
            2, "waits", "os.fork", REFUSED, [REFUSED], b"", id="beside-a-waiting-rank"
        ),
        pytest.param(
            2, "waits", "saved", REFUSED, [REFUSED], b"", id="by-a-saved-name"
        ),
        pytest.param(2, "waits", "forkpty", REFUSED, [REFUSED], b"", id="by-forkpty"),
        pytest.param(
            2,
            "ended",
            "os.fork",
            REFUSED,
            [REFUSED],
            b"",
            id="after-the-other-rank-ended",
        ),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_thread_rank_fork_beside_another_rank_is_refused(
    world: int,
    peer: str | None,
    fork: str,
    failure: str | None,
    got: list[object],
    wrote: bytes,
) -> None:
    """Rank 0 forks, through `os.fork`, through `SAVED_FORK`, a name bound to it
    before the run, or through `os.forkpty`, while rank 1 waits until it has
    tried, or once rank 1's thread has ended. Either way the fork raises `OSError`
    before any child exists, and `run_thread_ranks` fails the test with the same
    words, naming `run_process_ranks`. Alone, the rank forks as usual and its
    child writes one byte and exits 0."""
    begun, tried = threading.Event(), threading.Event()
    read, write = os.pipe()
    seen: list[object] = []

    def rank_main(rank: int, rdzv: str) -> int:
        if rank > 0:
            begun.set()
            if peer == "waits":
                assert tried.wait(HANG_S), "rank 0 never tried to fork"
            return 0
        if peer == "ended":
            assert begun.wait(HANG_S), "rank 1 never began"
            for other in threading.enumerate():
                if other.name == "rank1":
                    other.join(HANG_S)
        try:
            forks: dict[str, Callable[[], int]] = {
                "saved": SAVED_FORK,
                "forkpty": lambda: os.forkpty()[0],
            }
            pid = forks.get(fork, os.fork)()
        except OSError as err:
            seen.append(str(err))
        else:
            if pid == 0:
                os.write(write, b"x")
                os._exit(0)
            seen.append(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
        tried.set()
        return 0

    failed = None
    try:
        run_thread_ranks(world, rank_main)
    except AssertionError as err:
        failed = str(err)
    finally:
        os.close(write)
    with os.fdopen(read, "rb") as child:
        written = child.read()

    assert (failed, seen, written) == (failure, got, wrote)


def test_a_refused_fork_stays_with_its_run_past_a_run_inside_it() -> None:
    """Rank 0 of two forks, which is refused, and then runs a run of one rank
    inside its thread, which returns its code: the outer run fails with the
    refusal, in the words of a run of two ranks."""
    inner: list[dict[int, int]] = []
    tried = threading.Event()

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 1:
            assert tried.wait(HANG_S), "rank 0 never ran its inner run"
            return 0
        try:
            os.fork()
        except OSError:
            pass
        try:
            inner.append(run_thread_ranks(1, lambda r, d: 7))
        finally:
            tried.set()
        return 0

    with pytest.raises(AssertionError) as raised:
        run_thread_ranks(2, rank_main)

    assert (str(raised.value), inner) == (REFUSED, [{0: 7}])


def test_a_refused_fork_names_its_fix_when_another_rank_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0's fork is refused while rank 1 blocks until the test ends: once the
    idle bound, here 0.3 s, fails the ranks as hung, the test fails naming
    `run_process_ranks`, with the hang as its context."""
    monkeypatch.setattr(ranks, "IDLE_S", 0.3)
    end = threading.Event()

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 1:
            end.wait(HOLD_S)
            return 0
        try:
            os.fork()
        except OSError:
            pass
        return 0

    try:
        with pytest.raises(AssertionError) as raised:
            run_thread_ranks(2, rank_main)
    finally:
        end.set()

    hang = str(raised.value.__context__).splitlines()[0]
    assert (str(raised.value), hang) == (REFUSED, "a rank hung: no CPU used in 0.3 s")


def test_threads_that_set_a_trace_function_beside_the_fork_guard_never_fail() -> None:
    """Two threads each call `sys.settrace(None)` 2,000 times under a switch
    interval of 1 us, and no call raises. Every audit event of this process
    reaches the fork guard's hook, and `sys.settrace`, which every new thread
    calls under coverage, raises one. On Python 3.10 a `sys.settrace` fails with
    `RuntimeError` while another thread's `sys.settrace` runs Python code in an
    audit hook, which would end a rank thread before it ran (inferred)."""
    raised: list[str] = []
    ended: list[int] = []

    def loop(k: int) -> None:
        for _ in range(2000):
            try:
                sys.settrace(None)
            except RuntimeError as err:
                raised.append(str(err))
        ended.append(k)

    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=loop, args=(k,)) for k in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(HANG_S)
    finally:
        sys.setswitchinterval(switch)

    assert (raised, sorted(ended)) == ([], [0, 1])


def test_rank_threads_install_their_traces_before_any_rank_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each of three rank threads gives up the GIL while installing its trace
    function. All three installs finish before any rank enters `rank_main`."""
    seen: list[tuple[str, str | int]] = []
    real_settrace = sys.settrace

    def settrace(trace: "TraceFunction | None") -> None:
        name = threading.current_thread().name
        time.sleep(0.05)
        real_settrace(trace)
        seen.append((name, "out"))

    def rank_main(rank: int, rdzv: str) -> int:
        seen.append(("main", rank))
        return 0

    monkeypatch.setattr(threading, "_trace_hook", lambda *args: None)
    monkeypatch.setattr(sys, "settrace", settrace)
    codes = run_thread_ranks(3, rank_main)

    assert sorted(seen[:3]) == [
        ("rank0", "out"),
        ("rank1", "out"),
        ("rank2", "out"),
    ]
    assert sorted(seen[3:]) == [("main", 0), ("main", 1), ("main", 2)]
    assert codes == {0: 0, 1: 0, 2: 0}


@pytest.mark.filterwarnings(
    r"ignore:Exception ignored in thread started by\x3a? <bound method "
    r"Thread\._bootstrap of <Thread\(rank1, .*\)>>[\s\S]*\n"
    r"RuntimeError\x3a planted install failure\n:pytest.PytestUnraisableExceptionWarning"
)
def test_a_rank_threads_trace_install_failure_fails_the_test_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 raises while installing its trace function. Neither rank runs, and
    the test fails with rank 1's exception as its cause before the idle limit."""
    seen: list[int] = []
    failure = RuntimeError("planted install failure")
    real_settrace = sys.settrace

    def settrace(trace: "TraceFunction | None") -> None:
        if threading.current_thread().name == "rank1":
            raise failure
        real_settrace(trace)

    def rank_main(rank: int, rdzv: str) -> int:
        seen.append(rank)
        return 0

    monkeypatch.setattr(threading, "_trace_hook", lambda *args: None)
    monkeypatch.setattr(sys, "settrace", settrace)
    start = time.monotonic()
    with pytest.raises(AssertionError) as raised:
        run_thread_ranks(2, rank_main)

    assert time.monotonic() - start < 10
    assert str(raised.value) == (
        "rank1 ended before rank_main ran: RuntimeError: planted install failure"
    )
    assert raised.value.__cause__ is failure
    assert seen == []


@pytest.mark.integration
def test_process_ranks_run_apart_and_give_each_ranks_code(tmp_path: Path) -> None:
    """Each rank runs in a process of its own, whose pid differs from every other
    rank's and from the test's, with its thread named after it: rank 0 returns 7,
    rank 1 raises `Terminated`, which is 143, and rank 2 raises `RankGone`, which
    has no code. It runs rank processes, so it is an integration test."""
    seen = Notes(tmp_path / "seen")

    def rank_main(rank: int, rdzv: str) -> int:
        seen.add([os.getpid(), threading.current_thread().name])
        if rank == 1:
            raise Terminated
        if rank == 2:
            raise RankGone
        return 7

    codes = run_process_ranks(3, rank_main)
    pids, names = zip(*sorted(seen.read(), key=lambda s: s[1]), strict=True)

    assert (codes, names) == ({0: 7, 1: 143}, ("rank0", "rank1", "rank2"))
    assert len({*pids, os.getpid()}) == 4, pids


@pytest.mark.integration
@pytest.mark.parametrize(
    ("end", "failure", "shown"),
    [
        pytest.param(
            "raise",
            "rank 1 raised, as stderr shows",
            "ValueError: planted in rank 1",
            id="raises",
        ),
        pytest.param(
            "code",
            "rank 1 raised, as stderr shows",
            "AssertionError: rank_main returned 254, outside 0 to 253",
            id="code",
        ),
        pytest.param("kill", "rank 1 died by signal 9", None, id="killed"),
    ],
)
def test_a_failed_process_rank_fails_its_test_at_once(
    capfd: pytest.CaptureFixture[str], end: str, failure: str, shown: str | None
) -> None:
    """Rank 1 raises, returns 254, a code that a rank process cannot give back,
    or dies by SIGKILL, once rank 0, which blocks for as long as no one kills it,
    has written its pid: the test fails at once with rank 1's cause, its
    traceback on stderr, and rank 0 killed and reaped. It runs rank processes,
    so it is an integration test."""
    told, telling = os.pipe()
    blocked, never = os.pipe()

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 0:
            os.write(telling, str(os.getpid()).encode())
            os.read(blocked, 1)
            return 0
        assert select.select([told], [], [], HANG_S)[0], "rank 0 wrote no pid"
        if end == "raise":
            raise ValueError("planted in rank 1")
        if end == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        return 254

    try:
        with pytest.raises(AssertionError) as raised:
            run_process_ranks(2, rank_main)
        pid = int(read_within(told, 32))
    finally:
        for fd in (told, telling, blocked, never):
            os.close(fd)
    err = capfd.readouterr().err

    assert (str(raised.value), reaped(pid)) == (failure, True)
    assert shown is None or shown in err, err


@pytest.mark.integration
def test_a_process_rank_whose_child_holds_its_fds_fails_at_once_when_it_dies() -> None:
    """Rank 1 forks a child that keeps every fd it inherited, the write end of the
    pipe through which multiprocessing tells that rank 1 ended among them, and
    dies by SIGKILL while rank 0 blocks for as long as no one kills it: the test
    fails at once with `rank 1 died by signal 9`, and rank 0 is killed and
    reaped. It runs rank processes, so it is an integration test."""
    told, telling = os.pipe()
    held, holding = os.pipe()
    blocked, never = os.pipe()

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 0:
            os.write(telling, str(os.getpid()).encode())
            os.read(blocked, 1)
            return 0
        if os.fork() == 0:
            os.write(holding, str(os.getpid()).encode())
            select.select([blocked], [], [], HANG_S)
            os._exit(0)
        for published in (held, told):
            assert select.select([published], [], [], HANG_S)[0], "no pid came"
        os.kill(os.getpid(), signal.SIGKILL)
        return 0

    child = None
    try:
        with pytest.raises(AssertionError) as raised:
            run_process_ranks(2, rank_main)
        child = int(read_within(held, 32))
        pid = int(read_within(told, 32))
    finally:
        if child is not None:
            os.kill(child, signal.SIGKILL)
        for fd in (told, telling, held, holding, blocked, never):
            os.close(fd)

    assert (str(raised.value), reaped(pid)) == ("rank 1 died by signal 9", True)


@pytest.mark.integration
def test_a_failed_process_rank_kills_every_survivor_before_it_waits_for_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 2 raises once rank 0 watches rank 1's pid, rank 1 has forked a child
    that keeps every fd it inherited, multiprocessing's sentinel pipe of rank 1
    among them, and the test drops the harness's SIGKILL to rank 0, which then
    lives on as a rank that a SIGKILL cannot end yet does: rank 0 sees rank 1
    end while it still runs, so the harness gave rank 1 its SIGKILL before it
    waited for rank 0's exit, the test fails with rank 2's cause, and both
    survivors are reaped while rank 1's child still runs, since the harness saw
    rank 1 end by its pidfd. It runs rank processes, so it is an integration
    test."""
    seen = Notes(tmp_path / "seen")
    told, telling = os.pipe()
    went, going = os.pipe()
    held, holding = os.pipe()
    blocked, never = os.pipe()
    real_kill = os.kill

    def rank_main(rank: int, rdzv: str) -> int:
        seen.add([f"rank {rank}", os.getpid()])
        if rank == 1:
            if os.fork() == 0:
                os.write(holding, str(os.getpid()).encode())
                select.select([blocked], [], [], HANG_S)
                os._exit(0)
            os.write(telling, str(os.getpid()).encode())
            os.read(blocked, 1)
            return 0
        if rank == 2:
            wait_byte(went)
            raise ValueError("planted in rank 2")
        watched = os.pidfd_open(int(read_within(told, 32)))
        os.write(going, b"g")
        ended = select.select([watched], [], [], HANG_S)[0]
        seen.add(["rank 0 saw rank 1", "end" if ended else "no end"])
        return 0

    def kill(pid: int, sig: int) -> None:
        if (sig, pid) != (signal.SIGKILL, dict(seen.read())["rank 0"]):
            real_kill(pid, sig)

    monkeypatch.setattr(os, "kill", kill)
    child = None
    try:
        with pytest.raises(AssertionError) as raised:
            run_process_ranks(3, rank_main)
        child = int(read_within(held, 32))
        child_ran = runs(child)
    finally:
        if child is not None:
            with suppress(ProcessLookupError):
                real_kill(child, signal.SIGKILL)
        for fd in (told, telling, went, going, held, holding, blocked, never):
            os.close(fd)
    got = dict(seen.read())

    assert (str(raised.value), got["rank 0 saw rank 1"], child_ran) == (
        "rank 2 raised, as stderr shows",
        "end",
        True,
    )
    assert (reaped(got["rank 0"]), reaped(got["rank 1"])) == (True, True)


def test_process_ranks_refuse_a_test_without_the_integration_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test without the `integration` marker that runs rank processes fails
    before any rank starts: `os.fork`, through which multiprocessing starts each
    rank, is never called in this process."""
    forks: list[str] = []

    def tripwire() -> int:
        forks.append(threading.current_thread().name)
        raise OSError("a rank process started")

    monkeypatch.setattr(os, "fork", tripwire)
    with pytest.raises(AssertionError) as raised:
        run_process_ranks(2, lambda rank, rdzv: 0)

    assert (str(raised.value), forks) == (
        "a test that runs rank processes carries the integration marker",
        [],
    )


def read_within(fd: int, n: int) -> bytes:
    """Read at most `n` bytes from `fd`, which a passing test has written, and fail
    after `HANG_S` without them."""
    assert select.select([fd], [], [], HANG_S)[0], "nothing to read"
    return os.read(fd, n)


def runs(pid: int) -> bool:
    """Return whether process `pid` has not ended, by a pidfd of it, which turns
    readable once the process ends, also before it is reaped."""
    try:
        watched = os.pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        return not select.select([watched], [], [], 0)[0]
    finally:
        os.close(watched)


def wait_byte(fd: int) -> None:
    """Read one byte from `fd`, which a passing test writes at once, and fail after
    `HANG_S` without it."""
    assert select.select([fd], [], [], HANG_S)[0], "the other rank sent no byte"
    os.read(fd, 1)


def sqlite_mutex() -> Callable[[], AbstractContextManager[None]]:
    """Return what holds SQLite's allocator mutex, SQLITE_MUTEX_STATIC_MEM, 3,
    which sqlite3_malloc takes while it counts memory, as it does by default
    (SQLite's mutex.c and malloc.c). It loads the library and resolves its calls
    here, so a process forked later holds the mutex with no dlopen(3)."""
    require(_sqlite3, "__file__")
    lib = ctypes.CDLL(_sqlite3.__file__)
    lib.sqlite3_mutex_alloc.restype = ctypes.c_void_p
    mutex = ctypes.c_void_p(lib.sqlite3_mutex_alloc(3))
    enter, leave = lib.sqlite3_mutex_enter, lib.sqlite3_mutex_leave

    @contextmanager
    def held() -> Iterator[None]:
        enter(mutex)
        try:
            yield
        finally:
            leave(mutex)

    return held


def connect() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("SELECT 1").fetchone()


@pytest.mark.integration
@pytest.mark.parametrize("lock", ["python", "sqlite", "coverage"])
@pytest.mark.filterwarnings(
    "ignore:This process .* is multi-threaded:DeprecationWarning"
)
def test_a_worker_forked_while_another_rank_holds_a_lock_sends_its_ready_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock: str
) -> None:
    """Rank 1 holds `lock` from just before rank 0 forks its worker until just
    after: an ordinary Python lock, which the worker's `init` takes, SQLite's
    allocator mutex, which `sqlite3.connect` there takes, or the data lock of
    coverage's C tracer, selected with `COVERAGE_CORE=ctrace` whatever core
    measures the test, which the worker's first call into a measured file takes.
    On process ranks the worker's copy of the lock is free, so it sends its ready
    frame. On thread ranks the fork would copy the lock held, since fork(2) copies
    the state of every mutex, and the worker would wait for it for ever, so
    `run_thread_ranks` refuses that fork. It runs rank processes, so it is an
    integration test."""
    python = threading.Lock()
    holds: dict[str, Callable[[], AbstractContextManager[object]]] = {
        "python": lambda: python,
    }
    if lock == "sqlite":
        holds["sqlite"] = sqlite_mutex()
    takes: dict[str, Callable[[], object]] = {
        "python": python.acquire,
        "sqlite": connect,
    }
    request, held, done, released = (os.pipe() for _ in range(4))
    real = os.fork

    def fork() -> int:
        if threading.current_thread().name != "rank0":
            return real()
        os.write(request[1], b"r")
        wait_byte(held[0])
        pid = real()
        if pid:
            os.write(done[1], b"d")
            wait_byte(released[0])
        return pid

    def init(k: int) -> dict[str, str]:
        takes.get(lock, lambda: None)()
        return {"took": lock}

    def rank_main(rank: int, rdzv: str) -> int:
        if rank == 1:
            wait_byte(request[0])
            with holds[lock]():
                os.write(held[1], b"h")
                wait_byte(done[0])
            os.write(released[1], b"e")
            return 0
        ctx = context(tmp_path)
        workers = Workers(1, str)
        try:
            workers.start(ctx, [PHASE], init, lambda p, r: None, dict)
        finally:
            workers.stop(ctx)
        return 0 if workers.ready == [{"took": lock}] else 1

    monkeypatch.setattr(os, "fork", fork)
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    measured = coverage.Coverage(source=["prism_bench"], data_file=None)
    tracer = None
    if lock == "coverage":
        measured.start()
        assert measured._collector is not None
        tracer = measured._collector.tracer_name()
        data_lock = measured._collector.data_lock
        assert data_lock is not None
        holds["coverage"] = lambda: data_lock
    try:
        codes = run_process_ranks(2, rank_main)
    finally:
        if lock == "coverage":
            measured.stop()
        for fd in (*request, *held, *done, *released):
            os.close(fd)

    assert (codes, tracer) == ({0: 0, 1: 0}, "CTracer" if lock == "coverage" else None)
