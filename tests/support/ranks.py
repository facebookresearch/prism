# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run one rank per thread of this process, or per process forked from it, over a
loopback rendezvous, `free_port`, which claims a rendezvous port until
`release_ports` closes the claim, `RankGone` and `drop_rank`, which end a rank's
thread the way a killed process ends, `lose_in_verify`, which ends one so in
verify, breaks its link there, or stops it there as SIGTERM does,
`break_hub_link`, which shuts down a peer's link and raises `RankLost`, and `HANG_S`,
the bound on every wait of a test that only a hang should reach."""

import errno
import faulthandler
import itertools
import json
import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
from collections.abc import Callable
from functools import partial
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any, Literal, NoReturn

import pytest

from prism_bench.dist.comm import Comm, RankLost, TcpHubComm
from prism_bench.errors import Terminated
from support.features import require

# Long enough for a git child a rank waits on to finish on a loaded host: the
# idle test reads the rank threads' CPU, which leaves out running children.
IDLE_S = 60.0
CPU_BUDGET_S = 30.0
# How long a test waits for a thread, an event, or a child that it expects to end.
# A passing test never waits this long, so it costs nothing when far above any
# case on a starved host. A thread that a test holds on purpose holds for
# `HOLD_S`, so a wait that should end on its own is still waiting when the test
# releases the held thread.
HANG_S = 120.0
HOLD_S = 2 * HANG_S

PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
# Each process starts its claims at a random port, so concurrent pytest sessions
# rarely try the same port first. Sessions started together have adjacent pids,
# so offsets taken from the pid would meet after a few draws.
_next_port = itertools.count(int.from_bytes(os.urandom(4), "big"))
_claims: list[socket.socket] = []

GONE = 254
RAISED = 255
"""The exit codes of a rank process whose `rank_main` raised `RankGone`, or
anything but it and `Terminated`, or returned a code outside 0 to 253."""
integration = False
"""Whether the test that runs now carries the `integration` marker, as the
autouse fixture `_integration_marker` of tests/conftest.py sets it."""


class _Live:
    """One `run_thread_ranks` of more than one rank, while it runs, with the words
    of each fork that `_refuse_fork` refused while it ran."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.refused: list[str] = []


_live: list[_Live] = []
"""Each `run_thread_ranks` of more than one rank that runs now."""


def _refuse_fork(forks: object) -> None:
    """Raise `OSError` while a `run_thread_ranks` of more than one rank runs, and
    keep the words in that run, since the child of a fork would hold any lock
    that another thread held at the fork, held for ever."""
    me, words = threading.current_thread().name, ""
    for run in _live:
        words = (
            f"{me} forked while {run.world_size} thread ranks ran: run them with "
            "run_process_ranks"
        )
        run.refused.append(words)
    if words:
        raise OSError(words)


_FORKS = type(
    "Forks", (), dict.fromkeys(("os.fork", "os.forkpty"), property(_refuse_fork))
)()
# The audit hook catches forks called by any name. Its `getattr` runs Python
# code only for `os.fork` and `os.forkpty`, the two properties on `_FORKS`.
# Walking the hooks allocates even when none runs Python code, which on CPython
# 3.10 and 3.11 can give up the GIL inside a trace install. `support.thread_starts`
# keeps two such installs from overlapping.
sys.addaudithook(partial(getattr, _FORKS))


def _claim() -> socket.socket:
    """Return a socket that claims a port, as `free_port` describes."""
    low, high = map(int, PORT_RANGE.read_text().split())
    ports = [*range(1024, low), *range(high + 1, 65536)]
    for _ in ports:
        port = ports[next(_next_port) % len(ports)]
        claim = socket.socket()
        try:
            claim.bind(("0.0.0.0", port))
        except OSError as err:
            claim.close()
            if err.errno not in (errno.EADDRINUSE, errno.EACCES, errno.EPERM):
                raise
            continue
        claim.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return claim
    raise RuntimeError(f"no port outside ip_local_port_range {low} to {high} is free")


def free_port() -> int:
    """Return a TCP port that this process claims until `release_ports` runs, as the
    autouse fixture `_release_ports` does after each test. The port lies outside the
    kernel's ephemeral range (`ip_local_port_range` in ip(7), read from
    `PORT_RANGE`), from which every bind of port 0 and every outgoing connection
    draws its port. So no such socket takes the port, and `prism launch`, which
    picks its port by a bind of port 0 and binds it later, never picks it. The claim
    is a socket bound to the port on 0.0.0.0 without `SO_REUSEADDR`. That bind
    fails with `EADDRINUSE` while a socket on an IPv4 address or on the dual-stack
    wildcard holds the port, and the claim then tries the next port. While the
    claim is open, a bind of the port there without `SO_REUSEADDR` fails the same
    way, so no claim of another process, such as a concurrent pytest session's,
    takes it. The claim then sets `SO_REUSEADDR` and never listens, so `_listen` in
    `prism_bench.dist.comm`, whose `socket.create_server` sets `SO_REUSEADDR` too,
    binds and listens beside it, dual-stack or on 0.0.0.0, in this process or
    another (socket(7)). For the same reason the claim does not block any socket
    that sets `SO_REUSEADDR` before its bind, such as a rank 0 whose port came from
    a separate pick that bound the port and closed it. The claim also tries the
    next port when its bind fails with `EACCES` or `EPERM`, as a bind of a port
    below `ip_unprivileged_port_start` fails with `EACCES` in a process without
    `CAP_NET_BIND_SERVICE`. Each of these rules was measured on Linux 6.16, and the
    macOS job of `.github/workflows/ci.yml` runs no test that takes a port. Raises
    `RuntimeError` when no port outside the range is free."""
    claim = _claim()
    _claims.append(claim)
    port: int = claim.getsockname()[1]
    return port


def release_ports() -> None:
    """Close the claim of each port that `free_port` returned."""
    while _claims:
        _claims.pop().close()


def rank0_frames(monkeypatch: pytest.MonkeyPatch) -> dict[int, list[bytes]]:
    """Keep the frames rank 0 sends in thread-rank calls, in send order by peer."""
    frames: dict[int, list[bytes]] = {}
    send = TcpHubComm._send

    def record(
        self: TcpHubComm, peer: int, frame: bytes, deadline: float | None = None
    ) -> None:
        if self._rank == 0:
            frames.setdefault(peer, []).append(frame)
        send(self, peer, frame, deadline)

    monkeypatch.setattr(TcpHubComm, "_send", record)
    return frames


class RankGone(BaseException):
    """Ends a rank's thread the way a killed process ends, past every handler."""


def drop_rank(comm: Any) -> NoReturn:
    """End this rank's thread the way a killed process ends: close its hub links,
    make every later call of `comm` raise `RankGone`, so a `finally` the thread
    still runs never meets another rank, and raise `RankGone`."""
    comm.close()

    def gone(*args: Any, **kwargs: Any) -> NoReturn:
        raise RankGone

    for name in (
        "barrier",
        "gather",
        "broadcast",
        "scatter",
        "send",
        "recv",
        "check_alive",
        "finish",
    ):
        setattr(comm, name, gone)
    raise RankGone


def break_hub_link(comm: Comm) -> NoReturn:
    """Shut down a peer's link to rank 0 so both ends read EOF. Keep its
    descriptor open and raise `RankLost` naming rank 0."""
    assert isinstance(comm, TcpHubComm)
    comm._links[0].shutdown(socket.SHUT_RDWR)
    raise RankLost(0)


def lose_after_verify(
    monkeypatch: Any,
    cls: type[Any],
    before: Callable[[Any, Any], None] | None = None,
    at: int = 0,
    rank: int = 1,
) -> None:
    """Make rank `rank` of scenario class `cls`, whose verify meets no other
    rank, leave the run as `drop_rank` does once its verify returned, as it
    starts its collective number `at` after it, counting from 0: 0 is the gather
    of the runner's verify agreement and 1 its broadcast, which rank 0 makes once
    its judge returned. Rank 0 first calls `before(self, ctx)`, if given, and
    then its own verify."""
    verify = cls.verify

    def lost(self: Any, ctx: Any, params: Any) -> Any:
        me = threading.current_thread().name
        if before is not None and me == "rank0":
            before(self, ctx)
        doc = verify(self, ctx, params)
        if me != f"rank{rank}":
            return doc
        comm, calls = ctx.comm, itertools.count()

        def meeting(real: Callable[..., Any]) -> Callable[..., Any]:
            def meet(*args: Any, **kw: Any) -> Any:
                if next(calls) == at:
                    drop_rank(comm)
                return real(*args, **kw)

            return meet

        for name in ("barrier", "gather", "broadcast"):
            setattr(comm, name, meeting(getattr(comm, name)))
        return doc

    monkeypatch.setattr(cls, "verify", lost)


def lose_in_verify(
    monkeypatch: Any,
    cls: type[Any],
    before: Callable[[Any, Any], None] | None = None,
    at: int = 0,
    leave: Literal["killed", "link", "terminated"] = "killed",
    when: threading.Event | None = None,
) -> None:
    """Make rank 1 of scenario class `cls` leave the run in verify as it starts its
    collective number `at` there, counting from 0, so the other ranks meet the loss
    at that collective, or, when its verify makes no collective number `at`, as
    its verify returns, so the other ranks meet the loss at the verify step's
    agreement. Under `leave` `killed` it drops its hub link as `drop_rank` does,
    under `link` it shuts down its link and raises `RankLost`, as a rank whose link
    broke does, and under `terminated` it raises `Terminated`, as the SIGTERM
    handler of `run_job` does. With `when`, rank 1 first waits for that event.
    Rank 0 first calls `before(self, ctx)`, if given, and then its own verify,
    whose doc it returns."""
    verify = cls.verify

    def lost(self: Any, ctx: Any, params: Any) -> Any:
        me = threading.current_thread().name
        if before is not None and me == "rank0":
            before(self, ctx)
        if me != "rank1":
            return verify(self, ctx, params)
        comm, calls = ctx.comm, itertools.count()
        names = ("barrier", "gather", "broadcast")

        def go() -> None:
            if when is not None:
                assert when.wait(HANG_S), "rank 1 waited past HANG_S"
            if leave == "terminated":
                raise Terminated
            if leave == "link":
                break_hub_link(comm)
            drop_rank(comm)

        def meeting(real: Callable[..., Any]) -> Callable[..., Any]:
            def meet(*args: Any, **kw: Any) -> Any:
                if next(calls) == at:
                    go()
                return real(*args, **kw)

            return meet

        for name in names:
            setattr(comm, name, meeting(getattr(comm, name)))
        doc = verify(self, ctx, params)
        for name in names:
            # A rank that verify left alive meets the runner's collectives as is.
            delattr(comm, name)
        if next(calls) <= at:
            go()
        return doc

    monkeypatch.setattr(cls, "verify", lost)


def run_thread_ranks(
    world_size: int, rank_main: Callable[[int, str], int]
) -> dict[int, int]:
    """Call `rank_main(rank, rdzv)` for each rank on a daemon thread named
    `rank<rank>`, with `rdzv` the `PRISM_RDZV` value `127.0.0.1:<port>`, and return
    the exit code of each rank that returned or raised `Terminated`, which has code
    143, as `prism` gives it. A rank that raises `RankGone` has no code. It claims
    the port as `free_port` does and closes the claim when it returns or raises.

    The barrier keeps every rank out of `rank_main` until all threads enter `run`.
    If a thread ends first, the test aborts the barrier and fails at once with
    that thread's exception as the cause, if it raised one. No rank has dialed
    the hub or touched a file, and the abort lets the other threads exit.

    Fails the test with "a rank hung", after it dumps every thread's stack on fd 2,
    when the ranks still run after `IDLE_S` seconds in which the rank threads used
    under 1 ms of CPU, as when every rank blocks, or after they used `CPU_BUDGET_S`
    seconds of CPU, as when a rank spins. Only the rank threads' own CPU clocks
    count, so other threads of the process, such as a pytest worker's or a leaked
    thread of an earlier test, never make blocked ranks look busy. The budget
    counts CPU time, not wall time, so a loaded host slows the ranks without
    failing them. A rank waiting on a child process also reads as idle, since a
    thread's clock leaves out its children, so the idle limit is long enough for
    a child on a loaded host to finish.

    With more than one rank, every fork of `os.fork` or `os.forkpty` raises
    `OSError` before it forks while the ranks run (`_refuse_fork`), and the test
    then fails with the same words, naming `run_process_ranks`, once the ranks end
    or a hang fails them. So a test of more than one rank, any of which forks
    workers, runs them with `run_process_ranks`."""
    claim = _claim()
    rdzv = f"127.0.0.1:{claim.getsockname()[1]}"
    codes: dict[int, int] = {}
    clocks: dict[int, int] = {}
    spent: dict[int, float] = {}
    entered = [threading.Event() for _ in range(world_size)]
    gate = threading.Barrier(world_size + 1, timeout=HANG_S)

    def run(rank: int) -> None:
        # A thread's clock id is read while it runs, since pthread_getcpuclockid(3)
        # is undefined for a thread that ended.
        clocks[rank] = time.pthread_getcpuclockid(threading.get_ident())
        entered[rank].set()
        try:
            gate.wait()
        except threading.BrokenBarrierError:
            return
        try:
            codes[rank] = rank_main(rank, rdzv)
        except Terminated:
            codes[rank] = 143
        except RankGone:
            pass
        finally:
            spent[rank] = time.thread_time()

    def rank_cpu() -> float:
        total = 0.0
        for rank, clock in list(clocks.items()):
            try:
                total += time.clock_gettime(clock)
            except OSError:  # the thread ended, and `run` stored its CPU first
                total += spent[rank]
        return total

    threads = [
        threading.Thread(target=run, args=(r,), name=f"rank{r}", daemon=True)
        for r in range(world_size)
    ]
    bootstrap_failures: dict[threading.Thread, BaseException] = {}
    previous_hook = sys.unraisablehook

    def unraisable(args: "sys.UnraisableHookArgs") -> None:
        # CPython reports an exception that escapes a thread's function by calling
        # this hook on that thread before the thread ends, so the rank thread whose
        # ident is this thread's is the one that failed. `args.object` names the
        # function only up to 3.12 and is None from 3.13.
        for t in threads:
            if t.ident == threading.get_ident() and args.exc_value is not None:
                bootstrap_failures[t] = args.exc_value
        previous_hook(args)

    live = _Live(world_size)
    if world_size > 1:
        _live.append(live)
    try:
        try:
            sys.unraisablehook = unraisable
            for t in threads:
                t.start()
            deadline = time.monotonic() + HANG_S
            for rank, t in enumerate(threads):
                while not entered[rank].wait(
                    min(0.01, max(0.0, deadline - time.monotonic()))
                ):
                    if not t.is_alive():
                        cause = bootstrap_failures.get(t)
                        message = f"{t.name} ended before rank_main ran"
                        if cause is not None:
                            message += f": {type(cause).__name__}: {cause}"
                        raise AssertionError(message) from cause
                    assert time.monotonic() < deadline, (
                        f"{t.name} did not enter run in {HANG_S} s"
                    )
        except BaseException:
            gate.abort()
            raise
        finally:
            sys.unraisablehook = previous_hook
        gate.wait()
        start = rank_cpu()
        for t in threads:
            while t.is_alive():
                before = rank_cpu()
                t.join(timeout=IDLE_S)
                now = rank_cpu()
                if t.is_alive():
                    if now - before < 1e-3 or now - start >= CPU_BUDGET_S:
                        # Every thread's stack, on fd 2, which pytest captures, names
                        # the call each rank hung in.
                        faulthandler.dump_traceback(2, all_threads=True)
                    assert now - before >= 1e-3, (
                        f"a rank hung: no CPU used in {IDLE_S} s"
                    )
                    assert now - start < CPU_BUDGET_S, (
                        f"a rank hung: {CPU_BUDGET_S} s of CPU used"
                    )
    finally:
        if world_size > 1:
            _live.remove(live)
        claim.close()
        # Raised in `finally`, so it also leads when a hang failed the ranks.
        if live.refused:
            raise AssertionError("; ".join(dict.fromkeys(live.refused)))
    return codes


def _rank_process(rank_main: Callable[[int, str], int], rank: int, rdzv: str) -> None:
    """Run `rank_main(rank, rdzv)` as rank `rank` of `run_process_ranks` and exit with
    its code, 143 for `Terminated`, `GONE` for `RankGone`, and `RAISED`, after its
    traceback on stderr, for anything else or a code outside 0 to 253."""
    threading.current_thread().name = f"rank{rank}"
    try:
        code = rank_main(rank, rdzv)
        assert 0 <= code < GONE, f"rank_main returned {code}, outside 0 to 253"
    except Terminated:
        code = 143
    except RankGone:
        code = GONE
    except BaseException:  # noqa: BLE001, the test fails on it
        traceback.print_exc()
        code = RAISED
    sys.exit(code)


def _failure(rank: int, code: int) -> str | None:
    """Return why rank `rank` of `run_process_ranks`, which exited with `code`, fails
    its test, or None when it does not."""
    if code < 0:
        return f"rank {rank} died by signal {-code}"
    if code == RAISED:
        return f"rank {rank} raised, as stderr shows"
    return None


def run_process_ranks(
    world_size: int, rank_main: Callable[[int, str], int]
) -> dict[int, int]:
    """Call `rank_main(rank, rdzv)` for each rank in a process forked from this
    thread, whose thread is named `rank<rank>`, with `rdzv` as `run_thread_ranks`
    gives it, and return the exit code of each rank that returned one, from 0 to
    253, or raised `Terminated`, which has code 143. A rank that raises `RankGone`
    has no code. It claims the port as `free_port` does and closes the claim when
    it returns or raises. A fork copies this process, so each rank runs the test's
    closures and monkeypatches. A test that calls it carries the `integration`
    marker, or it fails before it forks.

    Fails the test as soon as a rank ends that raised anything else, with the rank's
    traceback on stderr, returned a code outside 0 to 253, or died by a signal, or
    when the ranks still run after `HANG_S`. Before it fails, it sends SIGKILL to
    every rank still running, then reaps each one that exits within `HANG_S` of
    the kills and leaves any other unreaped. It sees each rank end by a pidfd of
    the rank's pid (pidfd_open(2)), so a child of a rank that keeps the rank's
    fds, such as multiprocessing's sentinel pipe, open past the rank's death never
    hides it. A rank runs alone in its process, so no other rank's thread holds a
    lock at the fork of its workers. This process's other threads, such as
    pytest-xdist's receiver or a BLAS pool, run no prism_bench code, which is all
    that coverage measures, and no SQLite, so they hold no lock that a rank later
    needs (inferred)."""
    assert integration, "a test that runs rank processes carries the integration marker"
    require(os, "pidfd_open")
    claim = _claim()
    rdzv = f"127.0.0.1:{claim.getsockname()[1]}"
    fork = multiprocessing.get_context("fork")
    procs = [
        fork.Process(target=_rank_process, args=(rank_main, r, rdzv), name=f"rank{r}")
        for r in range(world_size)
    ]
    codes: dict[int, int] = {}
    failure = None
    pending: dict[int, int] = {}
    try:
        for r, proc in enumerate(procs):
            proc.start()
            assert proc.pid is not None
            pending[os.pidfd_open(proc.pid)] = r
        until = time.monotonic() + HANG_S
        while pending and failure is None:
            ended = wait(list(pending), timeout=max(until - time.monotonic(), 0.0))
            if not ended:
                running = ", ".join(f"rank {r}" for r in sorted(pending.values()))
                failure = f"a rank hung: {running} still ran after {HANG_S} s"
            done = []
            for exited in ended:
                assert isinstance(exited, int)
                done.append(pending.pop(exited))
                os.close(exited)
            for r in sorted(done):
                procs[r].join()
                code = procs[r].exitcode
                assert code is not None
                failure = failure or _failure(r, code)
                if code not in (GONE, RAISED) and code >= 0:
                    codes[r] = code
    finally:
        # Every rank still running is killed before the first wait for an exit,
        # so a rank that outlives its kill holds back no other rank's, and the
        # pidfds tell when each one ended, as above.
        for proc in procs:
            if proc.pid is not None and proc.exitcode is None:
                proc.kill()
        reap_by = time.monotonic() + HANG_S
        while pending:
            ended = wait(list(pending), timeout=max(reap_by - time.monotonic(), 0.0))
            if not ended:
                break
            for exited in ended:
                assert isinstance(exited, int)
                procs[pending.pop(exited)].join()
                os.close(exited)
        for fd in pending:
            os.close(fd)
        for proc in procs:
            # A rank still running past `reap_by` stays unreaped.
            if proc.pid is None or proc.exitcode is not None:
                proc.close()
        claim.close()
    assert failure is None, failure
    return codes


class Notes:
    """Values that the processes of a test add, so the test reads back what the
    ranks of `run_process_ranks` saw, which stays in their memory otherwise. Each
    value is one JSON line that one append to `path` writes."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def add(self, value: object) -> None:
        with self.path.open("a") as notes:
            notes.write(json.dumps(value) + "\n")

    def read(self) -> list[Any]:
        """Return every value added so far, in the order the appends landed."""
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines()]


def reaped(pid: int) -> bool:
    """Return whether this process has reaped its child `pid`, for which
    `os.waitpid` then raises `ChildProcessError`."""
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return True
    return False
