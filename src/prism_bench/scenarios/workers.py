# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Forked worker processes of one rank: `Workers` runs a scenario's ops in
processes it forks and merges their op spans into the rank's phase, for
the agents of `agent.session` and `agent.tools`, the writers and contenders of
`coord.append` and `coord.lock`, the pollers of `coord.visibility`, the
sessions and readers of `swarm.sqlite`, and the writers of `swarm.eventlog`.
`release_deadline` and `wait_due` start a herd of workers' ops at one due
time."""

from __future__ import annotations

import ctypes
import fcntl
import gc
import os
import select
import selectors
import signal
import socket
import struct
import sys
import time
import traceback
from array import array
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import fields, replace
from functools import partial
from typing import Any, cast

from prism_bench.clock import Clock
from prism_bench.dist.comm import (
    PartialFrame,
    RankLost,
    encode_frame,
    finish_timeout_s,
    rdzv_timeout_s,
)
from prism_bench.errors import ErrorKind, PrismError, ScenarioError, error_notes
from prism_bench.measure import RankPhase, Recorder, SlowOp, SpanKind
from prism_bench.runner import drain_deferred, error_info
from prism_bench.scenarios.base import PhaseSpec, RunContext, Store
from prism_bench.storage.faults import Fault, close_fault
from prism_bench.storage.posix import IoError
from prism_bench.units import MAX_WAIT_S
from prism_bench.verdict import Failure, outcome

RELEASE = struct.Struct("<q")
END = b"e"
VERIFY = b"v"
WORKER_FD = 3
_PR_SET_PDEATHSIG = 1  # prctl(2)

# A SIGKILLed worker can outlive the signal for a while, as "What SIGKILL cannot
# end" in docs/launch-your-own.md says, so `stop`, and `start` for a worker it
# killed in setup, poll for the exits at most this long.
REAP_S = 5.0
REAP_POLL_S = 0.01
# A rank whose wait for a worker's frame checks the hub checks it after each wait
# this long that brought no whole frame, also partway through one.
HUB_CHECK_S = 1.0
_now = time.monotonic


def read_exact(fd: int, n: int) -> bytes:
    """Read `n` bytes from `fd`, or fewer when it reaches EOF first."""
    data = bytearray()
    while len(data) < n and (chunk := os.read(fd, n - len(data))):
        data += chunk
    return bytes(data)


def write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def become_worker(fd: int, prctl: Callable[..., int]) -> None:
    """Make this forked child a worker on `fd`, whose death signal is SIGKILL,
    set with `prctl`, the prctl(2) that its rank resolved before the fork."""
    os.dup2(fd, WORKER_FD)
    # Closing every other inherited fd, the hub socket and other workers' sockets
    # among them, lets the hub see the rank's socket close when the rank closes it,
    # and lets a dead worker's socket reach EOF in the rank.
    os.closerange(WORKER_FD + 1, os.sysconf("SC_OPEN_MAX"))
    # The rank's `sys.stderr` may write to an fd closed above, as under pytest's
    # capture, so tracebacks go to fd 2 itself.
    sys.stderr = open(2, "w", closefd=False)  # noqa: SIM115
    prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def exit_text(code: int) -> str:
    """Name an `os.waitstatus_to_exitcode` value as `signal <n>` or `exit <code>`."""
    return f"signal {-code}" if code < 0 else f"exit {code}"


def ack(ctx: RunContext) -> bytes:
    """Return the frame a worker writes back for each message of `Workers.exchange`,
    which carries what the worker's store counted since its last frame."""
    return encode_frame({"error": None, "store": ctx.store._delta()})


def release_deadline(t0: int, n: int) -> int:
    """Return `go`, the ns at which each of a rank's `n` workers starts its first op
    of a phase that starts at `t0` when they start together."""
    # The margin covers the release to the workers, which spread 0.93 ms over 128
    # forked agents in one run, so the release order does not stagger the burst.
    # The 20 us per worker is a guess.
    return t0 + 2_000_000 + 20_000 * n


def wait_due(clock: Clock, sleep: Callable[[int], None], due: int) -> int:
    """Wait until `clock` reads `due` or later and return how many ns later it read,
    the go miss. It asks `sleep` for the whole wait, so the wait is as exact as
    the sleep: `ctx.sleep` spins its own last 200 us, and `time.sleep` wakes up
    to the timer slack late."""
    now = clock.now_ns()
    if due > now:
        sleep(due - now)
    while (now := clock.now_ns()) < due:
        pass
    return now - due


def phase_doc(phase: RankPhase) -> tuple[dict[str, Any], array[int]]:
    """Return the JSON fields of `phase`, a phase timed by op spans, but its
    latencies, and the latencies, which travel as a frame's payload."""
    assert isinstance(phase.latencies_ns, array) and phase.op_ends_ns is not None
    doc = {f.name: getattr(phase, f.name) for f in fields(RankPhase)}
    del doc["latencies_ns"]
    doc.update(
        kind=phase.kind.value,
        bytes_per_s=list(phase.bytes_per_s),
        op_ends_ns=list(phase.op_ends_ns),
    )
    return doc, phase.latencies_ns


def rank_phase(doc: dict[str, Any], kind: SpanKind, latencies: array[int]) -> RankPhase:
    """Return the `RankPhase` of a `phase_doc` of a phase of `kind` and its
    `latencies`, ready for `Recorder.merge`."""
    slow = tuple(SlowOp(*op) for op in doc["slow_ops"])
    return RankPhase(
        **{**doc, "kind": kind, "latencies_ns": latencies, "slow_ops": slow}
    )


class Workers:
    """`n` worker processes of one rank, worker k named `name(k)` in messages, such
    as `writer 1 of rank 0`.

    A worker answers with one frame of what `init` returned once `init` has set it
    up. For each phase it reads the phase's `t0` as 8 bytes, runs `body` and
    answers with one frame of its phase and what `body` returned, and after the
    rank's `t1` reads `END`, closes the fds it passed to `ctx.defer_close` and
    runs the work it passed to `ctx.defer_call` by `runner.drain_deferred`,
    and answers with one frame of what `report` returns
    and the error of a close that failed, so work such as bucketing waits or
    closing a file stays out of the phase window. When `runner.drain_deferred`
    raises an error other than an `IoError`, or `report` raises, the frame holds
    that error in place of the report, and the worker stops. A worker given a
    `verify` waits after its last phase until the rank's `verify` asks it to run
    it, and answers with one frame of what it returned. A `body` that runs in
    step with the rank reads the rank's `exchange` messages from `WORKER_FD` and
    answers each with `ack(ctx)`. Each frame a worker writes carries what its
    copy of `ctx.store` counted since its last frame, and the rank adds each
    frame's findings to its own store as it reads the frame. With `watch_hub` a
    rank that waits for a worker's phase frame or answer checks the hub every
    second, and without it that wait is one blocking read until the comm met a
    loss (`_next_frame`). `alive` is the hub's liveness probe that the rank took
    in setup, such as `ctx.comm.check_alive`, which `verify` calls while it
    waits, with or without `watch_hub`, since no phase window holds verify.

    Just before the frame after which it exits, a worker closes by
    `close_fault`, in fd order, each fd above `WORKER_FD` that it holds open for
    writing on a path, such as a SQLite connection's files, which `report` and
    `verify` leave open. That frame is the end frame of a phase whose body or
    report failed, or whose deferred work raised an error other than an
    `IoError`, or of its last phase when it has no `verify`, and otherwise its
    `verify` answer. Before an end frame, the worker counts each close that
    failed in its store as a fault of the phase, worded `<name>: close of <path>
    raised <errno>`. The phase then ends as it would without the close, verify
    still runs, and `verdict.outcome` decides what the fault does to the run. A
    `verify` answer's error carries each close that failed as `close of <path>
    raised <errno>`, after the message of what `verify` raised, whose kind they
    keep, and otherwise with kind `io_error` (exit 4). When the listing of its
    fds raises, or a close raises the `ScenarioError` of EMFILE or ENFILE, which
    is no storage fault, the frame keeps its report or what `verify` returned
    and carries that error as `runner.error_info` gives it, unless deferred
    work, `report`, or `verify` raised first. A worker whose release read comes
    up short, or whose rank closes its socket instead of asking for its verify,
    writes no such frame and closes nothing.

    A worker's phase has as `start_lag_ns` the time from `t0` to the worker's
    first clock read after it. A body that waits for a shared start time before
    its first op returns its own `start_lag_ns` in place of that time, so that the
    wait counts in the lag.
    """

    def __init__(
        self,
        n: int,
        name: Callable[[int], str],
        *,
        watch_hub: bool = True,
        alive: Callable[[], None] | None = None,
    ) -> None:
        self._n = n
        self._name = name
        self._watch_hub = watch_hub
        self._alive = alive
        self.pids: list[int] = []
        """The pid of each worker, in worker order."""
        self._socks: list[socket.socket] = []
        self._release_error: OSError | None = None
        self._exited: dict[int, int] = {}
        self._dead: set[int] = set()
        """The workers whose death `_died` worded, also one whose exit `_code` did
        not see, so `_end` words none of them again."""
        self._store: Store | None = None
        """The rank's store, which `start` keeps for each frame's findings."""
        self.ready: list[Any] = []
        """What each worker's `init` returned, in worker order."""
        self.reports: list[dict[str, Any] | None] = []
        """Reports of the current phase in worker order. None marks a missing
        report, and an interrupted end may leave the list short."""
        self._retired_reports: list[dict[str, Any] | None] | None = None
        self._accepted: list[dict[str, Any] | None] | None = None
        self._unread: set[int] = set()
        """The workers whose phase frame the rank has not read, since a lost rank
        or a failure ended `finish` first."""
        self._partial: dict[int, PartialFrame] = {}
        """The frame that each worker's socket is partway through, by worker
        index, which the next read of that socket reads on from."""

    def start(
        self,
        ctx: RunContext,
        phases: Sequence[PhaseSpec],
        init: Callable[[int], dict[str, Any] | None],
        body: Callable[[PhaseSpec, Recorder], dict[str, Any] | None],
        report: Callable[[], dict[str, Any]],
        verify: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        """Fork the workers, worker k running `init(k)`, then for each of `phases`
        `body(phase, rec)` and `report()`, and with `verify` then `verify()` when
        the rank's `verify` asks, and wait until each is set up, keeping what each
        `init` returned in `ready`. A worker may use `ctx.clock`, `ctx.sleep`,
        `op_range`, `ctx.check`, `ctx.witness`, and `ctx.defer_call`, whose work it
        runs after it reads `END` and before `report`, but nothing else that
        reaches the runner, such as `ctx.comm`, since the runner never sees the
        worker's copy of `ctx`. Its copy of `ctx.store` records a finding
        of `init` under the stage of the step that called `start`, one of a phase
        or of its end under the phase's name, and one of `verify` under `verify`.
        The forking thread blocks every signal but SIGKILL and SIGSTOP, which no
        mask holds, from just before each fork until the worker's pid is in
        `pids` and its socket in the rank's list. A worker ignores SIGINT and
        gives each signal that has a Python handler at its fork its default
        action before it unblocks them. Each process whose pid differs from the
        rank's, which `start` reads before the forks, ends in `os._exit` once its
        setup or its work returns or raises, also when the fork's return raises
        in it, so no handler of the rank and no caller of `start` runs in a
        worker. A signal whose default action ends a process ends the worker in
        the kernel instead.
        A socket pair or fork that fails forks no further worker. The rank reads the
        ready frames of all its workers as they come, until each is whole or its
        socket closed, each wait at most `MAX_WAIT_S`, and takes a frame only when
        it read the frame's last byte before the setup deadline,
        `PRISM_RDZV_TIMEOUT_S` seconds (`rdzv_timeout_s`) after `start` began. Then
        it waits until that deadline for the exit of each worker whose socket
        closed, gives each worker whose ready frame it did not take and that has
        not exited SIGKILL, all of them before it waits for any exit, and waits
        `REAP_S` from then for their exits. Then it raises as `run_phase` does, in
        worker order: a worker whose ready frame it did not take as `<name> (pid
        N) died with <signal or exit> in setup`, with `no exit status` when its
        exit has not come, one whose `init` raised with the kind and words that
        `runner.error_info` gives what it raised, as `<name>: <message>`, and the
        failed socket pair or fork under the index of the worker it did not fork,
        as `runner.error_info` gives the `IoError` (kind `io_error`, exit 4) worded
        `socket of <name> failed: <error>` or `fork of <name> failed: <error>`. It
        adds the findings of every ready frame it took to the rank's store before
        it raises."""
        self._store = ctx.store
        # A child inherits unflushed buffers, and its first collection would copy
        # the parent's object pages without `gc.freeze()`.
        sys.stdout.flush()
        sys.stderr.flush()
        until = _now() + rdzv_timeout_s()
        rank = os.getpid()
        # Resolved before the fork, so that a child sets its death signal with no
        # dlopen(3) or dlsym(3), which read the loader's state that another thread
        # of the rank may have been changing at the fork.
        prctl = ctypes.CDLL(None).prctl
        failures: dict[int, Failure] = {}
        gc.freeze()
        try:
            for k in range(self._n):
                try:
                    mine, theirs = socket.socketpair()
                except OSError as err:
                    failures[k] = self._unforked(ctx, f"socket of {self._name(k)}", err)
                    break
                work = partial(
                    _work, ctx, phases, k, self._name(k), init, body, report, verify
                )
                prior = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
                status = 1
                try:
                    try:
                        if (pid := os.fork()) == 0:
                            status = _worker(work, theirs.fileno(), prctl, rank, prior)
                    finally:
                        # The child ends here, also when the fork's return raised
                        # in it, so the code below runs in the rank alone.
                        if os.getpid() != rank:
                            os._exit(status)
                    self.pids.append(pid)
                    self._socks.append(mine)
                except OSError as err:
                    mine.close()
                    failures[k] = self._unforked(ctx, f"fork of {self._name(k)}", err)
                    break
                finally:
                    theirs.close()
                    signal.pthread_sigmask(signal.SIG_SETMASK, prior)
        finally:
            gc.unfreeze()
        # Waiting for each worker's first frame keeps its setup out of the first
        # phase's window.
        frames = self._ready_frames(until)
        unready = [k for k in range(len(self._socks)) if frames.get(k) is None]
        for k in unready:
            if self._code(k, until) is None:
                with suppress(ProcessLookupError):
                    os.kill(self.pids[k], signal.SIGKILL)
        reaped_by = _now() + REAP_S
        for k in range(len(self._socks)):
            if (got := frames.get(k)) is None:
                failures[k] = self._died(k, "setup", reaped_by)
                continue
            frame = self._take(got[0])
            if (failure := self._failure(k, frame["error"])) is not None:
                failures[k] = failure
                continue
            self.ready.append(frame["ready"])
        _raise(failures)

    def _ready_frames(
        self, until: float
    ) -> dict[int, tuple[dict[str, Any], array[int]] | None]:
        """Read the ready frame of every worker as its bytes come, and return by
        worker index each one whose last byte it read before `until`, a `_now`
        reading, or None for one whose socket it found closed before then. A
        worker missing from what it returns was not ready by then, also one whose
        frame a socket held at `until` or ended in a read that `until` passed. It
        waits by poll(2), which needs no fd, so a full fd table after the forks
        never keeps it from the frames of the workers forked before, and each wait
        lasts at most `MAX_WAIT_S`, since poll(2) takes its timeout as an int of
        ms."""
        got: dict[int, tuple[dict[str, Any], array[int]] | None] = {}
        waiting = select.poll()
        worker_of: dict[int, int] = {}
        for k, sock in enumerate(self._socks):
            waiting.register(sock, select.POLLIN)
            worker_of[sock.fileno()] = k
        while worker_of and (left := until - _now()) > 0:
            for fd, _ in waiting.poll(min(left, MAX_WAIT_S) * 1000):
                k = worker_of[fd]
                try:
                    if (frame := self._read_now(k)) is None:
                        continue
                except EOFError:
                    frame = None
                # A read goes on while bytes keep coming, also past `until`, so the
                # clock is read once the frame has ended.
                if _now() >= until:
                    break
                got[k] = frame
                waiting.unregister(fd)
                del worker_of[fd]
        return got

    def _unforked(self, ctx: RunContext, what: str, err: OSError) -> Failure:
        """Return the failure of `what`, a worker's socket pair or fork, which
        raised `err`, as `runner.error_info` gives the `IoError` (kind `io_error`,
        exit 4) worded `<what> failed: <err>`, under no rank. The workers forked
        before it run their `init`, so `start` reads their ready frames before it
        raises this."""
        failed = IoError(f"{what} failed: {err}")
        failed.__cause__ = err
        return error_info(failed, ctx.rank.rank).model_copy(update={"rank": None})

    def run_phase(
        self,
        ctx: RunContext,
        phase: PhaseSpec,
        rec: Recorder,
        on_dead: Callable[[int], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Release the workers into `phase` at `rec.t0_ns`, merge each one's op
        spans into `rec`, and return each one's frame in worker order: `phase`, the
        JSON fields of its phase, and `extra`, what its `body` returned. It defers
        the end of the phase, which fills `reports`. With `watch_hub` it calls
        `ctx.comm.check_alive` every second while it waits for a worker, so a rank
        lost elsewhere ends the wait with `RankLost`, after the rank takes the
        findings of each frame that this or a later worker has sent. A worker found
        dead is reaped and passed to `on_dead` before the next worker is read.
        When a release send raises an `OSError` other than `ConnectionError`,
        it raises that error before it reads any worker, and the runner records
        it as kind `scenario_error` (exit 4).
        After reading every worker it raises `PrismError` with the outcome that
        `verdict.outcome` gives the workers' failures by worker index, by the rule
        it applies between ranks: a worker that died with kind `rank_lost` (exit
        4), as `writer 1 of rank 0 (pid 4242) died with signal 9 in phase append`,
        and another failure with its own kind, as `writer 1 of rank 0:
        <message>`."""
        # Between t0 and t1 the rank only writes to and reads its workers' sockets
        # and merges in memory, so every span belongs to a worker process.
        self.begin(rec)
        return self.finish(ctx, phase, rec, on_dead)

    def begin(self, rec: Recorder) -> None:
        """Release the workers into a phase at `rec.t0_ns`, the first half of
        `run_phase`, for a rank that `exchange`s messages with them or times the
        release before it calls `finish`. Retire the old reports so the deferred
        end frees them outside the window. Skip a worker whose send raises
        `ConnectionError`. `exchange` or `finish` reports that worker as dead if
        its read hits EOF or raises `ConnectionError`. On any other `OSError`
        from a release send, stop sending and keep the error for the next
        `exchange` or `finish` to raise, so a caller that calls `exchange`
        inside a step fails that step on every rank."""
        self._retired_reports, self.reports = self.reports, []
        release = RELEASE.pack(rec.t0_ns)
        for sock in self._socks:
            try:
                sock.sendall(release)
            except ConnectionError:
                continue
            except OSError as err:
                self._release_error = err
                break

    def exchange(self, ctx: RunContext, phase: PhaseSpec, message: bytes) -> None:
        """Send `message` to every worker in `phase` and wait for each one's
        `ack`, so a rank can run a phase's rounds in step with its workers.
        Raise a saved release error before any send or read. Otherwise wait as
        `run_phase` does and raise as it does once every worker answered or
        died."""
        if self._release_error is not None:
            raise self._release_error
        for sock in self._socks:
            with suppress(ConnectionError):
                sock.sendall(message)
        failures: dict[int, Failure] = {}
        for k in range(self._n):
            try:
                frame, _ = self._next_frame(ctx, k)
            except (EOFError, ConnectionError):
                failures[k] = self._died(k, f"phase {phase.name}", _exit_by(ctx))
                continue
            if (failure := self._failure(k, frame["error"])) is not None:
                failures[k] = failure
        _raise(failures)

    def finish(
        self,
        ctx: RunContext,
        phase: PhaseSpec,
        rec: Recorder,
        on_dead: Callable[[int], None] | None = None,
        accepted: list[dict[str, Any] | None] | None = None,
    ) -> list[dict[str, Any]]:
        """Read each worker's phase frame after `begin`, the second half of
        `run_phase`, which says what it returns and raises. When given the empty
        list `accepted`, leave the frames there in worker order even on failure,
        with None for missing frames before any that arrived."""
        if self._release_error is not None:
            raise self._release_error
        ctx.defer_call(partial(self._end, ctx, phase.name))
        self._unread = set(range(self._n))
        self._accepted = accepted
        failures: dict[int, Failure] = {}
        frames = [] if accepted is None else accepted
        for k in range(self._n):
            try:
                frame, latencies = self._next_frame(ctx, k)
            except (EOFError, ConnectionError):
                self._unread.discard(k)
                frames.append(None)
                failures[k] = self._died(k, f"phase {phase.name}", _exit_by(ctx))
                if on_dead is not None:
                    on_dead(k)
                continue
            self._unread.discard(k)
            if (failure := self._failure(k, frame["error"])) is not None:
                failures[k] = failure
                frames.append(None)
                continue
            frames.append(frame)
            rec.merge(rank_phase(frame["phase"], phase.kind, latencies))
        _raise(failures)
        return cast("list[dict[str, Any]]", frames)

    @staticmethod
    def _keep_phase_frame(
        accepted: list[dict[str, Any] | None] | None, k: int, frame: dict[str, Any]
    ) -> None:
        """Save a phase frame read while draining a worker after a failure."""
        if accepted is not None and frame.get("phase") is not None:
            if len(accepted) <= k:
                accepted.extend([None] * (k + 1 - len(accepted)))
            accepted[k] = frame

    def _failure(self, k: int, error: list[str] | None) -> Failure | None:
        """Return the failure that worker k reported as `error`, its kind and
        message, or None for None."""
        if error is None:
            return None
        kind, message = error
        return Failure(
            kind=ErrorKind(kind), message=f"{self._name(k)}: {message}", rank=None
        )

    def _take(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Add the findings that `frame`, one a worker wrote, carries to the rank's
        store, and return the frame without them."""
        assert self._store is not None
        self._store._add_doc(frame.pop("store"))
        return frame

    def _end(self, ctx: RunContext, phase: str) -> None:
        """End the phase for every worker and keep each one's report in `reports`,
        None for a worker that died or that it left. A worker whose phase frame
        the rank did not read, as when a lost rank ended `finish` first, is read
        only once that frame, which holds `phase`, has come: the rank adds its
        findings to its store and waits for the report after it. Until then the
        worker is still in its phase, which may wait on the lost rank, so the rank
        leaves it with no error, as it leaves a worker whose report misses the
        deadline of its wait (`_ReportWait`). Once every worker sent its report,
        died, or was left, it raises as `run_phase` does, from the death of each
        worker that sent none, unless the phase already raised it, the error of
        each worker whose deferred work, report, or final closes raised
        (`Workers`), as `<name>: <message>`, and, after every worker, one
        `io_error` (exit 4) of the deferred closes that failed, each as
        `<name>: close of <path> raised <errno>`, joined by `; `, so the phase,
        as the runner's own failed close does, ends failed."""
        self._retired_reports = None
        accepted, self._accepted = self._accepted, None
        for sock in self._socks:
            with suppress(ConnectionError):
                sock.sendall(END)
        failures: dict[int, Failure] = {}
        closes: list[str] = []
        wait = _ReportWait()
        for k in range(self._n):
            if k in self._dead:
                # The phase found this worker dead and raised its death.
                self.reports.append(None)
                continue
            if k in self._unread and not self._started(k):
                self.reports.append(None)
                continue
            read = partial(self._read, k)
            try:
                frame = wait.next_frame(ctx, read)
                if frame is not None and "phase" in frame:
                    self._take(frame)
                    self._keep_phase_frame(accepted, k, frame)
                    frame = wait.next_frame(ctx, read)
            except (EOFError, ConnectionError):
                failures[k] = self._died(k, f"phase {phase}", _exit_by(ctx))
                self.reports.append(None)
                continue
            if frame is None:
                self.reports.append(None)
                continue
            self._take(frame)
            self.reports.append(frame["report"])
            if (broke := self._failure(k, frame["broke"])) is not None:
                failures[k] = broke
            if (closed := self._failure(k, frame["error"])) is not None:
                closes.append(closed.message)
        if closes:
            failures[self._n] = Failure(
                kind=ErrorKind.IO_ERROR, message="; ".join(closes), rank=None
            )
        _raise(failures)

    def complete_reports(self) -> list[dict[str, Any]] | None:
        """Return the current phase's reports when all `n` workers reported.
        Otherwise return None so a rank cannot build a raw doc from a subset."""
        reports = [r for r in self.reports if r is not None]
        return reports if len(reports) == self._n else None

    def _next_frame(self, ctx: RunContext, k: int) -> tuple[dict[str, Any], Any]:
        """Return worker k's next frame, its findings taken by `_take`, and its
        payload. With `watch_hub`, and without it once the comm of `ctx` met a
        loss, it checks the hub after each wait that brought no whole frame, also
        partway through one, of `HUB_CHECK_S`, or after a loss of no more than
        what `_left` leaves. On `RankLost` it first takes the frame of each worker
        from k on that has started to come and ends within `HUB_CHECK_S` in all,
        or within what `_left` leaves when that is less, so their findings reach
        the runner, then raises it. Otherwise it waits as long as the frame
        takes."""
        lost = ctx.comm.lost_s() is not None
        if not (self._watch_hub or lost):
            frame, payload = self._whole(k)
            return self._take(frame), payload
        wait = min(HUB_CHECK_S, _left(ctx)) if lost else HUB_CHECK_S
        while (got := self._read(k, wait)) is None:
            try:
                _check_hub(ctx)
            except RankLost:
                self._take_started(k, min(HUB_CHECK_S, _left(ctx)))
                raise
        frame, payload = got
        return self._take(frame), payload

    def _take_started(self, k: int, wait: float) -> None:
        """Take, by `_take`, the frame of each worker from k on that has started to
        come, once it ends within `wait` seconds in all, so a frame that stopped
        partway never holds the rank."""
        until = _now() + wait
        for j in range(k, len(self._socks)):
            if (frame := self._started_frame(j, until)) is not None:
                self._unread.discard(j)
                self._take(frame)
                self._keep_phase_frame(self._accepted, j, frame)

    def _started_frame(self, k: int, until: float) -> dict[str, Any] | None:
        """Return worker k's next frame when it has started to come and ends
        before `until`, a `_now` reading, else None."""
        if not self._started(k):
            return None
        with suppress(EOFError, ConnectionError):
            if (got := self._frame_by(k, until)) is not None:
                return got[0]
        return None

    def _frame_by(
        self, k: int, until: float
    ) -> tuple[dict[str, Any], array[int]] | None:
        """Return worker k's next frame once its last byte is in by `until`, a
        `_now` reading, else None, reading what its socket holds already also
        after `until`, as `_read_now` reads it."""
        got = self._read_now(k)
        while got is None and (left := until - _now()) > 0:
            got = self._read(k, left)
        return got

    def _started(self, k: int) -> bool:
        """Return whether worker k's next frame has started to come: part of it
        was read, or its socket holds bytes or has closed."""
        held = self._partial.get(k)
        if held is not None and held.started:
            return True
        return _readable(self._socks[k], 0.0)

    def _read_now(self, k: int) -> tuple[dict[str, Any], array[int]] | None:
        """Read what worker k's socket holds of its next frame without waiting, and
        return the frame once its last byte is in, else None. Raises `EOFError`
        when the socket closes first and `OSError` when it fails."""
        frame = self._partial.setdefault(k, PartialFrame()).read(self._socks[k])
        if frame is not None:
            del self._partial[k]
        return frame

    def _read(self, k: int, wait: float) -> tuple[dict[str, Any], array[int]] | None:
        """Wait at most `wait` seconds for worker k's socket to hold more of its
        next frame, then read it as `_read_now` does."""
        if _readable(self._socks[k], wait):
            return self._read_now(k)
        return None

    def _whole(self, k: int) -> tuple[dict[str, Any], array[int]]:
        """Return worker k's next frame, waiting as long as it takes, as
        `_read_now` reads it."""
        while True:
            _readable(self._socks[k], None)
            if (frame := self._read_now(k)) is not None:
                return frame

    def _died(self, k: int, where: str, until: float | None) -> Failure:
        """Return the failure of worker k, which died in `where`: kind
        `rank_lost`, as a lost rank, since the findings it recorded after its last
        frame are lost with it, worded with its exit (`exit_text`), or with `no
        exit status` when it has not exited by `until` (`_code`). The rank's store
        counts the death as an `unsent` finding in its words, which reaches rank 0
        as the store does, however the failure's words end up worded."""
        self._dead.add(k)
        code = self._code(k, until)
        how = "no exit status" if code is None else exit_text(code)
        words = f"{self._name(k)} (pid {self.pids[k]}) died with {how} in {where}"
        assert self._store is not None, "start keeps the store before any read"
        self._store._add(self._store._stage, "unsent", None, "", words)
        return Failure(kind=ErrorKind.RANK_LOST, message=words, rank=None)

    def _code(self, k: int, until: float | None) -> int | None:
        """Wait for worker k once and return its `os.waitstatus_to_exitcode`. With
        `until`, a `_now` reading, it polls for the exit every `REAP_POLL_S` until
        then, and returns None when the worker has not exited by then, as one
        stuck in its exit after its socket closed has not. With None it waits as
        long as the exit takes."""
        if k not in self._exited:
            pid = self.pids[k]
            if until is None:
                status = os.waitpid(pid, 0)[1]
            else:
                while (got := os.waitpid(pid, os.WNOHANG))[0] == 0:
                    if _now() >= until:
                        return None
                    time.sleep(REAP_POLL_S)
                status = got[1]
            self._exited[k] = os.waitstatus_to_exitcode(status)
        return self._exited[k]

    def verify(self, window: int) -> tuple[list[dict[str, Any]], list[ScenarioError]]:
        """Ask the workers, after their last phase, to run their `verify`, at most
        `window` at a time, take the findings of the answers in worker order,
        whichever answered first, and return the frame of each one that answered,
        in worker order: `verify`, what its `verify` returned, and `error`, null or
        the kind and message of what it raised, with the closes that failed
        after it (`Workers`), and beside them, in worker order,
        the `ScenarioError` (kind `rank_lost`, exit 4) of each worker that died
        before it answered, as `agent 1 (pid 4242) died with signal 9 in verify`.
        A worker exits once it has answered. The rank judges every frame that came
        back. With `alive` it calls `alive` after each wait of `HUB_CHECK_S` that
        brought no whole answer, also partway through one, and on a `RankLost`
        that the probe raises it first takes, in worker order, the findings of
        each answer it read and of each answer that has started to come and
        ends within `HUB_CHECK_S` in all, or within half of `finish_timeout_s()`
        when that is less, which is what `_left` leaves just after the loss that
        the probe met, then raises it."""
        frames: dict[int, dict[str, Any]] = {}
        waiting = iter(range(len(self._socks)))
        with selectors.DefaultSelector() as asked:
            while True:
                while len(asked.get_map()) < window:
                    if (k := next(waiting, None)) is None:
                        break
                    with suppress(ConnectionError):
                        self._socks[k].sendall(VERIFY)
                        asked.register(self._socks[k], selectors.EVENT_READ, k)
                if not asked.get_map():
                    break
                ready = asked.select(None if self._alive is None else HUB_CHECK_S)
                if self._read_answers(asked, ready, frames) or self._alive is None:
                    continue
                try:
                    self._alive()
                except RankLost:
                    # The answers already read, and those that have started to
                    # come, carry findings that the rank keeps before it leaves.
                    until = _now() + min(HUB_CHECK_S, finish_timeout_s() / 2)
                    for key in list(asked.get_map().values()):
                        if (frame := self._started_frame(key.data, until)) is not None:
                            frames[key.data] = frame
                    for k in sorted(frames):
                        self._take(frames[k])
                    raise
        died = [
            self._died(k, "verify", None)
            for k in range(len(self._socks))
            if k not in frames
        ]
        deaths = [ScenarioError(d.kind, d.message) for d in died]
        return [self._take(frames[k]) for k in sorted(frames)], deaths

    def _read_answers(
        self,
        asked: selectors.BaseSelector,
        ready: list[tuple[selectors.SelectorKey, int]],
        frames: dict[int, dict[str, Any]],
    ) -> bool:
        """Read on the verify answer of each worker that `ready` names, as
        `_read_now` does, into `frames` by worker index once it is whole, stop
        `asked` watching each worker whose answer is whole or that died, which
        reads as none, and return whether any answer came whole."""
        whole = False
        for key, _ in ready:
            with suppress(EOFError, ConnectionError):
                if (got := self._read_now(key.data)) is None:
                    continue
                frames[key.data] = got[0]
                whole = True
            asked.unregister(key.fileobj)
        return whole

    def stop(self, ctx: RunContext) -> None:
        """Close every worker's socket, SIGKILL each worker not yet reaped, and
        reap each one that has exited, polling every `REAP_POLL_S` until every
        worker is reaped or `REAP_S` has passed, and after the comm of `ctx` met
        a loss no longer than what `_left` leaves, with one poll at least, so
        teardown always ends. A worker that has not exited by the last poll
        stays unreaped. A close that raises `OSError` stops neither the other
        closes nor the kills and reaps, and `stop` then raises the first such
        `OSError`. A second call finds nothing to stop."""
        socks, self._socks = self._socks, []
        close_error: OSError | None = None
        for sock in socks:
            try:
                sock.close()
            except OSError as err:
                if close_error is None:
                    close_error = err
        live = [pid for k, pid in enumerate(self.pids) if k not in self._exited]
        self.pids = []
        for pid in live:
            with suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        lost = ctx.comm.lost_s() is not None
        until = _now() + (min(REAP_S, _left(ctx)) if lost else REAP_S)
        while live:
            live = [pid for pid in live if os.waitpid(pid, os.WNOHANG)[0] == 0]
            if not live or _now() >= until:
                break
            time.sleep(REAP_POLL_S)
        if close_error is not None:
            raise close_error


def _raise(failures: Mapping[int, Failure]) -> None:
    """Raise as `PrismError` the outcome that `verdict.outcome` gives `failures`,
    the failures of a rank's workers by worker index, with a failed fork under the
    index of the worker it did not fork and the joined closes of `Workers._end`
    after every worker, or return when there is none. A worker's index is no
    rank, so no note names one."""
    if (lead := outcome(failures, {}, [], frozenset(), ranked=False)) is not None:
        raise PrismError(lead.kind, lead.message)


def _readable(sock: socket.socket, timeout_s: float | None) -> bool:
    """Return whether `sock` has bytes or its end to read within `timeout_s`, or
    with no bound when it is None, by poll(2), which takes an fd of any number,
    where select(2) refuses one at or above FD_SETSIZE, 1024, as the last sockets
    of a rank with 1024 workers are."""
    poll = select.poll()
    poll.register(sock, select.POLLIN)
    return bool(poll.poll(None if timeout_s is None else timeout_s * 1000))


def _check_hub(ctx: RunContext) -> None:
    """Raise `RankLost` once a rank is lost, by `Comm.check_alive` of `ctx.comm`,
    the one hub check of every wait for a worker."""
    ctx.comm.check_alive()


def _exit_by(ctx: RunContext) -> float | None:
    """Return the `_now` reading until which the rank waits for the exit of a worker
    that died in a phase once the comm of `ctx` met a loss, what `_left` leaves,
    or None before any loss, when it waits as long as the exit takes."""
    return None if ctx.comm.lost_s() is None else _now() + _left(ctx)


def _left(ctx: RunContext) -> float:
    """Return the seconds left of half of `finish_timeout_s()` since the comm of
    `ctx` first met a loss (`Comm.lost_s`), or half of it when it has met none.
    After a loss, `Workers._next_frame`, `Workers._take_started`,
    `Workers.verify`, and `_ReportWait` wait for workers' frames, and `_exit_by`
    and `Workers.stop` for workers' exits, no longer than that."""
    return max(finish_timeout_s() / 2 - (ctx.comm.lost_s() or 0.0), 0.0)


class _ReportWait:
    """The waits of one end of a phase for its workers' frames. Each checks the hub
    and then waits up to `HUB_CHECK_S`, until a check finds a rank lost. From then
    on every wait ends at one deadline, once the time `_left` gives at that check
    has passed."""

    def __init__(self) -> None:
        self._until: float | None = None

    def next_frame(
        self,
        ctx: RunContext,
        read: Callable[[float], tuple[dict[str, Any], array[int]] | None],
    ) -> dict[str, Any] | None:
        """Return the header of the next frame that `read` gives within the waits
        it is handed, checking the hub of `ctx.comm`, or None when the deadline
        passed before the frame ended."""
        while True:
            if self._until is None:
                try:
                    _check_hub(ctx)
                except RankLost:
                    self._until = _now() + _left(ctx)
            left = (
                HUB_CHECK_S if self._until is None else max(self._until - _now(), 0.0)
            )
            if (got := read(left)) is not None:
                return got[0]
            if left == 0.0:
                return None


def _worker(
    work: Callable[[], int],
    fd: int,
    prctl: Callable[..., int],
    rank: int,
    mask: set[int | signal.Signals],
) -> int:
    """Run in the child of a fork of `Workers.start` and return its exit status:
    give each signal that has a Python handler its default action and ignore
    SIGINT, make the child a worker on `fd` with `become_worker`, return 0 at once
    when `rank`, its parent's pid at the fork, is no longer its parent, and
    otherwise set the signal mask back to `mask` and return what `work`, its
    `_work`, returns. A raise prints its traceback and returns 1."""
    try:
        # Read after the fork, so a handler that the rank set after an earlier
        # fork is reset too.
        for sig in signal.valid_signals():
            if callable(signal.getsignal(sig)):
                signal.signal(sig, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        become_worker(fd, prctl)
        # A rank that died before the prctl(2) call sends no death signal, so the
        # worker ends at once.
        if os.getppid() != rank:
            return 0
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        return work()
    except BaseException:  # noqa: BLE001, no rank code may run here
        traceback.print_exc()
        return 1


def _close_writable() -> list[Fault]:
    """Close by `close_fault`, in ascending fd order, each fd above `WORKER_FD`
    that this process holds open for writing, by the `F_GETFL` of fcntl(2), on a
    path, one whose `/proc/self/fd` link starts with `/`, and return the `Fault`
    of each close that failed. The link holds the resolved path, which can hold
    bytes that are not UTF-8 when a symlink leads there from a target that is
    UTF-8, so the path shows each such byte escaped, as `\\xff`. Skip an fd
    whose `F_GETFL` or link read raises `OSError`, as the listing's own fd does
    once the listing has closed it. An `OSError` of the listing, and the
    `ScenarioError` that `faults.classify` raises for a close's EMFILE or
    ENFILE, propagate."""
    faults: list[Fault] = []
    for fd in sorted(map(int, os.listdir("/proc/self/fd"))):
        if fd <= WORKER_FD:
            continue
        try:
            if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
                continue
            path = os.readlink(f"/proc/self/fd/{fd}".encode()).decode(
                errors="backslashreplace"
            )
        except OSError:
            continue
        if path.startswith("/") and (fault := close_fault(fd, path)) is not None:
            faults.append(fault)
    return faults


def _work(
    ctx: RunContext,
    phases: Sequence[PhaseSpec],
    k: int,
    name: str,
    init: Callable[[int], dict[str, Any] | None],
    body: Callable[[PhaseSpec, Recorder], dict[str, Any] | None],
    report: Callable[[], dict[str, Any]],
    verify: Callable[[], dict[str, Any]] | None,
) -> int:
    """Run worker k on `WORKER_FD` as `Workers` says, with `name` as the worker's
    name in the faults it counts, and stop after a phase that failed. Return its
    exit status, 1 when its `init` raised and 0 otherwise."""
    # The fork copied the rank's store, which the rank counts itself, so the
    # deltas this worker sends start from here.
    ctx.store._delta()
    try:
        ready = init(k)
    except Exception as err:  # noqa: BLE001, the rank reports it
        unready = error_info(err, ctx.rank.rank)
        error = [unready.kind.value, unready.message]
        unready_frame = {"ready": None, "error": error, "store": ctx.store._delta()}
        write_all(WORKER_FD, encode_frame(unready_frame))
        return 1
    ready_frame = {"ready": ready, "error": None, "store": ctx.store._delta()}
    write_all(WORKER_FD, encode_frame(ready_frame))
    for i, phase in enumerate(phases):
        head = read_exact(WORKER_FD, RELEASE.size)
        if len(head) < RELEASE.size:
            break
        (t0,) = RELEASE.unpack(head)
        ctx.store._stage = phase.name
        wake = ctx.clock.now_ns() - t0
        rec = Recorder(
            ctx.clock,
            rank=ctx.rank.rank,
            name=phase.name,
            kind=phase.kind,
            t0_ns=t0,
        )
        failed = None
        try:
            extra = body(phase, rec)
        except Exception as err:  # noqa: BLE001, the rank reports it
            failed = error_info(err, ctx.rank.rank)
        seen = ctx.store._delta()
        if failed is None:
            lag = wake if extra is None else extra.pop("start_lag_ns", wake)
            done = replace(rec.finish(ctx.clock.now_ns()), start_lag_ns=lag)
            doc, latencies = phase_doc(done)
            frame = encode_frame(
                {"phase": doc, "extra": extra, "error": None, "store": seen},
                latencies,
            )
        else:
            error = [failed.kind.value, failed.message]
            frame = encode_frame({"phase": None, "error": error, "store": seen})
        write_all(WORKER_FD, frame)
        read_exact(WORKER_FD, len(END))
        closed = broke = None
        try:
            drain_deferred(ctx)
        except IoError as err:
            closed = [err.kind.value, err.message + error_notes(err)]
        except Exception as err:  # noqa: BLE001, the rank reports it
            broke = error_info(err, ctx.rank.rank)
        reported = None
        if broke is None:
            try:
                reported = report()
            except Exception as err:  # noqa: BLE001, the rank reports it
                broke = error_info(err, ctx.rank.rank)
        if (
            failed is not None
            or broke is not None
            or (verify is None and i == len(phases) - 1)
        ):
            try:
                faults = _close_writable()
            except (OSError, PrismError) as err:
                if broke is None:
                    broke = error_info(err, ctx.rank.rank)
            else:
                if faults:
                    check = ctx.check(phase.name)
                    for fault in faults:
                        check.met(fault, name)
        end = {
            "report": reported,
            "error": closed,
            "broke": None if broke is None else [broke.kind.value, broke.message],
            "store": ctx.store._delta(),
        }
        write_all(WORKER_FD, encode_frame(end))
        if failed is not None or broke is not None:
            break
    else:
        # A rank that closes the socket instead, as `stop` does, ends the worker.
        if verify is not None and read_exact(WORKER_FD, len(VERIFY)) == VERIFY:
            ctx.store._stage = "verify"
            answer: dict[str, Any]
            try:
                answer = {"verify": verify(), "error": None}
            except Exception as err:  # noqa: BLE001, the rank reports it
                failed = error_info(err, ctx.rank.rank)
                answer = {"verify": None, "error": [failed.kind.value, failed.message]}
            try:
                faults = _close_writable()
            except (OSError, PrismError) as err:
                if answer["error"] is None:
                    failed = error_info(err, ctx.rank.rank)
                    answer["error"] = [failed.kind.value, failed.message]
            else:
                if faults:
                    message = "; ".join(fault.text for fault in faults)
                    if (prior := answer["error"]) is None:
                        answer["error"] = [ErrorKind.IO_ERROR.value, message]
                    else:
                        prior[1] = f"{prior[1]}; {message}"
            answer["store"] = ctx.store._delta()
            write_all(WORKER_FD, encode_frame(answer))
    return 0
