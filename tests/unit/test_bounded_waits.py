# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every wait that a peer or a child can stretch ends by its stated bound: a frame
sent to a peer that stops reading, while a peer that closes after its frame is not
lost, a muted link whose peer closes or resets, a join that a connection sends no
hello on, a length a connection claims, a rank's wait for a worker process when
another rank is lost, and a remote step, local probe, workflow op, fio run, agent
or worker teardown, or launcher whose child survives SIGKILL. Each case asserts
the outcome, a case with a killed child also that the child still lived when the
call returned, and no assertion can fail on a slow host."""

from __future__ import annotations

import contextlib
import os
import select
import selectors
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import tracemalloc
from array import array
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from support.forked import in_fork
from support.ranks import HANG_S, free_port

from prism_bench import command, runner
from prism_bench.clock import MonotonicClock
from prism_bench.dist import comm as comm_module
from prism_bench.dist import launch as launch_module
from prism_bench.dist.comm import (
    LocalComm,
    RankLost,
    TcpHubComm,
    encode_frame,
    read_frame,
    send_frame,
)
from prism_bench.dist.launch import RankCount, launch
from prism_bench.measure import Recorder, SpanKind
from prism_bench.remote import exec as remote_exec
from prism_bench.scenarios import agent as agent_module
from prism_bench.scenarios import child
from prism_bench.scenarios import fio as fio_module
from prism_bench.scenarios import workers as workers_module
from prism_bench.scenarios.base import PhaseSpec, RunContext, Store
from prism_bench.scenarios.fio import FioJob
from prism_bench.sites.profile import SshAccess
from prism_bench.storage.cache import CachePolicy

DEADLINE_S = 0.3
BIG = 32 * 2**20

Reader = Callable[[socket.socket], None]


def _drain(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while sock.recv(1 << 20):
            pass


def _trickle(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        while sock.recv(1 << 16):
            time.sleep(0.02)


READERS: dict[str, Reader] = {
    "drains": _drain,
    "silent": lambda sock: None,
    "trickles": _trickle,
}


@contextlib.contextmanager
def _pair() -> Iterator[tuple[socket.socket, socket.socket]]:
    with socket.create_server(("127.0.0.1", 0)) as server:
        sender = socket.create_connection(server.getsockname())
        receiver, _ = server.accept()
    with sender, receiver:
        yield sender, receiver


@pytest.mark.parametrize(
    ("size", "deadline_s", "reader", "outcome"),
    [
        (BIG, HANG_S, "drains", "returned"),
        (BIG, DEADLINE_S, "silent", "TimeoutError"),
        (BIG, DEADLINE_S, "trickles", "TimeoutError"),
        (40, -1.0, "drains", "returned"),
    ],
    ids=["drains", "silent", "trickles", "small frame past its deadline"],
)
def test_send_frame_ends_by_its_deadline(
    size: int, deadline_s: float, reader: str, outcome: str
) -> None:
    """A frame to a peer that stops reading, or that reads 64 KiB every 20 ms and
    so would take 10 s, ends in `TimeoutError` once its one 0.3 s deadline passes,
    where a deadline that restarted with each partial send would let the
    trickled frame through. A peer that reads takes the whole frame by a far
    deadline, and a frame that fits the socket buffer goes even when the deadline
    has already passed."""
    with _pair() as (sender, receiver):
        threading.Thread(target=READERS[reader], args=(receiver,), daemon=True).start()
        start = time.monotonic()
        ended: list[tuple[str, float]] = []

        def send() -> None:
            try:
                send_frame(sender, bytes(size), start + deadline_s)
                ended.append(("returned", time.monotonic() - start))
            except TimeoutError:
                ended.append(("TimeoutError", time.monotonic() - start))

        # In a thread, so a send that never ends fails the test, not the shard.
        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        thread.join(HANG_S)
        timeout = sender.gettimeout()
    [(got, seconds)] = ended or [("blocked", HANG_S)]
    assert (got, timeout) == (outcome, None)
    if outcome == "TimeoutError":
        assert seconds >= DEADLINE_S, seconds


def _prefix(json_len: int) -> bytes:
    return struct.pack("!II", json_len, 0)


HELLO = encode_frame({"op": "hello", "seq": 0, "obj": 1})


FRAME = encode_frame({"op": "p2p"}, array("q", range(400_000)))


@pytest.mark.parametrize(
    ("sent", "outcome", "limit"),
    [
        (_prefix(2**28) + bytes(100), "EOFError", 2 * 2**20),
        (FRAME, "399999", 3 * len(FRAME)),
    ],
    ids=["claims 256 MiB, sends 100 bytes", "3.2 MB frame"],
)
def test_read_frame_allocates_what_arrives(
    sent: bytes, outcome: str, limit: int
) -> None:
    """A frame's buffer grows with the bytes that arrive, so a prefix that claims
    256 MiB from a peer that closes after 100 bytes costs under 2 MiB, and a frame
    past 1 MiB still arrives whole, its buffer and payload within three times its
    size. A child forked from the test thread runs the sender and the receiver
    and traces them, so no other thread's allocations count."""

    def traced() -> tuple[str, int]:
        with _pair() as (sender, receiver):

            def send() -> None:
                sender.sendall(sent)
                sender.close()

            # A frame larger than the socket buffers only fits while the receiver
            # reads, so the sender runs beside it.
            writer = threading.Thread(target=send)
            tracemalloc.start()
            writer.start()
            try:
                got = str(read_frame(receiver, time.monotonic() + HANG_S)[1][-1])
            except EOFError:
                got = "EOFError"
            finally:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                writer.join()
        return got, peak

    got, peak = in_fork(traced)
    assert (got, peak < limit) == (outcome, True), peak


@pytest.mark.parametrize(
    "probe",
    [
        _prefix(2**28),
        _prefix(9) + b"not json!",
        encode_frame({"op": "arrive", "seq": 0, "obj": 1}),
        encode_frame({"op": "hello", "seq": 0, "obj": 5}),
        encode_frame({"op": "hello", "seq": 0, "obj": True}),
        encode_frame({"op": "hello", "seq": 0, "obj": "1"}),
        HELLO + encode_frame({"op": "p2p", "seq": 0, "obj": "impostor"}),
    ],
    ids=[
        "claims 256 MiB",
        "no json",
        "another op",
        "rank out of range",
        "bool rank",
        "text rank",
        "second hello for rank 1",
    ],
)
def test_the_join_drops_a_connection_that_sends_no_hello(probe: bytes) -> None:
    """Rank 0 of three closes a connection whose first frame is no hello for a
    rank it still waits for, such as a second hello for rank 1, before it
    allocates for a length the frame claims, so the join peaks under 1 MiB where
    one probe claims 256 MiB. It keeps the real rank 1, whose next frame it reads
    from that rank's link, and joins rank 2. A child forked from the test thread
    runs the dialer and the hub and traces the join, so no other thread's
    allocations count."""

    def traced() -> tuple[str, bytes, int]:
        port = free_port()
        links: list[socket.socket] = []

        def dial() -> None:
            links.append(_connect(port))
            links[0].sendall(HELLO)
            links[0].sendall(
                encode_frame({"op": "p2p", "seq": 0, "obj": "from rank 1"})
            )
            time.sleep(0.05)
            links.append(_connect(port))
            links[1].sendall(probe)
            time.sleep(0.05)
            links.append(_connect(port))
            links[2].sendall(encode_frame({"op": "hello", "seq": 0, "obj": 2}))

        tracemalloc.start()
        try:
            threading.Thread(target=dial, daemon=True).start()
            comm = TcpHubComm(0, 3, ("127.0.0.1", port), HANG_S)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        try:
            got = comm.recv(1)
            links[1].settimeout(HANG_S)
            try:
                dropped = links[1].recv(1)
            except ConnectionResetError:
                # Closed with the probe's bytes unread, which sends a reset
                # (tcp(7)).
                dropped = b""
        finally:
            comm.close()
            for link in links:
                link.close()
        return got, dropped, peak

    got, dropped, peak = in_fork(traced)
    assert (got, dropped, peak < 2**20) == ("from rank 1", b"", True), peak


def _connect(port: int) -> socket.socket:
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port))
        except ConnectionRefusedError:
            time.sleep(0.01)


def _fill(link: socket.socket) -> None:
    """Send on `link` until the kernel takes no more, as when its peer stops
    reading, in rounds that let the receive buffer grow first."""
    link.setblocking(False)
    idle = 0
    while idle < 5:
        moved = 0
        for size in (1 << 16, 1 << 10, 1):
            with contextlib.suppress(BlockingIOError):
                while True:
                    moved += link.send(bytes(size))
        idle = idle + 1 if moved == 0 else 0
        time.sleep(0.05)
    link.setblocking(True)


class _WaitClock:
    """Stands in for `time` and `selectors` in comm.py: `monotonic` moves only by
    the timeout of a select that found no ready link, so a deadline passes only
    while comm.py waits, however long the host stalls it between two steps."""

    EVENT_READ, EVENT_WRITE = selectors.EVENT_READ, selectors.EVENT_WRITE

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def DefaultSelector(self) -> selectors.BaseSelector:
        clock = self

        class Selector(selectors.DefaultSelector):
            def select(
                self, timeout: float | None = None
            ) -> list[tuple[selectors.SelectorKey, int]]:
                ready = super().select(timeout)
                if not ready and timeout is not None:
                    clock.now += timeout
                return ready

        return Selector()


@pytest.mark.parametrize(
    ("arrive", "outcome", "clock_waits"),
    [
        ((2,), "TimeoutError: rank 1 did not arrive", True),
        ((1, 2), "TimeoutError: rank 2 stopped reading", False),
    ],
    ids=["abort to it", "release to it"],
)
def test_a_peer_that_stops_reading_holds_no_barrier_past_its_bound(
    arrive: tuple[int, ...],
    outcome: str,
    clock_waits: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 of three runs `barrier(0.3)` while rank 2 has stopped reading with a
    full link. Rank 0's release to rank 2 ends at the barrier's deadline, and its
    abort to rank 2, after a silent rank 1, within the abort bound, here 0.3 s,
    where an unbounded send would wait for rank 2 for good. Rank 0 runs on a
    clock that moves only while it waits in a select, so it reads both arrivals in
    time. Neither wait ends before the barrier's 0.3 s: the wait for rank 1 on
    that clock, and the release, a socket wait that the clock does not see, in
    real time. A host that stalls only makes either wait longer."""
    monkeypatch.setattr(comm_module, "_ABORT_S", DEADLINE_S)
    clock = _WaitClock()
    monkeypatch.setattr(comm_module, "selectors", clock)
    with _hub_of_three() as (comm, peers):
        _fill(comm._links[1])
        for rank in arrive:
            peers[rank - 1].sendall(encode_frame({"op": "arrive", "seq": 1}))
        monkeypatch.setattr(comm_module, "time", clock)
        ended: list[str] = []
        waited: list[float] = []

        def wait() -> None:
            start = time.monotonic()
            try:
                comm.barrier(DEADLINE_S)
                ended.append("returned")
            except TimeoutError as err:
                ended.append(f"TimeoutError: {err}")
            waited.append(clock.now if clock_waits else time.monotonic() - start)

        waiter = threading.Thread(target=wait, daemon=True)
        waiter.start()
        waiter.join(HANG_S)
    assert (ended or ["blocked"], [w >= DEADLINE_S for w in waited]) == (
        [outcome],
        [True],
    )


@contextlib.contextmanager
def _hub_of_three() -> Iterator[tuple[TcpHubComm, list[socket.socket]]]:
    """Yield rank 0 of three, joined, and the sockets of ranks 1 and 2."""
    port = free_port()
    made: list[TcpHubComm] = []
    joined = threading.Thread(
        target=lambda: made.append(TcpHubComm(0, 3, ("127.0.0.1", port), HANG_S))
    )
    joined.start()
    peers = [_connect(port) for _ in range(2)]
    try:
        for rank, peer in enumerate(peers, 1):
            peer.sendall(encode_frame({"op": "hello", "seq": 0, "obj": rank}))
        joined.join(HANG_S)
        [comm] = made
        yield comm, peers
    finally:
        for peer in peers:
            peer.close()
        for comm in made:
            comm.close()


@pytest.mark.skipif(not hasattr(select, "POLLRDHUP"), reason="needs POLLRDHUP")
@pytest.mark.parametrize(
    ("case", "barrier", "docs", "gone"),
    [
        pytest.param("fin", None, {0: "doc 0", 2: "doc 2"}, {1}, id="fin"),
        pytest.param("rst", "lost rank 1", {0: "doc 0", 2: "doc 2"}, {1}, id="rst"),
        pytest.param(
            "finish-fin",
            "lost rank 1",
            {0: "doc 0", 1: "doc 1", 2: "doc 2"},
            set(),
            id="finish-fin",
        ),
        pytest.param(
            "finish-rst",
            "lost rank 1",
            {0: "doc 0", 1: "doc 1", 2: "doc 2"},
            set(),
            id="finish-rst",
        ),
    ],
)
def test_the_next_barrier_reads_a_muted_link_whose_peer_closed(
    case: str,
    barrier: str | None,
    docs: dict[int, str],
    gone: set[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 sends its gather frame and its next frame together, so rank 0 mutes its
    link in the gather, and then rank 1 closes or resets. Rank 0's barrier still reads
    that link, so it returns or names rank 1 lost instead of waiting out its bound.
    Finish keeps rank 1's doc when its next frame was its finish frame."""
    muted = threading.Event()
    barrier_ended = threading.Event()
    gathered: list[list[int] | None] = []
    barriers: list[str | None] = []
    written: list[tuple[dict[int, object], set[int]]] = []
    collective: threading.Thread | None = None

    class WatchForMute(selectors.DefaultSelector):
        def unregister(self, fileobj: Any) -> selectors.SelectorKey:
            key = super().unregister(fileobj)
            if threading.current_thread() is collective and key.data == 1:
                muted.set()
            return key

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=WatchForMute,
            PollSelector=selectors.PollSelector,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def write(
        docs: dict[int, object], gone: set[int], _late: dict[int, list[object]]
    ) -> None:
        written.append((docs, gone))

    with _hub_of_three() as (comm, (peer1, peer2)):

        def rank0() -> None:
            gathered.append(comm.gather(0))
            try:
                comm.barrier(HANG_S)
                barriers.append(None)
            except RankLost as err:
                barriers.append(err.message)
            except TimeoutError as err:
                barriers.append(f"TimeoutError: {err}")
            barrier_ended.set()
            comm.finish("doc 0", write, HANG_S)

        collective = threading.Thread(target=rank0, daemon=True)
        collective.start()
        arrive = encode_frame({"op": "arrive", "seq": 2})
        later = (
            encode_frame({"op": "finish", "seq": 1, "obj": "doc 1"})
            if case.startswith("finish-")
            else arrive
        )
        peer1.sendall(encode_frame({"op": "gather", "seq": 1, "obj": 1}) + later)
        assert muted.wait(HANG_S), "rank 0 did not mute rank 1's link"
        if case.endswith("rst"):
            peer1.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
        peer1.close()
        hung_up = select.poll()
        hung_up.register(comm._links[0], select.POLLRDHUP)
        assert hung_up.poll(int(HANG_S * 1000)), "rank 1's close did not reach rank 0"
        peer2.sendall(encode_frame({"op": "gather", "seq": 1, "obj": 2}) + arrive)
        if barrier_ended.wait(HANG_S):
            peer2.sendall(encode_frame({"op": "finish", "seq": 2, "obj": "doc 2"}))
        collective.join(HANG_S)
        assert not collective.is_alive(), "rank 0 did not finish"

    assert gathered == [[0, 1, 2]]
    assert barriers == [barrier]
    assert written == [(docs, gone)]


def test_a_peer_that_closes_after_its_broadcast_frame_is_not_lost() -> None:
    """Rank 0 of three broadcasts a 32 MiB frame, which has no deadline. Rank 1
    reads its whole frame and closes, as a peer may after a broadcast, before rank
    2 reads any of its own. The broadcast returns, where a send that read rank 1's
    clean close as a loss would raise `RankLost` naming rank 1."""
    ended: list[str] = []
    closed = threading.Event()

    def read_and_close(sock: socket.socket) -> None:
        read_frame(sock, time.monotonic() + HANG_S)
        sock.close()
        closed.set()

    def drain_after_close(sock: socket.socket) -> None:
        closed.wait(HANG_S)
        _drain(sock)

    with _hub_of_three() as (comm, peers):
        threads = [
            threading.Thread(target=reader, args=(peer,), daemon=True)
            for reader, peer in zip((read_and_close, drain_after_close), peers)
        ]
        for thread in threads:
            thread.start()

        def broadcast() -> None:
            try:
                comm.broadcast(array("q", bytes(BIG)))
                ended.append("returned")
            except comm_module.RankLost as err:
                ended.append(f"RankLost: {err}")

        # In a thread, so a send that never ends fails the test, not the shard.
        sender = threading.Thread(target=broadcast, daemon=True)
        sender.start()
        sender.join(HANG_S)
        comm.close()
        for thread in threads:
            thread.join(HANG_S)
    assert (ended or ["blocked"], closed.is_set()) == (["returned"], True)


def _end(pidfile: Path) -> bool:
    """Return whether the process that `pidfile` names still lived, and kill and
    reap it, since the call left it as a child of this test process. Waits for its
    whole pid line first, since a child the call left running may not have written
    it yet."""
    until = time.monotonic() + HANG_S
    while not (pidfile.exists() and pidfile.read_text().endswith("\n")):
        if time.monotonic() > until:
            return False
        time.sleep(0.01)
    pid = int(pidfile.read_text())
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return False
    # subprocess reaps the children of Popen objects it has dropped whenever it
    # starts another child, so the killed process may be gone before this wait.
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, 0)
    return True


def test_a_child_that_survives_its_kill_ends_the_step_by_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child past its deadline that outlives SIGKILL, as one stuck in the kernel
    does, ends `run_child` with rc -9 once the reap and pipe waits pass, where an
    unbounded wait would last the child's 30 s sleep. Here the kill is a no-op."""
    monkeypatch.setattr(remote_exec, "_kill_group", lambda proc: None)
    monkeypatch.setattr(remote_exec, "_REAP_S", 0.2)
    monkeypatch.setattr(remote_exec, "_JOIN_S", 0.1)
    pidfile = tmp_path / "pid"
    argv = ["sh", "-c", f'echo $$ > "{pidfile}"; exec sleep {HANG_S}']
    lived = False
    try:
        child = remote_exec.run_child(argv, b"", time.monotonic() + DEADLINE_S, 4096)
    finally:
        lived = _end(pidfile)
    assert (child.rc, child.killed, lived) == (-signal.SIGKILL, "timeout", True)


@pytest.mark.skipif(sys.platform != "linux", reason="the subreaper is Linux only")
@pytest.mark.parametrize(
    ("script", "blocked", "code", "who"),
    [
        (
            f'if [ "$PRISM_RANK" = 0 ]; then exit 3; fi; echo $$ > "$0"; exec sleep {HANG_S}',
            "send_signal",
            3,
            "rank=1 pid={pid}",
        ),
        (f'(exec sleep {HANG_S}) & echo $! > "$0"; exit 0', "kill", 0, "pid={pid}"),
    ],
    ids=["rank", "left process"],
)
@pytest.mark.integration
def test_launch_names_and_leaves_what_survives_sigkill(
    script: str,
    blocked: str,
    code: int,
    who: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A rank, or a process a rank left, that outlives SIGKILL, as one stuck in the
    kernel does, is named once on stderr `DIE_S` after its SIGKILL, and
    `launch` returns the group's code instead of waiting on it again. Here every
    signal to it is a no-op. It starts real rank processes, so it carries the `integration` marker."""
    pidfile = tmp_path / "pid"
    monkeypatch.setattr(launch_module, "KILL_AFTER_S", 0.2)
    monkeypatch.setattr(launch_module, "DIE_S", 0.2)
    if blocked == "send_signal":
        monkeypatch.setattr(subprocess.Popen, "send_signal", lambda self, sig: None)
        monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    count = RankCount(2 if blocked == "send_signal" else 1, "count", 0, 1)
    lived = False
    try:
        got = launch(["sh", "-c", script, str(pidfile)], count, 1, 0.0)
    finally:
        monkeypatch.undo()
        lived = _end(pidfile)
    line = f"prism launch: {who.format(pid=pidfile.read_text().strip())}"
    line += " still live 0.2 s after SIGKILL"
    named = [x for x in capsys.readouterr().err.splitlines() if "still live" in x]
    assert (got, named, lived) == (code, [line], True)


PROBES: dict[str, tuple[str, Callable[[], object], object]] = {
    "gpu requirement": (
        "nvidia-smi",
        lambda: runner.requirement_met("gpu", None),
        None,
    ),
    "ssh -G": (
        "ssh",
        lambda: remote_exec.ssh_controlpath(
            SshAccess(via="ssh", host="h1", workdir="/w")
        ),
        None,
    ),
}


@pytest.mark.parametrize("probe", list(PROBES))
def test_a_local_probe_that_survives_its_kill_ends_by_the_bound(
    probe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local probe that does not answer by its timeout, here 0.3 s, and outlives
    SIGKILL, as one stuck in the kernel does, ends the call
    with the probe's no-answer result once the 0.2 s reap passes, where an
    unbounded wait would last the probe's 30 s sleep. Here the kill is a no-op."""
    name, call, outcome = PROBES[probe]
    pidfile = tmp_path / "pid"
    fake = tmp_path / "bin" / name
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/sh\necho $$ > "{pidfile}"\nexec sleep {HANG_S}\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    monkeypatch.setattr(runner, "GPU_PROBE_S", DEADLINE_S)
    monkeypatch.setattr(remote_exec, "SSH_G_S", DEADLINE_S)
    monkeypatch.setattr(command, "REAP_S", 0.2)
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    lived = False
    try:
        got = call()
    finally:
        monkeypatch.undo()
        lived = _end(pidfile)
    assert (got, lived) == (outcome, True)


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="the wait uses os.waitid")
def test_a_workflow_child_that_survives_its_kill_ends_the_op_by_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A workflow op whose wait fails while its child lives, as when a stop signal
    lands, and whose child outlives SIGKILL, as one stuck in the kernel does,
    raises once the 0.2 s reap passes, where an unbounded wait would last the
    child's 30 s sleep. Here the kill is a no-op."""
    pidfile = tmp_path / "pid"

    def stopped(*args: object) -> None:
        until = time.monotonic() + HANG_S
        while not pidfile.exists() and time.monotonic() < until:
            time.sleep(0.01)
        raise RuntimeError("stopped")

    monkeypatch.setattr(child, "_kill_group", lambda pgid: None)
    monkeypatch.setattr(child, "_REAP_S", 0.2)
    monkeypatch.setattr(os, "waitid", stopped)
    argv = ["sh", "-c", f'echo $$ > "{pidfile}"; exec sleep {HANG_S}']
    lived = False
    try:
        with pytest.raises(RuntimeError, match="stopped"):
            child.run_child(argv, dict(os.environ))
    finally:
        monkeypatch.undo()
        lived = _end(pidfile)
    assert lived


def test_fio_that_survives_its_kill_ends_the_run_by_the_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fio run whose wait fails, as when a stop signal lands, and whose fio
    outlives SIGKILL, as one stuck in the kernel does, raises in under 2 s, after
    the 0.2 s wait for the killed processes and the 0.2 s join of the waiter,
    where an unbounded wait would last fio's whole sleep. Here fio is a script
    and the kill is a no-op."""
    pidfile = tmp_path / "pid"
    fake = tmp_path / "fio"
    fake.write_text(f'#!/bin/sh\necho $$ > "{pidfile}"\nexec sleep {HANG_S}\n')
    fake.chmod(0o755)

    class StoppedEvent(threading.Event):
        def wait(self, timeout: float | None = None) -> bool:
            until = time.monotonic() + HANG_S
            while not pidfile.exists() and time.monotonic() < until:
                time.sleep(0.01)
            raise RuntimeError("stopped")

    job = FioJob()
    job._fio = str(fake)
    monkeypatch.setattr(fio_module, "REAP_S", 0.2)
    monkeypatch.setattr(
        fio_module,
        "threading",
        SimpleNamespace(
            Event=StoppedEvent,
            Thread=threading.Thread,
            TIMEOUT_MAX=threading.TIMEOUT_MAX,
        ),
    )
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    lived = False
    try:
        with pytest.raises(RuntimeError, match="stopped"):
            started = time.monotonic()
            job._run("--version")
        assert time.monotonic() - started < 2
    finally:
        monkeypatch.undo()
        lived = _end(pidfile)
    assert lived


def test_agent_release_leaves_an_agent_that_survives_its_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Release of an agent session whose agent outlives SIGKILL, as one stuck in the
    kernel does, returns once the 0.2 s reap passes, where an unbounded wait
    would last the agent's 30 s sleep. Here the kill is a no-op and the agent is
    a sleep."""
    proc = subprocess.Popen(["sleep", str(HANG_S)])
    mine, theirs = socket.socketpair()
    session = agent_module.AgentSession()
    session._workers = workers_module.Workers(1, str)
    session._workers.pids, session._workers._socks = [proc.pid], [mine]
    monkeypatch.setattr(workers_module, "REAP_S", 0.2)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    lived = False
    try:
        ctx = cast(RunContext, SimpleNamespace(comm=LocalComm()))
        session.release(ctx, agent_module.AgentSessionParams())
    finally:
        monkeypatch.undo()
        theirs.close()
        lived = proc.poll() is None
        proc.kill()
        proc.wait()
    assert (session._workers.pids, mine.fileno(), lived) == ([], -1, True)


def test_worker_wait_ends_when_a_rank_is_lost() -> None:
    """A rank that waits for a worker's phase checks the hub every second, so when
    another rank is lost the wait ends with `RankLost` instead of lasting the
    worker's 120 s sleep, and `stop` then reaps the worker."""

    class Lost:
        def check_alive(self) -> None:
            raise RankLost(1)

        def lost_s(self) -> float:
            return 0.0

    clock = MonotonicClock()
    ctx = cast(
        RunContext,
        SimpleNamespace(
            clock=clock,
            rank=SimpleNamespace(rank=0),
            comm=Lost(),
            defer_call=[].append,
            store=Store(),
        ),
    )
    phase = PhaseSpec("lock", SpanKind.MEASURED, CachePolicy.AS_IS, 1)
    workers = workers_module.Workers(1, lambda k: f"contender {k} of rank 0")
    workers.start(
        ctx,
        [phase],
        lambda k: None,
        lambda phase, rec: time.sleep(HANG_S),
        dict,
    )
    [pid] = workers.pids
    rec = Recorder(clock, rank=0, name="lock", kind=phase.kind, t0_ns=clock.now_ns())
    try:
        with pytest.raises(RankLost):
            workers.run_phase(ctx, phase, rec)
    finally:
        workers.stop(ctx)
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def test_worker_teardown_leaves_a_worker_that_survives_its_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`Workers.stop` returns once the 0.2 s reap passes when a worker outlives
    SIGKILL, as one stuck in the kernel does, where an unbounded wait would last
    the worker's 120 s sleep. Here the kill is a no-op and the worker is a
    sleep."""
    proc = subprocess.Popen(["sleep", str(HANG_S)])
    mine, theirs = socket.socketpair()
    workers = workers_module.Workers(1, str)
    workers.pids, workers._socks = [proc.pid], [mine]
    monkeypatch.setattr(workers_module, "REAP_S", 0.2)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    lived = False
    try:
        workers.stop(cast(RunContext, SimpleNamespace(comm=LocalComm())))
    finally:
        monkeypatch.undo()
        theirs.close()
        lived = proc.poll() is None
        proc.kill()
        proc.wait()
    assert (workers.pids, workers._socks, mine.fileno(), lived) == ([], [], -1, True)
