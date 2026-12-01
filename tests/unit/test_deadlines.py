# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every wait of `TcpHubComm` that has a deadline ends by it, however the other side
sends: a whole frame, nothing, part of a frame and then nothing, or a frame one byte
at a time. The waits are rank 0's barrier, a peer's barrier, and rank 0's join, each
over real loopback sockets. A wait that ends by its deadline leaves no later call
waiting on the rank it gave up on, and rank 0 watches every link while one peer's
frame is partway in."""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from array import array
from collections.abc import Callable, Iterator

import pytest
from support.ranks import HANG_S, free_port

from prism_bench.dist.comm import TcpHubComm, encode_frame, read_frame

TIMEOUT_S = 0.75
# A wait that times out must end before this, which leaves a host stall of 0.6 s
# and still fails a deadline that fires late, such as one restarted for the body.
CAP_S = TIMEOUT_S + 0.6

Steps = Callable[[bytes], list[tuple[float, bytes]]]

SHAPES: dict[str, Steps] = {
    "whole": lambda frame: [(0.0, frame)],
    "silent": lambda frame: [],
    "partial header": lambda frame: [(0.0, frame[:1])],
    "partial body": lambda frame: [(0.0, frame[:11])],
    "late partial header": lambda frame: [(TIMEOUT_S - 0.05, frame[:1])],
    # One byte every 0.25 s, so the frame takes many seconds, and a wait that
    # restarted its deadline with each byte would take the whole frame.
    "trickle": lambda frame: [(0.25, frame[i : i + 1]) for i in range(len(frame))],
}


def _feed(sock: socket.socket, steps: list[tuple[float, bytes]]) -> None:
    for delay, part in steps:
        time.sleep(delay)
        try:
            sock.sendall(part)
        except OSError:
            return


def _timed(wait: Callable[[], object]) -> tuple[str, float]:
    """Run `wait` in a thread and return how it ended, `returned` or the type and
    message of its exception, and its seconds, or `blocked` and `HANG_S` when it is
    still waiting then."""
    ended: list[tuple[str, float]] = []

    def run() -> None:
        start = time.monotonic()
        try:
            wait()
            outcome = "returned"
        except Exception as err:  # noqa: BLE001, the outcome is the assertion
            outcome = f"{type(err).__name__}: {err}"
        ended.append((outcome, time.monotonic() - start))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(HANG_S)
    return ended[0] if ended else ("blocked", HANG_S)


def _connect(port: int) -> socket.socket:
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port))
        except ConnectionRefusedError:
            time.sleep(0.01)


Wait = Callable[[TcpHubComm], object]


def _timed_barrier(comm: TcpHubComm) -> None:
    comm.barrier(TIMEOUT_S)


def _long_barrier(comm: TcpHubComm) -> None:
    comm.barrier(HANG_S)


@contextlib.contextmanager
def _hub(world_size: int) -> Iterator[tuple[TcpHubComm, list[socket.socket]]]:
    """Yield rank 0 of `world_size` and a raw socket per peer, each past its hello."""
    port = free_port()
    made: list[TcpHubComm] = []
    joined = threading.Thread(
        target=lambda: made.append(
            TcpHubComm(0, world_size, ("127.0.0.1", port), HANG_S)
        )
    )
    joined.start()
    peers: list[socket.socket] = []
    try:
        for rank in range(1, world_size):
            peers.append(_connect(port))
            peers[-1].sendall(encode_frame({"op": "hello", "seq": 0, "obj": rank}))
        joined.join(HANG_S)
        yield made[0], peers
    finally:
        for peer in peers:
            peer.close()
        if made:
            made[0].close()


def _hub_barrier(steps: Steps, wait: Wait = _timed_barrier) -> tuple[str, float]:
    """Rank 0 of two runs `wait`, by default `barrier(TIMEOUT_S)`, while a raw rank 1
    sends `steps` of its arrive frame."""
    with _hub(2) as (comm, (peer,)):
        frame = encode_frame({"op": "arrive", "seq": 1})
        threading.Thread(target=_feed, args=(peer, steps(frame)), daemon=True).start()
        return _timed(lambda: wait(comm))


def _peer_barrier(steps: Steps, wait: Wait = _timed_barrier) -> tuple[str, float]:
    """Rank 1 of two runs `wait`, by default `barrier(TIMEOUT_S)`, while a raw rank 0
    reads its arrive frame and sends `steps` of the release frame."""
    port = free_port()
    with socket.create_server(("127.0.0.1", port)) as server:
        made: list[TcpHubComm] = []
        joined = threading.Thread(
            target=lambda: made.append(TcpHubComm(1, 2, ("127.0.0.1", port), HANG_S))
        )
        joined.start()
        hub, _ = server.accept()
        with hub:
            read_frame(hub)
            joined.join(HANG_S)
            frame = encode_frame({"op": "release", "seq": 1})

            def release() -> None:
                read_frame(hub)
                _feed(hub, steps(frame))

            threading.Thread(target=release, daemon=True).start()
            try:
                return _timed(lambda: wait(made[0]))
            finally:
                made[0].close()


def _join(steps: Steps, wait: Wait = _timed_barrier) -> tuple[str, float]:
    """Rank 0 of two joins with a `TIMEOUT_S` deadline, or `HANG_S` when `wait` is
    `_long_barrier`, while one connection sends `steps` of rank 1's hello frame."""
    timeout_s = HANG_S if wait is _long_barrier else TIMEOUT_S
    port = free_port()
    links: list[socket.socket] = []

    def dial() -> None:
        links.append(_connect(port))
        _feed(links[0], steps(encode_frame({"op": "hello", "seq": 0, "obj": 1})))

    threading.Thread(target=dial, daemon=True).start()
    try:
        return _timed(lambda: TcpHubComm(0, 2, ("127.0.0.1", port), timeout_s).close())
    finally:
        for link in links:
            link.close()


WAITS = {"hub barrier": _hub_barrier, "peer barrier": _peer_barrier, "join": _join}


@pytest.mark.parametrize(
    ("wait", "shape", "outcome"),
    [
        ("hub barrier", "whole", "returned"),
        ("hub barrier", "silent", "TimeoutError: rank 1 did not arrive"),
        ("hub barrier", "partial header", "TimeoutError: rank 1 did not arrive"),
        ("hub barrier", "partial body", "TimeoutError: rank 1 did not arrive"),
        ("hub barrier", "late partial header", "TimeoutError: rank 1 did not arrive"),
        ("hub barrier", "trickle", "TimeoutError: rank 1 did not arrive"),
        ("peer barrier", "whole", "returned"),
        ("peer barrier", "silent", "TimeoutError: rank 0 sent no release"),
        ("peer barrier", "partial header", "TimeoutError: rank 0 sent no release"),
        ("peer barrier", "partial body", "TimeoutError: rank 0 sent no release"),
        ("peer barrier", "late partial header", "TimeoutError: rank 0 sent no release"),
        ("peer barrier", "trickle", "TimeoutError: rank 0 sent no release"),
        ("join", "whole", "returned"),
        ("join", "silent", "RankLost: lost rank 1"),
        ("join", "partial header", "RankLost: lost rank 1"),
        ("join", "partial body", "RankLost: lost rank 1"),
        ("join", "late partial header", "RankLost: lost rank 1"),
        ("join", "trickle", "RankLost: lost rank 1"),
    ],
)
def test_a_wait_ends_by_its_deadline(wait: str, shape: str, outcome: str) -> None:
    """A wait with a `TIMEOUT_S` deadline on a frame that never completes in time
    ends at it, not before and before `CAP_S`, and one that lost its deadline still
    reads as blocked after `HANG_S`. A trickled frame takes far longer than the deadline, so a wait
    that restarted its deadline with each byte returns instead. A whole frame
    returns, here under a `HANG_S` deadline, so a host that stalls the test
    cannot spend it first."""
    long = outcome == "returned"
    got, seconds = WAITS[wait](SHAPES[shape], _long_barrier if long else _timed_barrier)
    in_time = long or TIMEOUT_S - 0.01 <= seconds < CAP_S
    assert (got, in_time) == (outcome, True), seconds


@pytest.mark.parametrize("shape", ["silent", "partial header", "late partial header"])
@pytest.mark.parametrize(
    ("wait", "lost"), [("hub barrier", "lost rank 1"), ("peer barrier", "lost rank 0")]
)
def test_every_call_after_a_timed_out_barrier_raises_rank_lost_at_once(
    wait: str, lost: str, shape: str
) -> None:
    """The timed out wait may stop partway into a frame, so every later call names
    the rank it waited for at once, rather than wait on it or read the rest of that
    frame as a new one."""
    got: list[str] = []

    def then_every_call(comm: TcpHubComm) -> None:
        with contextlib.suppress(TimeoutError):
            comm.barrier(TIMEOUT_S)
        calls: dict[str, Callable[[], object]] = {
            "check_alive": comm.check_alive,
            "barrier": comm.barrier,
            "gather": lambda: comm.gather(1),
            "broadcast": lambda: comm.broadcast(1),
            "recv": lambda: comm.recv(0 if wait == "peer barrier" else 1),
        }
        for name, call in calls.items():
            try:
                call()
                got.append(f"{name} returned")
            except Exception as err:  # noqa: BLE001, the outcome is the assertion
                got.append(f"{name} {type(err).__name__}: {err}")

    outcome, seconds = {"hub barrier": _hub_barrier, "peer barrier": _peer_barrier}[
        wait
    ](SHAPES[shape], then_every_call)
    assert (outcome, got) == (
        "returned",
        [
            f"check_alive RankLost: {lost}",
            f"barrier RankLost: {lost}",
            f"gather RankLost: {lost}",
            f"broadcast RankLost: {lost}",
            f"recv RankLost: {lost}",
        ],
    ), seconds


def test_a_timed_out_barrier_sends_the_other_peers_an_abort() -> None:
    """Rank 0 of three gives up on a silent rank 1 and sends rank 2, which arrived
    and waits for its release, an abort frame naming rank 1."""
    with _hub(3) as (comm, (_, peer2)):
        peer2.sendall(encode_frame({"op": "arrive", "seq": 1}))
        outcome = _timed(lambda: comm.barrier(TIMEOUT_S))
        peer2.settimeout(HANG_S)
        header, _ = read_frame(peer2)
    assert (outcome[0], header) == (
        "TimeoutError: rank 1 did not arrive",
        {"op": "abort", "lost": 1},
    )


@pytest.mark.parametrize(
    ("rank1", "rank2", "outcome"),
    [
        (
            [(0.0, 11)],
            "close",
            "RankLost: lost rank 2",
        ),
        (
            [(0.0, 3), (0.05, 20), (0.05, 40), (0.05, 0)],
            "send",
            "returned [None, array('q', [1, 2, 3]), 'b']",
        ),
    ],
    ids=["rank 1 stops partway, rank 2 closes", "rank 1 sends in pieces"],
)
def test_rank_0_watches_every_link_while_a_frame_is_partway_in(
    rank1: list[tuple[float, int]], rank2: str, outcome: str
) -> None:
    """In an untimed gather of three ranks, rank 1 sends its frame in pieces, each
    ending at the given byte, 0 for the end of the frame, while rank 2 sends its
    frame or closes 0.1 s in. Rank 0 assembles each frame and sees rank 2's close,
    where a rank 0 that waited on rank 1 alone would still be blocked."""
    frame = encode_frame({"op": "gather", "seq": 1}, array("q", [1, 2, 3]))
    ends = [end or len(frame) for _, end in rank1]
    pieces = [
        (delay, frame[start:end])
        for (delay, _), start, end in zip(rank1, [0, *ends[:-1]], ends, strict=True)
    ]
    with _hub(3) as (comm, (peer1, peer2)):
        threading.Thread(target=_feed, args=(peer1, pieces), daemon=True).start()
        if rank2 == "close":
            threading.Timer(0.1, peer2.shutdown, args=(socket.SHUT_RDWR,)).start()
        else:
            peer2.sendall(encode_frame({"op": "gather", "seq": 1, "obj": "b"}))
        result: list[object] = []
        got, _ = _timed(lambda: result.append(comm.gather(None)))
    if result:
        got = f"{got} {result[0]}"
    assert got == outcome


@pytest.mark.parametrize(
    ("probe", "outcome"),
    [
        ([], "returned"),
        ([(0.0, b"\0")], "returned"),
        ([(0.0, b"")], "returned"),
    ],
    ids=["silent", "partial header", "closes"],
)
def test_the_join_reads_a_hello_behind_a_connection_that_sends_none(
    probe: list[tuple[float, bytes]], outcome: str
) -> None:
    """A connection that sends no hello, such as a port probe, reaches rank 0 ahead
    of rank 1, and rank 0 still takes rank 1's hello and joins."""
    port = free_port()
    links: list[socket.socket] = []

    def dial() -> None:
        links.append(_connect(port))
        _feed(links[0], probe)
        if probe and not probe[0][1]:
            links[0].close()
        time.sleep(0.05)
        links.append(_connect(port))
        links[1].sendall(encode_frame({"op": "hello", "seq": 0, "obj": 1}))

    threading.Thread(target=dial, daemon=True).start()
    try:
        got, _ = _timed(lambda: TcpHubComm(0, 2, ("127.0.0.1", port), HANG_S).close())
    finally:
        for link in links:
            link.close()
    assert got == outcome
