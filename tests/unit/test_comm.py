# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The frame codec, the port claims of `support.ranks`, and `connect(ctx)` collectives
over real sockets on loopback with each rank as a thread of the test process."""

from __future__ import annotations

import contextlib
import errno
import itertools
import json
import os
import random
import resource
import select
import selectors
import socket
import struct
import subprocess
import sys
import threading
import time
from array import array
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support import ranks
from support.fds import held
from support.ranks import (
    HANG_S,
    free_port,
    rank0_frames,
    release_ports,
    run_thread_ranks,
)

from prism_bench.cli import main
from prism_bench.dist import comm as comm_module
from prism_bench.dist.comm import (
    Comm,
    LocalComm,
    RankLost,
    TcpHubComm,
    connect,
    encode_frame,
    read_frame,
)
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import ScenarioError
from prism_bench.units import MAX_WAIT_S


@pytest.fixture(autouse=True)
def hang_bounded_rendezvous(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bound each join by `HANG_S`, which only a join that hangs reaches."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", str(HANG_S))


def run_ranks(
    world: int,
    body: Callable[[Comm, int], Any],
    host_of: Callable[[int], str] = lambda rank: "127.0.0.1",
) -> list[Any]:
    """Run `body(comm, rank)` in one thread per rank and return the results by rank.
    Re-raises the first rank's exception. Peers connect one at a time from the
    highest rank down, so rank 0 accepts them in reverse rank order and can only
    order its links by the hello frames."""
    port = free_port()
    results: dict[int, Any] = {}
    errors: list[BaseException] = []
    connected = [threading.Event() for _ in range(world + 1)]
    connected[world].set()

    def rank_main(rank: int) -> None:
        rdzv = (host_of(rank), port) if world > 1 else None
        ctx = RankContext(rank, world, rank, world, 0, 1, "env", rdzv, None)
        try:
            if rank > 0:
                connected[rank + 1].wait()
            try:
                comm = connect(ctx)
            finally:
                connected[rank].set()
            try:
                results[rank] = body(comm, rank)
            finally:
                comm.close()
        except BaseException as e:  # noqa: BLE001, re-raised in the test thread
            errors.append(e)

    threads = [
        threading.Thread(target=rank_main, args=(r,), daemon=True) for r in range(world)
    ]
    for t in threads:
        t.start()
    deadline = time.monotonic() + HANG_S
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    assert not any(t.is_alive() for t in threads), "a rank hung"
    if errors:
        raise errors[0]
    return [results[r] for r in range(world)]


def bind_errno(port: int) -> int | None:
    """Return the errno with which a bind of `port` on 0.0.0.0 without
    `SO_REUSEADDR` fails, or None when the bind succeeds."""
    with socket.socket() as s:
        try:
            s.bind(("0.0.0.0", port))
        except OSError as err:
            return err.errno
    return None


EPHEMERAL = Path("/proc/sys/net/ipv4/ip_local_port_range")
ROOT = Path(__file__).resolve().parents[2]
BIND_STATED = {
    "docs/launch-your-own.md": "A rank 0 that cannot bind its port for a reason "
    "other than ENOBUFS or ENOMEM exits 2 with kind `context_conflict` and names "
    "the port.",
    "docs/design.md": "or a port rank 0 cannot bind for a reason other than ENOBUFS "
    "or ENOMEM (`connect`).",
}
"""Each doc's statement of the bind failures that exit 2 with kind
`context_conflict`."""


def ephemeral(port: int) -> bool:
    """Return whether `port` lies in the kernel's ephemeral range, from which every
    bind of port 0 and every outgoing connection draws its port (ip(7))."""
    low, high = map(int, EPHEMERAL.read_text().split())
    return low <= port <= high


def aim_claims_at_the_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the next claim of `support.ranks` try index `low - 1024` of its pool
    first, where `low` is the first port of the ephemeral range. A pool of every
    port from 1024 up holds `low` at that index, so a pool that kept the range
    would claim a port in it on every run, not only when its random start falls
    there."""
    low = int(EPHEMERAL.read_text().split()[0])
    monkeypatch.setattr("support.ranks._next_port", itertools.count(low - 1024))


def kept_claims(monkeypatch: pytest.MonkeyPatch) -> list[socket.socket]:
    """Return a list that holds each socket by which `support.ranks` claims a port
    from now on. A test reads whether a released claim closed from its socket,
    since a plain bind of the port after the release could meet another pytest
    worker's claim of it."""
    claims: list[socket.socket] = []
    claim = ranks._claim

    def kept() -> socket.socket:
        claims.append(claim())
        return claims[-1]

    monkeypatch.setattr(ranks, "_claim", kept)
    return claims


def test_a_claimed_port_lies_outside_the_ports_that_port_0_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`prism launch` picks its rendezvous port by a bind of port 0 and binds it
    later. A claim drawn the same way could take that port in between, so
    `free_port` claims a port outside the draw."""
    aim_claims_at_the_range(monkeypatch)
    with socket.socket() as pick:
        pick.bind(("127.0.0.1", 0))
        drawn = pick.getsockname()[1]
    port = free_port()
    assert (ephemeral(drawn), ephemeral(port), bind_errno(port)) == (
        True,
        False,
        errno.EADDRINUSE,
    )


def test_claims_that_try_one_port_first_take_two_ports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two claims that try the same port first, as two pytest sessions may, take two
    ports, each held by its own claim."""
    ports: list[int] = []
    for _ in range(2):
        monkeypatch.setattr("support.ranks._next_port", itertools.count(0))
        ports.append(free_port())
    assert (ports[0] != ports[1], [bind_errno(port) for port in ports]) == (
        True,
        [errno.EADDRINUSE] * 2,
    )


def test_free_port_fails_when_no_port_lies_outside_the_range(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An ephemeral range that holds every port from 1024 up leaves none to claim."""
    path = tmp_path / "ip_local_port_range"
    path.write_text("1024\t65535\n")
    monkeypatch.setattr("support.ranks.PORT_RANGE", path)
    with pytest.raises(RuntimeError) as raised:
        free_port()
    assert (
        str(raised.value) == "no port outside ip_local_port_range 1024 to 65535 is free"
    )


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM], ids=["EACCES", "EPERM"])
def test_a_claim_skips_the_ports_that_it_may_not_bind(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    """A bind of a port below `ip_unprivileged_port_start` fails with `EACCES` in a
    process without `CAP_NET_BIND_SERVICE`. With every bind below 2048 refused with
    `EACCES` or `EPERM`, a claim that tries 1024 first goes on to claim a port from
    2048 up."""

    class Refusing(socket.socket):
        def bind(self, address: Any, /) -> None:
            if address[1] < 2048:
                raise OSError(code, os.strerror(code))
            super().bind(address)

    monkeypatch.setattr("support.ranks._next_port", itertools.count(0))
    monkeypatch.setattr(socket, "socket", Refusing)
    port = free_port()
    assert (port >= 2048, ephemeral(port), bind_errno(port)) == (
        True,
        False,
        errno.EADDRINUSE,
    )


def test_a_claimed_port_refuses_plain_binds_but_not_rank_0() -> None:
    """A bind of a port from `free_port` without `SO_REUSEADDR` fails while the
    claim holds it, which keeps the claims of other pytest sessions off the port.
    Rank 0 still listens on the port and joins rank 1."""
    port = free_port()
    refused = bind_errno(port)
    peer: list[TcpHubComm] = []
    rank1 = threading.Thread(
        target=lambda: peer.append(TcpHubComm(1, 2, ("127.0.0.1", port), HANG_S)),
        daemon=True,
    )
    rank1.start()
    rank0 = TcpHubComm(0, 2, ("127.0.0.1", port), HANG_S)
    rank1.join(HANG_S)
    try:
        peer[0].send("joined", 0)
        got = rank0.recv(1)
    finally:
        for comm in [rank0, *peer]:
            comm.close()
    assert (refused, got) == (errno.EADDRINUSE, "joined")


def test_release_ports_closes_each_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """`release_ports` closes the claim of each port that `free_port` returned."""
    claims = kept_claims(monkeypatch)
    ports = [free_port(), free_port()]
    held = [bind_errno(port) for port in ports]
    release_ports()
    assert (held, [claim.fileno() for claim in claims]) == (
        [errno.EADDRINUSE] * 2,
        [-1, -1],
    )


def test_thread_ranks_claim_their_port_until_they_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`run_thread_ranks` claims its rendezvous port as `free_port` does, outside
    the ephemeral range, while its ranks run, and closes the claim once they end."""
    aim_claims_at_the_range(monkeypatch)
    claims = kept_claims(monkeypatch)
    seen: list[tuple[int, int | None]] = []

    def rank_main(rank: int, rdzv: str) -> int:
        port = int(rdzv.rsplit(":", 1)[1])
        seen.append((port, bind_errno(port)))
        return 0

    codes = run_thread_ranks(1, rank_main)
    [(port, refused)] = seen
    [claim] = claims
    assert (codes, ephemeral(port), refused, claim.fileno()) == (
        {0: 0},
        False,
        errno.EADDRINUSE,
        -1,
    )


def test_frame_wire_format() -> None:
    frame = encode_frame({"op": "gather", "seq": 3}, array("q", [1, -2]))
    assert frame == (
        b"\x00\x00\x00\x17\x00\x00\x00\x10"
        b'{"op":"gather","seq":3}'
        b"\x01\x00\x00\x00\x00\x00\x00\x00\xfe\xff\xff\xff\xff\xff\xff\xff"
    )
    a, b = socket.socketpair()
    with a, b:
        a.sendall(frame + encode_frame({"op": "release"}))
        assert read_frame(b) == ({"op": "gather", "seq": 3}, array("q", [1, -2]))
        assert read_frame(b) == ({"op": "release"}, array("q"))
        a.sendall(frame[:10])
        a.close()
        with pytest.raises(EOFError):
            read_frame(b)


def test_frame_rejects_header_json_cannot_encode() -> None:
    with pytest.raises(TypeError):
        encode_frame({"obj": {1, 2}})


@pytest.mark.parametrize("world", [1, 2, 8])
def test_collectives(world: int) -> None:
    latencies = array("q", [1, 2**40, -5])

    def body(comm: Comm, rank: int) -> tuple[Any, ...]:
        comm.barrier()
        got = (
            type(comm),
            comm.gather(rank),
            comm.broadcast({"seed": 1234} if rank == 0 else None),
            comm.gather(latencies),
        )
        # A peer that closed while rank 0 still gathers would count as lost.
        comm.barrier()
        return got

    results = run_ranks(world, body)
    assert results[0] == (
        LocalComm if world == 1 else TcpHubComm,
        list(range(world)),
        {"seed": 1234},
        [latencies] * world,
    )
    assert results[1:] == [(TcpHubComm, None, {"seed": 1234}, None)] * (world - 1)


def test_close_leaves_no_hub_descriptor_open() -> None:
    """Run one barrier on three ranks and check that `close` closes every hub
    descriptor. Keep each comm alive so garbage collection cannot close a leaked
    descriptor."""
    before = held()
    comms: list[Comm] = []

    def body(comm: Comm, rank: int) -> None:
        comm.barrier()
        comms.append(comm)

    run_ranks(3, body)
    release_ports()
    assert held() - before == set()


def test_local_gather_rejects_what_the_wire_cannot_carry() -> None:
    with pytest.raises(TypeError):
        LocalComm().gather({1, 2})


def test_scatter_delivers_one_entry_per_rank() -> None:
    entries: list[object] = [7, {"rank": 1}, array("q", [2, -3])]

    def body(comm: Comm, rank: int) -> object:
        return comm.scatter(entries if rank == 0 else [{1, 2}])

    assert run_ranks(3, body) == [7, {"rank": 1}, array("q", [2, -3])]


def test_local_scatter_returns_the_original_entry() -> None:
    entry = {"rank": 0}
    assert LocalComm().scatter([entry]) is entry


@pytest.mark.parametrize("invalid", [0, 2])
def test_scatter_rejects_an_invalid_entry_before_sending(
    monkeypatch: pytest.MonkeyPatch, invalid: int
) -> None:
    frames = rank0_frames(monkeypatch)
    entries: list[object] = [0, 1, 2]
    entries[invalid] = {1, 2}
    done = threading.Event()

    def body(comm: Comm, rank: int) -> None:
        if rank == 0:
            try:
                with pytest.raises(TypeError):
                    comm.scatter(entries)
            finally:
                done.set()
        else:
            assert done.wait(HANG_S)

    run_ranks(3, body)
    assert frames == {}


@pytest.mark.parametrize("world", [1, 2])
def test_gather_holds_wire_copies_of_every_rank_obj(world: int) -> None:
    def body(comm: Comm, rank: int) -> tuple[Any, ...]:
        ops = [rank]
        latencies = array("q", [rank])
        state = {"ops": ops, "pair": (rank, "x"), 7: None}
        got = comm.gather(state), comm.gather(latencies)
        ops.append(99)
        latencies.append(99)
        comm.barrier()
        return got

    assert run_ranks(world, body)[0] == (
        [{"ops": [r], "pair": [r, "x"], "7": None} for r in range(world)],
        [array("q", [r]) for r in range(world)],
    )


def test_point_to_point() -> None:
    # Rank 0 talks to the peers from the highest down while the others wait, and the
    # gather after it proves the exchange left every rank's collectives in step.
    def body(comm: Comm, rank: int) -> tuple[Any, ...]:
        comm.barrier()
        if rank == 0:
            replies = []
            for peer in (3, 2, 1):
                comm.send(array("q", [peer]), peer)
                replies.append(comm.recv(peer))
        else:
            replies = [comm.recv(0)]
            comm.send({"from": rank, "got": list(replies[0])}, 0)
        got = tuple(replies), comm.gather(rank)
        comm.barrier()
        return got

    assert run_ranks(4, body) == [
        (
            (
                {"from": 3, "got": [3]},
                {"from": 2, "got": [2]},
                {"from": 1, "got": [1]},
            ),
            [0, 1, 2, 3],
        ),
        ((array("q", [1]),), None),
        ((array("q", [2]),), None),
        ((array("q", [3]),), None),
    ]
    with pytest.raises(ValueError, match="a world of one rank has no rank 1"):
        LocalComm().send(None, 1)
    with pytest.raises(ValueError, match="a world of one rank has no rank 1"):
        LocalComm().recv(1)


def test_barrier_waits_for_last() -> None:
    def body(comm: Comm, rank: int) -> tuple[int, int]:
        if rank == 7:
            time.sleep(0.05)
        entry = time.monotonic_ns()
        comm.barrier()
        return entry, time.monotonic_ns()

    times = run_ranks(8, body)
    last_entry = times[7][0]
    assert [exit_ns >= last_entry for _, exit_ns in times] == [True] * 8


@pytest.fixture
def server_families(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[tuple[int, str]]]:
    families: list[tuple[int, str]] = []
    create_server = socket.create_server

    def spy(*args: Any, **kwargs: Any) -> socket.socket:
        server = create_server(*args, **kwargs)
        families.append((server.family, server.getsockname()[0]))
        return server

    monkeypatch.setattr(socket, "create_server", spy)
    yield families


def no_dualstack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "has_dualstack_ipv6", lambda: False)


def v6_bind_fails(
    monkeypatch: pytest.MonkeyPatch, code: int = errno.EAFNOSUPPORT
) -> None:
    create_server = socket.create_server

    def fail_v6(address: Any, *, family: int = socket.AF_INET, **kw: Any) -> Any:
        if family == socket.AF_INET6:
            raise OSError(code, os.strerror(code))
        return create_server(address, family=family, **kw)

    monkeypatch.setattr(socket, "create_server", fail_v6)


@pytest.mark.parametrize(
    ("peer_host", "patch"),
    [
        pytest.param("127.0.0.1", None, id="v4"),
        pytest.param("::1", None, id="v6"),
        pytest.param("127.0.0.1", no_dualstack, id="no-dualstack"),
        pytest.param("127.0.0.1", v6_bind_fails, id="v6-bind-fails"),
        pytest.param(
            "127.0.0.1",
            partial(v6_bind_fails, code=errno.EADDRINUSE),
            id="v6-port-in-use",
        ),
        pytest.param(
            "127.0.0.1",
            partial(v6_bind_fails, code=errno.EADDRNOTAVAIL),
            id="v6-address-unavailable",
        ),
        pytest.param(
            "127.0.0.1", partial(v6_bind_fails, code=errno.EACCES), id="v6-bind-denied"
        ),
        pytest.param(
            "127.0.0.1",
            partial(v6_bind_fails, code=errno.EPERM),
            id="v6-bind-not-permitted",
        ),
    ],
)
def test_rank0_binds_all_interfaces(
    monkeypatch: pytest.MonkeyPatch,
    server_families: list[tuple[int, str]],
    peer_host: str,
    patch: Callable[[pytest.MonkeyPatch], None] | None,
) -> None:
    if peer_host == "::1":
        try:
            if not socket.has_dualstack_ipv6():
                raise OSError
            with socket.socket(socket.AF_INET6) as s:
                s.bind(("::1", 0))
        except OSError:
            pytest.skip("no IPv6 loopback")
    if patch is not None:
        patch(monkeypatch)

    def body(comm: Comm, rank: int) -> object:
        return comm.broadcast({"seed": 1234} if rank == 0 else None)

    hosts = ["n1.invalid", peer_host]
    assert run_ranks(2, body, hosts.__getitem__) == [{"seed": 1234}] * 2
    if patch is not None:
        assert server_families == [(socket.AF_INET, "0.0.0.0")]
    elif socket.has_dualstack_ipv6():
        assert server_families == [(socket.AF_INET6, "::")]


@pytest.mark.parametrize("slow", [0, 2])
def test_a_silent_rank_is_not_lost(monkeypatch: pytest.MonkeyPatch, slow: int) -> None:
    # The slow rank stays silent for more than twice the rendezvous timeout, which
    # bounds only the join.
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.1")

    def body(comm: Comm, rank: int) -> object:
        if rank == slow:
            time.sleep(0.25)
        comm.barrier()
        got = comm.gather(rank)
        comm.barrier()
        return got

    assert run_ranks(3, body) == [[0, 1, 2], None, None]


def test_hub_links_detect_a_dead_host_by_keepalive() -> None:
    def body(comm: Comm, rank: int) -> list[tuple[object, ...]]:
        assert isinstance(comm, TcpHubComm)
        return [
            (
                link.gettimeout(),
                link.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE),
                link.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE),
                link.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL),
                link.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT),
                link.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY),
            )
            for link in comm._links
        ]

    alive = (None, 1, 30, 10, 3, 1)
    assert run_ranks(3, body) == [[alive, alive], [alive], [alive]]


@pytest.mark.parametrize("first_error", ["refused", "gaierror"])
def test_peer_retries_until_rank0_listens(
    monkeypatch: pytest.MonkeyPatch, first_error: str
) -> None:
    # Rank 0 binds only after rank 1's first dial has failed, so the broadcast
    # succeeds only if the peer retries.
    dial_failed = threading.Event()
    create_connection = socket.create_connection
    create_server = socket.create_server

    def dial(*args: Any, **kwargs: Any) -> socket.socket:
        if first_error == "gaierror" and not dial_failed.is_set():
            dial_failed.set()
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        try:
            return create_connection(*args, **kwargs)
        except OSError:
            dial_failed.set()
            raise

    def listen_after_failed_dial(*args: Any, **kwargs: Any) -> socket.socket:
        assert dial_failed.wait(HANG_S), "rank 1 never dialed"
        return create_server(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(socket, "create_server", listen_after_failed_dial)

    def body(comm: Comm, rank: int) -> object:
        return comm.broadcast({"seed": 1234} if rank == 0 else None)

    assert run_ranks(2, body) == [{"seed": 1234}] * 2


def count_rank0_lookups(
    monkeypatch: pytest.MonkeyPatch, unavailable: Callable[[], bool] = lambda: False
) -> Callable[[], int]:
    getaddrinfo = socket.getaddrinfo
    count = 0

    def resolve(
        host: bytes | str | None,
        port: bytes | str | int | None,
        *args: Any,
        **kwargs: Any,
    ) -> Sequence[tuple[int, int, int, str, tuple[Any, ...]]]:
        nonlocal count
        if host == "rank0.test":
            count += 1
            if unavailable():
                raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
            host = "127.0.0.1"
        return getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    return lambda: count


def test_peer_resolves_once_while_waiting_for_rank0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", 1.0)
    lookups = count_rank0_lookups(monkeypatch)
    dial_failed = threading.Event()
    create_connection = socket.create_connection
    create_server = socket.create_server

    def dial(*args: Any, **kwargs: Any) -> socket.socket:
        try:
            return create_connection(*args, **kwargs)
        except OSError:
            dial_failed.set()
            raise

    def listen(*args: Any, **kwargs: Any) -> socket.socket:
        assert dial_failed.wait(HANG_S), "rank 1 never dialed"
        return create_server(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", dial)
    monkeypatch.setattr(socket, "create_server", listen)

    def body(comm: Comm, rank: int) -> object:
        return comm.broadcast({"seed": 1234} if rank == 0 else None)

    def host_of(rank: int) -> str:
        return "rank0.test" if rank == 1 else "127.0.0.1"

    assert run_ranks(2, body, host_of=host_of) == [{"seed": 1234}, {"seed": 1234}]
    assert lookups() == 1


def test_rank0_skips_a_connection_that_closes_before_its_hello(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Rank 1 first opens and closes a stray connection, which rank 0 accepts first.
    create_connection = socket.create_connection
    strayed = threading.Event()

    def stray_then_dial(*args: Any, **kwargs: Any) -> socket.socket:
        if not strayed.is_set():
            create_connection(*args, **kwargs).close()
            strayed.set()
        return create_connection(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", stray_then_dial)

    def body(comm: Comm, rank: int) -> object:
        return comm.broadcast({"seed": 1234} if rank == 0 else None)

    assert run_ranks(2, body) == [{"seed": 1234}] * 2


def planted(code: int) -> OSError:
    return OSError(code, os.strerror(code))


def fail_selector(
    monkeypatch: pytest.MonkeyPatch, code: int, *, after: int = 0
) -> None:
    calls = itertools.count()

    def selector() -> selectors.BaseSelector:
        if next(calls) >= after:
            raise planted(code)
        return selectors.DefaultSelector()

    failing = SimpleNamespace(
        DefaultSelector=selector,
        PollSelector=selectors.PollSelector,
        EVENT_READ=selectors.EVENT_READ,
    )
    monkeypatch.setattr(comm_module, "selectors", failing)


def fail_new_sockets(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    init = socket.socket.__init__
    rank0 = threading.get_ident()

    def failing(self: socket.socket, *args: Any, **kwargs: Any) -> None:
        if threading.get_ident() == rank0:
            raise planted(code)
        init(self, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "__init__", failing)


def fail_accept(
    monkeypatch: pytest.MonkeyPatch, code: int, after: int = 0, *, once: bool = False
) -> None:
    accept = socket.socket.accept
    calls = itertools.count()

    def failing(self: socket.socket) -> tuple[socket.socket, Any]:
        call = next(calls)
        if call >= after and (not once or call == after):
            raise planted(code)
        return accept(self)

    monkeypatch.setattr(socket.socket, "accept", failing)


def fail_option(
    monkeypatch: pytest.MonkeyPatch, code: int, option: tuple[int, int]
) -> None:
    setsockopt = socket.socket.setsockopt
    rank0 = threading.get_ident()

    def failing(self: socket.socket, level: int, name: int, *value: Any) -> None:
        if (level, name) == option and threading.get_ident() == rank0:
            raise planted(code)
        setsockopt(self, level, name, *value)

    monkeypatch.setattr(socket.socket, "setsockopt", failing)


def fail_hello_reads(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    def failing(self: comm_module.PartialFrame, sock: socket.socket) -> None:
        raise planted(code)

    monkeypatch.setattr(comm_module.PartialFrame, "read", failing)


def fail_first_close(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    accept, close = socket.socket.accept, socket.socket.close
    first: list[socket.socket] = []

    def kept(self: socket.socket) -> tuple[socket.socket, Any]:
        link, address = accept(self)
        if not first:
            first.append(link)
        return link, address

    def failing(self: socket.socket) -> None:
        held = self in first and self.fileno() >= 0
        # close(2) frees the descriptor even when it fails.
        close(self)
        if held:
            raise planted(code)

    monkeypatch.setattr(socket.socket, "accept", kept)
    monkeypatch.setattr(socket.socket, "close", failing)


def rank0_join(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    plants: Sequence[Callable[[pytest.MonkeyPatch], None]],
    peers: list[bytes | None],
    deadline_after_accepts: bool,
) -> tuple[int, dict[str, Any], list[bool]]:
    """Run `prism run selftest.sleep --json` as rank 0 of two in this thread, with
    `plants` applied, while each of `peers` dials it in turn and sends its bytes,
    or nothing for None. Return the exit code, the printed error, and whether rank
    0 closed each connection it accepted."""
    port = free_port()
    rank0 = {
        "PRISM_RANK": "0",
        "PRISM_WORLD_SIZE": "2",
        "PRISM_RDZV": f"127.0.0.1:{port}",
        "PRISM_RDZV_TIMEOUT_S": "5",
    }
    for name, value in rank0.items():
        monkeypatch.setenv(name, value)
    skew = [0.0]
    clock = SimpleNamespace(monotonic=lambda: time.monotonic() + skew[0])
    monkeypatch.setattr(comm_module, "time", clock)
    for plant in plants:
        plant(monkeypatch)
    taken: list[socket.socket] = []
    took = threading.Semaphore(0)
    accept = socket.socket.accept

    def keep(self: socket.socket) -> tuple[socket.socket, Any]:
        link, address = accept(self)
        taken.append(link)
        if deadline_after_accepts and len(taken) == len(peers):
            skew[0] = 10.0
        took.release()
        return link, address

    monkeypatch.setattr(socket.socket, "accept", keep)
    dialed: list[socket.socket] = []
    ended = threading.Event()

    def dial() -> None:
        for sent in peers:
            while dialed and not took.acquire(timeout=0.01):
                if ended.is_set():
                    return
            while not ended.is_set():
                with contextlib.suppress(ConnectionRefusedError):
                    dialed.append(socket.create_connection(("127.0.0.1", port)))
                    break
                time.sleep(0.01)
            if sent is not None and not ended.is_set():
                dialed[-1].sendall(sent)

    threading.Thread(target=dial, daemon=True).start()
    try:
        code = main(["run", "selftest.sleep", "--target", str(tmp_path), "--json"])
    finally:
        ended.set()
        for link in dialed:
            link.close()
    error = json.loads(capsys.readouterr().out)["error"]
    return code, error, [link.fileno() == -1 for link in taken]


HELLO = encode_frame({"op": "hello", "seq": 0, "obj": 1, "job": None})
NO_DESCRIPTOR = (
    "the client ran out of file descriptors, a client limit and not a storage "
    "error; raise RLIMIT_NOFILE or fs.file-max"
)
CLOSE_FAILED = "; a close in rank 0's join failed: Input/output error"


@pytest.fixture
def hello_on_listen(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[list[socket.socket], list[socket.socket]]]:
    """Queue a peer's hello as soon as rank 0 creates the listener, and hold
    references to the listener and the peer socket until the test ends. During the
    test, a closed listener means rank 0 called `close`.
    The reference keeps CPython's `sock_finalize` (`Modules/socketmodule.c`)
    from closing the listener when `_accept` returns.
    """
    create_server = socket.create_server
    listeners: list[socket.socket] = []
    peers: list[socket.socket] = []
    with contextlib.ExitStack() as cleanup:

        def listen(*args: Any, **kwargs: Any) -> socket.socket:
            listener = cleanup.enter_context(create_server(*args, **kwargs))
            listeners.append(listener)
            port = listener.getsockname()[1]
            peer = cleanup.enter_context(
                socket.create_connection(("127.0.0.1", port), timeout=HANG_S)
            )
            peers.append(peer)
            peer.sendall(HELLO)
            return listener

        monkeypatch.setattr(socket, "create_server", listen)
        yield listeners, peers


def test_comm_imports_where_errno_lacks_enonet() -> None:
    """ENONET exists only on Linux, so comm imports in an interpreter whose errno
    lacks it, as on macOS."""
    src = Path(comm_module.__file__).resolve().parents[2]
    code = (
        'import errno; errno.__dict__.pop("ENONET", None); import prism_bench.dist.comm'
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True,
        text=True,
        timeout=HANG_S,
    )
    assert (done.returncode, done.stderr) == (0, "")


@pytest.mark.parametrize(
    ("code", "message"),
    [
        pytest.param(None, None, id="clean"),
        pytest.param(errno.ENETDOWN, None, id="ENETDOWN"),
        pytest.param(errno.EPROTO, None, id="EPROTO"),
        pytest.param(errno.ENOPROTOOPT, None, id="ENOPROTOOPT"),
        pytest.param(errno.EHOSTDOWN, None, id="EHOSTDOWN"),
        pytest.param(
            getattr(errno, "ENONET", None),
            None,
            id="ENONET",
            marks=pytest.mark.skipif(
                not hasattr(errno, "ENONET"), reason="ENONET is Linux-only"
            ),
        ),
        pytest.param(errno.EHOSTUNREACH, None, id="EHOSTUNREACH"),
        pytest.param(errno.EOPNOTSUPP, None, id="EOPNOTSUPP"),
        pytest.param(errno.ENETUNREACH, None, id="ENETUNREACH"),
        pytest.param(errno.ECONNABORTED, None, id="ECONNABORTED"),
        pytest.param(
            errno.EIO, "rank 0 cannot join its peers: Input/output error", id="EIO"
        ),
    ],
)
def test_rank0_retries_transient_accept_errors_and_closes_join_resources(
    monkeypatch: pytest.MonkeyPatch,
    hello_on_listen: tuple[list[socket.socket], list[socket.socket]],
    code: int | None,
    message: str | None,
) -> None:
    listeners, peers = hello_on_listen
    default_selector = selectors.DefaultSelector
    selectors_made: list[selectors.BaseSelector] = []
    address = ("127.0.0.1", 0)
    with contextlib.ExitStack() as cleanup:

        def selector() -> selectors.BaseSelector:
            watcher = cleanup.enter_context(default_selector())
            selectors_made.append(watcher)
            return watcher

        monkeypatch.setattr(selectors, "DefaultSelector", selector)
        if code is not None:
            fail_accept(monkeypatch, code, once=True)
        if message is None:
            comm = TcpHubComm(0, 2, address, HANG_S)
            cleanup.callback(comm.close)
            comm.send("joined", 1)
            header, _ = read_frame(peers[0], time.monotonic() + HANG_S)
            assert header == {"op": "p2p", "seq": 0, "obj": "joined"}
        else:
            with pytest.raises(ScenarioError) as err:
                TcpHubComm(0, 2, address, HANG_S)
            assert (
                err.value.kind.exit_code,
                err.value.kind.value,
                err.value.rank,
                err.value.message,
            ) == (4, "scenario_error", 0, message)
        assert (
            [listener.fileno() for listener in listeners],
            [watcher.get_map() is None for watcher in selectors_made],
        ) == ([-1], [True, False] if message is None else [True])
        if message is None:
            comm.close()
            assert selectors_made[1].get_map() is None


def test_rank0_closes_the_hub_selector_when_a_register_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hub selector's second register raises ENOSPC during the join. Rank 0 raises
    the join error and closes both selectors it made."""
    create_server = socket.create_server
    selectors_made: list[selectors.BaseSelector] = []
    hub_registers = 0
    with contextlib.ExitStack() as cleanup:

        def listen(*args: Any, **kwargs: Any) -> socket.socket:
            listener = cleanup.enter_context(create_server(*args, **kwargs))
            port = listener.getsockname()[1]
            for rank in (1, 2):
                peer = cleanup.enter_context(
                    socket.create_connection(("127.0.0.1", port), timeout=HANG_S)
                )
                peer.sendall(encode_frame({"op": "hello", "seq": 0, "obj": rank}))
            return listener

        class FailSecondHubRegister(selectors.DefaultSelector):
            def __init__(self) -> None:
                super().__init__()
                selectors_made.append(self)
                cleanup.callback(self.close)

            def register(
                self, fileobj: Any, events: int, data: Any = None
            ) -> selectors.SelectorKey:
                nonlocal hub_registers
                if isinstance(data, int):
                    hub_registers += 1
                    if hub_registers == 2:
                        raise planted(errno.ENOSPC)
                return super().register(fileobj, events, data)

        monkeypatch.setattr(socket, "create_server", listen)
        monkeypatch.setattr(selectors, "DefaultSelector", FailSecondHubRegister)
        with pytest.raises(ScenarioError) as err:
            comm = TcpHubComm(0, 3, ("127.0.0.1", 0), HANG_S)
            cleanup.callback(comm.close)
        assert (
            err.value.kind.exit_code,
            err.value.kind.value,
            err.value.rank,
            err.value.message,
        ) == (
            4,
            "scenario_error",
            0,
            "rank 0 cannot join its peers: No space left on device",
        )
        assert [watcher.get_map() is None for watcher in selectors_made] == [True, True]


def test_rank0_pauses_between_accept_retries(
    monkeypatch: pytest.MonkeyPatch,
    hello_on_listen: tuple[list[socket.socket], list[socket.socket]],
) -> None:
    """Every accept fails with a retried errno and leaves the peer's connection
    queued, so the listener stays readable until the deadline. Rank 0 pauses
    between the retries and spends under a tenth of the join on the CPU."""
    fail_accept(monkeypatch, errno.ENETDOWN)
    wall, cpu = time.monotonic(), time.thread_time()
    with pytest.raises(RankLost) as err:
        TcpHubComm(0, 2, ("127.0.0.1", 0), 0.5)
    wall, cpu = time.monotonic() - wall, time.thread_time() - cpu
    assert (err.value.lost, cpu < wall / 10) == (1, True)


def test_rank0_pauses_no_later_than_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
    hello_on_listen: tuple[list[socket.socket], list[socket.socket]],
) -> None:
    """On a fake clock, each accept fails with a retried errno 0.04 s into a join
    of 0.1 s with a retry interval of 0.05 s. The first retry pauses 0.05 s, and the
    second, whose accept failed past the deadline, does not pause."""
    clock = [0.0]
    pauses: list[float] = []

    def sleep(seconds: float) -> None:
        if seconds < 0:
            raise ValueError("sleep length must be non-negative")
        pauses.append(seconds)
        clock[0] += seconds

    def accept(sock: socket.socket) -> tuple[socket.socket, Any]:
        clock[0] += 0.04
        raise planted(errno.ENETDOWN)

    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
    monkeypatch.setattr(comm_module, "time", fake_time)
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(socket.socket, "accept", accept)
    with pytest.raises(RankLost) as err:
        TcpHubComm(0, 2, ("127.0.0.1", 0), 0.1)
    assert (err.value.lost, pauses) == (1, [0.05, 0.0])


@pytest.mark.parametrize(
    "code", [errno.ENOBUFS, errno.ENOMEM], ids=["ENOBUFS", "ENOMEM"]
)
def test_rank0_falls_back_to_ipv4_after_ipv6_listener_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
    hello_on_listen: tuple[list[socket.socket], list[socket.socket]],
    code: int,
) -> None:
    v6_bind_fails(monkeypatch, code)
    listeners, _ = hello_on_listen
    comm = TcpHubComm(0, 2, ("127.0.0.1", 0), HANG_S)
    try:
        assert [listener.family for listener in listeners] == [socket.AF_INET]
    finally:
        comm.close()


@pytest.mark.parametrize(
    ("code", "message"),
    [
        pytest.param(
            errno.ENOBUFS,
            "rank 0 cannot join its peers: No buffer space available",
            id="ENOBUFS",
        ),
        pytest.param(
            errno.ENOMEM,
            "rank 0 cannot join its peers: Cannot allocate memory",
            id="ENOMEM",
        ),
    ],
)
def test_rank0_names_listener_memory_pressure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    code: int,
    message: str,
) -> None:
    """A bind that fails with ENOBUFS or ENOMEM ends the join as a scenario error,
    and each doc of `BIND_STATED` leaves both errors out of the bind's conflict."""

    def fail_bind(patch: pytest.MonkeyPatch) -> None:
        def bind(sock: socket.socket, address: Any) -> None:
            raise planted(code)

        patch.setattr(socket.socket, "bind", bind)

    assert rank0_join(monkeypatch, capsys, tmp_path, [fail_bind], [], False) == (
        4,
        {"kind": "scenario_error", "message": message, "rank": 0, "details": []},
        [],
    )
    assert [p for p, s in BIND_STATED.items() if s not in (ROOT / p).read_text()] == []


@pytest.mark.parametrize(
    ("call", "failure", "message"),
    [
        pytest.param(
            "setrlimit",
            planted(errno.EPERM),
            "rank 0 cannot join its peers: setrlimit(RLIMIT_NOFILE): Operation not permitted",
            id="setrlimit-EPERM",
        ),
        pytest.param(
            "setrlimit",
            planted(errno.EIO),
            "rank 0 cannot join its peers: setrlimit(RLIMIT_NOFILE): Input/output error",
            id="setrlimit-EIO",
        ),
        pytest.param(
            "setrlimit",
            ValueError("not allowed to raise maximum limit"),
            "rank 0 cannot join its peers: setrlimit(RLIMIT_NOFILE): not allowed to raise maximum limit",
            id="setrlimit-ValueError",
        ),
        pytest.param(
            "getrlimit",
            planted(errno.EIO),
            "rank 0 cannot join its peers: getrlimit(RLIMIT_NOFILE): Input/output error",
            id="getrlimit-EIO",
        ),
    ],
)
def test_rank0_names_a_failed_fd_limit_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    call: str,
    failure: OSError | ValueError,
    message: str,
) -> None:
    monkeypatch.setattr(resource, "getrlimit", lambda which: (64, 4096))

    def fail(*args: Any) -> None:
        raise failure

    monkeypatch.setattr(resource, call, fail)
    assert rank0_join(monkeypatch, capsys, tmp_path, [], [], False) == (
        4,
        {"kind": "scenario_error", "message": message, "rank": 0, "details": []},
        [],
    )


def unjoined(reason: str) -> dict[str, Any]:
    message = f"rank 0 cannot join its peers: {reason}"
    return {"kind": "scenario_error", "message": message, "rank": 0, "details": []}


LOST_RANK_1 = {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "details": []}
DUAL_STACK = pytest.mark.skipif(
    not socket.has_dualstack_ipv6(), reason="no dual-stack IPv6"
)
FD_SITES = [
    pytest.param(fail_selector, [], [], id="selector"),
    pytest.param(partial(fail_selector, after=1), [HELLO], [True], id="hub-selector"),
    pytest.param(fail_new_sockets, [], [], id="socket"),
    pytest.param(v6_bind_fails, [], [], id="dual-stack-listener", marks=DUAL_STACK),
    pytest.param(fail_accept, [None], [], id="accept"),
    pytest.param(
        partial(fail_option, option=(socket.IPPROTO_TCP, socket.TCP_NODELAY)),
        [None],
        [True],
        id="nodelay",
    ),
    pytest.param(
        partial(fail_option, option=(socket.SOL_SOCKET, socket.SO_KEEPALIVE)),
        [HELLO],
        [True],
        id="keepalive",
    ),
]


@pytest.mark.parametrize("code", [errno.EMFILE, errno.ENFILE], ids=["EMFILE", "ENFILE"])
@pytest.mark.parametrize(("plant", "peers", "closed"), FD_SITES)
def test_fd_exhaustion_ends_the_join_as_a_scenario_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    plant: Callable[[pytest.MonkeyPatch, int], None],
    peers: list[bytes | None],
    closed: list[bool],
    code: int,
) -> None:
    words = f"{errno.errorcode[code]}: {NO_DESCRIPTOR}"
    plants = [lambda patch: plant(patch, code)]
    assert rank0_join(monkeypatch, capsys, tmp_path, plants, peers, False) == (
        4,
        unjoined(words),
        closed,
    )


JOIN_ENDS = ("plants", "peers", "deadline_after_accepts", "error", "closed")
DEADLINE = pytest.param([], [None], True, LOST_RANK_1, [True], id="deadline")


@pytest.mark.parametrize(
    JOIN_ENDS,
    [
        DEADLINE,
        pytest.param(
            [partial(fail_accept, code=errno.ETIMEDOUT)],
            [None],
            False,
            unjoined("Connection timed out"),
            [],
            id="accept-etimedout",
        ),
        pytest.param(
            [partial(fail_hello_reads, code=errno.ETIMEDOUT)],
            [b"\x00"],
            False,
            unjoined("Connection timed out"),
            [True],
            id="hello-etimedout",
        ),
    ],
)
def test_only_the_deadline_names_a_missing_peer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    plants: list[Callable[[pytest.MonkeyPatch], None]],
    peers: list[bytes | None],
    deadline_after_accepts: bool,
    error: dict[str, Any],
    closed: list[bool],
) -> None:
    got = rank0_join(
        monkeypatch, capsys, tmp_path, plants, peers, deadline_after_accepts
    )
    assert got == (4, error, closed)


@pytest.mark.parametrize(
    JOIN_ENDS,
    [
        DEADLINE,
        pytest.param(
            [partial(fail_first_close, code=errno.EIO)],
            [None],
            True,
            {**LOST_RANK_1, "message": f"lost rank 1{CLOSE_FAILED}"},
            [True],
            id="deadline-then-close-eio",
        ),
        pytest.param(
            [
                partial(fail_accept, code=errno.EMFILE, after=1),
                partial(fail_first_close, code=errno.EIO),
            ],
            [None, None],
            False,
            unjoined(f"EMFILE: {NO_DESCRIPTOR}{CLOSE_FAILED}"),
            [True],
            id="emfile-then-close-eio",
        ),
        pytest.param(
            [partial(fail_first_close, code=errno.EIO)],
            [None, HELLO],
            False,
            unjoined("Input/output error"),
            [True, True],
            id="joined-then-close-eio",
        ),
        pytest.param(
            [
                partial(fail_selector, code=errno.EMFILE, after=1),
                partial(fail_first_close, code=errno.EIO),
            ],
            [HELLO],
            False,
            unjoined(f"EMFILE: {NO_DESCRIPTOR}{CLOSE_FAILED}"),
            [True],
            id="hub-selector-then-close-eio",
        ),
    ],
)
def test_a_failed_close_keeps_the_error_that_ended_the_join(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    plants: list[Callable[[pytest.MonkeyPatch], None]],
    peers: list[bytes | None],
    deadline_after_accepts: bool,
    error: dict[str, Any],
    closed: list[bool],
) -> None:
    got = rank0_join(
        monkeypatch, capsys, tmp_path, plants, peers, deadline_after_accepts
    )
    assert got == (4, error, closed)


@pytest.mark.parametrize(
    ("start", "soft", "hard", "set_to"),
    [
        pytest.param(None, 100, 4096, [(300, 4096)], id="raised"),
        pytest.param(None, 100, 216, [(216, 216)], id="capped-at-hard"),
        pytest.param(100, 300, 4096, [], id="already-raised"),
        pytest.param(100, 400, 4096, [], id="above-target"),
    ],
)
def test_rank0_raises_its_soft_fd_limit(
    monkeypatch: pytest.MonkeyPatch,
    start: int | None,
    soft: int,
    hard: int,
    set_to: list[tuple[int, int]],
) -> None:
    # No peer dials, and a timeout below the clock resolution still reaches one
    # accept, which names rank 1.
    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(comm_module, "_fd_start_soft", start)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", lambda *args: calls.append(args))
    with pytest.raises(RankLost) as err:
        TcpHubComm(0, 200, ("127.0.0.1", free_port()), 1e-9)
    assert (calls, err.value.lost) == (
        [(resource.RLIMIT_NOFILE, limits) for limits in set_to],
        1,
    )


def test_raises_at_once_keep_the_larger_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each read and set of the limit runs while the caller holds the lock.
    When two thread ranks raise at once, the rank with the lower target waits for
    the other to raise, then reads the raised limit and leaves it."""
    limits = (100, 4096)
    reached = threading.Event()
    rank0_wrote = threading.Event()
    errors: list[BaseException] = []

    def raise_peer() -> None:
        try:
            comm_module.raise_fd_limit(4, 1, "rank 1", "rank 1 cannot raise its limit")
        except BaseException as err:  # noqa: BLE001, asserted in the test thread
            errors.append(err)

    peer = threading.Thread(target=raise_peer, daemon=True)
    lock = threading.Lock()

    class NotifyingLock:
        holder: threading.Thread | None = None

        def __enter__(self) -> None:
            caller = threading.current_thread()
            if caller is peer:
                reached.set()
            assert lock.acquire(timeout=ranks.HANG_S), "timed out acquiring the lock"
            self.holder = caller

        def __exit__(self, *exc: object) -> None:
            self.holder = None
            lock.release()

    notifying_lock = NotifyingLock()

    def getrlimit(_which: int) -> tuple[int, int]:
        assert notifying_lock.holder is threading.current_thread()
        if threading.current_thread() is peer:
            observed = limits
            reached.set()
            return observed
        peer.start()
        assert reached.wait(ranks.HANG_S), "rank 1 did not reach its raise"
        return limits

    def setrlimit(_which: int, requested: tuple[int, int]) -> None:
        assert notifying_lock.holder is threading.current_thread()
        nonlocal limits
        is_peer = threading.current_thread() is peer
        if is_peer:
            assert rank0_wrote.wait(ranks.HANG_S), "rank 0 did not set its limit"
        limits = requested
        if not is_peer:
            rank0_wrote.set()

    monkeypatch.setattr(comm_module, "_fd_start_soft", 100)
    monkeypatch.setattr(comm_module, "_fd_limit_lock", notifying_lock)
    monkeypatch.setattr(resource, "getrlimit", getrlimit)
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    try:
        comm_module.raise_fd_limit(200, 0, "rank 0", "rank 0 cannot raise its limit")
    finally:
        if peer.ident is not None:
            peer.join(timeout=ranks.HANG_S)
    assert (limits, peer.is_alive(), errors) == ((300, 4096), False, [])


def _soft_fd_limit_after_hub_joins(limits: tuple[int, int], joins: int) -> int:
    ports = [free_port() for _ in range(joins)]
    code = f"""
import resource
import sys

sys.path[:] = {sys.path!r}
resource.setrlimit(resource.RLIMIT_NOFILE, {limits})
from prism_bench.dist.comm import RankLost, TcpHubComm

for port in {ports}:
    try:
        TcpHubComm(0, 200, ("127.0.0.1", port), 1e-9)
    except RankLost:
        pass
    else:
        raise AssertionError("rank 0 joined without peers")

print(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
"""
    done = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return int(done.stdout)


@pytest.mark.parametrize(
    ("limits", "joins", "expected"),
    [
        pytest.param((1024, 4096), 1, 1224, id="starting-soft"),
        pytest.param((1024, 1100), 1, 1100, id="capped-at-hard"),
        pytest.param((32, 4096), 1, 232, id="low-soft"),
        pytest.param((1024, 8192), 2, 1224, id="repeat-join"),
    ],
)
def test_rank0_keeps_its_starting_soft_fd_limit_beside_the_hub(
    limits: tuple[int, int], joins: int, expected: int
) -> None:
    """Keep the starting soft limit beside the hub up to the hard limit, even on
    repeat joins."""
    assert _soft_fd_limit_after_hub_joins(limits, joins) == expected


@pytest.mark.parametrize("hard", [100, 215])
def test_rank0_refuses_a_hard_fd_limit_below_the_world(
    monkeypatch: pytest.MonkeyPatch, hard: int
) -> None:
    monkeypatch.setattr(resource, "getrlimit", lambda which: (64, hard))
    with pytest.raises(ContextConflict) as err:
        TcpHubComm(0, 200, ("127.0.0.1", free_port()), 1e-9)
    assert err.value.message == (
        f"rank 0 of 200 ranks needs 216 file descriptors, but the hard "
        f"RLIMIT_NOFILE is {hard}: raise it with ulimit -Hn"
    )


@pytest.mark.parametrize("holder", ["127.0.0.1", "0.0.0.0"])
def test_rank0_names_a_port_in_use(holder: str) -> None:
    port = free_port()
    with socket.create_server((holder, port)), pytest.raises(ContextConflict) as err:
        TcpHubComm(0, 2, ("127.0.0.1", port), 1.0)
    assert err.value.message == (
        f"rank 0 cannot listen on port {port}: Address already in use; set "
        "PRISM_RDZV or PRISM_PORT to a free port"
    )


def test_rank0_names_a_port_it_may_not_bind(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: Any, **kwargs: Any) -> socket.socket:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(socket, "create_server", deny)
    with pytest.raises(ContextConflict) as err:
        TcpHubComm(0, 2, ("127.0.0.1", 81), 1.0)
    assert err.value.message == (
        "rank 0 cannot listen on port 81: Permission denied; set PRISM_RDZV or "
        "PRISM_PORT to a free port"
    )


def test_rank0_refuses_a_rank_of_another_job() -> None:
    """Rank 1 of job B dials rank 0 of job A first, as when two jobs share a port.
    Rank 0 refuses it, so job B's rank names the token mismatch, and rank 0 joins
    rank 1 of job A, whose frame it then reads. A rank 0 that took job B's rank
    would end its join with it instead."""
    rdzv = ("127.0.0.1", free_port())
    hub: list[TcpHubComm] = []
    joined = threading.Thread(
        target=lambda: hub.append(TcpHubComm(0, 2, rdzv, HANG_S, "job A")),
        daemon=True,
    )
    joined.start()
    other = TcpHubComm(1, 2, rdzv, HANG_S, "job B")
    seen = "joined"
    while joined.is_alive():
        try:
            other.check_alive()
        except RankLost as err:
            seen = f"refused: {err}"
            break
        time.sleep(0.01)
    sender = other if seen == "joined" else TcpHubComm(1, 2, rdzv, HANG_S, "job A")
    try:
        sender.send(f"from job {'B' if sender is other else 'A'}", 0)
        joined.join(HANG_S)
        got = hub[0].recv(1)
    finally:
        for comm in {other, sender, *hub}:
            comm.close()
    assert (seen, got) == (
        (
            "refused: rank 0 refused this rank for a job token mismatch: rank 0 runs "
            "another job on this port; set PRISM_RDZV or PRISM_PORT to a port no "
            "other job uses"
        ),
        "from job A",
    )


def _out_of_step(comm: Comm, calls: list[Callable[[], object]]) -> list[str]:
    """Make `calls`, then one more barrier, and return how each that raised
    `RankLost` ended, as its type, `lost`, and message."""
    seen = []
    for call in [*calls, comm.barrier]:
        try:
            call()
        except RankLost as err:
            seen.append(f"{type(err).__name__} {err.lost}: {err.message}")
    return seen


def test_rank0_ends_every_rank_on_a_frame_out_of_step() -> None:
    # Rank 0 leaves a run of barriers early, so its gather reads rank 1's
    # arrive frame. Both ranks raise `CollectiveMismatch` on this collective
    # and each later one.
    def body(comm: Comm, rank: int) -> list[str]:
        if rank == 0:
            return _out_of_step(comm, [comm.barrier, lambda: comm.gather(None)])
        return _out_of_step(comm, [comm.barrier] * 3)

    words = (
        "CollectiveMismatch 1: rank 0 expected frame gather 2 and rank 1 sent arrive "
        "2: the ranks called collectives in different orders"
    )
    assert run_ranks(2, body) == [[words] * 2, [words] * 3]


def test_a_peer_ends_every_rank_on_a_frame_out_of_step() -> None:
    # Rank 1 waits for a point-to-point frame and reads rank 0's broadcast, so it
    # tells rank 0, which tells rank 2, which waits in the next barrier.
    def body(comm: Comm, rank: int) -> list[str]:
        if rank == 1:
            return _out_of_step(comm, [lambda: comm.recv(0)])
        return _out_of_step(comm, [lambda: comm.broadcast(rank)])

    words = (
        "CollectiveMismatch 1: rank 1 expected frame p2p 0 and rank 0 sent bcast 1: "
        "the ranks called collectives in different orders"
    )
    assert run_ranks(3, body) == [[words], [words, words], [words]]


def test_scatter_and_broadcast_mismatch_reaches_every_rank() -> None:
    def body(comm: Comm, rank: int) -> list[str]:
        if rank == 1:
            return _out_of_step(comm, [lambda: comm.broadcast(None)])
        return _out_of_step(
            comm, [lambda: comm.scatter([0, 1, 2] if rank == 0 else None)]
        )

    words = (
        "CollectiveMismatch 1: rank 1 expected frame bcast 1 and rank 0 sent "
        "scatter 1: the ranks called collectives in different orders"
    )
    assert run_ranks(3, body) == [[words], [words, words], [words]]


def test_rank0_reads_the_mismatch_a_closed_peer_left() -> None:
    # Rank 1 sends the abort frame of a mismatch and closes before rank 0 reads it.
    # Rank 0's sends to it then fail on the reset, and the frame rank 1 left still
    # names the mismatch rather than a lost rank.
    closed = threading.Event()

    def body(comm: Comm, rank: int) -> str:
        if rank == 1:
            assert isinstance(comm, TcpHubComm)
            header = {"op": "abort", "lost": 1, "desync": "planted"}
            comm._send(0, encode_frame(header))
            comm.close()
            closed.set()
            return ""
        closed.wait(HANG_S)
        deadline = time.monotonic() + HANG_S
        while time.monotonic() < deadline:
            try:
                comm.send("x", 1)
            except RankLost as err:
                return f"{type(err).__name__} {err.lost}: {err.message}"
            time.sleep(0.01)
        return "no error"

    assert run_ranks(2, body)[0] == "CollectiveMismatch 1: planted"


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("value", ["0", "-3", "soon", "nan", "inf"])
def test_rdzv_timeout_must_be_finite_and_positive(
    monkeypatch: pytest.MonkeyPatch, value: str, world: int
) -> None:
    """`connect` refuses the value with the same words on a world of one, which
    joins no hub, as on rank 1 of two."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", value)
    rdzv = ("127.0.0.1", free_port()) if world > 1 else None
    ctx = RankContext(world - 1, world, world - 1, world, 0, 1, "env", rdzv, None)
    with pytest.raises(ContextConflict) as err:
        connect(ctx)
    assert err.value.message == (
        f"PRISM_RDZV_TIMEOUT_S={value!r} is not a positive number of seconds"
    )


def test_a_rdzv_timeout_longer_than_a_poll_can_wait_still_joins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With `PRISM_RDZV_TIMEOUT_S` 3000000, longer than the 2**31 - 1 ms that
    epoll_wait(2) can wait, rank 0's first wait for its peer comes back empty,
    and rank 1, whose own join is bound by `HANG_S`, dials only once rank 0
    waits again: rank 0 joins rank 1, each of its first two waits asking for
    `MAX_WAIT_S`, and a frame crosses the link. A rank 0 that stopped waiting
    after the empty wait would have raised before rank 1 dialed."""
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "3000000")
    rdzv = ("127.0.0.1", free_port())
    hub: list[Comm] = []
    raised: list[Exception] = []
    waits: list[float | None] = []
    again = threading.Event()

    class EmptyFirst(selectors.DefaultSelector):
        def select(
            self, timeout: float | None = None
        ) -> list[tuple[selectors.SelectorKey, int]]:
            waits.append(timeout)
            if len(waits) == 1:
                return []
            again.set()
            return super().select(timeout)

    def join() -> None:
        try:
            hub.append(connect(RankContext(0, 2, 0, 2, 0, 1, "env", rdzv, None)))
        except Exception as err:  # noqa: BLE001, the test asserts there was none
            raised.append(err)
            again.set()

    waiting = SimpleNamespace(
        DefaultSelector=EmptyFirst,
        PollSelector=selectors.PollSelector,
        EVENT_READ=selectors.EVENT_READ,
    )
    monkeypatch.setattr(comm_module, "selectors", waiting)
    rank0 = threading.Thread(target=join, daemon=True)
    rank0.start()
    assert again.wait(HANG_S), "rank 0 never waited again"
    assert raised == []
    rank1 = TcpHubComm(1, 2, rdzv, HANG_S)
    rank0.join(HANG_S)
    try:
        rank1.send("joined", 0)
        got = hub[0].recv(1)
    finally:
        for comm in [rank1, *hub]:
            comm.close()

    assert (got, waits[:2]) == ("joined", [MAX_WAIT_S, MAX_WAIT_S])


@pytest.mark.parametrize(
    ("host", "dial_error", "reason"),
    [
        pytest.param("127.0.0.1", None, "Connection refused", id="refused"),
        pytest.param(
            "::1",
            socket.gaierror(-2, "Name or service not known"),
            "Name or service not known",
            id="unresolvable",
        ),
    ],
)
def test_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    dial_error: OSError | None,
    reason: str,
) -> None:
    # The dialer's clock moves only by its retry sleeps, so the dials end at the
    # first sleep that reaches the 0.15 s deadline however slowly the host runs.
    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += s

    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
    monkeypatch.setattr(comm_module, "time", fake_time)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.15")
    if dial_error is not None:

        def dial(*args: Any, **kwargs: Any) -> socket.socket:
            raise dial_error

        monkeypatch.setattr(socket, "create_connection", dial)
    port = free_port()
    ctx = RankContext(1, 2, 1, 2, 0, 1, "env", (host, port), None)
    with pytest.raises(RankLost) as err:
        connect(ctx)
    where = f"[{host}]" if ":" in host else host
    assert (0.15 <= clock[0] < 0.2, err.value.lost, err.value.message) == (
        True,
        0,
        f"cannot reach rank 0 at {where}:{port}: {reason}",
    )


def fake_dial_clock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    now = 0.0
    sleeps: list[float] = []

    def monotonic() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    clock = SimpleNamespace(monotonic=monotonic, sleep=sleep, sleeps=sleeps)
    monkeypatch.setattr(comm_module, "time", clock)
    return clock


def count_dials(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    create_connection = socket.create_connection
    count = 0

    def dial(*args: Any, **kwargs: Any) -> socket.socket:
        nonlocal count
        count += 1
        return create_connection(*args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", dial)
    return lambda: count


@pytest.fixture
def shipped_dial_retry(
    monkeypatch: pytest.MonkeyPatch, _fast_dial_retry: tuple[float, float]
) -> None:
    """Give a fake-clock test the retry delays that the session fixture saved."""
    start_s, max_s = _fast_dial_retry
    monkeypatch.setattr(comm_module, "_RETRY_S", start_s)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", max_s)


def resolve_rank0_to_ports(monkeypatch: pytest.MonkeyPatch, *ports: int) -> None:
    getaddrinfo = socket.getaddrinfo

    def resolve(
        host: bytes | str | None,
        port: bytes | str | int | None,
        *args: Any,
        **kwargs: Any,
    ) -> Sequence[tuple[int, int, int, str, tuple[Any, ...]]]:
        if host == "rank0.test":
            return [
                (
                    socket.AF_INET,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    "",
                    ("127.0.0.1", resolved_port),
                )
                for resolved_port in ports
            ]
        return getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)


def test_dial_backs_off_after_connection_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", 1.0)
    clock = fake_dial_clock(monkeypatch)
    lookups = count_rank0_lookups(monkeypatch)
    dials = count_dials(monkeypatch)
    port = free_port()

    with pytest.raises(RankLost) as err:
        comm_module._dial(1, ("rank0.test", port), 10.0)

    assert err.value.lost == 0
    assert err.value.message == (
        f"cannot reach rank 0 at rank0.test:{port}: Connection refused"
    )
    assert (lookups(), dials()) == (1, 25)
    assert clock.monotonic() == 10.0


@pytest.mark.usefixtures("shipped_dial_retry")
@pytest.mark.parametrize(
    ("rank", "expected_waits"),
    [
        pytest.param(
            1,
            [
                0.006718212206,
                0.084743373694,
                0.152754923795,
                0.102027610296,
                0.396348069674,
                0.449491064789,
                0.651592972723,
                0.788723351136,
                0.093859586774,
                0.028347476522,
                0.245393358393,
            ],
            id="rank-1",
        ),
        pytest.param(
            2,
            [
                0.047801713594,
                0.094782748706,
                0.011310273545,
                0.033948798064,
                0.668399102504,
                0.735969989069,
                0.669730401440,
                0.308136457589,
                0.429920515489,
            ],
            id="rank-2",
        ),
    ],
)
def test_dial_uses_rank_seed_and_shipped_backoff(
    monkeypatch: pytest.MonkeyPatch, rank: int, expected_waits: list[float]
) -> None:
    """Each rank draws its own waits as the bound doubles from 50 ms to 1 s."""
    clock = fake_dial_clock(monkeypatch)
    port = free_port()
    bounds: list[float] = []
    uniform = random.Random.uniform

    def record_bound(rng: random.Random, low: float, high: float) -> float:
        bounds.append(high)
        return uniform(rng, low, high)

    monkeypatch.setattr(random.Random, "uniform", record_bound)

    with pytest.raises(RankLost):
        comm_module._dial(rank, ("127.0.0.1", port), 3.0)

    assert clock.sleeps == pytest.approx(expected_waits)
    assert bounds == [min(0.05 * 2**k, 1.0) for k in range(len(expected_waits))]
    assert bounds[-1] == 1.0
    assert all(wait <= bound for wait, bound in zip(clock.sleeps, bounds))


@pytest.mark.parametrize(
    ("first_listens", "expected_dials"),
    [
        pytest.param(False, 2, id="first-refuses"),
        pytest.param(True, 1, id="both-listen"),
    ],
)
def test_dial_joins_first_listening_address(
    monkeypatch: pytest.MonkeyPatch, first_listens: bool, expected_dials: int
) -> None:
    """The peer tries addresses in order without waiting and stops once one connects."""
    clock = fake_dial_clock(monkeypatch)
    first, second = ("127.0.0.1", free_port()), ("127.0.0.1", free_port())
    resolve_rank0_to_ports(monkeypatch, first[1], second[1])
    dials = count_dials(monkeypatch)

    with (
        socket.create_server(first) if first_listens else contextlib.nullcontext(),
        socket.create_server(second),
        comm_module._dial(1, ("rank0.test", first[1]), 3.0) as link,
    ):
        assert link.getpeername() == (first if first_listens else second)

    assert dials() == expected_dials
    assert clock.sleeps == []


@pytest.mark.usefixtures("shipped_dial_retry")
@pytest.mark.parametrize(
    ("addresses", "expected_dials"),
    [pytest.param(1, 25, id="one-address"), pytest.param(2, 50, id="two-addresses")],
)
def test_dial_retries_every_refusing_address_each_round(
    monkeypatch: pytest.MonkeyPatch, addresses: int, expected_dials: int
) -> None:
    """Two refusing addresses get twice the connects of one in the same time."""
    clock = fake_dial_clock(monkeypatch)
    ports = [free_port() for _ in range(addresses)]
    resolve_rank0_to_ports(monkeypatch, *ports)
    dials = count_dials(monkeypatch)

    with pytest.raises(RankLost):
        comm_module._dial(1, ("rank0.test", ports[0]), 10.0)

    assert (dials(), clock.monotonic()) == (expected_dials, 10.0)


def test_dial_retries_resolution_until_name_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", 1.0)
    clock = fake_dial_clock(monkeypatch)
    lookups = count_rank0_lookups(monkeypatch, lambda: clock.monotonic() < 3.0)
    dials = count_dials(monkeypatch)
    port = free_port()

    with (
        socket.create_server(("127.0.0.1", port)),
        comm_module._dial(1, ("rank0.test", port), 10.0) as link,
    ):
        assert link.getpeername() == ("127.0.0.1", port)

    assert (lookups(), dials()) == (12, 1)


@pytest.mark.usefixtures("shipped_dial_retry")
def test_dial_keeps_backoff_after_name_resolves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused connects continue the backoff from the failed lookups."""
    clock = fake_dial_clock(monkeypatch)
    lookups = count_rank0_lookups(monkeypatch, lambda: clock.monotonic() < 3.0)
    dials = count_dials(monkeypatch)
    port = free_port()

    with pytest.raises(RankLost):
        comm_module._dial(1, ("rank0.test", port), 10.0)

    assert (lookups(), dials(), clock.monotonic()) == (12, 14, 10.0)


def test_dial_timeout_keeps_resolution_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", 1.0)
    fake_dial_clock(monkeypatch)
    count_rank0_lookups(monkeypatch, lambda: True)
    port = free_port()

    with pytest.raises(RankLost) as err:
        comm_module._dial(1, ("rank0.test", port), 2.0)

    assert err.value.lost == 0
    assert err.value.message == (
        f"cannot reach rank 0 at rank0.test:{port}: Name or service not known"
    )


def test_dial_ends_connect_by_deadline_after_slow_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comm_module, "_RETRY_S", 0.05)
    monkeypatch.setattr(comm_module, "_RETRY_MAX_S", 1.0)
    clock = fake_dial_clock(monkeypatch)
    port = free_port()
    getaddrinfo = socket.getaddrinfo

    def resolve(
        host: bytes | str | None,
        port: bytes | str | int | None,
        *args: Any,
        **kwargs: Any,
    ) -> Sequence[tuple[int, int, int, str, tuple[Any, ...]]]:
        if host == "rank0.test":
            clock.sleep(8.0)
            host = "127.0.0.1"
        return getaddrinfo(host, port, *args, **kwargs)

    def dial(_address: tuple[str, int], *, timeout: float) -> socket.socket:
        clock.sleep(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "create_connection", dial)

    with pytest.raises(RankLost) as err:
        comm_module._dial(1, ("rank0.test", port), 10.0)

    assert err.value.lost == 0
    assert err.value.message == f"cannot reach rank 0 at rank0.test:{port}: timed out"
    assert clock.monotonic() == 10.0


def test_dial_lookup_past_deadline_times_out_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup that returns an address past the deadline leaves a timeout error."""
    clock = fake_dial_clock(monkeypatch)
    port = free_port()
    dials = count_dials(monkeypatch)

    def lookup_is_unavailable() -> bool:
        clock.sleep(12.0)
        return False

    lookups = count_rank0_lookups(monkeypatch, lookup_is_unavailable)

    with pytest.raises(RankLost) as err:
        comm_module._dial(1, ("rank0.test", port), 10.0)

    assert err.value.lost == 0
    assert err.value.message == (
        f"cannot reach rank 0 at rank0.test:{port}: Connection timed out"
    )
    assert (lookups(), dials(), clock.monotonic()) == (1, 0, 12.0)


def test_dial_keeps_link_local_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    port = free_port()
    getaddrinfo = socket.getaddrinfo
    create_connection = socket.create_connection
    addresses: list[tuple[str, int]] = []

    def resolve(
        host: bytes | str | None,
        service: bytes | str | int | None,
        *args: Any,
        **kwargs: Any,
    ) -> Sequence[tuple[int, int, int, str, tuple[Any, ...]]]:
        if host == "rank0.test":
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1", port, 0, 7))
            ]
        return getaddrinfo(host, service, *args, **kwargs)

    def dial(address: tuple[str, int], **kwargs: Any) -> socket.socket:
        addresses.append(address)
        return create_connection(("127.0.0.1", port), **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(socket, "create_connection", dial)

    with (
        socket.create_server(("127.0.0.1", port)),
        comm_module._dial(1, ("rank0.test", port), 10.0),
    ):
        assert addresses == [("fe80::1%7", port)]


def test_peer_past_deadline_raises_last_connect_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A retry sleep that overshoots the deadline, as on a loaded host, must not
    # hand create_connection a negative timeout (ValueError, not OSError).
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.1")
    sleep = time.sleep
    monkeypatch.setattr("prism_bench.dist.comm.time.sleep", lambda s: sleep(4 * s))
    port = free_port()
    ctx = RankContext(1, 2, 1, 2, 0, 1, "env", ("127.0.0.1", port), None)
    with pytest.raises(RankLost) as err:
        connect(ctx)
    assert err.value.message == (
        f"cannot reach rank 0 at 127.0.0.1:{port}: Connection refused"
    )


def test_peer_timeout_below_clock_resolution_raises_rank_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A timeout shorter than the gap between two clock reads raises RankLost, not
    # AssertionError or TypeError.
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "1e-9")
    ctx = RankContext(1, 2, 1, 2, 0, 1, "env", ("127.0.0.1", free_port()), None)
    with pytest.raises(RankLost) as err:
        connect(ctx)
    assert err.value.lost == 0


class NoWaitLink(socket.socket):
    """A TCP socket whose `recv_into` fails while the socket has a positive
    timeout. With one, Python waits up to that long for a byte before the recv,
    MSG_DONTWAIT or not (CPython Modules/socketmodule.c, sock_call_ex)."""

    def recv_into(self, *args: Any, **kwargs: Any) -> int:
        timeout = self.gettimeout()
        assert timeout is None or timeout == 0, f"a read could wait {timeout} s"
        return super().recv_into(*args, **kwargs)


REFUSED = (
    "rank 0 refused this rank for a job token mismatch: rank 0 runs another job on "
    "this port; set PRISM_RDZV or PRISM_PORT to a port no other job uses"
)


@pytest.mark.parametrize(
    ("rank0", "planted", "message"),
    [
        pytest.param("resets", None, "lost rank 0", id="reset"),
        pytest.param(
            "stays silent",
            TimeoutError("the frame did not fit by the deadline"),
            "lost rank 0",
            id="deadline",
        ),
        pytest.param(
            "stays silent",
            OSError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT)),
            "lost rank 0",
            id="etimedout",
        ),
        pytest.param(
            "refuses",
            TimeoutError("the frame did not fit by the deadline"),
            REFUSED,
            id="refused",
        ),
        pytest.param(
            "queues done",
            TimeoutError("the frame did not fit by the deadline"),
            "lost rank 0",
            id="queued-done",
        ),
    ],
)
def test_a_failed_hello_ends_the_join_with_rank_lost(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    rank0: str,
    planted: OSError | None,
    message: str,
) -> None:
    """Rank 1 of `prism run` reaches rank 0, which resets the connection, stays
    connected and silent, queues the abort frame of a job token refusal, or queues
    a done frame, and rank 1's hello send fails: on the reset itself, or with a
    planted timeout in its place, the `TimeoutError` that `send_frame` raises past
    its deadline or an OS ETIMEDOUT. The run exits 4 with kind `rank_lost` naming
    rank 0, with the refusal's words when rank 0 queued them, and its message
    claims no deadline. The hello's send gets the join's deadline in each case.
    Rank 1's link is a `NoWaitLink`, so a read of it that could wait fails the run.
    After a send that timed out at the join's deadline, such a read would hold the
    join past it."""
    server = socket.create_server(("127.0.0.1", 0))
    accepted: list[socket.socket] = []

    def dial(address: tuple[str, int], timeout: float) -> socket.socket:
        link = NoWaitLink()
        link.settimeout(timeout)
        link.connect(address)
        taken, _ = server.accept()
        accepted.append(taken)
        if rank0 == "stays silent":
            return link
        if rank0 == "refuses":
            taken.sendall(encode_frame({"op": "abort", "lost": 0, "refused": "job"}))
        elif rank0 == "queues done":
            taken.sendall(encode_frame({"op": "done", "seq": 0, "obj": "answer"}))
        else:
            # A close with a zero linger time sends a reset (socket(7), SO_LINGER).
            taken.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            taken.close()
        # poll(2) reports POLLERR, as on a reset, whether or not it was asked for.
        arrived = select.poll()
        arrived.register(link, select.POLLIN)
        assert arrived.poll(HANG_S * 1000), "nothing from rank 0 arrived"
        return link

    monkeypatch.setattr(socket, "create_connection", dial)
    sent: list[float | None] = []
    real_send = comm_module.send_frame

    def send(sock: socket.socket, frame: bytes, deadline: float | None = None) -> None:
        sent.append(deadline)
        if planted is not None:
            raise planted
        real_send(sock, frame, deadline)

    monkeypatch.setattr(comm_module, "send_frame", send)
    # comm.py's clock moves only by its retry sleeps, so the join's deadline is the
    # clock's 1000 s plus the 5 s of PRISM_RDZV_TIMEOUT_S.
    clock = [1000.0]

    def sleep(s: float) -> None:
        clock[0] += s

    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
    monkeypatch.setattr(comm_module, "time", fake_time)
    port = server.getsockname()[1]
    rank1 = {"PRISM_RANK": "1", "PRISM_WORLD_SIZE": "2", "PRISM_RDZV_TIMEOUT_S": "5"}
    for name, value in {**rank1, "PRISM_RDZV": f"127.0.0.1:{port}"}.items():
        monkeypatch.setenv(name, value)
    try:
        code = main(["run", "selftest.sleep", "--target", str(tmp_path), "--json"])
    finally:
        for sock in [server, *accepted]:
            sock.close()

    error = {"kind": "rank_lost", "message": message, "rank": 0, "details": []}
    assert (code, json.loads(capsys.readouterr().out), sent) == (
        4,
        {"error": error},
        [1005.0],
    )


@pytest.mark.parametrize(
    ("fault", "close_fails", "message"),
    [
        pytest.param(
            errno.ENOPROTOOPT,
            False,
            "rank 1 cannot join rank 0: setsockopt(TCP_NODELAY): Protocol not available",
            id="ENOPROTOOPT",
        ),
        pytest.param(
            errno.EMFILE,
            False,
            "rank 1 cannot join rank 0: setsockopt(TCP_NODELAY): EMFILE: the client "
            "ran out of file descriptors, a client limit and not a storage error; "
            "raise RLIMIT_NOFILE or fs.file-max",
            id="EMFILE",
        ),
        pytest.param(
            errno.ENOPROTOOPT,
            True,
            "rank 1 cannot join rank 0: setsockopt(TCP_NODELAY): Protocol not available"
            "; a close in rank 1's join failed: Input/output error",
            id="ENOPROTOOPT-close-EIO",
        ),
    ],
)
def test_peer_reports_a_tcp_nodelay_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    fault: int,
    close_fails: bool,
    message: str,
) -> None:
    create_connection, close = socket.create_connection, socket.socket.close
    links: list[socket.socket] = []
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        contextlib.ExitStack() as cleanup,
    ):

        def dial(*args: Any, **kwargs: Any) -> socket.socket:
            link = create_connection(*args, **kwargs)
            cleanup.callback(close, link)
            links.append(link)
            return link

        monkeypatch.setattr(socket, "create_connection", dial)
        fail_option(monkeypatch, fault, (socket.IPPROTO_TCP, socket.TCP_NODELAY))
        if close_fails:

            def fail_close(link: socket.socket) -> None:
                live = link in links and link.fileno() >= 0
                close(link)
                if live:
                    raise planted(errno.EIO)

            monkeypatch.setattr(socket.socket, "close", fail_close)
        port = server.getsockname()[1]
        monkeypatch.setenv("PRISM_RANK", "1")
        monkeypatch.setenv("PRISM_WORLD_SIZE", "2")
        monkeypatch.setenv("PRISM_RDZV", f"127.0.0.1:{port}")
        code = main(["run", "selftest.sleep", "--target", str(tmp_path), "--json"])
        assert (
            code,
            json.loads(capsys.readouterr().out),
            [s.fileno() for s in links],
        ) == (
            4,
            {
                "error": {
                    "kind": "scenario_error",
                    "message": message,
                    "rank": 1,
                    "details": [],
                }
            },
            [-1],
        )
        taken, _ = server.accept()
        with taken:
            assert taken.recv(1) == b""


def test_a_peer_needs_no_descriptor_for_its_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 joins rank 0 and completes a barrier, a gather, and a finish even
    when its thread cannot make a `DefaultSelector`."""
    peer_thread = threading.get_ident()
    rdzv = ("127.0.0.1", free_port())

    def selector() -> selectors.BaseSelector:
        if threading.get_ident() == peer_thread:
            raise planted(errno.EMFILE)
        return selectors.DefaultSelector()

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=selector,
            PollSelector=selectors.PollSelector,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def collectives(rank: int) -> tuple[object, object]:
        comm = TcpHubComm(rank, 2, rdzv, HANG_S)
        try:
            comm.barrier(HANG_S)
            gathered = comm.gather(rank)
            done = comm.finish(
                f"doc {rank}", lambda docs, gone, late: [docs[0], docs[1]], HANG_S
            )
            return gathered, done
        finally:
            comm.close()

    rank0_results: list[object] = []

    def run_rank0() -> None:
        try:
            rank0_results.append(collectives(0))
        except Exception as err:  # noqa: BLE001, asserted in the test thread
            rank0_results.append(err)

    rank0 = threading.Thread(target=run_rank0, daemon=True)
    rank0.start()
    try:
        peer_result = collectives(1)
    finally:
        rank0.join(HANG_S)
    assert not rank0.is_alive(), "rank 0 never finished"
    assert (rank0_results, peer_result) == (
        [([0, 1], ["doc 0", "doc 1"])],
        (None, ["doc 0", "doc 1"]),
    )


def test_a_hello_leaves_before_keepalive_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 sends its hello before it sets TCP keepalive on its link, so rank 0
    takes the hello even when that setup then fails, here with ENOPROTOOPT."""
    links: list[socket.socket] = []
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        contextlib.ExitStack() as cleanup,
    ):

        def unsupported(link: socket.socket) -> None:
            links.append(cleanup.enter_context(link))
            raise OSError(errno.ENOPROTOOPT, os.strerror(errno.ENOPROTOOPT))

        monkeypatch.setattr(comm_module, "_keep_alive", unsupported)
        with pytest.raises(ScenarioError) as err:
            TcpHubComm(1, 2, ("127.0.0.1", server.getsockname()[1]), HANG_S)
        assert (
            err.value.kind.exit_code,
            err.value.kind.value,
            err.value.rank,
            err.value.message,
            [link.fileno() for link in links],
        ) == (
            4,
            "scenario_error",
            1,
            "rank 1 cannot join rank 0: keepalive setup: Protocol not available",
            [-1],
        )
        taken, _ = server.accept()
        with taken:
            header, _ = read_frame(taken, time.monotonic() + HANG_S)

    assert header == {"op": "hello", "seq": 0, "obj": 1, "job": None}


@pytest.mark.parametrize("mode", ["closed", "absent", "sending"])
def test_survivors_name_the_lost_rank(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    # Rank 2 closes its link or never connects. Rank 1 names rank 2 only if it reads
    # rank 0's abort frame. In `sending`, rank 1 keeps gathering after rank 0 has
    # closed, so a send fails while the abort frame waits unread.
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "0.25")
    port = free_port()
    lost: dict[int, tuple[int, str]] = {}

    def rank_main(rank: int) -> None:
        ctx = RankContext(rank, 3, rank, 3, 0, 1, "env", ("127.0.0.1", port), None)
        try:
            comm = connect(ctx)
            try:
                if rank == 2 and mode in ("closed", "sending"):
                    return
                if mode == "sending":
                    comm.gather(rank)
                    time.sleep(0.15)
                    comm.gather(rank)
                    comm.gather(rank)
                comm.barrier()
            finally:
                comm.close()
        except RankLost as err:
            lost[rank] = (err.lost, err.message)

    threads = [
        threading.Thread(target=rank_main, args=(r,), daemon=True)
        for r in ([0, 1] if mode == "absent" else [0, 1, 2])
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=HANG_S)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    assert lost == {0: (2, "lost rank 2"), 1: (2, "lost rank 2")}


def test_a_lost_rank_fails_every_later_collective() -> None:
    # Rank 2 leaves before rank 1 arrives, so rank 0 names it with rank 1's arrive
    # frame still unread. The next barrier must name rank 2 again, not pair with it.
    port = free_port()
    seen: dict[int, list[object]] = {}

    def rank_main(rank: int) -> None:
        ctx = RankContext(rank, 3, rank, 3, 0, 1, "env", ("127.0.0.1", port), None)
        comm = connect(ctx)
        try:
            if rank == 2:
                return
            seen[rank] = []
            for pause in (0.0, 0.2) if rank == 0 else (0.1, 0.0):
                time.sleep(pause)
                try:
                    comm.barrier()
                except (RankLost, RuntimeError) as err:
                    seen[rank].append(err.lost if isinstance(err, RankLost) else err)
        finally:
            comm.close()

    threads = [
        threading.Thread(target=rank_main, args=(r,), daemon=True) for r in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=HANG_S)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    assert seen == {0: [2, 2], 1: [2, 2]}


def test_scatter_names_the_dropped_peer_on_every_survivor() -> None:
    def body(comm: Comm, rank: int) -> int | None:
        assert isinstance(comm, TcpHubComm)
        comm.barrier()
        if rank == 1:
            comm._links[0].setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            comm.close()
            return None
        if rank == 0:
            readable, _, _ = select.select([comm._links[0]], [], [], HANG_S)
            assert readable, "rank 0 never received rank 1's reset"
        with pytest.raises(RankLost, match="^lost rank 1$") as exc:
            comm.scatter([0, 1, 2] if rank == 0 else None)
        return exc.value.lost

    assert run_ranks(3, body) == [1, None, 1]


def test_hub_names_a_rank_lost_after_it_arrived() -> None:
    # Rank 1 sends its gather frame and leaves while rank 2 stays silent, so rank 0
    # names rank 1 by its closed link, or meets rank 2's barrier frame.
    named = threading.Event()

    def body(comm: Comm, rank: int) -> object:
        try:
            if rank == 1:
                return comm.gather(rank)
            if rank == 2:
                named.wait(HANG_S)
                comm.barrier()
            else:
                comm.gather(rank)
        except RankLost as err:
            return err.lost
        finally:
            if rank == 0:
                named.set()
        return "no loss"

    assert run_ranks(3, body) == [1, None, 1]


def test_hub_waits_on_a_queued_frame_without_spinning() -> None:
    # Rank 1 sends the frames of two gathers while rank 2 sleeps, so its second
    # frame waits unread through rank 0's first gather.
    def body(comm: Comm, rank: int) -> object:
        comm.barrier()
        if rank == 2:
            time.sleep(0.5)
        start = time.thread_time()
        got = [comm.gather(rank), comm.gather(-rank)]
        quiet = time.thread_time() - start < 0.05
        # No rank closes its link while rank 0 still collects, as TcpHubComm says.
        comm.barrier()
        return got, quiet

    assert run_ranks(3, body) == [
        ([[0, 1, 2], [0, -1, -2]], True),
        ([None, None], True),
        ([None, None], True),
    ]


@pytest.mark.parametrize("next_collective", ["barrier", "finish"])
def test_hub_reads_a_queued_frame_in_the_next_collective(
    monkeypatch: pytest.MonkeyPatch, next_collective: str
) -> None:
    """Rank 1 reaches a barrier or finish while rank 0 still gathers from rank 2.
    Rank 0 stops watching rank 1 in the gather and reads its frame in the next call."""
    joined = threading.Barrier(3, timeout=HANG_S)
    muted = threading.Event()
    rank0_thread: int | None = None

    class WatchedSelector(selectors.DefaultSelector):
        def unregister(self, fileobj: Any) -> selectors.SelectorKey:
            key = super().unregister(fileobj)
            if threading.get_ident() == rank0_thread:
                muted.set()
            return key

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=WatchedSelector,
            PollSelector=selectors.PollSelector,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def body(comm: Comm, rank: int) -> object:
        nonlocal rank0_thread
        joined.wait()
        if rank == 0:
            rank0_thread = threading.get_ident()
        elif rank == 2:
            assert muted.wait(HANG_S), "rank 0 never stopped watching rank 1"
        gathered = comm.gather(rank)
        if next_collective == "finish":
            start = time.monotonic()
            wrote = _finish(comm, f"doc {rank}")
            return gathered, wrote, time.monotonic() - start < HANG_S / 2
        comm.barrier(HANG_S)
        return gathered

    results = run_ranks(3, body)
    if next_collective == "finish":
        assert results == [
            ([0, 1, 2], ({0: "doc 0", 1: "doc 1", 2: "doc 2"}, set()), True),
            (None, None, True),
            (None, None, True),
        ]
    else:
        assert results == [[0, 1, 2], None, None]


def test_a_failed_register_of_a_muted_link_ends_the_next_collective(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 queues its barrier arrival while rank 0 still gathers from rank 2.
    Rank 0's next barrier fails before it waits when it cannot watch rank 1 again.
    Both peers name rank 0 lost when it closes."""
    joined = threading.Barrier(3, timeout=HANG_S)
    muted = threading.Event()
    rank0_thread: int | None = None
    register_failed = False
    started_barrier = False

    class FailingRegister(selectors.DefaultSelector):
        def unregister(self, fileobj: Any) -> selectors.SelectorKey:
            key = super().unregister(fileobj)
            if threading.get_ident() == rank0_thread:
                muted.set()
            return key

        def register(
            self, fileobj: Any, events: int, data: Any = None
        ) -> selectors.SelectorKey:
            nonlocal register_failed
            if (
                threading.get_ident() == rank0_thread
                and muted.is_set()
                and not register_failed
            ):
                register_failed = True
                raise planted(errno.ENOMEM)
            return super().register(fileobj, events, data)

        def select(
            self, timeout: float | None = None
        ) -> list[tuple[selectors.SelectorKey, int]]:
            assert not (threading.get_ident() == rank0_thread and started_barrier), (
                "rank 0 waited before it could watch rank 1 again"
            )
            return super().select(timeout)

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=FailingRegister,
            PollSelector=selectors.PollSelector,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def body(comm: Comm, rank: int) -> object:
        nonlocal rank0_thread, started_barrier
        joined.wait()
        if rank == 0:
            rank0_thread = threading.get_ident()
        elif rank == 2:
            assert muted.wait(HANG_S), "rank 0 never stopped watching rank 1"
        gathered = comm.gather(rank)
        if rank == 0:
            started_barrier = True
            with pytest.raises(OSError) as err:
                comm.barrier(HANG_S)
            return gathered, (err.value.errno, err.value.strerror)
        with pytest.raises(RankLost) as lost:
            comm.barrier(HANG_S)
        return gathered, lost.value.message

    assert run_ranks(3, body) == [
        ([0, 1, 2], (12, "Cannot allocate memory")),
        (None, "lost rank 0"),
        (None, "lost rank 0"),
    ]


def test_finish_retries_muted_links_left_by_a_failed_register(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 mutes three links during a gather. Its next barrier registers one
    and fails on the second. Finish still takes every peer's doc."""
    muted = [threading.Event() for _ in range(3)]
    barrier_failed = threading.Event()
    finish_sent = threading.Barrier(5, timeout=HANG_S)
    finished = threading.Event()
    retrying = False
    registers: list[int] = []

    class FailSecondRegister(selectors.DefaultSelector):
        def unregister(self, fileobj: Any) -> selectors.SelectorKey:
            key = super().unregister(fileobj)
            if key.data in (1, 2, 3):
                muted[key.data - 1].set()
            return key

        def register(
            self, fileobj: Any, events: int, data: Any = None
        ) -> selectors.SelectorKey:
            if retrying:
                registers.append(data)
                if len(registers) == 2:
                    raise planted(errno.ENOMEM)
            return super().register(fileobj, events, data)

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=FailSecondRegister,
            PollSelector=selectors.PollSelector,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def body(comm: Comm, rank: int) -> object:
        nonlocal retrying
        if rank == 0:
            gathered = comm.gather(0)
            retrying = True
            with pytest.raises(OSError) as err:
                comm.barrier(HANG_S)
            barrier_failed.set()
            finish_sent.wait()
            try:
                return gathered, err.value.errno, _finish(comm, "doc 0")
            finally:
                finished.set()
        assert isinstance(comm, TcpHubComm)
        if rank > 1:
            assert muted[rank - 2].wait(HANG_S), f"rank 0 never muted rank {rank - 1}"
        link = comm._links[0]
        gather = comm_module._obj_frame("gather", 1, rank)
        if rank < 4:
            gather += encode_frame({"op": "arrive", "seq": 2})
        comm_module.send_frame(link, gather, time.monotonic() + HANG_S)
        assert barrier_failed.wait(HANG_S), "rank 0's barrier never failed"
        finish = comm_module._obj_frame("finish", 2, f"doc {rank}")
        comm_module.send_frame(link, finish, time.monotonic() + HANG_S)
        finish_sent.wait()
        assert finished.wait(HANG_S), "rank 0 never finished"
        return None

    assert run_ranks(5, body) == [
        (
            [0, 1, 2, 3, 4],
            12,
            ({0: "doc 0", 1: "doc 1", 2: "doc 2", 3: "doc 3", 4: "doc 4"}, set()),
        ),
        None,
        None,
        None,
        None,
    ]
    assert registers == [1, 2, 2, 3]


def test_check_alive_names_a_closed_link_on_every_survivor() -> None:
    # Rank 1 checks with rank 0's broadcast frame queued, which the check leaves
    # unread. Then rank 2 leaves, and the checks of ranks 0 and 1 name it, rank 1's
    # by rank 0's abort frame.
    left = threading.Barrier(3)

    def body(comm: Comm, rank: int) -> object:
        if rank == 1:
            time.sleep(0.1)
        comm.check_alive()
        got = comm.broadcast("go" if rank == 0 else None)
        left.wait(HANG_S)
        if rank == 2:
            return got
        deadline = time.monotonic() + HANG_S
        while time.monotonic() < deadline:
            try:
                comm.check_alive()
            except RankLost as err:
                return got, err.lost
            time.sleep(0.01)
        return got, None

    assert run_ranks(3, body) == [("go", 2), ("go", 2), "go"]


def test_a_timed_barrier_leaves_later_waits_untimed() -> None:
    # Rank 0 enters the untimed barrier after more than the timed one's timeout, so
    # a peer whose link kept that deadline would raise TimeoutError there.
    def body(comm: Comm, rank: int) -> str:
        comm.barrier(0.2)
        if rank == 0:
            time.sleep(0.3)
        comm.barrier()
        return "released"

    assert run_ranks(2, body) == ["released", "released"]


def _lose_rank2(comm: Comm, rank: int) -> None:
    """Close rank 2's links, and on rank 0 meet the loss in a barrier, which no
    other rank enters, so rank 0 aborts the others."""
    if rank == 2:
        comm.close()
    if rank == 0:
        with pytest.raises(RankLost, match="lost rank 2"):
            comm.barrier()


def _learn_of_the_loss(comm: Comm) -> None:
    """On a peer, read rank 0's abort frame in a broadcast."""
    with pytest.raises(RankLost, match="lost rank 2"):
        comm.broadcast(None)


def _finish(comm: Comm, doc: object, timeout_s: float = HANG_S) -> Any:
    """Call `comm.finish` and return what rank 0's `write` got, the docs and the
    ranks gone, or None on a peer, where `write` is never called."""
    wrote: list[Any] = []
    comm.finish(doc, lambda docs, gone, late: wrote.append((docs, gone)), timeout_s)
    assert len(wrote) <= 1
    return wrote[0] if wrote else None


def test_collectives_make_no_selector_after_the_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    joined = threading.Barrier(3, timeout=HANG_S)
    exhausted = threading.Event()

    def selector(cls: type[selectors.BaseSelector]) -> selectors.BaseSelector:
        if exhausted.is_set():
            raise planted(errno.EMFILE)
        return cls()

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=partial(selector, selectors.DefaultSelector),
            PollSelector=partial(selector, selectors.PollSelector),
            EVENT_READ=selectors.EVENT_READ,
        ),
    )

    def body(comm: Comm, rank: int) -> tuple[list[int] | None, object]:
        joined.wait()
        if rank == 0:
            exhausted.set()
        joined.wait()
        comm.barrier()
        return comm.gather(rank), _finish(comm, f"doc {rank}")

    assert run_ranks(3, body) == [
        ([0, 1, 2], ({0: "doc 0", 1: "doc 1", 2: "doc 2"}, set())),
        (None, None),
        (None, None),
    ]


def _watched(half: threading.Event) -> comm_module.PartialFrame:
    """Return a frame reader that sets `half` once it has read a frame's prefix."""

    class Watched(comm_module.PartialFrame):
        def read(self, sock: socket.socket) -> Any:
            got = super().read(sock)
            if self._json_len is not None:
                half.set()
            return got

    return Watched()


def _clock_jumps(monkeypatch: pytest.MonkeyPatch, by_s: float) -> None:
    """Make the clock of `finish` read 0 once, then `by_s` at every later
    reading."""
    readings = itertools.count()
    monkeypatch.setattr(
        comm_module, "_now", lambda: 0.0 if next(readings) == 0 else by_s
    )


def _waits(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, Callable[[], None]]:
    """Return an event and a function that one rank's thread calls before its
    `finish`. From that call on, the event is set once that thread waits on its
    links with time left. A test also sets it once that rank's wait has ended, as
    when rank 0 has called `write`, so another rank that sends only after the
    event never meets a look with no wait."""
    waits = threading.Event()
    watched: list[int] = []

    def notice_wait(timeout: float | None) -> None:
        if threading.get_ident() in watched and (timeout is None or timeout > 0):
            waits.set()

    class WatchedDefault(selectors.DefaultSelector):
        def select(
            self, timeout: float | None = None
        ) -> list[tuple[selectors.SelectorKey, int]]:
            notice_wait(timeout)
            return super().select(timeout)

    class WatchedPoll(selectors.PollSelector):
        def select(
            self, timeout: float | None = None
        ) -> list[tuple[selectors.SelectorKey, int]]:
            notice_wait(timeout)
            return super().select(timeout)

    monkeypatch.setattr(
        comm_module,
        "selectors",
        SimpleNamespace(
            DefaultSelector=WatchedDefault,
            PollSelector=WatchedPoll,
            EVENT_READ=selectors.EVENT_READ,
        ),
    )
    return waits, lambda: watched.append(threading.get_ident())


def test_finish_pairs_every_rank_on_an_unbroken_comm() -> None:
    """With no loss, rank 0's `write` gets every rank's doc as the wire delivers
    it, after a gather that still pairs, and every rank's `finish` returns what
    that `write` returned, so a peer returns only once rank 0 has called it."""

    def body(comm: Comm, rank: int) -> Any:
        gathered = comm.gather(rank)
        wrote: list[Any] = []

        def write(docs: dict[int, Any], gone: set[int], late: dict[int, Any]) -> Any:
            wrote.append((docs, gone))
            return {"written": sorted(docs), "gone": sorted(gone)}

        answer = comm.finish({"rank": rank, "pair": (rank, 1)}, write, HANG_S)
        return gathered, wrote, answer

    docs = {r: {"rank": r, "pair": [r, 1]} for r in range(3)}
    answer = {"written": [0, 1, 2], "gone": []}
    assert run_ranks(3, body) == [
        ([0, 1, 2], [(docs, set())], answer),
        (None, [], answer),
        (None, [], answer),
    ]


def test_finish_answers_a_doc_with_a_done_frame() -> None:
    """Rank 1 sends its finish frame by hand. Rank 0's finish sends its own finish
    frame first, then answers rank 1's with a done frame that carries what
    `write` returned, and closes nothing before rank 1 has read both."""
    read = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            wrote: list[Any] = []

            def write(
                docs: dict[int, Any], gone: set[int], late: dict[int, Any]
            ) -> str:
                wrote.append((docs, gone))
                return "written"

            answer = comm.finish("doc 0", write, HANG_S)
            assert read.wait(HANG_S), "rank 1 never read two frames"
            return wrote, answer
        comm._links[0].sendall(comm_module._obj_frame("finish", 0, "doc 1"))
        frames = [read_frame(comm._links[0])[0] for _ in range(2)]
        read.set()
        return frames

    assert run_ranks(2, body) == [
        ([({0: "doc 0", 1: "doc 1"}, set())], "written"),
        [{"op": "finish", "seq": 0}, {"op": "done", "seq": 0, "obj": "written"}],
    ]


def test_a_peer_finish_returns_at_the_done_frame() -> None:
    """Rank 0 reads rank 1's finish frame and answers with a done frame by hand,
    and keeps its link open until rank 1's finish has returned the done frame's
    object."""
    returned = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            header, _ = read_frame(comm._links[0])
            comm._links[0].sendall(comm_module._obj_frame("done", 0, ["answer"]))
            assert returned.wait(HANG_S), "rank 1 never returned"
            return header
        got = comm.finish("doc 1", lambda docs, gone, late: None, HANG_S)
        returned.set()
        return got

    assert run_ranks(2, body) == [
        {"op": "finish", "seq": 0, "obj": "doc 1"},
        ["answer"],
    ]


def test_local_finish_writes_its_own_doc() -> None:
    wrote: list[Any] = []

    def write(docs: dict[int, Any], gone: set[int], late: dict[int, Any]) -> str:
        wrote.append((docs, gone))
        return "written"

    assert (LocalComm().finish((1, 2), write, 0), wrote) == (
        "written",
        [({0: [1, 2]}, set())],
    )


def test_finish_reads_past_stale_gather_frames() -> None:
    """Rank 1's link holds two gather frames that no collective of rank 0 read
    before rank 2 was lost, then its finish frame: rank 0's finish skips both
    gather frames, and its `write` gets rank 1's doc and rank 2 gone."""

    def body(comm: Comm, rank: int) -> Any:
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 1:
            assert isinstance(comm, TcpHubComm)
            _learn_of_the_loss(comm)
            for seq in (1, 2):
                comm._links[0].sendall(comm_module._obj_frame("gather", seq, "stale"))
        return _finish(comm, f"doc {rank}")

    assert run_ranks(3, body) == [({0: "doc 0", 1: "doc 1"}, {2}), None, None]


@pytest.mark.parametrize(
    ("end", "wrote"),
    [
        pytest.param("finish", ({0: "doc 0", 1: "doc 1"}, {2}), id="finish"),
        pytest.param("close", ({0: "doc 0"}, {1, 2}), id="close"),
    ],
)
def test_finish_past_its_deadline_reads_each_link_to_its_end(
    monkeypatch: pytest.MonkeyPatch, end: str, wrote: Any
) -> None:
    """Rank 1's link holds two gather frames that no collective of rank 0 read
    before rank 2 was lost, then rank 1's finish frame or its close, all before
    rank 0 calls `finish` with a timeout of 20 s once its clock reads 16 s, past
    three quarters of the timeout since the loss. Rank 0's one look reads the
    link past both gather frames, so `write` gets rank 1's doc, or rank 1 gone.
    A look that read one frame of each ready link left rank 1 waiting."""
    clock = [0.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])
    stale = b"".join(comm_module._obj_frame("gather", seq, "stale") for seq in (1, 2))
    finish = comm_module._obj_frame("finish", 1, "doc 1")
    held = stale if end == "close" else stale + finish

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 1:
            _learn_of_the_loss(comm)
            comm._links[0].sendall(stale)
            if end == "close":
                comm.close()
                return None
            return _finish(comm, "doc 1", timeout_s=20)
        # The peek returns once the link holds every byte it asks for, or fewer
        # and then EOF, so asking one byte more than rank 1 sent waits for EOF.
        want = len(held) + 1 if end == "close" else len(held)
        queued = comm._links[0].recv(want, socket.MSG_PEEK | socket.MSG_WAITALL)
        clock[0] = 16.0
        return queued == held, _finish(comm, "doc 0", timeout_s=20)

    assert run_ranks(3, body) == [(True, wrote), None, None]


def test_a_peers_finish_past_its_deadline_reads_past_rank0s_finish_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 learns of rank 2's loss with its clock at 0 s. Rank 0 calls `finish`
    with a timeout of 20 s at 16 s, gets no doc from rank 1, and answers. Rank 1
    calls `finish` with its clock at 25 s, past its timeout since the loss, once
    its link holds rank 0's finish frame and then the done frame. Its one look
    reads past the finish frame to the done frame, so it returns rank 0's
    answer. A look that read one frame of each ready link raised
    `TimeoutError`."""
    clock = [0.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])
    learned, returned = threading.Event(), threading.Event()
    frames = encode_frame({"op": "finish", "seq": 1})
    frames += comm_module._obj_frame("done", 1, {"gone": [2]})

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 0:
            assert learned.wait(HANG_S), "rank 1 never learned of the loss"
            clock[0] = 16.0
            wrote: list[Any] = []

            def write(
                docs: dict[int, Any], gone: set[int], late: dict[int, Any]
            ) -> Any:
                wrote.append((docs, gone))
                return {"gone": sorted(gone)}

            comm.finish("doc 0", write, 20)
            assert returned.wait(HANG_S), "rank 1 never returned"
            return wrote
        _learn_of_the_loss(comm)
        learned.set()
        flags = socket.MSG_PEEK | socket.MSG_WAITALL
        queued = comm._links[0].recv(len(frames), flags)
        clock[0] = 25.0
        try:
            got = comm.finish("doc 1", lambda docs, gone, late: None, 20)
        except TimeoutError as err:
            got = str(err)
        finally:
            returned.set()
        return queued == frames, got

    assert run_ranks(3, body) == [
        [({0: "doc 0"}, {2})],
        (True, {"gone": [2]}),
        None,
    ]


@pytest.mark.parametrize(
    ("how", "raised"),
    [
        pytest.param("close", "RankLost", id="lost"),
        pytest.param("arrive", "CollectiveMismatch", id="out_of_step"),
    ],
)
def test_a_gather_that_a_loss_ends_keeps_the_frames_it_read(
    how: str, raised: str
) -> None:
    """Rank 0's gather reads rank 1's whole frame, then rank 2 closes its link, or
    sends the arrive frame of a barrier in place of its gather frame. The
    `RankLost` or `CollectiveMismatch` that rank 0's gather raises names rank 2
    and holds rank 1's object in `received`, by rank."""
    read, ended = threading.Event(), threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            comm._partial[1] = _whole(read)
            try:
                comm.gather({"r": 0})
            except RankLost as err:
                return type(err).__name__, err.lost, err.received
            finally:
                ended.set()
            return "no loss"
        if rank == 1:
            comm.gather({"r": 1})
        else:
            assert read.wait(HANG_S), "rank 0 never read rank 1's frame"
            if how == "close":
                comm.close()
            else:
                comm._send(0, encode_frame({"op": "arrive", "seq": 1}))
        assert ended.wait(HANG_S), "rank 0's gather never ended"
        return None

    assert run_ranks(3, body) == [(raised, 2, {1: {"r": 1}}), None, None]


@pytest.mark.parametrize("met", ["gather", "check_alive"])
def test_finish_hands_write_every_kept_gather_frame_it_reads(met: str) -> None:
    """Rank 0 meets rank 2's closed link in a gather, before rank 1's frame, so
    its `RankLost` holds nothing in `received`, or by `check_alive`, outside any
    collective, and rank 0's next gather, on the broken comm, raises one whose
    `received` is None. Rank 1 then sends its frames of three gathers, the first
    and the last with `keep_late`, and closes its link without `finish`. Rank
    0's `finish` hands `write` the objects of rank 1's two frames marked
    `keep_late`, by rank in the order sent, and skips the other."""
    lost = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        if rank == 2:
            comm.close()
            return None
        if rank == 1:
            assert lost.wait(HANG_S), "rank 0 never met the loss"
            comm.gather({"r": 1}, keep_late=True)
            comm.gather({"r": "plain"})
            comm.gather({"r": "later"}, keep_late=True)
            comm.close()
            return None
        assert isinstance(comm, TcpHubComm)
        received = []
        with pytest.raises(RankLost, match="lost rank 2") as err:
            if met == "gather":
                comm.gather({"r": 0}, keep_late=True)
            else:
                # The closed link reads as ready once its end of file has come.
                select.select([comm._links[1]], [], [], HANG_S)
                comm.check_alive()
        received.append(err.value.received)
        with pytest.raises(RankLost, match="lost rank 2") as err:
            comm.gather({"r": 0}, keep_late=True)
        received.append(err.value.received)
        lost.set()
        wrote: list[Any] = []
        comm.finish("doc 0", lambda *args: wrote.append(args), HANG_S)
        return received, wrote

    first: dict[int, Any] | None = {} if met == "gather" else None
    assert run_ranks(3, body) == [
        (
            [first, None],
            [({0: "doc 0"}, {1, 2}, {1: [{"r": 1}, {"r": "later"}]})],
        ),
        None,
        None,
    ]


def test_lost_s_counts_from_the_first_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 0's `lost_s` reads None before any loss. Rank 0 meets rank 2's loss in
    a barrier with its clock at 3 s, and with its clock at 10 s, after a later
    gather raised the same loss, `lost_s` reads 7.0."""
    clock = [3.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])

    def body(comm: Comm, rank: int) -> Any:
        if rank == 1:
            _learn_of_the_loss(comm)
        if rank != 0:
            _lose_rank2(comm, rank)
            return None
        before = comm.lost_s()
        _lose_rank2(comm, rank)
        clock[0] = 10.0
        with pytest.raises(RankLost, match="lost rank 2"):
            comm.gather(None)
        return before, comm.lost_s()

    assert run_ranks(3, body) == [(None, 7.0), None, None]


def test_finish_after_a_loss_counts_its_wait_from_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 0 meets rank 2's loss with its clock at 0 s, and calls `finish` with a
    timeout of 20 s once its clock reads 16 s, past three quarters of the timeout
    since the loss. Rank 1's doc has come by then, and rank 3 stays alive and
    sends its doc only after rank 0's `write`. Rank 0's wait for docs ended 15 s
    after the loss, so it calls `write` at once, with rank 1's doc, which its
    link already held, and rank 2 gone."""
    clock = [0.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])
    wrote = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 0:
            doc = comm_module._obj_frame("finish", 1, "doc 1")
            flags = socket.MSG_PEEK | socket.MSG_WAITALL
            assert comm._links[0].recv(len(doc), flags) == doc, "no doc 1 came"
            clock[0] = 16.0
            got: list[Any] = []

            def write(
                docs: dict[int, Any], gone: set[int], late: dict[int, Any]
            ) -> None:
                got.append((docs, gone))
                wrote.set()

            comm.finish("doc 0", write, 20)
            return got
        _learn_of_the_loss(comm)
        if rank == 3:
            assert wrote.wait(HANG_S), "rank 0 never wrote"
        return _finish(comm, f"doc {rank}", timeout_s=20)

    assert run_ranks(4, body) == [
        [({0: "doc 0", 1: "doc 1"}, {2})],
        None,
        None,
        None,
    ]


def test_a_peers_finish_after_a_loss_counts_its_wait_from_the_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 learns of rank 2's loss with its clock at 0 s and calls `finish`
    with a timeout of 20 s once its clock reads 25 s, past the timeout since the
    loss. Its wait for rank 0's answer ended 20 s after the loss, so it sends its
    doc and raises `TimeoutError` at once. Rank 0 calls `finish` only then, once
    its link holds rank 1's whole doc, and its `write` gets rank 1's doc and rank
    2 gone. A peer that counted the timeout from its call waited for rank 0's
    answer and got it."""
    clock = [0.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])
    ended = threading.Event()
    doc = comm_module._obj_frame("finish", 1, "doc 1")

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 1:
            _learn_of_the_loss(comm)
            clock[0] = 25.0
            try:
                comm.finish("doc 1", lambda docs, gone, late: None, 20)
            except TimeoutError as err:
                return str(err)
            finally:
                ended.set()
            return "answered"
        # Only a rank 1 that waits for rank 0's answer keeps rank 0 here 2 s.
        ended.wait(2)
        # Rank 1's whole doc is on rank 0's link before rank 0 calls `finish`.
        queued = comm._links[0].recv(len(doc), socket.MSG_PEEK | socket.MSG_WAITALL)
        return queued == doc, _finish(comm, "doc 0", timeout_s=20)

    assert run_ranks(3, body) == [
        (True, ({0: "doc 0", 1: "doc 1"}, {2})),
        "rank 0 sent no done frame within 20 s",
        None,
    ]


@pytest.mark.parametrize(
    ("timeout_s", "called_s", "wrote"),
    [
        pytest.param(20, 14.9, ({0: "doc 0", 1: "doc 1"}, {2}), id="20-at-14.9"),
        pytest.param(20, 15.1, ({0: "doc 0"}, {2}), id="20-at-15.1"),
        pytest.param(8, 5.9, ({0: "doc 0", 1: "doc 1"}, {2}), id="8-at-5.9"),
        pytest.param(8, 6.1, ({0: "doc 0"}, {2}), id="8-at-6.1"),
    ],
)
def test_finish_after_a_loss_ends_once_its_clock_passes_three_quarters_of_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_s: float, called_s: float, wrote: Any
) -> None:
    """Rank 0 meets rank 2's loss with its clock at 0 s and calls `finish` with a
    timeout of 20 s or 8 s once its clock reads `called_s`, past the half of the
    timeout that a rank's waits for its workers after a loss draw from. Rank 1
    sends its doc only once rank 0 waits on its links with time left, or has
    called `write`. Rank 0's wait for docs ends three quarters of the timeout
    after the loss, at 15 s or 6 s, so `write` gets rank 1's doc at 14.9 s and
    5.9 s, and not at 15.1 s and 6.1 s. A wait that ended at half the timeout
    left rank 1's doc at 14.9 s and 5.9 s too, and one that ended 15 s after the
    loss, whatever the timeout, took it at 6.1 s."""
    clock = [0.0]
    monkeypatch.setattr(comm_module, "_now", lambda: clock[0])
    waits, watch = _waits(monkeypatch)

    def body(comm: Comm, rank: int) -> Any:
        _lose_rank2(comm, rank)
        if rank == 2:
            return None
        if rank == 1:
            _learn_of_the_loss(comm)
            assert waits.wait(HANG_S), "rank 0 neither waited nor wrote"
            return _finish(comm, "doc 1", timeout_s=timeout_s)
        watch()
        clock[0] = called_s
        got: list[Any] = []

        def write(docs: dict[int, Any], gone: set[int], late: dict[int, Any]) -> None:
            got.append((docs, gone))
            waits.set()

        comm.finish("doc 0", write, timeout_s)
        return got

    assert run_ranks(3, body) == [[wrote], None, None]


def test_finish_completes_a_frame_a_collective_left_half_read() -> None:
    """Rank 0's gather reads the first half of rank 1's frame and then meets rank
    2's loss. Rank 1 sends the rest and its finish frame in one send, both queued
    before rank 0's finish starts, and rank 0's finish completes the half read
    frame before it reads the finish frame, then sends its own and a done frame."""
    frame = comm_module._obj_frame("gather", 1, "x" * 200)
    half, sent = threading.Event(), threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            comm._partial[1] = _watched(half)
            with pytest.raises(RankLost, match="lost rank 2"):
                comm.gather(None)
            assert sent.wait(HANG_S), "rank 1 never sent the rest"
            return _finish(comm, "doc 0")
        if rank == 1:
            comm._links[0].sendall(frame[: len(frame) // 2])
            _learn_of_the_loss(comm)
            finish = comm_module._obj_frame("finish", 0, "doc 1")
            comm._links[0].sendall(frame[len(frame) // 2 :] + finish)
            sent.set()
            return [read_frame(comm._links[0])[0]["op"] for _ in range(2)]
        assert half.wait(HANG_S), "rank 0 never read the first half"
        comm.close()
        return None

    assert run_ranks(3, body) == [
        ({0: "doc 0", 1: "doc 1"}, {2}),
        ["finish", "done"],
        None,
    ]


def test_a_finish_frame_in_a_collective_loses_its_peer_and_keeps_its_doc() -> None:
    """Rank 1 finishes while rank 0 still gathers, as a rank whose link broke on
    its side alone does. Rank 0's gather raises `RankLost` naming rank 1, as a
    closed link would, and rank 0's finish still hands rank 1's doc to `write`
    long before its deadline."""

    def body(comm: Comm, rank: int) -> Any:
        if rank == 1:
            return _finish(comm, "doc 1")
        with pytest.raises(RankLost, match="lost rank 1"):
            comm.gather(None)
        start = time.monotonic()
        wrote = _finish(comm, "doc 0")
        assert time.monotonic() - start < HANG_S / 2
        return wrote

    assert run_ranks(2, body) == [({0: "doc 0", 1: "doc 1"}, set()), None]


def test_a_peer_waiting_on_rank0_meets_its_finish_as_rank0s_loss() -> None:
    """Rank 0 finishes while rank 1 waits for it in a barrier, as a rank that rank
    0 judged lost on its side alone does. Rank 1's barrier raises `RankLost`
    naming rank 0, and rank 1's finish then hands its doc to rank 0's `write`
    long before rank 0's deadline."""

    def body(comm: Comm, rank: int) -> Any:
        if rank == 0:
            start = time.monotonic()
            got = _finish(comm, "doc 0")
            return got, time.monotonic() - start < HANG_S / 2
        with pytest.raises(RankLost) as err:
            comm.barrier()
        return type(err.value).__name__, str(err.value), _finish(comm, "doc 1")

    assert run_ranks(2, body) == [
        (({0: "doc 0", 1: "doc 1"}, set()), True),
        ("RankLost", "lost rank 0", None),
    ]


@pytest.mark.parametrize("sender", [0, 1])
def test_check_alive_meets_a_finish_frame_as_its_senders_loss(sender: int) -> None:
    """The other rank's finish frame reaches a rank that calls `check_alive`: rank
    1's with a doc longer than the peek of `check_alive`, or rank 0's own. The
    call raises `RankLost` naming the sender, as a closed link would, and rank 0's
    `write` still gets rank 1's doc."""
    doc = "x" * 4096

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == sender:
            return _finish(comm, doc if rank else "doc 0")
        link = comm._links[0]
        assert select.select([link], [], [], HANG_S)[0], "no finish frame came"
        with pytest.raises(RankLost) as err:
            comm.check_alive()
        return str(err.value), _finish(comm, doc if rank else "doc 0")

    wrote: tuple[dict[int, str], set[int]] = ({0: "doc 0", 1: doc}, set())
    expected = {
        0: [wrote, ("lost rank 0", None)],
        1: [("lost rank 1", wrote), None],
    }
    assert run_ranks(2, body) == expected[sender]


def test_a_failed_send_keeps_the_finish_frame_its_peer_left() -> None:
    """Rank 1 sends its finish frame and closes before rank 0 reads it, as a rank
    that finished on a loss only it saw does. Rank 0's send to it then fails on
    the reset, and the read after that failure keeps the frame, so rank 0's
    finish still hands rank 1's doc to `write`, with rank 1 not gone."""
    closed = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 1:
            comm._links[0].sendall(comm_module._obj_frame("finish", 0, "doc 1"))
            comm.close()
            closed.set()
            return None
        assert closed.wait(HANG_S), "rank 1 never closed"
        reset = select.poll()
        reset.register(comm._links[0], 0)
        while True:
            try:
                comm.send("x", 1)
            except RankLost as err:
                return err.lost, _finish(comm, "doc 0")
            # POLLHUP comes once the reset that the send drew has arrived.
            assert reset.poll(HANG_S * 1000), "no reset came"

    assert run_ranks(2, body)[0] == (1, ({0: "doc 0", 1: "doc 1"}, set()))


def test_a_peer_keeps_rank0s_answer_that_its_loss_read_ahead() -> None:
    """Rank 0 finishes with a timeout of 0 while rank 1 still runs, so rank 1's
    link holds rank 0's finish frame and then its done frame when rank 1 next
    waits on rank 0. Rank 1's barrier meets the finish frame as rank 0's loss,
    and the read after it keeps the done frame, so rank 1's finish returns rank
    0's answer at once, though rank 0 then closes without another frame."""
    met = threading.Event()
    frames = encode_frame({"op": "finish", "seq": 0})
    frames += comm_module._obj_frame("done", 0, "answer")

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            answer = comm.finish("doc 0", lambda docs, gone, late: "answer", 0)
            assert met.wait(HANG_S), "rank 1 never met rank 0's finish"
            return answer
        flags = socket.MSG_PEEK | socket.MSG_WAITALL
        queued = comm._links[0].recv(len(frames), flags)
        with pytest.raises(RankLost) as err:
            comm.barrier()
        met.set()
        try:
            got = comm.finish("doc 1", lambda docs, gone, late: None, HANG_S)
        except RankLost as lost:
            got = f"lost rank {lost.lost}"
        return queued == frames, str(err.value), got

    assert run_ranks(2, body) == ["answer", (True, "lost rank 0", "answer")]


def test_a_peer_finishes_rank0s_answer_that_its_loss_read_partway() -> None:
    """Rank 1's link holds rank 0's finish frame and the first 100 bytes of a done
    frame of about 2 KB when rank 1 next waits on rank 0. Rank 1's barrier meets
    the finish frame as rank 0's loss, and the read after it takes the 100 bytes
    and leaves the done frame open, so rank 1's finish reads the rest once rank 0
    sends it and returns the done frame's object."""
    met = threading.Event()
    finish = encode_frame({"op": "finish", "seq": 0})
    done = comm_module._obj_frame("done", 0, "x" * 2000)

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank == 0:
            comm._links[0].sendall(finish + done[:100])
            assert met.wait(HANG_S), "rank 1 never met rank 0's finish"
            comm._links[0].sendall(done[100:])
            return None
        flags = socket.MSG_PEEK | socket.MSG_WAITALL
        queued = comm._links[0].recv(len(finish) + 100, flags)
        with pytest.raises(RankLost) as err:
            comm.barrier()
        met.set()
        try:
            got = comm.finish("doc 1", lambda docs, gone, late: None, HANG_S)
        except RankLost as lost:
            got = f"lost rank {lost.lost}"
        return queued == finish + done[:100], str(err.value), got

    assert run_ranks(2, body) == [None, (True, "lost rank 0", "x" * 2000)]


def test_finish_skips_closed_links_at_once() -> None:
    """With every peer's link closed, rank 0's finish calls `write` with its own
    doc and both peers gone, long before its deadline."""

    def body(comm: Comm, rank: int) -> Any:
        if rank:
            comm.close()
            return None
        with pytest.raises(RankLost):
            comm.barrier()
        start = time.monotonic()
        got = _finish(comm, "doc 0")
        return got, time.monotonic() - start < HANG_S / 2

    assert run_ranks(3, body)[0] == (({0: "doc 0"}, {1, 2}), True)


def test_a_peer_finish_reports_its_broken_link_at_once() -> None:
    def body(comm: Comm, rank: int) -> object:
        if rank == 0:
            return _finish(comm, "doc 0")
        with pytest.raises(RankLost):
            ranks.break_hub_link(comm)
        start = time.monotonic()
        with pytest.raises(RankLost) as err:
            _finish(comm, "doc 1", timeout_s=3 * HANG_S / 4)
        return err.value.lost, str(err.value), time.monotonic() - start < HANG_S / 2

    assert run_ranks(2, body) == [({0: "doc 0"}, {1}), (0, "lost rank 0", True)]


def test_finish_with_timeout_0_returns_at_once_for_a_silent_peer() -> None:
    """Rank 1 stays alive and never finishes, and rank 0's finish with a timeout
    of 0 calls `write` at once with its own doc alone, and rank 1 not gone."""
    done = threading.Event()

    def body(comm: Comm, rank: int) -> Any:
        if rank == 0:
            got = _finish(comm, "doc 0", timeout_s=0)
            done.set()
            return got
        assert done.wait(HANG_S)
        return None

    assert run_ranks(2, body) == [({0: "doc 0"}, set()), None]


@pytest.mark.parametrize(
    ("timeout_s", "ahead_s", "wrote"),
    [
        pytest.param(20, 9.9, ({0: "doc 0", 1: "doc 1"}, set()), id="20-at-9.9"),
        pytest.param(20, 10.1, ({0: "doc 0"}, set()), id="20-at-10.1"),
        pytest.param(8, 3.9, ({0: "doc 0", 1: "doc 1"}, set()), id="8-at-3.9"),
        pytest.param(8, 4.1, ({0: "doc 0"}, set()), id="8-at-4.1"),
    ],
)
def test_finish_ends_once_its_clock_passes_half_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_s: float, ahead_s: float, wrote: Any
) -> None:
    """Rank 0's clock reads `ahead_s` past the start of its finish, whose timeout
    is 20 s or 8 s, and rank 1 finishes only once rank 0 waits on its links with
    time left or has called `write`. Rank 0's wait for docs ends at half the
    timeout, so `write` gets rank 1's doc at 9.9 s and 3.9 s, and not at 10.1 s
    and 4.1 s, where rank 1 then returns at rank 0's done frame. A wait that
    ended 10 s after the start, whatever the timeout, took rank 1's doc at
    4.1 s."""
    _clock_jumps(monkeypatch, ahead_s)
    waits, watch = _waits(monkeypatch)

    def body(comm: Comm, rank: int) -> Any:
        if rank == 0:
            watch()
            got = _finish(comm, "doc 0", timeout_s=timeout_s)
            waits.set()
            return got
        assert waits.wait(HANG_S), "rank 0 neither waited nor wrote"
        return _finish(comm, "doc 1", timeout_s=timeout_s)

    assert run_ranks(2, body) == [wrote, None]


class _Ticks:
    """The clock of `finish` for every rank thread: it reads `t`, which only the
    test moves, and counts each thread's readings."""

    def __init__(self) -> None:
        self.t = 0.0
        self.reads: Counter[int] = Counter()
        self.moved = threading.Condition()

    def now(self) -> float:
        with self.moved:
            self.reads[threading.get_ident()] += 1
            self.moved.notify_all()
            return self.t

    def wait(self, ready: Callable[[], bool]) -> None:
        with self.moved:
            assert self.moved.wait_for(ready, HANG_S), "no rank read the clock"


def _whole(got: threading.Event) -> comm_module.PartialFrame:
    """Return a frame reader that sets `got` once it returns a whole frame."""

    class Whole(comm_module.PartialFrame):
        def read(self, sock: socket.socket) -> Any:
            frame = super().read(sock)
            if frame is not None:
                got.set()
            return frame

    return Whole()


def test_a_prompt_peer_gets_rank0s_answer_past_a_silent_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ranks 0 and 1 call `finish` together with a timeout of 20 s, rank 2 stays
    alive and silent, and rank 0's `write` takes 0.3 s. Once rank 0 holds rank 1's
    doc, rank 2's thread moves the clock of `finish` on, to 10.5 s and then
    20.5 s, until rank 0 stops waiting, and pokes rank 0 with a stale frame at
    each step, so rank 0 reads the clock as a timer would wake it. Rank 0's
    `write` moves the clock 0.3 s on and pokes rank 1 the same way before rank
    0's done frame goes. Rank 0 stops waiting at half its timeout, so rank 1
    still gets the answer."""
    clock = _Ticks()
    monkeypatch.setattr(comm_module, "_now", clock.now)
    poke = comm_module._obj_frame("gather", 1, "stale")
    idents: dict[int, int] = {}
    holds_doc1 = threading.Event()
    wrote: list[bool] = []
    stopped = threading.Event()

    def reads(rank: int) -> int:
        return clock.reads[idents[rank]] if rank in idents else 0

    def moved_on(before: int) -> Callable[[], bool]:
        # Rank 0 read the clock again since `before` readings, or it wrote.
        return lambda: reads(0) > before or bool(wrote)

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        idents[rank] = threading.get_ident()
        if rank == 0:
            comm._partial[1] = _whole(holds_doc1)

            def write(
                docs: dict[int, Any], gone: set[int], late: dict[int, Any]
            ) -> Any:
                with clock.moved:
                    clock.t += 0.3
                    wrote.append(True)
                    clock.moved.notify_all()
                comm._links[0].sendall(poke)
                return {"docs": sorted(docs), "gone": sorted(gone)}

            got = comm.finish("doc 0", write, 20)
            # A poke on a link that rank 0 closed fails with EPIPE, so rank 0
            # keeps its links open until rank 2 stops poking.
            assert stopped.wait(HANG_S), "rank 2 never stopped poking"
            return got
        if rank == 1:
            try:
                return comm.finish("doc 1", lambda docs, gone, late: None, 20)
            except TimeoutError as err:
                return str(err)
        try:
            assert holds_doc1.wait(HANG_S), "rank 0 never read rank 1's doc"
            # Rank 1 reads the clock once more after it sent its doc.
            clock.wait(lambda: reads(1) >= 2)
            for t in (10.5, 20.5):
                with clock.moved:
                    clock.t = t
                # The first poke makes rank 0 read the clock at `t`. The second then
                # shows whether rank 0 still waits, by another reading, or wrote.
                for _ in range(2):
                    before = reads(0)
                    comm._links[0].sendall(poke)
                    clock.wait(moved_on(before))
                if wrote:
                    break
            return None
        finally:
            stopped.set()

    answer = {"docs": [0, 1], "gone": []}
    assert run_ranks(3, body) == [answer, answer, None]


def test_finish_looks_once_past_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 stays alive and never finishes. Rank 0 calls `finish` with a timeout
    of 20 s, and once its clock reads past half of it, each later reading puts
    one more stale frame on rank 1's link before it returns, as a peer that keeps
    sending does, up to 20 frames. Rank 0 reads the one frame that its link held
    when it looked after the deadline, then calls `write` with its own doc alone
    and no rank gone."""
    stale = comm_module._obj_frame("gather", 1, "stale")
    links: dict[int, socket.socket] = {}
    sent: list[int] = []
    linked, wrote = threading.Event(), threading.Event()
    readings = itertools.count()

    def now() -> float:
        if next(readings) == 0:
            return 0.0
        if len(sent) < 20:
            links[1].sendall(stale)
            sent.append(1)
            # The frame is on rank 0's side of the link before the clock answers.
            select.select([links[0]], [], [], HANG_S)
        return 11.0

    monkeypatch.setattr(comm_module, "_now", now)

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        links[rank] = comm._links[0]
        if rank == 1:
            linked.set()
            assert wrote.wait(HANG_S), "rank 0 never wrote"
            return None
        assert linked.wait(HANG_S)
        got: list[Any] = []

        def write(docs: dict[int, Any], gone: set[int], late: dict[int, Any]) -> None:
            got.append((docs, gone, len(sent)))
            wrote.set()

        comm.finish("doc 0", write, 20)
        return got

    assert run_ranks(2, body) == [[({0: "doc 0"}, set(), 1)], None]


@pytest.mark.parametrize("waiter", [0, 1])
def test_finish_ends_at_its_deadline_on_a_frame_partway_in(
    monkeypatch: pytest.MonkeyPatch, waiter: int
) -> None:
    """The other rank sends half its finish or done frame and stops, and the
    waiting rank's clock passes the timeout of 20 s once it has read that half:
    rank 0 calls `write` without rank 1's doc and with rank 1 not gone, and rank
    1 raises `TimeoutError`."""
    half, done = threading.Event(), threading.Event()
    sent = {
        0: comm_module._obj_frame("finish", 0, "doc 1"),
        1: encode_frame({"op": "done", "seq": 0}),
    }[waiter]
    monkeypatch.setattr(comm_module, "_now", lambda: 21.0 if half.is_set() else 0.0)

    def body(comm: Comm, rank: int) -> Any:
        assert isinstance(comm, TcpHubComm)
        if rank != waiter:
            comm._links[0].sendall(sent[: len(sent) // 2])
            assert done.wait(HANG_S)
            return None
        comm._partial[1 - rank] = _watched(half)
        try:
            return _finish(comm, f"doc {rank}", timeout_s=20)
        except TimeoutError as err:
            return str(err)
        finally:
            done.set()

    assert (
        run_ranks(2, body)[waiter]
        == {
            0: ({0: "doc 0"}, set()),
            1: "rank 0 sent no done frame within 20 s",
        }[waiter]
    )


@pytest.mark.parametrize(
    ("timeout_s", "ahead_s", "got"),
    [
        pytest.param(20, 19.9, {"docs": [0, 1]}, id="20-at-19.9"),
        pytest.param(
            20, 20.1, "rank 0 sent no done frame within 20 s", id="20-at-20.1"
        ),
        pytest.param(8, 7.9, {"docs": [0, 1]}, id="8-at-7.9"),
        pytest.param(8, 8.1, "rank 0 sent no done frame within 8 s", id="8-at-8.1"),
    ],
)
def test_a_peer_finish_ends_once_its_clock_passes_the_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_s: float, ahead_s: float, got: Any
) -> None:
    """Rank 1's clock reads `ahead_s` past the start of its finish, whose timeout
    is 20 s or 8 s, and rank 0 finishes with the same timeout only once rank 1
    waits on its link with time left or its finish has ended. Rank 1 waits for
    rank 0's answer until its timeout, so it returns the answer at 19.9 s and
    7.9 s, and raises `TimeoutError` at 20.1 s and 8.1 s, while rank 0's `write`
    gets both docs either way. A wait that ended 20 s after the start, whatever
    the timeout, returned the answer at 8.1 s."""
    _clock_jumps(monkeypatch, ahead_s)
    waits, watch = _waits(monkeypatch)

    def body(comm: Comm, rank: int) -> Any:
        if rank == 0:
            assert waits.wait(HANG_S), "rank 1 neither waited nor ended"
            return comm.finish(
                "doc 0", lambda docs, gone, late: {"docs": sorted(docs)}, timeout_s
            )
        watch()
        try:
            return comm.finish("doc 1", lambda docs, gone, late: None, timeout_s)
        except TimeoutError as err:
            return str(err)
        finally:
            waits.set()

    assert run_ranks(2, body) == [{"docs": [0, 1]}, got]


def test_a_peer_finish_raises_rank_lost_when_rank0_closes_without_done() -> None:
    """Rank 0 closes its links without finishing, as a rank 0 that dies does, and
    rank 1's finish raises `RankLost` naming rank 0 at the EOF, since no answer
    came."""

    def body(comm: Comm, rank: int) -> Any:
        if rank == 0:
            comm.close()
            return None
        with pytest.raises(RankLost) as err:
            _finish(comm, "doc 1")
        return err.value.lost, str(err.value)

    assert run_ranks(2, body) == [None, (0, "lost rank 0")]


@pytest.mark.parametrize(("rdzv_s", "wait_s"), [("300", 20.0), ("5", 5.0)])
def test_finish_waits_the_rdzv_timeout_at_most_20_s(
    monkeypatch: pytest.MonkeyPatch, rdzv_s: str, wait_s: float
) -> None:
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", rdzv_s)
    assert comm_module.finish_timeout_s() == wait_s
