# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Collectives and rank 0 point-to-point messages between the ranks of a job: the
`Comm` protocol, `LocalComm` for a world of one, `TcpHubComm`, where every peer holds
one TCP connection to rank 0 over a length-prefixed JSON frame codec, `RankLost`,
which every surviving rank raises when one is gone, and `CollectiveMismatch`, which
every rank raises when the ranks call collectives in different orders."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import math
import os
import random
import resource
import select
import selectors
import socket
import struct
import sys
import threading
import time
from array import array
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, TypeVar, cast

from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import ErrorKind, PrismError, ScenarioError, fd_exhaustion

T = TypeVar("T")

_PREFIX = struct.Struct("!II")
_RETRY_S = 0.05
_RETRY_MAX_S = 1.0
# One connect into a firewall that drops SYNs otherwise blocks about 127 s under
# Linux's default tcp_syn_retries of 6 (tcp(7)).
_ATTEMPT_S = 5.0
# check_alive peeks this far, past the op that starts the header of every frame.
_PEEK_BYTES = 512
# A hello is about 40 bytes, so the join drops a connection whose first frame claims
# more before it allocates for it, as a port probe's first bytes read as a length do.
_HELLO_BYTES = 256
# A frame's buffer starts at most this big and doubles as bytes arrive, so a length
# read from a peer allocates no more than twice what the peer sent.
_CHUNK_BYTES = 1 << 20
# Rank 0's abort, finish, or done frames to every peer share one deadline this far
# out, so a peer that stops reading delays rank 0 by at most this much each time.
_ABORT_S = 1.0
# The most seconds `finish` waits, so the end of a run fits inside the 30 s that
# `prism launch` gives the other ranks once one fails (`--grace-s`).
FINISH_CAP_S = 20.0
# The clock of the deadline of `finish`, read through the module so a test can move
# it.
_now = time.monotonic
# The message of a rank that rank 0 refused because its hello named another job.
_REFUSED = (
    "rank 0 refused this rank for a job token mismatch: rank 0 runs another job on "
    "this port; set PRISM_RDZV or PRISM_PORT to a port no other job uses"
)


class RankLost(ScenarioError):
    """A rank of the job is gone: it never joined, or its connection closed, reset,
    or failed its keepalive probes. Kind `rank_lost`, exit 4. `lost` and `rank` hold
    its id, and the message defaults to `lost rank <id>`. When it ended a barrier
    or gather of rank 0, `received` holds the object of each peer's whole frame
    that the barrier or gather had read, by rank, and it is None otherwise, as on
    any other rank or on a comm that an earlier loss broke."""

    def __init__(self, lost: int, message: str | None = None) -> None:
        super().__init__(ErrorKind.RANK_LOST, message or f"lost rank {lost}", lost)
        self.lost = lost
        self.received: dict[int, Any] | None = None


class CollectiveMismatch(RankLost):
    """The ranks called collectives in different orders: a frame named another
    collective, or the same one at another sequence number, than the one this rank
    was in. Kind `internal`, exit 70, since only a bug in a scenario or the runner
    puts ranks out of step. `lost` holds the rank other than 0 whose frames
    differed from rank 0's, and `rank` the rank whose failure put the ranks out of
    step, None when the comm cannot tell. It is a `RankLost`, since no later
    collective can pair, so a caller ends the run as it would after a lost rank."""

    _exit_code = 70

    def __init__(self, lost: int, message: str, rank: int | None = None) -> None:
        PrismError.__init__(self, ErrorKind.INTERNAL, message, rank)
        self.lost = lost
        self.received = None


class Comm(Protocol):
    """Collectives that every rank of a job calls in the same order. Above one rank,
    each method raises `RankLost` (kind `rank_lost`) when a rank is gone, and its
    subclass `CollectiveMismatch` (kind `internal`) when the ranks called
    collectives in different orders."""

    def barrier(self, timeout_s: float | None = None) -> None:
        """Return once every rank has entered `barrier`. Raises `TimeoutError`
        when `timeout_s` seconds pass first on a rank that waits for another."""

    def gather(self, obj: T, keep_late: bool = False) -> list[T] | None:
        """Return every rank's `obj` in rank order on rank 0, and None elsewhere.
        Each entry, rank 0's own included, is a copy of `obj` as the wire delivers
        it, so a later change to an `obj` never shows in the result. With
        `keep_late`, a peer's `obj` that rank 0 reads only in `finish`, as after a
        loss ended rank 0's collectives, reaches `finish`'s `write`. Raises
        `TypeError` when `obj` is neither JSON nor an `array("q")`."""

    def broadcast(self, obj: T | None) -> T:
        """Return rank 0's `obj` on every rank. Other ranks' `obj` is ignored."""

    def scatter(self, objs: Sequence[T] | None) -> T:
        """Return entry r of rank 0's `objs` on rank r. Rank 0 passes one entry
        per rank. Other ranks' `objs` values are ignored."""

    def send(self, obj: object, peer: int) -> None:
        """Send `obj` to rank `peer` alone. Rank 0 sends to any peer, and a peer sends
        only to rank 0. Ranks that take no part go on to the next collective."""

    def recv(self, peer: int) -> Any:
        """Return the next `obj` that rank `peer` sent to this rank."""

    def check_alive(self) -> None:
        """Return at once, and raise `RankLost` when a rank is gone. It is no
        collective, so a rank may call it any number of times, as between the
        tries of a wait on another rank."""

    def lost_s(self) -> float | None:
        """Return how many seconds ago this rank first met a lost rank or a
        collective mismatch, or None when it has met neither."""

    def finish(
        self,
        doc: object,
        write: Callable[[dict[int, Any], set[int], dict[int, list[Any]]], object],
        timeout_s: float,
    ) -> Any:
        """Hand `doc` to rank 0 as this rank's last call before `close`, also on a
        comm that a loss or a collective mismatch broke, and return rank 0's answer.
        Its waits count `timeout_s` from the first loss this rank met, as `lost_s`
        gives it, or else from the call. Rank 0 waits at most half of `timeout_s`,
        or three quarters after a loss, for every other rank's `doc`, takes each
        `doc` that its links already hold, then calls `write` once with each `doc`
        that arrived, by job rank, its own included, each a copy as the wire
        delivers it, the set of ranks whose link closed before their `doc` arrived,
        and by job rank the `obj` of each peer's `gather` with `keep_late` that it
        read only in this wait, in the order read, and returns what `write`
        returned. Every other rank returns a copy of what rank 0's `write`
        returned, as the wire delivers it, so it returns only after that call. It
        raises `RankLost` naming rank 0 when rank 0's link closes first, and
        `TimeoutError` when `timeout_s` seconds pass first. So a rank that calls
        `finish` with rank 0 gets the answer when `write` returns within the rest of
        `timeout_s`. Raises `TypeError` when `doc`, or on rank 0 what `write`
        returns, is neither JSON nor an `array("q")`, and on rank 0 what `write`
        raises."""

    def close(self) -> None:
        """Release the sockets. No collective may follow."""


class LocalComm:
    """The `Comm` of a world of one rank. It opens no socket, but `gather` copies
    its object through the wire format, as `TcpHubComm` does."""

    def barrier(self, timeout_s: float | None = None) -> None:
        pass

    def gather(self, obj: T, keep_late: bool = False) -> list[T]:
        return [_wire_copy(obj)]

    def broadcast(self, obj: T | None) -> T:
        return cast(T, obj)

    def scatter(self, objs: Sequence[T] | None) -> T:
        assert objs is not None
        return objs[0]

    def send(self, obj: object, peer: int) -> None:
        raise ValueError(f"a world of one rank has no rank {peer}")

    def recv(self, peer: int) -> Any:
        raise ValueError(f"a world of one rank has no rank {peer}")

    def check_alive(self) -> None:
        pass

    def lost_s(self) -> float | None:
        return None

    def finish(
        self,
        doc: object,
        write: Callable[[dict[int, Any], set[int], dict[int, list[Any]]], object],
        timeout_s: float,
    ) -> Any:
        return write({0: _wire_copy(doc)}, set(), {})

    def close(self) -> None:
        pass


def encode_frame(header: dict[str, Any], payload: array[int] | None = None) -> bytes:
    """Return one frame: a `!II` prefix with the byte lengths of the JSON header and
    of the payload, the header as UTF-8 JSON, then `payload`, an `array("q")`, as
    little-endian int64. Raises `TypeError` when `json.dumps` rejects `header`."""
    body = json.dumps(header, separators=(",", ":")).encode()
    if payload is None:
        data = b""
    elif sys.byteorder == "big":
        swapped = array("q", payload)
        swapped.byteswap()
        data = swapped.tobytes()
    else:
        data = payload.tobytes()
    return _PREFIX.pack(len(body), len(data)) + body + data


def read_frame(
    sock: socket.socket, deadline: float | None = None
) -> tuple[dict[str, Any], array[int]]:
    """Read one `encode_frame` frame from `sock` and return its header and payload.
    The payload is an empty `array("q")` when the frame has none. Raises `EOFError`
    when the connection closes before the frame ends. `deadline`, a
    `time.monotonic()` instant, bounds the whole frame, however its bytes arrive:
    `TimeoutError` once it passes before the last byte, and the socket's timeout
    is restored either way. The buffer grows as the bytes arrive, so the lengths
    in the prefix allocate at most twice what the peer sent, or 1 MiB."""
    before = sock.gettimeout()
    try:
        json_len, payload_len = _PREFIX.unpack(
            _recv_exact(sock, _PREFIX.size, deadline)
        )
        return _decode(_recv_exact(sock, json_len + payload_len, deadline), json_len)
    finally:
        if deadline is not None:
            sock.settimeout(before)


def send_frame(
    sock: socket.socket, frame: bytes, deadline: float | None = None
) -> None:
    """Send all of `frame` on `sock`. `deadline`, a `time.monotonic()` instant,
    bounds the whole frame, however its bytes go: `TimeoutError` once it passes
    before the last byte leaves, even while the peer reads a little at a time, and
    the socket's timeout is restored either way. Bytes that fit the socket buffer
    still go after the deadline, so a small frame to a reading peer never fails
    for a deadline already spent. Without a deadline it waits as long as the
    connection lives. Raises `OSError` when the connection fails."""
    if deadline is None:
        sock.sendall(frame)
        return
    before = sock.gettimeout()
    view = memoryview(frame)
    try:
        # A socket with a timeout sends nothing until poll(2) reports it writable,
        # which Linux does for TCP only once a third of the send buffer is free
        # (sk_stream_is_writeable), so what fits goes first without a wait.
        sock.settimeout(0.0)
        try:
            sent = sock.send(view)
        except BlockingIOError:
            sent = 0
        if sent < len(view):
            # The timeout bounds the whole sendall, not each send within it
            # (socket.sendall in the Python docs, since 3.5).
            sock.settimeout(max(deadline - time.monotonic(), 0.0))
            sock.sendall(view[sent:])
    except BlockingIOError:
        raise TimeoutError("the frame did not fit by the deadline") from None
    finally:
        sock.settimeout(before)


def _decode(body: bytearray, json_len: int) -> tuple[dict[str, Any], array[int]]:
    # The header and payload of a frame from the bytes after its prefix.
    view = memoryview(body)
    header = json.loads(view[:json_len].tobytes())
    payload = array("q")
    payload.frombytes(view[json_len:])
    if sys.byteorder == "big":
        payload.byteswap()
    return header, payload


class PartialFrame:
    """One frame read a piece at a time, never past its end, so rank 0 keeps
    watching every connection, in a collective or the join, while a frame arrives
    on one. `limit` caps the bytes after the prefix."""

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit
        self._buf = bytearray(_PREFIX.size)
        self._got = 0
        self._want = _PREFIX.size
        self._json_len: int | None = None

    @property
    def started(self) -> bool:
        """Whether `read` has taken any byte of the frame."""
        return self._got > 0 or self._json_len is not None

    def read(self, sock: socket.socket) -> tuple[dict[str, Any], array[int]] | None:
        """Read what `sock` holds of the frame without blocking, and return the
        frame once its last byte is in, else None. Raises `EOFError` when the
        connection closes first, `OSError` when it fails, and `ValueError` when
        the prefix claims more than `limit` bytes, before any is allocated."""
        while True:
            if self._got == self._want:
                if self._json_len is not None:
                    return _decode(self._buf, self._json_len)
                self._json_len, payload_len = _PREFIX.unpack(self._buf)
                self._want = self._json_len + payload_len
                if self._limit is not None and self._want > self._limit:
                    raise ValueError(
                        f"a frame of {self._want} bytes passes the limit of "
                        f"{self._limit}"
                    )
                self._buf = bytearray(min(self._want, _CHUNK_BYTES))
                self._got = 0
                continue
            _grow(self._buf, self._got, self._want)
            try:
                k = sock.recv_into(
                    memoryview(self._buf)[self._got :], 0, socket.MSG_DONTWAIT
                )
            except BlockingIOError:
                return None
            if k == 0:
                raise EOFError(f"connection closed {self._got} bytes into a read")
            self._got += k


def _grow(buf: bytearray, got: int, want: int) -> None:
    # Double a full buffer, up to the frame's `want` bytes.
    if got == len(buf):
        buf.extend(bytes(min(want, 2 * len(buf)) - len(buf)))


def _recv_exact(sock: socket.socket, n: int, deadline: float | None) -> bytearray:
    buf = bytearray(min(n, _CHUNK_BYTES))
    got = 0
    while got < n:
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"{got} of {n} bytes arrived by the deadline")
            sock.settimeout(left)
        _grow(buf, got, n)
        k = sock.recv_into(memoryview(buf)[got:])
        if k == 0:
            raise EOFError(f"connection closed {got} bytes into a {n} byte read")
        got += k
    return buf


def _obj_frame(op: str, seq: int, obj: object, keep_late: bool = False) -> bytes:
    # An int64 array rides as the payload, so latency arrays skip JSON. A frame
    # without "obj" carries its object there. The op leads the header, which
    # `_starts_an_end` reads.
    header: dict[str, Any] = {"op": op, "seq": seq}
    if keep_late:
        header["keep_late"] = True
    if isinstance(obj, array) and obj.typecode == "q":
        return encode_frame(header, obj)
    return encode_frame({**header, "obj": obj})


def _wire_copy(obj: T) -> T:
    """Return `obj` as `_obj_frame` and `read_frame` deliver it to another rank: a
    new equal `array("q")`, or else a JSON round trip, so a tuple comes back as a
    list. Raises `TypeError` when `obj` is neither JSON nor an `array("q")`."""
    if isinstance(obj, array) and obj.typecode == "q":
        return cast(T, array("q", obj))
    return cast(T, json.loads(json.dumps(obj)))


class TcpHubComm:
    """The `Comm` of a world above one rank. Every peer holds one TCP connection to
    rank 0, and rank 0 serves all of them from its own thread. Each rank makes its
    selector at the join and keeps it until `close`, so no collective opens a
    descriptor or starts a thread or a process.

    Objects cross the wire as JSON, so a tuple arrives as a list, except an
    `array("q")`, which arrives as an equal `array("q")`.

    Every frame names its collective and the sender's count of collectives so
    far, so a rank that reads a frame of another collective, or of the same one at
    another count, raises `CollectiveMismatch`. That rank first sends an abort
    frame that carries the mismatch: rank 0 to every peer, and a peer to rank 0,
    which passes it on to every other peer. A rank waiting in a collective, the
    one whose frame differed included, then raises the same `CollectiveMismatch`,
    and so does every later collective on every rank, so no rank waits for a frame
    that the mismatch consumed. Ranks out of step whose waits cross no frame are
    not caught: rank 0 collecting in a barrier or gather while a peer waits on
    rank 0 in a broadcast, scatter, or recv waits as long as both links live.

    A lost rank raises `RankLost` (kind `rank_lost`) on every survivor. After the
    join a collective waits as long as every link is alive, however long a rank
    stays silent or leaves this rank's frames unread, and only `barrier` takes a
    deadline, which bounds its sends as well as its receives. A link is lost when it
    closes or resets, or when its host stops answering TCP keepalive probes, which fails
    an idle link within 60 s. A link holding data the dead host never acknowledged fails
    by TCP retransmission timeouts instead, after minutes (docs/timing-protocol.md).
    Rank 0 first sends every other peer an abort frame naming the lost rank, all within
    1 s, so a peer that stops reading cannot hold rank 0 there. From then on every
    collective on that rank raises `RankLost` naming the same rank at once, and only
    `finish` still crosses a link.

    While rank 0 receives in a collective, it keeps watching every link, those of
    the ranks that already arrived or are partway through a frame included, so one
    that closes is lost at once. A link that holds a frame for a later collective
    is watched again only in that collective. A send without a deadline waits as
    long as its link lives, however long the peer leaves the frame unread, and
    watches no other link meanwhile. A peer must close only after a collective that
    waits for rank 0, such as a barrier, a broadcast or a scatter, or after `finish`;
    one that closes while rank 0 still collects counts as lost. A finish frame counts
    the same way: a rank that meets one in a collective or in `check_alive` counts its
    sender as lost.
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        rdzv: tuple[str, int],
        timeout_s: float,
        job_token: str | None = None,
    ) -> None:
        """Connect rank `rank` of `world_size` to the hub. `timeout_s` bounds only
        this join. Rank 0 listens on port `rdzv[1]` of every interface and waits
        `timeout_s` seconds for the `world_size - 1` peers. A peer looks up the host in
        `rdzv` until it resolves, then dials its addresses, for up to `timeout_s`
        seconds. It waits a random time of up to 50 ms between attempts at first. The
        bound doubles after each failed attempt up to 1 s. A slow lookup can end the
        join after `timeout_s` because `getaddrinfo` takes no timeout. Before it listens,
        rank 0 raises its soft `RLIMIT_NOFILE` as needed to `world_size` above the
        process's soft limit before its first `raise_fd_limit` call, capped at the hard
        limit.

        Raises `ContextConflict` (kind `context_conflict`) on rank 0 when the hard
        `RLIMIT_NOFILE` is below `world_size + 16`, and when rank 0 cannot bind the port
        for a reason other than ENOBUFS or ENOMEM, with the message `rank 0 cannot
        listen on port <port>: <reason>; set PRISM_RDZV or PRISM_PORT to a free port`.
        Raises `RankLost` on rank 0 naming the lowest peer still missing once its clock
        passes the deadline, and on a peer with `lost` 0 and the message `cannot reach
        rank 0 at <host>:<port>: <reason>`. Any other `OSError` that ends rank 0's join,
        such as an EMFILE as it opens its listener or its selector, an ENOBUFS or
        ENOMEM on its IPv4 listener, or an ETIMEDOUT from the OS, raises `ScenarioError`
        (kind `scenario_error`) on rank 0 as `rank 0 cannot join its peers: <reason>`,
        with the words of `errors.fd_exhaustion` for an EMFILE or ENFILE. A failed
        `getrlimit` or `setrlimit` raises the same `ScenarioError`, with the call in its
        reason. A failed close at the end of rank 0's join becomes a note of the error
        that ended the join, or that `ScenarioError` when no error did.

        A peer's hello carries a digest of `job_token`, and rank 0 drops a connection
        whose first frame is no hello of its own `job_token` naming a rank it still
        waits for, so a rank of another job on the same port is refused, not
        joined: rank 0 sends it an abort frame that marks the refusal, and its next
        call raises `RankLost` naming rank 0 and the job token mismatch. Rank 0
        drops a connection whose frame claims more than 256 bytes before reading
        it, so a port probe never stalls the join or allocates for a length it made
        up. A peer raises `RankLost` when its hello send fails, as on a reset or a
        timeout.

        Rank 0 tries IPv4 when its IPv6 listener fails with ENOBUFS or ENOMEM, retries
        accept after pending network errors or an aborted connection, and closes its
        listener and selector when the join ends. Each rank then makes the selector it
        keeps until `close` and registers every link. Rank 0's selector holds one
        descriptor, and a peer's polls its one link and holds none. If setting
        `TCP_NODELAY` or setting up keepalive fails, the peer closes its link and
        raises `ScenarioError` naming its rank and the step that failed. A failed close
        becomes a note of that error.
        """
        self._rank = rank
        self._seq = 0
        self._lost_rank: int | None = None
        # The `_now` reading at which this rank first met a loss or a mismatch.
        self._lost_at: float | None = None
        # The words of the collective mismatch that broke the comm, if one did.
        self._desync: str | None = None
        # Rank 0 holds one link per peer, in rank order from rank 1. A peer holds
        # one link, to rank 0.
        deadline = time.monotonic() + timeout_s
        # A digest keeps the hello within its cap whatever the token's length.
        job = None
        if job_token is not None:
            job = hashlib.sha256(job_token.encode()).hexdigest()[:16]
        if rank == 0:
            raise_fd_limit(
                world_size,
                0,
                f"rank 0 of {world_size} ranks",
                "rank 0 cannot join its peers",
            )
            self._links = _accept(rdzv[1], world_size - 1, timeout_s, job)
        else:
            self._links = [_dial(rank, rdzv, timeout_s)]
        self._poll = select.poll()
        self._peer_at = {
            link.fileno(): p if rank == 0 else 0
            for p, link in enumerate(self._links, 1)
        }
        # The frame each link is partway through, by the rank at its other end,
        # kept across a collective that a loss ended, so `finish` reads on from it.
        self._partial = {p: PartialFrame() for p in self._peer_at.values()}
        # The object of each finish or done frame that a read before `finish` met,
        # by the frame's op and the rank that sent it, so `finish` still hands on
        # a peer's doc or returns rank 0's answer.
        self._ends: dict[tuple[str, int], Any] = {}
        if rank != 0:
            hello = {"op": "hello", "seq": 0, "obj": rank, "job": job}
            try:
                send_frame(self._links[0], encode_frame(hello), deadline)
            except OSError:
                # The link still has the dial's timeout, and Python waits up to a
                # socket's timeout for a byte before each recv, MSG_DONTWAIT or not
                # (CPython Modules/socketmodule.c, sock_call_ex), so the read in
                # `_lost` could hold the join past its deadline.
                self._links[0].setblocking(False)
                raise self._lost(0) from None
            try:
                _keep_alive(self._links[0])
            except OSError as err:
                failure = _join_error(rank, err, "keepalive setup")
                _close_in_join(self._links[0], failure)
                raise failure from err
        for link in self._links:
            self._poll.register(link, select.POLLIN)

        selector: selectors.BaseSelector | None = None
        try:
            # poll(2) holds no descriptor. epoll(7) scales to rank 0's many links.
            selector = (
                selectors.DefaultSelector() if rank == 0 else selectors.PollSelector()
            )
            for link in self._links:
                selector.register(
                    link, selectors.EVENT_READ, self._peer_at[link.fileno()]
                )
        except OSError as err:
            failure = _join_error(rank, err)
            if selector is not None:
                _close_in_join(selector, failure)
            for link in self._links:
                _close_in_join(link, failure)
            raise failure from err
        self._selector = selector
        self._muted: dict[int, socket.socket] = {}

    def barrier(self, timeout_s: float | None = None) -> None:
        """Return once every rank has entered `barrier`. Each peer sends an arrive
        frame, and rank 0 sends every peer a release frame after the last arrival.
        Raises `TimeoutError` when `timeout_s` seconds pass before the last arrival
        on rank 0 or before the release on a peer. The `timeout_s` from entry
        bounds the whole wait, sends included, so a rank that sends part of a frame
        and stops, or stops reading while this rank sends, times out as a silent
        one does. The wait may end partway into a frame, so after it every later call
        but `close` raises `RankLost` at once, naming the rank waited for: on rank 0 the
        lowest rank missing, to which rank 0 first sends every other peer an abort
        frame, and on a peer rank 0."""
        seq = self._next_seq()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        if self._rank == 0:
            self._collect("arrive", seq, deadline)
            self._send_each(encode_frame({"op": "release", "seq": seq}), deadline)
            return
        self._send(0, encode_frame({"op": "arrive", "seq": seq}), deadline)
        try:
            self._receive(0, "release", seq, deadline)
        except TimeoutError:
            self._break(0)
            raise TimeoutError("rank 0 sent no release") from None

    def gather(self, obj: T, keep_late: bool = False) -> list[T] | None:
        """Return every rank's `obj` in rank order on rank 0, and None elsewhere.
        Each entry, rank 0's own included, is a copy of `obj` as the wire delivers
        it. With `keep_late`, a peer's frame says so, and rank 0's `finish` keeps
        it when it reads it there. Raises `TypeError` when `obj` is neither JSON
        nor an `array("q")`."""
        seq = self._next_seq()
        if self._rank != 0:
            self._send(0, _obj_frame("gather", seq, obj, keep_late))
            return None
        return [_wire_copy(obj), *self._collect("gather", seq)]

    def broadcast(self, obj: T | None) -> T:
        """Return rank 0's `obj` on every rank. Raises `TypeError` on rank 0 when
        `obj` is neither JSON nor an `array("q")`."""
        seq = self._next_seq()
        if self._rank == 0:
            self._send_each(_obj_frame("bcast", seq, obj))
            return cast(T, obj)
        return cast(T, self._receive(0, "bcast", seq))

    def scatter(self, objs: Sequence[T] | None) -> T:
        """Return entry r of rank 0's `objs` on rank r. Rank 0 passes one entry
        per rank and raises `TypeError` before any send when an entry is neither
        JSON nor an `array("q")`. Other ranks' `objs` values are ignored."""
        seq = self._next_seq()
        if self._rank == 0:
            assert objs is not None and len(objs) == len(self._links) + 1
            frames = [_obj_frame("scatter", seq, entry) for entry in objs]
            for peer in range(1, len(frames)):
                self._send(peer, frames[peer])
            return objs[0]
        return cast(T, self._receive(0, "scatter", seq))

    def send(self, obj: object, peer: int) -> None:
        """Send `obj` to rank `peer`: any peer from rank 0, and only rank 0 from a
        peer. Raises `TypeError` when `obj` is neither JSON nor an `array("q")`."""
        # The frame reuses the last collective's seq without advancing it, so ranks
        # that take no part stay in step for the next collective.
        self._send(peer, _obj_frame("p2p", self._seq, obj))

    def recv(self, peer: int) -> Any:
        """Return the next `obj` that rank `peer` sent. A frame sent after another
        collective than this rank's last raises `CollectiveMismatch`."""
        return self._receive(peer, "p2p", self._seq)

    def check_alive(self) -> None:
        """Return at once when every link is open, and raise `RankLost` naming the
        lost rank, as a collective would, when one has closed or failed, its rank
        sent a finish frame, or rank 0 sent an abort frame. It reads only an abort
        or a finish frame, so a frame queued for a later collective stays unread,
        and a loss queued behind it shows only once that collective reads it."""
        if self._lost_rank is not None:
            raise self._broken()
        for fd, _ in self._poll.poll(0):
            peer = self._peer_at[fd]
            queued = self._queued(peer, _PEEK_BYTES)
            if queued is not None and _starts_an_end(queued):
                self._receive(peer, "abort", self._seq)

    def lost_s(self) -> float | None:
        """Return how many seconds ago on `_now` this rank first met a lost rank or
        a collective mismatch, or None when it has met neither."""
        return None if self._lost_at is None else _now() - self._lost_at

    def finish(
        self,
        doc: object,
        write: Callable[[dict[int, Any], set[int], dict[int, list[Any]]], object],
        timeout_s: float,
    ) -> Any:
        """Hand `doc` to rank 0 as this rank's last call before `close`, and return rank
        0's answer. A peer sends `doc` in one finish frame straight on its link, past
        whatever a loss or a mismatch left unfinished, then reads the link until rank
        0's done frame or EOF, skipping every other frame, and returns the object of the
        done frame. Rank 0 first sends every peer a finish frame of its own, within 1 s,
        so a peer still waiting on rank 0 in a collective, as one that rank 0 judged
        lost on its side alone is, meets rank 0's leaving there and comes to its own
        `finish`. Rank 0 then reads every link until its finish frame or EOF, finishing
        a frame that a collective left partway, keeping each gather frame marked
        `keep_late`, and skipping every other frame, until half of `timeout_s`, or three
        quarters after a loss, has passed on the module clock `_now`, and then takes
        what the links already hold. Both count `timeout_s` from the first loss this
        rank met (`lost_s`), or else from the call, so a rank that met a loss waits no
        fresh `timeout_s` here. It then calls `write` with each finish frame's `doc` by
        job rank, its own included, the ranks whose link closed or failed before their
        frame, and by job rank the object of each gather frame that it kept, in the
        order read, sends every peer a done frame that carries what `write` returned,
        all within 1 s, and returns the same. A finish or done frame that a collective,
        `check_alive`, or a loss met before counts as read here. A rank calls nothing
        after `finish` but `close`, so every frame it skips belongs to no later
        collective. A peer raises `RankLost` naming rank 0 at EOF before the done frame,
        as when rank 0 dies or `write` raises, since rank 0 then sends no done frame,
        and `TimeoutError` when `timeout_s`, counted so, passes before either."""
        now = _now()
        start = now if self._lost_at is None else self._lost_at
        if self._rank != 0:
            # A send that fails or times out leaves the wait below to end the call.
            with contextlib.suppress(OSError):
                sent = _obj_frame("finish", self._seq, doc)
                left = max(start + timeout_s - now, 0.0)
                send_frame(self._links[0], sent, time.monotonic() + left)
            end = start + timeout_s
            got, waiting, _ = self._await("done", end)
            if waiting:
                raise TimeoutError(f"rank 0 sent no done frame within {timeout_s:g} s")
            if 0 not in got:
                raise RankLost(0)
            return got[0]
        _tell(self._links, encode_frame({"op": "finish", "seq": self._seq}))
        # A peer waits for the done frame until `timeout_s` after its own start.
        # Rank 0 leaves `write` the last half of it, or after a loss the last
        # quarter, since the waits for workers after a loss take the first half.
        share = 0.5 if self._lost_at is None else 0.75
        got, waiting, late = self._await("finish", start + share * timeout_s)
        gone = set(range(1, len(self._links) + 1)) - got.keys() - waiting
        answer = write({0: _wire_copy(doc)} | dict(sorted(got.items())), gone, late)
        _tell(self._links, _obj_frame("done", self._seq, answer))
        return answer

    def close(self) -> None:
        """Close the selector, then every link."""
        try:
            self._selector.close()
        finally:
            for link in self._links:
                link.close()

    def _link(self, peer: int) -> socket.socket:
        # Every frame goes through here, so a lost rank fails every later collective
        # rather than letting it pair with a frame the loss left unread.
        if self._lost_rank is not None:
            raise self._broken()
        return self._links[peer - 1 if self._rank == 0 else 0]

    def _break(self, lost: int) -> None:
        """Mark the comm broken by rank `lost`, so every later call but `finish`
        and `close` raises, keeping the `_now` reading of the first break."""
        if self._lost_at is None:
            self._lost_at = _now()
        self._lost_rank = lost

    def _broken(self) -> RankLost:
        # What every call raises once a loss or a mismatch broke the comm.
        assert self._lost_rank is not None
        if self._desync is not None:
            return CollectiveMismatch(self._lost_rank, self._desync)
        return RankLost(self._lost_rank)

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _send(self, peer: int, frame: bytes, deadline: float | None = None) -> None:
        """Send `frame` to `peer` as `send_frame` does. Raises `TimeoutError` once
        `deadline` passes, and `RankLost` naming `peer` when its link fails."""
        try:
            send_frame(self._link(peer), frame, deadline)
        except TimeoutError:
            # Part of the frame may have gone, so no later frame may follow it.
            self._lost(peer)
            raise TimeoutError(f"rank {peer} stopped reading") from None
        except OSError:
            raise self._lost(peer) from None

    def _send_each(self, frame: bytes, deadline: float | None = None) -> None:
        for peer in range(1, len(self._links) + 1):
            self._send(peer, frame, deadline)

    def _receive(
        self, peer: int, op: str, seq: int, deadline: float | None = None
    ) -> Any:
        try:
            header, payload = read_frame(self._link(peer), deadline)
        except TimeoutError:
            raise
        except (OSError, EOFError):
            raise self._lost(peer) from None
        return self._check(peer, op, seq, header, payload)

    def _check(
        self, peer: int, op: str, seq: int, header: dict[str, Any], payload: array[int]
    ) -> Any:
        """Return the object of `header` and `payload`, a frame from `peer`, when it
        is frame `op` `seq`. Raise the `RankLost` of an abort frame, after rank 0
        passes it on to every other peer, a `RankLost` naming `peer` for its finish
        frame, as for a closed link, and `CollectiveMismatch` for any other frame,
        after sending an abort frame that carries it."""
        if header["op"] == "abort":
            err = _abort_error(header)
            if self._rank == 0:
                others = (link for p, link in enumerate(self._links, 1) if p != peer)
                _abort(others, err.lost, header.get("desync"))
            self._break(err.lost)
            self._desync = header.get("desync")
            raise err
        if header["op"] == "finish":
            # The rank at the other end left the run and joins no collective
            # again, as a closed link would show. Rank 0's `finish` still hands a
            # peer's doc to `write`.
            self._ends["finish", peer] = header.get("obj", payload)
            raise self._lost(peer)
        if (header["op"], header["seq"]) != (op, seq):
            # Rank 0 is the reference, so the mismatch names the other rank.
            out = peer if self._rank == 0 else self._rank
            self._desync = (
                f"rank {self._rank} expected frame {op} {seq} and rank {peer} sent "
                f"{header['op']} {header['seq']}: the ranks called collectives in "
                "different orders"
            )
            self._break(out)
            _abort(self._links, out, self._desync)
            raise self._broken()
        return header.get("obj", payload)

    def _queued(self, peer: int, size: int) -> bytes | None:
        """Return up to `size` bytes queued on `peer`'s link without reading them,
        or None when none are. Raises `RankLost` when the link closed or failed."""
        try:
            queued = self._link(peer).recv(size, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            return None
        except OSError:
            raise self._lost(peer) from None
        if not queued:
            raise self._lost(peer)
        return queued

    def _lost(self, peer: int) -> RankLost:
        lost: RankLost = RankLost(peer)
        # A rank sends its abort frame before it closes, and Linux still delivers
        # bytes queued before a reset, so a send that failed on the reset can leave
        # the frame naming the rank actually lost, or a mismatch, unread (measured
        # on Linux 6.16). The read goes on from the frame the link is partway
        # through and leaves a frame still arriving there, and it keeps a finish
        # or a done frame it meets, so `finish` still gets every one.
        link = self._links[peer - 1 if self._rank == 0 else 0]
        with contextlib.suppress(OSError, EOFError, ValueError):
            frame = self._partial[peer].read(link)
            if frame is not None:
                self._partial[peer] = PartialFrame()
                header, payload = frame
                if header["op"] in ("finish", "done"):
                    self._ends[header["op"], peer] = header.get("obj", payload)
                elif header["op"] == "abort" and (
                    self._rank != 0 or "desync" in header
                ):
                    lost = _abort_error(header)
                    self._desync = header.get("desync")
        if self._rank == 0:
            others = (link for p, link in enumerate(self._links, 1) if p != peer)
            _abort(others, lost.lost, self._desync)
        self._break(lost.lost)
        return lost

    def _watch_muted(self) -> None:
        for peer, link in self._muted.copy().items():
            self._selector.register(link, selectors.EVENT_READ, peer)
            del self._muted[peer]

    def _await(
        self, op: str, deadline: float
    ) -> tuple[dict[int, Any], set[int], dict[int, list[Any]]]:
        """Read every link of the hub until its frame `op` or EOF, finishing a
        frame that a collective left partway, keeping each gather frame marked
        `keep_late`, and skipping every other frame, until `deadline` on `_now`,
        and then once more each link that holds bytes at one look with no wait,
        so a `deadline` already passed still takes what has come. A frame `op`
        that an earlier read met counts at once. Return the object of each frame
        `op`, the ranks whose link neither sent one nor closed by then, and the
        object of each gather frame that it kept, in the order read, each by the
        rank that sent it."""
        got = {p: obj for (o, p), obj in self._ends.items() if o == op}
        late: dict[int, list[Any]] = {}
        self._watch_muted()
        selector = self._selector
        for key in list(selector.get_map().values()):
            if key.data in got:
                selector.unregister(key.fd)
        while selector.get_map():
            left = deadline - _now()
            # Each ready link is read until its frame `op`, EOF, or nothing more
            # queued. Once `deadline` has passed, one look with no wait is the
            # last.
            for key, _ in selector.select(max(left, 0.0)):
                peer = key.data
                link = cast(socket.socket, key.fileobj)
                while True:
                    try:
                        frame = self._partial[peer].read(link)
                    except (OSError, EOFError, ValueError):
                        selector.unregister(link)
                        break
                    if frame is None:
                        break
                    self._partial[peer] = PartialFrame()
                    header, payload = frame
                    if header["op"] == op:
                        got[peer] = header.get("obj", payload)
                        selector.unregister(link)
                        break
                    if header.get("keep_late"):
                        late.setdefault(peer, []).append(header.get("obj", payload))
            if left <= 0:
                break
        waiting = {key.data for key in selector.get_map().values()}
        return got, waiting, late

    def _collect(self, op: str, seq: int, deadline: float | None = None) -> list[Any]:
        if self._lost_rank is not None:
            raise self._broken()
        self._watch_muted()
        selector = self._selector
        got: dict[int, Any] = {}
        peers = range(1, len(self._links) + 1)
        try:
            while len(got) < len(peers):
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    raise TimeoutError
                for key, _ in selector.select(left):
                    peer = key.data
                    if peer not in got:
                        try:
                            frame = self._partial[peer].read(self._link(peer))
                        except (OSError, EOFError):
                            raise self._lost(peer) from None
                        if frame is not None:
                            self._partial[peer] = PartialFrame()
                            got[peer] = self._check(peer, op, seq, *frame)
                    elif self._queued(peer, 1) is not None:
                        # Unread bytes keep a level-triggered selector ready (epoll(7)).
                        selector.unregister(key.fileobj)
                        self._muted[peer] = cast(socket.socket, key.fileobj)
        except TimeoutError:
            missing = min(set(peers) - got.keys())
            self._lost(missing)
            raise TimeoutError(f"rank {missing} did not arrive") from None
        except RankLost as err:
            err.received = dict(sorted(got.items()))
            raise
        return [got[peer] for peer in peers]


def _starts_an_end(queued: bytes) -> bool:
    """Whether `queued`, bytes peeked at the head of a link, start an abort or a
    finish frame, after either of which the sender joins no collective. The header
    of every frame of this module names its op first, so the op shows in its first
    bytes however long the rest of the header is, as a finish frame's doc makes
    it."""
    return queued[_PREFIX.size :].startswith((b'{"op":"abort"', b'{"op":"finish"'))


def _abort_error(header: dict[str, Any]) -> RankLost:
    """The `RankLost` of an abort frame: one naming its lost rank, the
    `CollectiveMismatch` of a frame that carries one, or, for the frame of a rank 0
    that refused this rank's job, rank 0 and the token mismatch."""
    if header.get("refused") == "job":
        return RankLost(0, _REFUSED)
    if "desync" in header:
        return CollectiveMismatch(header["lost"], header["desync"])
    return RankLost(header["lost"])


def _abort(
    links: Iterable[socket.socket], lost: int, desync: str | None = None
) -> None:
    header: dict[str, Any] = {"op": "abort", "lost": lost}
    if desync is not None:
        header["desync"] = desync
    _tell(links, encode_frame(header))


def _tell(links: Iterable[socket.socket], frame: bytes) -> None:
    # Best effort: a survivor that misses the frame sees EOF once rank 0 exits.
    deadline = time.monotonic() + _ABORT_S
    for link in links:
        with contextlib.suppress(OSError):
            send_frame(link, frame, deadline)


def _keep_alive(link: socket.socket) -> None:
    # A dead host sends no FIN or RST, so only keepalive probes find it: the first
    # after 30 s idle, then one every 10 s, failing the link after 3 unanswered, 60 s
    # in all (tcp(7)). The kernel answers probes, so a busy rank is never lost.
    # Probes run only on an idle link, so unacknowledged data waits out the
    # retransmission timeouts of tcp_retries2 instead.
    link.settimeout(None)
    link.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
    link.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)


_LISTEN_MEMORY_ERRORS = frozenset({errno.ENOBUFS, errno.ENOMEM})

# The host lacks the IPv6 family, or its IPv6 side refuses the address, as
# SocketBindDeny=ipv6 of systemd.resource-control(5) makes it do, while IPv4 may
# still bind (socket(2), bind(2)). For socket(2), ENOBUFS and ENOMEM mean the
# kernel lacks memory to create the socket. For bind(2), ENOMEM means the kernel
# lacks memory to bind it. Neither error rules out an IPv4 listener.
_IPV4_FALLBACK = _LISTEN_MEMORY_ERRORS | {
    errno.EAFNOSUPPORT,
    errno.EACCES,
    errno.EPERM,
    errno.EADDRINUSE,
    errno.EADDRNOTAVAIL,
}


def _listen(port: int, backlog: int) -> socket.socket:
    # Bind every interface, not the rdzv host: Debian-family /etc/hosts maps a
    # host's own name to 127.0.1.1, which peers on other nodes cannot reach. A
    # dual-stack socket takes IPv4 peers as mapped addresses and IPv6 peers directly.
    # create_server raises ValueError when its probe finds no dual stack (CPython
    # Lib/socket.py).
    try:
        try:
            return socket.create_server(
                ("", port), family=socket.AF_INET6, dualstack_ipv6=True, backlog=backlog
            )
        except ValueError:
            pass
        except OSError as err:
            if err.errno not in _IPV4_FALLBACK:
                raise
        return socket.create_server(("0.0.0.0", port), backlog=backlog)
    except OSError as err:
        if fd_exhaustion(err) is not None:
            raise
        # create_server adds the address to strerror (CPython Lib/socket.py), so
        # the reason is the errno's own text.
        reason = os.strerror(err.errno) if err.errno is not None else str(err)
        if err.errno in _LISTEN_MEMORY_ERRORS:
            raise OSError(err.errno, reason) from err
        raise ContextConflict(
            f"rank 0 cannot listen on port {port}: {reason}; set PRISM_RDZV or "
            "PRISM_PORT to a free port"
        ) from err


def _connection_error_reason(err: OSError | ValueError) -> str:
    """Return the client limit message for fd exhaustion, else the error text."""
    reason = fd_exhaustion(err) or (err.strerror if isinstance(err, OSError) else None)
    return reason or str(err)


def _join_error(
    rank: int, err: OSError | ValueError, call: str | None = None
) -> ScenarioError:
    reason = _connection_error_reason(err)
    if call is not None:
        reason = f"{call}: {reason}"
    joining = "its peers" if rank == 0 else "rank 0"
    return ScenarioError(
        ErrorKind.SCENARIO_ERROR, f"rank {rank} cannot join {joining}: {reason}", rank
    )


def _close_in_join(
    held: socket.socket | selectors.BaseSelector, failure: ScenarioError
) -> None:
    try:
        held.close()
    except OSError as shut:
        note = f"a close in rank {failure.rank}'s join failed: {shut.strerror or shut}"
        vars(failure).setdefault("__notes__", []).append(note)


_FD_FLOOR_SPARE = 16
# Reuse the starting limit to keep later raises from adding to earlier ones.
_fd_start_soft: int | None = None
# Thread ranks of one process raise at once. A rank that reads the soft limit before
# another raises it could overwrite the higher limit with its lower target.
_fd_limit_lock = threading.Lock()


def raise_fd_limit(fds: int, rank: int, holder: str, failure: str) -> None:
    """Raise the soft `RLIMIT_NOFILE` to `fds` above the process's soft limit before
    its first call, capped at the hard limit. Leave a higher soft limit as it is.
    Raise `ContextConflict` (`context_conflict`, exit 2) if the hard limit is below
    `fds + _FD_FLOOR_SPARE`, or `ScenarioError` (`scenario_error`, exit 4) that names
    `rank` and reads `<failure>: <call>: <reason>` if `getrlimit` or `setrlimit` fails.
    """
    global _fd_start_soft

    def failed(err: OSError | ValueError, call: str) -> ScenarioError:
        reason = _connection_error_reason(err)
        return ScenarioError(
            ErrorKind.SCENARIO_ERROR, f"{failure}: {call}: {reason}", rank
        )

    with _fd_limit_lock:
        # Linux caps the limit at fs.nr_open (getrlimit(2)), so it is never
        # RLIM_INFINITY, which is -1 there.
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        except OSError as err:
            raise failed(err, "getrlimit(RLIMIT_NOFILE)") from err
        if _fd_start_soft is None:
            _fd_start_soft = soft
        need = fds + _FD_FLOOR_SPARE
        if hard < need:
            raise ContextConflict(
                f"{holder} needs {need} file descriptors, "
                f"but the hard RLIMIT_NOFILE is {hard}: raise it with ulimit -Hn"
            )
        want = min(hard, _fd_start_soft + fds)
        if soft < want:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            except (OSError, ValueError) as err:
                # CPython maps EPERM to ValueError here (Modules/resource.c).
                raise failed(err, "setrlimit(RLIMIT_NOFILE)") from err


# On Linux, accept(2) can return pending network errors from the new socket;
# treat them like EAGAIN. ECONNABORTED also refers to the new connection. ENONET is
# Linux-only, so the set holds only the names this platform's errno defines.
_ACCEPT_RETRY = frozenset(
    getattr(errno, name)
    for name in (
        "ENETDOWN",
        "EPROTO",
        "ENOPROTOOPT",
        "EHOSTDOWN",
        "ENONET",
        "EHOSTUNREACH",
        "EOPNOTSUPP",
        "ENETUNREACH",
        "ECONNABORTED",
    )
    if hasattr(errno, name)
)


def _accept(
    port: int, peers: int, timeout_s: float, job: str | None
) -> list[socket.socket]:
    # Hellos are read as their bytes arrive on any connection, so one that stays
    # silent, such as a port probe, holds no peer's hello behind it. Each wait
    # lasts at most `MAX_WAIT_S`, which epoll_wait(2) can take, since
    # `PRISM_RDZV_TIMEOUT_S` may be longer. units imports pydantic, which importing
    # the CLI must not load (tests/unit/test_import_hygiene.py), so it loads here.
    from prism_bench.units import MAX_WAIT_S

    deadline = time.monotonic() + timeout_s
    links: dict[int, socket.socket] = {}
    pending: dict[socket.socket, PartialFrame] = {}
    held: list[socket.socket | selectors.BaseSelector] = []
    try:
        try:
            held.append(server := _listen(port, peers))
            held.append(selector := selectors.DefaultSelector())
            server.setblocking(False)
            selector.register(server, selectors.EVENT_READ)
            while len(links) < peers:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                for key, _ in selector.select(min(left, MAX_WAIT_S)):
                    if key.fileobj is server:
                        try:
                            link, _ = server.accept()
                        except BlockingIOError:
                            # The connection reset before accept took it.
                            continue
                        except OSError as err:
                            if err.errno in _ACCEPT_RETRY:
                                left = deadline - time.monotonic()
                                time.sleep(min(_RETRY_S, max(left, 0.0)))
                                continue
                            raise
                        pending[link] = PartialFrame(_HELLO_BYTES)
                        link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        selector.register(link, selectors.EVENT_READ)
                        continue
                    link = cast(socket.socket, key.fileobj)
                    try:
                        hello = pending[link].read(link)
                        rank = None if hello is None else _hello_rank(hello[0], job)
                    except (ConnectionError, EOFError, ValueError):
                        # It closed before its hello or sent another frame, so it
                        # names no rank. If it was a peer, the deadline names it.
                        rank = 0
                    if rank is None:
                        continue
                    selector.unregister(link)
                    del pending[link]
                    if 1 <= rank <= peers and rank not in links:
                        links[rank] = link
                        continue
                    if rank == _OTHER_JOB:
                        # Only what fits the send buffer goes, so this never waits.
                        refusal = {"op": "abort", "lost": 0, "refused": "job"}
                        with contextlib.suppress(OSError):
                            send_frame(link, encode_frame(refusal), time.monotonic())
                    link.close()
            if len(links) < peers:
                missing = next(r for r in range(1, peers + 1) if r not in links)
                _abort(links.values(), missing)
                raise RankLost(missing)
            for link in links.values():
                _keep_alive(link)
            while pending:
                link, _ = pending.popitem()
                link.close()
            while held:
                held.pop().close()
        except OSError as err:
            raise _join_error(0, err) from err
    except BaseException as failure:
        for each in [*pending, *held, *links.values()]:
            try:
                each.close()
            except OSError as shut:
                note = f"a close in rank 0's join failed: {shut.strerror or shut}"
                vars(failure).setdefault("__notes__", []).append(note)
        raise
    return [links[rank] for rank in range(1, peers + 1)]


_OTHER_JOB = -1


def _hello_rank(header: object, job: str | None) -> int:
    """Return the rank a hello header of job `job` names, `_OTHER_JOB` for a hello
    of another job, or 0 for a header that is no hello."""
    if not isinstance(header, dict) or header.get("op") != "hello":
        return 0
    if header.get("job") != job:
        return _OTHER_JOB
    rank = header.get("obj")
    return rank if type(rank) is int else 0


def _dial(rank: int, rdzv: tuple[str, int], timeout_s: float) -> socket.socket:
    # getaddrinfo takes no timeout, so a slow lookup can end the join past the
    # deadline (CPython Lib/socket.py).
    host, port = rdzv
    deadline = time.monotonic() + timeout_s
    remaining = timeout_s
    rng = random.Random(rank)
    delay = _RETRY_S
    addresses: list[tuple[str, int]] = []
    link = None
    last_error: OSError = TimeoutError(errno.ETIMEDOUT, os.strerror(errno.ETIMEDOUT))
    while remaining > 0:
        if not addresses:
            try:
                resolved = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
            except OSError as err:
                last_error = err
                resolved = []
            for *_, sockaddr in resolved:
                address, resolved_port = cast(tuple[str, int], sockaddr[:2])
                # getaddrinfo gives a link-local IPv6 address its scope apart from
                # the address, and create_connection needs it in the text (ipv6(7),
                # CPython Lib/socket.py).
                if len(sockaddr) == 4 and sockaddr[3]:
                    address = f"{address}%{sockaddr[3]}"
                addresses.append((address, resolved_port))
        for address_port in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                link = socket.create_connection(
                    address_port, timeout=min(_ATTEMPT_S, remaining)
                )
                break
            except OSError as err:
                last_error = err
        if link is not None:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(rng.uniform(0, delay), remaining))
        delay = min(delay * 2, _RETRY_MAX_S)
        remaining = deadline - time.monotonic()
    if link is None:
        where = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        reason = last_error.strerror or str(last_error)
        raise RankLost(0, f"cannot reach rank 0 at {where}: {reason}") from last_error
    try:
        link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError as err:
        failure = _join_error(rank, err, "setsockopt(TCP_NODELAY)")
        _close_in_join(link, failure)
        raise failure from err
    return link


def connect(ctx: RankContext) -> Comm:
    """Return the `Comm` for `ctx`: `LocalComm` for a world of one rank, and a
    connected `TcpHubComm` of job `ctx.job_token` otherwise, whose join must finish
    within `PRISM_RDZV_TIMEOUT_S` seconds, default 300.

    Raises `ContextConflict` (kind `context_conflict`) when `PRISM_RDZV_TIMEOUT_S` is
    not a finite positive number, on a world of one too, when rank 0's hard
    `RLIMIT_NOFILE` is below `world_size + 16`, or when rank 0 cannot bind the port for
    a reason other than ENOBUFS or ENOMEM. Raises `RankLost` (kind `rank_lost`) when a
    peer cannot reach rank 0 or rank 0 misses a peer in time, and `ScenarioError` (kind
    `scenario_error`) when another `OSError` ends rank 0's join, such as an EMFILE, when
    rank 0's `getrlimit` or `setrlimit` fails, or when a peer cannot set `TCP_NODELAY`
    or keepalive on its link.
    """
    timeout_s = rdzv_timeout_s()
    if ctx.world_size == 1:
        return LocalComm()
    assert ctx.rdzv is not None, "RankContext.resolve sets rdzv above one rank"
    return TcpHubComm(ctx.rank, ctx.world_size, ctx.rdzv, timeout_s, ctx.job_token)


def finish_timeout_s() -> float:
    """Return the `timeout_s` of `Comm.finish` at the end of a run:
    `PRISM_RDZV_TIMEOUT_S`, at most `FINISH_CAP_S`. Raises `ContextConflict`
    (kind `context_conflict`) when `PRISM_RDZV_TIMEOUT_S` is not a finite
    positive number."""
    return min(rdzv_timeout_s(), FINISH_CAP_S)


def rdzv_timeout_s() -> float:
    """Return `PRISM_RDZV_TIMEOUT_S` in seconds, default 300, the bound on the join
    and on the setup of a rank's worker processes. Raises `ContextConflict` (kind
    `context_conflict`) when it is not a finite positive number."""
    text = os.environ.get("PRISM_RDZV_TIMEOUT_S", "300")
    try:
        timeout_s = float(text)
    except ValueError:
        timeout_s = 0.0
    if not 0 < timeout_s < math.inf:
        raise ContextConflict(
            f"PRISM_RDZV_TIMEOUT_S={text!r} is not a positive number of seconds"
        )
    return timeout_s
