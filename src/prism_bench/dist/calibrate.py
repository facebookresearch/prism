# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Clock calibration across ranks: one barrier measures how far apart the ranks leave
it, and NTP-style ping-pongs with rank 0 measure the clock offset and round trip of
each other clock domain, which together give the skew bound of docs/timing-protocol.md
and map any later reading onto rank 0's clock."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from prism_bench.clock import Clock, wall_offset
from prism_bench.dist.comm import Comm
from prism_bench.stats import nearest_rank


@dataclass(frozen=True)
class Calibration:
    """One calibration, in ns of rank 0's clock.

    Every rank holds `barrier_spread_ns`, `rtt_p99_ns`, and `skew_bound_ns`, as
    `calibrate` defines them. `offsets_ns[r]` is rank r's clock minus rank 0's, from the
    exchange with the smallest round trip between rank 0 and the lowest rank of r's
    clock domain, and `rtt_min_ns[r]` is that round trip. Both are 0 in rank 0's domain.
    `walls_ns[r]` is rank r's `wall_offset` read just before the barrier, the least and
    the greatest that its wall clock minus its clock can have been. Only rank 0 holds
    the three tuples, and every other rank holds empty ones.
    """

    barrier_spread_ns: int
    rtt_p99_ns: int
    skew_bound_ns: int
    offsets_ns: tuple[int, ...]
    rtt_min_ns: tuple[int, ...]
    walls_ns: tuple[tuple[int, int], ...] = ()

    def offset_err_ns(self, rank: int) -> int:
        """Return the most that `offsets_ns[rank]` can be off: half its round trip,
        rounded up, since the error is half the difference of the two one-way
        latencies (docs/timing-protocol.md)."""
        return (self.rtt_min_ns[rank] + 1) // 2


def on_rank0(
    t_ns: int, rank: int, start: Calibration, end: Calibration | None
) -> tuple[int, int]:
    """Return the earliest and latest readings of rank 0's clock at the instant rank
    `rank` read `t_ns` on its own, from rank 0's start and end calibrations, or the
    start alone when `end` is None. Pure.

    The true offset lies within `offset_err_ns` of each estimate, and between its
    start and end values, because an NTP-disciplined offset moves monotonically over
    a job (a guess). So it lies between the smaller lower end and the larger upper
    end of the two error intervals, and `t_ns` minus that range is the answer.
    """
    s, us = start.offsets_ns[rank], start.offset_err_ns(rank)
    e, ue = (s, us) if end is None else (end.offsets_ns[rank], end.offset_err_ns(rank))
    return t_ns - max(s + us, e + ue), t_ns - min(s - us, e - ue)


def calibrate(
    comm: Comm, clock: Clock, pings: int = 32, *, domain: str | None = None
) -> Calibration:
    """Calibrate every rank's `clock` against rank 0's. Only rank 0 reads `pings`, which
    must be at least 1.

    Every rank leaves one barrier and gathers `clock.now_ns()` and its clock `domain`.
    Ranks with the same key share a clock, and each None is its own domain. Rank 0
    scatters `pings` to the lowest rank of each other domain and 0 to every other rank,
    then runs the exchanges in rank order. Each gives `t1` and `t4` on rank 0 and `t2`
    and `t3` on the peer, `rtt = (t4 - t1) - (t3 - t2)`, and
    `offset = ((t2 - t1) + (t3 - t4)) // 2`. `barrier_spread_ns` is the spread of the
    gathered readings less each peer's offset. `skew_bound_ns` is the latest minus the
    earliest instant at which any rank can have left the barrier, each mapped reading
    widened by its rank's `offset_err_ns`. `rtt_p99_ns` is the nearest-rank p99 of the
    exchanges' round trips, or their max below 100 samples, and 0 without exchanges. It
    only describes the network. Each rank reads its `wall_offset` before the barrier and
    sends it with its reading, so rank 0 holds `walls_ns`. A world of one rank gives 0
    for the three scalars, `(0,)` for `offsets_ns` and `rtt_min_ns`, and its own
    `walls_ns` entry. Raises no `PrismError` of its own, and passes on whatever `comm`
    raises.
    """
    wall = wall_offset(clock)
    comm.barrier()
    gathered = comm.gather((clock.now_ns(), wall, domain))
    if gathered is None:
        count: int = comm.scatter(None)
        for _ in range(count):
            comm.recv(0)
            t2 = clock.now_ns()
            t3 = clock.now_ns()
            comm.send([t2, t3], 0)
        scalars: list[int] = comm.broadcast(None)
        spread, rtt_p99, skew = scalars
        return Calibration(spread, rtt_p99, skew, (), ())

    leaders: dict[str, int] = {}
    leader_by_rank = [
        rank if key is None else leaders.setdefault(key, rank)
        for rank, (_, _, key) in enumerate(gathered)
    ]
    counts = [
        pings if rank != 0 and rank == leader else 0
        for rank, leader in enumerate(leader_by_rank)
    ]
    comm.scatter(counts)

    released = [t for t, _, _ in gathered]
    offsets_by_leader = {0: 0}
    rtt_min_by_leader = {0: 0}
    rtts: list[int] = []
    for peer, count in enumerate(counts):
        if not count:
            continue
        exchanges = []
        for _ in range(count):
            t1 = clock.now_ns()
            comm.send(None, peer)
            t2, t3 = comm.recv(peer)
            t4 = clock.now_ns()
            exchanges.append(((t4 - t1) - (t3 - t2), ((t2 - t1) + (t3 - t4)) // 2))
        rtt, offset = min(exchanges, key=lambda exchange: exchange[0])
        rtt_min_by_leader[peer] = rtt
        offsets_by_leader[peer] = offset
        rtts.extend(rtt for rtt, _ in exchanges)
    offsets = tuple(offsets_by_leader[leader] for leader in leader_by_rank)
    rtt_min = tuple(rtt_min_by_leader[leader] for leader in leader_by_rank)
    mapped = [t - offset for t, offset in zip(released, offsets)]
    spread = max(mapped) - min(mapped)
    rtts.sort()
    p99 = nearest_rank(rtts, Fraction(99, 100))
    rtt_p99 = max(rtts, default=0) if p99 is None else p99
    walls = tuple((lo, hi) for _, (lo, hi), _ in gathered)
    cal = Calibration(spread, rtt_p99, 0, offsets, rtt_min, walls)
    left = [on_rank0(t, r, cal, None) for r, t in enumerate(released)]
    skew = max(hi for _, hi in left) - min(lo for lo, _ in left)
    comm.broadcast([spread, rtt_p99, skew])
    return replace(cal, skew_bound_ns=skew)
