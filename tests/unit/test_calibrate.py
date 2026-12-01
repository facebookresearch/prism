# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`calibrate` on simulated ranks, each a thread with its own `FakeClock` offset from
true time, over links with chosen one-way latencies, so every result is exact, and
the skew bound that `phase_skew` and `reduce_phase` build on it."""

from __future__ import annotations

import queue
import threading
from array import array
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

import pytest
from support.ranks import HANG_S

from prism_bench.clock import FakeClock
from prism_bench.dist.calibrate import Calibration, calibrate
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, PrismError
from prism_bench.measure import RankPhase, SpanKind
from prism_bench.runner import phase_skew
from prism_bench.scenarios.base import RunContext
from prism_bench.stats import reduce_phase

T = TypeVar("T")

# latency(src, dst, k) is the one-way latency in ns of the k-th message from src to dst.
Latency = Callable[[int, int, int], int]


class SimNet:
    """Ranks whose clocks read true time plus `offsets[r]`. A message reaches its
    receiver `latency` ns of true time after it was sent, and the barrier releases
    rank r `release[r]` ns after the last rank enters it. Rank 0 leaves gather
    once the last rank enters it. The collectives add no link latency."""

    def __init__(
        self, offsets: Sequence[int], latency: Latency, release: Sequence[int]
    ) -> None:
        world = len(offsets)
        self.offsets = offsets
        self.latency = latency
        self.release = release
        self.clocks = [FakeClock(offset) for offset in offsets]
        self.links: dict[tuple[int, int], queue.Queue[tuple[int, Any]]] = {
            (src, dst): queue.Queue() for src in range(world) for dst in range(world)
        }
        self.sent = {key: 0 for key in self.links}
        self.slots: list[Any] = [None] * world
        self.gate = threading.Barrier(world, timeout=HANG_S)

    def true_ns(self, rank: int) -> int:
        return self.clocks[rank].now_ns() - self.offsets[rank]

    def wait_until(self, rank: int, true_ns: int) -> None:
        self.clocks[rank].advance(max(0, true_ns - self.true_ns(rank)))

    def exchange(self, rank: int, value: Any) -> list[Any]:
        """Publish `value` in this rank's slot and return every rank's slot."""
        self.slots[rank] = value
        self.gate.wait()
        values = list(self.slots)
        self.gate.wait()
        return values


class SimComm:
    """One rank's `Comm` over a `SimNet`."""

    def __init__(self, net: SimNet, rank: int) -> None:
        self.net = net
        self.rank = rank

    def barrier(self, timeout_s: float | None = None) -> None:
        last = max(self.net.exchange(self.rank, self.net.true_ns(self.rank)))
        self.net.wait_until(self.rank, last + self.net.release[self.rank])

    def gather(self, obj: T, keep_late: bool = False) -> list[T] | None:
        entries = self.net.exchange(self.rank, (self.net.true_ns(self.rank), obj))
        if self.rank != 0:
            return None
        self.net.wait_until(self.rank, max(t for t, _ in entries))
        return [value for _, value in entries]

    def broadcast(self, obj: T | None) -> T:
        value: T = self.net.exchange(self.rank, obj)[0]
        return value

    def scatter(self, objs: Sequence[T] | None) -> T:
        entries: Sequence[T] = self.net.exchange(self.rank, objs)[0]
        return entries[self.rank]

    def send(self, obj: object, peer: int) -> None:
        key = (self.rank, peer)
        delay = self.net.latency(self.rank, peer, self.net.sent[key])
        self.net.sent[key] += 1
        self.net.links[key].put((self.net.true_ns(self.rank) + delay, obj))

    def recv(self, peer: int) -> Any:
        arrival, obj = self.net.links[peer, self.rank].get(timeout=HANG_S)
        self.net.wait_until(self.rank, arrival)
        return obj

    def check_alive(self) -> None:
        pass

    def lost_s(self) -> float | None:
        return None

    def finish(
        self,
        doc: object,
        write: Callable[[dict[int, Any], set[int], dict[int, Any]], object],
        timeout_s: float,
    ) -> Any:
        docs = self.net.exchange(self.rank, doc)
        answer = write(dict(enumerate(docs)), set(), {}) if self.rank == 0 else None
        return self.net.exchange(self.rank, answer)[0]

    def close(self) -> None:
        pass


class TickingClock:
    """A view of `clock` that moves it `tick_ns` forward before each reading."""

    def __init__(self, clock: FakeClock, tick_ns: int) -> None:
        self.clock = clock
        self.tick_ns = tick_ns

    def now_ns(self) -> int:
        self.clock.advance(self.tick_ns)
        return self.clock.now_ns()


def run(
    offsets: Sequence[int],
    latency: Latency,
    release: Sequence[int] | None = None,
    peer_tick_ns: int = 0,
    pings: int = 32,
    domains: Sequence[str | None] | None = None,
) -> list[Calibration]:
    """Run `calibrate` with `pings` on every simulated rank and return the results by
    rank. Each peer's clock reading takes `peer_tick_ns` of true time."""
    results, _ = run_with_net(offsets, latency, release, peer_tick_ns, pings, domains)
    return results


def run_with_net(
    offsets: Sequence[int],
    latency: Latency,
    release: Sequence[int] | None = None,
    peer_tick_ns: int = 0,
    pings: int = 32,
    domains: Sequence[str | None] | None = None,
) -> tuple[list[Calibration], SimNet]:
    """Return the calibration results by rank and the network that carried them."""
    net = SimNet(offsets, latency, release or [0] * len(offsets))
    results: dict[int, Calibration] = {}

    def rank_main(rank: int) -> None:
        clock = net.clocks[rank]
        view = TickingClock(clock, peer_tick_ns) if rank else clock
        if domains is None:
            results[rank] = calibrate(SimComm(net, rank), view, pings)
        else:
            results[rank] = calibrate(
                SimComm(net, rank), view, pings, domain=domains[rank]
            )

    threads = [
        threading.Thread(target=rank_main, args=(r,)) for r in range(len(offsets))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=HANG_S)
    assert len(results) == len(offsets), "a rank failed or hung"
    return [results[r] for r in range(len(offsets))], net


OFFSETS = [0, 5_000_000, -3_000_000, 250_000]
RELEASE = [0, 10_000, 30_000, 5_000]


def test_symmetric_latency_exact() -> None:
    results = run(OFFSETS, lambda src, dst, k: 20_000, RELEASE)
    walls = results[0].walls_ns
    assert [lo <= hi for lo, hi in walls] == [True] * 4
    assert replace(results[0], walls_ns=()) == Calibration(
        barrier_spread_ns=30_000,
        rtt_p99_ns=40_000,
        skew_bound_ns=65_000,
        offsets_ns=(0, 5_000_000, -3_000_000, 250_000),
        rtt_min_ns=(0, 40_000, 40_000, 40_000),
    )
    assert results[1:] == [Calibration(30_000, 40_000, 65_000, (), ())] * 3


@pytest.mark.parametrize(
    ("domains", "offsets", "frames", "root", "peer"),
    [
        pytest.param(
            ["a"] * 4,
            [0, 0, 0, 0],
            (0, 0, 0),
            Calibration(30_000, 0, 30_000, (0, 0, 0, 0), (0, 0, 0, 0)),
            Calibration(30_000, 0, 30_000, (), ()),
            id="one_domain",
        ),
        # Releases map to 0, 10, 30, and 5 µs, so the spread is 30 µs.
        # Widen ranks 2 and 3 by 20 µs each, giving a bound of 50 - (-15) µs.
        pytest.param(
            ["a", "a", "b", "b"],
            [0, 0, -3_000_000, -3_000_000],
            (0, 32, 0),
            Calibration(
                30_000,
                40_000,
                65_000,
                (0, 0, -3_000_000, -3_000_000),
                (0, 0, 40_000, 40_000),
            ),
            Calibration(30_000, 40_000, 65_000, (), ()),
            id="two_domains",
        ),
        pytest.param(
            ["a", "a", None, None],
            [0, 0, -3_000_000, 250_000],
            (0, 32, 32),
            Calibration(
                30_000,
                40_000,
                65_000,
                (0, 0, -3_000_000, 250_000),
                (0, 0, 40_000, 40_000),
            ),
            Calibration(30_000, 40_000, 65_000, (), ()),
            id="mixed_known_unknown",
        ),
        pytest.param(
            [None] * 4,
            OFFSETS,
            (32, 32, 32),
            Calibration(
                30_000,
                40_000,
                65_000,
                (0, 5_000_000, -3_000_000, 250_000),
                (0, 40_000, 40_000, 40_000),
            ),
            Calibration(30_000, 40_000, 65_000, (), ()),
            id="unknown_domains",
        ),
    ],
)
def test_calibrate_once_per_clock_domain(
    domains: Sequence[str | None],
    offsets: Sequence[int],
    frames: tuple[int, int, int],
    root: Calibration,
    peer: Calibration,
) -> None:
    results, net = run_with_net(
        offsets, lambda src, dst, k: 20_000, RELEASE, domains=domains
    )
    assert (net.sent[0, 1], net.sent[0, 2], net.sent[0, 3]) == frames
    assert (net.sent[1, 0], net.sent[2, 0], net.sent[3, 0]) == frames
    assert [lo <= hi for lo, hi in results[0].walls_ns] == [True] * 4
    assert replace(results[0], walls_ns=()) == root
    assert results[1:] == [peer] * 3


def test_asymmetric_latency_bound_contains_spread() -> None:
    # Rank 2's path is 30 µs out and 10 µs back, so its offset reads 10 µs high and
    # its release maps 10 µs early: the spread under-reads, and its rtt / 2 covers
    # it. The bound runs from rank 3's earliest release, 5 - 20 µs, to rank 2's
    # latest, 20 + 20 µs.
    def latency(src: int, dst: int, k: int) -> int:
        return {(0, 2): 30_000, (2, 0): 10_000}.get((src, dst), 20_000)

    cal = run(OFFSETS, latency, RELEASE)[0]
    assert (cal.barrier_spread_ns, cal.skew_bound_ns) == (20_000, 55_000)
    assert cal.offsets_ns[2] == -3_000_000 + 10_000
    assert cal.skew_bound_ns >= max(RELEASE) - min(RELEASE)


def test_peer_hold_leaves_rtt() -> None:
    # Each peer read takes 2 µs, so t3 - t2 is 2 µs, and the 2 µs before t2 count as
    # outbound latency: rtt = 2 * 20 + 2 µs and the offset reads 1 µs high.
    cal = run([0, 0], lambda src, dst, k: 20_000, peer_tick_ns=2_000)[0]
    assert (cal.rtt_min_ns, cal.offsets_ns) == ((0, 42_000), (0, 1_000))


def _increasing_latency(src: int, dst: int, k: int) -> int:
    return ((max(src, dst) - 1) * 32 + k + 1) * 500


@pytest.mark.parametrize(
    ("world", "rtt_p99_ns"),
    [
        pytest.param(8, 222_000, id="world8"),
        pytest.param(4, 96_000, id="world4"),
    ],
)
def test_rtt_p99(world: int, rtt_p99_ns: int) -> None:
    # The k-th exchange with peer p has a round trip of ((p - 1) * 32 + k + 1) µs,
    # so the pooled samples run from 1 µs to (world - 1) * 32 µs in 1 µs steps.
    cal = run([0] * world, _increasing_latency)[0]
    assert (cal.rtt_p99_ns, cal.rtt_min_ns[1:3]) == (rtt_p99_ns, (1_000, 33_000))


def test_rtt_p99_counts_each_domain_once() -> None:
    # Rank 2 contributes 33 to 64 µs and ranks 4 through 8 contribute 97 to 256 µs.
    # The samples are 1 µs apart within each range, so p99 is the 191st of 192, 255 µs.
    cal = run(
        [0] * 9,
        _increasing_latency,
        domains=["a", "a", "b", "b", None, None, None, None, None],
    )[0]
    assert (cal.rtt_p99_ns, cal.rtt_min_ns) == (
        255_000,
        (0, 0, 33_000, 33_000, 97_000, 129_000, 161_000, 193_000, 225_000),
    )


def _three_opposite(src: int, dst: int, k: int) -> int:
    # Rank 1's path is 41 µs out and 1 µs back, rank 2's the reverse, so their
    # offsets read 20 µs high and 20 µs low with one shared round trip of 42 µs.
    return {(0, 1): 41_000, (0, 2): 1_000, (2, 0): 41_000}.get((src, dst), 1_000)


def _slow_last_peer(src: int, dst: int, k: int) -> int:
    # Rank 102's path is 2001 µs out and 1 µs back, so its offset reads 1 ms high,
    # and its one round trip is the 1 percent that the pooled p99 drops.
    return 2_001_000 if (src, dst) == (0, 102) else 1_000


@pytest.mark.parametrize(
    ("release", "latency", "skew_bound_ns", "lower_bps", "true_bps"),
    [
        pytest.param(
            [20_000, 40_000, 0],
            _three_opposite,
            42_000,
            298_745_269.86656046,
            298_804_780.8764940,
            id="opposite_offsets",
        ),
        pytest.param(
            [0] * 102 + [1_000_000],
            _slow_last_peer,
            2_002_000,
            8_581_903_016.163973,
            9_363_636_363.636364,
            id="slow_peer_103",
        ),
    ],
)
def test_skew_bound_covers_each_ranks_offset_error(
    release: list[int],
    latency: Latency,
    skew_bound_ns: int,
    lower_bps: float,
    true_bps: float,
) -> None:
    # Every clock reads true time, and each rank starts its 10 ms phase of 1 MB at
    # its barrier release, so the true start spread is the release spread and the
    # true rate is 1 MB per rank over 10 ms plus that spread. Mapped
    # through the offsets every start lands on one instant, and only each rank's
    # own half round trip, both ends of the spread, bounds the error.
    cal = run([0] * len(release), latency, release, pings=1)[0]
    t0 = [10**12 + r for r in release]
    ranks = [
        RankPhase(r, "read", SpanKind.MEASURED, t, t + 10**7, 10**6, 1, array("q", [1]))
        for r, t in enumerate(t0)
    ]
    spread, bound = phase_skew(t0, cal, cal)
    result = reduce_phase(ranks, bound)
    assert (cal.skew_bound_ns, spread, bound) == (skew_bound_ns, 0, skew_bound_ns)
    assert bound >= max(release) - min(release)
    assert result.throughput_bps_lower == pytest.approx(lower_bps, rel=1e-12)
    assert result.throughput_bps_lower <= true_bps


def _context(rank: int, tmp_path: Path) -> RunContext:
    """Return rank `rank`'s context in a world of 3 ranks that holds a start
    calibration with rank 1 1,000 ns and rank 2 -2,000 ns off rank 0, measured
    with round trips of 200 and 100 ns."""
    ranks = RankContext(rank, 3, rank, 3, 0, 1, "env", ("127.0.0.1", 29555), None)
    ctx = RunContext(ranks, LocalComm(), FakeClock(), lambda ns: None, tmp_path, "r")
    ctx.calibrations.append(Calibration(0, 0, 0, (0, 1000, -2000), (0, 200, 100)))
    return ctx


def test_to_rank0_known_answer(tmp_path: Path) -> None:
    # Each reading moves by its rank's offset, widened by half its round trip. With
    # the end calibration, rank 1's offset may have moved from 1,000 to 1,400 ns,
    # so its earliest reading moves 400 ns earlier.
    ctx = _context(0, tmp_path)
    assert ctx.to_rank0(1, 5000) == (3900, 4100)
    assert ctx.to_rank0(2, 9000) == (10950, 11050)
    assert ctx.to_rank0(0, 7) == (7, 7)
    ctx.calibrations.append(Calibration(0, 0, 0, (0, 1400, -2000), (0, 200, 100)))
    assert ctx.to_rank0(1, 5000) == (3500, 4100)


def test_to_rank0_refuses_other_ranks(tmp_path: Path) -> None:
    with pytest.raises(PrismError) as err:
        _context(1, tmp_path).to_rank0(2, 9000)
    assert (err.value.kind, err.value.message) == (
        ErrorKind.INTERNAL,
        "to_rank0 is rank 0's, called on rank 1",
    )
