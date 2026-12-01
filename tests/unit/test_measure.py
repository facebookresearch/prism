# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Known answers for `Recorder` driven by a `FakeClock`, the merge of phases other
processes timed, the slow ops and errno counts it keeps, a discarded span, and the
`logical_bytes` it hands `reduce_phase`."""

import errno
from array import array
from dataclasses import replace

import pytest

from prism_bench.clock import FakeClock
from prism_bench.measure import (
    NestedSpanError,
    RankPhase,
    Recorder,
    SlowOp,
    SpanKind,
)
from prism_bench.stats import FioHistogram, reduce_phase


def make_recorder(clock: FakeClock) -> Recorder:
    return Recorder(clock, rank=0, name="p", kind=SpanKind.MEASURED, t0_ns=0)


def test_recorder_fake_clock() -> None:
    clock = FakeClock()
    rec = make_recorder(clock)
    with rec.op(4096):
        clock.advance(250)
    with rec.op(4096) as op:
        op.set_bytes(1000)
        clock.advance(750)
    phase = rec.finish(2000)
    assert (phase.bytes, phase.ops) == (5096, 2)
    assert phase.latencies_ns == array("q", [250, 750])
    assert (phase.first_op_offset_ns, phase.first_op_ns) == (0, 250)
    assert (phase.op_ends_ns, phase.bytes_per_interval) == (
        array("q", [250, 1000]),
        (5096,),
    )
    assert list(phase.bytes_per_s) == [5096]

    clock = FakeClock()
    rec = make_recorder(clock)
    for _ in range(3):
        with rec.op(600):
            clock.advance(600_000_000)
    # The middle op covers 0.6 s to 1.2 s, so 400 bytes land in second 0 and 200 in 1.
    phase = rec.finish(1_800_000_000)
    assert (phase.bytes_per_interval, list(phase.bytes_per_s)) == (
        (100,) * 18,
        [1000, 800],
    )


def test_nonzero_phase_start() -> None:
    t0 = 10**12 + 123
    clock = FakeClock(start_ns=t0)
    rec = Recorder(clock, rank=3, name="warm", kind=SpanKind.WARMUP, t0_ns=t0)
    clock.advance(300_000_000)
    with rec.op(100):
        clock.advance(1_000_000_000)
    phase = rec.finish(clock.now_ns())
    # An op after finish must leave the returned phase alone.
    with rec.op(50):
        clock.advance(1)
    assert (phase.rank, phase.name, phase.kind, phase.t0_ns, phase.t1_ns) == (
        3,
        "warm",
        SpanKind.WARMUP,
        t0,
        t0 + 1_300_000_000,
    )
    assert (phase.first_op_offset_ns, phase.first_op_ns) == (300_000_000, 1_000_000_000)
    # The op covers 0.3 s to 1.3 s after t0, so 70 bytes land in second 0 and 30 in 1.
    assert (phase.bytes, list(phase.bytes_per_s)) == (100, [70, 30])
    assert (phase.latencies_ns, phase.op_ends_ns) == (
        array("q", [1_000_000_000]),
        array("q", [1_300_000_000]),
    )


def test_recorder_merge() -> None:
    def part(op_t0: int, op_t1: int, nbytes: int, start_lag_ns: int) -> RankPhase:
        clock = FakeClock()
        rec = make_recorder(clock)
        clock.advance(op_t0)
        with rec.op(nbytes):
            clock.advance(op_t1 - op_t0)
        return replace(rec.finish(clock.now_ns()), start_lag_ns=start_lag_ns)

    rec = make_recorder(FakeClock())
    rec.merge(part(500_000_000, 1_500_000_000, 1000, 70_000))
    rec.merge(part(1_200_000_000, 1_300_000_000, 10, 90_000))
    phase = rec.finish(2_000_000_000)
    assert (phase.bytes, phase.ops) == (1010, 2)
    assert phase.latencies_ns == array("q", [1_000_000_000, 100_000_000])
    # The first part credits 500 bytes to each second, the second all 10 to second 1.
    assert list(phase.bytes_per_s) == [500, 510]
    assert phase.op_ends_ns == array("q", [1_500_000_000, 1_300_000_000])
    assert phase.bytes_per_interval == (0,) * 5 + (100,) * 7 + (110,) + (100,) * 2
    # The later-starting first op is kept, so first_op_offset_max_ns spans the release.
    assert (phase.first_op_offset_ns, phase.first_op_ns) == (1_200_000_000, 100_000_000)
    assert phase.start_lag_ns == 90_000
    with pytest.raises(ValueError):
        rec.merge(replace(part(0, 1, 1, 0), t0_ns=1))

    # An op timed here after a merge credits its own span, 250 ms to 350 ms.
    clock = FakeClock()
    rec = make_recorder(clock)
    rec.merge(part(0, 50_000_000, 0, 0))
    clock.advance(250_000_000)
    with rec.op(1000):
        clock.advance(100_000_000)
    assert rec.finish(clock.now_ns()).bytes_per_interval == (0, 0, 500, 500)


def test_slow_ops_keep_the_slowest() -> None:
    """Op 7 sleeps 5 s among ops of 100 + i ns, so it leads `slow_ops` with its
    index, start, and path, and the 15 slowest others follow, slowest first. Of
    equal latencies the earlier ops stay."""
    clock = FakeClock()
    rec = make_recorder(clock)
    for i in range(20):
        with rec.op(0, f"d/f{i}"):
            clock.advance(5 * 10**9 if i == 7 else 100 + i)
    phase = rec.finish(clock.now_ns())
    assert phase.slow_ops is not None
    # Op 7 starts after ops 0 to 6, 7 * 100 + (0 + 1 + ... + 6) = 721 ns.
    assert phase.slow_ops[0] == SlowOp(5 * 10**9, 7, 721, "d/f7", None)
    assert [op.op_index for op in phase.slow_ops[1:]] == [
        *range(19, 7, -1),
        6,
        5,
        4,
    ]
    assert phase.errno_counts == {}

    rec = make_recorder(clock)
    for _ in range(20):
        with rec.op(0):
            clock.advance(100)
    tied = rec.finish(clock.now_ns()).slow_ops
    assert tied is not None
    assert [op.op_index for op in tied] == list(range(16))


def test_discarded_span_adds_nothing() -> None:
    """The slowest span calls `discard`, so it adds no bytes, op, latency, op end,
    byte bucket, or slow op, and the next span still counts it in `op_index`."""
    clock = FakeClock()
    rec = make_recorder(clock)
    for i, (nbytes, ns) in enumerate([(100, 10), (200, 5000), (300, 30)]):
        with rec.op(nbytes, f"f{i}") as op:
            clock.advance(ns)
            if i == 1:
                op.discard()
    phase = rec.finish(clock.now_ns())
    assert (phase.ops, phase.bytes, phase.latencies_ns) == (
        2,
        400,
        array("q", [10, 30]),
    )
    assert (phase.op_ends_ns, phase.bytes_per_interval) == (
        array("q", [10, 5040]),
        (400,),
    )
    assert phase.slow_ops == (
        SlowOp(30, 2, 5010, "f2", None),
        SlowOp(10, 0, 0, "f0", None),
    )
    assert phase.errno_counts == {}


def test_op_handle_exposes_span_readings() -> None:
    clock = FakeClock(100)
    rec = make_recorder(clock)
    with rec.op(0) as op:
        assert (op.t0_ns, op.t1_ns) == (100, -1)
        clock.advance(7)
    assert (op.t0_ns, op.t1_ns) == (100, 107)
    assert rec.finish(clock.now_ns()).latencies_ns == array("q", [7])


def test_raised_op_counts_its_errno_and_competes() -> None:
    """An op that raises EIO and is retried counts under EIO and competes for
    `slow_ops` with its time to the raise, but adds no op or latency. An OSError
    without an errno counts as `OSError`, and any other exception counts nowhere."""
    clock = FakeClock()
    rec = make_recorder(clock)
    with rec.op(0, "f0"):
        clock.advance(100)
    for err, ns in ((OSError(errno.EIO, "io"), 300), (OSError("no errno"), 50)):
        with pytest.raises(OSError), rec.op(0, "f1"):
            clock.advance(ns)
            raise err
    with rec.op(0, "f1"):
        clock.advance(200)
    with pytest.raises(ValueError), rec.op(0, "f2"):
        clock.advance(400)
        raise ValueError("a bug")
    phase = rec.finish(clock.now_ns())
    assert (phase.ops, phase.latencies_ns) == (2, array("q", [100, 200]))
    assert phase.errno_counts == {"EIO": 1, "OSError": 1}
    assert (phase.op_ends_ns, phase.errors) == (
        array("q", [100, 650]),
        ((400, "EIO"), (450, "OSError")),
    )
    assert phase.slow_ops == (
        SlowOp(300, 1, 100, "f1", "EIO"),
        SlowOp(200, 3, 450, "f1", None),
        SlowOp(100, 0, 0, "f0", None),
        SlowOp(50, 2, 400, "f1", "OSError"),
    )


def _enoent_span(
    rec: Recorder, clock: FakeClock, ns: int, code: int = errno.ENOENT
) -> None:
    """Open one span on `rec` that lasts `ns` on `clock` and raises `code`,
    ENOENT unless given."""
    with pytest.raises(OSError), rec.op(0, "lost"):
        clock.advance(ns)
        raise OSError(code, "gone")


def test_end_at_last_op_cuts_the_window() -> None:
    """A window cut at its last op ends at the op that ended at 300 ns, whatever
    `t1` the caller gives, and keeps only the ENOENT that raised at 100 ns. The
    800 ns ENOENT after the op, the slowest span, leaves `slow_ops` and
    `errno_counts`. With no op the window ends at the first raise, 50 ns. A span
    that raised another errno, EIO at 150 ns after the last op, keeps the window
    open to its end and stays in `errno_counts`, while the ENOENT after it goes."""
    clock = FakeClock()
    rec = make_recorder(clock)
    rec.end_at_last_op("ENOENT")
    _enoent_span(rec, clock, 100)
    with rec.op(0, "won"):
        clock.advance(200)
    _enoent_span(rec, clock, 800)
    phase = rec.finish(clock.now_ns() + 5)
    assert (phase.t1_ns, phase.ops, phase.errno_counts, phase.errors) == (
        300,
        1,
        {"ENOENT": 1},
        ((100, "ENOENT"),),
    )
    assert phase.slow_ops == (
        SlowOp(200, 1, 100, "won", None),
        SlowOp(100, 0, 0, "lost", "ENOENT"),
    )
    idle_clock = FakeClock()
    idle = make_recorder(idle_clock)
    idle.end_at_last_op("ENOENT")
    _enoent_span(idle, idle_clock, 50)
    _enoent_span(idle, idle_clock, 70)
    done = idle.finish(1000)
    assert (done.t1_ns, done.ops, done.errors) == (50, 0, ((50, "ENOENT"),))
    eio_clock = FakeClock()
    eio = make_recorder(eio_clock)
    eio.end_at_last_op("ENOENT")
    with eio.op(0, "won"):
        eio_clock.advance(100)
    _enoent_span(eio, eio_clock, 50, errno.EIO)
    _enoent_span(eio, eio_clock, 10)
    late = eio.finish(1000)
    assert (late.t1_ns, late.errno_counts, late.errors) == (
        150,
        {"EIO": 1},
        ((150, "EIO"),),
    )


def test_cut_spans_leave_the_slow_ops_of_the_window() -> None:
    """An ENOENT of 50 ns, twenty ops of 10 to 29 ns, then twenty ENOENT spans
    of 100 to 119 ns that the cut drops, the last one failed rather than
    raised, leave `slow_ops` the 50 ns ENOENT and the 15 slowest ops, as if the
    dropped spans had never competed for it. With no op, the window keeps its
    first raise in `slow_ops` though 16 slower ENOENT spans followed it."""
    clock = FakeClock()
    rec = make_recorder(clock)
    _enoent_span(rec, clock, 50)
    for k in range(20):
        with rec.op(0):
            clock.advance(10 + k)
    for k in range(19):
        _enoent_span(rec, clock, 100 + k)
    with rec.op(0) as op:
        clock.advance(119)
        op.fail("ENOENT")
    rec.end_at_last_op("ENOENT")
    phase = rec.finish(clock.now_ns())
    assert (phase.t1_ns, phase.ops, phase.errno_counts, phase.errors) == (
        440,
        20,
        {"ENOENT": 1},
        ((50, "ENOENT"),),
    )
    assert phase.slow_ops is not None
    assert [(s.latency_ns, s.op_index, s.errno) for s in phase.slow_ops] == [
        (50, 0, "ENOENT"),
        *((29 - k, 20 - k, None) for k in range(15)),
    ]
    idle_clock = FakeClock()
    idle = make_recorder(idle_clock)
    idle.end_at_last_op("ENOENT")
    for ns in range(10, 27):
        _enoent_span(idle, idle_clock, ns)
    done = idle.finish(1000)
    assert (done.t1_ns, done.errors, done.slow_ops) == (
        10,
        ((10, "ENOENT"),),
        (SlowOp(10, 0, 0, "lost", "ENOENT"),),
    )


def test_failed_op_counts_its_errno_and_competes() -> None:
    """An op whose body calls `fail` counts under the errno it names and competes
    for `slow_ops` with its whole span, as an op that raised, and adds no bytes,
    op, latency, or op end, even after `discard` or `set_bytes`. The first name
    given is kept."""
    clock = FakeClock()
    rec = make_recorder(clock)
    with rec.op(10, "f0"):
        clock.advance(100)
    with rec.op(10, "f1") as op:
        clock.advance(300)
        op.set_bytes(5)
        op.fail("ESTALE")
        op.fail("EIO")
    with rec.op(10, "f2") as op:
        op.discard()
        op.fail("ENOENT")
        clock.advance(50)
    phase = rec.finish(clock.now_ns())
    assert (phase.ops, phase.bytes, phase.latencies_ns) == (
        1,
        10,
        array("q", [100]),
    )
    assert phase.errno_counts == {"ENOENT": 1, "ESTALE": 1}
    assert (phase.op_ends_ns, phase.errors) == (
        array("q", [100]),
        ((400, "ESTALE"), (450, "ENOENT")),
    )
    assert phase.slow_ops == (
        SlowOp(300, 1, 100, "f1", "ESTALE"),
        SlowOp(100, 0, 0, "f0", None),
        SlowOp(50, 2, 400, "f2", "ENOENT"),
    )


def test_merge_keeps_the_slowest_over_parts() -> None:
    """Parts' slow ops compete for one rank's 16 places and their errno counts
    add up."""

    def part(latencies: list[int], error: OSError | None = None) -> RankPhase:
        clock = FakeClock()
        rec = make_recorder(clock)
        for ns in latencies:
            with rec.op(0, f"a{ns}"):
                clock.advance(ns)
        if error is not None:
            with pytest.raises(OSError), rec.op(0, "a-err"):
                clock.advance(5)
                raise error
        return rec.finish(clock.now_ns())

    rec = make_recorder(FakeClock())
    rec.merge(part(list(range(10, 26)), OSError(errno.EIO, "io")))
    rec.merge(part([1000], OSError(errno.ESTALE, "stale")))
    phase = rec.finish(2000)
    assert phase.slow_ops is not None
    assert phase.slow_ops[0] == SlowOp(1000, 0, 0, "a1000", None)
    assert [op.latency_ns for op in phase.slow_ops] == [1000, *range(25, 10, -1)]
    assert phase.errno_counts == {"EIO": 1, "ESTALE": 1}


@pytest.mark.integration
def test_slow_ops_stay_bounded_at_a_million_ops() -> None:
    """A million ops, each slower than the last so that every one displaces a kept
    op, leave 16 slow ops and one count per errno. Marked integration because the
    million spans take about 2.5 s, over the unit suite's 2 s per test."""
    clock = FakeClock()
    rec = make_recorder(clock)
    codes = (errno.EIO, errno.ESTALE, errno.EINTR)
    for i in range(10**6):
        if i % 1000 == 999:
            with pytest.raises(OSError), rec.op(0, "f"):
                clock.advance(1)
                raise OSError(codes[i // 1000 % 3], "planted")
        with rec.op(0, "f"):
            clock.advance(i)
    phase = rec.finish(clock.now_ns())
    assert phase.ops == 10**6
    assert phase.slow_ops is not None
    assert [op.latency_ns for op in phase.slow_ops] == list(range(999_999, 999_983, -1))
    assert phase.errno_counts == {"EINTR": 333, "EIO": 334, "ESTALE": 333}


def test_nested_op_raises() -> None:
    rec = make_recorder(FakeClock())
    with rec.op(10):
        with pytest.raises(NestedSpanError), rec.op(20):
            pass
        with pytest.raises(NestedSpanError):
            rec.finish(0)
        with pytest.raises(NestedSpanError):
            rec.external(
                1,
                0,
                0,
                FioHistogram({}, 0, 0, 0.0),
                directions={},
                start_lag_ns=(0, 0),
                active_min_ns=1,
                exit_lag_ns=None,
                bytes_per_s=(),
            )
    phase = rec.finish(0)
    assert (phase.ops, phase.bytes) == (1, 10)


def test_co_recorder_shares_the_open_op() -> None:
    """A co-phase's recorder starts at its lead's `t0_ns` and keeps its own ops, and
    no span of either opens, and neither finishes, inside an open op of the
    other."""
    clock = FakeClock(100)
    append = Recorder(clock, rank=2, name="append", kind=SpanKind.MEASURED, t0_ns=100)
    seal = append.co("seal")
    with append.op(10):
        clock.advance(3)
        with pytest.raises(NestedSpanError) as nested, seal.op(0):
            pass
        with pytest.raises(NestedSpanError):
            seal.finish(0)
    with seal.op(1):
        clock.advance(5)
        with pytest.raises(NestedSpanError):
            append.finish(0)
    a, s = append.finish(clock.now_ns()), seal.finish(clock.now_ns())

    assert str(nested.value) == (
        "op of phase seal opened inside an open op of phase append"
    )
    assert [(p.name, p.rank, p.kind, p.t0_ns, p.t1_ns) for p in (a, s)] == [
        ("append", 2, SpanKind.MEASURED, 100, 108),
        ("seal", 2, SpanKind.MEASURED, 100, 108),
    ]
    assert [(p.ops, p.bytes, p.latencies_ns) for p in (a, s)] == [
        (1, 10, array("q", [3])),
        (1, 1, array("q", [5])),
    ]


def test_failed_op_not_recorded() -> None:
    clock = FakeClock()
    rec = make_recorder(clock)
    error = OSError("disk gone")
    with pytest.raises(OSError) as raised, rec.op(4096):
        clock.advance(100)
        raise error
    assert raised.value is error
    phase = rec.finish(100)
    assert (phase.ops, phase.bytes, list(phase.bytes_per_s)) == (0, 0, [])
    assert (phase.first_op_offset_ns, phase.first_op_ns) == (None, None)


def test_negative_amounts_raise() -> None:
    clock = FakeClock()
    with pytest.raises(ValueError):
        clock.advance(-1)
    rec = make_recorder(clock)
    with pytest.raises(ValueError), rec.op(1) as op:
        op.set_bytes(-1)
    with pytest.raises(ValueError):
        rec.set_logical_bytes(-1)


@pytest.mark.parametrize(("per_rank", "expected"), [((3, 5), 8), ((None, None), None)])
def test_logical_bytes_reduce(
    per_rank: tuple[int | None, int | None], expected: int | None
) -> None:
    ranks = []
    for r, n in enumerate(per_rank):
        rec = Recorder(
            FakeClock(), rank=r, name="save", kind=SpanKind.MEASURED, t0_ns=0
        )
        if n is not None:
            rec.set_logical_bytes(n)
        ranks.append(rec.finish(1000))
    assert reduce_phase(ranks, skew_bound_ns=0).logical_bytes == expected


@pytest.mark.parametrize(
    ("start_ns", "duration_ns", "expected"),
    [
        pytest.param(0, 1_000_000_000, [100], id="ends_on_boundary"),
        pytest.param(1_500_000_000, 0, [0, 100], id="zero_length"),
        pytest.param(500_000_000, 750_000_000, [66, 34], id="remainder_to_last"),
        pytest.param(999_999_999, 2, [50, 50], id="one_ns_each_side"),
    ],
)
def test_bytes_per_s_split(
    start_ns: int, duration_ns: int, expected: list[int]
) -> None:
    clock = FakeClock()
    rec = make_recorder(clock)
    clock.advance(start_ns)
    with rec.op(100):
        clock.advance(duration_ns)
    assert list(rec.finish(clock.now_ns()).bytes_per_s) == expected
