# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Per-rank phase timing: `Recorder` times each op of one rank's phase, or takes the
totals of a phase an external tool timed, and returns the totals, each op's latency
and end, byte buckets, errors, and slowest ops as a `RankPhase`. `credit_seconds`
splits one span's bytes over the buckets it covers."""

from __future__ import annotations

import errno
import heapq
import itertools
from array import array
from collections import Counter
from collections.abc import Iterator, Mapping, MutableSequence, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from prism_bench.clock import Clock
from prism_bench.stats import (
    INTERVAL_NS,
    Direction,
    DirectionShare,
    FioHistogram,
    FoldedOps,
    LogHistogram,
)

_SECOND_NS = 10**9
SLOW_OPS_PER_RANK = 16
"""How many of its slowest ops one rank keeps per phase."""


class SlowOp(NamedTuple):
    """One of a rank's slowest ops in a phase. `op_index` counts the spans the
    recording process opened in the phase before this one, from 0, `offset_ns` is
    the op's start minus the phase's `t0_ns`, `path` is the path the scenario passed
    to `Recorder.op`, or None, and `errno` is the errno name of the `OSError` the op
    raised or that `OpHandle.fail` named, or None for an op that completed. A raised
    op's latency runs to the raise, and a failed one's to the end of its span."""

    latency_ns: int
    op_index: int
    offset_ns: int
    path: str | None
    errno: str | None


class SpanKind(Enum):
    """Whether a phase warms the target up or is measured."""

    WARMUP = "warmup"
    MEASURED = "measured"


@dataclass(frozen=True)
class RankPhase:
    """One rank's measurement of one phase, with times in ns on the rank's own clock.

    `bytes` and `ops` count the ops that completed, `latencies_ns` holds their
    latencies, and `op_ends_ns` their ends minus `t0_ns`, in the same order.
    `bytes_per_interval[k]` holds the bytes credited to interval k of
    `INTERVAL_NS` after `t0_ns`, and `bytes_per_s[k]` the sum of those in whole
    second k. Each op splits its bytes over the intervals its span covers in
    proportion to the overlap, rather than crediting the one it ended in, so rates
    do not alias when ops last a sizable part of an interval. `errors` holds each
    op that raised an `OSError` or called `OpHandle.fail`, as its raise or span end
    minus `t0_ns` and its errno name, in the order the ops ended. `first_op_offset_ns`
    is the first op's start minus `t0_ns`, and `first_op_ns` its latency. Both are None
    when no op completed. `logical_bytes` is the tensor bytes a checkpoint phase moved,
    and None for every other phase. `start_lag_ns` is set by an external tool or by
    `Recorder.merge`, and `start_lag_min_ns` and `exit_lag_ns` only by an external tool.
    A phase fio timed holds a `FioHistogram` and its `directions`, the share of each
    direction it moved data in, which is None for every other phase. Its `t1_ns - t0_ns`
    is fio's IO window, which began between `start_lag_min_ns` and `start_lag_ns` after
    `t0_ns`, and its `bytes_per_s` counts seconds from that window's start rather than
    from `t0_ns`. Its `active_min_ns` is the least time the rank's IO can have lasted,
    which is None for every other phase, whose whole window was active. `runtime_ns`
    is how long after the window's start the tool stopped issuing new IO, or None
    when it issued IO until it finished. `slow_ops` holds the rank's
    `SLOW_OPS_PER_RANK` slowest ops, raised and failed ops included, slowest first,
    and `errno_counts` the count of `errors` per errno name. Those two and
    `op_ends_ns` are None for a phase an external tool timed, whose `bytes_per_interval`
    and `errors` are empty. `finish` returns `op_ends_ns` as an `array("q")`, like
    `latencies_ns`, so a phase of millions of ops keeps 8 bytes per op end. A forked
    worker process, such as an `agent.session` agent, sends its phase to its rank as
    JSON, so `bytes_per_interval` and `errors` are tuples and the worker sends
    `op_ends_ns` as a list. `indexed`, which the runner sets after the phase ends, is
    true when `op_range` gave the rank an index under a stonewall. `ops_end_ns` is the
    clock reading `Recorder.end_ops` took after the rank's last op, set only by a phase
    that does more work in its window after its ops, and None otherwise. `folded`
    holds, in a phase of more than `HISTOGRAM_THRESHOLD` pooled samples, the rank's
    latencies and op ends as `fold_ops` folds them for rank 0, with `latencies_ns`
    their `LogHistogram` and `op_ends_ns` None, and is None otherwise.
    """

    rank: int
    name: str
    kind: SpanKind
    t0_ns: int
    t1_ns: int
    bytes: int
    ops: int
    latencies_ns: array[int] | LogHistogram | FioHistogram
    logical_bytes: int | None = None
    first_op_offset_ns: int | None = None
    first_op_ns: int | None = None
    bytes_per_s: Sequence[int] = ()
    start_lag_ns: int | None = None
    start_lag_min_ns: int | None = None
    exit_lag_ns: int | None = None
    active_min_ns: int | None = None
    runtime_ns: int | None = None
    directions: Mapping[Direction, DirectionShare] | None = None
    slow_ops: tuple[SlowOp, ...] | None = None
    errno_counts: Mapping[str, int] | None = None
    op_ends_ns: Sequence[int] | None = None
    bytes_per_interval: Sequence[int] = ()
    errors: Sequence[tuple[int, str]] = ()
    indexed: bool = False
    ops_end_ns: int | None = None
    folded: FoldedOps | None = None


class NestedSpanError(RuntimeError):
    """An op span opened, or the phase finished, while another op span was open.
    Spans never nest, so this is a bug in the scenario that timed the ops."""


class OpHandle:
    """The open op's byte count, which starts as the `nbytes` passed to `Recorder.op`
    and changes only through `set_bytes`, whether `discard` was called, and the
    errno name `fail` was given, if any. `t0_ns` and `t1_ns` are the clock
    readings that bound the span, -1 until the span reads them, so after the
    `with` block a scenario can split the op's latency at a reading of its own
    without a second reading at the start."""

    __slots__ = ("_discarded", "_failed", "_nbytes", "t0_ns", "t1_ns")

    def __init__(self, nbytes: int) -> None:
        self._nbytes = nbytes
        self._discarded = False
        self._failed: str | None = None
        self.t0_ns = -1
        self.t1_ns = -1

    def discard(self) -> None:
        """Mark the open op as not an op, for a span whose work never completed,
        such as a wait that timed out. Raises nothing."""
        self._discarded = True

    def fail(self, name: str) -> None:
        """Mark the open op as failed with the errno `name`, such as `ESTALE`, for
        an op whose body met a storage error that a helper returned instead of
        raising. The op then counts as one that raised an `OSError` with that
        errno, its time to the end of its span. The first call's `name` is kept.
        Raises nothing."""
        if self._failed is None:
            self._failed = name

    def set_bytes(self, n: int) -> None:
        """Replace the byte count with `n`, the bytes the op actually moved. Raises
        `ValueError` when `n` is negative."""
        if n < 0:
            raise ValueError(f"an op cannot move {n} bytes")
        self._nbytes = n


class Recorder:
    """Times the ops of one rank's phase. `t0_ns` is the phase start the caller read
    from `clock`, before the first op. `co` gives the recorder of a phase that
    shares this one's window."""

    def __init__(
        self, clock: Clock, *, rank: int, name: str, kind: SpanKind, t0_ns: int
    ) -> None:
        self._clock = clock
        self._rank = rank
        self._name = name
        self._kind = kind
        self._t0_ns = t0_ns
        self._bytes = 0
        self._latencies_ns = array("q")
        self._ends_ns = array("q")
        self._op_bytes = array("q")
        # The intervals that merged parts credited. `finish` adds this process's ops.
        self._bytes_per_interval = array("q")
        self._first_op_offset_ns: int | None = None
        self._first_op_ns: int | None = None
        # The name of the phase whose op is open, if any, one cell that `co`
        # shares, so no span of one phase of a window opens inside another's.
        self._open: list[str | None] = [None]
        self._external: RankPhase | None = None
        self._logical_bytes: int | None = None
        self._start_lag_ns: int | None = None
        self._ops_end_ns: int | None = None
        self._cut_errno: str | None = None
        self._spans = 0
        # A min-heap of (latency, -arrival, op), so the fastest kept op, and of
        # equal latencies the latest, leaves first.
        self._slow: list[_Kept] = []
        # The latest run of spans that ended with one errno name, in a heap of its
        # own until another span ends it, so a cut that drops the run leaves the
        # ops it would have evicted from `_slow`.
        self._tail: list[_Kept] = []
        self._tail_name: str | None = None
        self._tail_first: _Kept | None = None
        self._arrivals = itertools.count()
        self._errors: list[tuple[int, str]] = []

    @property
    def t0_ns(self) -> int:
        """The phase start the recorder was built with."""
        return self._t0_ns

    def co(self, name: str) -> Recorder:
        """Return the recorder of phase `name`, which shares this phase's window: its
        clock, rank, kind, and `t0_ns`, and its open op, so an op of either opened
        inside an open op of the other raises `NestedSpanError`, and so does a
        `finish` of either while one is open. Raises nothing."""
        rec = Recorder(
            self._clock, rank=self._rank, name=name, kind=self._kind, t0_ns=self._t0_ns
        )
        rec._open = self._open
        return rec

    @contextmanager
    def op(self, nbytes: int, path: str | None = None) -> Iterator[OpHandle]:
        """Time one op that moves `nbytes` unless the body calls `set_bytes`.

        The span runs from a clock read on entry to one on exit. `path` names the
        file the op touched, kept only when the op is one of the phase's
        `slow_ops`. An op whose body raises adds nothing to the phase's bytes, ops,
        or latencies, and the exception propagates unchanged. One that raises an
        `OSError` counts in `errno_counts` under its errno name and competes for
        `slow_ops` with its time to the raise, read after the span. An op whose
        body calls `fail` and ends normally counts the same way under the errno
        name it gave, with its span as its time. An op whose body calls `discard`
        and neither `fail` nor raises adds nothing to the phase's bytes,
        ops, latencies, op ends, byte buckets, or `slow_ops`, and still counts in
        the `op_index` of later ops. Raises `NestedSpanError` on entry when an op
        of this phase, or of a phase that shares its window, is already open. The
        open op is unaffected.
        """
        gate = self._open
        if gate[0] is not None:
            raise NestedSpanError(
                f"op of phase {self._name} opened inside an open op of phase {gate[0]}"
            )
        gate[0] = self._name
        index = self._spans
        self._spans = index + 1
        handle = OpHandle(nbytes)
        try:
            op_t0 = handle.t0_ns = self._clock.now_ns()
            yield handle
            op_t1 = handle.t1_ns = self._clock.now_ns()
        except OSError as err:
            self._raised(op_t0, index, path, err)
            raise
        finally:
            gate[0] = None
        if handle._failed is not None:
            self._error(op_t0, op_t1 - op_t0, index, path, handle._failed)
        elif not handle._discarded:
            self._record(op_t0, op_t1, handle._nbytes, index, path)

    def end_ops(self) -> None:
        """Read the clock once to mark the end of the phase's ops, before work the
        phase does in its window after them, such as a directory fsync. `finish`
        returns the reading as `ops_end_ns`. Raises nothing."""
        self._ops_end_ns = self._clock.now_ns()

    def end_at_last_op(self, errno_name: str) -> None:
        """End the phase's window where its last span that did not raise
        `errno_name` ended, for a phase whose spans after that measure nothing it
        reports, such as the renames of `coord.claim` that fail with ENOENT after a
        rank's last win. A span that raised another errno counts as such a span, so
        it stays in the window. With no such span the window ends where the first
        raised span ended. `finish` then returns that end as `t1_ns`, whatever
        `t1_ns` it is given, and drops each span that raised `errno_name` and ended
        after it from `errors`, `errno_counts`, and `slow_ops`. A dropped span
        never takes the place of a kept op in `slow_ops`. Reads no clock and
        raises nothing."""
        self._cut_errno = errno_name

    def external(
        self,
        duration_ns: int,
        nbytes: int,
        ops: int,
        latencies: FioHistogram,
        *,
        directions: Mapping[Direction, DirectionShare],
        start_lag_ns: tuple[int, int],
        active_min_ns: int,
        exit_lag_ns: int | None,
        bytes_per_s: Sequence[int],
        runtime_ns: int | None = None,
    ) -> None:
        """Take the phase's totals from an external tool that timed it, such as fio.

        `finish` then returns them with `t1_ns - t0_ns == duration_ns`, whatever
        `t1_ns` it is given, since the tool's own clock timed the IO. `duration_ns`
        is the tool's IO window, `start_lag_ns` the earliest and latest time from `t0`
        to that window's start, `active_min_ns` the least time the IO can have lasted,
        `exit_lag_ns` the time from the tool's last output stamp to its exit, and
        `bytes_per_s` the per-second buckets it logged, counted from the window's start.
        `runtime_ns` is how long after that start the tool stopped issuing new IO,
        or None when it issued IO until it finished.
        A phase uses either `op` or `external`. Raises `NestedSpanError` when an op is
        open.
        """
        if self._open[0] is not None:
            raise NestedSpanError(f"phase {self._name} took totals inside an open op")
        self._external = RankPhase(
            rank=self._rank,
            name=self._name,
            kind=self._kind,
            t0_ns=self._t0_ns,
            t1_ns=self._t0_ns + duration_ns,
            bytes=nbytes,
            ops=ops,
            latencies_ns=latencies,
            bytes_per_s=tuple(bytes_per_s),
            start_lag_min_ns=start_lag_ns[0],
            start_lag_ns=start_lag_ns[1],
            exit_lag_ns=exit_lag_ns,
            active_min_ns=active_min_ns,
            runtime_ns=runtime_ns,
            directions=dict(directions),
        )

    def merge(self, part: RankPhase) -> None:
        """Add `part`, a phase another process on this host timed with `op` spans
        against this recorder's `t0_ns`, as if its spans had been recorded here.

        Bytes, ops, latencies, op ends, byte buckets, and errors add up exactly,
        since each op credited its own intervals and every process reads the
        host's one monotonic clock. `start_lag_ns` keeps the larger value. The first op
        kept is the one with the later `first_op_offset_ns`, so for parts that are
        agents of one rank `first_op_offset_max_ns` marks when the last agent started,
        which the herd window of docs/metrics.md needs. The part's slow ops, if any,
        compete with this recorder's for `slow_ops`, keeping their own `op_index`.
        Raises `ValueError` when `part.t0_ns` differs, `TypeError` when it has no op
        ends or its latencies are a histogram rather than op samples, and
        `NestedSpanError` when an op is open.
        """
        if self._open[0] is not None:
            raise NestedSpanError(f"phase {self._name} merged inside an open op")
        if part.t0_ns != self._t0_ns:
            raise ValueError(f"part starts at {part.t0_ns}, not at {self._t0_ns}")
        if part.op_ends_ns is None or not isinstance(part.latencies_ns, array):
            raise TypeError("only a phase timed by op spans merges")
        for op in part.slow_ops or ():
            self._keep(op)
        self._errors += [(at, name) for at, name in part.errors]
        self._bytes += part.bytes
        self._latencies_ns.extend(part.latencies_ns)
        self._ends_ns.extend(part.op_ends_ns)
        # The part's bytes are already in its buckets; zeros keep `finish`'s zip of
        # ends, latencies, and op bytes aligned for ops timed here later.
        self._op_bytes.extend([0] * len(part.op_ends_ns))
        buckets = self._bytes_per_interval
        if len(buckets) < len(part.bytes_per_interval):
            buckets.extend([0] * (len(part.bytes_per_interval) - len(buckets)))
        for k, v in enumerate(part.bytes_per_interval):
            buckets[k] += v
        if part.start_lag_ns is not None:
            self._start_lag_ns = max(self._start_lag_ns or 0, part.start_lag_ns)
        held = self._first_op_offset_ns
        offset = part.first_op_offset_ns
        if offset is not None and (held is None or offset > held):
            self._first_op_offset_ns = offset
            self._first_op_ns = part.first_op_ns

    def set_logical_bytes(self, n: int) -> None:
        """Set the phase's `logical_bytes` to `n`, the tensor bytes its ops saved or
        loaded, which a checkpoint scenario calls once per phase. Raises `ValueError`
        when `n` is negative."""
        if n < 0:
            raise ValueError(f"a phase cannot hold {n} logical bytes")
        self._logical_bytes = n

    def finish(self, t1_ns: int) -> RankPhase:
        """Return the phase that ended at `t1_ns`, or the totals `external` took.
        The caller reads `t1_ns` first, so the byte buckets this builds from the
        ops' spans fall after the phase window. Raises `NestedSpanError` when an op
        is still open."""
        if self._open[0] is not None:
            raise NestedSpanError(f"phase {self._name} finished inside an open op")
        if self._external is not None:
            return self._external
        errors, cut_errno = tuple(self._errors), self._cut_errno
        heap, tail = list(self._slow), self._tail
        cut: int | None = None
        if cut_errno is not None and (self._ends_ns or errors):
            kept = [at for at, name in errors if name != cut_errno]
            ends = [*self._ends_ns, *kept]
            cut = max(ends) if ends else min(at for at, _ in errors)
            t1_ns = self._t0_ns + cut
            errors = tuple(e for e in errors if e[1] != cut_errno or e[0] <= cut)
            if self._tail_name == cut_errno and not ends:
                assert self._tail_first is not None  # set with `_tail_name`
                tail = [self._tail_first]
        for entry in sorted(tail, key=_arrival):
            if cut is None or _within(entry[2], cut_errno, cut):
                _push(heap, entry)
        slow = [s for s in sorted(heap, reverse=True) if _within(s[2], cut_errno, cut)]
        fine = array("q", self._bytes_per_interval)
        for end, latency, nbytes in zip(
            self._ends_ns, self._latencies_ns, self._op_bytes
        ):
            credit_seconds(fine, end - latency, end, nbytes, INTERVAL_NS)
        per_s = _SECOND_NS // INTERVAL_NS
        return RankPhase(
            rank=self._rank,
            name=self._name,
            kind=self._kind,
            t0_ns=self._t0_ns,
            t1_ns=t1_ns,
            bytes=self._bytes,
            ops=len(self._latencies_ns),
            latencies_ns=array("q", self._latencies_ns),
            logical_bytes=self._logical_bytes,
            first_op_offset_ns=self._first_op_offset_ns,
            first_op_ns=self._first_op_ns,
            bytes_per_s=array(
                "q", (sum(fine[k : k + per_s]) for k in range(0, len(fine), per_s))
            ),
            start_lag_ns=self._start_lag_ns,
            slow_ops=tuple(op for *_, op in slow),
            errno_counts=dict(sorted(Counter(n for _, n in errors).items())),
            op_ends_ns=array("q", self._ends_ns),
            bytes_per_interval=tuple(fine),
            errors=errors,
            ops_end_ns=self._ops_end_ns,
        )

    def _record(
        self, op_t0: int, op_t1: int, nbytes: int, index: int, path: str | None
    ) -> None:
        if self._tail_name is not None:
            self._end_tail()
        latency = op_t1 - op_t0
        if self._first_op_ns is None:
            self._first_op_offset_ns = op_t0 - self._t0_ns
            self._first_op_ns = latency
        self._bytes += nbytes
        self._latencies_ns.append(latency)
        self._ends_ns.append(op_t1 - self._t0_ns)
        self._op_bytes.append(nbytes)
        slow = self._slow
        if len(slow) < SLOW_OPS_PER_RANK or latency > slow[0][0]:
            self._keep(SlowOp(latency, index, op_t0 - self._t0_ns, path, None))

    def _raised(self, op_t0: int, index: int, path: str | None, err: OSError) -> None:
        code = err.errno
        name = "OSError" if code is None else errno.errorcode.get(code, str(code))
        self._error(op_t0, self._clock.now_ns() - op_t0, index, path, name)

    def _error(
        self, op_t0: int, latency: int, index: int, path: str | None, name: str
    ) -> None:
        self._errors.append((op_t0 + latency - self._t0_ns, name))
        op = SlowOp(latency, index, op_t0 - self._t0_ns, path, name)
        entry = (latency, -next(self._arrivals), op)
        if name != self._tail_name:
            self._end_tail()
            self._tail_name, self._tail_first = name, entry
        _push(self._tail, entry)

    def _end_tail(self) -> None:
        """Move the latest run of same-errno spans into the slow ops, in the order
        they arrived, as if each had competed when it ended."""
        for entry in sorted(self._tail, key=_arrival):
            _push(self._slow, entry)
        self._tail, self._tail_name, self._tail_first = [], None, None

    def _keep(self, op: SlowOp) -> None:
        """Keep `op` when it is slower than the fastest kept op or fewer than
        `SLOW_OPS_PER_RANK` are kept, dropping the fastest when full."""
        _push(self._slow, (op.latency_ns, -next(self._arrivals), op))


_Kept = tuple[int, int, SlowOp]
"""A kept slow op, `(latency, -arrival, op)`."""


def _arrival(entry: _Kept) -> int:
    return -entry[1]


def _push(heap: list[_Kept], entry: _Kept) -> None:
    """Keep `entry` in `heap` when it is slower than the fastest kept op or fewer
    than `SLOW_OPS_PER_RANK` are kept, dropping the fastest when full."""
    if len(heap) < SLOW_OPS_PER_RANK:
        heapq.heappush(heap, entry)
    elif entry[0] > heap[0][0]:
        heapq.heapreplace(heap, entry)


def _within(op: SlowOp, cut_errno: str | None, cut: int | None) -> bool:
    """Whether `op` stays in a window that a cut at `cut` ns ends, which drops
    each span of `cut_errno` that ended after it."""
    return cut is None or op.errno != cut_errno or op.offset_ns + op.latency_ns <= cut


def credit_seconds(
    buckets: MutableSequence[int],
    start: int,
    end: int,
    nbytes: int,
    width_ns: int = _SECOND_NS,
) -> None:
    """Add `nbytes`, moved from `start` to `end` ns, to the buckets of `width_ns`,
    whole seconds unless given, that the span covers, in proportion to the overlap,
    growing `buckets` as needed. Each bucket gets the bytes credited up to its end
    less those credited up to its start, each rounded down, so any run of buckets
    holds its exact share rounded down or up, and buckets of 100 ms summed per
    second equal buckets of 1 s. An empty span credits the bucket it falls in.
    Raises nothing."""
    first = start // width_ns
    last = first if end == start else (end - 1) // width_ns
    if len(buckets) <= last:
        buckets.extend([0] * (last + 1 - len(buckets)))
    done = 0
    for k in range(first, last):
        upto = nbytes * ((k + 1) * width_ns - start) // (end - start)
        buckets[k] += upto - done
        done = upto
    buckets[last] += nbytes - done
