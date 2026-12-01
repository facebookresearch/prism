# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""An exhaustive small-model check of the `coord.lock` exclusion verdict.

Each rank runs the real ops: `LockScenario._locked_increment` and
`LockScenario._keep_step`, op after op, on one counter. Its `os.pread`,
`os.pwrite`, and lock calls go to an in-memory file. A plan gives each 8-byte
transfer of a rank, a `pread_at` or `pwrite_full` of the slot or the counter, one
`Variant`: whole, short then completed at a split point, short then failed with
EIO, or, for a pwrite, a call that returns 0, or one that lands bytes it does
not report and raises EIO. `explore` then runs every
interleaving of the ranks' syscalls that the lock mode allows: under `exclude`, a
lock call waits while the other rank holds the lock, and under `overlap` lock
calls return at once, so a read can land between the calls of another rank's
short write and see bytes of two values. Each syscall is one atomic step on the
file, so the model never tears the bytes of one call. Ranks are run again from
the start whenever a read returns, with every read result so far, so the bytes
each rank writes are those its real code computes.
States that equal each other merge, and `paths` counts the interleavings.

At the end of each interleaving, the real `judge_lock` judges what the ranks
kept, as `LockScenario._kept` gives it after a JSON round trip, the way verify
gets it. The ground truth comes from the interleaving: a find, the first read of
the slot in an op, is a true overlap when one of its calls ran while another rank
was between its lock and unlock calls, or another rank took the lock between two
of its calls. Another rank's whole hold of the lock between the finder's lock
call and its first read is an overlap too, which the model does not count, so
it can only call more counted finds invented, never fewer. `Outcomes` groups
the interleavings by the
record, the inputs of `judge_lock`. A find is provable when every interleaving
with that record makes it a true overlap, clear when none does, and ambiguous
otherwise, so what is ambiguous comes from the recorded facts alone."""

from __future__ import annotations

import errno
import fcntl
import itertools
import json
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from prism_bench.scenarios import coord
from prism_bench.scenarios.base import Check, Store
from prism_bench.storage.faults import Fault, HeldFd

FD = 1 << 20
"""The fd of the in-memory counter, above any real fd."""

Variant = tuple[str, int]
"""`("whole", 0)`, `("split", s)` for s bytes then the rest, `("fail", s)` for s
bytes then EIO, EIO at once for s = 0, `("zero", 0)`, a pwrite that returns 0,
`("land", s)`, a pwrite that lands s bytes and raises EIO without reporting
them, or `("reland", s)`, a pwrite that reports s bytes, then a call that lands
1 byte and raises EIO without reporting it."""
WHOLE: Variant = ("whole", 0)
Mode = Literal["exclude", "overlap"]
Plan = tuple[tuple[int, Variant], ...]
"""A rank's non-whole transfers, by the index of the transfer in its run."""

# An event: ("L",), ("U",), ("W", offset, bytes moved), ("R", offset, most
# bytes the call may return, "find" or "back" for a slot read, else "").
Event = tuple[Any, ...]


class _Suspend(BaseException):
    """A read whose result the interleaving has not given yet."""


@dataclass
class _Tracer:
    plan: dict[int, Variant]
    reads: tuple[bytes, ...]
    events: list[Event] = field(default_factory=list)
    kinds: list[tuple[str, int]] = field(default_factory=list)
    call: int = 0
    served: int = 0
    slot_reads: int = 0
    tag: str = ""

    def _start(self, size: int, kind: str, offset: int) -> tuple[Variant, int]:
        if size == 8:
            self.kinds.append((kind, offset))
            self.call = 0
            if kind == "R" and offset == 8:
                self.slot_reads += 1
                self.tag = "find" if self.slot_reads == 1 else "back"
            elif kind == "R":
                self.tag = ""
        else:
            self.call += 1
        return self.plan.get(len(self.kinds) - 1, WHOLE), self.call

    def lock(self, fd: int, op: int) -> None:
        self.events.append(("U",) if op == fcntl.LOCK_UN else ("L",))
        self.slot_reads = 0

    def pwrite(self, fd: int, data: bytes, offset: int) -> int:
        (kind, s), c = self._start(len(data), "W", offset)
        if kind == "zero" and c == 0:
            return 0
        if kind == "fail" and c == (1 if s else 0):
            raise OSError(errno.EIO, "model EIO")
        if kind == "land" and c == 0 or kind == "reland" and c == 1:
            self.events.append(("W", offset, bytes(data[: s if c == 0 else 1])))
            raise OSError(errno.EIO, "model EIO after landing bytes")
        n = s if kind in ("split", "fail", "reland") and c == 0 else len(data)
        self.events.append(("W", offset, bytes(data[:n])))
        return n

    def pread(self, fd: int, size: int, offset: int) -> bytes:
        (kind, s), c = self._start(size, "R", offset)
        if kind == "fail" and c == (1 if s else 0):
            raise OSError(errno.EIO, "model EIO")
        limit = s if kind in ("split", "fail") and c == 0 else size
        self.events.append(("R", offset, limit, self.tag))
        if self.served < len(self.reads):
            self.served += 1
            return self.reads[self.served - 1]
        raise _Suspend


class _Held(HeldFd):
    def get(self) -> int:
        return FD

    def drop(self) -> Fault | None:
        return None


_ACTIVE: list[_Tracer] = []
_REAL_PREAD = os.pread
_REAL_PWRITE = os.pwrite


def _pread(fd: int, size: int, offset: int) -> bytes:
    if fd == FD:
        return _ACTIVE[-1].pread(fd, size, offset)
    return _REAL_PREAD(fd, size, offset)


def _pwrite(fd: int, data: Any, offset: int) -> int:
    if fd == FD:
        return _ACTIVE[-1].pwrite(fd, data, offset)
    return _REAL_PWRITE(fd, data, offset)


def _lock(fd: int, op: int) -> None:
    _ACTIVE[-1].lock(fd, op)


def install(setattr_: Callable[[Any, str, Any], None]) -> None:
    """Route `os.pread`, `os.pwrite`, and the `fcntl` lock call of `coord` on `FD`
    to the active tracer, through `setattr_`, as `monkeypatch.setattr`."""
    setattr_(os, "pread", _pread)
    setattr_(os, "pwrite", _pwrite)
    setattr_(coord, "_FD_LOCKS", {**coord._FD_LOCKS, "fcntl": _lock})


@dataclass(frozen=True)
class Trace:
    events: tuple[Event, ...]
    kept: str | None
    """`LockScenario._kept` as JSON once the rank ran every op, else None."""
    kinds: tuple[tuple[str, int], ...]


def run_rank(rank: int, ops: int, plan: Plan, reads: tuple[bytes, ...]) -> Trace:
    """Run `ops` real ops of `rank` with `plan`, each read returning the next of
    `reads`, up to the first read past them or the end."""
    tracer = _Tracer(dict(plan), reads)
    _ACTIVE.append(tracer)
    scen = coord.LockScenario()
    scen._fds = [_Held("counter-0", FD)]
    scen._lock = coord.FdLock("fcntl")
    scen._uses, scen._unsure = [0], [0]
    scen._check = Check(Store(), "lock", None, frozenset(), frozenset(), "ops")
    try:
        for n in range(ops):
            owner = coord.owner_mark(rank, n)
            _, step = scen._locked_increment(0, False, owner, None, lambda: 0)
            scen._keep_step(f"rank {rank} counter-0 op {n}", 0, owner, step)
    except _Suspend:
        return Trace(tuple(tracer.events), None, tuple(tracer.kinds))
    finally:
        _ACTIVE.pop()
    kept = json.dumps(scen._kept())
    return Trace(tuple(tracer.events), kept, tuple(tracer.kinds))


def transfers(rank: int, ops: int, plan: Plan) -> tuple[tuple[str, int], ...]:
    """Return the kind, `R` or `W`, and offset of each transfer of a run of `rank`
    with `plan` alone, every read returning 8 zero bytes."""
    reads: tuple[bytes, ...] = ()
    while (trace := run_rank(rank, ops, plan, reads)).kept is None:
        reads += (bytes(trace.events[-1][2]),)
    return trace.kinds


@dataclass
class Finding:
    """The verdict on one record, and the truth over every interleaving with it."""

    checked: int
    violations: int
    judged: list[bool]
    finds: list[tuple[int, int]]
    truth: list[set[bool]]
    overlapped: set[bool] = field(default_factory=set)
    example: str = ""
    ahead: set[bool] = field(default_factory=set)
    """Whether a find read bytes that look like the mark of an op not yet
    started, by interleaving."""

    @property
    def lost(self) -> int:
        """The violations beyond the counted finds, the lost updates."""
        return self.violations - (len(self.judged) - sum(self.judged))


@dataclass
class Outcomes:
    """Every record reached, with its verdict and truth, and counts."""

    records: dict[str, Finding] = field(default_factory=dict)
    paths: int = 0
    states: int = 0
    healthy: dict[str, int] = field(default_factory=dict)
    """The record of each run with no failed call under `exclude`, and its ops."""


def _judged_part(kept: list[Any]) -> list[Any]:
    """Return what `judge_lock` reads of a rank's kept tuple: all but the fault
    doc and what ended a wait."""
    return [x for x in kept if not isinstance(x, dict | str) and x is not None]


def _apply(file: bytes, offset: int, data: bytes) -> bytes:
    if len(file) < offset:
        file += bytes(offset - len(file))
    return file[:offset] + data + file[offset + len(data) :]


class _Node:
    """A rank's run after some read results: its trace, and the node after each
    result of its next read."""

    __slots__ = ("events", "kept", "kids", "ops", "plan", "rank", "reads")

    def __init__(self, rank: int, ops: int, plan: Plan, reads: tuple[bytes, ...]):
        trace = run_rank(rank, ops, plan, reads)
        self.events, self.kept, self.reads = trace.events, trace.kept, reads
        self.kids: dict[bytes, _Node] = {}
        self.rank, self.ops, self.plan = rank, ops, plan

    def after(self, got: bytes) -> _Node:
        kid = self.kids.get(got)
        if kid is None:
            kid = _Node(self.rank, self.ops, self.plan, self.reads + (got,))
            self.kids[got] = kid
        return kid


def explore(
    mode: Mode, ops: Sequence[int], plans: Sequence[Plan], out: Outcomes, name: str
) -> None:
    """Run every interleaving of the ranks, rank r with `ops[r]` ops and `plans[r]`,
    that `mode` allows, and add each end to `out`."""
    n = len(ops)
    memo: dict[Any, int] = {}
    clean = all(
        not any(v[0] in ("fail", "zero", "land", "reland") for _, v in p) for p in plans
    )

    def end(nodes: tuple[_Node, ...], file: bytes, truth: Any, crossed: bool) -> None:
        kept = [json.loads(node.kept or "") for node in nodes]
        held = int.from_bytes(file[:8], "little")
        key = json.dumps([held, [_judged_part(k) for k in kept]])
        finds = [coord._rank_op(find[2]) for k in kept for find in k[4]]
        got = out.records.get(key)
        if got is None:
            tally, judged = coord.judge_lock("fcntl", [held], kept)
            reads = tuple(node.reads for node in nodes)
            got = Finding(
                tally.checked,
                tally.violations,
                judged,
                finds,
                [set() for _ in finds],
                example=f"{name} {mode} reads={reads}",
            )
            out.records[key] = got
        for j, f in enumerate(finds):
            got.truth[j].add(f in truth)
        got.ahead.add((-1, -1) in truth)
        got.overlapped.add(crossed)
        if mode == "exclude" and clean:
            out.healthy[key] = sum(ops)

    def walk(
        pos: tuple[int, ...],
        nodes: tuple[_Node, ...],
        file: bytes,
        truth: frozenset[tuple[int, int]],
        cs: tuple[int | None, ...],
        opn: tuple[int, ...],
        crossed: bool,
        reading: tuple[int, ...],
    ) -> int:
        # reading[r]: 0 outside a find, 1 inside one, 2 inside one after another
        # rank took the lock since its last call.
        state = (pos, tuple(map(id, nodes)), file, truth, cs, crossed, reading)
        if state in memo:
            return memo[state]
        out.states += 1
        total = 0
        moved = False
        for r in range(n):
            events = nodes[r].events
            if pos[r] == len(events):
                continue
            e = events[pos[r]]
            npos = pos[:r] + (pos[r] + 1,) + pos[r + 1 :]
            others = any(cs[q] is not None for q in range(n) if q != r)
            find = e[0] == "R" and e[3] == "find"
            nread = reading[:r] + (reading[r] if find else 0,) + reading[r + 1 :]
            if e[0] == "L":
                if mode == "exclude" and others:
                    continue
                ncs = cs[:r] + (opn[r],) + cs[r + 1 :]
                nopn = opn[:r] + (opn[r] + 1,) + opn[r + 1 :]
                nread = tuple(
                    2 if v == 1 and q != r else v for q, v in enumerate(nread)
                )
                total += walk(
                    npos, nodes, file, truth, ncs, nopn, crossed or others, nread
                )
            elif e[0] == "U":
                ncs = cs[:r] + (None,) + cs[r + 1 :]
                total += walk(npos, nodes, file, truth, ncs, opn, crossed, nread)
            elif e[0] == "W":
                nfile = _apply(file, e[1], e[2])
                total += walk(npos, nodes, nfile, truth, cs, opn, crossed, nread)
            else:
                got = file[e[1] : e[1] + e[2]]
                nnodes = nodes[:r] + (nodes[r].after(got),) + nodes[r + 1 :]
                ntruth = truth
                # A find overlaps when one of its calls runs while another rank
                # holds the lock, or another rank took the lock between its calls.
                if find and (others or reading[r] == 2):
                    ntruth = ntruth | {(r, opn[r] - 1)}
                if find:
                    nread = reading[:r] + (1,) + reading[r + 1 :]
                # A find whose bytes read as the mark of an op that has not
                # started yet: bytes of two values that look like a later mark.
                ahead = coord._mark_op(int.from_bytes(got, "little"))
                if find and ahead and ahead[1] >= opn[ahead[0]]:
                    ntruth = ntruth | {(-1, -1)}
                total += walk(npos, nnodes, file, ntruth, cs, opn, crossed, nread)
            moved = True
        if not moved:
            end(nodes, file, truth, crossed)
            total = 1
        memo[state] = total
        return total

    start = (0,) * n
    roots = tuple(_Node(r, ops[r], plans[r], ()) for r in range(n))
    out.paths += walk(start, roots, b"", frozenset(), (None,) * n, start, False, start)


def problems(out: Outcomes) -> dict[str, list[str]]:
    """Return each breach over `out`, by rule, worded with an example: `invented`, a
    counted find that some interleaving with its record makes no overlap, or
    violations in a record whose interleavings never overlapped; `count`, overlap
    violations other than the counted finds; `unproven`, a provable overlap left
    unjudged; `overcautious`, an unjudged find that no interleaving with its
    record makes an overlap; and `healthy`, a healthy run judged otherwise."""
    bad: dict[str, list[str]] = {
        k: []
        for k in ("invented", "count", "unkept", "unproven", "overcautious", "healthy")
    }
    for key, f in out.records.items():
        for j, (judged, truth) in enumerate(zip(f.judged, f.truth)):
            what = f"find {j} {f.finds[j]} of {key}: {f.example}"
            if not judged and truth != {True}:
                ahead = " ahead" if True in f.ahead else ""
                bad["invented"].append(f"truth {sorted(truth)}{ahead}: {what}")
            if judged and truth == {True}:
                bad["unproven"].append(what)
            if judged and truth == {False}:
                bad["overcautious"].append(what)
        counted = len(f.judged) - sum(f.judged)
        _, kept = json.loads(key)
        if any(f.judged) and not any(k[2] for k in kept):
            bad["unkept"].append(f"unjudged with no kept step: {key}: {f.example}")
        if False in f.overlapped and f.violations:
            bad["invented"].append(f"{f.violations} violations: {key}: {f.example}")
        if f.lost < 0 or (f.lost and False in f.overlapped):
            bad["count"].append(f"{f.violations} for {counted} finds: {key}")
    for key, ops in out.healthy.items():
        f = out.records[key]
        if (f.checked, f.violations, any(f.judged)) != (ops, 0, False):
            bad["healthy"].append(f"{f.checked} of {ops}: {key}")
    return bad


def variants(kind: str) -> list[Variant]:
    """Return every non-whole variant of a transfer of `kind`, `R` or `W`: short
    then completed at each split point, short then EIO after 0 to 7 bytes, and
    for a pwrite, a call that returns 0. A pread that returns 0 before end of
    file is no POSIX read, so no variant makes one."""
    out: list[Variant] = [("split", s) for s in range(1, 8)]
    out += [("fail", s) for s in range(8)]
    return out + ([("zero", 0)] if kind == "W" else [])


def _slots(rank: int, ops: int, plan: Plan) -> list[tuple[int, str]]:
    """Return the index and kind of each transfer of a run with `plan` that `plan`
    leaves whole."""
    taken = {t for t, _ in plan}
    return [
        (t, kind)
        for t, (kind, _) in enumerate(transfers(rank, ops, plan))
        if t not in taken
    ]


def singles(ops: Sequence[int], rank: int) -> list[list[Plan]]:
    """Return the healthy plans and every plan with one non-whole transfer, a
    transfer of `rank`."""
    out: list[list[Plan]] = [[() for _ in ops]]
    for t, kind in _slots(rank, ops[rank], ()):
        for v in variants(kind):
            plans: list[Plan] = [() for _ in ops]
            plans[rank] = ((t, v),)
            out.append(plans)
    return out


def pairs(ops: Sequence[int], rank: int, first: int) -> list[list[Plan]]:
    """Return every plan with two non-whole transfers whose first is transfer
    `first` of `rank`: the second on a later transfer of `rank`, which exists
    only after the first when the first fails, or on any transfer of a later
    rank."""
    out = []
    kinds = transfers(rank, ops[rank], ())
    if first >= len(kinds):
        return []
    for v in variants(kinds[first][0]):
        one: Plan = ((first, v),)
        later = [(rank, t, k) for t, k in _slots(rank, ops[rank], one) if t > first]
        for q in range(rank + 1, len(ops)):
            later += [(q, t, k) for t, k in _slots(q, ops[q], ())]
        for q, t, kind in later:
            for w in variants(kind):
                plans: list[Plan] = [() for _ in ops]
                plans[rank] = one
                plans[q] = tuple(sorted(plans[q] + ((t, w),)))
                out.append(plans)
    return out


_FIRST: list[tuple[str, int, list[Variant]]] = [
    # The stage whose write fails first, by its transfer in the op, and how.
    ("mark", 1, [("fail", s) for s in range(8)] + [("zero", 0)]),
    ("write", 3, [("fail", 0), ("fail", 3), ("zero", 0)]),
    ("clear", 4, [("fail", s) for s in range(8)] + [("zero", 0)]),
]
_AFTER: list[Variant] = [("fail", 0), ("fail", 4)]
_BACK: list[Variant] = [WHOLE, ("fail", 0), ("split", 4)]


def keeps(ops: Sequence[int], rank: int, op: int) -> list[list[Plan]]:
    """Return the plans in which op `op` of `rank` fails a write, then the clear
    after it, so it reads the slot back and may keep what it left: each way the
    first write fails, the clear after it failing after 0 or 4 bytes, and the
    read back whole, failed, or in two calls. A clear that moves 0 bytes leaves
    the slot as one that fails at once does."""
    out = []
    base = 5 * op
    for _, at, ways in _FIRST:
        for v in ways:
            for w in _AFTER:
                for b in _BACK:
                    plan: Plan = ((base + at, v), (base + at + 1, w))
                    if b != WHOLE:
                        plan += ((base + at + 2, b),)
                    plans: list[Plan] = [() for _ in ops]
                    plans[rank] = plan
                    out.append(plans)
    return out


_SLOT = {"find": 0, "mark": 1, "clear": 4}
"""The transfers of the slot in an op, by their index in it."""
_WAYS: dict[str, tuple[int, Variant]] = {
    # How a keeping op fails first: its clear cut after 1 byte, its clear
    # moving no byte, so its whole mark stays, or its mark moving no byte.
    "cut": (_SLOT["clear"], ("fail", 1)),
    "clear": (_SLOT["clear"], ("fail", 0)),
    "mark": (_SLOT["mark"], ("fail", 0)),
}


def both_keep(ops: Sequence[int], first: int, second: int) -> list[list[Plan]]:
    """Return the plans in which op `first` of rank 0 and op `second` of rank 1
    each fail a write as `_WAYS` says, meet EIO on the clear after it, and read
    the slot back, whole or failed. When both cut their clear, each such plan
    also runs with one more slot transfer, a read of the slot, a mark, or a clear
    of any other op, cut after 4 bytes and then completed."""
    keeping = (first, second)
    extras: list[tuple[int, int]] = [
        (rank, 5 * op + at)
        for rank in (0, 1)
        for op in range(ops[rank])
        if op != keeping[rank]
        for at in _SLOT.values()
    ]
    out = []
    ways = list(itertools.product(_WAYS, (WHOLE, ("fail", 0))))
    for (way0, back0), (way1, back1) in itertools.product(ways, repeat=2):
        cut = way0 == way1 == "cut"
        for extra in [None, *(extras if cut else [])]:
            plans: list[Plan] = []
            for rank, way, back in ((0, way0, back0), (1, way1, back1)):
                at, variant = _WAYS[way]
                base = 5 * keeping[rank] + at
                plan: Plan = ((base, variant), (base + 1, ("fail", 0)))
                if back != WHOLE:
                    plan += ((base + 2, back),)
                if extra and extra[0] == rank:
                    later = extra[1] > 5 * keeping[rank]
                    plan += ((extra[1] + (3 if later else 0), ("split", 4)),)
                plans.append(tuple(sorted(plan)))
            out.append(plans)
    return out


_OWN: dict[str, list[tuple[int, Variant]]] = {
    **{
        f"split{n}": [(_SLOT["mark"], ("split", n)), (_SLOT["clear"], ("fail", 0))]
        for n in range(1, 8)
    },
    **{f"land-mark{n}": [(_SLOT["mark"], ("land", n))] for n in (1, 4)},
    **{f"land-clear{n}": [(_SLOT["clear"], ("land", n))] for n in (1, 4)},
    **{f"reland-{kind}": [(_SLOT[kind], ("reland", 4))] for kind in ("mark", "clear")},
}
"""How the keeping op of `own_split` fails: its mark cut at each split point and
then completed, then its clear failing at once, its mark or its clear landing 1
or 4 bytes it does not report, or reporting 4 bytes and then landing 1 more it
does not report."""


def own_split(ops: Sequence[int], first: int, second: int) -> list[list[Plan]]:
    """Return the plans in which op `first` of rank 0 fails as `_OWN` says, the
    clear after it fails at once, and it reads the slot back whole, or failed
    after a landing or a cut after 4 bytes, while op `second` of rank 1 keeps as
    `_WAYS` says, read back whole."""
    out = []
    backs = [(steps, WHOLE) for steps in _OWN.values()]
    backs += [(_OWN[way], ("fail", 0)) for way in _OWN if not way.startswith("split")]
    backs += [(_OWN["split4"], ("fail", 0))]
    for steps, back in backs:
        last = 5 * first + steps[-1][0]
        mine: Plan = tuple((5 * first + at, v) for at, v in steps)
        mine += ((last + 1, ("fail", 0)),)
        if back != WHOLE:
            mine += ((last + 2, back),)
        for at, variant in _WAYS.values():
            base = 5 * second + at
            other: Plan = ((base, variant), (base + 1, ("fail", 0)))
            out.append([mine, other])
    return out


PAIRED: Plan = (
    (9, ("fail", 1)),
    (10, ("fail", 0)),
    (16, ("fail", 1)),
    (17, ("fail", 0)),
)
"""Rank 0's plan of the paired controls: its ops 1 and 2 each cut their clear to 1
byte, meet EIO on the rest and on the clear after it, and keep what they read
back, their marks with the first byte zeroed."""


def paired(split: int) -> list[list[Plan]]:
    """Return the plan of the paired controls with rank 1's mark of op 0 written
    whole, for `split` 0, or cut after `split` bytes and then completed."""
    return [[PAIRED, ((1, ("split", split)),) if split else ()]]


def run(ops: Sequence[int], plan_sets: Sequence[Sequence[Plan]], name: str) -> Outcomes:
    """Explore each plan set of `plan_sets` under both lock modes into one
    `Outcomes`."""
    out = Outcomes()
    for plans in plan_sets:
        for mode in ("exclude", "overlap"):
            explore(mode, ops, plans, out, f"{name} {plans}")
    return out


def families() -> dict[str, tuple[tuple[int, ...], list[list[Plan]]]]:
    """Return every family of plans the tests explore, by name, with its ops per
    rank: `singles-<rank>`, `pairs-<rank>-<transfer>`, `keeps-<rank>-<op>-<stage>`,
    `both-<op>-<op>`, `own-<op>-<op>`, `paired-<split>`,
    `paired-land<bytes>`, and `mix-<variant>4`."""
    out: dict[str, tuple[tuple[int, ...], list[list[Plan]]]] = {
        f"singles-{rank}": ((1, 1), singles((1, 1), rank)) for rank in (0, 1)
    }
    for rank in (0, 1):
        for first in range(5):
            out[f"pairs-{rank}-{first}"] = ((1, 1), pairs((1, 1), rank, first))
    # The keeping op is rank 0's: the ranks run the same code, and the families
    # of rank 1 gave the same counts.
    for rank in (0,):
        for op in (0, 1):
            plans = keeps((2, 2), rank, op)
            start = 0
            for stage, _, ways in _FIRST:
                size = len(ways) * len(_AFTER) * len(_BACK)
                part = plans[start : start + size]
                out[f"keeps-{rank}-{op}-{stage}"] = ((2, 2), part)
                start += size
    # Both families keep in either order, one op apart; the same op number gave
    # no failure on the base that these miss, and CI's time is bounded.
    for first, second in ((0, 1), (1, 0)):
        plans = both_keep((2, 2), first, second)
        out[f"both-{first}-{second}"] = ((2, 2), plans)
    # The keeping ops of own_split run in either order, one op apart, as when
    # the base counted invented violations; the same op number gave few or none.
    for first, second in ((0, 1), (1, 0)):
        plans = own_split((2, 2), first, second)
        out[f"own-{first}-{second}"] = ((2, 2), plans)
    # Whole, cut where the first bytes read as a later mark (after 1 and 4
    # bytes), and cut where they do not (after 5).
    for split in (0, 1, 4, 5):
        out[f"paired-{split}"] = ((3, 2), paired(split))
    for n in (1, 4):
        out[f"paired-land{n}"] = ((3, 2), [[PAIRED, ((1, ("land", n)),)]])
    for way in ("split", "reland"):
        out[f"mix-{way}4"] = ((3, 3), [[((11, (way, 4)),), MIXED]])
    return out


MIXED: Plan = ((4, ("fail", 0)), (5, ("fail", 0)), (11, ("fail", 0)), (12, ("fail", 0)))
"""Rank 1's plan of the `mix-*` families: its ops 0 and 1 each fail both clears
and keep their whole marks, while rank 0's mark of op 2 reports 4 bytes and then
completes, or lands 1 more byte it does not report, so the last bytes of rank 0's
mark of op 2 over rank 1's first bytes read as rank 1's mark of op 2."""


THREE: dict[str, tuple[tuple[int, ...], list[list[Plan]]]] = {
    # Rank 0 reads the slot in two calls, cut after 4 bytes, and keeps its clear
    # cut after 1 byte, while ranks 1 and 2 run two ops each, so the read can
    # take its first bytes from one rank's mark and the rest from another's.
    # It takes about 4 minutes, so no test runs it: `main` does when named.
    "three-split-read": (
        (1, 2, 2),
        [[((0, ("split", 4)), (4, ("fail", 1)), (5, ("fail", 0))), (), ()]],
    ),
}
"""Families of three ranks, which only `main` runs."""


def main(argv: Sequence[str]) -> int:
    """Explore the families named in `argv`, every family of `families` when
    none, and print
    one JSON line per family with its counts and the breaches of each rule, then
    a total line. Exits 1 when a rule other than `unproven` breaks."""
    install(setattr)
    every = families()
    every.update((name, THREE[name]) for name in argv if name in THREE)
    total: dict[str, int] = dict.fromkeys(
        ("plans", "interleavings", "states", "records"), 0
    )
    broke = 0
    for name in argv or list(every):
        ops, plan_sets = every[name]
        out = run(ops, plan_sets, name)
        bad = problems(out)
        line = {
            "family": name,
            "ops": ops,
            "plans": len(plan_sets),
            "interleavings": out.paths,
            "states": out.states,
            "records": len(out.records),
            "breaches": {k: len(v) for k, v in bad.items()},
            "examples": {k: v[:3] for k, v in bad.items() if v and k != "unproven"},
        }
        print(json.dumps(line), flush=True)
        total["plans"] += len(plan_sets)
        total["interleavings"] += out.paths
        total["states"] += out.states
        total["records"] += len(out.records)
        broke += sum(len(v) for k, v in bad.items() if k != "unproven")
    print(json.dumps({"family": "total", **total, "breaches": broke}))
    return 1 if broke else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
