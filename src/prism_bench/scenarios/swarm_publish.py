# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.publish`, tree attempts that publishers export with a manifest receipt
and evaluators on other ranks read, judged with the `coord` promise table.
Evaluators can also browse the attempts, and publishers remove them under the
evaluators' open files."""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import blake2b
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple, TypeVar, get_args

from pydantic import (
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from prism_bench.dist.comm import RankLost
from prism_bench.errors import ErrorKind, ScenarioError, UsageError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import Leftovers, PhaseHazards, WorkloadInfo
from prism_bench.scenarios.base import (
    Check,
    Json,
    JudgeContext,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    VerifyContext,
    memory_share,
    op_range,
)
from prism_bench.scenarios.coord import (
    Pairing,
    check_shared_mounts,
    check_world,
    judging_readers,
    nodes_error,
    roles_error,
)
from prism_bench.scenarios.swarm import (
    assign_attempts,
    evaluator_ranks,
    stonewall_ns,
)
from prism_bench.scenarios.workflow import (
    COPY_CHUNK,
    TreeShape,
    build_tree,
    copy_tree,
    load_manifest,
    tree_sizes,
)
from prism_bench.storage.buffers import SEED_CHUNK, AlignedBuffer
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    Syscall,
    classify,
    close_after,
    close_fault,
    listed_names,
    missing,
    open_fd,
    read_and_close,
    read_before,
    read_fd_and_close,
    read_whole_and_close,
    rmtree_counting,
    starts_with_before,
    stat_size,
    whole_size_before,
)
from prism_bench.storage.posix import (
    apply_durability,
    closing_on_error,
    filled_before,
    read_full,
    write_full,
)
from prism_bench.units import Millis, PositiveSeconds

T = TypeVar("T")


def _tree_bytes(size: int, seed: int) -> bytearray:
    """Return the bytes of every file of the seeded tree in receipt order, the first
    `size` bytes of the stream that `write_tree` cuts the files from. It fills them
    one `SEED_CHUNK` at a time, so building them holds `size` bytes and one chunk."""
    tree = bytearray(size)
    if size == 0:
        return tree
    buf = AlignedBuffer(min(size, SEED_CHUNK))
    for start in range(0, size, SEED_CHUNK):
        buf.fill_seeded(seed, start)
        length = min(SEED_CHUNK, size - start)
        tree[start : start + length] = buf.view[:length]
    return tree


class Observation(NamedTuple):
    """One evaluator's look at attempt `n` of `publisher` in `phase`, or its reread
    in `verify`. `seen` says whether its receipt was there, and `fault` names the
    first fault under a seen receipt, such as a short, missing, or mismatched
    file, None when all matched.
    For an `evaluate` look that found no receipt, `fault` is the `Fault.text` of
    the open that raised ENOENT."""

    phase: Literal["publish", "evaluate", "verify"]
    evaluator: int
    publisher: int
    n: int
    seen: bool
    fault: str | None


def unseen(o: Observation, seen: bool) -> str | None:
    """Return the `visible_within_timeout` violation of the `publish` observation
    `o`, `p<publisher>/a<n> not seen by evaluator r<evaluator>`, when `seen`, whether
    a look found its receipt, is False, else None."""
    if seen:
        return None
    return f"p{o.publisher}/a{o.n} not seen by evaluator r{o.evaluator}"


def receipt_words(phase: str, evaluator: int, publisher: int, n: int) -> str:
    """Return who read attempt `n` of `publisher` in `phase`, as the words of a
    `close_to_open` violation of that read start: `evaluator r<evaluator> <phase>
    p<publisher>/a<n>`."""
    return f"evaluator r{evaluator} {phase} p{publisher}/a{n}"


def _saw(observations: Sequence[Observation]) -> set[tuple[int, int, int]]:
    """Return the evaluator, publisher, and n of each `publish` observation of
    `observations` that saw its receipt."""
    return {
        (o.evaluator, o.publisher, o.n)
        for o in observations
        if o.phase == "publish" and o.seen
    }


def _evaluated(
    rank: int,
    publisher: int,
    n: int,
    fault: str | None,
    attempt: _AttemptRead,
    faults: _Faults,
    saw: Collection[tuple[int, int, int]],
) -> Observation | None:
    """Return evaluator `rank`'s `evaluate` observation of attempt `n` of
    `publisher` after `attempt.judge`. Count a clean read in `faults`. An absent
    receipt is unseen. It counts as a receipt gone if this rank saw it during
    `publish`. A storage error without a defect leaves no observation."""
    who = receipt_words("evaluate", rank, publisher, n)
    errors = attempt.errors
    if not errors and fault is None:
        faults.read(attempt.moved, _no_defect, who)
    if errors and errors[0].key == "open ENOENT":
        faults.read(errors[0], _no_defect, who)
        if (rank, publisher, n) in saw:
            faults.defect(who)(f"{errors[0].text} after publish saw the MANIFEST")
        return Observation("evaluate", rank, publisher, n, False, errors[0].text)
    if errors and fault is None:
        return None
    return Observation("evaluate", rank, publisher, n, True, fault)


class PointerRead(NamedTuple):
    """One `blob` refresh by `evaluator` of the `CURRENT` file of `publisher`.
    `named` is the attempt its bytes named, else None, and `fault` then says what
    the read found instead. A read that another storage error ended is no
    `PointerRead`."""

    evaluator: int
    publisher: int
    named: int | None
    fault: str | None


def pointer_violation(made: Sequence[int], r: PointerRead) -> str | None:
    """Return the `close_to_open` violation of the refresh `r` as `check_pointers`
    judges it from `made`, `evaluator r<e> refresh p<p>: <what>`, or None."""
    where = f"evaluator r{r.evaluator} refresh p{r.publisher}"
    last = made[r.publisher] - 1
    if r.named is None:
        return f"{where}: {r.fault}"
    if r.named != last:
        return f"{where}: CURRENT names a{r.named}, last published a{last}"
    return None


class _AttemptBuffers(NamedTuple):
    """The seeded tree and the writable buffer for one timed attempt read."""

    tree: bytearray
    buf: memoryview


@dataclass
class _MemberRead:
    """One member's receipt entry and the bytes or digest its read kept."""

    path: str
    offset: int
    size: int
    want: str
    buffers: _AttemptBuffers | None
    digest: str | None = None
    moved: int = 0
    complete: bool = False
    missing: Fault | None = None

    def defect(self) -> str | None:
        """Judge only the bytes returned. A size fault leads a byte mismatch."""
        if self.missing is not None:
            return self.missing.text
        if self.buffers is not None:
            tree, buf = self.buffers
            end = self.offset + min(self.moved, self.size)
            # bytearray.startswith uses memcmp and copies neither side
            # (CPython Objects/bytes_methods.c, tailmatch).
            differs = self.offset < end and not tree.startswith(
                buf[self.offset : end], self.offset, end
            )
        else:
            differs = self.digest is not None and self.digest != self.want
        suffix = "" if self.complete else " before a failed read"
        if self.moved > self.size or (self.complete and self.moved != self.size):
            return f"{self.path} holds {self.moved} of {self.size} bytes{suffix}"
        if differs:
            return f"{self.path} differs from its blake2b{suffix}"
        return None


def _read_file(
    member: _MemberRead,
    buf: memoryview,
    hash_chunk: Callable[[memoryview], None] | None,
) -> tuple[int | Fault, Fault | None]:
    """Read `member.path` through EOF and close it. Return the length read or
    the `Fault` of the open or read that failed, and the `Fault` of a failed
    close or None. A timed read starts at the member's receipt offset in the
    attempt buffer. Each `read_full` takes a view of `COPY_CHUNK` bytes until
    the read reaches or passes the member's receipt size. Later calls use `buf`.
    An untimed read hashes each chunk through `buf`. In both cases `member.moved`
    counts the bytes a failed read returned before its error."""
    buffers = member.buffers

    def read(fd: int) -> int:
        while True:
            dest = buf
            if buffers is not None and member.moved < member.size:
                pos = member.offset + member.moved
                dest = buffers.buf[pos : pos + len(buf)]
            try:
                got = read_full(fd, dest)
            except BaseException as err:
                if filled := filled_before(err):
                    member.moved += filled
                    if hash_chunk is not None:
                        hash_chunk(dest[:filled])
                raise
            if got == 0:
                return member.moved
            member.moved += got
            if hash_chunk is not None:
                hash_chunk(dest[:got])

    return read_and_close(member.path, read)


class _CutReceipt(tuple[int, str | None]):
    """The length and the fault that `_read_receipt` returns for a MANIFEST read
    that failed after bytes that differ from the published receipt, which holds
    the read's `Fault` as `cut`, as a `CutRead` holds its bytes."""

    cut: Fault


def _read_receipt(
    root: str, receipt: bytes
) -> tuple[_CutReceipt | tuple[int, str | None] | Fault, Fault | None]:
    """Read `<root>/MANIFEST` and return its length and its fault, None when its
    bytes are `receipt`, or the `Fault` of the open or read that failed, the
    open's ENOENT when the MANIFEST is absent, and the `Fault` of a close that
    failed, or None. A read that failed after bytes that `receipt` does not start
    with returns their length and that fault, naming the read's error, since the
    rest is unread, as a `_CutReceipt` that holds the read's `Fault`."""
    read, shut = read_whole_and_close(f"{root}/MANIFEST")
    if isinstance(read, Fault):
        if receipt.startswith(held := read_before(read)):
            return read, shut
        text = f"{root}/MANIFEST differs from the published receipt before {read.text}"
        cut = _CutReceipt((len(held), text))
        cut.cut = Fault(*read)
        return cut, shut
    if read == receipt:
        return (len(read), None), shut
    return (len(read), f"{root}/MANIFEST differs from the published receipt"), shut


def _look(
    root: str,
    receipt: bytes,
    expected: Collection[str],
    differs: Callable[[str], object],
) -> tuple[tuple[int, str | None] | Fault, Fault | None, Fault | None]:
    """Read `<root>/MANIFEST` by `_read_receipt` and return its read as
    `_read_receipt` returns it, the `Fault` of a read that failed after bytes
    that differ from `receipt` unless `expected` holds its key, else None, and
    the `Fault` of a failed close, or None. If a read or close raises,
    `differs` records any mismatch before the error propagates. Only a read
    error adds `before a failed read` to the mismatch."""
    try:
        read, shut = _read_receipt(root, receipt)
    except BaseException as err:
        size = whole_size_before(err)
        if (size is not None and size != len(receipt)) or not starts_with_before(
            receipt, err
        ):
            text = f"{root}/MANIFEST differs from the published receipt"
            differs(f"{text} before a failed read" if size is None else text)
        raise
    cut = read.cut if isinstance(read, _CutReceipt) else None
    return read, None if cut is None or cut.key in expected else cut, shut


@dataclass
class _AttemptRead:
    """What one attempt read has returned so far, in receipt order."""

    receipt_fault: str | None = None
    files: list[_MemberRead] = field(default_factory=list)
    moved: int = 0
    errors: list[Fault] = field(default_factory=list)
    closes: list[Fault] = field(default_factory=list)

    def note_receipt_fault(self, words: str) -> None:
        self.receipt_fault = words

    def judge(self, faults: _Faults, who: str, where: str) -> str | None:
        """Return the first fault in read order, or None. The check of `faults`
        judges the read as `<who>: <fault>` with that first fault. A fault is a
        MANIFEST whose bytes differ from the receipt, a missing file, or a file
        of another size. A timed read also finds a fault when a file's bytes
        differ from their part of the tree. An untimed read finds one when the
        file's digest differs from the digest in the receipt.

        A failed or raised read can show a fault in the bytes it returned. A
        read that got more bytes than the receipt gives the file reports
        `<path> holds <n> of <size> bytes before a failed read`. Otherwise a
        timed read whose prefix differs from the tree reports
        `<path> differs from its blake2b before a failed read`.

        Storage errors and failed closes count at `where`. When no fault judged
        the read, the storage error that `Check.leading` picks counts as the read
        it left unjudged. All other storage errors and failed closes count beside
        the read. Storage errors count in read order when the MANIFEST differed,
        a file was missing, or a complete file read showed a fault. Otherwise
        the error that `Check.leading` picks counts first, even when a partial
        file read showed a fault. Failed closes count last. The caller judges
        the ENOENT of an absent MANIFEST."""
        first = self.receipt_fault
        shown = first is not None
        try:
            if first is not None:
                faults.defect(who)(first)
            for member in self.files:
                if (words := member.defect()) is not None:
                    shown = shown or member.complete or member.missing is not None
                    if first is None:
                        first = words
                        faults.defect(who)(words)
        finally:
            errors = self.errors
            if errors and errors[0].key != "open ENOENT":
                order = list(range(len(errors)))
                lead = faults.check.leading(errors)
                if lead is not None and not shown:
                    order.insert(0, order.pop(lead))
                for i in order:
                    if i == lead and first is None:
                        faults.read(errors[i], _no_defect, where)
                    else:
                        faults.add(where, errors[i])
            for met in self.closes:
                faults.add(where, met)
        return first


def _read_attempt(
    root: str,
    receipt: bytes,
    buf: memoryview,
    capture: _AttemptBuffers | None,
    expected: Collection[str],
    result: _AttemptRead,
) -> None:
    """Read `<root>/MANIFEST` and the files named by the published `receipt`.
    A storage error opening the MANIFEST ends the attempt read, with ENOENT
    when the MANIFEST is absent. A storage error reading it also ends the
    attempt read if the bytes returned match a prefix of `receipt`. If they
    differ, `_look` reports the mismatch and the attempt read continues.

    The ENOENT of a file's open means the file is missing. Any other storage
    error opening or reading a file, a read's ENOENT included, leaves only
    that file unread. In either case the attempt read continues to the files
    after it. If a call raises, `result` keeps the preceding reads and failed
    closes. The interrupted member's `moved` includes the bytes it returned
    before the error. A timed read keeps those bytes in the attempt buffer up
    to the member's receipt size."""
    read, cut, shut = _look(root, receipt, expected, result.note_receipt_fault)
    if shut is not None:
        result.closes.append(shut)
    if isinstance(read, Fault):
        result.errors.append(read)
        return
    result.moved, result.receipt_fault = read
    if cut is not None:
        result.errors.append(cut)
    offset = 0
    for line in receipt.decode().splitlines():
        path, size, want = line.split(" ")
        member = _MemberRead(f"{root}/{path}", offset, int(size), want, capture)
        result.files.append(member)
        offset += member.size
        digest = blake2b() if capture is None else None
        got, shut = _read_file(member, buf, None if digest is None else digest.update)
        if shut is not None:
            result.closes.append(shut)
        if isinstance(got, Fault):
            if got.key == "open ENOENT":
                member.missing = got
            else:
                result.errors.append(got)
        else:
            member.moved = got
            member.complete = True
            result.moved += got
            if digest is not None and got == member.size:
                member.digest = digest.hexdigest()


Layout = Literal["nested", "wide"]


@dataclass(frozen=True)
class AttemptPaths:
    """Where the attempts of `publishers` live under `root`. Under `nested` each
    publisher's entries sit in `root/p<publisher>`, and under `wide` every entry
    sits in `root` itself, its name prefixed with `p<publisher>-`. With `key_dirs`
    above 1, entry i of the publisher at position k of `publishers` sits in
    `d<(i + k) mod key_dirs>` there, so publishers that make their i-th attempts
    together under `wide` use different directories."""

    root: str
    layout: Layout
    key_dirs: int
    publishers: tuple[int, ...]

    def home(self, publisher: int) -> str:
        """Return the directory that holds every entry of `publisher`."""
        return self.root if self.layout == "wide" else f"{self.root}/p{publisher}"

    def dir_of(self, publisher: int, index: int) -> str:
        """Return the directory that holds entry `index` of `publisher`."""
        if self.key_dirs == 1:
            return self.home(publisher)
        spread = (index + self.publishers.index(publisher)) % self.key_dirs
        return f"{self.home(publisher)}/d{spread}"

    def prefix(self, publisher: int) -> str:
        """Return what the name of every entry of `publisher` starts with."""
        return f"p{publisher}-" if self.layout == "wide" else ""

    def entry(self, publisher: int, index: int, leaf: str) -> str:
        """Return the path of entry `index` of `publisher`, named `leaf`."""
        return f"{self.dir_of(publisher, index)}/{self.prefix(publisher)}{leaf}"

    def attempt(self, publisher: int, n: int) -> str:
        """Return the path of attempt `n` of `publisher`."""
        return self.entry(publisher, n, f"a{n}")

    def pointer(self, publisher: int) -> str:
        """Return the path of the `CURRENT` file of `publisher` under `blob`."""
        return f"{self.home(publisher)}/{self.prefix(publisher)}CURRENT"

    def pointer_text(self, publisher: int, n: int) -> bytes:
        """Return the bytes of a pointer that names attempt `n` of `publisher`: its
        path under `root` and a newline."""
        return f"{os.path.relpath(self.attempt(publisher, n), self.root)}\n".encode()


class Walk(NamedTuple):
    """The attempts one `browse` walk of `evaluator` listed, as `(publisher, n)` for
    each attempt `a<n>` of `publisher` in listing order, so a name listed twice is
    here twice, and `whole`, False for a walk that a storage error cut short."""

    evaluator: int
    listed: Sequence[tuple[int, int]]
    whole: bool = True


def browse_counts(
    walks: Sequence[Walk], published: Collection[tuple[int, int]]
) -> dict[str, int | str | None]:
    """Return what `walks` listed wrong against the attempts `published` before the
    barrier, as the raw document of phase `browse`: `missed`, each published
    attempt a walk did not list, `listed_twice`, each name a walk listed more than
    once, and `first`, the first of either, walk by walk, or None. A walk that a
    storage error cut short counts the names it listed twice but misses nothing,
    since the rest is unlisted. A walk records no time, so neither count bounds
    visibility."""
    missed = twice = 0
    bad: list[str] = []
    for walk in walks:
        counts = Counter(walk.listed)
        gone = [
            f"evaluator r{walk.evaluator} browse misses p{p}/a{n}"
            for p, n in sorted(published)
            if walk.whole and (p, n) not in counts
        ]
        doubled = [
            f"evaluator r{walk.evaluator} browse lists p{p}/a{n} twice"
            for (p, n), count in counts.items()
            if count > 1
        ]
        missed += len(gone)
        twice += len(doubled)
        bad += gone + doubled
    return {"missed": missed, "listed_twice": twice, "first": bad[0] if bad else None}


def judge_held(
    stale: PropertyCheck,
    ok: Check,
    reader: str,
    path: str,
    fault: str | Fault | None,
    where: str,
) -> None:
    """Judge one read of the file at `path`, which `reader`, such as `evaluator
    r4`, held open while its writer removed it: in `swarm.publish` phase `reap` an
    attempt's `MANIFEST`, in `swarm.eventlog` phase `compact` a merged seal.
    `fault` is None when the read gave the file's bytes, `ESTALE` when it raised
    ESTALE, the `Fault` of another storage error that ended it, and otherwise
    says how the bytes differ. `ok` judges the read, other bytes as wrong data,
    as `<reader> held <path>, which <fault>`, since a held file keeps its bytes
    on every filesystem, and another storage error as a read left unread at
    `where`. In the same read `stale` judges `no_estale` of every read but one
    that gave other bytes: an ESTALE as a violation, as `<reader> read ESTALE
    from held <path>`, the file's bytes as none, and another storage error as a
    read left unread."""
    if fault == "ESTALE":
        estale = f"{reader} read ESTALE from held {path}"
        ok.read(fault, _no_defect, also=((stale, fault, lambda _: estale),))
    elif fault is None or isinstance(fault, Fault):
        ok.read(fault, _no_defect, where, also=((stale, fault, _no_defect),))
    else:
        ok.read(fault, lambda what: f"{reader} held {path}, which {what}")


_CONTAINER = re.compile(r"[dp]\d+")
_COUNT_RE = re.compile(rb"(\d+)\n")
"""What `_write_int` writes to a publisher's count file, its count captured."""
_ATTEMPT = re.compile(r"(?:/d\d+)?/p(\d+)[/-](?:d\d+/)?a(\d+)")
"""The path under `attempts` of attempt `a<n>` of publisher `p<publisher>` in
every `AttemptPaths` layout, captured as publisher and n."""


def _list_attempts(
    attempts: str, cut: list[Fault], sub: str = ""
) -> list[tuple[int, int]]:
    """Walk `attempts` as one `browse` walk does, listing it and each publisher's
    `p<publisher>` and spread `d<j>` directory in it, and stating each entry
    listed, and return the `(publisher, n)` of each attempt in listing order. It
    adds the `Fault` of each call that failed to `cut`, the caller's, as it meets
    it, so a later call that raises leaves the caller what it met. A listing that
    a storage error cut short still states each entry it returned, and a failed
    stat, or a directory in the walk whose listing failed, ends the walk with the
    attempts listed before it. Past attempts, staging names, and the `CURRENT`
    pointers of `payload=blob` are stated, not returned."""
    names, fault = listed_names(f"{attempts}{sub}")
    cut += [] if fault is None else [fault]
    listed: list[tuple[int, int]] = []
    for name in names:
        rel = f"{sub}/{name}"
        if isinstance(gone := stat_size(f"{attempts}{rel}"), Fault):
            cut.append(gone)
            return listed
        if _CONTAINER.fullmatch(name):
            met = len(cut)
            listed += _list_attempts(attempts, cut, rel)
            if len(cut) > met:
                return listed
        elif m := _ATTEMPT.fullmatch(rel):
            listed.append((int(m[1]), int(m[2])))
    return listed


def _expected(*errnos: str) -> frozenset[str]:
    """Return the fault key of each syscall but `close` with each of `errnos`, such
    as `open ESTALE`. A close shows no lookup or read, so no check expects its
    fault."""
    calls = (c for c in get_args(Syscall) if c != "close")
    return frozenset(f"{call} {e}" for call in calls for e in errnos)


_EXPECTED_FAULTS = {
    "publish": _expected("ESTALE") | {"open ENOENT"},
    "evaluate": _expected("ESTALE") | {"open ENOENT"},
    "verify": _expected("ESTALE") | {"open ENOENT"},
    "browse": _expected("ESTALE"),
    "reap": _expected("ESTALE"),
}
"""The fault keys that each stage's check counts as no event: ESTALE for a handle
of a directory or file that a publisher renamed or removed (nfs(5)), and in
`publish`, `evaluate`, and `verify` the ENOENT of the open of a receipt that
`evaluate` or a reread finds gone, which the checks judge as a missing receipt
named by its syscall and path. Any other fault, a read's ENOENT after its open
included, and any failed close, is a storage error that fails the run. No
attempt is removed before the step of its `reap` round, so the ENOENT of a
`browse` walk or of a `reap` open or listing fails the run too. The ENOENT of
the open of a receipt or a count not yet there is a poll's wait and counts
nowhere, and that of a file that an attempt's receipt names is the missing file
the check's example names."""
_LEFTOVER_SAMPLES = 10
"""The entries a holding publisher's reap doc names of those its deletes left."""
_REAP_RETRIES = 5
"""The removals that verify tries again, 1 s apart, after its first."""


def _no_defect(_: object) -> None:
    """Judge a read as one that shows nothing wrong."""


class _Faults(FaultTally):
    """The storage errors one rank met in one stage, counted by syscall and errno as
    `FaultTally` counts them for the stage's raw doc, each also counted in
    `check`: as no event when `expected` holds its key, and else as a storage
    error, which fails the run. A fault of a read counts in each check of `also`
    too, as the same read (`Check.read`)."""

    def __init__(
        self, check: Check, expected: frozenset[str], also: Sequence[Check] = ()
    ) -> None:
        super().__init__()
        self.check = check
        self.expected = expected
        self.also = also

    def add(self, where: str, fault: Fault) -> None:
        """Count `fault`, which a call beside a judged read met at `where`, such as
        the close after a read, a look of a poll, or a removal, and which is none
        of the reads that a block of `check` plans (`Check.planned`)."""
        super().add(where, fault)
        if fault.key in self.expected:
            with self.check.planned(0):
                self._judge(fault, _no_defect, where)
        else:
            self.check.met(fault, where)

    def read(
        self,
        got: T | Fault,
        judge: Callable[[T], str | None],
        where: str,
        prefix: Callable[[bytes], str | None] | None = None,
    ) -> None:
        """Judge `got`, what one read at `where` returned, as `_judge` does, and
        count a `Fault` here too, as the read it left unjudged, beside what
        `prefix` finds in its bytes."""
        if isinstance(got, Fault):
            super().add(where, got)
        self._judge(got, judge, where, prefix)

    def _judge(
        self,
        got: T | Fault,
        judge: Callable[[T], str | None],
        where: str,
        prefix: Callable[[bytes], str | None] | None = None,
    ) -> None:
        """Judge `got` by `check` and each check of `also` in one read, the bytes
        of a cut read by `prefix` in `check` alone."""
        self.check.read(
            got, judge, where, also=[(c, got, judge) for c in self.also], prefix=prefix
        )

    def defect(self, who: str) -> Callable[[str], object]:
        """Return what judges a read whose defect it is given in words, as a read
        of `check` with that defect, `<who>: <defect>`."""
        return lambda words: self.check.read(words, lambda w: f"{who}: {w}")


class _Holds(NamedTuple):
    """The checks of one rank's held reads in phase `reap`, as `judge_held` judges
    them: `stale`, of `no_estale`, `ok`, of wrong data, and `faults`, which counts
    their storage errors in `ok` and `stale`."""

    stale: PropertyCheck
    ok: Check
    faults: _Faults

    def judge(
        self, reader: str, path: str, got: str | Fault | None, where: str
    ) -> None:
        """Judge what `reader`'s held read of `path` at `where` gave, `got` as
        `PublishScenario._read_held` returns it, its `Fault` as a read left
        unjudged."""
        if isinstance(got, Fault):
            self.faults.read(got, _no_defect, where)
        else:
            judge_held(self.stale, self.ok, reader, path, got, where)


def _absent(got: int | Fault) -> bool | Fault:
    """Return what a stat of an absent name showed: True for its ENOENT, False for
    a stat that succeeded, and the `Fault` of any other error."""
    if isinstance(got, Fault):
        return True if missing(got) else got
    return False


def _found_absent(missing: str, absent: bool) -> str | None:
    """Judge a stat of `missing`, a name no publisher made: wrong data when it
    succeeded."""
    return None if absent else f"a stat of absent {missing} succeeded"


def _leftover(left: Sequence[str]) -> str | None:
    """Judge a listing that verify made after reap, from `left`, each name it
    returned that reap should have removed: wrong data naming the first."""
    return f"{left[0]} is left after reap removed every attempt" if left else None


def _own_pointer(
    who: str, names: Mapping[bytes, int], last: int, got: bytes | str
) -> str | None:
    """Judge a publisher's read of its own `CURRENT`, `got`, its bytes, or the words
    of its open's ENOENT, which found it gone, against `last`, its last attempt,
    by `names`, the attempt each pointer's bytes name, as `<who>: <what>`."""
    if isinstance(got, str):
        return f"{who}: {got}"
    n = names.get(got)
    if n is None:
        return f"{who}: CURRENT holds {len(got)} bytes that name no attempt"
    if n != last:
        return f"{who}: CURRENT names a{n}, last published a{last}"
    return None


def _pointer_prefix(
    paths: AttemptPaths, publisher: int, last: int, who: str, held: bytes
) -> str | None:
    """Judge `held` from `CURRENT` against the publisher's last attempt name,
    returning `<who>: CURRENT holds <n> bytes that do not start a<last>'s name`
    when that name exists and does not start with `held`."""
    if last < 0 or paths.pointer_text(publisher, last).startswith(held):
        return None
    return f"{who}: CURRENT holds {len(held)} bytes that do not start a{last}'s name"


def _rank0(receipts: list[Json]) -> Json:
    """Return rank 0's part of a step, the receipt it built."""
    return receipts[0]


def _write_int(path: str, value: int, durability: Durability) -> None:
    """Write `<value>\\n` to `path` and apply `durability`."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with closing_on_error(fd):
        write_full(fd, memoryview(f"{value}\n".encode()))
    apply_durability(fd, durability, path)


class PublishParams(TreeShape):
    """The params of `swarm.publish`. The tree params describe each publisher's
    tree."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        **{
            v: {
                "history_attempts": 0,
                "layout": "nested",
                "key_dirs": 1,
                "reap_holder": "evaluator",
            }
            for v in (5, 9)
        },
        10: {"payload": "tree"},
    }

    cache: CachePolicy = CachePolicy.COLD
    """The page-cache state before phases `evaluate` and `browse`: `cold`, `warm`,
    `as-is`. Each evaluator already read every attempt it judges whole after the
    `publish` window, so under `as-is` an evaluate op rereads its own page cache."""
    attempts: PositiveInt = 4
    """Attempts each publisher publishes, one op each, a cap when `duration_s` is set
    (guess)."""
    history_attempts: NonNegativeInt = 0
    """Past attempts each publisher already has before phase `publish`, made in
    setup outside the timing, as a store that has run for a while holds. Each is a
    directory `h<m>`, or `p<rank>-h<m>` under `wide`, holding only the receipt, so a
    `browse` walk lists and stats as many entries as such a store, and a publish
    creates and renames among them."""
    layout: Layout = "nested"
    """`nested` keeps each publisher's attempts in its own directory,
    `attempts/p<rank>/a<n>`. `wide` keeps every publisher's attempts in one
    directory, `attempts/p<rank>-a<n>`, as an evaluation run with one directory per
    task instance does."""
    key_dirs: PositiveInt = 1
    """Directories the attempts are spread over, `d<j>` in the publisher's directory
    under `nested` and in `attempts/` under `wide`. 1 keeps them in one
    directory."""
    payload: Literal["tree", "blob"] = "tree"
    """`tree` publishes each attempt as the tree of `num_files` files. `blob`
    publishes one file of `total_bytes` and then points the publisher's `CURRENT`
    file at the new attempt by a rename, as a trainer that hands new weights to many
    readers does. Under `blob` an `evaluate` op is a refresh: it reads `CURRENT` and
    then the whole attempt it names."""
    evaluators: PositiveInt | None = None
    """Ranks that evaluate: under `cross_node` the last rank of each node in turn,
    from the last node, else the last ranks. Null takes the fewest that give every
    publisher an evaluator on another node: 2 under `cross_node` on nodes of 2 or
    more ranks, else 1. A preset uses 0.6 times the publishers."""
    poll_interval_ms: Millis = 0.0
    """Milliseconds an evaluator sleeps between passes over the receipts it awaits
    in `publish`. 0 and a preset's 1000 are guesses."""
    timeout_s: PositiveSeconds = 90.0
    """Seconds an evaluator awaits a publisher's receipts in `publish`, counted from
    when it reads the publisher's count or from the `duration_s` stonewall, whichever
    is earlier, and from the start of the phase when `duration_s` is null.
    90 is above the 60 s NFS default of `acdirmax`, and a preset's 600 is a guess."""
    placement: Pairing = "cross_node"
    """`cross_node` judges a publisher's attempts only by evaluators on another node,
    since a same-node read proves nothing on NFS. `same_node` uses every
    evaluator."""
    browses: NonNegativeInt = 0
    """Walks of `attempts/` each evaluator makes in phase `browse`, as agents browse
    their history. 0 and a preset's 4 are guesses."""
    missing_lookups: NonNegativeInt = 0
    """Stats of absent names in each browse walk, each a server call under
    `lookupcache=pos` (nfs(5)). 0 and a preset's 8 are guesses."""
    reap: bool = False
    """Whether phase `reap` removes every attempt while evaluators hold a file of it
    open, as a reaper deletes trees under readers."""
    reap_holder: Literal["evaluator", "same_node"] = "evaluator"
    """Who holds an attempt open while phase `reap` deletes it. `evaluator` is the
    judging evaluators only. `same_node` adds the publisher itself, which holds the
    attempt's `MANIFEST` open across its own delete, as a reader on the reaper's
    node does. On NFS the deleting client then renames the held file to `.nfs...`
    instead of removing it, so the attempt's directory cannot be removed."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank stops its ops in phases `publish`, `evaluate`,
    and `browse`, the stonewall, and null runs every attempt and browse."""

    @model_validator(mode="after")
    def _receipt_after_close(self) -> PublishParams:
        if self.durability is Durability.NONE:
            raise ValueError(
                "swarm.publish needs durability close or fsync, since a receipt must "
                "follow the close of every file it names"
            )
        return self

    @model_validator(mode="after")
    def _holder_needs_reap(self) -> PublishParams:
        if self.reap_holder == "same_node" and not self.reap:
            raise ValueError(
                "reap_holder=same_node needs reap=true, since only phase reap deletes "
                "attempts"
            )
        return self

    @model_validator(mode="after")
    def _blob_is_one_file(self) -> PublishParams:
        if self.payload == "blob" and self.num_files != 1:
            raise ValueError(
                "payload=blob writes one file per attempt; set num_files=1 and "
                "total_bytes to the file's size"
            )
        return self

    @model_validator(mode="after")
    def _dirs_hold_attempts(self) -> PublishParams:
        entries = self.attempts + self.history_attempts
        if self.key_dirs > entries:
            raise ValueError(
                f"key_dirs must be at most attempts plus history_attempts ({entries}), "
                "so every directory holds an attempt"
            )
        return self

    def evaluator_count(self, local_world_size: int) -> int:
        """Return `evaluators`, or for null the count on nodes of `local_world_size`
        ranks: 2 under `cross_node` on nodes of 2 or more ranks, else 1."""
        if self.evaluators is not None:
            return self.evaluators
        return 2 if self.placement == "cross_node" and local_world_size > 1 else 1

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if msg := nodes_error(self.placement, nodes, "placement"):
            return msg
        # Without `nodes` a null count under `cross_node` is unknown, at least 1.
        count = self.evaluator_count(1 if nodes is None else nodes[1])
        if count >= world_size:
            return (
                "swarm.publish needs at least one publisher and one evaluator, got "
                f"{world_size} ranks and {count} evaluators; launch at "
                f"least {count + 1} ranks or lower evaluators"
            )
        if nodes is not None:
            evals = evaluator_ranks(world_size, nodes[1], count, self.placement)
            publishers = [r for r in range(world_size) if r not in evals]
            roles = ("publisher", "evaluator")
            if msg := roles_error(publishers, evals, nodes, self.placement, roles):
                return (
                    f"{msg}; set evaluators to 2 or more, so evaluators sit on 2 nodes"
                )
        return None


class PublishScenario:
    """Publish tree attempts with a manifest receipt to evaluators.

    `evaluators` ranks evaluate, and the others publish. In `publish` an op copies the
    tree into `attempts/p<rank>/a<n>.staging`, or `attempts/p<rank>-a<n>.staging` under
    `layout=wide`, renames it to its final name, and writes `MANIFEST.tmp`, renamed to
    `MANIFEST`, while evaluators look for receipts with no op. Under `payload=blob` the
    op also renames a new `CURRENT` over the last. In `evaluate` an op reads one
    attempt's receipt and every file. After the op the evaluator compares the bytes
    it read from each file with the tree.
    A `browse` op lists and stats the whole history, and a `reap` op deletes one attempt
    while evaluators hold its `MANIFEST` open. A promised violation, a bad held read, or
    a leftover raises `verify_mismatch` (exit 4), and a storage error other than ESTALE
    or the ENOENT a check defines fails the run with exit 4. A missing attempt after its
    rename raises `scenario_error` (exit 4), and bad roles `context_conflict` (exit 2).
    If two copies of `total_bytes` exceed a quarter of an evaluator's memory share,
    setup raises `validation` (exit 2).
    `cache=cold` can raise `cache_not_cold` (exit 3).

    For cache preparation, `publish` names each publisher's home and each
    evaluator's judged homes. In `evaluate` only evaluators name reads, using
    their assigned attempts or each assigned publisher's `CURRENT` and last
    attempt under `blob`. In `browse` evaluators name `attempts/`, and in
    `reap` publishers name their own attempts and evaluators their judged ones.
    Under `cache=cold` each publisher names its files, including its count file,
    with `ctx.write_back` for `evaluate`.

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.publish"
    version: ClassVar[int] = 13
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one attempt's publish, read by an evaluator, or removal",
        phase_op_unit={
            "browse": (
                "one evaluator's walk of every publisher's attempts, with "
                "`missing_lookups` stats of absent names"
            )
        },
        synchronized=False,
        param_scale={
            "attempts": None,
            "num_files": None,
            "total_bytes": None,
            "browses": "per_rank",
            "missing_lookups": "per_rank",
        },
    )
    Params = PublishParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._src: str | None = None
        self._tree_files: list[str] = []
        self._attempt_buffers = _AttemptBuffers(bytearray(), memoryview(b""))
        self._receipt = b""
        self._judged: list[tuple[int, int]] = []
        self._assigned: list[tuple[int, int]] = []
        self._observations: list[Observation] = []
        self._buf = memoryview(b"")
        self._attempts = 0
        self._publishers: list[int] = []
        self._paths = AttemptPaths("", "nested", 1, ())
        self._published: list[int] = []
        # Under a stonewall, what `_check_looks` judges of this evaluator's looks
        # of `publish` once `_share_published` agreed on every rank's attempts.
        self._looks: (
            tuple[Mapping[tuple[int, int], str | None], set[tuple[int, int]], _Faults]
            | None
        ) = None
        # The attempt each `blob` pointer's bytes name, per publisher.
        self._pointer_names: list[dict[bytes, int]] = []
        # A publisher's reap: its removals that met ENOTEMPTY or EBUSY, the first
        # of them with the first entry it left, and its .nfs* names left.
        self._reaped: tuple[int, str | None, int] = (0, None, 0)

    def phases(self, params: PublishParams) -> list[PhaseSpec]:
        wall = stonewall_ns(params.duration_s)
        phases = [
            PhaseSpec(
                "publish", SpanKind.MEASURED, CachePolicy.AS_IS, params.attempts, wall
            ),
            PhaseSpec(
                "evaluate", SpanKind.MEASURED, params.cache, params.attempts, wall
            ),
        ]
        if params.browses:
            phases.append(
                PhaseSpec(
                    "browse", SpanKind.MEASURED, params.cache, params.browses, wall
                )
            )
        if params.reap:
            phases.append(
                PhaseSpec("reap", SpanKind.MEASURED, CachePolicy.AS_IS, params.attempts)
            )
        # Publishers and evaluators run different ops in each phase.
        return [replace(p, ops_vary=True) for p in phases]

    def setup(self, ctx: RunContext, params: PublishParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        world, lws = ctx.rank.world_size, ctx.rank.local_world_size
        evals = evaluator_ranks(
            world, lws, params.evaluator_count(lws), params.placement
        )
        self._publishers = [r for r in range(world) if r not in evals]
        self._paths = AttemptPaths(
            f"{ctx.workdir}/attempts",
            params.layout,
            params.key_dirs,
            tuple(self._publishers),
        )
        self._published = [0 if r in evals else params.attempts for r in range(world)]
        self._pointer_names = [
            {self._paths.pointer_text(p, m): m for m in range(made)}
            for p, made in enumerate(self._published)
        ]
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        # Every publisher builds the same seeded tree, so rank 0, a publisher,
        # holds the receipt every MANIFEST must read as, which the step gives
        # every rank once every rank's setup ended.
        role = partial(self._setup_role, ctx, params, evals)
        self._receipt = ctx.step(role, _rank0).encode()
        # Every attempt copies that tree and writes that receipt, and every read
        # reads them back, so they and the pointers of `blob` bound the distinct
        # bytes of every phase.
        distinct = params.total_bytes + len(self._receipt)
        if params.payload == "blob":
            distinct += sum(len(t) for names in self._pointer_names for t in names)
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed, distinct)
        self._name_cache_paths(ctx, params)

    def _name_cache_paths(self, ctx: RunContext, params: PublishParams) -> None:
        paths, rank = self._paths, ctx.rank.rank
        evaluator = self._src is None
        publishers = dict.fromkeys(p for p, _ in self._judged) if evaluator else [rank]
        assigned = self._assigned
        if params.payload == "blob":
            assigned_publishers = dict.fromkeys(p for p, _ in assigned)
            ctx.cache_files("evaluate", [paths.pointer(p) for p in assigned_publishers])
            assigned = [(p, self._published[p] - 1) for p in assigned_publishers]
        trees = {
            "publish": list(dict.fromkeys(paths.home(p) for p in publishers)),
            "evaluate": [paths.attempt(p, n) for p, n in assigned],
            "browse": [paths.root] if evaluator else [],
        }
        if params.reap:
            reaped = (
                self._judged
                if evaluator
                else [(rank, n) for n in range(self._published[rank])]
            )
            trees["reap"] = [paths.attempt(p, n) for p, n in reaped]
        for phase in self.phases(params):
            ctx.cache_trees(phase.name, trees[phase.name])

    def _setup_role(
        self, ctx: RunContext, params: PublishParams, evals: Sequence[int]
    ) -> str | None:
        """Set this rank up as an evaluator, when `evals` holds it, or else as a
        publisher, and return the receipt it built on rank 0, None elsewhere."""
        rank = ctx.rank.rank
        if rank in evals:
            self._setup_evaluator(ctx, params, evals)
        else:
            self._setup_publisher(ctx, params)
        return self._receipt.decode() if rank == 0 else None

    def _setup_evaluator(
        self, ctx: RunContext, params: PublishParams, evals: Sequence[int]
    ) -> None:
        """Check the memory bound, prepare the tree and read buffers, and assign
        this evaluator its attempts."""
        planned = 2 * params.total_bytes
        limit = memory_share(ctx.rank) // 4
        if planned > limit:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"evaluator rank {ctx.rank.rank} would keep {planned / 1e6:.1f} MB "
                f"(two copies of total_bytes={params.total_bytes}), above the "
                f"{limit / 1e6:.1f} MB that a quarter of its memory share allows; "
                "lower total_bytes",
            )
        rank, publishers = ctx.rank.rank, self._publishers
        judges = judging_readers(ctx.rank, publishers, evals, params.placement)
        self._judged = [
            (p, n)
            for p, judged_by in zip(publishers, judges, strict=True)
            if rank in judged_by
            for n in range(params.attempts)
        ]
        plan = assign_attempts(
            publishers,
            params.attempts,
            evals,
            ctx.rank.local_world_size,
            params.placement,
        )
        self._assigned = plan[rank]
        tree = _tree_bytes(params.total_bytes, params.seed)
        # The slack lets a file's last read_full call take a whole COPY_CHUNK view.
        # CPython's bytearray(n) zero-fills every byte (Objects/bytearrayobject.c),
        # so the buffer is resident before the first op.
        buf = memoryview(bytearray(params.total_bytes + COPY_CHUNK))
        self._attempt_buffers = _AttemptBuffers(tree, buf)
        self._buf = memoryview(bytearray(COPY_CHUNK))
        if params.payload == "blob":
            # A refresh reads its publisher's pointer, then the last attempt.
            last = {
                p: self._paths.attempt(p, params.attempts - 1)
                for p, _ in self._assigned
            }
            reads = [
                path
                for p, a in last.items()
                for path in (self._paths.pointer(p), f"{a}/MANIFEST", a)
            ]
        else:
            attempts = [self._paths.attempt(p, n) for p, n in self._assigned]
            reads = [p for a in attempts for p in (f"{a}/MANIFEST", a)]
        ctx.read_set("evaluate", reads)

    def _setup_publisher(self, ctx: RunContext, params: PublishParams) -> None:
        """Build this publisher's tree, receipt, attempts dirs, and past attempts,
        and without `reap` name the files `_check_own` reads back in verify."""
        rank = ctx.rank.rank
        self._src = f"{tempfile.gettempdir()}/prism-{ctx.run_id}/src-r{rank}"
        sizes = tree_sizes(
            params.num_files,
            params.total_bytes,
            params.size_distribution,
            params.seed,
        )
        build_tree(self._src, sizes, params.files_per_dir, params.seed)
        files = load_manifest(self._src, params).files
        self._tree_files = [f.path for f in files]
        self._receipt = "".join(
            f"{f.path} {f.size} {f.blake2b}\n" for f in files
        ).encode()
        self._buf = memoryview(bytearray(COPY_CHUNK))
        for j in range(params.key_dirs):
            os.makedirs(self._paths.dir_of(rank, j), exist_ok=True)
        for m in range(params.history_attempts):
            past = self._paths.entry(rank, m, f"h{m}")
            os.mkdir(past)
            Path(past, "MANIFEST").write_bytes(self._receipt)
        if not params.reap:
            attempts = [self._paths.attempt(rank, n) for n in range(params.attempts)]
            reads = [p for a in attempts for p in (f"{a}/MANIFEST", a)]
            if params.payload == "blob":
                reads.append(self._paths.pointer(rank))
            ctx.read_set("verify", reads)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: PublishParams, rec: Recorder
    ) -> None:
        if phase.name == "publish":
            if phase.stonewall_ns is not None:
                # Queued before the first op, so both run even after a failed publish.
                # The count ends the evaluators' wait, and every rank takes the step of
                # `_share_published`.
                if self._src is not None:
                    ctx.defer_call(partial(self._write_count, ctx, params))
                ctx.defer_call(partial(self._share_published, ctx, params))
            if self._src is not None and params.cache is CachePolicy.COLD:
                ctx.defer_call(partial(self._name_write_back, ctx, params))
        if (
            params.reap
            and self._src is not None
            and phase.name == ("browse" if params.browses else "evaluate")
        ):
            # Phase reap removes every attempt, so the publisher reads its own back
            # before it, once every rank has left this phase's window.
            ctx.defer_next(partial(self._check_own, ctx, params, phase.name))
        if phase.name == "reap":
            self._reap(ctx, params, rec)
        elif phase.name == "browse":
            if self._src is None:
                self._browse(phase, ctx, params, rec)
        elif phase.name == "evaluate" and params.payload == "blob":
            self._refresh(phase, ctx, rec)
        elif phase.name == "evaluate":
            self._evaluate(phase, ctx, rec)
        elif self._src is not None:
            self._publish(phase, ctx, params, rec)
        else:
            self._await_receipts(phase, ctx, params)

    def _name_write_back(self, ctx: RunContext, params: PublishParams) -> None:
        rank, paths = ctx.rank.rank, self._paths
        names = ("MANIFEST", *self._tree_files)
        attempts = (paths.attempt(rank, n) for n in range(self._attempts))
        files = [f"{attempt}/{name}" for attempt in attempts for name in names]
        files.extend(
            f"{paths.entry(rank, m, f'h{m}')}/MANIFEST"
            for m in range(params.history_attempts)
        )
        if params.payload == "blob" and self._attempts:
            files.append(paths.pointer(rank))
        files.append(self._count_file(ctx, rank))
        ctx.write_back("evaluate", files)

    def _publish(
        self, phase: PhaseSpec, ctx: RunContext, params: PublishParams, rec: Recorder
    ) -> None:
        assert self._src is not None
        rank = ctx.rank.rank
        for n in op_range(phase.iterations, phase, ctx):
            final = self._paths.attempt(rank, n)
            with rec.op(0) as op:
                copied = copy_tree(
                    self._src,
                    f"{final}.staging",
                    "copy",
                    params.durability,
                    ctx.defer_close,
                )
                os.rename(f"{final}.staging", final)
                tmp = f"{final}/MANIFEST.tmp"
                try:
                    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                except FileNotFoundError as err:
                    raise ScenarioError(
                        ErrorKind.SCENARIO_ERROR,
                        f"{final} is missing after the rename of {final}.staging; "
                        f"open of {tmp} raised ENOENT",
                    ) from err
                with closing_on_error(fd):
                    written = write_full(fd, memoryview(self._receipt))
                apply_durability(fd, params.durability, tmp)
                os.rename(tmp, f"{final}/MANIFEST")
                if params.payload == "blob":
                    pointer = self._paths.pointer(rank)
                    fd = os.open(
                        f"{pointer}.tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644
                    )
                    with closing_on_error(fd):
                        named = self._paths.pointer_text(rank, n)
                        written += write_full(fd, memoryview(named))
                    apply_durability(fd, params.durability, f"{pointer}.tmp")
                    os.rename(f"{pointer}.tmp", pointer)
                op.set_bytes(copied + written)
            self._attempts += 1

    def _write_count(self, ctx: RunContext, params: PublishParams) -> None:
        """Write how many attempts this publisher published to `published/p<rank>`,
        by a rename so that an evaluator never reads part of it."""
        path = self._count_file(ctx, ctx.rank.rank)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _write_int(f"{path}.tmp", self._attempts, params.durability)
        os.rename(f"{path}.tmp", path)

    def _share_published(self, ctx: RunContext, params: PublishParams) -> None:
        """Agree on each rank's published attempts, 0 for an evaluator, as
        `_published`, in one step after `t1` of a stonewalled phase `publish`. Then
        drop the judged and assigned attempts no publisher published, so a stonewall
        that cut publishing leaves no false violation, and name the cache paths again
        from what is left, so no phase names an attempt that was never made."""
        made = ctx.step(lambda: self._attempts)
        self._published = made
        self._judged = [(p, n) for p, n in self._judged if n < made[p]]
        self._assigned = [(p, n) for p, n in self._assigned if n < made[p]]
        self._name_cache_paths(ctx, params)
        if self._looks is not None:
            self._check_looks(ctx, *self._looks)

    def _count_file(self, ctx: RunContext, publisher: int) -> str:
        return f"{ctx.workdir}/published/p{publisher}"

    def _await_receipts(
        self, phase: PhaseSpec, ctx: RunContext, params: PublishParams
    ) -> None:
        """Look for the receipt of each judged attempt in passes, until a look has
        found it or its publisher's deadline has passed, then defer `_check_looks`. A
        look reads one MANIFEST, and a pass makes no look for a publisher past its
        deadline, so a receipt counts as seen only when a look that started before
        that deadline found it. The phase's `close_to_open` check judges a look
        that finds a receipt that differs from the published one as it finds it,
        so a later raise keeps it, and counts each storage error of a look or of a
        count read, an ESTALE as no event. A look that raises keeps the raw doc of
        the phase."""
        timeout_ns = round(params.timeout_s * 10**9)
        poll_ns = round(params.poll_interval_ms * 10**6)
        # Under fixed work every publisher publishes all its attempts, and under a
        # stonewall each one writes how many it published after its last op.
        counts = (
            {} if phase.stonewall_ns is not None else dict(enumerate(self._published))
        )
        judged = {p for p, _ in self._judged}
        # A publisher writes its count after its last op, so every attempt below the
        # count was published before the evaluator read it, and its receipt has
        # until `timeout_s` after that read to appear, at most until `timeout_s`
        # after the stonewall.
        latest_ns = ctx.clock.now_ns() + (phase.stonewall_ns or 0) + timeout_ns
        deadline_ns = dict.fromkeys(judged, latest_ns)
        found: dict[tuple[int, int], str | None] = {}
        faults = self._faults(ctx, "publish")
        # Queued before the first look, so a look that raises keeps the raw doc,
        # which `_check_reads` keeps again with its rereads.
        ctx.defer_call(lambda: self._keep_faults(ctx, "publish", faults.doc()))
        met: OrderedDict[tuple[int, int], Fault] = OrderedDict()
        unread: set[tuple[int, int]] = set()
        rank = ctx.rank.rank
        where = f"evaluator r{rank} publish"
        pending = self._judged

        def find(p: int, n: int, fault: str | None) -> None:
            # A look found the receipt of attempt n of p, which differs from the
            # published one when `fault` says how.
            found[p, n] = fault
            if fault is not None:
                faults.defect(f"{where} p{p}/a{n}")(fault)

        try:
            while pending:
                for p in judged - counts.keys():
                    count, shut = read_whole_and_close(self._count_file(ctx, p))
                    if shut is not None:
                        faults.add(f"{where} count of p{p}", shut)
                    if isinstance(count, Fault):
                        if count.key != "open ENOENT":
                            faults.add(f"{where} count of p{p}", count)
                    # A read of another client's file can come back short or
                    # garbled, so only a whole count ends the wait for it.
                    elif whole := _COUNT_RE.fullmatch(count):
                        counts[p] = int(whole[1])
                        deadline_ns[p] = min(latest_ns, ctx.clock.now_ns() + timeout_ns)
                pending = [
                    (p, n) for p, n in pending if p not in counts or n < counts[p]
                ]
                stopped: set[int] = set()
                for p, n in pending:
                    if p in stopped or ctx.clock.now_ns() >= deadline_ns[p]:
                        continue
                    at = f"{where} p{p}/a{n}"
                    look, cut, shut = _look(
                        self._paths.attempt(p, n),
                        self._receipt,
                        faults.expected,
                        partial(find, p, n),
                    )
                    if shut is not None:
                        faults.add(at, shut)
                    key = p, n
                    if (last := met.pop(key, None)) is not None:
                        unread.remove(key)
                        faults.add(at, last)
                        while met and next(iter(met)) not in unread:
                            (publisher, attempt), ready = met.popitem(last=False)
                            faults.add(f"{where} p{publisher}/a{attempt}", ready)
                    if not isinstance(look, Fault):
                        find(p, n, look[1])
                        if cut is not None:
                            if met:
                                met[key] = cut
                            else:
                                faults.add(at, cut)
                    elif look.key != "open ENOENT":
                        met[key] = look
                        unread.add(key)
                    elif p not in counts:
                        # Attempts appear in order, so before its count is known a
                        # pass skips a publisher's attempts after its first missing
                        # one. After that it looks for each one below the count, so
                        # a receipt that never appears hides no later one.
                        stopped.add(p)
                now_ns = ctx.clock.now_ns()
                pending = [
                    (p, n)
                    for p, n in pending
                    if (p, n) not in found and now_ns < deadline_ns[p]
                ]
                if pending and poll_ns:
                    ctx.sleep(poll_ns)
        finally:
            for (p, n), last in met.items():
                at = f"{where} p{p}/a{n}"
                if (p, n) in found:
                    faults.add(at, last)
                else:
                    faults.read(last, _no_defect, at)
        looks = (found, unread, faults)
        if phase.stonewall_ns is None:
            ctx.defer_call(partial(self._check_looks, ctx, *looks))
        else:
            # Only the step of `_share_published` tells which attempts were made.
            self._looks = looks

    def _faults(self, ctx: RunContext | VerifyContext, stage: str) -> _Faults:
        """Return the tally of this evaluator's storage errors in `stage`, each also
        counted in the stage's `close_to_open` check, which judges its reads."""
        expected = _EXPECTED_FAULTS[stage]
        check = ctx.check(stage, "close_to_open", expected=expected, unit="reads")
        return _Faults(check, expected)

    def _check_looks(
        self,
        ctx: RunContext,
        found: Mapping[tuple[int, int], str | None],
        unread: Collection[tuple[int, int]],
        faults: _Faults,
    ) -> None:
        """Judge each judged attempt: `visible_within_timeout` by whether a look
        found its receipt, and `close_to_open` as `_check_reads` does, with the
        fault that `found` holds for that look, leaving out an attempt in `unread`,
        whose last look met a storage error and so left it unknown, which
        `visible_within_timeout` counts as skipped. Under a stonewall it runs
        after `_share_published`, so `_judged` holds only the published
        attempts."""
        rank = ctx.rank.rank
        looks = [
            Observation("publish", rank, p, n, (p, n) in found, found.get((p, n)))
            for p, n in self._judged
            if (p, n) in found or (p, n) not in unread
        ]
        seen = ctx.check("publish", "visible_within_timeout", unit="receipts")
        for o in looks:
            seen.read(o.seen, partial(unseen, o))
        seen.skip(len(self._judged) - len(looks))
        self._check_reads(ctx, "publish", looks, faults)

    def _evaluate(self, phase: PhaseSpec, ctx: RunContext, rec: Recorder) -> None:
        """Read each assigned attempt in one op. Judge the bytes, faults and
        failed closes after its span, including the prefix of a read that raised.
        The deferred `_check_reads` keeps the observations and the raw doc."""
        rank = ctx.rank.rank
        reads: list[Observation] = []
        faults = self._faults(ctx, "evaluate")
        saw = _saw(self._observations)
        ctx.defer_call(partial(self._check_reads, ctx, "evaluate", reads, faults))
        for i in op_range(len(self._assigned), phase, ctx):
            p, n = self._assigned[i]
            who = receipt_words("evaluate", rank, p, n)
            attempt = _AttemptRead()
            try:
                with rec.op(0) as op:
                    _read_attempt(
                        self._paths.attempt(p, n),
                        self._receipt,
                        self._buf,
                        self._attempt_buffers,
                        faults.expected,
                        attempt,
                    )
                    if failed := attempt.errors or attempt.closes:
                        op.fail(failed[0].errno)
                    else:
                        op.set_bytes(attempt.moved)
            finally:
                fault = attempt.judge(faults, who, who)
            if o := _evaluated(rank, p, n, fault, attempt, faults, saw):
                reads.append(o)

    def _refresh(self, phase: PhaseSpec, ctx: RunContext, rec: Recorder) -> None:
        """Under `blob`, refresh the publisher of each assigned attempt: read its
        `CURRENT` and the whole attempt it names in one op. The phase's
        `close_to_open` check judges each pointer read as `check_pointers` does, as
        soon as it returns, since `_published` holds what each publisher published
        once phase `publish` ended, and each attempt read as `_evaluate` does, so a
        later raise keeps both. `_check_reads` it defers before the first refresh,
        as `_evaluate` does. A pointer whose bytes name no attempt leaves no
        attempt to read, so its refresh adds no op. A pointer read that a storage
        error other than its open's ENOENT ends, a read's ENOENT included, counts
        as the read it left unjudged, as an attempt read's does, beside a
        violation when the bytes it returned before the error are not the start
        of its publisher's last attempt's name (`_pointer_prefix`), and a close
        that fails after a pointer read counts beside the read, which stays judged."""
        rank = ctx.rank.rank
        reads: list[Observation] = []
        refreshes: list[PointerRead] = []
        faults = self._faults(ctx, "evaluate")
        saw = _saw(self._observations)
        ctx.defer_call(partial(self._check_reads, ctx, "evaluate", reads, faults))
        for i in op_range(len(self._assigned), phase, ctx):
            p, _ = self._assigned[i]
            where = f"evaluator r{rank} refresh p{p}"
            attempt = _AttemptRead()
            who = None
            n = None
            fault = None
            try:
                with rec.op(0) as op:
                    text, shut = read_whole_and_close(self._paths.pointer(p))
                    if shut is not None:
                        faults.add(where, shut)
                    if isinstance(text, Fault) and text.key != "open ENOENT":
                        last = self._published[p] - 1
                        faults.read(
                            text,
                            _no_defect,
                            where,
                            prefix=partial(
                                _pointer_prefix, self._paths, p, last, where
                            ),
                        )
                    else:
                        refreshes.append(self._pointed(rank, p, text))
                        faults.read(
                            refreshes[-1],
                            partial(pointer_violation, self._published),
                            where,
                        )
                        n = refreshes[-1].named
                    if n is not None:
                        who = receipt_words("evaluate", rank, p, n)
                        _read_attempt(
                            self._paths.attempt(p, n),
                            self._receipt,
                            self._buf,
                            self._attempt_buffers,
                            faults.expected,
                            attempt,
                        )
                    failed = [f for f in (text, shut) if isinstance(f, Fault)]
                    if failed := failed + attempt.errors + attempt.closes:
                        op.fail(failed[0].errno)
                    elif isinstance(text, bytes) and n is not None:
                        op.set_bytes(len(text) + attempt.moved)
                    else:
                        op.discard()
            finally:
                if who is not None:
                    fault = attempt.judge(faults, who, who)
            if n is not None and (
                o := _evaluated(rank, p, n, fault, attempt, faults, saw)
            ):
                reads.append(o)

    def _pointed(self, rank: int, p: int, text: bytes | Fault) -> PointerRead:
        """Return evaluator `rank`'s refresh of publisher `p` from what its read of
        `CURRENT` gave, `text`, its bytes or the `Fault` of its open's ENOENT."""
        if isinstance(text, Fault):
            return PointerRead(rank, p, None, text.text)
        n = self._pointer_names[p].get(text)
        if n is None:
            what = f"CURRENT holds {len(text)} bytes that name no attempt"
            return PointerRead(rank, p, None, what)
        return PointerRead(rank, p, n, None)

    def _check_reads(
        self,
        ctx: RunContext,
        phase: str,
        reads: Sequence[Observation],
        faults: _Faults,
    ) -> None:
        """Add the observations `reads` to this rank's. For each `publish` look
        that saw a receipt without a fault, `_reread` its attempt, which the check
        of `faults` judges as the observation's read. A reread left unread keeps its
        observation, which `visible_within_timeout` still judges. Then keep the raw
        doc of `phase` with `faults`, also after a reread that raises."""
        try:
            for o in reads:
                if phase == "publish" and o.seen and o.fault is None:
                    who = receipt_words(o.phase, o.evaluator, o.publisher, o.n)
                    where = f"evaluator r{o.evaluator} reread p{o.publisher}/a{o.n}"
                    self._reread(o.publisher, o.n, who, where, o.phase, faults)
                self._observations.append(o)
        finally:
            self._keep_faults(ctx, phase, faults.doc())

    def _reread_judged(self, ctx: VerifyContext) -> None:
        """`_reread` each attempt whose receipt a read of this evaluator saw, as a
        `verify` observation, so a change after the last phase is a fault, which
        verify's `close_to_open` check judges as the reread finds it. A reread left
        unread adds no observation. A reread that raises keeps the observations
        before it and the faults met before the raise, and each planned reread
        that no read counted counts as skipped (`Check.planned`)."""
        rank = ctx.rank.rank
        faults = self._faults(ctx, "verify")
        judged = {(o.publisher, o.n) for o in self._observations if o.seen}
        with faults.check.planned(len(judged)):
            for p, n in sorted(judged):
                where = receipt_words("verify", rank, p, n)
                fault, unread = self._reread(p, n, where, where, "the phases", faults)
                if not unread:
                    self._observations.append(
                        Observation("verify", rank, p, n, True, fault)
                    )

    def _read_hashed(
        self, p: int, n: int, faults: _Faults, who: str, where: str
    ) -> tuple[_AttemptRead, str | None]:
        """Hash each member through the scratch buffer and judge the attempt,
        including what it read before a raise."""
        attempt = _AttemptRead()
        try:
            _read_attempt(
                self._paths.attempt(p, n),
                self._receipt,
                self._buf,
                None,
                faults.expected,
                attempt,
            )
        finally:
            fault = attempt.judge(faults, who, where)
        return attempt, fault

    def _reread(
        self, p: int, n: int, who: str, where: str, after: str, faults: _Faults
    ) -> tuple[str | None, bool]:
        """Read attempt `n` of publisher `p` again by path, comparing digests, and
        return its first fault, None when all matched, and whether a storage error
        left it unread. The check of `faults` judges the reread as `<who>:
        <fault>` and counts its storage errors and failed closes at `where`, as
        `_AttemptRead.judge` does, and a receipt gone since `after` read it is a fault,
        whose open's ENOENT counts beside it. Any other storage error, a read's
        ENOENT included, leaves the reread unread unless it found a fault, and a
        failed close leaves it judged."""
        attempt, fault = self._read_hashed(p, n, faults, who, where)
        errors = attempt.errors
        if errors and errors[0].key == "open ENOENT":
            faults.add(where, errors[0])
            fault = f"{errors[0].text} after {after} read it"
            faults.defect(who)(fault)
        elif not errors and fault is None:
            faults.read(attempt.moved, _no_defect, where)
        return fault, bool(errors) and fault is None

    def _keep_faults(self, ctx: RunContext, phase: str, doc: dict[str, object]) -> None:
        """Keep `doc` as this evaluator's raw doc of `phase` and for `verify`. A
        publisher keeps none."""
        if self._src is None:
            ctx.keep_raw(phase, doc)

    def _browse(
        self, phase: PhaseSpec, ctx: RunContext, params: PublishParams, rec: Recorder
    ) -> None:
        """Walk the attempts in each op, with `missing_lookups` stats of absent
        names, and keep what the walks listed wrong as the phase's raw doc, also
        after a walk or lookup that raised. The phase's check judges each lookup
        as it returns, so a later raise keeps a stat of an absent name that
        succeeded, which is wrong data. Each storage error of a walk or a lookup
        counts in that check, an ESTALE as no event, the walk's also when a later
        call of the walk raises."""
        publishers = self._publishers
        walks = []
        expected = _EXPECTED_FAULTS["browse"]
        faults = _Faults(
            ctx.check("browse", expected=expected, unit="lookups"), expected
        )
        rank = ctx.rank.rank
        try:
            for i in op_range(phase.iterations, phase, ctx):
                where = f"evaluator r{rank} browse walk {i}"
                cut: list[Fault] = []
                with rec.op(0) as op:
                    try:
                        listed = _list_attempts(self._paths.root, cut)
                    finally:
                        for fault in cut:
                            faults.add(where, fault)
                    if cut:
                        op.fail(cut[0].errno)
                    for k in range(params.missing_lookups):
                        p = publishers[k % len(publishers)]
                        missing = self._paths.entry(p, k, f"missing-{k}")
                        got = _absent(stat_size(missing))
                        # Judged before the next lookup, which may raise.
                        judge = partial(_found_absent, missing)
                        faults.read(got, judge, f"{where} lookup")
                        if isinstance(got, Fault):
                            op.fail(got.errno)
                walks.append(Walk(rank, listed, not cut))
        finally:
            published = [
                (p, n) for p, made in enumerate(self._published) for n in range(made)
            ]
            whole = sum(walk.whole for walk in walks)
            doc = {"walks": whole, **browse_counts(walks, published)}
            self._keep_faults(ctx, "browse", doc | faults.doc())

    def _reap(self, ctx: RunContext, params: PublishParams, rec: Recorder) -> None:
        """Remove every attempt in lockstep rounds while evaluators, and under
        `reap_holder=same_node` the publisher, hold its `MANIFEST` open, each held
        read judged as `_Holds` and `_read_held` say."""
        expected = _EXPECTED_FAULTS["reap"]
        stale = ctx.check("reap", "no_estale", expected=expected, unit="held reads")
        ok = ctx.check("reap", expected=expected, unit="held reads")
        holds = _Holds(stale, ok, _Faults(ok, expected, also=(stale,)))
        if self._src is not None:
            self._remove_attempts(ctx, params, rec, holds)
        else:
            self._hold_attempts(ctx, holds)

    def _remove_attempts(
        self, ctx: RunContext, params: PublishParams, rec: Recorder, holds: _Holds
    ) -> None:
        """Remove attempt n in round n, counting ENOTEMPTY and EBUSY, each of which
        fails its op, since the removal did not complete. Each round is two steps,
        with one more at the end, which every rank takes, so none loops by
        `op_range`: the first holds the round's `MANIFEST` under
        `reap_holder=same_node` after it reads the last round's, and the second
        removes the attempt. A held `MANIFEST` is read after its removal and its
        read judged by `holds`, then what a failed removal left of the attempt is
        listed, and then the `MANIFEST` is closed. The counts and faults are kept
        as the raw document of phase `reap`, also after a step that raised, as
        `_hold_attempts` does for an evaluator. A removal that fails otherwise, or
        a hold, read, or listing that raises, as a client out of descriptors does,
        fails its step, which ends the rounds on every rank, with the close of a
        held fd after its error by `close_after`."""
        rank = ctx.rank.rank
        hold = params.reap_holder == "same_node"
        rounds = max(self._published)
        enotempty = 0
        first: list[str] = []
        left: list[dict[str, str | bool]] = []
        stuck: set[int] = set()
        reads = [0]
        view = memoryview(bytearray(len(self._receipt) + 1))
        # The fd of the round's held `MANIFEST`, its path, and its round.
        held: list[tuple[int, str, int]] = []

        def turn(n: int) -> None:
            try:
                while held:
                    fd, manifest, m = held.pop()
                    attempt = os.path.dirname(manifest)
                    where = f"publisher r{rank} reap p{rank}/a{m}"
                    try:
                        # Judged before the listing, which may raise.
                        reader = f"publisher r{rank}"
                        got = self._read_held(holds, reader, fd, view, manifest)
                        holds.judge(reader, manifest, got, where)
                        reads[0] += not isinstance(got, Fault)
                        # Listed before the close, after which an NFS client
                        # removes the file it renamed to .nfs<id>.
                        names, unlisted = (
                            listed_names(attempt) if m in stuck else ([], None)
                        )
                    except BaseException as err:  # noqa: BLE001, re-raised with its closes
                        raise close_after(err, [(fd, manifest)])
                    shut = close_fault(fd, manifest)
                    for fault in (shut, unlisted):
                        if fault is not None:
                            holds.faults.add(where, fault)
                    left.extend(
                        {
                            "path": os.path.relpath(f"{attempt}/{name}", ctx.workdir),
                            "silly_rename": name.startswith(".nfs"),
                        }
                        for name in sorted(names)
                    )
                if hold and n < self._attempts:
                    manifest = f"{self._paths.attempt(rank, n)}/MANIFEST"
                    opened = open_fd(manifest)
                    if isinstance(opened, Fault):
                        where = f"publisher r{rank} reap p{rank}/a{n}"
                        holds.faults.read(opened, _no_defect, where)
                    else:
                        held.append((opened, manifest, n))
            except BaseException as err:  # noqa: BLE001, re-raised with its closes
                gone, held[:] = list(held), []
                raise close_after(err, [(fd, path) for fd, path, _ in gone])

        def remove(n: int) -> None:
            nonlocal enotempty
            if n >= self._attempts:
                return
            attempt = self._paths.attempt(rank, n)
            with rec.op(0) as op:
                try:
                    shutil.rmtree(attempt)
                except OSError as err:
                    if err.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                        raise
                    name = errno.errorcode[err.errno]
                    op.fail(name)
                    enotempty += 1
                    stuck.add(n)
                    if not first:
                        rel = os.path.relpath(attempt, ctx.workdir)
                        first.append(f"{rel}: rmtree met {name}")

        try:
            for n in range(rounds + 1):
                ctx.step(partial(turn, n))
                if n == rounds:
                    break
                ctx.step(partial(remove, n))
        except BaseException:
            # A failed step ends the rounds while this rank holds a MANIFEST. The
            # step agreed on its failure already, so a failed close counts in the
            # check, which the phase's agreement carries.
            gone, held[:] = list(held), []
            for fd, manifest, m in gone:
                if (shut := close_fault(fd, manifest)) is not None:
                    holds.faults.add(f"publisher r{rank} reap p{rank}/a{m}", shut)
            raise
        finally:
            silly = len([e for e in left if e["silly_rename"]])
            doc: dict[str, object] = {"enotempty": enotempty}
            if hold:
                doc |= {
                    "held_reads": reads[0],
                    "silly_renamed": silly,
                    "leftovers": left[:_LEFTOVER_SAMPLES],
                } | holds.faults.doc()
            ctx.keep_raw("reap", doc)
        witness = first[0] if first else None
        if left:
            witness = f"{witness}; first leftover {left[0]['path']}"
        self._reaped = (enotempty, witness, silly)

    def _hold_attempts(self, ctx: RunContext, holds: _Holds) -> None:
        """Hold and read each judged attempt whose receipt this evaluator saw, in
        round n of the reap steps, and list the directory of each judged attempt,
        keeping the listings that named an entry twice and the faults as the raw
        document of phase `reap`. Each round is two steps, with one more at the end,
        which every rank takes, so none loops by `op_range`: the first reads and
        closes the fds held in the last round, after their removal, each read judged
        by `holds`, and holds the round's, and the second lists the round's
        directories. An attempt whose receipt it never saw may be missing, a late
        receipt that `visible_within_timeout` already counts, so it is not held. A
        held `open`, a listing, or a held read that a storage error ends counts by
        syscall and errno and leaves that read or listing out, except a held read's
        ESTALE, which `no_estale` counts, and the bytes that a held read returned
        before its error are wrong data when they differ from the receipt
        (`_read_held`). A held fd's close that fails with a storage error counts the
        same way beside the read it ends, so a read that gave wrong bytes or ESTALE
        before such a close is still judged. A hold, listing, or read that raises, as
        a client out of descriptors does, fails its step, which ends the rounds on
        every rank, with the close of each fd held after its error by
        `close_after`."""
        rank = ctx.rank.rank
        twice: list[str] = []
        view = memoryview(bytearray(len(self._receipt) + 1))
        seen = {(o.publisher, o.n) for o in self._observations if o.seen}
        rounds = max(self._published)
        # Each held fd with its publisher, path, and round.
        held: list[tuple[int, int, str, int]] = []

        def turn(n: int) -> None:
            try:
                while held:
                    p, fd, path, m = held.pop(0)
                    where = f"evaluator r{rank} reap p{p}/a{m}"
                    reader = f"evaluator r{rank}"
                    read = partial(
                        self._read_held,
                        holds,
                        reader,
                        view=view,
                        path=path,
                    )
                    got, shut = read_fd_and_close(fd, path, read)
                    holds.judge(reader, path, got, where)
                    if shut is not None:
                        holds.faults.add(where, shut)
                for p in (p for p, m in self._judged if m == n and (p, n) in seen):
                    path = f"{self._paths.attempt(p, n)}/MANIFEST"
                    opened = open_fd(path)
                    if isinstance(opened, Fault):
                        where = f"evaluator r{rank} reap p{p}/a{n}"
                        holds.faults.read(opened, _no_defect, where)
                    else:
                        held.append((p, opened, path, n))
            except BaseException as err:  # noqa: BLE001, re-raised with its closes
                gone, held[:] = list(held), []
                raise close_after(err, [(fd, path) for _, fd, path, _ in gone])

        def listing(n: int) -> None:
            for p in (p for p, m in self._judged if m == n):
                directory = self._paths.dir_of(p, n)
                names, unlisted = listed_names(directory)
                if unlisted is not None:
                    holds.faults.add(f"evaluator r{rank} reap round {n}", unlisted)
                counted = Counter(names)
                if dup := [name for name, k in counted.items() if k > 1]:
                    name = os.path.relpath(f"{directory}/{dup[0]}", self._paths.root)
                    twice.append(f"evaluator r{rank} reap lists {name} twice")

        try:
            for n in range(rounds + 1):
                ctx.step(partial(turn, n))
                if n == rounds:
                    break
                ctx.step(partial(listing, n))
        except BaseException:
            # A failed step ends the rounds while this rank holds receipts. The step
            # agreed on its failure already, so a failed close counts in the check,
            # which the phase's agreement carries.
            gone, held[:] = list(held), []
            for p, fd, path, m in gone:
                if (shut := close_fault(fd, path)) is not None:
                    holds.faults.add(f"evaluator r{rank} reap p{p}/a{m}", shut)
            raise
        finally:
            doc = {"listed_twice": len(twice), "first": twice[0] if twice else None}
            self._keep_faults(ctx, "reap", doc | holds.faults.doc())

    def _read_held(
        self,
        holds: _Holds,
        reader: str,
        fd: int,
        view: memoryview,
        path: str,
    ) -> str | Fault | None:
        """Read `reader`'s held `fd` of `path` into `view` by `_held_fault`, and
        return what it gave as `_Holds.judge` takes it, an `OSError` that it raised
        as `ESTALE` or the read's `Fault`. The bytes that the read returned before
        an error (`filled_before`) are wrong data when they differ from the start
        of the receipt, as `<reader> held <path>, which gave bytes that differ from
        the receipt before a failed read`, judged here, before the error counts or
        propagates, in a judgment whose read counts as the error's does."""
        try:
            try:
                return self._held_fault(fd, view, path)
            except BaseException as err:
                moved = filled_before(err)
                if view[:moved] != memoryview(self._receipt)[:moved]:
                    holds.ok.read(
                        "gave bytes that differ from the receipt before a failed read",
                        lambda what: f"{reader} held {path}, which {what}",
                        reads=0,
                    )
                raise
        except OSError as err:
            if err.errno == errno.ESTALE:
                return "ESTALE"
            return classify(err, "read", path)

    def _held_fault(self, fd: int, view: memoryview, path: str) -> str | None:
        """Read the held `fd` of `path` whole into `view` by `read_full`, and return
        None when it gave the receipt's bytes, and otherwise how they differ. The
        error of a read that fails propagates, for `_read_held` to judge."""
        got = read_full(fd, view)
        if view[:got] == self._receipt:
            return None
        return f"gave {got} bytes, not the {len(self._receipt)} byte receipt"

    def verify(self, ctx: VerifyContext, params: PublishParams) -> Json:
        """On an evaluator without `reap`, reread each attempt it saw whole, each
        reread judged by verify's `close_to_open` check as `_reread_judged` says.
        On a publisher, read back its own attempts by `_check_own`, which phase
        `reap` removes, so under `reap` that ran before the phase and verify
        removes what reap left instead, as `_check_reaped` says. Return what rank
        0's judge needs: this rank's observations, pointer tallies, raw docs, and
        reap counts."""
        if self._src is None:
            if not params.reap:
                self._reread_judged(ctx)
        elif params.reap:
            self._check_reaped(ctx, params)
        else:
            self._check_own(ctx, params, "verify")
        return {"reaped": self._reaped}

    def _check_own(self, ctx: VerifyContext, params: PublishParams, stage: str) -> None:
        """Read back each attempt this publisher published, comparing digests, and
        under `blob` its `CURRENT`, which must name its last attempt, each judged by
        a check of `stage`, `verify`, or under `reap` the phase before it. The
        publisher wrote, closed, and renamed each of those files itself, so one that
        is missing, short, or otherwise changed is wrong data on any mount, as
        `publisher r<rank> <stage> p<rank>/a<n>: <fault>` or `publisher r<rank>
        <stage> p<rank>: <what>`, where a missing file is one whose open raised
        ENOENT. A read that another storage error ends, a read's ENOENT included,
        and a close that fails, count as storage errors, an ESTALE as no event, as
        an evaluator's does, and a `CURRENT` read whose bytes before its error
        are not the start of its last attempt's name is wrong data beside the
        error (`_pointer_prefix`). A read that raises keeps the faults met before
        the raise, and each planned read that no read counted counts as skipped
        (`Check.planned`)."""
        rank = ctx.rank.rank
        expected = _expected("ESTALE")
        check = ctx.check(stage, expected=expected, unit="attempts")
        faults = _Faults(check, expected)
        pointer = params.payload == "blob" and self._attempts > 0
        with check.planned(self._attempts + pointer):
            self._read_own(params, rank, stage, faults, pointer)

    def _read_own(
        self,
        params: PublishParams,
        rank: int,
        stage: str,
        faults: _Faults,
        pointer: bool,
    ) -> None:
        """Read back each attempt of publisher `rank`, and with `pointer` its
        `CURRENT`, each judged by the check of `faults`, as `_check_own` says."""
        for n in range(self._attempts):
            who = f"publisher r{rank} {stage} p{rank}/a{n}"
            attempt, fault = self._read_hashed(rank, n, faults, who, who)
            errors = attempt.errors
            if errors and errors[0].key == "open ENOENT":
                # The receipt it renamed into place is gone.
                faults.defect(who)(errors[0].text)
            elif not errors and fault is None:
                faults.read(attempt.moved, _no_defect, who)
        if pointer:
            who = f"publisher r{rank} {stage} p{rank}"
            text, closed = read_whole_and_close(self._paths.pointer(rank))
            got: bytes | str | Fault = text
            if isinstance(text, Fault) and text.key == "open ENOENT":
                got = text.text
            names, last = self._pointer_names[rank], self._attempts - 1
            faults.read(
                got,
                partial(_own_pointer, who, names, last),
                who,
                prefix=partial(_pointer_prefix, self._paths, rank, last, who),
            )
            if closed is not None:
                faults.add(who, closed)

    def _check_reaped(self, ctx: VerifyContext, params: PublishParams) -> None:
        """Remove this publisher's attempts again and list its directories, in up to
        `_REAP_RETRIES` more tries 1 s apart, until a try's listings are whole and
        show nothing of its attempts left. A file that a holder kept open across
        its delete leaves after the holder's close, which an NFS client finishes in
        the background, so only the last try judges what is left: each of its
        listings is a read of verify's check, and a name it returned that reap
        should have removed is wrong data, `<path> is left after reap removed every
        attempt`, recorded as the listing returns it, so a later listing or removal
        error follows it. A listing that fails keeps the names it returned, and
        each listing or removal error of any try counts in that check, except a
        removal's ENOENT, since reap removed the attempt. A raise in the last try
        counts each of its listings not yet made as skipped (`Check.planned`)."""
        rank, paths = ctx.rank.rank, self._paths
        where = f"publisher r{rank} verify"
        check = ctx.check("verify", unit="directories")
        listing = _Faults(check, frozenset())
        gone = _expected("ENOENT")
        removal = _Faults(ctx.check("verify", expected=gone, unit="directories"), gone)
        # Under `wide` the other publishers' entries share the directories.
        mine = paths.prefix(rank)
        kept = {os.path.basename(paths.pointer(rank))} | {
            mine + f"h{m}" for m in range(params.history_attempts)
        }
        dirs = sorted({paths.dir_of(rank, j) for j in range(params.key_dirs)})
        for tries in range(_REAP_RETRIES + 1):
            if tries:
                ctx.sleep(10**9)
            last = tries == _REAP_RETRIES
            with check.planned(len(dirs) if last else 0):
                for n in range(params.attempts):
                    rmtree_counting(paths.attempt(rank, n), removal, where)
                clean = True
                for d in dirs:
                    names, fault = listed_names(d)
                    left = [
                        f"{d}/{name}"
                        for name in sorted(names)
                        if name.startswith(mine) and name not in kept
                    ]
                    if last:
                        check.read(left, _leftover)
                    if fault is not None:
                        listing.add(where, fault)
                    clean = clean and fault is None and not left
            # A try whose listings are whole and show nothing left ends the
            # tries, also after an earlier try's listing failed.
            if clean:
                break

    @staticmethod
    def judge(ctx: JudgeContext, params: PublishParams, docs: Sequence[Json]) -> None:
        """Under `reap`, record the leftovers of phase `reap` from every
        publisher's reap counts."""
        if params.reap:
            enotempty, firsts, silly = zip(*(doc["reaped"] for doc in docs))
            leftovers = Leftovers(
                fallbacks=0,
                retries=0,
                silly_renamed=sum(silly),
                enotempty=sum(enotempty),
                witness=next((f for f in firsts if f is not None), None),
            )
            ctx.record_hazards("reap", PhaseHazards(leftovers=leftovers))

    def teardown(self, ctx: RunContext, params: PublishParams) -> None:
        """Publishers remove their entries at once because no rank reads an attempt
        after the agreement that ended the run. Every rank then meets, even after a
        failed removal, so rank 0 waits for every publisher and the runner's next
        collective matches the same call on other ranks. After a rank loss, rank 0
        removes nothing more because a survivor may still be removing its own
        entries."""
        last = False
        try:
            if self._src is not None:
                with suppress(FileNotFoundError):
                    shutil.rmtree(self._src)
                    os.unlink(f"{self._src}.manifest.json")
                # Publishers on one node share the parent, and the last one out empties it.
                try:
                    os.rmdir(os.path.dirname(self._src))
                except OSError as err:
                    if err.errno not in (errno.ENOENT, errno.ENOTEMPTY):
                        raise
                self._remove_publisher_entries(ctx, params)
        finally:
            with suppress(RankLost):
                ctx.comm.barrier()
                last = ctx.rank.rank == 0
        if last:
            for name in ("attempts", "published"):
                with suppress(FileNotFoundError):
                    shutil.rmtree(ctx.workdir / name)

    def _remove_publisher_entries(self, ctx: RunContext, params: PublishParams) -> None:
        """Remove this publisher's entries by name and list no directory that other
        publishers share, so its cost does not grow with their entries."""
        rank, paths = ctx.rank.rank, self._paths
        files = [self._count_file(ctx, rank)]
        if paths.layout == "nested":
            with suppress(FileNotFoundError):
                shutil.rmtree(paths.home(rank))
        else:
            for n in range(params.attempts):
                attempt = paths.attempt(rank, n)
                for path in (attempt, f"{attempt}.staging"):
                    with suppress(FileNotFoundError):
                        shutil.rmtree(path)
            for m in range(params.history_attempts):
                with suppress(FileNotFoundError):
                    shutil.rmtree(paths.entry(rank, m, f"h{m}"))
            files.append(paths.pointer(rank))
        for path in files:
            for name in (path, f"{path}.tmp"):
                with suppress(FileNotFoundError):
                    os.unlink(name)
