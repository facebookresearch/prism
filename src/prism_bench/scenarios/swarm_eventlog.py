# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.eventlog`, single-writer streams of records sealed into segments and
announced by manifest lines, which consumers on other ranks read, judged with the
`coord` promise table."""

from __future__ import annotations

import itertools
import os
import random
import re
from array import array
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from math import exp
from statistics import NormalDist
from typing import Annotated, Any, ClassVar, Literal, NamedTuple

from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from prism_bench.errors import (
    ErrorKind,
    PrismError,
    ScenarioError,
    UsageError,
    call_each,
)
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import PhaseHazards, SegmentOutcome, WorkloadInfo
from prism_bench.runner import error_info
from prism_bench.scenarios.agent_profiles import record_profiles, resolve, size_at
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Floor,
    Json,
    JudgeContext,
    ParamsBase,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    VerifyContext,
    memory_share,
    op_range,
)
from prism_bench.scenarios.coord import (
    STALE_RANKS,
    Pairing,
    check_shared_mounts,
    check_world,
    nodes_error,
    remove_shared,
    roles_error,
)
from prism_bench.scenarios.swarm import assign_attempts, evaluator_ranks, stonewall_ns
from prism_bench.scenarios.swarm_publish import judge_held
from prism_bench.scenarios.think import MAX_THINK_SCALE, think_profiles
from prism_bench.scenarios.workers import Workers, phase_doc, rank_phase
from prism_bench.stats import SCHEME_BITS, bucket_of, censored_quantiles
from prism_bench.storage.buffers import seeded_bytes
from prism_bench.storage.cache import CachePolicy, IoMode
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    classify,
    close_after,
    close_fault,
    close_named,
    listed_names,
    missing,
    open_fd,
    pread_at,
    read_and_close,
    read_before,
    read_fd_and_close,
    read_into_and_close,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import IoError, closing_on_error, write_full
from prism_bench.units import MAX_WAIT_S, Millis, PositiveSeconds
from prism_bench.verdict import Failure, Tally, outcome

RECORD_MIN = 64
RECORD_MAX = 1 << 20
POOL_BYTES = 1 << 22
_HEADER = b"%06d %010d %08d "
"""A record's header: its stream, sequence number, and length in bytes."""
_HEADER_BYTES = 27
_HEADER_RE = re.compile(rb"(\d{6}) (\d{10}) (\d{8}) ")
_ALPHABET = b"abcdefghijklmnopqrstuvwxyz0123456789"
_TABLE = bytes(_ALPHABET[i % len(_ALPHABET)] for i in range(256))
_SEAL = b"S %06d %010d %010d %08d %012d\n"
SEAL_LINE_BYTES = 53
_SEAL_RE = re.compile(rb"S (\d{6}) (\d{10}) (\d{10}) (\d{8}) (\d{12})\n")
_COMPACT = b"C %06d %010d %010d %010d\n"
COMPACT_LINE_BYTES = 42
_COMPACT_RE = re.compile(rb"C (\d{6}) (\d{10}) (\d{10}) (\d{10})\n")
_DONE_RE = re.compile(rb"(\d+)\n")
_MAX_PASSES = 10**9
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL
_APPEND = os.O_WRONLY | os.O_APPEND | os.O_CREAT
_EXPECTED = frozenset(
    f"{call} ESTALE" for call in ("stat", "open", "read", "fstat", "pread")
)
"""The faults a consumer's reads may meet without a fault of the storage: ESTALE,
for a handle of a segment that its writer renamed (nfs(5)), which its checks count
as no event. An open of a segment that raises ENOENT is a dangling line, which
the consumer counts apart and tries again, and an absent `done` file is a wait,
so neither reaches a check. Any other fault, a failed close's included, fails
the run once the checks are recorded."""
_OPEN_ESTALE = frozenset({"open ESTALE"})
"""The fault a consumer's open of a seal to hold may meet without a fault of the
storage: the ESTALE of a handle that its writer renamed (nfs(5))."""


def _nothing() -> None:
    """Take a step that does nothing on this rank."""


def payload_pool(seed: int) -> bytes:
    """Return the `POOL_BYTES` printable bytes, with no newline, that every record's
    payload is cut from, drawn from `seed`."""
    pool = seeded_bytes(random.Random(f"{seed}:eventlog:pool"), POOL_BYTES)
    return pool.translate(_TABLE)


def _offset(w: int, seq: int) -> int:
    """Return where in the pool the payload of record `seq` of stream `w` starts."""
    return (w * 1_000_003 + seq) * 64 % (POOL_BYTES - RECORD_MAX)


def record_bytes(pool: bytes, w: int, seq: int, n: int) -> bytes:
    """Return record `seq` of stream `w`, `n` bytes: its header, its payload from
    `pool`, and a newline."""
    o = _offset(w, seq)
    return _HEADER % (w, seq, n) + pool[o : o + n - _HEADER_BYTES - 1] + b"\n"


def record_headers(w: int, sizes: array[int]) -> bytearray:
    """Return the headers of the records of stream `w` with lengths `sizes`, end to
    end, filled in place so that building them takes no more memory than they
    keep."""
    headers = bytearray(len(sizes) * _HEADER_BYTES)
    for seq, n in enumerate(sizes):
        at = seq * _HEADER_BYTES
        headers[at : at + _HEADER_BYTES] = _HEADER % (w, seq, n)
    return headers


def seal_line(w: int, k: int, first: int, count: int, nbytes: int) -> bytes:
    """Return the manifest line that announces seal `k` of stream `w`, a segment of
    `count` records from record `first`, `nbytes` long."""
    return _SEAL % (w, k, first, count, nbytes)


def compaction_line(w: int, g: int, k_from: int, k_to: int) -> bytes:
    """Return the manifest line that announces compacted segment `g` of stream `w`,
    which merges and retires seals `k_from` to `k_to`."""
    return _COMPACT % (w, g, k_from, k_to)


class Seal(NamedTuple):
    """What one manifest line says: seal `k` holds `records` records from record
    `first`, `nbytes` in all."""

    k: int
    first: int
    records: int
    nbytes: int


def parse_seal_line(line: bytes, w: int, records: int) -> Seal | None:
    """Return the `Seal` that `line` announces for stream `w`, or None when it is
    no whole seal line of that stream, names records past `records`, or names a
    seal number above its first record, which no writer gives, since each seal
    holds at least one record."""
    match = _SEAL_RE.fullmatch(line)
    if match is None or int(match[1]) != w:
        return None
    seal = Seal(*(int(g) for g in match.groups()[1:]))
    if seal.records == 0 or seal.first + seal.records > records or seal.k > seal.first:
        return None
    return seal


def _starts_line(part: bytes, w: int, compact: int) -> bool:
    """Return whether a whole seal line of stream `w`, or with `compact` a whole
    compaction line of it, could start with `part`, by the format of the line and
    the stream number it names."""
    models = [(_SEAL_RE, seal_line(w, 0, 0, 0, 0))]
    if compact:
        models.append((_COMPACT_RE, compaction_line(w, 0, 0, 0)))
    for pattern, model in models:
        match = pattern.fullmatch(part + model[len(part) :])
        if match is not None and int(match[1]) == w:
            return True
    return False


class Defect(NamedTuple):
    """How a read of a segment differs from its records: `kind` says whether it
    ended early, held zeros where a record belongs, or held other bytes, and
    `text` says where, in words."""

    kind: Literal["short", "zero_filled", "mismatched"]
    text: str


def judge_segment(
    data: bytes | memoryview,
    w: int,
    seal: Seal,
    pool: bytes,
    sizes: Sequence[int],
) -> Defect | None:
    """Return the first way `data`, a read of the segment that `seal` of stream
    `w` names, differs from its records, rebuilt from `pool` and `sizes`, or None
    when it holds exactly them."""
    pos = 0
    for s in range(seal.first, seal.first + seal.records):
        want = record_bytes(pool, w, s, sizes[s])
        got = data[pos : pos + len(want)]
        if got == want:
            pos += len(want)
            continue
        if len(got) < len(want) and got == want[: len(got)]:
            return Defect(
                "short",
                f"ends at byte {len(data)} in record {s}, the line names {seal.nbytes}",
            )
        if got == bytes(len(got)):
            return Defect(
                "zero_filled", f"holds zeros at byte {pos} where record {s} belongs"
            )
        header = _HEADER_RE.fullmatch(bytes(got[:_HEADER_BYTES]))
        if header is not None and int(header[1]) == w and int(header[2]) != s:
            t = int(header[2])
            if t < s:
                text = f"holds record {t} again where record {s} belongs"
            elif s == seal.first:
                text = f"record {s} is missing, the segment starts with record {t}"
            else:
                text = f"record {s} is missing, record {t} follows record {s - 1}"
            return Defect("mismatched", text)
        at = pos + next(j for j, (a, b) in enumerate(zip(got, want)) if a != b)
        return Defect("mismatched", f"record {s} differs at byte {at}")
    if len(data) > pos:
        last = seal.first + seal.records - 1
        return Defect(
            "mismatched", f"holds {len(data) - pos} bytes after record {last}"
        )
    return None


def _cut_defect(
    got: Fault | bytes | memoryview,
    w: int,
    seal: Seal,
    pool: bytes,
    sizes: Sequence[int],
) -> Defect | None:
    """Return the defect that `got` already shows, as `judge_segment` finds it,
    or None, also when it holds no bytes. `got` is the first bytes of the
    segment that `seal` names, or the `Fault` of a read of it, judged by the
    bytes the read got before it failed. A segment that only ends early is
    unread past that point, never short."""
    held = read_before(got) if isinstance(got, Fault) else got
    defect = judge_segment(held, w, seal, pool, sizes) if held else None
    return None if defect is None or defect.kind == "short" else defect


def _segment(k: int) -> str:
    return f"{k:06d}.seg"


def _open_segment(k: int) -> str:
    return f"{k:06d}.open"


def _compacted(g: int) -> str:
    return f"c{g:06d}.seg"


def _live(seals: int, compact: int) -> int:
    """Return how many segments a writer that made `seals` seals and merged every
    `compact` of them left live: the seals that no merge retired, and one merged
    segment of each merge."""
    merges = seals // compact if compact else 0
    return seals - merges * compact + merges


def _merged(g: int, seals: Sequence[Seal]) -> Seal:
    """Return what compacted segment `g` holds: the records of `seals`, end to
    end."""
    records = sum(x.records for x in seals)
    return Seal(g, seals[0].first, records, sum(x.nbytes for x in seals))


def _whole(_: object) -> None:
    """Judge a read as one that shows nothing wrong, as a read whose bytes the check
    judges elsewhere or not at all."""


def _note(check: Check, fault: Fault | None, where: str) -> None:
    """Count `fault`, which a consumer met at `where` outside the reads of segments
    that `check` judges, such as a look at a manifest: an ESTALE of `_EXPECTED`
    as no event, and any other, a failed close's included, as a storage error,
    which fails the run."""
    if fault is not None and fault.key in _EXPECTED:
        check.read(fault, _whole, where)
    else:
        check.met(fault, where)


def check_stream(
    check: Check,
    base: str,
    text: bytes | Fault,
    closed: Fault | None,
    w: int,
    appended: int,
    seals: int,
    compact: int,
    pool: bytes,
    sizes: Sequence[int],
) -> str | None:
    """Check stream `w`, whose files are named `base` and a suffix, as its writer
    left it after `appended` records in `seals` segments and merges of every
    `compact` of them, with `text` the lines of its manifest or the `Fault` of
    the manifest's read, and `closed` the `Fault` of the manifest's close or
    None, and return the first defect in words, or None. The
    manifest holds whole lines: the seal line of seal k, from 0, names the
    records from where the seal line before it ended, from record 0 for the
    first, none past `appended`, and no seal past `seals - 1`, each compaction
    line `g` merges seals `g * compact` to `g * compact + compact - 1`, `seals`
    seal lines are there, and the seal lines end at record `appended`. Then
    `done` holds the seal count, every live segment exists, no open, retired, or
    unnamed segment is left, and each live segment holds exactly its records, so
    the live segments hold records 0 to `appended - 1` once each, in order. A
    live segment is a sealed segment that no compaction line retired, or a
    compacted one.

    `check` judges the manifest, `done`, and each live segment as one read each,
    and records the first failed check, in that order, as wrong data, `stream
    w000000: <what>`, which names a line by the manifest and its number, except
    that seal lines that end before record `appended`, which the manifest alone
    shows, end no check, so the first check that fails after them is recorded
    too. A manifest or `done` whose open raises ENOENT is missing, a defect, since
    only the writer makes them and nothing removes them. Any other storage error of
    a read, an ENOENT of a read after the open included, leaves the rest of the file
    unread, and the checks that need what it would have read are skipped. A
    manifest read that fails partway judges each whole line it got by the line
    checks, and its last part as a line when no seal or compaction line of the
    stream could start with it by format and stream number, and skips the
    checks that need every line: the count of seal lines, the listing, the
    segments, and the record where the seal lines end. Each segment that the
    writer left live then counts as a read skipped. A
    listing of the stream's directory that fails partway still judges the names
    it returned, and judges no live segment it did not return as missing, and
    its fault counts as one that `check` met. A close that fails after a read
    counts the same way, and what the read returned is still checked. The
    manifest's close counts once the manifest is judged, before any other read.
    A read or listing that raises after the manifest's read counts `done` and
    each live segment not yet read as skipped (`Check.planned`)."""
    manifest = _manifest(base)
    lines: list[Seal] = []
    # Each segment a line names: its name, the line's number, and what it holds.
    named: list[tuple[str, int, Seal]] = []
    retired: dict[str, int] = {}
    end = 0
    first: str | None = None

    def found(what: str, got: object = None) -> str:
        """Judge `got`, the read that showed `what`, as wrong data, and return
        the words of the stream's first defect."""
        nonlocal first
        words = f"stream w{w:06d}: {what}"
        check.read(got, lambda _: words, "verify")
        first = first or words
        return first

    def judged_lines(body: bytes, cut: bool) -> str | None:
        """Read the lines of `body`, the manifest's bytes, into `lines`, `named`,
        and `retired`, and return the first line that breaks the rule, in words,
        or None. With `cut`, which says that a failed read cut `body` short,
        each line ends at its first newline, and a last part shorter than a whole
        line is unread when a whole line could start with it (`_starts_line`)."""
        nonlocal end
        start = n = merges = 0
        while start < len(body):
            merged = compact and body[start : start + 1] == b"C"
            width = COMPACT_LINE_BYTES if merged else SEAL_LINE_BYTES
            line = body[start : start + width]
            if cut and b"\n" in line:
                line = line[: line.index(b"\n") + 1]
            elif cut and len(line) < width and _starts_line(line, w, compact):
                break
            n += 1
            start += len(line)
            if merged:
                match = _COMPACT_RE.fullmatch(line)
                if match is None or int(match[1]) != w:
                    return f"{manifest} line {n} is not a seal or compaction line: {line[:24]!r}"
                g, k_from, k_to = (int(x) for x in match.groups()[1:])
                a, b = merges * compact, (merges + 1) * compact - 1
                if (g, k_from, k_to) != (merges, a, b) or b >= len(lines):
                    return (
                        f"{manifest} line {n} names compaction {g} of seals {k_from} "
                        f"to {k_to}, expected compaction {merges} of seals {a} to {b} "
                        f"of the {len(lines)} named before it"
                    )
                group = lines[a : a + compact]
                retired.update({_segment(x.k): n for x in group})
                named.append((_compacted(merges), n, _merged(merges, group)))
                merges += 1
                continue
            parsed = parse_seal_line(line, w, len(sizes))
            if parsed is None:
                return f"{manifest} line {n} is not a seal or compaction line: {line[:24]!r}"
            if parsed.k != len(lines):
                return f"{manifest} line {n} names seal {parsed.k}, expected seal {len(lines)}"
            span = f"records {parsed.first} to {parsed.first + parsed.records - 1}"
            if parsed.first != end:
                return f"{manifest} line {n} names {span}, expected records from {end}"
            end += parsed.records
            if end > appended:
                return (
                    f"{manifest} line {n} names {span}, past the {appended} records "
                    "appended"
                )
            if parsed.k >= seals:
                return (
                    f"{manifest} line {n} names seal {parsed.k}, past the {seals} "
                    "seals made"
                )
            lines.append(parsed)
            named.append((_segment(parsed.k), n, parsed))
        if not cut and len(lines) < seals:
            return f"{manifest} names {len(lines)} of the {seals} seals made"
        return None

    words: str | None = None
    if isinstance(text, Fault) and text.key == "open ENOENT":
        words = found(f"{manifest} is missing")
    elif isinstance(text, Fault):
        body = read_before(text)
        if (what := judged_lines(body, cut=True)) is not None:
            words = found(what, body)
            check.met(text, "verify")
        else:
            check.read(text, _whole, "verify")
            # A line it did not get could retire a segment that a line it got
            # names, so it judges no segment and counts each one the writer left
            # live as skipped.
            named = []
            check.skip(_live(seals, compact))
    elif (what := judged_lines(text, cut=False)) is not None:
        words = found(what, text)
    elif end < appended:
        # The seal lines name records 0 to `end - 1` once each, in order, so the
        # manifest names no seal of the records from `end` on, whatever the reads
        # below find.
        found(f"{manifest} names no seal of records {end} to {appended - 1}", text)
    else:
        check.read(text, _whole, "verify")
    check.met(closed, "verify")
    if words is not None:
        return words
    live = [x for x in named if x[0] not in retired]
    with check.planned(1 + len(live)):
        done, shut = read_whole_and_close(f"{base}done")
        check.met(shut, "verify")
        want = f"{seals}\n".encode()
        if isinstance(done, Fault) and done.key != "open ENOENT":
            # The bytes a failed read got before it differ only when no whole read
            # could start with them.
            if not want.startswith(before := read_before(done)):
                words = found(
                    f"{base}done holds {before!r} before {done.text}, expected {want!r}",
                    before,
                )
                check.met(done, "verify")
                return words
            check.read(done, _whole, "verify")
        elif isinstance(done, Fault):
            return found(f"{base}done holds nothing, expected {want!r}")
        elif done != want:
            return found(f"{base}done holds {done!r}, expected {want!r}", done)
        else:
            check.read(done, _whole, "verify")
        names, fault = listed_names(os.path.dirname(base))
        check.met(fault, "verify")
        if not isinstance(text, Fault):
            listed = set(names)
            for name, n, _ in live:
                if fault is None and name not in listed:
                    what = f"{base}{name}, named by {manifest} line {n}"
                    left = name.removesuffix(".seg") + ".open"
                    if left in listed:
                        left = f"{base}{left}"
                        return found(
                            f"{what}, is missing, and {left} is left in its place",
                            names,
                        )
                    return found(f"{what}, is missing", names)
            live_names = {name for name, _, _ in live}
            for name in sorted(listed):
                if name.endswith(".open"):
                    return found(f"{base}{name} is left after the final seal", names)
                if name in retired:
                    return found(
                        f"{base}{name}, retired by {manifest} line {retired[name]}, is left",
                        names,
                    )
                if name.endswith(".seg") and name not in live_names:
                    return found(
                        f"{base}{name} is named by no line of {manifest}", names
                    )
        for name, n, seal in live:
            path = f"{base}{name}"
            data, shut = read_whole_and_close(path)
            check.met(shut, "verify")
            if isinstance(data, Fault):
                if (defect := _cut_defect(data, w, seal, pool, sizes)) is not None:
                    words = found(
                        f"{path}: {defect.text} before {data.text}", read_before(data)
                    )
                    check.met(data, "verify")
                    return words
                check.read(data, _whole, "verify")
                continue
            if (defect := judge_segment(data, w, seal, pool, sizes)) is not None:
                return found(f"{path}: {defect.text}", data)
            if len(data) != seal.nbytes:
                return found(
                    f"{path} holds {len(data)} bytes, {manifest} line {n} names "
                    f"{seal.nbytes}",
                    data,
                )
            check.read(data, _whole, "verify")
    return first


def check_reads(
    reports: Sequence[Mapping[str, Any]], timeout_s: float, faults: Mapping[str, int]
) -> list[Tally]:
    """Judge the consumers' reads from every rank's report, in rank order: a
    writer rank's `writers`, each stream's `w`, `seals`, and `intact`, and a
    consumer's `streams`, each `[w, [[k, judgement], ...]]`, one pair per segment
    it read whole or whose read showed a defect before a storage error ended
    it, `timely`, each `[w, [k, ...]]`, the seals whose segment read ended
    by the consumer's deadline, and `compacted`, each `[w, [judgement, ...]]`, one per
    compacted segment it read in `verify`. `close_to_open` has `checked` the
    segment reads, late ones included, of streams whose writer read its
    manifest whole and found no defect, and a violation is a read whose
    judgement names a defect.
    `visible_within_timeout` has `checked` the seals of every consumer's streams,
    and a violation is a seal whose segment read did not end by the consumer's
    deadline, also when it read the seal's line but could never open the segment.
    Both carry `faults`, the consumers' storage errors, and there is none without
    a consumer."""
    writers = [x for r in reports for x in r.get("writers", ())]
    seals = {x["w"]: x["seals"] for x in writers}
    consumers = [
        (c, r["streams"], dict(r["timely"]), dict(r["compacted"]))
        for c, r in enumerate(reports)
        if "streams" in r
    ]
    if not consumers:
        return []
    intact = {x["w"] for x in writers if x["intact"]}
    reads = bad = late = 0
    first_bad: list[str] = []
    first_late: list[str] = []
    for c, streams, timely, compacted in consumers:
        for w, judged in streams:
            read = set(timely[w])
            unread = [k for k in range(seals[w]) if k not in read]
            late += len(unread)
            first_late += [
                f"w{w:06d} seal {k} not read by consumer r{c} within {timeout_s:g} s"
                for k in unread[:1]
            ]
            if w not in intact:
                continue
            texts = [text for _, text in judged] + compacted.get(w, [])
            reads += len(texts)
            wrong = [text for text in texts if text is not None]
            bad += len(wrong)
            first_bad += wrong[:1]
    expected = sum(seals[w] for _, streams, _, _ in consumers for w, _ in streams)
    return [
        Tally("close_to_open", reads, bad, next(iter(first_bad), None), faults=faults),
        Tally(
            "visible_within_timeout",
            expected,
            late,
            next(iter(first_late), None),
            faults=faults,
        ),
    ]


def met_by_consumers(reports: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Return the storage errors that every consumer counted in its raw doc fields
    `faults` and `compact_faults`, from every rank's report, summed by syscall
    and errno in key order, the `faults` of the checks that `check_reads`
    tallies."""
    total: Counter[str] = Counter()
    for r in reports:
        for got in ("faults", "compact_faults"):
            total.update(r.get(got, {}).get("faults", {}))
    return dict(sorted(total.items()))


def segment_outcome(
    reports: Sequence[Mapping[str, Any]],
    to_rank0: Callable[[int, int], tuple[int, int]],
    tail: bool,
) -> SegmentOutcome:
    """Return the `SegmentOutcome` of the window from every rank's report, in rank
    order: a writer rank's `writers`, each stream's `w`, `seals`, `rename_replays`,
    `defect`, and `line_ns`, its writer's clock just before it wrote each seal's
    manifest line, and a consumer's `counts`, `faults`, and `seen`, each `[w, [[k,
    r_ns], ...]]`, one pair per seal whose line it read, with `r_ns` its clock after
    the look that first read the line, or None for a look that ended after the
    window. A seal number that its writer never sealed, which only a damaged
    manifest line gives, bounds no delay and counts in no population. `to_rank0`
    maps a rank's reading onto rank 0's clock, as `RunContext.to_rank0` does. A
    seal's delay bound is the latest mapping of the look's reading minus the
    earliest mapping of the line's, and the quantiles rank the seals first read
    after the window, and those never read, after every bound. The look ended after the line's write began, so a bound
    below 0 shows that the clocks broke the assumption about their offsets that
    every mapping rests on. `unbounded` counts such seals, and with any the
    quantiles are None and name no censored rank. The counts of tail reads are
    None unless `tail`, which says consumers read open segments under
    `consume=tail`."""
    writers = [x for r in reports for x in r.get("writers", ())]
    consumers = [r for r in reports if "seen" in r]
    line_ns = {x["w"]: x["line_ns"] for x in writers}
    rank_of = {x["w"]: c for c, r in enumerate(reports) for x in r.get("writers", ())}
    counts: dict[int, int] = {}
    err = censored = unseen = unbounded = 0
    for c, r in enumerate(reports):
        for w, firsts in r.get("seen", ()):
            made = [(k, r_ns) for k, r_ns in firsts if k < len(line_ns[w])]
            unseen += len(line_ns[w]) - len(made)
            for k, r_ns in made:
                if r_ns is None:
                    censored += 1
                    continue
                a, a_hi = to_rank0(rank_of[w], line_ns[w][k])
                b_lo, b = to_rank0(c, r_ns)
                err = max(err, a_hi - a + b - b_lo)
                if b < a:
                    unbounded += 1
                    continue
                bucket = bucket_of(b - a, SCHEME_BITS)
                counts[bucket] = counts.get(bucket, 0) + 1
    seen = sum(counts.values()) + unbounded
    delays, names = censored_quantiles(counts, seen + censored + unseen, STALE_RANKS)
    if unbounded:
        delays, names = dict.fromkeys(delays), []

    def total(key: str) -> int:
        return sum(r["counts"][key] for r in consumers)

    def tails(key: str) -> int | None:
        return total(key) if tail else None

    return SegmentOutcome(
        seals=sum(r["seals"] for r in writers),
        rename_replays=sum(r["rename_replays"] for r in writers),
        writer_defects=sum(r["defect"] for r in writers),
        seen_in_window=seen,
        censored=censored,
        unseen=unseen,
        unbounded=unbounded,
        delay_p50_ns=delays["p50"],
        delay_p99_ns=delays["p99"],
        delay_max_ns=delays["max"],
        delay_censored=names,
        clock_err_max_ns=err,
        torn_tails=total("torn_tails"),
        bad_lines=total("bad_lines"),
        duplicated_lines=total("duplicated_lines"),
        dangling_lines=total("dangling_lines"),
        dangling_unresolved=total("dangling_unresolved"),
        short_reads=total("short_reads"),
        zero_filled_reads=total("zero_filled_reads"),
        mismatched_reads=total("mismatched_reads"),
        estale=sum(r["faults"]["estale"] for r in consumers),
        tail_zero_filled_reads=tails("tail_zero_filled_reads"),
        tail_mismatched_reads=tails("tail_mismatched_reads"),
    )


def _look(
    manifest: str, offset: int, poll: Literal["stat", "reopen"]
) -> tuple[bytes | Fault, Fault | None, int | None]:
    """Return the bytes of `manifest` past `offset`, read by `read_and_close`, or
    the `Fault` of the call that failed, the `Fault` of a close that failed or
    None, and the size of `manifest` that the look saw, or None when its stat
    failed under `stat`, or its open or fstat under `reopen`. `stat` reads only
    when the size `os.stat` reports grew past `offset`. `reopen` opens every time,
    reads the size by `os.fstat`, then reads any bytes past the offset."""
    if poll == "reopen":
        seen: int | None = None

        def read(fd: int) -> bytes | Fault:
            nonlocal seen
            try:
                seen = os.fstat(fd).st_size
            except OSError as err:
                return classify(err, "fstat", manifest)
            return pread_at(fd, max(0, seen - offset), offset, manifest)

        got, shut = read_and_close(manifest, read)
        return got, shut, seen
    size = stat_size(manifest)
    if isinstance(size, Fault):
        return size, None, None
    if size <= offset:
        return b"", None, size
    got, shut = read_and_close(
        manifest, lambda fd: pread_at(fd, size - offset, offset, manifest)
    )
    return got, shut, size


@dataclass
class _Stream:
    """One stream as a consumer reads it: what its file names start with, its
    manifest and the bytes of it the consumer has taken, each line that a look
    that a storage error cut short counted and that no look that none cut short
    has read since, as its offset in the manifest and `bad`, for a line that is
    no seal line, or the seal that a duplicate names, the seal lines it has
    read and not yet judged, the seals whose line it read, each with its clock
    after the look in the window that first read the line or None after the
    window, and each with its line, its judgement of each segment it read whole,
    the words of the first defect that a read of the seal at the head of its
    queue showed, or None, the seals whose read ended by the consumer's
    deadline, the seals whose segment open raised ENOENT at least once, the
    records its lines name, and the writer's seal count once its `done` file is
    read, and in `floor` the largest manifest size a look at the stream saw."""

    w: int
    base: str
    manifest: str
    sizes: array[int]
    offset: int = 0
    counted: set[tuple[int, Literal["bad"] | Seal]] = field(default_factory=set)
    queue: deque[Seal] = field(default_factory=deque)
    seen: dict[int, int | None] = field(default_factory=dict)
    lines: dict[int, Seal] = field(default_factory=dict)
    judged: dict[int, str | None] = field(default_factory=dict)
    misread: str | None = None
    timely: set[int] = field(default_factory=set)
    dangling: set[int] = field(default_factory=set)
    announced: int = 0
    seals: int | None = None
    floor: Floor = field(default_factory=Floor)

    def judgements(self) -> list[tuple[int, str | None]]:
        """Return each seal's judgement, in seal order: of each seal whose segment
        the consumer read whole, and of the seal at the head of the queue when a
        read of it showed a defect."""
        judged = list(self.judged.items())
        if self.misread is not None:
            judged.append((self.queue[0].k, self.misread))
        judged.sort()
        return judged


class EventlogParams(ParamsBase):
    """The params of `swarm.eventlog`."""

    records_per_writer: Annotated[PositiveInt, Field(le=100_000_000)] = 400_000
    """Records each writer appends, one op each, a cap when `duration_s` is set.
    Setup plans every record's length and header, 31 bytes each."""
    consumers: NonNegativeInt | None = None
    """Ranks that poll manifests and read each newly sealed segment once: under
    `cross_node` the last rank of each node in turn, from the last node, else the
    last ranks. 0 runs writers only. Null takes the fewest that give every writer
    a consumer on another node: 2 under `cross_node` on nodes of 2 or more ranks,
    else 1."""
    placement: Pairing = "cross_node"
    """`cross_node` gives a stream only to consumers on another node, since a
    same-node read proves nothing on NFS. `same_node` gives every stream to any
    consumer."""
    writer_fd: Literal["close", "held"] = "held"
    """`held` keeps each open segment's file descriptor from its creation to its
    seal and writes each record through it, as a long-running process logs.
    `close` opens the segment with `O_APPEND`, writes one record and closes it, as
    a harness that appends one event per call does."""
    flush: Literal["none", "fdatasync", "fsync"] = "none"
    """What makes records durable before the seal: nothing, `fdatasync`, or
    `fsync`, after every `flush_every` records, and after each manifest line. The
    seal always fsyncs the segment."""
    flush_every: Annotated[PositiveInt, Field(le=1_000_000)] = 1
    """Records per flush. At 1 the flush is part of each append op; above 1 each
    flush is an op of phase `sync`."""
    record_sizes: str = "lognormal"
    """Where record lengths come from: `lognormal`, with `record_median` and
    `record_sigma`, or a record profile of the steps of public agent trajectories,
    such as `swe-agent-steps@1`. A name without `@<version>` takes the newest
    installed version, and the record holds the version it took."""
    record_median: Annotated[ByteCount, Field(ge=RECORD_MIN, le=RECORD_MAX)] = 1024
    """Median record length in bytes, such as `1KiB`, of the lognormal that
    `record_sizes=lognormal` draws lengths from."""
    record_sigma: Annotated[float, Field(ge=0, le=3)] = 1.0
    """Standard deviation of the log of record length. 0 makes every record
    `record_median` bytes, as an independent tool's fixed block size needs."""
    records_per_s: NonNegativeFloat = 1000.0
    """Records each writer appends per second, released `records_per_call` at a
    time at fixed due times. 0 appends as fast as the storage allows, or at the
    pace of `think_profile`; another rate is at least `records_per_call /
    MAX_WAIT_S`. At the defaults the 300 s window holds 300,000
    records, fewer than `records_per_writer`, so no writer runs out before the
    stonewall."""
    records_per_call: Annotated[int, Field(ge=1, le=16)] = 1
    """Records appended back to back at each due time, as one tool call appends an
    action and an observation."""
    think_profile: str | None = None
    """A think profile of the gaps between an agent's tool calls, such as
    `public-openhands@1`, that paces each writer: each call is due one gap drawn
    from it, times `think_scale`, after the call before it. Needs
    `records_per_s=0`. A name without `@<version>` takes the newest installed
    version, and the record holds the version it took. Null paces by
    `records_per_s`."""
    think_scale: Annotated[float, Field(gt=0, le=MAX_THINK_SCALE)] = 1.0
    """A factor on every gap drawn from `think_profile`, which it needs, at most
    `MAX_THINK_SCALE`, 1000; 0.1 keeps the profile's shape at a tenth of its time."""
    segment_bytes: Annotated[ByteCount, Field(ge=4096, le=1 << 30)] = 4 << 20
    """The writer seals a segment after the append that brings it to at least this
    many bytes, such as `64MiB`, at most 1 GiB, since each consumer reads a
    segment whole into a buffer of this many bytes plus 1 MiB. A record longer
    than this makes a one-record segment."""
    seal_interval_s: PositiveSeconds | None = None
    """Seconds after a segment's first record at which its writer seals it,
    whatever its size. Null seals by `segment_bytes` alone."""
    poll: Literal["stat", "reopen"] = "stat"
    """How a consumer looks for new manifest lines: `stat` the manifest and read
    only when its size grew, which an NFS client answers from its attribute cache
    (nfs(5), `acregmin`); or `reopen` it and read from the last offset every time,
    which revalidates at open."""
    poll_interval_ms: Millis = 100.0
    """Milliseconds from the start of one consumer pass over its manifests to the
    start of the next. A ladder of 100, 1000, 3000, 30000 and 60000 straddles the
    NFS defaults `acregmin` 3 s, `acdirmin` 30 s and `acregmax` 60 s."""
    consume: Literal["sealed", "tail"] = "sealed"
    """What a consumer reads: `sealed` reads each newly sealed segment once, and
    `tail` also rereads each of its streams' open segment whole on every pass, as
    a status view that rereads a live transcript does."""
    timeout_s: PositiveSeconds = 120.0
    """Seconds a consumer keeps polling after its window ends, or after its last
    new line when `duration_s` is null, before a seal whose segment read has not
    ended counts against `visible_within_timeout`."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which each rank stops its ops in the window of phase
    `append`, the stonewall. Null appends every record and seals the last segment
    in the window."""
    seed: NonNegativeInt = 0
    """Seed of every record's length and payload."""
    compact: Annotated[NonNegativeInt, Field(le=64)] = 0
    """Sealed segments each merge of phase `compact` joins into one, while
    consumers hold the merged segments open. 0 runs no phase `compact`."""
    writers_per_rank: Annotated[int, Field(ge=1, le=64)] = 1
    """Writer processes per writer rank, each with its own stream in its own
    directory with its own manifest. Above 1 the rank forks them during setup,
    they run the rank's `append`, `sync`, and `seal` ops, and the rank runs each
    `compact` op itself."""

    @field_validator("record_sizes")
    @classmethod
    def _sizes_installed(cls, value: str) -> str:
        return resolve(record_profiles(), "record_sizes", value, ("lognormal",))

    @field_validator("think_profile")
    @classmethod
    def _think_installed(cls, value: str | None) -> str | None:
        return (
            None if value is None else resolve(think_profiles(), "think_profile", value)
        )

    @model_validator(mode="after")
    def _one_pace(self) -> EventlogParams:
        if self.think_profile is not None and self.records_per_s > 0:
            raise ValueError(
                "think_profile paces the calls, so it needs records_per_s=0"
            )
        if self.think_profile is None and self.think_scale != 1:
            raise ValueError("think_scale needs think_profile")
        if 0 < self.records_per_s < self.records_per_call / MAX_WAIT_S:
            raise ValueError(
                f"records_per_s must be 0 or at least records_per_call / {MAX_WAIT_S}, "
                "so a call is due within MAX_WAIT_S of the one before"
            )
        return self

    @model_validator(mode="after")
    def _flush_needs_a_flush(self) -> EventlogParams:
        if self.flush == "none" and self.flush_every > 1:
            raise ValueError(
                "flush_every needs flush fdatasync or fsync, since flush none never "
                "flushes"
            )
        return self

    @model_validator(mode="after")
    def _tail_needs_consumers(self) -> EventlogParams:
        if self.consume == "tail" and not self.consumes():
            raise ValueError(
                "consume=tail needs consumers 1 or more, since only consumers read"
            )
        return self

    @model_validator(mode="after")
    def _compact_rules(self) -> EventlogParams:
        if self.compact == 1:
            raise ValueError(
                "compact must be 0 or at least 2, since merging one segment changes "
                "nothing"
            )
        if self.compact * self.segment_bytes > 1 << 30:
            raise ValueError(
                "compact times segment_bytes must be at most 1 GiB, since verify reads "
                "each compacted segment whole"
            )
        return self

    def consumes(self) -> bool:
        """Return whether any rank consumes: `consumers` above 0, or null."""
        return self.consumers != 0

    def consumer_count(self, local_world_size: int) -> int:
        """Return `consumers`, or for null the count on nodes of `local_world_size`
        ranks: 2 under `cross_node` on nodes of 2 or more ranks, else 1."""
        if self.consumers is not None:
            return self.consumers
        return 2 if self.placement == "cross_node" and local_world_size > 1 else 1

    def unscaled(self) -> frozenset[str]:
        # Consumer ranks fork no writers and append nothing, so a rank's share of
        # the writers and appends does not follow the world size.
        if self.consumes():
            return frozenset({"records_per_writer", "writers_per_rank"})
        return frozenset()

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if self.consumes() and (msg := nodes_error(self.placement, nodes, "placement")):
            return msg
        # Without `nodes` a null count under `cross_node` is unknown, at least 1.
        count = self.consumer_count(1 if nodes is None else nodes[1])
        if count >= world_size:
            return (
                "swarm.eventlog needs at least one writer rank beside its consumers, "
                f"got {world_size} ranks and {count} consumers; launch at least "
                f"{count + 1} ranks or lower consumers"
            )
        if not count or nodes is None:
            return None
        readers = evaluator_ranks(world_size, nodes[1], count, self.placement)
        writers = [r for r in range(world_size) if r not in readers]
        roles = ("writer", "consumer")
        if msg := roles_error(writers, readers, nodes, self.placement, roles):
            return f"{msg}; set consumers to 2 or more, so consumers sit on 2 nodes"
        return None


def _announce(manifest: str, line: bytes, params: EventlogParams) -> None:
    """Append `line` to `manifest`, with the `flush` action."""
    fd = os.open(manifest, _APPEND, 0o644)
    with closing_on_error(fd):
        write_full(fd, memoryview(line))
        if params.flush != "none":
            getattr(os, params.flush)(fd)
    close_named(fd, manifest)


def _stream_base(ctx: VerifyContext, w: int) -> str:
    """Return what the file names of stream `w` start with: its own directory."""
    return f"{ctx.workdir}/streams/w{w:06d}/"


def _manifest(base: str) -> str:
    """Return the manifest of the stream whose file names start with `base`."""
    return f"{os.path.dirname(base)}/manifest"


def record_sizes(params: EventlogParams, w: int) -> array[int]:
    """Return the length of each record that stream `w` appends, drawn at
    probabilities from `random.Random(f"{seed}:eventlog:sizes:{w}")`, of the
    lognormal with `record_median` and `record_sigma` or of the profile that
    `record_sizes` names, rounded and clamped to `RECORD_MIN` and `RECORD_MAX`."""
    if params.record_sizes == "lognormal":
        inv_cdf = NormalDist().inv_cdf

        def size(u: float) -> float:
            return params.record_median * exp(params.record_sigma * inv_cdf(u))

    else:
        size = partial(size_at, record_profiles()[params.record_sizes].quantiles)
    rng = random.Random(f"{params.seed}:eventlog:sizes:{w}")
    sizes = array("I")
    for _ in range(params.records_per_writer):
        # The half keeps u inside (0, 1), where inv_cdf is defined.
        u = (rng.getrandbits(53) + 0.5) / 2**53
        sizes.append(min(RECORD_MAX, max(RECORD_MIN, round(size(u)))))
    return sizes


def call_offsets(params: EventlogParams, w: int) -> Iterator[int]:
    """Yield the ns from the start of the window at which each call of
    `records_per_call` records of stream `w` is due, from call 0 at 0: one call
    every `records_per_call / records_per_s` s, or with `think_profile` each call
    a gap after the one before it, a draw of the profile from
    `random.Random(f"{seed}:eventlog:think:{w}")` times `think_scale`."""
    if params.think_profile is None:
        step = params.records_per_call * 1e9 / params.records_per_s
        return (round(c * step) for c in itertools.count())
    table = think_profiles()[params.think_profile]
    rng = random.Random(f"{params.seed}:eventlog:think:{w}")
    gaps = (
        table.seconds(rng.random()) * 1e9 * params.think_scale
        for _ in itertools.count()
    )
    return (round(t) for t in itertools.accumulate(gaps, initial=0.0))


class EventlogScenario:
    """Append records to single-writer segments, seal them, and read them on other
    ranks.

    `consumers` ranks consume, and every other rank writes `writers_per_rank` streams,
    by processes forked during setup above 1. Stream w lives in `streams/w<w>`: an open
    segment `<k>.open`, its sealed segments `<k>.seg`, a `manifest` of fixed-width seal
    lines, and `done`. An `append` op is one `os.writev` of one record to the held fd,
    or under `writer_fd=close` an `os.open` with `O_APPEND`, the writev, and an
    `os.close`. A `sync` op is one `os.fdatasync` or `os.fsync` after `flush_every`
    records. A `seal` op fsyncs, closes, and renames the segment, appends its manifest
    line, and creates the next open segment with `O_EXCL`. A `poll` op is one consumer's
    `os.stat` and read, or reopen and read, of one manifest, a `query` op one whole read
    of a newly sealed segment, and a `tail` op one whole read of an open segment under
    `consume=tail`, each judged outside its span. A `compact` op merges `compact` seals
    into `c<g>.seg` with `os.sendfile`, in lockstep rounds while consumers hold the
    merged seals open. In `verify` each writer rank checks its own streams with
    `check_stream`, each consumer reads every compacted segment of its streams whose
    seal lines it read. A promised violation, a writer's defect, a held read of other
    bytes, or, where every rank's mount promises `close_to_open`, a consumer's look
    that saw a smaller manifest than an earlier look of it raises `verify_mismatch`
    (exit 4). A short append or a failed close of a
    segment, the manifest, or `done` raises `io_error` (exit 4). Any other storage error
    of a writer raises `scenario_error` (exit 4). A plan above a quarter of a rank's
    memory share raises `validation` (exit 2), and bad roles raise `context_conflict`
    (exit 2).

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.eventlog"
    version: ClassVar[int] = 5
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one record append, with its flush when `flush_every` is 1",
        phase_op_unit={
            "sync": "one flush of a writer's open segment after `flush_every` records",
            "seal": (
                "one seal of a writer's segment: fsync, close, rename to its sealed "
                "name, one manifest line, and the create of the next segment"
            ),
            "poll": "one consumer's look at one manifest",
            "query": "one consumer's whole read of one newly sealed segment",
            "tail": "one consumer's whole read of one stream's open segment",
            "compact": (
                "one merge of `compact` sealed segments into one, with its manifest "
                "line and the unlinks of the merged segments"
            ),
        },
        synchronized=False,
        param_scale={"records_per_writer": "per_rank", "writers_per_rank": "per_rank"},
    )
    Params = EventlogParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._pool = b""
        # A writer rank's planned record lengths by stream, its forked writers,
        # and what each of its writers left after the window, as `_report` says.
        self._plans: dict[int, array[int]] = {}
        self._workers: Workers | None = None
        self._states: list[dict[str, Any]] = []
        # A writer's stream: its number, what its file names start with, its
        # manifest, each record's length, the headers of every record end to end,
        # and the pool as a view, so no append formats or copies a record.
        self._w = 0
        self._base = ""
        self._manifest = ""
        self._sizes = array("I")
        self._headers = memoryview(b"")
        self._payload = memoryview(b"")
        # The held fd of the open segment, its seal number, first record, and
        # bytes, the time its first record ended, the records appended, the time
        # before each seal's manifest line, and each seal.
        self._fd: int | None = None
        self._k = 0
        self._first = 0
        self._seg_bytes = 0
        self._seg_t0: int | None = None
        self._appended = 0
        self._replays = 0
        self._line_ns = array("q")
        self._seals: list[Seal] = []
        # Each stream's merges in phase `compact`, by stream, which every rank
        # agrees on.
        self._groups: dict[int, int] = {}
        # A consumer's streams, their manifests, read buffer, and counts.
        self._streams: list[_Stream] | None = None
        self._who = ""
        self._view = memoryview(b"")
        self._faults = FaultTally()
        self._torn = 0
        self._bad = 0
        self._duplicated = 0
        self._misreads: Counter[str] = Counter()
        self._misread_first: str | None = None
        self._tail_misreads: Counter[str] = Counter()
        self._tail_missed = 0
        self._compact_faults = FaultTally()
        # The check of a consumer's reads in the window and its drain, and whether
        # every rank's mount promises `close_to_open`, which makes a read of other
        # bytes wrong data whatever the writer's own check finds.
        self._reads: Check | None = None
        self._promised = False

    def phases(self, params: EventlogParams) -> list[PhaseSpec]:
        wall = stonewall_ns(params.duration_s)
        records = params.records_per_writer

        def co(name: str) -> PhaseSpec:
            return PhaseSpec(
                name, SpanKind.MEASURED, CachePolicy.AS_IS, 0, wall, "append"
            )

        # Consumer ranks append and merge nothing, and a writer's merges follow
        # the seals its streams made, so neither phase gives every rank
        # `iterations` ops.
        phases = [
            PhaseSpec(
                "append",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                records,
                wall,
                ops_vary=params.consumes(),
            )
        ]
        if params.flush != "none" and params.flush_every > 1:
            phases.append(co("sync"))
        phases.append(co("seal"))
        if params.consumes():
            phases += [co("poll"), co("query")]
        if params.consume == "tail":
            phases.append(co("tail"))
        if params.compact:
            phases.append(
                PhaseSpec(
                    "compact", SpanKind.MEASURED, CachePolicy.AS_IS, 0, ops_vary=True
                )
            )
        return phases

    def setup(self, ctx: RunContext, params: EventlogParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        self._promised = "close_to_open" in ctx.promises
        ctx.record_data(IoMode.BUFFERED, None, params.seed)
        rank, world, lws = ctx.rank.rank, ctx.rank.world_size, ctx.rank.local_world_size
        consumers = params.consumer_count(lws)
        readers = evaluator_ranks(world, lws, consumers, params.placement)
        writers = [r for r in range(world) if r not in readers]
        self._pool = payload_pool(params.seed)
        per_rank = params.writers_per_rank
        if rank in readers:
            plan = assign_attempts(writers, per_rank, readers, lws, params.placement)
            streams = [r * per_rank + n for r, n in plan[rank]]
            # A consumer plans the 4-byte length of every record of its streams.
            self._check_memory(ctx, params, 4 * len(streams))
            self._streams = []
            for w in streams:
                base = _stream_base(ctx, w)
                sizes = record_sizes(params, w)
                self._streams.append(_Stream(w, base, _manifest(base), sizes))
            self._view = memoryview(bytearray(params.segment_bytes + RECORD_MAX))
            self._who = f"consumer r{rank}"
            return
        self._check_memory(ctx, params, per_rank * (4 + _HEADER_BYTES))
        mine = range(rank * per_rank, (rank + 1) * per_rank)
        self._plans = {w: record_sizes(params, w) for w in mine}
        self._payload = memoryview(self._pool)
        bases = [_stream_base(ctx, w) for w in mine]
        for base in bases:
            os.makedirs(os.path.dirname(base))
            manifest = _manifest(base)
            close_named(os.open(manifest, _CREATE, 0o644), manifest)
        first = _compacted(0) if params.compact else _segment(0)
        ctx.read_set("verify", [f"{bases[0]}{first}", os.path.dirname(bases[0])])
        if per_rank == 1:
            self._become(ctx, params, rank)
            return
        self._workers = Workers(
            per_rank, lambda k: f"writer {rank * per_rank + k} of rank {rank}"
        )
        self._workers.start(
            ctx,
            self.phases(params)[:1],
            lambda k: self._become(ctx, params, rank * per_rank + k),
            partial(self._forked_write, ctx, params),
            partial(self._report, ctx, params),
        )

    def _become(self, ctx: RunContext, params: EventlogParams, w: int) -> None:
        """Make this process the writer of stream `w`: plan the headers of its
        records and create its first open segment, which it holds under
        `writer_fd=held`."""
        self._w, self._sizes = w, self._plans[w]
        self._base = _stream_base(ctx, w)
        self._manifest = _manifest(self._base)
        self._headers = memoryview(record_headers(w, self._sizes))
        fd = os.open(self._open_path(), _CREATE, 0o644)
        if params.writer_fd == "held":
            self._fd = fd
        else:
            close_named(fd, self._open_path())

    def _check_memory(
        self, ctx: RunContext, params: EventlogParams, per_record: int
    ) -> None:
        """Raise `UsageError` (kind `validation`, exit 2) when `per_record` bytes for
        each of `records_per_writer` records exceed a quarter of this rank's
        memory share."""
        planned = params.records_per_writer * per_record
        limit = memory_share(ctx.rank) // 4
        if planned > limit:
            advice = "records_per_writer"
            if params.writers_per_rank > 1:
                advice += " or writers_per_rank"
            raise UsageError(
                ErrorKind.VALIDATION,
                f"records_per_writer={params.records_per_writer} plans "
                f"{planned / 1e6:.1f} MB of records on rank {ctx.rank.rank}, above "
                f"the {limit / 1e6:.1f} MB that a quarter of its memory share "
                f"allows; lower {advice}",
            )

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: EventlogParams, rec: Recorder
    ) -> None:
        if phase.name == "compact":
            self._compact(ctx, params, rec)
        elif self._streams is not None:
            self._consume(phase, ctx, params)
        elif self._workers is None:
            try:
                self._write(phase, ctx, params, rec, ctx.co_recorders)
            except Exception:
                ctx.defer_call(
                    lambda: self._keep_writers(
                        ctx, [(self._appended, len(self._seals), self._replays)]
                    )
                )
                raise
            else:
                ctx.defer_call(
                    lambda: self._keep_states(ctx, [self._report(ctx, params)])
                )
        else:
            workers = self._workers
            try:
                for frame in workers.run_phase(ctx, phase, rec):
                    for name, (doc, latencies) in frame["extra"]["co"].items():
                        part = rank_phase(doc, phase.kind, array("q", latencies))
                        ctx.co_recorders[name].merge(part)
            finally:

                def keep() -> None:
                    if (states := workers.complete_reports()) is not None:
                        self._keep_states(ctx, states)

                ctx.defer_call(keep)

    def _forked_write(
        self, ctx: RunContext, params: EventlogParams, phase: PhaseSpec, rec: Recorder
    ) -> dict[str, Any]:
        """Run the writer loop in a forked writer, which has no co-phase recorders
        of the runner's, on recorders of its own that share `rec`'s window, and
        return their phases, which the rank merges into its own."""
        co = {
            p.name: rec.co(p.name)
            for p in self.phases(params)
            if p.name in ("seal", "sync")
        }
        self._write(phase, ctx, params, rec, co)
        t1 = ctx.clock.now_ns()
        docs = {name: phase_doc(r.finish(t1)) for name, r in co.items()}
        return {"co": {name: [doc, list(lat)] for name, (doc, lat) in docs.items()}}

    def _report(self, ctx: RunContext, params: EventlogParams) -> dict[str, Any]:
        """Run `_finish` after the window and return what the writer left: its
        stream `w`, the records `appended`, its `seals`, its `rename_replays`,
        `line_ns`, its clock before each seal's manifest line, and `error`, null or
        the kind and message of the storage error `_finish` raised. A forked writer
        runs it outside the error handling of its phase, so the error travels in
        the report for the rank to raise."""
        error = None
        try:
            self._finish(ctx, params)
        except (OSError, IoError) as err:
            info = error_info(err, ctx.rank.rank)
            error = [info.kind.value, info.message]
        return {
            "w": self._w,
            "appended": self._appended,
            "seals": self._seals,
            "rename_replays": self._replays,
            "line_ns": self._line_ns.tolist(),
            "error": error,
        }

    def _keep_states(self, ctx: RunContext, states: list[dict[str, Any]]) -> None:
        """Keep `states`, the `_report` of each writer of the rank, with each seal
        as a `Seal`, for `compact` and verify, and the rank's raw doc of `append`,
        which holds each writer's `appended`, seal count, and `rename_replays` in
        `writers`, in writer order. Raises `PrismError` with what `verdict.outcome`
        gives the writers' errors by writer, each with its own kind, as `writer 1
        of rank 0: <message>`."""
        self._keep_writers(
            ctx, [(s["appended"], len(s["seals"]), s["rename_replays"]) for s in states]
        )
        failures = {
            k: Failure(
                kind=ErrorKind(s["error"][0]),
                message=f"writer {s['w']} of rank {ctx.rank.rank}: {s['error'][1]}",
                rank=None,
            )
            for k, s in enumerate(states)
            if s["error"] is not None
        }
        if (lead := outcome(failures, {}, [], frozenset(), ranked=False)) is not None:
            raise PrismError(lead.kind, lead.message)
        self._states = [{**s, "seals": [Seal(*x) for x in s["seals"]]} for s in states]

    @staticmethod
    def _keep_writers(ctx: RunContext, counts: list[tuple[int, int, int]]) -> None:
        writers = [
            {"appended": appended, "seals": seals, "rename_replays": replays}
            for appended, seals, replays in counts
        ]
        ctx.keep_raw("append", {"role": "writer", "writers": writers})

    def _write(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: EventlogParams,
        rec: Recorder,
        co: Mapping[str, Recorder],
    ) -> None:
        """Append, flush, and seal on `rec` and the `seal` and `sync` recorders of
        `co`. An append or flush that ends at the stonewall leaves the rest of its
        flush and seal to `_finish`, so no op starts after it."""
        seal, sync = co["seal"], co.get("sync")
        start = ctx.clock.now_ns()
        stop = None if phase.stonewall_ns is None else start + phase.stonewall_ns
        paced = params.records_per_s > 0 or params.think_profile is not None
        offsets = call_offsets(params, self._w) if paced else None
        interval = params.seal_interval_s
        timer = None if interval is None else round(interval * 10**9)
        last = phase.iterations - 1
        for i in op_range(phase.iterations, phase, ctx):
            if offsets is not None:
                if i % params.records_per_call == 0:
                    due = start + next(offsets)
                if not self._wait(ctx, params, due, stop, timer, seal):
                    break
                # A wait that woke late starts no op.
                if i and stop is not None and ctx.clock.now_ns() >= stop:
                    break
            size = self._sizes[i]
            with rec.op(size):
                self._append(i, params)
            self._appended = i + 1
            self._seg_bytes += size
            now = ctx.clock.now_ns()
            if self._seg_t0 is None:
                self._seg_t0 = now
            if stop is not None and now >= stop:
                break
            if sync is not None and self._appended % params.flush_every == 0:
                with sync.op(0):
                    self._flush_open(params)
                now = ctx.clock.now_ns()
                if stop is not None and now >= stop:
                    break
            final = stop is None and i == last
            due_seal = timer is not None and now - self._seg_t0 >= timer
            if final or due_seal or self._seg_bytes >= params.segment_bytes:
                with seal.op(SEAL_LINE_BYTES):
                    self._seal(ctx, params, final)

    def _wait(
        self,
        ctx: RunContext,
        params: EventlogParams,
        due: int,
        stop: int | None,
        timer: int | None,
        seal: Recorder,
    ) -> bool:
        """Sleep until `due`, sealing the open segment when its `timer` comes first,
        and return True, or sleep until `stop` and return False when it comes
        before either, or when a sleep woke at or past it, so no wait runs past
        the stonewall and no seal starts after it."""
        while (now := ctx.clock.now_ns()) < due:
            sealed_at = (
                None if timer is None or self._seg_t0 is None else self._seg_t0 + timer
            )
            wake = due if sealed_at is None else min(due, sealed_at)
            if stop is not None and wake >= stop:
                ctx.sleep(max(0, stop - now))
                return False
            ctx.sleep(max(0, wake - now))
            if stop is not None and ctx.clock.now_ns() >= stop:
                return False
            if wake == sealed_at:
                with seal.op(SEAL_LINE_BYTES):
                    self._seal(ctx, params, final=False)
        return True

    def _open_path(self) -> str:
        return f"{self._base}{_open_segment(self._k)}"

    def _append(self, i: int, params: EventlogParams) -> None:
        """Append record `i` to the open segment, and flush it when `flush_every` is
        1. Raises `IoError` (kind `io_error`, exit 4) for a short write."""
        n = self._sizes[i]
        o = _offset(self._w, i)
        at = i * _HEADER_BYTES
        parts: list[memoryview | bytes] = [
            self._headers[at : at + _HEADER_BYTES],
            self._payload[o : o + n - _HEADER_BYTES - 1],
            b"\n",
        ]
        if params.writer_fd == "held":
            assert self._fd is not None
            self._put(self._fd, parts, n, params)
            return
        fd = os.open(self._open_path(), os.O_WRONLY | os.O_APPEND)
        with closing_on_error(fd):
            self._put(fd, parts, n, params)
        close_named(fd, self._open_path())

    def _put(
        self, fd: int, parts: list[memoryview | bytes], n: int, params: EventlogParams
    ) -> None:
        if (wrote := os.writev(fd, parts)) != n:
            raise IoError(f"append of {n} bytes to {self._open_path()} wrote {wrote}")
        if params.flush_every == 1 and params.flush != "none":
            getattr(os, params.flush)(fd)

    def _flush_open(self, params: EventlogParams) -> None:
        """Flush the open segment by `flush`, through the held fd or a new one."""
        if params.writer_fd == "held":
            getattr(os, params.flush)(self._fd)
            return
        fd = os.open(self._open_path(), os.O_WRONLY)
        with closing_on_error(fd):
            getattr(os, params.flush)(fd)
        close_named(fd, self._open_path())

    def _seal(self, ctx: RunContext, params: EventlogParams, final: bool) -> None:
        """Seal the open segment and announce it with one manifest line, then
        create the next open segment unless `final`."""
        src = self._open_path()
        dst = f"{self._base}{_segment(self._k)}"
        fd, self._fd = self._fd, None
        if fd is None:
            fd = os.open(src, os.O_WRONLY)
        with closing_on_error(fd):
            os.fsync(fd)
        close_named(fd, src)
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            # A retried NFS RENAME whose first try took effect raises ENOENT (RFC
            # 1813, section 4.5).
            if not os.path.exists(dst):
                raise
            self._replays += 1
        sealed = Seal(
            self._k, self._first, self._appended - self._first, self._seg_bytes
        )
        self._line_ns.append(ctx.clock.now_ns())
        _announce(self._manifest, seal_line(self._w, *sealed), params)
        self._seals.append(sealed)
        self._k += 1
        self._first, self._seg_bytes, self._seg_t0 = self._appended, 0, None
        if not final:
            fd = os.open(self._open_path(), _CREATE, 0o644)
            if params.writer_fd == "held":
                self._fd = fd
            else:
                close_named(fd, self._open_path())

    def _finish(self, ctx: RunContext, params: EventlogParams) -> None:
        """After the window: under a stonewall seal the records the open segment
        holds, or remove it when it holds none, then write the seal count to
        `done` by a rename, so a consumer never reads part of it."""
        if self._seg_bytes:
            self._seal(ctx, params, final=True)
        elif params.duration_s is not None:
            if self._fd is not None:
                fd, self._fd = self._fd, None
                close_named(fd, self._open_path())
            os.unlink(self._open_path())
        done = f"{self._base}done"
        fd = os.open(f"{done}.tmp", _CREATE, 0o644)
        with closing_on_error(fd):
            write_full(fd, memoryview(f"{self._k}\n".encode()))
        close_named(fd, f"{done}.tmp")
        os.rename(f"{done}.tmp", done)

    def _consume(
        self, phase: PhaseSpec, ctx: RunContext, params: EventlogParams
    ) -> None:
        assert self._streams is not None
        self._reads = ctx.check(phase.name, expected=_EXPECTED, unit="segment reads")
        # Queued first, so a phase that raises keeps the raw doc.
        ctx.defer_call(partial(self._keep_consumer, ctx, params))
        poll_rec, query_rec = ctx.co_recorders["poll"], ctx.co_recorders["query"]
        tail_rec = ctx.co_recorders.get("tail")
        start = ctx.clock.now_ns()
        stop = None if phase.stonewall_ns is None else start + phase.stonewall_ns
        interval = round(params.poll_interval_ms * 10**6)
        timeout = round(params.timeout_s * 10**9)
        heard = start
        where = f"{self._who} append"

        def due() -> bool:
            # No look, read, or tail read starts at or after the stonewall, or
            # without one `timeout_s` after the last new line.
            now = ctx.clock.now_ns()
            return now < stop if stop is not None else now - heard < timeout

        # Under a stonewall the drain's timeout starts after every read of the
        # window ends.
        timely = due if stop is None else lambda: True

        for _ in op_range(_MAX_PASSES, phase, ctx):
            began = ctx.clock.now_ns()
            for s in self._streams:
                if not due():
                    break
                if new := self._poll(s, params, where, poll_rec):
                    heard = ctx.clock.now_ns()
                    # A look that ended after the stonewall leaves its seals
                    # censored.
                    if stop is None or heard < stop:
                        for k in new:
                            s.seen[k] = heard
            for s in self._streams:
                self._read_queue(ctx, s, where, query_rec, due, timely)
            if tail_rec is not None:
                for s in self._streams:
                    if not due():
                        break
                    self._tail(s, tail_rec)
            now = ctx.clock.now_ns()
            if stop is None and (
                all(
                    s.announced == params.records_per_writer and not s.queue
                    for s in self._streams
                )
                or now - heard >= timeout
            ):
                break
            wake = began + interval
            if stop is not None and max(wake, now) >= stop:
                ctx.sleep(max(0, stop - now))
                break
            ctx.sleep(max(0, wake - now))
        if stop is not None:
            ctx.defer_call(partial(self._end_consumer, ctx, params))

    def _poll(
        self,
        s: _Stream,
        params: EventlogParams,
        where: str,
        poll_rec: Recorder | None,
    ) -> list[int]:
        """Look at the manifest of `s`, in an op of `poll_rec` when given, take each
        whole seal line it gained, and return the seal of each line that was new.
        The bytes after the last whole seal line are read again at the next
        look. A look counts the first whole line that is no seal line, where it
        stops, and each whole line before it that names a seal read before, as a
        duplicate. A storage error of a look counts in the faults and by `_note`
        in the consumer's check. A look that a storage error cut short takes no
        line, so the next look reads each again, and its unread rest is no torn
        tail, but it judges every whole line it got, so it also counts the
        duplicates past a line that is no seal line. A line that it counted
        counts again only once a look that no storage error cut short has read
        it (`_count_line`). A close that fails after the read counts the same
        way as a storage error and fails the op, and the lines read are still
        taken. A look that saw a smaller manifest than an earlier look of `s`
        saw is a stale read, judged at once by `_judged`: wrong data where every
        rank's mount promises `close_to_open`, and no finding where one does not."""
        assert self._reads is not None
        if poll_rec is None:
            new, shut, size = _look(s.manifest, s.offset, params.poll)
        else:
            with poll_rec.op(0) as op:
                new, shut, size = _look(s.manifest, s.offset, params.poll)
                if isinstance(new, Fault):
                    op.fail(new.errno)
                elif shut is not None:
                    op.fail(shut.errno)
                else:
                    op.set_bytes(len(new))
        if size is not None and (low := s.floor.see(size)) is not None:
            words = (
                f"{self._who} look at {s.manifest} gave {size} bytes "
                f"after one gave {low}"
            )
            self._reads.read(size, self._judged(words), where, reads=0)
        if shut is not None:
            self._faults.add(where, shut)
        self._reads.met(shut, where)
        cut = isinstance(new, Fault)
        got = read_before(new) if isinstance(new, Fault) else new
        end = got.rfind(b"\n") + 1
        start, taken, stop = 0, 0, None
        found: dict[int, None] = {}
        while start < end:
            at = s.offset + start
            line = got[start : got.index(b"\n", start) + 1]
            start += len(line)
            seal = parse_seal_line(line, s.w, len(s.sizes))
            if seal is None:
                # A look counts the first line that is no seal line and stops
                # there, but a cut look, which takes no line, judges the rest of
                # the whole lines it got too.
                if stop is None:
                    self._count_line(s, at, "bad", cut)
                    stop = at
                if cut:
                    continue
                break
            # A cut look takes no line, so a seal it found in its own bytes is
            # one read before too.
            if seal.k in s.seen or seal.k in found:
                self._count_line(s, at, seal, cut)
            else:
                found[seal.k] = None
                if not cut:
                    s.seen[seal.k] = None
                    s.lines[seal.k] = seal
                    s.queue.append(seal)
                    s.announced = seal.first + seal.records
            if stop is None:
                taken = start
        if isinstance(new, Fault):
            self._faults.add(where, new)
            _note(self._reads, new, where)
            return []
        if stop is not None:
            # This look read the bad line it stopped at, so the next look that
            # stops there counts it again. It read no seal line there, so a
            # duplicate that a cut look counted there stays counted.
            s.counted.discard((stop, "bad"))
        if end < len(new):
            self._torn += 1
        if taken:
            s.offset += taken
            # No look reads a line before its offset again.
            s.counted = {x for x in s.counted if x[0] >= s.offset}
        return list(found)

    def _count_line(
        self, s: _Stream, at: int, what: Literal["bad"] | Seal, cut: bool
    ) -> None:
        """Count the line at offset `at` of the manifest of `s`, which a look found
        to be `what`, `bad` for a line that is no seal line or the seal that a
        duplicate names, unless a look that a storage error cut short found the
        same there and no look that none cut short has read it since, so copies
        of two seals at one offset count as two lines. With `cut`, the look is one
        that a storage error cut short, which marks the line as counted for the
        looks after it."""
        if (at, what) not in s.counted:
            if what == "bad":
                self._bad += 1
            else:
                self._duplicated += 1
        if cut:
            s.counted.add((at, what))

    def _read_queue(
        self,
        ctx: RunContext,
        s: _Stream,
        where: str,
        query_rec: Recorder | None,
        due: Callable[[], bool],
        timely: Callable[[], bool],
    ) -> None:
        """Read the segment of each seal line queued for `s`, in order, while `due`
        holds, each in an op of `query_rec` when given, and judge it, and count it
        as read by the consumer's deadline when `timely` holds after the read. A
        read that met a storage error fails its op, as a look that met one does, and
        leaves its line at the head, to read again at the next pass. A close that
        fails after a read counts in the faults and fails its op, and the read is
        still judged. The consumer's check judges each read once: by `_judged`
        its bytes, also those that a storage error cut short, though never as
        short for the unread rest, and the storage error as no event or as a
        fault of the storage as `_EXPECTED` says. The first defect that a read of
        a seal showed stays the seal's judgment, which no later read of the seal
        takes back (`_misread`)."""
        assert self._reads is not None
        while s.queue and due():
            seal = s.queue[0]
            path = f"{s.base}{_segment(seal.k)}"
            if query_rec is None:
                got, shut = read_into_and_close(path, self._view)
            else:
                with query_rec.op(0) as op:
                    got, shut = read_into_and_close(path, self._view)
                    if isinstance(got, Fault):
                        op.fail(got.errno)
                    elif shut is not None:
                        op.fail(shut.errno)
                    else:
                        op.set_bytes(got)
            if shut is not None:
                self._faults.add(where, shut)
            self._reads.met(shut, where)
            if isinstance(got, Fault):
                if cut := _cut_defect(got, s.w, seal, self._pool, s.sizes):
                    words = f"{self._who} read {path}: {cut.text} before {got.text}"
                    self._misread(s, cut, words)
                    # The judgment of the fault below counts the read.
                    before = read_before(got)
                    self._reads.read(before, self._judged(words), where, reads=0)
                if got.key == "open ENOENT":
                    s.dangling.add(seal.k)
                else:
                    self._faults.add(where, got)
                    self._reads.read(got, _whole, where)
                return
            if timely():
                s.timely.add(seal.k)
            defect = judge_segment(self._view[:got], s.w, seal, self._pool, s.sizes)
            wrong = None
            if defect is not None:
                wrong = f"{self._who} read {path}: {defect.text}"
                self._misread(s, defect, wrong)
            s.queue.popleft()
            s.judged[seal.k], s.misread = s.misread, None
            self._reads.read(got, self._judged(wrong), where)

    def _misread(self, s: _Stream, defect: Defect, words: str) -> None:
        """Keep `words`, which say how a read of the seal at the head of the queue
        of `s` showed `defect`, as the seal's judgment, counted by the defect's
        kind, unless a read of the seal showed a defect before, which stays its
        judgment."""
        if s.misread is None:
            s.misread = words
            self._misreads[defect.kind] += 1
            if self._misread_first is None:
                self._misread_first = words

    def _tail(self, s: _Stream, tail_rec: Recorder) -> None:
        """Read the open segment of `s` whole in an op of `tail_rec`, the segment
        after the last seal line read, and judge it against the records from the
        first that no line read names. A read that ends inside a record, which
        `judge_segment` calls short, overlapped an append, so only zeros or other
        bytes count, also in the bytes that a read got before a storage error.
        An open that raises ENOENT, as when the writer sealed the segment after
        this pass's look, counts apart and adds no op. A read that met another
        storage error, or whose close failed, fails its op with that errno, and a
        read whose close failed is still judged."""
        path = f"{s.base}{_open_segment(len(s.lines))}"
        with tail_rec.op(0) as op:
            got, shut = read_into_and_close(path, self._view)
            missed = isinstance(got, Fault) and got.key == "open ENOENT"
            if missed:
                op.discard()
            elif isinstance(got, Fault):
                op.fail(got.errno)
            elif shut is not None:
                op.fail(shut.errno)
            else:
                op.set_bytes(got)
        assert self._reads is not None
        where = f"{self._who} tail"
        if shut is not None:
            self._faults.add(where, shut)
        self._reads.met(shut, where)
        data = read_before(got) if isinstance(got, Fault) else self._view[:got]
        rest = Seal(len(s.lines), s.announced, len(s.sizes) - s.announced, len(data))
        if defect := _cut_defect(data, s.w, rest, self._pool, s.sizes):
            self._tail_misreads[defect.kind] += 1
        if missed:
            self._tail_missed += 1
        elif isinstance(got, Fault):
            self._faults.add(where, got)
            _note(self._reads, got, where)

    def _end_consumer(self, ctx: RunContext, params: EventlogParams) -> None:
        """After the window of a phase with a stonewall, keep polling and reading,
        untimed, until each stream's `done` file is read and every seal it counts
        is read, or `timeout_s` passed. Then keep the raw doc again, with what the
        drain read, also when one of its reads raised."""
        try:
            self._drain(ctx, params)
        finally:
            self._keep_consumer(ctx, params)

    def _keep_consumer(self, ctx: RunContext, params: EventlogParams) -> None:
        """Keep the consumer's raw doc of `append`: its streams, its counts
        (`_counts`), the `FaultTally.doc` fields of the storage errors it met,
        `misread_first`, the words of the first segment read that differed, when
        one did, and under `consume=tail` `tail_missed`."""
        assert self._streams is not None
        doc: dict[str, Any] = {
            "role": "consumer",
            "streams": [s.w for s in self._streams],
        }
        if params.consume == "tail":
            doc["tail_missed"] = self._tail_missed
        if self._misread_first is not None:
            doc["misread_first"] = self._misread_first
        ctx.keep_raw("append", doc | self._counts(params) | self._faults.doc())

    def _counts(self, params: EventlogParams) -> dict[str, int]:
        """Return the consumer's counts of manifest lines and segment reads that
        went wrong, and of tail reads under `consume=tail`, by their
        `SegmentOutcome` names."""
        assert self._streams is not None
        counts = {
            "torn_tails": self._torn,
            "bad_lines": self._bad,
            "duplicated_lines": self._duplicated,
            "dangling_lines": sum(len(s.dangling) for s in self._streams),
            "dangling_unresolved": sum(
                len(s.dangling - s.judged.keys()) for s in self._streams
            ),
            "short_reads": self._misreads["short"],
            "zero_filled_reads": self._misreads["zero_filled"],
            "mismatched_reads": self._misreads["mismatched"],
        }
        if params.consume == "tail":
            counts["tail_zero_filled_reads"] = self._tail_misreads["zero_filled"]
            counts["tail_mismatched_reads"] = self._tail_misreads["mismatched"]
        return counts

    def _drain(self, ctx: RunContext, params: EventlogParams) -> None:
        assert self._streams is not None and self._reads is not None
        deadline = ctx.clock.now_ns() + round(params.timeout_s * 10**9)
        interval = round(params.poll_interval_ms * 10**6)
        where = f"{self._who} drain"

        def due() -> bool:
            # No read of `done`, look, or segment read starts at or after the
            # deadline, and a read that ends at it is late.
            return ctx.clock.now_ns() < deadline

        while True:
            for s in self._streams:
                if not due():
                    return
                if s.seals is None:
                    done, shut = read_whole_and_close(f"{s.base}done")
                    if shut is not None:
                        self._faults.add(where, shut)
                    self._reads.met(shut, where)
                    if isinstance(done, Fault):
                        if not missing(done):
                            self._faults.add(where, done)
                            _note(self._reads, done, where)
                    # A read of another client's file can come back short or
                    # garbled, so only a whole count ends the wait for it.
                    elif count := _DONE_RE.fullmatch(done):
                        s.seals = int(count[1])
                if not due():
                    return
                self._poll(s, params, where, None)
                self._read_queue(ctx, s, where, None, due, due)
            now = ctx.clock.now_ns()
            if now >= deadline or all(
                s.seals is not None and len(s.seen) >= s.seals and not s.queue
                for s in self._streams
            ):
                return
            ctx.sleep(min(interval, deadline - now))

    def _compact(self, ctx: RunContext, params: EventlogParams, rec: Recorder) -> None:
        """Run the merges in lockstep rounds. Every rank learns each stream's
        merges in a step, so all take every step of every round and none loops by
        `op_range`. In round g a writer merges seal group g of each of its
        streams, between a step that follows each consumer's holds of the seals
        that merge retires and a step after which the consumer reads each held fd
        whole, once the writer unlinked its seal, in the first step of the next
        round, or of the end. A rank whose work raises fails that step, which
        ends the rounds on every rank, with the close of each fd it still held
        after its error by `close_after`."""
        mine = [[s["w"], len(s["seals"])] for s in self._states]
        seals = ctx.step(lambda: mine)
        self._groups = {w: k // params.compact for part in seals for w, k in part}
        rounds = max(self._groups.values())
        held: list[tuple[_Stream, Seal, str, int]] = []
        stale = ok = None
        if self._streams is not None:
            # A held read that gives ESTALE breaks `no_estale`, and an open of a
            # seal that gives it is a handle its writer renamed, no event.
            stale = ctx.check(
                "compact", "no_estale", expected=_OPEN_ESTALE, unit="held reads"
            )
            ok = ctx.check("compact", expected=_OPEN_ESTALE, unit="held reads")
        try:
            for g in range(rounds + 1):
                if stale is not None and ok is not None:
                    ctx.step(partial(self._turn_held, params, g, held, stale, ok))
                else:
                    ctx.step(_nothing)
                if g == rounds:
                    break
                ctx.step(partial(self._merge_round, ctx, params, rec, g))
        except BaseException:
            # Another rank's failure ends a step while this consumer holds seals,
            # and that step's agreement already carried this rank's failure, so
            # each close that fails counts in the held reads' check, which a later
            # agreement carries.
            left, held[:] = list(held), []
            where = f"{self._who} compact"
            for _, _, path, fd in left:
                if (shut := close_fault(fd, path)) is not None:
                    self._compact_faults.add(where, shut)
                    if stale is not None:
                        stale.met(shut, where)
            raise

    def _merge_round(
        self, ctx: RunContext, params: EventlogParams, rec: Recorder, g: int
    ) -> None:
        """Run merge g of each stream of this writer rank that has one, each in an
        op of `rec`. A consumer merges nothing."""
        if self._streams is not None:
            return
        for state in self._states:
            if g < self._groups[state["w"]]:
                with rec.op(0) as op:
                    op.set_bytes(self._merge(ctx, params, state, g))

    def _merge(
        self, ctx: RunContext, params: EventlogParams, state: dict[str, Any], g: int
    ) -> int:
        """Copy the `compact` seals of merge `g` of the stream of `state`, a writer's
        state as `_keep_states` keeps it, into compacted segment `g`, fsync and
        rename it, announce it with one manifest line, unlink the seals, and return
        the bytes the merge moved.
        Each seal is copied by `os.sendfile`, which moves its bytes through this
        client, where `os.copy_file_range` could let an NFS 4.2 server copy them
        alone (RFC 7862, COPY). The writer wrote, synced, closed, and renamed each
        seal itself, so a seal that is missing or shorter than its line names is
        wrong data on any filesystem, as verify's `check_stream` calls it, which a
        check of the phase records before the merge raises `ScenarioError` (kind
        `scenario_error`, exit 4) in the same words. Raises `IoError` (kind
        `io_error`, exit 4) for a close of a seal that fails, naming the close."""
        w = state["w"]
        seals: list[Seal] = state["seals"]
        base = _stream_base(ctx, w)
        ks = range(g * params.compact, (g + 1) * params.compact)
        tmp = f"{base}c{g:06d}.open"
        check = ctx.check("compact", unit="seals")

        def wrong(words: str) -> ScenarioError:
            check.read(words, lambda w: w)
            return ScenarioError(ErrorKind.SCENARIO_ERROR, words)

        out = os.open(tmp, _CREATE, 0o644)
        with closing_on_error(out):
            for k in ks:
                path, size, off = f"{base}{_segment(k)}", seals[k].nbytes, 0
                try:
                    src = os.open(path, os.O_RDONLY)
                except FileNotFoundError as err:
                    raise wrong(f"{path}, seal {k}, is missing") from err
                with closing_on_error(src):
                    while off < size:
                        if not (n := os.sendfile(out, src, off, size - off)):
                            raise wrong(
                                f"{path} holds {off} bytes, its seal line names {size}"
                            )
                        off += n
                close_named(src, path)
            os.fsync(out)
        close_named(out, tmp)
        os.rename(tmp, f"{base}{_compacted(g)}")
        line = compaction_line(w, g, ks[0], ks[-1])
        _announce(_manifest(base), line, params)
        for k in ks:
            # A retried NFS REMOVE whose first try took effect raises ENOENT (RFC
            # 1813, section 4.5).
            with suppress(FileNotFoundError):
                os.unlink(f"{base}{_segment(k)}")
        return sum(seals[k].nbytes for k in ks) + len(line)

    def _turn_held(
        self,
        params: EventlogParams,
        g: int,
        held: list[tuple[_Stream, Seal, str, int]],
        stale: PropertyCheck,
        ok: Check,
    ) -> None:
        """Read each fd of `held`, the seals this consumer held in round g - 1,
        whole, close it, and judge what it gave, then hold the seals that merge
        `g` retires in `held`, in a round below the rounds. An error that ends
        this closes each fd still held, by `close_after`, and empties `held`."""
        try:
            while held:
                s, seal, path, fd = held.pop(0)
                self._read_one(s, seal, path, fd, stale, ok)
            if g < max(self._groups.values()):
                self._hold(params, g, held, stale, ok)
        except BaseException as err:  # noqa: BLE001, re-raised with its closes
            left, held[:] = list(held), []
            raise close_after(err, [(fd, path) for _, _, path, fd in left])

    def _hold(
        self,
        params: EventlogParams,
        g: int,
        held: list[tuple[_Stream, Seal, str, int]],
        stale: PropertyCheck,
        ok: Check,
    ) -> None:
        """Open each seal that merge `g` of a stream retires and whose segment this
        consumer read, and add each fd to `held`. A seal whose line it read but
        whose segment it never read stays unheld, since its open could meet the
        ENOENT of a dangling line, which `visible_within_timeout` already judges.
        An open that a storage error ends counts in the faults and as one held
        read of `ok` and `stale`."""
        assert self._streams is not None
        c = params.compact
        where = f"{self._who} compact"
        for s in self._streams:
            ks = range(g * c, (g + 1) * c) if g < self._groups[s.w] else ()
            for seal in (s.lines[k] for k in ks if k in s.judged):
                path = f"{s.base}{_segment(seal.k)}"
                fd = open_fd(path)
                if isinstance(fd, Fault):
                    self._compact_faults.add(where, fd)
                    ok.read(fd, _whole, where, also=[(stale, fd, _whole)])
                else:
                    held.append((s, seal, path, fd))

    def _read_one(
        self,
        s: _Stream,
        seal: Seal,
        path: str,
        fd: int,
        stale: PropertyCheck,
        ok: Check,
    ) -> None:
        """Read the held `fd` of seal `seal` of `s` at `path` whole, close it, and
        judge what it gave by `judge_held` with `stale` and `ok`. A read or close
        that another storage error ends counts in the faults too. Bytes that a
        read got before a storage error and that already differ from the seal's
        are wrong data of `ok`, as other bytes of a whole read are, beside the
        judgment of the error."""
        where = f"{self._who} compact"
        size = seal.nbytes
        read = partial(pread_at, size=size + 1, offset=0, path=path, enough=size)
        got, shut = read_fd_and_close(fd, path, read)
        if shut is not None:
            self._compact_faults.add(where, shut)
        if isinstance(got, Fault):
            if got.errno != "ESTALE":
                self._compact_faults.add(where, got)
            if cut := _cut_defect(got, s.w, seal, self._pool, s.sizes):
                # `judge_held` below counts the read with the error's judgment.
                words = f"gave other bytes: {cut.text} before {got.text}"
                ok.read(
                    words,
                    lambda what: f"{self._who} held {path}, which {what}",
                    reads=0,
                )
            fault: str | None | Fault = "ESTALE" if got.errno == "ESTALE" else got
        elif defect := judge_segment(got, s.w, seal, self._pool, s.sizes):
            fault = f"gave other bytes: {defect.text}"
        else:
            fault = None
        stale.met(shut, where)
        judge_held(stale, ok, self._who, path, fault, where)

    def _read_compacted(
        self, check: Check, s: _Stream, compact: int
    ) -> Iterator[str | None]:
        """Read by path each compacted segment of `s` whose seal lines this consumer
        read, and yield its judgement of each, None or the defect in words, each
        judged by `check` as a read of the window is (`_read_queue`). A read that
        a storage error ended counts in `check` and in the faults, and when the
        bytes it got before the error already differ, yields that defect."""
        where = f"{self._who} verify"
        for g in self._complete(s, compact):
            ks = range(g * compact, (g + 1) * compact)
            path = f"{s.base}{_compacted(g)}"
            data, shut = read_whole_and_close(path)
            if shut is not None:
                self._compact_faults.add(where, shut)
            check.met(shut, where)
            seal = _merged(g, [s.lines[k] for k in ks])
            if isinstance(data, Fault):
                self._compact_faults.add(where, data)
                if defect := _cut_defect(data, s.w, seal, self._pool, s.sizes):
                    cut = f"{self._who} read {path}: {defect.text} before {data.text}"
                    check.read(read_before(data), self._judged(cut), where)
                    check.met(data, where)
                    yield cut
                else:
                    check.read(data, _whole, where)
                continue
            defect = judge_segment(data, s.w, seal, self._pool, s.sizes)
            words = (
                None if defect is None else f"{self._who} read {path}: {defect.text}"
            )
            check.read(data, self._judged(words), where)
            yield words

    def _complete(self, s: _Stream, compact: int) -> list[int]:
        """Return the compactions of stream `s` whose seal lines this consumer
        read, each merging `compact` seals."""
        return [
            g
            for g in range(self._groups[s.w])
            if all(k in s.lines for k in range(g * compact, (g + 1) * compact))
        ]

    def _judged(self, wrong: str | None) -> Callable[[object], str | None]:
        """Return the judge of a consumer's read whose bytes show `wrong`, None for
        none: wrong data where every rank's mount promises `close_to_open`, and
        else no defect of the read's own, since only the writer's check tells a
        broken `close_to_open` from a loss of the writer's client."""
        return lambda _: wrong if self._promised else None

    def verify(self, ctx: VerifyContext, params: EventlogParams) -> Json:
        """On a writer rank, check each of its streams with `check_stream`, also
        after an earlier stream's check raised, as `errors.call_each` says, each
        read judged by one check of verify, and return each stream's `w`,
        `seals`, `defect`, `intact`, `line_ns`, and `rename_replays`. On a
        consumer, read every compacted segment of its streams whose seal lines
        it read, each judged by a check of verify as `_read_compacted` says, and
        return what rank 0's judge needs of its reads, the window's and these,
        its counts, and its faults. The window's reads hold the judgment of each
        segment it read whole and the first defect of each seal still queued. A
        read that raises and every read that verify planned after it count as
        skipped (`Check.planned`)."""
        if self._streams is None:
            check = ctx.check("verify", unit="files")
            writers: list[dict[str, Any]] = []
            call_each(
                partial(self._check_own, ctx, check, params, state, writers)
                for state in self._states
            )
            return {"writers": writers}
        check = ctx.check("verify", expected=_EXPECTED, unit="segment reads")
        merged = self._streams if params.compact else []
        reads = sum(len(self._complete(s, params.compact)) for s in merged)
        with check.planned(reads):
            compacted = [
                [s.w, list(self._read_compacted(check, s, params.compact))]
                for s in merged
            ]
        return {
            "streams": [[s.w, s.judgements()] for s in self._streams],
            "timely": [[s.w, sorted(s.timely)] for s in self._streams],
            "compacted": compacted,
            "seen": [[s.w, sorted(s.seen.items())] for s in self._streams],
            "counts": self._counts(params),
            "faults": self._faults.doc(),
            "compact_faults": self._compact_faults.doc(),
        }

    def _check_own(
        self,
        ctx: VerifyContext,
        check: Check,
        params: EventlogParams,
        state: dict[str, Any],
        writers: list[dict[str, Any]],
    ) -> None:
        """Check the stream of `state`, one of this writer rank's, with
        `check_stream` and `check`, and add its `w`, `seals`, `defect`,
        `intact`, `line_ns`, and `rename_replays` to `writers`. A read of the
        manifest that raises counts as skipped with `done` and each segment
        that the writer left live (`Check.planned`)."""
        w, seals = state["w"], len(state["seals"])
        base = _stream_base(ctx, w)
        with check.planned(2 + _live(seals, params.compact)):
            text, shut = read_whole_and_close(_manifest(base))
            defect = check_stream(
                check,
                base,
                text,
                shut,
                w,
                state["appended"],
                seals,
                params.compact,
                self._pool,
                self._plans[w],
            )
        writers.append(
            {
                "w": w,
                "seals": seals,
                "defect": defect is not None,
                "intact": defect is None and not isinstance(text, Fault),
                "line_ns": state["line_ns"],
                "rename_replays": state["rename_replays"],
            }
        )

    @staticmethod
    def judge(ctx: JudgeContext, params: EventlogParams, docs: Sequence[Json]) -> None:
        """Keep the `close_to_open` and `visible_within_timeout` tallies of
        `check_reads` from every rank's doc, with the consumers' storage errors,
        and record the `segments` hazards of `append`."""
        for tally in check_reads(docs, params.timeout_s, met_by_consumers(docs)):
            ctx.tally(tally)
        outcome = segment_outcome(docs, ctx.to_rank0, params.consume == "tail")
        ctx.record_hazards("append", PhaseHazards(segments=outcome))

    def release(self, ctx: RunContext, params: EventlogParams) -> None:
        stop = [] if self._workers is None else [partial(self._workers.stop, ctx)]
        call_each([*stop, self._close_held_fd])

    def _close_held_fd(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            close_named(fd, self._open_path())

    def teardown(self, ctx: RunContext, params: EventlogParams) -> None:
        remove_shared(ctx, "streams")
