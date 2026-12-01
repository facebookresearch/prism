# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The verdict of a run, from every rank's findings: `Finding` names what one count
of a rank's store counts and `Kept` holds the count, `Held` is rank 0's copy of
every rank's store, which `merge` keeps from the `StoreDoc` each rank sends, `fold`
turns the held findings and the judges' `Tally`s of one pass into one check per
property, and `outcome` picks the record's error from every rank's `Failure` and
the held findings by one rule. `printed_words` gives the words of that error that
a rank prints. Nothing here does IO or meets another rank."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from itertools import islice
from typing import Any, Literal, NamedTuple

from prism_bench.errors import ErrorKind
from prism_bench.record import (
    ErrorInfo,
    Pass,
    Property,
    SemanticsCheck,
    violation_counts,
)

Kind = Literal[
    "wrong",
    "violation",
    "witnessed",
    "late",
    "judged",
    "unjudged",
    "read",
    "unread",
    "skipped",
    "fault",
    "promised",
    "unpromised",
    "unsent",
    "held_open",
]
"""What a finding is. Each check, of a property or of wrong data, records its
own: `wrong` data, a `violation` of the property, a wait that ended `late`,
before any read broke the property, a read it `judged`, and the fault of a read
that it judged nothing of, or of a cut read whose bytes before it the check judged
(`Check.read`), `unjudged`, which `fold` counts in the check's
faults. The words of a stage's storage error count the reads of the stage in
findings of no property, each `Check.read` once, where within one process only
one check counts the reads of a unit in a pass and stage (`Store._read`): a
`read` that a check judged, a read that a storage fault left `unread`, and a
read that a check `skipped`, which no fault of its own counts, such as an entry
that a listing a fault cut short never showed. A `fault` is one met outside a
judged read, such as a failed close. A `witnessed` finding is a violation that a phase saw, which
`RunContext.witness` records, and that the scenario's verify may count again in
a judge's tally of the same property and pass (`fold`). A `promised` or
`unpromised` finding counts nothing. It is a mark, a scenario's own decision
that its setup found its property promised or not, which only
`RunContext.witness` records. On every rank and in every pass, a `promised`
mark makes its property promised, and an `unpromised` mark takes its
property out of `promises` unless some rank made a `Check` of that property,
which records a `judged` finding of it when it is made, so no mark takes back a
violation that a check recorded (`_promised`). A `held_open` mark, which a
`Check` made with `held_open` records when the promise table takes its property
from every rank's mounts for a file that a client holds open while a rename
replaces it (`coord.HELD_OPEN`), takes its property out of `promises` whatever
was judged. An `unsent` finding, of no property, is a forked worker that died
before it sent its findings (`Workers`), which no check and no outcome counts."""


class Finding(NamedTuple):
    """What one count of a rank's store counts: the findings of `kind` about
    property `prop`, None for wrong data, a check of no property, or a read of a
    stage, that the rank recorded in `stage` of pass `pass_`. `detail` is the
    fault key, such as `read EIO`, of `unjudged`, `unread`, and `fault`, and ""
    of the other kinds. `unit` is the unit of a read of a stage, a `read`,
    `unread`, or `skipped` finding, such as `records`, and `files`, the default
    unit of `RunContext.check`, for every other finding. `name` identifies the
    check for `judged`, `wrong`, `violation`, and `late` findings, and is empty
    for other kinds."""

    pass_: Pass | None
    stage: str
    kind: Kind
    prop: Property | None
    detail: str
    unit: str = "files"
    name: str = ""


class Kept(NamedTuple):
    """How many findings of one `Finding` a rank recorded, `n`, and the words of the
    first, such as `<path> differs from its seeded payload (blake2b)`."""

    n: int
    first: str


Held = dict[tuple[int, int, Finding], Kept]
"""Every rank's findings as rank 0 holds them, each under the job rank it belongs
to, the job rank that holds it, and its `Finding`. A finding belongs to the rank
that recorded it, which holds it, or to the rank that a `verify_mismatch` caught
on its holder names, so each holder's findings keep its own words and counts. For
each rank and holder, `Held` lists the findings in the order the holder first
recorded them, whatever order its docs arrived in."""

StoreDoc = list[list[Any]]
"""One rank's store as it crosses the hub: one `[rank, pass_, stage, kind, prop,
detail, unit, name, n, first]` per finding, where `rank` is None for a finding of the
sending rank and the job rank that a `verify_mismatch` caught there names
otherwise. The sending rank's findings come first, then each named rank's, each
in the order first recorded, so for each rank a later doc of the same store
lists that rank's findings in an earlier doc first, in the same order."""

Failure = ErrorInfo
"""One rank's raised failure in a step, as the record's `error` block: its kind,
its words, the rank it names, and the filesystem feature whose absence refused the
job, if any."""


class Tally(NamedTuple):
    """What a pure checker found for one property, before `promised` is known.
    `timed_out` counts the events whose wait passed the scenario's timeout before
    anything contradicted the property, which `violations` leaves out, and
    `faults` the storage errors by syscall and errno that the check judged as no
    event. `calls` and `misses` count the calls of its reads by syscall and those
    that found no file, as `SemanticsCheck` says. A tally crosses the hub as
    JSON, so each map is a plain dict that no caller mutates."""

    property: Property
    checked: int
    violations: int
    example: str | None
    timed_out: int = 0
    faults: Mapping[str, int] = {}
    calls: Mapping[str, int] = {}
    misses: Mapping[str, int] = {}


class TeardownTally(Tally):
    """A `Tally` that a store kept while the runner was in its teardown step, of
    `release` and `teardown` (`Store._tally`), whose timeouts `outcome` orders
    as that stage's (`_checks`)."""

    __slots__ = ()


Tallied = tuple[Pass | None, int | None, Tally]
"""One tally that rank 0's `judge` kept: its pass, the job rank it names, None for
no single rank, and the tally."""

EVIDENCE: Mapping[Property, frozenset[str]] = {}
"""The fault keys, such as `open ENOENT`, that count as a violation of each
property when a check's read or close meets them, which `RunContext.check` takes
when a check names no `evidence` of its own. A property without an entry counts
every fault as no judgment, so unread data never invents a violation."""

ALSO_FAILED = 3
"""How many other failures `outcome` names in its message before it counts the
rest."""

_NAMED_FAILURE = re.compile(
    r"; (?:rank \d+ )?also failed, ("
    + "|".join(re.escape(kind.value) for kind in ErrorKind)
    + "): "
)
_UNNAMED_FAILURE_COUNT = re.compile(r"; (\d+) more failed otherwise(?=; |\Z)")

_STEPS = frozenset({"setup", "verify", "judge", "after_verify", "teardown", ""})
"""The stages of a store that name a step of the runner, so every other stage is
the name of a phase."""

MARKS = frozenset({"promised", "unpromised", "held_open"})
"""The kinds of a finding that says whether its property is promised and counts
nothing."""

_LAST = 1 << 62
"""The place among a rank's findings of a finding that no holder recorded, after
every recorded one."""


def merge(held: Held, rank: int, doc: StoreDoc) -> None:
    """Keep each finding of `doc`, what job rank `rank`'s store sent, in `held`
    under the rank it names, else `rank`, with `rank` as its holder, at the larger
    of the count held and the count sent. A store keeps the first words of each
    finding and its counts only grow, so each doc a rank sends repeats the words
    of the docs before it at counts no smaller, and the larger count is the later
    one. Merging a doc twice, or the docs of any ranks in any order, so holds the
    same. Raises nothing."""
    for named, *found, n, first in doc:
        finding = Finding(*found)
        key = (rank if named is None else named, rank, finding)
        kept = held.get(key, None)
        held[key] = Kept(n if kept is None else max(kept.n, n), first)


class _Entry(NamedTuple):
    """One held finding with its place: the rank it belongs to, its holder, and
    its index among that holder's findings of that rank in the order recorded."""

    rank: int
    holder: int
    at: int
    finding: Finding
    kept: Kept


def _entries(held: Held) -> list[_Entry]:
    """Return every finding of `held` with its place, by rank, holder, and the
    order its holder recorded it, whatever order `merge` saw the docs in."""
    places: dict[tuple[int, int], int] = {}
    out: list[_Entry] = []
    for (rank, holder, finding), kept in held.items():
        at = places.get((rank, holder), 0)
        places[rank, holder] = at + 1
        out.append(_Entry(rank, holder, at, finding, kept))
    return sorted(out, key=lambda e: (e.rank, e.holder, e.at))


def _promised(entries: Sequence[_Entry], promises: frozenset[Property]) -> set[str]:
    """Return each property that a `promised` mark names, and each of `promises`
    that no `unpromised` mark names or that a `judged` finding names, which every
    `Check` of the property records when it is made, but none that a `held_open`
    mark names."""
    named: dict[Kind, set[str]] = {
        "promised": set(),
        "unpromised": set(),
        "held_open": set(),
        "judged": set(),
    }
    for e in entries:
        if e.finding.kind in named and e.finding.prop is not None:
            named[e.finding.kind].add(e.finding.prop)
    taken = named["unpromised"] - named["judged"]
    return {*named["promised"], *(promises - taken)} - named["held_open"]


def _checks(
    tallies: Sequence[Tallied],
    entries: Sequence[_Entry],
    promised: set[str],
    pass_: Pass | None,
) -> Iterator[
    tuple[SemanticsCheck, _Entry | None, int | None, _Entry | None, int, bool]
]:
    """Yield each check of `fold` for pass `pass_` with the first finding of a
    violation of its property, the lowest job rank of a tally that counted a
    violation of it, 0 for a tally that names none, its first late finding, the
    rank that `outcome` names for it when it only timed out, and whether every
    timeout of it, a late finding or a tally's, is of the `teardown` stage. When
    one is not, the first late finding is the first of another stage, and the
    timeouts of other stages give the example of its timeouts before those of
    the teardown stage, so the teardown stage names neither its rank nor its
    words while another stage's timeout has words. The rank named for its
    timeouts is that of the first late finding, else the lowest rank of a tally
    that timed out, 0 for a tally that names none, and its words give the
    example of its timeouts first: the late finding's, else the first such
    tally's of that rank."""
    props: dict[Property, None] = {}
    for p, _, t in tallies:
        if p == pass_:
            props[t.property] = None
    for e in entries:
        f = e.finding
        if f.pass_ == pass_ and f.prop is not None and f.kind not in MARKS:
            props[f.prop] = None
    for prop in props:
        mine = [(r, t) for p, r, t in tallies if p == pass_ and t.property == prop]
        found = [
            e for e in entries if e.finding.pass_ == pass_ and e.finding.prop == prop
        ]
        total: dict[Kind, int] = {}
        unjudged: dict[str, int] = {}
        for e in found:
            total[e.finding.kind] = total.get(e.finding.kind, 0) + e.kept.n
            if e.finding.kind == "unjudged":
                key = e.finding.detail
                unjudged[key] = unjudged.get(key, 0) + e.kept.n
        witnessed, broken = total.get("witnessed", 0), total.get("violation", 0)
        late_n = total.get("late", 0)
        violations = (sum(t.violations for _, t in mine) or witnessed) + broken
        timed_out = sum(t.timed_out for _, t in mine) + late_n
        checked = max(sum(t.checked for _, t in mine), witnessed)
        checked += max(total.get("judged", 0), broken + late_n)
        faults: dict[str, int] = {}
        calls: dict[str, int] = {}
        misses: dict[str, int] = {}
        for _, t in mine:
            for into, counts in (
                (faults, t.faults),
                (calls, t.calls),
                (misses, t.misses),
            ):
                for k, n in counts.items():
                    into[k] = into.get(k, 0) + n
        for k, n in unjudged.items():
            faults[k] = faults.get(k, 0) + n
        broke = next(
            (e for e in found if e.finding.kind in ("violation", "witnessed")), None
        )
        lates = [e for e in found if e.finding.kind == "late"]
        torn = all(e.finding.stage == "teardown" for e in lates) and not any(
            t.timed_out and not isinstance(t, TeardownTally) for _, t in mine
        )
        late = next((e for e in lates if torn or e.finding.stage != "teardown"), None)
        early = [
            (r or 0, t) for r, t in mine if torn or not isinstance(t, TeardownTally)
        ]
        tallied = min((r or 0 for r, t in mine if t.violations > 0), default=None)
        waited = min((r for r, t in early if t.timed_out), default=0)
        # The words of the rank that `outcome` names come first: the recorded
        # violation's when its rank is below every tallied one, else those of
        # the first tally of the lowest rank that counted a violation.
        examples: list[str | None] = []
        if broke is not None and (tallied is None or broke.rank < tallied):
            examples.append(broke.kept.first)
        examples += [
            t.example
            for r, t in mine
            if t.violations > 0 and t.example and (r or 0) == tallied
        ]
        examples += [t.example for _, t in mine if t.violations > 0 and t.example]
        examples += [] if broke is None else [broke.kept.first]
        examples += [] if late is None else [late.kept.first]
        examples += [
            t.example for r, t in early if t.timed_out and t.example and r == waited
        ]
        examples += [t.example for _, t in early if t.example]
        examples += [t.example for _, t in mine if t.example]
        examples += [e.kept.first for e in lates]
        check = SemanticsCheck(
            property=prop,
            promised=prop in promised,
            checked=checked,
            violations=violations,
            example=examples[0] if examples else None,
            timed_out=timed_out,
            faults=dict(sorted(faults.items())),
            calls=dict(sorted(calls.items())),
            misses=dict(sorted(misses.items())),
        )
        yield check, broke, tallied, late, waited if late is None else late.rank, torn


def fold(
    tallies: Sequence[Tallied],
    held: Held,
    promises: frozenset[Property],
    pass_: Pass | None,
) -> list[SemanticsCheck]:
    """Return one check per property that the findings or the tallies of pass
    `pass_` name, the tallies' properties first, in the order tallied, then the
    others in the order of their first finding, by rank and holder. Each is
    promised when a `promised` mark names its property, or `promises` holds it
    and no `unpromised` mark names it or some rank made a `Check` of it, and no
    `held_open` mark names it (`_promised`). Each event has one producer, a judge that tallied it or a
    check that recorded it, so the counts of producers add: its violations, its
    timeouts, its checked events, and its faults per key are the sums of the
    judges' counts and every rank's `violation`, `late`, `judged`, and
    `unjudged` findings, where the findings count as checked events the
    larger of the `judged` findings and the `violation` and `late` findings,
    each summed over every rank, since each of those judged an event. A judge's
    own counts stay as it tallied them. Two counts of one producer never add:
    `merge` keeps each rank's own count of a finding at the largest it sent, so
    a store sent at several agreements counts once, and every rank's
    `witnessed` findings, which a judge of the scenario's verify may count
    again, count in the violations only when no judge counted a violation, and
    in the checked events as the larger of them and the judges' count. Its
    calls and misses are the judges'. Its example is the words of the rank that
    `outcome` names for its violations, the lowest rank's first recorded
    violation when its rank is below that of every judge's tally of a
    violation, a tally that names no rank counting as rank 0's, and else the
    first such tally of the lowest rank, then the judges' first violation, the
    first rank's, and the first timeout's words, a late wait's before a
    judge's and the first tally of the lowest rank that timed out before any
    other judge's, of a stage other than `teardown` when the check timed out
    there too."""
    entries = _entries(held)
    promised = _promised(entries, promises)
    return [c for c, *_ in _checks(tallies, entries, promised, pass_)]


class _Item(NamedTuple):
    """One thing that can lead an outcome or follow it as a note: its `error`, the
    job rank it is ordered by, its class, `wrong` data first, then a `failure`,
    then a `skip`, then the storage faults and the timed-out checks of the
    `teardown` stage, and its place
    among that rank's items: `sub`, a raised failure before the rank's faults,
    its faults before a timeout, and a timeout before a skip, then the holder and
    the index of the finding it came from, `_LAST` for none, with that finding's
    pass and stage in `where`."""

    error: Failure
    rank: int
    tier: Literal["wrong", "failure", "skip", "teardown"]
    sub: int
    holder: int
    at: int
    where: tuple[Pass | None, str] | None


def _note(error: Failure) -> str:
    """Return `error` as a note: `rank R also failed, <kind>: <words>`, or `also
    failed, <kind>: <words>` when it names no rank."""
    who = "" if error.rank is None else f"rank {error.rank} "
    return f"{who}also failed, {error.kind.value}: {error.message}"


def _faults(group: list[_Entry], reads: list[_Entry]) -> str:
    """Return the words of `group`, the unexpected storage faults of one rank's
    stage, its `unread` and `fault` findings, as `<stage> faults: open EIO 1, read
    EIO 1, first <where>: <words>; 5 of 7 files checked`. `reads` are the stage's
    `read` and `skipped` findings. For each unit, in the order first counted, or
    `files` when nothing counted, the tail gives the reads of that unit that the
    stage's checks judged, of those, the reads that a fault left unread, and the
    reads that a check skipped, as `Store._read` counted them."""
    counts: dict[str, int] = {}
    for e in group:
        counts[e.finding.detail] = counts.get(e.finding.detail, 0) + e.kept.n
    judged: dict[str, int] = {}
    total: dict[str, int] = {}
    for e in [*reads, *(e for e in group if e.finding.kind == "unread")]:
        unit = e.finding.unit
        if e.finding.kind == "read":
            judged[unit] = judged.get(unit, 0) + e.kept.n
        total[unit] = total.get(unit, 0) + e.kept.n
    units = list(total) or ["files"]
    of = [f"{judged.get(u, 0)} of {total.get(u, 0)} {u}" for u in units]
    listed = ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))
    stage, first = group[0].finding.stage, group[0].kept.first
    return f"{stage} faults: {listed}, first {first}; {', '.join(of)} checked"


def _found_items(entries: Sequence[_Entry]) -> list[_Item]:
    """Return an item of wrong data for each `wrong` finding of `entries`."""
    return [
        _Item(
            Failure(kind=ErrorKind.VERIFY_MISMATCH, message=e.kept.first, rank=e.rank),
            e.rank,
            "wrong",
            0,
            e.holder,
            e.at,
            (e.finding.pass_, e.finding.stage),
        )
        for e in entries
        if e.finding.kind == "wrong"
    ]


def _check_items(
    tallies: Sequence[Tallied], entries: Sequence[_Entry], promised: set[str]
) -> list[_Item]:
    """Return an item for each promised check of every pass that `fold` would
    record with violations, as wrong data of the lowest rank that counted one, or
    else whose events only timed out, as a failure of the rank of its first late
    finding, else of the lowest rank of a judge's tally that timed out
    (`_checks`), of the `teardown` stage when every timeout of it, a late finding
    or a judge's tally, is of that stage."""
    passes = dict.fromkeys(
        [*(e.finding.pass_ for e in entries), *(p for p, _, _ in tallies)]
    )
    items: list[_Item] = []
    for pass_ in passes:
        checks = _checks(tallies, entries, promised, pass_)
        for check, broke, tallied, late, timed, torn in checks:
            if not check.promised:
                continue
            if check.violations:
                text = f"{check.property} violated{violation_counts(check)}, first "
                error = Failure(
                    kind=ErrorKind.VERIFY_MISMATCH,
                    message=f"{text}{check.example}",
                    rank=0 if tallied is None else tallied,
                )
                if broke is not None and (tallied is None or broke.rank <= tallied):
                    where = (broke.finding.pass_, broke.finding.stage)
                    error = error.model_copy(update={"rank": broke.rank})
                    items.append(
                        _Item(
                            error, broke.rank, "wrong", 0, broke.holder, broke.at, where
                        )
                    )
                else:
                    items.append(
                        _Item(error, error.rank or 0, "wrong", 0, _LAST, _LAST, None)
                    )
            elif check.timed_out:
                text = f"{check.property} inconclusive, {check.timed_out} of "
                error = Failure(
                    kind=ErrorKind.SCENARIO_ERROR,
                    message=f"{text}{check.checked} timed out, first {check.example}",
                    rank=timed,
                )
                holder, at = (_LAST, _LAST) if late is None else (late.holder, late.at)
                tier: Literal["failure", "teardown"] = "teardown" if torn else "failure"
                items.append(_Item(error, timed, tier, 2, holder, at, None))
    return items


def _fault_items(entries: Sequence[_Entry]) -> list[_Item]:
    """Return an item for the unexpected storage faults of each rank's stage, the
    `unread` and `fault` findings of one rank, holder, pass, and stage, of every
    check there, worded by `_faults`: an `io_error` in a phase and a
    `scenario_error` in any other stage, which the `teardown` stage orders after
    every other failure."""
    Group = tuple[int, int, Pass | None, str]
    groups: dict[Group, list[_Entry]] = {}
    reads: dict[Group, list[_Entry]] = {}
    for e in entries:
        f = e.finding
        key = (e.rank, e.holder, f.pass_, f.stage)
        if f.kind in ("unread", "fault"):
            groups.setdefault(key, []).append(e)
        elif f.kind in ("read", "skipped"):
            reads.setdefault(key, []).append(e)
    items: list[_Item] = []
    for key, group in groups.items():
        rank, holder, pass_, stage = key
        kind = ErrorKind.SCENARIO_ERROR if stage in _STEPS else ErrorKind.IO_ERROR
        words = _faults(group, reads.get(key, []))
        error = Failure(kind=kind, message=words, rank=rank)
        tier: Literal["failure", "teardown"] = "failure"
        if stage == "teardown":
            tier = "teardown"
        items.append(_Item(error, rank, tier, 1, holder, group[0].at, (pass_, stage)))
    return items


def outcome(
    failures: Mapping[int, Failure],
    held: Held,
    tallies: Sequence[Tallied],
    promises: frozenset[Property],
    loss: Failure | None = None,
    *,
    ranked: bool = True,
) -> Failure | None:
    """Return the record's error from `failures`, each rank's raised failure by job
    rank, `held`, every rank's findings, `tallies`, what rank 0's judges kept,
    `promises`, the run's `RunContext.promises`, and `loss`, the lost rank or
    collective mismatch that ended the run, or None when nothing failed.

    Wrong data leads. Of every wrong-data finding and promised check with
    violations held, the lowest rank's first leads as `verify_mismatch`, the
    first that its lowest holder recorded. A promised check with violations is
    wrong data of the lowest rank that recorded one of them or that a judge's
    tally of them names, a tally that names no rank naming rank 0, at the place
    of its first recorded violation when that is of that rank, and else after
    that rank's recorded findings. A raised `verify_mismatch` is wrong data
    too, the scenario's own account of it. When its words hold those of wrong
    data of its rank, a finding or a violation, each such takes its words, with
    the notes that joined it after the catch, and otherwise it follows its
    rank's recorded findings. Without wrong data, a collective mismatch, which
    is a runner bug with exit 70, leads. Otherwise the lowest rank's failure
    leads, where a rank's failures are, in this order, its raised failure that
    is not a skip (exit 3), the unexpected storage faults of each of its stages
    in the order first recorded, each as one `scenario_error` (`io_error` for a
    phase stage), and a promised check whose events only timed out, which is
    the rank's of its first late finding, else that of the lowest rank of a
    judge's tally that timed out, a tally that names no rank naming rank 0,
    each of a stage other than `teardown` when it timed out there too. A lower
    rank's faults so lead a higher rank's raised failure. Then the lowest
    rank's skip leads, then the loss, and only then the faults of the
    `teardown` stage, of `release` or `teardown`, and a check whose events,
    waits or tallies, only timed out there, which so never lead a run that
    failed before its teardown. A raised `rank_lost`, as `Workers` raises for a
    worker that died, is not a skip. When wrong data that a rank recorded
    leads, the faults of that rank's same pass and stage follow its words as
    `; <stage> faults: ...`, with no `also failed`, unless its words already
    hold them.
    Every other wrong data, failure, fault group, and timed-out check follows,
    the wrong data first, then the other failures and skips in rank order, then
    the faults and timed-out checks of the `teardown` stage in rank order, so
    they never take a note's place from another failure, as `rank R also
    failed, <kind>: <words>`, or as `also failed, <kind>: <words>` when it names
    no rank, at most three, then `N more failed otherwise`, unless the lead's
    words already hold its words. A collective mismatch or a lost rank that
    does not lead comes last, as `rank R also failed, rank_lost: lost rank R`,
    unless the lead's words already hold its words. The lead keeps its rank and
    its `capability`, and a raised failure that names no rank names the rank
    that raised it, unless `ranked` is False, as for the failures of a rank's
    workers by worker index (`workers._raise`).

    The lead's words are a finding's own words for wrong data, `<prop> violated
    <v> of <c>, first <example>` for a violation, with the counts and the example
    of its folded check, and for the faults of a rank's stage `<stage> faults:
    <syscall errno n, ...>, first <where>: <words>; <judged> of <total> <unit>
    checked`, such as `verify faults: open EIO 1, read EIO 1, ...`, which lists
    the faults of every check of that stage, where `judged` counts the reads
    that its checks judged and `total` adds those a fault left unread and those
    its checks skipped, as `Store._read` counted them, with one count per unit
    when its checks count in several. The function is pure: the same failures in
    any order, with the same docs merged in any order or twice, give the same
    error."""
    entries = _entries(held)
    found = _found_items(entries)
    found += _check_items(tallies, entries, _promised(entries, promises))
    faults = _fault_items(entries)
    items: list[_Item] = []
    told: set[int] = set()
    for r, raised in sorted(failures.items()):
        owner = r if raised.rank is None else raised.rank
        failure = raised.model_copy(update={"rank": owner}) if ranked else raised
        if failure.kind is ErrorKind.VERIFY_MISMATCH:
            words = failure.message
            match = [
                i
                for i, f in enumerate(found)
                if i not in told
                and f.tier == "wrong"
                and f.rank == owner
                and f.error.message in words
            ]
            if not match:
                items.append(_Item(failure, owner, "wrong", 0, _LAST, r, None))
            for i in match:
                told.add(i)
                found[i] = found[i]._replace(
                    error=found[i].error.model_copy(update={"message": words})
                )
        elif failure.kind.exit_code == 3:
            items.append(_Item(failure, r, "skip", 3, _LAST, r, None))
        else:
            items.append(_Item(failure, r, "failure", 0, _LAST, r, None))
    items += found + faults
    wrong = sorted(
        (i for i in items if i.tier == "wrong"), key=lambda i: (i.rank, i.holder, i.at)
    )
    rest = sorted(
        (i for i in items if i.tier != "wrong"),
        key=lambda i: (i.rank, i.sub, i.holder, i.at),
    )
    bug = loss if loss is not None and loss.kind is ErrorKind.INTERNAL else None
    joined: list[_Item] = []
    if wrong:
        lead: Failure | None = wrong[0].error
        if (where := wrong[0].where) is not None:
            joined = [
                f
                for f in faults
                if (f.rank, f.where) == (wrong[0].rank, where)
                and f.error.message not in wrong[0].error.message
            ]
    elif bug is not None:
        lead = bug
    else:
        lead = next(
            (i.error for tier in ("failure", "skip") for i in rest if i.tier == tier),
            loss,
        )
        lead = lead or next((i.error for i in rest if i.tier == "teardown"), None)
    if lead is None:
        return None
    words = "; ".join([lead.message, *(i.error.message for i in joined)])
    torn = [i for i in rest if i.tier == "teardown"]
    notes: list[str] = []
    for item in [*wrong, *(i for i in rest if i.tier != "teardown"), *torn]:
        if item.error is lead or item in joined or item.error.message in words:
            continue
        if (note := _note(item.error)) not in notes:
            notes.append(note)
    if len(notes) > ALSO_FAILED:
        notes[ALSO_FAILED:] = [f"{len(notes) - ALSO_FAILED} more failed otherwise"]
    if (
        loss is not None
        and loss is not lead
        and loss.message not in words
        and _note(loss) not in "; ".join(notes)
    ):
        notes.append(_note(loss))
    return lead.model_copy(update={"message": "; ".join([words, *notes])})


def printed_words(error: Failure) -> str:
    """Return the words a rank prints for its run's error. They name the first
    `ALSO_FAILED` other failures and count the rest by kind, so no rank's line
    names every rank of a job in which every rank fails. The record keeps
    `error.message` as it is."""
    message = error.message
    cut = next(islice(_NAMED_FAILURE.finditer(message), ALSO_FAILED, None), None)
    if cut is None:
        return message

    start = cut.start()
    counts = Counter(note[1] for note in _NAMED_FAILURE.finditer(message, start))
    otherwise = sum(
        int(count[1]) for count in _UNNAMED_FAILURE_COUNT.finditer(message, start)
    )
    total = counts.total() + otherwise
    if len(counts) == 1 and not otherwise:
        kinds = next(iter(counts))
    else:
        parts = [f"{n:,} {kind}" for kind, n in counts.items()]
        if otherwise:
            parts.append(f"{otherwise:,} otherwise")
        kinds = ", ".join(parts)
    return f"{message[:start]}; and {total:,} more failed ({kinds})"
