# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The verdict of a run: rank 0's copy of every rank's findings (`verdict.merge`),
kept from the docs the ranks send across the hub, the checks folded from it
(`verdict.fold`), and the one rule that picks the record's error
(`verdict.outcome`), by known answers and by properties over random stores."""

import functools
import itertools
import json
import math
import random
from collections.abc import Hashable, Sequence
from typing import Any

import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from prism_bench import errors
from prism_bench.errors import ErrorKind, PrismError
from prism_bench.record import ErrorInfo, Pass, Property, SemanticsCheck
from prism_bench.scenarios.base import Check, Store
from prism_bench.storage.faults import Fault
from prism_bench.verdict import (
    Failure,
    Finding,
    Held,
    Kept,
    Kind,
    StoreDoc,
    Tallied,
    Tally,
    TeardownTally,
    fold,
    merge,
    outcome,
    printed_words,
)


@pytest.mark.parametrize("n", [6, 2000])
def test_printed_words_name_three_failures_whatever_the_rank_count(n: int) -> None:
    agreed = outcome(
        {
            r: Failure(
                kind=ErrorKind.SCENARIO_ERROR, message=f"phase EIO on r{r}", rank=r
            )
            for r in range(n)
        },
        {},
        (),
        frozenset(),
    )
    assert agreed is not None
    joined = errors.noted(
        PrismError(agreed.kind, agreed.message, agreed.rank),
        [
            PrismError(ErrorKind.SCENARIO_ERROR, f"teardown ENOTEMPTY on d{r}", r)
            for r in range(n)
        ],
    )
    words = errors.error_words(joined)
    printed = printed_words(Failure(kind=agreed.kind, message=words, rank=agreed.rank))
    assert printed == (
        "phase EIO on r0; rank 1 also failed, scenario_error: phase EIO on r1"
        "; rank 2 also failed, scenario_error: phase EIO on r2"
        "; rank 3 also failed, scenario_error: phase EIO on r3"
        f"; {n - 4} more failed otherwise; and {n:,} more failed (scenario_error)"
    )
    assert len(printed.encode("utf-8")) < 400
    if n == 2000:
        assert len(words.encode("utf-8")) > 100_000


@pytest.mark.parametrize(
    "message",
    [
        (
            "read of f raised EIO; close of f raised EIO; rank 1 also failed, io_error: x"
            "; rank 2 also failed, io_error: y; rank 3 also failed, io_error: z"
            "; 5 more failed otherwise"
        ),
        (
            "read of f raised EIO; rank 1 also failed, io_error: x"
            "; also failed, scenario_error: y"
        ),
    ],
)
def test_printed_words_keep_an_error_within_the_bound(message: str) -> None:
    error = Failure(kind=ErrorKind.IO_ERROR, message=message, rank=None)
    assert printed_words(error) == message


def test_printed_words_count_each_kind() -> None:
    message = (
        "read of f raised EIO; rank 1 also failed, scenario_error: a"
        "; rank 2 also failed, scenario_error: b; rank 3 also failed, scenario_error: c"
        "; also failed, scenario_error: x; rank 4 also failed, io_error: d"
        "; rank 5 also failed, io_error: e; 4 more failed otherwise"
    )
    error = Failure(kind=ErrorKind.IO_ERROR, message=message, rank=None)
    assert printed_words(error) == (
        "read of f raised EIO; rank 1 also failed, scenario_error: a"
        "; rank 2 also failed, scenario_error: b; rank 3 also failed, scenario_error: c"
        "; and 7 more failed (1 scenario_error, 2 io_error, 4 otherwise)"
    )


def sent(store: Store) -> StoreDoc:
    """Return `store`'s doc as rank 0 reads it off the hub."""
    doc: StoreDoc = json.loads(json.dumps(store.doc()))
    return doc


def held_of(*stores: Store) -> Held:
    """Return what rank 0 holds of `stores`, the store of job rank i at index i."""
    held: Held = {}
    for rank, store in enumerate(stores):
        merge(held, rank, sent(store))
    return held


def failure(
    kind: str, message: str, rank: int | None, capability: str | None = None
) -> Failure:
    return ErrorInfo.model_validate(
        {"kind": kind, "message": message, "rank": rank, "capability": capability}
    )


def error(got: Failure | None) -> tuple[str, str, int | None, str | None] | None:
    """Return `got` as a tuple of its kind, message, rank, and capability."""
    if got is None:
        return None
    return got.kind.value, got.message, got.rank, got.capability


LOST_2 = failure("rank_lost", "lost rank 2", 2)
MISMATCHED = failure(
    "internal",
    "rank 0 expected frame gather 45 and rank 2 sent arrive 45: the ranks called "
    "collectives in different orders",
    None,
)


def test_merge_keeps_each_holders_findings_in_any_order() -> None:
    """A rank's store only grows, so rank 0 keeps per rank, holder, and finding the
    larger count it was sent, in the holder's words. Rank 1's copy of wrong data
    that names rank 2 and rank 2's own wrong data stay apart, each with its own
    words and count, so every order of the docs, one doc twice and an older doc
    after a newer one among them, holds the same, and lists rank 1's own findings
    in the order rank 1 recorded them."""
    one = Store()
    one._add("verify", "wrong", None, "", "f1 differs")
    early = sent(one)
    one._add("read", "wrong", None, "", "rank 2 wrote bad bytes", rank=2)
    one._add("verify", "wrong", None, "", "f2 differs")
    one._add("verify", "unread", None, "read EIO", "verify: read of /w/f3 raised EIO")
    late = sent(one)
    two = Store()
    two._add("read", "wrong", None, "", "rank 2 read bad bytes", n=3)
    distinct: list[Held] = []
    orders = set()
    for docs in itertools.permutations(
        [(1, late), (1, early), (2, sent(two)), (1, late)]
    ):
        held: Held = {}
        for rank, doc in docs:
            merge(held, rank, doc)
        if held not in distinct:
            distinct.append(held)
        orders.add(tuple(key[2].kind for key in held if key[:2] == (1, 1)))
    wrong = Finding(None, "verify", "wrong", None, "")
    unread = Finding(None, "verify", "unread", None, "read EIO")
    read = Finding(None, "read", "wrong", None, "")
    assert (distinct, orders) == (
        [
            {
                (1, 1, wrong): Kept(2, "f1 differs"),
                (1, 1, unread): Kept(1, "verify: read of /w/f3 raised EIO"),
                (2, 1, read): Kept(1, "rank 2 wrote bad bytes"),
                (2, 2, read): Kept(3, "rank 2 read bad bytes"),
            }
        ],
        {("wrong", "unread")},
    )


@given(repeats=st.lists(st.integers(0, 2), max_size=8), data=st.data())
def test_named_wrong_data_keeps_both_words_in_any_merge_order(
    repeats: list[int], data: st.DataObject
) -> None:
    """Older and repeated docs leave each named finding at its largest count."""
    counter = [None, None, "verify", "wrong", None, "", "files", "counter"]
    image = [None, None, "verify", "wrong", None, "", "files", "image"]
    docs: list[StoreDoc] = [
        [[*counter, 1, "counter differs"]],
        [[*counter, 2, "counter differs"], [*image, 1, "image is malformed"]],
        [[*counter, 3, "counter differs"], [*image, 2, "image is malformed"]],
    ]
    order = data.draw(st.permutations([0, 1, 2, *repeats]))
    held: Held = {}
    for i in order:
        merge(held, 0, docs[i])
    assert [(key.name, kept.n, kept.first) for (_, _, key), kept in held.items()] == [
        ("counter", 3, "counter differs"),
        ("image", 2, "image is malformed"),
    ]
    assert error(outcome({}, held, [], frozenset())) == (
        "verify_mismatch",
        "counter differs; rank 0 also failed, verify_mismatch: image is malformed",
        0,
        None,
    )


def test_one_rule_leads_raised_failures() -> None:
    """Of raised failures alone, wrong data leads, then the lowest rank's failure
    that is not a skip, then the lowest rank's skip, and every other failure
    follows once as a note in rank order, at most three, then a count of the
    rest. A lost rank comes last."""
    cases: list[tuple[dict[int, Failure], Failure | None]] = [
        (
            {
                0: failure("io_error", "cannot read f0: EIO", 0),
                1: failure("verify_mismatch", "f1 differs", 1),
            },
            None,
        ),
        (
            {
                0: failure("missing_dependency", "no reflink", 0),
                1: failure("io_error", "cannot read f1: EIO", 1),
            },
            None,
        ),
        (
            {
                0: failure("missing_dependency", "no reflink", 0),
                1: failure("missing_dependency", "no fio", 1),
            },
            None,
        ),
        ({1: failure("missing_dependency", "no reflink", 1)}, LOST_2),
        (
            {
                0: failure("verify_mismatch", "f1 differs", 0),
                1: failure("verify_mismatch", "f1 differs", 1),
                2: failure("verify_mismatch", "f1 differs", 2),
            },
            None,
        ),
        ({r: failure("scenario_error", f"e{r}", r) for r in range(5)}, None),
        ({r: failure("scenario_error", f"e{r}", r) for r in range(4)}, None),
    ]
    got = [error(outcome(f, {}, [], frozenset(), loss)) for f, loss in cases]
    assert got == [
        (
            "verify_mismatch",
            "f1 differs; rank 0 also failed, io_error: cannot read f0: EIO",
            1,
            None,
        ),
        (
            "io_error",
            "cannot read f1: EIO; rank 0 also failed, missing_dependency: no reflink",
            1,
            None,
        ),
        (
            "missing_dependency",
            "no reflink; rank 1 also failed, missing_dependency: no fio",
            0,
            None,
        ),
        (
            "missing_dependency",
            "no reflink; rank 2 also failed, rank_lost: lost rank 2",
            1,
            None,
        ),
        ("verify_mismatch", "f1 differs", 0, None),
        (
            "scenario_error",
            (
                "e0; rank 1 also failed, scenario_error: e1; rank 2 also failed, "
                "scenario_error: e2; rank 3 also failed, scenario_error: e3; 1 more "
                "failed otherwise"
            ),
            0,
            None,
        ),
        (
            "scenario_error",
            (
                "e0; rank 1 also failed, scenario_error: e1; rank 2 also failed, "
                "scenario_error: e2; rank 3 also failed, scenario_error: e3"
            ),
            0,
            None,
        ),
    ]


def test_a_raised_lost_rank_is_a_failure() -> None:
    """A raised `rank_lost`, as `Workers` gives its rank for a worker that died,
    is a failure that is not a skip: it leads another rank's skip in either rank
    order, so the run fails with exit 4 instead of being skipped, and the lower
    rank leads between it and another rank's failure. Only the loss that ended
    the run comes last."""
    dead = "worker 1 (pid 42) died with signal 9 in setup"
    cases: list[dict[int, Failure]] = [
        {
            0: failure("missing_dependency", "no fio", 0),
            1: failure("rank_lost", dead, 1),
        },
        {
            0: failure("rank_lost", dead, 0),
            1: failure("missing_dependency", "no fio", 1),
        },
        {
            0: failure("rank_lost", dead, 0),
            1: failure("io_error", "cannot read f1: EIO", 1),
        },
        {
            0: failure("io_error", "cannot read f0: EIO", 0),
            1: failure("rank_lost", dead, 1),
        },
    ]
    got = [error(outcome(f, {}, [], frozenset())) for f in cases]
    assert got == [
        (
            "rank_lost",
            f"{dead}; rank 0 also failed, missing_dependency: no fio",
            1,
            None,
        ),
        (
            "rank_lost",
            f"{dead}; rank 1 also failed, missing_dependency: no fio",
            0,
            None,
        ),
        (
            "rank_lost",
            f"{dead}; rank 1 also failed, io_error: cannot read f1: EIO",
            0,
            None,
        ),
        (
            "io_error",
            f"cannot read f0: EIO; rank 1 also failed, rank_lost: {dead}",
            0,
            None,
        ),
    ]


def test_wrong_data_leads_a_collective_mismatch() -> None:
    """A collective mismatch, a runner bug with exit 70, follows the wrong data
    that any rank holds, as `also failed` with no rank. Without wrong data it
    leads, and a failure whose words it already holds adds no note."""
    held = {}
    for r in (0, 1):
        store = Store()
        store._add("read", "wrong", None, "", f"rank {r} read bad bytes")
        held[r] = held_of(*([Store()] * r), store)
    eio = failure("io_error", "cannot read f1: EIO", 1)
    caused = MISMATCHED.model_copy(
        update={
            "message": f"{MISMATCHED.message}; before it, rank 1 failed, io_error: "
            "cannot read f1: EIO",
            "rank": 1,
        }
    )
    got = [error(outcome({}, held[r], [], frozenset(), MISMATCHED)) for r in (0, 1)]
    got.append(error(outcome({1: eio}, {}, [], frozenset(), caused)))
    bug = f"also failed, internal: {MISMATCHED.message}"
    assert got == [
        ("verify_mismatch", f"rank 0 read bad bytes; {bug}", 0, None),
        ("verify_mismatch", f"rank 1 read bad bytes; {bug}", 1, None),
        ("internal", caused.message, 1, None),
    ]


def test_a_lower_ranks_finding_leads_a_higher_ranks_raised_mismatch() -> None:
    """Rank 0 judged `src differs` and then raised EIO, and rank 1 raised a
    mismatch of its own, which its catch kept in its store. Rank 0's wrong data
    leads, rank 1's follows it before the failures, so neither rank's words are
    lost."""
    zero, one = Store(), Store()
    zero._add("verify", "wrong", None, "", "src differs")
    one._add("verify", "wrong", None, "", "ws differs")
    failures = {
        0: failure("scenario_error", "[Errno 5] planted: 'x'", 0),
        1: failure("verify_mismatch", "ws differs", 1),
    }
    assert error(outcome(failures, held_of(zero, one), [], frozenset())) == (
        "verify_mismatch",
        (
            "src differs; rank 1 also failed, verify_mismatch: ws differs; rank 0 also "
            "failed, scenario_error: [Errno 5] planted: 'x'"
        ),
        0,
        None,
    )


def test_a_lower_ranks_finding_keeps_its_faults_and_leads() -> None:
    """In verify rank 0 read a corrupt source file and then met an EIO on the next
    open, and rank 1 raised the mismatch of its workspace copy. Rank 0's source
    words lead: recorded with a check, its faults of the same stage follow them
    as one storage error with no `also failed`; raised as a storage error, as a
    scenario that still raises does, they follow as rank 0's failure."""
    src = "/w/src/d0000/f00000000 differs from the tree manifest"
    ws = "/w/rank1/ws/d0000/f00000000 differs from the tree with the replayed edits"
    faults = (
        "verify faults: open EIO 1, first verify: open of /w/src/d0000/f00000001 "
        "raised EIO; 19 of 20 files checked"
    )
    zero, one = Store(), Store()
    zero._add("verify", "judged", None, "", "", n=19)
    zero._add("verify", "read", None, "", "", n=19)
    zero._add("verify", "wrong", None, "", src)
    zero._add(
        "verify",
        "unread",
        None,
        "open EIO",
        "verify: open of /w/src/d0000/f00000001 raised EIO",
    )
    one._add("verify", "wrong", None, "", ws)
    raised = {1: failure("verify_mismatch", ws, 1)}
    recorded = outcome(raised, held_of(zero, one), [], frozenset())
    legacy = Store()
    legacy._add("verify", "wrong", None, "", src)
    raised[0] = failure("scenario_error", faults, 0)
    kept_raised = outcome(raised, held_of(legacy, one), [], frozenset())
    assert [error(recorded), error(kept_raised)] == [
        (
            "verify_mismatch",
            f"{src}; {faults}; rank 1 also failed, verify_mismatch: {ws}",
            0,
            None,
        ),
        (
            "verify_mismatch",
            (
                f"{src}; rank 1 also failed, verify_mismatch: {ws}; rank 0 also failed, "
                f"scenario_error: {faults}"
            ),
            0,
            None,
        ),
    ]


def test_a_raised_failure_that_names_no_rank_names_the_rank_that_raised_it() -> None:
    """A raised failure that names no rank is the raising rank's, so the record
    names that rank, for a mismatch, which leads as wrong data of its rank, as for
    any other failure."""
    cases: list[dict[int, Failure]] = [
        {2: failure("verify_mismatch", "f2 differs", None)},
        {
            1: failure("io_error", "cannot read f1: EIO", None),
            2: failure("scenario_error", "boom", 2),
        },
    ]
    assert [error(outcome(f, {}, [], frozenset())) for f in cases] == [
        ("verify_mismatch", "f2 differs", 2, None),
        (
            "io_error",
            "cannot read f1: EIO; rank 2 also failed, scenario_error: boom",
            1,
            None,
        ),
    ]


def test_a_skip_keeps_its_capability_past_a_loss() -> None:
    """The lead keeps its capability, so a skip for a missing reflink that a lost
    rank follows still names `reflink`."""
    refused = failure("missing_dependency", "reflink not supported", 1, "reflink")
    assert error(outcome({1: refused}, {}, [], frozenset(), LOST_2)) == (
        "missing_dependency",
        "reflink not supported; rank 2 also failed, rank_lost: lost rank 2",
        1,
        "reflink",
    )


def test_a_raised_mismatch_gives_its_finding_the_notes_joined_after_its_catch() -> None:
    """The store kept a phase's mismatch at its first catch, and the deferred close
    that failed after it joined it as a note, so the raised failure's words start
    with the finding's and give it the close, which leads once."""
    store = Store()
    store._add("read", "wrong", None, "", "rank 1 read bad bytes")
    raised = failure(
        "verify_mismatch", "rank 1 read bad bytes; close of /w/f raised EIO", 1
    )
    assert error(outcome({1: raised}, held_of(Store(), store), [], frozenset())) == (
        "verify_mismatch",
        "rank 1 read bad bytes; close of /w/f raised EIO",
        1,
        None,
    )


def test_a_raised_mismatch_that_holds_a_findings_words_is_its_account() -> None:
    """A raised mismatch whose words hold a finding's words anywhere, as a worker's
    finding named by its worker or a verify's own mismatch with the finding in
    its notes, is the scenario's account of that finding, so the finding leads in
    those words, at its own place, and the same words never follow it again. A
    finding of another rank never takes them."""
    worker = Store()
    worker._stage = "txn"
    worker._add("txn", "wrong", None, "", "writer 1 txn 2 found bad bytes")
    verify = Store()
    verify._add("read", "wrong", None, "", "f0 holds counter 0.5")
    other = Store()
    other._add("read", "wrong", None, "", "f0 holds counter 0.5")
    cases = [
        (
            {
                0: failure(
                    "verify_mismatch", "session 1: writer 1 txn 2 found bad bytes", 0
                )
            },
            held_of(worker),
        ),
        (
            {
                0: failure(
                    "verify_mismatch",
                    "f0 holds counter 4.5; also failed, verify_mismatch: f0 holds "
                    "counter 0.5",
                    0,
                )
            },
            held_of(verify),
        ),
        (
            {
                1: failure(
                    "verify_mismatch", "session 1 of rank 1: f0 holds counter 0.5", 1
                )
            },
            held_of(other),
        ),
    ]
    assert [error(outcome(f, held, [], frozenset())) for f, held in cases] == [
        (
            "verify_mismatch",
            "session 1: writer 1 txn 2 found bad bytes",
            0,
            None,
        ),
        (
            "verify_mismatch",
            "f0 holds counter 4.5; also failed, verify_mismatch: f0 holds counter 0.5",
            0,
            None,
        ),
        (
            "verify_mismatch",
            (
                "f0 holds counter 0.5; rank 1 also failed, verify_mismatch: session 1 of "
                "rank 1: f0 holds counter 0.5"
            ),
            0,
            None,
        ),
    ]


def test_violations_fold_into_one_check_per_property() -> None:
    """A promised violation that a phase witnessed and a judge's check of the same
    property, which a verify may count again, fold into one check, whose
    violations are the witnessed ones, since the judge counted none, whose
    checked events are the larger count, and whose words lead as rank 1's, the
    rank that witnessed. An unpromised property's check is recorded and fails
    nothing, and a check that judged nothing reads 0 of 0."""
    phase = Store()
    phase._add("read", "witnessed", "atomic_replace", "", "read bad bytes", n=3)
    phase._add("read", "promised", "atomic_replace", "", "", n=0)
    phase._add("read", "violation", "close_to_open", "", "read version 3 of 4")
    phase._add("read", "judged", "no_estale", "", "", n=0)
    tallies: list[Tallied] = [
        (None, None, Tally("atomic_replace", 10, 0, None, faults={"stat ESTALE": 2}))
    ]
    held = held_of(Store(), phase)
    checks = fold(tallies, held, frozenset(), None)
    got = outcome({}, held, tallies, frozenset())
    assert ([c.model_dump() for c in checks], error(got)) == (
        [
            SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=10,
                violations=3,
                example="read bad bytes",
                faults={"stat ESTALE": 2},
            ).model_dump(),
            SemanticsCheck(
                property="close_to_open",
                promised=False,
                checked=1,
                violations=1,
                example="read version 3 of 4",
            ).model_dump(),
            SemanticsCheck(
                property="no_estale",
                promised=False,
                checked=0,
                violations=0,
                example=None,
            ).model_dump(),
        ],
        (
            "verify_mismatch",
            "atomic_replace violated 3 of 10, first read bad bytes",
            1,
            None,
        ),
    )


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_named_violations_fold_into_one_promised_check(named: bool) -> None:
    """The counts of both names add to one property check and one error."""
    held: Held = (
        {
            (
                0,
                0,
                Finding(None, "verify", "judged", "atomic_replace", "", name="a"),
            ): Kept(2, ""),
            (
                0,
                0,
                Finding(None, "verify", "violation", "atomic_replace", "", name="a"),
            ): Kept(1, "read a torn"),
            (
                0,
                0,
                Finding(None, "verify", "judged", "atomic_replace", "", name="b"),
            ): Kept(3, ""),
            (
                0,
                0,
                Finding(None, "verify", "violation", "atomic_replace", "", name="b"),
            ): Kept(1, "read b torn"),
        }
        if named
        else {
            (0, 0, Finding(None, "verify", "judged", "atomic_replace", "")): Kept(
                5, ""
            ),
            (0, 0, Finding(None, "verify", "violation", "atomic_replace", "")): Kept(
                2, "read a torn"
            ),
        }
    )
    promises: frozenset[Property] = frozenset({"atomic_replace"})
    assert (
        fold([], held, promises, None),
        error(outcome({}, held, [], promises)),
    ) == (
        [
            SemanticsCheck(
                property="atomic_replace",
                promised=True,
                checked=5,
                violations=2,
                example="read a torn",
            )
        ],
        (
            "verify_mismatch",
            "atomic_replace violated 2 of 5, first read a torn",
            0,
            None,
        ),
    )


def test_the_counts_of_distinct_producers_add() -> None:
    """A judge's tally of 2 violations in 10 events and rank 1's check of 3 reads
    that each broke the same property are distinct producers, so their counts
    add, 5 violations of 13 events, as do their faults. The judge's own counts
    stay as it tallied them, so an unpromised tally that counts more violations
    than events keeps that."""
    one = Store()
    one._add("read", "judged", "atomic_replace", "", "", n=3)
    one._add("read", "read", None, "", "", n=3)
    one._add("read", "violation", "atomic_replace", "", "rank 1 read a torn file", n=3)
    words = "read of /w/f raised EIO"
    one._add("read", "unjudged", "atomic_replace", "read EIO", words)
    one._add("read", "unread", None, "read EIO", words)
    judged = Tally(
        "atomic_replace", 10, 2, "the judge saw version 3", faults={"read EIO": 2}
    )
    chunks = Tally("append_atomic", 3, 4, "chunk 2 fails its digest")
    tallies: list[Tallied] = [(None, None, judged), (None, None, chunks)]
    held = held_of(Store(), one)
    promises: frozenset[Property] = frozenset({"atomic_replace"})
    checks = fold(tallies, held, promises, None)
    assert (
        [(c.property, c.checked, c.violations, c.faults) for c in checks],
        error(outcome({}, held, tallies, promises)),
    ) == (
        [
            ("atomic_replace", 13, 5, {"read EIO": 3}),
            ("append_atomic", 3, 4, {}),
        ],
        (
            "verify_mismatch",
            (
                "atomic_replace violated 5 of 13, first the judge saw version 3; rank 1 "
                "also failed, io_error: read faults: read EIO 1, first read of /w/f "
                "raised EIO; 3 of 4 files checked"
            ),
            0,
            None,
        ),
    )


def test_two_counts_of_one_producer_never_add() -> None:
    """Rank 1's store sent at three agreements, its counts grown at each, counts
    once at its largest count, and the violations that a phase witnessed and
    that verify's judge counted again count once, as the judge's count in the
    violations and as the larger count in the events, so neither doubles."""
    one = Store()
    docs = []
    for _ in range(3):
        one._add("read", "judged", "atomic_replace", "", "")
        one._add("read", "violation", "atomic_replace", "", "rank 1 read a torn file")
        docs.append(sent(one))
    two = Store()
    two._add("steady", "witnessed", "no_estale", "", "rank 2 stat raised ESTALE", n=2)
    held = merged([(1, d) for d in docs] + [(1, docs[0]), (2, sent(two))])
    recount: list[Tallied] = [(None, None, Tally("no_estale", 7, 2, "ESTALE"))]
    checks = fold(recount, held, frozenset(), None)
    assert [(c.property, c.checked, c.violations) for c in checks] == [
        ("no_estale", 7, 2),
        ("atomic_replace", 3, 3),
    ]


def test_the_floor_of_checked_events_holds_over_every_rank_together() -> None:
    """Rank 1 judged 5 polls of `visible_within_timeout`, and rank 2 recorded 2
    waits that passed their deadline and judged no poll. The checked events of
    every rank together are at least the late waits of every rank together, so
    the check counts 2 timeouts of 5 checked events, not of the 7 that a floor
    of each rank's own late waits would give, and it leads as rank 2's, of the
    first late wait."""
    one = Store()
    one._add("verify", "judged", "visible_within_timeout", "", "", n=5)
    two = Store()
    two._add(
        "verify", "late", "visible_within_timeout", "", "rank 2 poll 0 saw nothing", n=2
    )
    held = held_of(Store(), one, two)
    promises: frozenset[Property] = frozenset({"visible_within_timeout"})
    checks = fold([], held, promises, None)
    assert (
        [(c.property, c.checked, c.timed_out) for c in checks],
        error(outcome({}, held, [], promises)),
    ) == (
        [("visible_within_timeout", 5, 2)],
        (
            "scenario_error",
            (
                "visible_within_timeout inconclusive, 2 of 5 timed out, first rank 2 "
                "poll 0 saw nothing"
            ),
            2,
            None,
        ),
    )


def test_a_judge_that_counts_a_witnessed_round_again_counts_it_once() -> None:
    """Rank 1 witnessed 2 violations of one round in a phase, its flag poll and its
    data read, which verify's judge counted again as 1 violation in 3 events, as
    `coord.pingpong` does. The check takes the judge's count, 1 of 3, and the
    outcome words it once, as rank 0's, with the judge's example."""
    phase = Store()
    phase._add("pingpong", "witnessed", "close_to_open", "", "flag held 99", n=2)
    phase._add("pingpong", "promised", "close_to_open", "", "", n=0)
    round_1 = Tally("close_to_open", 3, 1, "round 1: flag 1, read 10 of 64 bytes")
    tallies: list[Tallied] = [(None, None, round_1)]
    held = held_of(Store(), phase)
    checks = fold(tallies, held, frozenset(), None)
    assert (
        [(c.property, c.checked, c.violations, c.example) for c in checks],
        error(outcome({}, held, tallies, frozenset())),
    ) == (
        [("close_to_open", 3, 1, "round 1: flag 1, read 10 of 64 bytes")],
        (
            "verify_mismatch",
            "close_to_open violated 1 of 3, first round 1: flag 1, read 10 of 64 bytes",
            0,
            None,
        ),
    )


def test_faults_and_timeouts_fail_without_wrong_data() -> None:
    """Without wrong data or a raised failure, a rank's unexpected faults of a phase
    lead as one `io_error`, and a promised check whose events only timed out
    follows as an inconclusive `scenario_error`. Expected faults count as no
    event and fail nothing."""
    one = Store()
    one._add("read", "judged", None, "", "", n=3)
    one._add("read", "read", None, "", "", n=3)
    one._add("read", "unread", None, "read EIO", "reader r1: read of /w/f raised EIO")
    one._add("read", "unjudged", None, "open ENOENT", "reader r1: open of /w/g ...")
    two = Store()
    two._add("verify", "judged", "visible_within_timeout", "", "", n=4)
    two._add("verify", "late", "visible_within_timeout", "", "poll 2 saw nothing")
    promises: frozenset[Property] = frozenset({"visible_within_timeout"})
    held = held_of(Store(), one, two)
    expected_only = held_of(Store(), Store())
    expected = [None, None, "read", "unjudged", None, "x", "files", 1, "w"]
    merge(expected_only, 1, [expected])
    assert [
        error(outcome({}, held, [], promises)),
        error(outcome({}, expected_only, [], promises)),
    ] == [
        (
            "io_error",
            (
                "read faults: read EIO 1, first reader r1: read of /w/f raised EIO; 3 of 4 "
                "files checked; rank 2 also failed, scenario_error: "
                "visible_within_timeout inconclusive, 1 of 4 timed out, first poll 2 saw "
                "nothing"
            ),
            1,
            None,
        ),
        None,
    ]


def test_an_unpromised_mark_takes_back_no_violation_a_check_recorded() -> None:
    """A mark is a scenario's own decision, so rank 0's `unpromised` mark beside
    its own violation, as `witness` records them, takes `atomic_replace` out of
    what every rank's mount promises, and the violation fails nothing. Once a
    `Check` judged the property, on rank 0 or on rank 1, no `unpromised` mark of
    any rank takes it out, so rank 1's mark leaves rank 0's checked violation a
    `verify_mismatch`, and rank 0's own mark stands no more, with rank 0's
    witnessed violation and rank 1's judged read as two checked events. A
    `promised` mark makes a property promised that the mounts do not promise,
    and it wins over an `unpromised` mark of another rank. The folded check says
    the same."""
    zero = Store()
    zero._add("verify", "judged", "atomic_replace", "", "", n=1)
    zero._add("verify", "violation", "atomic_replace", "", "read bad bytes")
    witnessed = Store()
    witnessed._add("verify", "witnessed", "atomic_replace", "", "read bad bytes")
    witnessed._add("verify", "unpromised", "atomic_replace", "", "", n=0)
    checker = Store()
    checker._add("verify", "judged", "atomic_replace", "", "", n=1)
    unmarked, marked = Store(), Store()
    marked._add("verify", "unpromised", "atomic_replace", "", "", n=0)
    promising = Store()
    promising._add("setup", "promised", "atomic_replace", "", "", n=0)
    mounts: frozenset[Property] = frozenset({"atomic_replace"})
    violated = (
        "verify_mismatch",
        "atomic_replace violated 1 of 1, first read bad bytes",
        0,
        None,
    )
    of_two = (
        "verify_mismatch",
        "atomic_replace violated 1 of 2, first read bad bytes",
        0,
        None,
    )
    cases = [
        (held_of(zero, unmarked), mounts),
        (held_of(zero, marked), mounts),
        (held_of(witnessed, unmarked), mounts),
        (held_of(witnessed, checker), mounts),
        (held_of(zero, promising), frozenset()),
        (held_of(zero, marked, promising), frozenset()),
    ]
    assert [
        (error(outcome({}, held, [], promises)), fold([], held, promises, None)[0])
        for held, promises in cases
    ] == [
        (violated, checked(promised=True)),
        (violated, checked(promised=True)),
        (None, checked(promised=False)),
        (of_two, checked(promised=True, events=2)),
        (violated, checked(promised=True)),
        (violated, checked(promised=True)),
    ]


def test_a_held_open_mark_takes_its_property_out_whatever_was_judged() -> None:
    """A `held_open` mark, which a `Check` made with `held_open` records when the
    promise table takes its property from every rank's mounts, takes
    `atomic_replace` out of what the mounts promise though a check judged it, on
    the marking rank or another, and though a `promised` mark names it, so the
    checked violation fails nothing and the folded check is unpromised. Without
    the mark the same violation is a `verify_mismatch`."""
    zero = Store()
    zero._add("verify", "judged", "atomic_replace", "files", "", n=1)
    zero._add("verify", "violation", "atomic_replace", "", "read bad bytes")
    held_open = Store()
    held_open._add("verify", "held_open", "atomic_replace", "", "", n=0)
    promising = Store()
    promising._add("setup", "promised", "atomic_replace", "", "", n=0)
    marked = Store()
    marked._add("verify", "judged", "atomic_replace", "files", "", n=1)
    marked._add("verify", "violation", "atomic_replace", "", "read bad bytes")
    marked._add("verify", "held_open", "atomic_replace", "", "", n=0)
    mounts: frozenset[Property] = frozenset({"atomic_replace"})
    cases = [
        held_of(zero, Store()),
        held_of(zero, held_open),
        held_of(marked, Store()),
        held_of(zero, held_open, promising),
    ]
    assert [
        (error(outcome({}, held, [], mounts)), fold([], held, mounts, None)[0])
        for held in cases
    ] == [
        (
            (
                "verify_mismatch",
                "atomic_replace violated 1 of 1, first read bad bytes",
                0,
                None,
            ),
            checked(promised=True),
        ),
        (None, checked(promised=False)),
        (None, checked(promised=False)),
        (None, checked(promised=False)),
    ]


def checked(promised: bool, events: int = 1) -> SemanticsCheck:
    """Return the folded check of one violation of `atomic_replace` in `events`
    checked events, worded `read bad bytes`, promised or not."""
    return SemanticsCheck(
        property="atomic_replace",
        promised=promised,
        checked=events,
        violations=1,
        example="read bad bytes",
    )


def test_a_promised_violation_leads_as_the_lowest_rank_that_counted_one() -> None:
    """A promised check with violations leads as wrong data of the lowest rank
    that counted one, in the folded check's words, whose counts add those of the
    judges and of rank 1's check, and whose example is that rank's. A judge's
    tally that names no rank counts as rank 0's, so it leads over rank 1's
    recorded violation of the same property with its words. Rank 1's recorded
    violation leads a tally that names rank 3 with rank 1's words, and of two
    tallies that name ranks 3 and 1, in either order, rank 1's leads with its
    words."""
    one = Store()
    one._add("read", "violation", "atomic_replace", "", "rank 1 read /w/f1: bytes")
    central = Tally("atomic_replace", 4, 2, "the judge saw version 3 after 4")
    three = Tally("atomic_replace", 1, 1, "rank 3 read /w/f3: bytes of no version")
    lower = Tally("atomic_replace", 1, 1, "rank 1 read /w/f1: bytes of no version")
    promises: frozenset[Property] = frozenset({"atomic_replace"})
    cases: list[tuple[Held, list[Tallied]]] = [
        (held_of(Store(), one), [(None, None, central)]),
        (held_of(Store(), one), [(None, 3, three)]),
        (held_of(Store(), Store()), [(None, 3, three), (None, 1, lower)]),
        (held_of(Store(), Store()), [(None, 1, lower), (None, 3, three)]),
    ]
    assert [error(outcome({}, held, t, promises)) for held, t in cases] == [
        (
            "verify_mismatch",
            "atomic_replace violated 3 of 5, first the judge saw version 3 after 4",
            0,
            None,
        ),
        (
            "verify_mismatch",
            "atomic_replace violated 2 of 2, first rank 1 read /w/f1: bytes",
            1,
            None,
        ),
        *[
            (
                "verify_mismatch",
                (
                    "atomic_replace violated 2 of 2, first rank 1 read /w/f1: bytes "
                    "of no version"
                ),
                1,
                None,
            )
        ]
        * 2,
    ]


def test_wrong_data_joins_only_the_faults_of_its_own_pass_and_stage() -> None:
    """Rank 0 judged wrong data in verify of pass `contended` and met storage faults
    there, in setup of the same pass, and in verify of pass `quiet_post`. Only
    the faults of the wrong data's own pass and stage follow its words as one
    storage error with no `also failed`. Each other group follows as rank 0's
    `scenario_error`."""
    zero = Store()
    zero._pass = "contended"
    zero._add("verify", "read", None, "", "", n=3)
    zero._add("verify", "wrong", None, "", "/w/f0 differs from its seeded payload")
    zero._add("verify", "unread", None, "read EIO", "verify: read of /w/f1 raised EIO")
    zero._add("setup", "unread", None, "open EIO", "setup: open of /w/g raised EIO")
    zero._pass = "quiet_post"
    zero._add("verify", "unread", None, "stat EIO", "verify: stat of /w/f2 raised EIO")
    assert error(outcome({}, held_of(zero), [], frozenset())) == (
        "verify_mismatch",
        (
            "/w/f0 differs from its seeded payload; verify faults: read EIO 1, first "
            "verify: read of /w/f1 raised EIO; 3 of 4 files checked; rank 0 also "
            "failed, scenario_error: setup faults: open EIO 1, first setup: open of "
            "/w/g raised EIO; 0 of 1 files checked; rank 0 also failed, "
            "scenario_error: verify faults: stat EIO 1, first verify: stat of /w/f2 "
            "raised EIO; 0 of 1 files checked"
        ),
        0,
        None,
    )


def test_an_agreed_outcome_decided_again_joins_its_faults_once() -> None:
    """Rank 0 judged wrong data in verify and met a storage fault there, and the
    agreement after verify made the outcome every rank's raised failure. A later
    agreement decides again from those failures and the same findings, and its
    words hold the faults once, as the first decision's do."""
    zero = Store()
    zero._add("verify", "read", None, "", "", n=3)
    zero._add("verify", "wrong", None, "", "/w/f0 differs from its seeded payload")
    zero._add("verify", "unread", None, "read EIO", "verify: read of /w/f1 raised EIO")
    held = held_of(zero, Store())
    agreed = outcome({}, held, [], frozenset())
    assert agreed is not None
    again = outcome({0: agreed, 1: agreed}, held, [], frozenset())
    words = (
        "/w/f0 differs from its seeded payload; verify faults: read EIO 1, first "
        "verify: read of /w/f1 raised EIO; 3 of 4 files checked"
    )
    assert [error(agreed), error(again)] == [
        ("verify_mismatch", words, 0, None),
        ("verify_mismatch", words, 0, None),
    ]


def test_a_ranks_faults_of_one_stage_lead_as_one_storage_error() -> None:
    """Rank 1's verify judged 5 files and met a read EIO and an open EIO on two
    more, and its rank 2 twin judged 3 files and 4 records and met a read EIO on
    one more of each. Each rank's faults of its verify lead or follow as one
    storage error that lists every fault of the stage, with the reads that its
    checks judged of those and the reads a fault left unread, once per unit."""
    one = Store()
    one._add("verify", "read", None, "", "", n=3)
    one._add("verify", "unread", None, "read EIO", "read of /w/a raised EIO")
    one._add("verify", "read", None, "", "", n=2)
    one._add("verify", "unread", None, "open EIO", "open of /w/b raised EIO")
    two = Store()
    two._add("verify", "read", None, "", "", n=3)
    two._add("verify", "unread", None, "read EIO", "read of /w/a raised EIO")
    two._add("verify", "read", None, "", "", n=4, unit="records")
    two._add(
        "verify",
        "unread",
        None,
        "read EIO",
        "read of /w/log raised EIO",
        unit="records",
    )
    assert error(outcome({}, held_of(Store(), one, two), [], frozenset())) == (
        "scenario_error",
        (
            "verify faults: open EIO 1, read EIO 1, first read of /w/a raised EIO; 5 "
            "of 7 files checked; rank 2 also failed, scenario_error: verify faults: "
            "read EIO 2, first read of /w/a raised EIO; 3 of 4 files, 4 of 5 "
            "records checked"
        ),
        1,
        None,
    )


def test_a_check_that_timed_out_only_in_teardown_follows_every_failure() -> None:
    """A promised check whose only timeouts are of the teardown stage, late waits
    or a judge's tally kept there, follows rank 1's skip, as that stage's faults
    do, also beside a judge's timed-out tally of another property that no mount
    promises, and it leads the skip when a judge's tally of its own property or
    a late wait of verify timed out too. Then the rank and the words of its
    first timeout outside the teardown stage name it, so rank 2's wait of verify
    names it beside rank 0's wait of teardown."""
    skip = failure("missing_dependency", "fio is not on PATH", 1)
    promises: frozenset[Property] = frozenset({"visible_within_timeout"})
    torn = Store()
    torn._add("teardown", "late", "visible_within_timeout", "", "poll 0 saw nothing")
    both = Store()
    both._add("verify", "late", "visible_within_timeout", "", "poll 1 saw nothing")
    both._add("teardown", "late", "visible_within_timeout", "", "poll 0 saw nothing")
    two = Store()
    two._add(
        "verify", "late", "visible_within_timeout", "", "rank 2 poll 3 saw nothing"
    )
    timed_out = Tally("visible_within_timeout", 1, 0, None, timed_out=1)
    released = timed_out._replace(example="poll 0 saw nothing in release")
    tallied: list[Tallied] = [(None, None, timed_out)]
    kept: list[Tallied] = [(None, None, TeardownTally(*released))]
    other: list[Tallied] = [
        (None, None, Tally("atomic_replace", 1, 0, None, timed_out=1))
    ]
    cases = [
        (held_of(torn), []),
        (held_of(torn), other),
        (held_of(Store()), kept),
        (held_of(torn), tallied),
        (held_of(both), []),
        (held_of(torn, Store(), two), []),
    ]
    got = [error(outcome({1: skip}, held, t, promises)) for held, t in cases]
    note = "rank 1 also failed, missing_dependency: fio is not on PATH"
    follows = (
        "missing_dependency",
        (
            "fio is not on PATH; rank 0 also failed, scenario_error: "
            "visible_within_timeout inconclusive, 1 of 1 timed out, first poll 0 saw "
            "nothing"
        ),
        1,
        None,
    )
    assert got == [
        follows,
        follows,
        (
            "missing_dependency",
            (
                "fio is not on PATH; rank 0 also failed, scenario_error: "
                "visible_within_timeout inconclusive, 1 of 1 timed out, first poll 0 "
                "saw nothing in release"
            ),
            1,
            None,
        ),
        (
            "scenario_error",
            (
                "visible_within_timeout inconclusive, 2 of 2 timed out, first poll 0 "
                f"saw nothing; {note}"
            ),
            0,
            None,
        ),
        (
            "scenario_error",
            (
                "visible_within_timeout inconclusive, 2 of 2 timed out, first poll 1 "
                f"saw nothing; {note}"
            ),
            0,
            None,
        ),
        (
            "scenario_error",
            (
                "visible_within_timeout inconclusive, 2 of 2 timed out, first rank 2 "
                f"poll 3 saw nothing; {note}"
            ),
            2,
            None,
        ),
    ]


def test_a_timed_out_check_takes_its_words_from_the_wait_whose_rank_it_names() -> None:
    """A promised check whose events only timed out leads rank 1's skip in the
    words of the wait whose rank it names: rank 2's late wait of verify names
    it in its own words beside a judge's timed-out tally and beside a tally
    kept in the teardown stage, and without a late wait a judge's tally names
    rank 0 in its words, also after a tally kept in the teardown stage."""
    skip = failure("missing_dependency", "fio is not on PATH", 1)
    promises: frozenset[Property] = frozenset({"visible_within_timeout"})
    two = Store()
    two._add(
        "verify", "late", "visible_within_timeout", "", "rank 2 poll 3 saw nothing"
    )
    judged = Tally("visible_within_timeout", 1, 0, "the judge saw nothing", 1)
    released = TeardownTally(*judged._replace(example="poll 0 saw nothing in release"))
    cases: list[tuple[Held, list[Tallied]]] = [
        (held_of(Store(), Store(), two), [(None, None, judged)]),
        (held_of(Store(), Store(), two), [(None, None, released)]),
        (held_of(Store()), [(None, None, released), (None, None, judged)]),
    ]
    got = [error(outcome({1: skip}, held, t, promises)) for held, t in cases]
    note = "rank 1 also failed, missing_dependency: fio is not on PATH"
    timed_out = "visible_within_timeout inconclusive, 2 of 2 timed out, first"
    assert got == [
        ("scenario_error", f"{timed_out} rank 2 poll 3 saw nothing; {note}", 2, None),
        ("scenario_error", f"{timed_out} rank 2 poll 3 saw nothing; {note}", 2, None),
        ("scenario_error", f"{timed_out} the judge saw nothing; {note}", 0, None),
    ]


def test_a_timed_out_check_no_late_wait_names_takes_the_lowest_tallied_rank() -> None:
    """A promised check whose events only timed out, and that no late wait names,
    names the lowest rank of a judge's tally that timed out, in the words of that
    rank's first such tally, as a check with violations names the lowest rank of
    a tally that counted one. A tally kept in the teardown stage names its rank
    only when every timeout of the check is of that stage, and the check then
    follows a higher rank's raised failure."""
    promises: frozenset[Property] = frozenset({"atomic_replace"})

    def waited(words: str) -> Tally:
        return Tally("atomic_replace", 1, 0, words, timed_out=1)

    one, two = waited("rank 1 saw nothing"), waited("rank 2 saw nothing")
    three, again = waited("rank 3 saw nothing"), waited("rank 2 saw no file")
    torn = TeardownTally(*waited("rank 1 saw nothing in release"))
    eio = [failure("io_error", f"rank {r} read raised EIO", r) for r in (1, 2)]
    cases: list[tuple[dict[int, Failure], list[Tallied]]] = [
        ({}, [(None, 1, one)]),
        ({1: eio[0]}, [(None, 2, two)]),
        ({}, [(None, 3, three), (None, 2, two), (None, 2, again)]),
        ({}, [(None, 1, torn), (None, 2, two)]),
        ({2: eio[1]}, [(None, 1, torn)]),
    ]
    got = [error(outcome(f, {}, t, promises)) for f, t in cases]
    words = "atomic_replace inconclusive, {} timed out, first rank {}"
    by_two = f"rank 2 also failed, scenario_error: {words.format('1 of 1', 2)}"
    by_one = f"rank 1 also failed, scenario_error: {words.format('1 of 1', 1)}"
    assert got == [
        ("scenario_error", f"{words.format('1 of 1', 1)} saw nothing", 1, None),
        ("io_error", f"rank 1 read raised EIO; {by_two} saw nothing", 1, None),
        ("scenario_error", f"{words.format('3 of 3', 2)} saw nothing", 2, None),
        ("scenario_error", f"{words.format('2 of 2', 2)} saw nothing", 2, None),
        (
            "io_error",
            f"rank 2 read raised EIO; {by_one} saw nothing in release",
            2,
            None,
        ),
    ]


def test_the_teardown_stages_faults_follow_every_other_note() -> None:
    """Rank 0's write raised EIO, and rank 4's worker died or its setup skipped,
    and then ranks 1, 2, and 3 each met a close fault in the teardown stage. The
    notes name rank 4's failure or skip before every fault group of the teardown
    stage, so the three places of the notes never lose it to those groups."""
    torn = []
    for r in range(4):
        store = Store()
        if r:
            store._stage = "teardown"
            store._add(
                "teardown",
                "fault",
                None,
                "close EIO",
                f"release: close of /w/{r} raised EIO",
            )
        torn.append(store)
    held = held_of(*torn)
    write = failure("io_error", "write EIO", 0)
    four = [
        failure("rank_lost", "worker 1 of rank 4 died", 4),
        failure("missing_dependency", "fio is not on PATH", 4),
    ]
    got = [error(outcome({0: write, 4: f}, held, [], frozenset())) for f in four]
    faults = [
        f"rank {r} also failed, scenario_error: teardown faults: close EIO 1, first "
        f"release: close of /w/{r} raised EIO; 0 of 0 files checked"
        for r in (1, 2)
    ]
    assert got == [
        (
            "io_error",
            "; ".join(
                [
                    "write EIO",
                    "rank 4 also failed, rank_lost: worker 1 of rank 4 died",
                    *faults,
                    "1 more failed otherwise",
                ]
            ),
            0,
            None,
        ),
        (
            "io_error",
            "; ".join(
                [
                    "write EIO",
                    "rank 4 also failed, missing_dependency: fio is not on PATH",
                    *faults,
                    "1 more failed otherwise",
                ]
            ),
            0,
            None,
        ),
    ]


def test_each_unread_read_counts_under_its_own_checks_unit() -> None:
    """Two checks of one property, or of wrong data, judge 3 files and 4 records in
    one verify, and the fourth read of each met EIO. The storage error's tail
    counts each unread read under the unit of the check that met it, as 3 of 4
    files and 4 of 5 records, and the property's check sums both faults."""
    got = []
    for prop in (None, "atomic_replace"):
        store = Store()
        files = Check(store, "verify", prop, frozenset(), frozenset(), "files")
        records = Check(store, "verify", prop, frozenset(), frozenset(), "records")
        for _ in range(3):
            files.read(b"f", lambda b: None)
        files.read(Fault("read", "EIO", "/w/f3"), lambda b: None, "verify")
        for _ in range(4):
            records.read(b"r", lambda b: None)
        records.read(Fault("read", "EIO", "/w/log"), lambda b: None, "verify")
        held = held_of(store)
        got.append(
            (
                error(outcome({}, held, [], frozenset())),
                fold([], held, frozenset(), None),
            )
        )
    tail = (
        "verify faults: read EIO 2, first verify: read of /w/f3 raised EIO; 3 of 4 "
        "files, 4 of 5 records checked"
    )
    checked = SemanticsCheck(
        property="atomic_replace",
        promised=False,
        checked=7,
        violations=0,
        example=None,
        faults={"read EIO": 2},
    )
    assert got == [
        (("scenario_error", tail, 0, None), []),
        (("scenario_error", tail, 0, None), [checked]),
    ]


def test_a_lower_ranks_faults_or_timeout_lead_a_higher_ranks_raise() -> None:
    """A rank's faults and its timed-out check order by rank with the raised
    failures, so rank 0's unread read, with no raise, leads rank 1's raised
    `scenario_error`, as base's verify raised it, and so does rank 0's promised
    check whose only event timed out. Rank 0's raised failure leads rank 1's
    faults."""
    faulted = Store()
    faulted._add("verify", "read", None, "", "", n=0)
    faulted._add(
        "verify", "unread", None, "read EIO", "verify: read of /w/c raised EIO"
    )
    late = Store()
    late._add("verify", "judged", "visible_within_timeout", "", "", n=0)
    late._add("verify", "late", "visible_within_timeout", "", "poll 0 saw nothing")
    boom = failure("scenario_error", "boom", None)
    promises: frozenset[Property] = frozenset({"visible_within_timeout"})
    cases = [
        ({1: boom}, held_of(faulted)),
        ({1: boom}, held_of(late)),
        ({0: boom}, held_of(Store(), faulted)),
    ]
    assert [error(outcome(f, held, [], promises)) for f, held in cases] == [
        (
            "scenario_error",
            (
                "verify faults: read EIO 1, first verify: read of /w/c raised EIO; 0 "
                "of 1 files checked; rank 1 also failed, scenario_error: boom"
            ),
            0,
            None,
        ),
        (
            "scenario_error",
            (
                "visible_within_timeout inconclusive, 1 of 1 timed out, first poll 0 "
                "saw nothing; rank 1 also failed, scenario_error: boom"
            ),
            0,
            None,
        ),
        (
            "scenario_error",
            (
                "boom; rank 1 also failed, scenario_error: verify faults: read EIO 1, "
                "first verify: read of /w/c raised EIO; 0 of 1 files checked"
            ),
            0,
            None,
        ),
    ]


def test_the_first_finding_of_the_lowest_holder_leads() -> None:
    """Rank 1 holds its own wrong data, or its own promised violation, after a
    check it registered first, and rank 2 holds one that names rank 1 as its
    first finding. Rank 1's own words lead, the first that its lowest holder
    recorded, though rank 2's came first among rank 2's findings."""
    got = []
    defects: list[tuple[Kind, Property | None]] = [
        ("wrong", None),
        ("violation", "atomic_replace"),
    ]
    for kind, prop in defects:
        one = Store()
        one._add("verify", "judged", prop, "", "", n=1)
        one._add("verify", kind, prop, "", "rank 1 read bad bytes")
        two = Store()
        two._add("verify", kind, prop, "", "rank 2 saw rank 1's bad bytes", rank=1)
        held = held_of(Store(), one, two)
        got.append(error(outcome({}, held, [], frozenset({"atomic_replace"}))))
    assert got == [
        (
            "verify_mismatch",
            (
                "rank 1 read bad bytes; rank 1 also failed, verify_mismatch: rank 2 "
                "saw rank 1's bad bytes"
            ),
            1,
            None,
        ),
        (
            "verify_mismatch",
            "atomic_replace violated 2 of 2, first rank 1 read bad bytes",
            1,
            None,
        ),
    ]


def test_a_tallied_violation_takes_the_place_of_its_ranks_recorded_one() -> None:
    """A judge's tally that names rank 1 and rank 1's own recorded violation of the
    same promised property lead at the recorded violation's place, so the faults
    of its verify follow the check's words as one storage error with no `also
    failed`."""
    one = Store()
    one._add("verify", "judged", "atomic_replace", "", "", n=3)
    one._add("verify", "read", None, "", "", n=3)
    one._add("verify", "violation", "atomic_replace", "", "rank 1 read a torn file")
    words = "read of /w/c raised EIO"
    one._add("verify", "unjudged", "atomic_replace", "read EIO", words)
    one._add("verify", "unread", None, "read EIO", words)
    tallied: list[Tallied] = [
        (None, 1, Tally("atomic_replace", 4, 1, "rank 1 saw version 2 after 3"))
    ]
    promises: frozenset[Property] = frozenset({"atomic_replace"})
    assert error(outcome({}, held_of(Store(), one), tallied, promises)) == (
        "verify_mismatch",
        (
            "atomic_replace violated 2 of 7, first rank 1 saw version 2 after 3; "
            "verify faults: read EIO 1, first read of /w/c raised EIO; 3 of 4 files "
            "checked"
        ),
        1,
        None,
    )


def test_a_loss_whose_words_the_lead_holds_adds_no_note() -> None:
    """Rank 0's raised failure already names the lost rank in the loss's own words,
    so the loss adds no note after it."""
    gave_up = failure("scenario_error", "gave up: lost rank 2", 0)
    assert error(outcome({0: gave_up}, {}, [], frozenset(), LOST_2)) == (
        "scenario_error",
        "gave up: lost rank 2",
        0,
        None,
    )


def test_a_steps_faults_lead_as_scenario_error_and_a_phases_as_io_error() -> None:
    """Unexpected storage faults lead as `scenario_error` when a step of the runner
    met them, setup, verify, rank 0's judge, the work after verify, teardown, or
    a step that runs no scenario code, and as `io_error` when the phase `read`
    met them, worded `<stage> faults: ...`."""
    got = {}
    for stage in ("setup", "verify", "judge", "after_verify", "teardown", "", "read"):
        store = Store()
        store._add(stage, "unread", None, "read EIO", "read of /w/f raised EIO")
        got[stage] = error(outcome({}, held_of(store), [], frozenset()))
    kinds = {stage: e[0] for stage, e in got.items() if e is not None}
    assert (kinds, got["judge"]) == (
        {
            "setup": "scenario_error",
            "verify": "scenario_error",
            "judge": "scenario_error",
            "after_verify": "scenario_error",
            "teardown": "scenario_error",
            "": "scenario_error",
            "read": "io_error",
        },
        (
            "scenario_error",
            (
                "judge faults: read EIO 1, first read of /w/f raised EIO; 0 of 1 "
                "files checked"
            ),
            0,
            None,
        ),
    )


PROPS: list[Property | None] = [None, "atomic_replace", "close_to_open"]
KINDS: list[Kind] = [
    "wrong",
    "violation",
    "witnessed",
    "late",
    "judged",
    "unjudged",
    "read",
    "unread",
    "fault",
    "skipped",
]
READS: list[Kind] = ["read", "unread", "skipped"]
"""The kinds of a stage's reads, which name no property."""
MARKED: list[Property] = ["atomic_replace", "close_to_open"]
PASSES: list[Pass | None] = [None, "contended"]
WORDS = st.text("abc ", min_size=1, max_size=6)
"""Words of findings, raised failures, and tally examples, from one alphabet, so a
raised mismatch's words often hold a finding's."""


@functools.cache
def sampled(*values: Hashable) -> st.SearchStrategy[Any]:
    """`st.sampled_from(values)`, built once for each tuple of values."""
    return st.sampled_from(values)


def even(groups: Sequence[Sequence[Any]]) -> list[Any]:
    """Return the values of `groups`, each group repeated to one length, so that
    each group makes up an equal share of the values."""
    size = math.lcm(*map(len, groups))
    return [x for g in groups for x in [*g] * (size // len(g))]


ANY_RANK: list[int | None] = even([[None], range(4)])
"""None for half of its values, else each of the 4 ranks for an eighth."""

PLACES = st.sampled_from(
    [
        (rank, pass_, stage, other)
        for rank in range(4)
        for pass_ in PASSES
        for stage in ("setup", "read", "verify", "judge")
        for other in (None, *(r for r in range(4) if r != rank))
    ]
)
"""The rank, pass, and stage of a finding, and the other rank it is kept for or
None, all in one draw, which keeps the draws of a store few."""


@functools.cache
def shapes(defects: bool) -> st.SearchStrategy[tuple[Kind, Property | None, int]]:
    """Draw the kind, property, and count of a finding in one draw: any kind, with
    wrong data and violations only when `defects`, no property for wrong data or
    a read, `atomic_replace` for a violation, witness, or late finding that would
    have none, and a count of 1 to 3, or 0 to 3 for a `judged` finding or a
    `read`. Each kind makes up an equal share of the values."""
    defect = ("wrong", "violation", "witnessed")
    groups = []
    for kind in KINDS:
        if kind in defect and not defects:
            continue
        group = []
        for prop in [None] if kind in ("wrong", *READS) else PROPS:
            if kind in ("violation", "witnessed", "late") and prop is None:
                prop = "atomic_replace"
            low = 0 if kind in ("judged", "read") else 1
            group += [(kind, prop, n) for n in range(low, 4)]
        groups.append(group)
    return st.sampled_from(even(groups))


MARK_KINDS: list[Kind] = ["promised", "unpromised"]
MARKS: st.SearchStrategy[tuple[int, str, Kind, Property]] = st.sampled_from(
    list(itertools.product(range(4), ("setup", "read", "verify"), MARK_KINDS, MARKED))
)
"""The rank, stage, kind, and property of a mark, in one draw."""


@st.composite
def stores(draw: st.DrawFn, defects: bool = True) -> list[Store]:
    """Draw the stores of 4 ranks, each with a few findings of any kind in either
    pass, some of them kept for another rank, as a caught mismatch that names it
    is, and marks of a property promised or not, with wrong data and violations
    only when `defects`. Each store holds only what the code records: a read of
    a stage, of no property, and a finding of a property beside a `judged`
    finding of it, as every `Check` records one when it is made, unless the
    finding is a `witnessed` violation, which `witness` records beside its own
    `promised` or `unpromised` mark."""
    out = [Store() for _ in range(4)]
    detail = {"unjudged": "stat ENOENT", "unread": "read EIO", "fault": "close EIO"}
    for _ in range(draw(st.integers(0, 8))):
        rank, pass_, stage, other = draw(PLACES)
        kind, prop, n = draw(shapes(defects))
        store = out[rank]
        store._pass = pass_
        words = draw(WORDS)
        store._add(stage, kind, prop, detail.get(kind, ""), words, n=n, rank=other)
        if prop is None or kind == "judged":
            continue
        if kind == "witnessed":
            store._add("read", draw(sampled(*MARK_KINDS)), prop, "", "", n=0)
        else:
            store._add("read", "judged", prop, "", "", n=0)
    for _ in range(draw(st.integers(0, 2))):
        rank, stage, kind, prop = draw(MARKS)
        out[rank]._add(stage, kind, prop, "", "", n=0)
    return out


def raised(kinds: Sequence[str]) -> st.SearchStrategy[dict[int, Failure]]:
    """Draw each rank's raised failure, of one of `kinds`, naming any rank or
    none, with its kind, rank, and capability in one draw."""
    shape = sampled(*itertools.product(kinds, ANY_RANK, (None, "reflink")))
    return st.dictionaries(
        st.integers(0, 3),
        st.builds(lambda k, words: failure(k[0], words, k[1], k[2]), shape, WORDS),
        max_size=4,
    )


FAILED = ["io_error", "scenario_error", "missing_dependency", "internal", "rank_lost"]
"""The raised failures that are no wrong data."""

ANY_FAILED = raised([*FAILED, "verify_mismatch"])


def tallies(defects: bool = True) -> st.SearchStrategy[list[Tallied]]:
    """Draw up to 3 tallies of rank 0's judges, in either pass, naming any rank or
    none, with violations only when `defects`, each a `Tally` or, as one kept in
    the teardown stage, a `TeardownTally`, with its pass, rank, property, and
    checked, violation, and timed-out counts in one draw."""
    Shape = tuple[Pass | None, int | None, Property, int, int, int, bool]

    def kept(drawn: tuple[Shape, str | None, dict[str, int]]) -> Tallied:
        (pass_, rank, prop, checked, violations, timed_out, torn), words, faults = drawn
        t = Tally(prop, checked, violations, words, timed_out, faults, {}, {})
        return pass_, rank, TeardownTally(*t) if torn else t

    shape = sampled(
        *itertools.product(
            PASSES,
            ANY_RANK,
            ("atomic_replace", "close_to_open"),
            range(5),
            range(3 if defects else 1),
            range(3),
            (False, True),
        )
    )
    return st.lists(
        st.tuples(
            shape,
            st.none() | WORDS,
            st.dictionaries(
                st.sampled_from(["read EIO", "stat ESTALE"]), st.integers(1, 2)
            ),
        ).map(kept),
        max_size=3,
    )


TALLIES = tallies()
"""`tallies()`, built once for the composites that draw it."""
promise_sets: st.SearchStrategy[frozenset[Property]] = st.frozensets(
    st.sampled_from(["atomic_replace", "close_to_open"])
)
losses = st.sampled_from([None, LOST_2, MISMATCHED])


def merged(docs: Sequence[tuple[int, StoreDoc]]) -> Held:
    held: Held = {}
    for rank, doc in docs:
        merge(held, rank, doc)
    return held


@pytest.mark.integration
@given(
    stores(),
    ANY_FAILED,
    losses,
    tallies(),
    promise_sets,
    st.randoms(use_true_random=True),
)
def test_outcome_ignores_the_order_and_the_repeats_of_its_inputs(
    ranks: list[Store],
    failures: dict[int, Failure],
    loss: Failure | None,
    tallied: list[Tallied],
    promises: frozenset[Property],
    rnd: random.Random,
) -> None:
    """The same docs merged in any order, each any number of times, an older doc
    of a store among them, and the same failures in any order give the same
    outcome and the same checks of each pass, whatever the mounts promise and the
    marks decide. Its 100 examples under the default profile take over 2 s on CI, so
    it runs with the integration tests rather than with fewer examples."""
    docs = [(r, sent(s)) for r, s in enumerate(ranks)]
    shuffled = [*docs, *docs, *((r, d[: len(d) // 2]) for r, d in docs)]
    rnd.shuffle(shuffled)
    keys = list(failures)
    rnd.shuffle(keys)
    a, b = merged(docs), merged(shuffled)
    again = {k: failures[k] for k in keys}
    assert (
        outcome(failures, a, tallied, promises, loss),
        [fold(tallied, a, promises, p) for p in PASSES],
    ) == (
        outcome(again, b, tallied, promises, loss),
        [fold(tallied, b, promises, p) for p in PASSES],
    )


def promised(held: Held, prop: Property | None, promises: frozenset[Property]) -> bool:
    """Return whether `prop` is promised: a `promised` mark names it, or
    `promises` holds it and no `unpromised` mark names it or a check judged it."""
    kinds = {f.kind for _, _, f in held if f.prop == prop}
    kept = "unpromised" not in kinds or "judged" in kinds
    return "promised" in kinds or (prop in promises and kept)


def lowest_defect(
    held: Held,
    failures: dict[int, Failure],
    tallied: list[Tallied],
    promises: frozenset[Property],
) -> int | None:
    """Return the lowest rank that holds wrong data or a promised violation: a
    `wrong` finding, a raised mismatch of the rank it names, else the rank that
    raised it, or a violation of a property that is `promised`, recorded,
    witnessed, or tallied, where a tally that names no rank counts as rank 0's."""
    ranks = [r for r, _, f in held if f.kind == "wrong"]
    broke = ("violation", "witnessed")
    ranks += [
        r for r, _, f in held if f.kind in broke and promised(held, f.prop, promises)
    ]
    ranks += [
        r or 0
        for _, r, t in tallied
        if t.violations and promised(held, t.property, promises)
    ]
    ranks += [
        r if f.rank is None else f.rank
        for r, f in failures.items()
        if f.kind is ErrorKind.VERIFY_MISMATCH
    ]
    return min(ranks, default=None)


@pytest.mark.integration
@given(stores(), ANY_FAILED, losses, st.integers(0, 3), tallies(), promise_sets)
def test_wrong_data_always_leads(
    ranks: list[Store],
    failures: dict[int, Failure],
    loss: Failure | None,
    rank: int,
    tallied: list[Tallied],
    promises: frozenset[Property],
) -> None:
    """Whatever else failed, a rank's wrong data makes the outcome a
    `verify_mismatch` of the lowest rank that holds wrong data or a promised
    violation. Its 100 examples under the default profile take over 2 s on CI, so it
    runs with the integration tests rather than with fewer examples."""
    ranks[rank]._add("verify", "wrong", None, "", "f0 differs from its payload")
    held = merged([(r, sent(s)) for r, s in enumerate(ranks)])
    got = outcome(failures, held, tallied, promises, loss)
    assert (got is not None and got.kind, got and got.rank) == (
        ErrorKind.VERIFY_MISMATCH,
        lowest_defect(held, failures, tallied, promises),
    )


@pytest.mark.integration
@given(stores(defects=False), raised(FAILED), losses, tallies(defects=False))
def test_no_wrong_data_is_invented(
    ranks: list[Store],
    failures: dict[int, Failure],
    loss: Failure | None,
    tallied: list[Tallied],
) -> None:
    """Judged and skipped reads, timeouts, and faults, whether expected or not,
    and checks that counted no violation, never make a `verify_mismatch`, so
    unread data never invents a defect. Its 100 examples under the default profile
    take over 2 s on CI, so it runs with the integration tests rather than with fewer
    examples."""
    held = merged([(r, sent(s)) for r, s in enumerate(ranks)])
    promises: frozenset[Property] = frozenset({"atomic_replace", "close_to_open"})
    got = outcome(failures, held, tallied, promises, loss)
    assert got is None or got.kind is not ErrorKind.VERIFY_MISMATCH


def rank0_holds(
    *findings: tuple[str, Kind, Property | None, str, str, int],
) -> list[Store]:
    """Return the stores of 4 ranks whose rank 0 holds `findings`, each the
    arguments of one `Store._add`."""
    zero = Store()
    for stage, kind, prop, detail, words, n in findings:
        zero._add(stage, kind, prop, detail, words, n)
    return [zero, Store(), Store(), Store()]


@st.composite
def marked_tallies(draw: st.DrawFn) -> tuple[list[Tallied], Store]:
    """Draw `tallies()` and a store of rank 0 that holds a mark of each tally's
    property, `promised` or `unpromised`, in the tally's pass, as
    `support.custody.record_semantics` records one beside each tally it keeps."""
    tallied = draw(TALLIES)
    marks = Store()
    for pass_, _, t in tallied:
        marks._pass = pass_
        mark: Kind = draw(sampled("promised", "unpromised"))
        marks._add("verify", mark, t.property, "", "", n=0)
    return tallied, marks


@pytest.mark.integration
@given(stores(), ANY_FAILED, stores(), marked_tallies(), promise_sets)
@example(
    ranks=rank0_holds(
        ("verify", "judged", "atomic_replace", "", "", 1),
        ("verify", "violation", "atomic_replace", "", "read bad bytes", 1),
    ),
    failures={},
    more=rank0_holds(("verify", "unpromised", "atomic_replace", "", "", 0)),
    kept=([], Store()),
    promises=frozenset({"atomic_replace"}),
)
def test_more_findings_never_take_back_a_mismatch(
    ranks: list[Store],
    failures: dict[int, Failure],
    more: list[Store],
    kept: tuple[list[Tallied], Store],
    promises: frozenset[Property],
) -> None:
    """Rank 0 merging more docs, later ones of the same stores or of other holders,
    with findings and marks of either kind, never turns a `verify_mismatch`
    outcome into another kind, whatever the mounts promise. Each tally comes with
    its own mark in rank 0's doc, as `support.custody.record_semantics` keeps it,
    since a mark is a scenario's own decision, so a later `unpromised` mark takes
    a property that no `Check` judged out of what the mounts promise
    (`verdict._promised`). Its 100 examples under the default profile take over 2 s
    on CI, so it runs with the integration tests rather than with fewer examples."""
    tallied, marks = kept
    docs = [(r, sent(s)) for r, s in enumerate(ranks)] + [(0, sent(marks))]
    before = outcome(failures, merged(docs), tallied, promises)
    named = [(r, [[(r + 1) % 4, *e[1:]] for e in sent(s)]) for r, s in enumerate(more)]
    after = outcome(failures, merged([*docs, *named]), tallied, promises)
    if before is not None and before.kind is ErrorKind.VERIFY_MISMATCH:
        assert after is not None and after.kind is ErrorKind.VERIFY_MISMATCH


@pytest.mark.integration
@given(stores(), ANY_FAILED, tallies(), promise_sets)
@example(
    ranks=rank0_holds(("read", "wrong", None, "", "f0 differs", 1)),
    failures={
        0: failure(
            "io_error",
            "close of fd 9 raised EBADF; rank 2 also failed, rank_lost: lost rank 2",
            0,
        )
    },
    tallied=[],
    promises=frozenset(),
)
@example(
    ranks=rank0_holds(),
    failures={},
    tallied=[
        (
            None,
            None,
            TeardownTally("atomic_replace", 1, 0, "poll 0 saw nothing", timed_out=1),
        )
    ],
    promises=frozenset({"atomic_replace"}),
)
@example(
    ranks=rank0_holds(),
    failures={},
    tallied=[(None, 1, TeardownTally("atomic_replace", 0, 0, None, timed_out=1))],
    promises=frozenset({"atomic_replace"}),
)
@example(
    ranks=rank0_holds(),
    failures={},
    tallied=[
        (None, 2, TeardownTally("atomic_replace", 0, 0, None, timed_out=1)),
        (None, 1, TeardownTally("atomic_replace", 0, 0, None, timed_out=1)),
    ],
    promises=frozenset({"atomic_replace"}),
)
@example(
    ranks=rank0_holds(("setup", "promised", "close_to_open", "", "", 0)),
    failures={},
    tallied=[(None, 1, TeardownTally("close_to_open", 0, 0, None, timed_out=1))],
    promises=frozenset(),
)
def test_a_loss_follows_whatever_else_failed(
    ranks: list[Store],
    failures: dict[int, Failure],
    tallied: list[Tallied],
    promises: frozenset[Property],
) -> None:
    """A lost rank leads when nothing else failed, or when only promised checks did
    whose events timed out only in the teardown stage, as a judge's tally kept
    there, which then follow it as notes, each in the words of its folded check
    and as a failure of the lowest rank of a tally of that check that timed out,
    0 for a tally that names none. Otherwise the outcome keeps its lead's kind,
    rank, and capability, and the loss is its last note, unless the words already
    name it, as a rank's failure that met the loss in deferred work names it. Its 100
    examples under the default profile take over 2 s on CI, so it runs with the
    integration tests rather than with fewer examples."""
    held = merged([(r, sent(s)) for r, s in enumerate(ranks)])
    without = outcome(failures, held, tallied, promises)
    got = outcome(failures, held, tallied, promises, LOST_2)
    # A tally of the teardown stage that counted no violation fails no run before
    # that stage, so `early` keeps what failed before it.
    early = [
        t for t in tallied if not isinstance(t[2], TeardownTally) or t[2].violations
    ]
    if outcome(failures, held, early, promises) is None:
        torn: set[str] = set()
        for pass_ in PASSES:
            for check in fold(tallied, held, promises, pass_):
                if not check.promised or not check.timed_out:
                    continue
                rank = min(
                    r or 0
                    for p, r, t in tallied
                    if p == pass_ and t.property == check.property and t.timed_out > 0
                )
                torn.add(
                    f"rank {rank} also failed, scenario_error: "
                    f"{check.property} inconclusive, {check.timed_out} of "
                    f"{check.checked} timed out, first {check.example}"
                )
        assert got is not None
        lead, *notes = got.message.split("; ")
        assert (got.kind.value, lead, sorted(notes), got.rank, got.capability) == (
            "rank_lost",
            "lost rank 2",
            sorted(torn),
            2,
            None,
        )
        return
    assert without is not None
    note = "; rank 2 also failed, rank_lost: lost rank 2"
    tail = "" if note[2:] in without.message else note
    want = (
        without.kind.value,
        f"{without.message}{tail}",
        without.rank,
        without.capability,
    )
    assert error(got) == want


@given(stores(), ANY_FAILED, promise_sets)
@example(
    ranks=rank0_holds(
        ("setup", "read", None, "", "", 1),
        ("setup", "wrong", None, "", "rank 0 read bad bytes", 1),
        ("setup", "unread", None, "read EIO", "read of f9 raised EIO", 1),
    ),
    failures={1: failure("scenario_error", "[Errno 5] planted: 'x'", 1)},
    promises=frozenset(),
)
def test_an_outcome_that_every_rank_raised_decides_itself(
    ranks: list[Store], failures: dict[int, Failure], promises: frozenset[Property]
) -> None:
    """An outcome that names every item it follows, given back as every rank's
    raised failure, is the outcome again: the words of the lead's own faults
    already in its words follow it no second time, nor does any note."""
    held = merged([(r, sent(s)) for r, s in enumerate(ranks)])
    first = outcome(failures, held, [], promises)
    assume(first is not None and "more failed otherwise" not in first.message)
    assert first is not None
    again = outcome(dict.fromkeys(range(4), first), held, [], promises)
    assert error(again) == error(first)
