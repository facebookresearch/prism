# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one `Check` counts of a value that stands for several of its reads, and
of the reads it skipped, as `verdict.outcome` words a storage error and
`verdict.fold` folds a property's check."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
from support.custody import findings
from test_custody import one_rank

from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ErrorKind, PrismError
from prism_bench.record import SemanticsCheck
from prism_bench.scenarios.base import Check, Floor, RunContext
from prism_bench.storage.faults import CutRead, Fault, _cut, read_before
from prism_bench.verdict import Finding, Held, Kept, fold, merge, outcome


def context(tmp_path: Path) -> RunContext:
    clock = FakeClock()
    return RunContext(
        RankContext.resolve({}), LocalComm(), clock, clock.advance, tmp_path, "r1"
    )


def held(ctx: RunContext) -> Held:
    """Return what rank 0 holds of `ctx`'s store, as it reads it off the hub."""
    kept: Held = {}
    merge(kept, 0, json.loads(json.dumps(ctx.store.doc())))
    return kept


def words(ctx: RunContext) -> tuple[str, str] | None:
    """Return the kind and words of the record's error that `ctx`'s store gives."""
    got = outcome({}, held(ctx), [], frozenset())
    return None if got is None else (got.kind.value, got.message)


def holds(_: object) -> None:
    """Judge any value as holding."""


def torn(got: bytes) -> str | None:
    """Judge a value of one byte as a torn read."""
    return "torn" if len(got) == 1 else None


def listed(where: str, cut: bool) -> str | None:
    """Judge a listing of `where` as wrong when it showed an unexpected name."""
    return f"{where} holds an unexpected name" if cut else None


def test_floor_keeps_the_highest_value() -> None:
    """A lower value leaves the floor at the highest value it has seen."""
    assert Floor().see(0) is None
    floor = Floor(3)
    assert floor.see(2) == 3
    assert floor.see(3) is None
    assert floor.below(2) is True
    assert floor.below(3) is False
    assert floor.see(5) is None
    assert floor.see(4) == 5
    assert Floor(-1).see(-2) == -1


def test_a_cut_listing_counts_the_entries_it_showed_and_those_it_never_showed(
    tmp_path: Path,
) -> None:
    """One listing that a fault cut short counts once under its fault, the two
    entries it showed as judged, and the three it never showed as skipped, so the
    storage error reads `2 of 5`, not `listdir EIO 3` or `2 of 2`."""
    ctx = context(tmp_path)
    check = ctx.check("verify", unit="entries")
    check.met(Fault("listdir", "EIO", "/w/d"), "verify")
    check.read(False, lambda cut: listed("/w/d", cut), "verify", reads=2)
    check.skip(3)

    assert words(ctx) == (
        "scenario_error",
        (
            "verify faults: listdir EIO 1, first verify: listdir of /w/d raised "
            "EIO; 2 of 5 entries checked"
        ),
    )


def test_a_judgment_whose_reads_count_elsewhere_counts_none(tmp_path: Path) -> None:
    """A judgment of no read of its own, with `reads` 0, that finds wrong data
    leads with its words, and the faults of its stage follow with the reads that
    a fault left unread and those the check skipped in the total."""
    ctx = context(tmp_path)
    check = ctx.check("verify")
    check.read(Fault("stat", "EIO", "/w/f1"), holds, "verify")
    check.read(True, lambda cut: listed("/w/d", cut), "verify", reads=0)
    check.skip(4)

    assert words(ctx) == (
        "verify_mismatch",
        (
            "/w/d holds an unexpected name; verify faults: stat EIO 1, first "
            "verify: stat of /w/f1 raised EIO; 0 of 5 files checked"
        ),
    )


def test_skipped_reads_alone_fail_nothing(tmp_path: Path) -> None:
    """Reads a check skipped with no fault met fail nothing, a fault's skipped
    reads join its total, and a property's folded check counts neither as a
    fault nor as an event checked."""
    quiet, faulted = context(tmp_path / "q"), context(tmp_path / "f")
    calm = quiet.check("verify", unit="entries")
    calm.read(False, holds, reads=1)
    calm.skip(2)
    check = faulted.check("verify", "atomic_replace")
    check.read(Fault("read", "EIO", "/w/f"), holds, "verify")
    check.skip(2)

    assert (words(quiet), words(faulted)) == (
        None,
        (
            "scenario_error",
            (
                "verify faults: read EIO 1, first verify: read of /w/f raised EIO; "
                "0 of 3 files checked"
            ),
        ),
    )
    assert fold([], held(faulted), frozenset(), None) == [
        SemanticsCheck(
            property="atomic_replace",
            promised=False,
            checked=0,
            violations=0,
            example=None,
            faults={"read EIO": 1},
        )
    ]


@pytest.mark.parametrize(
    ("count", "kind"),
    [
        pytest.param(
            lambda check: check.read(False, holds, reads=-1), "read", id="reads"
        ),
        pytest.param(lambda check: check.skip(-1), "skipped", id="skipped"),
    ],
)
def test_a_count_below_zero_is_a_bug(
    tmp_path: Path, count: Callable[[Check], object], kind: str
) -> None:
    """A read or a skip that counts fewer than no reads is a bug in the scenario,
    exit 70, and the store keeps only the check's opening counts of no reads."""
    ctx = context(tmp_path)
    check = ctx.check("verify")

    with pytest.raises(PrismError) as raised:
        count(check)

    assert (raised.value.kind.value, str(raised.value), ctx.store.doc()) == (
        "internal",
        (
            f"cannot count -1 findings of {kind} in verify, since the counts of a "
            "store only grow"
        ),
        [
            [None, None, "verify", "judged", None, "", "files", "", 0, ""],
            [None, None, "verify", "read", None, "", "files", "", 0, ""],
        ],
    )


def test_a_read_that_two_checks_judge_counts_once(tmp_path: Path) -> None:
    """Two checks of one phase judge each of 6 update reads in one read: 3 hold,
    one is damaged, one raises ESTALE, which `no_estale` judges and the other
    check expects, and one raises EIO, which `no_estale` judges by its errno and
    the other check leaves unread. The storage error counts each read once, the
    EIO read unread and the ESTALE read judged, as `5 of 6 reads`, and each
    property's folded check keeps its own judgments."""
    ctx = context(tmp_path)
    estale = frozenset({"read ESTALE"})
    fresh = ctx.check("update", "no_estale", evidence=estale, unit="reads")
    whole = ctx.check("update", "atomic_replace", expected=estale, unit="reads")
    for got in (b"v1", b"v2", b"v3", b"v"):
        fresh.read(got, holds, also=[(whole, got, torn)])
    gone = Fault("read", "ESTALE", "/w/k0")
    fresh.read(gone, holds, "rank 0 op 4", also=[(whole, gone, holds)])
    cut = Fault("read", "EIO", "/w/k1")
    fresh.read("rank 0 op 5", holds, "rank 0 op 5", also=[(whole, cut, holds)])

    checks = fold([], held(ctx), frozenset(), None)
    assert (words(ctx), [(c.checked, c.violations, c.faults) for c in checks]) == (
        (
            "io_error",
            (
                "update faults: read EIO 1, first rank 0 op 5: read of /w/k1 raised "
                "EIO; 5 of 6 reads checked"
            ),
        ),
        [(6, 1, {}), (4, 1, {"read ESTALE": 1, "read EIO": 1})],
    )


def test_two_checks_never_count_reads_of_one_unit_in_one_stage(
    tmp_path: Path,
) -> None:
    """A read that two checks judge counts once only as one `read` with `also`,
    so a check that counts reads of a unit that another check counts in the same
    pass and stage, by a read or a skip, raises `internal` (exit 70) and counts
    nothing, whether it checks another property, the same property, or wrong
    data. Another unit, another stage, and a check that only meets a fault there
    count as before."""
    ctx = context(tmp_path)
    fresh = ctx.check("update", "no_estale", unit="reads")
    whole = ctx.check("update", "atomic_replace", unit="reads")
    fresh.read(b"v1", holds)
    whole.met(Fault("close", "EIO", "/w/k0"), "rank 0 op 0")
    ctx.check("update", "atomic_replace", unit="files").read(b"v2", holds)
    ctx.check("verify", "atomic_replace", unit="reads").read(b"v3", holds)
    ctx.check("verify").read(b"v4", holds)
    again = ctx.check("update", "no_estale", unit="reads")
    wrong = ctx.check("verify")
    refused = []
    counts: list[Callable[[], object]] = [
        lambda: whole.read(b"v5", holds),
        lambda: whole.skip(1),
        lambda: again.read(b"v6", holds),
        lambda: wrong.read(b"v7", holds),
        lambda: wrong.skip(1),
    ]
    for count in counts:
        with pytest.raises(PrismError) as raised:
            count()
        refused.append((raised.value.kind.value, str(raised.value)))

    also = ", where a read that several checks judge is one Check.read with also"
    other = (
        "a check of atomic_replace counts reads in update, which a check of "
        f"no_estale counts there{also}"
    )
    same = (
        "a check of no_estale counts reads in update, which a check of no_estale "
        f"counts there{also}"
    )
    wrong_data = (
        "a check of wrong data counts files in verify, which a check of wrong data "
        f"counts there{also}"
    )
    checks = fold([], held(ctx), frozenset(), None)
    assert (refused, words(ctx), [(c.property, c.checked) for c in checks]) == (
        [("internal", w) for w in (other, other, same, wrong_data, wrong_data)],
        (
            "io_error",
            (
                "update faults: close EIO 1, first rank 0 op 0: close of /w/k0 raised "
                "EIO; 1 of 1 reads, 1 of 1 files checked"
            ),
        ),
        [("no_estale", 1), ("atomic_replace", 2)],
    )


def test_one_check_counts_a_unit_only_within_one_process(tmp_path: Path) -> None:
    """Only one check counts the reads of a unit in a pass and stage within one
    process. A forked worker of `workers.Workers` counts in its own store, which
    sends `Store._delta` to its rank, and the rank adds it with `Store._add_doc`,
    which checks no owner. So a worker's check of `atomic_replace` adds its two
    reads of files in verify, one judged and one that EIO left unread, to the
    read that the rank's own check of wrong data counted there, `2 of 3 files`,
    where the same check made in the rank's own process raises `internal` (exit
    70) and counts nothing."""
    ctx = context(tmp_path)
    worker = context(tmp_path)
    ctx.check("verify").read(b"r0", holds)
    replace = worker.check("verify", "atomic_replace")
    replace.read(b"w0", holds)
    replace.read(Fault("read", "EIO", "/w/f1"), holds, "worker 0")
    with pytest.raises(PrismError) as raised:
        ctx.check("verify", "atomic_replace").read(b"r1", holds)
    ctx.store._add_doc(worker.store._delta())
    checks = fold([], held(ctx), frozenset(), None)
    assert (
        (raised.value.kind.value, str(raised.value)),
        words(ctx),
        [(c.property, c.checked) for c in checks],
    ) == (
        (
            "internal",
            (
                "a check of atomic_replace counts files in verify, which a check of "
                "wrong data counts there, where a read that several checks judge is "
                "one Check.read with also"
            ),
        ),
        (
            "scenario_error",
            (
                "verify faults: read EIO 1, first worker 0: read of /w/f1 raised EIO; "
                "2 of 3 files checked"
            ),
        ),
        [("atomic_replace", 1)],
    )


def test_a_planned_read_that_a_raise_kept_from_its_block_counts_as_skipped(
    tmp_path: Path,
) -> None:
    """A block that plans 3 trees of 2 files reads tree 0 whole, with a file
    beyond its plan that tree 0's own block found, then meets EIO on the first
    file of tree 1 and raises a bug before its second. The bug propagates, and the
    storage error counts the 3 reads of tree 0 as judged, the EIO as unread, and
    the file of tree 1 that the bug kept unread and the 2 files of tree 2 as
    skipped, `3 of 7`, the found file never cutting what the outer block skips. A
    block that ends without a raise skips nothing."""
    ctx = context(tmp_path)
    check = ctx.check("verify")
    with pytest.raises(RuntimeError, match="a bug"), check.planned(3 * 2):
        with check.planned(2):
            for got in (b"f0", b"f1", b"found"):
                check.read(got, holds, "verify")
        with check.planned(2):
            check.read(Fault("read", "EIO", "/w/t1/f0"), holds, "verify")
            raise RuntimeError("a bug")
    with check.planned(2):
        pass

    assert words(ctx) == (
        "scenario_error",
        (
            "verify faults: read EIO 1, first verify: read of /w/t1/f0 raised EIO; "
            "3 of 7 files checked"
        ),
    )


@pytest.mark.parametrize(
    ("got", "expected", "evidence", "answer", "may_call", "returned", "kept"),
    [
        pytest.param(
            _cut(Fault("read", "EIO", "/t/f"), b"ab"),
            frozenset(),
            frozenset(),
            "f holds ab",
            True,
            None,
            {
                Finding(None, "verify", "judged", None, ""): Kept(1, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
                Finding(None, "verify", "wrong", None, ""): Kept(
                    1, "f holds ab before read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                    1, "read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="wrong",
        ),
        pytest.param(
            _cut(Fault("read", "EIO", "/t/f"), b"ab"),
            frozenset(),
            frozenset(),
            None,
            True,
            None,
            {
                Finding(None, "verify", "judged", None, ""): Kept(0, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
                Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                    1, "read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="matches",
        ),
        pytest.param(
            _cut(Fault("read", "EIO", "/t/f"), b"ab"),
            frozenset({"read EIO"}),
            frozenset(),
            "f holds ab",
            True,
            None,
            {
                Finding(None, "verify", "judged", None, ""): Kept(1, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
                Finding(None, "verify", "wrong", None, ""): Kept(
                    1, "f holds ab before read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="expected",
        ),
        pytest.param(
            _cut(Fault("read", "EIO", "/t/f"), b"ab"),
            frozenset(),
            frozenset({"read EIO"}),
            None,
            False,
            None,
            {
                Finding(None, "verify", "judged", "atomic_replace", ""): Kept(1, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
                Finding(None, "verify", "violation", "atomic_replace", ""): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="evidence",
        ),
        pytest.param(
            _cut(Fault("read", "EIO", "/t/f"), b""),
            frozenset(),
            frozenset(),
            None,
            False,
            None,
            {
                Finding(None, "verify", "judged", None, ""): Kept(0, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
                Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                    1, "read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="empty",
        ),
        pytest.param(
            Fault("read", "EIO", "/t/f"),
            frozenset(),
            frozenset(),
            None,
            False,
            None,
            {
                Finding(None, "verify", "judged", None, ""): Kept(0, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
                Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                    1, "read of /t/f raised EIO"
                ),
                Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                    1, "read of /t/f raised EIO"
                ),
            },
            id="plain",
        ),
        pytest.param(
            b"abc",
            frozenset(),
            frozenset(),
            None,
            False,
            b"abc",
            {
                Finding(None, "verify", "judged", None, ""): Kept(1, ""),
                Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
            },
            id="whole",
        ),
    ],
)
def test_read_judges_cut_bytes(
    tmp_path: Path,
    got: bytes | Fault,
    expected: frozenset[str],
    evidence: frozenset[str],
    answer: str | None,
    may_call: bool,
    returned: bytes | None,
    kept: dict[Finding, Kept],
) -> None:
    """A prefix can prove a defect beside its fault, and a whole read uses its judge."""
    ctx = one_rank(tmp_path)
    check: Check = (
        ctx.check("verify", "atomic_replace", evidence=evidence, expected=expected)
        if evidence
        else ctx.check("verify", expected=expected)
    )

    def whole(data: bytes) -> None:
        assert (got, data) == (b"abc", b"abc")

    called = False

    def prefix(held: bytes) -> str | None:
        nonlocal called
        assert may_call and not called
        assert held == b"ab"
        called = True
        return answer

    use = None if isinstance(got, CutRead) and not got.held else prefix
    assert check.read(got, whole, prefix=use) == returned
    assert called is may_call
    assert findings(ctx.store) == (kept, {})


def test_read_refuses_untaken_cut_bytes(tmp_path: Path) -> None:
    """A cut read needs a prefix judge or a caller that takes the bytes first."""
    ctx = one_rank(tmp_path)
    check = ctx.check("verify")
    cut = _cut(Fault("read", "EIO", "/t/f"), b"ab")

    def judge(_: bytes) -> None:
        pytest.fail("the whole-read judge saw a fault")

    with pytest.raises(PrismError) as raised:
        check.read(cut, judge)
    assert (raised.value.kind, raised.value.kind.exit_code, str(raised.value)) == (
        ErrorKind.INTERNAL,
        70,
        (
            "a check of wrong data in verify got the bytes that a read of /t/f "
            "returned before EIO, with no prefix judge to judge them"
        ),
    )
    assert findings(ctx.store) == (
        {
            Finding(None, "verify", "judged", None, ""): Kept(0, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
        },
        {},
    )
    assert read_before(cut) == b"ab"
    assert check.read(cut, judge) is None
    assert findings(ctx.store) == (
        {
            Finding(None, "verify", "judged", None, ""): Kept(0, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
            Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                1, "read of /t/f raised EIO"
            ),
            Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                1, "read of /t/f raised EIO"
            ),
        },
        {},
    )


def test_read_takes_evidence_cut_bytes_without_prefix(tmp_path: Path) -> None:
    """A cut read whose key the check takes as evidence needs no prefix judge."""
    ctx = one_rank(tmp_path)
    check = ctx.check("verify", "atomic_replace", evidence=frozenset({"read EIO"}))
    cut = _cut(Fault("read", "EIO", "/t/f"), b"ab")

    def judge(_: bytes) -> None:
        pytest.fail("the whole-read judge saw a fault")

    assert check.read(cut, judge) is None
    assert findings(ctx.store) == (
        {
            Finding(None, "verify", "judged", "atomic_replace", ""): Kept(1, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
            Finding(None, "verify", "violation", "atomic_replace", ""): Kept(
                1, "read of /t/f raised EIO"
            ),
        },
        {},
    )


def test_read_judges_cut_bytes_in_its_own_check_alone(tmp_path: Path) -> None:
    """A check of `also` sees a cut read as its fault alone, since `prefix` judges
    the bytes in the calling check."""
    ctx = one_rank(tmp_path)
    check = ctx.check("verify")
    other = ctx.check("verify", "atomic_replace")
    cut = _cut(Fault("read", "EIO", "/t/f"), b"ab")
    calls: list[bytes] = []

    def judge(_: bytes) -> None:
        pytest.fail("the whole-read judge saw a fault")

    def prefix(held: bytes) -> str:
        calls.append(held)
        return "f holds ab"

    assert check.read(cut, judge, also=[(other, cut, judge)], prefix=prefix) is None
    assert calls == [b"ab"]
    assert findings(ctx.store) == (
        {
            Finding(None, "verify", "judged", None, ""): Kept(1, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(0, ""),
            Finding(None, "verify", "wrong", None, ""): Kept(
                1, "f holds ab before read of /t/f raised EIO"
            ),
            Finding(None, "verify", "unjudged", None, "read EIO"): Kept(
                1, "read of /t/f raised EIO"
            ),
            Finding(None, "verify", "unread", None, "read EIO", "files"): Kept(
                1, "read of /t/f raised EIO"
            ),
            Finding(None, "verify", "judged", "atomic_replace", ""): Kept(0, ""),
            Finding(None, "verify", "unjudged", "atomic_replace", "read EIO"): Kept(
                1, "read of /t/f raised EIO"
            ),
        },
        {},
    )


@pytest.mark.parametrize("raises", [False, True])
def test_read_keeps_primary_judgment(tmp_path: Path, raises: bool) -> None:
    """A later judge's error propagates with the first judgment and stage read kept."""
    ctx = one_rank(tmp_path)
    primary = ctx.check("verify")
    secondary = ctx.check("verify", "atomic_replace")

    def judge(_: bytes) -> None:
        if raises:
            raise OSError(5, "secondary judgment failed")

    also = [(secondary, b"ab", judge)]
    if raises:
        with pytest.raises(OSError) as raised:
            primary.read(b"ab", lambda _: "seeded content differs", also=also)
        assert raised.value.args == (5, "secondary judgment failed")
    else:
        assert (
            primary.read(b"ab", lambda _: "seeded content differs", also=also) == b"ab"
        )
    assert findings(ctx.store) == (
        {
            Finding(None, "verify", "judged", None, ""): Kept(1, ""),
            Finding(None, "verify", "read", None, "", "files"): Kept(1, ""),
            Finding(None, "verify", "judged", "atomic_replace", ""): Kept(
                0 if raises else 1, ""
            ),
            Finding(None, "verify", "wrong", None, ""): Kept(
                1, "seeded content differs"
            ),
        },
        {},
    )
