# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The settlement of a rank's custody, how far the rank knows how its run ended.
It is active until the rank meets a loss or the end of the run, which ends it with
no failure told, or until an agreement tells a failure. From then on it holds
every failure told, the one the rank decides from, and what the rank held and
tallied when that one was told: the first failure on rank 0 and the last on any
other rank (`_Custody.settle`, `_Custody.end`)."""

import pytest

from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo
from prism_bench.runner import _Custody, _Outcome, _Told
from prism_bench.scenarios.base import Store
from prism_bench.verdict import Finding, Kept, Tally

A = ErrorInfo(kind=ErrorKind.IO_ERROR, message="rank 1 read EIO", rank=1)
B = ErrorInfo(kind=ErrorKind.IO_ERROR, message="rank 1 close EIO", rank=1)
F = ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message="rank 1 failed", rank=1)
G = ErrorInfo(kind=ErrorKind.IO_ERROR, message="rank 2 failed", rank=2)
WRONG = Finding(None, "verify", "wrong", None, "")
"""The finding that `Store._add("verify", "wrong", None, "", ...)` counts."""


def wrong_store() -> Store:
    """Return a store that holds one finding of wrong data and no tally."""
    store = Store()
    store._add("verify", "wrong", None, "", "f1 differs")
    return store


def grow(store: Store) -> None:
    """Count the wrong data of `store` once more and keep one tally there."""
    store._add("verify", "wrong", None, "", "f1 differs")
    store._tally(Tally("atomic_replace", 1, 0, None), None)


def test_a_loss_before_any_agreement_ends_custody_and_keeps_no_later_failure() -> None:
    """A rank's own failure joins `failed` while its custody is active. Once a loss
    ends the custody with no failure told, a later failure of the rank neither
    replaces it nor is owned, since `_close` carries that failure in
    `_Ending.torn`."""
    custody = _Custody()
    step = _Outcome(1, custody)
    custody.keep(1, A)
    custody.end()
    custody.keep(1, B, step)
    custody.keep(1, B)
    assert (custody.settlement, custody.failed, custody.own, custody.told) == (
        "ended",
        {1: A},
        {},
        (),
    )


def test_a_loss_after_an_agreement_keeps_the_told_and_owns_later_failures() -> None:
    """An agreement on rank 1 tells F with what rank 1 held then. A loss after it
    keeps that settlement, and a later failure of a step of the rank is owned
    under that step, not kept in `failed`."""
    custody = _Custody()
    step = _Outcome(1, custody)
    custody.settle(1, F, wrong_store())
    custody.end()
    custody.keep(1, B, step)
    custody.keep(1, B)
    told = _Told(F, (), F, {(1, 1, WRONG): Kept(1, "f1 differs")}, 0)
    assert (custody.settlement, custody.failed, custody.own, custody.told) == (
        told,
        {},
        {step: (B, False)},
        (F,),
    )


def test_rank_0_decides_from_the_first_failure_told_with_what_it_held_then() -> None:
    """Rank 0 holds what every agreement carried, so it decides from the first
    failure told, with what it held and tallied then, however its store grew
    before a later agreement told G."""
    custody = _Custody()
    store = wrong_store()
    custody.settle(0, F, store)
    grow(store)
    custody.settle(0, G, store)
    held = {(0, 0, WRONG): Kept(1, "f1 differs")}
    assert (custody.settlement, custody.held) == (_Told(F, (G,), F, held, 0), held)


def test_rank_1_decides_from_the_last_failure_told_with_what_it_held_then() -> None:
    """Any rank but 0 decides from the last failure told, which rank 0 decided from
    all it held then, with what this rank held and tallied when it was told G."""
    custody = _Custody()
    store = wrong_store()
    custody.settle(1, F, store)
    grow(store)
    custody.settle(1, G, store)
    held = {(1, 1, WRONG): Kept(2, "f1 differs")}
    assert (custody.settlement, custody.held) == (_Told(F, (G,), G, held, 1), held)


def test_a_told_failure_kept_again_is_not_owned() -> None:
    """A step's agreed failure that the rank raises again is told already, so
    the rank's custody owns nothing for it."""
    custody = _Custody()
    step = _Outcome(1, custody)
    custody.settle(1, F, Store())
    custody.keep(1, F, step)
    assert (custody.settlement, custody.own) == (_Told(F, (), F, {}, 0), {})


def test_end_never_undoes_a_settlement_and_an_agreement_after_it_settles() -> None:
    """Ending twice leaves custody ended, and ending a settlement leaves it as it
    was. An agreement after the end still tells its failure with what the rank
    held then."""
    ended = _Custody()
    ended.end()
    ended.end()
    settled = _Custody()
    settled.settle(1, F, Store())
    settled.end()
    late = _Custody()
    late.end()
    late.settle(1, F, wrong_store())
    told = _Told(F, (), F, {(1, 1, WRONG): Kept(1, "f1 differs")}, 0)
    assert (ended.settlement, settled.settlement, late.settlement) == (
        "ended",
        _Told(F, (), F, {}, 0),
        told,
    )


def test_a_told_settlement_holds_at_least_one_failure() -> None:
    """A `_Told` takes its first failure apart from the later ones, so a settlement
    that an agreement told holds at least one. A `_Told` built from an empty
    sequence of failures fails mypy --strict, which the ignore states and which
    fails on the ignore once that call type-checks, and fails its constructor."""
    with pytest.raises(TypeError):
        _Told((), F, {}, 0)  # type: ignore[call-arg]
    assert _Told(F, (), F, {}, 0).failures == (F,)
