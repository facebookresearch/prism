# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every `ErrorKind` maps to its exit code, each `PrismError` subclass accepts
only kinds of its own exit code, and `strongest` picks the error that leads
several by one rule."""

import pytest

from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    ScenarioError,
    StepFailed,
    UsageError,
    VerifyMismatch,
    error_words,
    strongest,
)
from prism_bench.record import ErrorInfo


def test_exit_code_table() -> None:
    assert len(ErrorKind) == 17
    assert {k.value: k.exit_code for k in ErrorKind} == {
        "usage": 2,
        "validation": 2,
        "unknown_scenario": 2,
        "context_conflict": 2,
        "missing_dependency": 3,
        "direct_io_unsupported": 3,
        "cache_not_cold": 3,
        "cache_not_warm": 3,
        "io_error": 4,
        "verify_mismatch": 4,
        "rank_lost": 4,
        "scenario_error": 4,
        "verdict_fail": 5,
        "verdict_inconclusive": 5,
        "selfcheck_out_of_band": 5,
        "selfcheck_inconclusive": 5,
        "internal": 70,
    }


def test_subclass_kind_guard() -> None:
    with pytest.raises(
        ValueError, match="UsageError takes exit 2 kinds, not 'io_error'"
    ):
        UsageError(ErrorKind.IO_ERROR, "x")
    err = ScenarioError(ErrorKind.RANK_LOST, "rank 3 lost", rank=3)
    assert (err.kind.exit_code, str(err), err.rank, err.details) == (
        4,
        "rank 3 lost",
        3,
        [],
    )


def test_verify_mismatch_kind() -> None:
    err = VerifyMismatch("byte 4096 differs")
    assert (err.kind.value, err.kind.exit_code) == ("verify_mismatch", 4)


def test_strongest_puts_a_mismatch_first() -> None:
    """The first `verify_mismatch` stands for every error, and each other error
    whose words it lacks follows it, after its rank when it names one."""
    first = strongest(
        [
            ScenarioError(ErrorKind.SCENARIO_ERROR, "read EIO", rank=0),
            VerifyMismatch("byte 7 differs"),
            OSError(5, "planted"),
            VerifyMismatch("byte 7"),
        ]
    )
    assert isinstance(first, VerifyMismatch)
    assert (first.kind.value, error_words(first)) == (
        "verify_mismatch",
        (
            "byte 7 differs; rank 0 also failed, scenario_error: read EIO; also "
            "failed, scenario_error: [Errno 5] planted"
        ),
    )
    assert strongest([]) is None


def _words(errors: list[Exception], limit: int | None = None) -> tuple[str, str]:
    first = strongest(errors, limit)
    assert first is not None
    kind = first.kind if isinstance(first, PrismError) else ErrorKind.SCENARIO_ERROR
    return kind.value, error_words(first)


def test_strongest_leads_by_one_rule() -> None:
    """Wrong data leads, then the first failure that is not a skip, a lost rank
    among them, then the first error, and every other error follows once as a
    note, the first `limit` of them when `limit` is set."""
    assert _words(
        [
            IoError("cannot read f0: EIO"),
            ScenarioError(ErrorKind.VERIFY_MISMATCH, "f1 differs", rank=1),
        ]
    ) == ("verify_mismatch", "f1 differs; also failed, io_error: cannot read f0: EIO")
    assert _words(
        [
            ScenarioError(ErrorKind.IO_ERROR, "cannot read f0: EIO", rank=0),
            ScenarioError(ErrorKind.VERIFY_MISMATCH, "f1 differs", rank=1),
        ]
    ) == (
        "verify_mismatch",
        "f1 differs; rank 0 also failed, io_error: cannot read f0: EIO",
    )
    assert _words(
        [RequirementMissing("no reflink", 0), IoError("cannot read f1: EIO")]
    ) == (
        "io_error",
        "cannot read f1: EIO; rank 0 also failed, missing_dependency: no reflink",
    )
    assert _words(
        [RequirementMissing("no reflink", 0), RequirementMissing("no fio", 1)]
    ) == (
        "missing_dependency",
        "no reflink; rank 1 also failed, missing_dependency: no fio",
    )
    assert _words(
        [
            RequirementMissing("no reflink", 1),
            ScenarioError(ErrorKind.RANK_LOST, "lost rank 2", 2),
        ]
    ) == (
        "rank_lost",
        "lost rank 2; rank 1 also failed, missing_dependency: no reflink",
    )
    assert _words(
        [
            ScenarioError(ErrorKind.RANK_LOST, "lost rank 2", 2),
            RequirementMissing("no reflink", 1),
        ]
    ) == (
        "rank_lost",
        "lost rank 2; rank 1 also failed, missing_dependency: no reflink",
    )
    assert _words(
        [
            ScenarioError(ErrorKind.RANK_LOST, "lost rank 2", 2),
            IoError("cannot read f1: EIO"),
        ]
    ) == (
        "rank_lost",
        "lost rank 2; also failed, io_error: cannot read f1: EIO",
    )
    assert _words(
        [
            IoError("cannot read f1: EIO"),
            ScenarioError(ErrorKind.RANK_LOST, "lost rank 2", 2),
        ]
    ) == (
        "io_error",
        "cannot read f1: EIO; rank 2 also failed, rank_lost: lost rank 2",
    )
    assert _words(
        [VerifyMismatch("f1 differs"), OSError(5, "planted"), OSError(5, "planted")]
    ) == (
        "verify_mismatch",
        "f1 differs; also failed, scenario_error: [Errno 5] planted",
    )
    assert _words(
        [ScenarioError(ErrorKind.SCENARIO_ERROR, f"e{r}", rank=r) for r in range(5)],
        limit=3,
    ) == (
        "scenario_error",
        (
            "e0; rank 1 also failed, scenario_error: e1; rank 2 also failed, "
            "scenario_error: e2; rank 3 also failed, scenario_error: e3; 1 more "
            "failed otherwise"
        ),
    )


def test_strongest_never_joins_a_steps_agreed_failure() -> None:
    """A step's agreed failure, which the step's agreement already carried, joins
    no other error's notes, so a close that failed beside it leads with its own
    words, and it leads only when no other error is there. Joined, the close
    would gain the agreed failure's words as a note."""
    agreed = ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message="agreed words", rank=1)
    picked = strongest([IoError("close of y raised EIO"), StepFailed(agreed)])
    alone = strongest([StepFailed(agreed)])
    assert picked is not None and alone is not None
    assert (_kind_words(picked), _kind_words(alone), alone.rank) == (
        ("io_error", "close of y raised EIO"),
        ("scenario_error", "agreed words"),
        1,
    )


def _kind_words(err: Exception) -> tuple[str, str]:
    kind = err.kind if isinstance(err, PrismError) else ErrorKind.SCENARIO_ERROR
    return kind.value, error_words(err)
