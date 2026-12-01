# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The POSIX checks of failed coord.lock records on the pages of `prism report
--out`, as a reader sees them under node's fake DOM: a benchmark whose every
record failed has no card, yet its Dossier and run page give each check's
property, counts, and example, from the records' `semantics` alone. The cases
cover a broken promise, an unpromised violation, a promised timeout, a skipped
record, good and failed repeats of one cell, and a failed attempt that a retry
superseded, beside a healthy card that keeps its numbers. Every record here is
synthetic."""

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from support import fake_dom
from support.catalog_fixtures import report
from support.node import needs_node
from support.records import T0, make_phase, make_record

from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.scenarios import load_scenario

pytestmark = needs_node

SECOND = 10**9
OVERLAP = "ranks 1 and 2 both held lock 0 (synthetic)"
BROKEN = SemanticsCheck(
    property="fcntl_exclusion", promised=True, checked=3, violations=1, example=OVERLAP
)
HELD = SemanticsCheck(
    property="fcntl_exclusion", promised=True, checked=5, violations=0, example=None
)


def lock(
    minute: int,
    checks: tuple[SemanticsCheck, ...],
    *,
    kind: ErrorKind | None = ErrorKind.VERIFY_MISMATCH,
    job: str = "lock-a",
    skipped: bool = False,
) -> RunRecord:
    """A coord.lock record of job `job` at 2 ranks on 2 nodes, 100 locked
    increments a rank, started `minute` minutes after T0: ok without `kind`,
    else failed, or skipped, with that error, holding `checks`."""
    start = T0 + timedelta(minutes=minute)
    status: Literal["ok", "failed", "skipped"] = (
        "ok" if kind is None else "skipped" if skipped else "failed"
    )
    r = make_record(
        make_phase(
            [(0, SECOND, 0, 100), (1, SECOND, 0, 100)], name="lock", started_at=start
        ),
        scenario="coord.lock",
        params={"lock_kind": "fcntl"},
        job_id=job,
        run_id=f"lock-{minute}",
        started_at=start,
        status=status,
        error=None if kind is None else ErrorInfo(kind=kind, message="no", rank=0),
        semantics=checks,
    )
    update: dict[str, Any] = {"workload": load_scenario("coord.lock").workload}
    if skipped:
        update |= {"phases": [], "semantics": []}
    return r.model_copy(update=update)


def walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict) and "tag" in node:
        yield node
        for kid in node["children"]:
            yield from walk(kid)


def text(node: Any) -> str:
    if "tag" not in node:
        return str(node["text"])
    return str(node["text"]) + "".join(text(k) for k in node["children"])


def classes(node: dict[str, Any]) -> list[str]:
    return str(node["attrs"].get("class", "")).split()


def dossier(out: Path) -> tuple[list[list[str]], list[str]]:
    """The coord.lock Dossier's check matrix rows and its notes, as drawn."""
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = list(walk(fake_dom.dom(page, "families", "?view=bench&b=coord.lock")))
    tables = [n for n in nodes if n["tag"] == "table" and "checks" in classes(n)]
    rows = [
        [text(c).strip() for c in tr["children"]]
        for t in tables
        for tr in walk(t)
        if tr["tag"] == "tr"
    ]
    notes = [text(n) for n in nodes if n["tag"] == "p"]
    return rows, notes


def example_notes(out: Path) -> list[str]:
    """The text of the example note under each coord.lock Dossier check matrix."""
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(fake_dom.dom(page, "families", "?view=bench&b=coord.lock"))
    return [text(n) for n in nodes if n["tag"] == "p" and "example" in classes(n)]


def run_page(out: Path, element: str) -> list[dict[str, Any]]:
    page = (out / "explorer" / "run.html").read_text()
    return list(walk(fake_dom.dom(page, element, "?run=a&b=coord.lock")))


def run_checks(out: Path) -> tuple[list[list[str]], list[str]]:
    """The run page's POSIX checks rows, without the header, and its notes."""
    nodes = run_page(out, "checks-view")
    rows = [[text(c) for c in tr["children"]] for tr in nodes if tr["tag"] == "tr"]
    return rows[1:], [text(n) for n in nodes if n["tag"] == "p"]


def answers(out: Path) -> list[str]:
    nodes = run_page(out, "answer-list")
    return [text(n) for n in nodes if n["tag"] == "li"]


def test_failed_only_promise_shows_property_counts_and_example(
    tmp_path: Path,
) -> None:
    """One failed record whose promised fcntl_exclusion broke 1 of 3 times: no
    card, yet the Dossier's matrix and its example note, and the run page's
    checks, example, and answer, give the property, the counts, and the
    example without a click."""
    out = report(tmp_path, a=[lock(0, (BROKEN,))])
    rows, notes = dossier(out)
    assert rows == [
        ["property", "a 2r·2n"],
        ["fcntl_exclusion", "✕ 1 / 3promised"],
    ]
    assert "failed: verify_mismatch at 2r·2n on a" in notes
    assert example_notes(out) == [f"a fcntl_exclusion at 2r·2n: {OVERLAP}"]
    checks, examples = run_checks(out)
    assert checks == [
        [
            "fcntl_exclusion",
            "2r·2n",
            "-",
            "yes",
            "✕ broken",
            "3",
            "1",
            "0",
            "-",
            "1 failed",
        ]
    ]
    assert examples == [f"fcntl_exclusion at 2r·2n: {OVERLAP}"]
    assert (
        "coord.lock: promise broken: fcntl_exclusion at 2r·2n, 1 of 3, in 1 failed run"
        in answers(out)
    )


def test_failed_only_dossier_reason_is_the_docs_example(tmp_path: Path) -> None:
    """One failed coord.lock record on scratch_b gives the Dossier's reason
    `failed: verify_mismatch at 2r·2n on scratch_b`, which docs/dashboards.md
    gives as its example."""
    out = report(tmp_path, scratch_b=[lock(0, (BROKEN,))])
    _, notes = dossier(out)
    assert "failed: verify_mismatch at 2r·2n on scratch_b" in notes
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert "`failed: verify_mismatch at 2r·2n on scratch_b`" in doc


def test_unpromised_violation_of_a_failed_run_reads_not_promised(
    tmp_path: Path,
) -> None:
    """A record that failed on an io_error, whose held fcntl_exclusion was
    promised and whose flock_exclusion broke 2 of 5 times without a promise."""
    flock = SemanticsCheck(
        property="flock_exclusion",
        promised=False,
        checked=5,
        violations=2,
        example="ranks 0 and 3 both held flock 0 (synthetic)",
    )
    out = report(tmp_path, a=[lock(0, (HELD, flock), kind=ErrorKind.IO_ERROR)])
    rows, notes = dossier(out)
    assert rows[1:] == [
        ["fcntl_exclusion", "✓ 0 / 5promised"],
        ["flock_exclusion", "ⓘ 2 / 5not promised"],
    ]
    assert (
        "a flock_exclusion at 2r·2n: ranks 0 and 3 both held flock 0 (synthetic)"
        in notes
    )
    checks, _ = run_checks(out)
    assert [r[:8] for r in checks] == [
        ["fcntl_exclusion", "2r·2n", "-", "yes", "✓ held", "5", "0", "0"],
        ["flock_exclusion", "2r·2n", "-", "no", "ⓘ not promised", "5", "2", "0"],
    ]
    assert (
        "coord.lock: violated, not promised: flock_exclusion at 2r·2n, 2 of 5, in 1 "
        "failed run"
    ) in answers(out)


def test_promised_timeout_of_a_failed_run_reads_inconclusive(tmp_path: Path) -> None:
    late = SemanticsCheck(
        property="excl_create",
        promised=True,
        checked=4,
        violations=0,
        timed_out=2,
        example="rank 2 waited past timeout_s for lock file 0 (synthetic)",
    )
    out = report(tmp_path, a=[lock(0, (late,))])
    rows, notes = dossier(out)
    assert rows[1:] == [
        [
            "excl_create",
            "! inconclusive · 0 / 4 · 2 timed outpromised",
        ]
    ]
    assert (
        "a excl_create at 2r·2n: rank 2 waited past timeout_s for lock file 0 "
        "(synthetic)"
    ) in notes
    checks, _ = run_checks(out)
    assert [r[3:8] for r in checks] == [["yes", "! inconclusive", "4", "0", "2"]]
    assert (
        "coord.lock: promise inconclusive: excl_create at 2r·2n, 0 of 4, 2 timed out, "
        "in 1 failed run"
    ) in answers(out)


def test_skipped_record_adds_no_check_beside_a_failed_one(tmp_path: Path) -> None:
    skipped = lock(1, (), kind=ErrorKind.MISSING_DEPENDENCY, job="lock-b", skipped=True)
    out = report(tmp_path, a=[skipped, lock(2, (BROKEN,))])
    rows, _ = dossier(out)
    assert rows[1:] == [["fcntl_exclusion", "✕ 1 / 3promised"]]
    checks, _ = run_checks(out)
    assert [r[5:] for r in checks] == [["3", "1", "0", "-", "1 failed"]]
    head = "coord.lock: no number, 1 of 2 repeats"
    assert answers(out)[1:] == [
        f"{head} failed (verify_mismatch) at 2r·2n: no",
        f"{head} skipped (missing_dependency) at 2r·2n: no",
        (
            "hazards on a: 1 promised violation (fcntl_exclusion 1 of 3); "
            "unpromised: none counted"
        ),
    ]


def test_skipped_only_benchmark_has_no_checks(tmp_path: Path) -> None:
    skipped = lock(1, (), kind=ErrorKind.MISSING_DEPENDENCY, skipped=True)
    out = report(tmp_path, a=[skipped])
    rows, notes = dossier(out)
    assert rows == []
    assert "skipped: no at 2r·2n on a" in notes
    nodes = run_page(out, "checks-view")
    assert [text(n) for n in nodes if n["tag"] == "p"] == [
        "This benchmark records no POSIX checks."
    ]


@pytest.mark.parametrize(
    ("records", "shown"),
    [
        ([lock(1, (), kind=ErrorKind.MISSING_DEPENDENCY, skipped=True)], False),
        ([lock(1, (BROKEN,))], True),
    ],
    ids=["no-checks", "a-broken-check"],
)
def test_checks_note_shows_only_under_rows(
    tmp_path: Path, records: list[RunRecord], shown: bool
) -> None:
    """The run page's note on how a POSIX checks row sums its records shows
    under a table of rows, and not under `This benchmark records no POSIX
    checks.`"""
    (note, *_) = run_page(report(tmp_path, a=records), "checks-note")
    assert ("hidden" not in note["attrs"]) is shown


@pytest.mark.parametrize(
    ("records", "cell", "status"),
    [
        (
            [lock(1, (HELD,), kind=None), lock(2, (BROKEN,), job="lock-b")],
            "✕ 1 / 8 · in 1 of 2 runspromised",
            "1 failed, 1 ok",
        ),
        (
            [lock(1, (BROKEN,)), lock(5, (HELD,), kind=None)],
            "✕ 1 / 8 · in 1 of 2 runs · in 1 superseded attemptpromised",
            "1 ok, 1 superseded",
        ),
    ],
    ids=["good-and-failed-repeats", "failed-attempt-then-retry"],
)
def test_card_counts_failed_checks_beside_its_numbers(
    tmp_path: Path, records: list[RunRecord], cell: str, status: str
) -> None:
    """Good and failed repeats of one cell, and a failed attempt that a retry of
    its job superseded: the card's matrix sums both records' checks and names
    the failed run, the run page counts each record by status, and the ok
    record's number still leads the answers, hollow for the kept defects of the
    failed record."""
    out = report(tmp_path, a=records)
    rows, notes = dossier(out)
    assert rows[1:] == [["fcntl_exclusion", cell]]
    assert f"a fcntl_exclusion at 2r·2n: {OVERLAP}" in notes
    checks, _ = run_checks(out)
    assert [r[5:] for r in checks] == [["8", "1", "0", "-", status]]
    assert answers(out)[0] == (
        "coord.lock: 200 updates/s at 2 ranks on 2 nodes, 1 repeat, hollow: "
        "fcntl_exclusion broken, verify mismatch, under 3 repeats"
    )


def test_healthy_card_keeps_its_matrix_and_no_example(tmp_path: Path) -> None:
    out = report(
        tmp_path, a=[lock(m, (HELD,), kind=None, job=f"lock-{m}") for m in range(3)]
    )
    rows, _ = dossier(out)
    assert rows[1:] == [["fcntl_exclusion", "✓ 0 / 15promised"]]
    assert example_notes(out) == [""]
    assert answers(out)[0] == (
        "coord.lock: 200 updates/s at 2 ranks on 2 nodes, 3 repeats, op latency p99 "
        "10.0 ms against p50 10.0 ms (1.00x)"
    )
