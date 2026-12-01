# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The append outcome counts over as many logs as the active hypothesis profile
draws: they sum to the violations of `check_append` on any log, and on a log that
only reorders the appended records they count exactly the records below their
rank's running maximum. The lock wait fields over as many contenders' ops keep
Jain's index within [1/n, 1], the starved within the contenders, and the median
wait within its bucket of the longest."""

from hypothesis import given
from hypothesis import strategies as st

from prism_bench.scenarios.coord import (
    WaitTally,
    _append_record,
    append_outcomes,
    check_append,
    lock_wait,
)

SIZE = 64
PATH = "/w/log"


@st.composite
def jobs(draw: st.DrawFn) -> tuple[list[int], int, list[tuple[int, int]]]:
    """Return each rank's appended count, the ranks per node, and every appended
    record in some order."""
    appended = draw(st.lists(st.integers(0, 6), min_size=1, max_size=4))
    per_node = draw(st.sampled_from([d for d in range(1, 5) if len(appended) % d == 0]))
    records = [(r, s) for r, count in enumerate(appended) for s in range(count)]
    return appended, per_node, draw(st.permutations(records))


@st.composite
def damaged(draw: st.DrawFn, records: list[tuple[int, int]]) -> bytes:
    """Return the log of `records` after a run of drops, duplicates, swaps, flipped
    bytes, foreign records, and at most one cut tail."""
    chunks = [_append_record(r, s, SIZE) for r, s in records]
    for _ in range(draw(st.integers(0, 6))):
        steps = ["drop", "dup", "swap", "flip", "foreign"] if chunks else ["foreign"]
        step = draw(st.sampled_from(steps))
        at = draw(st.integers(0, max(len(chunks) - 1, 0)))
        if step == "foreign":
            rank, seq = draw(st.integers(0, 5)), draw(st.integers(0, 8))
            chunks.insert(at, _append_record(rank, seq, SIZE))
        elif step == "drop":
            del chunks[at]
        elif step == "dup":
            chunks.insert(at, chunks[at])
        elif step == "swap":
            other = draw(st.integers(0, len(chunks) - 1))
            chunks[at], chunks[other] = chunks[other], chunks[at]
        else:
            chunk = bytearray(chunks[at])
            chunk[draw(st.integers(0, SIZE - 1))] ^= 0xFF
            chunks[at] = bytes(chunk)
    log = b"".join(chunks)
    return log[: len(log) - draw(st.integers(0, SIZE - 1))]


@given(st.data())
def test_outcomes_sum_to_violations(data: st.DataObject) -> None:
    appended, per_node, records = data.draw(jobs())
    log = data.draw(damaged(records))
    unsure = set(data.draw(st.lists(st.sampled_from(records)))) if records else set()
    unwritten = set(records[: data.draw(st.integers(0, 2))]) - unsure
    got = append_outcomes(SIZE, appended, log, unsure, unwritten, per_node, PATH)
    tally = check_append(SIZE, appended, log, PATH, unsure, unwritten)
    assert tally.violations == got.lost + got.torn + got.duplicated + got.foreign
    assert tally.checked == got.appended == sum(n.appended for n in got.by_node)
    assert sum(n.lost for n in got.by_node) == got.lost <= got.appended
    assert sum(n.torn for n in got.by_node) <= got.torn
    assert got.lost_share is None or 0 <= got.lost_share <= 1
    assert set(got.witness) == {
        kind
        for kind in ("lost", "torn", "duplicated", "out_of_order", "foreign")
        if getattr(got, kind)
    }


@given(jobs())
def test_out_of_order_counts_records_below_their_ranks_top(
    job: tuple[list[int], int, list[tuple[int, int]]],
) -> None:
    appended, per_node, records = job
    log = b"".join(_append_record(r, s, SIZE) for r, s in records)
    top: dict[int, int] = {}
    below = 0
    for rank, seq in records:
        below += seq < top.get(rank, -1)
        top[rank] = max(seq, top.get(rank, -1))
    got = append_outcomes(SIZE, appended, log, (), (), per_node, PATH)
    counts = (got.lost, got.torn, got.duplicated, got.foreign, got.out_of_order)
    assert counts == (0, 0, 0, 0, below)


_NS = st.integers(0, 10**11)


@given(
    st.lists(
        st.lists(st.tuples(_NS, _NS, _NS), min_size=1, max_size=6),
        min_size=1,
        max_size=6,
    )
)
def test_lock_wait_bounds(contenders: list[list[tuple[int, int, int]]]) -> None:
    docs = []
    for ops in contenders:
        tally, end = WaitTally(), 0
        for gap, wait, hold in ops:
            tally.add(end + gap + 1, wait, hold, "counter-0")
            end = tally.window_ns
        docs.append(tally.doc())
    got = lock_wait("x", docs)
    n = len(docs)
    assert 0 <= got.starved <= got.contenders == n
    assert n == 1 or 1 / n - 1e-12 <= (got.jain_fairness or 0) <= 1 + 1e-12
    assert (got.wait_p50_ns or 0) <= got.wait_max_ns * 33 / 32
