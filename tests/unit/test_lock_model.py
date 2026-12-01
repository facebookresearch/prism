# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The exhaustive small-model check of the `coord.lock` verdict, from
`support.lock_model`: two ranks run the real ops against an in-memory counter
file, every 8-byte transfer whole, short then completed at each split point, short
then failed with EIO, a pwrite that returns 0, or one that lands bytes it does not
report, under a lock that excludes and one that does not, in every interleaving
of their syscalls, each syscall one atomic step, and the real `judge_lock` judges
each end. A find is a true overlap when one of its calls ran while another rank
held the lock, or another rank took the lock between its calls. Another rank's
whole hold of the lock between the finder's lock call and its first read is an
overlap too, which the model does not count, so it can only call more counted
finds invented, never fewer.

Each family must keep these rules over every interleaving, with what is
provable or ambiguous taken from the interleavings that give the same record:

- `invented`: a counted find is a true overlap in every interleaving with its
  record, and a record that some interleaving gives with no overlap has no
  violation.
- `count`: the violations are the counted finds, one each, and the lost updates,
  which a record only has when each of its interleavings overlapped.
- `unkept`: a find is unjudged only when some op kept what it left in the slot.
- `overcautious`: no unjudged find is one that no interleaving with its record
  makes an overlap.
- `healthy`: under the lock that excludes, with no failed call, the check counts
  every op checked, with no violation and nothing unjudged.

`unproven`, a find that every interleaving of the small model makes an overlap
but that the check leaves unjudged, is not refused outright: the check must also
hold with more ranks and more failed calls, which the model does not run, so
such a find can be ambiguous there. `UNPROVEN` pins each family's count, so a
change that leaves more finds unjudged fails.

Every family is marked `integration`: `singles-0`, every plan with at most one
non-whole transfer, a transfer of rank 0; `singles-1`, the same for a transfer of
rank 1, which gives the same counts since the ranks run the same code; `pairs-*`,
every plan with two non-whole transfers on one op per rank; `keeps-*`, two ops
per rank where one op of rank 0 fails a write and the clear after it and reads
the slot back; `both-*`, where one op of each rank does,
alone or with one more slot transfer cut after 4 bytes; `own-*`, where the
keeping op of rank 0 cuts its own mark at each split point, or lands bytes of its
mark or clear that it does not report, alone or after 4 bytes it reports, while
one op of rank 1 keeps too; `mix-*`, three ops per rank, where rank 1's ops 0
and 1 keep their marks while rank 0's mark of op 2 reports 4 bytes and then
completes, or lands 1 more byte it does not report, so its last bytes over rank
1's first bytes read as rank 1's mark of op 2; and `paired-*`, the interleaving
of the `paired-*` cases of
`test_lock_failed_clear_interleavings` in
`tests/integration/test_coord_multirank.py`: rank 0's ops 1 and 2 keep their cut
clears, and rank 1's mark of op 0 is whole, cut after 1, 4, or 5 bytes and then
completed, or lands 1 or 4 bytes it does not report. A read in two calls can mix
the marks of two other ranks only with three ranks, which
`support.lock_model.THREE` holds and no test runs, since it takes minutes, and
`test_a_find_after_the_finder_explains_none_of_its_finds` and
`test_an_order_across_three_ranks_takes_a_second_pass` in
`tests/unit/test_coord.py` pin on literal records. `python -m support.lock_model
[family ...]`, run in `tests/`, prints each family's counts."""

import json

import pytest
from support import lock_model as model

from prism_bench.scenarios import coord


@pytest.fixture(autouse=True)
def _in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    model.install(monkeypatch.setattr)


UNPROVEN = {
    "keeps-0-0-mark": 2021,
    "keeps-0-0-write": 281,
    "keeps-0-0-clear": 2387,
    "keeps-0-1-mark": 278,
    "keeps-0-1-write": 41,
    "keeps-0-1-clear": 437,
    "both-0-1": 6591,
    "both-1-0": 6591,
    "own-0-1": 6723,
    "own-1-0": 3685,
    "paired-0": 513,
    **dict.fromkeys(("paired-1", "paired-4"), 1103),
    "paired-5": 925,
    **dict.fromkeys(("paired-land1", "paired-land4"), 353),
    "mix-split4": 488,
    "mix-reland4": 309,
}
"""The `unproven` finds of each family as the check stands, which a change may
lower but not raise, so a check that leaves more finds unjudged fails."""


def _check(name: str) -> model.Outcomes:
    ops, plan_sets = model.families()[name]
    out = model.run(ops, plan_sets, name)
    bad = model.problems(out)
    refused = {k: v[:3] for k, v in bad.items() if v and k != "unproven"}
    assert refused == {}
    assert len(bad["unproven"]) <= UNPROVEN.get(name, 0)
    return out


@pytest.mark.integration
def test_singles_of_rank_0() -> None:
    """It runs in CI's lock-model job (ci.yml), because its 333,818 interleavings
    took 2.5 s on CI."""
    out = _check("singles-0")
    assert (out.paths, len(out.records), len(out.healthy)) == (333818, 222, 15)


@pytest.mark.integration
@pytest.mark.parametrize("name", [n for n in model.families() if n != "singles-0"])
def test_family(name: str) -> None:
    out = _check(name)
    assert out.paths > 0
    if name.startswith("paired-") and name[-1].isdigit() and "land" not in name:
        assert _paired_verdicts(out, int(name[-1])) == {(3, 1, 2)}


def _paired_verdicts(out: model.Outcomes, split: int) -> set[tuple[int, int, int]]:
    """Return the checked, violations, and unjudged finds of each record of the
    paired controls' interleaving: rank 1's op 0 finds what rank 0's op 1 kept,
    rank 0's op 2 reads the slot while rank 1's op 0 is in its mark, and rank 1's
    op 1 finds what rank 0's op 2 kept after rank 0 released. With the mark cut
    after 4 bytes, rank 0's op 2 reads rank 1's first 4 bytes over what rank 0's
    op 1 kept, which read as rank 1's mark of op 1. Either way that find must
    count once, an overlap, and the two finds of kept values stay unjudged: 3
    checked of 5, 1 violation, 2 unjudged."""
    mark = coord.owner_mark
    kept1, kept2 = 1 << 63 | 1 << 32, 1 << 63 | 2 << 32
    # A cut after 1 to 4 bytes leaves rank 1's first bytes over rank 0's mark of
    # op 1 with its first byte zeroed, which reads as rank 1's mark of op 1. A
    # later cut leaves rank 1's mark of op 0 whole, as its last bytes match.
    seen = mark(1, 1) if 1 <= split <= 4 else mark(1, 0)
    want = [
        [[0, seen, mark(0, 2), True, True]],
        [[0, kept1, mark(1, 0), True, True], [0, kept2, mark(1, 1), True, True]],
    ]
    verdicts = set()
    for key, f in out.records.items():
        held, kept = json.loads(key)
        left = [[k[1][0] for k in rank[2]] for rank in kept]
        finds = [rank[4] for rank in kept]
        if (held, left, finds) == (5, [[kept1, kept2], []], want):
            verdicts.add((f.checked, f.violations, sum(f.judged)))
    return verdicts
