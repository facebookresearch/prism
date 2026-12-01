# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""How `coord.lock`, `coord.replace`, and `coord.append` end a run whose verify
fails on one rank: the rank's own error ends the run on every rank, since no
verify of the three meets another rank, and a defect that another rank's verify
found before that failure leads the record, where the record can hold it."""

import itertools
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.planted import run_ranks
from support.raises import later_error
from support.ranks import HANG_S, lose_in_verify

from prism_bench.scenarios import coord, load_scenario
from prism_bench.scenarios.base import RunContext

# The ranks are threads of one process, which an fcntl record lock does not
# exclude, so coord.lock takes a flock, which each rank's own open excludes.
SMALL: dict[str, dict[str, object]] = {
    "coord.lock": {"ops_per_rank": 4, "duration_s": None, "lock_kind": "flock"},
    "coord.replace": {"replaces": 3, "file_size": 4096},
    "coord.append": {"records_per_rank": 4, "record_size": 64},
}


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("name", sorted(SMALL))
def test_a_verify_that_raises_on_one_rank_ends_the_run_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, rank: int
) -> None:
    """Rank `rank`'s verify raises a bug before it reads anything. Every rank ends
    with that rank's `scenario_error`."""
    cls = load_scenario(name)
    real = cls.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == rank:
            raise RuntimeError(f"planted on rank {rank}")
        return real(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify)
    codes, record = run_ranks(name, tmp_path, SMALL[name], 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"planted on rank {rank}",
            "rank": rank,
            "capability": None,
        },
    )


def _flip_f0(workdir: Path, holder: int) -> None:
    path = workdir / "f0"
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(data)


def _undo_one_increment(workdir: Path, holder: int) -> None:
    path = workdir / "counter-0"
    data = bytearray(path.read_bytes())
    count = int.from_bytes(data[:8], "little")
    data[:8] = (count - 1).to_bytes(8, "little")
    path.write_bytes(data)


def _drop_first_record(workdir: Path, holder: int) -> None:
    path = workdir / "log"
    record = coord._append_record(holder, 0, 64)
    data = path.read_bytes()
    assert data.count(record) == 1
    path.write_bytes(data.replace(record, b""))


# For each case of 3 ranks: the params, the rank whose verify finds the defect,
# what that verify plants just before it reads, and the file rank 1 fails on.
# Under `writers_at=last` the writer is rank 2, so the readers of coord.replace
# are ranks 0 and 1, and by default they are ranks 1 and 2.
CASES: dict[str, tuple[dict[str, object], int, Callable[[Path, int], None], str]] = {
    "replace-r0": (
        {**SMALL["coord.replace"], "writers_at": "last"},
        0,
        _flip_f0,
        "f0",
    ),
    "replace-r2": (SMALL["coord.replace"], 2, _flip_f0, "f0"),
    "lock-r0": (SMALL["coord.lock"], 0, _undo_one_increment, "counter-0"),
    "append-r0": (SMALL["coord.append"], 0, _drop_first_record, "log"),
    "append-r2": (SMALL["coord.append"], 0, _drop_first_record, "log"),
}


def _words(case: str, w: str, reads: int, reread: int) -> str:
    return {
        "replace-r0": f"atomic_replace violated 1 of {reads}, first reader 0 "
        f"{w}/f0: digest mismatch on read {reread}",
        "replace-r2": f"atomic_replace violated 1 of {reads}, first reader 2 "
        f"{w}/f0: digest mismatch on read {reread}",
        "lock-r0": f"flock_exclusion violated 1 of 1, first {w}/counter-0 holds 11, "
        "expected 12",
        "append-r0": f"append_atomic violated 1 of 12, first record 0 of rank 0 is "
        f"missing from {w}/log",
        "append-r2": f"append_atomic violated 1 of 12, first record 0 of rank 2 is "
        f"missing from {w}/log",
    }[case]


@pytest.mark.parametrize("later", ["EIO", "lost"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_a_defect_survives_a_later_failure_of_another_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, later: str
) -> None:
    """Of 3 ranks, one rank's verify finds a defect: rank 0 or rank 2, a reader of
    coord.replace, rereads f0 with a byte flipped, rank 0 of coord.lock reads
    counter-0 one increment short, and rank 0 of coord.append reads the log
    without the first record of rank 0 or rank 2. Once that verify returned, rank
    1's verify raises EIO, or rank 1 leaves as its verify returns. The defect
    leads the record as `verify_mismatch`, with rank 1's failure after it. With
    rank 1's verify failed no judge runs, so rank 0 of coord.lock counts its one
    defect, `1 of 1`, coord.replace counts every phase read of both readers,
    which rank 0 holds from the phase's agreement, and the finder's reread, and
    coord.append, whose rank 0 judges the log in its verify from every writer's
    exchanged account, judges all 12 records. When rank 1 leaves, coord.replace's
    rank 2 still sends its finding to rank 0 at the end of the run."""
    params, finder, plant, failed = CASES[case]
    holder = int(case[-1])
    name = f"coord.{case.split('-')[0]}"
    cls = load_scenario(name)
    real = cls.verify
    found = threading.Event()

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == finder:
            plant(ctx.workdir, holder)
            try:
                return real(self, ctx, params)
            finally:
                found.set()
        if ctx.rank.rank == 1 and later == "EIO":
            assert found.wait(HANG_S), "the finder's verify never returned"
            later_error("EIO", str(ctx.workdir / failed))
        return real(self, ctx, params)

    monkeypatch.setattr(cls, "verify", verify)
    if later == "lost":
        lose_in_verify(monkeypatch, cls, at=0, when=found)
    codes, record = run_ranks(name, tmp_path, params, 3, monkeypatch)
    w = f"{tmp_path}/prism-{record['run_id']}"
    reads, reread = 1, 1
    if name == "coord.replace":
        raw = tmp_path / "out" / f"{record['run_id']}-coord"
        for r in (0, 1) if case == "replace-r0" else (1, 2):
            mine = json.loads((raw / f"r{r}-replace.json").read_text())["reads"]
            reads += mine
            # The finder's reread follows each of its phase reads of f0.
            reread += mine if r == finder else 0
    also = {
        "EIO": f"scenario_error: [Errno 5] Input/output error: '{w}/{failed}'",
        "lost": "rank_lost: lost rank 1",
    }[later]
    error = {
        "kind": "verify_mismatch",
        "message": f"{_words(case, w, reads, reread)}; rank 1 also failed, {also}",
        "rank": finder,
        "capability": None,
    }
    assert (codes, record["error"]) == (
        {"EIO": [4, 4, 4], "lost": [4, 4]}[later],
        error,
    )


@pytest.mark.parametrize("later", ["none", "EIO", "lost"])
def test_a_lock_find_of_rank_2_stays_unjudged_after_a_later_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    """Of 3 ranks, rank 2's op 2 finds rank 6's mark in the owner slot of
    counter-0, which rank 0's judge counts as an overlap when every verify passed.
    Only rank 0's judge tells an overlap from a mark that a failed clear left,
    from every rank's doc, so once rank 1's verify raises EIO, or rank 1 leaves as
    its verify returns, no judge runs: the run fails with rank 1's failure alone
    and records no check, as it does when rank 0's own verify raises."""
    real_increment = coord._increment
    calls = itertools.count(1)

    def planted(
        fd: int, path: str, fsync: bool, owner: int, hold: Callable[[], None] | None
    ) -> coord._Step:
        if threading.current_thread().name == "rank2" and next(calls) == 2:
            os.pwrite(fd, coord.owner_mark(6, 0).to_bytes(8, "little"), 8)
        return real_increment(fd, path, fsync, owner, hold)

    cls = load_scenario("coord.lock")
    real = cls.verify

    def verify(self: Any, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == 1 and later == "EIO":
            later_error("EIO", str(ctx.workdir / "counter-0"))
        return real(self, ctx, params)

    monkeypatch.setattr(coord, "_increment", planted)
    monkeypatch.setattr(cls, "verify", verify)
    if later == "lost":
        lose_in_verify(monkeypatch, cls, at=0)
    codes, record = run_ranks(
        "coord.lock", tmp_path, SMALL["coord.lock"], 3, monkeypatch
    )
    w = f"{tmp_path}/prism-{record['run_id']}"
    overlap = f"rank 2 took {w}/counter-0 while rank 6 held it"
    checks = [
        (c["property"], c["checked"], c["violations"], c["example"])
        for c in record["semantics"]
    ]
    error = {
        "none": (
            "verify_mismatch",
            f"flock_exclusion violated 1 of 12, first {overlap}",
        ),
        "EIO": ("scenario_error", f"[Errno 5] Input/output error: '{w}/counter-0'"),
        "lost": ("rank_lost", "lost rank 1"),
    }[later]
    assert (codes, record["error"], checks) == (
        [4, 4] if later == "lost" else [4, 4, 4],
        {
            "kind": error[0],
            "message": error[1],
            "rank": 0 if later == "none" else 1,
            "capability": None,
        },
        [("flock_exclusion", 12, 1, overlap)] if later == "none" else [],
    )
