# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The five `swarm.*` scenarios: their checkers and promises against known answers,
and their runs, setup conflicts, planted faults, and teardown through `run_job` on
thread ranks or through the scenario's own methods."""

import builtins
import dataclasses
import errno
import fcntl
import hashlib
import inspect
import itertools
import json
import os
import random
import re
import resource
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
from array import array
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Any, Literal, NamedTuple

import pytest
import smoke
from pydantic import ValidationError
from support.custody import findings
from support.fakes import (
    FakeStorage,
    PacedClock,
    SharedClock,
    SteppedClock,
    TickingClock,
    fail_scan,
)
from support.forked import in_fork
from support.mounts import thread_rank
from support.planted import run_ranks, sigterm_rank1
from support.raises import (
    AFTER_PHASE,
    EMFILE_WORDS,
    LATER,
    fail_after_phase,
    fail_on_call,
    later_error,
    later_words,
)
from support.ranks import (
    HANG_S,
    HOLD_S,
    Notes,
    drop_rank,
    free_port,
    lose_after_verify,
    lose_in_verify,
    run_process_ranks,
)
from support.records import T0, make_phase, make_record
from support.verdicts import judge_attempts
from test_doc_links import ROOT
from test_workers import plant_end

from prism_bench import runner
from prism_bench.cli import main
from prism_bench.clock import Clock, FakeClock, MonotonicClock
from prism_bench.dist.comm import Comm, LocalComm, RankLost, TcpHubComm
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    ScenarioError,
    Terminated,
    error_notes,
)
from prism_bench.measure import OpHandle, RankPhase, Recorder
from prism_bench.plan.evaluate import phase_caveats
from prism_bench.record import (
    CacheInfo,
    ErrorInfo,
    Leftovers,
    PhaseRecord,
    Property,
    SemanticsCheck,
    SideFile,
    TargetInfo,
)
from prism_bench.runner import common_promises, error_info, precise_sleep
from prism_bench.scenarios import (
    base,
    child,
    coord,
    load_scenario,
    swarm_board,
    swarm_checkout,
    swarm_publish,
    swarm_sqlite,
    swarm_state,
    workflow,
)
from prism_bench.scenarios.base import (
    Check,
    Floor,
    Json,
    PhaseSpec,
    PropertyCheck,
    RunContext,
    Store,
    VerifyContext,
)
from prism_bench.scenarios.coord import (
    Pairing,
    PollTally,
    cross_readers,
    partner_of,
)
from prism_bench.scenarios.swarm import assign_attempts, evaluator_ranks
from prism_bench.scenarios.swarm_board import (
    Defect,
    Polled,
    Publish,
    ReadObs,
    board_record,
    classify_board,
    poll_witnesses,
    race_witnesses,
)
from prism_bench.scenarios.swarm_checkout import read_defect, remove_leftovers
from prism_bench.scenarios.swarm_publish import (
    AttemptPaths,
    Layout,
    Observation,
    PointerRead,
    Walk,
    browse_counts,
    judge_held,
    pointer_violation,
)
from prism_bench.scenarios.swarm_sqlite import SqliteCensus
from prism_bench.scenarios.swarm_state import (
    Style,
    check_state_counters,
    check_state_links,
    state_promised,
)
from prism_bench.storage import cache, faults, posix
from prism_bench.storage.cache import CachePolicy, Cursor, Durability, Prepared
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    Syscall,
    classify,
    read_from,
    read_whole_and_close,
)
from prism_bench.summary import build_summary
from prism_bench.toolchain import GIT_ENV
from prism_bench.verdict import Finding, Held, Tally, fold, merge, outcome


def _context(
    tmp_path: Path,
    rank: int,
    world: int,
    local_world: int,
    comm: Comm | None = None,
    clock: FakeClock | None = None,
    sleep: Callable[[int], None] = lambda ns: None,
) -> RunContext:
    """Return the context of `rank` in a world of `world` ranks spread in blocks of
    `local_world` per node, for a scenario method called without `run_job`, with
    the promises and the mounts that the runner would give it if every rank's
    mount were the one `coord.target_info` reports for `tmp_path`."""
    rank_ctx = RankContext(
        rank,
        world,
        rank % local_world,
        local_world,
        rank // local_world,
        world // local_world,
        "env",
        ("127.0.0.1", 1),
        None,
    )
    # Read through the module, as the setups do, so a test's stand-in answers.
    probe: Callable[[str], TargetInfo] = vars(coord)["target_info"]
    info = probe(str(tmp_path))
    mounts = ((info.fs_type, info.mount_options),) * world
    return RunContext(
        rank_ctx,
        comm or LocalComm(),
        clock or FakeClock(),
        sleep,
        tmp_path,
        "r",
        common_promises(mounts),
        mounts,
    )


def _rows(record: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [(p["name"], p["ops"], p["bytes"]) for p in record["phases"]]


def _folded(ctx: RunContext) -> tuple[str | None, list[tuple[str, bool, int, int]]]:
    """Return the error words and the checks that the runner would record from
    what the store and the judges of `ctx`, a context that no run holds, hold
    alone, as `_semantics` gives a record's checks."""
    held: Held = {}
    merge(held, ctx.rank.rank, ctx.store.doc())
    checks = fold(ctx.store.tallied(), held, ctx.promises, None)
    error = outcome({}, held, ctx.store.tallied(), ctx.promises)
    semantics = [c.model_dump() for c in checks]
    return None if error is None else error.message, _semantics(
        {"semantics": semantics}
    )


def _checks(ctx: RunContext) -> list[tuple[str, int, int, str | None, int]]:
    """Return each check that the runner would record from what the store and
    the judges of `ctx` hold alone, as `(property, checked, violations,
    example, timed_out)`."""
    held: Held = {}
    merge(held, ctx.rank.rank, ctx.store.doc())
    return [
        (c.property, c.checked, c.violations, c.example, c.timed_out)
        for c in fold(ctx.store.tallied(), held, ctx.promises, None)
    ]


def _board_reader(
    tmp_path: Path, params: swarm_board.BoardParams, phase: str
) -> tuple[RunContext, swarm_board.BoardScenario]:
    """Return the context of reader r1 in a world of two and a `swarm.board`
    whose checks of `phase` are made, as the phase makes them as it starts."""
    ctx = _context(tmp_path, 1, 2, 2)
    scenario = swarm_board.BoardScenario()
    visibility, race = swarm_board._properties(params)
    if phase == "visibility":
        scenario._check = ctx.check(phase, visibility, unit="polls")
        scenario._within = ctx.check(phase, "visible_within_timeout", unit="polls")
    else:
        scenario._check = ctx.check(phase, race, unit="reads")
    return ctx, scenario


def _log_reads(
    ctx: RunContext,
    scenario: swarm_board.BoardScenario,
    params: swarm_board.BoardParams,
    boards: Mapping[str, Sequence[ReadObs]],
) -> dict[str, list[ReadObs]]:
    """Log each race read of `boards`, by board, as the reader of `ctx` logs and
    judges it in phase `race`, and return the logs."""
    logs: dict[str, list[ReadObs]] = {board: [] for board in boards}
    tops: dict[str, Floor] = {}
    for board, log in boards.items():
        for obs in log:
            scenario._log_race(ctx, params, board, logs[board], tops, obs)
    return logs


def _semantics(record: dict[str, Any]) -> list[tuple[str, bool, int, int]]:
    return [
        (s["property"], s["promised"], s["checked"], s["violations"])
        for s in record["semantics"]
    ]


def _replace(gen: int) -> bytes:
    return b"".join(board_record(0, gen, i, 64, 0) for i in range(2 * gen))


def _append(records: int) -> bytes:
    return b"".join(board_record(0, j // 2 + 1, j, 64, 0) for j in range(records))


@pytest.mark.parametrize(
    ("publish", "data", "expected"),
    [
        pytest.param("replace", _replace(2), (2, None), id="replace-whole"),
        pytest.param("replace", b"", (0, None), id="replace-empty"),
        pytest.param("replace", _replace(3)[:128], (None, "short"), id="replace-short"),
        pytest.param("replace", _replace(3)[:100], (None, "torn"), id="replace-torn"),
        pytest.param("rewrite", _replace(2), (2, None), id="rewrite-whole"),
        pytest.param("rewrite", b"", (None, "short"), id="rewrite-empty"),
        pytest.param("rewrite", _replace(3)[:100], (None, "torn"), id="rewrite-torn"),
        pytest.param(
            "rewrite",
            _replace(2)[:128] + _replace(3)[128:256],
            (None, "short"),
            id="rewrite-mixed",
        ),
        pytest.param("append", _append(5), (2, None), id="append-whole"),
        pytest.param("append", _append(6)[:350], (2, None), id="append-torn-tail"),
        pytest.param(
            "append",
            _append(5)[:64] + bytes(64) + _append(5)[128:],
            (None, "torn"),
            id="append-zeroed",
        ),
    ],
)
def test_classify_board(
    publish: Publish, data: bytes, expected: tuple[int | None, Defect | None]
) -> None:
    assert classify_board(data, publish, 2, 64, 0, 0, "grow", 3) == ReadObs(*expected)


@pytest.mark.parametrize(
    ("publish", "prop"),
    [
        ("rewrite", "inplace_atomic"),
        ("replace", "atomic_replace"),
        ("append", "append_atomic"),
    ],
)
def test_race_reads_count_in_the_race_check(
    tmp_path: Path, publish: Publish, prop: Property
) -> None:
    """Each race read is one judged event of the race check, and a read with a
    defect or below the highest generation read before it is a violation."""
    log = [ReadObs(2, None), ReadObs(3, None), ReadObs(None, "short"), ReadObs(1, None)]
    params = swarm_board.BoardParams(publish=publish)
    ctx, scenario = _board_reader(tmp_path, params, "race")
    _log_reads(ctx, scenario, params, {"b0": log})
    assert _checks(ctx) == [(prop, 4, 2, "reader r1 board b0 read 3: a short file", 0)]


@pytest.mark.parametrize(
    ("prop", "fs_type", "expected"),
    [
        ("inplace_atomic", "ext4", False),
        ("inplace_atomic", "nfs4", False),
        ("inplace_atomic", "lustre", False),
        ("atomic_replace", "ext4", True),
    ],
)
def test_promises_inplace_atomic(prop: Property, fs_type: str, expected: bool) -> None:
    assert coord.promised(prop, fs_type, {}) is expected


def test_visibility_polls_count_in_both_checks(tmp_path: Path) -> None:
    """Each judged poll is one event of the visibility check and, unless its
    `late` is None, of `visible_within_timeout`."""
    params = swarm_board.BoardParams()

    def judged(rounds: dict[str, list[dict[str, Polled]]]) -> list[Any]:
        ctx, scenario = _board_reader(tmp_path, params, "visibility")
        for reader, polls in rounds.items():
            for k, boards in enumerate(polls):
                scenario._record_polls(reader, k, boards, "close_to_open")
        return _checks(ctx)

    fresh = Polled(ReadObs(1, None), None, False)
    rounds: dict[str, list[dict[str, Polled]]] = {
        "r1": [
            {"b0": fresh},
            {"b0": Polled(None, None, True)},
            {"b0": Polled(ReadObs(3, None), None, False)},
        ],
        "r2": [
            {"b0": fresh},
            {"b0": Polled(ReadObs(2, None), None, False)},
            {"b0": Polled(ReadObs(2, None), None, False)},
        ],
    }
    # The poll of r1 in round 1 never read the board, so close_to_open counts it
    # as timed out, not as held.
    assert judged(rounds) == [
        (
            "close_to_open",
            6,
            1,
            "reader r2 board b0 round 2: read generation 2, published 3",
            1,
        ),
        ("visible_within_timeout", 6, 1, "reader r1 board b0 round 1: timed out", 0),
    ]
    assert judged({"r1": [{"b0": Polled(None, None, True)}]}) == [
        (
            "close_to_open",
            1,
            0,
            "reader r1 board b0 round 0: timed out before a read",
            1,
        ),
        ("visible_within_timeout", 1, 1, "reader r1 board b0 round 0: timed out", 0),
    ]
    # A bad earlier read counts once per poll, whether the poll then read the new
    # generation or timed out, and a late end read is a timeout still judged.
    bad = {
        "r1": [
            {"b0": fresh},
            {"b0": Polled(ReadObs(2, None), ReadObs(1, None), False)},
            {"b0": Polled(None, ReadObs(2, None), True)},
            {"b0": Polled(ReadObs(None, "torn"), None, True)},
            {"b0": Polled(ReadObs(5, None), ReadObs(None, "short"), False)},
        ]
    }
    assert judged(bad) == [
        (
            "close_to_open",
            5,
            4,
            "reader r1 board b0 round 1: read generation 1, published 2",
            0,
        ),
        ("visible_within_timeout", 5, 2, "reader r1 board b0 round 2: timed out", 0),
    ]


def _judge_rounds(
    scenario: swarm_board.BoardScenario,
    ctx: RunContext,
    params: swarm_board.BoardParams,
    rounds: list[tuple[int, dict[int, Any]]],
    faults: FaultTally,
) -> None:
    """Judge each `(deadline, polls)` of `rounds` as a `visibility` round whose
    clock reads 0 around its collectives, then keep the reader's raw doc."""
    prop = swarm_board._properties(params)[0]
    scenario._check = ctx.check("visibility", prop, unit="polls")
    scenario._within = ctx.check("visibility", "visible_within_timeout", unit="polls")
    tally = PollTally(faults=faults)
    gone = FaultTally()
    for k, (deadline, polls) in enumerate(rounds):
        round_ = swarm_board._Round(0, 0, deadline, polls)
        scenario._judge_round(ctx, params, k, round_, tally, gone)
    scenario._keep_polls(ctx, params, tally, gone)


def test_poll_accounting_hard_mount_try(tmp_path: Path) -> None:
    # The fresh try starts at 119.9 s, in time, and returns at 121 s, after the
    # 120 s deadline: neither a timeout in the raw doc, which gives one delay
    # sample, nor a late poll for visible_within_timeout.
    clock = FakeClock(119_900_000_000)
    board = tmp_path / "b0"
    board.write_bytes(_replace(1))
    real = os.stat

    def slow_stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        clock.advance(1_100_000_000)
        return real(path, *args, **kwargs)

    params = swarm_board.BoardParams(
        placement="same_node", post_size=64, posts_per_flush=2, timeout_s=120
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(os, "stat", slow_stat)
        poll = swarm_board._await_size(
            board,
            128,
            "size",
            120 * 10**9,
            clock,
            FaultTally(),
            "reader r1 board b0 round 0",
        )
    ctx = _context(tmp_path, 1, 2, 2)
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: board}
    _judge_rounds(scenario, ctx, params, [(120 * 10**9, {0: poll})], FaultTally())
    doc = ctx.raw_docs["visibility"]
    assert (doc["polls"], doc["timeouts"], doc["stale_tries"]) == (1, 0, 0)
    assert [
        sum(doc[k]["counts"].values())
        for k in ("delay_lower", "delay_upper", "width", "try")
    ] == [1, 1, 1, 1]
    assert _checks(ctx)[1] == ("visible_within_timeout", 1, 0, None, 0)


@pytest.mark.parametrize(
    ("publish", "log", "tally", "witness"),
    [
        pytest.param(
            "replace",
            [ReadObs(5, None), ReadObs(4, None)],
            Tally(
                "atomic_replace",
                2,
                1,
                "reader r1 board b0 read 2: generation 4 after 5",
            ),
            {
                "kind": "older",
                "text": "reader r1 board b0 read 2: generation 4 after 5",
            },
            id="A13-older",
        ),
        pytest.param(
            "replace",
            [
                *[ReadObs(1, None)] * 6,
                ReadObs(None, "missing"),
                *[ReadObs(1, None)] * 5,
            ],
            Tally("atomic_replace", 12, 1, "reader r1 board b0 read 7: a missing file"),
            {"kind": "missing", "text": "reader r1 board b0 read 7: a missing file"},
            id="D7-missing",
        ),
        pytest.param(
            "append",
            [ReadObs(1, None), ReadObs(None, "short")],
            Tally("append_atomic", 2, 1, "reader r1 board b0 read 2: a short file"),
            {"kind": "torn", "text": "reader r1 board b0 read 2: a short file"},
            id="short-is-torn",
        ),
        pytest.param(
            "replace",
            [ReadObs(2, None), ReadObs(1, None), ReadObs(None, "missing")],
            Tally(
                "atomic_replace",
                3,
                2,
                "reader r1 board b0 read 2: generation 1 after 2",
            ),
            {
                "kind": "older",
                "text": "reader r1 board b0 read 2: generation 1 after 2",
            },
            id="first-of-two",
        ),
    ],
)
def test_race_witness_kinds(
    tmp_path: Path,
    publish: Publish,
    log: list[ReadObs],
    tally: Tally,
    witness: dict[str, str],
) -> None:
    boards = {"b0": log}
    params = swarm_board.BoardParams(publish=publish)
    ctx, scenario = _board_reader(tmp_path, params, "race")
    _log_reads(ctx, scenario, params, boards)
    race = swarm_board._RACE_PROPERTY[publish]
    assert _checks(ctx) == [(*tally[:4], 0)]
    assert race_witnesses(race, "r1", boards) == {tally.property: witness}


def test_race_step_keeps_the_highest_generation() -> None:
    """An older generation breaks the race check and leaves the floor."""
    floor = Floor(3)
    assert swarm_board._race_step(ReadObs(2, None), floor, False) == (
        "generation 2 after 3",
        None,
    )
    assert floor.see(2) == 3
    assert swarm_board._race_step(ReadObs(4, None), floor, False) == (None, None)
    assert floor.see(3) == 4


@pytest.mark.parametrize(
    ("obs", "kind", "words", "wrong"),
    [
        pytest.param(ReadObs(None, "torn"), None, "a torn file", True, id="torn"),
        pytest.param(ReadObs(None, "short"), None, "a short file", True, id="short"),
        pytest.param(
            ReadObs(4, None), "older", "generation 4 after 5", False, id="older"
        ),
        pytest.param(
            ReadObs(None, "missing", "stat of b0 raised ENOENT"),
            "missing",
            "stat of b0 raised ENOENT",
            False,
            id="missing",
        ),
    ],
)
def test_board_race_judgments_after_nfs_drops_the_promise(
    tmp_path: Path,
    obs: ReadObs,
    kind: str | None,
    words: str,
    wrong: bool,
) -> None:
    """Each race read counts once. The raw witness reports older and missing
    reads, while torn and short reads count as wrong data."""
    params = swarm_board.BoardParams(publish="replace")
    ctx, scenario = _board_reader(tmp_path, params, "race")
    scenario._wrong = ctx.check("race", unit="reads")
    logs = _log_reads(ctx, scenario, params, {"b0": [ReadObs(5, None), obs]})
    scenario._keep_reads(ctx, params, logs, PollTally(), FaultTally(), [])

    text = f"reader r1 board b0 read 2: {words}"
    assert _checks(ctx) == [
        ("atomic_replace", 2, 0 if wrong else 1, None if wrong else text, 0)
    ]
    own, _ = findings(ctx.store)
    assert {
        (f.kind, f.unit): kept for f, kept in own.items() if f.prop is None and kept.n
    } == {
        ("read", "reads"): (2, ""),
        ("judged", "files"): (2, ""),
        **({("wrong", "files"): (1, text)} if wrong else {}),
    }
    assert ctx.raw_docs["race"]["witness"] == (
        {} if wrong else {"atomic_replace": {"kind": kind, "text": text}}
    )


@pytest.mark.parametrize(
    ("last", "witnesses"),
    [
        pytest.param(
            Polled(ReadObs(16, None), None, False),
            {
                "close_to_open": {
                    "kind": "older",
                    "text": "reader r5 board b0 round 16: read generation 16, "
                    "published 17",
                }
            },
            id="D8-reopen-stale",
        ),
        pytest.param(
            Polled(ReadObs(None, "torn"), None, True),
            {
                "visible_within_timeout": {
                    "kind": "older",
                    "text": "reader r5 board b0 round 16: timed out",
                },
                "close_to_open": {
                    "kind": "torn",
                    "text": "reader r5 board b0 round 16: read a torn file, "
                    "published 17",
                },
            },
            id="late-torn",
        ),
    ],
)
def test_visibility_witness(
    tmp_path: Path, last: Polled, witnesses: dict[str, Any]
) -> None:
    rounds = [{"b0": Polled(ReadObs(k + 1, None), None, False)} for k in range(16)]
    rounds.append({"b0": last})
    ctx, scenario = _board_reader(tmp_path, swarm_board.BoardParams(), "visibility")
    for k, boards in enumerate(rounds):
        scenario._record_polls("r5", k, boards, "close_to_open")
    _, _, violations, example, _ = _checks(ctx)[0]
    assert (violations, example) == (1, witnesses["close_to_open"]["text"])
    assert poll_witnesses("r5", rounds) == witnesses
    # A second violation keeps the first witness of each check.
    assert poll_witnesses("r5", [*rounds, {"b0": Polled(None, None, True)}]) == (
        witnesses
        if "visible_within_timeout" in witnesses
        else {
            **witnesses,
            "visible_within_timeout": {
                "kind": "older",
                "text": "reader r5 board b0 round 17: timed out",
            },
        }
    )


def _append_params() -> swarm_board.BoardParams:
    return swarm_board.BoardParams(
        placement="same_node",
        publish="append",
        check="held",
        post_size=64,
        posts_per_flush=2,
        flushes=2,
    )


def test_held_framing_waits_for_whole_generations(tmp_path: Path) -> None:
    params = _append_params()
    board = tmp_path / "b0"
    board.write_bytes(swarm_board._board(params, 0, 2)[:192])
    final = swarm_board._board(params, 0, 4)
    fd = os.open(board, os.O_RDONLY)
    with closing(os.fdopen(fd, "rb")):
        poll, offset = swarm_board._await_held(
            board,
            fd,
            0,
            128,
            final,
            128,
            10**9,
            FakeClock(),
            partial(FaultTally().add, "reader r1 board b0 round 0"),
        )
        assert (poll, offset) == (
            (ReadObs(1, None), False, 192, None, 0, (0, 0), 1, None, False, None),
            128,
        )
        waits = swarm_board._await_held(
            board,
            fd,
            128,
            256,
            final,
            128,
            0,
            FakeClock(),
            partial(FaultTally().add, "reader r1 board b0 round 0"),
        )
        assert waits == ((None, True, 64, None, 1, None, 1, None, False, None), 128)


@pytest.mark.parametrize(
    ("writer_fd", "prop"), [("close", "append_atomic"), ("held", "write_visible")]
)
def test_held_torn_generation_is_a_violation(
    tmp_path: Path, writer_fd: str, prop: Property
) -> None:
    """A held reader's race read of a torn generation counts under
    `append_atomic`, or under `write_visible` when the writer holds its fd, and
    the reader witnesses it in its phase, promised as the mount promises it."""
    params = _append_params().model_copy(
        update={"timeout_s": 1e-6, "writer_fd": writer_fd}
    )
    data = bytearray(swarm_board._board(params, 0, 1))
    data[70] ^= 1
    board = tmp_path / "b0"
    board.write_bytes(bytes(data))
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: board}
    scenario._finals = {0: swarm_board._board(params, 0, 4)}
    ctx = _context(tmp_path, 1, 2, 2, clock=TickingClock())
    race = scenario.phases(params)[1]
    rec = Recorder(ctx.clock, rank=1, name="race", kind=race.kind, t0_ns=0)
    scenario.run_phase(race, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    for fd in ctx.deferred_fds:
        os.close(fd)
    text = f"reader r1 board {board} read 1: a torn file"
    assert ctx.raw_docs["race"]["witness"] == {prop: {"kind": "torn", "text": text}}
    assert _checks(ctx) == [(prop, 1, 1, text, 0)]
    assert _folded(ctx) == (
        f"{prop} violated 1 of 1, first {text}",
        [(prop, True, 1, 1)],
    )


def test_held_torn_read_is_witnessed_before_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held reader that reads a torn generation of b0 witnesses it at once, so
    the witness outlives a read of b1 that raises later in the same phase."""
    params = _append_params().model_copy(update={"timeout_s": 1.0})
    torn = bytearray(swarm_board._board(params, 0, 1))
    torn[70] ^= 1
    boards = {0: tmp_path / "b0", 1: tmp_path / "b1"}
    boards[0].write_bytes(bytes(torn))
    boards[1].write_bytes(swarm_board._board(params, 1, 1))

    def read_or_raise(fd: int, offset: int, path: Path) -> object:
        if path == boards[1]:
            raise RuntimeError("planted read bug")
        return read_from(fd, offset, path)

    monkeypatch.setattr(swarm_board, "read_from", read_or_raise)
    scenario = swarm_board.BoardScenario()
    scenario._boards = boards
    scenario._finals = {w: swarm_board._board(params, w, 4) for w in boards}
    ctx = _context(tmp_path, 1, 2, 2, clock=TickingClock())
    race = scenario.phases(params)[1]
    rec = Recorder(ctx.clock, rank=1, name="race", kind=race.kind, t0_ns=0)
    with pytest.raises(RuntimeError, match="planted read bug"):
        scenario.run_phase(race, ctx, params, rec)
    for fd in ctx.deferred_fds:
        os.close(fd)
    text = f"reader r1 board {boards[0]} read 1: a torn file"
    assert _checks(ctx) == [("append_atomic", 1, 1, text, 0)]


def test_visibility_stonewall_passed_in_quiet_polls_ends_the_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank times on its own clock. The writer's publish moves its clock 2 s,
    past its 1 s stonewall, and the reader's quiet polls before round 1 move its
    clock 2 s, so neither rank wants round 1, and phase `visibility` runs one
    round, one op of the reader."""
    clocks: dict[str, TickingClock] = {}

    def own_clock() -> TickingClock:
        clock = clocks[threading.current_thread().name] = TickingClock()
        return clock

    real_put = swarm_board.BoardScenario._put

    def put(
        self: swarm_board.BoardScenario, p: Any, data: bytes, rank: int, gen: int
    ) -> None:
        real_put(self, p, data, rank, gen)
        clocks[threading.current_thread().name].advance(2 * 10**9)

    def quiet(self: swarm_board.BoardScenario, ctx: RunContext, *args: Any) -> None:
        if args[-1]:
            clocks[threading.current_thread().name].advance(2 * 10**9)

    monkeypatch.setattr(swarm_board.BoardScenario, "_put", put)
    monkeypatch.setattr(swarm_board.BoardScenario, "_quiet", quiet)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 3,
        "quiet_ms": 1,
        "duration_s": 1,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, own_clock=own_clock
    )
    phases = [(p["name"], p["ops"]) for p in record["phases"]]
    assert (codes, record["error"], phases[0]) == ([0, 0], None, ("visibility", 1))


@pytest.mark.parametrize("check", ["size", "digest", "held"])
def test_race_reader_out_of_time_counts_its_boards_as_timed_out(
    tmp_path: Path, check: str
) -> None:
    """A race reader whose `timeout_s` passes before it reads a board's final
    generation counts that board in `timed_out` and in `checked` in its verify,
    so a reader that made no read gives no pass of 0 reads, and the example names
    the board. The deferred call that keeps the reads counts nothing, since it
    runs also after a failed phase."""
    params = _append_params().model_copy(update={"check": check, "timeout_s": 1e-9})
    board = tmp_path / "b0"
    board.write_bytes(swarm_board._board(params, 0, 1))
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: board}
    scenario._finals = {0: swarm_board._board(params, 0, 4)}
    ctx = _context(tmp_path, 1, 2, 2, clock=TickingClock())
    race = scenario.phases(params)[1]
    rec = Recorder(ctx.clock, rank=1, name="race", kind=race.kind, t0_ns=0)
    scenario.run_phase(race, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    for fd in ctx.deferred_fds:
        os.close(fd)
    deferred = _checks(ctx)
    scenario.verify(ctx, params)
    assert (deferred, _checks(ctx)) == (
        [("append_atomic", 0, 0, None, 0)],
        [
            (
                "append_atomic",
                1,
                0,
                f"reader r1 board {board}: timed out before a read",
                1,
            )
        ],
    )


def test_race_timeout_counts_once_when_append_and_verify_follow(
    tmp_path: Path,
) -> None:
    """Under `writer_fd=held` a race reader whose `timeout_s` passes before it
    reads counts its board at the start of phase `append`, the first step after
    every rank's race passed, and its verify, which follows `append`, counts it
    no second time. The deferred call of the race counts nothing."""
    params = _append_params().model_copy(
        update={"writer_fd": "held", "check": "size", "timeout_s": 1e-9}
    )
    board = tmp_path / "b0"
    board.write_bytes(swarm_board._board(params, 0, 1))
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: board}
    scenario._finals = {0: swarm_board._board(params, 0, 4)}
    ctx = _context(tmp_path, 1, 2, 2, clock=TickingClock())
    counts = []
    for phase in scenario.phases(params)[1:]:
        if phase.window is not None:
            continue
        rec = Recorder(ctx.clock, rank=1, name=phase.name, kind=phase.kind, t0_ns=0)
        scenario.run_phase(phase, ctx, params, rec)
        for call in ctx.deferred_calls:
            call()
        ctx.deferred_calls.clear()
        counts.append(_checks(ctx))
    scenario.verify(ctx, params)
    counts.append(_checks(ctx))
    late = (
        "write_visible",
        1,
        0,
        f"reader r1 board {board}: timed out before a read",
        1,
    )
    assert counts == [[("write_visible", 0, 0, None, 0)], [late], [late]]


def test_race_boards_left_at_timeout_count_as_timeouts(tmp_path: Path) -> None:
    # b0 timed out after two reads, b1 reached its final board, and b2 was never
    # read. The timeouts count in checked in verify, after any violation's example.
    params = swarm_board.BoardParams()

    def judged(boards: dict[str, list[ReadObs]], left: list[str]) -> list[Any]:
        ctx, scenario = _board_reader(tmp_path, params, "race")
        logs = _log_reads(ctx, scenario, params, boards)
        scenario._keep_reads(ctx, params, logs, PollTally(), FaultTally(), left)
        scenario.verify(ctx, params)
        return _checks(ctx)

    reads = {"b0": [ReadObs(1, None), ReadObs(3, None)], "b1": [ReadObs(4, None)]}
    assert judged({**reads, "b2": []}, ["b0", "b2"]) == [
        (
            "atomic_replace",
            5,
            0,
            "reader r1 board b0: timed out after 2 reads, highest generation 3",
            2,
        )
    ]
    assert judged({"b0": [ReadObs(None, "torn")]}, ["b0"]) == [
        ("atomic_replace", 2, 1, "reader r1 board b0 read 1: a torn file", 1)
    ]


def test_held_estale_is_counted_and_the_poll_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ESTALE from the held fd's first `fstat` counts once and parks the poll,
    and its next try, going on from the parked poll, reads generation 1, so the
    poll ends on it, adds no op, and is judged."""
    params = _append_params()
    board = tmp_path / "b0"
    board.write_bytes(swarm_board._board(params, 0, 1))
    fd = os.open(board, os.O_RDONLY)
    real = os.fstat
    stale = [True]

    def fstat(target: Any) -> os.stat_result:
        if target == fd and stale:
            stale.pop()
            raise OSError(errno.ESTALE, "Stale file handle")
        return real(target)

    monkeypatch.setattr(os, "fstat", fstat)
    faults = FaultTally()
    final = swarm_board._board(params, 0, 4)
    met = partial(faults.add, "reader r1 board b0 round 0")
    try:
        parked, _ = swarm_board._await_held(
            board, fd, 0, 128, final, 128, 10**9, FakeClock(), met
        )
        poll, offset = swarm_board._await_held(
            board, fd, 0, 128, final, 128, 10**9, FakeClock(), met, parked
        )
    finally:
        os.close(fd)
    ctx = _context(tmp_path, 1, 2, 2)
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: board}
    _judge_rounds(scenario, ctx, params, [(10**9, {0: poll})], faults)
    doc = ctx.raw_docs["visibility"]
    assert (parked.parked, offset, doc["estale"], doc["polls"], doc["tries"]) == (
        True,
        128,
        1,
        1,
        2,
    )
    assert (poll.end, poll.fault, doc["faults"], doc["fault_first"]) == (
        ReadObs(1, None),
        Fault("fstat", "ESTALE", str(board)),
        {"fstat ESTALE": 1},
        {"fstat ESTALE": f"reader r1 board b0 round 0: fstat of {board} raised ESTALE"},
    )
    assert scenario._rounds == [{str(board): Polled(ReadObs(1, None), None, False)}]


def test_held_needs_append() -> None:
    message = (
        "check=held needs publish=append, because a held fd keeps the old file "
        "after a replace"
    )
    with pytest.raises(ValidationError, match=re.escape(message)):
        swarm_board.BoardParams(check="held", publish="replace")
    assert swarm_board.BoardParams(check="held", publish="append").check == "held"


def test_quiet_ms_shares_cells() -> None:
    base = {"placement": "same_node", "flushes": 5}
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="visibility"),
            scenario="swarm.board",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 4})
        for minute, params in enumerate(
            [base, base | {"quiet_ms": 0}, base | {"quiet_ms": 30000}]
        )
    ]
    cells = [r.cell for r in build_summary(records).runs]
    assert (cells[0] == cells[1], cells[1] != cells[2]) == (True, True)


# A held writer's board, 128 bytes per generation, 3 in each phase.
_HELD: dict[str, Any] = {
    "placement": "same_node",
    "publish": "append",
    "writer_fd": "held",
    "post_size": 64,
    "posts_per_flush": 2,
    "flushes": 3,
    "duration_s": None,
}


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"writer_fd": "held"},
            (
                "writer_fd=held needs publish=append, because a writer that holds its "
                "fd open appends to one file and never replaces or truncates it"
            ),
        ),
        (
            {"writer_fd": "held", "publish": "append", "durability": "fsync"},
            (
                "writer_fd=held never closes the board, so durability does not apply; "
                "leave durability at close and set flush to none, fdatasync, or fsync"
            ),
        ),
        (
            {"flush": "fsync"},
            (
                "flush applies only to writer_fd=held; a writer that closes each "
                "generation ends it with durability close or fsync"
            ),
        ),
    ],
)
def test_held_writer_params_validate(params: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=re.escape(message)):
        swarm_board.BoardParams(**params)


@pytest.mark.parametrize("flush", ["none", "fdatasync", "fsync"])
def test_held_writer_appends_through_one_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flush: str
) -> None:
    """The writer opens its board once with `O_APPEND`, syncs it by `flush` after
    each of the 9 generations, 3 in each phase, records `flush` as the durability,
    and `visibility` and `race` judge one `write_visible` check, promised on the
    local test directory, over the 3 polls and at least one race read. Verify's
    check of the final board passes, so every append landed."""
    opens: list[str] = []
    syncs: list[str] = []
    real_open = os.open

    def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if str(path).endswith("boards/b0") and flags & os.O_APPEND:
            opens.append(str(path))
        return real_open(path, flags, *args, **kwargs)

    def spy_sync(name: str, real: Callable[[int], None], fd: int) -> None:
        if os.readlink(f"/proc/self/fd/{fd}").endswith("boards/b0"):
            syncs.append(name)
        real(fd)

    monkeypatch.setattr(os, "open", spy_open)
    for name in ("fdatasync", "fsync"):
        monkeypatch.setattr(os, name, partial(spy_sync, name, getattr(os, name)))
    params = {**_HELD, "flush": flush}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert codes == [0, 0], record["error"]
    checks = [
        (s["property"], s["promised"], s["violations"]) for s in record["semantics"]
    ]
    assert (len(opens), syncs, record["durability"], checks) == (
        1,
        [] if flush == "none" else [flush] * 9,
        flush,
        [("write_visible", True, 0), ("visible_within_timeout", False, 0)],
    )
    assert [s["checked"] > 3 for s in record["semantics"]] == [True, False]
    race = tmp_path / "out" / f"{record['run_id']}-swarm" / "r1-race.json"
    assert json.loads(race.read_text())["timed_out"] == []


def test_append_times_each_write_and_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase `append` runs only under a held writer, and only the writer makes its
    ops, one per generation of 128 bytes. Each op holds its write and its fsync,
    which here moves the ranks' clock 1 s, and the window holds no build of a
    board, which here moves it 1000 s."""
    clock = SharedClock()
    real_board, real_fsync = swarm_board._board, os.fsync

    def board(*args: Any) -> bytes:
        clock.advance(1000 * 10**9)
        return real_board(*args)

    def fsync(fd: int) -> None:
        clock.advance(10**9)
        real_fsync(fd)

    monkeypatch.setattr(swarm_board, "_board", board)
    monkeypatch.setattr(os, "fsync", fsync)
    params = {**_HELD, "flush": "fsync", "check": "size", "timeout_s": 10**6}
    codes, record = run_ranks(
        "swarm.board",
        tmp_path,
        params,
        2,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    assert codes == [0, 0], record["error"]
    *_, append = record["phases"]
    latency = append["latency"]
    assert (
        [p["name"] for p in record["phases"]],
        [(r["ops"], r["bytes"]) for r in append["per_rank"]],
        10**9 <= latency["min_ns"] <= latency["max_ns"] < 2 * 10**9,
        append["wall_ns"] < 1000 * 10**9,
    ) == (
        ["visibility", "race", "race-publish", "append"],
        [(3, 384), (0, 0)],
        True,
        True,
    )
    close = swarm_board.BoardParams(**{**params, "writer_fd": "close", "flush": "none"})
    assert [p.name for p in swarm_board.BoardScenario().phases(close)] == [
        "visibility",
        "race",
        "race-publish",
    ]


def test_held_checks_merge_into_write_visible(tmp_path: Path) -> None:
    """Under a held writer the visibility polls and race reads make one
    `write_visible` check, their events summed, whose example is the first
    violation, and a closing writer keeps its three checks."""
    rounds = [
        {"b0": Polled(ReadObs(1, None), None, False)},
        {"b0": Polled(ReadObs(None, "torn"), None, False)},
        {"b0": Polled(ReadObs(3, None), None, False)},
    ]
    reads = {"b0": [ReadObs(4, None), ReadObs(6, None), ReadObs(None, "torn")]}
    polled = "reader r1 board b0 round 1: read a torn file, published 2"
    torn = "reader r1 board b0 read 3: a torn file"

    def judged(params: swarm_board.BoardParams) -> list[Any]:
        ctx, scenario = _board_reader(tmp_path, params, "visibility")
        for k, boards in enumerate(rounds):
            scenario._record_polls("r1", k, boards, swarm_board._properties(params)[0])
        race = swarm_board._properties(params)[1]
        scenario._check = ctx.check("race", race, unit="reads")
        _log_reads(ctx, scenario, params, reads)
        return _checks(ctx)

    held = swarm_board.BoardParams(**_HELD, check="digest")
    within = ("visible_within_timeout", 3, 0, None, 0)
    assert judged(held) == [("write_visible", 6, 2, polled, 0), within]
    close = held.model_copy(update={"writer_fd": "close"})
    assert judged(close) == [
        ("close_to_open", 3, 1, polled, 0),
        within,
        ("append_atomic", 3, 1, torn, 0),
    ]


def _race_after_appends(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each reader's `race` only once the one writer's `race` has appended
    every generation of the phase, so that a held reader's first race read, from
    offset 0 of the fd it opens for the race, reads the final board and is the
    only read of its race, which `_race_held` logs. When the writer's `race`
    raises, each reader skips its own at once, which would poll until
    `timeout_s` for generations that never come."""
    real_race = swarm_board.BoardScenario._race
    appended, ended = threading.Event(), threading.Event()

    def race(self: swarm_board.BoardScenario, *args: Any) -> None:
        if self._own is None:
            assert ended.wait(HANG_S), "the writer's race never ended"
            if appended.is_set():
                real_race(self, *args)
            return
        try:
            real_race(self, *args)
            appended.set()
        finally:
            ended.set()

    monkeypatch.setattr(swarm_board.BoardScenario, "_race", race)


def test_held_writer_torn_read_fails_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held reader's first try of round 1 reads zeros where generation 2
    should be, which breaks the `write_visible` that the local test directory
    promises, so every rank fails with `verify_mismatch`, and the reader's
    visibility raw doc names the torn read under `write_visible`. The check
    counts the 3 polls of `visibility`, one per round (`_record_polls`), and
    the reader's one race read, as `_race_after_appends` arranges: 1 violation
    of 4."""
    real = faults.read_from
    calls = itertools.count(1)

    def read_from(fd: int, offset: int, path: str | Path) -> bytes | Fault:
        got = real(fd, offset, path)
        return bytes(128) if next(calls) == 2 else got

    monkeypatch.setattr(swarm_board, "read_from", read_from)
    _race_after_appends(monkeypatch)
    params = {**_HELD, "check": "held"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": (
                f"write_visible violated 1 of 4, first reader r1 board {board} "
                "round 1: read a torn file, published 2"
            ),
            "rank": 1,
            "capability": None,
        },
    )
    raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r1-visibility.json"
    assert json.loads(raw.read_text())["witness"] == {
        "write_visible": {
            "kind": "torn",
            "text": f"reader r1 board {board} round 1: read a torn file, published 2",
        }
    }


@pytest.mark.parametrize(
    ("data", "offset", "frame"),
    [
        pytest.param(b"abcdab", 0, (4, False), id="matching_partial_waits"),
        pytest.param(b"abcdaX", 0, (4, True), id="wrong_partial_is_torn"),
        pytest.param(b"aXcdab", 0, (0, True), id="wrong_whole_is_torn"),
        pytest.param(b"ab", 4, (4, False), id="matching_partial_at_an_offset"),
        pytest.param(b"Xb", 4, (4, True), id="wrong_partial_at_an_offset"),
        pytest.param(b"abcdabcdab", 0, (8, True), id="bytes_past_the_expected"),
    ],
)
def test_frame_judges_a_trailing_partial_generation(
    data: bytes, offset: int, frame: tuple[int, bool]
) -> None:
    """A held reader's read moves its offset over each whole generation that
    holds the expected bytes, and a trailing partial generation is torn when its
    bytes differ from the expected bytes at its place, also past their end."""
    assert swarm_board._frame(data, offset, b"abcdabcd", 4) == frame


def test_board_partial_generation_with_wrong_bytes_is_torn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held reader's first try of round 1 of `visibility` reads the first half
    of generation 2 with a flipped filler byte. The half differs from what the
    board holds there, so `_frame` finds it torn, which breaks `write_visible`,
    and every rank fails with `verify_mismatch`. The check counts the 3 polls of
    `visibility`, one per round (`_record_polls`), and the reader's one race
    read, as `_race_after_appends` arranges: 1 violation of 4."""
    real = faults.read_from
    calls = itertools.count(1)

    def read_from(fd: int, offset: int, path: str | Path) -> bytes | Fault:
        got = real(fd, offset, path)
        if next(calls) != 2 or isinstance(got, Fault):
            return got
        half = bytearray(got[:64])
        half[20] ^= 1
        return bytes(half)

    monkeypatch.setattr(swarm_board, "read_from", read_from)
    _race_after_appends(monkeypatch)
    params = {**_HELD, "check": "held"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": (
                f"write_visible violated 1 of 4, first reader r1 board {board} "
                "round 1: read a torn file, published 2"
            ),
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize("flip", [False, True], ids=["same-bytes", "flipped"])
def test_held_writer_inode_check_names_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool
) -> None:
    """A board path that names a copy of the board, with the same bytes, fails
    verify, since the readers read a file the writer never appended to. A copy
    with a flipped byte fails it as the wrong board, since only bytes that are
    the final generation reach the inode check."""
    real = swarm_board.BoardScenario.verify
    inodes: list[int] = []

    def verify(self: swarm_board.BoardScenario, ctx: RunContext, params: Any) -> Any:
        if self._own is not None:
            copy = self._own.with_suffix(".copy")
            shutil.copy(self._own, copy)
            if flip:
                data = bytearray(copy.read_bytes())
                data[-1] ^= 1
                copy.write_bytes(data)
            inodes.append(os.stat(self._own).st_ino)
            os.replace(copy, self._own)
            inodes.append(os.stat(self._own).st_ino)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_board.BoardScenario, "verify", verify)
    params = {**_HELD, "check": "digest"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    old, new = inodes
    message = (
        f"board {board} is not generation 9"
        if flip
        else f"board {board} names inode {new}, but writer r0 appended through "
        f"inode {old}"
    )
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "verify_mismatch", "message": message, "rank": 0, "capability": None},
    )


@pytest.mark.parametrize("wrong", [False, True], ids=["prefix", "wrong-prefix"])
def test_board_cut_final_read_judges_the_bytes_it_got(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: bool
) -> None:
    """A writer's final read that fails with EIO after its first 64 bytes fails
    the run with `scenario_error` naming the read when those bytes start the
    final generation, and with `verify_mismatch` naming the board, the read's
    failure after it, when they differ from it."""
    armed = threading.local()
    final_board = swarm_board.BoardScenario._final_board

    def cut_read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path)
        if not getattr(armed, "on", False) or not isinstance(got, bytes):
            return got, shut
        cut = faults.CutRead("read", "EIO", str(path))
        cut.held = got[:63] + bytes([got[63] ^ 1]) if wrong else got[:64]
        return cut, shut

    def armed_final_board(self: swarm_board.BoardScenario, *args: Any) -> Any:
        armed.on = True
        try:
            return final_board(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_board, "read_whole_and_close", cut_read)
    monkeypatch.setattr(swarm_board.BoardScenario, "_final_board", armed_final_board)
    params = {"placement": "same_node", "post_size": 64, "flushes": 2}
    codes, record = run_ranks(
        "swarm.board", tmp_path, {**params, "publish": "replace"}, 2, monkeypatch
    )
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    read = (
        "verify faults: read EIO 1, first writer r0 final read of board b0: read of "
        f"{board} raised EIO"
    )
    error = _error(f"{read}; 0 of 1 files checked")
    if wrong:
        error = _error(
            f"board {board} is not generation 4 before read of {board} raised EIO; "
            f"{read}; 1 of 1 files checked",
            "verify_mismatch",
        )
    assert (codes, record["error"]) == ([4, 4], error)


def test_board_wrong_final_bytes_survive_a_failed_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held writer's final board with a flipped byte fails the run with
    `verify_mismatch` when the `stat` of the board's path then fails with EIO,
    which follows the wrong board as the writer's failure."""
    armed = threading.local()
    real = swarm_board.BoardScenario._final_board

    def final_board(self: swarm_board.BoardScenario, *args: Any) -> Any:
        if self._own is None:
            return real(self, *args)
        data = bytearray(self._own.read_bytes())
        data[-1] ^= 1
        self._own.write_bytes(data)
        armed.on = True
        try:
            return real(self, *args)
        finally:
            armed.on = False

    def stat(path: str | Path, **kwargs: Any) -> os.stat_result:
        if getattr(armed, "on", False) and str(path).endswith("/boards/b0"):
            raise OSError(errno.EIO, "planted stat", str(path))
        return _real_stat(path, **kwargs)

    monkeypatch.setattr(swarm_board.BoardScenario, "_final_board", final_board)
    monkeypatch.setattr(os, "stat", stat)
    params = {**_HELD, "check": "digest"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"board {board} is not generation 9; verify faults: stat EIO "
            f"1, first writer r0 final read of board b0: stat of {board} raised EIO; "
            "1 of 1 files checked",
            "rank": 0,
            "capability": None,
        },
    )


def _fail_held_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the writer's second append fail as a write that moved nothing."""
    real = posix.write_full
    calls = itertools.count(1)

    def write_full(fd: int, view: memoryview) -> int:
        if next(calls) == 2:
            raise posix.IoError("write gave EIO after 0 of 128 bytes")
        return real(fd, view)

    monkeypatch.setattr(swarm_board, "write_full", write_full)


def _fail_held_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the writer's first `fdatasync` fail with EIO."""

    def fdatasync(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "fdatasync", fdatasync)


def _fail_held_close(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the close of the writer's held fd fail with EIO after it closed."""
    real_open, real_close = os.open, os.close
    held: list[int] = []

    def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        if str(path).endswith("boards/b0") and flags & os.O_APPEND:
            held.append(fd)
        return fd

    def close(fd: int) -> None:
        # Take the fd out of held while it is still open, since another rank's
        # open may get the same number once it is closed.
        failing = fd in held
        if failing:
            held.remove(fd)
        real_close(fd)
        if failing:
            raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", close)


@pytest.mark.parametrize(
    ("plant", "kind", "message"),
    [
        (
            _fail_held_write,
            "io_error",
            (
                "writer r0 append of generation 2 to board {board}: write gave EIO "
                "after 0 of 128 bytes"
            ),
        ),
        (
            _fail_held_sync,
            "io_error",
            "writer r0 append of generation 1 to board {board}: fdatasync gave EIO",
        ),
        (
            _fail_held_close,
            "scenario_error",
            (
                "verify faults: close EIO 1, first writer r0 final read of board b0: "
                "close of {board} raised EIO; 0 of 1 files checked"
            ),
        ),
    ],
    ids=["write", "fdatasync", "close"],
)
def test_held_writer_error_names_board(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[pytest.MonkeyPatch], None],
    kind: str,
    message: str,
) -> None:
    """A failed append or sync of the held board fails every rank with rank 0's
    `io_error`, naming the writer, the generation, and the board, and a failed
    close names the writer and the board. No fd of the board stays open."""
    plant(monkeypatch)
    params = {**_HELD, "flush": "fdatasync", "check": "size"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    open_fds = [
        fd for fd in os.listdir("/proc/self/fd") if str(board) in _fd_target(fd)
    ]
    assert (codes, record["error"], open_fds) == (
        [4, 4],
        {
            "kind": kind,
            "message": message.format(board=board),
            "rank": 0,
            "capability": None,
        },
        [],
    )


@pytest.mark.parametrize(
    ("earlier", "close_eio", "expected_codes", "kind", "message", "rank", "teardown"),
    [
        pytest.param(
            "write",
            True,
            [4, 4],
            "io_error",
            "writer r0 append of generation 2 to board {board}: write gave EIO "
            "after 0 of 128 bytes; rank 0 also failed, io_error: "
            "close of {board} raised EIO",
            0,
            "failed",
            id="write-eio",
        ),
        pytest.param(
            "write",
            False,
            [4, 4],
            "io_error",
            "writer r0 append of generation 2 to board {board}: write gave EIO "
            "after 0 of 128 bytes",
            0,
            "done",
            id="write-healthy",
        ),
        pytest.param(
            "lost",
            True,
            [4],
            "io_error",
            "close of {board} raised EIO; rank 1 also failed, rank_lost: lost rank 1",
            0,
            "failed",
            id="lost-eio",
        ),
        pytest.param(
            "lost",
            False,
            [4],
            "rank_lost",
            "lost rank 1",
            1,
            "failed",
            id="lost-healthy",
        ),
    ],
)
def test_held_writer_release_close_error_reaches_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    earlier: str,
    close_eio: bool,
    expected_codes: list[int],
    kind: str,
    message: str,
    rank: int,
    teardown: str,
) -> None:
    """Writer r0's second append fails, or reader r1 is lost in `visibility`, so
    verify never runs and release closes the held fd, once. A close EIO there
    fails `teardown`, follows the append error that every rank agreed on as a
    note, and leads the loss."""
    real_open, real_close = os.open, os.close
    held: int | None = None
    closes: list[str] = []

    def spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal held
        fd = real_open(path, flags, *args, **kwargs)
        if str(path).endswith("/boards/b0") and flags & os.O_APPEND:
            held = fd
        elif fd == held:
            held = None
        return fd

    def spy_close(fd: int) -> None:
        is_held = fd == held
        fail = is_held and close_eio and not closes
        if is_held:
            closes.append(threading.current_thread().name)
        real_close(fd)
        if fail:
            raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    if earlier == "write":
        _fail_held_write(monkeypatch)
    else:
        run_phase = swarm_board.BoardScenario.run_phase

        def lose_reader(
            self: swarm_board.BoardScenario,
            phase: PhaseSpec,
            ctx: RunContext,
            params: swarm_board.BoardParams,
            rec: Recorder,
        ) -> None:
            if (
                threading.current_thread().name == "rank1"
                and phase.name == "visibility"
            ):
                drop_rank(ctx.comm)
            run_phase(self, phase, ctx, params, rec)

        monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", lose_reader)
    params = {**_HELD, "flush": "fdatasync", "check": "size"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = tmp_path / f"prism-{record['run_id']}" / "boards" / "b0"
    assert (codes, record["error"], record["teardown"], closes) == (
        expected_codes,
        {
            "kind": kind,
            "message": message.format(board=board),
            "rank": rank,
            "capability": None,
        },
        teardown,
        ["rank0"],
    )


def test_board_release_clears_the_fd_before_a_failed_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Release takes the held fd out of the writer before it closes it, so a close
    that raises EIO leaves no fd behind, and a second release closes nothing."""
    scenario = swarm_board.BoardScenario()
    params = swarm_board.BoardParams(
        publish="append", writer_fd="held", placement="same_node"
    )
    ctx = _context(tmp_path, 0, 2, 2)
    board = tmp_path / "b0"
    fd = os.open(board, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    monkeypatch.setattr(scenario, "_own", board)
    monkeypatch.setattr(scenario, "_fd", fd)
    message = re.escape(f"close of {board} raised EIO")
    real_close = os.close
    closes: list[int] = []

    def spy_close(closed_fd: int) -> None:
        closes.append(closed_fd)
        real_close(closed_fd)
        if len(closes) == 1:
            raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(os, "close", spy_close)
        with pytest.raises(IoError, match=rf"^{message}\Z"):
            scenario.release(ctx, params)
        scenario.release(ctx, params)
    assert (scenario._fd, closes) == (None, [fd])


@pytest.mark.parametrize("close_eio", [False, True], ids=["healthy", "eio"])
def test_board_writer_sigterm_keeps_only_the_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_eio: bool
) -> None:
    """SIGTERM stops writer rank 1 as its first phase starts. Release closes its
    board once. The record keeps only the rank loss even if the close fails."""
    closes = sigterm_rank1(
        monkeypatch,
        swarm_board.BoardScenario,
        lambda path, flags: path.endswith("/boards/b1") and bool(flags & os.O_APPEND),
        close_eio,
    )
    params = {**_HELD, "flush": "fdatasync", "check": "size", "boards": 2}
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    assert (codes, record["error"], record["teardown"], len(closes)) == (
        [4, 143, 4],
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        "failed",
        1,
    )


def _fd_target(fd: str) -> str:
    """What fd `fd` of this process names, or "" once it has closed."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except FileNotFoundError:
        return ""


def _fail_final_read(monkeypatch: pytest.MonkeyPatch, call: str) -> None:
    """Make the writer's final read of board b0 in verify meet EIO: its `read`, the
    `close` after its whole read, the `stat` of the board after it, or, for `held
    close`, the close of the writer's held fd before it."""
    if call == "held close":
        _fail_held_close(monkeypatch)
        return
    armed = threading.local()
    real_final, real_read = swarm_board.BoardScenario._final_board, read_whole_and_close

    def final_board(self: swarm_board.BoardScenario, *args: Any) -> Any:
        armed.on = True
        try:
            return real_final(self, *args)
        finally:
            armed.on = False

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        data, shut = real_read(path)
        if getattr(armed, "on", False) and call == "read":
            return Fault("read", "EIO", str(path)), shut
        if getattr(armed, "on", False) and call == "close":
            return data, Fault("close", "EIO", str(path))
        return data, shut

    def stat(path: str | Path, **kwargs: Any) -> os.stat_result:
        if call == "stat" and getattr(armed, "on", False):
            raise OSError(errno.EIO, "planted stat", str(path))
        return _real_stat(path, **kwargs)

    monkeypatch.setattr(swarm_board.BoardScenario, "_final_board", final_board)
    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    monkeypatch.setattr(os, "stat", stat)


@pytest.mark.parametrize(
    ("call", "checked"),
    [("read", 0), ("close", 1), ("stat", 1), ("held close", 0)],
)
def test_board_writer_fault_keeps_the_readers_hazards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, checked: int
) -> None:
    """A writer's final read whose read, close, or stat meets EIO, or whose held fd
    fails to close before it, counts as a fault of rank 0's verify, so every rank
    returns its doc and rank 0's judge still records both phases' `stale_read`
    from the reader's."""
    _fail_final_read(monkeypatch, call)
    params = {
        "placement": "same_node",
        "publish": "append",
        "writer_fd": "held",
        "check": "size",
        "post_size": 64,
        "flushes": 2,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    syscall = call.split()[-1]
    keys = ("method", "polls", "first_try_stale", "timeouts", "pollers")
    reads = [
        (p["name"], [read[k] for k in keys] if read else None)
        for p in record["phases"]
        for read in [(p["hazards"] or {}).get("stale_read")]
    ]
    assert (codes, record["error"], reads) == (
        [4, 4],
        _error(
            f"verify faults: {syscall} EIO 1, first writer r0 final read of board b0: "
            f"{syscall} of {board} raised EIO; {checked} of 1 files checked"
        ),
        [
            ("visibility", ["stat", 2, 0, 0, 1]),
            ("race", ["stat", 0, 0, 0, 1]),
            ("race-publish", None),
            ("append", None),
        ],
    )


@pytest.mark.parametrize(
    ("check", "torn", "writer_fd", "left"),
    [
        ("held", False, "held", True),
        ("digest", False, "held", True),
        ("held", True, "held", False),
        ("digest", False, "close", True),
    ],
    ids=["held-fd", "reopen", "torn-ends-board", "close"],
)
def test_race_timed_out_lists_boards_left_unfinished(
    tmp_path: Path, check: str, torn: bool, writer_fd: str, left: bool
) -> None:
    """A race reader whose board holds generation 2 of 3 when `timeout_s` ends
    its reads lists the board's path in its raw doc's `timed_out`, under either
    writer. A board whose torn generation ended its reads is not listed."""
    params = swarm_board.BoardParams(
        **{**_HELD, "writer_fd": writer_fd, "check": check, "timeout_s": 1e-6}
    )
    data = bytearray(swarm_board._board(params, 0, 2))
    if torn:
        data[70] ^= 1
    scenario = swarm_board.BoardScenario()
    scenario._boards = {0: tmp_path / "b0"}
    scenario._boards[0].write_bytes(data)
    scenario._finals = {0: swarm_board._board(params, 0, 3)}
    scenario._final = 3
    ctx = _context(tmp_path, 1, 2, 2, clock=TickingClock())
    race = scenario.phases(params)[1]
    rec = Recorder(ctx.clock, rank=1, name="race", kind=race.kind, t0_ns=0)
    scenario.run_phase(race, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    for fd in ctx.deferred_fds:
        os.close(fd)
    want = [str(tmp_path / "b0")] if left else []
    assert ctx.raw_docs["race"]["timed_out"] == want


def test_held_params_pool_with_defaults() -> None:
    """A version 7 record without the params that version 7 added shares its cell
    with one that holds their defaults, and a held writer's record, whose
    durability is `fdatasync`, gets its own."""
    base = {"placement": "same_node", "flushes": 5}
    close = {"writer_fd": "close", "flush": "none", "change": "grow", "key_dirs": 1}
    held = {"publish": "append", "writer_fd": "held", "flush": "fdatasync"}
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="visibility"),
            scenario="swarm.board",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 7, "durability": durability})
        for minute, (params, durability) in enumerate(
            [(base, "close"), (base | close, "close"), (base | held, "fdatasync")]
        )
    ]
    runs = build_summary(records).runs
    assert [(r.cell == runs[0].cell, r.durability) for r in runs] == [
        (True, "close"),
        (True, "close"),
        (False, "fdatasync"),
    ]


@pytest.mark.parametrize("check", ["held", "size", "digest"])
def test_board_raw_side_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    params = {
        "placement": "same_node",
        "publish": "append",
        "check": check,
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 5,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    raw = tmp_path / "out" / f"{record['run_id']}-swarm"
    assert (codes, sorted(p.name for p in raw.iterdir())) == (
        [0, 0, 0],
        ["r1-race.json", "r1-visibility.json", "r2-race.json", "r2-visibility.json"],
    )
    for reader in ("r1", "r2"):
        doc = json.loads((raw / f"{reader}-visibility.json").read_text())
        sums = [
            sum(doc[k]["counts"].values())
            for k in ("delay_lower", "delay_upper", "width", "try")
        ]
        assert (doc["polls"], sums, doc["witness"]) == (
            5,
            [5 - doc["timeouts"]] * 4,
            {},
        )
        race = json.loads((raw / f"{reader}-race.json").read_text())
        assert (race["polls"], race["witness"]) == (0, {})
        faults = [(d["estale"], d["faults"], "fault_first" in d) for d in (doc, race)]
        assert faults == [(0, {}, False), (0, {}, False)]
    method = {"held": "held fd", "size": "stat", "digest": "reopen"}[check]
    reads = [
        (p["name"], (p["hazards"] or {}).get("stale_read")) for p in record["phases"]
    ]
    assert [
        (name, (r["method"], r["polls"], r["pollers"]) if r else None)
        for name, r in reads
    ] == [
        ("visibility", (method, 10, 2)),
        ("race", (method, 0, 2)),
        ("race-publish", None),
    ]


def test_board_quiet_polls_sit_outside_the_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 2,
        "quiet_ms": 50,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    visibility = record["phases"][0]
    assert (codes, visibility["ops"]) == ([0, 0], 2)
    timed = 2 * visibility["latency"]["mean_ns"]
    assert visibility["wall_ns"] - timed >= 100_000_000, (visibility["wall_ns"], timed)


def test_cross_readers() -> None:
    assert cross_readers(0, range(1, 32), 8, "cross_node") == list(range(8, 32))
    assert cross_readers(8, range(10, 32), 8, "cross_node") == list(range(16, 32))
    assert cross_readers(0, range(1, 32), 8, "same_node") == list(range(1, 32))


@pytest.mark.parametrize(
    ("scenario", "message"),
    [
        pytest.param(
            "swarm.board",
            "swarm.board needs more ranks than boards, got 1 and 1; launch at least "
            "2 ranks or lower boards",
            id="board",
        ),
        pytest.param(
            "swarm.publish",
            "swarm.publish needs at least one publisher and one evaluator, got 1 "
            "ranks and 1 evaluators; launch at least 2 ranks or lower evaluators",
            id="publish",
        ),
        pytest.param(
            "swarm.checkout",
            "swarm.checkout needs at least one experimenter, got 1 ranks and 1 "
            "readers; launch at least 2 ranks or lower readers",
            id="checkout",
        ),
    ],
)
def test_one_rank_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, message: str
) -> None:
    params = {"placement": "same_node"}
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"]) == (
        [2],
        {"kind": "context_conflict", "message": message, "rank": 0, "capability": None},
    )


@pytest.mark.parametrize(
    ("scenario", "params"),
    [
        ("swarm.board", {}),
        ("swarm.state", {}),
        ("swarm.publish", {}),
        ("swarm.sqlite", {"share": "file", "journal": "delete"}),
        ("swarm.checkout", {}),
    ],
)
def test_cross_one_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
) -> None:
    codes, record = run_ranks(scenario, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]["kind"]) == ([2, 2], "context_conflict")
    assert record["error"]["message"].startswith(
        "placement=cross_node needs at least 2 nodes"
    )


@pytest.mark.parametrize(
    ("scenario", "params", "world", "message"),
    [
        # Two nodes of 4 ranks: writers 0 to 4 leave readers 5 to 7, all on writer
        # 4's node.
        pytest.param(
            "swarm.board",
            {"boards": 5},
            8,
            "writer 4 has no reader on another node",
            id="board_no_cross_reader",
        ),
        # Two nodes of 4 ranks: the one evaluator, rank 7, sits on publisher 4's
        # node.
        pytest.param(
            "swarm.publish",
            {"evaluators": 1},
            8,
            "publisher 4 has no evaluator on another node; set evaluators to 2 or "
            "more, so evaluators sit on 2 nodes",
            id="publish_no_cross_evaluator",
        ),
    ],
)
def test_setup_conflict(
    tmp_path: Path, scenario: str, params: dict[str, Any], world: int, message: str
) -> None:
    cls = load_scenario(scenario)
    with pytest.raises(ContextConflict) as err:
        cls().setup(_context(tmp_path, 0, world, 4), cls.Params.model_validate(params))
    assert err.value.message == message


@pytest.mark.parametrize(
    ("publish", "prop", "promised"),
    [
        ("replace", "atomic_replace", True),
        ("append", "append_atomic", True),
        # Promised nowhere, so torn race reads leave the run ok.
        ("rewrite", "inplace_atomic", False),
    ],
)
def test_board_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publish: Publish,
    prop: str,
    promised: bool,
) -> None:
    params = {
        "placement": "same_node",
        "publish": publish,
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 3,
        "check": "digest",
        "poll_interval_ms": 1,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    assert codes == [0, 0, 0], record["error"]
    # One writer and two readers: each reader op polls the one board, and every
    # visibility read is 2 posts of 64 bytes per generation.
    assert [p["name"] for p in record["phases"]] == [
        "visibility",
        "race",
        "race-publish",
    ]
    assert _rows(record)[0] == ("visibility", 6, 2 * (128 + 256 + 384))
    assert _rows(record)[2] == (
        "race-publish",
        3,
        (3 if publish == "append" else 4 + 5 + 6) * 128,
    )
    rows = _semantics(record)
    assert rows[:2] == [
        ("close_to_open", True, 6, 0),
        ("visible_within_timeout", False, 6, 0),
    ]
    # The race read count varies, and a promised violation would fail the run.
    assert (rows[2][:2], rows[2][2] > 0) == ((prop, promised), True)


@pytest.mark.parametrize("moved", [1, 0])
def test_board_short_append_is_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved: int
) -> None:
    # The first append to b0 moves `moved` of its 64 bytes. Writing the rest by a
    # second call would publish one generation in two appends, so the writer
    # stops instead, and no reader judges a 65-byte board as torn.
    real_write = os.write
    cut: list[str] = []

    def short_write(fd: int, data: bytes) -> int:
        path = os.readlink(f"/proc/self/fd/{fd}")
        if not cut and path.endswith("/boards/b0"):
            cut.append(path)
            return real_write(fd, bytes(data)[:moved]) if moved else 0
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", short_write)
    params = {
        "placement": "same_node",
        "publish": "append",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 1,
        "check": "digest",
        "timeout_s": 1,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    violated = [s["property"] for s in record["semantics"] if s["violations"]]
    assert (codes, record["error"], violated) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": f"append of 64 bytes to {cut[0]} wrote {moved}",
            "rank": 0,
            "capability": None,
        },
        [],
    )


def test_rewrite_publishes_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The write lands in b0 itself, emptied in place. Boards only grow, so a missing
    # truncate or a rename leaves the same bytes.
    board = tmp_path / "prism-r" / "boards" / "b0"
    writes: list[tuple[int, int]] = []

    def write_spy(fd: int, view: memoryview) -> int:
        st = board.stat()
        writes.append((st.st_size, st.st_ino))
        return posix.write_full(fd, view)

    scenario = swarm_board.BoardScenario()
    params = swarm_board.BoardParams(
        placement="same_node",
        publish="rewrite",
        post_size=64,
        posts_per_flush=2,
        flushes=2,
    )
    ctx = _context(tmp_path, 0, 2, 2)
    visibility = scenario.phases(params)[0]
    scenario.setup(ctx, params)
    monkeypatch.setattr(swarm_board, "write_full", write_spy)
    ino = board.stat().st_ino
    rec = Recorder(ctx.clock, rank=0, name="visibility", kind=visibility.kind, t0_ns=0)
    scenario.run_phase(visibility, ctx, params, rec)
    assert (writes, board.read_bytes()) == ([(0, ino), (0, ino)], _replace(2))


def _posts(gen: int, posts: int) -> bytes:
    """Board 0 with `posts` 64-byte posts, each stamped `gen`."""
    return b"".join(board_record(0, gen, j, 64, 0) for j in range(posts))


@pytest.mark.parametrize(
    ("change", "gen", "posts"),
    [
        ("grow", 3, 12),
        ("same_size", 0, 4),
        ("same_size", 3, 4),
        ("shrink", 0, 164),
        ("shrink", 3, 152),
        ("shrink", 40, 4),
    ],
)
def test_board_posts(change: swarm_board.Change, gen: int, posts: int) -> None:
    assert swarm_board.board_posts(change, gen, 4, 20) == posts


@pytest.mark.parametrize(
    ("publish", "change", "data", "expected"),
    [
        pytest.param("replace", "same_size", _posts(5, 2), (5, None), id="same-whole"),
        pytest.param(
            "replace",
            "same_size",
            _posts(5, 1) + _posts(6, 2)[64:],
            (None, "short"),
            id="same-mixed",
        ),
        # Generation 2 of 3 flushes holds (2 * 3 + 1 - 2) * 2 posts.
        pytest.param("replace", "shrink", _posts(2, 10), (2, None), id="shrink-whole"),
        pytest.param(
            "replace", "shrink", _posts(2, 8), (None, "short"), id="shrink-short"
        ),
        pytest.param("replace", "same_size", b"", (None, "short"), id="same-empty"),
        pytest.param("replace", "shrink", b"", (None, "short"), id="shrink-empty"),
        pytest.param("copyfile", "grow", b"", (None, "short"), id="copyfile-empty"),
        pytest.param("copyfile", "grow", _posts(2, 4), (2, None), id="copyfile-whole"),
    ],
)
def test_classify_board_change(
    publish: Publish,
    change: swarm_board.Change,
    data: bytes,
    expected: tuple[int | None, Defect | None],
) -> None:
    got = classify_board(data, publish, 2, 64, 0, 0, change, 3)
    assert got == ReadObs(*expected)


@pytest.mark.parametrize(
    ("change", "posts"), [("grow", 0), ("same_size", 1), ("shrink", 5)]
)
def test_board_setup_writes_generation_0(
    tmp_path: Path, change: swarm_board.Change, posts: int
) -> None:
    params = swarm_board.BoardParams(
        placement="same_node",
        change=change,
        check="digest",
        post_size=64,
        posts_per_flush=1,
        flushes=2,
    )
    swarm_board.BoardScenario().setup(_context(tmp_path, 0, 2, 2), params)
    board = tmp_path / "prism-r" / "boards" / "b0"
    assert board.read_bytes() == _posts(0, posts)


class _TracedOs:
    """The `os` of `swarm_board` for one copy: logs each call of `open`, `close`,
    `stat`, `sendfile`, and `unlink`, with its path under `root` and flags, its
    offset for `sendfile`, and nothing for `close`, and makes call `nth` of `fail`
    raise EIO."""

    def __init__(self, root: Path, fail: str = "", nth: int = 0) -> None:
        self.root, self.fail, self.nth = root, fail, nth
        self.calls: list[tuple[object, ...]] = []

    def __getattr__(self, name: str) -> Any:
        real = getattr(os, name)
        if name not in ("open", "close", "stat", "sendfile", "unlink"):
            return real

        def call(*args: Any) -> Any:
            if name == "sendfile":
                shown: list[object] = [args[2]]
            elif name == "close":
                shown = []
            else:
                shown = [os.path.relpath(args[0], self.root), *args[1:]]
            self.calls.append((name, *shown))
            if name == self.fail and sum(c[0] == name for c in self.calls) == self.nth:
                raise OSError(errno.EIO, "Input/output error")
            return real(*args)

        return call


def test_copyfile_copies_over_the_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    board = tmp_path / "b0"
    board.write_bytes(_posts(1, 2))
    traced = _TracedOs(tmp_path)
    monkeypatch.setattr(swarm_board, "os", traced)
    monkeypatch.setattr(faults, "os", traced)
    swarm_board._copy_over(board, _posts(2, 4), Durability.CLOSE)
    # Every close goes through `faults`, the board's own by apply_durability.
    assert traced.calls == [
        ("open", "b0.tmp", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644),
        ("close",),
        ("stat", "b0.tmp"),
        ("stat", "b0"),
        ("open", "b0.tmp", os.O_RDONLY),
        ("open", "b0", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644),
        ("sendfile", 0),
        ("sendfile", 256),
        ("close",),
        ("close",),
        ("unlink", "b0.tmp"),
    ]
    assert (board.read_bytes(), os.listdir(tmp_path)) == (_posts(2, 4), ["b0"])


@pytest.mark.parametrize(
    ("fail", "nth", "said"),
    [
        ("close", 1, "close of {board}.tmp raised EIO"),
        ("stat", 2, "copy of {board}.tmp over {board}: stat gave EIO"),
        ("open", 3, "copy of {board}.tmp over {board}: open gave EIO"),
        ("sendfile", 1, "copy of {board}.tmp over {board}: sendfile gave EIO"),
        ("close", 2, "close of {board} raised EIO"),
        ("close", 3, "close of {board}.tmp raised EIO"),
        ("unlink", 1, "copy of {board}.tmp over {board}: unlink gave EIO"),
    ],
)
def test_copyfile_error_names_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: str, nth: int, said: str
) -> None:
    board = tmp_path / "b0"
    board.write_bytes(b"")
    traced = _TracedOs(tmp_path, fail, nth)
    monkeypatch.setattr(swarm_board, "os", traced)
    monkeypatch.setattr(faults, "os", traced)
    with pytest.raises(posix.IoError) as err:
        swarm_board._copy_over(board, _posts(1, 2), Durability.CLOSE)
    assert err.value.message == said.format(board=board)


def test_copyfile_refuses_a_left_temp(tmp_path: Path) -> None:
    board = tmp_path / "b0"
    board.write_bytes(b"")
    (tmp_path / "b0.tmp").write_bytes(b"")
    with pytest.raises(posix.IoError) as err:
        swarm_board._copy_over(board, _posts(1, 2), Durability.CLOSE)
    assert err.value.message == f"copy of {board}.tmp over {board}: open gave EEXIST"


def _boards_on_one_clock(
    monkeypatch: pytest.MonkeyPatch, writers: int
) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put every rank of a
    `swarm.board` run on one `SharedClock` and hold the race's readers for its
    `writers`. A race reader's stat of a board waits until the board has a
    publish this reader has not seen, or every writer has ended its race, and
    only a stat that no new publish released moves the clock, by 10 ms. So a
    reader's `timeout_s` runs out only after every writer's last publish,
    however the host stalls a rank thread. The writers never wait for a reader,
    so a stalled reader can skip a generation."""
    publish, race, stat = (
        swarm_board._publish,
        swarm_board.BoardScenario._race,
        faults.stat_size,
    )
    clock = SharedClock()
    turn = threading.Condition()
    published: Counter[str] = Counter()
    seen: dict[tuple[int, str], int] = {}
    ended = [0]
    racing = threading.local()

    def counted(path: Path, params: swarm_board.BoardParams, data: bytes) -> None:
        publish(path, params, data)
        with turn:
            published[str(path)] += 1
            turn.notify_all()

    def raced(self: swarm_board.BoardScenario, *args: Any) -> None:
        racing.on = self._own is None
        try:
            race(self, *args)
        finally:
            racing.on = False
            if self._own is not None:
                with turn:
                    ended[0] += 1
                    turn.notify_all()

    def held(path: str | Path) -> int | Fault:
        if not getattr(racing, "on", False):
            return stat(path)
        board, key = str(path), (threading.get_ident(), str(path))
        with turn:
            assert turn.wait_for(
                lambda: published[board] > seen.get(key, 0) or ended[0] == writers,
                HANG_S,
            ), f"no publish came to {board} in {HANG_S} s"
            fresh = published[board] > seen.get(key, 0)
            seen[key] = published[board]
        got = stat(path)
        if not fresh:
            clock.advance(10**7)
        return got

    monkeypatch.setattr(swarm_board, "_publish", counted)
    monkeypatch.setattr(swarm_board.BoardScenario, "_race", raced)
    monkeypatch.setattr(swarm_board, "stat_size", held)
    return {"clock": clock, "sleep": clock.advance}


@pytest.mark.parametrize("publish", ["rewrite", "replace", "copyfile"])
@pytest.mark.parametrize(
    ("change", "moved"),
    # Each first try reads the new generation, 1, 2, and 3 posts of 64 bytes under
    # grow, 1 each under same_size, and 6, 5, and 4 under shrink.
    [("grow", 384), ("same_size", 192), ("shrink", 960)],
)
def test_board_change_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publish: Publish,
    change: swarm_board.Change,
    moved: int,
) -> None:
    params = {
        "placement": "same_node",
        "publish": publish,
        "change": change,
        "check": "digest",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 3,
        "timeout_s": 2.0,
    }
    timing = _boards_on_one_clock(monkeypatch, 1)
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    assert codes == [0, 0], record["error"]
    assert _rows(record)[0] == ("visibility", 3, moved)
    assert _semantics(record)[:2] == [
        ("close_to_open", True, 3, 0),
        ("visible_within_timeout", False, 3, 0),
    ]
    assert _semantics(record)[2][:2] == (
        "atomic_replace" if publish == "replace" else "inplace_atomic",
        publish == "replace",
    )


def test_same_size_poll_waits_for_the_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Generation 1 twice, then 2, all 128 bytes: the poll for generation 2 ends on
    # the third try, and the first earlier read is kept.
    clock = FakeClock()
    _slow_reads(monkeypatch, clock, [_posts(1, 2), _posts(1, 2), _posts(2, 2)])
    got = swarm_board._await_size(
        tmp_path / "b0",
        128,
        "digest",
        10 * 10**9,
        clock,
        FaultTally(),
        "r",
        end_gen=2,
    )
    assert got == (
        _posts(2, 2),
        False,
        384,
        _posts(1, 2),
        2,
        (1_200_000_000, 1_800_000_000),
        3,
        None,
        False,
        None,
    )


@pytest.mark.parametrize(
    ("change", "publish", "promised"),
    [
        ("same_size", "copyfile", False),
        ("same_size", "rewrite", False),
        # A rename makes a new file, and a size change shows at open.
        ("same_size", "replace", True),
        ("grow", "copyfile", True),
    ],
)
def test_same_size_drops_nfs_close_to_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    publish: str,
    promised: bool,
) -> None:
    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    params = {
        "placement": "same_node",
        "change": change,
        "publish": publish,
        "check": "digest",
        "post_size": 64,
        "flushes": 2,
        "timeout_s": 2.0,
    }
    timing = _boards_on_one_clock(monkeypatch, 1)
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, probe=nfs, **timing
    )
    assert codes == [0, 0], record["error"]
    assert _semantics(record)[0][:2] == ("close_to_open", promised)


def test_board_key_dirs_spread_the_boards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published: set[str] = set()
    real = swarm_board._publish

    def publish(path: Path, params: swarm_board.BoardParams, data: bytes) -> None:
        published.add(str(path.relative_to(path.parents[2])))
        real(path, params, data)

    monkeypatch.setattr(swarm_board, "_publish", publish)
    params = {
        "placement": "same_node",
        "boards": 3,
        "key_dirs": 2,
        "post_size": 64,
        "flushes": 2,
        "timeout_s": 2.0,
    }
    timing = _boards_on_one_clock(monkeypatch, 3)
    codes, record = run_ranks("swarm.board", tmp_path, params, 4, monkeypatch, **timing)
    assert codes == [0] * 4, record["error"]
    assert published == {"boards/d0/b0", "boards/d1/b1", "boards/d0/b2"}


@pytest.mark.parametrize(
    ("interval_ms", "sleeps"),
    [
        # 4 ms of building leaves 6 ms of each 10 ms interval to sleep.
        pytest.param(10, [6_000_000, 6_000_000], id="interval-above-build"),
        pytest.param(3, [0, 0], id="build-above-interval"),
    ],
)
def test_board_writer_builds_each_generation_when_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval_ms: int, sleeps: list[int]
) -> None:
    # Each build takes 4 ms on the fake clock. The writer builds generations 0 and
    # 1 in setup, 2 in visibility round 0 and 3 in round 1, none in its last
    # round, 4 in the call deferred past visibility, and 5 and 6 after the race's
    # first two publishes, none after its last.
    params = swarm_board.BoardParams(
        placement="same_node",
        post_size=64,
        posts_per_flush=1,
        flushes=3,
        flush_interval_ms=interval_ms,
        duration_s=None,
    )
    clock = FakeClock()
    stage = ["setup"]
    built: list[tuple[str, int]] = []
    real_board = swarm_board._board

    def build(
        params: swarm_board.BoardParams, writer: int, gen: int, start: int = 0
    ) -> bytes:
        clock.advance(4_000_000)
        built.append((stage[0], gen))
        return real_board(params, writer, gen, start)

    monkeypatch.setattr(swarm_board, "_board", build)
    slept: list[int] = []
    ctx = _context(tmp_path, 0, 2, 2, LocalComm(), clock, slept.append)
    scenario = swarm_board.BoardScenario()
    scenario.setup(ctx, params)
    for phase in scenario.phases(params):
        if phase.window is not None:
            continue
        stage[0] = phase.name
        rec = Recorder(clock, rank=0, name=phase.name, kind=phase.kind, t0_ns=0)
        if phase.name == "race":
            ctx.co_recorders["race-publish"] = rec.co("race-publish")
        scenario.run_phase(phase, ctx, params, rec)
        stage[0] = "deferred"
        for call in ctx.deferred_calls:
            call()
        ctx.deferred_calls.clear()
    assert (built, slept) == (
        [
            ("setup", 0),
            ("setup", 1),
            ("visibility", 2),
            ("visibility", 3),
            ("deferred", 4),
            ("race", 5),
            ("race", 6),
        ],
        sleeps,
    )


def test_board_spans_exclude_poll_and_classify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the reader's 50 ms poll sleep and each of its 4 reads classified, 1 s each,
    # advance the clock, so every span that holds neither lasts 0 ns. The race
    # starts on generation 3 of 4, and the read that returns it lands the final
    # board, so the reader sleeps once between its two tries.
    params = swarm_board.BoardParams(
        placement="same_node", post_size=64, flushes=2, poll_interval_ms=50
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    writer = _Writer(board, params)
    clock = FakeClock()

    def slow_classify(*args: Any) -> ReadObs:
        clock.advance(10**9)
        return classify_board(*args)

    def read(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if data == writer.boards[2]:
            board.write_bytes(writer.boards[3])
        return data

    monkeypatch.setattr(swarm_board, "classify_board", slow_classify)
    _via_read_whole(monkeypatch, read)
    ctx = _context(tmp_path, 1, 2, 2, writer, clock, clock.advance)
    scenario = swarm_board.BoardScenario()
    scenario.setup(ctx, params)
    spans: dict[str, list[int]] = {}
    for phase in scenario.phases(params):
        if phase.window is not None:
            continue
        if phase.name == "race":
            swarm_board._publish(board, params, writer.boards[2])
        rec = Recorder(
            clock, rank=1, name=phase.name, kind=phase.kind, t0_ns=clock.now_ns()
        )
        scenario.run_phase(phase, ctx, params, rec)
        timed = rec.finish(clock.now_ns())
        assert isinstance(timed.latencies_ns, array)
        spans[phase.name] = timed.latencies_ns.tolist()
        for call in ctx.deferred_calls:
            call()
        ctx.deferred_calls.clear()
    assert (spans, clock.now_ns()) == (
        {"visibility": [0, 0], "race": [0, 0]},
        4 * 10**9 + 50_000_000,
    )


_real_rename = os.rename
_real_read_bytes = Path.read_bytes


def _via_read_whole(mp: pytest.MonkeyPatch, fake: Callable[[Path], bytes]) -> None:
    """Make `read_whole_and_close` of `swarm_board` read by `fake` and name its
    `OSError` a read, with no close that fails."""

    def read_whole(path: str | Path) -> object:
        try:
            return fake(Path(path))
        except OSError as err:
            return classify(err, "read", path)

    mp.setattr(
        swarm_board, "read_whole_and_close", lambda path: (read_whole(path), None)
    )


_real_stat = os.stat


def _generation(size: int) -> int:
    """The generation a board of `size` bytes holds, at four 64-byte posts a flush."""
    return size // 256


def _publishing(src: str, dst: str | Path) -> int | None:
    """The generation that renaming `src` to `dst` publishes to board b0, if any."""
    return (
        _generation(os.stat(src).st_size) if str(dst).endswith("/boards/b0") else None
    )


def _eio_publishing_gen2(src: str, dst: str | Path) -> None:
    if _publishing(src, dst) == 2:
        raise OSError(errno.EIO, "injected EIO")
    _real_rename(src, dst)


@pytest.mark.parametrize(
    ("owner", "attr", "fake", "rank"),
    [
        pytest.param(os, "rename", _eio_publishing_gen2, 0, id="writer"),
    ],
)
def test_failed_rank_names_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    attr: str,
    fake: Callable[..., Any],
    rank: int,
) -> None:
    # One rank fails in round 2 of 4. timeout_s is above the 5 s rendezvous timeout,
    # so a peer left polling or waiting would surface as rank_lost.
    monkeypatch.setattr(owner, attr, fake)
    params = {"placement": "same_node", "post_size": 64, "flushes": 4, "timeout_s": 30}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"], record["phases"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "[Errno 5] injected EIO",
            "rank": rank,
            "capability": None,
        },
        [],
    )


@pytest.mark.parametrize(
    ("lost", "kind", "message", "late"),
    [
        # Round 1 of visibility polls for generation 2, which never lands, so both
        # readers time out before a read and close_to_open is inconclusive, which
        # proves no wrong data.
        pytest.param(
            2,
            "scenario_error",
            re.escape(
                "close_to_open inconclusive, 2 of 6 timed out, first reader r1 board "
                "<w>/boards/b0 round 1: timed out before a read"
            ),
            2,
            id="visibility",
        ),
        # Race readers wait out timeout_s for generation 6, the final board, so
        # each counts b0 as timed out and the promised atomic_replace is
        # inconclusive, which follows the writer's wrong final board as the
        # failure of reader r1, which counted the first timeout, and the wrong
        # board fails verify. A reader logs a read when
        # the size changed, so its reads depend on how its tries fell between the
        # writer's publishes. Both readers share one clock, so r2's stat of
        # generation 5 can end r1's wait before r1 reads generation 5, or before
        # r1 reads at all.
        pytest.param(
            6,
            "verify_mismatch",
            r"board <w>/boards/b0 is not generation 6; rank 1 also failed, "
            r"scenario_error: atomic_replace inconclusive, 2 of [3-8] timed out, "
            r"first reader r1 board <w>/boards/b0: timed out "
            r"(before a read|after [1-3] reads?, highest generation [3-5])",
            0,
            id="race",
        ),
    ],
)
def test_board_lost_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lost: int,
    kind: str,
    message: str,
    late: int,
) -> None:
    # Every generation that lands gets 30 s, which no host load uses up. Once the
    # lost one is dropped, each stat that still finds the generation before it
    # steps the clock past timeout_s, so only the polls for the lost one time out.
    clock = SteppedClock()
    dropped = threading.Event()

    def lossy(src: str, dst: str | Path) -> None:
        if _publishing(src, dst) == lost:
            dropped.set()
        else:
            _real_rename(src, dst)

    def stat(path: str | Path, **kwargs: Any) -> os.stat_result:
        st = _real_stat(path, **kwargs)
        held = _generation(st.st_size) if str(path).endswith("/boards/b0") else None
        if dropped.is_set() and held == lost - 1:
            clock.step(30 * 10**9)
        return st

    monkeypatch.setattr(os, "rename", lossy)
    monkeypatch.setattr(os, "stat", stat)
    params = {"placement": "same_node", "post_size": 64, "flushes": 3, "timeout_s": 30}
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 3, monkeypatch, clock=clock
    )
    work = re.escape(f"{tmp_path}/prism-{record['run_id']}")
    pattern = message.replace("<w>", work)
    assert re.fullmatch(pattern, record["error"]["message"]), record["error"]
    assert (codes, record["error"]["kind"], _semantics(record)[:2]) == (
        [4, 4, 4],
        kind,
        [("close_to_open", True, 6, 0), ("visible_within_timeout", False, 6, late)],
    )


def test_board_later_writers_wrong_board_fails_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With two boards, writer rank 1 loses its final publish, so race readers
    time out waiting for generation 6 of b1 and the promised atomic_replace is
    inconclusive. Writer rank 0's board is right and every rank raises the
    timeout, but writer rank 1 recorded b1's wrong board as it read it, so the
    run fails with `verify_mismatch` and rank 1's rank, the timeout after it."""
    clock = SteppedClock()
    dropped = threading.Event()

    def lossy(src: str, dst: str | Path) -> None:
        if str(dst).endswith("/boards/b1") and _generation(os.stat(src).st_size) == 6:
            dropped.set()
        else:
            _real_rename(src, dst)

    def stat(path: str | Path, **kwargs: Any) -> os.stat_result:
        st = _real_stat(path, **kwargs)
        held = _generation(st.st_size) if str(path).endswith("/boards/b1") else None
        if dropped.is_set() and held == 5:
            clock.step(30 * 10**9)
        return st

    monkeypatch.setattr(os, "rename", lossy)
    monkeypatch.setattr(os, "stat", stat)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "flushes": 3,
        "timeout_s": 30,
        "boards": 2,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 4, monkeypatch, clock=clock
    )
    error = record["error"]
    boards = re.escape(f"{tmp_path}/prism-{record['run_id']}/boards")
    assert re.fullmatch(
        rf"board {boards}/b1 is not generation 6; rank [23] also failed, "
        rf"scenario_error: atomic_replace inconclusive, [1-9]\d* of \d+ timed out, "
        rf"first reader r[23] board {boards}/b[01]: timed out .*",
        error["message"],
    ), error
    race = [s for s in record["semantics"] if s["property"] == "atomic_replace"]
    assert (codes, error["kind"], error["rank"], _semantics(record)[:2]) == (
        [4, 4, 4, 4],
        "verify_mismatch",
        1,
        [("close_to_open", True, 12, 0), ("visible_within_timeout", False, 12, 0)],
    )
    assert [(s["promised"], s["violations"], s["timed_out"] > 0) for s in race] == [
        (True, 0, True)
    ]


def _raise_in(monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> str:
    """Make `owner.<name>` raise `RuntimeError("planted <name>")`, and return the
    words."""
    planted = f"planted {name}"

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(planted)

    monkeypatch.setattr(owner, name, broken)
    return planted


def _error(planted: str, kind: str = "scenario_error", rank: int = 0) -> dict[str, Any]:
    """Return the record's error of kind `kind` with message `planted`."""
    return {"kind": kind, "message": planted, "rank": rank, "capability": None}


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(swarm_board, "stale_read", id="stale_read"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("wrong", [True, False])
def test_board_wrong_final_board_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    wrong: bool,
) -> None:
    """Writer rank 0's board with a flipped byte fails the run with
    `verify_mismatch` even when rank 0's stale_read aggregation raises, which
    follows it as rank 0's failure, and the aggregation alone fails the run with
    `scenario_error` and its own words, the run of
    test_board_teardown_removes_own_board."""
    planted = _raise_in(monkeypatch, owner, name)
    if wrong:
        real = swarm_board.BoardScenario.verify

        def verify(
            self: swarm_board.BoardScenario, ctx: RunContext, params: Any
        ) -> Any:
            if self._own is not None:
                data = bytearray(self._own.read_bytes())
                data[-1] ^= 1
                self._own.write_bytes(data)
            return real(self, ctx, params)

        monkeypatch.setattr(swarm_board.BoardScenario, "verify", verify)
    params = {"placement": "same_node", "post_size": 64, "flushes": 2}
    codes, record = run_ranks(
        "swarm.board", tmp_path, {**params, "publish": "replace"}, 2, monkeypatch
    )
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    error = _error(planted)
    if wrong:
        error = _error(
            f"board {board} is not generation 4; rank 0 also failed, "
            f"scenario_error: {planted}",
            "verify_mismatch",
        )
    assert (codes, record["error"]) == ([4, 4], error)


@pytest.mark.parametrize(
    ("writer", "at"),
    [
        pytest.param(0, 0, id="gather"),
        pytest.param(0, 1, id="checks"),
        pytest.param(1, 0, id="writer1-gather"),
    ],
)
def test_board_wrong_final_board_survives_a_rank_lost_in_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writer: int, at: int
) -> None:
    """Writer `writer` reads its final board with a flipped byte in verify, and
    the job's last rank, a reader, is lost at the gather or at the broadcast of
    the verify step's agreement, where rank 0 meets the loss. Writer 0 runs in a
    job of 2 ranks and 1 board, and writer 1 in a job of 3 ranks and 2 boards.
    The record keeps the wrong board as `verify_mismatch` of its writer, with the
    loss after it."""
    real = swarm_board.BoardScenario.verify

    def verify(self: swarm_board.BoardScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank == writer:
            assert self._own is not None
            data = bytearray(self._own.read_bytes())
            data[-1] ^= 1
            self._own.write_bytes(data)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_board.BoardScenario, "verify", verify)
    lost = writer + 1
    lose_after_verify(monkeypatch, swarm_board.BoardScenario, at=at, rank=lost)
    params = {"placement": "same_node", "post_size": 64, "flushes": 2}
    params |= {"publish": "replace", "boards": writer + 1}
    codes, record = run_ranks("swarm.board", tmp_path, params, lost + 1, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b{writer}"
    assert (codes, record["error"]) == (
        [4] * lost,
        _error(
            f"board {board} is not generation 4; rank {lost} also failed, rank_lost: "
            f"lost rank {lost}",
            "verify_mismatch",
            writer,
        ),
    )


_TORN = (
    "atomic_replace violated 1 of {n}, first reader r1 board {board} read 1: a torn "
    "file"
)


@pytest.mark.parametrize(
    ("phase", "witness", "later"),
    [
        pytest.param(
            "visibility",
            "close_to_open violated 1 of {n}, first reader r1 board {board} round 1: "
            "read generation 1, published 2",
            AFTER_PHASE,
            id="visibility",
        ),
        pytest.param("race", _TORN, AFTER_PHASE, id="race"),
        pytest.param(
            "race",
            _TORN,
            "; rank 1 also failed, scenario_error: planted read bug",
            id="race-own-raise",
        ),
    ],
)
def test_board_wrong_read_survives_a_failed_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    witness: str,
    later: str,
) -> None:
    """A reader's read of an older generation in `visibility`, or of a torn board
    in `race`, which it judges in the phase, still fails the run with
    `verify_mismatch` when the phase then fails and no verify runs, and the
    record keeps the witnessed check. With `race-own-raise` the reader's next
    read raises, so its phase ends before the reads it kept for verify."""
    armed = threading.local()
    served: list[int] = []
    own = later != AFTER_PHASE

    def wrong_once(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if served and own and getattr(armed, "phase", None) == phase:
            raise RuntimeError("planted read bug")
        if path.name != "b0" or served or getattr(armed, "phase", None) != phase:
            return data
        if phase == "visibility" and len(data) == 128:
            served.append(len(data))
            return board_record(0, 1, 0, 64, 0)
        if phase == "race":
            served.append(len(data))
            return data[:-1] + bytes([data[-1] ^ 1])
        return data

    real_run = swarm_board.BoardScenario.run_phase

    def run_phase(self: Any, spec: PhaseSpec, *rest: Any) -> None:
        armed.phase = spec.name
        real_run(self, spec, *rest)

    _via_read_whole(monkeypatch, wrong_once)
    monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", run_phase)
    if not own:
        fail_after_phase(monkeypatch, swarm_board.BoardScenario, phase)
    params = {
        "placement": "same_node",
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    prop = witness.split()[0]
    checks = {c[0]: c for c in _semantics(record)}
    n = checks[prop][2]
    assert (codes, record["error"]["kind"], checks[prop][1], checks[prop][3]) == (
        [4, 4],
        "verify_mismatch",
        True,
        1,
    )
    assert record["error"]["message"] == witness.format(board=board, n=n) + later


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("boards", [1, 2])
def test_board_poll_read_survives_a_later_raise_in_its_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, boards: int
) -> None:
    """In round 1 the last reader's first read of b0 returns generation 1 after the
    writer closed generation 2. Then, in the same round, a try raises the `kind`
    error: with one board the next try of b0's poll, with two the first try of
    b1's. The raise ends the phase before the round is judged, and the stale read
    still fails the run with `verify_mismatch`, the raise after it."""
    reads: list[str] = []

    def read(path: str | Path) -> tuple[bytes, None]:
        p = Path(path)
        data = _real_read_bytes(p)
        if len(data) == 128:
            reads.append(p.name)
            if reads == ["b0"]:
                return board_record(0, 1, 0, 64, 0), None
            if p.name == f"b{boards - 1}" and reads.count(p.name) == 3 - boards:
                later_error(kind, str(p))
        return data, None

    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    params = {
        "placement": "same_node",
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "boards": boards,
    }
    world = boards + 1
    codes, record = run_ranks("swarm.board", tmp_path, params, world, monkeypatch)
    root = f"{tmp_path}/prism-{record['run_id']}/boards"
    reader = world - 1
    # Round 0's polls are judged, and of round 1 b0's poll: its first earlier
    # read alone with one board, and the poll that ended on its next try with two.
    first = (
        f"close_to_open violated 1 of {boards + 1}, first reader r{reader} board "
        f"{root}/b0 round 1: read generation 1, published 2; rank {reader} "
    )
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4] * world,
        "verify_mismatch",
        [
            ("close_to_open", True, boards + 1, 1),
            ("visible_within_timeout", False, 2 * boards - 1, 0),
        ],
    )
    assert message.startswith(first + later_words(kind, f"{root}/b{boards - 1}"))


@pytest.mark.parametrize(
    ("opens", "params"),
    [
        pytest.param(False, {"check": "size"}, id="round-size"),
        pytest.param(False, {"check": "digest"}, id="round-digest"),
        pytest.param(False, {"check": "digest", "quiet_ms": 1}, id="quiet-digest"),
        pytest.param(True, {"check": "held", "publish": "append"}, id="open-held"),
    ],
)
def test_board_reader_error_ends_every_rank_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opens: bool, params: Any
) -> None:
    """Reader rank 1's first read of b0, in a poll of round 0 of 3 or in a quiet
    poll before it, or under `check=held` its first open of b0, runs out of
    descriptors. Every rank ends the phase with the reader's error at the
    agreement of the step it failed in."""
    fired: list[str] = []
    name = "open_fd" if opens else "read_whole_and_close"
    real = getattr(swarm_board, name)

    def first_fails(path: str | Path, *args: Any) -> Any:
        if Path(path).name == "b0" and not fired:
            fired.append(str(path))
            later_error("EMFILE", str(path))
        return real(path, *args)

    monkeypatch.setattr(swarm_board, name, first_fails)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 3,
        "duration_s": None,
        **params,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    error = record["error"]
    assert (codes, error["kind"], error["rank"], fired) == (
        [4, 4],
        "scenario_error",
        1,
        [board],
    )
    assert error["message"].startswith(
        f"open of {board} raised EMFILE: the client ran out of file descriptors"
    ), error


def test_board_late_poll_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In round 1 the reader's first read of b0 is stale and the clock steps
    `timeout_s`, so its next try, which sees generation 2, starts at the
    deadline: a late poll and a stale read. Phase `visibility` then fails, so no
    verify runs, and the record still holds both witnessed checks, the
    unpromised `visible_within_timeout` among them."""
    clock = SteppedClock()
    stepped: list[int] = []

    def read(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if path.name == "b0" and len(data) == 128 and not stepped:
            stepped.append(1)
            clock.step(30 * 10**9)
            return board_record(0, 1, 0, 64, 0)
        return data

    _via_read_whole(monkeypatch, read)
    fail_after_phase(monkeypatch, swarm_board.BoardScenario, "visibility")
    params = {
        "placement": "same_node",
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "timeout_s": 30,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 2, 1), ("visible_within_timeout", False, 2, 1)],
    )


@pytest.mark.parametrize("check", ["digest", "held"])
def test_board_race_keeps_its_raw_doc_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: str
) -> None:
    """The reader's first `race` read of b0 meets EIO, and its next read runs out
    of descriptors, under `check=digest` a read of the whole board and under
    `check=held` a read through the held fd. The run fails with the raise,
    followed by the EIO as a storage error of the phase, and the reader's raw
    doc of `race` counts the EIO in its one try and lists no board as timed out."""
    armed = threading.local()
    reads: list[str] = []
    syscall: Syscall = "pread" if check == "held" else "read"

    def planted(path: str | Path) -> Fault:
        reads.append(str(path))
        if len(reads) == 1:
            return Fault(syscall, "EIO", str(path))
        later_error("EMFILE", str(path))

    def read_whole(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        if getattr(armed, "race", False):
            return planted(path), None
        return read_whole_and_close(path)

    def read_held(fd: int, offset: int, path: Path) -> bytes | Fault:
        if getattr(armed, "race", False):
            return planted(path)
        return read_from(fd, offset, path)

    real_run = swarm_board.BoardScenario.run_phase

    def run_phase(
        self: swarm_board.BoardScenario, spec: PhaseSpec, ctx: RunContext, *rest: Any
    ) -> None:
        armed.race = spec.name == "race" and ctx.rank.rank == 1
        try:
            real_run(self, spec, ctx, *rest)
        finally:
            armed.race = False

    monkeypatch.setattr(swarm_board, "read_whole_and_close", read_whole)
    monkeypatch.setattr(swarm_board, "read_from", read_held)
    monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", run_phase)
    params = (
        {**_HELD, "check": "held"}
        if check == "held"
        else {
            "placement": "same_node",
            "flushes": 5,
            "timeout_s": 10,
            "duration_s": None,
            "check": "digest",
        }
    )
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    eio = f"reader r1 board b0 read 1: {syscall} of {board} raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r1-race.json"
    doc = json.loads(raw.read_text())
    assert (codes, record["error"], {k: doc[k] for k in _RACE_KEPT}) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {board} {EMFILE_WORDS}; rank 1 also failed, io_error: race "
                f"faults: {syscall} EIO 1, first {eio}; 0 of 0 reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {
            "tries": 1,
            "faults": {f"{syscall} EIO": 1},
            "fault_first": {f"{syscall} EIO": eio},
            "timed_out": [],
        },
    )


_RACE_KEPT = ("tries", "faults", "fault_first", "timed_out")
"""The fields of a race reader's raw doc that a raise after its first try fixes."""


def test_board_race_read_after_the_first_survives_a_failed_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's second `race` read of b0 is torn, after a whole first read.
    Phase `race` then fails, so no verify runs, and the run still fails with
    `verify_mismatch` naming that read, which the reader witnessed as it judged
    it. The writer publishes its last generation only after the reader's first
    read, which therefore never finds the final board, so a second read always
    follows it."""
    armed = threading.local()
    reads: list[int] = []
    first = threading.Event()

    def torn_second(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if path.name != "b0" or getattr(armed, "phase", None) != "race":
            return data
        reads.append(len(data))
        first.set()
        if len(reads) == 2:
            return data[:-1] + bytes([data[-1] ^ 1])
        return data

    real_run = swarm_board.BoardScenario.run_phase

    def run_phase(self: Any, spec: PhaseSpec, *rest: Any) -> None:
        armed.phase = spec.name
        real_run(self, spec, *rest)

    real_put = swarm_board.BoardScenario._put

    def put(self: Any, params: Any, data: bytes, rank: int, gen: int) -> None:
        if getattr(armed, "phase", None) == "race" and gen == self._final:
            assert first.wait(HANG_S), "the reader never read b0 in race"
        real_put(self, params, data, rank, gen)

    _via_read_whole(monkeypatch, torn_second)
    monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_board.BoardScenario, "_put", put)
    fail_after_phase(monkeypatch, swarm_board.BoardScenario, "race")
    params = {
        "placement": "same_node",
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    # The reader judges each race read it makes, as many as it makes before
    # the final board.
    *visibility, (prop, promised, judged, violations) = _semantics(record)
    assert (codes, record["error"]["kind"], visibility) == (
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 2, 0), ("visible_within_timeout", False, 2, 0)],
    )
    assert (prop, promised, violations, judged >= 2) == (
        "atomic_replace",
        True,
        1,
        True,
    )
    assert record["error"]["message"] == (
        f"atomic_replace violated 1 of {judged}, first reader r1 board {board} read "
        f"2: a torn file{AFTER_PHASE}"
    )


def test_board_reached_after_the_deadline_is_not_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reader r2 polls boards b0 and b1. In round 1 its first read of b0 is stale,
    and the clock steps 30 s, `timeout_s`, so its next try of b0, which sees
    generation 2, starts at the deadline. b1 held generation 2 the whole time,
    but the reader first tries it only then. No try of b1 missed the change, so
    its poll decides nothing about the timeout, and only b0's poll is late."""
    clock = SteppedClock()
    stepped: list[int] = []

    def read(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if path.name == "b0" and len(data) == 128 and not stepped:
            stepped.append(1)
            clock.step(30 * 10**9)
            return board_record(0, 1, 0, 64, 0)
        return data

    _via_read_whole(monkeypatch, read)
    params = {
        "placement": "same_node",
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "boards": 2,
        "timeout_s": 30,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 3, monkeypatch, clock=clock
    )
    within = [
        (s["checked"], s["violations"])
        for s in record["semantics"]
        if s["property"] == "visible_within_timeout"
    ]
    # b0 and b1 in round 0, b0 in round 1: three polls judged, one late.
    assert (codes[2], within) == (4, [(3, 1)])


@pytest.mark.parametrize("publish", ["rewrite", "replace", "append"])
def test_board_stale_read_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish: Publish
) -> None:
    # In round 1 the reader's first read of b0 returns generation 1 whole, after the
    # writer closed generation 2, and its retry reads generation 2. The op counts
    # both reads, and the stale one fails close_to_open though the poll ended fresh.
    served: list[int] = []

    def stale_once(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if path.name == "b0" and len(data) == 128 and not served:
            served.append(len(data))
            return board_record(0, 1, 0, 64, 0)
        return data

    _via_read_whole(monkeypatch, stale_once)
    params = {
        "placement": "same_node",
        "publish": publish,
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]["message"], _rows(record)[0]) == (
        [4, 4],
        (
            f"close_to_open violated 1 of 2, first reader r1 board {tmp_path}/prism-"
            f"{record['run_id']}/boards/b0 round 1: read generation 1, published 2"
        ),
        ("visibility", 2, 64 + 64 + 128),
    )
    # The failed run keeps the hazards, which rank 0 records before the checks.
    read = record["phases"][0]["hazards"]["stale_read"]
    assert (read["polls"], read["first_try_stale"], read["method"]) == (2, 1, "reopen")
    assert re.fullmatch(
        r"reader r1 board b0 round 1: 1 stale try, seen at most [\d.]+ \S+ after "
        r"the publish",
        read["witness"],
    ), read["witness"]


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("stale", [True, False])
def test_board_final_read_raise_keeps_a_stale_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool, kind: str
) -> None:
    """A stale read in the phase and a writer's final board read in verify that
    raises, out of descriptors, EIO, or a bug, fail the run with the failed
    close_to_open check on both ranks. The raise alone keeps its
    `scenario_error`."""
    served: list[int] = []
    armed = threading.local()

    def stale_once(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if stale and path.name == "b0" and len(data) == 128 and not served:
            served.append(len(data))
            return board_record(0, 1, 0, 64, 0)
        return data

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        # As `_via_read_whole` reads, but the writer's verify read raises.
        if getattr(armed, "on", False):
            later_error(kind, str(path))
        try:
            return stale_once(Path(path)), None
        except OSError as err:
            return classify(err, "read", path), None

    real_verify = swarm_board.BoardScenario.verify

    def verify(self: swarm_board.BoardScenario, ctx: RunContext, params: Any) -> Any:
        armed.on = self._own is not None
        return real_verify(self, ctx, params)

    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    monkeypatch.setattr(swarm_board.BoardScenario, "verify", verify)
    params = {
        "placement": "same_node",
        "publish": "rewrite",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    error = record["error"]
    if not stale:
        message = f"also failed, scenario_error: {error['message']}"
        assert (codes, error["kind"], message.startswith(later_words(kind, board))) == (
            [4, 4],
            "scenario_error",
            True,
        )
        return
    witness = (
        f"close_to_open violated 1 of 2, first reader r1 board {board} round 1: read "
        "generation 1, published 2"
    )
    assert (
        codes,
        error["kind"],
        error["rank"],
        error["message"].startswith(witness),
    ) == (
        [4, 4],
        "verify_mismatch",
        1,
        True,
    )


def test_same_size_stale_read_is_a_stale_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every generation is one 64-byte post. In round 1 the reader's first read
    # returns generation 1 after the writer closed generation 2, so the poll tries
    # again until a read carries generation 2, and the stale try fails
    # close_to_open.
    served: list[bytes] = []

    def stale_once(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if data == board_record(0, 2, 0, 64, 0) and not served:
            served.append(data)
            return board_record(0, 1, 0, 64, 0)
        return data

    _via_read_whole(monkeypatch, stale_once)
    params = {
        "placement": "same_node",
        "publish": "copyfile",
        "change": "same_size",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]["message"], _rows(record)[0]) == (
        [4, 4],
        (
            f"close_to_open violated 1 of 2, first reader r1 board {tmp_path}/prism-"
            f"{record['run_id']}/boards/b0 round 1: read generation 1, published 2"
        ),
        ("visibility", 2, 64 + 64 + 64),
    )
    assert record["phases"][0]["hazards"]["stale_read"]["first_try_stale"] == 1


@pytest.mark.parametrize(
    ("tries", "late", "held"),
    [
        pytest.param(1, 0, 0, id="torn-then-whole"),
        pytest.param(None, 1, 0, id="torn-until-timeout"),
        pytest.param(1, 0, 1000, id="race-reads-over-999"),
    ],
)
def test_board_torn_try_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tries: int | None,
    late: int,
    held: int,
) -> None:
    """Each round gets 30 s, which no host load uses up. A board torn on every
    read steps the clock past timeout_s with each one, so only the poll for
    generation 2 times out, on its second try. In the race phase only the
    reader's first read tears, whichever generation it finds, since the thread
    ranks' scheduling decides which. The writer starts its race once the reader
    has read `held` times, so with `held` 1000 the race check counts more than
    999 reads, which the record writes without a thousands separator."""
    served = itertools.count()
    raced: list[Path] = []
    clock = SteppedClock()
    racing = threading.Event()
    read = threading.Condition()
    real_race = swarm_board.BoardScenario._race

    def racing_race(
        self: swarm_board.BoardScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: swarm_board.BoardParams,
        rec: Recorder,
    ) -> None:
        racing.set()
        if self._own is not None:
            with read:
                assert read.wait_for(lambda: len(raced) >= held, HANG_S), (
                    f"the reader read {len(raced)} times in {HANG_S} s"
                )
        real_race(self, phase, ctx, params, rec)

    def torn(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if racing.is_set():
            if path.name != "b0":
                return data
            with read:
                raced.append(path)
                read.notify_all()
                return data[:32] if len(raced) == 1 else data
        gen2 = path.name == "b0" and len(data) == 128
        if gen2 and tries is None:
            clock.step(30 * 10**9)
        if gen2 and (tries is None or next(served) < tries):
            return data[:32]
        return data

    monkeypatch.setattr(swarm_board.BoardScenario, "_race", racing_race)
    _via_read_whole(monkeypatch, torn)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "timeout_s": 30,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, clock=clock
    )
    board = f"reader r1 board {tmp_path}/prism-{record['run_id']}/boards/b0"
    [race] = [c for c in _semantics(record) if c[0] == "atomic_replace"]
    assert (codes, record["error"]["message"]) == (
        [4, 4],
        (
            f"close_to_open violated 1 of 2, first {board} round 1: read a torn "
            "file, published 2; rank 1 also failed, verify_mismatch: "
            f"atomic_replace violated 1 of {race[2]}, first {board} read 1: a torn "
            "file"
        ),
    )
    assert (_semantics(record)[:2], race[1], race[3], race[2] >= held) == (
        [("close_to_open", True, 2, 1), ("visible_within_timeout", False, 2, late)],
        True,
        1,
        True,
    )


class _Writer(LocalComm):
    """Rank 1's comm in a world of two whose rank 0 writes board `board`, in the
    three steps of each `visibility` round: the first runs the round when rank 1
    wants it, the second publishes rank 0's next generation of `boards`, built up
    front, as rank 0 does once a round starts, and the third holds the polls. A
    gather returns None, as on any rank but 0, and the two broadcasts of a step
    return the agreement, no failure and no rank's part raised, and then the
    step's result."""

    def __init__(self, board: Path, params: swarm_board.BoardParams) -> None:
        self.board, self.params, self.gen = board, params, 0
        self.boards = [
            swarm_board._board(params, 0, g) for g in range(1, 2 * params.flushes + 1)
        ]
        self.steps = 0
        self.said: list[Any] = []

    def publish_next(self) -> None:
        self.gen += 1
        swarm_board._publish(self.board, self.params, self.boards[self.gen - 1])

    def gather(self, obj: Any, keep_late: bool = False) -> Any:
        step, self.steps = self.steps % 3, self.steps + 1
        if step == 1:
            self.publish_next()
        result = bool(obj[2]) if step == 0 else [None, obj[2]]
        self.said = [[None, False], result]
        return None

    def broadcast(self, obj: Any) -> Any:
        return self.said.pop(0)


def test_board_brackets_each_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each round, `a` reads t, the writer's publish moves the clock 40 ns before
    # `b`, and the one read reads t + 40 before and t + 43 after, so the bracket is
    # [max(0, 40 - 40), 43 - 0], 43 wide.
    params = swarm_board.BoardParams(
        placement="same_node", post_size=64, flushes=2, check="digest"
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    clock = FakeClock()
    publish = swarm_board._publish

    def slow_publish(*args: Any) -> None:
        clock.advance(40)
        publish(*args)

    def read(path: Path) -> bytes:
        clock.advance(3)
        return _real_read_bytes(path)

    monkeypatch.setattr(swarm_board, "_publish", slow_publish)
    _via_read_whole(monkeypatch, read)
    ctx = _context(tmp_path, 1, 2, 2, _Writer(board, params), clock)
    scenario = swarm_board.BoardScenario()
    scenario.setup(ctx, params)
    visibility = scenario.phases(params)[0]
    rec = Recorder(
        FakeClock(), rank=1, name=visibility.name, kind=visibility.kind, t0_ns=0
    )
    scenario.run_phase(visibility, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    doc = ctx.raw_docs["visibility"]
    assert {
        k: doc[k]["counts"] for k in ("delay_lower", "delay_upper", "width", "try")
    } == {
        "delay_lower": {0: 2},
        "delay_upper": {43: 2},
        "width": {43: 2},
        "try": {3: 2},
    }


@pytest.mark.parametrize(
    ("rank", "expected"),
    [
        # Generation 2 while the reader polls generation 1, and generation 4 after
        # the race publishes generation 3. Generations 1 and 3 are built in setup
        # and in the deferred call, outside the windows.
        pytest.param(0, [2 * 10**9, 4 * 10**9], id="writer"),
        # Each read judged, one classify and one record per post: generations 1
        # and 2 in visibility, and in the race the final generation 4.
        pytest.param(
            1, [(1 + 1) * 10**9 + (1 + 2) * 10**9, (1 + 4) * 10**9], id="reader"
        ),
    ],
)
def test_board_window_holds_judging_and_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: int, expected: list[int]
) -> None:
    # Each record built and each read classified advances by 1 s a clock that
    # nothing else moves, so the window time outside the spans is the time they
    # took inside the window. The reader's race starts with the final board in
    # place, so it stops after one try.
    params = swarm_board.BoardParams(
        placement="same_node", post_size=64, posts_per_flush=1, flushes=2
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    writer = _Writer(board, params)
    clock = FakeClock()

    def slow(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            clock.advance(10**9)
            return real(*args)

        return call

    monkeypatch.setattr(swarm_board, "board_record", slow(board_record))
    monkeypatch.setattr(swarm_board, "classify_board", slow(classify_board))
    ctx = _context(tmp_path, rank, 2, 2, writer if rank else LocalComm(), clock)
    scenario = swarm_board.BoardScenario()
    scenario.setup(ctx, params)
    outside = []
    for phase in scenario.phases(params):
        if phase.window is not None:
            continue
        if rank and phase.name == "race":
            swarm_board._publish(board, params, writer.boards[-1])
        rec = Recorder(
            clock, rank=rank, name=phase.name, kind=phase.kind, t0_ns=clock.now_ns()
        )
        co = rec.co("race-publish") if phase.name == "race" else None
        if co is not None:
            ctx.co_recorders["race-publish"] = co
        scenario.run_phase(phase, ctx, params, rec)
        timed = rec.finish(clock.now_ns())
        assert isinstance(timed.latencies_ns, array)
        span_ns = sum(timed.latencies_ns)
        if co is not None:
            published = co.finish(timed.t1_ns)
            assert isinstance(published.latencies_ns, array)
            span_ns += sum(published.latencies_ns)
        outside.append(timed.t1_ns - timed.t0_ns - span_ns)
        for call in ctx.deferred_calls:
            call()
        ctx.deferred_calls.clear()
    scenario.verify(ctx, params)
    assert outside == expected


_BOARD_SMOKE: dict[str, Any] = json.loads(smoke.PARAMS.read_text())["swarm.board"]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(_BOARD_SMOKE, id="replace"),
        pytest.param(
            {**_BOARD_SMOKE, "publish": "append", "writer_fd": "held"}, id="held"
        ),
    ],
)
def test_board_race_writer_ends_the_window_as_a_working_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]
) -> None:
    """Run a board race whose final publish returns 0.2 s after the reader sees
    it. The record counts all five publishes, and the race window passes the
    window check with the writer as a working rank."""
    real_put = swarm_board.BoardScenario._put

    def put(
        self: swarm_board.BoardScenario,
        params: swarm_board.BoardParams,
        data: bytes,
        rank: int,
        gen: int,
    ) -> None:
        real_put(self, params, data, rank, gen)
        if gen == self._final:
            time.sleep(0.2)

    monkeypatch.setattr(swarm_board.BoardScenario, "_put", put)
    _, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    ops = next(
        (
            r["ops"]
            for phase in record["phases"]
            if phase["name"] == "race-publish"
            for r in phase["per_rank"]
            if r["rank"] == 0
        ),
        0,
    )
    race = [
        line for line in smoke.window_faults(record) if line.startswith("phase race")
    ]
    assert (record["status"], race, ops) == ("ok", [], 5)


@pytest.mark.parametrize("duration_s", [300.0, 0.0005])
def test_board_race_stops_on_final_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration_s: float
) -> None:
    # The race starts on generation 3 of 4. The read that returns it lands the final
    # board, so the reader reads twice and stops. Each read costs 1 ms on the fake
    # clock, so a reader that never stopped would read until the 200 ms timeout.
    # Phase `race` has no stonewall, so a reader whose first read ends past a
    # 0.5 ms `duration_s` still reads the final board.
    params = swarm_board.BoardParams(
        placement="same_node",
        post_size=64,
        flushes=2,
        check="digest",
        timeout_s=0.2,
        duration_s=duration_s,
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    writer = _Writer(board, params)
    board.write_bytes(writer.boards[2])
    clock = FakeClock()

    def read(path: Path) -> bytes:
        data = _real_read_bytes(path)
        clock.advance(1_000_000)
        if data == writer.boards[2]:
            board.write_bytes(writer.boards[3])
        return data

    _via_read_whole(monkeypatch, read)
    ctx = _context(tmp_path, 1, 2, 2, writer, clock)
    scenario = swarm_board.BoardScenario()
    scenario.setup(ctx, params)
    race = scenario.phases(params)[1]
    rec = Recorder(clock, rank=1, name="race", kind=race.kind, t0_ns=0)
    scenario.run_phase(race, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    scenario.verify(ctx, params)
    assert _folded(ctx)[1][-1] == ("atomic_replace", True, 2, 0)


@pytest.mark.parametrize("check", ["size", "digest"])
def test_board_slow_torn_read_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, check: Literal["size", "digest"]
) -> None:
    # In round 1 the reader's read of b0 takes 300 ms on the fake clock against a
    # 200 ms timeout and returns 128 bytes of generation 1 posts, a torn board. The
    # read started in time, so the poll is not late, and the read fails
    # close_to_open. The reader runs in process on the fake clock, so a slow round 0
    # under load cannot time out too.
    clock = FakeClock()
    served: list[int] = []

    def slow_torn(path: Path) -> bytes:
        data = _real_read_bytes(path)
        clock.advance(1_000_000)
        if path.name == "b0" and len(data) == 128 and not served:
            served.append(len(data))
            clock.advance(300_000_000)
            return board_record(0, 1, 0, 64, 0) * 2
        return data

    _via_read_whole(monkeypatch, slow_torn)
    params = swarm_board.BoardParams(
        placement="same_node",
        post_size=64,
        posts_per_flush=1,
        flushes=2,
        check=check,
        timeout_s=0.2,
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    comm = _Writer(board, params)
    ctx = _context(tmp_path, 1, 2, 2, comm, clock)
    scenario = swarm_board.BoardScenario()
    visibility = scenario.phases(params)[0]
    scenario.setup(ctx, params)
    rec = Recorder(clock, rank=1, name="visibility", kind=visibility.kind, t0_ns=0)
    scenario.run_phase(visibility, ctx, params, rec)
    for call in ctx.deferred_calls:
        call()
    scenario.verify(ctx, params)
    error, semantics = _folded(ctx)
    assert (error, semantics[:2]) == (
        (
            f"close_to_open violated 1 of 2, first reader r1 board {board} round 1: "
            "read a torn file, published 2"
        ),
        [("close_to_open", True, 2, 1), ("visible_within_timeout", False, 2, 0)],
    )


def _held_bytes(*roots: object) -> int:
    """The bytes in distinct `bytes` objects that `roots` reach through dicts,
    lists, tuples, and `partial` arguments."""
    held: dict[int, int] = {}
    stack = list(roots)
    while stack:
        obj = stack.pop()
        if isinstance(obj, bytes):
            held[id(obj)] = len(obj)
        elif isinstance(obj, dict):
            stack += obj.values()
        elif isinstance(obj, (list, tuple)):
            stack += obj
        elif isinstance(obj, partial):
            stack += obj.args
    return sum(held.values())


@pytest.mark.parametrize(
    ("rank", "writer_fd", "expected", "classified"),
    [
        # The next generation to publish, 128 bytes per generation: 1 after setup,
        # 3 after visibility, built in its round 1, and 6 after the race.
        pytest.param(0, "close", [128, 384, 768, 768], 0, id="writer"),
        # Only the 128 new bytes of the next generation, and from the race's
        # deferred call until append ends the 3 * 128 bytes of the generations
        # that append adds.
        pytest.param(0, "held", [128, 128, 128, 512, 128], 0, id="held-writer"),
        # Only the 768-byte final board, with every read judged and dropped. Its
        # 3 end reads and 2 stale reads of visibility are judged, and of its 7
        # race reads only the 4 that differ from the read before.
        pytest.param(1, "close", [768, 768, 768, 768], 3 + 2 + 4, id="reader"),
    ],
)
def test_board_keeps_no_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    writer_fd: Literal["close", "held"],
    expected: list[int],
    classified: int,
) -> None:
    # The reader's first try in visibility rounds 1 and 2 returns the generation
    # before, and its race reads generations 3 to 5 twice each, the writer
    # publishing the next after the second read, and then generation 6, the
    # final one. The bytes the scenario holds are counted after setup, after each
    # phase with its deferred calls, and after those calls.
    params = swarm_board.BoardParams(
        placement="same_node",
        publish="append" if writer_fd == "held" else "replace",
        writer_fd=writer_fd,
        post_size=64,
        posts_per_flush=2,
        flushes=3,
        check="digest",
    )
    board = tmp_path / "prism-r" / "boards" / "b0"
    board.parent.mkdir(parents=True)
    writer = _Writer(board, params)
    racing = [False]
    stale: set[int] = set()
    race_reads = itertools.count()

    def read(path: Path) -> bytes:
        data = _real_read_bytes(path)
        if not racing[0] and writer.gen > 1 and writer.gen not in stale:
            stale.add(writer.gen)
            return writer.boards[writer.gen - 2]
        if racing[0] and next(race_reads) % 2:
            writer.publish_next()
        return data

    judged: list[bytes] = []

    def classify(data: bytes, *rest: Any) -> ReadObs:
        judged.append(data)
        return classify_board(data, *rest)

    _via_read_whole(monkeypatch, read)
    monkeypatch.setattr(swarm_board, "classify_board", classify)
    scenario = swarm_board.BoardScenario()
    clock = FakeClock()
    ctx = _context(tmp_path, rank, 2, 2, writer if rank else LocalComm(), clock)
    scenario.setup(ctx, params)
    held = [_held_bytes(vars(scenario))]
    for phase in scenario.phases(params):
        if phase.window is not None:
            continue
        racing[0] = phase.name == "race"
        rec = Recorder(clock, rank=rank, name=phase.name, kind=phase.kind, t0_ns=0)
        if racing[0]:
            ctx.co_recorders["race-publish"] = rec.co("race-publish")
        scenario.run_phase(phase, ctx, params, rec)
        held.append(_held_bytes(vars(scenario), ctx.deferred_calls))
        for call in ctx.deferred_calls:
            call()
        ctx.deferred_calls.clear()
    held.append(_held_bytes(vars(scenario)))
    assert (held, len(judged)) == (expected, classified)


def _physical_memory(monkeypatch: pytest.MonkeyPatch, total: int) -> None:
    """Make `os.sysconf` report `total` bytes of physical memory in 1-byte pages."""
    real = os.sysconf
    fake = {"SC_PHYS_PAGES": total, "SC_PAGE_SIZE": 1}
    monkeypatch.setattr(os, "sysconf", lambda name: fake.get(name) or real(name))


@pytest.mark.parametrize(
    ("publish", "writer_fd", "rank", "world", "per_node", "boards", "need"),
    [
        # Verify's read of the writer's final board, generation 6 of 6 * 128
        # bytes, holds three copies of it beside the last board race built.
        ("replace", "close", 0, 3, 3, 1, 768 + 3 * 768),
        ("rewrite", "close", 0, 3, 3, 1, 768 + 3 * 768),
        # Race built only the 128 new bytes of its last generation.
        ("append", "close", 0, 3, 3, 1, 128 + 3 * 768),
        # A held writer's final board is generation 9, after phase append.
        ("append", "held", 0, 3, 3, 1, 128 + 3 * 1152),
        # Three of the largest board per judged board: the final board and two
        # reads.
        ("replace", "close", 1, 3, 3, 1, 2304),
        # Two nodes on a shared mount, so the share divides by 2 ranks per node.
        ("append", "close", 2, 4, 2, 2, 4608),
    ],
)
def test_board_memory_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publish: Publish,
    writer_fd: Literal["close", "held"],
    rank: int,
    world: int,
    per_node: int,
    boards: int,
    need: int,
) -> None:
    params = swarm_board.BoardParams(
        placement="same_node",
        publish=publish,
        writer_fd=writer_fd,
        boards=boards,
        post_size=64,
        posts_per_flush=2,
        flushes=3,
    )
    nfs = TargetInfo(
        path_template=str(tmp_path),
        path=str(tmp_path),
        fs_type="nfs4",
        block_size=4096,
        direct_io_supported=True,
        mount_source="server:/export",
        mount_options={},
    )
    monkeypatch.setattr(coord, "target_info", lambda path: nfs)
    ctx = _context(tmp_path, rank, world, per_node)
    scenario = swarm_board.BoardScenario()
    _physical_memory(monkeypatch, per_node * need - 1)
    with pytest.raises(ContextConflict) as err:
        scenario.setup(ctx, params)
    message = (
        f"swarm.board rank {rank} would keep {need} bytes of boards, more than "
        f"{need - 1}, the host's physical memory over {per_node} ranks per node. "
        "Lower flushes (3), posts_per_flush (2), or post_size (64)"
    )
    assert (err.value.message, _held_bytes(vars(scenario))) == (message, 0)
    _physical_memory(monkeypatch, per_node * need)
    scenario.setup(ctx, params)
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)


@pytest.mark.parametrize(
    ("change", "rank", "need"),
    [
        # The largest board is generation 0 under shrink, (2 * 3 + 1) * 128 bytes:
        # two for the writer, three for the reader.
        ("shrink", 0, 1792),
        ("shrink", 1, 2688),
        # Every generation is 128 bytes under same_size.
        ("same_size", 1, 384),
    ],
)
def test_board_memory_bound_follows_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: swarm_board.Change,
    rank: int,
    need: int,
) -> None:
    params = swarm_board.BoardParams(
        placement="same_node",
        change=change,
        check="digest",
        post_size=64,
        posts_per_flush=2,
        flushes=3,
    )
    _physical_memory(monkeypatch, 3 * need - 1)
    with pytest.raises(ContextConflict, match=f"would keep {need} bytes of boards"):
        swarm_board.BoardScenario().setup(_context(tmp_path, rank, 3, 3), params)


def test_board_memory_bound_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each rank's share is 2303 bytes. The writer keeps 3072 for verify's read of
    # its final board and each reader 2304, so every rank fails setup and every
    # rank ends with rank 0's error, which names the readers' after it.
    _physical_memory(monkeypatch, 3 * 2303)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 3,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    tail = (
        "bytes of boards, more than 2303, the host's physical memory over 3 ranks "
        "per node. Lower flushes (3), posts_per_flush (2), or post_size (64)"
    )
    assert (codes, record["error"]) == (
        [2, 2, 2],
        {
            "kind": "context_conflict",
            "message": f"swarm.board rank 0 would keep 3072 {tail}; rank 1 also "
            f"failed, context_conflict: swarm.board rank 1 would keep 2304 {tail}; "
            "rank 2 also failed, context_conflict: swarm.board rank 2 would keep "
            f"2304 {tail}",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        pytest.param(
            "atomic_replace violated 150 of 1950, first reader r4 board b0 read 2: "
            "stat of <w>/boards/b0 raised ENOENT",
            "atomic_replace violated: stat ENOENT 150 in 1,500,000 calls (100 per "
            "1M); open ENOENT 0 in 1,800 calls; read ENOENT 0 in 1,800 calls, first "
            "reader r4 board b0 read 2: stat of <w>/boards/b0 raised ENOENT",
            id="verify-mismatch",
        ),
        pytest.param(
            "swarm.board rank 1 stopped reading in phase race. Violations so far: "
            "close_to_open 0 of 3, atomic_replace 150 of 1950",
            "swarm.board rank 1 stopped reading in phase race. Violations so far: "
            "close_to_open 0 of 3, atomic_replace: stat ENOENT 150 in 1,500,000 "
            "calls (100 per 1M); open ENOENT 0 in 1,800 calls; read ENOENT 0 in 1,800 "
            "calls",
            id="stopped-reader",
        ),
    ],
)
def test_fill_calls_rewords_an_old_records_error(message: str, expected: str) -> None:
    """A record written before PRISM kept the calls of its race check takes
    them from the readers' raw docs, and its stored error message then gives the
    misses by call in place of violations over judged reads, 150 of 1950, whose
    1950 counts 1800 whole reads and 150 missing stats, not the 1,500,000 stats.
    A reader's doc without `calls` leaves the record as it was, since sums
    without that reader's calls would count its misses as torn reads."""
    checks = [
        SemanticsCheck(
            property="close_to_open",
            promised=True,
            checked=3,
            violations=0,
            example=None,
        ),
        SemanticsCheck(
            property="atomic_replace",
            promised=True,
            checked=1950,
            violations=150,
            example="reader r4 board b0 read 2",
        ),
    ]
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message=message, rank=0)
    record = make_record(
        make_phase([(0, 10**9, 0, 10)], name="race"),
        scenario="swarm.board",
        params={"check": "size"},
        status="failed",
        error=error,
        semantics=checks,
    )
    docs = [
        None,
        {
            "calls": {"stat": 1_000_000, "open": 1_750, "read": 1_750},
            "misses": {"stat ENOENT": 100},
        },
        {
            "calls": {"stat": 500_000, "open": 50, "read": 50},
            "misses": {"stat ENOENT": 50, "open ENOENT": 0, "read ENOENT": 0},
        },
    ]
    filled = swarm_board.fill_calls(record, docs)
    assert filled.error is not None
    assert filled.error.message == expected
    assert [(c.calls, c.misses) for c in filled.semantics] == [
        ({}, {}),
        (
            {"stat": 1_500_000, "open": 1_800, "read": 1_800},
            {"stat ENOENT": 150, "open ENOENT": 0, "read ENOENT": 0},
        ),
    ]
    assert swarm_board.fill_calls(filled, docs) is filled
    partial = [*docs[:2], {"tries": 64}]
    assert swarm_board.fill_calls(record, partial) is record


def test_report_rewords_an_old_board_records_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`prism report` on a `swarm.board` record written before PRISM kept the
    calls of its race check fills them from the record's race raw files, so
    the text report, its JSON, and `--out` give the stat misses over the
    1,500,000 stats, never 150 of 1950, while the record file keeps its words."""
    old = (
        "atomic_replace violated 150 of 1950, first reader r1 board b0 read 2: "
        "stat of <w>/boards/b0 raised ENOENT"
    )
    new = (
        "atomic_replace violated: stat ENOENT 150 in 1,500,000 calls (100 per 1M); "
        "open ENOENT 0 in 1,800 calls; read ENOENT 0 in 1,800 calls, first reader r1 "
        "board b0 read 2: stat of <w>/boards/b0 raised ENOENT"
    )
    misses = (
        "stat ENOENT 150 in 1,500,000 calls (100 per 1M); open ENOENT 0 in 1,800 "
        "calls; read ENOENT 0 in 1,800 calls"
    )
    check = SemanticsCheck(
        property="atomic_replace",
        promised=True,
        checked=1950,
        violations=150,
        example="reader r1 board b0 read 2",
    )
    record = make_record(
        make_phase([(0, 10**9, 0, 10)] * 3, name="race"),
        scenario="swarm.board",
        params={"check": "size"},
        status="failed",
        error=ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message=old, rank=0),
        semantics=[check],
    )
    docs = {
        1: {
            "calls": {"stat": 1_000_000, "open": 1_750, "read": 1_750},
            "misses": {"stat ENOENT": 100, "open ENOENT": 0, "read ENOENT": 0},
        },
        2: {
            "calls": {"stat": 500_000, "open": 50, "read": 50},
            "misses": {"stat ENOENT": 50, "open ENOENT": 0, "read ENOENT": 0},
        },
    }
    sides = []
    for rank, doc in docs.items():
        body = json.dumps(doc).encode()
        (tmp_path / f"r{rank}-race.json").write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        sides.append(SideFile(path=f"r{rank}-race.json", kind="raw", sha256=digest))
    file = tmp_path / f"{record.run_id}.json"
    stored = record.model_copy(update={"side_files": sides}).model_dump_json()
    file.write_text(stored)
    assert main(["report", str(file)]) == 0
    text = capsys.readouterr().out
    assert new in text and old not in text
    assert misses in text
    assert main(["report", "--json", str(file)]) == 0
    (entry,) = json.loads(capsys.readouterr().out)["records"]
    assert entry["semantics"][0]["misses"] == {
        "stat ENOENT": 150,
        "open ENOENT": 0,
        "read ENOENT": 0,
    }
    out = tmp_path / "out"
    assert main(["report", "--json", "--out", str(out), str(file)]) == 0
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    assert [r["error_message"] for r in summary["runs"]] == [new]
    assert file.read_text() == stored


def _slow_reads(
    monkeypatch: pytest.MonkeyPatch, clock: FakeClock, served: list[bytes]
) -> None:
    """Make each read take 600 ms on `clock` and return the next of `served`, the
    last one again once they run out."""

    def read(path: Path) -> bytes:
        clock.advance(600_000_000)
        return served.pop(0) if len(served) > 1 else served[0]

    _via_read_whole(monkeypatch, read)


@pytest.mark.parametrize(
    ("check", "fresh"),
    [
        # Under size the try is the stat alone, so the read after it is outside.
        ("size", (0, 0)),
        ("digest", (0, 600_000_000)),
    ],
)
def test_await_size_slow_read_started_in_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check: Literal["size", "digest"],
    fresh: tuple[int, int],
) -> None:
    # The one read takes 600 ms against a 500 ms timeout, but it started in time,
    # so the poll is not late.
    board = tmp_path / "b0"
    board.write_bytes(_replace(1))
    clock = FakeClock()
    _slow_reads(monkeypatch, clock, [_replace(1)])
    got = swarm_board._await_size(
        board, 128, check, 500_000_000, clock, FaultTally(), "r"
    )
    assert got == (
        _replace(1),
        False,
        128,
        None,
        0,
        fresh,
        1,
        None,
        False,
        None,
    )


@pytest.mark.parametrize(
    ("served", "expected"),
    [
        # The board never reaches 256 bytes. The tries start at 0, 600 ms, and
        # 1.2 s, and the last one, past the 1 s timeout, ends the poll: every read
        # counts, and the first is kept.
        pytest.param(
            [_replace(1)],
            (None, True, 384, _replace(1), 3, None, 3, None, False, None),
            id="never",
        ),
        # The empty board, then generation 1: the poll keeps the first.
        pytest.param(
            [b"", _replace(1), _replace(2)],
            (
                _replace(2),
                True,
                384,
                b"",
                2,
                (1_200_000_000, 1_800_000_000),
                3,
                None,
                False,
                None,
            ),
            id="first-earlier",
        ),
        # Generation 2 shows only on the try that starts at 1.2 s, so the poll ends
        # on it and is late.
        pytest.param(
            [_replace(1), _replace(1), _replace(2)],
            (
                _replace(2),
                True,
                512,
                _replace(1),
                2,
                (1_200_000_000, 1_800_000_000),
                3,
                None,
                False,
                None,
            ),
            id="after_deadline",
        ),
    ],
)
def test_await_size_late_try(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    served: list[bytes],
    expected: tuple[object, ...],
) -> None:
    board = tmp_path / "b0"
    clock = FakeClock()
    _slow_reads(monkeypatch, clock, list(served))
    got = swarm_board._await_size(board, 256, "digest", 10**9, clock, FaultTally(), "r")
    assert got == expected


@pytest.mark.parametrize(
    ("stale_first", "visible", "timeouts"),
    [
        # The reader's first stat in `visibility` starts in time and returns after
        # `timeout_s` with the new size: a success in the check and a delay
        # sample in the hazard.
        pytest.param(False, (3, 0), 0, id="returns-late"),
        # That stat returns the old size, so the try that sees the new one starts
        # past the deadline: late in both.
        pytest.param(True, (3, 1), 1, id="starts-late"),
    ],
)
def test_board_judges_a_poll_by_its_last_try_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale_first: bool,
    visible: tuple[int, int],
    timeouts: int,
) -> None:
    """`visible_within_timeout` and the `timeouts` of `stale_read` judge a poll
    by when its last try started."""
    clock = SteppedClock()
    armed = threading.local()
    stepped = [False]
    real_stat = faults.stat_size
    real_visibility = swarm_board.BoardScenario._visibility

    def late_stat(path: Any) -> Any:
        if not getattr(armed, "on", False) or stepped[0]:
            return real_stat(path)
        stepped[0] = True
        got = real_stat(path)
        clock.step(120 * 10**9)
        return 0 if stale_first else got

    def visibility(self: Any, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_visibility(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_board, "stat_size", late_stat)
    monkeypatch.setattr(swarm_board.BoardScenario, "_visibility", visibility)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 3,
        "publish": "replace",
        "timeout_s": 30,
        "duration_s": None,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, clock=clock
    )
    checks = {
        s["property"]: (s["checked"], s["violations"]) for s in record["semantics"]
    }
    [phase] = [p for p in record["phases"] if p["name"] == "visibility"]
    read = phase["hazards"]["stale_read"]
    assert (codes, checks["visible_within_timeout"]) == ([0, 0], visible)
    assert (read["polls"], read["timeouts"]) == (3, timeouts)


def test_board_teardown_removes_own_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner removes the workdir once every rank has torn down, so only a look
    # right after the writer's own teardown shows what that teardown removed.
    real = swarm_board.BoardScenario.teardown
    left: list[str] = []

    def teardown(
        self: swarm_board.BoardScenario,
        ctx: RunContext,
        params: swarm_board.BoardParams,
    ) -> None:
        real(self, ctx, params)
        if ctx.rank.rank == 0:
            left.extend(os.listdir(ctx.workdir / "boards"))

    monkeypatch.setattr(swarm_board.BoardScenario, "teardown", teardown)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "flushes": 2,
        "publish": "replace",
    }
    codes, _ = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert (codes, left) == ([0, 0], [])


def _missing(call: str) -> tuple[str, int, list[dict[str, Any]]]:
    example = (
        f"reader r1 board <w>/boards/b0 read 1: {call} of <w>/boards/b0 raised ENOENT"
    )
    semantics = {
        "property": "atomic_replace",
        "promised": True,
        "checked": 2,
        "violations": 1,
        "example": example,
    }
    return "verify_mismatch", 1, [semantics]


_COUNTED_EIO = [
    {
        "property": "atomic_replace",
        "promised": True,
        "checked": 1,
        "violations": 0,
        "example": None,
    }
]


@pytest.mark.parametrize(
    ("owner", "attr", "code", "expected"),
    [
        pytest.param(os, "stat", errno.ENOENT, _missing("stat"), id="stat-enoent"),
        pytest.param(os, "open", errno.ENOENT, _missing("open"), id="open-enoent"),
        pytest.param(
            os, "open", errno.EIO, ("io_error", 1, _COUNTED_EIO), id="open-eio"
        ),
    ],
)
def test_board_race_missing_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    attr: str,
    code: int,
    expected: tuple[str, int, list[dict[str, Any]]],
) -> None:
    # The reader races only after the writer's last publish, and its first try
    # fails, as an sshfs read can while the writer renames over the board. ENOENT
    # is a missing board, a violation local file systems promise against, and the
    # second try must read the final board under check=size. Any other errno ends
    # the run.
    published = threading.Event()
    fired = threading.Event()
    real_run_phase = swarm_board.BoardScenario.run_phase
    real = getattr(owner, attr)

    def run_phase(
        self: swarm_board.BoardScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "race" and ctx.rank.rank == 1:
            published.wait(HANG_S)
        real_run_phase(self, phase, ctx, *rest)
        if phase.name == "race":
            published.set()

    def fail_once(path: Any, *args: Any, **kwargs: Any) -> Any:
        if published.is_set() and str(path).endswith("/b0") and not fired.is_set():
            fired.set()
            raise OSError(code, "injected", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", run_phase)
    monkeypatch.setattr(owner, attr, fail_once)
    params = {"placement": "same_node", "post_size": 64, "timeout_s": 2}
    timing = _boards_on_one_clock(monkeypatch, 1)
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    got = [
        {
            **{k: s[k] for k in _COUNTED_EIO[0]},
            "example": s["example"]
            and re.sub(re.escape(str(tmp_path)) + r"/prism-[^/]+", "<w>", s["example"]),
        }
        for s in record["semantics"]
        if s["property"] == "atomic_replace"
    ]
    assert (codes, record["error"]["kind"], record["error"]["rank"], got) == (
        [4, 4],
        *expected,
    )


_STATE = {"placement": "same_node", "keys": 4, "ops_per_rank": 20}

_STATE_CHECK: dict[str, Property] = {
    "lock_replace": "close_to_open",
    "link": "link_exclusive",
}


@pytest.mark.parametrize(
    ("style", "semantics"),
    [
        pytest.param(
            "lock_replace",
            [
                ("no_estale", True, 20, 0),
                ("atomic_replace", True, 20, 0),
                ("close_to_open", True, 20, 0),
            ],
            id="lock_replace",
        ),
        pytest.param(
            "link",
            [
                ("no_estale", True, 20, 0),
                ("close_to_open", True, 20, 0),
                ("link_exclusive", True, 20, 0),
            ],
            id="link",
        ),
    ],
)
def test_state_one_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    style: Style,
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    assert codes == [0], record["error"]
    # One uncontended update reads and writes one 6144-byte value.
    assert _rows(record) == [("update", 20, 245760)]
    assert _semantics(record) == semantics


@pytest.mark.parametrize("style", ["lock_replace", "link"])
def test_state_four_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: Style
) -> None:
    # Thread ranks share one process, whose fcntl locks do not exclude each other,
    # so this runs flock, which locks per open file.
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 4, monkeypatch)
    assert codes == [0] * 4, record["error"]
    assert (record["phases"][0]["ops"], _semantics(record)[-1]) == (
        80,
        (_STATE_CHECK[style], True, 80, 0),
    )


@pytest.mark.parametrize(
    ("key_dirs", "style", "tree"),
    [
        pytest.param(
            1,
            "lock_replace",
            [
                *("k00000", "k00000.lock", "k00001", "k00001.lock"),
                *("k00002", "k00002.lock", "k00003", "k00003.lock"),
            ],
            id="default",
        ),
        pytest.param(
            2,
            "lock_replace",
            [
                *("d0", "d0/k00000", "d0/k00000.lock", "d0/k00002", "d0/k00002.lock"),
                *("d1", "d1/k00001", "d1/k00001.lock", "d1/k00003", "d1/k00003.lock"),
            ],
            id="lock_replace",
        ),
        pytest.param(
            2,
            "link",
            ["d0", "d0/k00000", "d0/k00002", "d1", "d1/k00001", "d1/k00003"],
            id="link",
        ),
    ],
)
def test_state_key_dirs_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key_dirs: int,
    style: Style,
    tree: list[str],
) -> None:
    # Rank 0 lists the tree two levels deep before verify, so a key's versions
    # under `link` stay out of it.
    seen: list[str] = []
    real = swarm_state.StateScenario.verify

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        root = ctx.workdir / "state"
        if ctx.rank.rank == 0:
            found = [*root.glob("*"), *root.glob("*/*")]
            seen.extend(str(p.relative_to(root)) for p in found)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": style, "key_dirs": key_dirs}
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    assert codes == [0, 0], record["error"]
    assert sorted(seen) == tree
    assert _semantics(record)[-1] == (_STATE_CHECK[style], True, 40, 0)


def test_key_dirs_at_most_keys() -> None:
    message = "key_dirs must be at most keys (4), so every directory holds a key"
    with pytest.raises(ValidationError, match=re.escape(message)):
        swarm_state.StateParams(keys=4, key_dirs=5)
    assert swarm_state.StateParams(keys=4, key_dirs=4).key_dirs == 4


def test_key_dirs_shares_cells() -> None:
    base = {"placement": "same_node", "keys": 4}
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="update"),
            scenario="swarm.state",
            params=params,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": 5})
        for minute, params in enumerate(
            [base, base | {"key_dirs": 1}, base | {"key_dirs": 4}]
        )
    ]
    cells = [r.cell for r in build_summary(records).runs]
    assert cells[0] == cells[1] != cells[2]


_KEYS = ["/w/state/k00000", "/w/state/k00001"]


def test_check_state_counters() -> None:
    ops, counters = {0: 5, 1: 3}, {0: 5, 1: 2}
    assert check_state_counters(ops, counters, {}, _KEYS) == Tally(
        "close_to_open",
        8,
        1,
        "/w/state/k00001 holds counter 2 after 3 updates, 1 lost",
    )
    # Key 1's unwritten op, an ESTALE, damaged, or failed read, wrote nothing,
    # so its counter of 2 after 3 ops loses nothing.
    assert check_state_counters(ops, counters, {1: 1}, _KEYS) == Tally(
        "close_to_open", 7, 0, None
    )
    assert check_state_counters(ops, {0: 7, 1: 3}, {}, _KEYS) == Tally(
        "close_to_open",
        8,
        2,
        "/w/state/k00000 holds counter 7 after 5 updates, 2 extra",
    )
    assert check_state_counters(ops, {0: 6, 1: 2}, {}, _KEYS)[2] == 2


def test_check_state_links() -> None:
    wins = {0: [(0, 1)], 1: [(0, 2), (0, 3)]}
    assert check_state_links(wins, {0: {1: 0, 2: 1, 3: 0}}, _KEYS) == Tally(
        "link_exclusive",
        3,
        1,
        "/w/state/k00000/v000000003 stamped by rank 0, won by [1]",
    )
    assert check_state_links(wins, {0: {1: 0, 2: 1}}, _KEYS) == Tally(
        "link_exclusive", 2, 1, "/w/state/k00000/v000000003 won by [1], not on disk"
    )


def test_check_state_links_counts_each_win() -> None:
    # Rank 0 won version 1 twice, which breaks the property whether or not its
    # file, stamped by rank 0, is on disk.
    twice = {0: [(0, 1), (0, 1)]}
    assert check_state_links(twice, {0: {1: 0}}, _KEYS) == Tally(
        "link_exclusive",
        1,
        1,
        "/w/state/k00000/v000000001 stamped by rank 0, won by [0, 0]",
    )
    assert check_state_links(twice, {}, _KEYS) == Tally(
        "link_exclusive", 1, 1, "/w/state/k00000/v000000001 won by [0, 0]"
    )


def _lose_update(data: bytearray) -> None:
    """Lower the version and the counter that both headers of a `lock_replace`
    value hold by 1, as a lost update leaves it, with the value still whole."""
    h = swarm_state._VALUE.size
    version, counter, writer = swarm_state._VALUE.unpack_from(data)
    data[:h] = data[-h:] = swarm_state._VALUE.pack(version - 1, counter - 1, writer)


def _lower_counter(data: bytearray) -> None:
    # The counter is bytes 8 to 16 of the header at each end of the value, so both
    # headers then hold a counter other than their version, which no write leaves.
    for at in (8, len(data) - 12):
        counter = int.from_bytes(data[at : at + 8], "little")
        data[at : at + 8] = (counter - 1).to_bytes(8, "little")


def _flip_bit(data: bytearray) -> None:
    data[30] ^= 1


def _tear(data: bytearray) -> None:
    # The trailing header's version, its first 8 bytes, drops by one.
    data[-20] -= 1


def _bump_version(data: bytearray) -> None:
    # The version, bytes 0 to 8 of the header at each end, grows by one.
    for at in (0, len(data) - 20):
        version = int.from_bytes(data[at : at + 8], "little")
        data[at : at + 8] = (version + 1).to_bytes(8, "little")


@pytest.mark.parametrize(
    ("edit", "name", "message"),
    [
        pytest.param(
            _lose_update,
            "k00000",
            "close_to_open violated 1 of 20, first <w>/state/k00000 holds counter 10 "
            "after 11 updates, 1 lost",
            id="lost_update",
        ),
        pytest.param(
            _flip_bit,
            "k00000",
            "<w>/state/k00000 holds a damaged value, filler differs",
            id="bad_filler",
        ),
        pytest.param(
            _tear,
            "k00000",
            "<w>/state/k00000 holds a damaged value, headers differ",
            id="torn",
        ),
        pytest.param(
            _lower_counter,
            "k00000",
            "<w>/state/k00000 holds a damaged value, version 11 counter 10",
            id="lock_replace_stamp",
        ),
        pytest.param(
            _lose_update,
            "k00000/v000000001",
            "<w>/state/k00000/v000000001 holds a damaged value, version 0 counter 0",
            id="link_other_version",
        ),
        pytest.param(
            _lower_counter,
            "k00000/v000000001",
            "<w>/state/k00000/v000000001 holds a damaged value, version 1 counter 0",
            id="link_counter",
        ),
        pytest.param(
            _bump_version,
            "k00000/v000000001",
            "<w>/state/k00000/v000000001 holds a damaged value, version 2 counter 1",
            id="link_version",
        ),
        pytest.param(
            _bump_version,
            "k00000/v000000000",
            "<w>/state/k00000/v000000000 holds a damaged value, version 1 counter 0",
            id="link_version_0",
        ),
    ],
)
def test_state_damaged_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[bytearray], None],
    name: str,
    message: str,
) -> None:
    # `edit` changes the bytes of key 0, or of one of its versions under `link`,
    # between the phase and verify.
    _edit_before_verify(monkeypatch, name, edit)
    params = {**_STATE, "style": "link" if "/" in name else "lock_replace"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    message = message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}")
    assert (codes, record["error"]) == (
        [4],
        {"kind": "verify_mismatch", "message": message, "rank": 0, "capability": None},
    )


@pytest.mark.parametrize(
    ("counter", "checked", "violations", "message"),
    [
        pytest.param(None, 20, 0, None, id="healthy"),
        pytest.param(
            2**63 - 1,
            9_223_372_036_854_775_805,
            9_223_372_036_854_775_796,
            "close_to_open violated 9223372036854775796 of 9223372036854775805, "
            "first {workdir}/state/k00000 holds counter 9223372036854775807 "
            "after 11 updates, 9223372036854775796 extra",
            id="damaged",
        ),
    ],
)
def test_state_large_counter_finishes_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    counter: int | None,
    checked: int,
    violations: int,
    message: str | None,
) -> None:
    if counter is not None:

        def edit(data: bytearray) -> None:
            header = swarm_state._VALUE
            _, _, writer = header.unpack_from(data)
            data[: header.size] = data[-header.size :] = header.pack(
                counter, counter, writer
            )

        _edit_before_verify(monkeypatch, "k00000", edit)
    params = {**_STATE, "style": "lock_replace"}
    codes, record = in_fork(
        lambda: run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    )
    if message is None:
        assert (codes, record["error"]) == ([0], None)
    else:
        workdir = tmp_path / f"prism-{record['run_id']}"
        assert (codes, record["error"]) == (
            [4],
            {
                "kind": "verify_mismatch",
                "message": message.format(workdir=workdir),
                "rank": 0,
                "capability": None,
            },
        )
    assert _semantics(record)[-1] == ("close_to_open", True, checked, violations)


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(swarm_state, "lock_wait", id="lock_wait"),
        pytest.param(RunContext, "record_hazards", id="record_hazards"),
    ],
)
@pytest.mark.parametrize("damaged", [True, False])
def test_state_damaged_value_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    damaged: bool,
) -> None:
    """On one rank under `lock_replace`, a key whose filler differs fails the run
    with `verify_mismatch` even when the lock_wait aggregation raises, whose
    words follow it, and the aggregation alone fails the run with
    `scenario_error` and its own words, the run of test_state_one_rank."""
    planted = _raise_in(monkeypatch, owner, name)
    if damaged:
        _edit_before_verify(monkeypatch, "k00000", _flip_bit)
    params = {**_STATE, "style": "lock_replace"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    error = _error(planted)
    if damaged:
        error = _error(
            f"{key} holds a damaged value, filler differs; rank 0 also failed, "
            f"scenario_error: {planted}",
            "verify_mismatch",
        )
    assert (codes, record["error"]) == ([4], error)


def test_state_damage_survives_a_loss_at_the_checks_broadcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's judge reads key 0 damaged, and the broadcast of the verify
    agreement then meets rank 1, lost there. The record keeps the damage as
    `verify_mismatch`, with the loss after it."""

    def damage(self: swarm_state.StateScenario, ctx: RunContext) -> None:
        path = ctx.workdir / "state" / "k00000"
        data = bytearray(path.read_bytes())
        _flip_bit(data)
        path.write_bytes(data)

    lose_after_verify(monkeypatch, swarm_state.StateScenario, damage, at=1)
    codes, record = run_ranks("swarm.state", tmp_path, _STATE, 2, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    assert (codes, record["error"]) == (
        [4],
        _error(
            f"{key} holds a damaged value, filler differs; rank 1 also failed, "
            "rank_lost: lost rank 1",
            "verify_mismatch",
        ),
    )


def test_state_verify_counts_each_key_after_a_raise_as_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of 4 keys, rank 0's read of key 0 after the run meets EIO, key 1 reads
    whole, and the read of key 2 raises EMFILE. The run fails with the raise, and
    the EIO follows as the rank's note with the 3 updates of key 1, the one key
    it checked of all 4, key 2 and key 3 counted as skipped and in no tally, and
    the 17 updates written to keys 0, 2, and 3, which no tally judged, counted
    as skipped of all 20."""
    real = faults.read_whole_and_close

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        if str(path).endswith("/state/k00000"):
            return Fault("read", "EIO", str(path)), None
        if str(path).endswith("/state/k00002"):
            later_error("EMFILE", str(path))
        return real(path)

    real_verify = swarm_state.StateScenario.verify

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    codes, record = run_ranks("swarm.state", tmp_path, _STATE, 1, monkeypatch)
    state = f"{tmp_path}/prism-{record['run_id']}/state"
    assert (codes, record["error"]) == (
        [4],
        _error(
            f"open of {state}/k00002 {EMFILE_WORDS}; rank 0 also failed, "
            f"scenario_error: verify faults: read EIO 1, first verify: read of "
            f"{state}/k00000 raised EIO; 3 of 20 updates, 1 of 4 files checked"
        ),
    )


@pytest.mark.parametrize(
    ("planted", "words"),
    [
        pytest.param(
            {2: "fault"},
            (
                "verify faults: read EIO 1, first verify: read of {v}2 raised EIO; 2 of "
                "3 versions, 3 of 4 files checked"
            ),
            id="unread",
        ),
        pytest.param(
            {1: "fault", 2: "EMFILE"},
            (
                "open of {v}2 {emfile}; rank 0 also failed, scenario_error: verify "
                "faults: read EIO 1, first verify: read of {v}1 raised EIO; 0 of 3 "
                "versions, 1 of 4 files checked"
            ),
            id="raise",
        ),
    ],
)
def test_state_link_verify_counts_each_version_it_could_not_judge_as_skipped(
    planted: dict[int, str],
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `link`, the listing of key 0 after the run returns versions 0 to 3.
    With `unread`, rank 0's read of version 2 meets EIO, so `link_exclusive`
    judges versions 1 and 3 and counts version 2, which one rank won, as skipped.
    With `raise`, the read of version 1 meets EIO and the read of version 2
    raises EMFILE, so no tally judges the key and each of its 3 versions above 0
    counts as skipped."""
    real = faults.read_whole_and_close

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        kind = planted.get(int(str(path)[-9:])) if "/v0" in str(path) else None
        if kind == "fault":
            return Fault("read", "EIO", str(path)), None
        if kind is not None:
            later_error(kind, str(path))
        return real(path)

    real_verify = swarm_state.StateScenario.verify

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 1, "ops_per_rank": 3}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    v = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v00000000"
    assert (codes, record["error"]) == (
        [4],
        _error(words.format(v=v, emfile=EMFILE_WORDS)),
    )


@pytest.mark.parametrize(
    ("listed", "planted", "lost", "kind", "words"),
    [
        pytest.param(
            {0: []},
            {},
            False,
            "scenario_error",
            (
                "verify faults: listdir EIO 1, first verify: listdir of {k}0 raised "
                "EIO; 2 of 6 versions, 3 of 8 files checked"
            ),
            id="listing",
        ),
        pytest.param(
            {0: ["v000000000", "v000000001"]},
            {},
            False,
            "scenario_error",
            (
                "verify faults: listdir EIO 1, first verify: listdir of {k}0 raised "
                "EIO; 2 of 6 versions, 5 of 8 files checked"
            ),
            id="cut-listing",
        ),
        pytest.param(
            {},
            {(0, 1): "fault", (0, 2): "EMFILE"},
            False,
            "scenario_error",
            (
                "open of {k}0/v000000002 {emfile}; rank 0 also failed, "
                "scenario_error: verify faults: read EIO 1, first verify: read of "
                "{k}0/v000000001 raised EIO; 0 of 6 versions, 1 of 8 files checked"
            ),
            id="raise",
        ),
        pytest.param(
            {0: []},
            {(1, 0): "EMFILE"},
            False,
            "scenario_error",
            (
                "open of {k}1/v000000000 {emfile}; rank 0 also failed, "
                "scenario_error: verify faults: listdir EIO 1, first verify: listdir "
                "of {k}0 raised EIO; 0 of 6 versions, 0 of 8 files checked"
            ),
            id="listing-then-raise",
        ),
        pytest.param(
            {1: "EMFILE"},
            {(0, 1): "fault"},
            False,
            "scenario_error",
            (
                "open of {k}1 {emfile}; rank 0 also failed, scenario_error: verify "
                "faults: read EIO 1, first verify: read of {k}0/v000000001 raised "
                "EIO; 3 of 6 versions, 4 of 8 files checked"
            ),
            id="listing-raise",
        ),
        pytest.param(
            {1: "EMFILE"},
            {(0, 1): "fault"},
            True,
            "verify_mismatch",
            (
                "link_exclusive violated 1 of 3, first {k}0/v000000004 stamped by "
                "rank 0, won by []; verify faults: read EIO 1, first verify: read of "
                "{k}0/v000000001 raised EIO; 3 of 6 versions, 4 of 8 files checked; "
                "rank 0 also failed, scenario_error: open of {k}1 {emfile}"
            ),
            id="lost-reply-listing-raise",
        ),
    ],
)
def test_state_link_verify_counts_each_version_won_that_no_read_judged_as_skipped(
    listed: dict[int, list[str] | str],
    planted: dict[tuple[int, int], str],
    lost: bool,
    kind: str,
    words: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `link` with 2 keys, rank 0 wins versions 1 to 4 of key 0 and versions
    1 and 2 of key 1, so 8 files hold the versions written, version 0 of each key
    among them. With `listing`, the listing of key 0 after the run fails with EIO
    before it returns a name, and with `cut-listing` after it returns versions 0
    and 1, which read whole. Each version written to key 0 that the listing did
    not return counts as a skipped file, and each version won of key 0 as a
    skipped version, since no tally judges a version that one rank won on a key
    whose listing failed. With `raise`, the read of version 1 of key 0 meets EIO
    and the read of version 2 raises EMFILE, so the 2 versions won of key 1 and
    its 3 files count as skipped too.

    With `listing-then-raise`, the listing of key 0 fails before it returns a
    name and the read of version 0 of key 1 raises EMFILE, so key 0's 5 files
    and 4 versions and key 1's 3 files and 2 versions count as skipped, each
    once. With `listing-raise`, the read of version 1 of key 0 meets EIO and the
    listing of key 1 raises EMFILE: key 0's 5 files are read, 4 of them judged,
    and its tally judges versions 2 to 4 and counts version 1 as skipped, and
    key 1's 3 files and 2 versions count as skipped by its plan, which the raise
    left unmade. With `lost-reply-listing-raise` the reply of rank 0's win of
    version 4 of key 0 is lost too, so the plans of key 0 hold 4 files and 3
    versions, while its listing returns the 5 versions on disk and its reads and
    tally judge what they find, so the totals stay the same, and version 4,
    which no reply names, leads as a violation of `link_exclusive`."""
    real_list, real_read = faults.listed_names, faults.read_whole_and_close

    def key_of(path: Path) -> int:
        return int(str(path).split("/state/k")[1][:5])

    def listing(path: Path) -> tuple[list[str], Fault | None]:
        got = listed.get(key_of(path))
        if isinstance(got, str):
            later_error(got, str(path))
        if got is not None:
            return got, Fault("listdir", "EIO", str(path))
        return real_list(path)

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        kind = planted.get((key_of(path), int(str(path)[-9:])))
        if kind == "fault":
            return Fault("read", "EIO", str(path)), None
        if kind is not None:
            later_error(kind, str(path))
        return real_read(path)

    real_exchange = swarm_state.StateScenario.exchange
    real_verify = swarm_state.StateScenario.verify

    def exchange(self: swarm_state.StateScenario, *args: Any) -> Any:
        if lost:
            self._wins.remove((0, 4))
        return real_exchange(self, *args)

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        monkeypatch.setattr(swarm_state, "listed_names", listing)
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 2, "ops_per_rank": 6}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    k = f"{tmp_path}/prism-{record['run_id']}/state/k0000"
    assert (codes, record["error"]) == (
        [4],
        _error(words.format(k=k, emfile=EMFILE_WORDS), kind),
    )


@pytest.mark.parametrize(
    ("cut", "flip", "why"),
    [
        pytest.param(30, 25, "filler differs", id="filler"),
        pytest.param(30, None, None, id="whole"),
        pytest.param(6134, 6125, "headers differ", id="second-header"),
        pytest.param(6134, None, None, id="whole-second-header"),
    ],
)
def test_state_cut_final_read_judges_the_bytes_it_got(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut: int,
    flip: int | None,
    why: str | None,
) -> None:
    """Rank 0's read of key 0 after the run fails with EIO after `cut` bytes of
    its 6144, the last 20 of them its second header. When byte `flip` among them
    differs, in the filler or in the second header, the run fails with
    `verify_mismatch` naming the damage before the read's error, with the error
    counted after it, and otherwise with the read's `scenario_error` and key 0
    unread. Either way no tally judges the 11 updates written to key 0, which
    count as skipped of all 20."""
    real = faults.read_whole_and_close

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        if not str(path).endswith("/state/k00000"):
            return real(path)
        got = faults.CutRead("read", "EIO", str(path))
        held = bytearray(Path(path).read_bytes()[:cut])
        if flip is not None:
            held[flip] ^= 1
        got.held = bytes(held)
        return got, None

    real_verify = swarm_state.StateScenario.verify

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    codes, record = run_ranks("swarm.state", tmp_path, _STATE, 1, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    eio = f"read of {key} raised EIO"
    faults_words = f"verify faults: read EIO 1, first verify: {eio}"
    if why is not None:
        error = _error(
            f"{key} holds a damaged value, {why}, before {eio}; "
            f"{faults_words}; 9 of 20 updates, 4 of 4 files checked",
            "verify_mismatch",
        )
    else:
        error = _error(f"{faults_words}; 9 of 20 updates, 3 of 4 files checked")
    assert (codes, record["error"]) == ([4], error)


@pytest.mark.parametrize(
    ("code", "cut", "flip", "why"),
    [
        pytest.param("EIO", 30, 25, "filler differs", id="filler-eio"),
        pytest.param("EIO", 30, None, None, id="whole-eio"),
        pytest.param("ESTALE", 30, 25, "filler differs", id="filler-estale"),
        pytest.param("ESTALE", 30, None, None, id="whole-estale"),
        pytest.param("EIO", 6134, 6125, "headers differ", id="second-header-eio"),
        pytest.param("EIO", 6134, None, None, id="whole-second-header-eio"),
    ],
)
def test_state_cut_update_read_judges_the_bytes_it_got(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    cut: int,
    flip: int | None,
    why: str | None,
) -> None:
    """The third update read of key 0 gets `cut` bytes of its 6144 from one
    `os.readv`, the last 20 of them its second header, with byte `flip` flipped,
    in the filler or in the second header, and its next `os.readv` fails with
    `code`. Damaged bytes are a damaged read of `atomic_replace` before the
    error, with an EIO counted after it, and bytes a value starts with leave the
    read unjudged, failed only by the EIO, while every ESTALE is a `no_estale`
    violation."""
    real_readv = os.readv
    calls = itertools.count(1)

    def readv(fd: int, bufs: Any) -> int:
        if not os.readlink(f"/proc/self/fd/{fd}").endswith("/state/k00000"):
            return real_readv(fd, bufs)
        n = next(calls)
        if n == 3:
            got = bytearray(os.pread(fd, cut, 0))
            if flip is not None:
                got[flip] ^= 1
            bufs[0][:cut] = got
            return cut
        if n == 4:
            number = getattr(errno, code)
            raise OSError(number, os.strerror(number))
        return real_readv(fd, bufs)

    monkeypatch.setattr(os, "readv", readv)
    codes, record = run_ranks("swarm.state", tmp_path, _STATE, 1, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    failed = f"read of {key} raised {code}"
    damage = (
        f"atomic_replace violated 1 of 20, first rank 0 op 2: {key} holds a damaged "
        f"value, {why}, before {failed}"
    )
    eio = f"update faults: read EIO 1, first rank 0 key 0 op 2: {failed}"
    estale = f"no_estale violated 1 of 20, first rank 0 key 0 op 2: {failed}"
    error, checked = {
        ("EIO", True): (
            _error(f"{damage}; {eio}; 20 of 20 reads checked", "verify_mismatch"),
            [("no_estale", 20, 0), ("atomic_replace", 20, 1)],
        ),
        ("EIO", False): (
            _error(f"{eio}; 19 of 20 reads checked", "io_error"),
            [("no_estale", 20, 0), ("atomic_replace", 19, 0)],
        ),
        ("ESTALE", True): (
            _error(
                f"{estale}; rank 0 also failed, verify_mismatch: {damage}",
                "verify_mismatch",
            ),
            [("no_estale", 20, 1), ("atomic_replace", 20, 1)],
        ),
        ("ESTALE", False): (
            _error(estale, "verify_mismatch"),
            [("no_estale", 20, 1), ("atomic_replace", 19, 0)],
        ),
    }[code, why is not None]
    rows = [
        (c["property"], c["checked"], c["violations"])
        for c in record["semantics"]
        if c["property"] != "close_to_open"
    ]
    assert (codes, record["error"], rows) == ([4], error, checked)


@pytest.mark.parametrize(
    ("damaged", "judged"),
    [
        pytest.param(True, ("close_to_open", 20, 1), id="damaged"),
        pytest.param(False, ("close_to_open", 19, 0), id="whole"),
    ],
)
def test_state_cut_link_read_judges_its_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damaged: bool,
    judged: tuple[str, int, int],
) -> None:
    """Under `link`, the second read of a version file of key 0 gets 30 bytes from
    one `os.readv`, whose header stamps a version and counter one above the
    file's version when `damaged`, and its next `os.readv` fails with EIO. The
    stamp of another version is a damaged read of `close_to_open` before the
    error, with the EIO counted after it, and bytes the version starts with
    leave the read unjudged, failed only by the EIO. A header whose version and
    counter agree shows the damage only against the version read."""
    real_readv = os.readv
    reads = itertools.count(1)
    planted: list[int] = []

    def readv(fd: int, bufs: Any) -> int:
        if "/state/k00000/v" not in os.readlink(f"/proc/self/fd/{fd}"):
            return real_readv(fd, bufs)
        if planted == [fd]:
            planted.append(-1)
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        if planted or os.lseek(fd, 0, os.SEEK_CUR) or next(reads) != 2:
            return real_readv(fd, bufs)
        planted.append(fd)
        got = bytearray(os.pread(fd, 30, 0))
        if damaged:
            version = int.from_bytes(got[:8], "little") + 1
            got[:16] = version.to_bytes(8, "little") * 2
        bufs[0][:30] = got
        os.lseek(fd, 30, os.SEEK_SET)
        return 30

    monkeypatch.setattr(os, "readv", readv)
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    rows = [(c["property"], c["checked"], c["violations"]) for c in record["semantics"]]
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v000000001"
    eio = (
        f"update faults: read EIO 1, first rank 0 key 0 op 2: read of {path} raised EIO"
    )
    error = _error(f"{eio}; 19 of 20 reads checked", "io_error")
    if damaged:
        error = _error(
            f"close_to_open violated 1 of 20, first rank 0 op 2: {path} holds a "
            f"damaged value, version 2 counter 2, before read of {path} raised "
            f"EIO; {eio}; 20 of 20 reads checked",
            "verify_mismatch",
        )
    assert (codes, record["error"], rows) == (
        [4],
        error,
        [("no_estale", 20, 0), judged, ("link_exclusive", 19, 0)],
    )


def test_state_damage_names_the_key_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _edit_before_verify(monkeypatch, "d1/k00001", _flip_bit)
    params = {**_STATE, "key_dirs": 2}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/d1/k00001"
    assert (codes, record["error"]["message"]) == (
        [4],
        f"{path} holds a damaged value, filler differs",
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("style", "damaged", "raising"),
    [
        pytest.param("lock_replace", ["k00000", "k00001"], "k00002", id="lock_replace"),
        pytest.param(
            "link",
            ["k00000/v000000001", "k00001/v000000001"],
            "k00002/v000000000",
            id="link",
        ),
        pytest.param("lock_replace", [], "k00002", id="raise-alone"),
    ],
)
def test_state_raise_after_damage_keeps_the_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    style: Style,
    damaged: list[str],
    raising: str,
    kind: str,
) -> None:
    """Two damaged values and a later verify read that raises, out of descriptors,
    EIO, or a bug, fail the run with `verify_mismatch` naming the first damaged
    value, followed by the raise. A raise alone keeps its `scenario_error`."""
    real = swarm_state.StateScenario.verify

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        root = ctx.workdir / "state"
        for name in damaged:
            data = bytearray((root / name).read_bytes())
            _flip_bit(data)
            (root / name).write_bytes(data)

        def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
            if path == root / raising:
                later_error(kind, str(path))
            return faults.read_whole_and_close(path)

        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    root = f"{tmp_path}/prism-{record['run_id']}/state"
    later = later_words(kind, f"{root}/{raising}")
    error = record["error"]
    if not damaged:
        message = f"also failed, scenario_error: {error['message']}"
        assert (codes, error["kind"], message.startswith(later)) == (
            [4],
            "scenario_error",
            True,
        )
        return
    witness = f"{root}/{damaged[0]} holds a damaged value, filler differs"
    assert (
        codes,
        error["kind"],
        error["message"].startswith(f"{witness}; rank 0 {later}"),
    ) == ([4], "verify_mismatch", True), error


@pytest.mark.parametrize("unreadable", [None, "read", "listing"])
def test_state_double_win_survives_an_unread_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: str | None
) -> None:
    """Under `link` both ranks record a win of version 1 of key 0, as a server
    that answers two links of one name with success does. With `read`, rank 0's
    verify read of that version fails with EACCES, and with `listing` its listing
    of key 0 does. Two wins break `link_exclusive` whatever the file holds or
    the listing finds, so the run fails with `verify_mismatch` each time, the
    error after it. The failed listing returns none of the 7 files written to
    key 0, versions 0 to 6, and leaves versions 2 to 6, which one rank won
    each, unjudged, so they count as skipped."""
    real_exchange = swarm_state.StateScenario.exchange
    real_verify = swarm_state.StateScenario.verify

    def exchange(self: swarm_state.StateScenario, *args: Any) -> Any:
        if (0, 1) not in self._wins:
            self._wins.append((0, 1))
        return real_exchange(self, *args)

    def verify(self: swarm_state.StateScenario, ctx: RunContext, params: Any) -> Any:
        if ctx.rank.rank or unreadable is None:
            return real_verify(self, ctx, params)
        if unreadable == "read":
            os.chmod(f"{self._keys[0]}/v000000001", 0)
            return real_verify(self, ctx, params)
        # Opens by name still work, so only the listing fails.
        os.chmod(self._keys[0], 0o300)
        try:
            return real_verify(self, ctx, params)
        finally:
            os.chmod(self._keys[0], 0o700)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {
        "style": "link",
        "keys": 1,
        "placement": "same_node",
        "duration_s": None,
        "ops_per_rank": 3,
    }
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    version = f"{key}/v000000001"
    words, checked = {
        None: ("won by [0, 1]", 6),
        "read": (
            (
                f"won by [0, 1]; verify faults: open EACCES 1, first verify: open "
                f"of {version} raised EACCES; 6 of 6 versions, 6 of 7 files checked"
            ),
            6,
        ),
        "listing": (
            (
                f"won by [0, 1]; verify faults: listdir EACCES 1, first verify: "
                f"listdir of {key} raised EACCES; 1 of 6 versions, 0 of 7 files "
                "checked"
            ),
            1,
        ),
    }[unreadable]
    assert (codes, record["error"]["kind"]) == ([4, 4], "verify_mismatch")
    assert re.fullmatch(
        rf"link_exclusive violated 1 of {checked}, first {re.escape(version)} "
        rf"(stamped by rank \d, )?{re.escape(words)}",
        record["error"]["message"],
    ), record["error"]


def test_state_link_counts_each_version_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `link` one rank wins each of versions 1 to 6 of key 0. The plant gives
    version 1 a second win, both ranks a win of version 7, and rank 0 a win of
    version 8, which no rank wrote. Verify counts each version once, so 8 are
    checked and versions 1, 7, and 8 are the 3 violations, as the explainer's
    formula says."""
    real_exchange = swarm_state.StateScenario.exchange

    def exchange(
        self: swarm_state.StateScenario,
        ctx: VerifyContext,
        params: swarm_state.StateParams,
    ) -> Json:
        if (0, 1) not in self._wins:
            self._wins.append((0, 1))
        self._wins.append((0, 7))
        if ctx.rank.rank == 0:
            self._wins.append((0, 8))
        return real_exchange(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    params = {
        "style": "link",
        "keys": 1,
        "placement": "same_node",
        "ops_per_rank": 3,
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    version = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v000000001"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "verify_mismatch",
        f"link_exclusive violated 3 of 8, first {version} won by [0, 1]",
    )
    [link] = [s for s in record["semantics"] if s["property"] == "link_exclusive"]
    assert (link["checked"], link["violations"]) == (8, 3)

    path = ROOT / "docs/benchmarks/figure/swarm.state/explain.json"
    [metric] = [
        m
        for m in json.loads(path.read_text())["metrics"]
        if m["name"] == "semantics[link_exclusive] (link)"
    ]
    assert metric["formula"] == (
        "checked = versions above 0 that are on disk or that a rank recorded as won, "
        "each counted once; violations = versions, each counted once, that were won "
        "more than once, were won once but are not on disk, or are on disk with "
        "recorded wins that are not one win by the stamped writer."
    )


def _stamp_rank_1(data: bytearray) -> None:
    # The writer, the last 4 bytes of the header at each end of the value, becomes
    # rank 1, which leaves the value whole.
    for at in (16, len(data) - 4):
        data[at : at + 4] = (1).to_bytes(4, "little")


@pytest.mark.parametrize(
    ("planted", "raising", "words"),
    [
        pytest.param(
            "double",
            "k00000/v000000002",
            "link_exclusive violated 1 of 1, first {k}0/v000000001 won by [0, 1]; "
            "rank 0 also failed, scenario_error: open of {k}0/v000000002 {emfile}",
            id="double",
        ),
        pytest.param(
            "missing",
            "k00000/v000000002",
            "link_exclusive violated 1 of 2, first {k}0/v000000003 won by [0], not on "
            "disk; rank 0 also failed, scenario_error: open of {k}0/v000000002 "
            "{emfile}",
            id="missing",
        ),
        pytest.param(
            "stamp",
            "k00000/v000000002",
            "link_exclusive violated 1 of 1, first {k}0/v000000001 stamped by rank 1, "
            "won by [0]; rank 0 also failed, scenario_error: open of "
            "{k}0/v000000002 {emfile}",
            id="stamp",
        ),
        pytest.param(
            "later-double",
            "k00000/v000000002",
            "link_exclusive violated 1 of 2, first {k}1/v000000001 won by [0, 1]; "
            "rank 0 also failed, scenario_error: open of {k}0/v000000002 {emfile}",
            id="later-double",
        ),
        pytest.param(
            "missing",
            None,
            "link_exclusive violated 1 of 6, first {k}0/v000000003 won by [0], not on "
            "disk",
            id="missing-whole",
        ),
        pytest.param(
            None,
            "k00000/v000000002",
            "open of {k}0/v000000002 {emfile}",
            id="raise-alone",
        ),
        pytest.param(
            "cut-listing",
            "k00000/v000000001",
            "open of {k}0/v000000001 {emfile}; rank 0 also failed, scenario_error: "
            "verify faults: listdir EIO 1, first verify: listdir of {k}0 raised EIO; "
            "0 of 6 versions, 1 of 8 files checked",
            id="cut-listing-raise",
        ),
    ],
)
def test_state_link_judgment_outlives_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planted: str | None,
    raising: str | None,
    words: str,
) -> None:
    """Under `link` with 2 keys, rank 0 wins versions 1 to 3 of key 0 and rank 1
    versions 1 to 3 of key 1. Rank 0's verify judges each version as the
    exchange, its key's complete listing, or its read decides it, so a read that
    raises after that leaves the violation leading, with the raise after it.
    Before the read of version 2 of key 0 raises EMFILE, with `double` rank 1
    also records a win of version 1 of key 0, with `later-double` rank 0 a win
    of version 1 of key 1, with `missing` version 3 of key 0 is gone, and with
    `stamp` version 1 of key 0 names rank 1 as its writer. `missing-whole`
    raises nothing, and the missing win counts beside the 5 versions that hold.
    With nothing planted the raise alone fails the run, and with `cut-listing`
    the listing of key 0 returns versions 0 and 1 before EIO, so versions 2 and
    3, which it did not return, count as no missing win before the read of
    version 1 raises."""
    real_exchange = swarm_state.StateScenario.exchange
    real_verify = swarm_state.StateScenario.verify
    real_list, real_read = faults.listed_names, faults.read_whole_and_close
    extra = {"double": (1, (0, 1)), "later-double": (0, (1, 1))}.get(planted or "")

    def exchange(self: swarm_state.StateScenario, *args: Any) -> Any:
        if extra is not None and self._rank == extra[0]:
            self._wins.append(extra[1])
        return real_exchange(self, *args)

    def listing(path: Path) -> tuple[list[str], Fault | None]:
        if planted == "cut-listing" and str(path).endswith("/state/k00000"):
            return ["v000000000", "v000000001"], Fault("listdir", "EIO", str(path))
        return real_list(path)

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        if raising is not None and str(path).endswith(f"/state/{raising}"):
            later_error("EMFILE", str(path))
        return real_read(path)

    def verify(self: swarm_state.StateScenario, ctx: RunContext, params: Any) -> Any:
        key = ctx.workdir / "state" / "k00000"
        if ctx.rank.rank == 0 and planted == "missing":
            (key / "v000000003").unlink()
        if ctx.rank.rank == 0 and planted == "stamp":
            data = bytearray((key / "v000000001").read_bytes())
            _stamp_rank_1(data)
            (key / "v000000001").write_bytes(data)
        monkeypatch.setattr(swarm_state, "listed_names", listing)
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 2, "ops_per_rank": 3}
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    k = f"{tmp_path}/prism-{record['run_id']}/state/k0000"
    kind = "verify_mismatch" if words.startswith("link_exclusive") else "scenario_error"
    assert (codes, record["error"]) == (
        [4, 4],
        _error(words.format(k=k, emfile=EMFILE_WORDS), kind),
    )


def test_state_link_page_counts_each_bad_version_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both ranks record a win of version 4 of key 0, and rank 1 records a win of
    version 4 of key 1. Neither version has a file. The file for version 1 of
    key 0 names rank 1, but only rank 0 won it. Verify counts each bad version
    once, as the page says."""
    real_exchange = swarm_state.StateScenario.exchange
    real_verify = swarm_state.StateScenario.verify

    def exchange(self: swarm_state.StateScenario, *args: Any) -> Json:
        self._wins.append((0, 4))
        if self._rank == 1:
            self._wins.append((1, 4))
        return real_exchange(self, *args)

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Json:
        if ctx.rank.rank == 0:
            path = ctx.workdir / "state/k00000/v000000001"
            data = bytearray(path.read_bytes())
            _stamp_rank_1(data)
            path.write_bytes(data)
        return real_verify(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 2, "ops_per_rank": 3}
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v000000004"
    assert codes == [4, 4]
    assert record["error"] == _error(
        f"link_exclusive violated 3 of 8, first {path} won by [0, 1]",
        "verify_mismatch",
    )
    [link] = [s for s in record["semantics"] if s["property"] == "link_exclusive"]
    assert (link["checked"], link["violations"]) == (8, 3)
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.state.md").read_text()
    assert (
        "Under `link`, `link_exclusive` counts each version once that two or more "
        "ranks won, that one rank won and no file holds, or whose file's recorded "
        "wins are not one win by the rank stamped in it, and its example names the "
        "version's file."
    ) in page
    assert "and wins with no file" not in page


@pytest.mark.parametrize(
    ("reads", "cut", "late_emfile", "checked", "violations", "words"),
    [
        pytest.param(("whole", "whole"), False, False, 3, 0, None, id="whole"),
        pytest.param(
            ("stamp", "stamp"),
            False,
            False,
            3,
            1,
            "link_exclusive violated 1 of 3, first {v} stamped by rank 1, won by [0]",
            id="stamp",
        ),
        pytest.param(
            ("whole", "stamp"),
            False,
            False,
            3,
            1,
            "link_exclusive violated 1 of 3, first {v} stamped by rank 1, won by [0]",
            id="right-then-wrong",
        ),
        pytest.param(
            ("stamp", "whole"),
            False,
            False,
            3,
            1,
            "link_exclusive violated 1 of 3, first {v} stamped by rank 1, won by [0]",
            id="wrong-then-right",
        ),
        pytest.param(
            ("whole", "whole"),
            False,
            True,
            1,
            0,
            "open of {k}/v000000002 {emfile}",
            id="matching-then-emfile",
        ),
        pytest.param(
            ("whole", "stamp"),
            False,
            True,
            1,
            1,
            "link_exclusive violated 1 of 1, first {v} stamped by rank 1, won by [0]; "
            "rank 0 also failed, scenario_error: open of {k}/v000000002 {emfile}",
            id="right-then-wrong-then-emfile",
        ),
        pytest.param(
            ("whole", "damaged"),
            False,
            False,
            3,
            0,
            "{v} holds a damaged value, filler differs",
            id="second-damaged",
        ),
        pytest.param(
            ("whole", "EIO"),
            False,
            False,
            3,
            0,
            "verify faults: read EIO 1, first verify: read of {v} raised EIO; 3 of 3 "
            "versions, 4 of 5 files checked",
            id="second-eio",
        ),
        pytest.param(
            ("EIO", "stamp"),
            False,
            False,
            3,
            1,
            "link_exclusive violated 1 of 3, first {v} stamped by rank 1, won by [0]; "
            "verify faults: read EIO 1, first verify: read of {v} raised EIO; 3 of 3 "
            "versions, 4 of 5 files checked",
            id="first-eio-stamp",
        ),
        pytest.param(
            ("whole", "damaged"),
            True,
            False,
            0,
            0,
            "{v} holds a damaged value, filler differs; verify faults: listdir EIO 1, "
            "first verify: listdir of {k} raised EIO; 0 of 3 versions, 5 of 5 files "
            "checked",
            id="cut-listing-second-damaged",
        ),
    ],
)
def test_state_link_reads_each_name_of_a_version_and_judges_it_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reads: tuple[str, str],
    cut: bool,
    late_emfile: bool,
    checked: int,
    violations: int,
    words: str | None,
) -> None:
    """Rank 0 wins versions 1 to 3 of key 0. Before verify, the test gives version
    1 a second name, `v1`. Verify reads the file once for each name and judges
    each read for damage. `reads` supplies the file as written, the file stamped
    by rank 1, the file with a flipped filler byte, or EIO. The first whole read
    counts version 1 once for `link_exclusive`. The first wrong stamp counts
    as one violation in either order. Two stamps from the winner add no violation.
    A damaged or failed second read still fails the run. With `late_emfile`
    the open of version 2 raises after version 1's reads. The wrong stamp, if
    any, leads the error. With `cut` the listing returns every name before
    EIO, so verify skips the link judgments and still reads every name for damage."""
    real_verify = swarm_state.StateScenario.verify
    real_read = faults.read_whole_and_close
    real_list = faults.listed_names
    left = list(reads)

    def listing(path: Path) -> tuple[list[str], Fault | None]:
        names, fault = real_list(path)
        if cut and str(path).endswith("/state/k00000"):
            return names, Fault("listdir", "EIO", str(path))
        return names, fault

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        if late_emfile and str(path).endswith("/state/k00000/v000000002"):
            later_error("EMFILE", str(path))
        if not str(path).endswith("/state/k00000/v000000001"):
            return real_read(path)
        got = left.pop(0)
        if got == "EIO":
            return Fault("read", "EIO", str(path)), None
        data, shut = real_read(path)
        assert isinstance(data, bytes)
        if got == "damaged":
            data = data[:20] + bytes([data[20] ^ 1]) + data[21:]
        elif got == "stamp":
            stamped = bytearray(data)
            _stamp_rank_1(stamped)
            data = bytes(stamped)
        return data, shut

    def verify(self: swarm_state.StateScenario, ctx: RunContext, params: Any) -> Any:
        version = ctx.workdir / "state" / "k00000" / "v000000001"
        os.link(version, version.with_name("v1"))
        monkeypatch.setattr(swarm_state, "listed_names", listing)
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 1, "ops_per_rank": 3}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    [link] = [s for s in record["semantics"] if s["property"] == "link_exclusive"]
    k = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    error = None
    if words is not None:
        kind = (
            "scenario_error"
            if words.startswith(("verify", "open of"))
            else "verify_mismatch"
        )
        error = _error(
            words.format(k=k, v=f"{k}/v000000001", emfile=EMFILE_WORDS), kind
        )
    assert (codes, record["error"], link["checked"], link["violations"]) == (
        [0] if words is None else [4],
        error,
        checked,
        violations,
    )


@pytest.mark.parametrize(
    ("wins", "unread", "words"),
    [
        pytest.param(
            2,
            True,
            "link_exclusive violated 1 of 3, first {v}1 won by [0, 0]; verify faults: "
            "read EIO 1, first verify: read of {v}1 raised EIO; 3 of 3 versions, 3 of "
            "4 files checked",
            id="twice-unread",
        ),
        pytest.param(
            1,
            True,
            "verify faults: read EIO 1, first verify: read of {v}1 raised EIO; 2 of 3 "
            "versions, 3 of 4 files checked",
            id="once-unread",
        ),
        pytest.param(
            2,
            False,
            "link_exclusive violated 1 of 3, first {v}1 won by [0, 0]",
            id="twice",
        ),
    ],
)
def test_state_link_counts_each_win_of_a_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wins: int,
    unread: bool,
    words: str,
) -> None:
    """Under `link` rank 0 wins versions 1 to 3 of key 0, and with `wins` 2 it
    records a second win of version 1, as two links of one name that both
    return success leave. With `unread`, verify's read of version 1 meets EIO.
    Two wins break `link_exclusive` whatever the version's file holds, so the
    version won twice is a violation, read or not, that names no missing file,
    with the EIO after it. A version won once whose read met EIO counts as
    skipped, and the EIO alone fails the run."""
    real_exchange = swarm_state.StateScenario.exchange
    real_verify = swarm_state.StateScenario.verify
    real_read = faults.read_whole_and_close

    def exchange(self: swarm_state.StateScenario, *args: Any) -> Any:
        if wins == 2:
            self._wins.append((0, 1))
        return real_exchange(self, *args)

    def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
        if unread and str(path).endswith("/state/k00000/v000000001"):
            return Fault("read", "EIO", str(path)), None
        return real_read(path)

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link", "keys": 1, "ops_per_rank": 3}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    v = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v00000000"
    kind = "verify_mismatch" if wins == 2 else "scenario_error"
    assert (codes, record["error"]) == ([4], _error(words.format(v=v), kind))


@pytest.mark.parametrize("kind", ["EMFILE", "bug"])
@pytest.mark.parametrize(
    ("style", "raising", "witness"),
    [
        pytest.param(
            "lock_replace",
            "k00002",
            "close_to_open violated 1 of 14, first {root}/k00000 holds counter 10 "
            "after 11 updates, 1 lost",
            id="lost-update",
        ),
        pytest.param(
            "link",
            "k00002/v000000000",
            "link_exclusive violated 1 of 14, first {root}/k00001/v000000001 "
            "stamped by rank 0, won by []",
            id="lost-reply",
        ),
        pytest.param("link", "k00002/v000000001", None, id="mid-key-raise-alone"),
    ],
)
def test_state_raise_after_a_judged_key_keeps_its_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    style: Style,
    raising: str,
    witness: str | None,
    kind: str,
) -> None:
    """Key 0 lost an update under `lock_replace`, or the win of version 1 of key
    1 lost its reply under `link`, and verify's read of key 2 then raises, out
    of descriptors or on a bug. The run fails with the violation that rank 0
    judged as it read its key, counted over the keys judged before the raise,
    followed by the raise. A raise inside key 2's versions with nothing wrong
    keeps its `scenario_error`: the wins of versions it did not read count as no
    violation."""
    real = swarm_state.StateScenario.exchange

    def exchange(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        root = ctx.workdir / "state"
        if witness is None:
            pass
        elif style == "lock_replace":
            data = bytearray((root / "k00000").read_bytes())
            _lose_update(data)
            (root / "k00000").write_bytes(data)
        else:
            self._wins.remove((1, 1))

        def read(path: Path) -> tuple[bytes | Fault, Fault | None]:
            if path == root / raising:
                later_error(kind, str(path))
            return faults.read_whole_and_close(path)

        monkeypatch.setattr(swarm_state, "read_whole_and_close", read)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    root = f"{tmp_path}/prism-{record['run_id']}/state"
    later = later_words(kind, f"{root}/{raising}")
    error = record["error"]
    if witness is None:
        message = f"also failed, scenario_error: {error['message']}"
        assert (codes, error["kind"], message.startswith(later)) == (
            [4],
            "scenario_error",
            True,
        )
        return
    assert (
        codes,
        error["kind"],
        error["message"].startswith(f"{witness.format(root=root)}; rank 0 {later}"),
    ) == ([4], "verify_mismatch", True), error


def test_state_lost_reply_names_the_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The win of version 1 of key 1 is dropped before verify, as when the reply
    # to a link that took effect is lost.
    real = swarm_state.StateScenario.exchange

    def exchange(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        self._wins.remove((1, 1))
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00001/v000000001"
    assert (codes, record["error"]["message"]) == (
        [4],
        f"link_exclusive violated 1 of 20, first {path} stamped by rank 0, won by []",
    )


@pytest.mark.parametrize(
    ("style", "store"),
    [("lock_replace", "close_to_open"), ("link", "link_exclusive")],
)
def test_state_failed_share_invents_no_lost_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: Style, store: str
) -> None:
    """Rank 1's `exchange` raises, so rank 0 has no share of its updates, judges
    no key against the updates of the ranks that shared, and the run fails with
    rank 1's error alone, the counter or version check unjudged. Judging rank
    0's updates alone would count each of rank 1's as lost or won by no rank."""
    real = swarm_state.StateScenario.exchange

    def exchange(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        if ctx.rank.rank == 1:
            raise RuntimeError("planted exchange bug")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "exchange", exchange)
    params = {**_STATE, "ops_per_rank": 10, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    assert (
        codes,
        record["error"],
        [row for row in _semantics(record) if row[0] == store],
    ) == (
        [4, 4],
        _error("planted exchange bug", rank=1),
        [(store, True, 0, 0)],
    )


def _reads_with(
    read: Callable[[int, memoryview], int],
) -> Callable[[str, memoryview], tuple[int | Fault, Fault | None]]:
    """Return a stand-in for the `read_into_and_close` of `swarm_state` that fills
    the buffer by `read`, a test's read of an fd, between the open and the close
    of `faults.read_and_close`, so an error that `read` raises is the read's
    `Fault`."""
    return lambda path, view: faults.read_and_close(path, lambda fd: read(fd, view))


def _edit_before_verify(
    monkeypatch: pytest.MonkeyPatch, name: str, edit: Callable[[bytearray], None]
) -> None:
    """Make `swarm.state` apply `edit` to the bytes of `state/<name>` just before
    its verify."""
    real = swarm_state.StateScenario.verify

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        path = ctx.workdir / "state" / name
        data = bytearray(path.read_bytes())
        edit(data)
        path.write_bytes(data)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)


@pytest.mark.parametrize(
    ("style", "semantics"),
    [
        pytest.param(
            "lock_replace",
            [
                ("no_estale", True, 20, 1),
                ("atomic_replace", True, 19, 0),
                ("close_to_open", True, 19, 0),
            ],
            id="lock_replace",
        ),
        pytest.param(
            "link",
            [
                ("no_estale", True, 20, 1),
                ("close_to_open", True, 19, 0),
                ("link_exclusive", True, 19, 0),
            ],
            id="link",
        ),
    ],
)
def test_state_estale_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    style: Style,
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    # The third read of the phase gets ESTALE: that update writes nothing and the
    # op still counts, so the store check sees 19 updates and no_estale fails.
    calls = itertools.count(1)

    def stale_once(fd: int, view: memoryview) -> int:
        if next(calls) == 3:
            raise OSError(errno.ESTALE, "injected ESTALE")
        return posix.read_full(fd, view)

    monkeypatch.setattr(swarm_state, "read_into_and_close", _reads_with(stale_once))
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/{_STATE_FILE[style]}"
    assert (codes, record["phases"][0]["ops"], record["error"]["message"]) == (
        [4],
        19,
        (
            f"no_estale violated 1 of 20, first rank 0 key 0 op 2: read of {path} "
            "raised ESTALE"
        ),
    )
    assert record["phases"][0]["errno_counts"] == {"ESTALE": 1}
    assert _semantics(record) == semantics


@pytest.mark.parametrize(
    ("scenario", "world", "params", "checked"),
    [
        pytest.param(
            "swarm.board",
            2,
            {"placement": "same_node", "post_size": 64, "flushes": 2},
            ["atomic_replace", "close_to_open", "visible_within_timeout"],
            id="board",
        ),
        pytest.param(
            "swarm.checkout",
            3,
            {
                "readers": 1,
                "placement": "same_node",
                "experiments_per_rank": 1,
                "num_files": 10,
                "total_bytes": 10000,
                "size_distribution": "fixed",
            },
            ["close_to_open", "flock_exclusion"],
            id="checkout",
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ],
        ),
        pytest.param(
            "swarm.state",
            2,
            {**_STATE, "style": "lock_replace"},
            ["atomic_replace", "close_to_open", "no_estale"],
            id="state-lock_replace",
        ),
        pytest.param(
            "swarm.state",
            2,
            {**_STATE, "style": "link"},
            ["close_to_open", "link_exclusive", "no_estale"],
            id="state-link",
        ),
    ],
)
def test_swarm_judges_tally_no_property_that_checks_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    world: int,
    params: dict[str, Any],
    checked: list[str],
) -> None:
    """Every property of `swarm.board`, `swarm.checkout`, and `swarm.state` has one
    producer, the checks that its phases and verify make as they judge, so rank
    0's judge keeps no `Tally` of a property that a check counts, which a fold
    that adds the counts of independent producers would count twice. Each
    `swarm.state` run meets an ESTALE, which its update checks count. Rank 0
    folds what it holds each time it writes the record. The checkout case's
    three ranks' git children took up to 3.4 s on two CPUs (measured), so that
    case runs in the integration step."""
    monkeypatch.setattr(
        swarm_state, "read_into_and_close", _reads_with(_stale_third_read())
    )
    folded: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    def spy(
        tallies: Sequence[Any], held: Held, promises: frozenset[Property], pass_: Any
    ) -> list[Any]:
        props = {f.prop for _, _, f in held if f.prop is not None}
        marks = {f.prop for _, _, f in held if f.kind in ("promised", "unpromised")}
        tallied = tuple(sorted({t.property for _, _, t in tallies}))
        folded.add((tallied, tuple(sorted(props - marks))))
        return fold(tallies, held, promises, pass_)

    monkeypatch.setattr("prism_bench.runner.fold", spy)
    run_ranks(scenario, tmp_path, params, world, monkeypatch)
    assert folded == {((), tuple(checked))}


_STATE_FILE: dict[str, str] = {
    "lock_replace": "k00000",
    "link": "k00000/v000000001",
}
"""The file that op 2 of rank 0 reads in a run of `_STATE`, by style."""

_STATE_READ: dict[str, Property] = {
    "lock_replace": "atomic_replace",
    "link": "close_to_open",
}
"""The property that judges each update read, by style."""


@pytest.mark.parametrize("style", ["lock_replace", "link"])
def test_state_eio_fails_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: Style
) -> None:
    calls = itertools.count(1)

    def eio_once(fd: int, view: memoryview) -> int:
        if next(calls) == 3:
            raise OSError(errno.EIO, "injected EIO")
        return posix.read_full(fd, view)

    monkeypatch.setattr(swarm_state, "read_into_and_close", _reads_with(eio_once))
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/{_STATE_FILE[style]}"
    message = (
        f"update faults: read EIO 1, first rank 0 key 0 op 2: read of {path} raised "
        "EIO; 19 of 20 reads checked"
    )
    # The words count the failed read once, and the rows say which check left it
    # unjudged.
    read, store = _STATE_READ[style], _STATE_CHECK[style]
    assert (
        codes,
        record["error"],
        [p["ops"] for p in record["phases"]],
        [(c["property"], c["checked"], c["violations"]) for c in record["semantics"]],
    ) == (
        [4],
        {"kind": "io_error", "message": message, "rank": 0, "capability": None},
        [19],
        [("no_estale", 20, 0), (read, 19, 0), (store, 19, 0)],
    )
    assert record["phases"][0]["errno_counts"] == {"EIO": 1}


def test_state_update_keeps_its_raw_doc_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's third read of phase `update`, op 2's of key 0, meets EIO, and its
    fifth runs out of descriptors. The run fails with the raise, followed by the
    EIO as a storage error of the phase, and the rank's raw doc of `update`
    counts the EIO among the 5 reads it tried."""
    calls = itertools.count(1)

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        n = next(calls)
        if n == 3:
            return Fault("read", "EIO", path), None
        if n == 5:
            later_error("EMFILE", path)
        return faults.read_into_and_close(path, view)

    monkeypatch.setattr(swarm_state, "read_into_and_close", read)
    codes, record = run_ranks("swarm.state", tmp_path, _STATE, 1, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    eio = f"key 0 op 2: read of {key} raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r0-update.json"
    assert (codes, record["error"], json.loads(raw.read_text())) == (
        [4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {key} {EMFILE_WORDS}; rank 0 also failed, io_error: update "
                f"faults: read EIO 1, first rank 0 {eio}; 3 of 4 reads checked"
            ),
            "rank": 0,
            "capability": None,
        },
        {
            "reads": 5,
            "retries": 0,
            "estale": 0,
            "faults": {"read EIO": 1},
            "fault_first": {"read EIO": eio},
        },
    )


def _short_third_read() -> Callable[[int, memoryview], int]:
    calls = itertools.count(1)

    def read(fd: int, view: memoryview) -> int:
        got = posix.read_full(fd, view)
        return 40 if next(calls) == 3 else got

    return read


def _long_third_read() -> Callable[[int, memoryview], int]:
    calls = itertools.count(1)

    def read(fd: int, view: memoryview) -> int:
        got = posix.read_full(fd, view)
        if next(calls) != 3:
            return got
        view[got] = 0
        return got + 1

    return read


def _edit_third_read(
    edit: Callable[[bytearray], None],
) -> Callable[[], Callable[[int, memoryview], int]]:
    def make() -> Callable[[int, memoryview], int]:
        calls = itertools.count(1)

        def read(fd: int, view: memoryview) -> int:
            got = posix.read_full(fd, view)
            if next(calls) == 3:
                data = bytearray(view[:got])
                edit(data)
                view[:got] = data
            return got

        return read

    return make


# The third read, op 2, reads key 0 after op 0 wrote its version 1 and op 1 wrote
# key 1. A damaged read writes nothing, so under link 19 versions reach disk.
_CORRUPT_SEMANTICS = {
    "lock_replace": [
        ("no_estale", True, 20, 0),
        ("atomic_replace", True, 20, 1),
        ("close_to_open", True, 19, 0),
    ],
    "link": [
        ("no_estale", True, 20, 0),
        ("close_to_open", True, 20, 1),
        ("link_exclusive", True, 19, 0),
    ],
}


@pytest.mark.parametrize("style", ["lock_replace", "link"])
@pytest.mark.parametrize(
    ("read", "fault"),
    [
        pytest.param(_short_third_read, "read 40 of 6144 bytes", id="short"),
        pytest.param(_long_third_read, "read 6145 of 6144 bytes", id="long"),
        pytest.param(_edit_third_read(_flip_bit), "filler differs", id="filler"),
        pytest.param(_edit_third_read(_tear), "headers differ", id="torn"),
    ],
)
def test_state_corrupt_read_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[], Callable[[int, memoryview], int]],
    fault: str,
    style: Style,
) -> None:
    # The third read of the phase returns a damaged value while the file stays
    # whole: that update writes nothing and fails the read check of its style.
    monkeypatch.setattr(swarm_state, "read_into_and_close", _reads_with(read()))
    params = {**_STATE, "style": style}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/{_STATE_FILE[style]}"
    first = f"rank 0 op 2: {path} holds a damaged value, {fault}"
    prop = "close_to_open" if style == "link" else "atomic_replace"
    assert (codes, record["error"]["message"], _semantics(record)) == (
        [4],
        f"{prop} violated 1 of 20, first {first}",
        _CORRUPT_SEMANTICS[style],
    )


def test_state_link_read_checks_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both headers of the third read, of key 0's version 1, carry counter 0.
    monkeypatch.setattr(
        swarm_state,
        "read_into_and_close",
        _reads_with(_edit_third_read(_lower_counter)()),
    )
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/{_STATE_FILE['link']}"
    first = f"rank 0 op 2: {path} holds a damaged value, version 1 counter 0"
    assert (codes, record["error"]["message"], _semantics(record)) == (
        [4],
        f"close_to_open violated 1 of 20, first {first}",
        _CORRUPT_SEMANTICS["link"],
    )


def _hybrid(data: bytearray) -> None:
    """Lower the version of both headers of a value by 1 and keep their counter,
    as a header that joins an older write's version to a newer write's counter
    holds."""
    h = swarm_state._VALUE.size
    version, counter, writer = swarm_state._VALUE.unpack_from(data)
    data[:h] = data[-h:] = swarm_state._VALUE.pack(version - 1, counter, writer)


def test_state_lock_replace_read_checks_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The third read of the phase, of key 0 after op 0 wrote version 1 with
    counter 1, gets both headers alike with version 0 and counter 1, which no
    write left, so under `lock_replace` the read is damaged and breaks
    `atomic_replace`."""
    monkeypatch.setattr(
        swarm_state, "read_into_and_close", _reads_with(_edit_third_read(_hybrid)())
    )
    params = {**_STATE, "style": "lock_replace"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/{_STATE_FILE['lock_replace']}"
    first = f"rank 0 op 2: {path} holds a damaged value, version 0 counter 1"
    assert (codes, record["error"]["message"], _semantics(record)) == (
        [4],
        f"atomic_replace violated 1 of 20, first {first}",
        _CORRUPT_SEMANTICS["lock_replace"],
    )


@pytest.mark.parametrize("fs_type", ["nfs", "lustre"])
def test_state_damaged_phase_read_fails_where_replace_is_atomic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fs_type: str
) -> None:
    # The third read of the phase returns a damaged value while the file stays
    # whole, so verify finds no damage. NFS and Lustre promise atomic_replace,
    # which a damaged read of a renamed value breaks, even though neither promises
    # the lost-update check under lock_replace.
    def probe(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": fs_type})

    monkeypatch.setattr(
        swarm_state, "read_into_and_close", _reads_with(_edit_third_read(_flip_bit)())
    )
    codes, record = run_ranks(
        "swarm.state", tmp_path, _STATE, 1, monkeypatch, probe=probe
    )
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    assert (codes, record["error"]["message"], _semantics(record)) == (
        [4],
        (
            "atomic_replace violated 1 of 20, first rank 0 op 2: "
            f"{path} holds a damaged value, filler differs"
        ),
        [
            ("no_estale", False, 20, 0),
            ("atomic_replace", True, 20, 1),
            ("close_to_open", False, 19, 0),
        ],
    )


def _stale_third_read() -> Callable[[int, memoryview], int]:
    calls = itertools.count(1)

    def stale_once(fd: int, view: memoryview) -> int:
        if next(calls) == 3:
            raise OSError(errno.ESTALE, "injected ESTALE")
        return posix.read_full(fd, view)

    return stale_once


@pytest.mark.parametrize(
    ("read", "fs_type", "error", "semantics"),
    [
        pytest.param(
            None,
            "nfs",
            "io_error: EIO planted after the phase",
            [("no_estale", False, 20, 0), ("atomic_replace", True, 20, 0)],
            id="error-only",
        ),
        pytest.param(
            _stale_third_read,
            "xfs",
            (
                "verify_mismatch: no_estale violated 1 of 20, first rank 0 key 0 op 2: "
                "read of {path} raised ESTALE" + AFTER_PHASE
            ),
            [("no_estale", True, 20, 1), ("atomic_replace", True, 19, 0)],
            id="estale",
        ),
        pytest.param(
            lambda: _edit_third_read(_flip_bit)(),
            "nfs",
            (
                "verify_mismatch: atomic_replace violated 1 of 20, first rank 0 op 2: "
                "{path} holds a damaged value, filler differs" + AFTER_PHASE
            ),
            [("no_estale", False, 20, 0), ("atomic_replace", True, 20, 1)],
            id="damaged",
        ),
    ],
)
def test_state_phase_read_survives_a_failed_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[], Callable[[int, memoryview], int]] | None,
    fs_type: str,
    error: str,
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    """A read of phase `update` that raised ESTALE, or returned a damaged value on
    a mount that promises `atomic_replace`, still fails the run with
    `verify_mismatch` when the phase then fails, so no verify runs, and the record
    keeps both checks with every read the phase judged. Without such a read the
    phase's EIO stands alone."""

    def probe(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": fs_type})

    if read is not None:
        monkeypatch.setattr(swarm_state, "read_into_and_close", _reads_with(read()))
    fail_after_phase(monkeypatch, swarm_state.StateScenario, "update")
    codes, record = run_ranks(
        "swarm.state", tmp_path, _STATE, 1, monkeypatch, probe=probe
    )
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    failed = record["error"]
    assert (codes, f"{failed['kind']}: {failed['message']}", _semantics(record)) == (
        [4],
        error.format(path=path),
        semantics,
    )


def test_state_lost_update_on_nfs_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Key 0 loses one update between the phase and verify. NFS does not promise the
    # lost-update check under lock_replace, so the run passes, and the check names
    # how many updates the key lost.
    real = swarm_state.StateScenario.verify

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        path = ctx.workdir / "state" / "k00000"
        data = bytearray(path.read_bytes())
        _lose_update(data)
        path.write_bytes(data)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    codes, record = run_ranks(
        "swarm.state", tmp_path, _STATE, 1, monkeypatch, probe=_nfs
    )
    [check] = [s for s in record["semantics"] if s["property"] == "close_to_open"]
    assert (codes, record["status"], check["promised"], check["violations"]) == (
        [0],
        "ok",
        False,
        1,
    )
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    assert check["example"] == f"{path} holds counter 10 after 11 updates, 1 lost"


@pytest.mark.parametrize(
    "shown",
    [
        pytest.param(["v000000000"], id="version-0"),
        pytest.param([], id="empty"),
        pytest.param([".tmp.0.0"], id="no-version"),
    ],
)
def test_state_link_stale_listing_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shown: list[str]
) -> None:
    # Every listing shows only `shown`, version 0 or no version at all, as a client
    # with a stale directory cache would. Setup wrote version 0, so the op reads it
    # either way. Each lost link tells the op that the next version exists, so the
    # op reads past it, and an op on a key with w earlier wins retries w times.
    real = faults.listed_names
    listings = itertools.count(1)

    def stale(path: str | Path) -> tuple[list[str], Fault | None]:
        if next(listings) > 1000:
            raise RuntimeError("the op lists the key forever")
        got, fault = real(path)
        return (got, fault) if fault is not None else (shown, None)

    real_verify = swarm_state.StateScenario.verify

    def verify(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> Any:
        # Verify lists the store whole.
        monkeypatch.setattr(swarm_state, "listed_names", real)
        return real_verify(self, ctx, params)

    monkeypatch.setattr(swarm_state, "listed_names", stale)
    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    draws = [swarm_state.zipf_key(0, 0, n, 4, 1.1) for n in range(20)]
    retries = sum(n * (n - 1) // 2 for n in map(draws.count, range(4)))
    [raw] = (tmp_path / "out").glob("*-swarm/r0-update.json")
    assert (codes, json.loads(raw.read_text())["retries"]) == ([0], retries)
    assert _semantics(record) == [
        ("no_estale", True, 20 + retries, 0),
        ("close_to_open", True, 20 + retries, 0),
        ("link_exclusive", True, 20, 0),
    ]


def _miss_third_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the `open` of the third read that `swarm_state` makes by
    `read_into_and_close`, the read of op 2, meet ENOENT, leaving every other
    read alone."""
    reads = itertools.count(1)
    real = faults.read_into_and_close

    def read_into_and_close(path: str, *args: Any) -> Any:
        if next(reads) == 3:
            err = FileNotFoundError(errno.ENOENT, "injected ENOENT", path)
            return classify(err, "open", path), None
        return real(path, *args)

    monkeypatch.setattr(swarm_state, "read_into_and_close", read_into_and_close)


@pytest.mark.parametrize("fs_type", ["local", "nfs"])
def test_state_missing_key_breaks_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fs_type: str
) -> None:
    # The third read of the phase, op 2 of key 0, finds the key missing. Every
    # update renames a whole value over the key and nothing removes it, so the
    # read breaks atomic_replace, which local filesystems and NFS promise, as a
    # torn read does. That update writes nothing, so 19 updates reach the counters,
    # and its ENOENT fails its op, so the phase holds 19 ops.
    def probe(path: str) -> TargetInfo:
        info = posix.target_info(path)
        return (
            info if fs_type == "local" else info.model_copy(update={"fs_type": fs_type})
        )

    _miss_third_open(monkeypatch)
    codes, record = run_ranks(
        "swarm.state", tmp_path, _STATE, 1, monkeypatch, probe=probe
    )
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    assert (codes, record["error"], _semantics(record)) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": (
                "atomic_replace violated 1 of 20, first rank 0 key 0 op 2: "
                f"open of {path} raised ENOENT"
            ),
            "rank": 0,
            "capability": None,
        },
        [
            ("no_estale", fs_type == "local", 20, 0),
            ("atomic_replace", True, 20, 1),
            ("close_to_open", fs_type == "local", 19, 0),
        ],
    )
    update = record["phases"][0]
    assert (update["ops"], update["errno_counts"]) == (19, {"ENOENT": 1})


def test_state_link_missing_version_is_a_reader_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Under link no property counts a missing version, so an ENOENT of a version
    # read ends that update and fails the run as a storage error of the phase,
    # named.
    _miss_third_open(monkeypatch)
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/state/k00000/v000000001"
    message = (
        f"update faults: open ENOENT 1, first rank 0 key 0 op 2: open of {path} "
        "raised ENOENT; 19 of 20 reads checked"
    )
    assert (
        codes,
        record["error"],
        [(c["property"], c["checked"], c["violations"]) for c in record["semantics"]],
    ) == (
        [4],
        {"kind": "io_error", "message": message, "rank": 0, "capability": None},
        [("no_estale", 20, 0), ("close_to_open", 19, 0), ("link_exclusive", 19, 0)],
    )


def test_state_truncated_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Key 0 is cut to 40 bytes after setup, header intact. The update reads the
    # short value, which breaks atomic_replace, and must not rebuild it from that
    # header, so the op moves only the 40 bytes it read.
    real = swarm_state.StateScenario.setup

    def setup(
        self: swarm_state.StateScenario,
        ctx: RunContext,
        params: swarm_state.StateParams,
    ) -> None:
        real(self, ctx, params)
        os.truncate(ctx.workdir / "state" / "k00000", 40)

    monkeypatch.setattr(swarm_state.StateScenario, "setup", setup)
    params = {"placement": "same_node", "keys": 1, "value_size": 64, "ops_per_rank": 1}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"], _rows(record)) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": (
                "atomic_replace violated 1 of 1, first rank 0 op 0: "
                f"{tmp_path}/prism-{record['run_id']}/state/k00000 holds a "
                "damaged value, read 40 of 64 bytes"
            ),
            "rank": 0,
            "capability": None,
        },
        [("update", 1, 40)],
    )


@pytest.mark.parametrize(
    ("fs_type", "link", "lock_replace"),
    [("ext4", True, True), ("nfs4", False, False), ("lustre", False, False)],
)
def test_state_promised(fs_type: str, link: bool, lock_replace: bool) -> None:
    promises = common_promises([(fs_type, {})])
    assert state_promised("link", "flock", promises) is link
    assert state_promised("lock_replace", "flock", promises) is lock_replace


@pytest.mark.parametrize(
    ("dropped", "fcntl_promised", "flock_promised"),
    [("fcntl_exclusion", False, True), ("flock_exclusion", True, False)],
)
def test_state_promised_follows_lock_kind(
    dropped: Property, fcntl_promised: bool, flock_promised: bool
) -> None:
    promises = common_promises([("ext4", {})]) - {dropped}
    assert (
        state_promised("lock_replace", "fcntl", promises),
        state_promised("lock_replace", "flock", promises),
    ) == (fcntl_promised, flock_promised)


_STATE_ONE = {"placement": "same_node", "keys": 1, "value_size": 64, "ops_per_rank": 3}


@pytest.mark.parametrize(
    ("name", "params", "world"),
    [
        pytest.param(
            "swarm.board",
            {"placement": "same_node", "post_size": 64, "flushes": 2},
            2,
            id="board",
        ),
        pytest.param("swarm.state", _STATE_ONE, 1, id="state"),
    ],
)
def test_board_and_state_record_their_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: dict[str, Any],
    world: int,
) -> None:
    codes, record = run_ranks(name, tmp_path, params, world, monkeypatch)
    assert codes == [0] * world, record["error"]
    assert (record["data_pattern"], record["durability"], record["io_mode"]) == (
        "seeded:0",
        "close",
        "buffered",
    )


@pytest.mark.parametrize(
    ("name", "params"),
    [
        pytest.param("swarm.sqlite", {"txns_per_rank": 3}, id="sqlite"),
        pytest.param("swarm.state", _STATE_ONE, id="state_lock_replace"),
        pytest.param(
            "swarm.state",
            {**_STATE_ONE, "lock_kind": "fcntl"},
            id="state_lock_replace_fcntl",
        ),
        pytest.param("swarm.state", {**_STATE_ONE, "style": "link"}, id="state_link"),
    ],
)
def test_window_holds_only_storage_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, params: dict[str, Any]
) -> None:
    # Each seeded draw advances by 1 s a clock that nothing else moves, so a draw
    # inside the phase window lengthens it.
    clock = FakeClock()

    def slow(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            clock.advance(10**9)
            return real(*args)

        return call

    monkeypatch.setattr(random.Random, "randbytes", slow(random.Random.randbytes))
    monkeypatch.setattr(swarm_state, "zipf_key", slow(swarm_state.zipf_key))
    cls = load_scenario(name)
    scenario, typed = cls(), cls.Params.model_validate(params)
    ctx = _context(tmp_path, 0, 1, 1, clock=clock)
    scenario.setup(ctx, typed)
    [phase] = scenario.phases(typed)
    rec = Recorder(
        clock, rank=0, name=phase.name, kind=phase.kind, t0_ns=clock.now_ns()
    )
    scenario.run_phase(phase, ctx, typed, rec)
    timed = rec.finish(clock.now_ns())
    getattr(scenario, "release")(ctx, typed)  # noqa: B009, Scenario has no release
    scenario.teardown(ctx, typed)
    assert (timed.t1_ns - timed.t0_ns, timed.latencies_ns) == (0, array("q", [0] * 3))


@pytest.mark.parametrize(
    ("style", "name"), [("lock_replace", "k00000"), ("link", "k00000/v000000003")]
)
def test_state_value_layout(tmp_path: Path, style: Style, name: str) -> None:
    ctx = _context(tmp_path, 0, 1, 1)
    scenario = swarm_state.StateScenario()
    params = swarm_state.StateParams.model_validate({**_STATE_ONE, "style": style})
    scenario.setup(ctx, params)
    [update] = scenario.phases(params)
    rec = Recorder(FakeClock(), rank=0, name="update", kind=update.kind, t0_ns=0)
    scenario.run_phase(update, ctx, params, rec)
    # Version 3 and counter 3 by rank 0, around the 24 filler bytes of seed 0.
    header = (3).to_bytes(8, "little") * 2 + (0).to_bytes(4, "little")
    filler = random.Random(0).randbytes(24)
    assert (ctx.workdir / "state" / name).read_bytes() == header + filler + header


@pytest.mark.parametrize(
    ("keys", "seed", "lock", "key"),
    [(4, 1, "flock locks of 4 keys", 3), (1, 0, "flock lock of key 0", 0)],
)
def test_state_lock_wait_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keys: int,
    seed: int,
    lock: str,
    key: int,
) -> None:
    """Each reading of the clock moves it 1 ns, and no reading falls between the
    return of an update's lock call and the end of its span, so each update waits
    1 ns for its key's lock and holds it 1 ns. The longest wait is the first,
    whose key seed 1 draws as 3 of 4."""
    params = {**_STATE, "keys": keys, "seed": seed}
    codes, record = run_ranks(
        "swarm.state", tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    assert codes == [0], record["error"]
    assert record["phases"][0]["hazards"]["lock_wait"] == {
        "lock": lock,
        "contenders": 1,
        "acquisitions": 20,
        "wait_p50_ns": 1,
        "wait_p99_ns": None,
        "wait_p999_ns": None,
        "wait_max_ns": 1,
        "waits_over_1s": 0,
        "waits_over_10s": 0,
        "hold_p50_ns": 1,
        "hold_p99_ns": None,
        "hold_max_ns": 1,
        "wait_share": 0.5,
        "jain_fairness": None,
        "starved": 0,
        "witness": f"rank 0 waited 1 ns for the lock of key {key}, 2 ns into the "
        "phase; it took the lock 20 times in a 80 ns window",
    }


def test_state_link_records_no_hazards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    assert (codes, record["phases"][0]["hazards"]) == ([0], None)


def test_state_lock_wait_splits_at_the_lock_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another holder keeps the one key's side file lock until the first update
    # asks for it. That lock call closes the holder's fd and moves the shared
    # clock 100 ms before it takes the lock, so the first update waits at least
    # 100 ms before its hold begins, whenever it starts.
    real_run, real_call = swarm_state.StateScenario.run_phase, coord.FdLock.call
    clock = SharedClock()
    holder: list[int] = []

    def run_phase(self: swarm_state.StateScenario, *args: Any) -> None:
        fd = os.open(f"{self._keys[0]}.lock", os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        holder.append(fd)
        real_run(self, *args)

    def call(self: coord.FdLock, fd: int, op: int, path: str) -> Fault | None:
        if op == fcntl.LOCK_EX and holder:
            os.close(holder.pop())
            clock.advance(10**8)
        return real_call(self, fd, op, path)

    monkeypatch.setattr(swarm_state.StateScenario, "run_phase", run_phase)
    monkeypatch.setattr(coord.FdLock, "call", call)
    params = {**_STATE, "keys": 1, "ops_per_rank": 3}
    codes, record = run_ranks(
        "swarm.state",
        tmp_path,
        params,
        1,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    assert codes == [0], record["error"]
    got = record["phases"][0]["hazards"]["lock_wait"]
    assert (got["acquisitions"], got["wait_max_ns"] >= 10**8) == (3, True)


_SQLITE = {"placement": "same_node", "txns_per_rank": 10}


@pytest.mark.parametrize(
    ("share", "journal", "semantics"),
    [
        ("private", "wal", []),
        ("private", "delete", []),
        ("file", "delete", [("fcntl_exclusion", True, 10, 0)]),
    ],
    ids=["private-wal", "private-delete", "file-delete"],
)
def test_sqlite_one_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    share: str,
    journal: str,
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    params = {**_SQLITE, "share": share, "journal": journal}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    assert codes == [0], record["error"]
    assert _rows(record) == [("txn", 10, 0)]
    assert _semantics(record) == semantics


def _sql(*statements: str) -> Callable[[Path], None]:
    def damage(path: Path) -> None:
        with closing(sqlite3.connect(path, isolation_level=None)) as conn:
            for statement in statements:
                conn.execute(statement)

    return damage


def _overwrite_header(path: Path) -> None:
    with open(path, "r+b") as f:
        f.write(b"\xff" * 100)


_FILE = {"share": "file", "journal": "delete"}

_DELETE_ROW = _sql("DELETE FROM rows WHERE i = 3")

# Row 3 is lost and row 2 doubled, so the counter and the row count still match.
_DOUBLE_ROW = _sql(
    "DELETE FROM rows WHERE i = 3", "INSERT INTO rows SELECT * FROM rows WHERE i = 2"
)

_ZERO_BODY = _sql("UPDATE rows SET body = zeroblob(length(body)) WHERE i = 3")


@pytest.mark.parametrize(
    ("damage", "world", "params", "db", "message"),
    [
        pytest.param(
            _DELETE_ROW,
            1,
            {},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite misses row (0, 3)",
            id="private_lost_row",
        ),
        pytest.param(
            _DELETE_ROW,
            1,
            _FILE,
            "shared.sqlite",
            "fcntl_exclusion violated 1 of 10, first <w>/db/shared.sqlite misses row (0, 3)",
            id="file_lost_row",
        ),
        pytest.param(
            _DOUBLE_ROW,
            1,
            {},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite holds row (0, 2) twice",
            id="private_doubled_row",
        ),
        pytest.param(
            _DOUBLE_ROW,
            1,
            _FILE,
            "shared.sqlite",
            "fcntl_exclusion violated 2 of 10, first <w>/db/shared.sqlite holds row (0, 2) "
            "twice",
            id="file_doubled_row",
        ),
        pytest.param(
            _ZERO_BODY,
            1,
            {},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite holds row (0, 3) with a wrong body",
            id="private_wrong_body",
        ),
        pytest.param(
            _ZERO_BODY,
            1,
            _FILE,
            "shared.sqlite",
            "fcntl_exclusion violated 1 of 10, first <w>/db/shared.sqlite holds row (0, 3) "
            "with a wrong body",
            id="file_wrong_body",
        ),
        pytest.param(
            _sql("UPDATE counter SET n = 'ten'"),
            1,
            {},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite holds counter 'ten', not an integer",
            id="private_text_counter",
        ),
        pytest.param(
            _overwrite_header,
            1,
            {"journal": "delete"},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite file is not a database",
            id="private_unreadable",
        ),
        # Under `file` only rank 0 reads the database, so the other rank must learn
        # of the failure, or it waits alone and the run ends `rank_lost`.
        pytest.param(
            _overwrite_header,
            2,
            _FILE,
            "shared.sqlite",
            "<w>/db/shared.sqlite file is not a database",
            id="file_unreadable",
        ),
        pytest.param(
            _sql("DELETE FROM counter"),
            2,
            _FILE,
            "shared.sqlite",
            "fcntl_exclusion violated 1 of 20, first <w>/db/shared.sqlite holds no counter",
            id="file_no_counter",
        ),
        pytest.param(
            _sql("DELETE FROM identity"),
            1,
            {},
            "r00000.sqlite",
            "<w>/db/r00000.sqlite holds no identity row",
            id="private_no_identity",
        ),
        pytest.param(
            _sql("DELETE FROM identity"),
            2,
            _FILE,
            "shared.sqlite",
            "<w>/db/shared.sqlite holds no identity row",
            id="file_no_identity",
        ),
        pytest.param(
            _sql("UPDATE identity SET path = '/elsewhere.sqlite'"),
            1,
            {"share": "host"},
            "n000.sqlite",
            "<w>/db/n000.sqlite holds the identity row of /elsewhere.sqlite",
            id="host_other_identity",
        ),
    ],
)
def test_sqlite_damaged_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None],
    world: int,
    params: dict[str, str],
    db: str,
    message: str,
) -> None:
    # Every rank applies `damage` to the database between the phase and verify.
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        damage(ctx.workdir / "db" / db)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_SQLITE, **params}, world, monkeypatch
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * world,
        "verify_mismatch",
        message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}"),
    )


def test_sqlite_identity_row(tmp_path: Path) -> None:
    ctx = _context(tmp_path, 0, 1, 1)
    scenario = swarm_sqlite.SqliteScenario()
    params = swarm_sqlite.SqliteParams.model_validate(_SQLITE)
    scenario.setup(ctx, params)
    path = ctx.workdir / "db" / "r00000.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        got = conn.execute("SELECT * FROM identity").fetchall()
        root = conn.execute("SELECT name FROM sqlite_master WHERE rootpage = 2")
        # The fault matrix damages page 2 as the counter's root.
        assert (got, root.fetchall()) == ([(0, str(path))], [("counter",)])
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)


def _before_sqlite_verify(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], None]
) -> None:
    """Have rank 0 call `change` with its workdir between the phase and verify."""
    real = swarm_sqlite.SqliteScenario.verify

    def verify(
        self: swarm_sqlite.SqliteScenario,
        ctx: RunContext,
        params: swarm_sqlite.SqliteParams,
    ) -> Json:
        if ctx.rank.rank == 0:
            change(ctx.workdir)
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "verify", verify)


@pytest.mark.parametrize(
    ("counter", "checked", "violations", "message"),
    [
        pytest.param(None, 20, 0, None, id="healthy"),
        pytest.param(
            22,
            20,
            2,
            "fcntl_exclusion violated 2 of 20, first {workdir}/db/shared.sqlite "
            "holds counter 22, not 20",
            id="small_miscount",
        ),
        pytest.param(
            2**63 - 1,
            9_223_372_036_854_775_787,
            9_223_372_036_854_775_787,
            "fcntl_exclusion violated 9223372036854775787 of 9223372036854775787, "
            "first {workdir}/db/shared.sqlite holds counter 9223372036854775807, not 20",
            id="damaged",
        ),
    ],
)
def test_sqlite_large_counter_finishes_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    counter: int | None,
    checked: int,
    violations: int,
    message: str | None,
) -> None:
    if counter is not None:
        damage = _sql(f"UPDATE counter SET n = {counter}")
        _before_sqlite_verify(monkeypatch, lambda w: damage(w / "db/shared.sqlite"))
    codes, record = in_fork(
        lambda: run_ranks(
            "swarm.sqlite", tmp_path, {**_SQLITE, **_FILE}, 2, monkeypatch
        )
    )
    if message is None:
        assert (codes, record["error"]) == ([0, 0], None)
    else:
        workdir = tmp_path / f"prism-{record['run_id']}"
        assert (codes, record["error"]) == (
            [4, 4],
            {
                "kind": "verify_mismatch",
                "message": message.format(workdir=workdir),
                "rank": 0,
                "capability": None,
            },
        )
    assert _semantics(record) == [("fcntl_exclusion", True, checked, violations)]


def _swap(workdir: Path) -> None:
    """Put a copy of rank 1's database in place of rank 0's by a rename, so rank
    0's held connection keeps its old file."""
    db = workdir / "db"
    shutil.copyfile(db / "r00001.sqlite", db / "copy.sqlite")
    os.replace(db / "copy.sqlite", db / "r00000.sqlite")


_SWAPPED = "<w>/db/r00000.sqlite holds the identity row of <w>/db/r00001.sqlite"


@pytest.mark.parametrize(
    ("change", "journal", "kind", "message"),
    [
        # Rank 0's write-ahead log still gives its own rows over rank 1's file.
        pytest.param(_swap, "wal", "verify_mismatch", _SWAPPED, id="swapped"),
        # Rank 1's rows come with its file, and the identity row names the swap
        # ahead of them.
        pytest.param(
            _swap,
            "delete",
            "verify_mismatch",
            _SWAPPED + "; rank 0 also failed, verify_mismatch: "
            "<w>/db/r00000.sqlite holds row (1, 0) that no transaction wrote",
            id="swapped_rows",
        ),
        pytest.param(
            lambda workdir: os.unlink(workdir / "db" / "r00000.sqlite"),
            "wal",
            "scenario_error",
            "<w>/db/r00000.sqlite read failed: unable to open database file",
            id="deleted",
        ),
    ],
)
def test_sqlite_verify_reads_a_swapped_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], None],
    journal: str,
    kind: str,
    message: str,
) -> None:
    """Verify opens each database anew and read-only, so it reads the file that
    now sits at the path, and opens none where the file is gone."""
    _before_sqlite_verify(monkeypatch, change)
    params = {**_SQLITE, "journal": journal}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": kind,
            "message": message.replace("<w>", workdir),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("commit_fails", [False, True])
def test_sqlite_identity_is_a_work_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commit_fails: bool
) -> None:
    """A shared database whose identity row names another path fails the run after
    `fcntl_exclusion` is recorded, with no violation of it, and keeps the commit
    faults in the message."""
    real_commit = swarm_sqlite._commit

    def commit(
        conn: Any, writer: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> None:
        if commit_fails and (writer, i) == (1, 1):
            raise sqlite3.OperationalError("disk I/O error")
        real_commit(conn, writer, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    rename = _sql("UPDATE identity SET path = '/elsewhere.sqlite'")
    _before_sqlite_verify(
        monkeypatch, lambda workdir: rename(workdir / "db/shared.sqlite")
    )
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, {**_SQLITE, **_FILE}, 2, monkeypatch
    )
    db = f"{tmp_path}/prism-{record['run_id']}/db/shared.sqlite"
    tail = (
        "; rank 1 also failed, scenario_error: commit faults: 1, first rank 1 txn 1: "
        f"commit to {db} raised disk I/O error"
    )
    assert (codes, _semantics(record), record["error"]) == (
        [4, 4],
        [("fcntl_exclusion", True, 19 if commit_fails else 20, 0)],
        {
            "kind": "verify_mismatch",
            "message": f"{db} holds the identity row of /elsewhere.sqlite"
            + (tail if commit_fails else ""),
            "rank": 0,
            "capability": None,
        },
    )


def test_sqlite_shared_two_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {**_SQLITE, "share": "file", "journal": "delete"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    assert codes == [0, 0], record["error"]
    assert _semantics(record) == [("fcntl_exclusion", True, 20, 0)]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("how", "error"),
    [
        pytest.param("ok", None, id="complete"),
        pytest.param("send", "[Errno 105] planted first END send failure", id="send"),
        pytest.param(
            "read", "[Errno 5] planted second END report read failure", id="read"
        ),
    ],
)
@pytest.mark.parametrize(
    ("sessions", "readers", "share", "ops"),
    [
        pytest.param(2, 0, "private", 4, id="two-sessions"),
        pytest.param(1, 1, "host", 2, id="one-reader"),
    ],
)
def test_sqlite_raw_needs_every_worker_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    error: str | None,
    sessions: int,
    readers: int,
    share: str,
    ops: int,
) -> None:
    """The raw file needs every session and reader report.
    This test forks SQLite workers that use a real database."""
    plant_end(monkeypatch, "txn", how)
    params = {
        **_SQLITE,
        "share": share,
        "sessions_per_rank": sessions,
        "readers_per_rank": readers,
        "txns_per_rank": 2,
        "synchronous": "normal",
    }
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 1, monkeypatch)
    files = list((tmp_path / "out").glob("*-swarm/r0-txn.json"))
    if error is None:
        assert (codes, record["error"], record["phases"][0]["ops"]) == (
            [0],
            None,
            ops,
        )
        [raw] = files
        doc = json.loads(raw.read_text())
        if readers:
            # Scheduling changes the number of reads and their latencies.
            del doc["reads"], doc["read_ns"], doc["read_max_ns"]
            assert doc == {"retries": 0, "readers": 1, "reader_busy_retries": 0}
        else:
            assert doc == {"retries": 0}
    else:
        assert (codes, record["error"]["message"], files) == ([4], error, [])


@pytest.mark.parametrize(
    ("journal", "hold"),
    [
        # A writer holds the write lock, so the first BEGIN IMMEDIATE is locked.
        pytest.param("wal", ["BEGIN IMMEDIATE"], id="begin"),
        # A reader holds a read transaction, so BEGIN IMMEDIATE succeeds but COMMIT
        # is locked with the transaction still open, and the retry's BEGIN fails
        # unless the error rolled back first.
        pytest.param("delete", ["BEGIN", "SELECT count(*) FROM rows"], id="commit"),
    ],
)
def test_sqlite_locked_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, hold: list[str]
) -> None:
    # Another connection runs `hold` and keeps its lock past a 1 ms busy timeout
    # until the first commit's first wait on `database is locked`, which closes it
    # and moves the shared clock 100 ms, so that commit must retry, not fail, and
    # waits at least 100 ms whenever it starts.
    real, stalled = (
        swarm_sqlite.SqliteScenario.run_phase,
        coord.StallWatch.stalled,
    )
    clock = SharedClock()
    holders: list[sqlite3.Connection] = []

    def run_phase(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        path = args[1].workdir / "db" / "r00000.sqlite"
        holder = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        for statement in hold:
            holder.execute(statement).fetchall()
        holders.append(holder)
        real(self, *args)

    def first_wait(self: coord.StallWatch) -> bool:
        if holders:
            holders.pop().close()
            clock.advance(10**8)
        return stalled(self)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "run_phase", run_phase)
    monkeypatch.setattr(coord.StallWatch, "stalled", first_wait)
    params = {**_SQLITE, "journal": journal, "busy_timeout_ms": 1}
    codes, record = run_ranks(
        "swarm.sqlite",
        tmp_path,
        params,
        1,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    assert (codes, record["phases"][0]["ops"]) == ([0], 10), record["error"]
    assert record["phases"][0]["latency"]["max_ns"] >= 50_000_000
    [raw] = (tmp_path / "out").glob("*-swarm/r0-txn.json")
    assert json.loads(raw.read_text())["retries"] >= 1


class _PacedConnection:
    """A SQLite connection whose every `BEGIN IMMEDIATE` steps `clock` 1 s, as a
    busy timeout of 1 s would, and raises after 1000, so a commit that retries
    without end fails the test instead of hanging it."""

    def __init__(self, conn: sqlite3.Connection, clock: SteppedClock) -> None:
        self._conn, self._clock, self._begins = conn, clock, 0

    @property
    def in_transaction(self) -> bool:
        return self._conn.in_transaction

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        if sql == "BEGIN IMMEDIATE":
            self._begins += 1
            if self._begins > 1000:
                raise RuntimeError("the op retries forever")
            self._clock.step(10**9)
        return self._conn.execute(sql, *args)

    def close(self) -> None:
        self._conn.close()


@pytest.mark.parametrize(
    ("journal", "share", "db"),
    [
        ("wal", "private", "r00000.sqlite"),
        ("delete", "private", "r00000.sqlite"),
        ("delete", "file", "shared.sqlite"),
    ],
)
def test_sqlite_held_lock_ends_the_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, share: str, db: str
) -> None:
    # Another connection holds an exclusive lock for the whole phase, so every
    # commit try says `database is locked`. Each try moves the clock 1 s. The
    # database file does not change, so the rank reads it 90 s after its first
    # locked try and again 90 s later, finds it the same, and gives up after 180
    # retries: the op is no op, the rank stops, and verify reads once the lock is
    # gone and fails the run naming the database and the wait.
    clock = SteppedClock()
    real_connect = swarm_sqlite._connect
    real_run = swarm_sqlite.SqliteScenario.run_phase

    def connect(path: Path, params: Any) -> Any:
        return _PacedConnection(real_connect(path, params), clock)

    def run_phase(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        path = args[1].workdir / "db" / db
        with closing(sqlite3.connect(path, isolation_level=None)) as holder:
            holder.execute("BEGIN EXCLUSIVE")
            real_run(self, *args)

    monkeypatch.setattr(swarm_sqlite, "_connect", connect)
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "run_phase", run_phase)
    params = {
        **_SQLITE,
        "journal": journal,
        "share": share,
        "busy_timeout_ms": 1,
        "duration_s": None,
    }
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, clock=clock
    )
    [phase] = record["phases"]
    assert (codes, record["error"], phase["ops"], phase["errno_counts"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"lock waits given up: 1, first rank 0 txn 0 on {db}, "
            "which stayed locked for 180 s and did not change in 90 s, after 180 "
            "retries",
            "rank": 0,
            "capability": None,
        },
        0,
        {},
    )
    [raw] = (tmp_path / "out").glob("*-swarm/r0-txn.json")
    assert json.loads(raw.read_text()) == {"retries": 180}


@pytest.mark.parametrize(
    ("journal", "written"),
    [("wal", "r00000.sqlite-wal"), ("delete", "r00000.sqlite")],
)
def test_sqlite_wait_ends_when_every_stat_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, journal: str, written: str
) -> None:
    # Another connection holds the lock for the whole phase and every stat of the
    # file a commit writes fails with EACCES, so no reading ever compares equal.
    # The first reading comes 90 s into the wait and each try after it stats
    # again, 1 s apart, so once every stat has failed for 90 s the wait ends and
    # the run fails naming the file, the count, the time, and the errno.
    clock = SteppedClock()
    real_connect = swarm_sqlite._connect
    real_run = swarm_sqlite.SqliteScenario.run_phase
    real_stat = os.stat

    def connect(path: Path, params: Any) -> Any:
        return _PacedConnection(real_connect(path, params), clock)

    def run_phase(self: swarm_sqlite.SqliteScenario, *args: Any) -> None:
        path = args[1].workdir / "db" / "r00000.sqlite"
        with closing(sqlite3.connect(path, isolation_level=None)) as holder:
            holder.execute("BEGIN EXCLUSIVE")
            real_run(self, *args)

    def stat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if os.path.basename(os.fspath(path)) == written:
            raise PermissionError(errno.EACCES, "planted", os.fspath(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(swarm_sqlite, "_connect", connect)
    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "run_phase", run_phase)
    monkeypatch.setattr(os, "stat", stat)
    params = {**_SQLITE, "journal": journal, "busy_timeout_ms": 1, "duration_s": None}
    codes, record = run_ranks(
        "swarm.sqlite", tmp_path, params, 1, monkeypatch, clock=clock
    )
    assert (codes, record["error"], record["phases"][0]["ops"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": "lock waits given up: 1, first rank 0 txn 0 on r00000.sqlite, "
            f"which stayed locked for 180 s and met 91 failed stats of {written} in "
            "a row over 90.1 s, the last with EACCES, after 180 retries",
            "rank": 0,
            "capability": None,
        },
        0,
    )


def test_sqlite_error_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A trigger fails rank 0's insert at op 3 after the update, and SQLite leaves the
    # transaction open. Unless the error rolls back, rank 0 keeps the write lock on
    # the shared database, rank 1 retries forever, and the run hangs and then blames
    # rank 1. Both ranks start the phase once the trigger exists, so rank 1 still has
    # transactions left when rank 0 fails.
    real = swarm_sqlite.SqliteScenario.run_phase
    planted = threading.Barrier(2, timeout=HANG_S)

    def run_phase(
        self: swarm_sqlite.SqliteScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if ctx.rank.rank == 0:
            path = ctx.workdir / "db" / "shared.sqlite"
            with closing(sqlite3.connect(path, isolation_level=None)) as conn:
                conn.execute(
                    "CREATE TRIGGER planted BEFORE INSERT ON rows"
                    " WHEN NEW.rank = 0 AND NEW.i = 3"
                    " BEGIN SELECT RAISE(ABORT, 'planted error'); END"
                )
        planted.wait()
        real(self, phase, ctx, *rest)

    monkeypatch.setattr(swarm_sqlite.SqliteScenario, "run_phase", run_phase)
    params = {**_SQLITE, "share": "file", "journal": "delete"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"rank 0 txn 3: commit to {tmp_path}/prism-{record['run_id']}"
            "/db/shared.sqlite raised planted error",
            "rank": 0,
            "capability": None,
        },
    )


def _row(rank: int, i: int) -> tuple[object, int, bytes]:
    return (rank, i, random.Random(f"0:{rank}:{i}").randbytes(16))


_WHOLE = [_row(0, 0), _row(0, 1), _row(1, 0)]


def _census(
    integrity: str,
    counter: int | None | Literal["unread"],
    rows: list[tuple[object, int, bytes]],
    unsure: frozenset[tuple[int, int]] = frozenset(),
    done: bool = True,
) -> SqliteCensus:
    """Return the census of `/w/shared.sqlite`, where rank 0 committed 2
    transactions and rank 1 one, with 16-byte bodies of seed 0, fed `integrity`,
    `counter` unless it is `unread`, and `rows`, and done when `done`."""
    census = SqliteCensus("/w/shared.sqlite", {0: 2, 1: 1}, 0, 16, unsure)
    census.integrity(integrity)
    if counter != "unread":
        census.counter(counter)
    for row in rows:
        census.row(*row)
    census.done = done
    return census


@pytest.mark.parametrize(
    ("integrity", "counter", "rows", "violations", "example"),
    [
        pytest.param("ok", 3, _WHOLE, 0, None, id="whole"),
        # A failed integrity check is wrong data, as a malformed image is, so it
        # is no violation of the lock's exclusion.
        pytest.param("row 3 missing from index", 3, _WHOLE, 0, None, id="integrity"),
        pytest.param(
            "ok", 1, _WHOLE, 2, "/w/shared.sqlite holds counter 1, not 3", id="counter"
        ),
        pytest.param(
            "ok", None, _WHOLE, 1, "/w/shared.sqlite holds no counter", id="no_counter"
        ),
        pytest.param(
            "ok",
            3,
            [_row(0, 0), _row(0, 0), _row(1, 0)],
            2,
            "/w/shared.sqlite holds row (0, 0) twice",
            id="doubled_for_lost",
        ),
        pytest.param(
            "ok",
            3,
            [_row(0, 0), (0, 1, bytes(16)), _row(1, 0)],
            1,
            "/w/shared.sqlite holds row (0, 1) with a wrong body",
            id="wrong_body",
        ),
        pytest.param(
            "ok",
            3,
            [_row(0, 0), (0, 1, bytes(16)), _row(0, 1), _row(1, 0)],
            1,
            "/w/shared.sqlite holds row (0, 1) with a wrong body",
            id="wrong_body_then_whole",
        ),
        pytest.param(
            "ok",
            3,
            [*_WHOLE, _row(1, 1)],
            1,
            "/w/shared.sqlite holds row (1, 1) that no transaction wrote",
            id="unwritten",
        ),
        pytest.param(
            "ok",
            3,
            [("0", 0, _row(0, 0)[2]), _row(0, 1), _row(1, 0)],
            2,
            "/w/shared.sqlite holds row ('0', 0) that no transaction wrote",
            id="text_rank",
        ),
    ],
)
def test_check_sqlite_shared(
    integrity: str,
    counter: int | None,
    rows: list[tuple[object, int, bytes]],
    violations: int,
    example: str | None,
) -> None:
    tally = _census(integrity, counter, rows).tally()
    assert tally == Tally("fcntl_exclusion", 3, violations, example)


@pytest.mark.parametrize(
    ("counter", "rows", "violations", "example"),
    [
        pytest.param(3, _WHOLE, 0, None, id="landed"),
        pytest.param(2, _WHOLE[:2], 0, None, id="not_landed"),
        pytest.param(
            2, _WHOLE, 1, "/w/shared.sqlite holds counter 2, not 3", id="lost_hidden"
        ),
        pytest.param(
            3, _WHOLE[:2], 1, "/w/shared.sqlite holds counter 3, not 2", id="torn"
        ),
        pytest.param(
            2,
            _WHOLE[1:],
            2,
            "/w/shared.sqlite holds counter 2, not 3",
            id="sure_lost_whole",
        ),
    ],
)
def test_check_sqlite_shared_unsure(
    counter: int,
    rows: list[tuple[object, int, bytes]],
    violations: int,
    example: str | None,
) -> None:
    # The commit of rank 1's transaction 0 failed, so it may or may not have
    # landed. Its row says whether it did, and its increment must agree, so a
    # landed unsure transaction never covers a lost sure increment.
    tally = _census("ok", counter, rows, frozenset({(1, 0)})).tally()
    assert tally == Tally("fcntl_exclusion", 2, violations, example)


@pytest.mark.parametrize(
    ("integrity", "counter", "rows", "tally"),
    [
        pytest.param("ok", 3, _WHOLE[:1], None, id="healthy"),
        pytest.param("ok", "unread", [], None, id="integrity_only"),
        pytest.param("ok", 9, _WHOLE[1:], None, id="counter_unjudged"),
        pytest.param("page 4 never used", "unread", [], None, id="integrity"),
        pytest.param(
            "ok",
            None,
            [],
            Tally("fcntl_exclusion", 2, 1, "/w/shared.sqlite holds no counter"),
            id="no_counter",
        ),
        pytest.param(
            "ok",
            7,
            [_row(0, 0), (0, 1, bytes(16)), _row(0, 0)],
            Tally(
                "fcntl_exclusion",
                5,
                2,
                "/w/shared.sqlite holds row (0, 1) with a wrong body",
            ),
            id="rows",
        ),
    ],
)
def test_cut_short_census_judges_only_what_it_read(
    integrity: str,
    counter: int | None | Literal["unread"],
    rows: list[tuple[object, int, bytes]],
    tally: Tally | None,
) -> None:
    """A census that a failed read cut short counts the values it read as
    checked and each fault among them as one violation: a missing counter, a
    wrong body, a doubled row, but not a damaged integrity text, which is wrong
    data and no violation. It names no missing
    row and no counter mismatch, which only the rows it never read could
    settle, and judges nothing without a fault."""
    census = _census(integrity, counter, rows, done=False)
    assert census.tally() == tally


def test_assign_attempts() -> None:
    # Publishers 0 and 1 on node 0, evaluators 8 and 16 on nodes 1 and 2.
    assert assign_attempts([0, 1], 2, [8, 16], 8, "cross_node") == {
        8: [(0, 0), (1, 0)],
        16: [(0, 1), (1, 1)],
    }
    # The deal runs on across publishers, so one attempt each still spreads.
    assert assign_attempts([0, 1, 2], 1, [3, 4], 8, "same_node") == {
        3: [(0, 0), (2, 0)],
        4: [(1, 0)],
    }


_PUBLISH_PHASES = [("publish", CachePolicy.AS_IS, 3), ("evaluate", CachePolicy.COLD, 3)]


@pytest.mark.parametrize(
    ("extra", "phases"),
    [
        pytest.param({}, _PUBLISH_PHASES, id="defaults"),
        pytest.param(
            {"browses": 2, "reap": True},
            [
                *_PUBLISH_PHASES,
                ("browse", CachePolicy.COLD, 2),
                ("reap", CachePolicy.AS_IS, 3),
            ],
            id="browse_reap",
        ),
    ],
)
def test_publish_phases(
    extra: dict[str, Any], phases: list[tuple[str, CachePolicy, int]]
) -> None:
    params = swarm_publish.PublishParams.model_validate({"attempts": 3, **extra})
    assert [
        (p.name, p.cache, p.iterations)
        for p in swarm_publish.PublishScenario().phases(params)
    ] == phases


class _Sent(LocalComm):
    """A world of one rank that stands for one rank of a larger world in the steps of
    `swarm.publish`, and keeps what its rank sent to the last gather and to each
    broadcast. Each step broadcasts its agreed failure, then its value, so it
    answers its second broadcast, the value of setup's step, rank 0's receipt, with
    `receipt`, and its fourth, the published counts that the step of a stonewalled
    `publish` agrees on, with `counts`, each when one is given."""

    def __init__(
        self, receipt: str | None = None, counts: list[int] | None = None
    ) -> None:
        self.answers = {2: receipt, 4: counts}
        self.broadcasts: list[Any] = []

    def gather(self, obj: Any, keep_late: bool = False) -> list[Any]:
        self.sent = obj
        return [obj]

    def broadcast(self, obj: Any) -> Any:
        self.broadcasts.append(obj)
        answer = self.answers.get(len(self.broadcasts))
        return obj if answer is None else answer


def _await_publish(
    scenario: swarm_publish.PublishScenario,
    ctx: RunContext,
    params: swarm_publish.PublishParams,
) -> tuple[list[tuple[int, int, bool]], int]:
    """Run the phase `publish` of the evaluator that `ctx` names and its deferred
    calls, as `run_job` does, then its verify, and return the publisher, attempt,
    and `seen` of each observation of phase `publish` that its verify doc holds and
    the clock at the phase end."""
    publish = scenario.phases(params)[0]
    rank = ctx.rank.rank
    rec = Recorder(ctx.clock, rank=rank, name="publish", kind=publish.kind, t0_ns=0)
    scenario.run_phase(publish, ctx, params, rec)
    end_ns = ctx.clock.now_ns()
    for call in ctx.deferred_calls:
        call()
    scenario.verify(ctx, params)
    looks = [o for o in scenario._observations if o.phase == "publish"]
    return [(o.publisher, o.n, o.seen) for o in looks], end_ns


@pytest.mark.parametrize(
    ("rank", "judged"),
    [
        pytest.param(3, [(4, 0), (4, 1)], id="node_0"),
        pytest.param(7, [(0, 0), (0, 1), (1, 0), (1, 1)], id="node_1"),
    ],
)
def test_publish_judges_cross_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    judged: list[tuple[int, int]],
) -> None:
    # Two nodes of 4 ranks on NFS: publishers 0 and 1 and evaluators 2 and 3 on
    # node 0, publisher 4 and evaluators 5 to 7 on node 1. No attempt appears, so
    # each judged one times out.
    nfs = TargetInfo(
        path_template=str(tmp_path),
        path=str(tmp_path),
        fs_type="nfs4",
        block_size=4096,
        direct_io_supported=True,
        mount_source="server:/export",
        mount_options={},
    )
    monkeypatch.setattr(coord, "target_info", lambda path: nfs)
    clock, comm = FakeClock(), _Sent(receipt="")

    def sleep(ns: int) -> None:
        clock.advance(ns)
        assert clock.now_ns() < 10**9, "the poll ran past timeout_s"

    ctx = _context(tmp_path, rank, 8, 4, comm, clock, sleep)
    scenario = swarm_publish.PublishScenario()
    params = swarm_publish.PublishParams(
        evaluators=5, attempts=2, poll_interval_ms=1, timeout_s=0.005, duration_s=None
    )
    scenario.setup(ctx, params)
    observed, _ = _await_publish(scenario, ctx, params)
    assert observed == [(p, n, False) for p, n in judged]


# Four 1024-byte files, each receipt line `d0000/f0000000k 1024 <128 hex>\n` of 150
# bytes, so one attempt moves 4096 + 600 bytes. Evaluators poll each 1 ms, since the
# ranks are threads here and a busy poll would hold the GIL from the publishers.
# Evaluate starts `as-is`: a `cold` start adds a cache drop and its residency
# checks, which these tests do not judge.
_PUBLISH = {
    "placement": "same_node",
    "num_files": 4,
    "total_bytes": 4096,
    "size_distribution": "fixed",
    "attempts": 2,
    "timeout_s": 5,
    "poll_interval_ms": 1,
    "cache": "as-is",
}


def _run_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    clock: Clock | None = None,
    sleep: Callable[[int], None] = precise_sleep,
    /,
    **params: Any,
) -> tuple[list[int], dict[str, Any]]:
    """Run `swarm.publish` on `clock` and `sleep`, or with each rank on its own
    `PacedClock` when `clock` is None, with its trees under `tmp_path/tmp`, and
    check that teardown left nothing there."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    timing: dict[str, Any] = (
        {"own_clock": PacedClock} if clock is None else {"clock": clock, "sleep": sleep}
    )
    got = run_ranks(
        "swarm.publish", tmp_path, {**_PUBLISH, **params}, world, monkeypatch, **timing
    )
    assert list((tmp_path / "tmp").iterdir()) == []
    return got


def publish_before_looks(monkeypatch: pytest.MonkeyPatch, publishers: int) -> None:
    """Hold each evaluator's `_await_receipts` until all `publishers` published
    their attempts, and under a stonewall also wrote their counts, so a window of
    the evaluator's own `PacedClock` never runs out while a starved publisher
    still works."""
    done = threading.Semaphore(0)
    publish, write_count = (
        swarm_publish.PublishScenario._publish,
        swarm_publish.PublishScenario._write_count,
    )
    await_receipts = swarm_publish.PublishScenario._await_receipts

    def published(self: Any, phase: PhaseSpec, *args: Any) -> None:
        publish(self, phase, *args)
        if phase.stonewall_ns is None:
            done.release()

    def counted(self: Any, *args: Any) -> None:
        write_count(self, *args)
        done.release()

    def held(self: Any, *args: Any) -> None:
        for _ in range(publishers):
            assert done.acquire(timeout=HANG_S), "a publisher never finished"
        await_receipts(self, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_publish", published)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_write_count", counted)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_await_receipts", held)


@pytest.mark.parametrize(
    ("first_errno", "counts", "summary"),
    [
        pytest.param(None, {}, "", id="healthy"),
        pytest.param("EIO", {"read EIO": 2}, "read EIO 2", id="eio"),
        pytest.param(
            "ENOSPC",
            {"read ENOSPC": 1, "read EIO": 1},
            "read EIO 1, read ENOSPC 1",
            id="enospc",
        ),
    ],
)
def test_publish_record_keeps_the_first_manifest_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_errno: str | None,
    counts: dict[str, int],
    summary: str,
) -> None:
    """Run two ranks through record writing. The evaluator reads five wrong bytes
    of a0 before a read error. That error leads the storage error in the record
    and the witnesses in the raw doc, ahead of the EIO that a1's first look meets.
    With no faults the job succeeds and writes no fault witnesses."""
    if first_errno is not None:
        real_read = os.read
        plans: dict[str, list[int | str]] = {"a0": [5, first_errno], "a1": ["EIO"]}

        def read(fd: int, size: int) -> bytes:
            if _on_rank(1):
                held = Path(os.readlink(f"/proc/self/fd/{fd}"))
                if held.name == "MANIFEST" and (steps := plans.get(held.parent.name)):
                    step = steps.pop(0)
                    if isinstance(step, int):
                        prefix = real_read(fd, step)
                        return bytes([prefix[0] ^ 1]) + prefix[1:]
                    code = getattr(errno, step)
                    raise OSError(code, os.strerror(code))
            return real_read(fd, size)

        monkeypatch.setattr(os, "read", read)
    publish_before_looks(monkeypatch, 1)
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, duration_s=None, num_files=1, total_bytes=32
    )
    run_id = record["run_id"]
    path = tmp_path / "out" / f"{run_id}-swarm" / "r1-publish.json"
    raw = json.loads(path.read_text())
    if first_errno is None:
        assert (codes, record["status"], record["error"], raw) == (
            [0, 0],
            "ok",
            None,
            {"estale": 0, "faults": {}},
        )
        return
    attempts = tmp_path / f"prism-{run_id}" / "attempts" / "p0"
    a0, a1 = (attempts / name / "MANIFEST" for name in ("a0", "a1"))
    first = f"evaluator r1 publish p0/a0: read of {a0} raised {first_errno}"
    witnesses = [(f"read {first_errno}", first)]
    if first_errno == "ENOSPC":
        witnesses.append(
            ("read EIO", f"evaluator r1 publish p0/a1: read of {a1} raised EIO")
        )
    assert (raw["faults"], list(raw["fault_first"].items())) == (counts, witnesses)
    assert (codes, record["status"], record["error"]) == (
        [4, 4],
        "failed",
        {
            "kind": "verify_mismatch",
            "message": (
                "close_to_open violated 1 of 6, first evaluator r1 publish p0/a0: "
                f"{a0} differs from the published receipt before read of {a0} raised "
                f"{first_errno}; publish faults: {summary}, first {first}; "
                "2 of 2 reads, 2 of 2 receipts checked"
            ),
            "rank": 1,
            "capability": None,
        },
    )


def test_publish_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codes, record = _run_publish(tmp_path, monkeypatch, 4, evaluators=2)
    assert codes == [0] * 4, record["error"]
    # Without reap no phase records hazards.
    assert [p["hazards"] for p in record["phases"]] == [None, None]
    # Publishers 0 and 1 make 2 attempts each, both evaluators judge all 4 in
    # publish and reread all 4 in verify, and evaluate splits the 4 between them.
    # Every rank ends long before
    # the default 300 s stonewall, and the evaluators in publish and the publishers
    # in evaluate had no work, so only the other two ranks count.
    assert [
        (*row, [r["ops"] for r in p["per_rank"]], p["exhausted_ranks"])
        for row, p in zip(_rows(record), record["phases"], strict=True)
    ] == [
        ("publish", 4, 4 * 4696, [2, 2, 0, 0], 2),
        ("evaluate", 4, 4 * 4696, [0, 0, 2, 2], 2),
    ]
    # Every attempt is the same 4096-byte tree and 600-byte receipt.
    assert (record["data_pattern"], record["scenario_version"]) == (
        "seeded:0; distinct<=4696",
        13,
    )
    assert _semantics(record) == [
        ("close_to_open", True, 20, 0),
        ("visible_within_timeout", False, 8, 0),
    ]


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param(
            {},
            {0: {"p0": 16, "attempts": 1, "published": 1}, 1: {"p1": 16}},
            id="nested",
        ),
        pytest.param(
            {"layout": "wide", "key_dirs": 2, "history_attempts": 1},
            {
                0: {
                    "p0": 17,
                    "attempts/d0": 1,
                    "attempts/d1": 1,
                    "attempts": 1,
                    "published": 1,
                },
                1: {"p1": 17},
            },
            id="wide",
        ),
        pytest.param(
            {"layout": "wide", "key_dirs": 2, "payload": "blob", "num_files": 1},
            {
                0: {
                    "p0": 10,
                    "attempts/d0": 1,
                    "attempts/d1": 1,
                    "attempts": 1,
                    "published": 1,
                },
                1: {"p1": 10},
            },
            id="wide-blob",
        ),
    ],
)
def test_publish_teardown_has_each_publisher_remove_its_own_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
    expected: dict[int, dict[str, int]],
) -> None:
    """Each publisher removes its own entries, and rank 0 removes only what is
    left. Rank 1 holds its first removal for up to 0.5 s until rank 0 removes a
    path it does not own. The counts catch rank 0 cleaning up before rank 1 finishes."""
    active = threading.local()
    rank0_removed_shared = threading.Event()
    removed: dict[int, dict[str, int]] = {}
    real_teardown = swarm_publish.PublishScenario.teardown

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        active.workdir = Path(os.path.realpath(tmp_path / f"prism-{ctx.run_id}"))
        active.waited = False
        try:
            real_teardown(self, ctx, params)
        finally:
            del active.workdir

    def spy(remove: Callable[..., None]) -> Callable[..., None]:
        def remove_path(
            path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            *,
            dir_fd: int | None = None,
        ) -> None:
            workdir: Path | None = getattr(active, "workdir", None)
            if workdir is None:
                remove(path, dir_fd=dir_fd)
                return
            target = Path(os.fsdecode(path))
            if dir_fd is not None and not target.is_absolute():
                target = Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / target
            target = Path(os.path.realpath(target))
            if not target.is_relative_to(workdir):
                remove(path, dir_fd=dir_fd)
                return
            relative = target.relative_to(workdir).as_posix()
            owner = re.fullmatch(
                r"attempts/(?:d\d+/)?(p\d+)(?:-[^/]*)?(?:/.*)?"
                r"|published/(p\d+)(?:\.tmp)?",
                relative,
            )
            label = (owner[1] or owner[2]) if owner else relative
            rank = thread_rank()
            if rank == 1 and not active.waited:
                active.waited = True
                rank0_removed_shared.wait(timeout=0.5)
            remove(path, dir_fd=dir_fd)
            counts = removed.setdefault(rank, {})
            counts[label] = counts.get(label, 0) + 1
            if rank == 0 and label != "p0":
                rank0_removed_shared.set()

        return remove_path

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    for name in ("unlink", "remove", "rmdir"):
        monkeypatch.setattr(os, name, spy(getattr(os, name)))

    codes, record = _run_publish(tmp_path, monkeypatch, 3, **params)
    assert (codes, record["status"], record["teardown"]) == ([0, 0, 0], "ok", "done")
    assert removed == expected


def test_publish_teardown_meets_every_rank_after_a_failed_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unlink of rank 1's count file fails once. Every rank still meets the
    barrier, rank 0 removes what rank 1 left, and the record's error names rank 1."""
    workdir: Path | None = None
    fail_path: str | None = None
    remaining: list[Path] | None = None
    real_teardown = swarm_publish.PublishScenario.teardown
    real_unlink = os.unlink

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        nonlocal workdir, fail_path, remaining
        rank = thread_rank()
        if rank == 1:
            workdir = ctx.workdir
            fail_path = f"{workdir}/published/p1"
        real_teardown(self, ctx, params)
        if rank == 0:
            remaining = list(ctx.workdir.iterdir())

    def fail_once(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal fail_path
        if path == fail_path and thread_rank() == 1:
            fail_path = None
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    monkeypatch.setattr(os, "unlink", fail_once)

    codes, record = _run_publish(tmp_path, monkeypatch, 3)
    assert (codes, record["status"], record["teardown"]) == (
        [4, 4, 4],
        "failed",
        "failed",
    )
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: '{workdir}/published/p1'",
        "rank": 1,
        "capability": None,
    }
    assert remaining == []


def test_publish_teardown_removes_nothing_more_after_rank0_fails_a_removal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unlink of rank 0's count file fails once. Every rank exits 4, the
    record's `status` and `teardown` are `failed`, and its error names rank 0.
    Rank 0 removes nothing more, so `attempts`, `published`, and its count file
    are still there when its teardown ends."""
    fail_path: str | None = None
    remaining: list[str] | None = None
    real_teardown = swarm_publish.PublishScenario.teardown
    real_unlink = os.unlink

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        nonlocal fail_path, remaining
        rank = ctx.rank.rank
        if rank == 0:
            fail_path = str(ctx.workdir / "published/p0")
        try:
            real_teardown(self, ctx, params)
        finally:
            if rank == 0:
                remaining = sorted(
                    path.relative_to(ctx.workdir).as_posix()
                    for path in ctx.workdir.rglob("*")
                )

    def fail_once(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal fail_path
        if path == fail_path and thread_rank() == 0:
            fail_path = None
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    monkeypatch.setattr(os, "unlink", fail_once)

    codes, record = _run_publish(tmp_path, monkeypatch, 3)
    path = tmp_path / f"prism-{record['run_id']}" / "published/p0"
    assert (
        codes,
        record["status"],
        record["teardown"],
        record["error"],
        remaining,
    ) == (
        [4, 4, 4],
        "failed",
        "failed",
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{path}'",
            "rank": 0,
            "capability": None,
        },
        ["attempts", "published", "published/p0"],
    )


def test_publish_teardown_removes_nothing_more_after_a_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 is lost at the start of its teardown, before it removes anything.
    Ranks 0 and 2 exit 4, and the record's error names the loss of rank 1. Rank 0
    removes nothing more, so `attempts`, `published`, and rank 1's entries are
    still there when rank 0's teardown ends."""
    remaining: list[str] | None = None
    real_teardown = swarm_publish.PublishScenario.teardown

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        nonlocal remaining
        rank = ctx.rank.rank
        if rank == 1:
            drop_rank(ctx.comm)
        real_teardown(self, ctx, params)
        if rank == 0:
            remaining = sorted(
                path.relative_to(ctx.workdir).as_posix()
                for path in ctx.workdir.rglob("*")
            )

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    local = tmp_path / "tmp"
    local.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(local))

    params = {**_PUBLISH, "attempts": 1, "num_files": 1}
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, 3, monkeypatch, own_clock=PacedClock
    )
    assert (codes, record["error"], remaining) == (
        [4, 4],
        {
            "kind": "rank_lost",
            "message": "lost rank 1",
            "rank": 1,
            "capability": None,
        },
        [
            "attempts",
            "attempts/p1",
            "attempts/p1/a0",
            "attempts/p1/a0/MANIFEST",
            "attempts/p1/a0/d0000",
            "attempts/p1/a0/d0000/f00000000",
            "published",
            "published/p1",
        ],
    )


def test_publish_teardown_meets_every_rank_after_a_failed_source_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's manifest unlink fails after its source tree is gone. Every rank
    still meets the barrier, so rank 0 empties the workdir and the record names
    rank 1. Rank 1's manifest stays in the local directory."""
    local = tmp_path / "tmp"
    local.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(local))
    fail_path: str | None = None
    remaining: list[Path] | None = None
    real_teardown = swarm_publish.PublishScenario.teardown
    real_unlink = os.unlink

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        nonlocal fail_path, remaining
        rank = thread_rank()
        if rank == 1:
            fail_path = str(local / f"prism-{ctx.run_id}" / "src-r1.manifest.json")
        real_teardown(self, ctx, params)
        if rank == 0:
            remaining = list(ctx.workdir.iterdir())

    def fail_once(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal fail_path
        if path == fail_path and thread_rank() == 1:
            fail_path = None
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    monkeypatch.setattr(os, "unlink", fail_once)

    codes, record = run_ranks(
        "swarm.publish", tmp_path, _PUBLISH, 3, monkeypatch, own_clock=PacedClock
    )
    assert (codes, record["status"], record["teardown"]) == (
        [4, 4, 4],
        "failed",
        "failed",
    )
    source_dir = local / f"prism-{record['run_id']}"
    path = source_dir / "src-r1.manifest.json"
    assert record["error"] == {
        "kind": "scenario_error",
        "message": f"[Errno 5] Input/output error: '{path}'",
        "rank": 1,
        "capability": None,
    }
    assert remaining == []
    assert list(local.iterdir()) == [source_dir]
    assert list(source_dir.iterdir()) == [path]


@pytest.mark.parametrize(
    ("params", "nodes"),
    [
        pytest.param({"history_attempts": 2}, 1, id="history"),
        pytest.param({"payload": "blob", "num_files": 1}, 1, id="blob"),
        pytest.param({"reap": True}, 1, id="reap"),
        pytest.param({"placement": "cross_node"}, 2, id="cross-node"),
        pytest.param(
            {"layout": "wide", "key_dirs": 2, "history_attempts": 1},
            1,
            id="wide-history",
        ),
        pytest.param({"duration_s": None}, 1, id="no-counts"),
    ],
)
def test_publish_teardown_leaves_no_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
    nodes: int,
) -> None:
    """Rank 0's teardown leaves an empty workdir before the runner can hide
    leftovers by removing it. The run also leaves no local source or manifest."""
    remaining: list[Path] | None = None
    real_teardown = swarm_publish.PublishScenario.teardown

    def teardown(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        nonlocal remaining
        real_teardown(self, ctx, params)
        if thread_rank() == 0:
            remaining = list(ctx.workdir.rglob("*"))

    monkeypatch.setattr(swarm_publish.PublishScenario, "teardown", teardown)
    if nodes == 2:
        (tmp_path / "tmp").mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
        codes, record = run_ranks(
            "swarm.publish",
            tmp_path,
            {**_PUBLISH, **params},
            4,
            monkeypatch,
            nodes=2,
            probe=_nfs,
        )
        assert codes == [0, 0, 0, 0], record["error"]
    else:
        codes, record = _run_publish(tmp_path, monkeypatch, 3, **params)
        assert codes == [0, 0, 0], record["error"]
    assert (record["status"], record["teardown"]) == ("ok", "done")
    assert remaining == []
    assert list((tmp_path / "tmp").iterdir()) == []


def _publish_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock: FakeClock
) -> tuple[swarm_publish.PublishScenario, RunContext, swarm_publish.PublishParams]:
    """Set up publisher 0 and evaluator 1 of a tree of two 1024-byte files with
    `duration_s` null, the evaluator on `clock`, run the publisher's 2 attempts of
    phase `publish`, and return the evaluator, its context, and the params."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = swarm_publish.PublishParams.model_validate(
        {
            **_PUBLISH,
            "num_files": 2,
            "total_bytes": 2048,
            "duration_s": None,
        }
    )
    publisher, evaluator = (
        swarm_publish.PublishScenario(),
        swarm_publish.PublishScenario(),
    )
    sent = _Sent()
    pctx = _context(tmp_path, 0, 2, 2, sent)
    publisher.setup(pctx, params)
    ectx = _context(tmp_path, 1, 2, 2, _Sent(sent.broadcasts[1]), clock)
    evaluator.setup(ectx, params)
    publish = publisher.phases(params)[0]
    rec = Recorder(FakeClock(), rank=0, name="publish", kind=publish.kind, t0_ns=0)
    publisher.run_phase(publish, pctx, params, rec)
    return evaluator, ectx, params


def _verified(
    scenario: swarm_publish.PublishScenario,
    ctx: RunContext,
    params: swarm_publish.PublishParams,
) -> str | None:
    """Run the verify of the one rank that `ctx` names, and its judge over the doc
    as the hub delivers it, and return the words of the error that
    `verdict.outcome` decides from that rank's store and the judge's tallies, or
    None."""
    doc = json.loads(json.dumps(scenario.verify(ctx, params)))
    swarm_publish.PublishScenario.judge(ctx, params, [doc])
    held: Held = {}
    merge(held, ctx.rank.rank, ctx.store.doc())
    failure = outcome({}, held, ctx.store.tallied(), ctx.promises)
    return None if failure is None else failure.message


def _slow_blake2b(monkeypatch: pytest.MonkeyPatch, clock: FakeClock) -> None:
    """Make each blake2b of `swarm_publish` advance `clock` by 1 s."""
    real = hashlib.blake2b

    def slow_blake2b() -> Any:
        clock.advance(10**9)
        return real()

    monkeypatch.setattr(swarm_publish, "blake2b", slow_blake2b)


@pytest.mark.parametrize(
    ("before_look", "before_read", "hashed", "error"),
    [
        pytest.param(lambda a1: None, lambda a1: None, 8, None, id="whole"),
        pytest.param(
            lambda a1: None,
            lambda a1: _flip_first_byte(f"{a1}/d0000/f00000001"),
            8,
            "2 of 4, first evaluator r1 publish p0/a1: "
            "{a1}/d0000/f00000001 differs from its blake2b",
            id="changed",
        ),
        pytest.param(
            lambda a1: None,
            lambda a1: os.unlink(f"{a1}/MANIFEST"),
            4,
            "2 of 4, first evaluator r1 publish p0/a1: "
            "open of {a1}/MANIFEST raised ENOENT after publish read it",
            id="vanished",
        ),
        # The receipt keeps its first 150-byte line, and both attempts copy one
        # seeded tree, so a0's receipt restores a1's before verify reads it.
        pytest.param(
            lambda a1: os.truncate(f"{a1}/MANIFEST", 150),
            lambda a1: shutil.copyfile(f"{a1}/../a0/MANIFEST", f"{a1}/MANIFEST"),
            6,
            "1 of 4, first evaluator r1 publish p0/a1: "
            "{a1}/MANIFEST differs from the published receipt",
            id="cut_receipt",
        ),
    ],
)
def test_publish_reads_seen_attempts_after_the_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before_look: Callable[[str], None],
    before_read: Callable[[str], None],
    hashed: int,
    error: str | None,
) -> None:
    """The evaluator's looks in `publish` find both receipts. Each blake2b advances
    its clock by 1 s, and none runs in the phase window. `before_look` changes
    attempt a1 before the phase and `before_read` before the deferred check, which
    reads every file of each attempt whose look found the published receipt.
    Verify reads every file of both attempts once more."""
    clock = FakeClock()
    evaluator, ectx, params = _publish_pair(tmp_path, monkeypatch, clock)
    _slow_blake2b(monkeypatch, clock)
    a1 = f"{ectx.workdir}/attempts/p0/a1"
    before_look(a1)
    publish = evaluator.phases(params)[0]
    rec = Recorder(clock, rank=1, name="publish", kind=publish.kind, t0_ns=0)
    evaluator.run_phase(publish, ectx, params, rec)
    end_ns = clock.now_ns()
    before_read(a1)
    for call in ectx.deferred_calls:
        call()
    got = _verified(evaluator, ectx, params)
    assert (end_ns, clock.now_ns() // 10**9, got) == (
        0,
        hashed,
        None if error is None else "close_to_open violated " + error.format(a1=a1),
    )


@pytest.mark.parametrize(
    ("before_read", "after_read", "moved", "hashed", "error"),
    [
        pytest.param(lambda a1: None, lambda a1: None, 2 * 2348, 4, None, id="whole"),
        pytest.param(
            lambda a1: _flip_first_byte(f"{a1}/d0000/f00000001"),
            lambda a1: None,
            2 * 2348,
            4,
            "2 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000001 differs from its blake2b",
            id="changed-before-read",
        ),
        pytest.param(
            lambda a1: None,
            lambda a1: _flip_first_byte(f"{a1}/d0000/f00000001"),
            2 * 2348,
            4,
            "1 of 6, first evaluator r1 verify p0/a1: "
            "{a1}/d0000/f00000001 differs from its blake2b",
            id="changed-after-read",
        ),
        pytest.param(
            lambda a1: None,
            lambda a1: os.unlink(f"{a1}/MANIFEST"),
            2 * 2348,
            2,
            "1 of 6, first evaluator r1 verify p0/a1: "
            "open of {a1}/MANIFEST raised ENOENT after the phases read it",
            id="vanished",
        ),
        # Both attempts copy one seeded tree, so a0's file restores a1's before
        # verify reads it.
        pytest.param(
            lambda a1: os.truncate(f"{a1}/d0000/f00000001", 512),
            lambda a1: shutil.copyfile(
                f"{a1}/../a0/d0000/f00000001", f"{a1}/d0000/f00000001"
            ),
            2 * 2348 - 512,
            4,
            "1 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000001 holds 512 of 1024 bytes",
            id="short_read",
        ),
    ],
)
def test_publish_evaluate_judges_its_bytes_without_hashing_in_the_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before_read: Callable[[str], None],
    after_read: Callable[[str], None],
    moved: int,
    hashed: int,
    error: str | None,
) -> None:
    # One publisher makes 2 attempts of two 1024-byte files and one evaluator reads
    # both. Each blake2b advances the evaluator's clock by 1 s. `before_read`
    # changes attempt a1 before its evaluate read, which judges the bytes it read,
    # and `after_read` after it, which only verify's reread of both attempts finds.
    clock = FakeClock()
    evaluator, ectx, params = _publish_pair(tmp_path, monkeypatch, clock)
    publish, evaluate = evaluator.phases(params)
    rec = Recorder(FakeClock(), rank=1, name="publish", kind=publish.kind, t0_ns=0)
    evaluator.run_phase(publish, ectx, params, rec)
    for call in ectx.deferred_calls:
        call()
    ectx.deferred_calls.clear()
    _slow_blake2b(monkeypatch, clock)
    a1 = f"{ectx.workdir}/attempts/p0/a1"
    before_read(a1)
    rec = Recorder(clock, rank=1, name="evaluate", kind=evaluate.kind, t0_ns=0)
    evaluator.run_phase(evaluate, ectx, params, rec)
    timed = rec.finish(clock.now_ns())
    after_read(a1)
    for call in ectx.deferred_calls:
        call()
    got = _verified(evaluator, ectx, params)
    # Each whole attempt read moves 2 * 1024 file bytes and a 2 * 150 byte receipt.
    assert (
        timed.t1_ns,
        timed.latencies_ns,
        timed.bytes,
        clock.now_ns() // 10**9,
        got,
    ) == (
        0,
        array("q", [0, 0]),
        moved,
        hashed,
        None if error is None else "close_to_open violated " + error.format(a1=a1),
    )
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.publish.md").read_text()
    for sentence in (
        (
            "One op reads one attempt's receipt and reads every file into one buffer. "
            "After the op, the evaluator compares each size with the receipt and each "
            "file's bytes with the tree's."
        ),
        (
            "Each evaluator builds the tree's bytes from `seed` and allocates the "
            "attempt buffer in setup, outside the timing. It keeps the tree's "
            "bytes and one attempt's bytes in memory, two copies of `total_bytes` "
            "(128 MiB at the defaults)."
        ),
        (
            "After `publish`, each evaluator reads every attempt whose receipt it saw "
            "intact in that phase, outside the timing, so such a run lasts longer "
            "than its phases."
        ),
        (
            "In `evaluate`, one op is one read of a whole attempt. Its latency includes "
            "reading every file and excludes comparing or hashing the file bytes."
        ),
        (
            "After each `evaluate` span, the evaluator compares the bytes the timed "
            "read returned with the tree's bytes."
        ),
        (
            "In an `evaluate` read, a file whose bytes before the error differ "
            "from the tree's is such a violation too, as "
            "`/mnt/shared/prism/prism-r/attempts/p0/a1/"
            "d0000/f00000000 differs from its blake2b before a failed read`."
        ),
        (
            "An `evaluate` read or the reread after `publish` that meets one on a file "
            "reads the attempt's other files."
        ),
        (
            "It leaves its attempt out of `close_to_open` unless the file's bytes "
            "before the error were already a violation, as above, or one of the "
            "other files was "
            "missing, of another size, or held other bytes, which stays a violation."
        ),
    ):
        assert sentence in page
    assert "a wrong byte that only the timed read returned goes unseen" not in page
    assert "digests from the untimed reread" not in page


@pytest.mark.parametrize(
    ("params", "plant", "chunk_size", "flip", "checked", "violations", "error"),
    [
        pytest.param({}, "none", None, None, 6, 0, None, id="tree-none"),
        pytest.param(
            {"total_bytes": 0}, "none", None, None, 6, 0, None, id="tree-empty"
        ),
        pytest.param(
            {},
            "timed_only",
            None,
            None,
            6,
            2,
            "close_to_open violated 2 of 6, first evaluator r1 evaluate p0/a0: "
            "{a0}/d0000/f00000000 differs from its blake2b",
            id="tree-timed-only",
        ),
        pytest.param(
            {},
            "kept",
            None,
            None,
            6,
            4,
            "publisher r0 verify p0/a0: {a0}/d0000/f00000000 differs from its "
            "blake2b; rank 1 also failed, verify_mismatch: close_to_open violated "
            "4 of 6, first evaluator r1 evaluate p0/a0: {a0}/d0000/f00000000 "
            "differs from its blake2b",
            id="tree-kept",
        ),
        pytest.param(
            {"payload": "blob", "num_files": 1},
            "none",
            None,
            None,
            8,
            0,
            None,
            id="blob-none",
        ),
        pytest.param(
            {"payload": "blob", "num_files": 1},
            "timed_only",
            None,
            None,
            8,
            2,
            "close_to_open violated 2 of 8, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000000 differs from its blake2b",
            id="blob-timed-only",
        ),
        pytest.param(
            {"payload": "blob", "num_files": 1},
            "kept",
            None,
            None,
            8,
            3,
            "publisher r0 verify p0/a1: {a1}/d0000/f00000000 differs from its "
            "blake2b; rank 1 also failed, verify_mismatch: close_to_open violated "
            "3 of 8, first evaluator r1 evaluate p0/a1: {a1}/d0000/f00000000 "
            "differs from its blake2b",
            id="blob-kept",
        ),
        pytest.param({}, "none", 256, None, 6, 0, None, id="tree-256-none"),
        pytest.param(
            {},
            "timed_only",
            256,
            ("d0000/f00000002", 1),
            6,
            1,
            "close_to_open violated 1 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000002 differs from its blake2b",
            id="tree-256-first-chunk",
        ),
        pytest.param(
            {},
            "timed_only",
            256,
            ("d0000/f00000002", 521),
            6,
            1,
            "close_to_open violated 1 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000002 differs from its blake2b",
            id="tree-256-third-chunk",
        ),
        pytest.param(
            {},
            "timed_only",
            256,
            ("d0000/f00000002", 1023),
            6,
            1,
            "close_to_open violated 1 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000002 differs from its blake2b",
            id="tree-256-last-byte",
        ),
        pytest.param(
            {"payload": "blob", "num_files": 1},
            "none",
            256,
            None,
            8,
            0,
            None,
            id="blob-256-none",
        ),
        pytest.param(
            {"payload": "blob", "num_files": 1},
            "timed_only",
            256,
            ("d0000/f00000000", 2057),
            8,
            2,
            "close_to_open violated 2 of 8, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000000 differs from its blake2b",
            id="blob-256-ninth-chunk",
        ),
        pytest.param(
            {"num_files": 1, "total_bytes": (3 << 20) + 5},
            "none",
            None,
            None,
            6,
            0,
            None,
            id="tree-large-none",
        ),
        pytest.param(
            {"num_files": 1, "total_bytes": (3 << 20) + 5},
            "timed_only",
            None,
            ("d0000/f00000000", (1 << 20) + 9),
            6,
            1,
            "close_to_open violated 1 of 6, first evaluator r1 evaluate p0/a1: "
            "{a1}/d0000/f00000000 differs from its blake2b",
            id="tree-large-second-chunk",
        ),
    ],
)
def test_publish_evaluate_judges_the_bytes_its_read_returned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    plant: str,
    chunk_size: int | None,
    flip: tuple[str, int] | None,
    checked: int,
    violations: int,
    error: str | None,
) -> None:
    """Every member file of the attempts that evaluator r1 reads in `evaluate` is
    zeroed at its size before the phase: both attempts of the tree, or the last
    attempt of a blob, which both refreshes read. A `flip` plant instead flips
    one byte of one member of a1, in the first, a middle, or the last chunk of a
    read of `chunk_size` bytes, or of `COPY_CHUNK` when `chunk_size` is None.
    Under `timed_only` the files hold their bytes again once the phase returns,
    before any later read, so only the timed reads can find the change. Under
    `kept` verify's rereads find the zeros too, and the publisher's read back
    leads. A run with no plant passes, also on an empty tree and with reads of
    256 bytes."""
    real = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        *rest: Any,
    ) -> None:
        original: dict[Path, bytes] = {}
        flipped: tuple[str, int] | None = None
        if phase.name == "evaluate" and ctx.rank.rank == 1 and plant != "none":
            root = ctx.workdir / "attempts/p0"
            if flip is not None:
                member, offset = flip
                flipped = str(root / "a1" / member), offset
                _flip(*flipped)
            else:
                attempts = ("a1",) if params.get("payload") == "blob" else ("a0", "a1")
                for attempt in attempts:
                    for path in (root / attempt).glob("d*/f*"):
                        original[path] = path.read_bytes()
                        path.write_bytes(bytes(len(original[path])))
        try:
            real(self, phase, ctx, *rest)
        finally:
            if plant == "timed_only":
                if flipped is not None:
                    _flip(*flipped)
                for path, data in original.items():
                    path.write_bytes(data)

    if chunk_size is not None:
        monkeypatch.setattr(swarm_publish, "COPY_CHUNK", chunk_size)
    publish_before_looks(monkeypatch, 1)
    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    codes, record = _run_publish(tmp_path, monkeypatch, 2, **params)
    if error is None:
        assert (
            codes,
            record["status"],
            record["error"],
            record["scenario_version"],
        ) == (
            [0, 0],
            "ok",
            None,
            13,
        )
    else:
        root = tmp_path / f"prism-{record['run_id']}" / "attempts/p0"
        assert (codes, record["status"]) == ([4, 4], "failed")
        assert (record["error"]["kind"], record["error"]["message"]) == (
            "verify_mismatch",
            error.format(a0=root / "a0", a1=root / "a1"),
        )
    assert _semantics(record) == [
        ("close_to_open", True, checked, violations),
        ("visible_within_timeout", False, 2, 0),
    ]


@pytest.mark.parametrize(
    ("params", "expected_calls"),
    [
        pytest.param({}, 8, id="tree"),
        pytest.param({"payload": "blob", "num_files": 1}, 2, id="blob"),
    ],
)
def test_publish_evaluate_compares_its_bytes_between_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, Any],
    expected_calls: int,
) -> None:
    """One evaluator reads two four-file trees or refreshes the last blob twice.
    Each file comparison adds a second to the window. Every op takes less than
    a second."""
    clock = TickingClock()
    calls = 0
    tree_bytes = swarm_publish._tree_bytes

    class TimedTree(bytearray):
        def startswith(self, *args: Any) -> bool:
            nonlocal calls
            calls += 1
            clock.advance(10**9)
            return super().startswith(*args)

    monkeypatch.setattr(
        swarm_publish,
        "_tree_bytes",
        lambda size, seed: TimedTree(tree_bytes(size, seed)),
    )
    publish_before_looks(monkeypatch, 1)
    codes, record = _run_publish(tmp_path, monkeypatch, 2, clock, **params)
    assert codes == [0, 0]
    assert calls == expected_calls
    evaluate = next(p for p in record["phases"] if p["name"] == "evaluate")
    assert evaluate["latency"]["max_ns"] < 10**9
    assert evaluate["wall_ns"] >= expected_calls * 10**9


@pytest.mark.parametrize(
    ("physical_bytes", "fits"),
    [
        pytest.param(21_999_999, False, id="one-byte-below"),
        pytest.param(22_000_000, True, id="at-limit"),
    ],
)
def test_publish_evaluator_memory_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, physical_bytes: int, fits: bool
) -> None:
    """Two ranks share one host. Evaluator r1 fits two copies of a 1,375,000-byte
    attempt in a quarter of its share at 22 MB. One byte less fails setup before
    the evaluator builds its tree."""
    _physical_memory(monkeypatch, physical_bytes)
    built_by: list[int] = []
    tree_bytes = swarm_publish._tree_bytes

    def build(size: int, seed: int) -> bytearray:
        built_by.append(thread_rank())
        return tree_bytes(size, seed)

    monkeypatch.setattr(swarm_publish, "_tree_bytes", build)
    publish_before_looks(monkeypatch, 1)
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, total_bytes=1_375_000, num_files=1, attempts=1
    )
    if fits:
        assert (codes, record["error"]) == ([0, 0], None)
        return
    assert codes == [2, 2]
    assert record["error"] == {
        "kind": "validation",
        "message": (
            "evaluator rank 1 would keep 2.8 MB (two copies of total_bytes=1375000), "
            "above the 2.7 MB that a quarter of its memory share allows; "
            "lower total_bytes"
        ),
        "rank": 1,
        "capability": None,
    }
    assert 1 not in built_by


def test_publish_evaluator_setup_holds_the_tree_and_one_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher r0 builds the receipt of a 48 MiB tree. Evaluator r1 sets up in
    a forked child. Its tree and attempt buffer raise peak RSS by at least
    96 MiB and less than 144 MiB."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = swarm_publish.PublishParams.model_validate(
        {
            **_PUBLISH,
            "num_files": 1,
            "total_bytes": 48 << 20,
            "attempts": 1,
            "duration_s": None,
        }
    )
    sent = _Sent()
    publisher, evaluator = (
        swarm_publish.PublishScenario(),
        swarm_publish.PublishScenario(),
    )
    publisher.setup(_context(tmp_path, 0, 2, 2, sent), params)
    ctx = _context(tmp_path, 1, 2, 2, _Sent(sent.broadcasts[1]))

    def setup_growth_kib() -> int:
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        evaluator.setup(ctx, params)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before

    growth = in_fork(setup_growth_kib)
    assert 96 * 1024 <= growth < 144 * 1024, f"peak RSS grew by {growth} KiB"


def _flip_first_byte(path: str) -> None:
    with open(path, "r+b") as f:
        first = f.read(1)[0]
        f.seek(0)
        f.write(bytes([first ^ 0xFF]))


def _publish_verify(
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], None],
    eio: str | None = None,
) -> None:
    """Have evaluator 1 call `change` with attempt p0/a1 before any rank's verify
    starts, and make every open in its verify of the file at `eio` under a1 raise
    EIO."""
    real_verify, real_open = swarm_publish.PublishScenario.verify, os.open
    armed = threading.local()
    changed = threading.Event()

    def verify(
        self: swarm_publish.PublishScenario, ctx: RunContext, *rest: Any
    ) -> Json:
        a1 = f"{ctx.workdir}/attempts/p0/a1"
        if ctx.rank.rank == 1:
            change(a1)
            changed.set()
            armed.path = None if eio is None else f"{a1}/{eio}"
        else:
            assert changed.wait(HANG_S), "evaluator 1 changed nothing in HANG_S"
        try:
            return real_verify(self, ctx, *rest)
        finally:
            armed.path = None

    def open_(path: Any, *args: Any, **kwargs: Any) -> int:
        if os.fspath(path) == getattr(armed, "path", None):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    monkeypatch.setattr(os, "open", open_)


@pytest.mark.parametrize(
    ("change", "eio", "own", "fault"),
    [
        pytest.param(
            lambda a1: _flip_first_byte(f"{a1}/d0000/f00000003"),
            None,
            "{a1}/d0000/f00000003 differs from its blake2b",
            "{a1}/d0000/f00000003 differs from its blake2b",
            id="changed",
        ),
        pytest.param(
            lambda a1: os.unlink(f"{a1}/MANIFEST"),
            None,
            "open of {a1}/MANIFEST raised ENOENT",
            "open of {a1}/MANIFEST raised ENOENT after the phases read it",
            id="vanished",
        ),
        # A storage error of one file leaves a fault of another standing.
        pytest.param(
            lambda a1: _flip_first_byte(f"{a1}/d0000/f00000001"),
            "d0000/f00000003",
            "{a1}/d0000/f00000001 differs from its blake2b",
            "{a1}/d0000/f00000001 differs from its blake2b; rank 1 also failed, "
            "scenario_error: verify faults: open EIO 1, first evaluator r1 verify "
            "p0/a1: open of {a1}/d0000/f00000003 raised EIO; 2 of 2 reads checked",
            id="changed_and_unread",
        ),
    ],
)
def test_publish_verify_rereads_judged_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], None],
    eio: str | None,
    own: str,
    fault: str,
) -> None:
    """Attempt a1 changes after the last phase, so only verify's reads can find it:
    the publisher's read back of its own attempts, whose finding leads, and the
    evaluator's reread of the 2 attempts that publish and evaluate saw whole."""
    _publish_verify(monkeypatch, change, eio)
    codes, record = _run_publish(tmp_path, monkeypatch, 2)
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a1"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4],
        "verify_mismatch",
        (
            f"publisher r0 verify p0/a1: {own.format(a1=a1)}; rank 1 also failed, "
            "verify_mismatch: close_to_open violated 1 of 6, first evaluator r1 "
            f"verify p0/a1: {fault.format(a1=a1)}"
        ),
    )


@pytest.mark.parametrize("lost", [False, True], ids=["no-loss", "loss"])
def test_publish_verify_reread_fault_survives_a_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """A file of publisher 1's attempt a1 changes after the last phase, so evaluator
    r2's verify reread finds it, and the run fails with `verify_mismatch` naming
    that reread. When rank 1 leaves the run as its verify returns, ranks 0 and 2
    meet the loss at the verify step's agreement and no judge runs, so only the
    reread that rank 2 recorded as it judged it can name the change, before the
    loss."""
    real_verify = swarm_publish.PublishScenario.verify
    changed = threading.Event()

    def verify(
        self: swarm_publish.PublishScenario, ctx: RunContext, *rest: Any
    ) -> Json:
        if ctx.rank.rank == 0:
            _flip_first_byte(f"{ctx.workdir}/attempts/p1/a1/d0000/f00000001")
            changed.set()
        else:
            assert changed.wait(HANG_S), "rank 0 changed nothing in HANG_S"
        return real_verify(self, ctx, *rest)

    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    if lost:
        lose_in_verify(monkeypatch, swarm_publish.PublishScenario)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    codes, record = run_ranks(
        "swarm.publish", tmp_path, _PUBLISH, 3, monkeypatch, own_clock=PacedClock
    )
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p1/a1"
    wrong = f"{a1}/d0000/f00000001 differs from its blake2b"
    reread = f"evaluator r2 verify p1/a1: {wrong}"
    error = record["error"]
    if lost:
        assert (codes, error["kind"], error["rank"]) == ([4, 4], "verify_mismatch", 2)
        assert reread in error["message"], error["message"]
        assert error["message"].endswith("; rank 1 also failed, rank_lost: lost rank 1")
        return
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4, 4],
        "verify_mismatch",
        1,
        (
            f"publisher r1 verify p1/a1: {wrong}; rank 2 also failed, "
            f"verify_mismatch: close_to_open violated 1 of 12, first {reread}"
        ),
    )


def test_publish_verify_reread_faults_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify's reread of a1 meets EIO on its MANIFEST, so a1 is left out of that
    reread, the error counts in the faults of the `close_to_open` check, whose
    reread met it, and the run fails naming it with the rereads it judged."""
    _publish_verify(monkeypatch, lambda a1: None, "MANIFEST")
    codes, record = _run_publish(tmp_path, monkeypatch, 2)
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a1"
    checks = [
        (s["property"], s["checked"], s["violations"], s["faults"])
        for s in record["semantics"]
    ]
    assert (codes, checks, record["error"]) == (
        [4, 4],
        [
            ("close_to_open", 5, 0, {"open EIO": 1}),
            ("visible_within_timeout", 2, 0, {}),
        ],
        {
            "kind": "scenario_error",
            "message": "verify faults: open EIO 1, first evaluator r1 verify p0/a1: "
            f"open of {a1}/MANIFEST raised EIO; 1 of 2 reads checked",
            "rank": 1,
            "capability": None,
        },
    )


def _nocto(path: str) -> TargetInfo:
    return posix.target_info(path).model_copy(
        update={"fs_type": "nfs", "mount_options": {"nocto": ""}}
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("changed", "promised"),
    [
        pytest.param(True, True, id="changed"),
        pytest.param(True, False, id="changed-unpromised"),
        pytest.param(False, True, id="raise-alone"),
    ],
)
def test_publish_verify_raise_after_changes_keeps_the_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    changed: bool,
    promised: bool,
    kind: str,
) -> None:
    """Two files of attempt a1 that change after the last phase, before any rank's
    verify, and the evaluator's verify read of a later file that raises, out of
    descriptors, EIO, or a bug, fail the run with `verify_mismatch` naming the
    first changed file as the publisher read it back, which shows the change on
    any mount, then, where the target promises `close_to_open`, the evaluator's
    violation, then the raise. With no change, the raise keeps its
    `scenario_error`."""
    real_verify, real_read = (
        swarm_publish.PublishScenario.verify,
        swarm_publish._read_file,
    )
    armed = threading.local()
    planted = threading.Event()

    def verify(
        self: swarm_publish.PublishScenario, ctx: RunContext, *rest: Any
    ) -> Json:
        a1 = f"{ctx.workdir}/attempts/p0/a1"
        if ctx.rank.rank == 1:
            if changed:
                _flip_first_byte(f"{a1}/d0000/f00000001")
                _flip_first_byte(f"{a1}/d0000/f00000002")
            planted.set()
            armed.path = f"{a1}/d0000/f00000003"
        else:
            assert planted.wait(HANG_S), "evaluator 1 planted nothing in HANG_S"
        try:
            return real_verify(self, ctx, *rest)
        finally:
            armed.path = None

    def read_file(
        member: swarm_publish._MemberRead, *args: Any
    ) -> tuple[int | Fault, Fault | None]:
        if member.path == getattr(armed, "path", None):
            later_error(kind, member.path)
        return real_read(member, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    monkeypatch.setattr(swarm_publish, "_read_file", read_file)
    probe = posix.target_info if promised else _nocto
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    codes, record = run_ranks(
        "swarm.publish",
        tmp_path,
        _PUBLISH,
        2,
        monkeypatch,
        own_clock=PacedClock,
        probe=probe,
    )
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a1"
    later = later_words(kind, f"{a1}/d0000/f00000003")
    error = record["error"]
    message = error["message"]
    if not changed:
        message = f"also failed, scenario_error: {message}"
        assert (codes, error["kind"], error["rank"], message.startswith(later)) == (
            [4, 4],
            "scenario_error",
            1,
            True,
        )
        return
    witness = f"{a1}/d0000/f00000001 differs from its blake2b"
    lead = f"publisher r0 verify p0/a1: {witness}; "
    if promised:
        lead += (
            "rank 1 also failed, verify_mismatch: close_to_open violated 1 of 6, first "
            f"evaluator r1 verify p0/a1: {witness}; "
        )
    assert (
        codes,
        error["kind"],
        error["rank"],
        message.startswith(lead + "rank 1 " + later),
    ) == (
        [4, 4],
        "verify_mismatch",
        0,
        True,
    ), message


def _gpfs(path: str) -> TargetInfo:
    return posix.target_info(path).model_copy(
        update={"fs_type": "gpfs", "mount_options": {}}
    )


@pytest.mark.parametrize("cut", [True, False], ids=["cut", "intact"])
@pytest.mark.parametrize("reap", [False, True], ids=["verify", "reap"])
@pytest.mark.parametrize("probe", [_nocto, _gpfs], ids=["nfs-nocto", "gpfs"])
def test_publish_publisher_finds_its_own_lost_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[str], TargetInfo],
    reap: bool,
    cut: bool,
) -> None:
    """A file of attempt a1 that loses its bytes after phase `publish` fails the run
    with `verify_mismatch` naming the publisher's read back of its own attempt, on
    a mount that promises no `close_to_open`, where an evaluator's read of the loss
    is an unpromised violation. The publisher reads its attempts back in verify,
    or under `reap` just after the phase before it. With no loss the run ends ok,
    so the read back invents nothing."""
    lost = "d0000/f00000001"

    def lose(a1: str) -> None:
        if cut:
            os.truncate(f"{a1}/{lost}", 0)

    if reap:
        _before_evaluate(monkeypatch, lambda ctx: lose(f"{ctx.workdir}/attempts/p0/a1"))
    else:
        _publish_verify(monkeypatch, lose)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = {**_PUBLISH, "reap": reap}
    codes, record = run_ranks(
        "swarm.publish",
        tmp_path,
        params,
        2,
        monkeypatch,
        own_clock=PacedClock,
        probe=probe,
    )
    error = record["error"]
    cto = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    if not cut:
        assert (codes, error, cto["violations"]) == ([0, 0], None, 0)
        return
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a1"
    stage = "evaluate" if reap else "verify"
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4, 4],
        "verify_mismatch",
        0,
        f"publisher r0 {stage} p0/a1: {a1}/{lost} holds 0 of 1024 bytes",
    )
    assert (cto["promised"], cto["violations"] > 0) == (False, True)


def test_publish_lost_file_fails_the_plan_after_a_healthy_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run on nfs with nocto whose publisher read back its own attempt with a
    file cut, and a healthy retry of the job, leave the plan failed, since wrong
    data on any mount is no flake that a retry clears."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    timing: dict[str, Any] = {"own_clock": PacedClock, "probe": _nocto}
    with monkeypatch.context() as cut:
        _publish_verify(cut, lambda a1: os.truncate(f"{a1}/d0000/f00000001", 0))
        codes, _ = run_ranks("swarm.publish", tmp_path, _PUBLISH, 2, cut, **timing)
    paths = [tmp_path / "cut.json", tmp_path / "healthy.json"]
    next((tmp_path / "out").glob("*.json")).rename(paths[0])
    healthy, _ = run_ranks(
        "swarm.publish", tmp_path, _PUBLISH, 2, monkeypatch, **timing
    )
    next((tmp_path / "out").glob("*.json")).rename(paths[1])
    judged = judge_attempts(tmp_path, "swarm.publish", 2, _PUBLISH, paths, capsys)
    assert (
        codes,
        healthy,
        judged.code,
        judged.verdict,
        [f for f in judged.findings if f in ("promise broken", "verify mismatch")],
    ) == ([4, 4], [0, 0], 5, "fail", ["verify mismatch"])


@pytest.mark.parametrize(
    ("edit", "fault"),
    [
        pytest.param(
            lambda path: os.truncate(path, 512),
            "{a1}/d0000/f00000001 holds 512 of 1024 bytes",
            id="short",
        ),
        pytest.param(
            _flip_first_byte,
            "{a1}/d0000/f00000001 differs from its blake2b",
            id="changed",
        ),
        pytest.param(
            os.unlink, "open of {a1}/d0000/f00000001 raised ENOENT", id="missing"
        ),
    ],
)
def test_publish_bad_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    edit: Callable[[str], None],
    fault: str,
) -> None:
    # Attempt p0/a1 carries the bad file, and both phases and verify see it after its
    # receipt. Publisher 0 reads a1 back in verify, and its finding leads.
    def bad_copy(src: str, dst: str, *args: Any) -> int:
        copied = workflow.copy_tree(src, dst, *args)
        if dst.endswith("p0/a1.staging"):
            edit(f"{dst}/d0000/f00000001")
        return copied

    monkeypatch.setattr(swarm_publish, "copy_tree", bad_copy)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)
    a1 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a1"
    bad = fault.format(a1=a1)
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4, 4],
        "verify_mismatch",
        (
            f"publisher r0 verify p0/a1: {bad}; rank 2 also failed, verify_mismatch: "
            f"close_to_open violated 3 of 12, first evaluator r2 publish p0/a1: {bad}"
        ),
    )


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda lines: lines[:-1], id="line-dropped"),
        pytest.param(lambda lines: [lines[0], *lines], id="line-duplicated"),
    ],
)
def test_publish_damaged_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[list[bytes]], list[bytes]],
) -> None:
    # Every file stays whole, so only the comparison with the published receipt
    # can catch a MANIFEST that lost or repeated a line. Each publisher reads its
    # attempts back in verify, and publisher 0's finding leads. The evaluator
    # looks once both publishers published, so its first look finds p0/a0.
    def rename(src: str, dst: str | Path) -> None:
        if str(dst).endswith("/MANIFEST"):
            lines = Path(src).read_bytes().splitlines(keepends=True)
            Path(src).write_bytes(b"".join(damage(lines)))
        _real_rename(src, dst)

    monkeypatch.setattr(os, "rename", rename)
    publish_before_looks(monkeypatch, 2)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)
    attempts = f"{tmp_path}/prism-{record['run_id']}/attempts"
    differs = "MANIFEST differs from the published receipt"
    assert (codes, record["error"]["message"]) == (
        [4, 4, 4],
        (
            f"publisher r0 verify p0/a0: {attempts}/p0/a0/{differs}; rank 1 also "
            f"failed, verify_mismatch: publisher r1 verify p1/a0: "
            f"{attempts}/p1/a0/{differs}; rank 2 also failed, verify_mismatch: "
            "close_to_open violated 12 of 12, first evaluator r2 publish p0/a0: "
            f"{attempts}/p0/a0/{differs}"
        ),
    )


def test_publish_names_a_lost_staging_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The rename of p0/a0.staging returns without moving it, as a lost rename
    # does, so the receipt's open finds no a0.
    def rename(src: str, dst: str | Path) -> None:
        if not str(src).endswith("p0/a0.staging"):
            _real_rename(src, dst)

    monkeypatch.setattr(os, "rename", rename)
    codes, record = _run_publish(tmp_path, monkeypatch, 2)
    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"{a0} is missing after the rename of {a0}.staging; open of "
            f"{a0}/MANIFEST.tmp raised ENOENT",
            "rank": 0,
            "capability": None,
        },
    )


def test_publish_unseen_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The receipt of p1/a0 never lands, so publish counts it unseen once and
    # evaluate, which finds it still absent, and verify add it to neither count. Each
    # publisher writes its count after its other receipts landed. Once both have,
    # each poll sleep steps the clock 30 s, so the evaluator passes its deadline,
    # timeout_s after it read p1's count, within two sleeps. Publisher 1 reads its
    # attempts back in verify and finds the receipt it renamed into place gone,
    # which fails the run on any mount.
    real_count = swarm_publish.PublishScenario._write_count
    counted: list[swarm_publish.PublishScenario] = []

    def rename(src: str, dst: str | Path) -> None:
        if not str(dst).endswith("p1/a0/MANIFEST"):
            _real_rename(src, dst)

    def write_count(self: swarm_publish.PublishScenario, *args: Any) -> None:
        real_count(self, *args)
        counted.append(self)

    clock = SteppedClock()

    def sleep(ns: int) -> None:
        precise_sleep(ns)
        if len(counted) == 2:
            clock.step(30 * 10**9)

    monkeypatch.setattr(os, "rename", rename)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_write_count", write_count)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, clock, sleep, timeout_s=30)
    receipt = f"{tmp_path}/prism-{record['run_id']}/attempts/p1/a0/MANIFEST"
    assert (codes, record["error"]) == (
        [4] * 3,
        {
            "kind": "verify_mismatch",
            "message": f"publisher r1 verify p1/a0: open of {receipt} raised ENOENT",
            "rank": 1,
            "capability": None,
        },
    )
    # The read of the attempt whose receipt no evaluator saw meets ENOENT, so it
    # counts in errno_counts and not in ops.
    assert [(p["name"], p["ops"], p["errno_counts"]) for p in record["phases"]] == [
        ("publish", 4, {}),
        ("evaluate", 3, {"ENOENT": 1}),
    ]
    assert _semantics(record) == [
        ("close_to_open", True, 9, 0),
        ("visible_within_timeout", False, 4, 1),
    ]
    assert record["semantics"][1]["example"] == "p1/a0 not seen by evaluator r2"


@pytest.mark.parametrize("failed", [False, True], ids=["verify", "failed-phase"])
def test_publish_receipt_vanishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    # The evaluator saw p0/a0 in publish, its receipt is gone through evaluate, and
    # it is back before verify. When evaluate then fails, no verify runs, and the
    # evaluator's witness of the vanished receipt still fails the run.
    real = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        receipt = ctx.workdir / "attempts" / "p0" / "a0" / "MANIFEST"
        hide = phase.name == "evaluate" and ctx.rank.rank == 1
        if hide:
            receipt.rename(receipt.with_name("MANIFEST.hidden"))
        try:
            real(self, phase, ctx, *rest)
        finally:
            if hide:
                receipt.with_name("MANIFEST.hidden").rename(receipt)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    if failed:
        fail_after_phase(monkeypatch, swarm_publish.PublishScenario, "evaluate")
    codes, record = _run_publish(tmp_path, monkeypatch, 2, attempts=1)
    receipt = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0/MANIFEST"
    words = (
        f"evaluator r1 evaluate p0/a0: open of {receipt} raised ENOENT after "
        "publish saw the MANIFEST"
    )
    assert (codes, record["error"]["message"]) == (
        [4, 4],
        f"close_to_open violated 1 of 2, first {words}{AFTER_PHASE}"
        if failed
        else f"close_to_open violated 1 of 3, first {words}",
    )


def test_publish_evaluate_fault_beside_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In evaluate the first file of p0/a0 raises ESTALE and the second is empty, so
    # the read still judges the attempt by the second, as verify's reread does, and
    # the publisher's read back of p0/a0, whose finding leads.
    real = faults.open_fd

    def open_fd(path: str, flags: int = os.O_RDONLY) -> int | Fault:
        if path.endswith("p0/a0/d0000/f00000000"):
            return Fault("open", "ESTALE", path)
        return real(path, flags)

    def plant(ctx: RunContext) -> None:
        (ctx.workdir / "attempts/p0/a0/d0000/f00000001").write_bytes(b"")
        # The file reads open through `read_and_close`.
        monkeypatch.setattr(faults, "open_fd", open_fd)

    _before_evaluate(monkeypatch, plant)
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, attempts=1, num_files=2, total_bytes=4096
    )
    attempt = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0"
    assert (codes, record["error"]["message"]) == (
        [4, 4],
        (
            f"publisher r0 verify p0/a0: {attempt}/d0000/f00000001 holds 0 of 2048 "
            "bytes; rank 1 also failed, verify_mismatch: close_to_open violated 2 of "
            f"3, first evaluator r1 evaluate p0/a0: {attempt}/d0000/f00000001 holds 0 "
            "of 2048 bytes"
        ),
    )
    # The ESTALE counts in the evaluator's raw doc of evaluate.
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r1-evaluate.json").read_text()) == {
        "estale": 1,
        "faults": {"open ESTALE": 1},
        "fault_first": {
            "open ESTALE": (
                f"evaluator r1 evaluate p0/a0: open of {attempt}/d0000/f00000000 "
                "raised ESTALE"
            )
        },
    }


def test_partner_of() -> None:
    assert partner_of(0, 24, "cross_node") == 12
    assert partner_of(12, 24, "cross_node") == 0
    assert partner_of(3, 24, "same_node") == 2


@pytest.mark.parametrize(
    ("placement", "expected"), [("same_node", False), ("cross_node", True)]
)
def test_board_replace_drops_nfs_promise_for_writer_node_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, placement: str, expected: bool
) -> None:
    def nfs(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    params = {"placement": placement, "flushes": 2, "timeout_s": 5.0}
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 4, monkeypatch, nodes=2, probe=nfs
    )
    promised = {s["property"]: s["promised"] for s in record["semantics"]}
    assert (codes, promised["atomic_replace"]) == ([0] * 4, expected)


@pytest.mark.parametrize(
    ("plant", "fs", "options", "prop", "promised", "violations", "reason"),
    [
        pytest.param(
            "torn",
            "nfs",
            {"placement": "same_node"},
            "atomic_replace",
            False,
            0,
            "a torn file",
            id="nfs-torn",
        ),
        pytest.param(
            None,
            "nfs",
            {"placement": "same_node"},
            "atomic_replace",
            False,
            0,
            None,
            id="clean",
        ),
        pytest.param(
            "missing",
            "nfs",
            {"placement": "same_node"},
            "atomic_replace",
            False,
            1,
            "stat of <path> raised ENOENT",
            id="missing",
        ),
        pytest.param(
            "torn",
            "gpfs",
            {"placement": "same_node"},
            "atomic_replace",
            False,
            1,
            "a torn file",
            id="gpfs",
        ),
        pytest.param(
            "torn",
            "nfs",
            {},
            "atomic_replace",
            True,
            1,
            "a torn file",
            id="nfs-cross-node",
        ),
        pytest.param(
            "torn",
            "nfs",
            {"placement": "same_node", "publish": "append"},
            "append_atomic",
            False,
            1,
            "a torn file",
            id="nfs-append",
        ),
    ],
)
def test_board_torn_race_read_with_and_without_the_nfs_promise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Literal["missing", "torn"] | None,
    fs: str,
    options: dict[str, str],
    prop: Property,
    promised: bool,
    violations: int,
    reason: str | None,
) -> None:
    """A torn race read under `publish=replace` is wrong data where same-node readers
    drop the NFS atomic_replace promise, and a missing board stays an unpromised
    violation there. Elsewhere, and under `publish=append`, a torn race read stays a
    violation of the race property, promised as the mounts say."""
    real_race = swarm_board.BoardScenario._race
    real_read, real_stat = faults.read_whole_and_close, faults.stat_size
    racing = threading.local()
    reader = 1 if options.get("placement") == "same_node" else 2
    first = True

    def probe(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": fs})

    def race(self: swarm_board.BoardScenario, *args: Any) -> None:
        racing.on = True
        try:
            real_race(self, *args)
        finally:
            racing.on = False

    def planted(path: str | Path) -> bool:
        nonlocal first
        if (
            first
            and getattr(racing, "on", False)
            and thread_rank() == reader
            and Path(path).name == "b0"
        ):
            first = False
            return True
        return False

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read(path)
        if plant == "torn" and planted(path):
            assert isinstance(got, bytes) and got
            got = got[:-1] + bytes([got[-1] ^ 0xFF])
        return got, shut

    def stat(path: str | Path) -> int | Fault:
        if plant == "missing" and planted(path):
            return Fault("stat", "ENOENT", str(path))
        return real_stat(path)

    params = {
        "publish": "replace",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 1,
        "check": "digest",
        **options,
    }
    monkeypatch.setattr(swarm_board.BoardScenario, "_race", race)
    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    monkeypatch.setattr(swarm_board, "stat_size", stat)
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 4, monkeypatch, nodes=2, probe=probe
    )
    [race_check] = [s for s in record["semantics"] if s["property"] == prop]
    path = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    text = None
    if reason is not None:
        text = f"reader r{reader} board {path} read 1: {reason.replace('<path>', path)}"
    wrong = text is not None and violations == 0
    assert (
        race_check["promised"],
        race_check["violations"],
        race_check["example"],
    ) == (
        promised,
        violations,
        text if violations else None,
    )
    if promised:
        assert (codes, record["status"], record["error"]) == (
            [4, 4, 4, 4],
            "failed",
            {
                "kind": "verify_mismatch",
                "message": f"{prop} violated 1 of {race_check['checked']}, "
                f"first {text}",
                "rank": 2,
                "capability": None,
            },
        )
    elif wrong:
        assert (codes, record["status"], record["error"]) == (
            [4, 4, 4, 4],
            "failed",
            {
                "kind": "verify_mismatch",
                "message": f"reader r1 board {path} read 1: a torn file",
                "rank": 1,
                "capability": None,
            },
        )
        raw = tmp_path / "out" / f"{record['run_id']}-swarm/r1-race.json"
        assert json.loads(raw.read_text())["witness"] == {}
    else:
        assert (codes, record["status"], record["error"]) == ([0, 0, 0, 0], "ok", None)


@pytest.mark.parametrize("damaged", [False, True], ids=["healthy", "fault"])
def test_board_nfs_torn_temp_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """A race generation cut short on storage after the writer closed its temporary
    file, which rank 1 reads before the next rename, is wrong data that names rank 1,
    and the same schedule without the damage ends ok."""
    real_put = swarm_board.BoardScenario._put
    real_durability = posix.apply_durability
    real_stat, real_read = faults.stat_size, faults.read_whole_and_close
    published, read_third, finished = (threading.Event() for _ in range(3))
    third = False

    def probe(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs"})

    def put(
        self: swarm_board.BoardScenario,
        params: swarm_board.BoardParams,
        data: bytes,
        rank: int,
        gen: int,
    ) -> None:
        nonlocal third
        if gen == 4:
            assert read_third.wait(HANG_S)
        third = gen == 3
        real_put(self, params, data, rank, gen)
        if gen == 3:
            published.set()
        if gen == 4:
            finished.set()

    def durability(fd: int, mode: Durability, path: str) -> None:
        real_durability(fd, mode, path)
        if third and damaged:
            with Path(path).open("r+b") as file:
                file.truncate(3 * 64 - 1)

    def stat(path: str | Path) -> int | Fault:
        if Path(path).name == "b0" and race.is_set():
            assert (published if thread_rank() == 1 else finished).wait(HANG_S)
        return real_stat(path)

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got = real_read(path)
        if Path(path).name == "b0" and thread_rank() == 1 and race.is_set():
            read_third.set()
        return got

    real_race = swarm_board.BoardScenario._race
    race = threading.Event()

    def race_phase(self: swarm_board.BoardScenario, *args: Any) -> None:
        race.set()
        real_race(self, *args)

    params = {
        "publish": "replace",
        "placement": "same_node",
        "flushes": 2,
        "post_size": 64,
        "posts_per_flush": 1,
        "check": "digest",
        "poll_interval_ms": 1,
    }
    monkeypatch.setattr(swarm_board.BoardScenario, "_race", race_phase)
    monkeypatch.setattr(swarm_board.BoardScenario, "_put", put)
    monkeypatch.setattr(swarm_board, "apply_durability", durability)
    monkeypatch.setattr(swarm_board, "stat_size", stat)
    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    codes, record = run_ranks("swarm.board", tmp_path, params, 4, monkeypatch, 2, probe)
    if not damaged:
        assert (codes, record["status"], record["error"]) == ([0, 0, 0, 0], "ok", None)
        return
    path = tmp_path / f"prism-{record['run_id']}/boards/b0"
    assert (codes, record["status"], record["error"]) == (
        [4, 4, 4, 4],
        "failed",
        {
            "kind": "verify_mismatch",
            "message": f"reader r1 board {path} read 1: a torn file",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("world", "local", "evaluators", "placement", "ranks"),
    [
        (8, 4, 1, "cross_node", [7]),
        (8, 4, 2, "cross_node", [3, 7]),
        (8, 4, 3, "cross_node", [3, 6, 7]),
        (8, 4, 7, "cross_node", [1, 2, 3, 4, 5, 6, 7]),
        (2, 1, 1, "cross_node", [1]),
        (8, 1, 3, "cross_node", [5, 6, 7]),
        (12, 4, 2, "cross_node", [7, 11]),
        (12, 4, 5, "cross_node", [3, 6, 7, 10, 11]),
        (9, 3, 2, "cross_node", [5, 8]),
        (8, 4, 2, "same_node", [6, 7]),
    ],
)
def test_evaluator_ranks(
    world: int, local: int, evaluators: int, placement: Pairing, ranks: list[int]
) -> None:
    assert evaluator_ranks(world, local, evaluators, placement) == ranks


@pytest.mark.parametrize(
    ("nodes", "local", "placement", "ranks"),
    [
        (2, 1, "cross_node", [1]),
        (2, 2, "cross_node", [1, 3]),
        (2, 8, "cross_node", [7, 15]),
        (32, 8, "cross_node", [247, 255]),
        (1, 4, "same_node", [3]),
        (2, 4, "same_node", [7]),
    ],
)
def test_publish_default_evaluators_fit_the_nodes(
    nodes: int, local: int, placement: Pairing, ranks: list[int]
) -> None:
    """The default `evaluators` runs on nodes of any size: under `cross_node` on
    nodes of 2 or more ranks it takes 2, one on each of the last 2 nodes, so every
    publisher has an evaluator on another node, and else 1."""
    params = swarm_publish.PublishParams(placement=placement)
    world = nodes * local
    assert params.world_error(world, (nodes, local)) is None
    count = params.evaluator_count(local)
    assert evaluator_ranks(world, local, count, placement) == ranks


def test_publish_defaults_run_on_two_nodes_of_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the default `placement` and `evaluators`, 4 ranks on 2 nodes of NFS
    run: evaluators 1 and 3 judge publishers 2 and 0 across the nodes."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = {k: v for k, v in _PUBLISH.items() if k != "placement"}
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, 4, monkeypatch, nodes=2, probe=_nfs
    )
    assert codes == [0] * 4, record["error"]
    assert record["params"]["evaluators"] is None
    assert _semantics(record) == [
        ("close_to_open", True, 12, 0),
        ("visible_within_timeout", False, 4, 0),
    ]


def _nfs(path: str) -> TargetInfo:
    return posix.target_info(path).model_copy(update={"fs_type": "nfs"})


_PUBLISH_CACHE = {
    **_PUBLISH,
    "num_files": 2,
    "files_per_dir": 2,
    "history_attempts": 1,
    "duration_s": None,
    "cache": "cold",
    "evaluators": 1,
}


def _run_publish_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    *,
    ranks_per_node: int = 2,
    own_clock: Callable[[], FakeClock] | None = None,
    **params: object,
) -> tuple[list[int], dict[str, Any]]:
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return run_ranks(
        "swarm.publish",
        tmp_path,
        {**_PUBLISH_CACHE, **params},
        ranks_per_node * nodes,
        monkeypatch,
        nodes=nodes,
        probe=_nfs,
        own_clock=own_clock,
    )


def _publish_preparation_paths(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ranks_per_node: int = 2,
) -> defaultdict[tuple[int, str, str], set[str]]:
    paths: defaultdict[tuple[int, str, str], set[str]] = defaultdict(set)
    state = threading.local()
    real_prepare = runner._prepare_node_cache
    real_listing = runner._listing
    real_stats = runner._stat_sizes

    def keep(action: str, names: Sequence[str]) -> None:
        rank = int(threading.current_thread().name.removeprefix("rank"))
        node = rank // ranks_per_node
        key = node, state.phase, action
        paths[key].update(os.path.relpath(name, state.workdir) for name in names)

    def listing(path: str) -> list[runner._Listed] | OSError:
        keep("list", [path])
        return real_listing(path)

    def stats(
        names: Sequence[str],
    ) -> tuple[list[int | None], str | None, dict[str, str]]:
        keep("stat", names)
        return real_stats(names)

    def sync(
        names: Sequence[str],
        cursor: Cursor | None,
        writeback: Callable[[Fault], object],
    ) -> dict[str, Fault]:
        if state.named_writeback:
            state.named_writeback = False
        else:
            keep("sync", names)
        return cache.sync_filesystems(names, cursor, writeback)

    def prepare(
        layout: runner._JobLayout,
        ctx: RunContext,
        custody: runner._Custody,
        prepare_cache: runner.PrepareCache,
        own: PhaseSpec | None,
        step: runner._Outcome,
    ) -> CacheInfo | None:
        assert own is not None
        state.phase, state.workdir = own.name, ctx.workdir
        state.named_writeback = bool(ctx.phase_writeback.get(own.name))

        def record_cache(
            policy: CachePolicy, names: Sequence[str], sizes: Sequence[int] | None
        ) -> Prepared:
            keep(policy.value, names)
            return prepare_cache(policy, names, sizes)

        return real_prepare(layout, ctx, custody, record_cache, own, step)

    monkeypatch.setattr(runner, "pmap", lambda fn, xs: [fn(x) for x in xs])
    monkeypatch.setattr(runner, "_listing", listing)
    monkeypatch.setattr(runner, "_stat_sizes", stats)
    monkeypatch.setattr(runner, "sync_filesystems", sync)
    monkeypatch.setattr(runner, "_prepare_node_cache", prepare)
    return paths


def _attempt_files(*attempts: str, blob: bool = False) -> set[str]:
    names: tuple[str, ...] = ("MANIFEST", "d0000/f00000000")
    if not blob:
        names += ("d0000/f00000001",)
    return {f"{attempt}/{name}" for attempt in attempts for name in names}


@pytest.mark.parametrize(
    ("nodes", "placement", "evaluators", "payload", "expected"),
    [
        (
            2,
            "same_node",
            1,
            "tree",
            [
                set(),
                _attempt_files(
                    "attempts/p0/a0",
                    "attempts/p0/a1",
                    "attempts/p1/a0",
                    "attempts/p1/a1",
                    "attempts/p2/a0",
                    "attempts/p2/a1",
                ),
            ],
        ),
        (
            4,
            "cross_node",
            2,
            "tree",
            [
                set(),
                set(),
                _attempt_files(
                    "attempts/p0/a0",
                    "attempts/p1/a0",
                    "attempts/p2/a0",
                    "attempts/p3/a0",
                    "attempts/p6/a0",
                    "attempts/p6/a1",
                ),
                _attempt_files(
                    "attempts/p0/a1",
                    "attempts/p1/a1",
                    "attempts/p2/a1",
                    "attempts/p3/a1",
                    "attempts/p4/a0",
                    "attempts/p4/a1",
                ),
            ],
        ),
        pytest.param(
            2,
            "same_node",
            1,
            "blob",
            [
                set(),
                {
                    "attempts/p0/CURRENT",
                    "attempts/p0/a1/MANIFEST",
                    "attempts/p0/a1/d0000/f00000000",
                    "attempts/p1/CURRENT",
                    "attempts/p1/a1/MANIFEST",
                    "attempts/p1/a1/d0000/f00000000",
                    "attempts/p2/CURRENT",
                    "attempts/p2/a1/MANIFEST",
                    "attempts/p2/a1/d0000/f00000000",
                },
            ],
            id="blob",
        ),
    ],
)
def test_publish_cold_evaluate_drops_only_assigned_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    placement: Pairing,
    evaluators: int,
    payload: str,
    expected: list[set[str]],
) -> None:
    """Cold evaluate syncs and drops its node's assigned trees or blob refresh paths."""
    paths = _publish_preparation_paths(monkeypatch)
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        nodes,
        placement=placement,
        evaluators=evaluators,
        payload=payload,
        num_files=1 if payload == "blob" else 2,
    )
    assert codes == [0] * (2 * nodes), record["error"]
    for action in ("sync", "cold"):
        assert [paths[node, "evaluate", action] for node in range(nodes)] == expected


@pytest.mark.parametrize(
    ("payload", "name", "remove", "missing_first", "message"),
    [
        pytest.param(
            "tree",
            "attempts/p0/a0",
            shutil.rmtree,
            "listdir of {path} raised ENOENT",
            "publisher r0 verify p0/a0: open of {path}/MANIFEST raised ENOENT; "
            "rank 1 also failed, verify_mismatch: close_to_open violated 2 of 6, "
            "first evaluator r1 evaluate p0/a0: open of {path}/MANIFEST raised "
            "ENOENT after publish saw the MANIFEST",
            id="tree",
        ),
        pytest.param(
            "blob",
            "attempts/p0/CURRENT",
            Path.unlink,
            "open of {path} raised ENOENT",
            "publisher r0 verify p0: open of {path} raised ENOENT; "
            "rank 1 also failed, verify_mismatch: close_to_open violated 2 of 6, "
            "first evaluator r1 refresh p0: open of {path} raised ENOENT",
            id="blob",
        ),
    ],
)
def test_publish_cold_evaluate_counts_a_missing_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    name: str,
    remove: Callable[[Path], None],
    missing_first: str,
    message: str,
) -> None:
    """After `publish`, rank 1 removes an attempt (`payload=tree`) or `CURRENT`
    (`payload=blob`). Cold `evaluate`'s cache block gives `missing` 1 and the
    path's `listdir` or `open` ENOENT as `missing_first`. Both ranks exit 4, and
    the record's error is the publisher's `verify_mismatch`, whose message also
    names the evaluator's `close_to_open` violation."""
    real = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
        rec: Recorder,
    ) -> None:
        real(self, phase, ctx, params, rec)
        if phase.name == "publish" and ctx.rank.rank == 1:
            ctx.defer_next(partial(remove, ctx.workdir / name))

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        1,
        payload=payload,
        num_files=1 if payload == "blob" else 2,
    )
    path = tmp_path / f"prism-{record['run_id']}" / name
    assert (codes, record["status"], record["error"]) == (
        [4, 4],
        "failed",
        {
            "kind": "verify_mismatch",
            "message": message.format(path=path),
            "rank": 0,
            "capability": None,
        },
    )
    _, evaluate = record["phases"]
    info = evaluate["cache"]
    assert (evaluate["name"], info["missing"], info["missing_first"]) == (
        "evaluate",
        1,
        missing_first.format(path=path),
    )


def test_publish_warm_evaluate_measures_the_evaluator_nodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The warm floor and residency spread leave out publisher-only nodes."""
    paths = _publish_preparation_paths(monkeypatch)
    codes, record = _run_publish_cache(
        tmp_path, monkeypatch, 4, placement="cross_node", evaluators=2, cache="warm"
    )
    assert codes == [0] * 8, record["error"]
    assert [len(paths[node, "evaluate", "warm"]) for node in range(4)] == [0, 0, 18, 18]
    assert record["phases"][1]["cache"] == {
        "policy": "warm",
        "drop_method": "none",
        "residency_before_pct": 100.0,
        "residency_unknown": None,
        "cold_after_ns": None,
        "sample_files": 18,
        "first_pass_ns": None,
        "residency_min_pct": 100.0,
        "residency_max_pct": 100.0,
        "missing": 0,
        "missing_first": None,
    }


@pytest.mark.parametrize(
    ("nodes", "homes"),
    [
        pytest.param(
            2, [("attempts/p0", "attempts/p1"), ("attempts/p2",)], id="2-nodes"
        ),
        pytest.param(
            4,
            [
                ("attempts/p0", "attempts/p1"),
                ("attempts/p2", "attempts/p3"),
                ("attempts/p4", "attempts/p5"),
                ("attempts/p6",),
            ],
            marks=pytest.mark.integration,
            id="4-nodes",
        ),
    ],
)
def test_publish_preparation_paths_per_node(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    homes: list[tuple[str, ...]],
) -> None:
    """A publisher-only node prepares the same paths at 2 and 4 nodes.
    The four-node cold run can take over two seconds with cache-drop retries."""
    paths = _publish_preparation_paths(monkeypatch)
    codes, record = _run_publish_cache(
        tmp_path, monkeypatch, nodes, browses=1, reap=True
    )
    assert codes == [0] * (2 * nodes), record["error"]
    all_homes = [home for node in homes for home in node]
    for node, own in enumerate(homes):
        evaluates = node == nodes - 1
        judged = all_homes if evaluates else []
        attempts = {f"{home}/{name}" for home in judged for name in ("a0", "a1")}
        reaped = attempts or {f"{home}/{name}" for home in own for name in ("a0", "a1")}
        published = set(judged or own)
        history = {f"{home}/h0" for home in published}
        browse_files = _attempt_files(*attempts) | {
            f"{home}/h0/MANIFEST" for home in judged
        }
        expected = {
            "publish": (published, history, {f"{path}/MANIFEST" for path in history}),
            "evaluate": (
                attempts,
                {f"{a}/d0000" for a in attempts},
                _attempt_files(*attempts),
            ),
            "browse": (
                {"attempts"} if evaluates else set(),
                set(judged)
                | (history if evaluates else set())
                | attempts
                | {f"{a}/d0000" for a in attempts},
                browse_files,
            ),
            "reap": (reaped, {f"{a}/d0000" for a in reaped}, _attempt_files(*reaped)),
        }
        for phase, (roots, children, files) in expected.items():
            assert paths[node, phase, "list"] == roots | children, (node, phase)
            actions = ("sync", "cold") if phase in {"evaluate", "browse"} else ("stat",)
            for action in actions:
                assert paths[node, phase, action] == files, (node, phase, action)
            assert paths[node, phase, "as-is"] == files, (node, phase)


def test_publish_reap_prepares_judged_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reap prepares every judged attempt even when evaluate reads only some."""
    paths = _publish_preparation_paths(monkeypatch)
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        4,
        placement="cross_node",
        evaluators=2,
        cache="as-is",
        reap=True,
    )
    assert codes == [0] * 8, record["error"]
    first = ("attempts/p0/a0", "attempts/p0/a1", "attempts/p1/a0", "attempts/p1/a1")
    second = ("attempts/p2/a0", "attempts/p2/a1", "attempts/p3/a0", "attempts/p3/a1")
    all_attempts = (
        *first,
        *second,
        "attempts/p4/a0",
        "attempts/p4/a1",
        "attempts/p6/a0",
        "attempts/p6/a1",
    )
    for node, attempts in enumerate((first, second, all_attempts, all_attempts)):
        assert paths[node, "reap", "list"] == set(attempts) | {
            f"{a}/d0000" for a in attempts
        }, node
        for action in ("stat", "as-is"):
            assert paths[node, "reap", action] == _attempt_files(*attempts), node


def _publish_touches_two_ranks(blob: bool) -> dict[str, list[set[str]]]:
    p0 = _attempt_files("attempts/p0/a0", "attempts/p0/a1", blob=blob)
    p2 = _attempt_files("attempts/p2/a0", "attempts/p2/a1", blob=blob)
    pointers = {"attempts/p0/CURRENT", "attempts/p2/CURRENT"} if blob else set()
    browse = (
        p0
        | p2
        | pointers
        | {
            "attempts",
            "attempts/p0",
            "attempts/p2",
            "attempts/p0/a0",
            "attempts/p0/a0/d0000",
            "attempts/p0/a1",
            "attempts/p0/a1/d0000",
            "attempts/p2/a0",
            "attempts/p2/a0/d0000",
            "attempts/p2/a1",
            "attempts/p2/a1/d0000",
            "attempts/p0/h0",
            "attempts/p0/h0/MANIFEST",
            "attempts/p2/h0",
            "attempts/p2/h0/MANIFEST",
        }
    )
    return {
        "publish": [{"attempts/p0"}, {"attempts/p2"}, {"attempts/p2"}, {"attempts/p0"}],
        "evaluate": [
            set(),
            _attempt_files("attempts/p2/a1", blob=True) | {"attempts/p2/CURRENT"}
            if blob
            else p2,
            set(),
            _attempt_files("attempts/p0/a1", blob=True) | {"attempts/p0/CURRENT"}
            if blob
            else p0,
        ],
        "browse": [set(), browse, set(), browse],
        "reap": [
            p0,
            {"attempts/p2", "attempts/p2/a0/MANIFEST", "attempts/p2/a1/MANIFEST"},
            p2,
            {"attempts/p0", "attempts/p0/a0/MANIFEST", "attempts/p0/a1/MANIFEST"},
        ],
    }


def _publish_touches_three_ranks(blob: bool) -> dict[str, list[set[str]]]:
    p0 = _attempt_files("attempts/p0/a0", "attempts/p0/a1", blob=blob)
    p1 = _attempt_files("attempts/p1/a0", "attempts/p1/a1", blob=blob)
    p3 = _attempt_files("attempts/p3/a0", "attempts/p3/a1", blob=blob)
    p4 = _attempt_files("attempts/p4/a0", "attempts/p4/a1", blob=blob)
    pointers01 = {"attempts/p0/CURRENT", "attempts/p1/CURRENT"}
    pointers34 = {"attempts/p3/CURRENT", "attempts/p4/CURRENT"}
    browse = (
        p0
        | p1
        | p3
        | p4
        | {
            "attempts",
            "attempts/p0",
            "attempts/p0/a0",
            "attempts/p0/a0/d0000",
            "attempts/p0/a1",
            "attempts/p0/a1/d0000",
            "attempts/p0/h0",
            "attempts/p0/h0/MANIFEST",
            "attempts/p1",
            "attempts/p1/a0",
            "attempts/p1/a0/d0000",
            "attempts/p1/a1",
            "attempts/p1/a1/d0000",
            "attempts/p1/h0",
            "attempts/p1/h0/MANIFEST",
            "attempts/p3",
            "attempts/p3/a0",
            "attempts/p3/a0/d0000",
            "attempts/p3/a1",
            "attempts/p3/a1/d0000",
            "attempts/p3/h0",
            "attempts/p3/h0/MANIFEST",
            "attempts/p4",
            "attempts/p4/a0",
            "attempts/p4/a0/d0000",
            "attempts/p4/a1",
            "attempts/p4/a1/d0000",
            "attempts/p4/h0",
            "attempts/p4/h0/MANIFEST",
        }
    )
    if blob:
        browse |= pointers01 | pointers34
    return {
        "publish": [
            {"attempts/p0"},
            {"attempts/p1"},
            {"attempts/p3", "attempts/p4"},
            {"attempts/p3"},
            {"attempts/p4"},
            {"attempts/p0", "attempts/p1"},
        ],
        "evaluate": [
            set(),
            set(),
            _attempt_files("attempts/p3/a1", "attempts/p4/a1", blob=True) | pointers34
            if blob
            else p3 | p4,
            set(),
            set(),
            _attempt_files("attempts/p0/a1", "attempts/p1/a1", blob=True) | pointers01
            if blob
            else p0 | p1,
        ],
        "browse": [set(), set(), browse, set(), set(), browse],
        "reap": [
            p0,
            p1,
            {
                "attempts/p3",
                "attempts/p3/a0/MANIFEST",
                "attempts/p3/a1/MANIFEST",
                "attempts/p4",
                "attempts/p4/a0/MANIFEST",
                "attempts/p4/a1/MANIFEST",
            },
            p3,
            p4,
            {
                "attempts/p0",
                "attempts/p0/a0/MANIFEST",
                "attempts/p0/a1/MANIFEST",
                "attempts/p1",
                "attempts/p1/a0/MANIFEST",
                "attempts/p1/a1/MANIFEST",
            },
        ],
    }


@pytest.mark.parametrize(
    ("payload", "ranks_per_node"),
    [
        pytest.param("tree", 2, id="tree"),
        pytest.param("blob", 2, id="blob"),
        pytest.param("tree", 3, id="tree-three-ranks-per-node"),
        pytest.param("blob", 3, id="blob-three-ranks-per-node"),
    ],
)
def test_publish_preparation_primes_the_paths_each_node_touches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str, ranks_per_node: int
) -> None:
    """Before each phase, each node prepares every existing path its ranks touch
    in that phase, as found by an strace census of the scenario."""
    paths = _publish_preparation_paths(monkeypatch, ranks_per_node=ranks_per_node)
    blob = payload == "blob"
    touched = (
        _publish_touches_two_ranks(blob)
        if ranks_per_node == 2
        else _publish_touches_three_ranks(blob)
    )
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        2,
        ranks_per_node=ranks_per_node,
        placement="cross_node",
        evaluators=2,
        browses=1,
        reap=True,
        reap_holder="same_node",
        payload=payload,
        num_files=1 if blob else 2,
    )
    assert codes == [0] * (2 * ranks_per_node), record["error"]
    for phase, ranks in touched.items():
        for rank, names in enumerate(ranks):
            node = rank // ranks_per_node
            listed = {Path(path) for path in paths[node, phase, "list"]}
            primed = listed | {
                Path(path)
                for action in ("stat", "sync", "cold", "warm", "as-is")
                for path in paths[node, phase, action]
            }
            ancestors = {parent for path in primed for parent in path.parents}
            missing = {
                name
                for name in names
                if Path(name) not in primed | ancestors
                and listed.isdisjoint(Path(name).parents)
            }
            assert missing == set(), (phase, rank)


@pytest.mark.parametrize("payload", ["tree", "blob"])
def test_publish_preparation_uses_only_attempts_that_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
) -> None:
    """After a stonewall, evaluate and reap prepare only published attempts.
    Under blob, evaluate prepares the last published attempt, and the `CURRENT` of only
    the publisher that made one."""
    paths = _publish_preparation_paths(monkeypatch)

    def limited(n: int, phase: PhaseSpec, ctx: RunContext) -> Iterator[int]:
        if phase.name == "publish":
            n = {0: 0, 2: 1}[ctx.rank.rank]
        return base.op_range(n, phase, ctx)

    monkeypatch.setattr(swarm_publish, "op_range", limited)
    blob = payload == "blob"
    codes, record = _run_publish_cache(
        tmp_path,
        monkeypatch,
        2,
        placement="cross_node",
        evaluators=2,
        reap=True,
        payload=payload,
        num_files=1 if blob else 2,
        duration_s=5,
    )
    assert codes == [0, 0, 0, 0], record["error"]
    files = _attempt_files("attempts/p2/a0", blob=blob)
    assert [paths[node, "evaluate", "cold"] for node in (0, 1)] == [
        files | ({"attempts/p2/CURRENT"} if blob else set()),
        set(),
    ]
    assert [paths[node, "reap", "stat"] for node in (0, 1)] == [files, files]


@pytest.mark.parametrize(
    ("world", "nodes", "evaluators", "judged"),
    [
        pytest.param(8, 2, 2, {3: [4, 5, 6], 7: [0, 1, 2]}, id="2x4"),
        pytest.param(2, 2, 1, {1: [0]}, id="2x1"),
        # Evaluators sit on 2 of the 3 nodes, so node 0's publishers have both.
        pytest.param(
            12,
            3,
            2,
            {7: [0, 1, 2, 3, 8, 9, 10], 11: [0, 1, 2, 3, 4, 5, 6]},
            id="3x4",
        ),
    ],
)
def test_publish_cross_node_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    nodes: int,
    evaluators: int,
    judged: dict[int, list[int]],
) -> None:
    """Under `cross_node` each evaluator awaits in `publish`, and reads in
    `evaluate`, the attempts of exactly the publishers on other nodes."""
    looks: list[tuple[str, int, int]] = []
    real = swarm_publish.PublishScenario._check_reads

    def check_reads(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        phase: str,
        reads: list[Observation],
        faults: Any,
    ) -> None:
        looks.extend([(o.phase, o.evaluator, o.publisher) for o in reads])
        real(self, ctx, phase, reads, faults)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_check_reads", check_reads)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = {
        "num_files": 2,
        "total_bytes": 4096,
        "attempts": 2,
        "duration_s": None,
        "timeout_s": 5,
        "cache": "as-is",
        "evaluators": evaluators,
    }
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, world, monkeypatch, nodes=nodes, probe=_nfs
    )
    by_phase = {
        phase: {
            e: sorted({p for ph, ev, p in looks if (ph, ev) == (phase, e)})
            for e in sorted({ev for ph, ev, _ in looks if ph == phase})
        }
        for phase in ("publish", "evaluate")
    }
    assert (codes, record["status"], by_phase) == (
        [0] * world,
        "ok",
        {"publish": judged, "evaluate": judged},
    )


def test_browse_counts() -> None:
    published = {(0, 0), (0, 1), (1, 0)}
    walks = [
        Walk(4, [(0, 0), (0, 1), (1, 0)]),
        Walk(4, [(0, 0), (0, 0)]),
    ]
    assert browse_counts(walks, published) == {
        "missed": 2,
        "listed_twice": 1,
        "first": "evaluator r4 browse misses p0/a1",
    }


def test_judge_held_records_each_held_read() -> None:
    """`judge_held` records each held read once as a read of its stage, as it
    judges it: an ESTALE as a `no_estale` violation, the file's bytes as a read
    that holds, another storage error as a read left unread, and other bytes as
    wrong data on any mount, which `no_estale` does not judge."""
    store = Store()
    stale = PropertyCheck(
        store, "reap", "no_estale", frozenset(), frozenset(), "held reads"
    )
    ok = Check(store, "reap", None, frozenset(), frozenset(), "held reads")
    eio = Fault("read", "EIO", "/w/attempts/p0/a1/MANIFEST")
    for path, fault in [
        ("/w/attempts/p0/a0/MANIFEST", None),
        ("/w/attempts/p1/a0/MANIFEST", "ESTALE"),
        ("/w/attempts/p0/a1/MANIFEST", eio),
        ("/w/attempts/p1/a1/MANIFEST", "gave 10 bytes, not the 600 byte receipt"),
    ]:
        judge_held(stale, ok, "evaluator r4", path, fault, "evaluator r4 reap")
    eio_words = "evaluator r4 reap: read of /w/attempts/p0/a1/MANIFEST raised EIO"
    assert [row[3:] for row in store.doc()] == [
        ["judged", "no_estale", "", "files", "", 2, ""],
        ["read", None, "", "held reads", "", 3, ""],
        ["judged", None, "", "files", "", 3, ""],
        [
            "violation",
            "no_estale",
            "",
            "files",
            "",
            1,
            "evaluator r4 read ESTALE from held /w/attempts/p1/a0/MANIFEST",
        ],
        ["unjudged", None, "read EIO", "files", "", 1, eio_words],
        ["unjudged", "no_estale", "read EIO", "files", "", 1, eio_words],
        ["unread", None, "read EIO", "held reads", "", 1, eio_words],
        [
            "wrong",
            None,
            "",
            "files",
            "",
            1,
            (
                "evaluator r4 held /w/attempts/p1/a1/MANIFEST, which gave 10 bytes, "
                "not the 600 byte receipt"
            ),
        ],
    ]


_BROWSE_REAP = {"browses": 2, "missing_lookups": 4, "reap": True}

_real_rmtree = shutil.rmtree
_real_listdir = os.listdir


@pytest.mark.parametrize("code", [errno.ENOTEMPTY, errno.EBUSY])
def test_publish_browse_reap_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    # The reap of p1/a0 gives `code` and leaves it, as an NFS client gives ENOTEMPTY
    # for a directory holding a file it renamed to .nfs<id> because it is still open.
    # Publisher 0 removes all its attempts, so the witness comes from publisher 1.
    def rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
        if str(path).endswith("attempts/p1/a0") and not (ignore_errors or kw):
            raise OSError(code, os.strerror(code), str(path))
        _real_rmtree(path, ignore_errors, **kw)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    codes, record = _run_publish(tmp_path, monkeypatch, 5, **_BROWSE_REAP)
    assert codes == [0] * 5, record["error"]
    # Publishers 0 to 3 make 2 attempts each and evaluator 4 judges all 8. Each walk
    # checks 8 attempts, and reap lists each publisher's directory once per attempt.
    # The removal that did not complete is no op and counts under its errno.
    assert _rows(record) == [
        ("publish", 8, 8 * 4696),
        ("evaluate", 8, 8 * 4696),
        ("browse", 2, 0),
        ("reap", 7, 0),
    ]
    assert [p["errno_counts"] for p in record["phases"]] == [
        {},
        {},
        {},
        {errno.errorcode[code]: 1},
    ]
    # visible_within_timeout judges only the 8 receipts awaited in publish, and
    # the browse and reap listings are raw counts.
    assert _semantics(record) == [
        ("close_to_open", True, 16, 0),
        ("no_estale", True, 8, 0),
        ("visible_within_timeout", False, 8, 0),
    ]
    assert [p["hazards"] for p in record["phases"][:3]] == [None] * 3
    assert record["phases"][3]["hazards"]["leftovers"] == {
        "fallbacks": 0,
        "retries": 0,
        "silly_renamed": 0,
        "enotempty": 1,
        "witness": f"attempts/p1/a0: rmtree met {errno.errorcode[code]}",
    }
    [raw] = (tmp_path / "out").glob("*-swarm")
    docs = {p.name: json.loads(p.read_text()) for p in raw.iterdir()}
    none: dict[str, Any] = {"estale": 0, "faults": {}}
    assert docs == {
        **{f"r{r}-reap.json": {"enotempty": int(r == 1)} for r in range(4)},
        "r4-publish.json": none,
        "r4-evaluate.json": none,
        "r4-browse.json": {"walks": 2, "missed": 0, "listed_twice": 0, "first": None}
        | none,
        "r4-reap.json": {"listed_twice": 0, "first": None} | none,
    }


@pytest.mark.parametrize(
    ("world", "layout", "held", "first"),
    [
        pytest.param(5, {}, "p1", "p1/a0", id="nested"),
        # Directory d1 holds attempt 0 of publisher 1 and attempt 1 of publisher 0,
        # so reap lists it once per round.
        pytest.param(3, {"layout": "wide", "key_dirs": 2}, "d1", "d1/p0-a1", id="wide"),
    ],
)
def test_reap_lists_name_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    layout: dict[str, Any],
    held: str,
    first: str,
) -> None:
    # Listing attempts/<held> gives its first name twice. Each remove from <held>
    # waits for that round's listing, so the listing finds a name to repeat in both
    # rounds.
    listed = threading.Semaphore(0)
    real_list = faults.listed_names

    def listed_names(path: str) -> tuple[list[str], Fault | None]:
        names, fault = real_list(path)
        if not str(path).endswith(f"attempts/{held}") or fault is not None:
            return names, fault
        listed.release()
        return [*names, *sorted(names)[:1]], None

    def rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
        if (
            f"attempts/{held}/" in str(path)
            and not (ignore_errors or kw)
            and os.path.lexists(path)
        ):
            listed.acquire(timeout=HANG_S)
        _real_rmtree(path, ignore_errors, **kw)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    monkeypatch.setattr(swarm_publish, "listed_names", listed_names)
    codes, record = _run_publish(tmp_path, monkeypatch, world, reap=True, **layout)
    assert codes == [0] * world, record["error"]
    # Reap lists <held> once per attempt, both times with a name twice, which is a
    # raw count and no visible_within_timeout violation.
    [raw] = (tmp_path / "out").glob("*-swarm")
    evaluator = world - 1
    assert (
        _semantics(record)[2],
        json.loads((raw / f"r{evaluator}-reap.json").read_text()),
    ) == (
        ("visible_within_timeout", False, 2 * evaluator, 0),
        {
            "listed_twice": 2,
            "first": f"evaluator r{evaluator} reap lists {first} twice",
            "estale": 0,
            "faults": {},
        },
    )


def _slow_rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
    # Delays each reap, so an evaluator that does not wait at the second barrier
    # lists and reads before the remove.
    if not (ignore_errors or kw):
        time.sleep(0.02)
    _real_rmtree(path, ignore_errors, **kw)


def _denied_rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
    if str(path).endswith("attempts/p1/a0") and not (ignore_errors or kw):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    _real_rmtree(path, ignore_errors, **kw)


def _stale_read(fd: int, view: memoryview) -> int:
    # A held read of a removed file gives ESTALE, as on an NFS client other than
    # the remover's.
    if os.readlink(f"/proc/self/fd/{fd}").endswith(" (deleted)"):
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))
    return posix.read_full(fd, view)


def _full_build_tree(src: str, *rest: Any) -> None:
    if src.endswith("src-r1"):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), src)
    workflow.build_tree(src, *rest)


def _flipped_held_read(fd: int, view: memoryview) -> int:
    # A held read of a removed file gives other bytes.
    got = posix.read_full(fd, view)
    if os.readlink(f"/proc/self/fd/{fd}").endswith(" (deleted)"):
        view[0] ^= 0xFF
    return got


def _flipped_read(fd: int, view: memoryview) -> int:
    got = posix.read_full(fd, view)
    view[0] ^= 0xFF
    return got


@pytest.mark.parametrize(
    ("fakes", "world", "kind", "message"),
    [
        pytest.param(
            [(shutil, "rmtree", _denied_rmtree)],
            3,
            "scenario_error",
            "Permission denied",
            id="rmtree_eacces",
        ),
        # Publisher r1 fails setup before the receipt broadcast that the others
        # wait in.
        pytest.param(
            [(swarm_publish, "build_tree", _full_build_tree)],
            3,
            "scenario_error",
            "No space left on device",
            id="setup_enospc",
        ),
        # The slow reap pins the second barrier, which holds the reads until
        # every remove is done.
        pytest.param(
            [
                (swarm_publish, "read_full", _stale_read),
                (shutil, "rmtree", _slow_rmtree),
            ],
            5,
            "verify_mismatch",
            "no_estale violated 8 of 8, first evaluator r4 read ESTALE from held "
            "<w>/attempts/p0/a0/MANIFEST",
            id="held_estale",
        ),
        pytest.param(
            [(swarm_publish, "read_full", _flipped_held_read)],
            5,
            "verify_mismatch",
            "evaluator r4 held <w>/attempts/p0/a0/MANIFEST, which gave 600 bytes, "
            "not the 600 byte receipt",
            id="held_wrong_bytes",
        ),
    ],
)
def test_reap_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fakes: list[tuple[object, str, Callable[..., Any]]],
    world: int,
    kind: str,
    message: str,
) -> None:
    for target, name, fake in fakes:
        monkeypatch.setattr(target, name, fake)
    codes, record = _run_publish(tmp_path, monkeypatch, world, reap=True)
    assert (codes, record["error"]["kind"]) == ([4] * world, kind)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert message.replace("<w>", workdir) in record["error"]["message"]


def _track_reap_opens(
    monkeypatch: pytest.MonkeyPatch, method: str, state: threading.local
) -> dict[int, str]:
    """Record each fd that `open_fd` opens inside `PublishScenario.<method>`, by
    path, and set `state.on` while that method runs."""
    real_open, real_method = (
        faults.open_fd,
        getattr(swarm_publish.PublishScenario, method),
    )
    opened: dict[int, str] = {}

    def open_fd(path: str, flags: int = os.O_RDONLY) -> Any:
        fd = real_open(path, flags)
        if isinstance(fd, int) and getattr(state, "on", False):
            opened[fd] = path
        return fd

    def wrapped(self: swarm_publish.PublishScenario, *args: Any) -> None:
        state.on = True
        try:
            real_method(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "open_fd", open_fd)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, wrapped)
    return opened


def _still_open(opened: dict[int, str]) -> list[str]:
    """Return the path of each fd of `opened` that is still open, closing it."""
    left = []
    for fd, path in opened.items():
        with suppress(OSError):
            os.fstat(fd)
            left.append(path)
            os.close(fd)
    return left


def test_reap_listing_raise_closes_the_held_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In `reap`, evaluator r2's listing between a round's two barriers runs out
    of descriptors while it holds the round's receipts open. The evaluator closes
    the receipts. The run fails with `scenario_error` naming the listing."""
    state = threading.local()
    opened = _track_reap_opens(monkeypatch, "_hold_attempts", state)

    def listed(path: str) -> Any:
        if getattr(state, "on", False):
            later_error("EMFILE", path)
        return faults.listed_names(path)

    monkeypatch.setattr(swarm_publish, "listed_names", listed)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, reap=True)
    attempts = f"{tmp_path}/prism-{record['run_id']}/attempts"
    assert (codes, record["error"]["kind"], _still_open(opened)) == (
        [4] * 3,
        "scenario_error",
        [],
    )
    assert record["error"]["message"].startswith(
        f"open of {attempts}/p0 raised EMFILE: the client ran out of file descriptors"
    ), record["error"]


@pytest.mark.parametrize("method", ["_hold_attempts", "_remove_attempts"])
def test_reap_rank_loss_at_a_step_closes_the_held_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """A rank lost at the agreement of a `reap` round's second step, met by
    evaluator r2 while it holds the round's receipts or by publisher r0 while it
    holds its attempt's `MANIFEST` under `reap_holder=same_node`, leaves no held
    fd open. Every rank meets the loss and runs no `teardown`, so the publishers'
    source trees stay in the temp dir."""
    state = threading.local()
    opened = _track_reap_opens(monkeypatch, method, state)
    real_gather = TcpHubComm.gather
    lost: list[int] = []

    def gather(self: TcpHubComm, obj: Any, *args: Any, **kw: Any) -> Any:
        if getattr(state, "on", False):
            state.met = getattr(state, "met", 0) + 1
            if state.met == 2:
                lost.append(1)
                raise RankLost(1)
        return real_gather(self, obj, *args, **kw)

    monkeypatch.setattr(TcpHubComm, "gather", gather)
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = {**_PUBLISH, "reap": True, "reap_holder": "same_node"}
    _, record = run_ranks(
        "swarm.publish", tmp_path, params, 3, monkeypatch, own_clock=PacedClock
    )
    assert (bool(lost), _still_open(opened), os.listdir(tmp_path / "tmp")) == (
        True,
        [],
        [f"prism-{record['run_id']}"],
    )


@pytest.mark.parametrize(
    ("read", "message"),
    [
        pytest.param(
            _stale_read,
            "no_estale violated 4 of 4, first evaluator r2 read ESTALE from held "
            "<w>/attempts/p0/a0/MANIFEST",
            id="held_estale",
        ),
        pytest.param(
            _flipped_held_read,
            "evaluator r2 held <w>/attempts/p0/a0/MANIFEST, which gave 600 bytes, "
            "not the 600 byte receipt",
            id="held_wrong_bytes",
        ),
    ],
)
def test_held_read_survives_a_failed_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    read: Callable[[int, memoryview], int],
    message: str,
) -> None:
    """A held read that raised ESTALE or gave other bytes in phase `reap` still
    fails the run with `verify_mismatch`, worded from the reads' witnesses, when
    the phase then fails and no verify runs."""
    monkeypatch.setattr(swarm_publish, "read_full", read)
    monkeypatch.setattr(shutil, "rmtree", _slow_rmtree)
    fail_after_phase(monkeypatch, swarm_publish.PublishScenario, "reap")
    codes, record = _run_publish(tmp_path, monkeypatch, 3, reap=True)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * 3,
        "verify_mismatch",
        message.replace("<w>", workdir) + AFTER_PHASE,
    )


@pytest.mark.parametrize("close", [errno.EIO, None], ids=["close-eio", "close-ok"])
def test_failed_reap_keeps_the_held_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: int | None
) -> None:
    # Publisher r1 holds attempts/p1/a0/MANIFEST across its remove, which raises
    # EACCES and fails the step on every rank, and the close of the held fd then
    # raises `close`. The run fails on the remove, and a failed close follows it in
    # the error, counted in the reap check, where no held read was judged.
    monkeypatch.setattr(shutil, "rmtree", _denied_rmtree)
    real_close, real_open = os.close, os.open
    paths: dict[int, str] = {}
    reaping = threading.Event()
    real_reap = swarm_publish.PublishScenario._reap

    def reap(self: swarm_publish.PublishScenario, *args: Any) -> None:
        reaping.set()
        real_reap(self, *args)

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        paths[fd] = str(path)
        return fd

    def close_(fd: int) -> None:
        # Take the path while the fd is still open, since another rank's open may
        # get the same number once it is closed.
        held = paths.pop(fd, "").endswith("attempts/p1/a0/MANIFEST")
        real_close(fd)
        if held and close is not None and reaping.is_set() and _on_rank(1):
            raise OSError(close, os.strerror(close))

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close_)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_reap", reap)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    denied = f"[Errno 13] Permission denied: '{workdir}/attempts/p1/a0'"
    closed = (
        "; rank 1 also failed, io_error: reap faults: close EIO 1, first publisher r1 "
        f"reap p1/a0: close of {workdir}/attempts/p1/a0/MANIFEST raised EIO; 0 of 0 "
        "held reads checked"
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4] * 3,
        "scenario_error",
        1,
        denied if close is None else denied + closed,
    )


@pytest.mark.parametrize("close", [errno.EIO, None], ids=["close-eio", "close-ok"])
def test_failed_reap_keeps_the_evaluators_held_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: int | None
) -> None:
    """Evaluator r2 holds the receipts of p0/a0 and p1/a0 across round 0's
    removals, and publisher r1's remove raises EACCES, which fails the step on
    every rank and ends the rounds, so the evaluator closes both held fds unread.
    The close of the p1/a0 receipt then raises `close`. The run fails on the
    remove, and a failed close follows it in the error, counted in the
    evaluator's reap check, where no held read was judged, and in the
    evaluator's raw doc of reap."""
    monkeypatch.setattr(shutil, "rmtree", _denied_rmtree)
    real_close, real_open = os.close, os.open
    paths: dict[int, str] = {}
    reaping = threading.Event()
    real_reap = swarm_publish.PublishScenario._reap

    def reap(self: swarm_publish.PublishScenario, *args: Any) -> None:
        reaping.set()
        real_reap(self, *args)

    def open_(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        fd = real_open(path, flags, *args, **kwargs)
        paths[fd] = str(path)
        return fd

    def close_(fd: int) -> None:
        # Take the path while the fd is still open, since another rank's open may
        # get the same number once it is closed.
        held = paths.pop(fd, "").endswith("attempts/p1/a0/MANIFEST")
        real_close(fd)
        if held and close is not None and reaping.is_set() and _on_rank(2):
            raise OSError(close, os.strerror(close))

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close_)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_reap", reap)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, reap=True)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    denied = f"[Errno 13] Permission denied: '{workdir}/attempts/p1/a0'"
    closed = (
        "; rank 2 also failed, io_error: reap faults: close EIO 1, first evaluator r2 "
        f"reap p1/a0: close of {workdir}/attempts/p1/a0/MANIFEST raised EIO; 0 of 0 "
        "held reads checked"
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        [4] * 3,
        "scenario_error",
        1,
        denied if close is None else denied + closed,
    )
    want: dict[str, Any] = {"listed_twice": 0, "first": None, "estale": 0}
    if close is None:
        want["faults"] = {}
    else:
        want["faults"] = {"close EIO": 1}
        want["fault_first"] = {
            "close EIO": (
                f"evaluator r2 reap p1/a0: close of {workdir}/attempts/p1/a0/MANIFEST "
                "raised EIO"
            )
        }
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r2-reap.json").read_text()) == want


@pytest.mark.parametrize(
    ("after", "name", "layout", "message", "slept"),
    [
        # Verify tries the removal 6 times, 1 s apart, before it names the entry.
        pytest.param(
            "reap",
            "p0/.nfs0000000000000001",
            {},
            "<w>/attempts/p0/.nfs0000000000000001 is left after reap removed every "
            "attempt",
            [10**9] * 5,
            id="reap_leftover",
            marks=pytest.mark.integration,
        ),
        # Publisher 0's second spread directory, which only a leftover check that
        # lists each of its directories sees.
        pytest.param(
            "reap",
            "d1/p0-a3.staging",
            {"layout": "wide", "key_dirs": 2},
            "<w>/attempts/d1/p0-a3.staging is left after reap removed every attempt",
            [10**9] * 5,
            id="wide_leftover",
            marks=pytest.mark.integration,
        ),
        # The absent name is also left after reap, which verify names after its 6
        # tries.
        pytest.param(
            "evaluate",
            "p0/missing-0",
            {},
            "<w>/attempts/p0/missing-0 succeeded",
            [10**9] * 5,
            id="missing_name_exists",
            marks=pytest.mark.integration,
        ),
        # The second absent name, placed as publisher 0's attempt 1 is.
        pytest.param(
            "evaluate",
            "d1/p0-missing-1",
            {"layout": "wide", "key_dirs": 2},
            "<w>/attempts/d1/p0-missing-1 succeeded",
            [10**9] * 5,
            id="wide_missing_name_exists",
        ),
    ],
)
def test_planted_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after: str,
    name: str,
    layout: dict[str, Any],
    message: str,
    slept: list[int],
) -> None:
    """Its `missing_name_exists`, `reap_leftover`, and `wide_leftover` cases run a
    swarm.publish job and took 1.5 s or more in each of two local 2-CPU runs, so they
    run with the integration tests."""
    # Every rank plants the entry `name` under attempts after its run_phase of
    # `after`, so it is there before the next phase or verify starts. Evaluators
    # do not sleep between passes, so the only sleeps are verify's.
    real = swarm_publish.PublishScenario.run_phase

    def plant(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        real(self, phase, ctx, *rest)
        if phase.name == after:
            (ctx.workdir / "attempts" / name).touch()

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", plant)
    # The browse and reap example of the benchmark page.
    params = {
        **_BROWSE_REAP,
        "evaluators": 1,
        "num_files": 100,
        "total_bytes": "1MiB",
        "size_distribution": "lognormal",
        "attempts": 4,
        "poll_interval_ms": 0,
    }
    sleeps: list[int] = []
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, MonotonicClock(), sleeps.append, **params, **layout
    )
    assert (codes, record["error"]["kind"]) == ([4, 4], "verify_mismatch")
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert message.replace("<w>", workdir) in record["error"]["message"]
    assert sleeps == slept


@pytest.mark.integration
def test_publish_wrong_name_survives_a_failed_aggregation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat of an absent name that succeeded fails the run with
    `verify_mismatch` even when rank 0's judge raises as it records the leftovers
    of phase `reap`, since the browse check recorded the wrong name when it made
    the stat. It runs a swarm.publish job and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    real = swarm_publish.PublishScenario.run_phase

    def plant(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        real(self, phase, ctx, *rest)
        if phase.name == "evaluate":
            (ctx.workdir / "attempts" / "p0/missing-0").touch()

    def broken(**counts: Any) -> Any:
        raise RuntimeError("planted")

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", plant)
    monkeypatch.setattr(swarm_publish, "Leftovers", broken)
    params = {
        **_BROWSE_REAP,
        "evaluators": 1,
        "num_files": 100,
        "total_bytes": "1MiB",
        "attempts": 4,
        "poll_interval_ms": 0,
    }
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, MonotonicClock(), lambda ns: None, **params
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert (codes, record["error"]["kind"]) == ([4, 4], "verify_mismatch")
    assert f"{workdir}/attempts/p0/missing-0 succeeded" in record["error"]["message"]


@pytest.mark.parametrize(
    ("bad", "fix", "message"),
    [
        pytest.param(
            {"reap_holder": "same_node"},
            {"reap": True},
            "reap_holder=same_node needs reap=true, since only phase reap deletes "
            "attempts",
            id="reap_holder",
        ),
        pytest.param(
            {"attempts": 2, "history_attempts": 1, "key_dirs": 4},
            {"key_dirs": 3},
            "key_dirs must be at most attempts plus history_attempts (3), so every "
            "directory holds an attempt",
            id="key_dirs",
        ),
        pytest.param(
            {"payload": "blob"},
            {"num_files": 1},
            "payload=blob writes one file per attempt; set num_files=1 and "
            "total_bytes to the file's size",
            id="blob",
        ),
    ],
)
def test_publish_validation(
    bad: dict[str, Any], fix: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=re.escape(message)):
        swarm_publish.PublishParams(**bad)
    params = swarm_publish.PublishParams(**(bad | fix))
    assert {k: getattr(params, k) for k in bad | fix} == bad | fix


_HOLDING_REAP = {"reap": True, "reap_holder": "same_node"}


def _reap_docs(tmp_path: Path, ranks: range) -> list[dict[str, Any]]:
    [raw] = (tmp_path / "out").glob("*-swarm")
    return [json.loads((raw / f"r{r}-reap.json").read_text()) for r in ranks]


def test_reap_holder_same_node_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Publisher r1 publishes 1 of its 2 attempts, so in reap's second round it has
    # no attempt to hold.
    real_publish = swarm_publish.PublishScenario._publish

    def publish(
        self: swarm_publish.PublishScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        *args: Any,
    ) -> None:
        if ctx.rank.rank == 1:
            phase = dataclasses.replace(phase, iterations=1)
        real_publish(self, phase, ctx, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_publish", publish)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)
    assert codes == [0] * 3, record["error"]
    # Evaluator r2 holds the 3 attempts and each publisher its own, so no_estale
    # checks 6 held reads. A local delete removes a held file, so no delete fails.
    assert _semantics(record)[1] == ("no_estale", True, 6, 0)
    assert _reap_docs(tmp_path, range(2)) == [
        {
            "enotempty": 0,
            "held_reads": held,
            "silly_renamed": 0,
            "leftovers": [],
            "estale": 0,
            "faults": {},
        }
        for held in (2, 1)
    ]


def _mark_reapers(monkeypatch: pytest.MonkeyPatch) -> threading.local:
    """Return a thread-local whose `on` is set in each publisher's thread once its
    phase `reap` starts, so a fake can tell the publisher's calls from an
    evaluator's."""
    reaping = threading.local()
    real_remove = swarm_publish.PublishScenario._remove_attempts

    def remove(self: swarm_publish.PublishScenario, *args: Any) -> None:
        reaping.on = True
        real_remove(self, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_remove_attempts", remove)
    return reaping


def test_reap_holder_hold_lies_between_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The publisher's held open and held read each move the ranks' clock 1 s. They
    # lie outside its delete span (REVIEW.md I3), so no delete lasts 1 s, while the
    # window holds the open of round 0, its read, and the open of round 1, which
    # all come before the last delete.
    clock = SharedClock()
    holding = _mark_reapers(monkeypatch)

    def stepped(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any) -> Any:
            if getattr(holding, "on", False):
                clock.advance(10**9)
            return real(*args)

        return call

    monkeypatch.setattr(swarm_publish, "open_fd", stepped(faults.open_fd))
    monkeypatch.setattr(swarm_publish, "read_full", stepped(posix.read_full))
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, clock, clock.advance, **_HOLDING_REAP
    )
    reap = next(p for p in record["phases"] if p["name"] == "reap")
    within = reap["latency"]["max_ns"] < 10**9
    assert (codes, reap["ops"], within, reap["wall_ns"] >= 3 * 10**9) == (
        [0, 0],
        2,
        True,
        True,
    )


def test_reap_holder_silly_rename_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The deletes of p1/a0 and p1/a1 rename their held MANIFEST to .nfs000001, as
    # an NFS client does, and fail with ENOTEMPTY before they remove the tree's 12
    # directories, so 13 entries are left in each until the publisher's close
    # removes the .nfs file. Verify's first removal leaves the directories, as
    # before the client's background remove, and its first retry removes them.
    removals: list[str] = []
    reaping = _mark_reapers(monkeypatch)
    real_close = os.close

    def close(fd: int) -> None:
        held = os.readlink(f"/proc/self/fd/{fd}")
        real_close(fd)
        if getattr(reaping, "on", False) and held.endswith("/.nfs000001"):
            os.unlink(held)

    def rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
        if re.search(r"attempts/p1/a[01]$", str(path)):
            if not (ignore_errors or kw):
                os.rename(f"{path}/MANIFEST", f"{path}/.nfs000001")
                raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), path)
            removals.append(str(path))
            if removals.count(str(path)) == 1:
                return
        _real_rmtree(path, ignore_errors, **kw)

    monkeypatch.setattr(shutil, "rmtree", rmtree)
    monkeypatch.setattr(os, "close", close)
    sleeps: list[int] = []
    tree = {"num_files": 12, "total_bytes": 12 * 4096, "files_per_dir": 1}
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        3,
        MonotonicClock(),
        sleeps.append,
        **_HOLDING_REAP,
        **tree,
        poll_interval_ms=0,
    )
    assert codes == [0] * 3, record["error"]
    assert (len(removals), sleeps) == (4, [10**9])
    # The held file still reads whole under its new name. Only the .nfs names are
    # silly renames, all of them counted, and the sample keeps the first 10 of
    # the 26 entries.
    assert _reap_docs(tmp_path, range(2))[1:] == [
        {
            "enotempty": 2,
            "held_reads": 2,
            "silly_renamed": 2,
            "leftovers": [
                {"path": "attempts/p1/a0/.nfs000001", "silly_rename": True},
                *(
                    {"path": f"attempts/p1/a0/d{k:04d}", "silly_rename": False}
                    for k in range(9)
                ),
            ],
            "estale": 0,
            "faults": {},
        }
    ]
    # The record sums every publisher's .nfs names, where the sample holds one.
    assert record["phases"][-1]["hazards"]["leftovers"] == {
        "fallbacks": 0,
        "retries": 0,
        "silly_renamed": 2,
        "enotempty": 2,
        "witness": "attempts/p1/a0: rmtree met ENOTEMPTY; first leftover "
        "attempts/p1/a0/.nfs000001",
    }


def _eio_fault(syscall: Syscall, path: str) -> Fault:
    return classify(OSError(errno.EIO, os.strerror(errno.EIO)), syscall, path)


def _stuck_rmtree(path: str | Path, ignore_errors: bool = False, **kw: Any) -> None:
    if str(path).endswith("attempts/p0/a0") and not (ignore_errors or kw):
        raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), str(path))
    _real_rmtree(path, ignore_errors, **kw)


@pytest.mark.parametrize(
    ("fault", "kind", "message"),
    [
        # Publisher r0 and evaluator r2 hold p0/a0, and r0, the lower rank, names
        # the first fault.
        pytest.param(
            "open",
            "io_error",
            "reap faults: open EIO 1, first publisher r0 reap p0/a0: open of "
            "<w>/attempts/p0/a0/MANIFEST raised EIO; 1 of 2 held reads checked; rank 2 "
            "also failed, io_error: reap faults: open EIO 1, first evaluator r2 reap "
            "p0/a0: open of <w>/attempts/p0/a0/MANIFEST raised EIO; 3 of 4 held reads "
            "checked",
            id="held_open_eio",
        ),
        pytest.param(
            "read",
            "io_error",
            "reap faults: read EIO 1, first publisher r0 reap p0/a0: read of "
            "<w>/attempts/p0/a0/MANIFEST raised EIO; 1 of 2 held reads checked; rank 2 "
            "also failed, io_error: reap faults: read EIO 1, first evaluator r2 reap "
            "p0/a0: read of <w>/attempts/p0/a0/MANIFEST raised EIO; 3 of 4 held reads "
            "checked",
            id="held_read_eio",
        ),
        # Only a publisher whose delete failed lists the attempt's own directory.
        pytest.param(
            "listdir",
            "io_error",
            "reap faults: listdir EIO 1, first publisher r0 reap p0/a0: listdir of "
            "<w>/attempts/p0/a0 raised EIO; 2 of 2 held reads checked",
            id="listing_eio",
        ),
        pytest.param(
            "short",
            "verify_mismatch",
            "publisher r0 held <w>/attempts/p0/a0/MANIFEST, which gave 3 bytes, not "
            "the ",
            id="held_short_read",
        ),
        # Every held file in reap gives a byte past the 600 byte receipt, which a
        # read sees only with room for one byte more.
        pytest.param(
            "long",
            "verify_mismatch",
            "publisher r0 held <w>/attempts/p0/a0/MANIFEST, which gave 601 bytes, not "
            "the 600 byte receipt",
            id="held_long_read",
        ),
    ],
)
def test_reap_holder_publisher_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, kind: str, message: str
) -> None:
    # Only reap's calls on attempt 0 of publisher 0 fail, so every earlier read
    # is judged.
    reaping = threading.Event()
    real_reap = swarm_publish.PublishScenario._reap

    def reap(self: swarm_publish.PublishScenario, *args: Any) -> None:
        reaping.set()
        real_reap(self, *args)

    def open_fd(path: str) -> int | Fault:
        if reaping.is_set() and path.endswith("p0/a0/MANIFEST"):
            return _eio_fault("open", path)
        return faults.open_fd(path)

    def read_full(fd: int, view: memoryview) -> int:
        if reaping.is_set():
            path = os.readlink(f"/proc/self/fd/{fd}").removesuffix(" (deleted)")
            if path.endswith("p0/a0/MANIFEST"):
                raise OSError(errno.EIO, os.strerror(errno.EIO), path)
        return posix.read_full(fd, view)

    def listed_names(path: str) -> tuple[list[str], Fault | None]:
        if path.endswith("p0/a0"):
            return [], _eio_fault("listdir", path)
        return faults.listed_names(path)

    def short_read(fd: int, view: memoryview) -> int:
        return posix.read_full(fd, view[:3])

    def long_read(fd: int, view: memoryview) -> int:
        got = posix.read_full(fd, view)
        if not reaping.is_set() or got == len(view):
            return got
        view[got] = ord("\n")
        return got + 1

    fakes: dict[str, list[tuple[object, str, Callable[..., Any]]]] = {
        "open": [(swarm_publish, "open_fd", open_fd)],
        "read": [(swarm_publish, "read_full", read_full)],
        "listdir": [
            (swarm_publish, "listed_names", listed_names),
            (shutil, "rmtree", _stuck_rmtree),
        ],
        "short": [(swarm_publish, "read_full", short_read)],
        "long": [(swarm_publish, "read_full", long_read)],
    }
    monkeypatch.setattr(swarm_publish.PublishScenario, "_reap", reap)
    for target, name, fake in fakes[fault]:
        monkeypatch.setattr(target, name, fake)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)
    stale = next(c for c in record["semantics"] if c["property"] == "no_estale")
    assert (codes, record["error"]["kind"], stale["faults"]) == (
        [4] * 3,
        kind,
        {f"{fault} EIO": 2} if fault in ("open", "read") else {},
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert message.replace("<w>", workdir) in record["error"]["message"]


def _on_rank(rank: int) -> bool:
    """Return whether the calling thread is rank `rank` of `run_ranks`."""
    return threading.current_thread().name == f"rank{rank}"


def _enoent_fault(syscall: Syscall, path: str) -> Fault:
    return classify(OSError(errno.ENOENT, os.strerror(errno.ENOENT)), syscall, path)


@pytest.mark.parametrize(
    ("phase", "call", "params", "message"),
    [
        pytest.param(
            "reap",
            "open",
            {"reap": True},
            "reap faults: open ENOENT 1, first evaluator r2 reap p0/a0: open of "
            "<w>/attempts/p0/a0/MANIFEST raised ENOENT; 3 of 4 held reads checked",
            id="evaluator_open",
        ),
        # Publisher 0 and evaluator 2 both hold p0/a0, and rank 0's open leads.
        pytest.param(
            "reap",
            "open",
            _HOLDING_REAP,
            "reap faults: open ENOENT 1, first publisher r0 reap p0/a0: open of "
            "<w>/attempts/p0/a0/MANIFEST raised ENOENT; 1 of 2 held reads checked; "
            "rank 2 also failed, io_error: reap faults: open ENOENT 1, first "
            "evaluator r2 reap p0/a0: open of <w>/attempts/p0/a0/MANIFEST raised "
            "ENOENT; 3 of 4 held reads checked",
            id="holder_open",
        ),
        pytest.param(
            "browse",
            "listdir",
            {"browses": 1},
            "browse faults: listdir ENOENT 1, first evaluator r2 browse walk 0: "
            "listdir of <w>/attempts/p0 raised ENOENT; 0 of 0 lookups checked",
            id="browse_listdir",
        ),
    ],
)
def test_enoent_of_a_file_that_must_exist_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    call: str,
    params: dict[str, Any],
    message: str,
) -> None:
    # No attempt is removed before the barrier of its reap round, so an ENOENT of
    # a browse walk or of a reap open, which no check judges, is a storage fault,
    # unlike the ENOENT of a receipt that evaluate or a reread finds gone.
    running = threading.Event()
    real_run_phase = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario, spec: PhaseSpec, *args: Any
    ) -> None:
        if spec.name == phase:
            running.set()
        real_run_phase(self, spec, *args)

    def open_fd(path: str) -> int | Fault:
        if running.is_set() and path.endswith("p0/a0/MANIFEST"):
            return _enoent_fault("open", path)
        return faults.open_fd(path)

    def listed_names(path: str) -> tuple[list[str], Fault | None]:
        if running.is_set() and path.endswith("attempts/p0"):
            return [], _enoent_fault("listdir", path)
        return faults.listed_names(path)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    if call == "open":
        monkeypatch.setattr(swarm_publish, "open_fd", open_fd)
    else:
        monkeypatch.setattr(swarm_publish, "listed_names", listed_names)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **params)
    assert (codes, record["error"]["kind"]) == ([4] * 3, "io_error")
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert record["error"]["message"] == message.replace("<w>", workdir)


def test_reap_holds_no_late_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The receipt of p0/a0 never appears to the evaluator, a late receipt that
    # visible_within_timeout counts unpromised. Reap holds only the attempts whose
    # receipt the evaluator saw, so it never meets that ENOENT and the run ends ok.
    # The publisher reads its own receipt back whole.
    def read_whole_and_close(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("p0/a0/MANIFEST") and _on_rank(2):
            return _enoent_fault("open", path), None
        return faults.read_whole_and_close(path)

    def open_fd(path: str) -> int | Fault:
        if path.endswith("p0/a0/MANIFEST") and _on_rank(2):
            return _enoent_fault("open", path)
        return faults.open_fd(path)

    monkeypatch.setattr(swarm_publish, "read_whole_and_close", read_whole_and_close)
    monkeypatch.setattr(swarm_publish, "open_fd", open_fd)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, reap=True, timeout_s=0.5)
    assert (codes, record["error"]) == ([0, 0, 0], None)
    assert _semantics(record) == [
        ("close_to_open", True, 6, 0),
        ("no_estale", True, 3, 0),
        ("visible_within_timeout", False, 4, 1),
    ]
    assert _reap_docs(tmp_path, range(2, 3))[0]["faults"] == {}


def test_attempt_paths_literals() -> None:
    def paths(layout: Layout, key_dirs: int) -> AttemptPaths:
        return AttemptPaths("attempts", layout, key_dirs, (0, 1, 2))

    assert [
        paths("nested", 1).attempt(1, 0),
        paths("wide", 1).attempt(1, 0),
        paths("wide", 2).attempt(1, 0),
        paths("wide", 2).attempt(2, 0),
        paths("nested", 2).attempt(0, 3),
        paths("wide", 2).entry(2, 1, "h1"),
        paths("nested", 2).pointer(0),
        paths("wide", 2).pointer(2),
    ] == [
        "attempts/p1/a0",
        "attempts/p1-a0",
        "attempts/d1/p1-a0",
        "attempts/d0/p2-a0",
        "attempts/p0/d1/a3",
        "attempts/d1/p2-h1",
        "attempts/p0/CURRENT",
        "attempts/p2-CURRENT",
    ]
    assert [
        paths("nested", 2).pointer_text(0, 3),
        paths("wide", 2).pointer_text(1, 0),
    ] == [
        b"p0/d1/a3\n",
        b"d1/p1-a0\n",
    ]


@pytest.mark.parametrize(
    ("layout", "key_dirs", "history", "entries", "listed", "stats"),
    [
        pytest.param(
            "nested",
            1,
            0,
            ["p0/a0", "p0/a1", "p1/a0", "p1/a1"],
            {"": 1, "p0": 3, "p1": 3},
            6,
            id="default",
        ),
        pytest.param(
            "nested",
            2,
            1,
            [
                *("p0/d0/a0", "p0/d0/h0", "p0/d1/a1"),
                *("p1/d0/a1", "p1/d1/a0", "p1/d1/h0"),
            ],
            {"": 1, "p0": 1, "p1": 1, "p0/d0": 2, "p0/d1": 2, "p1/d0": 2, "p1/d1": 2},
            12,
            id="nested_spread",
        ),
        pytest.param(
            "wide",
            2,
            3,
            [
                *("d0/p0-a0", "d0/p0-h0", "d0/p0-h2", "d0/p1-a1", "d0/p1-h1"),
                *("d1/p0-a1", "d1/p0-h1", "d1/p1-a0", "d1/p1-h0", "d1/p1-h2"),
            ],
            {"": 1, "d0": 3, "d1": 3},
            12,
            id="wide",
        ),
    ],
)
def test_publish_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: Layout,
    key_dirs: int,
    history: int,
    entries: list[str],
    listed: dict[str, int],
    stats: int,
) -> None:
    # Evaluator r2 finds every attempt and past attempt by its MANIFEST as reap
    # starts, while the publishers wait for it at reap's first barrier. Its one
    # browse walk lists and stats the store, and its reap lists the directory of
    # attempt n of each publisher in round n.
    found: list[str] = []
    lists: Counter[str] = Counter()
    stated: list[str] = []
    real_run = swarm_publish.PublishScenario.run_phase
    real_verify = swarm_publish.PublishScenario.verify
    # The publishers' leftover listings in verify count in no expected listing.
    verifying = threading.local()

    def run_phase(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        root = ctx.workdir / "attempts"
        if phase.name == "reap" and ctx.rank.rank == 2:
            found.extend(
                str(m.parent.relative_to(root)) for m in root.rglob("MANIFEST")
            )
        real_run(self, phase, ctx, *rest)

    def listed_names(path: str) -> tuple[list[str], Fault | None]:
        if not getattr(verifying, "on", False):
            lists[path.partition("/attempts")[2].lstrip("/")] += 1
        return faults.listed_names(path)

    def verify(self: swarm_publish.PublishScenario, *args: Any) -> Json:
        verifying.on = True
        return real_verify(self, *args)

    def stat_size(path: str) -> int | Fault:
        stated.append(path)
        return faults.stat_size(path)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_publish, "listed_names", listed_names)
    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    monkeypatch.setattr(swarm_publish, "stat_size", stat_size)
    params = {"layout": layout, "key_dirs": key_dirs, "history_attempts": history}
    codes, record = _run_publish(
        tmp_path, monkeypatch, 3, browses=1, reap=True, **params
    )
    assert codes == [0] * 3, record["error"]
    assert (sorted(found), dict(lists), len(stated)) == (entries, listed, stats)
    # Past attempts count in no check, and the walk lists each attempt once.
    assert _semantics(record) == [
        ("close_to_open", True, 8, 0),
        ("no_estale", True, 4, 0),
        ("visible_within_timeout", False, 4, 0),
    ]
    [raw] = (tmp_path / "out").glob("*-swarm")
    docs = {p.name: json.loads(p.read_text()) for p in raw.iterdir()}
    none: dict[str, Any] = {"estale": 0, "faults": {}}
    assert docs == {
        "r0-reap.json": {"enotempty": 0},
        "r1-reap.json": {"enotempty": 0},
        "r2-publish.json": none,
        "r2-evaluate.json": none,
        "r2-browse.json": {"walks": 1, "missed": 0, "listed_twice": 0, "first": None}
        | none,
        "r2-reap.json": {"listed_twice": 0, "first": None} | none,
    }


@pytest.mark.parametrize(
    ("version", "params", "labels"),
    [
        pytest.param(
            5,
            [
                {},
                {
                    "history_attempts": 0,
                    "layout": "nested",
                    "key_dirs": 1,
                    "reap_holder": "evaluator",
                },
                {"layout": "wide", "history_attempts": 164, "key_dirs": 4},
            ],
            [
                "history_attempts=0 key_dirs=1 layout=nested",
                "history_attempts=0 key_dirs=1 layout=nested",
                "history_attempts=164 key_dirs=4 layout=wide",
            ],
            id="v5",
        ),
        pytest.param(
            10,
            [{}, {"payload": "tree"}, {"payload": "blob"}],
            ["payload=tree", "payload=tree", "payload=blob"],
            id="v10",
        ),
    ],
)
def test_publish_added_at_defaults(
    version: int, params: list[dict[str, Any]], labels: list[str]
) -> None:
    records = [
        make_record(
            make_phase([(1, 10**9, 0, 5)], name="browse"),
            scenario="swarm.publish",
            params=p,
            started_at=T0 + timedelta(minutes=minute),
        ).model_copy(update={"scenario_version": version})
        for minute, p in enumerate(params)
    ]
    runs = build_summary(records).runs
    target = "ranks=1 ext4:/mnt/fixture"
    assert [r.cell_label for r in runs] == [
        f"swarm.publish {label} {target}" for label in labels
    ]
    assert runs[0].cell == runs[1].cell != runs[2].cell


def test_pointer_violation_literal() -> None:
    assert [
        pointer_violation([4], r)
        for r in [
            PointerRead(5, 0, 3, None),
            PointerRead(5, 0, 2, None),
            PointerRead(6, 0, None, "CURRENT holds 2 bytes that name no attempt"),
        ]
    ] == [
        None,
        "evaluator r5 refresh p0: CURRENT names a2, last published a3",
        "evaluator r6 refresh p0: CURRENT holds 2 bytes that name no attempt",
    ]


# One 64 KiB file per attempt, whose receipt line `d0000/f00000000 65536 <128 hex>\n`
# holds 151 bytes, and a 6-byte pointer such as `p0/a2\n`, so a publish op writes
# and a refresh reads 65536 + 151 + 6 bytes.
_BLOB = {"payload": "blob", "num_files": 1, "total_bytes": 65536, "attempts": 3}


def _before_evaluate(
    monkeypatch: pytest.MonkeyPatch, plant: Callable[[RunContext], object]
) -> None:
    """Call `plant` with the evaluator's context just before its phase `evaluate`."""
    real = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "evaluate" and self._src is None:
            plant(ctx)
        real(self, phase, ctx, *rest)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)


@pytest.mark.parametrize(
    ("layout", "sep"), [("nested", "/"), ("wide", "-")], ids=["nested", "wide"]
)
def test_blob_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, sep: str
) -> None:
    # Publishers 0 and 1 make 3 attempts each, and evaluator r2 refreshes each
    # publisher 3 times, each refresh reading its last attempt. Reap leaves the
    # pointers behind, `p<p>/CURRENT` under nested and `p<p>-CURRENT` in the shared
    # directory under wide.
    seen: dict[str, Any] = {}

    def look(ctx: RunContext) -> None:
        root = ctx.workdir / "attempts"
        seen["pointers"] = [(root / f"p{p}{sep}CURRENT").read_bytes() for p in (0, 1)]
        seen["reads"] = [
            os.path.relpath(path, root) for path in ctx.read_sets["evaluate"]
        ]

    rereads: Counter[str] = Counter()
    real_read = swarm_publish._read_attempt

    def read_attempt(
        root: str,
        receipt: bytes,
        buf: memoryview,
        capture: swarm_publish._AttemptBuffers | None,
        *rest: Any,
    ) -> None:
        if capture is None:
            rereads[root.rpartition("/attempts/")[2]] += 1
        real_read(root, receipt, buf, capture, *rest)

    _before_evaluate(monkeypatch, look)
    monkeypatch.setattr(swarm_publish, "_read_attempt", read_attempt)
    codes, record = _run_publish(
        tmp_path, monkeypatch, 3, reap=True, layout=layout, **_BLOB
    )
    assert codes == [0] * 3, record["error"]
    assert seen == {
        "pointers": [f"p0{sep}a2\n".encode(), f"p1{sep}a2\n".encode()],
        "reads": [
            *(f"p0{sep}CURRENT", f"p0{sep}a2/MANIFEST", f"p0{sep}a2"),
            *(f"p1{sep}CURRENT", f"p1{sep}a2/MANIFEST", f"p1{sep}a2"),
        ],
    }
    assert _rows(record) == [
        ("publish", 6, 6 * 65693),
        ("evaluate", 6, 6 * 65693),
        ("reap", 6, 0),
    ]
    # The file, the receipt, and the six pointers bound the distinct bytes:
    # 65536 + 151 + 6 * 6.
    assert record["data_pattern"] == "seeded:0; distinct<=65723"
    assert _semantics(record) == [
        ("close_to_open", True, 18, 0),
        ("no_estale", True, 6, 0),
        ("visible_within_timeout", False, 6, 0),
    ]
    # The reads after publish reread each attempt, and each publisher reads each
    # of its attempts back once before reap removes them.
    assert rereads == {
        f"p0{sep}a0": 2,
        f"p0{sep}a1": 2,
        f"p0{sep}a2": 2,
        f"p1{sep}a0": 2,
        f"p1{sep}a1": 2,
        f"p1{sep}a2": 2,
    }


@pytest.mark.parametrize(
    ("plant", "message", "evaluate"),
    [
        pytest.param(
            lambda pointer: pointer.write_bytes(b"p0/a1\n"),
            "close_to_open violated 3 of 24, first evaluator r2 refresh p0: CURRENT "
            "names a1, last published a2",
            (6, 6 * 65693, {}),
            id="stale",
        ),
        pytest.param(
            lambda pointer: pointer.write_bytes(b"p0/a\n"),
            "close_to_open violated 3 of 21, first evaluator r2 refresh p0: CURRENT "
            "holds 5 bytes that name no attempt",
            (3, 3 * 65693, {}),
            id="torn",
        ),
        pytest.param(
            lambda pointer: pointer.write_bytes(b"p0/a3\n"),
            "close_to_open violated 3 of 21, first evaluator r2 refresh p0: CURRENT "
            "holds 6 bytes that name no attempt",
            (3, 3 * 65693, {}),
            id="unpublished",
        ),
        pytest.param(
            lambda pointer: pointer.unlink(),
            "close_to_open violated 3 of 21, first evaluator r2 refresh p0: open of "
            "<w>/attempts/p0/CURRENT raised ENOENT",
            (3, 3 * 65693, {"ENOENT": 3}),
            id="missing",
        ),
    ],
)
def test_blob_pointer_planted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[Path], object],
    message: str,
    evaluate: tuple[int, int, dict[str, int]],
) -> None:
    # Every publish ended before evaluate, so p0's pointer must name a2 whole. A
    # refresh counts the pointer's bytes and those of the attempt it names, and
    # one that found no pointer, or bytes that name no attempt, adds no op.
    # Publisher 0 reads its own pointer back in verify, and its finding leads.
    _before_evaluate(
        monkeypatch, lambda ctx: plant(ctx.workdir / "attempts" / "p0" / "CURRENT")
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    central = message.replace("<w>", workdir)
    own = f"publisher r0 verify p0: {central.partition('refresh p0: ')[2]}"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4, 4],
        "verify_mismatch",
        f"{own}; rank 2 also failed, verify_mismatch: {central}",
    )
    phase = record["phases"][1]
    assert (phase["ops"], phase["bytes"], phase["errno_counts"]) == evaluate


def test_stale_pointer_survives_a_failed_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every refresh of p0 finds its pointer naming a1 after a2 was published, which
    the evaluator judges after the phase's window, and evaluate then fails, so no
    verify runs: the run still fails with `verify_mismatch` from the witnesses."""
    _before_evaluate(
        monkeypatch,
        lambda ctx: (ctx.workdir / "attempts" / "p0" / "CURRENT").write_bytes(
            b"p0/a1\n"
        ),
    )
    fail_after_phase(monkeypatch, swarm_publish.PublishScenario, "evaluate")
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4, 4, 4],
        "verify_mismatch",
        (
            "close_to_open violated 3 of 18, first evaluator r2 refresh p0: CURRENT "
            f"names a1, last published a2{AFTER_PHASE}"
        ),
    )


def _cut_newest_attempt(ctx: RunContext) -> None:
    """Cut the payload file of p0's newest attempt, a2, to half its length."""
    [path] = [
        f
        for f in (ctx.workdir / "attempts" / "p0" / "a2").rglob("*")
        if f.is_file() and f.name != "MANIFEST"
    ]
    os.truncate(path, path.stat().st_size // 2)


@pytest.mark.parametrize("kind", ["EMFILE", "bug"])
@pytest.mark.parametrize(
    ("plant", "first", "fault"),
    [
        pytest.param(
            lambda ctx: (ctx.workdir / "attempts" / "p0" / "CURRENT").write_bytes(
                b"p0/a1\n"
            ),
            "1 of 8, first evaluator r2 refresh p0: CURRENT names a1, last published a2",
            "CURRENT names a1",
            id="stale-pointer",
        ),
        pytest.param(
            _cut_newest_attempt,
            "1 of 8, first evaluator r2 evaluate p0/a2: ",
            "holds 32768 of 65536 bytes",
            id="cut-attempt",
        ),
    ],
)
def test_refresh_fault_survives_the_next_refreshs_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[RunContext], object],
    first: str,
    fault: str,
    kind: str,
) -> None:
    """The evaluator's first refresh of p0 finds its pointer naming a1 after a2 was
    published, or reads a2 with a file cut short, and its read of the next
    `CURRENT` raises inside the phase: the run still fails with
    `verify_mismatch` naming what the first refresh found, the raise after it."""
    _before_evaluate(monkeypatch, plant)
    paths = fail_on_call(
        monkeypatch,
        swarm_publish,
        "read_whole_and_close",
        2,
        kind,
        lambda path: path.endswith("/CURRENT"),
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    message = record["error"]["message"]
    # The 8 checks are the 6 rereads after `publish`, the first `CURRENT` read,
    # and the timed read of its attempt, a1 for a stale pointer or a2 for a cut file.
    assert (codes, record["error"]["kind"]) == ([4, 4, 4], "verify_mismatch")
    assert message.startswith(f"close_to_open violated {first}"), message
    assert message.count(fault) == 1, message
    assert later_words(kind, paths[-1]) in message


@pytest.mark.parametrize(
    ("later", "codes", "kind", "checked"),
    [
        pytest.param(None, [0, 0, 0], None, 24, id="healthy"),
        pytest.param("EMFILE", [4, 4, 4], "scenario_error", 8, id="emfile"),
        pytest.param("bug", [4, 4, 4], "scenario_error", 8, id="bug"),
    ],
)
def test_refresh_keeps_a_clean_read_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    later: str | None,
    codes: list[int],
    kind: str | None,
    checked: int,
) -> None:
    """Evaluator r2 reads the first `CURRENT` and its attempt whole, then the
    second `CURRENT` read raises. The failed run keeps both clean checks.
    With no raise all the refreshes finish and the run passes."""
    publish_before_looks(monkeypatch, 2)
    expected = None
    if later is not None:
        paths = fail_on_call(
            monkeypatch,
            swarm_publish,
            "read_whole_and_close",
            2,
            later,
            lambda path: path.endswith("/CURRENT"),
        )
    got, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    if later == "EMFILE":
        expected = f"open of {paths[-1]} {EMFILE_WORDS}"
    elif later == "bug":
        expected = f"bug while reading {paths[-1]}"
    error = record["error"]
    assert (got, error and error["kind"], error and error["message"]) == (
        codes,
        kind,
        expected,
    )
    assert _semantics(record) == [
        ("close_to_open", True, checked, 0),
        ("visible_within_timeout", False, 6, 0),
    ]


def test_found_missing_name_survives_a_failed_browse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browse's stat of a name that no publisher made succeeds, which is wrong
    data the evaluator witnesses, and browse then fails, so no verify runs: the
    run still fails with `verify_mismatch` naming the stat."""
    real = faults.stat_size

    def stat_size(path: str | Path) -> int | Fault:
        return 0 if str(path).endswith("missing-0") else real(path)

    monkeypatch.setattr(swarm_publish, "stat_size", stat_size)
    fail_after_phase(monkeypatch, swarm_publish.PublishScenario, "browse")
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BROWSE_REAP)
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4, 4, 4], "verify_mismatch")
    assert re.fullmatch(
        rf"a stat of absent {re.escape(tmp_path.as_posix())}/prism-\S+missing-0 "
        rf"succeeded{re.escape(AFTER_PHASE)}",
        message,
    ), message


@pytest.mark.parametrize(
    ("found", "later", "kind"),
    [
        pytest.param(False, None, None, id="healthy"),
        pytest.param(True, None, "verify_mismatch", id="found-only"),
        pytest.param(False, "EMFILE", "scenario_error", id="raise-only"),
        pytest.param(True, "EMFILE", "verify_mismatch", id="found-then-emfile"),
        pytest.param(True, "bug", "verify_mismatch", id="found-then-bug"),
    ],
)
def test_found_missing_name_survives_the_next_lookups_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    found: bool,
    later: str | None,
    kind: str | None,
) -> None:
    """A browse's stat of absent missing-0 succeeds, and the stat of missing-1 in
    the same op raises, as a client out of descriptors or a bug does. The
    evaluator witnessed missing-0 before it looked up missing-1, so the run fails
    with `verify_mismatch`."""
    real = faults.stat_size

    def stat_size(path: str | Path) -> int | Fault:
        if str(path).endswith("missing-0") and found:
            return 0
        if str(path).endswith("missing-1") and later == "EMFILE":
            raise OSError(errno.EMFILE, "Too many open files", str(path))
        if str(path).endswith("missing-1") and later == "bug":
            raise RuntimeError("planted lookup bug")
        return real(path)

    monkeypatch.setattr(swarm_publish, "stat_size", stat_size)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, browses=1, missing_lookups=2)
    error = record["error"]
    assert (None if error is None else error["kind"]) == kind
    if kind == "verify_mismatch":
        assert re.match(r"a stat of absent \S+missing-0 succeeded", error["message"])
    if found and later is not None:
        assert (codes, [p["name"] for p in record["phases"]], record["verify_ns"]) == (
            [4, 4, 4],
            ["publish", "evaluate"],
            None,
        )
    elif not found and later is None:
        assert (codes, [p["name"] for p in record["phases"]]) == (
            [0, 0, 0],
            ["publish", "evaluate", "browse"],
        )
        assert record["verify_ns"] is not None
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.publish.md").read_text()
    assert (
        "If a lookup of an absent name succeeds, the evaluator records wrong data during `browse`."
        in page
    )
    assert "after the checks of every phase are recorded" not in page


def test_blob_pointer_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every read of p0's pointer raises ESTALE, which judges nothing and adds no
    # op, so only p1's three refreshes count, and the checks name the errors they
    # left out.
    real = faults.read_whole_and_close

    def read_whole_and_close(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        if str(path).endswith("p0/CURRENT"):
            return Fault("open", "ESTALE", str(path)), None
        return real(path)

    monkeypatch.setattr(swarm_publish, "read_whole_and_close", read_whole_and_close)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    assert codes == [0] * 3, record["error"]
    phase = record["phases"][1]
    assert (phase["ops"], phase["bytes"], phase["errno_counts"]) == (
        3,
        3 * 65693,
        {"ESTALE": 3},
    )
    assert [
        (s["property"], s["checked"], s["violations"], s["faults"])
        for s in record["semantics"]
    ] == [
        ("close_to_open", 18, 0, {"open ESTALE": 3}),
        ("visible_within_timeout", 6, 0, {}),
    ]


def test_blob_receipt_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # p0's pointer still names a2, whose receipt is gone, so each of its three
    # refreshes adds no op and is judged as an evaluate read that publish saw,
    # and verify's reread of a2 finds the receipt gone too. Publisher 0 reads a2
    # back in verify, and its finding leads.
    _before_evaluate(
        monkeypatch,
        lambda ctx: (ctx.workdir / "attempts" / "p0" / "a2" / "MANIFEST").unlink(),
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    gone = f"open of {workdir}/attempts/p0/a2/MANIFEST raised ENOENT"
    assert (codes, record["error"]["message"]) == (
        [4, 4, 4],
        (
            f"publisher r0 verify p0/a2: {gone}; rank 2 also failed, verify_mismatch: "
            f"close_to_open violated 4 of 24, first evaluator r2 evaluate p0/a2: {gone} "
            "after publish saw the MANIFEST"
        ),
    )
    assert _rows(record)[1] == ("evaluate", 3, 3 * 65693)


def test_blob_timed_read_judges_every_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Zeroing p0's last file fails all three timed refreshes and verify's reread.
    # Publisher 0 reads a2 back in verify, and its finding leads.
    def zero(ctx: RunContext) -> None:
        (ctx.workdir / "attempts/p0/a2/d0000/f00000000").write_bytes(bytes(65536))

    _before_evaluate(monkeypatch, zero)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_BLOB)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    zeroed = f"{workdir}/attempts/p0/a2/d0000/f00000000 differs from its blake2b"
    assert (codes, record["error"]["message"]) == (
        [4, 4, 4],
        (
            f"publisher r0 verify p0/a2: {zeroed}; rank 2 also failed, "
            "verify_mismatch: close_to_open violated 4 of 24, first evaluator r2 "
            f"evaluate p0/a2: {zeroed}"
        ),
    )


_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="no git")
# Each git child takes about 20 ms on the dev host, so the longer checkout runs go
# to the integration step and keep the unit step under 60 s.
_SLOW = pytest.mark.integration

# The params of the benchmark page's first example: 3 experiments on one rank, each
# committing 2 files of 4096 bytes, and no readers.
_CHECKOUT = {
    "readers": 0,
    "experiments_per_rank": 3,
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
}


def _failed_git(
    args: tuple[str, ...],
    stderr: str,
    code: int,
    *,
    held: bool = False,
    message: str | None = None,
) -> child.ChildFailed:
    run = child.ChildRun(
        code,
        b"",
        stderr.encode(),
        resource.struct_rusage((0,) * 16),
        0,
        0,
        0,
        0,
        None,
        None,
    )
    if message is None:
        message = f"git {' '.join(args)} exited {code}"
        if held:
            message += ", and a process it started still holds its output 1 s later"
        elif stderr:
            message += "\n" + stderr.removesuffix("\n")
    return child.ChildFailed(run, message, held=held)


def _before_verify(monkeypatch: pytest.MonkeyPatch, act: Callable[[str], None]) -> None:
    """Call `act` with the hub's `--git-dir` argument between the last phase and
    verify, on rank 0, the rank that checks the hub."""
    real = swarm_checkout.CheckoutScenario.verify

    def verify(
        self: swarm_checkout.CheckoutScenario,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
    ) -> Any:
        if ctx.rank.rank == 0:
            act(f"--git-dir={ctx.workdir}/repo.git")
        return real(self, ctx, params)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "verify", verify)


@pytest.mark.parametrize(
    ("file_size", "sha256"),
    [
        (4096, "346ca7c5ef6d8102a6866ed8d2566bb876318fff748fd7cde0e52c6efec728f5"),
        (268435456, "8104a439fc7d87798eb467269a281a8a00848c3b7e1fd9567c5039c23e075bb7"),
    ],
    ids=["4KiB", "256MiB"],
)
def test_checkout_commit_file_bytes(file_size: int, sha256: str) -> None:
    """A committed file holds the seeded bytes of its size, also at 256 MiB, where
    `randbytes` alone raises `OverflowError` on CPython 3.10 and 3.12."""
    params = swarm_checkout.CheckoutParams(file_size=file_size, files_per_commit=1)
    (data,) = swarm_checkout._commit_files(params, 0, 0)
    assert len(data) == file_size
    assert hashlib.sha256(data).hexdigest() == sha256


@_GIT
@pytest.mark.parametrize(
    ("readers", "windows"),
    [
        # fork and remove run one git command per op, and commit two after the
        # first experiment and three after that: add, commit, and the reset onto
        # the parent. A read op runs one git command, rev-parse.
        pytest.param(0, [[(3, 3), (8, 8), (3, 3)]], marks=pytest.mark.integration),
        (1, [[(3, 3), (8, 8), (0, 0), (3, 3)], [(0, 0), (0, 0), (3, 3), (0, 0)]]),
    ],
)
def test_checkout_window_holds_only_ops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readers: int,
    windows: list[list[tuple[int, int]]],
) -> None:
    """Its `0-windows0` case starts git children and took 1.5 s or more in each of
    two local 2-CPU runs, so it runs with the integration tests."""
    # Each git command, seeded draw, gather, and broadcast advances by 1 s the
    # clock of the rank that runs it, which nothing else moves, so one outside a
    # span lengthens a window past its spans. Each rank is a thread.
    world = len(windows)
    clocks = [FakeClock() for _ in range(world)]
    mine = threading.local()

    def slow(real: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            clocks[mine.rank].advance(10**9)
            return real(*args, **kwargs)

        return call

    monkeypatch.setattr(swarm_checkout, "run_git", slow(workflow.run_git))
    monkeypatch.setattr(random.Random, "randbytes", slow(random.Random.randbytes))
    for cls in (LocalComm, TcpHubComm):
        monkeypatch.setattr(cls, "gather", slow(cls.gather))
        monkeypatch.setattr(cls, "broadcast", slow(cls.broadcast))
    # The ranks share one pid, so their direct-I/O probes would share one file.
    lock = threading.Lock()
    probe = posix.target_info

    def target_info(path: str) -> TargetInfo:
        with lock:
            return probe(path)

    monkeypatch.setattr(coord, "target_info", target_info)
    params = swarm_checkout.CheckoutParams.model_validate(
        {**_CHECKOUT, "readers": readers, "placement": "same_node"}
    )
    port = free_port()
    got: dict[int, list[tuple[int, int]]] = {}
    errors: list[BaseException] = []

    def rank_main(rank: int) -> None:
        mine.rank = rank
        comm: Comm = LocalComm()
        if world > 1:
            comm = TcpHubComm(rank, world, ("127.0.0.1", port), 10.0)
        ctx = _context(tmp_path, rank, world, world, comm=comm, clock=clocks[rank])
        scenario = swarm_checkout.CheckoutScenario()
        try:
            scenario.setup(ctx, params)
            got[rank] = []
            for phase in scenario.phases(params):
                clock = clocks[rank]
                rec = Recorder(
                    clock,
                    rank=rank,
                    name=phase.name,
                    kind=phase.kind,
                    t0_ns=clock.now_ns(),
                )
                scenario.run_phase(phase, ctx, params, rec)
                timed = rec.finish(clock.now_ns())
                assert isinstance(timed.latencies_ns, array)
                span = sum(timed.latencies_ns)
                got[rank].append(((timed.t1_ns - timed.t0_ns) // 10**9, span // 10**9))
                for call in ctx.deferred_calls:
                    call()
                ctx.deferred_calls.clear()
                comm.barrier()
            scenario.verify(ctx, params)
            scenario.release(ctx, params)
            scenario.teardown(ctx, params)
        except BaseException as err:  # noqa: BLE001, the main thread raises it
            errors.append(err)
        finally:
            comm.close()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=HANG_S)
    assert not any(t.is_alive() for t in threads), "a rank hung"
    assert not errors, errors
    assert [got[r] for r in range(world)] == windows


@pytest.mark.integration
@_GIT
def test_checkout_one_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It starts git children and took 1.5 s or more in each of two local 2-CPU runs,
    so it runs with the integration tests."""
    hub: dict[str, bytes] = {}

    def inspect(git_dir: str) -> None:
        hub["count"] = workflow.run_git(git_dir, "rev-list", "--count", "exp/r0-2")
        hub["worktrees"] = workflow.run_git(git_dir, "worktree", "list")

    _before_verify(monkeypatch, inspect)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    assert codes == [0], record["error"]
    assert _rows(record) == [("fork", 3, 0), ("commit", 3, 24576), ("remove", 3, 0)]
    # One experimenter's adds never overlap, so no flock_exclusion check could
    # fail, and the record holds none.
    assert _semantics(record) == []
    # Each experiment commits onto its parent's commit, so exp/r0-2 holds the tree
    # commit and three more, and remove leaves only the bare hub's own entry.
    assert hub["count"] == b"4\n"
    assert len(hub["worktrees"].splitlines()) == 1
    hazards = {p["name"]: p["hazards"] for p in record["phases"]}
    waits = {
        name: (h["lock_wait"]["lock"], h["lock_wait"]["acquisitions"])
        for name, h in hazards.items()
        if h is not None
    }
    assert waits == {
        "fork": ("flock lock of hub.lock", 3),
        "remove": ("flock lock of hub.lock", 3),
    }
    assert (hazards["fork"]["leftovers"], hazards["remove"]["leftovers"]) == (
        None,
        {
            "fallbacks": 0,
            "retries": 0,
            "silly_renamed": 0,
            "enotempty": 0,
            "witness": None,
        },
    )


def test_remove_leftovers() -> None:
    # Rank 1 fell back once but sampled nothing, so rank 2's first sample is the
    # witness.
    samples = [
        [],
        [],
        [
            {"path": "exp/r2-0/agents", "silly_rename": False},
            {"path": "exp/r2-0/agents/.nfs01", "silly_rename": True},
        ],
    ]
    assert remove_leftovers([0, 1, 2], [0, 0, 3], samples) == Leftovers(
        fallbacks=3,
        retries=3,
        silly_renamed=1,
        enotempty=0,
        witness="r2 exp/r2-0/agents left after git worktree remove",
    )
    assert remove_leftovers([0], [0], [[]]) == Leftovers(
        fallbacks=0, retries=0, silly_renamed=0, enotempty=0, witness=None
    )


@_GIT
def test_checkout_lock_wait_splits_at_the_lock_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another holder keeps hub.lock for 50 ms after the experimenter's lock call,
    # so the add waits at least that long before its hold begins.
    real_fork = swarm_checkout.CheckoutScenario._fork

    def fork(self: swarm_checkout.CheckoutScenario, *args: Any) -> None:
        fd = os.open(f"{self._workdir}/hub.lock", os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX)
        call = self._flock.call

        def lock(lock_fd: int, op: int, path: str) -> Fault | None:
            monkeypatch.setattr(self._flock, "call", call)
            threading.Timer(0.05, os.close, (fd,)).start()
            return call(lock_fd, op, path)

        monkeypatch.setattr(self._flock, "call", lock)
        real_fork(self, *args)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "_fork", fork)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 1, monkeypatch)
    assert codes == [0], record["error"]
    got = record["phases"][0]["hazards"]["lock_wait"]
    assert (got["acquisitions"], got["wait_max_ns"] >= 5 * 10**7) == (1, True)
    assert (
        got["wait_max_ns"] + got["hold_max_ns"]
        == record["phases"][0]["latency"]["max_ns"]
    )


@pytest.mark.parametrize(
    ("scenario", "world", "params"),
    [
        pytest.param("swarm.state", 2, _STATE, id="state"),
        pytest.param("swarm.sqlite", 2, {"placement": "same_node"}, id="sqlite"),
        pytest.param(
            "swarm.checkout",
            1,
            _CHECKOUT,
            id="checkout",
            marks=[_GIT, pytest.mark.integration],
        ),
    ],
)
def test_teardown_closes_setup_fds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    world: int,
    params: dict[str, Any],
) -> None:
    """Its `checkout` case starts git children and took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    # Setup opens lock fds (state, checkout) or a connection (sqlite) that stay open
    # across phases. The ranks are threads of this process, so its fd table shows
    # any that teardown left open.
    codes, _ = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    left = []
    for fd in os.listdir("/proc/self/fd"):
        # The fd that listdir itself used is gone by now.
        with suppress(FileNotFoundError):
            if (link := os.readlink(f"/proc/self/fd/{fd}")).startswith(str(tmp_path)):
                left.append(link)
    assert (codes, left) == ([0] * world, [])


@pytest.mark.parametrize("close_eio", [False, True], ids=["healthy", "eio"])
def test_state_sigterm_keeps_only_the_rank_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_eio: bool
) -> None:
    """SIGTERM stops rank 1 as its first phase starts. Release closes both lock
    files. The record keeps only the rank loss even if the first close fails."""
    closes = sigterm_rank1(
        monkeypatch,
        swarm_state.StateScenario,
        lambda path, _: "/state/" in path and path.endswith(".lock"),
        close_eio,
    )
    params = {
        "duration_s": None,
        "ops_per_rank": 1,
        "placement": "same_node",
        "keys": 2,
    }
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"], record["teardown"], len(closes)) == (
        [4, 143],
        {"kind": "rank_lost", "message": "lost rank 1", "rank": 1, "capability": None},
        "failed",
        2,
    )


def _stale_ref(git_dir: str) -> None:
    workflow.run_git(git_dir, "update-ref", "refs/heads/exp/r0-2", "exp/r0-1")


@_GIT
@pytest.mark.parametrize("bad_ref", [False, True])
def test_checkout_removes_a_failed_run_directory_after_saving_the_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_ref: bool,
) -> None:
    real = runner.remove_tree
    at_remove: list[tuple[str, str | None]] = []

    def remove_tree(path: str | Path) -> None:
        root = Path(path)
        if root.parent == tmp_path and root.name.startswith("prism-swarm.checkout-"):
            [saved] = (tmp_path / "out").glob("*.json")
            record = json.loads(saved.read_text())
            error = record["error"]
            at_remove.append((record["teardown"], error and error["kind"]))
        real(path)

    def replace_ref(git_dir: str) -> None:
        workflow.run_git(git_dir, "update-ref", "refs/heads/exp/r0-1", "exp/r0-0")

    if bad_ref:
        _before_verify(monkeypatch, replace_ref)
    monkeypatch.setattr(runner, "remove_tree", remove_tree)
    codes, record = run_ranks(
        "swarm.checkout",
        tmp_path,
        {**_CHECKOUT, "experiments_per_rank": 2},
        1,
        monkeypatch,
    )
    assert not (tmp_path / f"prism-{record['run_id']}").exists()
    if bad_ref:
        assert (codes, record["error"]["kind"], at_remove) == (
            [4],
            "verify_mismatch",
            [("done", "verify_mismatch")],
        )
        assert record["error"]["message"].startswith("branch exp/r0-1 of ")
    else:
        assert (codes, record["error"], at_remove) == ([0], None, [("pending", None)])
    spec = (ROOT / "docs/benchmarks/figures/story/spec/swarm.checkout.json").read_text()
    assert (
        "After a failed run, the runner saves the final record before attempting to remove the run directory."
        in spec
    )
    assert (
        "Teardown then closes each hub.lock fd, and the runner removes the run directory."
        not in spec
    )


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("world", "nodes", "placement", "commits", "reads"),
    [(4, 2, "cross_node", 3, 2), (2, 1, "same_node", 1, 1)],
)
def test_checkout_read_phase_checks_only_assigned_commits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    world: int,
    nodes: int,
    placement: str,
    commits: int,
    reads: int,
) -> None:
    codes, record = run_ranks(
        "swarm.checkout",
        tmp_path,
        {**_CHECKOUT, "experiments_per_rank": 1, "readers": 1, "placement": placement},
        world,
        monkeypatch,
        nodes=nodes,
        probe=_nfs if nodes == 2 else posix.target_info,
    )
    assert (codes, record["error"]) == ([0] * world, None)
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [
        ("fork", commits),
        ("commit", commits),
        ("read", reads),
        ("remove", commits),
    ]
    [check] = [c for c in record["semantics"] if c["property"] == "close_to_open"]
    assert (check["checked"], check["violations"]) == (reads, 0)
    docs = ROOT / "docs/benchmarks"
    story = (docs / "figures/story/spec/swarm.checkout.json").read_text()
    assert "a reader checks the commits assigned to it" in story
    assert "Read: the reader checks its assigned commits" in story
    assert "the reader checks each commit" not in story
    assert "a reader on another node checks each commit" not in story
    explainer = json.loads((docs / "figure/swarm.checkout/explain.json").read_text())
    assert (
        "Experimenter ranks fork, commit, and remove git worktrees of one shared bare "
        "repository under one flock, while reader ranks on other nodes read the commits "
        "assigned to them back as a training job would."
    ) in explainer["one_liner"]
    assert "read each commit back" not in explainer["one_liner"]


_CHECKOUT_CACHE = {
    **_CHECKOUT,
    "experiments_per_rank": 2,
    "readers": 1,
    "placement": "cross_node",
    "duration_s": None,
}
_CachePaths = dict[tuple[int, str], list[Path]]


def _checkout_preparation(
    target: Path,
    monkeypatch: pytest.MonkeyPatch,
    nodes: int,
    *,
    params: Mapping[str, object] = _CHECKOUT_CACHE,
    pack_refs: bool = False,
    drop_templates: bool = False,
) -> tuple[_CachePaths, _CachePaths, dict[str, set[Path]], dict[str, Any]]:
    listed: _CachePaths = defaultdict(list)
    statted: _CachePaths = defaultdict(list)
    seed_objects: dict[str, set[Path]] = {}
    state = threading.local()
    real_prepare = runner._prepare_node_cache
    real_listing = runner._listing
    real_stats = runner._stat_sizes
    real_share = swarm_checkout.CheckoutScenario._share_commits
    real_seed = swarm_checkout.CheckoutScenario._seed_hub

    def prepare(
        layout: runner._JobLayout,
        ctx: RunContext,
        custody: runner._Custody,
        prepare_cache: runner.PrepareCache,
        own: PhaseSpec | None,
        step: runner._Outcome,
    ) -> CacheInfo | None:
        assert own is not None
        state.phase = own.name
        state.workdir = ctx.workdir
        if own.name == "fork" and ctx.rank.rank == 0:
            objects = ctx.workdir / "repo.git/objects"
            seed_objects["fork"] = {
                p.relative_to(ctx.workdir) for p in objects.rglob("*") if p.is_file()
            }
            oids = (
                workflow.run_git(
                    f"--git-dir={ctx.workdir}/repo.git",
                    "rev-parse",
                    "main",
                    "main^{tree}",
                    "main:d0000",
                )
                .decode()
                .splitlines()
            )
            seed_objects["commit"] = {
                Path("repo.git/objects", oid[:2], oid[2:]) for oid in oids
            }
        return real_prepare(layout, ctx, custody, prepare_cache, own, step)

    def node_phase() -> tuple[int, str]:
        rank = int(threading.current_thread().name.removeprefix("rank"))
        return rank // 2, state.phase

    def listing(path: str) -> list[runner._Listed] | OSError:
        listed[node_phase()].append(Path(path).relative_to(state.workdir))
        return real_listing(path)

    def stats(
        paths: Sequence[str],
    ) -> tuple[list[int | None], str | None, dict[str, str]]:
        statted[node_phase()].extend(Path(p).relative_to(state.workdir) for p in paths)
        return real_stats(paths)

    def share_commits(
        self: swarm_checkout.CheckoutScenario, ctx: RunContext, readers: int
    ) -> None:
        # Wait for the experimenters to finish committing before packing their refs.
        ctx.comm.barrier()
        if ctx.rank.rank == 3:
            workflow.run_git(f"--git-dir={ctx.workdir}/repo.git", "pack-refs", "--all")
        real_share(self, ctx, readers)

    def seed_hub(
        self: swarm_checkout.CheckoutScenario,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
    ) -> None:
        real_seed(self, ctx, params)
        if ctx.rank.rank == 0:
            shutil.rmtree(ctx.workdir / "repo.git/hooks")
            shutil.rmtree(ctx.workdir / "repo.git/info")

    target.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(runner, "pmap", lambda fn, xs: [fn(x) for x in xs])
        patch.setattr(runner, "_prepare_node_cache", prepare)
        patch.setattr(runner, "_listing", listing)
        patch.setattr(runner, "_stat_sizes", stats)
        if pack_refs:
            patch.setattr(
                swarm_checkout.CheckoutScenario, "_share_commits", share_commits
            )
        if drop_templates:
            patch.setattr(swarm_checkout.CheckoutScenario, "_seed_hub", seed_hub)
        codes, record = run_ranks(
            "swarm.checkout",
            target,
            params,
            2 * nodes,
            patch,
            nodes=nodes,
            probe=_nfs,
        )
    assert (codes, record["status"], record["error"]) == ([0] * (2 * nodes), "ok", None)
    assert [p["name"] for p in record["phases"]] == ["fork", "commit", "read", "remove"]
    return listed, statted, seed_objects, record


def _checkout_roots_and_named_files(
    listed: list[Path], statted: list[Path]
) -> tuple[set[str], set[str]]:
    dirs = set(listed)
    roots = {str(p) for p in dirs if p == p.parent or p.parent not in dirs}
    files = {str(p) for p in statted if p.parent not in dirs}
    return roots, files


@_GIT
@_SLOW
def test_checkout_preparation_counts_per_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From 2 nodes to 4, node 0's preparation grows only in the two shared
    trees of `remove`. Its four- and eight-rank jobs start git children and took
    4.4 s or more in each of two local 2-CPU runs."""
    counts: dict[int, dict[str, tuple[int, int]]] = {}
    for nodes in (2, 4):
        listed, statted, _, _ = _checkout_preparation(
            tmp_path / f"target-{nodes}", monkeypatch, nodes
        )
        for node in range(nodes):
            reader_node = nodes - 1
            local = range(2 * node, min(2 * node + 2, 2 * nodes - 1))
            experiments = {f"r{e}-{n}" for e in local for n in (0, 1)}
            trees = {f"exp/{name}" for name in experiments}
            reads = (
                {f"r{e}-{n}" for e in range(2 * reader_node) for n in (0, 1)}
                if node == reader_node
                else set()
            )
            roots = {
                "fork": {"repo.git"},
                "commit": {
                    *trees,
                    *(f"repo.git/worktrees/{name}" for name in experiments),
                    "repo.git/objects",
                    "repo.git/hooks",
                    "repo.git/logs",
                    "repo.git/refs/tags",
                },
                "read": {"repo.git/refs/tags", "repo.git/objects/info"}
                if node == reader_node
                else set(),
                "remove": {
                    *trees,
                    "repo.git/worktrees",
                    "repo.git/refs",
                    "repo.git/objects/info",
                },
            }
            files = {
                "fork": {"hub.lock"},
                "commit": {
                    *(f"repo.git/refs/heads/exp/{name}" for name in experiments),
                    "repo.git/config",
                    "repo.git/info/exclude",
                },
                "read": {
                    *(f"exp/{name}/agents/l{j}" for name in reads for j in (0, 1)),
                    *(f"repo.git/refs/heads/exp/{name}" for name in reads),
                    "repo.git/config",
                    "repo.git/HEAD",
                }
                if node == reader_node
                else set(),
                "remove": {"hub.lock", "repo.git/config", "repo.git/HEAD"},
            }
            for phase, names in roots.items():
                found_roots, found_files = _checkout_roots_and_named_files(
                    listed[node, phase], statted[node, phase]
                )
                assert found_roots == names, (nodes, node, phase)
                assert found_files == files[phase], (nodes, node, phase)

        remove_dirs = listed[0, "remove"]
        remove_files = statted[0, "remove"]
        counts[nodes] = {
            phase: (len(listed[0, phase]), len(statted[0, phase]))
            for phase in ("fork", "commit")
        }
        for root in ("exp", "repo.git/worktrees", "repo.git/refs"):
            counts[nodes][root] = (
                sum(p.is_relative_to(root) for p in remove_dirs),
                sum(p.is_relative_to(root) for p in remove_files),
            )
        all_experiments = {f"r{e}-{n}" for e in range(2 * nodes - 1) for n in (0, 1)}
        assert {
            str(p) for p in remove_files if p.is_relative_to("repo.git/worktrees")
        } == {
            f"repo.git/worktrees/{name}/{file}"
            for name in all_experiments
            for file in (
                "COMMIT_EDITMSG",
                "HEAD",
                "ORIG_HEAD",
                "commondir",
                "gitdir",
                "index",
                "logs/HEAD",
            )
        }
        assert {str(p) for p in remove_files if p.is_relative_to("repo.git/refs")} == {
            "repo.git/refs/heads/main",
            *(f"repo.git/refs/heads/exp/{name}" for name in all_experiments),
        }

    for phase in ("fork", "commit"):
        assert counts[2][phase] == counts[4][phase], phase
    assert counts[2]["exp"] == counts[4]["exp"] == (12, 52)
    assert (counts[2]["repo.git/worktrees"], counts[2]["repo.git/refs"]) == (
        (19, 42),
        (4, 7),
    )
    assert (counts[4]["repo.git/worktrees"], counts[4]["repo.git/refs"]) == (
        (43, 98),
        (4, 15),
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("templates", [True, False], ids=["templates", "no_templates"])
def test_checkout_preparation_primes_the_paths_each_node_touches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, templates: bool
) -> None:
    """The expected files and directories existed before each phase. An strace
    census on git 2.53 saw the phase's ops and git children touch them, counting
    every directory each lookup passes through. With templates, the four-rank
    job starts git children and took 1.2 s or more in each of two local 2-CPU runs.
    The no-templates case checks that residency stays known without git's template
    files and took 1.48 s or more in each of two local 2-CPU runs."""
    listed, statted, seed_objects, record = _checkout_preparation(
        tmp_path / "target", monkeypatch, 2, drop_templates=not templates
    )
    worktree = (
        "exp/r{r}-{n}/.git",
        *(f"exp/r{{r}}-{{n}}/d0000/f{k:08d}" for k in range(10)),
    )
    admin = tuple(
        f"repo.git/worktrees/r{{r}}-{{n}}/{file}"
        for file in ("HEAD", "ORIG_HEAD", "commondir", "gitdir", "index", "logs/HEAD")
    )
    files = tuple(f"exp/r{{r}}-{{n}}/agents/l{j}" for j in (0, 1))
    ref = "repo.git/refs/heads/exp/r{r}-{n}"
    hub = ("repo.git/config", "repo.git/HEAD")
    exclude = ("repo.git/info/exclude",) if templates else ()
    hooks = ("repo.git/hooks",) if templates else ()
    shared = {
        "fork": (*hub, "repo.git/refs/heads/main", *exclude, "hub.lock"),
        "commit": (
            "repo.git/config",
            *exclude,
            *hooks,
            "repo.git/logs",
            "repo.git/logs/refs",
            "repo.git/logs/refs/heads",
            "repo.git/refs/tags",
        ),
        "read": (),
        "remove": (
            *hub,
            "repo.git/refs/heads/main",
            "repo.git/objects",
            "hub.lock",
            *(
                template.format(r=e, n=n)
                for e in (0, 1, 2)
                for n in (0, 1)
                for template in (
                    ref,
                    "repo.git/worktrees/r{r}-{n}/HEAD",
                    "repo.git/worktrees/r{r}-{n}/commondir",
                    "repo.git/worktrees/r{r}-{n}/gitdir",
                )
            ),
        ),
    }
    owned = {
        "fork": (),
        "commit": (*worktree, *admin, ref),
        "read": (),
        "remove": (*worktree, *admin, *files),
    }
    reader = {
        "read": (
            *hub,
            "repo.git/objects",
            "repo.git/refs/tags",
            *(
                p.format(r=e, n=n)
                for e in (0, 1)
                for n in (0, 1)
                for p in (*files, ref)
            ),
        ),
    }
    for node, ranks in enumerate(((0, 1), (2,))):
        for phase, common in shared.items():
            touched = {
                *map(Path, common),
                *seed_objects.get(phase, ()),
                *(
                    Path(p.format(r=r, n=n))
                    for r in ranks
                    for n in (0, 1)
                    for p in owned[phase]
                ),
            }
            if node == 1:
                touched.update(map(Path, reader.get(phase, ())))
            paths = set(listed[node, phase]) | set(statted[node, phase])
            primed = paths | {parent for path in paths for parent in path.parents}
            assert sorted(touched - primed) == [], (node, phase)
    if not templates:
        for phase in record["phases"]:
            assert phase["cache"]["residency_unknown"] is None, phase["name"]


@_GIT
@_SLOW
def test_checkout_preparation_names_only_forked_and_committed_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With three planned experiments per experimenter, the round-robin deal
    gives each reader one committed experiment and two uncommitted ones after a
    1 ns stonewall. The four-rank job starts git children and took 2.28 s or more
    in each of two local 2-CPU runs."""
    params = {
        **_CHECKOUT_CACHE,
        "readers": 2,
        "experiments_per_rank": 3,
        "duration_s": 1e-9,
    }
    listed, statted, _, record = _checkout_preparation(
        tmp_path / "target", monkeypatch, 2, params=params
    )
    assert {p["name"]: p["ops"] for p in record["phases"]} == {
        "fork": 2,
        "commit": 2,
        "read": 2,
        "remove": 2,
    }
    expected = {
        (0, "fork"): ({"repo.git"}, {"hub.lock"}),
        (0, "commit"): (
            {
                "exp/r0-0",
                "exp/r1-0",
                "repo.git/worktrees/r0-0",
                "repo.git/worktrees/r1-0",
                "repo.git/objects",
                "repo.git/hooks",
                "repo.git/logs",
                "repo.git/refs/tags",
            },
            {
                "repo.git/refs/heads/exp/r0-0",
                "repo.git/refs/heads/exp/r1-0",
                "repo.git/config",
                "repo.git/info/exclude",
            },
        ),
        (0, "read"): (set(), set()),
        (0, "remove"): (
            {
                "exp/r0-0",
                "exp/r1-0",
                "repo.git/worktrees",
                "repo.git/refs",
                "repo.git/objects/info",
            },
            {"hub.lock", "repo.git/config", "repo.git/HEAD"},
        ),
        (1, "fork"): (set(), set()),
        (1, "commit"): (set(), set()),
        (1, "read"): (
            {"repo.git/refs/tags", "repo.git/objects/info"},
            {
                "exp/r0-0/agents/l0",
                "exp/r0-0/agents/l1",
                "exp/r1-0/agents/l0",
                "exp/r1-0/agents/l1",
                "repo.git/refs/heads/exp/r0-0",
                "repo.git/refs/heads/exp/r1-0",
                "repo.git/config",
                "repo.git/HEAD",
            },
        ),
        (1, "remove"): (set(), set()),
    }
    for key, paths in expected.items():
        assert _checkout_roots_and_named_files(listed[key], statted[key]) == paths, key
    assert {
        str(p) for p in listed[0, "remove"] if p.parent == Path("repo.git/worktrees")
    } == {
        "repo.git/worktrees/r0-0",
        "repo.git/worktrees/r1-0",
    }
    assert {
        str(p) for p in statted[0, "remove"] if p.is_relative_to("repo.git/refs")
    } == {
        "repo.git/refs/heads/main",
        "repo.git/refs/heads/exp/r0-0",
        "repo.git/refs/heads/exp/r1-0",
    }


@_GIT
@_SLOW
def test_checkout_preparation_names_uncommitted_forks_before_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cutting commit to its first op leaves one uncommitted worktree per
    experimenter for remove. The four-rank job starts git children and took
    1.15 s or more in each of two local 2-CPU runs."""

    def op_range(n: int, phase: PhaseSpec, ctx: RunContext) -> Iterator[int]:
        return base.op_range(1 if phase.name == "commit" else n, phase, ctx)

    monkeypatch.setattr(swarm_checkout, "op_range", op_range)
    listed, statted, _, record = _checkout_preparation(
        tmp_path / "target", monkeypatch, 2
    )
    assert {p["name"]: p["ops"] for p in record["phases"]} == {
        "fork": 6,
        "commit": 3,
        "read": 2,
        "remove": 6,
    }
    commit_roots = {
        "repo.git/objects",
        "repo.git/hooks",
        "repo.git/logs",
        "repo.git/refs/tags",
    }
    commit_files = {"repo.git/config", "repo.git/info/exclude"}
    remove_roots = {"repo.git/worktrees", "repo.git/refs", "repo.git/objects/info"}
    remove_files = {"hub.lock", "repo.git/config", "repo.git/HEAD"}
    expected = {
        (0, "commit"): (
            {
                *commit_roots,
                "exp/r0-0",
                "exp/r0-1",
                "exp/r1-0",
                "exp/r1-1",
                "repo.git/worktrees/r0-0",
                "repo.git/worktrees/r0-1",
                "repo.git/worktrees/r1-0",
                "repo.git/worktrees/r1-1",
            },
            {
                *commit_files,
                "repo.git/refs/heads/exp/r0-0",
                "repo.git/refs/heads/exp/r0-1",
                "repo.git/refs/heads/exp/r1-0",
                "repo.git/refs/heads/exp/r1-1",
            },
        ),
        (0, "read"): (set(), set()),
        (0, "remove"): (
            {*remove_roots, "exp/r0-0", "exp/r0-1", "exp/r1-0", "exp/r1-1"},
            remove_files,
        ),
        (1, "commit"): (
            {
                *commit_roots,
                "exp/r2-0",
                "exp/r2-1",
                "repo.git/worktrees/r2-0",
                "repo.git/worktrees/r2-1",
            },
            {
                *commit_files,
                "repo.git/refs/heads/exp/r2-0",
                "repo.git/refs/heads/exp/r2-1",
            },
        ),
        (1, "read"): (
            {"repo.git/refs/tags", "repo.git/objects/info"},
            {
                "exp/r0-0/agents/l0",
                "exp/r0-0/agents/l1",
                "exp/r1-0/agents/l0",
                "exp/r1-0/agents/l1",
                "repo.git/refs/heads/exp/r0-0",
                "repo.git/refs/heads/exp/r1-0",
                "repo.git/config",
                "repo.git/HEAD",
            },
        ),
        (1, "remove"): ({*remove_roots, "exp/r2-0", "exp/r2-1"}, remove_files),
    }
    for key, paths in expected.items():
        assert _checkout_roots_and_named_files(listed[key], statted[key]) == paths, key
    for node in (0, 1):
        assert {
            str(p)
            for p in listed[node, "remove"]
            if p.parent == Path("repo.git/worktrees")
        } == {
            "repo.git/worktrees/r0-0",
            "repo.git/worktrees/r0-1",
            "repo.git/worktrees/r1-0",
            "repo.git/worktrees/r1-1",
            "repo.git/worktrees/r2-0",
            "repo.git/worktrees/r2-1",
        }, node
        assert {
            str(p) for p in statted[node, "remove"] if p.is_relative_to("repo.git/refs")
        } == {
            "repo.git/refs/heads/main",
            "repo.git/refs/heads/exp/r0-0",
            "repo.git/refs/heads/exp/r0-1",
            "repo.git/refs/heads/exp/r1-0",
            "repo.git/refs/heads/exp/r1-1",
            "repo.git/refs/heads/exp/r2-0",
            "repo.git/refs/heads/exp/r2-1",
        }, node


@_GIT
@_SLOW
@pytest.mark.parametrize("refs", ["loose", "packed", "stat_error"])
def test_checkout_read_preparation_with_packed_refs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refs: Literal["loose", "packed", "stat_error"],
) -> None:
    """Packing refs after commit counts each loose ref it removed as missing, and read
    succeeds. The loose and packed cases start git children and took 1.0 s or more in
    each of two local 2-CPU runs. The stat_error case checks that read and remove keep
    the stat error and took 1.53 s or more in each of two local 2-CPU runs."""
    real_stat = os.stat

    def stat(path: Any, **kwargs: Any) -> os.stat_result:
        if not isinstance(path, int) and os.fsdecode(path).endswith(
            "/repo.git/packed-refs"
        ):
            raise OSError(errno.EIO, os.strerror(errno.EIO), os.fspath(path))
        return real_stat(path, **kwargs)

    if refs == "stat_error":
        monkeypatch.setattr(os, "stat", stat)
    _, statted, _, record = _checkout_preparation(
        tmp_path / "target", monkeypatch, 2, pack_refs=refs == "packed"
    )
    [read] = [p for p in record["phases"] if p["name"] == "read"]
    assert read["ops"] == 4
    cache = read["cache"]
    packed = Path("repo.git/packed-refs")
    if refs == "loose":
        assert cache["residency_before_pct"] is not None
        assert cache["residency_unknown"] is None
        assert all(packed not in paths for paths in statted.values())
        return
    hub = tmp_path / "target" / f"prism-{record['run_id']}" / "repo.git"
    if refs == "packed":
        assert cache["residency_before_pct"] is not None
        assert cache["residency_unknown"] is None
        assert (cache["missing"], cache["missing_first"]) == (
            4,
            f"stat of {hub}/refs/heads/exp/r0-0 raised ENOENT",
        )
    else:
        unknown = f"stat of {hub}/packed-refs raised EIO"
        [remove] = [p for p in record["phases"] if p["name"] == "remove"]
        assert remove["cache"]["residency_unknown"] == unknown
        assert (cache["residency_before_pct"], cache["residency_unknown"]) == (
            None,
            unknown,
        )
    assert packed in statted[1, "read"]
    assert packed in statted[0, "remove"]
    assert packed in statted[1, "remove"]


def _drop_commit(git_dir: str) -> None:
    commit = workflow.run_git(git_dir, "rev-parse", "exp/r0-2").decode().strip()
    os.unlink(f"{git_dir.removeprefix('--git-dir=')}/objects/{commit[:2]}/{commit[2:]}")


def _dangling_ref(git_dir: str) -> None:
    # A branch outside exp/ that names no object, so every committed file still
    # reads whole and only git fsck finds the hub broken.
    Path(git_dir.removeprefix("--git-dir="), "refs/heads/zz").write_text(
        "1" * 40 + "\n"
    )


@_GIT
@pytest.mark.parametrize(
    ("plant", "message"),
    [
        pytest.param(
            _stale_ref,
            "branch exp/r0-2 of <w>/repo.git names ",
            id="stale_ref",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            _drop_commit,
            "exp/r0-2:agents/l0 in <w>/repo.git is missing, not its 4096 seeded bytes",
            id="missing_commit",
            marks=_SLOW,
        ),
        pytest.param(
            _dangling_ref,
            "git fsck --connectivity-only of <w>/repo.git failed: error: "
            "refs/heads/zz: invalid sha1 pointer ",
            id="dangling_ref",
            marks=_SLOW,
        ),
    ],
)
def test_checkout_bad_hub(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plant: Callable[[str], None],
    message: str,
) -> None:
    """Its `stale_ref` case runs swarm.checkout, starts git children, and took 1.5 s
    or more in each of two local 2-CPU runs, so it runs with the integration tests."""
    # At 2 ranks rank 1 learns of rank 0's finding, or it would wait alone.
    _before_verify(monkeypatch, plant)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 2, monkeypatch)
    assert (codes, record["error"]["kind"]) == ([4, 4], "verify_mismatch")
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    assert record["error"]["message"].startswith(message.replace("<w>", workdir))


@_GIT
@_SLOW
def test_checkout_bad_hub_survives_a_loss_at_the_checks_broadcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 finds branch exp/r0-2 naming another commit than the one recorded,
    and the broadcast of the runner's verify agreement then meets rank 1, lost
    there. The record keeps the branch as `verify_mismatch`, with the loss
    after it. Its two ranks' git children take about 3 s, so it runs in the
    integration step."""

    def stale(self: Any, ctx: RunContext) -> None:
        _stale_ref(f"--git-dir={ctx.workdir}/repo.git")

    lose_after_verify(monkeypatch, swarm_checkout.CheckoutScenario, stale, at=1)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 2, monkeypatch)
    hub = re.escape(f"{tmp_path}/prism-{record['run_id']}/repo.git")
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4],
        "verify_mismatch",
        0,
    )
    assert re.fullmatch(
        rf"branch exp/r0-2 of {hub} names [0-9a-f]{{40}}, recorded [0-9a-f]{{40}}; "
        "rank 1 also failed, rank_lost: lost rank 1",
        record["error"]["message"],
    ), record["error"]


def _flip_first_written(real: Callable[..., int]) -> Callable[..., int]:
    def write_full(fd: int, view: memoryview) -> int:
        return real(fd, memoryview(bytes([view[0] ^ 1]) + view[1:]))

    return write_full


def _stage_only_l0(real: Callable[..., bytes]) -> Callable[..., bytes]:
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if args[-2:] == ("add", "agents"):
            args = (*args[:-1], "agents/l0")
        return real(*args, **kwargs)

    return run_git


def _fail_cat_file(real: Callable[..., bytes]) -> Callable[..., bytes]:
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "cat-file" in args:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, "git cat-file exited 128\nfatal: planted"
            )
        return real(*args, **kwargs)

    return run_git


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("name", "plant", "world", "kind", "message", "checks"),
    [
        pytest.param(
            "write_full",
            _flip_first_written,
            1,
            "verify_mismatch",
            "exp/r0-0:agents/l0 in <w>/repo.git is 4096 other bytes, not its 4096 "
            "seeded bytes",
            [],
            id="flipped_byte",
        ),
        pytest.param(
            "run_git",
            _stage_only_l0,
            2,
            "verify_mismatch",
            "exp/r1-0:agents/l1 in <w>/repo.git is missing, not its 4096 seeded bytes",
            [("flock_exclusion", True, 6, 0)],
            id="missing_file",
        ),
        pytest.param(
            "run_git",
            _fail_cat_file,
            2,
            "scenario_error",
            "git cat-file exited 128\nfatal: planted",
            [("flock_exclusion", True, 6, 0)],
            id="failed_read",
        ),
    ],
)
def test_checkout_checks_committed_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    plant: Callable[[Callable[..., Any]], Callable[..., Any]],
    world: int,
    kind: str,
    message: str,
    checks: list[tuple[str, bool, int, int]],
) -> None:
    """Each case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    # With no readers only the writer can catch a file git committed wrong, and
    # the last rank plants the fault so a writer other than rank 0 reports it.
    # Only two experimenters' adds can overlap, so only they record flock_exclusion.
    mine = threading.local()
    real_setup = swarm_checkout.CheckoutScenario.setup

    def setup(
        self: swarm_checkout.CheckoutScenario,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
    ) -> None:
        mine.planted = ctx.rank.rank == world - 1
        real_setup(self, ctx, params)

    real = getattr(swarm_checkout, name)
    planted = plant(real)

    def call(*args: Any, **kwargs: Any) -> Any:
        return (planted if mine.planted else real)(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "setup", setup)
    monkeypatch.setattr(swarm_checkout, name, call)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, world, monkeypatch)
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * world,
        kind,
        message.replace("<w>", f"{tmp_path}/prism-{record['run_id']}"),
    )
    assert _semantics(record) == checks


def _flip_first_blob(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with the first
    content byte of its first answer flipped."""
    at = out.index(b"\n") + 1
    return out[:at] + bytes([out[at] ^ 1]) + out[at + 1 :]


def _replace_first(out: bytes, answer: bytes) -> bytes:
    """Return the `git cat-file --batch` reply `out` with its first answer
    replaced by `answer`."""
    header = out[: out.index(b"\n")]
    return answer + out[len(header) + 1 + int(header.split()[2]) + 1 :]


def _first_missing(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with its first
    answer replaced by git's answer for an object it does not find."""
    return _replace_first(out, asked.split(b"\n")[0] + b" missing\n")


def _misnamed_missing(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with its first
    answer replaced by a missing answer for an object that was not asked for."""
    return _replace_first(out, b"nope missing\n")


def _tab_in_type(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with a tab in
    the type of its first answer, where git writes none."""
    return out.replace(b" blob ", b" bl\tob ", 1)


def _garbage_type(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with the first
    content byte of its first answer flipped and its type `garbage`, which no
    git object has."""
    return _flip_first_blob(asked, out).replace(b" blob ", b" garbage ", 1)


def _padded_size(asked: bytes, out: bytes) -> bytes:
    """Return `out`, the `git cat-file --batch` reply to `asked`, with the first
    content byte of its first answer flipped and its size written with a leading
    zero, as git never writes it."""
    return _flip_first_blob(asked, out).replace(b" blob 4096\n", b" blob 04096\n", 1)


def _wrong_tip(asked: bytes, out: bytes) -> bytes:
    """Return `out`, a `git for-each-ref` listing of one branch, with the branch
    naming the object id of forty 1s."""
    return out.split(b" ")[0] + b" " + b"1" * 40 + b"\n"


def _no_object_id(asked: bytes, out: bytes) -> bytes:
    """Return a `git for-each-ref` listing whose one line names no object id."""
    return b"exp/r0-0 not-an-object-id\n"


def _nul_in_name(asked: bytes, out: bytes) -> bytes:
    """Return `out`, a `git for-each-ref` listing of one branch, after a line
    whose ref name holds a NUL, which git never lists, and with the branch naming
    the object id of forty 1s."""
    return b"refs/heads/exp/\x00 " + out.split()[1] + b"\n" + _wrong_tip(asked, out)


def _listed_twice(asked: bytes, out: bytes) -> bytes:
    """Return `out`, a `git for-each-ref` listing of one branch, with the branch
    listed again naming the object id of forty 1s."""
    return out + _wrong_tip(asked, out)


def _missing_blob(asked: bytes, out: bytes) -> bytes:
    """Return the line that `git fsck` writes for a missing blob."""
    return b"missing blob " + b"a" * 40 + b"\n"


def _cut_missing_blob(asked: bytes, out: bytes) -> bytes:
    """Return the line that `git fsck` writes for a missing blob, cut before its
    newline."""
    return _missing_blob(asked, out)[:-1]


# A process the stand-in leaves holds its output past the drain bound, 0.1 s here.
_OUTPUT_HELD = "exited 0, and a process it started still holds its output 0.1 s later"


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("call", "script", "edit", "kind", "message"),
    [
        pytest.param(
            "cat-file",
            "head -c 4200; kill -TERM $$",
            None,
            "scenario_error",
            "sh -c 'head -c 4200; kill -TERM $$' exited -15",
            id="batch-killed",
        ),
        pytest.param(
            "cat-file",
            "cat; sleep 5 &",
            None,
            "scenario_error",
            f"sh -c 'cat; sleep 5 &' {_OUTPUT_HELD}",
            id="batch-held",
        ),
        pytest.param(
            "cat-file",
            "cat; sleep 5 &",
            _flip_first_blob,
            "verify_mismatch",
            "exp/r0-0:agents/l0 in <hub> is 4096 other bytes, not its 4096 seeded "
            "bytes; rank 0 also failed, scenario_error: sh -c 'cat; sleep 5 &' "
            f"{_OUTPUT_HELD}",
            id="wrong-blob-held",
        ),
        pytest.param(
            "cat-file",
            "cat; sleep 5 &",
            _first_missing,
            "verify_mismatch",
            "exp/r0-0:agents/l0 in <hub> is missing, not its 4096 seeded bytes; "
            "rank 0 also failed, scenario_error: sh -c 'cat; sleep 5 &' "
            f"{_OUTPUT_HELD}",
            id="missing-held",
        ),
        pytest.param(
            "cat-file",
            "cat; sleep 5 &",
            _misnamed_missing,
            "scenario_error",
            f"sh -c 'cat; sleep 5 &' {_OUTPUT_HELD}",
            id="misnamed-missing-held",
        ),
        pytest.param(
            "cat-file",
            "cat; kill -TERM $$",
            _tab_in_type,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="tab-in-type-killed",
        ),
        pytest.param(
            "cat-file",
            "cat; kill -TERM $$",
            _flip_first_blob,
            "verify_mismatch",
            "exp/r0-0:agents/l0 in <hub> is 4096 other bytes, not its 4096 seeded "
            "bytes; rank 0 also failed, scenario_error: sh -c 'cat; kill -TERM $$' "
            "exited -15",
            id="wrong-blob-killed",
        ),
        pytest.param(
            "cat-file",
            "cat; kill -TERM $$",
            _garbage_type,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="garbage-type-killed",
        ),
        pytest.param(
            "cat-file",
            "cat; kill -TERM $$",
            _padded_size,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="padded-size-killed",
        ),
        pytest.param(
            "for-each-ref",
            "cat; kill -TERM $$",
            _wrong_tip,
            "verify_mismatch",
            f"branch exp/r0-0 of <hub> names {'1' * 40}, recorded <tip>; rank 0 also "
            "failed, scenario_error: sh -c 'cat; kill -TERM $$' exited -15",
            id="wrong-tip-killed",
        ),
        pytest.param(
            "for-each-ref",
            "cat; kill -TERM $$",
            _no_object_id,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="no-object-id-killed",
        ),
        pytest.param(
            "for-each-ref",
            "cat; kill -TERM $$",
            _nul_in_name,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="nul-in-name-killed",
        ),
        pytest.param(
            "for-each-ref",
            "cat; kill -TERM $$",
            _listed_twice,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="listed-twice-killed",
        ),
        pytest.param(
            "for-each-ref",
            "sleep 5 &",
            None,
            "scenario_error",
            f"sh -c 'sleep 5 &' {_OUTPUT_HELD}",
            id="listing-blank-held",
        ),
        pytest.param(
            "fsck",
            "kill -TERM $$",
            None,
            "scenario_error",
            "sh -c 'kill -TERM $$' exited -15",
            id="fsck-killed",
        ),
        pytest.param(
            "fsck",
            "sleep 5 & exit 2",
            None,
            "verify_mismatch",
            "git fsck --connectivity-only of <hub> failed: no stderr; rank 0 also "
            "failed, scenario_error: sh -c 'sleep 5 & exit 2' exited 2, and a process "
            "it started still holds its output 0.1 s later",
            id="fsck-damage-held",
        ),
        pytest.param(
            "fsck",
            "exit 2",
            None,
            "verify_mismatch",
            "git fsck --connectivity-only of <hub> failed: no stderr",
            id="fsck-damage",
        ),
        pytest.param(
            "fsck",
            'echo "fatal: unable to access config" >&2; exit 128',
            None,
            "scenario_error",
            "sh -c 'echo \"fatal: unable to access config\" >&2; exit 128' exited "
            "128\nfatal: unable to access config",
            id="fsck-fatal",
        ),
        pytest.param(
            "fsck",
            "cat; kill -TERM $$",
            _missing_blob,
            "verify_mismatch",
            "git fsck --connectivity-only of <hub> failed: no stderr; rank 0 also "
            "failed, scenario_error: sh -c 'cat; kill -TERM $$' exited -15",
            id="fsck-missing-killed",
        ),
        pytest.param(
            "fsck",
            "cat; kill -TERM $$",
            _cut_missing_blob,
            "scenario_error",
            "sh -c 'cat; kill -TERM $$' exited -15",
            id="fsck-cut-missing-killed",
        ),
    ],
)
def test_checkout_judges_a_failed_git_by_its_whole_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    script: str,
    edit: Callable[[bytes, bytes], bytes] | None,
    kind: str,
    message: str,
) -> None:
    """A git child of verify that fails after it starts fails the run with
    `scenario_error`, unless a whole answer it wrote first shows a wrong file or
    branch, or fsck reports damage, by an exit code from 1 to 127 or a whole
    missing object line. Then the record leads with `verify_mismatch`, followed
    by the child's `scenario_error` unless fsck's damage code was its only
    failure. The child is a stand-in that writes git's own reply, through `edit`
    when given, and ends by `script`: an exit, a kill, or a process that it
    leaves holding its output, as a git that a descendant outlives. A cut or
    blank answer, one that git does not form, and a whole one that matches prove
    nothing. Each case runs swarm.checkout with its git children, about 2 s, so
    it runs in the integration step."""
    monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    replies: list[bytes] = []

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        out = workflow.run_git(*args, stdin=stdin)
        if call not in args:
            return out
        replies.append(out)
        reply = out if edit is None else edit(stdin, out)
        env = {"PATH": os.environ["PATH"]}
        return child.run_child(["sh", "-c", script], env, stdin=reply).stdout

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 1, monkeypatch)
    message = message.replace("<hub>", f"{tmp_path}/prism-{record['run_id']}/repo.git")
    if "<tip>" in message:
        message = message.replace("<tip>", replies[0].split()[1].decode())
    assert (codes, record["error"]) == ([4], _error(message, kind))


@_GIT
@_SLOW
def test_checkout_judges_the_hub_after_a_failed_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's `git cat-file --batch` that a signal ends after one whole answer
    leaves the hub judged too, so a branch that names another commit fails the
    run with `verify_mismatch`, followed by the batch's `scenario_error`. The
    branch moves onto `main` just before verify, and the batch is a stand-in
    that writes git's own reply cut after its first answer and then kills
    itself. It runs swarm.checkout with its git children, about 2 s, so it runs
    in the integration step."""
    tips: list[str] = []

    def move(git_dir: str) -> None:
        listed = workflow.run_git(git_dir, "rev-parse", "main", "exp/r0-0")
        tips.extend(listed.decode().split())
        workflow.run_git(git_dir, "update-ref", "refs/heads/exp/r0-0", "main")

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        out = workflow.run_git(*args, stdin=stdin)
        if "cat-file" not in args:
            return out
        argv = ["sh", "-c", "head -c 4200; kill -TERM $$"]
        return child.run_child(argv, {"PATH": os.environ["PATH"]}, stdin=out).stdout

    _before_verify(monkeypatch, move)
    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 1, monkeypatch)
    main, recorded = tips
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    message = (
        f"branch exp/r0-0 of {hub} names {main}, recorded {recorded}; rank 0 also "
        "failed, scenario_error: sh -c 'head -c 4200; kill -TERM $$' exited -15"
    )
    assert (codes, record["error"]) == ([4], _error(message, "verify_mismatch"))


_HELD_GIT = 'git "$@"; s=$?; sleep 5 & exit $s'
_NO_REPO = 'printf "fatal: not a git repository: %s\\n" "${1#--git-dir=}" >&2; exit 128'
_UNKNOWN_REVISION = (
    "fatal: ambiguous argument 'exp/r0-0': unknown revision or path not in the "
    "working tree."
)
_UNKNOWN_REVISION_LINES = (
    f"cat >&2 <<'EOF'\n{_UNKNOWN_REVISION}\n"
    "Use '--' to separate paths from revisions, like this:\n"
    "'git <command> [<revision>...] -- [<file>...]'\nEOF\n"
)
_UNKNOWN_REVISION_SCRIPT = _UNKNOWN_REVISION_LINES + "exit 128"
_UNKNOWN_REVISION_HELD = _UNKNOWN_REVISION_LINES + "sleep 5 & exit 128"
_UNKNOWN_REVISION_KILLED = _UNKNOWN_REVISION_LINES + "kill -TERM $$"


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("leaf", "script", "branch", "probe", "kind", "message", "checks"),
    [
        pytest.param(
            "",
            _UNKNOWN_REVISION_HELD,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            f"sh -c {shlex.quote(_UNKNOWN_REVISION_HELD)} sh --git-dir=<hub> "
            "rev-parse exp/r0-0 exited 128, and a process it started still holds "
            "its output 0.1 s later",
            [("close_to_open", False, 0, 0)],
            id="missing-ref-held",
        ),
        pytest.param(
            "",
            _UNKNOWN_REVISION_KILLED,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            f"sh -c {shlex.quote(_UNKNOWN_REVISION_KILLED)} sh --git-dir=<hub> "
            f"rev-parse exp/r0-0 exited -15\n{_UNKNOWN_REVISION}\n"
            "Use '--' to separate paths from revisions, like this:\n"
            "'git <command> [<revision>...] -- [<file>...]'",
            [("close_to_open", False, 0, 0)],
            id="unknown-revision-killed",
        ),
        pytest.param(
            "",
            f"echo {'1' * 40}; kill -TERM $$",
            "exp/r0-0",
            posix.target_info,
            "verify_mismatch",
            f"close_to_open violated 1 of 1, first reader r1 read 0 saw tip "
            f"{'1' * 40}, recorded <tip>; rank 1 also failed, scenario_error: sh -c "
            f"'echo {'1' * 40}; kill -TERM $$' sh --git-dir=<hub> rev-parse exp/r0-0 "
            "exited -15",
            [("close_to_open", True, 1, 1)],
            id="wrong-tip-killed",
        ),
        pytest.param(
            "",
            _HELD_GIT,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            "sh -c 'git \"$@\"; s=$?; sleep 5 & exit $s' sh --git-dir=<hub> "
            "rev-parse exp/r0-0 exited 0, and a process it started still holds "
            "its output 0.1 s later",
            [("close_to_open", False, 0, 0)],
            id="tip-held",
        ),
        pytest.param(
            "unknown revision",
            _HELD_GIT,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            "sh -c 'git \"$@\"; s=$?; sleep 5 & exit $s' sh '--git-dir=<hub>' "
            "rev-parse exp/r0-0 exited 0, and a process it started still holds "
            "its output 0.1 s later",
            [("close_to_open", False, 0, 0)],
            id="tip-held-under-unknown-revision",
        ),
        pytest.param(
            "",
            _NO_REPO,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            f"sh -c '{_NO_REPO}' sh --git-dir=<hub> rev-parse exp/r0-0 exited 128\n"
            "fatal: not a git repository: <hub>",
            [("close_to_open", False, 0, 0)],
            id="no-repo",
        ),
        pytest.param(
            "unknown revision",
            _NO_REPO,
            "exp/r0-0",
            _nocto,
            "scenario_error",
            f"sh -c '{_NO_REPO}' sh '--git-dir=<hub>' rev-parse exp/r0-0 exited "
            "128\nfatal: not a git repository: <hub>",
            [("close_to_open", False, 0, 0)],
            id="no-repo-under-unknown-revision",
        ),
    ],
)
def test_checkout_judges_a_failed_rev_parse_by_its_whole_reply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leaf: str,
    script: str,
    branch: str,
    probe: Callable[[str], TargetInfo],
    kind: str,
    message: str,
    checks: list[tuple[str, bool, int, int]],
) -> None:
    """The reader's `git rev-parse` that fails after it starts fails the run once
    `close_to_open` counts a whole tip it wrote first. A wrong tip on a local
    mount, where `close_to_open` is promised, leads with `verify_mismatch`. Under
    nocto, a `rev-parse` that a signal ended after an unknown revision or whose output
    a process that git started still holds fails with `scenario_error`, and
    so does an error of git that names no unknown revision, also when the
    target's path holds the words. The child is a
    stand-in that runs git on `branch`, prints a tip, prints git's three
    unknown-revision lines while the loose ref for `branch` exists, or prints
    git's error for a path that is no repository, and ends by `script`. The
    target is `leaf` under the test's directory. Each case runs two ranks with
    their git children, about 2 s, so it runs in the integration step."""
    monkeypatch.setattr(child, "_DRAIN_S", 0.1)
    tips: list[bytes] = []

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        out = workflow.run_git(*args, stdin=stdin)
        if "rev-parse" not in args or "-C" in args:
            return out
        tips.append(out)
        if script.startswith(_UNKNOWN_REVISION_LINES):
            hub = Path(args[0].removeprefix("--git-dir="))
            assert (hub / "refs/heads" / branch).is_file()
        argv = ["sh", "-c", script, "sh", *args[:-1], branch]
        env = {"PATH": os.environ["PATH"], **GIT_ENV}
        return child.run_child(argv, env).stdout

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    params |= {"readers": 1, "placement": "same_node"}
    target = tmp_path / leaf
    target.mkdir(exist_ok=True)
    codes, record = run_ranks(
        "swarm.checkout", target, params, 2, monkeypatch, probe=probe
    )
    message = message.replace("<hub>", f"{target}/prism-{record['run_id']}/repo.git")
    message = message.replace("<tip>", tips[0].decode().strip())
    assert (codes, record["error"]) == ([4, 4], _error(message, kind, rank=1))
    assert _semantics(record) == checks


def _unknown_checkout_ref(
    monkeypatch: pytest.MonkeyPatch, ref_errno: int | None
) -> tuple[list[tuple[str, str]], list[str]]:
    """Make rev-parse of exp/r0-0 report an unknown revision and its ref's
    lstat raise `ref_errno` when set. Keep each ref and tip git read and each
    lstat of the ref."""
    refs: list[tuple[str, str]] = []
    lookups: list[str] = []
    real_lstat = os.lstat

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        out = workflow.run_git(*args, stdin=stdin)
        if args[1:] != ("rev-parse", "exp/r0-0"):
            return out
        ref = f"{args[0].removeprefix('--git-dir=')}/refs/heads/exp/r0-0"
        refs.append((ref, out.decode().strip()))
        argv = ["sh", "-c", _UNKNOWN_REVISION_SCRIPT, "sh", *args]
        return child.run_child(argv, {"PATH": os.environ["PATH"], **GIT_ENV}).stdout

    def lstat(path: Any, *, dir_fd: int | None = None) -> os.stat_result:
        if refs and (ref := os.fspath(path)) == refs[-1][0]:
            lookups.append(ref)
            if ref_errno is not None:
                raise OSError(ref_errno, os.strerror(ref_errno), path)
        return real_lstat(path, dir_fd=dir_fd)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    monkeypatch.setattr(os, "lstat", lstat)
    return refs, lookups


def _present_ref_message(hub: str) -> str:
    ref = f"{hub}/refs/heads/exp/r0-0"
    command = f"sh -c {shlex.quote(_UNKNOWN_REVISION_SCRIPT)} sh --git-dir={hub}"
    return (
        f"{command} rev-parse exp/r0-0 exited 128\n{_UNKNOWN_REVISION}\n"
        "Use '--' to separate paths from revisions, like this:\n"
        f"'git <command> [<revision>...] -- [<file>...]'; {ref} exists"
    )


_REF_EIO = (
    "read faults: lstat EIO 1, first reader r1 exp/r0-0 ref: "
    "lstat of {ref} raised EIO; {count} of {count} reads checked"
)


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("probe", "promised", "ref_errno", "read_raises"),
    [
        pytest.param(posix.target_info, True, None, False, id="present-local"),
        pytest.param(_nocto, False, None, False, id="present-nocto"),
        pytest.param(posix.target_info, True, errno.EIO, False, id="eio"),
        pytest.param(posix.target_info, True, None, True, id="present-after-raise"),
        pytest.param(_nocto, False, None, True, id="present-after-raise-nocto"),
        pytest.param(posix.target_info, True, errno.EIO, True, id="eio-after-raise"),
        pytest.param(
            posix.target_info, True, errno.EMFILE, True, id="emfile-after-raise"
        ),
    ],
)
def test_checkout_unknown_revision_requires_a_missing_ref(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[str], TargetInfo],
    promised: bool,
    ref_errno: int | None,
    read_raises: bool,
) -> None:
    """An unknown revision with an existing or unreadable ref counts no read.
    The ref lookup still runs if reading a file raised. Git's error for a found
    ref and any lookup error follow the file's error.
    Each case runs two ranks with their git children, about 2 s."""
    refs, lookups = _unknown_checkout_ref(monkeypatch, ref_errno)

    def read(path: Path, *chunks: list[bytes]) -> Any:
        if path.name == "l0" and threading.current_thread().name == "rank1":
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted file read failure")
        return read_whole_and_close(path, *chunks)

    if read_raises:
        monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {**_CHECKOUT, "experiments_per_rank": 1, "readers": 1}
    params["placement"] = "same_node"
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=probe
    )

    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    ref = f"{hub}/refs/heads/exp/r0-0"
    assert [path for path, _ in refs] == lookups == [ref]
    if read_raises:
        message = "planted file read failure"
        if ref_errno is None:
            message += f"; also failed, scenario_error: {_present_ref_message(hub)}"
        elif ref_errno == errno.EIO:
            fault = _REF_EIO.format(ref=ref, count=0)
            message += f"; rank 1 also failed, io_error: {fault}"
        elif ref_errno == errno.EMFILE:
            message += f"; also failed, scenario_error: lstat of {ref} {EMFILE_WORDS}"
        error = _error(message, rank=1)
    elif ref_errno == errno.EIO:
        error = _error(_REF_EIO.format(ref=ref, count=0), "io_error", rank=1)
    else:
        error = _error(_present_ref_message(hub), rank=1)
    assert (codes, record["error"], _semantics(record)) == (
        [4, 4],
        error,
        [("close_to_open", promised, 0, 0)],
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("probe", [posix.target_info, _nocto], ids=["local", "nocto"])
@pytest.mark.parametrize("ref_errno", [None, errno.EIO], ids=["present", "eio"])
def test_checkout_unjudged_tip_still_judges_its_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[str], TargetInfo],
    ref_errno: int | None,
) -> None:
    """A read whose tip git could not report, its ref present or its lstat
    failed, is still judged by its files. Each case runs two ranks with their
    git children, about 0.5 s."""
    refs, _ = _unknown_checkout_ref(monkeypatch, ref_errno)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path, *chunks)
        if _on_rank(1) and str(path).endswith("/exp/r0-0/agents/l0"):
            assert isinstance(got, bytes)
            got = bytes([got[0] ^ 1]) + got[1:]
        return got, shut

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {**_CHECKOUT, "experiments_per_rank": 1, "readers": 1}
    params["placement"] = "same_node"
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=probe
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    ref = f"{workdir}/repo.git/refs/heads/exp/r0-0"
    if ref_errno is None:
        kind = "scenario_error"
        message = _present_ref_message(f"{workdir}/repo.git")
        note = f"rank 1 also failed, scenario_error: {message}"
    else:
        kind = "io_error"
        message = note = _REF_EIO.format(ref=ref, count=1)
    promised = probe is posix.target_info
    if promised:
        [(_, tip)] = refs
        kind = "verify_mismatch"
        message = (
            f"close_to_open violated 1 of 1, first reader r1 read 0 of {tip}: "
            f"{workdir}/exp/r0-0/agents/l0 is short or wrong; {note}"
        )
    assert (codes, record["error"], _semantics(record)) == (
        [4, 4],
        _error(message, kind, rank=1),
        [("close_to_open", promised, 1, 1)],
    )


@_GIT
@_SLOW
def test_checkout_unjudged_tip_keeps_its_file_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read whose tip git could not report and whose ref exists keeps the
    EIO of its file's open in the error and the raw read doc. Its two ranks'
    git children take about 0.4 s."""
    _unknown_checkout_ref(monkeypatch, None)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        if _on_rank(1) and str(path).endswith("/exp/r0-0/agents/l0"):
            return _eio_fault("open", str(path)), None
        return read_whole_and_close(path, *chunks)

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {**_CHECKOUT, "experiments_per_rank": 1, "readers": 1}
    params["placement"] = "same_node"
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=posix.target_info
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    git_error = _present_ref_message(f"{workdir}/repo.git")
    witness = f"reader r1 exp/r0-0 l0: open of {workdir}/exp/r0-0/agents/l0 raised EIO"
    message = (
        f"{git_error}; rank 1 also failed, io_error: read faults: open EIO 2, "
        f"first {witness}; 0 of 1 reads checked"
    )
    [raw] = (tmp_path / "out").glob("*-swarm/r1-read.json")
    assert json.loads(raw.read_text()) == {
        "reads": 1,
        "estale": 0,
        "faults": {"open EIO": 2},
        "fault_first": {"open EIO": witness},
    }
    assert (codes, record["error"], _semantics(record)) == (
        [4, 4],
        _error(message, rank=1),
        [("close_to_open", True, 0, 0)],
    )


@_GIT
@_SLOW
@pytest.mark.parametrize(
    "ref_errno", [None, errno.EIO, errno.EMFILE], ids=["present", "eio", "emfile"]
)
def test_checkout_unjudged_tip_reads_a_failed_file_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_errno: int | None
) -> None:
    """A file of a read whose tip git could not report is read once more after
    a storage error, as any read's file is."""
    refs, _ = _unknown_checkout_ref(monkeypatch, ref_errno)
    reads = 0

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        nonlocal reads
        if not (_on_rank(1) and str(path).endswith("/exp/r0-0/agents/l0")):
            return read_whole_and_close(path, *chunks)
        reads += 1
        if reads == 1:
            return _eio_fault("open", str(path)), None
        got, shut = read_whole_and_close(path, *chunks)
        assert isinstance(got, bytes)
        return bytes([got[0] ^ 1]) + got[1:], shut

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "experiments_per_rank": 1,
        "placement": "same_node",
    }
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=posix.target_info
    )
    assert reads == 2
    [(ref, tip)] = refs
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    path = f"{workdir}/exp/r0-0/agents/l0"
    message = (
        f"close_to_open violated 1 of 1, first reader r1 read 0 of {tip}: "
        f"{path} is short or wrong; read faults: "
    )
    if ref_errno == errno.EIO:
        message += (
            "lstat EIO 1, open EIO 1, first reader r1 exp/r0-0 ref: "
            f"lstat of {ref} raised EIO; 1 of 1 reads checked"
        )
    else:
        ref_error = (
            _present_ref_message(f"{workdir}/repo.git")
            if ref_errno is None
            else f"lstat of {ref} {EMFILE_WORDS}"
        )
        message += (
            f"open EIO 1, first reader r1 exp/r0-0 l0: open of {path} raised EIO; "
            f"1 of 1 reads checked; rank 1 also failed, scenario_error: {ref_error}"
        )
    assert (codes, record["error"], _semantics(record)) == (
        [4, 4],
        _error(message, "verify_mismatch", rank=1),
        [("close_to_open", True, 1, 1)],
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("ref_errno", [None, errno.EMFILE], ids=["present", "emfile"])
def test_checkout_lstat_outcome_leads_a_failed_read_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_errno: int | None
) -> None:
    """Git's error for a ref that the lstat finds, or the lstat's EMFILE, leads
    the error of the read once more, which follows it. The two ranks take about
    0.34 s."""
    _unknown_checkout_ref(monkeypatch, ref_errno)
    errors = iter((errno.EIO, errno.EMFILE))

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        if _on_rank(1) and str(path).endswith("/exp/r0-0/agents/l0"):
            code = next(errors)
            return classify(OSError(code, os.strerror(code)), "open", path), None
        return read_whole_and_close(path, *chunks)

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "experiments_per_rank": 1,
        "placement": "same_node",
    }
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=posix.target_info
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    path = f"{workdir}/exp/r0-0/agents/l0"
    ref_error = (
        _present_ref_message(f"{workdir}/repo.git")
        if ref_errno is None
        else f"lstat of {workdir}/repo.git/refs/heads/exp/r0-0 {EMFILE_WORDS}"
    )
    message = (
        f"{ref_error}; also failed, scenario_error: open of {path} {EMFILE_WORDS}; "
        "rank 1 also failed, io_error: read faults: open EIO 1, first reader r1 "
        f"exp/r0-0 l0: open of {path} raised EIO; 0 of 1 reads checked"
    )
    assert (codes, record["error"], _semantics(record)) == (
        [4, 4],
        _error(message, rank=1),
        [("close_to_open", True, 0, 0)],
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("position", [0, 1], ids=["first-read", "second-read"])
def test_checkout_stop_before_a_read_is_kept_pops_no_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: int
) -> None:
    """An error after the reader judged an unknown revision and before it kept
    the read leads the run. SIGTERM can raise `Terminated` at this point. The
    reader keeps each earlier read for judgment and skips lstat for this read.
    Each case runs two ranks with their git children, about 2 s."""
    branch = f"exp/r0-{position}"
    script = _UNKNOWN_REVISION_SCRIPT.replace("exp/r0-0", branch)
    ref: str | None = None
    lookups: list[str] = []
    real_lstat = os.lstat
    real_read = swarm_checkout._Read

    def run_git(*args: str, stdin: bytes = b"") -> bytes:
        nonlocal ref
        out = workflow.run_git(*args, stdin=stdin)
        if args[1:] != ("rev-parse", branch):
            return out
        ref = f"{args[0].removeprefix('--git-dir=')}/refs/heads/{branch}"
        assert Path(ref).is_file()
        argv = ["sh", "-c", script, "sh", *args]
        return child.run_child(argv, {"PATH": os.environ["PATH"], **GIT_ENV}).stdout

    def read(
        recorded: str,
        seen: str,
        experimenter: int,
        n: int,
        files: list[swarm_checkout._File],
    ) -> swarm_checkout._Read:
        if n == position:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, "planted stop before the append"
            )
        return real_read(recorded, seen, experimenter, n, files)

    def lstat(path: Any, *, dir_fd: int | None = None) -> os.stat_result:
        if (name := os.fspath(path)) == ref:
            lookups.append(name)
        return real_lstat(path, dir_fd=dir_fd)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    monkeypatch.setattr(swarm_checkout, "_Read", read)
    monkeypatch.setattr(os, "lstat", lstat)
    params = {**_CHECKOUT, "experiments_per_rank": 2, "readers": 1}
    params["placement"] = "same_node"
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=posix.target_info
    )

    assert (codes, record["error"], _semantics(record), lookups) == (
        [4, 4],
        _error("planted stop before the append", rank=1),
        [("close_to_open", True, position, 0)],
        [],
    )
    assert ref == f"{tmp_path}/prism-{record['run_id']}/repo.git/refs/heads/{branch}"


@_GIT
@_SLOW
@pytest.mark.parametrize("probe", [_nocto, posix.target_info], ids=["nocto", "local"])
def test_checkout_missing_loose_ref_counts_as_an_unseen_tip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Callable[[str], TargetInfo]
) -> None:
    """Real git sees no revision while the loose ref is absent during the read.
    Each case runs two ranks with their git children, about 2 s."""
    real = swarm_checkout.CheckoutScenario.run_phase
    tips: list[str] = []

    def run_phase(
        self: swarm_checkout.CheckoutScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
        rec: Recorder,
    ) -> None:
        if phase.name != "read" or ctx.rank.rank != 1:
            real(self, phase, ctx, params, rec)
            return
        ref = ctx.workdir / "repo.git/refs/heads/exp/r0-0"
        data = ref.read_bytes()
        tips.append(data.decode().strip())
        ref.unlink()
        try:
            real(self, phase, ctx, params, rec)
        finally:
            ref.write_bytes(data)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    params = {**_CHECKOUT, "experiments_per_rank": 1, "readers": 1}
    params["placement"] = "same_node"
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=probe
    )

    [tip] = tips
    example = f"reader r1 read 0 saw tip {_UNKNOWN_REVISION}, recorded {tip}"
    [check] = record["semantics"]
    assert check["example"] == example
    if probe is _nocto:
        assert (codes, record["error"], _semantics(record)) == (
            [0, 0],
            None,
            [("close_to_open", False, 1, 1)],
        )
    else:
        message = f"close_to_open violated 1 of 1, first {example}"
        assert (codes, record["error"], _semantics(record)) == (
            [4, 4],
            _error(message, "verify_mismatch", rank=1),
            [("close_to_open", True, 1, 1)],
        )


@pytest.mark.parametrize("width", [40, 64], ids=["sha1", "sha256"])
def test_checkout_reads_whole_object_ids_of_either_format(width: int) -> None:
    """What a failed git wrote counts as a whole answer with an object id of
    SHA-1 or SHA-256 width, and an id one digit short ends the answers there."""
    oid, cut = "a" * width, "a" * (width - 1)
    assert swarm_checkout._whole_tip(f"{oid}\n".encode()) == oid
    assert swarm_checkout._whole_tip(f"{cut}\n".encode()) is None
    listing = f"exp/r0-0 {oid}\nexp/r0-1 {cut}\nexp/r0-2 {oid}\n".encode()
    assert swarm_checkout._listed(listing) == {"exp/r0-0": oid}
    batch = f"{oid} blob 2\nab\n{cut} blob 2\nab\n".encode()
    assert swarm_checkout._answered(batch, ["c:agents/l0", "c:agents/l1"]) == 1


@pytest.mark.parametrize(
    ("header", "whole"),
    [
        (b"%s blob 4", 1),
        (b"%s tree 4", 1),
        (b"%s  4", 0),
        (b"%s bl\tob 4", 0),
        (b"%s garbage 4", 0),
        (b"%s blob 04", 0),
        (b"%s blob " + b"0" * 4400 + b"4", 0),
    ],
    ids=[
        "git",
        "tree",
        "no-type",
        "tab-in-type",
        "garbage-type",
        "padded",
        "long-size",
    ],
)
def test_checkout_counts_an_answer_whole_only_as_git_writes_it(
    header: bytes, whole: int
) -> None:
    """An answer that a failed `git cat-file --batch` wrote is whole only when
    its first line is `<object id> <type> <size>` as git writes it, one space
    apart, with the type of a git object and a size in at most 20 digits with no
    leading zero, so a size too long for Python to read as a number ends the
    answers too."""
    out = header % (b"a" * 40) + b"\nabcd\n"
    assert swarm_checkout._answered(out, ["c:agents/l0"]) == whole


@_GIT
@_SLOW
@pytest.mark.parametrize("rank", [0, 1], ids=["rank0", "rank1"])
def test_checkout_wrong_committed_file_survives_a_rank_lost_in_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rank: int
) -> None:
    """Experimenter `rank` committed files with a flipped byte, which its verify
    read of the hub finds, and the job's last rank, rank 1 of 2 or rank 2 of 3,
    is lost once its verify returns, so rank 0 meets the loss at the gather of
    the runner's verify agreement. The record keeps the wrong file as
    `verify_mismatch` of that experimenter, with the loss after it. Each case
    took up to 6.0 s on two CPUs of a loaded host (measured), so it runs in the
    integration step."""
    real = posix.write_full
    flipped = _flip_first_written(real)

    def write_full(fd: int, view: memoryview) -> int:
        planted = threading.current_thread().name == f"rank{rank}"
        return (flipped if planted else real)(fd, view)

    monkeypatch.setattr(swarm_checkout, "write_full", write_full)
    lost = rank + 1
    lose_after_verify(monkeypatch, swarm_checkout.CheckoutScenario, rank=lost)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, lost + 1, monkeypatch)
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    message = (
        f"exp/r{rank}-0:agents/l0 in {hub} is 4096 other bytes, not its 4096 seeded "
        f"bytes; rank {lost} also failed, rank_lost: lost rank {lost}"
    )
    assert (codes, record["error"]) == (
        [4] * lost,
        _error(message, "verify_mismatch", rank),
    )


@pytest.mark.parametrize(
    ("scenario", "param"),
    [
        ("swarm.checkout", "iterations=9"),
        ("swarm.checkout", "cache=cold"),
        ("swarm.checkout", "keep=true"),
        ("swarm.checkout", "source_dir=/tmp"),
        ("swarm.publish", "iterations=9"),
        ("swarm.publish", "keep=true"),
        ("swarm.publish", "source_dir=/tmp"),
    ],
)
def test_swarm_rejects_unused_tree_params(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scenario: str, param: str
) -> None:
    args = ["run", scenario, "--target", str(tmp_path), "--set", param]
    code = main([*args, "--out", str(tmp_path / "out"), "--json"])
    error = json.loads(capsys.readouterr().out)["error"]
    assert (code, error["kind"]) == (2, "validation")
    assert param.partition("=")[0] in error["message"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("recorded", "seen", "short", "defect"),
    [
        ("c1", "c1", None, None),
        ("c2", "c1", None, "reader r2 read 1 saw tip c1, recorded c2"),
        ("c2", "c1", "/w/g", "reader r2 read 1 saw tip c1, recorded c2"),
        ("c3", "c3", "/w/g", "reader r2 read 1 of c3: /w/g is short or wrong"),
    ],
)
def test_read_defect(
    recorded: str, seen: str, short: str | None, defect: str | None
) -> None:
    assert read_defect("reader r2 read 1", recorded, seen, short) == defect


@_GIT
@_SLOW
def test_checkout_rev_parse_error_is_no_unseen_tip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's `git rev-parse` of exp/r0-0 fails on an IO error reading the
    ref. That shows no tip, so the run fails with `scenario_error` naming git's
    message and counts no `close_to_open` violation. An integration test, since
    each of its git children takes about 20 ms."""
    fatal = "fatal: unable to read refs/heads/exp/r0-0: Input/output error"

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "rev-parse" in args and "exp/r0-0" in args and "-C" not in args:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, f"git rev-parse exited 128\n{fatal}"
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_CHECKOUT, "readers": 1, "placement": "same_node"}
    params["experiments_per_rank"] = 1
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 3, monkeypatch)
    violated = [s for s in record["semantics"] if s["violations"]]
    assert (codes, record["error"]["kind"], violated) == ([4] * 3, "scenario_error", [])
    assert fatal in record["error"]["message"], record["error"]


@_GIT
@_SLOW
def test_checkout_bad_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reader 2 truncates a file of exp/r0-1's worktree and points the hub's exp/r1-0
    # at `main` before its phase, and puts exp/r1-0 back after it, so verify finds
    # every branch as recorded and only close_to_open fails.
    real = swarm_checkout.CheckoutScenario.run_phase

    def read(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name != "read" or ctx.rank.rank != 2:
            real(self, phase, ctx, *rest)
            return
        git_dir = f"--git-dir={ctx.workdir}/repo.git"
        tip = workflow.run_git(git_dir, "rev-parse", "exp/r1-0").decode().strip()
        os.truncate(ctx.workdir / "exp" / "r0-1" / "agents" / "l1", 100)
        workflow.run_git(git_dir, "update-ref", "refs/heads/exp/r1-0", "main")
        real(self, phase, ctx, *rest)
        workflow.run_git(git_dir, "update-ref", "refs/heads/exp/r1-0", tip)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 2,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 3, monkeypatch)
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4] * 3, "verify_mismatch")
    # Reads 0 and 3 are clean, and reads 1 and 2 meet the faults.
    assert message.startswith(
        "close_to_open violated 2 of 4, first reader r2 read 1 of "
    )
    wrong = f"{tmp_path}/prism-{record['run_id']}/exp/r0-1/agents/l1"
    assert message.endswith(f": {wrong} is short or wrong")
    # Experimenters 0 and 1 make two experiments each, and reader 2 reads all 4.
    assert [
        (*row, [r["ops"] for r in p["per_rank"]])
        for row, p in zip(_rows(record), record["phases"], strict=True)
    ] == [
        ("fork", 4, 0, [2, 2, 0]),
        ("commit", 4, 32768, [2, 2, 0]),
        ("read", 4, 28772, [0, 0, 4]),
        ("remove", 4, 0, [2, 2, 0]),
    ]
    assert _semantics(record) == [
        ("flock_exclusion", True, 4, 0),
        ("close_to_open", True, 4, 2),
    ]


@pytest.mark.integration
@_GIT
def test_checkout_hub_error_keeps_a_wrong_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `git for-each-ref` of the hub that fails in verify and a committed file
    that is not its seeded bytes fail the run with `verify_mismatch` naming the
    file, followed by git's error. It starts git children and took 1.5 s or more in
    each of two local 2-CPU runs, so it runs with the integration tests."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "for-each-ref" in args:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR, "git for-each-ref exited 128\nfatal: planted"
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    monkeypatch.setattr(
        swarm_checkout, "write_full", _flip_first_written(posix.write_full)
    )
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        (
            f"exp/r0-0:agents/l0 in {hub} is 4096 other bytes, not its 4096 seeded "
            "bytes; rank 0 also failed, scenario_error: git for-each-ref exited "
            "128\nfatal: planted"
        ),
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("lost", [False, True])
def test_checkout_hub_listing_failure_outlives_a_lost_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """A `git for-each-ref` of the hub that fails in rank 0's verify fails the run
    with git's `scenario_error`, also when rank 1 is lost at the gather of the
    verify agreement, where the loss follows it. Its two ranks' git children took
    up to 0.9 s on two CPUs (measured), so it runs in the integration step."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "for-each-ref" in args:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "git exited 128\nplanted")
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    if lost:
        lose_after_verify(monkeypatch, swarm_checkout.CheckoutScenario)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4] if lost else [4, 4],
        _error(
            "git exited 128\nplanted; rank 1 also failed, rank_lost: lost rank 1"
            if lost
            else "git exited 128\nplanted"
        ),
    )


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("failed", "world", "lost"),
    [
        pytest.param(0, 2, False, id="rank0-False"),
        pytest.param(0, 2, True, id="rank0-True"),
        pytest.param(0, 3, True, id="rank0-world3-True"),
        pytest.param(1, 3, False, id="rank1-False"),
        pytest.param(1, 3, True, id="rank1-True"),
    ],
)
def test_checkout_forked_none_outlives_a_lost_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed: int,
    world: int,
    lost: bool,
) -> None:
    """Experimenter `failed`'s only `git worktree add` meets another git's lock
    file on a mount that does not promise `flock_exclusion`, so it forked none of
    its experiments and fails the run from its own verify, also when the job's
    last rank, another experimenter, is lost at the gather of the verify
    agreement, where the loss follows it. Rank 0 keeps its own failure before
    that gather, and experimenter 1, whose failure reaches rank 0 in no
    agreement, hands it to rank 0 at the end of the run. Each case took up to
    1.1 s on two CPUs (measured), so it runs in the integration step."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and f"exp/r{failed}-0" in args:
            raise _failed_git(
                args,
                _HEAD_LOCKED + "\n",
                128,
                message=f"git worktree add exited 128\n{_HEAD_LOCKED}",
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    last = world - 1
    if lost:
        lose_after_verify(monkeypatch, swarm_checkout.CheckoutScenario, rank=last)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, world, monkeypatch, probe=_sshfs
    )
    forked_none = f"r{failed} forked none of its 1 experiments, first {_HEAD_LOCKED}"
    loss = f"; rank {last} also failed, rank_lost: lost rank {last}"
    assert (codes, record["error"]) == (
        [4] * (last if lost else world),
        _error(forked_none + loss if lost else forked_none, rank=failed),
    )


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("owner", "name"),
    [
        pytest.param(swarm_checkout, "lock_wait", id="lock_wait"),
        pytest.param(swarm_checkout, "remove_leftovers", id="remove_leftovers"),
    ],
)
@pytest.mark.parametrize("wrong", [True, False])
def test_checkout_wrong_file_outranks_a_failed_aggregation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner: object,
    name: str,
    wrong: bool,
) -> None:
    """On one rank, a committed file that is not its seeded bytes fails the run
    with `verify_mismatch` even when the fork and remove aggregation raises,
    whose words follow it, and the aggregation alone fails the run with
    `scenario_error` and its own words, the run of test_checkout_one_rank. Each case
    starts git children and took 1.5 s or more in each of two local 2-CPU runs, so it
    runs with the integration tests."""
    planted = _raise_in(monkeypatch, owner, name)
    if wrong:
        monkeypatch.setattr(
            swarm_checkout, "write_full", _flip_first_written(posix.write_full)
        )
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    error = _error(planted)
    if wrong:
        error = _error(
            f"exp/r0-0:agents/l0 in {hub} is 4096 other bytes, not its 4096 seeded "
            f"bytes; rank 0 also failed, scenario_error: {planted}",
            "verify_mismatch",
        )
    assert (codes, record["error"]) == ([4], error)


def _spawn_error(kind: str) -> Exception:
    """Return what starting a git child raises: `OSError` EMFILE, as a process out
    of descriptors gets from `pipe`, or a `RuntimeError`, as a bug raises."""
    if kind == "EMFILE":
        return OSError(errno.EMFILE, os.strerror(errno.EMFILE))
    return RuntimeError("planted")


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize("kind", ["EMFILE", "bug"])
@pytest.mark.parametrize("flipped", [True, False])
def test_checkout_file_check_raise_keeps_another_ranks_wrong_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flipped: bool, kind: str
) -> None:
    """Rank 0's committed file that is not its seeded bytes, and rank 1's
    `git cat-file` that raises before it starts, fail the run with rank 0's
    `verify_mismatch` naming the file, followed by rank 1's error, on both ranks.
    The raise alone keeps its `scenario_error`. Each case starts git children and
    took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    mine = threading.local()
    real_setup = swarm_checkout.CheckoutScenario.setup
    real_write = posix.write_full

    def setup(
        self: swarm_checkout.CheckoutScenario,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
    ) -> None:
        mine.rank = ctx.rank.rank
        real_setup(self, ctx, params)

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if mine.rank == 1 and "cat-file" in args:
            raise _spawn_error(kind)
        return workflow.run_git(*args, **kwargs)

    def write_full(fd: int, view: memoryview) -> int:
        if flipped and mine.rank == 0:
            return real_write(fd, memoryview(bytes([view[0] ^ 1]) + view[1:]))
        return real_write(fd, view)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "setup", setup)
    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    monkeypatch.setattr(swarm_checkout, "write_full", write_full)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    words = (
        "[Errno 24] Too many open files; EMFILE: the client ran out of file "
        "descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE "
        "or fs.file-max"
        if kind == "EMFILE"
        else "planted"
    )
    error = _error(words, rank=1)
    if flipped:
        error = _error(
            f"exp/r0-0:agents/l0 in {hub} is 4096 other bytes, not its 4096 seeded "
            f"bytes; rank 1 also failed, scenario_error: {words}",
            "verify_mismatch",
        )
    assert (codes, record["error"]) == ([4, 4], error)


_LOCKED = (
    "fatal: cannot lock ref 'refs/heads/exp/r0-1': Unable to create "
    "'repo.git/refs/heads/exp/r0-1.lock': File exists."
)
# What git prints after it, so the lock line is not stderr's last.
_LOCKED_HINT = (
    "\n\nAnother git process seems to be running in this repository, e.g.\n"
    "an editor opened by 'git commit'. Please make sure all processes\n"
    "are terminated then try again. If it still fails, a git process\n"
    "may have crashed in this repository earlier:\n"
    "remove the file manually to continue."
)
# What 8 unlocked adds print when one reads the worktree another is creating.
_HALF_MADE = "fatal: failed to read /hub/repo.git/worktrees/r7-0/commondir: Success"
# A path may hold a character that str.splitlines() splits on.
_HALF_MADE_NEL = (
    "fatal: failed to read /h\x85b/repo.git/worktrees/r7-0/commondir: Success"
)
# What an add prints when it lists an entry that another add made but has not yet
# written a gitdir in, before one whose commondir is still empty (git 2.53).
_HALF_MADE_UNREAD = (
    "fatal: failed to read /hub/repo.git/worktrees/r7-0/commondir: "
    "No such file or directory"
)
# What the same add prints from a git linked to musl, whose strerror(0) is
# `No error information` (src/errno/__strerror.h in musl).
_HALF_MADE_MUSL = (
    "fatal: failed to read /hub/repo.git/worktrees/r7-0/commondir: No error information"
)
# Git's message when reading another worktree's commondir raises EIO.
_ADMIN_EIO = (
    "fatal: failed to read /hub/repo.git/worktrees/r0-0/commondir: Input/output error"
)


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("stderr", "line"),
    [
        pytest.param(f"{_LOCKED}{_LOCKED_HINT}", _LOCKED, id="lock-file"),
        pytest.param(
            f"{_LOCKED}\n\nAnother git process seems to be running in this repository, "
            "or the lock file may be stale",
            _LOCKED,
            id="lock-file-git-2.56",
        ),
        pytest.param(_HALF_MADE, _HALF_MADE, id="half-made-worktree"),
        pytest.param(_HALF_MADE_NEL, _HALF_MADE_NEL, id="half-made-worktree-nel"),
        pytest.param(_HALF_MADE_MUSL, _HALF_MADE_MUSL, id="half-made-worktree-musl"),
        pytest.param(
            _HALF_MADE_UNREAD,
            _HALF_MADE_UNREAD,
            id="half-made-worktree-after-an-entry-with-no-gitdir",
        ),
    ],
)
def test_checkout_failed_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stderr: str, line: str
) -> None:
    # Git meets the work of another git process, the failures a lock that does
    # not exclude leaves.
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r0-1" in args:
            raise _failed_git(
                args,
                stderr + "\n",
                128,
                message=f"git worktree add exited 128\n{stderr}",
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    assert (codes, record["error"]["message"]) == (
        [4],
        f"flock_exclusion violated 1 of 3, first r0 exp/r0-1: {line}",
    )
    # The failed experiment takes no further part, and exp/r0-2 forks from exp/r0-0.
    assert _rows(record) == [("fork", 3, 0), ("commit", 2, 16384), ("remove", 2, 0)]
    # Each add attempt is a fork op with a latency sample, as the op unit says.
    assert record["phases"][0]["latency"]["n"] == 3
    assert record["workload"]["op_unit"] == (
        "one experiment's worktree add attempt, commit, check, or worktree remove"
    )
    assert record["workload"]["phase_op_unit"] == {
        "fork": (
            "one experiment's worktree add attempt that took the hub lock, whether "
            "git added the worktree or failed on a competing add"
        )
    }


@_GIT
@_SLOW
def test_checkout_unpromised_failed_add_is_an_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On a mount that does not promise flock, a failed add is a visible violation
    # of an ok run, and it still counts as a fork op with a latency sample.
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r0-1" in args:
            raise _failed_git(args, _LOCKED + "\n", 128, message=f"exit 128\n{_LOCKED}")
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch, probe=_sshfs
    )
    assert (codes, _semantics(record), record["phases"][0]["latency"]["n"]) == (
        [0],
        [("flock_exclusion", False, 3, 1)],
        3,
    )
    assert _rows(record) == [("fork", 3, 0), ("commit", 2, 16384), ("remove", 2, 0)]


@_GIT
@_SLOW
def test_checkout_failed_add_survives_a_failed_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An add that meets another git process's lock file is a `flock_exclusion`
    violation that the experimenter witnesses in phase `fork`, so the run fails
    with `verify_mismatch` when the phase then fails and no verify runs. An
    integration test, since each of its git children takes about 20 ms."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r0-1" in args:
            raise _failed_git(
                args,
                _LOCKED + "\n",
                128,
                message=f"git worktree add exited 128\n{_LOCKED}",
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    fail_after_phase(monkeypatch, swarm_checkout.CheckoutScenario, "fork")
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    assert (codes, record["error"]["message"], _semantics(record)) == (
        [4],
        f"flock_exclusion violated 1 of 3, first r0 exp/r0-1: {_LOCKED}{AFTER_PHASE}",
        [("flock_exclusion", True, 3, 1)],
    )


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("stderr", "code", "held"),
    [
        pytest.param(_LOCKED + _LOCKED_HINT, -15, False, id="terminated"),
        pytest.param(
            _LOCKED + "\nerror: unable to write new index file",
            128,
            False,
            id="index-error",
        ),
        pytest.param(_LOCKED, 128, True, id="held"),
    ],
)
def test_checkout_requires_a_whole_competing_add_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    code: int,
    held: bool,
) -> None:
    """A signalled add, a second error, or held output fails without a lock finding.
    The run starts real git children that each take about 20 ms on the dev host."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r0-1" in args:
            raise _failed_git(args, stderr + "\n", code, held=held)
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)

    workdir = tmp_path / f"prism-{record['run_id']}"
    command = (
        f"git --git-dir={workdir}/repo.git worktree add --quiet -b exp/r0-1 "
        f"{workdir}/exp/r0-1 exp/r0-0 exited {code}"
    )
    message = (
        command + ", and a process it started still holds its output 1 s later"
        if held
        else f"{command}\n{stderr}"
    )
    assert (codes, record["error"], _semantics(record)) == ([4], _error(message), [])


@_GIT
@pytest.mark.parametrize(
    "later",
    [AFTER_PHASE, "; rank 1 also failed, scenario_error: planted read bug"],
    ids=["peer-error", "own-raise"],
)
def test_checkout_wrong_file_survives_a_failed_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str
) -> None:
    """The reader reads a committed file cut short in phase `read`, which it judges
    as it reads, and then the phase fails, on the experimenter after the phase
    or on the reader's next file read, so no verify runs. The run still fails with
    `verify_mismatch` naming the file."""
    real_run = swarm_checkout.CheckoutScenario.run_phase
    own = later != AFTER_PHASE

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1:
            os.truncate(ctx.workdir / "exp" / "r0-0" / "agents" / "l0", 100)
        real_run(self, phase, ctx, *rest)

    def read_or_raise(path: Path, *chunks: list[bytes]) -> Any:
        if own and path.name == "l1" and threading.current_thread().name == "rank1":
            raise RuntimeError("planted read bug")
        return read_whole_and_close(path, *chunks)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read_or_raise)
    if not own:
        fail_after_phase(monkeypatch, swarm_checkout.CheckoutScenario, "read")
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    message = record["error"]["message"]
    wrong = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents/l0"
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
    )
    assert message.startswith("close_to_open violated 1 of 1, first reader r1 read 0 ")
    assert message.endswith(f": {wrong} is short or wrong{later}"), message


@_GIT
@pytest.mark.parametrize("at", ["read", "retry"])
def test_checkout_read_keeps_its_storage_errors_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: str
) -> None:
    """The reader's read of experiment r0-0 in phase `read` meets EIO: at `read`
    in the close after its whole read of `l0`, and its read of `l1` then runs out
    of descriptors, and at `retry` in its read of `l0` and in the close after its
    read of `l1`, and the read of `l0` again after the op runs out of
    descriptors. The run fails with the raise, followed by each EIO as a storage
    error of the phase, and the reader's raw doc counts each."""
    reads: list[str] = []
    retry = at == "retry"

    def read(path: Path, *chunks: list[bytes]) -> Any:
        if threading.current_thread().name != "rank1":
            return read_whole_and_close(path, *chunks)
        reads.append(path.name)
        if len(reads) == (3 if retry else 2):
            later_error("EMFILE", str(path))
        got, shut = read_whole_and_close(path, *chunks)
        if retry and len(reads) == 1:
            return Fault("read", "EIO", str(path)), None
        if len(reads) == (2 if retry else 1):
            return got, Fault("close", "EIO", str(path))
        return got, shut

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    agents = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents"
    shut = f"l{int(retry)}"
    closed = f"reader r1 exp/r0-0 {shut}: close of {agents}/{shut} raised EIO"
    faulted = f"reader r1 exp/r0-0 l0: read of {agents}/l0 raised EIO"
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert (
        codes,
        reads,
        record["error"],
        json.loads((raw / "r1-read.json").read_text()),
    ) == (
        [4, 4],
        ["l0", "l1", "l0"] if retry else ["l0", "l1"],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {agents}/l{int(not retry)} {EMFILE_WORDS}; rank 1 also "
                "failed, io_error: read faults: close EIO 1"
                f"{', read EIO 1' if retry else ''}, first {closed}; "
                f"0 of {int(retry)} reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {
            "reads": 1,
            "estale": 0,
            "faults": {"close EIO": 1, **({"read EIO": 1} if retry else {})},
            "fault_first": {
                **({"read EIO": faulted} if retry else {}),
                "close EIO": closed,
            },
        },
    )


@_GIT
@pytest.mark.parametrize("raises", [False, True], ids=["healthy", "judge-raises"])
def test_checkout_keeps_raw_reads_when_the_deferred_judge_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raises: bool
) -> None:
    """The reader's judge of its reads, a call that phase `read` deferred, raises
    on rank 1 (`judge-raises`), so both ranks exit 4 with that error. The
    reader's raw doc of the phase still holds its one read and no faults, as in
    the run without the raise (`healthy`)."""
    judge = swarm_checkout.CheckoutScenario._judge_read

    def judge_read(
        self: swarm_checkout.CheckoutScenario,
        check: PropertyCheck,
        i: int,
        read: swarm_checkout._Read,
        params: swarm_checkout.CheckoutParams,
    ) -> None:
        if raises and self._rank == 1:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, "planted read judge failure")
        judge(self, check, i, read, params)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "_judge_read", judge_read)
    params = {
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
        "num_files": 1,
        "total_bytes": 64,
        "files_per_commit": 1,
        "file_size": 64,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        (
            [4, 4],
            {
                "kind": "scenario_error",
                "message": "planted read judge failure",
                "rank": 1,
                "capability": None,
            },
        )
        if raises
        else ([0, 0], None)
    )
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r1-read.json").read_text()) == {
        "reads": 1,
        "estale": 0,
        "faults": {},
    }


@_GIT
@pytest.mark.parametrize("eio_first", [True, False], ids=["eio_first", "eio_last"])
def test_checkout_read_counts_an_eio_beside_an_estale_in_either_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eio_first: bool
) -> None:
    """Each read of `l0` and `l1` of experiment r0-0 by the reader in phase `read`
    meets EIO on one file and ESTALE, which its check expects, on the other,
    with no raise. The EIO leaves the read unread and each ESTALE counts as no
    event, whichever file comes first, so the words give 0 of 1 reads in both
    orders."""
    eio = "l0" if eio_first else "l1"

    def read(path: Path, *chunks: list[bytes]) -> Any:
        if threading.current_thread().name != "rank1" or path.name not in (
            "l0",
            "l1",
        ):
            return read_whole_and_close(path, *chunks)
        code = "EIO" if path.name == eio else "ESTALE"
        return Fault("read", code, str(path)), None

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    agents = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": (
                f"read faults: read EIO 2, first reader r1 exp/r0-0 {eio}: read of "
                f"{agents}/{eio} raised EIO; 0 of 1 reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
    )


@_GIT
@pytest.mark.parametrize("defect", ["wrong-tip", "missing-file"])
def test_checkout_tip_or_missing_file_survives_a_failed_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """The reader sees another tip than the experimenter recorded, or finds a
    committed file missing, in phase `read`, and the phase then fails after it,
    so no verify runs. The run still fails with `verify_mismatch` naming the
    read, as a short file does above."""
    real_run = swarm_checkout.CheckoutScenario.run_phase

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1 and defect == "missing-file":
            os.unlink(ctx.workdir / "exp" / "r0-0" / "agents" / "l0")
        real_run(self, phase, ctx, *rest)

    def run_git(*args: Any, **kwargs: Any) -> bytes:
        reader = threading.current_thread().name == "rank1"
        if defect == "wrong-tip" and reader and "rev-parse" in args:
            return b"0" * 40 + b"\n"
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    fail_after_phase(monkeypatch, swarm_checkout.CheckoutScenario, "read")
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    message = record["error"]["message"]
    gone = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents/l0"
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
    )
    first = "close_to_open violated 1 of 1, first reader r1 read 0 "
    if defect == "wrong-tip":
        assert message.startswith(f"{first}saw tip {'0' * 40}, recorded "), message
    else:
        assert message.startswith(first) and f"open of {gone} raised ENOENT" in message
    assert message.endswith(AFTER_PHASE), message


_SHORT_L0 = (
    "close_to_open violated 1 of 1, first reader r1 read 0 of [0-9a-f]{40}: "
    "<w>/exp/r0-0/agents/l0 is short or wrong"
)
_L0_EIO = (
    "read faults: read EIO 1, first reader r1 exp/r0-0 l0: read of "
    "<w>/exp/r0-0/agents/l0 raised EIO; 1 of 1 reads checked"
)


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("code", "flip", "error"),
    [
        pytest.param("ESTALE", True, ("verify_mismatch", _SHORT_L0), id="wrong-estale"),
        pytest.param(
            "EIO", True, ("verify_mismatch", f"{_SHORT_L0}; {_L0_EIO}"), id="wrong-eio"
        ),
        pytest.param("ESTALE", False, None, id="right-estale"),
        pytest.param("EIO", False, ("io_error", _L0_EIO), id="right-eio"),
    ],
)
def test_checkout_cut_read_is_judged_by_its_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    flip: bool,
    error: tuple[str, str] | None,
) -> None:
    """The reader's first read of committed file l0 fails with `code` after 100
    bytes, with byte 20 of them flipped when `flip`, and its read again gets the
    whole file. Wrong bytes before the failure make the file short or wrong,
    which fails close_to_open whatever the errno, and right ones leave the read
    to be judged by the read again, with the run failed only by an unexpected
    errno. Each case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    cut: list[int] = []

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path, *chunks)
        reader = threading.current_thread().name == "rank1"
        if not reader or path.name != "l0" or cut or not isinstance(got, bytes):
            return got, shut
        cut.append(len(got))
        held = bytearray(got[:100])
        held[20] ^= flip
        failed = faults.CutRead("read", code, str(path))
        failed.held = bytes(held)
        return failed, shut

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = failed and failed["message"].replace(workdir, "<w>")
    assert (cut, codes, failed and failed["kind"]) == (
        [4096],
        [0, 0] if error is None else [4, 4],
        error and error[0],
    )
    assert error is None or re.fullmatch(error[1], message), message


_L0_EIO_TWICE = _L0_EIO.replace("read EIO 1", "read EIO 2")


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("code", "flip", "error"),
    [
        pytest.param("ESTALE", True, ("verify_mismatch", _SHORT_L0), id="wrong-estale"),
        pytest.param(
            "EIO",
            True,
            ("verify_mismatch", f"{_SHORT_L0}; {_L0_EIO_TWICE}"),
            id="wrong-eio",
        ),
        pytest.param("ESTALE", False, None, id="right-estale"),
        pytest.param(
            "EIO",
            False,
            ("io_error", _L0_EIO_TWICE.replace("1 of 1", "0 of 1")),
            id="right-eio",
        ),
    ],
)
def test_checkout_cut_read_again_is_judged_by_its_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    flip: bool,
    error: tuple[str, str] | None,
) -> None:
    """The reader's first read of committed file l0 fails with `code` after 100
    right bytes, and its read again fails with `code` after 100 bytes, with
    byte 20 of them flipped when `flip`. Wrong bytes of the read again make the
    file short or wrong, which fails close_to_open whatever the errno, and right
    ones leave the file unread, with the run failed only by an unexpected
    errno. Each case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    cut: list[int] = []

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path, *chunks)
        reader = threading.current_thread().name == "rank1"
        if not reader or path.name != "l0" or len(cut) == 2:
            return got, shut
        assert isinstance(got, bytes)
        held = bytearray(got[:100])
        held[20] ^= flip and len(cut) == 1
        cut.append(len(got))
        failed = faults.CutRead("read", code, str(path))
        failed.held = bytes(held)
        return failed, shut

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = failed and failed["message"].replace(workdir, "<w>")
    assert (cut, codes, failed and failed["kind"]) == (
        [4096, 4096],
        [0, 0] if error is None else [4, 4],
        error and error[0],
    )
    assert error is None or re.fullmatch(error[1], message), message


def _cut_reads(
    monkeypatch: pytest.MonkeyPatch, cuts: Sequence[tuple[int, bool]], name: str = "l0"
) -> list[str]:
    """Make the reader's reads of committed file `name` follow `cuts`, one
    `(code, flip)` per read. Each gets the file's first 100 bytes and then meets
    OSError `code` in the `os.read` loop of `faults`, or under `code` 0 gets the
    whole file, with byte 20 flipped when `flip`. Return the errno name of each
    read of `name` the reader made, or `whole` for a whole read."""
    real = faults._chunks
    reads: list[str] = []

    def chunks(fd: int) -> Iterator[bytes]:
        reader = threading.current_thread().name == "rank1"
        if not reader or not os.readlink(f"/proc/self/fd/{fd}").endswith(f"/{name}"):
            yield from real(fd)
            return
        if len(reads) == len(cuts):
            reads.append("whole")
            yield from real(fd)
            return
        code, flip = cuts[len(reads)]
        reads.append(errno.errorcode.get(code, "whole"))
        held = bytearray(os.read(fd, 100 if code else 1 << 20))
        held[20] ^= flip
        yield bytes(held)
        if code:
            raise OSError(code, os.strerror(code))

    monkeypatch.setattr(faults, "_chunks", chunks)
    return reads


_L0_ENOENT = _L0_EIO.replace("EIO", "ENOENT")
_L0_EIO_ENOENT = _L0_EIO.replace("read EIO 1", "read EIO 1, read ENOENT 1")
_L0_EMFILE = re.escape(f"read of <w>/exp/r0-0/agents/l0 {EMFILE_WORDS}")
_ALSO_EMFILE = f"rank 1 also failed, scenario_error: {_L0_EMFILE}"


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("cuts", "error"),
    [
        pytest.param(
            [(errno.ENOENT, True), (0, False)],
            ("verify_mismatch", f"{_SHORT_L0}; {_L0_ENOENT}"),
            id="enoent-wrong",
        ),
        pytest.param(
            [(errno.ENOENT, False), (0, False)],
            ("io_error", _L0_ENOENT),
            id="enoent-right",
        ),
        pytest.param(
            [(errno.EIO, False), (errno.ENOENT, True)],
            ("verify_mismatch", f"{_SHORT_L0}; {_L0_EIO_ENOENT}"),
            id="again-enoent-wrong",
        ),
        pytest.param(
            [(errno.EIO, False), (errno.ENOENT, False)],
            ("io_error", _L0_EIO_ENOENT.replace("1 of 1", "0 of 1")),
            id="again-enoent-right",
        ),
        pytest.param(
            [(errno.EIO, True), (errno.ENOENT, False)],
            ("verify_mismatch", f"{_SHORT_L0}; {_L0_EIO_ENOENT}"),
            id="wrong-then-again-enoent",
        ),
        pytest.param(
            [(errno.EMFILE, True)],
            ("verify_mismatch", f"{_SHORT_L0}; {_ALSO_EMFILE}"),
            id="emfile-wrong",
        ),
        pytest.param(
            [(errno.EMFILE, False)],
            ("scenario_error", _L0_EMFILE),
            id="emfile-right",
        ),
        pytest.param(
            [(errno.EIO, False), (errno.EMFILE, True)],
            ("verify_mismatch", f"{_SHORT_L0}; {_L0_EIO}; {_ALSO_EMFILE}"),
            id="again-emfile-wrong",
        ),
        pytest.param(
            [(errno.EIO, False), (errno.EMFILE, False)],
            (
                "scenario_error",
                f"{_L0_EMFILE}; rank 1 also failed, io_error: "
                + _L0_EIO.replace("1 of 1", "0 of 1"),
            ),
            id="again-emfile-right",
        ),
    ],
)
def test_checkout_bytes_before_a_failed_read_are_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cuts: list[tuple[int, bool]],
    error: tuple[str, str],
) -> None:
    """The reader's read of committed file l0 gets 100 bytes and then meets
    ENOENT or EMFILE, under `again` in its read again after a read that met EIO
    after 100 bytes. A first read that meets ENOENT is read again, as after EIO,
    and EMFILE raises. Byte 20 is flipped in the read that meets ENOENT or
    EMFILE in the `wrong` cases and in the first read under
    `wrong-then-again-enoent`. Wrong bytes break close_to_open beside the read
    fault or the raise, and right ones leave the read fault or the raise alone.
    Its two ranks' git children take about 2 s, so it runs in the integration
    step."""
    reads = _cut_reads(monkeypatch, cuts)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    wrong = any(flip for _, flip in cuts)
    assert (reads, codes, record["error"]["kind"], _semantics(record)) == (
        ["whole" if not code else errno.errorcode[code] for code, _ in cuts],
        [4, 4],
        error[0],
        [("close_to_open", True, int(wrong or cuts[-1][0] == 0), int(wrong))],
    )
    assert re.fullmatch(error[1], message), message


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("sibling", "shown"),
    [
        pytest.param("wrong", "<w>/exp/r0-0/agents/l1 is short or wrong", id="wrong"),
        pytest.param(
            "missing", "open of <w>/exp/r0-0/agents/l1 raised ENOENT", id="missing"
        ),
    ],
)
def test_checkout_sibling_defect_survives_a_read_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sibling: str, shown: str
) -> None:
    """The reader's read of committed file l0 gets its first 100 bytes right
    and then meets EIO, while committed file l1 holds other bytes, byte 20
    flipped, under `wrong`, or is gone, which its open finds, under `missing`.
    l1 breaks close_to_open, with the read EIO of l0 after it as a storage
    error. Its two ranks' git children take about 2 s, so it runs in the
    integration step."""
    real_run = swarm_checkout.CheckoutScenario.run_phase

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1:
            l1 = ctx.workdir / "exp" / "r0-0" / "agents" / "l1"
            if sibling == "missing":
                os.unlink(l1)
            else:
                data = bytearray(l1.read_bytes())
                data[20] ^= 1
                l1.write_bytes(data)
        real_run(self, phase, ctx, *rest)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    reads = _cut_reads(monkeypatch, [(errno.EIO, False), (0, False)])
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    assert (reads, codes, record["error"]["kind"], _semantics(record)) == (
        ["EIO", "whole"],
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
    )
    violated = "close_to_open violated 1 of 1, first reader r1 read 0 of [0-9a-f]{40}"
    assert re.fullmatch(f"{violated}: {re.escape(shown)}; {_L0_EIO}", message), message


@_GIT
@_SLOW
@pytest.mark.parametrize("short", [True, False], ids=["short", "whole"])
def test_checkout_raise_after_the_reads_keeps_a_short_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short: bool
) -> None:
    """The reader's op raises MemoryError as it sets its byte count, after its
    reads of committed files l0 and l1 returned, with l0 cut to 100 bytes under
    `short`. The short l0 breaks close_to_open beside the raise, and whole
    files leave the raise alone, their read judged. Its two ranks' git children
    take about 2 s, so it runs in the integration step."""
    real_run = swarm_checkout.CheckoutScenario.run_phase
    real_set = OpHandle.set_bytes

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if short and phase.name == "read" and ctx.rank.rank == 1:
            os.truncate(ctx.workdir / "exp" / "r0-0" / "agents" / "l0", 100)
        real_run(self, phase, ctx, *rest)

    def set_bytes(op: OpHandle, n: int) -> None:
        if threading.current_thread().name == "rank1":
            raise MemoryError("planted allocation failure")
        real_set(op, n)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(OpHandle, "set_bytes", set_bytes)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    planted = "planted allocation failure"
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4, 4],
        "verify_mismatch" if short else "scenario_error",
        [("close_to_open", True, 1, int(short))],
    )
    words = f"{_SHORT_L0}; rank 1 also failed, scenario_error: {planted}"
    assert re.fullmatch(words if short else planted, message), message


_PLANTED = "planted allocation failure"


def _raise_after_read(
    monkeypatch: pytest.MonkeyPatch, name: str, nth: int, later: bool = False
) -> list[str]:
    """Once the reader's `nth` read of committed file `name` returns, counting
    from 1, make its next call raise MemoryError, or under `later` its first call
    on a later line than the read's. Return a list that holds `name` once that
    call raised."""
    reads: list[Path] = []
    raised: list[str] = []
    at: list[tuple[FrameType, int]] = []

    def profile(frame: FrameType, event: str, arg: object) -> None:
        caller = frame if event == "c_call" else frame.f_back
        [(reader, line)] = at
        moved = not later or reader.f_lineno != line
        if event in ("call", "c_call") and caller is reader and moved:
            sys.setprofile(None)
            raised.append(name)
            raise MemoryError(_PLANTED)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        got = read_whole_and_close(path, *chunks)
        if threading.current_thread().name == "rank1" and path.name == name:
            reads.append(path)
            if len(reads) == nth:
                reader = sys._getframe(1)
                at.append((reader, reader.f_lineno))
                sys.setprofile(profile)
        return got

    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    return raised


@_GIT
@_SLOW
@pytest.mark.parametrize("flip", [True, False], ids=["wrong", "right"])
def test_checkout_raise_after_the_read_again_keeps_the_first_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool
) -> None:
    """The reader's first read of committed file l0 gets its first 100 bytes,
    byte 20 flipped under `wrong`, and then meets EIO, its read again gets the
    whole file, and once the read again returns, the reader's next call raises
    MemoryError. The wrong bytes of the first read break close_to_open beside
    the raise and the EIO, and right ones leave the raise and the EIO, the read
    judged by its read again. The raw doc counts the EIO. Its two ranks' git
    children take about 2 s, so it runs in the integration step."""
    reads = _cut_reads(monkeypatch, [(errno.EIO, flip)])
    raised = _raise_after_read(monkeypatch, "l0", 2)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert (
        reads,
        raised,
        codes,
        record["error"]["kind"],
        _semantics(record),
        json.loads((raw / "r1-read.json").read_text())["faults"],
    ) == (
        ["EIO", "whole"],
        ["l0"],
        [4, 4],
        "verify_mismatch" if flip else "scenario_error",
        [("close_to_open", True, 1, int(flip))],
        {"read EIO": 1},
    )
    words = (
        f"{_SHORT_L0}; {_L0_EIO}; rank 1 also failed, scenario_error: {_PLANTED}"
        if flip
        else f"{_PLANTED}; rank 1 also failed, io_error: {_L0_EIO}"
    )
    assert re.fullmatch(words, message), message


@_GIT
@_SLOW
@pytest.mark.parametrize("later", [False, True], ids=["same-line", "later-line"])
def test_checkout_raise_after_the_read_again_keeps_its_faults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: bool
) -> None:
    """The reader's first read of committed file l0 gets its first 100 bytes and
    then meets EIO, and its read again gets them with byte 20 flipped and then
    meets ENOENT. Once the read again returns, the reader's next call raises
    MemoryError, or under `later-line` its first call on a later line than the
    read's. The wrong bytes of the read again break close_to_open beside the
    raise, and the raw doc counts the EIO and then the ENOENT. Its two ranks' git
    children take about 2 s, so it runs in the integration step."""
    reads = _cut_reads(monkeypatch, [(errno.EIO, False), (errno.ENOENT, True)])
    raised = _raise_after_read(monkeypatch, "l0", 2, later)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    [raw] = (tmp_path / "out").glob("*-swarm")
    doc = json.loads((raw / "r1-read.json").read_text())
    assert (
        reads,
        raised,
        codes,
        record["error"]["kind"],
        _semantics(record),
        doc["faults"],
        list(doc["fault_first"]),
    ) == (
        ["EIO", "ENOENT"],
        ["l0"],
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
        {"read ENOENT": 1, "read EIO": 1},
        ["read EIO", "read ENOENT"],
    )
    words = f"{_SHORT_L0}; {_L0_EIO_ENOENT}; rank 1 also failed, scenario_error: "
    assert re.fullmatch(words + _PLANTED, message), message


@_GIT
@_SLOW
@pytest.mark.parametrize("short", [True, False], ids=["short", "whole"])
def test_checkout_raise_after_a_file_read_keeps_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, short: bool
) -> None:
    """Committed file l1 is cut to its first 100 bytes under `short`, and once
    the reader's read of l1 returns, the reader's next call raises MemoryError,
    inside the op. The short l1 breaks close_to_open beside the raise, and a
    whole l1 leaves the raise alone, the read judged. Its two ranks' git
    children take about 2 s, so it runs in the integration step."""
    real_run = swarm_checkout.CheckoutScenario.run_phase

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if short and phase.name == "read" and ctx.rank.rank == 1:
            os.truncate(ctx.workdir / "exp" / "r0-0" / "agents" / "l1", 100)
        real_run(self, phase, ctx, *rest)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    raised = _raise_after_read(monkeypatch, "l1", 1)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    assert (raised, codes, record["error"]["kind"], _semantics(record)) == (
        ["l1"],
        [4, 4],
        "verify_mismatch" if short else "scenario_error",
        [("close_to_open", True, 1, int(short))],
    )
    short_l1 = _SHORT_L0.replace("/l0", "/l1")
    words = f"{short_l1}; rank 1 also failed, scenario_error: {_PLANTED}"
    assert re.fullmatch(words if short else _PLANTED, message), message


@_GIT
@_SLOW
@pytest.mark.parametrize("planted", [True, False], ids=["planted", "control"])
def test_checkout_failed_fault_count_leaves_the_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, planted: bool
) -> None:
    """The reader's first read of committed file l0 gets its first 100 bytes and
    then meets EIO, and its read again gets the whole file with byte 20 flipped.
    Under `planted` the first count of the EIO in the reader's raw doc raises
    MemoryError. The read again still runs, and its wrong byte breaks
    close_to_open, with the MemoryError behind it, and the raw doc counts the
    EIO only when no count failed. Its two ranks' git children take about 2 s,
    so it runs in the integration step."""
    real_add = FaultTally.add
    added: list[str] = []

    def add(tally: FaultTally, where: str, fault: Fault) -> None:
        if planted and where == "reader r1 exp/r0-0 l0" and not added:
            added.append(fault.key)
            raise MemoryError(_PLANTED)
        real_add(tally, where, fault)

    reads = _cut_reads(monkeypatch, [(errno.EIO, False), (0, True)])
    monkeypatch.setattr(FaultTally, "add", add)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert (
        reads,
        added,
        codes,
        record["error"]["kind"],
        _semantics(record),
        json.loads((raw / "r1-read.json").read_text())["faults"],
    ) == (
        ["EIO", "whole"],
        ["read EIO"] if planted else [],
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
        {} if planted else {"read EIO": 1},
    )
    also = f"; rank 1 also failed, scenario_error: {_PLANTED}" if planted else ""
    assert re.fullmatch(f"{_SHORT_L0}; {_L0_EIO}{also}", message), message


@_GIT
@_SLOW
def test_checkout_raw_doc_counts_each_fault_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's first read and read again of committed files l0 and l1 each
    get 100 bytes and then meet an error, EIO then ENOSPC for l0 and ESTALE
    twice for l1. The closes after them fail with ENOSPC then ESTALE for l0 and
    EIO then nothing for l1. The raw doc counts each fault and keeps each key's
    first witness in the order the reader counts them, a file's first read error
    and close before the close and error of its read again. The check's faults
    hold the read ESTALEs and the read ENOSPC that left the read unjudged, and
    the run fails with io_error. Its two ranks' git children take about 2 s, so
    it runs in the integration step."""
    shuts: dict[str, list[str | None]] = {
        "l0": ["ENOSPC", "ESTALE"],
        "l1": ["EIO", None],
    }
    real_close = faults.close_fault

    def close_fault(fd: int, path: str | Path) -> Fault | None:
        shut = real_close(fd, path)
        name = Path(path).name
        if threading.current_thread().name == "rank1" and shuts.get(name):
            code = shuts[name].pop(0)
            return shut if code is None else Fault("close", code, str(path))
        return shut

    monkeypatch.setattr(faults, "close_fault", close_fault)
    reads = [
        _cut_reads(monkeypatch, [(errno.EIO, False), (errno.ENOSPC, False)]),
        _cut_reads(monkeypatch, [(errno.ESTALE, False)] * 2, "l1"),
    ]
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    [raw] = (tmp_path / "out").glob("*-swarm")
    doc = json.loads((raw / "r1-read.json").read_text())
    assert (
        reads,
        codes,
        record["error"]["kind"],
        _semantics(record),
        record["semantics"][0]["faults"],
        doc["faults"],
        list(doc["fault_first"]),
    ) == (
        [["EIO", "ENOSPC"], ["ESTALE", "ESTALE"]],
        [4, 4],
        "io_error",
        [("close_to_open", True, 0, 0)],
        {"read ENOSPC": 1, "read ESTALE": 2},
        {
            "close EIO": 1,
            "close ENOSPC": 1,
            "close ESTALE": 1,
            "read EIO": 1,
            "read ENOSPC": 1,
            "read ESTALE": 2,
        },
        [
            "read EIO",
            "close ENOSPC",
            "close ESTALE",
            "read ENOSPC",
            "read ESTALE",
            "close EIO",
        ],
    )


@_GIT
@_SLOW
def test_checkout_reads_again_outside_the_op_and_counts_after_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader's first read of committed file l0 gets its first 100 bytes and
    then meets ESTALE, so the reader reads l0 again. Its first reads of l0 and l1
    run inside the op's span, and the read again outside it but before the
    phase's window closes. The seeded bytes that judge the reads, and then the
    count of the raw doc, come after the window. Its two ranks' git children
    take about 2 s, so it runs in the integration step."""
    real_run = swarm_checkout.CheckoutScenario.run_phase
    real_keep = swarm_checkout.CheckoutScenario._keep_faults
    real_seed = swarm_checkout._commit_files
    real_finish = Recorder.finish
    recs: list[Recorder] = []
    events: list[tuple[str, bool]] = []

    def note(what: str) -> None:
        if threading.current_thread().name == "rank1" and recs:
            events.append((what, recs[0]._open[0] is not None))

    def run_phase(
        self: swarm_checkout.CheckoutScenario,
        phase: Any,
        ctx: RunContext,
        params: Any,
        rec: Recorder,
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1:
            recs.append(rec)
        real_run(self, phase, ctx, params, rec)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        note(path.name)
        return read_whole_and_close(path, *chunks)

    def finish(rec: Recorder, *args: Any, **kwargs: Any) -> Any:
        if recs and rec is recs[0]:
            note("finish")
        return real_finish(rec, *args, **kwargs)

    def seed(*args: Any) -> list[bytes]:
        note("seed")
        return real_seed(*args)

    def keep(self: swarm_checkout.CheckoutScenario, ctx: RunContext) -> None:
        note("count")
        real_keep(self, ctx)

    reads = _cut_reads(monkeypatch, [(errno.ESTALE, False)])
    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "_keep_faults", keep)
    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    monkeypatch.setattr(swarm_checkout, "_commit_files", seed)
    monkeypatch.setattr(Recorder, "finish", finish)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, _ = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    assert (reads, codes, events) == (
        ["ESTALE", "whole"],
        [0, 0],
        [
            ("l0", True),
            ("l1", True),
            ("l0", False),
            ("finish", False),
            ("seed", False),
            ("count", False),
        ],
    )


@_GIT
@_SLOW
def test_checkout_sigterm_before_the_first_file_read_ends_the_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SIGTERM reaches the reader in phase `read` at the line that starts its
    loop over the committed files of experiment r0-0, before the loop names the
    first file. The reader exits 143 and the run fails with the reader lost. It
    runs rank processes, since the signal ends the process it reaches, so it
    runs in the integration step."""
    notes = Notes(tmp_path / "notes.jsonl")
    real_run = swarm_checkout.CheckoutScenario.run_phase
    reader = swarm_checkout.CheckoutScenario._read
    lines, start = inspect.getsourcelines(reader)
    loop = next(
        start + i
        for i, line in enumerate(lines)
        if line.lstrip().startswith("for path")
    )

    def trace(frame: FrameType, event: str, arg: object) -> Any:
        if frame.f_code is not reader.__code__:
            return None
        if event == "line" and frame.f_lineno == loop:
            sys.settrace(None)
            notes.add("path" in frame.f_locals)
            signal.raise_signal(signal.SIGTERM)
        return trace

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name != "read" or ctx.rank.rank != 1:
            real_run(self, phase, ctx, *rest)
            return
        sys.settrace(trace)
        try:
            real_run(self, phase, ctx, *rest)
        finally:
            sys.settrace(None)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    assert (notes.read(), codes, record["error"]["kind"]) == (
        [False],
        [4, 143],
        "rank_lost",
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("wrong", [True, False], ids=["wrong", "right"])
def test_checkout_raised_read_keeps_its_error_and_the_faults_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: bool
) -> None:
    """The close after the reader's whole read of committed file l0 fails with
    EIO, and its read of l1, grown to 64 MiB of which all but the committed
    bytes are zeros under `wrong`, gets every byte and then runs out of
    descriptors. From that error until its reads are judged the reader's process
    may grow by 4 MiB only (RLIMIT_AS). The run fails with the EMFILE and the
    close EIO, which the raw doc counts, and the long l1 breaks close_to_open
    before both. It runs rank processes, since the limit holds for a whole
    process, so it runs in the integration step."""
    notes = Notes(tmp_path / "notes.jsonl")
    real_run = swarm_checkout.CheckoutScenario.run_phase
    real_judge = swarm_checkout.CheckoutScenario._judge_reads
    real_chunks = faults._chunks
    real_close = faults.close_fault
    limit = resource.getrlimit(resource.RLIMIT_AS)

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if wrong and phase.name == "read" and ctx.rank.rank == 1:
            os.truncate(ctx.workdir / "exp" / "r0-0" / "agents" / "l1", 64 << 20)
        real_run(self, phase, ctx, *rest)

    def chunks(fd: int) -> Iterator[bytes]:
        yield from real_chunks(fd)
        reader = threading.current_thread().name == "rank1"
        if reader and os.readlink(f"/proc/self/fd/{fd}").endswith("/l1"):
            size = int(Path("/proc/self/statm").read_text().split()[0])
            cap = size * os.sysconf("SC_PAGE_SIZE") + (4 << 20)
            notes.add("capped")
            resource.setrlimit(resource.RLIMIT_AS, (cap, limit[1]))
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    def close_fault(fd: int, path: str | Path) -> Fault | None:
        shut = real_close(fd, path)
        reader = threading.current_thread().name == "rank1"
        if reader and shut is None and Path(path).name == "l0":
            return Fault("close", "EIO", str(path))
        return shut

    def judge(self: swarm_checkout.CheckoutScenario, *args: Any) -> None:
        try:
            real_judge(self, *args)
        finally:
            resource.setrlimit(resource.RLIMIT_AS, limit)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "_judge_reads", judge)
    monkeypatch.setattr(faults, "_chunks", chunks)
    monkeypatch.setattr(faults, "close_fault", close_fault)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    message = record["error"]["message"].replace(workdir, "<w>")
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert (
        notes.read(),
        codes,
        record["error"]["kind"],
        _semantics(record),
        json.loads((raw / "r1-read.json").read_text())["faults"],
    ) == (
        ["capped"],
        [4, 4],
        "verify_mismatch" if wrong else "scenario_error",
        [("close_to_open", True, int(wrong), int(wrong))],
        {"close EIO": 1},
    )
    closed = (
        "read faults: close EIO 1, first reader r1 exp/r0-0 l0: close of "
        f"<w>/exp/r0-0/agents/l0 raised EIO; {int(wrong)} of {int(wrong)} reads "
        "checked"
    )
    emfile = re.escape(f"read of <w>/exp/r0-0/agents/l1 {EMFILE_WORDS}")
    words = (
        f"{_SHORT_L0.replace('/l0', '/l1')}; {re.escape(closed)}; "
        f"rank 1 also failed, scenario_error: {emfile}"
        if wrong
        else f"{emfile}; rank 1 also failed, io_error: {re.escape(closed)}"
    )
    assert re.fullmatch(words, message), message


@_GIT
@_SLOW
@pytest.mark.parametrize("probe", ["wrong-file", "wrong-tip", "right-files"])
def test_checkout_unread_files_decide_no_plan_by_themselves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    probe: str,
) -> None:
    """The reader's every read of a committed file fails with EIO after the files
    it lists first: none under `wrong-tip`, where it also sees another tip than
    the experimenter recorded, and l0 under `wrong-file`, whose bytes in place
    are wrong at their full length, and under `right-files`, where they are
    right. `prism report --plan` judges the record beside a healthy retry: the
    known wrong tip or file fails the plan, which the retry cannot pass, and the
    unread file alone invents no corruption, so the retry passes it. Its two runs
    of two ranks' git children take about 2 s, so it runs in the integration
    step."""
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    unread = {"wrong-file": {"l1"}, "wrong-tip": {"l0", "l1"}, "right-files": {"l1"}}
    real_run = swarm_checkout.CheckoutScenario.run_phase

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1 and probe == "wrong-file":
            first = ctx.workdir / "exp" / "r0-0" / "agents" / "l0"
            data = bytearray(first.read_bytes())
            data[20] ^= 1
            first.write_bytes(data)
        real_run(self, phase, ctx, *rest)

    def run_git(*args: Any, **kwargs: Any) -> bytes:
        reader = threading.current_thread().name == "rank1"
        if probe == "wrong-tip" and reader and "rev-parse" in args:
            return b"0" * 40 + b"\n"
        return workflow.run_git(*args, **kwargs)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        if path.name in unread[probe] and threading.current_thread().name == "rank1":
            return Fault("read", "EIO", str(path)), None
        return read_whole_and_close(path, *chunks)

    paths = [tmp_path / "faulted.json", tmp_path / "healthy.json"]
    with monkeypatch.context() as faulted:
        faulted.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
        faulted.setattr(swarm_checkout, "run_git", run_git)
        faulted.setattr(swarm_checkout, "read_whole_and_close", read)
        codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, faulted)
    next((tmp_path / "out").glob("*.json")).rename(paths[0])
    healthy, _ = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    next((tmp_path / "out").glob("*.json")).rename(paths[1])
    judged = judge_attempts(tmp_path, "swarm.checkout", 2, params, paths, capsys)
    agents = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents"
    first = min(unread[probe])
    eio = (
        f"read faults: read EIO {2 * len(unread[probe])}, first reader r1 exp/r0-0 "
        f"{first}: read of {re.escape(agents)}/{first} raised EIO; "
    )
    shown = {
        "wrong-file": f"of [0-9a-f]{{40}}: {re.escape(agents)}/l0 is short or wrong",
        "wrong-tip": f"saw tip {'0' * 40}, recorded [0-9a-f]{{40}}",
    }
    if probe in shown:
        violated = (
            f"close_to_open violated 1 of 1, first reader r1 read 0 {shown[probe]}"
        )
        words = f"{violated}; {eio}1 of 1 reads checked"
        kind, semantics, verdict = (
            "verify_mismatch",
            [("close_to_open", True, 1, 1)],
            "fail",
        )
    else:
        words = f"{eio}0 of 1 reads checked"
        kind, semantics, verdict = "io_error", [("close_to_open", True, 0, 0)], "pass"
    assert (
        codes,
        record["error"]["kind"],
        _semantics(record),
        healthy,
        judged.code,
        judged.verdict,
    ) == ([4, 4], kind, semantics, [0, 0], 5 if verdict == "fail" else 0, verdict)
    assert re.fullmatch(words, record["error"]["message"]), record["error"]


@_GIT
@_SLOW
@pytest.mark.parametrize("defect", ["wrong-tip", "short-file"])
def test_checkout_keeps_a_wrong_tip_past_an_unread_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """The reader sees another tip than the experimenter recorded, or reads a
    committed file cut short, while its read of the experiment's other file
    raises EIO in the op and on the read after it. The run fails with
    `close_to_open` naming the defect, with the EIO after it. Its two ranks' git
    children take about 3 s, so it runs in the integration step."""
    real_run = swarm_checkout.CheckoutScenario.run_phase

    def run_phase(
        self: swarm_checkout.CheckoutScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        if phase.name == "read" and ctx.rank.rank == 1 and defect == "short-file":
            os.truncate(ctx.workdir / "exp" / "r0-0" / "agents" / "l0", 100)
        real_run(self, phase, ctx, *rest)

    def run_git(*args: Any, **kwargs: Any) -> bytes:
        reader = threading.current_thread().name == "rank1"
        if defect == "wrong-tip" and reader and "rev-parse" in args:
            return b"0" * 40 + b"\n"
        return workflow.run_git(*args, **kwargs)

    def read(path: Path, *chunks: list[bytes]) -> tuple[bytes | Fault, Fault | None]:
        if path.name == "l1" and threading.current_thread().name == "rank1":
            return Fault("read", "EIO", str(path)), None
        return read_whole_and_close(path, *chunks)

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "run_phase", run_phase)
    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    monkeypatch.setattr(swarm_checkout, "read_whole_and_close", read)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 1,
    }
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    agents = f"{tmp_path}/prism-{record['run_id']}/exp/r0-0/agents"
    shown = {
        "wrong-tip": f"saw tip {'0' * 40}, recorded [0-9a-f]{{40}}",
        "short-file": f"of [0-9a-f]{{40}}: {re.escape(agents)}/l0 is short or wrong",
    }[defect]
    eio = f"read of {agents}/l1 raised EIO"
    assert (codes, record["error"]["kind"], _semantics(record)) == (
        [4, 4],
        "verify_mismatch",
        [("close_to_open", True, 1, 1)],
    )
    assert re.fullmatch(
        f"close_to_open violated 1 of 1, first reader r1 read 0 {shown}; read "
        f"faults: read EIO 2, first reader r1 exp/r0-0 l1: {re.escape(eio)}; 1 of "
        "1 reads checked",
        record["error"]["message"],
    ), record["error"]


def _hold_checkout_branch_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    real = swarm_checkout.CheckoutScenario._fork

    def fork(
        self: swarm_checkout.CheckoutScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        rec: Recorder,
    ) -> None:
        lock = ctx.workdir / "repo.git/refs/heads/exp/r0-1.lock"
        lock.parent.mkdir(parents=True)
        lock.write_bytes(b"")
        try:
            real(self, phase, ctx, rec)
        finally:
            lock.unlink()

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "_fork", fork)


@_GIT
@_SLOW
def test_checkout_locked_add_any_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Another holder's real lock file, held through the fork phase, still counts
    # as a lock under a German locale, where git with gettext translates it.
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    probe = subprocess.run(
        ["git", "-C", "/", "rev-parse"], env=env, capture_output=True, check=False
    )
    if b"not a git repository" in probe.stderr:
        pytest.skip("git prints untranslated messages")
    _hold_checkout_branch_lock(monkeypatch)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    error = record["error"]
    assert (codes, error["kind"], _rows(record)) == (
        [4],
        "verify_mismatch",
        [("fork", 3, 0), ("commit", 2, 16384), ("remove", 2, 0)],
    )
    assert error["message"].startswith(
        "flock_exclusion violated 1 of 3, first r0 exp/r0-1: fatal: cannot lock ref"
    ), error


@_GIT
@_SLOW
def test_checkout_locked_add_accepts_real_git_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git's whole lock reply counts as a competing add, advice included. This
    run starts real git children that each take about 20 ms on the dev host."""
    _hold_checkout_branch_lock(monkeypatch)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)

    hub = tmp_path / f"prism-{record['run_id']}" / "repo.git"
    message = (
        "flock_exclusion violated 1 of 3, first r0 exp/r0-1: fatal: cannot lock ref "
        f"'refs/heads/exp/r0-1': Unable to create '{hub}/refs/heads/exp/r0-1.lock': "
        "File exists."
    )
    assert (codes, record["error"], _rows(record)) == (
        [4],
        _error(message, "verify_mismatch"),
        [("fork", 3, 0), ("commit", 2, 16384), ("remove", 2, 0)],
    )


@_GIT
@_SLOW
def test_checkout_half_made_add_counts_in_any_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real git's line about another add's half-made entry counts as a competing add
    # under a German locale too, since every git child runs with LC_ALL=C.
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")
    hubs: list[Path] = []

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" not in args or "exp/r0-1" not in args:
            return workflow.run_git(*args, **kwargs)
        git_dir = next(arg for arg in args if arg.startswith("--git-dir="))
        hub = Path(git_dir.removeprefix("--git-dir="))
        entry = hub / "worktrees/r9-0"
        entry.mkdir(parents=True)
        (entry / "gitdir").write_text(f"{hub.parent}/exp/r9-0/.git\n")
        (entry / "commondir").touch()
        hubs.append(hub)
        try:
            return workflow.run_git(*args, **kwargs)
        finally:
            shutil.rmtree(entry)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)
    [hub] = hubs
    assert (codes, record["error"], _rows(record)) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": "flock_exclusion violated 1 of 3, first r0 exp/r0-1: "
            f"fatal: failed to read {hub}/worktrees/r9-0/commondir: Success",
            "rank": 0,
            "capability": None,
        },
        [("fork", 3, 0), ("commit", 2, 16384), ("remove", 2, 0)],
    )


def _sshfs(path: str) -> TargetInfo:
    return TargetInfo(
        path_template=path,
        path=path,
        fs_type="fuse.sshfs",
        block_size=4096,
        direct_io_supported=False,
        mount_source="host:/export",
        mount_options={},
    )


@_GIT
@_SLOW
@pytest.mark.parametrize("probe", [posix.target_info, _sshfs], ids=["local", "fuse"])
@pytest.mark.parametrize(
    ("obstruction", "tail"),
    [
        pytest.param("exp", "/exp/r0-0/.git': Not a directory", id="every-add"),
        pytest.param("exp/r0-1", "/exp/r0-1' already exists", id="one-add"),
        pytest.param(
            "repo.git/worktrees",
            "/repo.git/worktrees/r0-0': Not a directory",
            id="own-admin-dir",
        ),
    ],
)
def test_checkout_git_error_ends_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[str], TargetInfo],
    obstruction: str,
    tail: str,
) -> None:
    # A file in a worktree's way makes git fail with no other holder of the lock: a
    # git failure, not a lock verdict, whatever the mount promises. A file named
    # exp or repo.git/worktrees fails every add with ENOTDIR, and one named
    # exp/r0-1 only the second.
    real = swarm_checkout.CheckoutScenario.setup

    def setup(
        self: swarm_checkout.CheckoutScenario,
        ctx: RunContext,
        params: swarm_checkout.CheckoutParams,
    ) -> None:
        real(self, ctx, params)
        (ctx.workdir / obstruction).parent.mkdir(exist_ok=True)
        (ctx.workdir / obstruction).write_bytes(b"obstruction")

    monkeypatch.setattr(swarm_checkout.CheckoutScenario, "setup", setup)
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch, probe=probe
    )
    error = record["error"]
    assert (codes, error["kind"], error["rank"], record["phases"]) == (
        [4],
        "scenario_error",
        0,
        [],
    )
    # git's own message, not the one for an experimenter whose adds all failed.
    assert error["message"].startswith("git --git-dir="), error
    assert error["message"].endswith(tail), error


@_GIT
@_SLOW
@pytest.mark.parametrize("probe", [posix.target_info, _sshfs], ids=["local", "fuse"])
def test_checkout_add_that_cannot_read_another_entry_ends_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: Callable[[str], TargetInfo]
) -> None:
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r0-1" in args:
            raise _failed_git(
                args,
                _ADMIN_EIO + "\n",
                128,
                message="git worktree add exited 128\n" + _ADMIN_EIO,
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch, probe=probe
    )
    assert (codes, record["error"], record["phases"], record["semantics"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": "git worktree add exited 128\n" + _ADMIN_EIO,
            "rank": 0,
            "capability": None,
        },
        [],
        [],
    )


_HEAD_LOCKED = "fatal: Unable to create '/h/repo.git/HEAD.lock': File exists."


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("probe", "error", "semantics"),
    [
        pytest.param(
            posix.target_info,
            {
                "kind": "verify_mismatch",
                "message": f"flock_exclusion violated 1 of 2, first r1 exp/r1-0: "
                f"{_HEAD_LOCKED}",
                "rank": 1,
                "capability": None,
            },
            [("flock_exclusion", True, 2, 1)],
            id="local",
        ),
        pytest.param(
            _sshfs,
            {
                "kind": "scenario_error",
                "message": f"r1 forked none of its 1 experiments, first {_HEAD_LOCKED}",
                "rank": 1,
                "capability": None,
            },
            [("flock_exclusion", False, 2, 1)],
            id="fuse",
        ),
    ],
)
def test_checkout_no_experiment_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe: Callable[[str], TargetInfo],
    error: dict[str, object],
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    # Rank 1's one add meets another git's lock file. A mount that promises flock
    # reports that violation; on one that does not, the lock verdict passes and
    # the experimenter that ran nothing fails the run.
    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "add" in args and "exp/r1-0" in args:
            raise _failed_git(
                args,
                _HEAD_LOCKED + "\n",
                128,
                message=f"git worktree add exited 128\n{_HEAD_LOCKED}",
            )
        return workflow.run_git(*args, **kwargs)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {**_CHECKOUT, "experiments_per_rank": 1}
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, probe=probe
    )
    assert (codes, record["error"], _semantics(record)) == ([4, 4], error, semantics)


@_GIT
def test_checkout_hub_seed_error_ends_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's commit of the seeded tree to the hub fails in setup. Rank 1 waits
    for the hub in the same step, so both ranks end with rank 0's error and
    neither creates an experiment."""

    def commit_tree(src: str, hub: str) -> None:
        raise posix.IoError(f"{hub} denies create: EACCES")

    monkeypatch.setattr(swarm_checkout, "commit_tree", commit_tree)
    params = {**_CHECKOUT, "readers": 0}
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    hub = f"{tmp_path}/prism-{record['run_id']}/repo.git"
    assert (codes, record["error"], record["phases"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": f"{hub} denies create: EACCES",
            "rank": 0,
            "capability": None,
        },
        [],
    )


def test_sqlite_schema_error_meets_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A directory named shared.sqlite makes rank 0's schema creation fail with a
    # real SQLite error in the setup step, so both ranks raise that failure and
    # rank 1 never connects.
    real = os.makedirs

    def makedirs(path: Any, *args: Any, **kwargs: Any) -> None:
        real(path, *args, **kwargs)
        if str(path).endswith("/db"):
            os.mkdir(f"{path}/shared.sqlite")

    monkeypatch.setattr(os, "makedirs", makedirs)
    params = {"placement": "same_node", "share": "file", "journal": "delete"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "unable to open database file",
            "rank": 0,
            "capability": None,
        },
    )


class _StuckRemove:
    """Stands in for `run_git` and the scenarios' sleep, and fails each `worktree
    remove` with `stderr`.

    Under `Directory not empty` each remove fails leaving what real git leaves: the
    worktree is gone from the hub, and its directory holds a silly-renamed file that
    this process has open and ten files a lazy-deleting server still lists. Unless
    `clears` is 0, unlink raises EBUSY for the silly-renamed file and ENOENT for the
    other files until the `clears`-th 1 s sleep, as the server catches up. Under None
    these errors persist. Every run uses the stepped clock `clock`, so a fault hook
    can move time forward, and no stonewall, which such a step would pass."""

    def __init__(self, stderr: str, clears: int | None) -> None:
        self.stderr, self.clears = stderr, clears
        self.clock = SteppedClock()
        self.agents: list[str] = []
        self.failures: list[str] = []
        self.slept: list[int] = []
        self.me = {
            "pid": os.getpid(),
            "comm": Path("/proc/self/comm").read_text().strip(),
        }
        self._held: list[int] = []
        self._blocked: dict[tuple[int, int], int] = {}

    def run_git(self, *args: str, **kwargs: Any) -> bytes:
        if "remove" not in args:
            return workflow.run_git(*args, **kwargs)
        tree = args[-1]
        if "not empty" in self.stderr:
            workflow.run_git(*args)
            agents = f"{tree}/agents"
            self.agents.append(agents)
            os.makedirs(agents)
            self._held.append(os.open(f"{agents}/.nfs01", os.O_CREAT | os.O_RDONLY))
            for j in reversed(range(10)):
                Path(f"{agents}/l{j}").touch()
            if self.clears != 0:
                for path in Path(agents).iterdir():
                    st = path.stat()
                    self._blocked[st.st_dev, st.st_ino] = (
                        errno.EBUSY if path.name == ".nfs01" else errno.ENOENT
                    )
        stderr = f"error: failed to delete '{tree}': {self.stderr}\n"
        failed = _failed_git(args, stderr, 255)
        self.failures.append(failed.message)
        raise failed

    def unlink(
        self,
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        if self._blocked:
            try:
                st = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                pass
            else:
                code = self._blocked.get((st.st_dev, st.st_ino))
                if code is not None:
                    raise OSError(code, os.strerror(code), path)
        self._real_unlink(path, dir_fd=dir_fd)

    def sleep(self, ns: int) -> None:
        self.slept.append(ns)
        time.sleep(0.01)
        if len(self.slept) == self.clears:
            self._blocked.clear()

    def run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, experiments: int
    ) -> tuple[list[int], dict[str, Any]]:
        """Run `swarm.checkout` on one rank with `experiments` experiments, then
        close the held files."""
        self._real_unlink = os.unlink
        monkeypatch.setattr(os, "unlink", self.unlink)
        monkeypatch.setattr(swarm_checkout, "run_git", self.run_git)
        params = {**_CHECKOUT, "experiments_per_rank": experiments, "duration_s": None}
        try:
            return run_ranks(
                "swarm.checkout",
                tmp_path,
                params,
                1,
                monkeypatch,
                sleep=self.sleep,
                clock=self.clock,
            )
        finally:
            for fd in self._held:
                os.close(fd)


_REMOVE_LEFTOVERS = [
    {"path": "exp/r0-0/agents", "silly_rename": False},
    {"path": "exp/r0-0/agents/.nfs01", "silly_rename": True},
    {"path": "exp/r0-0/agents/l0", "silly_rename": False},
    {"path": "exp/r0-0/agents/l1", "silly_rename": False},
    {"path": "exp/r0-0/agents/l2", "silly_rename": False},
    {"path": "exp/r0-0/agents/l3", "silly_rename": False},
    {"path": "exp/r0-0/agents/l4", "silly_rename": False},
    {"path": "exp/r0-0/agents/l5", "silly_rename": False},
    {"path": "exp/r0-0/agents/l6", "silly_rename": False},
    {"path": "exp/r0-0/agents/l7", "silly_rename": False},
]


@_GIT
@_SLOW
@pytest.mark.parametrize(
    ("code", "held", "admin_error"),
    [
        pytest.param(255, False, "Input/output error", id="admin-eio"),
        pytest.param(255, False, "Directory not empty", id="admin-not-empty"),
        pytest.param(-15, False, None, id="terminated"),
        pytest.param(255, True, None, id="held"),
    ],
)
def test_checkout_requires_a_whole_leftover_remove_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    held: bool,
    admin_error: str | None,
) -> None:
    """A remove with an admin error, signal, or held output skips the fallback.
    This run starts real git children that each take about 20 ms on the dev host."""

    def run_git(*args: str, **kwargs: Any) -> bytes:
        if "remove" not in args or not args[-1].endswith("/exp/r0-1"):
            return workflow.run_git(*args, **kwargs)
        tree = Path(args[-1])
        hub = tree.parent.parent / "repo.git"
        stderr = f"error: failed to delete '{tree}': Directory not empty\n"
        if admin_error:
            assert tree.is_dir()
            assert (hub / "worktrees/r0-1").is_dir()
            if admin_error == "Directory not empty":
                shutil.rmtree(tree)
                stderr = ""
            stderr += f"error: failed to delete '{hub}/worktrees/r0-1': {admin_error}\n"
        else:
            workflow.run_git(*args, **kwargs)
            tree.mkdir()
            (tree / "kept").touch()
        raise _failed_git(args, stderr, code, held=held)

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    codes, record = run_ranks("swarm.checkout", tmp_path, _CHECKOUT, 1, monkeypatch)

    workdir = tmp_path / f"prism-{record['run_id']}"
    hub, tree = workdir / "repo.git", workdir / "exp/r0-1"
    message = f"git --git-dir={hub} worktree remove --force {tree} exited {code}"
    if held:
        message += ", and a process it started still holds its output 1 s later"
    elif admin_error != "Directory not empty":
        message += f"\nerror: failed to delete '{tree}': Directory not empty"
    if admin_error:
        message += f"\nerror: failed to delete '{hub}/worktrees/r0-1': {admin_error}"
    assert (codes, record["error"]) == ([4], _error(message))
    [raw] = (tmp_path / "out").glob("*-swarm/r0-remove.json")
    assert json.loads(raw.read_text())["remove_fallbacks"] == 0


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("experiments", "clears", "retries"),
    [
        # Two experiments show the per-rank counts add up; each extra one costs a
        # fork, a commit, and a /proc scan for holders.
        pytest.param(2, 0, 0, id="fallback"),
        pytest.param(1, 2, 2, id="retry"),
    ],
)
def test_checkout_remove_not_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    experiments: int,
    clears: int,
    retries: int,
) -> None:
    """Each case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    stuck = _StuckRemove("Directory not empty", clears)
    admin: list[bool] = []
    _before_verify(
        monkeypatch,
        lambda git_dir: admin.append(
            os.path.exists(f"{git_dir.removeprefix('--git-dir=')}/worktrees")
        ),
    )
    codes, record = stuck.run(tmp_path, monkeypatch, experiments)
    assert (codes, stuck.slept) == ([0], [10**9] * retries), record["error"]
    assert _rows(record) == [
        ("fork", experiments, 0),
        ("commit", experiments, 8192 * experiments),
        ("remove", experiments, 0),
    ]
    # The retries' sleeps count in the remove op, and the hub keeps no worktree.
    assert record["phases"][2]["latency"]["min_ns"] >= retries * 10**7
    assert admin == [False]
    [raw] = (tmp_path / "out").glob("*-swarm/r0-remove.json")
    # Each rank keeps the first 10 leftovers.
    left = [("agents", False), ("agents/.nfs01", True)]
    left += [(f"agents/l{j}", False) for j in range(10)]
    assert json.loads(raw.read_text()) == {
        "remove_retries": retries,
        "remove_fallbacks": experiments,
        "leftovers": [
            {"path": f"exp/r0-{n}/{path}", "silly_rename": silly}
            for n in range(experiments)
            for path, silly in left
        ][:10],
        "holders": [stuck.me] * experiments,
    }
    # The rank's 10 samples come from the first tree, whose agents/.nfs01 is the
    # one silly rename among them.
    assert record["phases"][2]["hazards"]["leftovers"] == {
        "fallbacks": experiments,
        "retries": retries,
        "silly_renamed": 1,
        "enotempty": 0,
        "witness": "r0 exp/r0-0/agents left after git worktree remove",
    }


@pytest.mark.integration
@_GIT
def test_checkout_remove_fallback_runs_outside_the_hub_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It starts git children and took 1.5 s or more in each of two local 2-CPU runs,
    so it runs with the integration tests."""
    # git has dropped the worktree from the hub when the fallback starts, so each
    # rmtree retry sleeps with hub.lock free for the other experimenters, and the
    # remove op still holds the retries' time.
    stuck = _StuckRemove("Directory not empty", 2)
    free: list[bool] = []
    real_sleep = stuck.sleep

    def sleep(ns: int) -> None:
        [lock] = tmp_path.rglob("hub.lock")
        fd = os.open(lock, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free.append(True)
        except BlockingIOError:
            free.append(False)
        finally:
            os.close(fd)
        real_sleep(ns)

    stuck.sleep = sleep  # type: ignore[method-assign]
    codes, record = stuck.run(tmp_path, monkeypatch, 1)
    assert (codes, free) == ([0], [True, True]), record["error"]
    assert record["phases"][2]["latency"]["min_ns"] >= 2 * 10**7


@_GIT
@pytest.mark.parametrize(
    ("stderr", "clears", "retries", "kind", "message", "fallbacks"),
    [
        pytest.param(
            "Directory not empty",
            None,
            5,
            "io_error",
            "exp/r0-0 is left after 5 rmtree retries 1 s apart, holding "
            "exp/r0-0/agents, exp/r0-0/agents/.nfs01, "
            + ", ".join(f"exp/r0-0/agents/l{j}" for j in range(8))
            + ", held by {comm} {pid}, with remove_retries 5 and "
            "remove_fallbacks 1 on this rank, after {failure}",
            1,
            id="survives",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "fatal: planted", 0, 0, "scenario_error", "{failure}", 0, id="other_error"
        ),
    ],
)
def test_checkout_remove_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    clears: int | None,
    retries: int,
    kind: str,
    message: str,
    fallbacks: int,
) -> None:
    """Its `survives` case starts git children and took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    stuck = _StuckRemove(stderr, clears)
    codes, record = stuck.run(tmp_path, monkeypatch, 1)
    # The runner's removal of the workdir leaves a survivor in place rather than
    # replacing the run's error with its own.
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        kind,
        message.format(**stuck.me, failure=stuck.failures[0]),
    )
    assert stuck.slept == [10**9] * retries
    assert [a for a in stuck.agents if os.path.exists(a)] == stuck.agents
    raw_docs = list((tmp_path / "out").glob("*-swarm/r0-remove.json"))
    assert len(raw_docs) == 1
    assert json.loads(raw_docs[0].read_text()) == {
        "remove_retries": retries,
        "remove_fallbacks": fallbacks,
        "leftovers": _REMOVE_LEFTOVERS if fallbacks else [],
        "holders": [stuck.me] if fallbacks else [],
    }


@_GIT
def test_checkout_leftover_scan_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leftover directory that the sample walk cannot list fails the run with
    the storage error, not a sample that leaves the directory out."""
    stuck = _StuckRemove("Directory not empty", 0)
    fail_scan(monkeypatch, "agents")
    codes, record = stuck.run(tmp_path, monkeypatch, 1)
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted scan failure: '{stuck.agents[0]}'",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.integration
@_GIT
@pytest.mark.parametrize(
    ("after_deletion", "kind", "message", "phases"),
    [
        pytest.param(
            False,
            "io_error",
            "remove faults: lstat EIO 1, first r0 remove exp/r0-0: "
            "lstat of {tree} raised EIO; 0 of 0 removes checked",
            [("fork", 1, {}), ("commit", 1, {}), ("remove", 0, {"EIO": 1})],
            id="deletion",
        ),
        pytest.param(
            True,
            "scenario_error",
            "[Errno 5] planted stat failure: '{tree}'",
            [("fork", 1, {}), ("commit", 1, {})],
            id="after-deletion",
        ),
    ],
)
def test_checkout_leftover_stat_error_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after_deletion: bool,
    kind: str,
    message: str,
    phases: list[tuple[str, int, dict[str, int]]],
) -> None:
    """A leftover directory whose lstat raises EIO fails the run with the storage
    error, not a remove counted as done. Under `deletion` every lstat of it raises,
    so rmtree cannot remove it. Under `after-deletion` only an lstat once rmtree has
    removed it raises, since only ENOENT there counts it as removed. It starts git
    children and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    stuck = _StuckRemove("Directory not empty", 0)
    real = os.lstat

    def lstat(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if any(str(path) == os.path.dirname(a) for a in stuck.agents) and (
            not after_deletion or not os.path.exists(path)
        ):
            raise OSError(errno.EIO, "planted stat failure", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    codes, record = stuck.run(tmp_path, monkeypatch, 1)
    tree = os.path.dirname(stuck.agents[0])
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": kind,
            "message": message.format(tree=tree),
            "rank": 0,
            "capability": None,
        },
    )
    assert [
        (p["name"], p["ops"], p["errno_counts"]) for p in record["phases"]
    ] == phases


@pytest.mark.integration
@_GIT
def test_checkout_fallback_rmtree_error_fails_the_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO that the fallback deletion meets fails the remove op, with no retry,
    and then the run. It starts git children and took 4.3 s in a local run, so it
    runs with the integration tests."""
    stuck = _StuckRemove("Directory not empty", 0)
    met: list[str] = []
    real = os.unlink

    def unlink(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
    ) -> None:
        if str(path) == "l3" and not met:
            met.append(str(path))
            raise OSError(errno.EIO, "planted unlink failure", str(path))
        real(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)
    codes, record = stuck.run(tmp_path, monkeypatch, 1)
    tree = os.path.dirname(stuck.agents[0])
    assert (codes, record["error"], met, stuck.slept) == (
        [4],
        {
            "kind": "io_error",
            "message": "remove faults: unlink EIO 1, first r0 remove exp/r0-0: "
            f"unlink of {tree}/agents/l3 raised EIO; 0 of 0 removes checked",
            "rank": 0,
            "capability": None,
        },
        ["l3"],
        [],
    )
    assert [(p["name"], p["ops"], p["errno_counts"]) for p in record["phases"]] == [
        ("fork", 1, {}),
        ("commit", 1, {}),
        ("remove", 0, {"EIO": 1}),
    ]
    [raw] = (tmp_path / "out").glob("*-swarm/r0-remove.json")
    assert json.loads(raw.read_text()) == {
        "remove_retries": 0,
        "remove_fallbacks": 1,
        "leftovers": _REMOVE_LEFTOVERS,
        "holders": [stuck.me],
    }


@_GIT
@_SLOW
def test_checkout_samples_only_first_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every remove falls back, and the leftover walk and the /proc scan for holders
    # each step the clock an hour. With one sample per rank, only the first of the
    # three remove ops runs them.
    hour = 3600 * 10**9
    stuck = _StuckRemove("Directory not empty", 0)
    real_leftovers, real_holders = swarm_checkout._leftovers, swarm_checkout._holders

    def slow_leftovers(tree: str, workdir: str) -> list[dict[str, str | bool]]:
        stuck.clock.step(hour)
        return real_leftovers(tree, workdir)

    def slow_holders(tree: str) -> list[dict[str, int | str]]:
        stuck.clock.step(hour)
        return real_holders(tree)

    # Private: the sample bound has no output; it shows only as samplers' latency.
    monkeypatch.setattr(swarm_checkout, "_leftovers", slow_leftovers)
    monkeypatch.setattr(swarm_checkout, "_holders", slow_holders)
    monkeypatch.setattr(swarm_checkout, "_SAMPLES", 1)
    codes, record = stuck.run(tmp_path, monkeypatch, 3)
    assert codes == [0], record["error"]
    latency = record["phases"][2]["latency"]
    assert (latency["max_ns"] >= 2 * hour, latency["p50_ns"] < hour) == (
        True,
        True,
    )
    [raw] = (tmp_path / "out").glob("*-swarm/r0-remove.json")
    assert json.loads(raw.read_text()) == {
        "remove_retries": 0,
        "remove_fallbacks": 3,
        "leftovers": [{"path": "exp/r0-0/agents", "silly_rename": False}],
        "holders": [stuck.me],
    }


def _eio(*args: object) -> Any:
    raise OSError(errno.EIO, "injected EIO")


def _fail_ref_listing(*args: str, **kwargs: Any) -> bytes:
    if "for-each-ref" in args:
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, "injected for-each-ref failure")
    return workflow.run_git(*args, **kwargs)


@pytest.mark.parametrize(
    ("scenario", "world", "params", "owner", "attr", "fake", "error"),
    [
        pytest.param(
            "swarm.state",
            2,
            _STATE,
            swarm_state.StateScenario,
            "_read_store",
            _eio,
            {"kind": "scenario_error", "message": "[Errno 5] injected EIO"},
            id="state",
        ),
        pytest.param(
            "swarm.checkout",
            2,
            _CHECKOUT,
            swarm_checkout,
            "run_git",
            _fail_ref_listing,
            {"kind": "scenario_error", "message": "injected for-each-ref failure"},
            id="checkout",
            marks=[_GIT, pytest.mark.integration],
        ),
    ],
)
def test_rank0_verify_read_failure_ends_every_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    world: int,
    params: dict[str, Any],
    owner: object,
    attr: str,
    fake: Callable[..., Any],
    error: dict[str, object],
) -> None:
    """Only rank 0 reads shared storage in verify. Its failed read still meets the
    other ranks in the agreement of verify, so every rank ends with rank 0's error, no rank
    hangs, and teardown removes everything. Its `checkout` case starts git children
    and took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setattr(owner, attr, fake)
    codes, record = run_ranks(scenario, tmp_path, params, world, monkeypatch)
    assert (codes, record["status"], record["error"]) == (
        [4] * world,
        "failed",
        {**error, "rank": 0, "capability": None},
    )
    assert (sorted(os.listdir(tmp_path)), os.listdir(tmp_path / "tmp")) == (
        ["out", "tmp"],
        [],
    )


_WALL = 300 * 10**9


@pytest.mark.parametrize(
    ("name", "params", "version", "walls"),
    [
        (
            "swarm.board",
            {},
            13,
            {"visibility": _WALL, "race": None, "race-publish": None},
        ),
        (
            "swarm.checkout",
            {},
            14,
            {"fork": _WALL, "commit": _WALL, "read": _WALL, "remove": _WALL},
        ),
        (
            "swarm.publish",
            {"browses": 1, "reap": True},
            13,
            {"publish": _WALL, "evaluate": _WALL, "browse": _WALL, "reap": None},
        ),
        ("swarm.sqlite", {}, 10, {"txn": _WALL}),
        ("swarm.state", {}, 10, {"update": _WALL}),
        ("swarm.state", {"duration_s": None}, 10, {"update": None}),
        # 1.7 ns rounds to 2 ns, where truncating would give 1 ns.
        ("swarm.sqlite", {"duration_s": 1.7e-9}, 10, {"txn": 2}),
    ],
)
def test_duration_s_sets_each_stonewall(
    name: str, params: dict[str, Any], version: int, walls: dict[str, int | None]
) -> None:
    scenario = load_scenario(name)
    phases = scenario().phases(scenario.Params.model_validate(params))
    assert (scenario.version, {p.name: p.stonewall_ns for p in phases}) == (
        version,
        walls,
    )


def _stepping(
    step: Callable[[int], None], fn: Callable[..., Any]
) -> Callable[..., Any]:
    def stepped(*args: Any, **kwargs: Any) -> Any:
        got = fn(*args, **kwargs)
        step(10**9)
        return got

    return stepped


@pytest.mark.parametrize(
    ("name", "params", "owner", "attr", "semantics"),
    [
        ("swarm.sqlite", _SQLITE, swarm_sqlite, "_commit", []),
        (
            "swarm.state",
            _STATE,
            swarm_state.StateScenario,
            "_replace",
            [
                ("no_estale", True, 3, 0),
                ("atomic_replace", True, 3, 0),
                ("close_to_open", True, 3, 0),
            ],
        ),
    ],
)
def test_stonewall_ends_the_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: dict[str, Any],
    owner: object,
    attr: str,
    semantics: list[tuple[str, bool, int, int]],
) -> None:
    # Each op steps the clock 1 s, so a 2.5 s stonewall lets ops start at 0, 1,
    # and 2 s, and verify judges those 3. Only the run moves this clock, so no
    # host stall can end the phase sooner.
    clock = TickingClock()
    monkeypatch.setattr(owner, attr, _stepping(clock.advance, getattr(owner, attr)))
    codes, record = run_ranks(
        name,
        tmp_path,
        {**params, "duration_s": 2.5},
        1,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    assert codes == [0], record["error"]
    [phase] = record["phases"]
    assert (phase["ops"], phase["stonewall_ns"], phase["exhausted_ranks"]) == (
        3,
        2_500_000_000,
        0,
    )
    assert _semantics(record) == semantics


@pytest.mark.integration
@pytest.mark.parametrize(
    ("passes", "phases", "checked"),
    [
        pytest.param(
            lambda args: "worktree" in args and "add" in args,
            [("fork", 1, 0), ("commit", 1, 1), ("read", 1, 1), ("remove", 1, 1)],
            1,
            id="fork",
        ),
        pytest.param(
            lambda args: "commit" in args,
            [("fork", 4, 1), ("commit", 1, 0), ("read", 1, 1), ("remove", 4, 1)],
            1,
            id="commit",
        ),
        # The reader's check of a branch in the hub, not an experimenter's
        # `rev-parse` inside its worktree.
        pytest.param(
            lambda args: "rev-parse" in args and "-C" not in args,
            [("fork", 4, 1), ("commit", 4, 1), ("read", 1, 0), ("remove", 4, 1)],
            1,
            id="read",
        ),
        pytest.param(
            lambda args: "remove" in args,
            [("fork", 4, 1), ("commit", 4, 1), ("read", 4, 1), ("remove", 1, 0)],
            4,
            id="remove",
        ),
    ],
)
def test_checkout_stonewall_cuts_a_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    passes: Callable[[tuple[str, ...]], bool],
    phases: list[tuple[str, int, int]],
    checked: int,
) -> None:
    """A git command that `passes` steps the clock past the stonewall, which ends
    its phase after one op. A cut `fork` leaves one experiment to commit, read, and
    remove. A cut `commit` leaves 3 of 4 forked experiments uncommitted, and the
    reader and verify judge only the committed one. A cut `read` checks 1 of 4
    commits, and a cut `remove` removes 1 of 4 worktrees. A rank with no experiments
    to run in a phase never counts as exhausted. `checked` holds what
    `close_to_open` checks. The one experimenter's adds never overlap, so the
    record holds no `flock_exclusion`. Each case starts git children and took 1.5 s
    or more in each of two local 2-CPU runs, so it runs with the integration tests."""
    clock = SteppedClock()

    def run_git(*args: str, **kwargs: Any) -> bytes:
        got = workflow.run_git(*args, **kwargs)
        if passes(args):
            clock.step(3600 * 10**9)
        return got

    monkeypatch.setattr(swarm_checkout, "run_git", run_git)
    params = {
        **_CHECKOUT,
        "readers": 1,
        "placement": "same_node",
        "experiments_per_rank": 4,
        "duration_s": 60,
    }
    codes, record = run_ranks(
        "swarm.checkout", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert codes == [0, 0], record["error"]
    assert [
        (p["name"], p["ops"], p["exhausted_ranks"]) for p in record["phases"]
    ] == phases
    assert _semantics(record) == [("close_to_open", True, checked, 0)]


def test_publish_stonewall_judges_published_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1 ns stonewall lets each phase start one op per rank, so each publisher
    publishes one of its 2 attempts, and the checks, the browse, and the one reap
    round count only those. Evaluator 3 was dealt only the unpublished attempts to
    read, so it reads none."""
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        4,
        evaluators=2,
        duration_s=1e-9,
        timeout_s=1,
        browses=2,
        reap=True,
    )
    assert codes == [0] * 4, record["error"]
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [
        ("publish", 2),
        ("evaluate", 1),
        ("browse", 2),
        ("reap", 2),
    ]
    assert _semantics(record) == [
        ("close_to_open", True, 5, 0),
        ("no_estale", True, 4, 0),
        ("visible_within_timeout", False, 4, 0),
    ]
    raws = sorted((tmp_path / "out").glob("*-swarm/r*-browse.json"))
    assert [json.loads(raw.read_text()) for raw in raws] == [
        {"walks": 1, "missed": 0, "listed_twice": 0, "first": None, "estale": 0}
        | {"faults": {}}
    ] * 2


@pytest.mark.parametrize("lost", [False, True], ids=["agreed", "lost"])
def test_publish_judges_no_look_whose_publish_step_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """Under a stonewall publishers 0 and 1 each publish 1 of their 2 attempts, and
    evaluator 2 judges `visible_within_timeout` once every rank agreed on what each
    publisher published, so the 2 published receipts count as seen and the
    unpublished ones count nowhere. When rank 1 is lost as that step starts, the
    evaluator judges no look, since a lost rank's count is unknown, and the record
    holds the loss with no `visible_within_timeout` check."""
    publish, share = (
        swarm_publish.PublishScenario._publish,
        swarm_publish.PublishScenario._share_published,
    )

    def one(self: swarm_publish.PublishScenario, phase: PhaseSpec, *rest: Any) -> None:
        publish(self, dataclasses.replace(phase, iterations=1), *rest)

    def shared(
        self: swarm_publish.PublishScenario,
        ctx: RunContext,
        params: swarm_publish.PublishParams,
    ) -> None:
        if lost and ctx.rank.rank == 1:
            drop_rank(ctx.comm)
        share(self, ctx, params)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_publish", one)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_share_published", shared)
    # A lost rank never runs its teardown, which removes its tree under `tmp`.
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = {**_PUBLISH, "duration_s": 60}
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, 3, monkeypatch, own_clock=PacedClock
    )
    error = record["error"]
    assert (
        codes,
        error and (error["kind"], error["message"]),
        [
            (s["promised"], s["checked"], s["violations"])
            for s in record["semantics"]
            if s["property"] == "visible_within_timeout"
        ],
    ) == (
        ([4, 4], ("rank_lost", "lost rank 1"), [])
        if lost
        else ([0, 0, 0], None, [(False, 2, 0)])
    )


def test_board_stonewall_ends_visibility_and_moves_the_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's first publish steps the clock past the stonewall before either
    rank asks for round 2, so `visibility` ends after one round, `race` publishes
    generations 2 to 4, and the reader stops on generation 4 instead of awaiting 6
    until `timeout_s`."""
    clock = SteppedClock()
    real = swarm_board._publish

    def publish(*args: Any) -> Any:
        real(*args)
        if clock.stepped_ns == 0:
            clock.step(3600 * 10**9)

    monkeypatch.setattr(swarm_board, "_publish", publish)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 3,
        "check": "digest",
        "timeout_s": 30,
        "duration_s": 60,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert codes == [0, 0], record["error"]
    visibility, race, publish_phase = record["phases"]
    assert (
        visibility["ops"],
        visibility["bytes"],
        race["wall_ns"] < 10**10,
        publish_phase["ops"],
    ) == (
        1,
        128,
        True,
        3,
    )
    assert _semantics(record)[:2] == [
        ("close_to_open", True, 1, 0),
        ("visible_within_timeout", False, 1, 0),
    ]


def test_publish_uneven_stonewall_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher 0's stonewall cuts it after 1 of its 2 attempts while publisher 1
    publishes both, so reap round 1 removes and holds only publisher 1's attempt,
    and evaluate reads the 3 published attempts."""

    def op_range(n: int, phase: PhaseSpec, ctx: RunContext) -> Any:
        cut = (phase.name, ctx.rank.rank) == ("publish", 0)
        return base.op_range(1 if cut else n, phase, ctx)

    monkeypatch.setattr(swarm_publish, "op_range", op_range)
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        3,
        duration_s=2,
        timeout_s=0.5,
        reap=True,
    )
    assert codes == [0] * 3, record["error"]
    assert [(p["name"], p["ops"]) for p in record["phases"]] == [
        ("publish", 3),
        ("evaluate", 3),
        ("reap", 3),
    ]
    assert _semantics(record) == [
        ("close_to_open", True, 6, 0),
        ("no_estale", True, 3, 0),
        ("visible_within_timeout", False, 3, 0),
    ]


def _show(ctx: RunContext, shows: list[tuple[int, str]], attempts: int) -> None:
    """Write under the workdir of `ctx` each file of `shows` whose second its clock
    has reached and that is not there yet: a count under `published/` that holds
    `attempts`, and an empty receipt, the receipt an evaluator in a world of one
    holds."""
    for second, name in shows:
        path = ctx.workdir / name
        if second * 10**9 <= ctx.clock.now_ns() and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{attempts}\n" if name.startswith("published") else "")


def test_publish_awaits_receipts_until_timeout_s_after_each_count(
    tmp_path: Path,
) -> None:
    """At the default `duration_s` of 300 s and `timeout_s` of 90 s, evaluator 3
    awaits each publisher's receipts until 90 s after it reads that publisher's
    count, and at most until 90 s after the stonewall. Each count and empty receipt
    shows at the second given. Publisher 0's count shows at once, so its attempt 1,
    which shows at 100 s, is late. Publisher 1's attempt 0 shows at 150 s, before
    its count, and its attempt 1 at 250 s, 50 s after its count, so both are in
    time. Publisher 2's count shows past the stonewall, at 320 s, so its attempt 1,
    which shows at 395 s, is late, and the evaluator stops at 390 s."""
    shows = [
        (0, "published/p0"),
        (0, "attempts/p0/a0/MANIFEST"),
        (100, "attempts/p0/a1/MANIFEST"),
        (150, "attempts/p1/a0/MANIFEST"),
        (160, "attempts/p2/a0/MANIFEST"),
        (200, "published/p1"),
        (250, "attempts/p1/a1/MANIFEST"),
        (320, "published/p2"),
        (395, "attempts/p2/a1/MANIFEST"),
    ]
    clock, comm = FakeClock(), _Sent(receipt="", counts=[2, 2, 2])

    def sleep(ns: int) -> None:
        clock.advance(ns)
        _show(ctx, shows, 2)

    ctx = _context(tmp_path, 3, 4, 4, comm, clock, sleep)
    scenario = swarm_publish.PublishScenario()
    params = swarm_publish.PublishParams(
        placement="same_node", attempts=2, poll_interval_ms=1000
    )
    scenario.setup(ctx, params)
    _show(ctx, shows, 2)
    assert _await_publish(scenario, ctx, params) == (
        [
            (0, 0, True),
            (0, 1, False),
            (1, 0, True),
            (1, 1, True),
            (2, 0, True),
            (2, 1, False),
        ],
        390 * 10**9,
    )


@pytest.mark.parametrize("duration_s", [None, 300.0])
def test_publish_judges_each_receipt_when_its_look_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration_s: float | None
) -> None:
    """Each look for a receipt takes 20 s, so one pass over publisher 0's 3
    attempts outlasts evaluator 1's deadline, `timeout_s` 30 s after the start,
    which the count that shows at once also sets under the stonewall. The looks at
    attempts 0 and 1 start at 0 and 20 s and find them. Attempt 2 shows at 35 s,
    after the deadline and before the pass reaches it at 40 s, so it is late, and
    the evaluator ends its phase there without looking at it."""
    shows = [
        (0, "published/p0"),
        (0, "attempts/p0/a0/MANIFEST"),
        (0, "attempts/p0/a1/MANIFEST"),
        (35, "attempts/p0/a2/MANIFEST"),
    ]
    counts = None if duration_s is None else [3]
    clock, comm = FakeClock(), _Sent(receipt="", counts=counts)
    real = swarm_publish._read_receipt

    def read_receipt(
        root: str, receipt: bytes
    ) -> tuple[tuple[int, str | None] | Fault, Fault | None]:
        clock.advance(20 * 10**9)
        _show(ctx, shows, 3)
        return real(root, receipt)

    monkeypatch.setattr(swarm_publish, "_read_receipt", read_receipt)
    ctx = _context(tmp_path, 1, 2, 2, comm, clock)
    scenario = swarm_publish.PublishScenario()
    params = swarm_publish.PublishParams(
        placement="same_node", attempts=3, timeout_s=30, duration_s=duration_s
    )
    scenario.setup(ctx, params)
    _show(ctx, shows, 3)
    assert _await_publish(scenario, ctx, params) == (
        [(0, 0, True), (0, 1, True), (0, 2, False)],
        40 * 10**9,
    )


def test_publish_stonewall_ends_one_pass_after_the_last_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each look for a receipt steps the clock 1 ms. The publishers stop at the
    0.2 s stonewall far below their 1,000 attempt cap, and `publish` ends before
    the 240 s `timeout_s` past it, the least that awaiting the unpublished attempts
    would last on this clock, which moves at least as fast as real time. The
    evaluator stops at a publisher's first missing attempt in each pass, so
    its looks step the clock less than 1 s, where one pass over both caps would
    step it 2 s, and it sees every published attempt in time."""
    clock = SteppedClock()
    real = swarm_publish._read_receipt

    def read_receipt(
        root: str, receipt: bytes
    ) -> tuple[tuple[int, str | None] | Fault, Fault | None]:
        clock.step(10**6)
        return real(root, receipt)

    monkeypatch.setattr(swarm_publish, "_read_receipt", read_receipt)
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        3,
        clock,
        attempts=1_000,
        duration_s=0.2,
        timeout_s=HOLD_S,
    )
    assert codes == [0] * 3, record["error"]
    publish = record["phases"][0]
    ends = (publish["wall_ns"] < (0.2 + HOLD_S) * 10**9, clock.stepped_ns < 10**9)
    assert (ends, _semantics(record)[1]) == (
        (True, True),
        ("visible_within_timeout", False, publish["ops"], 0),
    )


@pytest.mark.parametrize("duration_s", [None, 0.2])
def test_publish_missing_receipt_hides_no_later_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration_s: float | None
) -> None:
    """The evaluator never finds attempt 0's receipt, as when its lookups keep
    missing, and still sees attempt 1 in time. Under fixed work it looks for
    attempt 1 from the start, and under a stonewall once it has read the
    publisher's count. The publisher reads its own receipt back whole."""
    real = swarm_publish._read_receipt

    def read_receipt(
        root: str, receipt: bytes
    ) -> tuple[tuple[int, str | None] | Fault, Fault | None]:
        if root.endswith("/p0/a0") and threading.current_thread().name == "rank1":
            return Fault("open", "ENOENT", f"{root}/MANIFEST"), None
        return real(root, receipt)

    monkeypatch.setattr(swarm_publish, "_read_receipt", read_receipt)
    publish_before_looks(monkeypatch, 1)
    codes, record = _run_publish(
        tmp_path, monkeypatch, 2, duration_s=duration_s, timeout_s=0.02
    )
    assert codes == [0, 0], record["error"]
    assert _semantics(record) == [
        ("close_to_open", True, 3, 0),
        ("visible_within_timeout", False, 2, 1),
    ]


def test_publish_reap_rounds_stop_at_the_published_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1 ns stonewall leaves each publisher one published attempt of a 1,000 cap,
    so `reap` runs one round, three steps on each rank, two for the round and one
    to end it, where a round per capped attempt would run 999 empty rounds."""
    reap_phase = swarm_publish.PublishScenario._reap
    real_step = RunContext.step
    reaping = threading.local()
    steps: list[int] = []

    def counted_step(self: RunContext, *args: Any) -> Any:
        if getattr(reaping, "steps", None) is not None:
            reaping.steps += 1
        return real_step(self, *args)

    def counted_reap(self: Any, ctx: Any, *args: Any) -> None:
        reaping.steps = 0
        try:
            reap_phase(self, ctx, *args)
        finally:
            steps.append(reaping.steps)
            reaping.steps = None

    monkeypatch.setattr(RunContext, "step", counted_step)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_reap", counted_reap)
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        3,
        attempts=1_000,
        duration_s=1e-9,
        timeout_s=1,
        reap=True,
    )
    assert codes == [0] * 3, record["error"]
    reap = record["phases"][-1]
    assert (reap["name"], reap["ops"], steps) == ("reap", 2, [3, 3, 3])


def test_publish_count_appears_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evaluator never finds attempt 0, so it looks past it only once it has
    read the publisher's count. The publisher writes the count's first digit, then
    waits for two of the evaluator's tries to read the count before it writes the
    rest. Only the rename into place keeps the evaluator from reading `1` of `12`
    and dropping attempts 1 to 11 unseen. Once a look has found attempt 11, the
    clock steps past the evaluator's deadline, so it stops awaiting attempt 0, and
    no stonewall cuts the 12 attempts however slow the host is."""
    clock = SteppedClock()
    real_read = swarm_publish._read_receipt
    real_whole = faults.read_whole_and_close
    tries = [0]
    tried = threading.Condition()

    def read_receipt(
        root: str, receipt: bytes
    ) -> tuple[tuple[int, str | None] | Fault, Fault | None]:
        if root.endswith("/p0/a0") and threading.current_thread().name == "rank1":
            return Fault("open", "ENOENT", f"{root}/MANIFEST"), None
        got = real_read(root, receipt)
        if root.endswith("/p0/a11") and not clock.stepped_ns:
            clock.step(3600 * 10**9)
        return got

    def read_whole_and_close(path: str) -> tuple[bytes | Fault, Fault | None]:
        try:
            return real_whole(path)
        finally:
            if Path(path).parent.name == "published":
                with tried:
                    tries[0] += 1
                    tried.notify_all()

    def write_int(path: str, value: int, durability: Any) -> None:
        with open(path, "w") as f:
            f.write(str(value)[0])
            f.flush()
            with tried:
                want = tries[0] + 2
                tried.wait_for(lambda: tries[0] >= want, timeout=HANG_S)
            f.write(f"{str(value)[1:]}\n")

    monkeypatch.setattr(swarm_publish, "_read_receipt", read_receipt)
    monkeypatch.setattr(swarm_publish, "read_whole_and_close", read_whole_and_close)
    monkeypatch.setattr(swarm_publish, "_write_int", write_int)
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        2,
        clock,
        attempts=12,
        duration_s=60,
        timeout_s=5,
    )
    assert codes == [0, 0], record["error"]
    assert _semantics(record)[1] == ("visible_within_timeout", False, 12, 1)


def test_publish_failure_under_stonewall_ends_every_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher 0's copy of attempt 1 fails under a 120 s stonewall. Its count
    still tells the evaluator not to await attempts 1 and 2, and it still meets
    the gather of the counts, so every rank ends with rank 0's error before the
    stonewall and the 120 s `timeout_s` after it. Awaiting attempts 1 and 2 would
    last that long at least, since each rank's own clock counts only its sleeps,
    so a rank sleeps all 240 s to reach it."""

    def copy_tree(src: str, dst: str, *args: Any) -> int:
        if dst.endswith("p0/a1.staging"):
            raise posix.IoError("copy of a1 gave [Errno 5] injected EIO")
        return workflow.copy_tree(src, dst, *args)

    monkeypatch.setattr(swarm_publish, "copy_tree", copy_tree)
    start = time.monotonic()
    codes, record = _run_publish(
        tmp_path, monkeypatch, 3, attempts=3, duration_s=HANG_S, timeout_s=HANG_S
    )
    assert (codes, record["error"], time.monotonic() - start < 2 * HANG_S) == (
        [4] * 3,
        {
            "kind": "io_error",
            "message": "copy of a1 gave [Errno 5] injected EIO",
            "rank": 0,
            "capability": None,
        },
        True,
    )


def test_publish_ranks_without_work_never_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a 2.5 s stonewall each publish op and each browse walk steps the clock
    1 s, so the publishers and then the evaluator run to the stonewall. Each
    evaluate read steps it 0.1 s, so the evaluator reads the published attempts,
    at most 3 per publisher, and runs out first. The evaluator in `publish` and
    the publishers in `evaluate` and `browse` had no work, so only the evaluator
    counts, in `evaluate`, whose ranks all ended before the stonewall, and no
    phase reads `work exhausted`."""
    clock = SharedClock()
    real_scandir, real_read = os.scandir, swarm_publish._read_attempt

    def scandir(path: Any) -> Any:
        if str(path).endswith("/attempts"):
            clock.advance(10**9)
        return real_scandir(path)

    def read_attempt(
        root: str,
        receipt: bytes,
        buf: memoryview,
        capture: swarm_publish._AttemptBuffers | None,
        *rest: Any,
    ) -> None:
        if capture is not None:
            clock.advance(10**8)
        real_read(root, receipt, buf, capture, *rest)

    monkeypatch.setattr(
        swarm_publish, "copy_tree", _stepping(clock.advance, workflow.copy_tree)
    )
    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(swarm_publish, "_read_attempt", read_attempt)
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        3,
        clock,
        clock.advance,
        attempts=100,
        browses=100,
        duration_s=2.5,
        timeout_s=60,
    )
    assert codes == [0] * 3, record["error"]
    assert [
        (
            p["name"],
            p["exhausted_ranks"],
            "work exhausted" in phase_caveats(PhaseRecord.model_validate(p)),
        )
        for p in record["phases"]
    ] == [("publish", 0, False), ("evaluate", 1, False), ("browse", 0, False)]


class _ThreadSkewClock(MonotonicClock):
    """The monotonic clock, ahead on each thread by what that thread passed to
    `jump`."""

    def __init__(self) -> None:
        self._ahead = threading.local()

    def now_ns(self) -> int:
        return super().now_ns() + getattr(self._ahead, "ns", 0)

    def jump(self, ns: int) -> None:
        self._ahead.ns = getattr(self._ahead, "ns", 0) + ns


@pytest.mark.parametrize(
    ("jumps", "ops", "exhausted"),
    [
        pytest.param({"_await_size": 1}, [0, 3], 1, id="reader-ahead"),
        pytest.param({"_publish": 1, "_await_size": 2}, [0, 2], 0, id="rank0-ahead"),
    ],
)
def test_board_visibility_runs_while_any_rank_wants_a_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jumps: dict[str, int],
    ops: list[int],
    exhausted: int,
) -> None:
    """Each function in `jumps` moves its caller's clock past the 60 s stonewall
    after the given call, rank 0 calling `_publish` and the reader `_await_size`.
    With the reader ahead, rank 0 still wants rounds, so the reader polls all 3 and
    rank 0 runs out of rounds before its stonewall. With rank 0 ahead after round 1,
    the reader still wants round 2 and then passes its own stonewall, so no rank ran
    out of rounds. Verify finds the final generation that both ranks expect."""
    clock = _ThreadSkewClock()
    calls = dict.fromkeys(jumps, 0)

    def jumping(name: str) -> Callable[..., Any]:
        real = getattr(swarm_board, name)

        def call(*args: Any) -> Any:
            got = real(*args)
            calls[name] += 1
            if calls[name] == jumps[name]:
                clock.jump(3600 * 10**9)
            return got

        return call

    for name in jumps:
        monkeypatch.setattr(swarm_board, name, jumping(name))
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 3,
        "check": "digest",
        "timeout_s": 30,
        "duration_s": 60,
    }
    codes, record = run_ranks(
        "swarm.board", tmp_path, params, 2, monkeypatch, clock=clock
    )
    assert codes == [0, 0], record["error"]
    visibility = record["phases"][0]
    assert (
        [r["ops"] for r in visibility["per_rank"]],
        visibility["exhausted_ranks"],
    ) == (ops, exhausted)


_REAP_EMFILE = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)
_REAP_CASES = {
    "healthy": ("_hold_attempts", {}, None),
    "evaluator-read-close": (
        "_hold_attempts",
        {"close": errno.EIO},
        (
            "io_error",
            (
                "reap faults: close EIO 1, first evaluator r2 reap p0/a0: close of "
                "<w>/attempts/p0/a0/MANIFEST raised EIO; 4 of 4 held reads checked"
            ),
        ),
    ),
    "evaluator-raised-read-close": (
        "_hold_attempts",
        {"read": errno.EMFILE, "close": errno.EIO},
        (
            "io_error",
            (
                f"read of <w>/attempts/p0/a0/MANIFEST {_REAP_EMFILE}; close of "
                "<w>/attempts/p0/a0/MANIFEST raised EIO"
            ),
        ),
    ),
    "evaluator-partial-open": (
        "_hold_attempts",
        {"open": errno.EMFILE, "close": errno.EIO},
        (
            "io_error",
            (
                f"open of <w>/attempts/p1/a0/MANIFEST {_REAP_EMFILE}; close of "
                "<w>/attempts/p0/a0/MANIFEST raised EIO"
            ),
        ),
    ),
    "publisher-raised-read-close": (
        "_remove_attempts",
        {"read": errno.EMFILE, "close": errno.EIO},
        (
            "io_error",
            (
                f"read of <w>/attempts/p0/a0/MANIFEST {_REAP_EMFILE}; close of "
                "<w>/attempts/p0/a0/MANIFEST raised EIO"
            ),
        ),
    ),
}
"""For each case, the reap method whose calls the faults hit, the planted errnos,
`read` and `close` of `p0/a0/MANIFEST` and `open` of `p1/a0/MANIFEST`, and the
run's error kind and message with the workdir as `<w>`, None for a passing run."""


@pytest.mark.parametrize("case", _REAP_CASES)
def test_reap_held_manifests_close_on_every_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    # In round 0 evaluator r2 holds p0/a0 and then p1/a0, and publisher r0 holds
    # its own p0/a0. Whether a held read returns a fault, raises, or works, and
    # whether a later hold's open raises, every MANIFEST fd that the faulted
    # method opened is closed, and a failed close of p0/a0 is in the run's error.
    method, planted, error = _REAP_CASES[case]
    armed = threading.local()
    opened: dict[int, str] = {}
    real_open, real_readv, real_close = os.open, os.readv, os.close

    def fail(call: str, path: str, name: str) -> None:
        code = planted.get(call)
        if getattr(armed, "on", False) and code and path.endswith(name):
            raise OSError(code, os.strerror(code), path)

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fail("open", str(path), "p1/a0/MANIFEST")
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False) and str(path).endswith("MANIFEST"):
            opened[fd] = str(path)
        return fd

    def readv(fd: int, buffers: Any) -> int:
        fail("read", opened.get(fd, ""), "p0/a0/MANIFEST")
        return real_readv(fd, buffers)

    def close(fd: int) -> None:
        path = opened.pop(fd, "")
        real_close(fd)
        fail("close", path, "p0/a0/MANIFEST")

    real_method = getattr(swarm_publish.PublishScenario, method)

    def faulted(self: Any, *args: Any) -> Any:
        armed.on = True
        try:
            return real_method(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "readv", readv)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, faulted)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)
    workdir = f"{tmp_path}/prism-{record['run_id']}"
    got = record["error"]
    assert opened == {}
    assert (codes, got and (got["kind"], got["message"].replace(workdir, "<w>"))) == (
        [0] * 3 if error is None else [4] * 3,
        error,
    )


def _raise_on_read(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    n: int,
    armed: Callable[..., bool],
) -> list[str]:
    """Make the `n`th `_read_file` call that evaluator r2 makes inside the calls
    of `PublishScenario.<method>` that `armed`, called first with the scenario
    and the method's arguments, accepts raise EMFILE. Return the paths of the
    counted calls."""
    state = threading.local()
    paths: list[str] = []
    real_read, real_method = (
        swarm_publish._read_file,
        getattr(swarm_publish.PublishScenario, method),
    )

    def read(
        member: swarm_publish._MemberRead, *args: Any
    ) -> tuple[int | Fault, Fault | None]:
        if getattr(state, "on", False):
            paths.append(member.path)
            if len(paths) == n:
                later_error("EMFILE", member.path)
        return real_read(member, *args)

    def wrapped(self: swarm_publish.PublishScenario, *args: Any) -> Any:
        if self._src is not None or not armed(self, *args):
            return real_method(self, *args)
        state.on = True
        try:
            return real_method(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_file", read)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, wrapped)
    return paths


def _first_file(scenario: swarm_publish.PublishScenario, p: int, n: int) -> str:
    name, _, _ = scenario._receipt.decode().splitlines()[0].split(" ")
    return f"{scenario._paths.attempt(p, n)}/{name}"


@pytest.mark.parametrize("n", [2, 5], ids=["same_attempt", "next_attempt"])
@pytest.mark.parametrize(
    ("change", "defect"),
    [
        pytest.param(lambda f: os.truncate(f, 0), "holds 0 of 1024 bytes", id="short"),
        pytest.param(_flip_first_byte, "differs from its blake2b", id="changed"),
    ],
)
def test_publish_evaluate_keeps_a_short_file_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    change: Callable[[str], object],
    defect: str,
) -> None:
    """The first file of the first attempt evaluator r2 reads in `evaluate` is
    empty or changed, and a later read of that attempt or of the next runs out of
    descriptors, and the run fails with `verify_mismatch` naming the file,
    with the raise after it."""
    damaged: list[str] = []

    def armed(scenario: swarm_publish.PublishScenario, *args: Any) -> bool:
        p, a = scenario._assigned[0]
        path = _first_file(scenario, p, a)
        damaged.append(f"evaluator r2 evaluate p{p}/a{a}: {path}")
        change(path)
        return True

    paths = _raise_on_read(monkeypatch, "_evaluate", n, armed)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    message = record["error"]["message"]
    # The read records the damaged file as it finds it, beside the 4 rereads of
    # `publish`, and names it once.
    assert (codes, record["error"]["kind"]) == ([4] * 3, "verify_mismatch")
    assert message.startswith(
        f"close_to_open violated 1 of 5, first {damaged[0]} {defect}"
    ), message
    assert message.count(defect) == 1, message
    assert later_words("EMFILE", paths[-1]) in message


@pytest.mark.parametrize(
    ("n", "codes", "kind", "checked"),
    [
        pytest.param(None, [0, 0, 0], None, 12, id="healthy"),
        pytest.param(2, [4, 4, 4], "scenario_error", 4, id="same_attempt"),
        pytest.param(5, [4, 4, 4], "scenario_error", 5, id="next_attempt"),
    ],
)
def test_publish_evaluate_keeps_a_clean_read_through_a_later_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    n: int | None,
    codes: list[int],
    kind: str | None,
    checked: int,
) -> None:
    """Evaluator r2 runs out of descriptors within the first or second attempt
    read. The run fails with the raise and keeps the check of any completed
    attempt read. With no raise every attempt read counts and the run passes."""
    publish_before_looks(monkeypatch, 2)
    paths = (
        []
        if n is None
        else _raise_on_read(monkeypatch, "_evaluate", n, lambda *a: True)
    )
    got, record = _run_publish(tmp_path, monkeypatch, 3)
    error = record["error"]
    assert (got, error and error["kind"], error and error["message"]) == (
        codes,
        kind,
        None if n is None else f"open of {paths[-1]} {EMFILE_WORDS}",
    )
    assert _semantics(record) == [
        ("close_to_open", True, checked, 0),
        ("visible_within_timeout", False, 4, 0),
    ]


def test_publish_evaluate_read_keeps_its_raw_doc_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2's `evaluate` read of its first attempt meets EIO on the
    attempt's first file, and its read of the next attempt runs out of
    descriptors. The run fails with the raise, followed by the EIO as a storage
    error of `evaluate`, and the evaluator's raw doc of `evaluate` counts the
    EIO."""
    state = threading.local()
    real_read = swarm_publish._read_file

    def read(
        member: swarm_publish._MemberRead, *args: Any
    ) -> tuple[int | Fault, Fault | None]:
        if member.path == getattr(state, "path", None):
            state.path = None
            return Fault("read", "EIO", member.path), None
        return real_read(member, *args)

    def armed(scenario: swarm_publish.PublishScenario, *args: Any) -> bool:
        state.path = _first_file(scenario, *scenario._assigned[0])
        return True

    monkeypatch.setattr(swarm_publish, "_read_file", read)
    paths = _raise_on_read(monkeypatch, "_evaluate", 5, armed)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    p, a = re.findall(r"/p(\d+)/a(\d+)/", paths[0])[0]
    first = f"evaluator r2 evaluate p{p}/a{a}: read of {paths[0]} raised EIO"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * 3,
        "scenario_error",
        (
            f"open of {paths[4]} raised EMFILE: the client ran out of file "
            "descriptors, a client limit and not a storage error; raise "
            "RLIMIT_NOFILE or fs.file-max; rank 2 also failed, io_error: evaluate "
            f"faults: read EIO 1, first {first}; 0 of 1 reads checked"
        ),
    )
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r2-evaluate.json").read_text()) == {
        "estale": 0,
        "faults": {"read EIO": 1},
        "fault_first": {"read EIO": first},
    }


def _fail_in_attempt(
    monkeypatch: pytest.MonkeyPatch, method: str, publisher: bool, first: str
) -> list[str]:
    """Make the first `_read_file` call of an attempt of publisher p0 that a rank
    makes inside `PublishScenario.<method>`, a publisher's when `publisher` and
    else an evaluator's, meet EIO in its `first` call, `read` or the `close`
    after a whole read, and the next call in that attempt raise EMFILE. Return
    the paths of the two calls."""
    state = threading.local()
    paths: list[str] = []
    real_read = swarm_publish._read_file
    real_method = getattr(swarm_publish.PublishScenario, method)

    def read(
        member: swarm_publish._MemberRead, *args: Any
    ) -> tuple[int | Fault, Fault | None]:
        path = member.path
        if not getattr(state, "on", False) or "/p0/" not in path or len(paths) > 1:
            return real_read(member, *args)
        paths.append(path)
        if len(paths) == 2:
            later_error("EMFILE", path)
        if first == "read":
            return Fault("read", "EIO", path), None
        return real_read(member, *args)[0], Fault("close", "EIO", path)

    def wrapped(self: swarm_publish.PublishScenario, *args: Any) -> Any:
        state.on = (self._src is not None) == publisher
        try:
            return real_method(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_file", read)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, wrapped)
    return paths


@pytest.mark.parametrize("first", ["read", "close"])
@pytest.mark.parametrize(
    ("method", "publisher", "stage", "reader", "who", "totals"),
    [
        (
            "_check_own",
            True,
            "verify",
            0,
            "publisher r0 verify p0/a0",
            {"read": "0 of 2 attempts", "close": "0 of 2 attempts"},
        ),
        (
            "_evaluate",
            False,
            "evaluate",
            2,
            "evaluator r2 evaluate p0/a0",
            {"read": "0 of 1 reads", "close": "0 of 0 reads"},
        ),
        (
            "_reread_judged",
            False,
            "verify",
            2,
            "evaluator r2 verify p0/a0",
            {"read": "0 of 4 reads", "close": "0 of 4 reads"},
        ),
    ],
    ids=["publisher_verify", "evaluate", "evaluator_verify"],
)
def test_publish_keeps_an_attempts_storage_error_through_a_later_raise_in_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
    method: str,
    publisher: bool,
    stage: str,
    reader: int,
    who: str,
    totals: dict[str, str],
) -> None:
    """A read of attempt p0/a0 meets EIO on its first file, in the read or in the
    close after it, and its read of the next file runs out of descriptors. The
    run fails with the raise, followed by the EIO as a storage error of the
    stage. A read EIO counts the attempt as unread, a close EIO counts beside
    it, and in verify every planned attempt that no read counted counts as
    skipped. The evaluator's raw doc of `evaluate` counts an EIO met there."""
    paths = _fail_in_attempt(monkeypatch, method, publisher, first)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    note = "io_error" if stage == "evaluate" else "scenario_error"
    witness = f"{who}: {first} of {paths[0]} raised EIO"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * 3,
        "scenario_error",
        (
            f"open of {paths[1]} {EMFILE_WORDS}; rank {reader} also failed, {note}: "
            f"{stage} faults: {first} EIO 1, first {witness}; {totals[first]} "
            "checked"
        ),
    )
    [raw] = (tmp_path / "out").glob("*-swarm")
    faulted = {"faults": {f"{first} EIO": 1}, "fault_first": {f"{first} EIO": witness}}
    assert json.loads((raw / "r2-evaluate.json").read_text()) == {
        "estale": 0,
        **(faulted if stage == "evaluate" else {"faults": {}}),
    }


def _plant_in_attempt(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    publisher: bool,
    plants: Mapping[str, Callable[[str], Any]],
) -> None:
    """Make `_read_file` of each file of publisher p0's attempts whose path ends
    with a key of `plants`, read inside `PublishScenario.<method>` by a
    publisher when `publisher` and else by an evaluator, return what that key's
    function gives for the path, or raise what it raises."""
    state = threading.local()
    real_read = swarm_publish._read_file
    real_method = getattr(swarm_publish.PublishScenario, method)

    def read(member: swarm_publish._MemberRead, *args: Any) -> Any:
        path = member.path
        planted = [
            plant
            for end, plant in plants.items()
            if getattr(state, "on", False) and "/p0/" in path and path.endswith(end)
        ]
        return planted[0](path) if planted else real_read(member, *args)

    def wrapped(self: swarm_publish.PublishScenario, *args: Any) -> Any:
        state.on = (self._src is not None) == publisher
        try:
            return real_method(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_file", read)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, wrapped)


@pytest.mark.parametrize("eio_first", [True, False], ids=["eio_first", "eio_last"])
@pytest.mark.parametrize(
    ("method", "publisher", "lead", "notes", "checked"),
    [
        (
            "_check_own",
            True,
            "publisher r0 verify p0/a0: {missing}",
            (
                "verify faults: read EIO 1, first publisher r0 verify p0/a0: {eio}; "
                "2 of 2 attempts checked"
            ),
            [("close_to_open", 12, 0), ("visible_within_timeout", 4, 0)],
        ),
        (
            "_evaluate",
            False,
            (
                "close_to_open violated 1 of 12, first evaluator r2 evaluate p0/a0: "
                "{missing}"
            ),
            (
                "evaluate faults: read EIO 1, first evaluator r2 evaluate p0/a0: "
                "{eio}; 4 of 4 reads checked"
            ),
            [("close_to_open", 12, 1), ("visible_within_timeout", 4, 0)],
        ),
    ],
    ids=["publisher_verify", "evaluate"],
)
def test_publish_attempt_counts_its_fault_and_storage_error_in_either_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    eio_first: bool,
    method: str,
    publisher: bool,
    lead: str,
    notes: str,
    checked: list[tuple[str, int, int]],
) -> None:
    """A read of attempt p0/a0 meets EIO on one file and finds another missing,
    with no raise. The missing file judges the read and the EIO counts beside
    it, whichever file comes first, so the words and the semantics counts are
    the same in both orders."""
    eio, gone = ("f00000000", "f00000001") if eio_first else ("f00000001", "f00000000")
    _plant_in_attempt(
        monkeypatch,
        method,
        publisher,
        {
            f"/a0/d0000/{eio}": lambda path: (Fault("read", "EIO", path), None),
            f"/a0/d0000/{gone}": lambda path: (Fault("open", "ENOENT", path), None),
        },
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0/d0000"
    words = {
        "missing": f"open of {a0}/{gone} raised ENOENT",
        "eio": f"read of {a0}/{eio} raised EIO",
    }
    semantics = [
        (s["property"], s["checked"], s["violations"]) for s in record["semantics"]
    ]
    assert (codes, record["error"]["kind"], record["error"]["message"], semantics) == (
        [4] * 3,
        "verify_mismatch",
        f"{lead.format(**words)}; {notes.format(**words)}",
        checked,
    )


def test_publish_expected_error_before_a_fault_takes_no_second_planned_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher r0's verify read of p0/a0 meets ESTALE, which its check expects,
    on its first file, then finds its second file empty with a failed close, and
    its read of p0/a1 runs out of descriptors. The empty file judges a0, the
    ESTALE counts as no event beside it, and a1, the planned read that the raise
    kept unmade, counts as skipped, so the words give 1 of 2 attempts."""

    def short(path: str) -> tuple[int, Fault]:
        return 0, Fault("close", "EIO", path)

    _plant_in_attempt(
        monkeypatch,
        "_check_own",
        True,
        {
            "/a0/d0000/f00000000": lambda path: (Fault("read", "ESTALE", path), None),
            "/a0/d0000/f00000001": short,
            "/a1/d0000/f00000000": lambda path: later_error("EMFILE", path),
        },
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    root = f"{tmp_path}/prism-{record['run_id']}/attempts/p0"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * 3,
        "verify_mismatch",
        (
            f"publisher r0 verify p0/a0: {root}/a0/d0000/f00000001 holds 0 of 1024 "
            "bytes; verify faults: close EIO 1, first publisher r0 verify p0/a0: "
            f"close of {root}/a0/d0000/f00000001 "
            "raised EIO; 1 of 2 attempts checked; rank 0 also failed, "
            f"scenario_error: open of {root}/a1/d0000/f00000000 {EMFILE_WORDS}"
        ),
    )


@pytest.mark.parametrize("eio_first", [True, False], ids=["eio_first", "eio_last"])
@pytest.mark.parametrize(
    ("method", "publisher", "kind", "words", "checked"),
    [
        (
            "_check_own",
            True,
            "scenario_error",
            (
                "verify faults: read EIO 1, first publisher r0 verify p0/a0: {eio}; "
                "1 of 2 attempts checked"
            ),
            12,
        ),
        (
            "_evaluate",
            False,
            "io_error",
            (
                "evaluate faults: read EIO 1, first evaluator r2 evaluate p0/a0: "
                "{eio}; 3 of 4 reads checked"
            ),
            11,
        ),
        (
            "_reread_judged",
            False,
            "scenario_error",
            (
                "verify faults: read EIO 1, first evaluator r2 verify p0/a0: {eio}; "
                "3 of 4 reads checked"
            ),
            11,
        ),
    ],
    ids=["publisher_verify", "evaluate", "evaluator_verify"],
)
def test_publish_attempt_counts_an_eio_beside_an_estale_in_either_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    eio_first: bool,
    method: str,
    publisher: bool,
    kind: str,
    words: str,
    checked: int,
) -> None:
    """A read of attempt p0/a0 meets ESTALE, which its check expects, on one file
    and EIO on the other, with no raise. The EIO leaves the read unread and the
    ESTALE counts as no event beside it, whichever file comes first, so the
    words give the same totals in both orders."""
    eio, stale = ("f00000000", "f00000001") if eio_first else ("f00000001", "f00000000")
    _plant_in_attempt(
        monkeypatch,
        method,
        publisher,
        {
            f"/a0/d0000/{eio}": lambda path: (Fault("read", "EIO", path), None),
            f"/a0/d0000/{stale}": lambda path: (Fault("read", "ESTALE", path), None),
        },
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0/d0000"
    semantics = [
        (s["property"], s["checked"], s["violations"]) for s in record["semantics"]
    ]
    assert (codes, record["error"]["kind"], record["error"]["message"], semantics) == (
        [4] * 3,
        kind,
        words.format(eio=f"read of {a0}/{eio} raised EIO"),
        [("close_to_open", checked, 0), ("visible_within_timeout", 4, 0)],
    )


@pytest.mark.parametrize(
    ("method", "publisher", "words"),
    [
        (
            "_check_own",
            True,
            (
                "verify faults: read EIO 2, first publisher r0 verify p0/a0: {eio}; "
                "1 of 2 attempts checked"
            ),
        ),
        (
            "_evaluate",
            False,
            (
                "evaluate faults: read EIO 2, first evaluator r2 evaluate p0/a0: "
                "{eio}; 3 of 4 reads checked"
            ),
        ),
        (
            "_reread_judged",
            False,
            (
                "verify faults: read EIO 2, first evaluator r2 verify p0/a0: {eio}; "
                "3 of 4 reads checked"
            ),
        ),
    ],
    ids=["publisher_verify", "evaluate", "evaluator_verify"],
)
def test_publish_attempt_read_names_its_first_eio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    publisher: bool,
    words: str,
) -> None:
    """A read of attempt p0/a0 meets EIO on both of its files, with no raise. The
    read counts once, unread, by the EIO of its first file, f00000000, and the
    other EIO counts beside it, so the words name f00000000 first. A read judged
    by its last unexpected storage error would name f00000001."""
    _plant_in_attempt(
        monkeypatch,
        method,
        publisher,
        {
            f"/a0/d0000/{name}": lambda path: (Fault("read", "EIO", path), None)
            for name in ("f00000000", "f00000001")
        },
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0/d0000"
    assert (codes, record["error"]["message"]) == (
        [4] * 3,
        words.format(eio=f"read of {a0}/f00000000 raised EIO"),
    )


def _hide_receipt(scenario: swarm_publish.PublishScenario, hidden: list[str]) -> None:
    """Rename the MANIFEST of evaluator r2's first assigned attempt away, so its
    `evaluate` read finds the receipt gone after its `publish` look saw it, and
    note the words that name that read."""
    p, a = scenario._assigned[0]
    receipt = Path(scenario._paths.attempt(p, a), "MANIFEST")
    receipt.rename(receipt.with_name("MANIFEST.hidden"))
    hidden.append(
        f"close_to_open violated 1 of 5, first evaluator r2 evaluate p{p}/a{a}: open "
        f"of {receipt} raised ENOENT after publish saw the MANIFEST"
    )


def test_publish_vanished_receipt_survives_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2 finds the receipt of an assigned attempt gone after its
    `publish` look saw it, a `close_to_open` violation, and the next attempt's
    first file read runs out of descriptors. The run fails with `verify_mismatch`
    naming the vanished receipt, with the raise after it."""
    hidden: list[str] = []
    real_run_phase = swarm_publish.PublishScenario.run_phase

    def run_phase(
        self: swarm_publish.PublishScenario, phase: PhaseSpec, *rest: Any
    ) -> None:
        if phase.name == "evaluate" and self._src is None:
            _hide_receipt(self, hidden)
        real_run_phase(self, phase, *rest)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", run_phase)
    paths = _raise_on_read(monkeypatch, "_evaluate", 1, lambda *args: True)
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4] * 3, "verify_mismatch")
    assert message.startswith(hidden[0]), message
    assert later_words("EMFILE", paths[-1]) in message


def test_publish_look_keeps_a_wrong_receipt_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2's first look in `publish` finds a receipt that differs, and
    its second look runs out of descriptors, and the run fails with
    `verify_mismatch` naming the receipt, with the raise after it."""
    looked: list[str] = []
    real_await = swarm_publish.PublishScenario._await_receipts
    real_receipt = swarm_publish._read_receipt
    state = threading.local()

    def receipt(root: str, want: bytes) -> Any:
        if not getattr(state, "on", False):
            return real_receipt(root, want)
        looked.append(f"{root}/MANIFEST")
        if len(looked) == 2:
            later_error("EMFILE", looked[-1])
        return (len(want), f"{root}/MANIFEST differs from the published receipt"), None

    def await_receipts(self: swarm_publish.PublishScenario, *args: Any) -> None:
        state.on = True
        try:
            real_await(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_receipt", receipt)
    monkeypatch.setattr(
        swarm_publish.PublishScenario, "_await_receipts", await_receipts
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    message = record["error"]["message"]
    p, a = re.findall(r"/p(\d+)/a(\d+)/MANIFEST$", looked[0])[0]
    assert (codes, record["error"]["kind"]) == ([4] * 3, "verify_mismatch")
    assert message.startswith(
        f"close_to_open violated 1 of 1, first evaluator r2 publish p{p}/a{a}: "
        f"{looked[0]} differs from the published receipt"
    ), message
    assert later_words("EMFILE", looked[1]) in message


def test_publish_look_keeps_an_unread_look_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2's first look in `publish` meets EIO, which leaves its attempt
    unread, and its second look runs out of descriptors. The run fails with the
    raise, and the EIO follows it as a storage error of the phase."""
    looked: list[str] = []
    real_await = swarm_publish.PublishScenario._await_receipts
    real_receipt = swarm_publish._read_receipt
    state = threading.local()

    def receipt(root: str, want: bytes) -> Any:
        if not getattr(state, "on", False):
            return real_receipt(root, want)
        looked.append(f"{root}/MANIFEST")
        if len(looked) == 2:
            later_error("EMFILE", looked[-1])
        return Fault("read", "EIO", looked[-1]), None

    def await_receipts(self: swarm_publish.PublishScenario, *args: Any) -> None:
        state.on = True
        try:
            real_await(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_receipt", receipt)
    monkeypatch.setattr(
        swarm_publish.PublishScenario, "_await_receipts", await_receipts
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    p, a = re.findall(r"/p(\d+)/a(\d+)/MANIFEST$", looked[0])[0]
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4] * 3,
        "scenario_error",
        (
            f"open of {looked[1]} raised EMFILE: the client ran out of file "
            "descriptors, a client limit and not a storage error; raise "
            "RLIMIT_NOFILE or fs.file-max; rank 2 also failed, io_error: publish "
            f"faults: read EIO 1, first evaluator r2 publish p{p}/a{a}: read of "
            f"{looked[0]} raised EIO; 0 of 1 reads checked"
        ),
    )


@pytest.mark.parametrize("got", ["wrong", "ESTALE"])
def test_reap_keeps_a_held_read_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, got: str
) -> None:
    """Evaluator r2's held read of p0/a0 in `reap` gives other bytes or ESTALE,
    which the local mount promises against, and its held read of p1/a0 then runs
    out of descriptors, and the run fails with `verify_mismatch` naming the
    p0/a0 read, with the raise after it."""
    real = swarm_publish.PublishScenario._held_fault
    wrong = "gave 3 bytes, not the receipt"

    def held(
        self: swarm_publish.PublishScenario, fd: int, view: memoryview, path: str
    ) -> Any:
        if self._src is None and path.endswith("/p0/a0/MANIFEST"):
            return wrong if got == "wrong" else "ESTALE"
        if self._src is None and path.endswith("/p1/a0/MANIFEST"):
            later_error("EMFILE", path)
        return real(self, fd, view, path)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_held_fault", held)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)

    attempts = f"{tmp_path}/prism-{record['run_id']}/attempts"
    first = f"{attempts}/p0/a0/MANIFEST"
    witness = (
        f"evaluator r2 held {first}, which {wrong}"
        if got == "wrong"
        else f"no_estale violated 1 of 3, first evaluator r2 read ESTALE from held "
        f"{first}"
    )
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"]) == ([4] * 3, "verify_mismatch")
    assert message.startswith(witness), message
    assert later_words("EMFILE", f"{attempts}/p1/a0/MANIFEST") in message


@pytest.mark.parametrize("damaged", [False, True])
def test_publish_judges_held_receipts_during_reap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damaged: bool,
) -> None:
    real = swarm_publish.PublishScenario._held_fault

    def held(
        self: swarm_publish.PublishScenario, fd: int, view: memoryview, path: str
    ) -> Any:
        if damaged and self._src is None:
            if path.endswith("/p0/a0/MANIFEST"):
                return "gave 3 bytes, not the receipt"
            if path.endswith("/p1/a0/MANIFEST"):
                later_error("EMFILE", path)
        return real(self, fd, view, path)

    monkeypatch.setattr(swarm_publish.PublishScenario, "_held_fault", held)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)
    phases = [p["name"] for p in record["phases"]]
    if damaged:
        assert (codes, phases, record["verify_ns"]) == (
            [4, 4, 4],
            ["publish", "evaluate"],
            None,
        )
        attempts = f"{tmp_path}/prism-{record['run_id']}/attempts"
        assert record["error"] == {
            "kind": "verify_mismatch",
            "rank": 2,
            "capability": None,
            "message": f"evaluator r2 held {attempts}/p0/a0/MANIFEST, which gave 3 bytes, "
            "not the receipt; rank 2 also failed, scenario_error: open of "
            f"{attempts}/p1/a0/MANIFEST {EMFILE_WORDS}",
        }
    else:
        assert (codes, phases, record["error"]) == (
            [0, 0, 0],
            ["publish", "evaluate", "reap"],
            None,
        )
        assert record["verify_ns"] is not None
    page = (ROOT / "src/prism_bench/scenarios/docs/swarm.publish.md").read_text()
    assert "PRISM judges held receipts during `reap`." in page
    assert "It fails the run in verify" not in page


@pytest.mark.parametrize("got", ["EIO", "wrong"])
def test_reap_judges_a_publishers_held_read_before_a_listing_that_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, got: str
) -> None:
    """Publisher r0's delete of p0/a0 meets ENOTEMPTY in `reap`, its held read of
    p0/a0's MANIFEST then meets EIO or gives one byte, and its listing of what
    the delete left runs out of descriptors. The run keeps the held read: the
    EIO as a storage error of `reap` after the raise, also in the publisher's
    reap doc, and the byte as wrong data that leads the raise."""
    real_held = swarm_publish.PublishScenario._held_fault
    real_listed = faults.listed_names
    wrong = "gave 1 bytes, not the 600 byte receipt"

    def held(
        self: swarm_publish.PublishScenario, fd: int, view: memoryview, path: str
    ) -> Any:
        if self._src is not None and path.endswith("/p0/a0/MANIFEST"):
            return Fault("read", "EIO", path) if got == "EIO" else wrong
        return real_held(self, fd, view, path)

    def listed(path: str) -> Any:
        if path.endswith("/attempts/p0/a0"):
            later_error("EMFILE", path)
        return real_listed(path)

    monkeypatch.setattr(shutil, "rmtree", _stuck_rmtree)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_held_fault", held)
    monkeypatch.setattr(swarm_publish, "listed_names", listed)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)

    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0"
    raised = f"open of {a0} {EMFILE_WORDS}"
    eio = f"publisher r0 reap p0/a0: read of {a0}/MANIFEST raised EIO"
    if got == "EIO":
        assert (codes, record["error"]["kind"], record["error"]["message"]) == (
            [4] * 3,
            "scenario_error",
            (
                f"{raised}; rank 0 also failed, io_error: reap faults: read EIO 1, "
                f"first {eio}; 0 of 1 held reads checked"
            ),
        )
        [doc] = _reap_docs(tmp_path, range(1))
        assert (doc["faults"], doc["fault_first"]) == (
            {"read EIO": 1},
            {"read EIO": eio},
        )
    else:
        assert (codes, record["error"]["kind"], record["error"]["message"]) == (
            [4] * 3,
            "verify_mismatch",
            (
                f"publisher r0 held {a0}/MANIFEST, which {wrong}; rank 0 also failed, "
                f"scenario_error: {raised}"
            ),
        )
        [doc] = _reap_docs(tmp_path, range(1))
        assert (doc["held_reads"], doc["faults"]) == (1, {})


@pytest.mark.parametrize("stat", ["EMFILE", "EIO"])
def test_browse_walk_keeps_a_cut_listing_through_a_later_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stat: str
) -> None:
    """Evaluator r2's browse walk lists p0, which returns a0 and then meets EIO,
    and its stat of a0 runs out of descriptors or meets EIO. The phase's storage
    error counts the listing's EIO and any EIO of the stat, and the run fails
    with it, after the raise when the stat raised. The evaluator's browse doc
    counts each EIO."""
    real_listed = faults.listed_names
    real_stat = faults.stat_size

    def listed(path: str) -> Any:
        if path.endswith("/attempts/p0"):
            return ["a0"], Fault("listdir", "EIO", path)
        return real_listed(path)

    def stat_size(path: str) -> Any:
        if path.endswith("/attempts/p0/a0"):
            if stat == "EMFILE":
                later_error("EMFILE", path)
            return Fault("stat", "EIO", path)
        return real_stat(path)

    monkeypatch.setattr(swarm_publish, "listed_names", listed)
    monkeypatch.setattr(swarm_publish, "stat_size", stat_size)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, browses=1)

    p0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0"
    eio = f"evaluator r2 browse walk 0: listdir of {p0} raised EIO"
    stated = f"evaluator r2 browse walk 0: stat of {p0}/a0 raised EIO"
    met = {"listdir EIO": eio, **({"stat EIO": stated} if stat == "EIO" else {})}
    counted = ", ".join(f"{key} 1" for key in met)
    words = f"browse faults: {counted}, first {eio}; 0 of 0 lookups checked"
    raised = f"open of {p0}/a0 {EMFILE_WORDS}; rank 2 also failed, io_error: "
    assert (codes, record["error"]) == (
        [4] * 3,
        {
            "kind": "scenario_error" if stat == "EMFILE" else "io_error",
            "message": f"{raised if stat == 'EMFILE' else ''}{words}",
            "rank": 2,
            "capability": None,
        },
    )
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r2-browse.json").read_text()) == {
        "walks": 0,
        "missed": 0,
        "listed_twice": 0,
        "first": None,
        "estale": 0,
        "faults": dict.fromkeys(met, 1),
        "fault_first": met,
    }


def test_publish_look_keeps_the_raw_doc_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2's first look in `publish` meets EIO, and its second look runs
    out of descriptors. The evaluator's publish doc counts the EIO."""
    looked: list[str] = []
    real_receipt = swarm_publish._read_receipt
    real_await = swarm_publish.PublishScenario._await_receipts
    state = threading.local()

    def receipt(root: str, want: bytes) -> Any:
        if not getattr(state, "on", False):
            return real_receipt(root, want)
        looked.append(f"{root}/MANIFEST")
        if len(looked) == 2:
            later_error("EMFILE", looked[-1])
        return Fault("read", "EIO", looked[-1]), None

    def await_receipts(self: swarm_publish.PublishScenario, *args: Any) -> None:
        state.on = True
        try:
            real_await(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(swarm_publish, "_read_receipt", receipt)
    monkeypatch.setattr(
        swarm_publish.PublishScenario, "_await_receipts", await_receipts
    )
    codes, record = _run_publish(tmp_path, monkeypatch, 3)

    p, a = re.findall(r"/p(\d+)/a(\d+)/", looked[0])[0]
    eio = f"evaluator r2 publish p{p}/a{a}: read of {looked[0]} raised EIO"
    assert (codes, record["error"]["kind"]) == ([4] * 3, "scenario_error")
    [raw] = (tmp_path / "out").glob("*-swarm")
    assert json.loads((raw / "r2-publish.json").read_text()) == {
        "estale": 0,
        "faults": {"read EIO": 1},
        "fault_first": {"read EIO": eio},
    }


@contextmanager
def _torn(entries: Any, path: str, twice: bool) -> Iterator[Iterator[Any]]:
    """Wrap `entries`, an open `os.scandir` of `path`, to return its first entry,
    twice when `twice`, and then raise EIO."""

    def torn() -> Iterator[Any]:
        first = next(entries)
        yield first
        if twice:
            yield first
        raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    with entries:
        yield torn()


def _tear_listing(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    leaf: str,
    twice: bool,
    every: bool = False,
) -> None:
    """Make the first listing of `attempts/<leaf>` inside a call of
    `PublishScenario.<method>`, or each one when `every`, return its first entry,
    twice when `twice`, and then raise EIO, through `os.scandir` and `os.listdir`,
    which raises at once."""
    state = threading.local()
    torn = threading.Event()
    real_scandir, real_listdir = os.scandir, os.listdir
    real_method = getattr(swarm_publish.PublishScenario, method)

    def armed(path: Any) -> bool:
        if not getattr(state, "on", False) or not str(path).endswith(f"/{leaf}"):
            return False
        if torn.is_set() and not every:
            return False
        torn.set()
        return True

    def scandir(path: Any = ".") -> Any:
        if armed(path):
            return _torn(real_scandir(path), str(path), twice)
        return real_scandir(path)

    def listdir(path: Any = ".") -> list[str]:
        if armed(path):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return real_listdir(path)

    def wrapped(self: swarm_publish.PublishScenario, *args: Any) -> Any:
        state.on = True
        try:
            return real_method(self, *args)
        finally:
            state.on = False

    monkeypatch.setattr(os, "scandir", scandir)
    monkeypatch.setattr(os, "listdir", listdir)
    monkeypatch.setattr(swarm_publish.PublishScenario, method, wrapped)


def test_reap_keeps_a_name_listed_twice_before_a_listing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Evaluator r2's reap listing of attempts/p1 in round 0 returns its first name
    twice and then raises EIO, and its reap doc still counts the name listed twice
    beside the EIO, which fails the run."""
    _tear_listing(monkeypatch, "_hold_attempts", "attempts/p1", twice=True)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, reap=True)

    [doc] = _reap_docs(tmp_path, range(2, 3))
    assert (codes, record["error"]["kind"]) == ([4] * 3, "io_error")
    assert "listdir EIO 1" in record["error"]["message"]
    assert (doc["listed_twice"], doc["faults"]) == (1, {"listdir EIO": 1})
    assert re.fullmatch(r"evaluator r2 reap lists p1/a[01] twice", doc["first"])


@pytest.mark.parametrize("every", [False, True], ids=["first", "every"])
def test_verify_keeps_a_leftover_listed_before_a_listing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, every: bool
) -> None:
    """Publisher 0's verify finds .nfs0000000000000001 left in attempts/p0 after
    reap, and its first listing there, or each one, raises EIO after returning
    that name. The run fails with `verify_mismatch` naming the leftover, with the
    EIO counted after it, after the removal's 6 tries. When each listing fails,
    only the names they returned show the leftover."""
    real = swarm_publish.PublishScenario.run_phase

    def plant(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        real(self, phase, ctx, *rest)
        if phase.name == "reap":
            (ctx.workdir / "attempts" / "p0" / ".nfs0000000000000001").touch()

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", plant)
    _tear_listing(monkeypatch, "verify", "attempts/p0", twice=False, every=every)
    sleeps: list[int] = []
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        2,
        MonotonicClock(),
        sleeps.append,
        reap=True,
        poll_interval_ms=0,
    )

    p0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0"
    assert (codes, record["error"]["kind"], sleeps) == (
        [4, 4],
        "verify_mismatch",
        [10**9] * 5,
    )
    assert record["error"]["message"] == (
        f"{p0}/.nfs0000000000000001 is left after reap removed every attempt; verify "
        f"faults: listdir EIO {6 if every else 1}, first publisher r0 verify: listdir "
        f"of {p0} raised EIO; 1 of 1 directories checked"
    )


def test_publish_final_leftover_survives_a_later_listing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `key_dirs` 2, publisher 0's verify finds a name left in attempts/p0/d0
    after reap on every try, and its last try's listing of attempts/p0/d1 runs out
    of descriptors. The run fails with `verify_mismatch` naming the leftover in d0,
    with the raise after it."""
    real_run, real_verify = (
        swarm_publish.PublishScenario.run_phase,
        swarm_publish.PublishScenario.verify,
    )
    real_scandir = os.scandir
    verifying = threading.local()
    listings: list[str] = []

    def plant(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        real_run(self, phase, ctx, *rest)
        if phase.name == "reap" and ctx.rank.rank == 0:
            d0 = ctx.workdir / "attempts" / "p0" / "d0"
            d0.mkdir(exist_ok=True)
            (d0 / "junk").touch()

    def verify(self: swarm_publish.PublishScenario, *args: Any) -> Json:
        verifying.on = True
        try:
            return real_verify(self, *args)
        finally:
            verifying.on = False

    def scandir(path: Any, *args: Any) -> Any:
        if getattr(verifying, "on", False) and str(path).endswith("/attempts/p0/d1"):
            listings.append(str(path))
            if len(listings) == 6:
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))
        return real_scandir(path, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", plant)
    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    monkeypatch.setattr(os, "scandir", scandir)
    sleeps: list[int] = []
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        2,
        MonotonicClock(),
        sleeps.append,
        reap=True,
        key_dirs=2,
        poll_interval_ms=0,
    )
    p0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0"
    assert (codes, record["error"]["kind"], sleeps, len(listings)) == (
        [4, 4],
        "verify_mismatch",
        [10**9] * 5,
        6,
    )
    assert record["error"]["message"] == (
        f"{p0}/d0/junk is left after reap removed every attempt; rank 0 also "
        f"failed, scenario_error: listdir of {p0}/d1 raised EMFILE: the client ran "
        "out of file descriptors, a client limit and not a storage error; raise "
        "RLIMIT_NOFILE or fs.file-max"
    )


def test_verify_stops_retrying_once_a_listing_is_whole_and_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher 0's first verify listing of attempts/p0 after reap raises EIO,
    and the next one is whole and shows nothing left. The tries stop there, and
    the run fails with `scenario_error` naming the EIO, with no listing judged."""
    real = faults.listed_names
    failed: list[str] = []

    def listed(path: str) -> tuple[list[str], Fault | None]:
        if str(path).endswith("/attempts/p0") and not failed:
            failed.append(str(path))
            return [], Fault("listdir", "EIO", str(path))
        return real(path)

    real_verify = swarm_publish.PublishScenario.verify

    def verify(self: swarm_publish.PublishScenario, *args: Any) -> Json:
        monkeypatch.setattr(swarm_publish, "listed_names", listed)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    sleeps: list[int] = []
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        2,
        MonotonicClock(),
        sleeps.append,
        reap=True,
        poll_interval_ms=0,
    )
    p0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0"
    assert (codes, record["error"]["kind"], sleeps) == (
        [4, 4],
        "scenario_error",
        [10**9],
    )
    assert record["error"]["message"] == (
        f"verify faults: listdir EIO 1, first publisher r0 verify: listdir of {p0} "
        "raised EIO; 0 of 0 directories checked"
    )


def test_reap_keeps_a_leftover_listed_before_a_listing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publisher r0's delete of p0/a0 meets ENOTEMPTY, and its listing of what the
    delete left returns one entry and then raises EIO, and its reap doc still
    keeps that entry beside the EIO, which fails the run."""
    monkeypatch.setattr(shutil, "rmtree", _stuck_rmtree)
    _tear_listing(monkeypatch, "_remove_attempts", "attempts/p0/a0", twice=False)
    codes, record = _run_publish(tmp_path, monkeypatch, 3, **_HOLDING_REAP)

    [doc] = _reap_docs(tmp_path, range(1))
    assert (codes, record["error"]["kind"]) == ([4] * 3, "io_error")
    assert (doc["enotempty"], doc["faults"], len(doc["leftovers"])) == (
        1,
        {"listdir EIO": 1},
        1,
    )
    assert doc["leftovers"][0]["path"].startswith("attempts/p0/a0/")


def test_verify_names_a_removal_error_after_a_leftover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .nfs name appears in attempt p0/a0 after reap, and verify's removal of it
    raises EIO on every try, and the run fails with `verify_mismatch` naming the
    attempt left, with the removal's errors counted after it."""
    real_run = swarm_publish.PublishScenario.run_phase
    real_verify = swarm_publish.PublishScenario.verify
    real_unlink = os.unlink
    verifying = threading.local()

    def plant(
        self: swarm_publish.PublishScenario, phase: Any, ctx: RunContext, *rest: Any
    ) -> None:
        real_run(self, phase, ctx, *rest)
        if phase.name == "reap" and ctx.rank.rank == 0:
            os.makedirs(ctx.workdir / "attempts" / "p0" / "a0")
            (ctx.workdir / "attempts" / "p0" / "a0" / ".nfs0000000000000001").touch()

    def verify(self: swarm_publish.PublishScenario, *args: Any) -> Json:
        verifying.on = True
        try:
            return real_verify(self, *args)
        finally:
            verifying.on = False

    def unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if getattr(verifying, "on", False) and str(path).endswith(
            ".nfs0000000000000001"
        ):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(swarm_publish.PublishScenario, "run_phase", plant)
    monkeypatch.setattr(swarm_publish.PublishScenario, "verify", verify)
    monkeypatch.setattr(os, "unlink", unlink)
    sleeps: list[int] = []
    codes, record = _run_publish(
        tmp_path,
        monkeypatch,
        2,
        MonotonicClock(),
        sleeps.append,
        reap=True,
        poll_interval_ms=0,
    )

    a0 = f"{tmp_path}/prism-{record['run_id']}/attempts/p0/a0"
    message = record["error"]["message"]
    assert (codes, record["error"]["kind"], sleeps) == (
        [4, 4],
        "verify_mismatch",
        [10**9] * 5,
    )
    assert message == (
        f"{a0} is left after reap removed every attempt; verify faults: rmdir "
        "ENOTEMPTY 6, unlink EIO 6, first publisher r0 verify: unlink of "
        f"{a0}/.nfs0000000000000001 raised EIO; 1 of 1 directories checked"
    )


@pytest.mark.parametrize(
    ("lines", "faults", "example"),
    [
        pytest.param(["ok"], 0, None, id="ok"),
        pytest.param(
            ["page 4 never used"],
            1,
            "/w/shared.sqlite integrity_check gives 'page 4 never used'",
            id="one_line",
        ),
        pytest.param(
            ["page 4 never used", "row 2 missing from index i"],
            1,
            "/w/shared.sqlite integrity_check gives "
            "'page 4 never used; row 2 missing from index i'",
            id="two_lines",
        ),
    ],
)
def test_census_integrity_is_one_fault_of_its_lines(
    lines: list[str], faults: int, example: str | None
) -> None:
    """The lines of an integrity result make one `damage`, worded with every line
    read, which is no counted fault, and its first defect line is the census's
    damage at once."""
    census = SqliteCensus("/w/shared.sqlite", {0: 2, 1: 1}, 0, 16)
    census.integrity(lines[0])
    first = census.damage
    for line in lines[1:]:
        census.integrity(line)
    assert (census.damage, census.faults(), census.reads) == (example, (0, None), 1)
    assert first == (
        None if faults == 0 else f"/w/shared.sqlite integrity_check gives {lines[0]!r}"
    )


@pytest.mark.parametrize(
    ("held", "version", "why"),
    [
        pytest.param(b"", None, None, id="nothing"),
        pytest.param(bytes(19), None, None, id="part_of_a_header"),
        pytest.param(bytes(20) + b"abcd", None, None, id="header_and_filler"),
        pytest.param(bytes(20) + b"abXd", None, "filler differs", id="filler"),
        pytest.param(
            bytes(20) + b"abcdefgh" + bytes(21),
            None,
            "read 49 of 48 bytes",
            id="long",
        ),
        pytest.param(
            swarm_state._VALUE.pack(0, 1, 0), None, "version 0 counter 1", id="stamp"
        ),
        pytest.param(
            swarm_state._VALUE.pack(0, 1, 0) + b"ab",
            None,
            "version 0 counter 1",
            id="stamp_and_filler",
        ),
        pytest.param(
            swarm_state._VALUE.pack(1, 1, 0) + b"ab",
            2,
            "version 1 counter 1",
            id="link_version",
        ),
        pytest.param(
            swarm_state._VALUE.pack(2, 2, 0) + b"ab", 2, None, id="link_whole"
        ),
        pytest.param(
            swarm_state._VALUE.pack(2, 2, 0)
            + b"abcdefgh"
            + swarm_state._VALUE.pack(2, 2, 0)[:10],
            None,
            None,
            id="part_of_the_second_header",
        ),
        pytest.param(
            swarm_state._VALUE.pack(2, 2, 0)
            + b"abcdefgh"
            + swarm_state._VALUE.pack(3, 3, 0)[:10],
            None,
            "headers differ",
            id="second_header",
        ),
        pytest.param(
            swarm_state._VALUE.pack(2, 2, 0)
            + b"abcdefgh"
            + swarm_state._VALUE.pack(2, 2, 0),
            2,
            None,
            id="whole_value",
        ),
    ],
)
def test_state_prefix_judges_only_what_a_cut_read_got(
    held: bytes, version: int | None, why: str | None
) -> None:
    """The bytes a value read got before it failed show a changed filler byte,
    more bytes than a value holds, bytes of the second header unlike the start
    of the first, or a whole first header whose version differs from its
    counter, or under `link` from the version read, and nothing about the bytes
    the read did not get."""
    assert swarm_state._prefix_fault(held, b"abcdefgh", version) == why


@pytest.mark.parametrize(
    ("held", "got"),
    [
        pytest.param(
            b"a 1 ", Fault("read", "EIO", "/w/a/MANIFEST"), id="receipt_start"
        ),
        pytest.param(
            b"b 1 ",
            (
                4,
                (
                    "/w/a/MANIFEST differs from the published receipt before read "
                    "of /w/a/MANIFEST raised EIO"
                ),
            ),
            id="other_bytes",
        ),
    ],
)
def test_publish_receipt_judges_a_cut_read(
    monkeypatch: pytest.MonkeyPatch, held: bytes, got: object
) -> None:
    """A MANIFEST read that fails after bytes the receipt starts with returns the
    read's `Fault`, unjudged, and one that fails after other bytes returns their
    length and the difference, naming the read's error."""
    cut = faults.CutRead("read", "EIO", "/w/a/MANIFEST")
    cut.held = held
    monkeypatch.setattr(swarm_publish, "read_whole_and_close", lambda path: (cut, None))
    assert swarm_publish._read_receipt("/w/a", b"a 1 xyz\n") == (got, None)


class _Dirty(NamedTuple):
    """A planned call that runs, so the bytes it reads land in its buffer, and then
    raises the errno that `error` names, or `Terminated` for `SIGTERM`, without
    returning how many bytes it read."""

    error: str


def _fake(monkeypatch: pytest.MonkeyPatch, root: str | Path) -> FakeStorage:
    """Return a `FakeStorage` that holds a copy of each directory and file under
    `root`, and make `faults` and `posix`, whose calls open, read, list, and
    close the files that `swarm.publish` reads, call it instead of `os` until
    the test ends."""
    fs = FakeStorage(FakeClock())
    for top, _, names in os.walk(root):
        fs.dirs.add(top)
        for name in names:
            fs.files[f"{top}/{name}"] = bytearray(Path(top, name).read_bytes())
    fs.patch_os(monkeypatch, faults)
    fs.patch_os(monkeypatch, posix)
    return fs


def _plant(
    monkeypatch: pytest.MonkeyPatch,
    fs: FakeStorage,
    call: Literal["read", "readv"],
    name: str,
    plan: Sequence[int | str | _Dirty | None],
) -> None:
    """Make the calls of `fs.os.<call>` on an fd of a path that ends in `name`
    follow `plan`, one step per call: None runs the call, a count runs it for at
    most that many bytes, an errno name raises that errno, and a `_Dirty` runs it
    and then raises. The calls after the plan run."""
    real = getattr(fs.os, call)
    steps = list(plan)

    def planned(fd: int, arg: Any) -> Any:
        held = fs.fds.get(fd)
        if held is None or not held.path.endswith(name) or not steps:
            return real(fd, arg)
        step = steps.pop(0)
        if isinstance(step, _Dirty):
            real(fd, arg)
            if step.error == "SIGTERM":
                raise Terminated()
            step = step.error
        if isinstance(step, str):
            code = getattr(errno, step)
            raise OSError(code, os.strerror(code))
        if step is not None:
            arg = [arg[0][:step]] if call == "readv" else step
        return real(fd, arg)

    monkeypatch.setattr(fs.os, call, planned)


def _one_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **params: Any
) -> tuple[
    swarm_publish.PublishScenario,
    RunContext,
    swarm_publish.PublishScenario,
    RunContext,
    swarm_publish.PublishParams,
]:
    """Set up publisher 0 and evaluator 1 of one attempt of one 32-byte file with
    `duration_s` null and `params`, run the publisher's phase `publish`, and return
    the publisher, the evaluator, their contexts, and the params."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    model = swarm_publish.PublishParams.model_validate(
        {
            **_PUBLISH,
            "num_files": 1,
            "total_bytes": 32,
            "attempts": 1,
            "duration_s": None,
            **params,
        }
    )
    publisher, evaluator = (
        swarm_publish.PublishScenario(),
        swarm_publish.PublishScenario(),
    )
    sent = _Sent()
    pctx = _context(tmp_path, 0, 2, 2, sent)
    publisher.setup(pctx, model)
    ectx = _context(tmp_path, 1, 2, 2, _Sent(sent.broadcasts[1]))
    evaluator.setup(ectx, model)
    _phase(publisher, pctx, model, "publish")
    return publisher, pctx, evaluator, ectx, model


def _phase(
    scenario: swarm_publish.PublishScenario,
    ctx: RunContext,
    params: swarm_publish.PublishParams,
    name: str,
) -> RankPhase:
    """Run phase `name` on the rank that `ctx` names, then the calls it deferred,
    and return what its recorder timed."""
    phase = next(p for p in scenario.phases(params) if p.name == name)
    rec = Recorder(ctx.clock, rank=ctx.rank.rank, name=name, kind=phase.kind, t0_ns=0)
    scenario.run_phase(phase, ctx, params, rec)
    timed = rec.finish(ctx.clock.now_ns())
    calls, ctx.deferred_calls[:] = list(ctx.deferred_calls), []
    for call in calls:
        call()
    return timed


def _outcome(ctx: RunContext, call: Callable[[], object]) -> ErrorInfo | None:
    """Run `call`, a phase or the verify of the rank that `ctx` names, and return
    the error that `verdict.outcome` decides from that rank's store and the
    failure that `call` raised, or None."""
    failures: dict[int, ErrorInfo] = {}
    try:
        call()
    except PrismError as err:
        failures[ctx.rank.rank] = error_info(err, ctx.rank.rank)
    held: Held = {}
    merge(held, ctx.rank.rank, ctx.store.doc())
    return outcome(failures, held, ctx.store.tallied(), ctx.promises)


def _words(ctx: RunContext, call: Callable[[], object]) -> str | None:
    """Return the words of the error that `_outcome` decides for `call`, or None."""
    failure = _outcome(ctx, call)
    return None if failure is None else failure.message


def _reads(ctx: RunContext, stage: str, unit: str) -> dict[str, int]:
    """Return how many reads of `stage` in `unit` the store of `ctx` counted, by
    what each came to, `read`, `unread`, or `skipped`, as the words of a stage's
    storage error count them, leaving out what none came to."""
    reads: dict[str, int] = {}
    for _, *key, n, _ in ctx.store.doc():
        found = Finding(*key)
        came = found.kind in ("read", "unread", "skipped")
        if came and n and (found.stage, found.unit) == (stage, unit):
            reads[found.kind] = reads.get(found.kind, 0) + n
    return reads


def _faults_of(ctx: RunContext, prop: str) -> dict[str, int]:
    """Return the `faults` of the check of `prop` that the runner would record
    from what the store and the judges of `ctx` hold alone."""
    held: Held = {}
    merge(held, ctx.rank.rank, ctx.store.doc())
    checks = fold(ctx.store.tallied(), held, ctx.promises, None)
    [check] = [c for c in checks if c.property == prop]
    return check.faults


def _grow(path: str) -> None:
    with open(path, "ab") as f:
        f.write(b"x")


_MEMBER = "d0000/f00000000"


_WRONG, _UNREAD = ErrorKind.VERIFY_MISMATCH, ErrorKind.SCENARIO_ERROR


@pytest.mark.parametrize(
    ("change", "call", "name", "plan", "kind", "error", "reads"),
    [
        pytest.param(
            lambda a0: None, "readv", _MEMBER, [], None, None, {"read": 1}, id="whole"
        ),
        pytest.param(
            lambda a0: _grow(f"{a0}/{_MEMBER}"),
            "readv",
            _MEMBER,
            [],
            _WRONG,
            "publisher r0 verify p0/a0: {f} holds 33 of 32 bytes",
            {"read": 1},
            id="larger",
        ),
        pytest.param(
            lambda a0: _grow(f"{a0}/{_MEMBER}"),
            "readv",
            _MEMBER,
            [20, 13, "EIO"],
            _WRONG,
            "publisher r0 verify p0/a0: {f} holds 33 of 32 bytes before a failed "
            "read; verify faults: read EIO 1, first publisher r0 verify p0/a0: read "
            "of {f} raised EIO; 1 of 1 attempts checked",
            {"read": 1},
            id="larger-eio",
        ),
        pytest.param(
            lambda a0: _grow(f"{a0}/{_MEMBER}"),
            "readv",
            _MEMBER,
            [None, "EMFILE"],
            _WRONG,
            "publisher r0 verify p0/a0: {f} holds 33 of 32 bytes before a failed "
            "read; rank 0 also failed, scenario_error: read of {f} " + EMFILE_WORDS,
            {"read": 1},
            id="larger-emfile",
        ),
        pytest.param(
            lambda a0: _grow(f"{a0}/{_MEMBER}"),
            "readv",
            _MEMBER,
            [None, "ENOENT"],
            _WRONG,
            "publisher r0 verify p0/a0: {f} holds 33 of 32 bytes before a failed "
            "read; verify faults: read ENOENT 1, first publisher r0 verify p0/a0: "
            "read of {f} raised ENOENT; 1 of 1 attempts checked",
            {"read": 1},
            id="larger-enoent",
        ),
        pytest.param(
            lambda a0: None,
            "readv",
            _MEMBER,
            [None, "EIO"],
            _UNREAD,
            "verify faults: read EIO 1, first publisher r0 verify p0/a0: read of {f} "
            "raised EIO; 0 of 1 attempts checked",
            {"unread": 1},
            id="exact-eio",
        ),
        pytest.param(
            lambda a0: None,
            "readv",
            _MEMBER,
            [None, "ENOENT"],
            _UNREAD,
            "verify faults: read ENOENT 1, first publisher r0 verify p0/a0: read of "
            "{f} raised ENOENT; 0 of 1 attempts checked",
            {"unread": 1},
            id="exact-enoent",
        ),
        pytest.param(
            lambda a0: os.unlink(f"{a0}/{_MEMBER}"),
            "readv",
            _MEMBER,
            [],
            _WRONG,
            "publisher r0 verify p0/a0: open of {f} raised ENOENT",
            {"read": 1},
            id="gone",
        ),
        pytest.param(
            lambda a0: _flip_first_byte(f"{a0}/MANIFEST"),
            "read",
            "/MANIFEST",
            [5, "EIO"],
            _WRONG,
            "publisher r0 verify p0/a0: {a0}/MANIFEST differs from the published "
            "receipt before read of {a0}/MANIFEST raised EIO; verify faults: read "
            "EIO 1, first publisher r0 verify p0/a0: read of {a0}/MANIFEST raised "
            "EIO; 1 of 1 attempts checked",
            {"read": 1},
            id="receipt-other-eio",
        ),
        pytest.param(
            lambda a0: _flip_first_byte(f"{a0}/MANIFEST"),
            "read",
            "/MANIFEST",
            [5, "EMFILE"],
            _WRONG,
            "publisher r0 verify p0/a0: {a0}/MANIFEST differs from the published "
            "receipt before a failed read; rank 0 also failed, scenario_error: read "
            "of {a0}/MANIFEST " + EMFILE_WORDS,
            {"read": 1},
            id="receipt-other-emfile",
        ),
        pytest.param(
            lambda a0: None,
            "read",
            "/MANIFEST",
            [5, "EIO"],
            _UNREAD,
            "verify faults: read EIO 1, first publisher r0 verify p0/a0: read of "
            "{a0}/MANIFEST raised EIO; 0 of 1 attempts checked",
            {"unread": 1},
            id="receipt-eio",
        ),
        pytest.param(
            lambda a0: None,
            "read",
            "/MANIFEST",
            [5, "ENOENT"],
            _UNREAD,
            "verify faults: read ENOENT 1, first publisher r0 verify p0/a0: read of "
            "{a0}/MANIFEST raised ENOENT; 0 of 1 attempts checked",
            {"unread": 1},
            id="receipt-enoent",
        ),
        pytest.param(
            lambda a0: os.unlink(f"{a0}/MANIFEST"),
            "read",
            "/MANIFEST",
            [],
            _WRONG,
            "publisher r0 verify p0/a0: open of {a0}/MANIFEST raised ENOENT",
            {"read": 1},
            id="receipt-gone",
        ),
    ],
)
def test_publish_read_back_judges_the_bytes_before_a_failed_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    call: Literal["read", "readv"],
    name: str,
    plan: list[int | str | None],
    kind: ErrorKind | None,
    error: str | None,
    reads: dict[str, int],
) -> None:
    """Publisher r0's verify reads back its attempt of one file the receipt gives
    32 bytes, after `change` and with its `os.<call>` calls on the file or the
    MANIFEST following `plan`. Bytes that a read got before it failed or raised
    judge it as far as they go: 33 bytes of the file, also when two calls
    returned them, or a first MANIFEST byte that differs, are wrong data that
    judges the attempt, with the read's error after them, and bytes the receipt
    allows leave the read unread by its error.
    A read's ENOENT after its open is such an error, and only an open's ENOENT
    shows a file gone."""
    publisher, ctx, _, _, params = _one_attempt(tmp_path, monkeypatch)
    a0 = f"{ctx.workdir}/attempts/p0/a0"
    change(a0)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, call, name, plan)
    got = _outcome(ctx, partial(publisher.verify, ctx, params))
    words = None if error is None else error.format(a0=a0, f=f"{a0}/{_MEMBER}")
    assert (
        None if got is None else got.kind,
        None if got is None else got.message,
        _reads(ctx, "verify", "attempts"),
    ) == (kind, words, reads)


@pytest.mark.parametrize(
    ("change", "plan", "error"),
    [
        pytest.param(lambda c: None, [], None, id="whole"),
        pytest.param(
            lambda c: None,
            [None, "ENOENT"],
            "verify faults: read ENOENT 1, first publisher r0 verify p0: read of {c} "
            "raised ENOENT; 1 of 2 attempts checked",
            id="read-enoent",
        ),
        pytest.param(
            os.unlink,
            [],
            "publisher r0 verify p0: open of {c} raised ENOENT",
            id="gone",
        ),
    ],
)
def test_publish_own_pointer_read_enoent_is_unread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    plan: list[int | str | None],
    error: str | None,
) -> None:
    """Under `payload=blob`, publisher r0's verify reads back its `CURRENT` after
    `change`, with its `os.read` calls following `plan`. An ENOENT that the read
    meets after its open leaves the pointer unread, a storage error, and only
    the open's ENOENT shows the pointer gone."""
    publisher, ctx, _, _, params = _one_attempt(tmp_path, monkeypatch, payload="blob")
    current = f"{ctx.workdir}/attempts/p0/CURRENT"
    change(current)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/p0/CURRENT", plan)
    got = _words(ctx, partial(publisher.verify, ctx, params))
    assert got == (None if error is None else error.format(c=current))


@pytest.mark.parametrize(
    ("change", "plan", "error", "failed"),
    [
        pytest.param(lambda c: None, [], None, {}, id="whole"),
        pytest.param(
            lambda c: None,
            [None, "ENOENT"],
            "evaluate faults: read ENOENT 1, first evaluator r1 refresh p0: read of "
            "{c} raised ENOENT; 0 of 1 reads checked",
            {"ENOENT": 1},
            id="read-enoent",
        ),
        pytest.param(
            os.unlink,
            [],
            "close_to_open violated 1 of 2, first evaluator r1 refresh p0: open of "
            "{c} raised ENOENT",
            {"ENOENT": 1},
            id="gone",
        ),
    ],
)
def test_publish_refresh_read_enoent_is_unread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    plan: list[int | str | None],
    error: str | None,
    failed: dict[str, int],
) -> None:
    """Under `payload=blob`, evaluator r1 sees the receipt in `publish`, then its
    refresh in `evaluate` reads `CURRENT` after `change`, with its `os.read`
    calls following `plan`. An ENOENT that the read meets after its open leaves
    the refresh unread, a storage error that fails its op, and only the open's
    ENOENT shows the pointer gone, a `close_to_open` violation."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, payload="blob")
    _phase(evaluator, ctx, params, "publish")
    current = f"{ctx.workdir}/attempts/p0/CURRENT"
    change(current)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/p0/CURRENT", plan)
    timed: list[RankPhase] = []
    got = _words(ctx, lambda: timed.append(_phase(evaluator, ctx, params, "evaluate")))
    [evaluate] = timed
    assert (got, evaluate.ops, evaluate.errno_counts) == (
        None if error is None else error.format(c=current),
        1 - sum(failed.values()),
        failed,
    )


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("stage", ["evaluate", "verify"])
def test_publish_pointer_judges_bytes_before_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, changed: bool
) -> None:
    """A cut CURRENT read can prove it names the wrong attempt beside EIO."""
    publisher, pctx, evaluator, ectx, params = _one_attempt(
        tmp_path, monkeypatch, payload="blob"
    )
    _phase(evaluator, ectx, params, "publish")
    current = f"{pctx.workdir}/attempts/p0/CURRENT"
    if changed:
        Path(current).write_bytes(b"p0/a9\n")
    fs = _fake(monkeypatch, pctx.workdir)
    _plant(monkeypatch, fs, "read", "/p0/CURRENT", [5, "EIO"])
    fault = f"read of {current} raised EIO"
    if stage == "evaluate":
        where = "evaluator r1 refresh p0"
        words = f"evaluate faults: read EIO 1, first {where}: {fault}; "
        kind = ErrorKind.IO_ERROR
        if changed:
            words = (
                "close_to_open violated 1 of 2, first "
                f"{where}: CURRENT holds 5 bytes that do not start a0's name "
                f"before {fault}; {words}"
            )
            kind = ErrorKind.VERIFY_MISMATCH
        got = _outcome(ectx, partial(_phase, evaluator, ectx, params, stage))
        assert (
            None if got is None else got.kind,
            None if got is None else got.rank,
        ) == (kind, 1)
        assert got is not None and got.message == words + "0 of 1 reads checked"
    else:
        where = "publisher r0 verify p0"
        words = f"verify faults: read EIO 1, first {where}: {fault}; "
        kind = ErrorKind.SCENARIO_ERROR
        if changed:
            words = (
                f"{where}: CURRENT holds 5 bytes that do not start a0's name "
                f"before {fault}; {words}"
            )
            kind = ErrorKind.VERIFY_MISMATCH
        got = _outcome(pctx, partial(publisher.verify, pctx, params))
        assert (
            None if got is None else got.kind,
            None if got is None else got.rank,
        ) == (kind, 0)
        assert got is not None and got.message == words + "1 of 2 attempts checked"


def _flip(path: str, at: int) -> None:
    """Flip every bit of byte `at` of the file at `path`."""
    with open(path, "r+b") as f:
        f.seek(at)
        byte = f.read(1)[0]
        f.seek(at)
        f.write(bytes([byte ^ 0xFF]))


@pytest.mark.parametrize(
    ("flip", "plan", "error", "faults", "stale", "held"),
    [
        pytest.param(None, [], None, {}, {}, 1, id="whole"),
        pytest.param(
            0,
            [5, "EIO"],
            "{r} held {m}, which gave bytes that differ from the receipt before a "
            "failed read; reap faults: read EIO 1, first {r} reap p0/a0: read of {m} "
            "raised EIO; 0 of 1 held reads checked",
            {"read EIO": 1},
            {"read EIO": 1},
            0,
            id="other-eio",
        ),
        pytest.param(
            3,
            [2, 3, "EIO"],
            "{r} held {m}, which gave bytes that differ from the receipt before a "
            "failed read; reap faults: read EIO 1, first {r} reap p0/a0: read of {m} "
            "raised EIO; 0 of 1 held reads checked",
            {"read EIO": 1},
            {"read EIO": 1},
            0,
            id="other-split-eio",
        ),
        pytest.param(
            None,
            [5, "EIO"],
            "reap faults: read EIO 1, first {r} reap p0/a0: read of {m} raised EIO; 0 "
            "of 1 held reads checked",
            {"read EIO": 1},
            {"read EIO": 1},
            0,
            id="eio",
        ),
        pytest.param(
            5,
            [5, _Dirty("EIO")],
            "reap faults: read EIO 1, first {r} reap p0/a0: read of {m} raised EIO; 0 "
            "of 1 held reads checked",
            {"read EIO": 1},
            {"read EIO": 1},
            0,
            id="eio-dirty",
        ),
        pytest.param(
            0,
            [5, "ESTALE"],
            "{r} held {m}, which gave bytes that differ from the receipt before a "
            "failed read; rank {k} also failed, verify_mismatch: no_estale violated 1 "
            "of 1, first {r} read ESTALE from held {m}",
            {},
            {},
            1,
            id="other-estale",
        ),
        pytest.param(
            0,
            [5, "EMFILE"],
            "{r} held {m}, which gave bytes that differ from the receipt before a "
            "failed read; rank {k} also failed, scenario_error: read of {m} "
            + EMFILE_WORDS,
            {},
            {},
            0,
            id="other-emfile",
        ),
    ],
)
@pytest.mark.parametrize("holder", ["publisher", "evaluator"])
def test_reap_judges_the_bytes_of_a_held_read_before_its_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: str,
    flip: int | None,
    plan: list[int | str | _Dirty | None],
    error: str | None,
    faults: dict[str, int],
    stale: dict[str, int],
    held: int,
) -> None:
    """In `reap`, publisher r0 under `reap_holder=same_node`, or evaluator r1 once
    it saw the receipt in `publish`, reads the `MANIFEST` it holds, whose byte
    `flip` differs from the receipt, with its `os.readv` calls following `plan`.
    Bytes that the calls returned before the read's error and that differ from
    the receipt, also in the second of two calls, are wrong data, with an EIO
    still counted as the error that left the one held read unread, in the reap
    doc's `faults` and in the `faults` of `no_estale`, an ESTALE still a
    `no_estale` violation, and an EMFILE after them. Bytes the receipt starts
    with leave the read unread by its EIO, also when the failed call wrote other
    bytes after them into the read's buffer, which no call returned. The
    publisher's reap doc counts its held reads that `no_estale` checks."""
    publisher, pctx, evaluator, ectx, params = _one_attempt(
        tmp_path, monkeypatch, reap=True, reap_holder="same_node"
    )
    scenario, ctx, rank = (
        (publisher, pctx, 0) if holder == "publisher" else (evaluator, ectx, 1)
    )
    if holder == "evaluator":
        _phase(evaluator, ectx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    if flip is not None:
        _flip(manifest, flip)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "readv", "/a0/MANIFEST", plan)
    got = _words(ctx, partial(_phase, scenario, ctx, params, "reap"))
    reader = f"{holder} r{rank}"
    doc = ctx.raw_docs["reap"]
    assert (got, doc["faults"], _faults_of(ctx, "no_estale")) == (
        None if error is None else error.format(r=reader, m=manifest, k=rank),
        faults,
        stale,
    )
    if holder == "publisher":
        assert doc["held_reads"] == held


@pytest.mark.parametrize("flip", [0, 5])
@pytest.mark.parametrize("holder", ["publisher", "evaluator"])
def test_reap_keeps_the_returned_bytes_of_a_held_read_that_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holder: str, flip: int
) -> None:
    """In `reap`, the held read of a `MANIFEST` whose byte `flip` differs from the
    receipt gets 5 bytes, and its next `os.readv` writes the rest into the read's
    buffer and then raises `Terminated`, as SIGTERM does. A first byte that
    differs is wrong data that the raise keeps, and a sixth one, which no call
    returned, judges nothing."""
    publisher, pctx, evaluator, ectx, params = _one_attempt(
        tmp_path, monkeypatch, reap=True, reap_holder="same_node"
    )
    scenario, ctx, rank = (
        (publisher, pctx, 0) if holder == "publisher" else (evaluator, ectx, 1)
    )
    if holder == "evaluator":
        _phase(evaluator, ectx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    _flip(manifest, flip)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "readv", "/a0/MANIFEST", [5, _Dirty("SIGTERM")])
    with pytest.raises(Terminated):
        _phase(scenario, ctx, params, "reap")
    wrong = (
        f"{holder} r{rank} held {manifest}, which gave bytes that differ from the "
        "receipt before a failed read"
    )
    assert _words(ctx, lambda: None) == (wrong if flip == 0 else None)


_LONG_RECEIPT = 16 << 20
"""The length of the receipt in the controls of a long held read, four times the
address space that they leave the read."""

_HELD_EIO = (
    "reap faults: read EIO 1, first {r} reap p0/a0: read of {m} raised EIO; 0 of 1 "
    "held reads checked"
)


@pytest.mark.parametrize(
    ("fault", "start", "other", "raised", "faults"),
    [
        pytest.param(
            "EIO", _HELD_EIO, "{d}; " + _HELD_EIO, "", {"read EIO": 1}, id="eio"
        ),
        pytest.param(
            "EMFILE",
            "read of {m} " + EMFILE_WORDS,
            "{d}; rank {k} also failed, scenario_error: read of {m} " + EMFILE_WORDS,
            "",
            {},
            id="emfile",
        ),
        pytest.param("SIGTERM", None, "{d}", "Terminated", {}, id="sigterm"),
    ],
)
@pytest.mark.parametrize("wrong", [False, True], ids=["receipt-start", "other"])
@pytest.mark.parametrize("holder", ["publisher", "evaluator"])
def test_reap_keeps_the_error_after_a_long_held_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    holder: str,
    wrong: bool,
    fault: str,
    start: str | None,
    other: str,
    raised: str,
    faults: dict[str, int],
) -> None:
    """In `reap`, publisher r0 under `reap_holder=same_node`, or evaluator r1 once
    it saw the receipt in `publish`, reads the `MANIFEST` it holds against a
    receipt of 16 MiB of zero bytes. The read's first `os.readv` returns all
    but one byte of the receipt, the first of them 1 when `wrong`, and leaves
    the forked child that runs the phase 4 MiB more address space, and its next
    `os.readv` meets `fault`. The read compares the bytes with the receipt in
    place, so the error stays what the read met: an EIO counted as the read it
    left unread, an EMFILE that fails the step, or the raise of SIGTERM, with
    bytes that differ judged as wrong data before it."""
    publisher, pctx, evaluator, ectx, params = _one_attempt(
        tmp_path, monkeypatch, reap=True, reap_holder="same_node"
    )
    scenario, ctx, rank = (
        (publisher, pctx, 0) if holder == "publisher" else (evaluator, ectx, 1)
    )
    if holder == "evaluator":
        _phase(evaluator, ectx, params, "publish")
    monkeypatch.setattr(scenario, "_receipt", bytes(_LONG_RECEIPT))
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    fs = _fake(monkeypatch, ctx.workdir)
    real = fs.os.readv
    limit = resource.getrlimit(resource.RLIMIT_AS)
    calls: list[int] = []

    def readv(fd: int, bufs: list[memoryview]) -> int:
        if fs.fds[fd].path != manifest:
            return real(fd, bufs)
        calls.append(len(bufs[0]))
        if len(calls) == 1:
            bufs[0][0] = int(wrong)
            pages = int(Path("/proc/self/statm").read_text().split()[0])
            used = pages * os.sysconf("SC_PAGE_SIZE")
            resource.setrlimit(resource.RLIMIT_AS, (used + (4 << 20), limit[1]))
            return _LONG_RECEIPT - 1
        if fault == "SIGTERM":
            raise Terminated()
        code = getattr(errno, fault)
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fs.os, "readv", readv)

    def run() -> tuple[list[int], str | None, str, dict[str, int]]:
        try:
            got = _words(ctx, partial(_phase, scenario, ctx, params, "reap"))
            stopped = ""
        except Terminated:
            got, stopped = _words(ctx, lambda: None), "Terminated"
        finally:
            resource.setrlimit(resource.RLIMIT_AS, limit)
        return calls, got, stopped, ctx.raw_docs["reap"]["faults"]

    reader = f"{holder} r{rank}"
    differ = (
        f"{reader} held {manifest}, which gave bytes that differ from the receipt "
        "before a failed read"
    )
    words = other if wrong else start
    assert in_fork(run) == (
        [_LONG_RECEIPT + 1, 2],
        None if words is None else words.format(d=differ, r=reader, m=manifest, k=rank),
        raised,
        faults,
    )


@pytest.mark.parametrize(
    ("flip", "plan", "close", "error", "raised", "faults", "reads"),
    [
        pytest.param(
            None, [], "SIGTERM", None, "Terminated", {}, {}, id="whole-sigterm"
        ),
        pytest.param(
            None, [5, "EIO"], "SIGTERM", None, "Terminated", {}, {}, id="eio-sigterm"
        ),
        pytest.param(
            0,
            [5, "EIO"],
            "SIGTERM",
            "evaluator r1 held {m}, which gave bytes that differ from the receipt "
            "before a failed read",
            "Terminated",
            {},
            {},
            id="other-eio-sigterm",
        ),
        pytest.param(
            None,
            [],
            "EMFILE",
            "close of {m} " + EMFILE_WORDS,
            "",
            {},
            {},
            id="whole-emfile",
        ),
        pytest.param(
            None,
            [5, "EIO"],
            "EMFILE",
            "close of {m} " + EMFILE_WORDS,
            "",
            {},
            {},
            id="eio-emfile",
        ),
        pytest.param(
            None,
            [],
            "ENOSPC",
            "reap faults: close ENOSPC 1, first evaluator r1 reap p0/a0: close of {m} "
            "raised ENOSPC; 1 of 1 held reads checked",
            "",
            {"close ENOSPC": 1},
            {"read": 1},
            id="whole-enospc",
        ),
        pytest.param(
            None,
            [5, "EIO"],
            "ENOSPC",
            "reap faults: close ENOSPC 1, read EIO 1, first evaluator r1 reap p0/a0: "
            "read of {m} raised EIO; 0 of 1 held reads checked",
            "",
            {"close ENOSPC": 1, "read EIO": 1},
            {"unread": 1},
            id="eio-enospc",
        ),
    ],
)
def test_reap_judges_an_evaluators_held_read_after_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flip: int | None,
    plan: list[int | str],
    close: str,
    error: str | None,
    raised: str,
    faults: dict[str, int],
    reads: dict[str, int],
) -> None:
    """Evaluator r1 sees the receipt in `publish`, and in `reap` its held read of
    the `MANIFEST`, whose byte `flip` differs from the receipt and whose
    `os.readv` calls follow `plan`, gets the receipt whole, or 5 bytes before
    EIO, and the close after it raises SIGTERM or EMFILE or returns ENOSPC. The
    read is judged once its close returns, so a close that raises leaves the
    read unjudged, with no held read checked or unread and no EIO counted, and a
    returned ENOSPC counts beside the read, judged whole or left unread by its
    EIO. 5 bytes that differ are wrong data before the close."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, reap=True)
    _phase(evaluator, ctx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    if flip is not None:
        _flip(manifest, flip)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "readv", "/a0/MANIFEST", plan)
    real_close = fs.os.close
    calls: list[str] = []

    def close_raising(fd: int) -> None:
        path = fs.fds[fd].path
        real_close(fd)
        if path == manifest:
            calls.append(close)
            if close == "SIGTERM":
                raise Terminated()
            code = getattr(errno, close)
            raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fs.os, "close", close_raising)
    try:
        got = _words(ctx, partial(_phase, evaluator, ctx, params, "reap"))
        stopped = ""
    except Terminated:
        got, stopped = _words(ctx, lambda: None), "Terminated"
    assert (
        calls,
        got,
        stopped,
        ctx.raw_docs["reap"]["faults"],
        _reads(ctx, "reap", "held reads"),
    ) == (
        [close],
        None if error is None else error.format(m=manifest),
        raised,
        faults,
        reads,
    )


@pytest.mark.parametrize(
    ("phase", "flip", "plan", "error", "counted", "timed"),
    [
        pytest.param("publish", None, [], None, None, None, id="look-whole"),
        pytest.param(
            "publish",
            0,
            [5, "EIO"],
            "close_to_open violated 1 of 1, first evaluator r1 publish p0/a0: {m} "
            "differs from the published receipt before read of {m} raised EIO; "
            "publish faults: read EIO 1, first evaluator r1 publish p0/a0: read of "
            "{m} raised EIO; 1 of 1 reads, 1 of 1 receipts checked",
            "evaluator r1 publish p0/a0: read of {m} raised EIO",
            None,
            id="look-other-eio",
        ),
        pytest.param(
            "publish",
            0,
            [5, "EMFILE"],
            "close_to_open violated 1 of 1, first evaluator r1 publish p0/a0: {m} "
            "differs from the published receipt before a failed read; rank 1 also "
            "failed, scenario_error: read of {m} " + EMFILE_WORDS,
            None,
            None,
            id="look-other-emfile",
        ),
        pytest.param(
            "publish",
            0,
            [5, "ESTALE"],
            "close_to_open violated 1 of 1, first evaluator r1 publish p0/a0: {m} "
            "differs from the published receipt before read of {m} raised ESTALE",
            None,
            None,
            id="look-other-estale",
        ),
        pytest.param(
            "publish",
            None,
            [2, 3, "EMFILE"],
            "read of {m} " + EMFILE_WORDS,
            None,
            None,
            id="look-split-emfile",
        ),
        pytest.param(
            "publish",
            3,
            [2, 3, "EMFILE"],
            "close_to_open violated 1 of 1, first evaluator r1 publish p0/a0: {m} "
            "differs from the published receipt before a failed read; rank 1 also "
            "failed, scenario_error: read of {m} " + EMFILE_WORDS,
            None,
            None,
            id="look-split-other-emfile",
        ),
        pytest.param("evaluate", None, [], None, None, (1, 180, {}), id="read-whole"),
        pytest.param(
            "evaluate",
            0,
            [5, "EIO"],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {m} "
            "differs from the published receipt before read of {m} raised EIO; "
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{m} raised EIO; 1 of 1 reads checked",
            "evaluator r1 evaluate p0/a0: read of {m} raised EIO",
            (0, 0, {"EIO": 1}),
            id="read-other-eio",
        ),
        pytest.param(
            "evaluate",
            0,
            [5, "ESTALE"],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {m} "
            "differs from the published receipt before read of {m} raised ESTALE",
            None,
            (1, 37, {}),
            id="read-other-estale",
        ),
    ],
)
def test_publish_evaluator_judges_a_receipt_before_a_failed_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    flip: int | None,
    plan: list[int | str | None],
    error: str | None,
    counted: str | None,
    timed: tuple[int, int, dict[str, int]] | None,
) -> None:
    """Evaluator r1's look in `publish`, or its read in `evaluate` after a whole
    `publish`, reads a `MANIFEST` whose byte `flip` differs from the receipt,
    with its `os.read` calls following `plan`. Bytes before the read's error
    that differ from the receipt are a `close_to_open` violation, also when two
    calls returned them, with an EIO counted after them in the raw doc, which
    also fails the `evaluate` op, and an EMFILE after them, and bytes the
    receipt starts with leave only the EMFILE. The ESTALE of such a look or
    read counts nowhere, so the read's op keeps the 5 bytes it read and the 32
    of the file."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    if phase == "evaluate":
        _phase(evaluator, ctx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    if flip is not None:
        _flip(manifest, flip)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/a0/MANIFEST", plan)
    ran: list[RankPhase] = []
    got = _words(ctx, lambda: ran.append(_phase(evaluator, ctx, params, phase)))
    # A phase that raised left the call that keeps its raw doc.
    for call in ctx.deferred_calls:
        call()
    raw = ctx.raw_docs[phase]
    witness = {} if counted is None else {"read EIO": counted.format(m=manifest)}
    assert (got, raw["faults"], raw.get("fault_first", {})) == (
        None if error is None else error.format(m=manifest),
        {key: 1 for key in witness},
        witness,
    )
    if timed is not None:
        [rank_phase] = ran
        assert (
            rank_phase.ops,
            rank_phase.bytes,
            rank_phase.errno_counts,
            raw["estale"],
        ) == (*timed, 0)


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        pytest.param("EMFILE", "IoError: read of {m} " + EMFILE_WORDS, id="emfile"),
        pytest.param("SIGTERM", "Terminated: ", id="sigterm"),
    ],
)
def test_publish_evaluate_keeps_a_raise_after_a_long_manifest_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str, raised: str
) -> None:
    """Evaluator r1 sees the receipt in `publish`, then its `evaluate` read of the
    `MANIFEST` gets sixteen 1 MiB chunks of zero bytes, which differ from the
    receipt, before its next `os.read` runs out of descriptors or meets SIGTERM,
    and the close after it meets EIO. The chunks are a `close_to_open`
    violation, and the raise follows with the close named after it. The read
    copies no chunk, so it peaks below 4 MiB, where one copy of them takes 16
    MiB. A child forked from the test thread runs the read and traces it, so no
    other thread's allocations count."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    _phase(evaluator, ctx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    fs = _fake(monkeypatch, ctx.workdir)
    chunk = bytes(1 << 20)
    real_read, real_close = fs.os.read, fs.os.close
    given = [0]

    def read(fd: int, size: int) -> bytes:
        if fs.fds[fd].path != manifest:
            return real_read(fd, size)
        if given[0] == 16:
            if error == "SIGTERM":
                raise Terminated()
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        given[0] += 1
        return chunk

    def close(fd: int) -> None:
        path = fs.fds[fd].path
        real_close(fd)
        if path == manifest:
            raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(fs.os, "read", read)
    monkeypatch.setattr(fs.os, "close", close)

    def traced() -> tuple[str | None, str, int]:
        tracemalloc.start()
        try:
            try:
                _phase(evaluator, ctx, params, "evaluate")
                got = ""
            except (PrismError, Terminated) as err:
                got = f"{type(err).__name__}: {err}{error_notes(err)}"
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return _words(ctx, lambda: None), got, peak

    words, got, peak = in_fork(traced)
    wrong = f"{manifest} differs from the published receipt before a failed read"
    assert (words, got, peak < 4 << 20) == (
        f"close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {wrong}",
        f"{raised.format(m=manifest)}; close of {manifest} raised EIO",
        True,
    ), peak


@pytest.mark.parametrize(
    ("chunk_size", "expected"),
    [
        pytest.param(
            None, [(1_048_576, 32), (1_048_544, 0), (1_048_576, 0)], id="default"
        ),
        pytest.param(16, [(16, 16), (16, 16), (16, 0)], id="16-byte-chunks"),
    ],
)
def test_publish_evaluate_reads_each_file_in_whole_chunk_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: int | None,
    expected: list[tuple[int, int]],
) -> None:
    """The evaluator reads one 32-byte file. A 1 MiB chunk gives a short read
    and two EOF reads. Two full 16-byte chunks end with one EOF read."""
    if chunk_size is not None:
        monkeypatch.setattr(swarm_publish, "COPY_CHUNK", chunk_size)
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    _phase(evaluator, ctx, params, "publish")
    fs = _fake(monkeypatch, ctx.workdir)
    readv = fs.os.readv
    calls: list[tuple[int, int]] = []

    def traced(fd: int, buffers: list[memoryview]) -> int:
        got = readv(fd, buffers)
        if fs.fds[fd].path.endswith(_MEMBER):
            [buf] = buffers
            calls.append((len(buf), got))
        return got

    monkeypatch.setattr(fs.os, "readv", traced)
    assert _words(ctx, lambda: _phase(evaluator, ctx, params, "evaluate")) is None
    assert calls == expected


@pytest.mark.parametrize(
    ("change", "plan", "chunk_size", "error"),
    [
        pytest.param(
            _grow,
            [20, 13, "EIO"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "holds 33 of 32 bytes before a failed read; evaluate faults: read EIO 1, "
            "first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 reads "
            "checked",
            id="larger-eio",
        ),
        pytest.param(
            lambda f: None,
            [20, 13, "EIO"],
            None,
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{f} raised EIO; 0 of 1 reads checked",
            id="exact-eio",
        ),
        pytest.param(
            _flip_first_byte,
            [20, 13, "EIO"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; evaluate faults: read EIO "
            "1, first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 "
            "reads checked",
            id="changed-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 2),
            [5, "EIO"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; evaluate faults: read EIO "
            "1, first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 "
            "reads checked",
            id="changed-prefix-eio",
        ),
        pytest.param(
            lambda f: None,
            [5, "EIO"],
            None,
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{f} raised EIO; 0 of 1 reads checked",
            id="matching-prefix-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 10),
            [5, "EIO"],
            None,
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{f} raised EIO; 0 of 1 reads checked",
            id="changed-unread-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 4),
            [5, "EIO"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; evaluate faults: read EIO "
            "1, first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 "
            "reads checked",
            id="changed-prefix-last-byte-eio",
        ),
        pytest.param(
            lambda f: None,
            [None, 5, "EIO"],
            16,
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{f} raised EIO; 0 of 1 reads checked",
            id="matching-second-buffer-prefix-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 18),
            [None, 5, "EIO"],
            16,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; evaluate faults: read EIO "
            "1, first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 "
            "reads checked",
            id="changed-second-buffer-prefix-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 20),
            [None, 5, "EIO"],
            16,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; evaluate faults: read EIO "
            "1, first evaluator r1 evaluate p0/a0: read of {f} raised EIO; 1 of 1 "
            "reads checked",
            id="changed-second-buffer-prefix-last-byte-eio",
        ),
        pytest.param(
            lambda f: _flip(f, 25),
            [None, 5, "EIO"],
            16,
            "evaluate faults: read EIO 1, first evaluator r1 evaluate p0/a0: read of "
            "{f} raised EIO; 0 of 1 reads checked",
            id="changed-second-buffer-unread-eio",
        ),
    ],
)
def test_publish_evaluate_judges_a_member_before_a_failed_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    plan: list[int | str | None],
    chunk_size: int | None,
    error: str,
) -> None:
    """Evaluator r1 sees the receipt in `publish`, then its `evaluate` read of the
    file gets all 32 bytes in an `os.readv` of 20 bytes and one of the rest, or
    its first 5 bytes in one `os.readv`, and its next `os.readv` meets EIO. A
    33rd byte, or a changed byte among those the reads returned, is a
    `close_to_open` violation with the EIO after it. A changed byte past those
    5 bytes judges nothing, since no read returned it. When every byte the
    reads returned matches the tree, the read stays unread. The EIO fails the
    op in every case. The five bytes can also follow a full 16-byte buffer.
    The evaluator checks the last byte of each prefix and ignores the unread tail."""
    if chunk_size is not None:
        monkeypatch.setattr(swarm_publish, "COPY_CHUNK", chunk_size)
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    _phase(evaluator, ctx, params, "publish")
    member = f"{ctx.workdir}/attempts/p0/a0/{_MEMBER}"
    change(member)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "readv", _MEMBER, plan)
    ran: list[RankPhase] = []
    got = _words(ctx, lambda: ran.append(_phase(evaluator, ctx, params, "evaluate")))
    [evaluate] = ran
    assert (got, evaluate.ops, evaluate.errno_counts) == (
        error.format(f=member),
        0,
        {"EIO": 1},
    )


@pytest.mark.parametrize(
    ("payload", "flip", "plan", "chunk_size", "error"),
    [
        pytest.param(
            "tree",
            2,
            [5, "EMFILE"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="changed-prefix",
        ),
        pytest.param(
            "tree",
            None,
            [5, "EMFILE"],
            None,
            "read of {f} " + EMFILE_WORDS,
            id="matching-prefix",
        ),
        pytest.param(
            "tree",
            10,
            [5, "EMFILE"],
            None,
            "read of {f} " + EMFILE_WORDS,
            id="changed-unread",
        ),
        pytest.param(
            "tree",
            4,
            [5, "EMFILE"],
            None,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="changed-prefix-last-byte",
        ),
        pytest.param(
            "tree",
            None,
            [None, 5, "EMFILE"],
            16,
            "read of {f} " + EMFILE_WORDS,
            id="matching-second-buffer-prefix",
        ),
        pytest.param(
            "tree",
            18,
            [None, 5, "EMFILE"],
            16,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="changed-second-buffer-prefix",
        ),
        pytest.param(
            "tree",
            20,
            [None, 5, "EMFILE"],
            16,
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="changed-second-buffer-prefix-last-byte",
        ),
        pytest.param(
            "tree",
            25,
            [None, 5, "EMFILE"],
            16,
            "read of {f} " + EMFILE_WORDS,
            id="changed-second-buffer-unread",
        ),
        pytest.param(
            "blob",
            2,
            [5, "EMFILE"],
            None,
            "close_to_open violated 1 of 3, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="blob-changed-prefix",
        ),
        pytest.param(
            "blob",
            4,
            [5, "EMFILE"],
            None,
            "close_to_open violated 1 of 3, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="blob-changed-prefix-last-byte",
        ),
        pytest.param(
            "blob",
            None,
            [5, "EMFILE"],
            None,
            "read of {f} " + EMFILE_WORDS,
            id="blob-matching-prefix",
        ),
        pytest.param(
            "blob",
            10,
            [5, "EMFILE"],
            None,
            "read of {f} " + EMFILE_WORDS,
            id="blob-changed-unread",
        ),
        pytest.param(
            "blob",
            18,
            [None, 5, "EMFILE"],
            16,
            "close_to_open violated 1 of 3, first evaluator r1 evaluate p0/a0: {f} "
            "differs from its blake2b before a failed read; rank 1 also failed, "
            "scenario_error: read of {f} " + EMFILE_WORDS,
            id="blob-changed-second-buffer-prefix",
        ),
        pytest.param(
            "blob",
            25,
            [None, 5, "EMFILE"],
            16,
            "read of {f} " + EMFILE_WORDS,
            id="blob-changed-second-buffer-unread",
        ),
    ],
)
def test_publish_evaluate_judges_a_member_before_a_read_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    flip: int | None,
    plan: list[int | str | None],
    chunk_size: int | None,
    error: str,
) -> None:
    """Evaluator r1 sees the receipt in `publish` and reads five bytes of the
    file in `evaluate` before the read raises EMFILE. A change within those
    bytes leads as a `close_to_open` violation. When the prefix matches, the
    phase raises with just the EMFILE. The five bytes can also follow a full
    16-byte buffer. A change at the last byte returned still leads, and a
    change past it leaves only the EMFILE. Under `payload=blob` the evaluator's
    refresh reads `CURRENT` first, so the same changes lead the same way with
    3 reads checked instead of 2."""
    if chunk_size is not None:
        monkeypatch.setattr(swarm_publish, "COPY_CHUNK", chunk_size)
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, payload=payload)
    _phase(evaluator, ctx, params, "publish")
    member = f"{ctx.workdir}/attempts/p0/a0/{_MEMBER}"
    if flip is not None:
        _flip(member, flip)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "readv", _MEMBER, plan)
    ran: list[RankPhase] = []
    got = _words(ctx, lambda: ran.append(_phase(evaluator, ctx, params, "evaluate")))
    assert (got, ran) == (error.format(f=member), [])


_ESTALE_F0 = ("read ESTALE", "evaluator r1 evaluate p0/a0: read of {f0} raised ESTALE")
_EIO_F1 = ("read EIO", "evaluator r1 evaluate p0/a0: read of {f1} raised EIO")
_ENOENT_F2 = ("read ENOENT", "evaluator r1 evaluate p0/a0: read of {f2} raised ENOENT")


@pytest.mark.parametrize(
    ("change", "plan", "error", "counted", "firsts"),
    [
        pytest.param(
            _grow,
            [None, "EIO"],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f2} "
            "holds 33 of 32 bytes before a failed read; evaluate faults: read EIO 2, "
            "first evaluator r1 evaluate p0/a0: read of {f1} raised EIO; 1 of 1 reads "
            "checked",
            {"read EIO": 2, "read ESTALE": 1},
            [_EIO_F1, _ESTALE_F0],
            id="larger",
        ),
        pytest.param(
            lambda f: None,
            [None, "EIO"],
            "evaluate faults: read EIO 2, first evaluator r1 evaluate p0/a0: read of "
            "{f1} raised EIO; 0 of 1 reads checked",
            {"read EIO": 2, "read ESTALE": 1},
            [_EIO_F1, _ESTALE_F0],
            id="exact",
        ),
        pytest.param(
            lambda f: os.truncate(f, 31),
            [],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f2} "
            "holds 31 of 32 bytes; evaluate faults: read EIO 1, first evaluator r1 "
            "evaluate p0/a0: read of {f1} raised EIO; 1 of 1 reads checked",
            {"read EIO": 1, "read ESTALE": 1},
            [_ESTALE_F0, _EIO_F1],
            id="shorter",
        ),
        pytest.param(
            _flip_first_byte,
            [],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f2} "
            "differs from its blake2b; evaluate faults: read EIO 1, first evaluator "
            "r1 evaluate p0/a0: read of {f1} raised EIO; 1 of 1 reads checked",
            {"read EIO": 1, "read ESTALE": 1},
            [_ESTALE_F0, _EIO_F1],
            id="changed",
        ),
        pytest.param(
            _grow,
            [None, "ENOENT"],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: {f2} "
            "holds 33 of 32 bytes before a failed read; evaluate faults: read EIO 1, "
            "read ENOENT 1, first evaluator r1 evaluate p0/a0: read of {f1} raised "
            "EIO; 1 of 1 reads checked",
            {"read EIO": 1, "read ENOENT": 1, "read ESTALE": 1},
            [_EIO_F1, _ESTALE_F0, _ENOENT_F2],
            id="larger-read-enoent",
        ),
        pytest.param(
            lambda f: None,
            [None, "ENOENT"],
            "evaluate faults: read EIO 1, read ENOENT 1, first evaluator r1 evaluate "
            "p0/a0: read of {f1} raised EIO; 0 of 1 reads checked",
            {"read EIO": 1, "read ENOENT": 1, "read ESTALE": 1},
            [_EIO_F1, _ESTALE_F0, _ENOENT_F2],
            id="exact-read-enoent",
        ),
        pytest.param(
            os.unlink,
            [],
            "close_to_open violated 1 of 2, first evaluator r1 evaluate p0/a0: open of "
            "{f2} raised ENOENT; evaluate faults: read EIO 1, first evaluator r1 "
            "evaluate p0/a0: read of {f1} raised EIO; 1 of 1 reads checked",
            {"read EIO": 1, "read ESTALE": 1},
            [_ESTALE_F0, _EIO_F1],
            id="gone",
        ),
    ],
)
def test_publish_evaluate_keeps_the_fault_order_of_a_judged_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    plan: list[int | str | None],
    error: str,
    counted: dict[str, int],
    firsts: list[tuple[str, str]],
) -> None:
    """Evaluator r1 sees the receipt of an attempt of three 32-byte files in
    `publish`, and its `evaluate` read gets the first two files whole before the
    next `os.readv` of each meets ESTALE and EIO, and reads the third after
    `change` with its `os.readv` calls following `plan`. 33 bytes of the third
    before an EIO judge the read as a `close_to_open` violation, and the raw doc
    still lists the EIO that left the read unread without them first, ahead of
    the ESTALE. A whole read of it that gets 31 bytes, or 32 with its first byte
    changed, is a violation that a whole read shows, so the raw doc lists the
    errors in the order the reads met them, the ESTALE first. So it does when the
    third file is gone. When the third's read meets ENOENT after 32 or 33 bytes,
    the raw doc lists the EIO first and that ENOENT last, and after 32 bytes the
    EIO leaves the read unread."""
    _, _, evaluator, ctx, params = _one_attempt(
        tmp_path, monkeypatch, num_files=3, total_bytes=96
    )
    _phase(evaluator, ctx, params, "publish")
    a0 = f"{ctx.workdir}/attempts/p0/a0"
    f0, f1, f2 = (f"{a0}/d0000/f0000000{i}" for i in range(3))
    change(f2)
    fs = _fake(monkeypatch, ctx.workdir)
    for name, steps in ((f0, [None, "ESTALE"]), (f1, [None, "EIO"]), (f2, plan)):
        _plant(monkeypatch, fs, "readv", name, steps)
    got = _words(ctx, partial(_phase, evaluator, ctx, params, "evaluate"))
    raw = ctx.raw_docs["evaluate"]
    names = {"f0": f0, "f1": f1, "f2": f2}
    assert (got, raw["faults"], list(raw["fault_first"].items())) == (
        error.format(**names),
        counted,
        [(key, witness.format(**names)) for key, witness in firsts],
    )


def _stonewalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, world: int, clock: FakeClock
) -> tuple[list[RunContext], Callable[[int], None]]:
    """Set up `world` ranks of `swarm.publish`, the last its one evaluator, which
    reads `clock`, each publisher with one attempt of one 32-byte file, under a
    1 s stonewall with `timeout_s` 0.01, run each publisher's phase `publish`,
    and have publisher r0 alone write its count. Return the ranks' contexts and
    what runs a rank's phase `publish`."""
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    params = swarm_publish.PublishParams.model_validate(
        {
            **_PUBLISH,
            "num_files": 1,
            "total_bytes": 32,
            "attempts": 1,
            "duration_s": 1,
            "timeout_s": 0.01,
            "evaluators": 1,
        }
    )
    sent = _Sent()
    ctxs = [_context(tmp_path, 0, world, world, sent)]
    ranks = [swarm_publish.PublishScenario() for _ in range(world)]
    ranks[0].setup(ctxs[0], params)
    # The other ranks get what rank 0's setup broadcast, and the evaluator the
    # counts that the step after the stonewall agrees on.
    for r in range(1, world):
        comm, at = _Sent(sent.broadcasts[1]), FakeClock()
        if r == world - 1:
            comm, at = _Sent(sent.broadcasts[1], [1] * r + [0]), clock
        ctxs.append(_context(tmp_path, r, world, world, comm, at))
        ranks[r].setup(ctxs[r], params)
    [publish] = [p for p in ranks[0].phases(params) if p.name == "publish"]

    def run(rank: int) -> None:
        ctx = ctxs[rank]
        rec = Recorder(ctx.clock, rank=rank, name="publish", kind=publish.kind, t0_ns=0)
        ranks[rank].run_phase(publish, ctx, params, rec)

    for r in range(world - 1):
        run(r)
    ctxs[0].deferred_calls[0]()
    return ctxs, run


@pytest.mark.parametrize(
    ("flip", "plan", "advance_ns", "error", "counted", "firsts"),
    [
        pytest.param(
            True,
            ["ENOSPC", 5, "EMFILE"],
            10_000_000,
            "close_to_open violated 1 of 1, first evaluator r2 publish p1/a0: {m1} "
            "differs from the published receipt before a failed read; publish "
            "faults: read EIO 1, read ENOSPC 1, first {w0}; 1 of 2 reads checked; "
            "rank 2 also failed, scenario_error: read of {m1} " + EMFILE_WORDS,
            {"read EIO": 1, "read ENOSPC": 1},
            [("read EIO", "{w0}"), ("read ENOSPC", "{w1} ENOSPC")],
            id="raised-emfile",
        ),
        pytest.param(
            True,
            [5, "EIO"],
            2_000_000_000,
            "close_to_open violated 1 of 1, first evaluator r2 publish p1/a0: {m1} "
            "differs from the published receipt before read of {m1} raised EIO; "
            "publish faults: read EIO 2, first {w0}; 1 of 2 reads checked",
            {"read EIO": 2},
            [("read EIO", "{w0}")],
            id="returned-eio",
        ),
        pytest.param(
            False,
            [5, "EIO"],
            2_000_000_000,
            "publish faults: read EIO 2, first {w0}; 0 of 2 reads checked",
            {"read EIO": 2},
            [("read EIO", "{w0}")],
            id="returned-eio-receipt-start",
        ),
        pytest.param(
            True,
            [5, "ENOSPC"],
            2_000_000_000,
            "close_to_open violated 1 of 1, first evaluator r2 publish p1/a0: {m1} "
            "differs from the published receipt before read of {m1} raised ENOSPC; "
            "publish faults: read EIO 1, read ENOSPC 1, first {w0}; 1 of 2 reads "
            "checked",
            {"read EIO": 1, "read ENOSPC": 1},
            [("read EIO", "{w0}"), ("read ENOSPC", "{w1} ENOSPC")],
            id="returned-enospc",
        ),
        pytest.param(
            True,
            ["ENOSPC", 5, "EIO"],
            10_000_000,
            "close_to_open violated 1 of 1, first evaluator r2 publish p1/a0: {m1} "
            "differs from the published receipt before read of {m1} raised EIO; "
            "publish faults: read EIO 2, read ENOSPC 1, first {w1} ENOSPC; 1 of 2 "
            "reads checked",
            {"read EIO": 2, "read ENOSPC": 1},
            [("read ENOSPC", "{w1} ENOSPC"), ("read EIO", "{w0}")],
            id="retried-eio",
        ),
    ],
)
def test_publish_poll_keeps_the_order_of_earlier_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flip: bool,
    plan: list[int | str],
    advance_ns: int,
    error: str,
    counted: dict[str, int],
    firsts: list[tuple[str, str]],
) -> None:
    """Evaluator r2's look in `publish` at p0/a0 meets EIO, and its `os.read`
    calls on the `MANIFEST` of p1/a0, whose first byte differs from the receipt
    when `flip`, follow `plan`, a count returning that many bytes and an errno
    raising it. Its first one moves the clock by `advance_ns`, past p0's
    deadline, and past p1's too unless p1 is looked at again. 5 bytes that
    differ are a `close_to_open` violation, which a raise after them keeps, and
    an error that the look returns after them counts beside it once the poll
    ends, after the errors that earlier looks met, so p0's EIO stays the first
    EIO in the raw doc and the storage error. 5 bytes that the receipt starts
    with leave both looks unread."""
    clock = FakeClock()
    # Publisher r1 writes no count, so r2 waits for p1/a0 until its deadline
    # after the stonewall.
    ctxs, run = _stonewalled(tmp_path, monkeypatch, 3, clock)
    work = ctxs[2].workdir
    m0, m1 = (f"{work}/attempts/p{p}/a0/MANIFEST" for p in (0, 1))
    if flip:
        _flip_first_byte(m1)
    fs = _fake(monkeypatch, work)
    real = fs.os.read
    steps = list(plan)
    met: list[str] = []

    def read(fd: int, size: int) -> bytes:
        path = fs.fds[fd].path
        if path == m0:
            met.append("p0 EIO")
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        if path != m1:
            return real(fd, size)
        if len(steps) == len(plan):
            clock.advance(advance_ns)
        step = steps.pop(0)
        met.append(f"p1 {step}")
        if isinstance(step, str):
            code = getattr(errno, step)
            raise OSError(code, os.strerror(code))
        return real(fd, step)

    monkeypatch.setattr(fs.os, "read", read)
    got = _words(ctxs[2], partial(run, 2))
    # The raw doc that the phase queued after its stonewall step.
    ctxs[2].deferred_calls[1]()
    raw = ctxs[2].raw_docs["publish"]
    words = {
        "m1": m1,
        "w0": f"evaluator r2 publish p0/a0: read of {m0} raised EIO",
        "w1": f"evaluator r2 publish p1/a0: read of {m1} raised",
    }
    assert (met, got, raw["faults"], list(raw["fault_first"].items())) == (
        ["p0 EIO", *(f"p1 {step}" for step in plan)],
        error.format(**words),
        counted,
        [(key, witness.format(**words)) for key, witness in firsts],
    )


@pytest.mark.parametrize(
    ("flip", "plans", "error", "firsts"),
    [
        pytest.param(
            None,
            ([5, "EIO"], ["EIO"]),
            "publish faults: read EIO 2, first {w0} EIO; 2 of 2 reads, 2 of 2 "
            "receipts checked",
            [("read EIO", "{w0} EIO")],
            id="receipt-start-eio",
        ),
        pytest.param(
            0,
            ([5, "EIO"], ["EIO"]),
            "close_to_open violated 1 of 2, first evaluator r1 publish p0/a0: {m0} "
            "differs from the published receipt before read of {m0} raised EIO; "
            "publish faults: read EIO 2, first {w0} EIO; 2 of 2 reads, 2 of 2 "
            "receipts checked",
            [("read EIO", "{w0} EIO")],
            id="other-eio",
        ),
        pytest.param(
            None,
            ([5, "ENOSPC"], ["EIO"]),
            "publish faults: read EIO 1, read ENOSPC 1, first {w0} ENOSPC; 2 of 2 "
            "reads, 2 of 2 receipts checked",
            [("read ENOSPC", "{w0} ENOSPC"), ("read EIO", "{w1} EIO")],
            id="receipt-start-enospc",
        ),
        pytest.param(
            0,
            ([5, "ENOSPC"], ["EIO"]),
            "close_to_open violated 1 of 2, first evaluator r1 publish p0/a0: {m0} "
            "differs from the published receipt before read of {m0} raised ENOSPC; "
            "publish faults: read EIO 1, read ENOSPC 1, first {w0} ENOSPC; 2 of 2 "
            "reads, 2 of 2 receipts checked",
            [("read ENOSPC", "{w0} ENOSPC"), ("read EIO", "{w1} EIO")],
            id="other-enospc",
        ),
        pytest.param(
            1,
            ([5, "ENOSPC"], [5, "EIO"]),
            "close_to_open violated 1 of 2, first evaluator r1 publish p0/a1: {m1} "
            "differs from the published receipt before read of {m1} raised EIO; "
            "publish faults: read EIO 1, read ENOSPC 1, first {w0} ENOSPC; 2 of 2 "
            "reads, 2 of 2 receipts checked",
            [("read ENOSPC", "{w0} ENOSPC"), ("read EIO", "{w1} EIO")],
            id="receipt-start-then-other",
        ),
    ],
)
def test_publish_poll_keeps_a_found_looks_error_ahead_of_a_later_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flip: int | None,
    plans: tuple[list[int | str], list[int | str]],
    error: str,
    firsts: list[tuple[str, str]],
) -> None:
    """Evaluator r1's first pass of looks in `publish` reads the `MANIFEST` of
    p0/a0 and then that of p0/a1, the first byte of attempt `flip` differing
    from the receipt, each with its `os.read` calls following its plan: a count
    returning that many bytes and an errno raising it. Its second pass reads
    whole each receipt that the first did not find. An error that a look meets
    after 5 bytes that differ, which find the receipt, counts ahead of an error
    that a later look met, as it does when its attempt is looked at again after
    bytes that the receipt starts with: p0/a0's EIO stays the first EIO in the
    raw doc and the storage error, ahead of p0/a1's, and its ENOSPC comes before
    p0/a1's EIO. Such an error after p0/a1's bytes counts behind p0/a0's ENOSPC,
    which an earlier look met."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, attempts=2)
    m0, m1 = (f"{ctx.workdir}/attempts/p0/a{n}/MANIFEST" for n in (0, 1))
    if flip is not None:
        _flip_first_byte((m0, m1)[flip])
    fs = _fake(monkeypatch, ctx.workdir)
    for n, plan in enumerate(plans):
        _plant(monkeypatch, fs, "read", f"/a{n}/MANIFEST", plan)
    got = _words(ctx, partial(_phase, evaluator, ctx, params, "publish"))
    raw = ctx.raw_docs["publish"]
    words = {
        "m0": m0,
        "m1": m1,
        "w0": f"evaluator r1 publish p0/a0: read of {m0} raised",
        "w1": f"evaluator r1 publish p0/a1: read of {m1} raised",
    }
    assert (got, list(raw["fault_first"].items())) == (
        error.format(**words),
        [(key, witness.format(**words)) for key, witness in firsts],
    )


@pytest.mark.parametrize("cut", [False, True], ids=["whole", "cut-eio"])
def test_publish_poll_releases_judged_manifest_prefixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cut: bool
) -> None:
    """Twelve looks each prove a wrong MANIFEST before EIO. Their faults wait
    for the first attempt's retry, without keeping twelve 2 MiB prefixes.
    Trace the phase in a child so other threads' allocations do not count."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, attempts=13)
    fs = _fake(monkeypatch, ctx.workdir)
    if cut:
        prefix = bytearray(2 << 20)
        for n in range(1, 13):
            fs.files[f"{ctx.workdir}/attempts/p0/a{n}/MANIFEST"] = prefix
        real = fs.os.read

        def read(fd: int, size: int) -> bytes:
            if fs.fds[fd].pos == 2 << 20:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return real(fd, size)

        monkeypatch.setattr(fs.os, "read", read)
        _plant(monkeypatch, fs, "read", "/a0/MANIFEST", ["EIO"])

    def traced() -> tuple[int, object, dict[str, tuple[int, int]]]:
        tracemalloc.start()
        try:
            _phase(evaluator, ctx, params, "publish")
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        checks = {
            prop: (checked, violations)
            for prop, checked, violations, _, _ in _checks(ctx)
        }
        return peak, ctx.raw_docs["publish"]["faults"], checks

    peak, raw, checks = in_fork(traced)
    assert peak < 10 << 20, peak
    assert raw == ({"read EIO": 13} if cut else {})
    assert checks == {
        "close_to_open": (13, 12 if cut else 0),
        "visible_within_timeout": (13, 0),
    }


@pytest.mark.parametrize("retry", [False, True], ids=["whole", "retry-eio"])
def test_publish_poll_retries_many_receipts_before_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    """All 128 receipts fit before the 1 ms deadline, even when each first
    look gets EIO. Charge the fake clock 1 us per look and 1 us per item that
    a `list` call in the scenario module copies. Copying the pending faults
    with `list(met)` on every retry uses up the deadline."""
    clock = FakeClock()
    data = bytearray(32)
    receipt = f"{_MEMBER} 32 {hashlib.blake2b(data).hexdigest()}\n"
    ctx = _context(tmp_path, 1, 2, 2, _Sent(receipt), clock)
    evaluator = swarm_publish.PublishScenario()
    params = swarm_publish.PublishParams(
        placement="same_node",
        num_files=1,
        total_bytes=32,
        attempts=128,
        duration_s=None,
        timeout_s=0.001,
        poll_interval_ms=0,
    )
    evaluator.setup(ctx, params)
    fs = _fake(monkeypatch, ctx.workdir)
    manifest = bytearray(receipt.encode())
    for n in range(128):
        path = f"{ctx.workdir}/attempts/p0/a{n}"
        fs.files[f"{path}/MANIFEST"] = manifest
        fs.files[f"{path}/{_MEMBER}"] = data
    real = fs.os.read
    seen: set[str] = set()

    def read(fd: int, size: int) -> bytes:
        held = fs.fds[fd]
        if held.pos == 0:
            clock.advance(1_000)
            if retry and held.path not in seen:
                seen.add(held.path)
                raise OSError(errno.EIO, os.strerror(errno.EIO))
        return real(fd, size)

    def charged_list(items: Iterable[object]) -> list[object]:
        copied = builtins.list(items)
        clock.advance(len(copied) * 1_000)
        return copied

    monkeypatch.setattr(fs.os, "read", read)
    monkeypatch.setattr(swarm_publish, "list", charged_list, raising=False)
    _phase(evaluator, ctx, params, "publish")
    assert ctx.raw_docs["publish"]["faults"] == ({"read EIO": 128} if retry else {})
    assert _reads(ctx, "publish", "receipts") == {"read": 128}


@pytest.mark.parametrize("case", ["whole", "all-retry", "expired"])
def test_publish_poll_counts_a_waiting_fault_after_an_expired_look(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: Literal["whole", "all-retry", "expired"],
) -> None:
    """Publisher p0 writes its count, so its deadline can pass before p1 retries.
    When it passes, p1/a1's retry counts its own EIO beside its read.
    The judged ENOSPC from p1/a0 waits for p0/a0's earlier EIO, counted as an
    unread look at poll end. If both can retry, p1/a0's ENOSPC counts just after
    p0/a0's EIO on that attempt's retry."""
    clock = FakeClock()
    data = bytes(32)
    receipt = f"{_MEMBER} 32 {hashlib.blake2b(data).hexdigest()}\n"
    ctx = _context(tmp_path, 2, 3, 3, _Sent(receipt, [1, 2, 0]), clock)
    evaluator = swarm_publish.PublishScenario()
    params = swarm_publish.PublishParams(
        placement="same_node",
        num_files=1,
        total_bytes=32,
        attempts=2,
        duration_s=1,
        timeout_s=0.01,
        poll_interval_ms=0,
    )
    evaluator.setup(ctx, params)
    fs = _fake(monkeypatch, ctx.workdir)
    fs.files[f"{ctx.workdir}/published/p0"] = bytearray(b"1\n")
    attempts = [f"{ctx.workdir}/attempts/{key}" for key in ("p0/a0", "p1/a0", "p1/a1")]
    for path in attempts:
        fs.files[f"{path}/{_MEMBER}"] = bytearray(data)
        fs.files[f"{path}/MANIFEST"] = bytearray(receipt.encode())
    m0, m1, m2 = (f"{path}/MANIFEST" for path in attempts)
    if case != "whole":
        fs.files[m1][0] = ord("x")
        for path, plan in ((m0, ("EIO",)), (m1, (5, "ENOSPC")), (m2, ("EIO",))):
            _plant(monkeypatch, fs, "read", path, plan)
    if case == "expired":
        real = fs.os.read

        def read(fd: int, size: int) -> bytes:
            if fs.fds[fd].path == m2 and clock.now_ns() == 0:
                clock.advance(10_000_000)
            return real(fd, size)

        monkeypatch.setattr(fs.os, "read", read)
    got = _words(ctx, partial(_phase, evaluator, ctx, params, "publish"))
    raw = ctx.raw_docs["publish"]
    if case == "whole":
        assert (got, raw["faults"], _reads(ctx, "publish", "reads")) == (
            None,
            {},
            {"read": 3},
        )
        return
    first = (
        f"evaluator r2 publish p1/a1: read of {m2} raised EIO"
        if case == "expired"
        else f"evaluator r2 publish p0/a0: read of {m0} raised EIO"
    )
    assert raw["faults"] == {"read EIO": 2, "read ENOSPC": 1}
    assert list(raw["fault_first"].items()) == [
        ("read EIO", first),
        ("read ENOSPC", f"evaluator r2 publish p1/a0: read of {m1} raised ENOSPC"),
    ]
    assert got is not None and f"first {first};" in got
    assert _reads(ctx, "publish", "reads") == (
        {"read": 2, "unread": 1} if case == "expired" else {"read": 3}
    )


@pytest.mark.parametrize(
    ("flip", "violation"),
    [
        pytest.param(False, "", id="receipt-start"),
        pytest.param(
            True,
            "close_to_open violated 1 of 3, first evaluator r1 publish p0/a1: {m1} "
            "differs from the published receipt before read of {m1} raised EIO; ",
            id="other",
        ),
    ],
)
def test_publish_poll_counts_a_found_looks_error_at_the_earlier_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool, violation: str
) -> None:
    """Evaluator r1's first pass of looks in `publish` reads 5 bytes that the
    receipt starts with and then ENOSPC from p0/a0, 5 bytes and then EIO from
    p0/a1, whose first byte differs from the receipt when `flip`, and EIO from
    p0/a2. Its second pass reads whole each receipt that the first did not find.
    p0/a1's EIO counts right after p0/a0's ENOSPC and ahead of p0/a2's EIO, both
    when 5 bytes that differ found its receipt, at p0/a0's retry, and when its
    own retry counts it."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch, attempts=3)
    m0, m1 = (f"{ctx.workdir}/attempts/p0/a{n}/MANIFEST" for n in (0, 1))
    if flip:
        _flip_first_byte(m1)
    fs = _fake(monkeypatch, ctx.workdir)
    plans: list[list[int | str]] = [[5, "ENOSPC"], [5, "EIO"], ["EIO"]]
    for n, plan in enumerate(plans):
        _plant(monkeypatch, fs, "read", f"/a{n}/MANIFEST", plan)
    got = _words(ctx, partial(_phase, evaluator, ctx, params, "publish"))
    raw = ctx.raw_docs["publish"]
    w0 = f"evaluator r1 publish p0/a0: read of {m0} raised ENOSPC"
    w1 = f"evaluator r1 publish p0/a1: read of {m1} raised EIO"
    error = (
        f"{violation.format(m1=m1)}publish faults: read EIO 2, read ENOSPC 1, "
        f"first {w0}; 3 of 3 reads, 3 of 3 receipts checked"
    )
    assert (got, raw["faults"], list(raw["fault_first"].items())) == (
        error,
        {"read EIO": 2, "read ENOSPC": 1},
        [("read ENOSPC", w0), ("read EIO", w1)],
    )


@pytest.mark.parametrize(
    ("plan", "error", "faults"),
    [
        pytest.param([], None, {}, id="whole"),
        pytest.param(
            [5, "ENOENT"],
            "publish faults: read ENOENT 1, first evaluator r1 publish p0/a0: read of "
            "{m} raised ENOENT; 1 of 1 reads, 1 of 1 receipts checked",
            {"read ENOENT": 1},
            id="read-enoent",
        ),
    ],
)
def test_publish_look_counts_a_read_enoent_after_its_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: list[int | str | None],
    error: str | None,
    faults: dict[str, int],
) -> None:
    """Evaluator r1's first look in `publish` reads 5 bytes of the `MANIFEST`,
    which the receipt starts with, and its next `os.read` raises ENOENT after the
    open when the plan says so. That ENOENT leaves the look unread, a storage
    error of `publish` in the raw doc and the run's error, and the next look
    finds the receipt."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/a0/MANIFEST", plan)
    got = _words(ctx, partial(_phase, evaluator, ctx, params, "publish"))
    assert (got, ctx.raw_docs["publish"]["faults"]) == (
        None if error is None else error.format(m=manifest),
        faults,
    )


@pytest.mark.parametrize(
    ("change", "plan", "error"),
    [
        pytest.param(lambda m: None, [], None, id="whole"),
        pytest.param(
            lambda m: None,
            [5, "ENOENT"],
            "verify faults: read ENOENT 1, first evaluator r1 verify p0/a0: read of "
            "{m} raised ENOENT; 0 of 1 reads checked",
            id="read-enoent",
        ),
        pytest.param(
            os.unlink,
            [],
            "close_to_open violated 1 of 2, first evaluator r1 verify p0/a0: open of "
            "{m} raised ENOENT after the phases read it",
            id="gone",
        ),
    ],
)
def test_publish_reread_counts_a_read_enoent_after_its_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str], object],
    plan: list[int | str | None],
    error: str | None,
) -> None:
    """Evaluator r1 sees the receipt in `publish`, and verify rereads the attempt
    after `change`, with its `os.read` calls on the `MANIFEST` following `plan`.
    An ENOENT that the reread meets after its open and 5 bytes the receipt starts
    with leaves the reread unread, a storage error of verify, and only the
    open's ENOENT shows the receipt gone, a `close_to_open` violation."""
    _, _, evaluator, ctx, params = _one_attempt(tmp_path, monkeypatch)
    _phase(evaluator, ctx, params, "publish")
    manifest = f"{ctx.workdir}/attempts/p0/a0/MANIFEST"
    change(manifest)
    fs = _fake(monkeypatch, ctx.workdir)
    _plant(monkeypatch, fs, "read", "/a0/MANIFEST", plan)
    got = _words(ctx, partial(evaluator.verify, ctx, params))
    assert got == (None if error is None else error.format(m=manifest))


@pytest.mark.parametrize(
    ("plan", "error", "counted"),
    [
        pytest.param([], None, {}, id="whole"),
        pytest.param(
            [1, "ENOENT"],
            (
                ErrorKind.IO_ERROR,
                (
                    "publish faults: read ENOENT 1, first {w}; 1 of 1 reads, 1 of 1 "
                    "receipts checked"
                ),
            ),
            {"read ENOENT": "{w}"},
            id="read-enoent",
        ),
    ],
)
def test_publish_counts_a_count_read_that_meets_enoent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: list[int | str | None],
    error: tuple[ErrorKind, str] | None,
    counted: dict[str, str],
) -> None:
    """Under a stonewall, evaluator r1 looks only once publisher r0 wrote its
    count, and reads the count, whose second `os.read` raises ENOENT after its
    open when the plan says so. That ENOENT counts as a storage error of
    `publish`, in the evaluator's raw doc and in the run's error."""
    ctxs, run = _stonewalled(tmp_path, monkeypatch, 2, FakeClock())
    fs = _fake(monkeypatch, ctxs[1].workdir)
    _plant(monkeypatch, fs, "read", "/published/p0", plan)

    def phase() -> None:
        run(1)
        for call in ctxs[1].deferred_calls:
            call()

    got = _outcome(ctxs[1], phase)
    doc = ctxs[1].raw_docs["publish"]
    count = f"{ctxs[1].workdir}/published/p0"
    w = f"evaluator r1 publish count of p0: read of {count} raised ENOENT"
    assert (
        None if got is None else (got.kind, got.message),
        doc["faults"],
        doc.get("fault_first", {}),
    ) == (
        None if error is None else (error[0], error[1].format(w=w)),
        {key: 1 for key in counted},
        {key: witness.format(w=w) for key, witness in counted.items()},
    )


def test_browse_counts_judge_only_what_a_cut_walk_listed() -> None:
    """A walk that a storage error cut short after it listed p0/a0 twice counts
    that name in `listed_twice` and misses nothing, since the rest is unlisted.
    A whole walk of the same names misses p0/a1 too."""
    cut = Walk(4, [(0, 0), (0, 0)], False)
    whole = cut._replace(whole=True)
    assert browse_counts([cut], [(0, 0), (0, 1)]) == {
        "missed": 0,
        "listed_twice": 1,
        "first": "evaluator r4 browse lists p0/a0 twice",
    }
    assert browse_counts([whole], [(0, 0), (0, 1)])["missed"] == 1


@pytest.mark.parametrize("damaged", [True, False])
def test_state_partial_listing_judges_the_versions_it_returned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """Under `link`, verify's listing of key 0 returns every version name and then
    fails with EIO. A version it returned whose filler differs fails the run with
    `verify_mismatch` naming it, followed by the listing's error, and healthy
    versions leave the listing's `scenario_error` alone, with no version counted
    as lost."""
    if damaged:
        _edit_before_verify(monkeypatch, "k00000/v000000001", _flip_bit)
    real_scandir, real_verify = os.scandir, swarm_state.StateScenario.verify

    class ThenEio:
        """The listing of key 0, which gives every entry and then raises EIO."""

        def __init__(self, path: str) -> None:
            self._path = path
            self._entries = list(real_scandir(path))

        def __enter__(self) -> Iterator[os.DirEntry[str]]:
            yield from self._entries
            raise OSError(errno.EIO, os.strerror(errno.EIO), self._path)

        def __exit__(self, *exc: object) -> None:
            return None

    def scandir(path: Any) -> Any:
        if str(path).endswith("/state/k00000"):
            return ThenEio(str(path))
        return real_scandir(path)

    def verify(self: swarm_state.StateScenario, *args: Any) -> Any:
        # Only verify's listing fails, so the phase links every version.
        monkeypatch.setattr(os, "scandir", scandir)
        return real_verify(self, *args)

    monkeypatch.setattr(swarm_state.StateScenario, "verify", verify)
    params = {**_STATE, "style": "link"}
    codes, record = run_ranks("swarm.state", tmp_path, params, 1, monkeypatch)
    key = f"{tmp_path}/prism-{record['run_id']}/state/k00000"
    eio = f"listdir of {key} raised EIO"
    error = record["error"]
    if not damaged:
        assert (codes, error["kind"], eio in error["message"]) == (
            [4],
            "scenario_error",
            True,
        ), error
        return
    assert (codes, error["kind"]) == ([4], "verify_mismatch"), error
    assert error["message"].startswith(
        f"{key}/v000000001 holds a damaged value, filler differs"
    ), error
    assert eio in error["message"], error
