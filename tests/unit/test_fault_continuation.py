# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A storage error is one observation. Each reader loop and verify read, with
one storage error planted once, a few times, or on every call, and with none,
through `run_job`: the record names the error by syscall, errno, and path, and the
reader keeps its pacing and reads the later generations, rounds, attempts, files,
and boards, so the checks judge as many reads as the healthy control does."""

import errno
import itertools
import json
import os
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from support.fakes import PacedClock, SharedClock
from support.planted import run_ranks
from support.raises import LATER, later_error, later_words
from support.ranks import HANG_S, drop_rank, lose_after_verify
from support.verdicts import judge_attempts
from test_reader_faults import _BOARD, _arm_method, _Injector, _raw, _scrub
from test_swarm import publish_before_looks

from prism_bench.cli import main
from prism_bench.scenarios import (
    agent,
    coord,
    data,
    metadata,
    swarm_board,
    swarm_checkout,
    swarm_publish,
    workflow,
)
from prism_bench.scenarios.swarm_board import board_record
from prism_bench.storage.faults import (
    CutRead,
    Fault,
    read_from,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import IoError


@dataclass(frozen=True)
class Control:
    """One reader loop, the storage error planted in it, if any, and what the run
    keeps. The error is `code` from `syscall` on `limit` matching calls from the
    `nth`, counting from 0, or on every one from it when `limit` is None, on a
    path ending in `name`, while `method` of `owner` runs and `when` holds for its
    arguments. `checked` maps each property to the reads it judged and `violated`
    to the violations it found, `raw` is the phase and the `faults` of the raw doc
    of rank `reader`, and `error` is the run's error kind and message, with each
    workdir as `<w>`."""

    scenario: str
    params: dict[str, Any]
    ranks: int
    owner: type[Any]
    method: str
    syscall: str
    code: int | None
    name: str
    codes: list[int]
    checked: dict[str, int]
    raw: tuple[str, dict[str, int]] | None = None
    error: tuple[str, str] | None = None
    when: Callable[..., bool] = lambda *a: True
    nth: int = 0
    limit: int | None = 1
    violated: dict[str, int] = field(default_factory=dict)
    reader: int = 1
    timing: Callable[[pytest.MonkeyPatch], dict[str, Any]] = lambda mp: {}
    """Patches that fix the order of the ranks' calls, returning the clock and
    sleep they need as keywords of `run_ranks`."""


def _race_in_turns(mp: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put the writer and the
    reader of one board on one `SharedClock` and make them take turns in phase
    `race`. Each race publish waits until the reader has read every generation
    published before it and waits in its poll sleep, or has ended its race. That
    sleep waits for the next publish, or the end of the writer's race, and then
    moves the clock, while a sleep after a try that read nothing new, as when
    the try met a storage error, moves it at once. So the reader reads the
    generations of `visibility` before the first race publish and each race
    generation once, whatever the host does. The reader must sleep after each
    try, so `poll_interval_ms` is above 0."""
    put, race, log = (
        swarm_board.BoardScenario._put,
        swarm_board.BoardScenario._race,
        swarm_board.BoardScenario._log_race,
    )
    clock = SharedClock()
    turn = threading.Condition()
    published, read, parked = [0], [-1], [False]
    ended: set[str] = set()
    role = threading.local()

    def counted(self: swarm_board.BoardScenario, *args: Any) -> None:
        if getattr(role, "on", None) == "writer":
            with turn:
                assert turn.wait_for(
                    lambda: (
                        (parked[0] and read[0] == published[0]) or "reader" in ended
                    ),
                    HANG_S,
                ), f"the reader read no new generation in {HANG_S} s"
        put(self, *args)
        with turn:
            published[0] += 1
            turn.notify_all()

    def raced(self: swarm_board.BoardScenario, *args: Any) -> None:
        role.on = "reader" if self._own is None else "writer"
        try:
            race(self, *args)
        finally:
            with turn:
                ended.add(role.on)
                turn.notify_all()
            role.on = None

    def logged(self: swarm_board.BoardScenario, *args: Any) -> None:
        log(self, *args)
        # No publish runs while the reader tries, so a read it logs saw every
        # publish so far.
        with turn:
            read[0] = published[0]

    def sleep(ns: int) -> None:
        if getattr(role, "on", None) == "reader":
            with turn:
                if read[0] == published[0]:
                    parked[0] = True
                    turn.notify_all()
                    assert turn.wait_for(
                        lambda: published[0] > read[0] or "writer" in ended, HANG_S
                    ), f"no generation came in {HANG_S} s"
                    parked[0] = False
        clock.advance(ns)

    mp.setattr(swarm_board.BoardScenario, "_put", counted)
    mp.setattr(swarm_board.BoardScenario, "_race", raced)
    mp.setattr(swarm_board.BoardScenario, "_log_race", logged)
    return {"clock": clock, "sleep": sleep}


_PACED = {**_BOARD, "flush_interval_ms": 100}
_HELD = {**_PACED, "check": "held", "publish": "append"}
_SIZE = {**_PACED, "check": "size", "publish": "replace"}


def _board(
    params: dict[str, Any], method: str, syscall: str, code: int | None
) -> list[Any]:
    """The healthy control and the given fault of a board reader's `method`. Each
    phase publishes 3 generations, the writer's race spaces its 3 publishes 100 ms
    apart, and the reader polls every 1 ms, with both on one clock that they take
    turns on in `race` (`_race_in_turns`). `close_to_open` judges the 3
    visibility polls. The race property judges 4 race reads: the first, which
    finds the 3 visibility generations, and one read of each race generation."""
    prop = "append_atomic" if params["check"] == "held" else "atomic_replace"
    name = errno.errorcode[code] if code else "healthy"
    phase = "race" if method.startswith("_race") else "visibility"
    faults = {} if code is None else {f"{syscall} {name}": 1}
    error = None
    if code == errno.EIO:
        where = "read 1" if phase == "race" else "round 0"
        error = (
            "io_error",
            (
                f"{phase} faults: {syscall} EIO 1, first reader r1 board b0 {where}: "
                f"{syscall} of <w>/boards/b0 raised EIO"
            ),
        )
    return [
        pytest.param(
            Control(
                "swarm.board",
                params,
                2,
                swarm_board.BoardScenario,
                method,
                syscall,
                code,
                "/boards/b0",
                [4, 4] if code == errno.EIO else [0, 0],
                {"close_to_open": 3, prop: 4},
                (phase, faults),
                error,
                when=lambda s, *a: s._own is None,
                timing=_race_in_turns,
            ),
            id=f"board-{params['check']}-{method}-{syscall}-{name}",
        )
    ]


_TWO_BOARDS = {**_BOARD, "boards": 2, "timeout_s": 1.0}
"""Two boards with a deadline long enough that a stalled host does not make a
healthy poll late. The tests assert exact `visible_within_timeout` counts, and
a reader whose first try of a healthy board starts at or past the deadline is
late. A failing or empty board is polled until the deadline in every round, so
each test that uses them runs about 3 s and carries the `integration` marker."""


def _faulted_board(params: dict[str, Any], syscall: str) -> Any:
    """ESTALE on every `syscall` of board b0 by reader r2 in `visibility`, while
    board b1 stays healthy. Every poll of b0 ends on a fault at its deadline and
    judges nothing, and reader r2 still polls b1 in time in each of the 3 rounds,
    so b1's polls judge 3 reads and find no violation. b0's polls run to the
    deadline in each round, about 3 s in all, so the case is `integration`."""
    return pytest.param(
        Control(
            "swarm.board",
            params,
            3,
            swarm_board.BoardScenario,
            "_visibility",
            syscall,
            errno.ESTALE,
            "/boards/b0",
            [0, 0, 0],
            {"close_to_open": 3, "visible_within_timeout": 3},
            when=lambda s, *a: s._own is None,
            limit=None,
            violated={"close_to_open": 0, "visible_within_timeout": 0},
            reader=2,
        ),
        id=f"board-{params['check']}-b0-{syscall}-ESTALE-always",
        marks=pytest.mark.integration,
    )


_PINGPONG = {"rounds": 6, "pairing": "same_node"}
_VISIBILITY = {"rounds": 4, "pairing": "same_node", "poll": "open"}
_PUBLISH = {
    "attempts": 2,
    "placement": "same_node",
    "num_files": 4,
    "total_bytes": 4096,
    "poll_interval_ms": 1,
    "duration_s": None,
    "cache": "as-is",
}
"""`swarm.publish` params whose evaluate phase starts `as-is`: these tests judge
the looks and reads, not the cache."""
_AGENT = {
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "iterations": 3,
    "search": "scan",
    "search_files": 2,
    "edit_files": 2,
    "peer_reads": 0,
    "keep": True,
    "share": "tree",
    "memory_scan": True,
}
_PRIVATE = {**_AGENT, "share": "private", "memory_scan": False}
_CHECKOUT = {
    "readers": 1,
    "experiments_per_rank": 3,
    "num_files": 10,
    "total_bytes": 10000,
    "size_distribution": "fixed",
    "placement": "same_node",
}
_READ = {
    "files_per_rank": 4,
    "file_size": ["4KiB"],
    "cache": "as-is",
    "duration_s": None,
}


CONTROLS = [
    *_board(_HELD, "_race_held", "pread", None),
    *_board(_HELD, "_race_held", "pread", errno.ESTALE),
    *_board(_HELD, "_race_held", "pread", errno.EIO),
    *_board(_HELD, "_race_held", "open", errno.ESTALE),
    *_board(_HELD, "_visibility", "pread", errno.ESTALE),
    *_board(_HELD, "_visibility", "open", errno.ESTALE),
    # The open at the start of visibility and the reopen in round 0 both fail, and
    # the round's next reopen holds the board, so round 0's poll still judges it.
    pytest.param(
        Control(
            "swarm.board",
            _HELD,
            2,
            swarm_board.BoardScenario,
            "_visibility",
            "open",
            errno.ESTALE,
            "/boards/b0",
            [0, 0],
            {"close_to_open": 3, "append_atomic": 4},
            ("visibility", {"open ESTALE": 2}),
            when=lambda s, *a: s._own is None,
            limit=2,
            timing=_race_in_turns,
        ),
        id="board-held-_visibility-open-ESTALE-twice",
    ),
    _faulted_board({**_TWO_BOARDS, "check": "size", "publish": "replace"}, "stat"),
    _faulted_board({**_TWO_BOARDS, "check": "held", "publish": "append"}, "pread"),
    *_board(_SIZE, "_visibility", "stat", None),
    *_board(_SIZE, "_visibility", "stat", errno.ESTALE),
    *_board(_SIZE, "_visibility", "read", errno.EIO),
    *(
        pytest.param(
            Control(
                "coord.visibility",
                _VISIBILITY,
                2,
                coord.VisibilityScenario,
                "run_phase",
                "open",
                code,
                "/n1",
                [0, 0],
                {"visible_within_timeout": 4},
                ("visibility", {} if code is None else {"open ESTALE": 1}),
                when=lambda s, *a: s._seat.role == "partner",
            ),
            id=f"visibility-open-{'healthy' if code is None else 'ESTALE'}",
        )
        for code in (None, errno.ESTALE)
    ),
    *(
        pytest.param(
            Control(
                "coord.pingpong",
                _PINGPONG,
                2,
                coord.PingPongScenario,
                "run_phase",
                "open",
                code,
                "/pair0/flag",
                [0, 0] if code is None else [4, 4],
                {"close_to_open": 14},
                ("pingpong", {} if code is None else {"open EIO": 1}),
                (
                    None
                    if code is None
                    else (
                        "io_error",
                        (
                            "pingpong faults: open EIO 1, first partner r1 pair0/flag "
                            "round 1: open of <w>/pair0/flag raised EIO"
                        ),
                    )
                ),
                when=lambda s, *a: not s._pair.initiator,
                nth=0,
            ),
            id=f"pingpong-flag-open-{'healthy' if code is None else 'EIO'}",
        )
        for code in (None, errno.EIO)
    ),
    pytest.param(
        Control(
            "coord.pingpong",
            _PINGPONG,
            2,
            coord.PingPongScenario,
            "run_phase",
            "read",
            errno.EIO,
            "/pair0/data",
            [4, 4],
            {"close_to_open": 13},
            ("pingpong", {"read EIO": 1}),
            (
                "io_error",
                (
                    "pingpong faults: read EIO 1, first partner r1 pair0/data round 2: "
                    "read of <w>/pair0/data raised EIO"
                ),
            ),
            when=lambda s, *a: not s._pair.initiator,
            nth=2,
        ),
        id="pingpong-data-read-EIO",
    ),
    *(
        pytest.param(
            Control(
                "swarm.publish",
                _PUBLISH,
                2,
                swarm_publish.PublishScenario,
                "_await_receipts",
                "open",
                code,
                "/p0/a0/MANIFEST",
                [0, 0],
                {"visible_within_timeout": 2, "close_to_open": 6},
                ("publish", {} if code is None else {"open ESTALE": 1}),
                when=lambda s, *a: s._src is None,
            ),
            id=f"publish-look-open-{'healthy' if code is None else 'ESTALE'}",
        )
        for code in (None, errno.ESTALE)
    ),
    *(
        pytest.param(
            Control(
                "agent.session",
                _AGENT,
                1,
                agent.AgentSession,
                "run_phase",
                "read",
                code,
                "/notes/r00000.log",
                [0] if code is None else [4],
                {"atomic_replace": 70, "no_estale": 60},
                error=(
                    None
                    if code is None
                    else (
                        "io_error",
                        (
                            "steady faults: read EIO 1, first agent 0 step 0: read of "
                            "<w>/notes/r00000.log raised EIO; 60 of 60 lstats and "
                            "reads checked"
                        ),
                    )
                ),
                when=lambda s, phase, *a: phase.name == "steady",
                reader=0,
            ),
            id=f"agent-memory-read-{'healthy' if code is None else 'EIO'}",
        )
        for code in (None, errno.EIO)
    ),
    # A private tree has no check, so the first storage error of the scan fails
    # the run, named by step, syscall, and path.
    *(
        pytest.param(
            Control(
                "agent.session",
                {**_AGENT, "share": "private", "memory_scan": False},
                1,
                agent.AgentSession,
                "run_phase",
                syscall,
                errno.EIO,
                "",
                [4],
                {},
                error=("scenario_error", f"agent 0 step 0 {syscall} <w>/{path}"),
                when=lambda s, phase, *a: phase.name == "steady",
                reader=0,
            ),
            id=f"agent-private-scan-{syscall}-EIO",
        )
        for syscall, path in (
            ("read", "rank0/ws/d0000/f00000000: read raised EIO"),
            ("listdir", "rank0/ws: listdir raised EIO"),
        )
    ),
    # One more read of a committed file whose read met ESTALE judges experiment
    # r0-0, and a second ESTALE leaves it unjudged.
    *(
        pytest.param(
            Control(
                "swarm.checkout",
                _CHECKOUT,
                2,
                swarm_checkout.CheckoutScenario,
                "_read",
                "read",
                None if limit == 0 else errno.ESTALE,
                "/exp/r0-0/agents/l0",
                [0, 0],
                {"close_to_open": 3 - (limit == 2)},
                ("read", {} if limit == 0 else {"read ESTALE": limit}),
                limit=limit,
            ),
            id=f"checkout-read-ESTALE-{limit}",
            marks=[
                pytest.mark.skipif(shutil.which("git") is None, reason="no git"),
                pytest.mark.integration,
            ],
        )
        for limit in (0, 1, 2)
    ),
]


@pytest.mark.parametrize("control", CONTROLS)
def test_a_fault_ends_only_its_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: Control
) -> None:
    """Its `checkout-read-ESTALE-0`, `checkout-read-ESTALE-1`, and
    `checkout-read-ESTALE-2` cases start git children and took 1.5 s or more in each
    of two local 2-CPU runs, so they run with the integration tests."""
    timing = control.timing(monkeypatch)
    if control.code is not None:
        calls = itertools.count()
        inj = _Injector(
            monkeypatch,
            control.syscall,
            control.code,
            control.name,
            lambda path: next(calls) >= control.nth,
            control.limit,
        )
        _arm_method(monkeypatch, control.owner, control.method, inj, control.when)
    codes, record = run_ranks(
        control.scenario,
        tmp_path,
        control.params,
        control.ranks,
        monkeypatch,
        **timing,
    )
    assert codes == control.codes
    error = record["error"]
    got = None if error is None else (error["kind"], _scrub(error["message"], tmp_path))
    if control.error is None or got is None:
        assert got == control.error
    else:
        assert (got[0], got[1][: len(control.error[1])]) == control.error
    checked = {s["property"]: s["checked"] for s in record["semantics"]}
    violated = {s["property"]: s["violations"] for s in record["semantics"]}
    assert {k: checked[k] for k in control.checked} == control.checked
    assert {k: violated[k] for k in control.violated} == control.violated
    if control.raw is not None:
        phase, faults = control.raw
        assert _raw(tmp_path, record, control.reader, phase)["faults"] == faults


_TREE = {"events": 1, "num_files": 6, "total_bytes": "6KiB"}
_CREATE = {"files_per_rank": 4, "file_size": 1024, "duration_s": None}


@pytest.mark.parametrize(
    ("scenario", "params", "owner", "syscall", "name", "expected"),
    [
        pytest.param("data.read", _READ, data.DataRead, "read", "/f1-s4096.bin", None),
        pytest.param(
            "data.read",
            _READ,
            data.DataRead,
            "read",
            "/f1-s4096.bin",
            "read of <w>/d0/f1-s4096.bin raised EIO; 3 of 4 files checked",
            id="data-read",
        ),
        pytest.param(
            "data.read",
            _READ,
            data.DataRead,
            "close",
            "/f1-s4096.bin",
            "close of <w>/d0/f1-s4096.bin raised EIO; 4 of 4 files checked",
            id="data-close",
        ),
        pytest.param(
            "workflow.copy_tree",
            _TREE,
            workflow.CopyTreeScenario,
            "read",
            "/copy0/d0000/f00000001",
            "read of <w>/rank0/copy0/d0000/f00000001 raised EIO; 5 of 6 files checked",
            id="tree-read",
        ),
        pytest.param(
            "workflow.copy_tree",
            _TREE,
            workflow.CopyTreeScenario,
            "close",
            "/copy0/d0000/f00000001",
            "close of <w>/rank0/copy0/d0000/f00000001 raised EIO; 6 of 6 files checked",
            id="tree-close",
        ),
        pytest.param(
            "workflow.copy_tree",
            _TREE,
            workflow.CopyTreeScenario,
            "listdir",
            "/copy0/d0000",
            "listdir of <w>/rank0/copy0/d0000 raised EIO; 6 of 6 files checked",
            id="tree-listing",
        ),
        pytest.param(
            "workflow.tar",
            _TREE,
            workflow.TarScenario,
            "open",
            "/archive-0.tar",
            "open of <w>/rank0/archive-0.tar raised EIO; 0 of 1 archives checked",
            id="tar-open",
        ),
        pytest.param(
            "metadata.create",
            _CREATE,
            metadata.CreateScenario,
            "read",
            "/f0000001",
            "read of <w>/rank-00000/f0000001 raised EIO; 3 of 4 files checked",
            id="metadata-read",
        ),
        pytest.param(
            "metadata.create",
            _CREATE,
            metadata.CreateScenario,
            "close",
            "/f0000001",
            "close of <w>/rank-00000/f0000001 raised EIO; 4 of 4 files checked",
            id="metadata-close",
        ),
        pytest.param(
            "metadata.create",
            _CREATE,
            metadata.CreateScenario,
            "stat",
            "/f0000002",
            "stat of <w>/rank-00000/f0000002 raised EIO; 3 of 4 files checked",
            id="metadata-stat",
        ),
        pytest.param(
            "metadata.create",
            _CREATE,
            metadata.CreateScenario,
            "listdir",
            "/rank-00000",
            "listdir of <w>/rank-00000 raised EIO; 0 of 4 files checked",
            id="metadata-listing",
        ),
        pytest.param(
            "agent.session", _PRIVATE, agent.AgentSession, "read", "/f00000001", None
        ),
        pytest.param(
            "agent.session",
            _PRIVATE,
            agent.AgentSession,
            "read",
            "/rank0/ws/d0000/f00000001",
            "read of <w>/rank0/ws/d0000/f00000001 raised EIO; 20 of 21 files checked",
            id="agent-workspace-read",
        ),
        pytest.param(
            "agent.session",
            _PRIVATE,
            agent.AgentSession,
            "close",
            "/rank0/ws/d0000/f00000001",
            "close of <w>/rank0/ws/d0000/f00000001 raised EIO; 21 of 21 files checked",
            id="agent-workspace-close",
        ),
        pytest.param(
            "agent.session",
            _PRIVATE,
            agent.AgentSession,
            "read",
            "/notes/r00000.log",
            "read of <w>/notes/r00000.log raised EIO; 20 of 21 files checked",
            id="agent-notes-read",
        ),
    ],
)
def test_verify_reads_every_file_after_a_storage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    owner: type[Any],
    syscall: str,
    name: str,
    expected: str | None,
) -> None:
    """A storage error of one verify read or listing leaves that file or directory
    unchecked, and verify checks the rest, so the error names the call, its path,
    and the files checked. A failed close leaves the file it closed checked. The
    healthy control passes."""
    if expected is not None:
        inj = _Injector(monkeypatch, syscall, errno.EIO, name)
        _arm_method(monkeypatch, owner, "verify", inj, lambda *a: True)
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    error = record["error"]
    got = None if error is None else (error["kind"], _scrub(error["message"], tmp_path))
    want = None
    if expected is not None:
        want = (
            "scenario_error",
            f"verify faults: {syscall} EIO 1, first verify: {expected}",
        )
    assert (codes, got) == ([0] if expected is None else [4], want)


def test_an_evaluate_read_judges_the_files_after_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An evaluate read of attempt p0/a0 whose first file meets ESTALE still reads
    the next file, finds it short, and keeps that as a close_to_open violation, and
    verify's rereads of both attempts find them whole."""
    real = swarm_publish._read_file
    calls: list[str] = []
    armed = threading.local()

    def read_file(
        member: swarm_publish._MemberRead,
        buf: memoryview,
        hash_chunk: Callable[[memoryview], None] | None,
    ) -> tuple[int | Fault, Fault | None]:
        got, shut = real(member, buf, hash_chunk)
        path = member.path
        if "/p0/a0/" not in path or not getattr(armed, "on", False):
            return got, shut
        calls.append(path)
        if len(calls) == 1:
            return Fault("read", "ESTALE", path), None
        if len(calls) == 2 and not isinstance(got, Fault):
            return got - 1, shut
        return got, shut

    real_evaluate = swarm_publish.PublishScenario._evaluate

    def evaluate(self: Any, *args: Any) -> Any:
        armed.on = self._src is None
        try:
            return real_evaluate(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_publish, "_read_file", read_file)
    monkeypatch.setattr(swarm_publish.PublishScenario, "_evaluate", evaluate)
    codes, record = run_ranks("swarm.publish", tmp_path, _PUBLISH, 2, monkeypatch)
    check = next(s for s in record["semantics"] if s["property"] == "close_to_open")
    assert (len(calls), codes, record["error"]["kind"]) == (
        4,
        [4, 4],
        "verify_mismatch",
    )
    assert (check["checked"], check["violations"], check["faults"]) == (
        6,
        1,
        {"read ESTALE": 1},
    )
    assert re.fullmatch(
        r"evaluator r1 evaluate p0/a0: \S+ holds \d+ of \d+ bytes", check["example"]
    ), check["example"]


def test_a_failed_phase_keeps_its_raw_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's second publish fails, so phase visibility fails on every rank
    after the reader polled round 0. The record keeps no phase, and the reader's
    raw doc of the failed phase is still a side file beside it."""
    real = swarm_board._publish
    published: list[int] = []

    def publish(*args: Any) -> None:
        published.append(1)
        if len(published) == 2:
            raise OSError(errno.EIO, "injected")
        real(*args)

    monkeypatch.setattr(swarm_board, "_publish", publish)
    codes, record = run_ranks("swarm.board", tmp_path, _SIZE, 2, monkeypatch)
    doc = _raw(tmp_path, record, 1, "visibility")
    raws = sorted(f["path"] for f in record["side_files"] if f["kind"] == "raw")
    assert (codes, record["status"], record["phases"]) == ([4, 4], "failed", [])
    assert (doc["polls"], doc["faults"], [p.split("/")[-1] for p in raws]) == (
        1,
        {},
        ["r1-visibility.json"],
    )


def test_a_look_that_finds_no_receipt_after_a_storage_error_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The evaluator's first look at attempt p0/a0 meets ESTALE, and every later
    look finds no receipt until `timeout_s` passes. Those looks are observations,
    so `visible_within_timeout` judges the attempt and counts it as not visible.
    Each rank runs on its own `PacedClock`, so `timeout_s` counts the evaluator's
    1 ms polls, 20 of them, and a stalled host cannot end the looks early."""
    real = swarm_publish._read_receipt
    looks: list[str] = []

    def read_receipt(root: str, receipt: bytes) -> Any:
        if not root.endswith("/p0/a0"):
            return real(root, receipt)
        looks.append(root)
        errno_name = "ESTALE" if len(looks) == 1 else "ENOENT"
        return Fault("open", errno_name, f"{root}/MANIFEST"), None

    publish_before_looks(monkeypatch, 1)
    real_await = swarm_publish.PublishScenario._await_receipts

    def await_receipts(self: Any, *args: Any) -> Any:
        monkeypatch.setattr(swarm_publish, "_read_receipt", read_receipt)
        try:
            return real_await(self, *args)
        finally:
            monkeypatch.setattr(swarm_publish, "_read_receipt", real)

    monkeypatch.setattr(
        swarm_publish.PublishScenario, "_await_receipts", await_receipts
    )
    params = {**_PUBLISH, "timeout_s": 0.02}
    codes, record = run_ranks(
        "swarm.publish", tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    checks = {
        s["property"]: (s["checked"], s["violations"]) for s in record["semantics"]
    }
    assert (codes, checks["visible_within_timeout"]) == ([0, 0], (2, 1))
    assert len(looks) > 2


@pytest.mark.integration
@pytest.mark.parametrize(
    ("fault", "visible"),
    [pytest.param(False, (6, 3), id="healthy"), pytest.param(True, (5, 3), id="b0")],
)
def test_a_parked_poll_resumed_past_its_deadline_is_not_late(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: bool,
    visible: tuple[int, int],
) -> None:
    """Reader r2's board b1 never shows a new generation, so each of its 3 polls
    times out. With one ESTALE on the first stat of b0, b0's round 0 poll is parked
    behind b1's and tried again past the deadline, where it reads the generation.
    No read showed b0 short at the deadline, so that poll judges `close_to_open`
    only, and `visible_within_timeout` counts b1's 3 timeouts in either run.
    Those timeouts leave `close_to_open` inconclusive, so every rank exits 4.
    b1's polls run to the deadline in each round, about 3 s in all, so the test
    is `integration`."""
    raised: list[str] = []
    armed = threading.local()

    def stale_b0(path: Any) -> Any:
        if getattr(armed, "on", False) and str(path).endswith("/boards/b1"):
            return 0
        b0 = str(path).endswith("/boards/b0")
        if getattr(armed, "on", False) and fault and b0 and not raised:
            raised.append(str(path))
            return Fault("stat", "ESTALE", str(path))
        return stat_size(path)

    real_visibility = swarm_board.BoardScenario._visibility

    def visibility(self: Any, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_visibility(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_board, "stat_size", stale_b0)
    monkeypatch.setattr(swarm_board.BoardScenario, "_visibility", visibility)
    params = {**_TWO_BOARDS, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    checks = {
        s["property"]: (s["checked"], s["violations"]) for s in record["semantics"]
    }
    assert (codes, len(raised), checks["close_to_open"][0]) == (
        [4, 4, 4],
        int(fault),
        6,
    )
    assert checks["visible_within_timeout"] == visible


@pytest.mark.parametrize("method", ["_race_held", "_visibility"])
def test_a_stale_held_fd_is_opened_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """The reader's first pread of board b0 in `method` meets ESTALE, and every
    later call on that fd fails the same way, as an NFS client keeps a stale
    handle. The reader closes the fd and opens b0 again by path, so it judges the
    reads of the healthy control: 3 visibility polls and 4 race reads. The writer
    and the reader take turns on one clock in `race` (`_race_in_turns`)."""
    timing = _race_in_turns(monkeypatch)
    real_open, real_pread = os.open, os.pread
    paths: dict[int, str] = {}
    stale: set[int] = set()
    armed = threading.local()

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        paths[fd] = str(path)
        stale.discard(fd)
        return fd

    def pread(fd: int, n: int, offset: int) -> bytes:
        first = getattr(armed, "on", False) and not getattr(armed, "done", False)
        if first and paths.get(fd, "").endswith("/boards/b0"):
            armed.done = True
            stale.add(fd)
        if fd in stale:
            raise OSError(errno.ESTALE, "Stale file handle", paths.get(fd))
        return real_pread(fd, n, offset)

    real_method = getattr(swarm_board.BoardScenario, method)

    def run(self: Any, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_method(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(swarm_board.BoardScenario, method, run)
    params = {**_HELD, "timeout_s": 1.0}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    checks = {s["property"]: s["checked"] for s in record["semantics"]}
    phase = "race" if method == "_race_held" else "visibility"
    assert (codes, checks) == (
        [0, 0],
        {"close_to_open": 3, "visible_within_timeout": 3, "append_atomic": 4},
    )
    assert _raw(tmp_path, record, 1, phase)["faults"] == {"pread ESTALE": 1}


def test_report_fills_the_race_calls_of_a_new_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The record's race check, which the reader's checks count as it reads,
    carries no `calls` or `misses`, and `prism report` fills both from the
    reader's raw doc of `race`: the reader's first stat of board b0 finds no
    board, then it reads each race generation once, in turns with the writer on
    one clock (`_race_in_turns`)."""
    timing = _race_in_turns(monkeypatch)
    gone = _Injector(monkeypatch, "stat", errno.ENOENT, "/boards/b0")
    real = swarm_board.BoardScenario._race

    def race(self: swarm_board.BoardScenario, *args: Any) -> None:
        with gone.on(self._own is None):
            real(self, *args)

    monkeypatch.setattr(swarm_board.BoardScenario, "_race", race)
    params = {**_BOARD, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    [path] = (tmp_path / "out").glob("*.json")
    capsys.readouterr()
    assert main(["report", str(path), "--json"]) == 0
    [reported] = json.loads(capsys.readouterr().out)["records"]

    def counts(semantics: list[dict[str, Any]]) -> list[Any]:
        return [
            (c["checked"], c["violations"], c["calls"], c["misses"])
            for c in semantics
            if c["property"] == "atomic_replace"
        ]

    assert (codes, counts(record["semantics"]), counts(reported["semantics"])) == (
        [4, 4],
        [(4, 1, {}, {})],
        [(4, 1, {"open": 3, "read": 3, "stat": 4}, {"stat ENOENT": 1})],
    )


def _cut_read(
    mp: pytest.MonkeyPatch,
    method: str,
    size: int,
    code: str | None,
    flip: bool,
    got_before: bytes | None = None,
) -> list[int]:
    """Make the reader's first whole read of board b0 in `method` that gets `size`
    bytes fail with `code` after its first 100 bytes, with byte 20 of them
    flipped when `flip`, so the first record they hold is torn, or after
    `got_before` in their place when given, or with no `code` return
    `got_before` whole, and return the list that holds the size of the read it
    cut."""
    real_read = read_whole_and_close
    real_method = getattr(swarm_board.BoardScenario, method)
    armed = threading.local()
    cut: list[int] = []

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read(path)
        hit = isinstance(got, bytes) and len(got) == size and Path(path).name == "b0"
        if not getattr(armed, "on", False) or not hit or cut:
            return got, shut
        assert isinstance(got, bytes)
        cut.append(len(got))
        held = bytearray(got[:100])
        held[20] ^= flip
        if code is None:
            assert got_before is not None
            return got_before, shut
        failed = CutRead("read", code, str(path))
        failed.held = bytes(held) if got_before is None else got_before
        return failed, shut

    def run(self: swarm_board.BoardScenario, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_method(self, *args)
        finally:
            armed.on = False

    mp.setattr(swarm_board, "read_whole_and_close", read)
    mp.setattr(swarm_board.BoardScenario, method, run)
    return cut


def _visibility_rows(record: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Return the `(property, checked, violations)` of the two checks of a
    `swarm.board` record's phase `visibility`. Each counts every poll it judged,
    and the storage error of the phase counts each poll once, so these rows say
    which check judged a poll."""
    return [
        (c["property"], c["checked"], c["violations"])
        for c in record["semantics"]
        if c["property"] in ("close_to_open", "visible_within_timeout")
    ]


_TORN_POLL = (
    "verify_mismatch",
    (
        "close_to_open violated 1 of 2, first reader r1 board <w>/boards/b0 round 1: "
        "read a torn file, published 2"
    ),
)


@pytest.mark.parametrize(
    ("code", "flip", "error"),
    [
        pytest.param("ESTALE", True, _TORN_POLL, id="torn-estale"),
        pytest.param(
            "EIO",
            True,
            (
                _TORN_POLL[0],
                (
                    f"{_TORN_POLL[1]}; visibility faults: read EIO 1, first reader r1 board "
                    "b0 round 1: read of <w>/boards/b0 raised EIO; 2 of 2 polls checked"
                ),
            ),
            id="torn-eio",
        ),
        pytest.param("ESTALE", False, None, id="whole-estale"),
        pytest.param(
            "EIO",
            False,
            (
                "io_error",
                (
                    "visibility faults: read EIO 1, first reader r1 board b0 round 1: "
                    "read of <w>/boards/b0 raised EIO; 2 of 2 polls checked"
                ),
            ),
            id="whole-eio",
        ),
    ],
)
def test_a_cut_poll_read_is_judged_by_its_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    flip: bool,
    error: tuple[str, str] | None,
) -> None:
    """A visibility poll under `check=digest` whose read of generation 2 fails
    after 100 bytes that hold a torn first record is a torn read of the poll,
    which fails close_to_open whatever the errno, and 100 bytes of the right
    record leave the poll to its next try, with the run failed only by an
    unexpected errno."""
    cut = _cut_read(monkeypatch, "_visibility", 128, code, flip)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "publish": "rewrite",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
        _visibility_rows(record),
    ) == (
        [128],
        [0, 0] if error is None else [4, 4],
        error,
        [("close_to_open", 2, int(flip)), ("visible_within_timeout", 2, 0)],
    )


@pytest.mark.parametrize(
    ("code", "flip", "error"),
    [
        pytest.param(
            "ESTALE",
            True,
            (
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 4, first reader r1 board <w>/boards/b0 "
                    "read 1: a torn file"
                ),
            ),
            id="torn-estale",
        ),
        pytest.param(
            "EIO",
            True,
            (
                "verify_mismatch",
                (
                    "atomic_replace violated 1 of 4, first reader r1 board <w>/boards/b0 "
                    "read 1: a torn file; race faults: read EIO 1, first reader r1 board "
                    "b0 read 1: read of <w>/boards/b0 raised EIO; 4 of 4 reads checked"
                ),
            ),
            id="torn-eio",
        ),
        pytest.param("ESTALE", False, None, id="whole-estale"),
        pytest.param(
            "EIO",
            False,
            (
                "io_error",
                (
                    "race faults: read EIO 1, first reader r1 board b0 read 1: read of "
                    "<w>/boards/b0 raised EIO; 4 of 4 reads checked"
                ),
            ),
            id="whole-eio",
        ),
    ],
)
def test_a_cut_race_read_is_judged_by_its_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    flip: bool,
    error: tuple[str, str] | None,
) -> None:
    """A race read under `check=size` whose read of generation 3 fails after 100
    bytes that hold a torn first record is a torn read, which fails
    atomic_replace whatever the errno, and 100 bytes of the right record leave
    the board to its next try, with the run failed only by an unexpected errno.
    The writer and the reader take turns on one clock in `race`
    (`_race_in_turns`)."""
    timing = _race_in_turns(monkeypatch)
    cut = _cut_read(monkeypatch, "_race", 3 * 2 * 64, code, flip)
    params = {**_BOARD, "check": "size", "publish": "replace"}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    failed = record["error"]
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
    ) == (
        [384],
        [0, 0] if error is None else [4, 4],
        error,
    )


@pytest.mark.parametrize(
    "code", [None, "ESTALE", "EIO"], ids=["whole", "ESTALE", "EIO"]
)
def test_a_stale_cut_poll_read_is_judged_by_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str | None
) -> None:
    """A visibility poll under `publish=replace` whose read of generation 2 gets
    the whole record of generation 1, read whole or before a read that fails
    with `code`, is a read of generation 1, which fails close_to_open whatever
    the errno."""
    stale = board_record(0, 1, 0, 64, 0)
    cut = _cut_read(monkeypatch, "_visibility", 128, code, False, stale)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "publish": "replace",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    message = (
        "close_to_open violated 1 of 2, first reader r1 board <w>/boards/b0 round 1: "
        "read generation 1, published 2"
    )
    if code == "EIO":
        message += (
            "; visibility faults: read EIO 1, first reader r1 board b0 round 1: read "
            "of <w>/boards/b0 raised EIO; 2 of 2 polls checked"
        )
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
        _visibility_rows(record),
    ) == (
        [128],
        [4, 4],
        ("verify_mismatch", message),
        [("close_to_open", 2, 1), ("visible_within_timeout", 2, 0)],
    )


def test_a_cut_append_poll_read_skips_its_cut_last_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A visibility poll under `publish=append` whose read of generation 2 fails
    with ESTALE after the right first record and 36 zero bytes of the second
    leaves the poll to its next try, as a whole read skips a cut last record
    under `append`, and the run passes."""
    held = board_record(0, 1, 0, 64, 0) + bytes(36)
    cut = _cut_read(monkeypatch, "_visibility", 128, "ESTALE", False, held)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "publish": "append",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    assert (cut, codes, record["error"]) == ([128], [0, 0], None)


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("stale", "shown"),
    [(False, "a torn file"), (True, "generation 1")],
    ids=["torn", "stale"],
)
def test_a_cut_poll_read_outlives_a_later_raise_in_its_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: bool, shown: str, kind: str
) -> None:
    """In round 1 the reader's first read of b0 fails with ESTALE after 100 bytes
    whose first record is torn, or with `stale` after the whole record of
    generation 1, and the poll's next try raises the `kind` error, which ends
    the phase before the round is judged. The cut read still fails the run with
    `verify_mismatch`, the raise after it."""
    real_read = read_whole_and_close
    real_visibility = swarm_board.BoardScenario._visibility
    armed = threading.local()
    hits: list[int] = []

    def read(path: str | Path) -> tuple[bytes | Fault, Fault | None]:
        got, shut = real_read(path)
        hit = isinstance(got, bytes) and len(got) == 128 and Path(path).name == "b0"
        if not getattr(armed, "on", False) or not hit:
            return got, shut
        assert isinstance(got, bytes)
        hits.append(len(got))
        if len(hits) > 1:
            later_error(kind, str(path))
        held = bytearray(got[:100])
        held[20] ^= 1
        failed = CutRead("read", "ESTALE", str(path))
        failed.held = board_record(0, 1, 0, 64, 0) if stale else bytes(held)
        return failed, shut

    def visibility(self: swarm_board.BoardScenario, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_visibility(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(swarm_board, "read_whole_and_close", read)
    monkeypatch.setattr(swarm_board.BoardScenario, "_visibility", visibility)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 1,
        "flushes": 2,
        "check": "digest",
        "publish": "rewrite",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    board = f"{tmp_path}/prism-{record['run_id']}/boards/b0"
    first = (
        f"close_to_open violated 1 of 2, first reader r1 board {board} round 1: read "
        f"{shown}, published 2; rank 1 {later_words(kind, board)}"
    )
    assert (hits, codes, failed["kind"]) == ([128, 128], [4, 4], "verify_mismatch")
    assert failed["message"].startswith(first), failed["message"]


_RACE_READ_3 = (
    "atomic_replace violated 1 of 4, first reader r1 board <w>/boards/b0 read 3: "
)
_RACE_EIO_3 = (
    "race faults: read EIO 1, first reader r1 board b0 read 3: read of "
    "<w>/boards/b0 raised EIO; 4 of 4 reads checked"
)


def _records(*gens: int) -> bytes:
    """Return board b0's records 0 onward, record j stamped generation `gens[j]`,
    under `post_size` 64 and seed 0."""
    return b"".join(board_record(0, gen, j, 64, 0) for j, gen in enumerate(gens))


def _gen1(size: int) -> bytes:
    """Return the first `size` bytes of generation 1 of board b0 under `post_size`
    64, `posts_per_flush` 2, and seed 0, two records stamped generation 1."""
    return _records(1, 1)[:size]


def _flipped(data: bytes, at: int) -> bytes:
    """Return `data` with byte `at` flipped."""
    return data[:at] + bytes([data[at] ^ 1]) + data[at + 1 :]


@pytest.mark.parametrize(
    ("held", "shown"),
    [
        pytest.param(_gen1(128), "generation 1", id="board"),
        pytest.param(_gen1(100), "generation 1", id="mid-record"),
        pytest.param(_gen1(64), "generation 1", id="one-record"),
        pytest.param(_gen1(36), "generation 1", id="cut-record"),
        pytest.param(_records(1, 2)[:100], "a short file", id="mixed"),
        pytest.param(_flipped(_gen1(100), 20), "a torn file", id="torn"),
        pytest.param(_gen1(8), "a torn file", id="no-header"),
    ],
)
def test_a_stale_cut_poll_read_is_named_by_its_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: bytes, shown: str
) -> None:
    """A visibility poll under `publish=replace` whose read of generation 2 fails
    with ESTALE after `held`, bytes that do not start generation 2, fails
    close_to_open in words of what its records show, each record judged against
    the record of its place at the generation its whole header stamps: the
    stale generation 1 at any cut point, a short file for records of two
    generations, and a torn file for a record unlike its own or for bytes too
    few to hold a header."""
    cut = _cut_read(monkeypatch, "_visibility", 256, "ESTALE", False, held)
    params = {
        "placement": "same_node",
        "post_size": 64,
        "posts_per_flush": 2,
        "flushes": 2,
        "check": "digest",
        "publish": "replace",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    message = (
        "close_to_open violated 1 of 2, first reader r1 board <w>/boards/b0 round 1: "
        f"read {shown}, published 2"
    )
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
    ) == ([256], [4, 4], ("verify_mismatch", message))


@pytest.mark.parametrize(
    ("publish", "code", "got_before", "tries", "error"),
    [
        pytest.param(
            "replace",
            "ESTALE",
            _records(3, 3),
            4,
            ("verify_mismatch", f"{_RACE_READ_3}generation 3 after 4"),
            id="older-estale",
        ),
        pytest.param(
            "replace",
            "EIO",
            _records(3, 3),
            4,
            (
                "verify_mismatch",
                f"{_RACE_READ_3}generation 3 after 4; {_RACE_EIO_3}",
            ),
            id="older-eio",
        ),
        pytest.param(
            "replace",
            "ESTALE",
            _records(5, 4),
            4,
            ("verify_mismatch", f"{_RACE_READ_3}a short file"),
            id="mixed-estale",
        ),
        pytest.param(
            "replace",
            "EIO",
            _records(5, 4),
            4,
            ("verify_mismatch", f"{_RACE_READ_3}a short file; {_RACE_EIO_3}"),
            id="mixed-eio",
        ),
        pytest.param(
            "replace", "ESTALE", _records(4, 4), 5, None, id="read-before-estale"
        ),
        pytest.param(
            "replace",
            "EIO",
            _records(4, 4),
            5,
            ("io_error", _RACE_EIO_3),
            id="read-before-eio",
        ),
        pytest.param(
            "append", "ESTALE", _records(1, 1, 2), 5, None, id="append-estale"
        ),
        pytest.param(
            "replace",
            "ESTALE",
            _flipped(_records(5, 5)[:104], 94),
            4,
            ("verify_mismatch", f"{_RACE_READ_3}a torn file"),
            id="torn-cut-record-estale",
        ),
        pytest.param(
            "replace",
            "EIO",
            _flipped(_records(5, 5)[:104], 94),
            4,
            ("verify_mismatch", f"{_RACE_READ_3}a torn file; {_RACE_EIO_3}"),
            id="torn-cut-record-eio",
        ),
        pytest.param(
            "replace",
            "ESTALE",
            _records(5, 5)[:104],
            5,
            None,
            id="whole-cut-record-estale",
        ),
    ],
)
def test_a_cut_race_read_is_judged_by_its_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publish: str,
    code: str,
    got_before: bytes,
    tries: int,
    error: tuple[str, str] | None,
) -> None:
    """A race read under `check=size` whose read of generation 5 fails after the
    reader read generation 4, holding whole records of generation 3, or of
    generations 5 and 4, is an older generation or a short file, which fails
    atomic_replace whatever the errno, and whole records of generation 4 leave the
    board to its next try, a fifth, with the run failed only by an unexpected errno.
    A cut 40 bytes into the second record of generation 5 is a torn file when a byte
    past that record's header differs, and otherwise leaves the board to its next
    try. Under `append`, whose records are stamped with the generation that appended
    them, the first records of every generation are no mix. The writer and the
    reader take turns on one clock in `race` (`_race_in_turns`)."""
    timing = _race_in_turns(monkeypatch)
    cut = _cut_read(monkeypatch, "_race", 5 * 2 * 64, code, False, got_before)
    params = {**_BOARD, "check": "size", "publish": publish}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    failed = record["error"]
    assert (
        cut,
        codes,
        _raw(tmp_path, record, 1, "race")["tries"],
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
    ) == (
        [640],
        [0, 0] if error is None else [4, 4],
        tries,
        error,
    )


def _cut_pread(
    mp: pytest.MonkeyPatch, method: str, nth: int, code: str, flip: bool
) -> list[int]:
    """Make the reader's `nth` `read_from` of board b0 in `method`, counting from
    1, get its first 64 bytes from one `os.pread`, with byte 20 flipped when
    `flip`, so the generation they start is torn, and then fail with `code` on
    its next `os.pread`, and return the list that holds the offset of the read
    it cut."""
    real_from, real_pread = read_from, os.pread
    real_method = getattr(swarm_board.BoardScenario, method)
    armed = threading.local()
    seen = itertools.count(1)
    cut: list[int] = []

    def pread(fd: int, n: int, offset: int) -> bytes:
        planted = getattr(armed, "preads", 0)
        if planted == 2:
            armed.preads = 1
            got = bytearray(real_pread(fd, n, offset)[:64])
            got[20] ^= flip
            return bytes(got)
        if planted == 1:
            armed.preads = 0
            number = getattr(errno, code)
            raise OSError(number, os.strerror(number))
        return real_pread(fd, n, offset)

    def cut_from(fd: int, offset: int, path: str | Path) -> bytes | Fault:
        on = getattr(armed, "on", False) and Path(path).name == "b0"
        if on and next(seen) == nth:
            cut.append(offset)
            armed.preads = 2
        return real_from(fd, offset, path)

    def run(self: swarm_board.BoardScenario, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_method(self, *args)
        finally:
            armed.on = False

    mp.setattr(os, "pread", pread)
    mp.setattr(swarm_board, "read_from", cut_from)
    mp.setattr(swarm_board.BoardScenario, method, run)
    return cut


@pytest.mark.parametrize(
    ("code", "flip"),
    [("ESTALE", True), ("EIO", True), ("ESTALE", False), ("EIO", False)],
    ids=["torn-estale", "torn-eio", "whole-estale", "whole-eio"],
)
def test_a_cut_held_poll_read_is_judged_by_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, flip: bool
) -> None:
    """A visibility poll under `check=held` whose pread of generation 2, from the
    reader's offset of 128, gets 64 bytes that start the generation torn before
    the next pread fails ends on a torn read, which fails close_to_open whatever
    the errno, and 64 bytes of the right records leave the poll to its next try,
    with the run failed only by an unexpected errno."""
    cut = _cut_pread(monkeypatch, "_visibility", 2, code, flip)
    params = {**_HELD, "flush_interval_ms": 0, "duration_s": None}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    failed = record["error"]
    torn = (
        "close_to_open violated 1 of 3, first reader r1 board <w>/boards/b0 round 1: "
        "read a torn file, published 2"
    )
    eio = (
        "visibility faults: pread EIO 1, first reader r1 board b0 round 1: pread of "
        "<w>/boards/b0 raised EIO; 3 of 3 polls checked"
    )
    error = {
        ("ESTALE", True): ("verify_mismatch", torn),
        ("EIO", True): ("verify_mismatch", f"{torn}; {eio}"),
        ("ESTALE", False): None,
        ("EIO", False): ("io_error", eio),
    }[code, flip]
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
        _raw(tmp_path, record, 1, "visibility")["faults"],
        _visibility_rows(record),
    ) == (
        [128],
        [0, 0] if error is None else [4, 4],
        error,
        {f"pread {code}": 1},
        [("close_to_open", 3, int(flip)), ("visible_within_timeout", 3, 0)],
    )


@pytest.mark.parametrize(
    ("code", "flip"),
    [("ESTALE", True), ("EIO", True), ("ESTALE", False), ("EIO", False)],
    ids=["torn-estale", "torn-eio", "whole-estale", "whole-eio"],
)
def test_a_cut_held_race_read_is_judged_by_its_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, flip: bool
) -> None:
    """A race read under `check=held` whose pread of generation 4, from the
    reader's offset of 384, gets 64 bytes that start the generation torn before
    the next pread fails is a torn read that ends the board, which fails
    append_atomic whatever the errno, and 64 bytes of the right records leave the
    board to its next try, with the run failed only by an unexpected errno.
    The writer and the reader take turns on one clock in `race`
    (`_race_in_turns`)."""
    timing = _race_in_turns(monkeypatch)
    cut = _cut_pread(monkeypatch, "_race_held", 2, code, flip)
    params = {**_HELD, "timeout_s": 1.0}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    failed = record["error"]
    torn = (
        "append_atomic violated 1 of 2, first reader r1 board <w>/boards/b0 read 2: "
        "a torn file"
    )
    eio = (
        "race faults: pread EIO 1, first reader r1 board b0 read 2: pread of "
        "<w>/boards/b0 raised EIO; {n} of {n} reads checked"
    )
    error = {
        ("ESTALE", True): ("verify_mismatch", torn),
        ("EIO", True): ("verify_mismatch", f"{torn}; {eio.format(n=2)}"),
        ("ESTALE", False): None,
        ("EIO", False): ("io_error", eio.format(n=4)),
    }[code, flip]
    assert (
        cut,
        codes,
        failed and (failed["kind"], _scrub(failed["message"], tmp_path)),
        _raw(tmp_path, record, 1, "race")["faults"],
    ) == ([384], [0, 0] if error is None else [4, 4], error, {f"pread {code}": 1})


@pytest.mark.integration
def test_a_failed_race_publish_leaves_no_race_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The writer's race publish of generation 5 raises `IoError`, so the reader
    never reads its final board before `timeout_s`. The record holds the writer's
    `io_error` alone, and the promised race check counts the reader's 2 reads
    with no timeout, since the boards a reader left count only in `verify`, which
    a failed phase skips. So a healthy retry passes the plan. The writer and
    the reader take turns on one clock in `race` (`_race_in_turns`). Its two
    runs and the plan's report took up to 3.7 s at `-n 8` on a loaded host
    (measured), so the test is `integration`."""
    params = {**_BOARD, "publish": "replace", "timeout_s": 1, "duration_s": None}
    real_put = swarm_board.BoardScenario._put

    def put(
        self: swarm_board.BoardScenario, p: Any, data: bytes, rank: int, gen: int
    ) -> None:
        if gen == 5:
            raise IoError(f"writer r{rank} planted failure of generation {gen}")
        real_put(self, p, data, rank, gen)

    paths = [tmp_path / "failed.json", tmp_path / "healthy.json"]
    with monkeypatch.context() as planted:
        planted.setattr(swarm_board.BoardScenario, "_put", put)
        timing = _race_in_turns(planted)
        codes, record = run_ranks("swarm.board", tmp_path, params, 2, planted, **timing)
    next((tmp_path / "out").glob("*.json")).rename(paths[0])
    timing = _race_in_turns(monkeypatch)
    healthy, _ = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    next((tmp_path / "out").glob("*.json")).rename(paths[1])
    judged = judge_attempts(tmp_path, "swarm.board", 2, params, paths, capsys)
    checks = [
        (c["property"], c["promised"], c["checked"], c["violations"], c["timed_out"])
        for c in record["semantics"]
    ]
    assert (codes, record["error"], checks, healthy, judged.code, judged.verdict) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": "writer r0 planted failure of generation 5",
            "rank": 0,
            "capability": None,
        },
        [
            ("close_to_open", True, 3, 0, 0),
            ("visible_within_timeout", False, 3, 0, 0),
            ("atomic_replace", True, 2, 0, 0),
        ],
        [0, 0],
        0,
        "pass",
    )


def test_a_race_timeout_outlives_a_failed_held_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The reader's race deadline passes before its first read, after which the
    held writer publishes every race generation, and the writer's append of
    generation 7 in phase `append` raises `IoError`. The record keeps the
    reader's timeout of board b0 beside the writer's `io_error`, since every
    rank's race passed before `append` began, and the plan stays inconclusive
    after a healthy retry."""
    params = {
        **_BOARD,
        "publish": "append",
        "writer_fd": "held",
        "duration_s": None,
    }
    real_race, real_put = (
        swarm_board.BoardScenario._race,
        swarm_board.BoardScenario._put,
    )

    def race(
        self: swarm_board.BoardScenario,
        phase: Any,
        ctx: Any,
        p: swarm_board.BoardParams,
        rec: Any,
    ) -> None:
        if self._own is None:
            p = p.model_copy(update={"timeout_s": 0})
        real_race(self, phase, ctx, p, rec)

    def put(
        self: swarm_board.BoardScenario, p: Any, data: bytes, rank: int, gen: int
    ) -> None:
        if gen == 7:
            raise IoError(f"writer r{rank} planted failure of generation {gen}")
        real_put(self, p, data, rank, gen)

    paths = [tmp_path / "failed.json", tmp_path / "healthy.json"]
    with monkeypatch.context() as planted:
        planted.setattr(swarm_board.BoardScenario, "_race", race)
        planted.setattr(swarm_board.BoardScenario, "_put", put)
        codes, record = run_ranks("swarm.board", tmp_path, params, 2, planted)
    next((tmp_path / "out").glob("*.json")).rename(paths[0])
    healthy, _ = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch)
    next((tmp_path / "out").glob("*.json")).rename(paths[1])
    judged = judge_attempts(tmp_path, "swarm.board", 2, params, paths, capsys)
    checks = [
        (c["property"], c["promised"], c["checked"], c["violations"], c["timed_out"])
        for c in record["semantics"]
    ]
    failed = record["error"]
    assert (
        codes,
        (failed["kind"], _scrub(failed["message"], tmp_path)),
        checks,
        healthy,
        judged.code,
        judged.verdict,
    ) == (
        [4, 4],
        (
            "io_error",
            (
                "writer r0 planted failure of generation 7; rank 1 also failed, "
                "scenario_error: write_visible inconclusive, 1 of 4 timed out, first "
                "reader r1 board <w>/boards/b0: timed out before a read"
            ),
        ),
        [
            ("write_visible", True, 4, 0, 1),
            ("visible_within_timeout", False, 3, 0, 0),
        ],
        [0, 0],
        5,
        "inconclusive",
    )


def _late_readers(mp: pytest.MonkeyPatch, readers: tuple[int, ...]) -> None:
    """Make each `swarm.board` reader of `readers`, by job rank, race with a
    `timeout_s` of 0, so its deadline passes before its first race read."""
    real_race = swarm_board.BoardScenario._race

    def race(
        self: swarm_board.BoardScenario,
        phase: Any,
        ctx: Any,
        p: swarm_board.BoardParams,
        rec: Any,
    ) -> None:
        if ctx.rank.rank in readers:
            p = p.model_copy(update={"timeout_s": 0})
        real_race(self, phase, ctx, p, rec)

    mp.setattr(swarm_board.BoardScenario, "_race", race)


def _race_timeout_words(prop: str, checked: int) -> str:
    """Return the words of reader r1's promised race timeout of board b0 in a run
    whose rank 2 is lost after it, scrubbed by `_scrub`."""
    return (
        f"{prop} inconclusive, 1 of {checked} timed out, first reader r1 board "
        "<w>/boards/b0: timed out before a read; rank 2 also failed, rank_lost: "
        "lost rank 2"
    )


@pytest.mark.integration
@pytest.mark.parametrize("late", [(1, 2), (1,)], ids=["every-reader", "reader-r1"])
def test_a_race_timeout_outlives_a_rank_lost_at_the_verify_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: tuple[int, ...]
) -> None:
    """Writer r0 and readers r1 and r2 run `swarm.board` under `publish=replace`.
    Each reader of `late` meets its race deadline before its first read, and
    rank 2 is lost at the gather of the verify agreement, after its own verify
    returned. The record keeps reader r1's promised race timeout with the loss
    after it, and so does the race check. Reader r2's own reads count when it
    raced, as the thread ranks' scheduling sets, so its count in the check is
    the check's. Each case took up to 2.2 s at `-n 8` on a loaded host
    (measured), so the test is `integration`."""
    _late_readers(monkeypatch, late)
    lose_after_verify(monkeypatch, swarm_board.BoardScenario, rank=2)
    params = {**_BOARD, "publish": "replace", "duration_s": None}
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    checks = [
        (c["property"], c["promised"], c["checked"], c["violations"], c["timed_out"])
        for c in record["semantics"]
    ]
    race = checks[-1]
    failed = record["error"]
    assert (
        codes,
        (failed["kind"], failed["rank"], _scrub(failed["message"], tmp_path)),
        checks,
    ) == (
        [4, 4],
        ("scenario_error", 1, _race_timeout_words("atomic_replace", race[2])),
        [
            ("close_to_open", True, 6, 0, 0),
            ("visible_within_timeout", False, 6, 0, 0),
            ("atomic_replace", True, 1 if late == (1, 2) else race[2], 0, 1),
        ],
    )


@pytest.mark.integration
def test_a_held_race_timeout_outlives_a_rank_lost_after_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer r0 holds board b0 open under `writer_fd=held`, and readers r1 and
    r2 meet their race deadlines before their first reads. Each counts the board
    it left as a timeout as phase `append` starts, and rank 2 is lost at its
    first collective after its window of `append`. The record keeps reader r1's
    promised timeout with the loss after it, and the check counts the 6 polls
    of `visibility` and r1's race board. It took up to 2.6 s at `-n 8` on a
    loaded host (measured), so the test is `integration`."""
    _late_readers(monkeypatch, (1, 2))
    real_run = swarm_board.BoardScenario.run_phase

    def run_phase(
        self: swarm_board.BoardScenario,
        phase: Any,
        ctx: Any,
        p: swarm_board.BoardParams,
        rec: Any,
    ) -> None:
        real_run(self, phase, ctx, p, rec)
        if phase.name != "append" or ctx.rank.rank != 2:
            return
        comm, calls = ctx.comm, itertools.count()

        def meeting(real: Callable[..., Any]) -> Callable[..., Any]:
            def meet(*args: Any, **kw: Any) -> Any:
                if next(calls) == 0:
                    drop_rank(comm)
                return real(*args, **kw)

            return meet

        for name in ("barrier", "gather", "broadcast"):
            setattr(comm, name, meeting(getattr(comm, name)))

    monkeypatch.setattr(swarm_board.BoardScenario, "run_phase", run_phase)
    params = {
        **_BOARD,
        "publish": "append",
        "writer_fd": "held",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.board", tmp_path, params, 3, monkeypatch)
    checks = [
        (c["property"], c["promised"], c["checked"], c["violations"], c["timed_out"])
        for c in record["semantics"]
    ]
    failed = record["error"]
    assert (
        codes,
        (failed["kind"], failed["rank"], _scrub(failed["message"], tmp_path)),
        checks,
    ) == (
        [4, 4],
        ("scenario_error", 1, _race_timeout_words("write_visible", 7)),
        [
            ("write_visible", True, 7, 0, 1),
            ("visible_within_timeout", False, 6, 0, 0),
        ],
    )
