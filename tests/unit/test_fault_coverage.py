# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A planted fault that fired and a dead handle keep their coverage. The fault
matrix judges a fired call fault by the path it logged, apart from what the
record's checks hold, so a lost judgment never passes an `n/a` cell, and it runs
the `n/a` cells of the call faults and of the stored faults in directory entries
by default. `coord.lock`, `coord.append`, `swarm.state`, and `swarm.checkout`
close a held fd that any of their calls found dead and open it again, as
`swarm.board` does after two errors in a row, and `swarm.sqlite` replaces a
connection whose commit failed, so their checks judge the work after the error as
a run with one transient error does, and the run still fails naming the call."""

import errno
import fcntl
import os
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fault_matrix
import pytest
import smoke
from fault_matrix import Cell, NotApplicable, NotCaught
from support.planted import run_ranks
from support.ranks import HANG_S, run_process_ranks
from test_fault_continuation import _HELD, _race_in_turns
from test_reader_faults import _case, _evaluator_cases, _raw, _scrub

from prism_bench.scenarios import (
    coord,
    swarm_board,
    swarm_checkout,
    swarm_sqlite,
    swarm_state,
)

NA = NotApplicable(outcome="n/a", reason="r")
MISSED_OK = NotCaught(outcome="not_caught", status="ok", reason="r")
CLEAN = [{"property": "close_to_open", "checked": 3, "faults": {}}]
MET = (
    "the run met the fault at <out>/data.write/{}/target/f0, so its cell cannot be n/a"
)
UNSEEN = (
    "no check counted the fault in its faults, or one that did judged fewer reads "
    "than the clean run, so the run cannot show whether a check catches it"
)


def _counted(faults: dict[str, int]) -> list[dict[str, Any]]:
    return [{"property": "close_to_open", "checked": 3, "faults": faults}]


@dataclass(frozen=True)
class MatrixRun:
    """One fault run of `data.write`, under `--na` when `na`: the cell of `fault`,
    whether the fault logs a broken path, whether a rank read it, and the checks
    its ok record holds. `exit` and `row` are the matrix's exit code and the
    fault's verdict, with the run's directory as `<out>`, or None when the matrix
    did not run the cell."""

    fault: str
    cell: Cell
    fired: bool
    read: bool
    semantics: list[dict[str, Any]]
    exit: int
    row: str | None
    na: bool = True


MATRIX_RUNS = [
    pytest.param(
        MatrixRun("estale", NA, False, False, CLEAN, 0, "ok"), id="na-no-fault"
    ),
    pytest.param(
        MatrixRun("estale", NA, True, False, CLEAN, 1, MET.format("estale")),
        id="na-fired-omitted",
    ),
    pytest.param(
        MatrixRun("estale", NA, True, False, CLEAN, 1, MET.format("estale"), False),
        id="na-fired-omitted-default-run",
    ),
    pytest.param(
        MatrixRun(
            "estale",
            NA,
            True,
            False,
            _counted({"stat ESTALE": 1}),
            1,
            MET.format("estale"),
        ),
        id="na-fired-retained",
    ),
    pytest.param(
        MatrixRun(
            "estale", MISSED_OK, True, False, _counted({"stat ESTALE": 1}), 0, "ok"
        ),
        id="cell-fired-retained",
    ),
    pytest.param(
        MatrixRun("estale", MISSED_OK, True, False, CLEAN, 1, UNSEEN),
        id="cell-fired-omitted",
    ),
    pytest.param(
        MatrixRun(
            "estale", MISSED_OK, True, False, _counted({"open ENOENT": 1}), 1, UNSEEN
        ),
        id="cell-fired-other-errno",
    ),
    pytest.param(
        MatrixRun(
            "rename_twice",
            NA,
            True,
            False,
            CLEAN,
            1,
            MET.format("rename_twice"),
        ),
        id="na-unjudged-call-fired",
    ),
    pytest.param(
        MatrixRun("corrupt_byte", NA, True, True, CLEAN, 0, "ok"),
        id="na-bytes-read",
    ),
    pytest.param(
        MatrixRun("corrupt_byte", NA, True, True, CLEAN, 0, None, False),
        id="na-stored-not-run-by-default",
    ),
    pytest.param(
        MatrixRun("deleted", NA, True, True, CLEAN, 1, MET.format("deleted"), False),
        id="na-entry-met-default-run",
    ),
    pytest.param(
        MatrixRun("dir_to_file", NA, True, False, CLEAN, 0, "ok", False),
        id="na-entry-unread-default-run",
    ),
]


@pytest.mark.parametrize("case", MATRIX_RUNS)
def test_a_fired_fault_keeps_its_cell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: MatrixRun,
) -> None:
    def run(
        name: str,
        params: Path,
        target: Path,
        records: Path,
        rank: Any,
        env: Any,
        limit_s: float,
    ) -> tuple[dict[str, Any], int, str]:
        if fault_matrix.FAULT_ENV not in env:
            return {"status": "ok", "error": None, "semantics": CLEAN}, 0, ""
        if env[fault_matrix.FAULT_ENV] == case.fault:
            if case.fired:
                Path(env[fault_matrix.LOG_ENV]).write_text(f"{target}/f0\n")
            if case.read:
                (target.parent / "read").touch()
            return {"status": "ok", "error": None, "semantics": case.semantics}, 0, ""
        return {"status": "ok", "error": None, "semantics": CLEAN}, 0, ""

    cells: dict[str, Cell] = {f: NA for f in fault_matrix.FAULTS}
    cells[case.fault] = case.cell
    monkeypatch.setattr(fault_matrix, "load", lambda: {"data.write": cells})
    monkeypatch.setattr(smoke, "run", run)
    na = ["--na"] if case.na else []
    code = fault_matrix.main(["--out", str(tmp_path), "--jobs", "1", *na])
    rows = {
        line.split()[1]: line.split(maxsplit=4)[4].replace(str(tmp_path), "<out>")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("data.write ")
    }
    assert (code, rows.get(case.fault)) == (case.exit, case.row)


@dataclass(frozen=True)
class LockRun:
    """`coord.lock` with `flock`, 2 ranks of 5 updates each on one counter. Pread
    number `nth` of rank `rank`'s phase, counting from 0, raises ESTALE, and when
    `dead` every later call on that fd does too, while an open by path gets a live
    fd unless `reopen` names the errno of the first such open. `checked` is the
    check's updates and `faults` the faulted rank's raw doc."""

    rank: int
    nth: int | None
    dead: bool
    reopen: int | None
    checked: int
    faults: dict[str, int]
    error: str | None


_FIRST = (
    "lock faults: {} 1, first rank {} counter-0 op {}: {} of <w>/counter-0 raised {}; "
    "4 of 5 ops checked"
)

LOCK_RUNS = [
    pytest.param(LockRun(1, None, False, None, 10, {}, None), id="healthy"),
    pytest.param(
        LockRun(
            1,
            0,
            False,
            None,
            9,
            {"pread ESTALE": 1},
            _FIRST.format("pread ESTALE", 1, 0, "pread", "ESTALE"),
        ),
        id="transient",
    ),
    pytest.param(
        LockRun(
            1,
            0,
            True,
            None,
            9,
            {"pread ESTALE": 1},
            _FIRST.format("pread ESTALE", 1, 0, "pread", "ESTALE"),
        ),
        id="dead-handle",
    ),
    pytest.param(
        LockRun(
            1,
            0,
            True,
            errno.EIO,
            8,
            {"open EIO": 1, "pread ESTALE": 1},
            "lock faults: open EIO 1, pread ESTALE 1, first rank 1 counter-0 op 0: "
            "pread of <w>/counter-0 raised ESTALE; 3 of 5 ops checked",
        ),
        id="dead-handle-reopen-fails-once",
    ),
    pytest.param(
        LockRun(
            0,
            8,
            True,
            None,
            9,
            {"pread ESTALE": 1},
            _FIRST.format("pread ESTALE", 0, 4, "pread", "ESTALE"),
        ),
        id="dead-at-last-op-verify-reopens",
    ),
]


@pytest.mark.parametrize("case", LOCK_RUNS)
def test_a_dead_lock_handle_is_opened_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: LockRun
) -> None:
    """A rank whose counter handle met a storage error opens the counter again,
    and its later ops complete. An op that met a storage error counts no lock
    acquisition, and a failed run keeps the other ops' acquisitions."""
    real_open, real_pread = os.open, os.pread
    paths: dict[int, str] = {}
    stale: set[int] = set()
    calls = {"pread": 0, "fired": 0, "reopen": 0}
    armed = threading.local()

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        on = getattr(armed, "on", False)
        if on and calls["fired"] and case.reopen and not calls["reopen"]:
            calls["reopen"] += 1
            raise OSError(case.reopen, os.strerror(case.reopen), str(path))
        fd = real_open(path, flags, *rest, **kw)
        paths[fd] = str(path)
        stale.discard(fd)
        return fd

    def pread(fd: int, n: int, offset: int) -> bytes:
        if fd in stale:
            raise OSError(errno.ESTALE, "Stale file handle", paths.get(fd))
        if getattr(armed, "on", False) and paths.get(fd, "").endswith("/counter-0"):
            nth, calls["pread"] = calls["pread"], calls["pread"] + 1
            if nth == case.nth:
                calls["fired"] += 1
                if case.dead:
                    stale.add(fd)
                raise OSError(errno.ESTALE, "Stale file handle", paths.get(fd))
        return real_pread(fd, n, offset)

    real_phase = coord.LockScenario.run_phase

    def phase(self: Any, spec: Any, ctx: Any, params: Any, rec: Any) -> None:
        armed.on = ctx.rank.rank == case.rank
        try:
            real_phase(self, spec, ctx, params, rec)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(coord.LockScenario, "run_phase", phase)
    params = {"lock_kind": "flock", "ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    ((check, violations),) = [
        (s["checked"], s["violations"]) for s in record["semantics"]
    ]
    error = record["error"] and _scrub(record["error"]["message"], tmp_path)
    raw = _raw(tmp_path, record, case.rank, "lock")
    assert (codes, check, violations, error) == (
        [0, 0] if case.error is None else [4, 4],
        case.checked,
        0,
        case.error,
    )
    faulted = sum(case.faults.values())
    assert (raw["attempts"], raw["acquisitions"], raw["faults"]) == (
        5,
        5 - faulted,
        case.faults,
    )
    assert record["phases"][0]["hazards"]["lock_wait"]["acquisitions"] == 10 - faulted


@dataclass(frozen=True)
class Dead:
    """A held fd of the file whose path ends in `suffix` dies at call number `nth`,
    counting from 0, of rank `rank`'s calls named `call` on that file in its
    method `stage`, `run_phase` or `verify`: `lock`, `unlock`, `pread`, `pwrite`,
    `write`, `fsync`, or `close`. That call and every later call on the fd raise
    `err` until the fd is closed, an unlock releases before it raises unless
    `holds`, a `write` or `close` makes its call first when `lands`, a close of
    the dead fd raises after it closes when `close_fails`, and an `fstat` of the
    dead fd raises `err` too when `fstat`. An `open` by path gets a live fd, except the rank's first `open` after the fault when `reopen`
    names its errno. A lock call that waits more than `HANG_S` raises EDEADLK, so
    a lock that a dead fd keeps held fails a test instead of hanging it."""

    suffix: str
    call: str
    nth: int
    err: int = errno.ESTALE
    rank: int = 1
    reopen: int | None = None
    stage: str = "run_phase"
    holds: bool = False
    lands: bool = False
    close_fails: bool = False


def _plant_dead(
    monkeypatch: pytest.MonkeyPatch, cls: Any, kind: coord.FdLockKind, dead: Dead
) -> None:
    real_open, real_close, real_write = os.open, os.close, os.write
    real_pread, real_pwrite, real_fsync = os.pread, os.pwrite, os.fsync
    real_lock = coord._FD_LOCKS[kind]
    paths: dict[int, str] = {}
    stale: set[int] = set()
    seen: dict[str, int] = {}
    state: dict[str, Any] = {"fired": False, "reopen": dead.reopen}
    armed = threading.local()

    def broken(fd: int) -> OSError:
        return OSError(dead.err, os.strerror(dead.err), paths.get(fd))

    def fires(fd: int, call: str) -> bool:
        on = getattr(armed, "on", False)
        if on and not state["fired"] and paths.get(fd, "").endswith(dead.suffix):
            nth = seen[call] = seen.get(call, -1) + 1
            if (call, nth) == (dead.call, dead.nth):
                state["fired"] = True
                stale.add(fd)
                return True
        return False

    def meet(fd: int, call: str) -> None:
        if fd in stale or fires(fd, call):
            raise broken(fd)

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        code = state["reopen"]
        if state["fired"] and code and getattr(armed, "on", False):
            state["reopen"] = None
            raise OSError(code, os.strerror(code), os.fspath(path))
        fd = real_open(path, flags, *rest, **kw)
        paths[fd] = os.fspath(path)
        stale.discard(fd)
        return fd

    def close(fd: int) -> None:
        planted = fires(fd, "close")
        failed = planted or (dead.close_fails and fd in stale)
        error = broken(fd)
        stale.discard(fd)
        paths.pop(fd, None)
        real_close(fd)
        if failed:
            raise error

    def pread(fd: int, n: int, offset: int) -> bytes:
        meet(fd, "pread")
        return real_pread(fd, n, offset)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        meet(fd, "pwrite")
        return real_pwrite(fd, data, offset)

    def write(fd: int, data: bytes) -> int:
        if fd in stale:
            raise broken(fd)
        if fires(fd, "write"):
            if dead.lands:
                real_write(fd, data)
            raise broken(fd)
        return real_write(fd, data)

    def fsync(fd: int) -> None:
        meet(fd, "fsync")
        real_fsync(fd)

    def lock(fd: int, op: int) -> None:
        if op == fcntl.LOCK_UN:
            dying = fd in stale or fires(fd, "unlock")
            if not (dead.holds and dying):
                real_lock(fd, op)
            if dying:
                raise broken(fd)
            return
        meet(fd, "lock")
        until = time.monotonic() + HANG_S
        while True:
            try:
                real_lock(fd, op | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() > until:
                    raise OSError(errno.EDEADLK, "lock wait passed its bound") from None
                time.sleep(0.001)

    real_stage = getattr(cls, dead.stage)

    def stage(self: Any, *args: Any) -> Any:
        ctx = args[1] if dead.stage == "run_phase" else args[0]
        armed.on = ctx.rank.rank == dead.rank
        try:
            return real_stage(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(os, "write", write)
    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setitem(coord._FD_LOCKS, kind, lock)
    monkeypatch.setattr(cls, dead.stage, stage)


_COUNTER = (
    "lock faults: {} 1, first rank 1 counter-0 op {}: {} of <w>/counter-0 raised {}; "
    "{} ops checked"
)


@dataclass(frozen=True)
class DeadLock:
    """`coord.lock` with `flock`, 2 ranks of 5 updates each on one counter, under
    `durability` and the `dead` fd of rank 1. `checked` and `violations` are the
    check's, `faults` rank 1's raw doc's, and `error` the run's error."""

    dead: Dead
    durability: str
    checked: int | None
    violations: int | None
    faults: dict[str, int] | None
    error: dict[str, Any]


def _failed(message: str) -> dict[str, Any]:
    return {"kind": "io_error", "message": message, "rank": 1, "capability": None}


DEAD_LOCKS = [
    pytest.param(
        DeadLock(
            Dead("/counter-0", "pread", 0),
            "close",
            9,
            0,
            {"pread ESTALE": 1},
            _failed(_COUNTER.format("pread ESTALE", 0, "pread", "ESTALE", "4 of 5")),
        ),
        id="slot-read",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "pread", 1),
            "close",
            8,
            0,
            {"pread ESTALE": 1},
            _failed(_COUNTER.format("pread ESTALE", 0, "pread", "ESTALE", "4 of 5")),
        ),
        id="counter-read-after-mark",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "lock", 1),
            "close",
            9,
            0,
            {"flock ESTALE": 1},
            _failed(_COUNTER.format("flock ESTALE", 1, "flock", "ESTALE", "4 of 5")),
        ),
        id="lock-call",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "unlock", 0),
            "close",
            10,
            0,
            {"flock ESTALE": 1},
            _failed(_COUNTER.format("flock ESTALE", 0, "flock", "ESTALE", "5 of 5")),
        ),
        id="unlock-call-after-landed-increment",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "pwrite", 2),
            "close",
            9,
            0,
            {"pwrite ESTALE": 1},
            _failed(_COUNTER.format("pwrite ESTALE", 0, "pwrite", "ESTALE", "5 of 5")),
        ),
        id="slot-clear-after-landed-increment",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "fsync", 0),
            "fsync",
            8,
            0,
            {"fsync ESTALE": 1},
            _failed(_COUNTER.format("fsync ESTALE", 0, "fsync", "ESTALE", "4 of 5")),
        ),
        id="fsync-leaves-increment-unsure",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "pread", 0, err=errno.EIO),
            "close",
            9,
            0,
            {"pread EIO": 1},
            _failed(_COUNTER.format("pread EIO", 0, "pread", "EIO", "4 of 5")),
        ),
        id="eio",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "lock", 0, err=errno.ENOSYS),
            "close",
            None,
            None,
            None,
            {
                "kind": "io_error",
                "message": "flock of <w>/counter-0 raised ENOSYS, so the mount gives "
                "no flock lock",
                "rank": 1,
                "capability": None,
            },
        ),
        id="no-lock-support-stays-io-error",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "lock", 0, err=errno.ENOLCK),
            "close",
            None,
            None,
            None,
            {
                "kind": "io_error",
                "message": "flock of <w>/counter-0 raised ENOLCK, so the mount gives "
                "no flock lock",
                "rank": 1,
                "capability": None,
            },
        ),
        id="enolck-on-the-first-lock-call",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "lock", 2, err=errno.ENOLCK),
            "close",
            9,
            0,
            {"flock ENOLCK": 1},
            _failed(_COUNTER.format("flock ENOLCK", 2, "flock", "ENOLCK", "4 of 5")),
        ),
        id="enolck-after-a-lock-call-worked",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "unlock", 1, err=errno.ENOLCK, holds=True),
            "close",
            10,
            0,
            {"flock ENOLCK": 1},
            _failed(_COUNTER.format("flock ENOLCK", 1, "flock", "ENOLCK", "5 of 5")),
        ),
        id="enolck-on-an-unlock-that-keeps-the-lock",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "unlock", 1, err=errno.EBADF, holds=True),
            "close",
            10,
            0,
            {"flock EBADF": 1},
            _failed(_COUNTER.format("flock EBADF", 1, "flock", "EBADF", "5 of 5")),
        ),
        id="ebadf-on-a-live-fd-that-keeps-the-lock",
    ),
    pytest.param(
        DeadLock(
            Dead("/counter-0", "pwrite", 0, err=errno.EIO, holds=True),
            "close",
            9,
            0,
            {"pwrite EIO": 1},
            _failed(_COUNTER.format("pwrite EIO", 0, "pwrite", "EIO", "4 of 5")),
        ),
        id="eio-on-every-call-of-a-dead-fd",
    ),
]


@pytest.mark.parametrize("case", DEAD_LOCKS)
def test_every_call_on_a_dead_lock_handle_keeps_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: DeadLock
) -> None:
    _plant_dead(monkeypatch, coord.LockScenario, "flock", case.dead)
    params = {
        "lock_kind": "flock",
        "ops_per_rank": 5,
        "duration_s": None,
        "durability": case.durability,
    }
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    error = {**record["error"], "message": _scrub(record["error"]["message"], tmp_path)}
    assert (codes, checks, error) == (
        [4, 4],
        [] if case.checked is None else [(case.checked, case.violations)],
        case.error,
    )
    if case.faults is not None:
        raw = _raw(tmp_path, record, 1, "lock")
        assert (raw["attempts"], raw["faults"]) == (5, case.faults)


# A failed lock call leaves its update unwritten, and a failed unlock call leaves
# it written, and neither counts in lock_wait. Rank 1 meets the fault, and the
# phase's storage error counts each update read it judged once.
@pytest.mark.parametrize(
    ("call", "checked", "reads"), [("lock", 39, 19), ("unlock", 40, 20)]
)
def test_a_dead_state_lock_handle_keeps_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, checked: int, reads: int
) -> None:
    dead = Dead("/state/k00000.lock", call, 3)
    _plant_dead(monkeypatch, swarm_state.StateScenario, "flock", dead)
    params = {"placement": "same_node", "keys": 4, "ops_per_rank": 20, "zipf_s": 0}
    codes, record = run_ranks("swarm.state", tmp_path, params, 2, monkeypatch)
    checks = [
        (s["property"], s["checked"], s["violations"]) for s in record["semantics"]
    ]
    assert (codes, checks, _scrub(record["error"]["message"], tmp_path)) == (
        [4, 4],
        [
            ("no_estale", checked, 0),
            ("atomic_replace", checked, 0),
            ("close_to_open", checked, 0),
        ],
        (
            "update faults: flock ESTALE 1, first rank 1 key 0 op 10: flock of "
            f"<w>/state/k00000.lock raised ESTALE; {reads} of {reads} reads checked"
        ),
    )
    assert record["phases"][0]["hazards"]["lock_wait"]["acquisitions"] == 39


# Rank 0's fork makes lock calls 0 to 2 and its remove 3 to 5. A failed lock call
# leaves its add or remove undone, a failed unlock call leaves its add done, and
# neither counts in lock_wait. Rank 0 is the only experimenter, so no check
# judges its adds or removes, and the phase's faults name none checked.
@pytest.mark.integration
@pytest.mark.parametrize(
    ("call", "nth", "adds", "acquisitions", "where", "checked"),
    [
        ("lock", 1, 2, [("fork", 2), ("remove", 2)], "fork exp/r0-1", "0 adds"),
        ("unlock", 1, 3, [("fork", 2), ("remove", 3)], "fork exp/r0-1", "0 adds"),
        (
            "lock",
            3,
            3,
            [("fork", 3), ("remove", 2)],
            "remove exp/r0-0",
            "0 removes",
        ),
    ],
)
def test_a_dead_hub_lock_handle_keeps_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    call: str,
    nth: int,
    adds: int,
    acquisitions: list[tuple[str, int]],
    where: str,
    checked: str,
) -> None:
    """Each case starts git children and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    dead = Dead("/hub.lock", call, nth, rank=0)
    _plant_dead(monkeypatch, swarm_checkout.CheckoutScenario, "flock", dead)
    params = _case(_evaluator_cases(), "checkout-read-EIO").params
    codes, record = run_ranks("swarm.checkout", tmp_path, params, 2, monkeypatch)
    checks = [
        (s["property"], s["checked"], s["violations"]) for s in record["semantics"]
    ]
    assert (codes, checks, record["error"]["kind"]) == (
        [4, 4],
        [("close_to_open", adds, 0)],
        "io_error",
    )
    got = [
        (p["name"], p["hazards"]["lock_wait"]["acquisitions"])
        for p in record["phases"]
        if p["hazards"] is not None
    ]
    assert got == acquisitions
    assert _scrub(record["error"]["message"], tmp_path) == (
        f"{where.split()[0]} faults: flock ESTALE 1, first r0 {where}: flock of "
        f"<w>/hub.lock raised ESTALE; 0 of {checked} checked"
    )


def test_a_failed_close_under_excl_file_leaves_the_increment_unsure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = Dead("/counter-0", "close", 1)
    _plant_dead(monkeypatch, coord.LockScenario, "flock", dead)
    params = {"lock_kind": "excl_file", "ops_per_rank": 3, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    checks = [(s["checked"], s["violations"], s["faults"]) for s in record["semantics"]]
    assert (codes, checks, _scrub(record["error"]["message"], tmp_path)) == (
        [4, 4],
        [(5, 0, {"close ESTALE": 1})],
        _COUNTER.format("close ESTALE", 1, "close", "ESTALE", "2 of 3"),
    )


def test_a_lock_call_error_in_lock_verify_leaves_the_counter_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0's verify reads counter-0 through a new fd, whose shared lock call
    meets a storage error. The counter is unread, so it adds nothing to `checked`,
    and the run fails naming the call."""
    dead = Dead("/counter-0", "lock", 0, rank=0, stage="verify")
    _plant_dead(monkeypatch, coord.LockScenario, "flock", dead)
    params = {"lock_kind": "flock", "ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    checks = [(s["checked"], s["violations"], s["faults"]) for s in record["semantics"]]
    got = record["error"]
    assert (
        codes,
        checks,
        got["kind"],
        got["rank"],
        _scrub(got["message"], tmp_path),
    ) == (
        [4, 4],
        [(0, 0, {"flock ESTALE": 1})],
        "scenario_error",
        0,
        (
            "verify faults: flock ESTALE 1, first verify counter-0: flock of "
            "<w>/counter-0 raised ESTALE; 0 of 1 counters checked"
        ),
    )


_NO_FLOCK = "flock of <w>/counter-0 raised ENOLCK, so the mount gives no flock lock"
_VERIFY_FAULTS = (
    "verify faults: {}, first verify counter-0: {} of <w>/counter-0 raised {}; "
    "{} of 1 counters checked"
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("lock_err", "close_err", "kind", "message", "checked"),
    [
        pytest.param(
            errno.ENOLCK,
            errno.EIO,
            "io_error",
            f"{_NO_FLOCK}; close of <w>/counter-0 raised EIO",
            None,
            id="no-lock-and-close",
        ),
        pytest.param(None, None, None, None, 8, id="healthy"),
        pytest.param(errno.ENOLCK, None, "io_error", _NO_FLOCK, None, id="no-lock"),
        pytest.param(
            errno.ESTALE,
            errno.EIO,
            "scenario_error",
            _VERIFY_FAULTS.format("close EIO 1, flock ESTALE 1", "flock", "ESTALE", 0),
            0,
            id="lock-fault-and-close",
        ),
        pytest.param(
            None,
            errno.EIO,
            "scenario_error",
            _VERIFY_FAULTS.format("close EIO 1", "close", "EIO", 1),
            8,
            id="read-and-close",
        ),
    ],
)
def test_a_verify_lock_error_keeps_the_close_after_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lock_err: int | None,
    close_err: int | None,
    kind: str | None,
    message: str | None,
    checked: int | None,
) -> None:
    """Each rank forks 2 contenders, so no lock call of rank 0's own process has
    worked when its verify takes the shared lock of counter-0 with `lock_err`, and
    the close of that read's fd fails with `close_err`. An ENOLCK raises as no
    flock support, and the failed close follows it in the run's error. Rank 0's
    verify then sends no doc, so no judge runs and no check is recorded. A lock
    error that the read returns, and a close that fails after a read, are counted
    as verify faults, whose words name the lock error first, since the read met
    it before the close, and the check, with the counter unread, still judges the
    contenders' finds. It runs rank processes, so it is an integration test."""
    real_lock, real_close = coord._FD_LOCKS["flock"], os.close
    armed = threading.local()
    read: set[int] = set()

    def lock(fd: int, op: int) -> None:
        if getattr(armed, "on", False) and op == fcntl.LOCK_SH:
            read.add(fd)
            if lock_err is not None:
                raise OSError(lock_err, os.strerror(lock_err))
        real_lock(fd, op)

    def close(fd: int) -> None:
        failing = fd in read
        read.discard(fd)
        real_close(fd)
        if failing and close_err is not None:
            raise OSError(close_err, os.strerror(close_err))

    real_verify = coord.LockScenario.verify

    def verify(self: Any, ctx: Any, params: Any) -> Any:
        armed.on = ctx.rank.rank == 0
        try:
            return real_verify(self, ctx, params)
        finally:
            armed.on = False

    monkeypatch.setitem(coord._FD_LOCKS, "flock", lock)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(coord.LockScenario, "verify", verify)
    params = {"lock_kind": "flock", "procs_per_rank": 2, "ops_per_rank": 4}
    params |= {"duration_s": None}
    codes, record = run_ranks(
        "coord.lock", tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    got = record["error"]
    error = got and (got["kind"], got["rank"], _scrub(got["message"], tmp_path))
    checks = [(s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, checks, error) == (
        [0, 0] if kind is None else [4, 4],
        [] if checked is None else [(checked, 0)],
        None if kind is None else (kind, 0, message),
    )


@pytest.mark.parametrize(
    "after",
    [
        pytest.param(
            {(0, 3): (1, 0), (1, 1): (0, 3), (0, 4): (1, 1)}, id="rank-1-finds"
        ),
        pytest.param({(0, 3): (1, 0), (1, 1): (0, 4)}, id="rank-0-op-4-finds"),
    ],
)
def test_a_mark_left_behind_leaves_only_its_find_unjudged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    after: dict[tuple[int, int], tuple[int, int]],
) -> None:
    """Rank 1's first read of the owner slot finds rank 0's mark of its op 0, an
    overlap. Later rank 0's op 3 fails its counter read, and the clear of its mark
    fails through both fds, so op 3 reads its mark back and the next op finds it.
    Each op `(rank, n)` in `after` takes its lock only once the op it maps to has
    released its lock, so rank 1's op 0 reads the slot before op 3 marks it, and
    the next op is rank 1's op 1 or rank 0's op 4. Left to the scheduler, rank 1's
    op 0 can come after op 3, and its planted read then hides op 3's mark, which
    no op finds. Verify leaves only the find of op 3's mark unjudged, out of
    `checked`, and keeps the earlier overlap."""
    real_pread, real_pwrite = os.pread, os.pwrite
    real_lock = coord._FD_LOCKS["flock"]
    armed = threading.local()
    state = {"found": False, "preads": 0, "dead": False}
    calls: Counter[tuple[int, int]] = Counter()
    released = {(r, n): threading.Event() for r in range(2) for n in range(5)}

    def pread(fd: int, n: int, offset: int) -> bytes:
        rank = getattr(armed, "rank", None)
        if rank == 1 and offset == 8 and not state["found"]:
            state["found"] = True
            real_pread(fd, n, offset)
            return coord.owner_mark(0, 0).to_bytes(8, "little")
        if rank == 0:
            state["preads"] += 1
            # Op 3 reads the slot and then the counter, preads 7 and 8.
            state["dead"] = state["preads"] == 8
            if state["dead"]:
                raise OSError(errno.ESTALE, "Stale file handle")
        return real_pread(fd, n, offset)

    def pwrite(fd: int, data: bytes, offset: int) -> int:
        rank = getattr(armed, "rank", None)
        if rank == 0 and state["dead"] and offset == 8 and data == bytes(8):
            raise OSError(errno.ESTALE, "Stale file handle")
        return real_pwrite(fd, data, offset)

    def lock(fd: int, op: int) -> None:
        rank = getattr(armed, "rank", None)
        if rank is None:
            real_lock(fd, op)
            return
        n = calls[rank, op]
        calls[rank, op] += 1
        if op == fcntl.LOCK_EX and (rank, n) in after:
            released[after[rank, n]].wait(HANG_S)
        real_lock(fd, op)
        if op == fcntl.LOCK_UN:
            released[rank, n].set()

    real_phase = coord.LockScenario.run_phase

    def phase(self: Any, spec: Any, ctx: Any, params: Any, rec: Any) -> None:
        armed.rank = ctx.rank.rank
        try:
            real_phase(self, spec, ctx, params, rec)
        finally:
            armed.rank = None

    monkeypatch.setitem(coord._FD_LOCKS, "flock", lock)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(os, "pwrite", pwrite)
    monkeypatch.setattr(coord.LockScenario, "run_phase", phase)
    params = {"lock_kind": "flock", "ops_per_rank": 5, "duration_s": None}
    codes, record = run_ranks("coord.lock", tmp_path, params, 2, monkeypatch)
    checks = [
        (s["checked"], s["violations"], _scrub(s["example"], tmp_path))
        for s in record["semantics"]
    ]
    got = record["error"]
    assert (codes, checks, got["kind"], _scrub(got["message"], tmp_path)) == (
        [4, 4],
        [(8, 1, "rank 1 took <w>/counter-0 while rank 0 held it")],
        "verify_mismatch",
        (
            "flock_exclusion violated 1 of 8, first rank 1 took <w>/counter-0 while "
            "rank 0 held it; rank 0 also failed, io_error: lock faults: pread "
            "ESTALE 1, first rank 0 counter-0 op 3: pread of <w>/counter-0 raised "
            "ESTALE; 4 of 5 ops checked"
        ),
    )


_APPEND = (
    "append faults: {}, first rank 1 record 1: write of <w>/log raised {}; {} of 5 "
    "records checked"
)


@pytest.mark.parametrize(
    ("dead", "checked", "faults", "error"),
    [
        pytest.param(None, 10, {}, None, id="healthy"),
        pytest.param(
            Dead("/log", "write", 1),
            9,
            {"write ESTALE": 1},
            _APPEND.format("write ESTALE 1", "ESTALE", 4),
            id="dead-write",
        ),
        pytest.param(
            Dead("/log", "write", 1, err=errno.EIO),
            9,
            {"write EIO": 1},
            _APPEND.format("write EIO 1", "EIO", 4),
            id="eio",
        ),
        pytest.param(
            Dead("/log", "write", 1, lands=True),
            9,
            {"write ESTALE": 1},
            _APPEND.format("write ESTALE 1", "ESTALE", 4),
            id="write-lands-then-fails",
        ),
        pytest.param(
            Dead("/log", "write", 1, reopen=errno.EIO),
            8,
            {"open EIO": 1, "write ESTALE": 1},
            _APPEND.format("open EIO 1, write ESTALE 1", "ESTALE", 3),
            id="reopen-fails-once",
        ),
        pytest.param(
            Dead("/log", "write", 1, close_fails=True),
            8,
            {"close ESTALE": 1, "write ESTALE": 1},
            _APPEND.format("close ESTALE 1, write ESTALE 1", "ESTALE", 4),
            id="close-of-dead-fd-fails",
        ),
    ],
)
def test_a_dead_append_handle_keeps_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dead: Dead | None,
    checked: int,
    faults: dict[str, int],
    error: str | None,
) -> None:
    """Rank 1's `O_APPEND` fd of the log dies at its write of record 1. That
    record is unsure, and so is each record written through the fd before when
    its close fails, which counts beside the write, the next op opens the log
    again, and the run fails naming the write after the check."""
    if dead is not None:
        _plant_dead(monkeypatch, coord.AppendScenario, "flock", dead)
    params = {"records_per_rank": 5, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    checks = [(s["checked"], s["violations"], s["faults"]) for s in record["semantics"]]
    got = record["error"] and _scrub(record["error"]["message"], tmp_path)
    assert (codes, checks, got) == (
        [0, 0] if error is None else [4, 4],
        [(checked, 0, faults)],
        error,
    )
    # Each fault but the close of the dead fd met an op, which counts under its
    # errno and not in ops. The close follows the write that failed its op.
    errnos = Counter[str]()
    for key, n in faults.items():
        if not key.startswith("close "):
            errnos[key.split()[1]] += n
    assert [(p["ops"], p["errno_counts"]) for p in record["phases"]] == [
        (10 - errnos.total(), dict(errnos))
    ]


_BOARD_OK = {"close_to_open": 3, "visible_within_timeout": 3, "append_atomic": 4}


@pytest.mark.parametrize(
    ("method", "err", "fails", "faults", "opens", "error"),
    [
        pytest.param(
            "_race_held",
            errno.EIO,
            "dead",
            {"pread EIO": 2},
            2,
            "race faults: pread EIO 2, first reader r1 board b0 read 1: pread of "
            "<w>/boards/b0 raised EIO; 4 of 4 reads checked",
            id="race-dead-eio",
        ),
        pytest.param(
            "_visibility",
            errno.EREMOTEIO,
            "dead",
            {"pread EREMOTEIO": 2},
            2,
            "visibility faults: pread EREMOTEIO 2, first reader r1 board b0 round 0: "
            "pread of <w>/boards/b0 raised EREMOTEIO; 3 of 3 polls checked",
            id="visibility-dead-eremoteio",
        ),
        pytest.param(
            "_race_held",
            errno.EIO,
            "once",
            {"pread EIO": 1},
            1,
            "race faults: pread EIO 1, first reader r1 board b0 read 1: pread of "
            "<w>/boards/b0 raised EIO; 4 of 4 reads checked",
            id="race-one-off-eio-keeps-the-fd",
        ),
        pytest.param(
            "_race_held",
            errno.EIO,
            "twice-apart",
            {"pread EIO": 2},
            1,
            "race faults: pread EIO 2, first reader r1 board b0 read 1: pread of "
            "<w>/boards/b0 raised EIO; 4 of 4 reads checked",
            id="race-two-errors-a-read-apart-keep-the-fd",
        ),
        pytest.param(
            "_race_held",
            errno.ESTALE,
            "dead",
            {"pread ESTALE": 1},
            2,
            None,
            id="race-dead-estale",
        ),
        pytest.param(
            "_race_held",
            errno.EBADF,
            "dead-fstat",
            {"pread EBADF": 1},
            2,
            "race faults: pread EBADF 1, first reader r1 board b0 read 1: pread of "
            "<w>/boards/b0 raised EBADF; 4 of 4 reads checked",
            id="race-dead-ebadf",
        ),
    ],
)
def test_a_dead_board_handle_is_opened_again_after_two_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    err: int,
    fails: str,
    faults: dict[str, int],
    opens: int,
    error: str | None,
) -> None:
    """Reader r1's held fd of board b0 fails its first pread in `method`, and
    when `fails` is `dead` every later pread on that fd too, under `dead-fstat`
    every later pread and `fstat` on it, or under `twice-apart` its third pread
    too. ESTALE reopens the board at once, another
    errno after a second error in a row on the same fd, and a one-off error keeps
    the fd, so every check judges as many reads as a healthy run, and every fd of
    b0 that r1 opened is closed by the end. The writer and the reader take turns
    on one clock in `race` (`_race_in_turns`), so no host stall changes which
    reads happen."""
    timing = _race_in_turns(monkeypatch)
    real_open, real_pread, real_close = os.open, os.pread, os.close
    real_fstat = os.fstat
    mine: set[int] = set()
    paths: dict[int, str] = {}
    stale: set[int] = set()
    armed = threading.local()
    state = {"preads": 0, "opens": 0}

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        paths[fd] = str(path)
        stale.discard(fd)
        if getattr(armed, "on", False) and str(path).endswith("/boards/b0"):
            state["opens"] += 1
            mine.add(fd)
        return fd

    def close(fd: int) -> None:
        mine.discard(fd)
        real_close(fd)

    def fstat(fd: int) -> os.stat_result:
        if fails == "dead-fstat" and fd in stale:
            raise OSError(err, os.strerror(err), paths.get(fd))
        return real_fstat(fd)

    def pread(fd: int, n: int, offset: int) -> bytes:
        board = paths.get(fd, "").endswith("/boards/b0")
        if getattr(armed, "on", False) and board:
            state["preads"] += 1
            if state["preads"] in ((1, 3) if fails == "twice-apart" else (1,)):
                if fails.startswith("dead"):
                    stale.add(fd)
                raise OSError(err, os.strerror(err), paths.get(fd))
        if fd in stale:
            raise OSError(err, os.strerror(err), paths.get(fd))
        return real_pread(fd, n, offset)

    real_method = getattr(swarm_board.BoardScenario, method)
    real_held_fds = swarm_board.BoardScenario._held_fds

    def run(self: Any, *args: Any) -> None:
        armed.on = self._own is None
        try:
            real_method(self, *args)
        finally:
            armed.on = False

    def held_fds(self: Any, ctx: Any, params: Any, faults: Any) -> Any:
        if getattr(armed, "on", False):
            state["opens"] = 0
        return real_held_fds(self, ctx, params, faults)

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(os, "fstat", fstat)
    monkeypatch.setattr(swarm_board.BoardScenario, method, run)
    monkeypatch.setattr(swarm_board.BoardScenario, "_held_fds", held_fds)
    params = {**_HELD, "timeout_s": 1.0}
    codes, record = run_ranks("swarm.board", tmp_path, params, 2, monkeypatch, **timing)
    checks = {s["property"]: s["checked"] for s in record["semantics"]}
    phase = "race" if method == "_race_held" else "visibility"
    raw = _raw(tmp_path, record, 1, phase)
    got = record["error"] and _scrub(record["error"]["message"], tmp_path)
    assert (codes, checks, raw["faults"], state["opens"], got, mine) == (
        [0, 0] if error is None else [4, 4],
        _BOARD_OK,
        faults,
        opens,
        error,
        set(),
    )


@pytest.mark.parametrize(
    ("share", "lands", "checks"),
    [
        pytest.param("file", False, [("fcntl_exclusion", 9, 0)], id="file-lost"),
        pytest.param("file", True, [("fcntl_exclusion", 9, 0)], id="file-landed"),
        pytest.param("private", True, [], id="private-landed"),
    ],
)
def test_a_failed_sqlite_commit_is_unsure_and_the_connection_replaced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    share: str,
    lands: bool,
    checks: list[tuple[str, int, int]],
) -> None:
    """Rank 1's commit of transaction 1 fails with the error SQLite gives for an
    IO failure, before or after it landed. Verify accepts that transaction either
    way, the rank goes on through a new connection, and the run fails naming the
    rank, transaction, and database after the check."""
    real_commit = swarm_sqlite._commit
    connections: list[Any] = []

    def commit(
        conn: Any, rank: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> None:
        if rank == 1:
            connections.append(conn)
        if rank == 1 and i == 1:
            if lands:
                real_commit(conn, rank, i, body, watch, clock)
            raise sqlite3.OperationalError("disk I/O error")
        real_commit(conn, rank, i, body, watch, clock)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    params = {
        "share": share,
        "journal": "delete",
        "txns_per_rank": 5,
        "placement": "same_node",
        "duration_s": None,
    }
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    got = [(s["property"], s["checked"], s["violations"]) for s in record["semantics"]]
    db = "shared" if share == "file" else "r00001"
    assert (codes, got, len(set(map(id, connections)))) == ([4, 4], checks, 2)
    # Every SQLite failure counts under one name, on every Python.
    assert [(p["ops"], p["errno_counts"]) for p in record["phases"]] == [
        (9, {"OperationalError": 1})
    ]
    assert (record["error"]["kind"], _scrub(record["error"]["message"], tmp_path)) == (
        "scenario_error",
        (
            f"commit faults: 1, first rank 1 txn 1: commit to <w>/db/{db}.sqlite "
            "raised disk I/O error"
        ),
    )


def _fail_close(
    monkeypatch: pytest.MonkeyPatch,
    cls: Any,
    stage: str,
    suffix: str | tuple[str, ...],
    err: int,
    rank: int = 1,
) -> list[str]:
    """Make the first `close` of rank `rank`'s fds of files whose path ends in
    `suffix`, or in one of them, among the fds opened in its `stage`, fail with `err` after it
    closes, as close(2) frees the fd even when it fails, and return the paths of
    those fds as each closes."""
    real_open, real_close = os.open, os.close
    paths: dict[int, str] = {}
    closed: list[str] = []
    armed = threading.local()

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False) and os.fspath(path).endswith(suffix):
            paths[fd] = os.fspath(path)
        return fd

    def close(fd: int) -> None:
        mine = paths.pop(fd, None)
        real_close(fd)
        if mine is not None:
            closed.append(mine)
            if len(closed) == 1:
                raise OSError(err, os.strerror(err))

    real_stage = getattr(cls, stage)

    def staged(self: Any, ctx: Any, params: Any) -> None:
        armed.on = ctx.rank.rank == rank
        try:
            real_stage(self, ctx, params)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(cls, stage, staged)
    return closed


@pytest.mark.parametrize("err", [errno.EIO, errno.ESTALE])
def test_a_failed_close_of_the_last_append_fd_leaves_its_records_unsure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, err: int
) -> None:
    """Rank 1's log fd, which setup opened and its 5 records went through, fails
    its close after the phase. The close is one fault, the 5 records are unsure,
    and the check judges rank 0's 5."""
    closed = _fail_close(monkeypatch, coord.AppendScenario, "setup", "/log", err)
    params = {"records_per_rank": 5, "record_size": 64}
    codes, record = run_ranks("coord.append", tmp_path, params, 2, monkeypatch)
    checks = [(s["checked"], s["violations"], s["faults"]) for s in record["semantics"]]
    name = errno.errorcode[err]
    assert (codes, checks, _scrub(record["error"]["message"], tmp_path)) == (
        [4, 4],
        [(5, 0, {f"close {name}": 1})],
        (
            f"append faults: close {name} 1, first rank 1 log close: close of "
            f"<w>/log raised {name}; 5 of 5 records checked"
        ),
    )
    assert len(closed) == 1


@pytest.mark.parametrize(
    ("scenario", "params", "suffix", "error", "closes"),
    [
        pytest.param(
            "coord.lock",
            {"lock_kind": "flock", "ops_per_rank": 2, "lock_files": 2},
            ("/counter-0", "/counter-1"),
            r"close of \S+/counter-0 raised EIO",
            2,
            id="coord.lock",
        ),
        pytest.param(
            "swarm.state",
            {
                "placement": "same_node",
                "keys": 4,
                "ops_per_rank": 4,
                "duration_s": None,
            },
            ".lock",
            r"close of \S+/k00000\.lock raised EIO",
            4,
            id="swarm.state",
        ),
    ],
)
def test_a_failed_teardown_close_still_closes_every_held_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, Any],
    suffix: tuple[str, ...] | str,
    error: str,
    closes: int,
) -> None:
    """The first close of a held fd in teardown fails. Teardown still closes every
    other held fd and removes the shared files, and the run fails with
    `io_error` naming the first close, with its checks kept."""
    cls = {"coord.lock": coord.LockScenario, "swarm.state": swarm_state.StateScenario}
    closed = _fail_close(monkeypatch, cls[scenario], "setup", suffix, errno.EIO, 0)
    codes, record = run_ranks(scenario, tmp_path, params, 1, monkeypatch)
    checks = [s["violations"] for s in record["semantics"]]
    left = [p.name for p in tmp_path.iterdir()]
    assert (codes, record["error"]["kind"]) == ([4], "io_error")
    assert re.fullmatch(error, record["error"]["message"]), record["error"]
    assert (len(closed), set(checks), left) == (closes, {0}, ["out"])


_SQLITE = {"journal": "delete", "txns_per_rank": 5, "duration_s": None}


def test_a_failed_sqlite_reconnect_is_one_more_unsure_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1's commit of transaction 1 fails, and so does the connect of its next
    op, as while a server is still away. Transaction 2 is unsure too, transaction
    3 connects again, and the check judges the other 8."""
    real_commit, real_connect = swarm_sqlite._commit, swarm_sqlite._connect
    state = {"failed": False, "refused": 0}

    def commit(
        conn: Any, rank: int, i: int, body: bytes, watch: Any, clock: Any
    ) -> None:
        if rank == 1 and i == 1:
            state["failed"] = True
            raise sqlite3.OperationalError("disk I/O error")
        real_commit(conn, rank, i, body, watch, clock)

    def connect(path: Path, params: Any) -> Any:
        if state["failed"] and not state["refused"]:
            state["refused"] = 1
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(path, params)

    monkeypatch.setattr(swarm_sqlite, "_commit", commit)
    monkeypatch.setattr(swarm_sqlite, "_connect", connect)
    params = {**_SQLITE, "share": "file", "placement": "same_node"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    got = [(s["property"], s["checked"], s["violations"]) for s in record["semantics"]]
    assert (codes, got, record["error"]["kind"], state["refused"]) == (
        [4, 4],
        [("fcntl_exclusion", 8, 0)],
        "scenario_error",
        1,
    )
    assert _scrub(record["error"]["message"], tmp_path) == (
        "commit faults: 2, first rank 1 txn 1: commit to <w>/db/shared.sqlite "
        "raised disk I/O error"
    )


@pytest.mark.parametrize(
    ("share", "owned"),
    [("file", "shared.sqlite"), ("private", "r00001.sqlite")],
)
def test_a_failed_sqlite_verify_read_judges_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, share: str, owned: str
) -> None:
    """The verify read of the database rank 1 owns, or of the shared one, raises
    the error SQLite gives for an IO failure. Verify reads each database once,
    through a new connection, so that read judges nothing and fails the run
    naming the database."""
    real_census = swarm_sqlite._census
    reads: list[str] = []

    def census(conn: sqlite3.Connection, into: swarm_sqlite.SqliteCensus) -> None:
        name = Path(conn.execute("PRAGMA database_list").fetchone()[2]).name
        reads.append(name)
        if name == owned:
            raise sqlite3.OperationalError("disk I/O error")
        real_census(conn, into)

    monkeypatch.setattr(swarm_sqlite, "_census", census)
    params = {**_SQLITE, "share": share, "placement": "same_node"}
    codes, record = run_ranks("swarm.sqlite", tmp_path, params, 2, monkeypatch)
    assert (codes, record["semantics"], reads.count(owned)) == ([4, 4], [], 1)
    assert (record["error"]["kind"], _scrub(record["error"]["message"], tmp_path)) == (
        "scenario_error",
        f"<w>/db/{owned} read failed: disk I/O error",
    )
